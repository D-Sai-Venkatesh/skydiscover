"""Preprocess Exgentic/agent-llm-traces parquet -> sessions.json (causal DAG) for the DES.

M3b: each parquet row is one agent run (session). We extract its LLM spans and
build a **causal dependency DAG** -- a faithful, scoped port of inference-perf's
``otel_trace_to_replay_graph`` (datagen/otel_trace_to_replay_graph.py):

  * build_raw_calls -- dedup spans, keep LLM spans, t0-relative ms timing, real
    per-call input/output token counts, reconstructed message text (parts/content).
  * causal edges -- B depends on A when A's output text appears (full or partial)
    as an assistant message in B's prompt, or A's tool-call ids appear in B.
  * transitive reduction -- iterate nearest->farthest; once a causal predecessor
    is found, mark all of its causal ancestors so only DIRECT edges survive. This
    is what collapses an accumulating chat history (where every earlier output is
    still present) into a clean chain.
  * temporal fallback -- if a call has no causal predecessor, depend on the
    closest non-overlapping earlier call (keeps timing realistic).
  * input-segment decomposition -- split each call's prompt into ordered segments
    {shared | output | unique} at message granularity, with token counts. This is
    what lets the DES assign token ids so KV prefix-reuse fires faithfully:
      shared(src)  -> reuse src's INPUT id-stream prefix      (KV cache hit)
      output(src)  -> reuse src's generated OUTPUT id-stream  (injected result)
      unique       -> fresh ids                               (new prompt content)

Scoped deviations from the reference (deliberate, for this dataset + the DES):
  * causal detection covers full/partial text match + tool-call-id subset, but not
    the reference's multi-part split strategies (a single multi-part output split
    across several successor messages). This dataset stores messages as plain
    (role, text), so split-part outputs do not occur; the tool-id subset check
    still catches the common tool fan-out case.
  * a MAX_WAIT_US (15s) clamp is applied to wait gaps (inference-perf's default,
    not present in the reference build_graph) to bound pathological idle gaps.
  * segment token counts are reconciled to sum exactly to in_tok (see decompose_input).

Emitted schema (consumed by sim/main.go loadTrace):

  {"meta": {...}, "sessions": [
     {"id": <session_id>, "program": <key>, "events": [
        {"in": <total_input_tokens>, "out": <expected_output_tokens>,
         "preds": [<idx>,...], "wait_us": <int>,
         "t_start_us": <int>, "t_end_us": <int>,
         "segments": [{"type":"shared|output|unique","tokens":<int>,"src":<idx?>}]}
     ]}
  ]}

``preds`` and segment ``src`` are integer indices into the same session's
``events`` array (events are in start-time order; predecessors precede consumers).

A row whose spans are a pure linear conversation yields a chain of events; a row
with parallel sub-agent branches or tool fan-out yields a real DAG (independent
branches have no edge between them and run concurrently in the DES).

Usage:
  python make_trace.py --raw-dir traces/raw --out traces/sessions.json \
      --program-key session_id --max-sessions 0
"""

import argparse
import glob
import json
import os
from datetime import datetime

import pyarrow.parquet as pq

MAX_WAIT_US = 15_000_000  # clamp pathological inter-call gaps (inference-perf default 15s)


# --------------------------------------------------------------------------- #
# Text / span helpers
# --------------------------------------------------------------------------- #
def parse_us(ts):
    # ISO-8601 with tz, e.g. '2026-04-15T11:10:18.021925+00:00'
    return int(datetime.fromisoformat(ts).timestamp() * 1_000_000)


def _part_text(p):
    """Canonical text for one OTel message 'part'. Tool calls/results are rendered
    deterministically so they survive output->input matching the same way the
    inference-perf reconstructors do (id + name + args/result)."""
    t = p.get("type")
    if t == "text":
        return p.get("content") or ""
    if t == "tool_call":
        return "①tool_call|%s|%s|%s" % (p.get("id"), p.get("name"), p.get("arguments"))
    if t == "tool_call_response":
        return "②tool_result|%s|%s" % (p.get("id"), p.get("result"))
    return json.dumps(p, sort_keys=True, ensure_ascii=False)


def msg_text(m):
    """Reconstruct the text content of a message (handles 'content' str or 'parts')."""
    c = m.get("content")
    if isinstance(c, str) and c:
        base = c
    elif isinstance(c, list):
        base = " ".join(_part_text(x) if isinstance(x, dict) else str(x) for x in c)
    else:
        base = ""
    parts = m.get("parts")
    if parts:
        seg = " ".join(_part_text(p) for p in parts)
        base = (base + " " + seg).strip() if base else seg
    return base


def msg_tool_ids(m):
    """Tool-call ids referenced by a message (parts or OpenAI tool_calls format)."""
    ids = set()
    for p in (m.get("parts") or []):
        if p.get("type") in ("tool_call", "tool_call_response") and p.get("id"):
            ids.add(p["id"])
    for tc in (m.get("tool_calls") or []):
        if isinstance(tc, dict) and tc.get("id"):
            ids.add(tc["id"])
    return ids


def is_llm_span(s):
    a = s.get("attributes") or {}
    if a.get("gen_ai.input.messages") is None:
        return False
    if a.get("gen_ai.usage.input_tokens") is None:
        return False
    status = s.get("status") or {}
    if status.get("code", 0) == 2:  # error span
        return False
    return True


def _load_messages(raw):
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    return raw if isinstance(raw, list) else []


def filter_duplicate_spans(spans):
    """Drop spans with identical (start_time, end_time, attributes) -- exgentic
    traces sometimes double-log a span. First occurrence (by span_id) wins."""
    seen, out = set(), []
    for s in sorted(spans, key=lambda s: s.get("span_id", "")):
        sig = "%s|%s|%s" % (
            s.get("start_time", ""), s.get("end_time", ""),
            json.dumps(s.get("attributes") or {}, sort_keys=True, ensure_ascii=False),
        )
        if sig not in seen:
            seen.add(sig)
            out.append(s)
    return out


# --------------------------------------------------------------------------- #
# Raw calls
# --------------------------------------------------------------------------- #
def build_raw_calls(spans):
    """Extract sorted LLM calls from one session's spans (port of build_raw_calls).
    Each call: in_msgs [(role, text, tool_ids)], out_role, out_text, out_tool_ids,
    in_tok, out_tok, t_start_us/t_end_us relative to the session's earliest span."""
    llm = [s for s in filter_duplicate_spans(spans) if is_llm_span(s)]
    if not llm:
        return []
    t0 = min(parse_us(s["start_time"]) for s in llm)
    llm.sort(key=lambda s: (parse_us(s["start_time"]), s.get("span_id", "")))

    calls = []
    for s in llm:
        a = s["attributes"]
        in_raw = _load_messages(a.get("gen_ai.input.messages"))
        in_msgs = [(m.get("role"), msg_text(m), msg_tool_ids(m)) for m in in_raw]
        out_raw = _load_messages(a.get("gen_ai.output.messages"))
        out_role, out_text, out_tool_ids = None, "", set()
        if out_raw and isinstance(out_raw[0], dict):
            om = out_raw[0]
            out_role, out_text, out_tool_ids = om.get("role"), msg_text(om), msg_tool_ids(om)
        in_tok = int(a.get("gen_ai.usage.input_tokens") or 0)
        out_tok = int(a.get("gen_ai.usage.output_tokens") or 0)
        if in_tok <= 0:
            continue
        calls.append({
            "in_msgs": in_msgs,
            "out_role": out_role, "out_text": out_text, "out_tool_ids": out_tool_ids,
            "in_tok": in_tok, "out_tok": out_tok,
            "t_start_us": parse_us(s["start_time"]) - t0,
            "t_end_us": parse_us(s["end_time"]) - t0,
        })
    return calls


# --------------------------------------------------------------------------- #
# Causal dependency detection
# --------------------------------------------------------------------------- #
def _output_matches_msg(out_text, out_tool_ids, role, text, tool_ids, allow_partial):
    """True if message (role,text) carries predecessor output `out_text`."""
    if role != "assistant":
        return False
    if text and out_text and (text == out_text or (allow_partial and out_text in text)):
        return True
    # tool-call id fallback: same tool calls referenced even if text repr differs
    if out_tool_ids and out_tool_ids <= tool_ids:
        return True
    return False


def get_causal_dep(a, b, allow_partial=True):
    """True if call b causally depends on call a (a's output injected into b)."""
    if not (a["out_text"] or a["out_tool_ids"]):
        return False
    for (role, text, tids) in b["in_msgs"]:
        if _output_matches_msg(a["out_text"], a["out_tool_ids"], role, text, tids, allow_partial):
            return True
    return False


# --------------------------------------------------------------------------- #
# Input-segment decomposition
# --------------------------------------------------------------------------- #
def _src_prefix_tokens(src_call, prefix_msgs):
    """Token count of a leading message prefix, apportioned within the SOURCE call.
    Guarantees <= src.in_tok (you can't reuse more prefix than the source had) and
    is exact when the prefix is the source's entire message list."""
    src_msgs = src_call["in_msgs"]
    src_chars = sum(len(t) for (_, t, _) in src_msgs) or 1
    pre_chars = sum(len(t) for (_, t, _) in prefix_msgs)
    return min(src_call["in_tok"], max(0, round(src_call["in_tok"] * pre_chars / src_chars)))


def decompose_input(call, ancestor_calls, ancestor_idxs):
    """Split call's prompt into ordered {shared|output|unique} segments relative to
    its ancestors (port of decompose_input). `shared` tokens are apportioned within
    the SOURCE call, `output` tokens are the source's recorded completion tokens,
    and the remaining prompt tokens are distributed across the `unique` segments.

    Two intentional deviations from the reference (both serve the DES, which needs
    exact, KV-faithful token accounting rather than replay fidelity):
      * shared tokens are apportioned within the SOURCE call and clamped to
        src.in_tok (you cannot reuse more prefix ids than the source materialized;
        the reference apportions within the consumer's budget, which can exceed the
        source's actual prefix length).
      * segment token counts are reconciled to sum EXACTLY to in_tok (the reference
        sizes each segment independently and does not reconcile). A running budget
        clamps shared/output so the reused prefix never over-claims, and the unique
        segments absorb the remainder.
    Output-segment attribution uses EXACT (not substring) assistant-text match, like
    the reference -- partial matching is used only for causal-EDGE detection."""
    msgs = call["in_msgs"]
    n = len(msgs)
    total_tok = call["in_tok"]
    if n == 0 or not ancestor_calls:
        return [{"type": "unique", "tokens": total_tok}]

    # Step 1: ancestor with the longest identical leading message prefix.
    best_idx, best_prefix = -1, 0
    for k, anc in enumerate(ancestor_calls):
        p = 0
        for (ra, ta, _), (rb, tb, _) in zip(msgs, anc["in_msgs"]):
            if ra == rb and ta == tb:
                p += 1
            else:
                break
        if p > best_prefix:
            best_prefix, best_idx = p, k

    # First pass: build segments with shared/output tokens; unique sized later.
    segs = []                     # unique segs temporarily carry "_chars"
    cur = 0

    def add_unique(sub):
        if sub:
            segs.append({"type": "unique", "tokens": 0,
                         "_chars": sum(len(t) for (_, t, _) in sub)})

    if best_prefix >= 1 and best_idx >= 0:
        segs.append({"type": "shared",
                     "tokens": _src_prefix_tokens(ancestor_calls[best_idx], msgs[:best_prefix]),
                     "src": ancestor_idxs[best_idx]})
        cur = best_prefix

    # Step 2: after the shared prefix, attribute injected predecessor outputs
    # (EXACT assistant-text match or tool-call-id subset, reference parity).
    while cur < n:
        best_out_k, best_out_pos = -1, n
        for k, anc in enumerate(ancestor_calls):
            if not (anc["out_text"] or anc["out_tool_ids"]):
                continue
            for pos in range(cur, n):
                role, text, tids = msgs[pos]
                if _output_matches_msg(anc["out_text"], anc["out_tool_ids"], role, text, tids, allow_partial=False):
                    if pos < best_out_pos:
                        best_out_pos, best_out_k = pos, k
                    break
        if best_out_k == -1:
            add_unique(msgs[cur:])
            break
        if best_out_pos > cur:  # gap before injected output -> unique
            add_unique(msgs[cur:best_out_pos])
            cur = best_out_pos
        segs.append({"type": "output", "tokens": ancestor_calls[best_out_k]["out_tok"],
                     "src": ancestor_idxs[best_out_k]})
        cur += 1

    if not segs:
        return [{"type": "unique", "tokens": total_tok}]

    # Second pass: clamp non-unique segments to a running token budget (so a reused
    # prefix never claims more tokens than the call has) and distribute the
    # remainder across the unique segments by char share -> segments sum to
    # total_tok exactly.
    budget = total_tok
    uniq = []
    for s in segs:
        if s["type"] == "unique":
            uniq.append(s)
            continue
        if s["tokens"] > budget:
            s["tokens"] = budget
        budget -= s["tokens"]
    uchars = sum(s["_chars"] for s in uniq) or 1
    acc = 0
    for idx, s in enumerate(uniq):
        s["tokens"] = budget - acc if idx == len(uniq) - 1 else round(budget * s["_chars"] / uchars)
        acc += s["tokens"]
        del s["_chars"]
    return segs


# --------------------------------------------------------------------------- #
# Graph builder
# --------------------------------------------------------------------------- #
def build_graph(calls, allow_partial=True, max_wait_us=MAX_WAIT_US):
    """Build per-session events with direct predecessors (transitive-reduced),
    wait_us, and input segments. Returns (events, stats)."""
    n = len(calls)
    preds = [set() for _ in range(n)]          # direct causal/temporal predecessors
    causal = [set() for _ in range(n)]         # direct causal predecessors only

    def causal_ancestors(i):
        seen, stack = set(), list(causal[i])
        while stack:
            a = stack.pop()
            if a not in seen:
                seen.add(a)
                stack.extend(causal[a])
        return seen

    n_causal = n_temporal = 0
    for i in range(1, n):
        transitive = set()
        for j in range(i - 1, -1, -1):
            if j in transitive:
                continue
            if get_causal_dep(calls[j], calls[i], allow_partial):
                preds[i].add(j)
                causal[i].add(j)
                transitive |= causal_ancestors(j)
                n_causal += 1
        # Temporal fallback (reference parity): ALWAYS add the closest
        # non-overlapping earlier call as a temporal edge unless it is already a
        # causal predecessor. This keeps timing realistic when the causal
        # predecessor is distant (e.g. a parallel branch joined a long time ago);
        # on a linear chat the closest non-overlap IS the causal pred, so nothing
        # is added (n_temporal stays 0).
        for j in range(i - 1, -1, -1):
            if calls[i]["t_start_us"] >= calls[j]["t_end_us"]:
                if j not in preds[i]:
                    preds[i].add(j)
                    n_temporal += 1
                break

    def all_ancestors(i):
        seen, stack = set(), list(preds[i])
        while stack:
            a = stack.pop()
            if a not in seen:
                seen.add(a)
                stack.extend(preds[a])
        return sorted(seen)

    events = []
    for i in range(n):
        anc_idxs = all_ancestors(i)
        anc_calls = [calls[j] for j in anc_idxs]
        segs = decompose_input(calls[i], anc_calls, anc_idxs)
        pred_idxs = sorted(preds[i])
        if pred_idxs:
            last_end = max(calls[j]["t_end_us"] for j in pred_idxs)
            wait = max(0, min(max_wait_us, calls[i]["t_start_us"] - last_end))
        else:
            wait = 0
        events.append({
            "in": calls[i]["in_tok"], "out": calls[i]["out_tok"],
            "preds": pred_idxs, "wait_us": int(wait),
            "t_start_us": calls[i]["t_start_us"], "t_end_us": calls[i]["t_end_us"],
            "segments": segs,
        })

    roots = sum(1 for i in range(n) if not preds[i])
    max_indeg = max((len(p) for p in preds), default=0)
    stats = {"n_causal_edges": n_causal, "n_temporal_edges": n_temporal,
             "n_roots": roots, "max_indegree": max_indeg}
    return events, stats


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="traces/raw")
    ap.add_argument("--out", default="traces/sessions.json")
    ap.add_argument("--program-key", default="session_id",
                    choices=["session_id", "harness", "benchmark"])
    ap.add_argument("--max-sessions", type=int, default=0, help="0 = all")
    ap.add_argument("--max-wait-us", type=int, default=MAX_WAIT_US)
    ap.add_argument("--no-partial-match", action="store_true",
                    help="require full output==message match for causal edges")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.raw_dir, "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files in {args.raw_dir}")
    allow_partial = not args.no_partial_match

    sessions, programs = [], {}
    tok_in = tok_out = ev_total = 0
    tot_causal = tot_temporal = branchy = multiroot = 0
    for fp in files:
        for row in pq.read_table(fp).to_pylist():
            calls = build_raw_calls(row.get("spans") or [])
            if not calls:
                continue
            events, st = build_graph(calls, allow_partial, args.max_wait_us)
            prog = str(row.get(args.program_key) or "unknown")
            sessions.append({"id": str(row.get("session_id")), "program": prog, "events": events})
            programs[prog] = programs.get(prog, 0) + 1
            ev_total += len(events)
            tok_in += sum(e["in"] for e in events)
            tok_out += sum(e["out"] for e in events)
            tot_causal += st["n_causal_edges"]
            tot_temporal += st["n_temporal_edges"]
            if st["max_indegree"] > 1:
                branchy += 1
            if st["n_roots"] > 1:
                multiroot += 1
            if args.max_sessions and len(sessions) >= args.max_sessions:
                break
        if args.max_sessions and len(sessions) >= args.max_sessions:
            break

    out = {
        "meta": {
            "schema": "dag-v1",
            "program_key": args.program_key,
            "n_sessions": len(sessions),
            "n_programs": len(programs),
            "n_events": ev_total,
            "avg_events": round(ev_total / max(1, len(sessions)), 2),
            "avg_in_tokens": round(tok_in / max(1, ev_total), 1),
            "avg_out_tokens": round(tok_out / max(1, ev_total), 1),
            "n_causal_edges": tot_causal,
            "n_temporal_edges": tot_temporal,
            "sessions_with_branch": branchy,        # max in-degree > 1 (real fan-in)
            "sessions_multiroot": multiroot,        # > 1 independent start (parallelism)
            "files": [os.path.basename(f) for f in files],
        },
        "sessions": sessions,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(json.dumps(out["meta"], indent=2))


if __name__ == "__main__":
    main()
