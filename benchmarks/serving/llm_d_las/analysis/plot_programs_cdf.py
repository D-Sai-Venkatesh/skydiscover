"""CDF plots of per-program time from the LAS DES.

Input: the JSON written by `sim --dump-programs=<file>` (one record per program;
with program=session_id each program is one agent run). Fields:
  wall_ms  -- TOTAL time the program took from the CLIENT side: first request
              submitted -> last response received. Includes inter-turn think gaps
              (the agent's between-call processing), so this is the whole agent-run
              duration the client experiences. (Default metric.)
  e2e_ms   -- serving latency only: sum over requests of (complete - enqueue) =
              queue wait + prefill + decode. Excludes think gaps.

Produces two panels:
  1. CDF of per-program total client-side time over ALL programs.
  2. CDF grouped by QUARTILE of the number of requests (turns) each program
     contains -- four equal-sized groups (Q1 = fewest requests ... Q4 = most).

Usage:
  python plot_programs_cdf.py --in qwen3_programs.json --out qwen3_cdf.png \
      --title "Qwen3-30B-A3B / 4xH100" [--field wall_ms|e2e_ms] [--group quartile|fixed]
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # headless: write a PNG, no display
import matplotlib.pyplot as plt
import numpy as np

FIELD_LABEL = {
    "wall_ms": "total program time, client side\n(first request -> last response, incl. inter-turn think)",
    "e2e_ms": "program serving latency\n(sum of per-request queue + prefill + decode)",
}


def cdf(values):
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def quartile_groups(recs, field):
    """Split programs into 4 equal-sized groups by num_requests (quartiles).
    Ties at a quartile boundary are split across it to keep groups equal-sized."""
    order = sorted(range(len(recs)), key=lambda i: recs[i]["num_requests"])
    groups = {}
    for qi, idxs in enumerate(np.array_split(order, 4), 1):
        nreqs = [recs[i]["num_requests"] for i in idxs]
        lo, hi = min(nreqs), max(nreqs)
        rng = f"{lo}" if lo == hi else f"{lo}–{hi}"
        groups[f"Q{qi}: {rng} reqs"] = [recs[i][field] for i in idxs]
    return groups


def fixed_groups(recs, field):
    edges = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 99)]
    groups = {}
    for v, n in ((r[field], r["num_requests"]) for r in recs):
        for lo, hi in edges:
            if lo <= n <= hi:
                groups.setdefault(f"{lo}–{hi} reqs", []).append(v)
                break
    return dict(sorted(groups.items(), key=lambda kv: int(kv[0].split("–")[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="qwen3_programs.json")
    ap.add_argument("--out", default="qwen3_cdf.png")
    ap.add_argument("--field", default="wall_ms", choices=["wall_ms", "e2e_ms"])
    ap.add_argument("--group", default="quartile", choices=["quartile", "fixed"])
    ap.add_argument("--title", default="Qwen3-30B-A3B / 4xH100")
    args = ap.parse_args()

    recs = json.load(open(args.inp, encoding="utf-8"))
    vals = [r[args.field] for r in recs]
    # auto unit: seconds when the typical value is large (wall time), else ms
    to_s = float(np.median(vals)) > 3000
    scale, unit = (1000.0, "s") if to_s else (1.0, "ms")
    vals = [v / scale for v in vals]
    median = float(np.median(vals))
    p90 = float(np.percentile(vals, 90))
    p99 = float(np.percentile(vals, 99))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4))
    xlabel = f"{FIELD_LABEL[args.field]}  [{unit}]"

    # --- Panel 1: overall CDF (all programs) ---
    x, y = cdf(vals)
    ax1.plot(x, y, drawstyle="steps-post", color="#1f77b4", lw=2, label=f"all programs (n={len(recs)})")
    for q, c, name in [(median, "#2ca02c", "median"), (p90, "#ff7f0e", "p90"), (p99, "#d62728", "p99")]:
        ax1.axvline(q, color=c, ls="--", lw=1, alpha=0.8, label=f"{name} {q:.1f} {unit}")
    ax1.set_title(f"CDF of total program time (client side) — all programs\n{args.title}  ({len(recs)} programs)")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("cumulative fraction of programs")
    ax1.set_ylim(0, 1.02)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=9)

    # --- Panel 2: grouped CDF ---
    raw = {"quartile": quartile_groups, "fixed": fixed_groups}[args.group](recs, args.field)
    groups = {k: [v / scale for v in vs] for k, vs in raw.items()}
    cmap = plt.cm.viridis(np.linspace(0, 0.88, len(groups)))
    for (lbl, vs), col in zip(groups.items(), cmap):
        gx, gy = cdf(vs)
        ax2.plot(gx, gy, drawstyle="steps-post", lw=2, color=col,
                 label=f"{lbl} (n={len(vs)}, med {np.median(vs):.1f}{unit})")
    gname = "quartile of #requests" if args.group == "quartile" else "#requests bucket"
    ax2.set_title(f"CDF grouped by {gname}\n{args.title}")
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("cumulative fraction of programs")
    ax2.set_ylim(0, 1.02)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}  (field={args.field}, unit={unit}, group={args.group})")
    print(f"  programs={len(recs)}  median={median:.2f}{unit}  p90={p90:.2f}{unit}  p99={p99:.2f}{unit}")
    for lbl, vs in groups.items():
        print(f"  {lbl}: n={len(vs)} median={np.median(vs):.2f}{unit}")


if __name__ == "__main__":
    main()
