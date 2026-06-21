"""skydiscover evaluator for the llm-d LAS fairness Pick benchmark.

Contract: ``evaluate(program_path)`` returns a metrics dict containing
``combined_score`` (higher is better). skydiscover writes each candidate
``strategy_las.go`` to a temp file and passes its path here.

Pipeline per candidate:
  1. Re-splice ONLY the candidate's EVOLVE-BLOCK into a pristine seed
     (strategy_las.go in this dir). Out-of-block edits are discarded, so the
     method signatures, OnCompleted cost math, and the clock seam are
     structurally guaranteed intact (the OnCompleted(100,50)=>200 oracle cannot
     be broken by an in-block edit).
  2. Build + run the sim driver (sim/) with ``go ... -overlay`` mapping the
     pinned clone's strategy_las.go to the re-spliced source. The shared clone
     is never mutated, so concurrent evaluations are race-free.
  3. Run over several seeds, score each against objective.yaml, aggregate.

Environment:
  GO_BIN  path to the go binary (default "go"; native dev sets the sdk path).
"""

import json
import os
import shutil
import subprocess
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(HERE, "sim")
SEED_FILE = os.path.join(HERE, "strategy_las.go")
OBJECTIVE_FILE = os.path.join(HERE, "objective.yaml")
# Pinned clone sits next to the skydiscover repo: <root>/llm-d-router
CLONE = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "llm-d-router"))
TARGET = os.path.join(
    CLONE, "pkg", "epp", "framework", "plugins", "flowcontrol",
    "fairness", "program-aware", "strategy_las.go",
)
GO_BIN = os.environ.get("GO_BIN", "go")

# skydiscover's standard marker (adaevolve uses a SINGLE EVOLVE-BLOCK). Re-splicing
# ONLY this region into a pristine seed keeps every signature, the OnCompleted cost
# math, the clock seam, and the deterministic arg-max intact (out-of-region edits
# are discarded). The block may still invent new state (via LASStrategy.evolveState),
# define local helper closures, and derive new features from the raw queues.
MARK_START = "// EVOLVE-BLOCK-START"
MARK_END = "// EVOLVE-BLOCK-END"


def _resplice(candidate_src, seed_src):
    """Return the seed with its EVOLVE-BLOCK body replaced by the candidate's."""
    ci, cj = candidate_src.find(MARK_START), candidate_src.find(MARK_END)
    if ci == -1 or cj == -1 or cj < ci:
        return None
    block = candidate_src[ci + len(MARK_START):cj]
    si, sj = seed_src.find(MARK_START), seed_src.find(MARK_END)
    if si == -1 or sj == -1 or sj < si:
        return None
    return seed_src[:si + len(MARK_START)] + block + seed_src[sj:]


def _smoothstep(x, lo, hi):
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    t = max(0.0, min(1.0, (x - lo) / (hi - lo)))
    return t * t * (3 - 2 * t)


def _score(m, obj):
    scale = float(obj["latency_scale_ms"])
    latency = scale / (scale + float(m["queue_wait_ms_p99"]))
    fairness = _smoothstep(float(m["jain_wait"]), float(obj["jain_floor"]), 1.0)
    return (latency ** float(obj["w_latency"])) * (fairness ** float(obj["w_fairness"]))


def evaluate(program_path):
    try:
        with open(program_path, "r", encoding="utf-8") as f:
            candidate = f.read()
        with open(SEED_FILE, "r", encoding="utf-8") as f:
            seed = f.read()
        final = _resplice(candidate, seed)
        if final is None:
            return {"combined_score": 0.0, "validity": 0.0,
                    "error": "candidate is missing EVOLVE-BLOCK markers"}

        with open(OBJECTIVE_FILE, "r", encoding="utf-8") as f:
            obj = yaml.safe_load(f)

        # Fail fast (with a DISTINCT error) if the configured trace is missing, so a
        # missing-data setup error isn't misreported as a candidate build/run failure
        # and flat-zeroed across every candidate. The trace is not checked into git.
        if obj.get("trace"):
            trace_path = os.path.join(HERE, obj["trace"])
            if not os.path.exists(trace_path):
                return {"combined_score": 0.0, "validity": 0.0,
                        "error": f"trace file not found: {trace_path} -- build it with: "
                                 f"python make_trace.py --program-key harness --out {obj['trace']}"}

        workdir = tempfile.mkdtemp(prefix="las_eval_")
        try:
            final_path = os.path.join(workdir, "strategy_las.go")
            with open(final_path, "w", encoding="utf-8", newline="\n") as f:
                f.write(final)
            overlay_path = os.path.join(workdir, "overlay.json")
            with open(overlay_path, "w", encoding="utf-8") as f:
                json.dump({"Replace": {TARGET: final_path}}, f)

            scores, agg = [], {}
            for seed_i in obj["seeds"]:
                out_path = os.path.join(workdir, f"m_{seed_i}.json")
                sim = obj["sim"]
                cmd = [
                    GO_BIN, "run", f"-overlay={overlay_path}", ".",
                    "--picker=las", f"--seed={seed_i}",
                    f"--max-batch={sim['max_batch']}",
                    f"--replicas={sim.get('replicas', 1)}",
                    f"--session-rate={sim.get('session_rate', 0)}",
                    f"--concurrent={sim['concurrent']}",
                    f"--sessions-per-tenant={sim['sessions_per_tenant']}",
                    f"--turns={sim['turns']}",
                    f"--kv-blocks={sim['kv_blocks']}",
                    f"--block-size={sim['block_size']}",
                    f"--profile={sim.get('profile', 'qwen3-30b-a3b-4xh100')}",
                    f"--out={out_path}",
                ]
                if sim.get("light_kv"):
                    cmd.append("--light-kv")
                if obj.get("trace"):
                    cmd.append(f"--trace={os.path.join(HERE, obj['trace'])}")
                r = subprocess.run(cmd, cwd=SIM_DIR, capture_output=True,
                                   text=True, timeout=300)
                if r.returncode != 0 or not os.path.exists(out_path):
                    return {"combined_score": 0.0, "validity": 0.0,
                            "error": f"sim build/run failed (seed {seed_i}): "
                                     f"{(r.stderr or r.stdout)[-1000:]}"}
                with open(out_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                scores.append(_score(m, obj))
                agg[f"seed{seed_i}_p99_wait_ms"] = m["queue_wait_ms_p99"]
                agg[f"seed{seed_i}_jain_wait"] = m["jain_wait"]
                agg[f"seed{seed_i}_mean_wait_ms"] = m["queue_wait_ms_mean"]

            combined = sum(scores) / len(scores)
            agg["combined_score"] = float(combined)
            agg["validity"] = 1.0
            return agg
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    except Exception as e:  # noqa: BLE001 - report any failure as score 0
        return {"combined_score": 0.0, "validity": 0.0, "error": str(e)[:500]}


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else SEED_FILE
    print(json.dumps(evaluate(path), indent=2))
