"""CDF plots of per-program end-to-end serving latency from the LAS DES.

Input: the JSON written by `sim --dump-programs=<file>` (one record per program;
with program=session_id each program is one agent run). Field `e2e_ms` is the
program's serving latency = sum over its requests of (complete - enqueue), i.e.
queue wait + prefill + decode (it excludes inter-turn think gaps; `wall_ms` is the
calendar span if you want think-inclusive time).

Produces two panels:
  1. CDF of e2e serving latency over all programs.
  2. CDF grouped by the number of requests (turns) each program contains.

Usage:
  python plot_programs_cdf.py --in qwen3_programs.json --out qwen3_cdf.png \
      --title "Qwen3-30B-A3B / 4xH100"
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")  # headless: write a PNG, no display
import matplotlib.pyplot as plt
import numpy as np


def cdf(values):
    """Return (x, y) for an empirical CDF: y = fraction of samples <= x."""
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def bucket_label(n, edges):
    """Map a request count to a '[lo-hi]' bucket label given inclusive edges."""
    for lo, hi in edges:
        if lo <= n <= hi:
            return f"{lo}–{hi} reqs" if lo != hi else f"{lo} reqs"
    return f"{n}+ reqs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="qwen3_programs.json")
    ap.add_argument("--out", default="qwen3_cdf.png")
    ap.add_argument("--field", default="e2e_ms", help="record field to plot")
    ap.add_argument("--title", default="Qwen3-30B-A3B / 4xH100")
    args = ap.parse_args()

    recs = json.load(open(args.inp, encoding="utf-8"))
    vals = [r[args.field] for r in recs]
    nreq = [r["num_requests"] for r in recs]
    median = float(np.median(vals))
    p90 = float(np.percentile(vals, 90))
    p99 = float(np.percentile(vals, 99))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # --- Panel 1: overall CDF ---
    x, y = cdf(vals)
    ax1.plot(x, y, drawstyle="steps-post", color="#1f77b4", lw=2)
    for q, c in [(median, "#2ca02c"), (p90, "#ff7f0e"), (p99, "#d62728")]:
        ax1.axvline(q, color=c, ls="--", lw=1, alpha=0.8)
    ax1.set_title(f"CDF of per-program e2e serving latency\n{args.title}  ({len(recs)} programs)")
    ax1.set_xlabel("program e2e serving latency (ms)\nsum of per-request queue + prefill + decode")
    ax1.set_ylabel("cumulative fraction of programs")
    ax1.set_ylim(0, 1.02)
    ax1.grid(True, alpha=0.3)
    ax1.legend([
        f"CDF (n={len(recs)})",
        f"median {median:.0f} ms",
        f"p90 {p90:.0f} ms",
        f"p99 {p99:.0f} ms",
    ], loc="lower right", fontsize=9)

    # --- Panel 2: CDF grouped by number of requests ---
    edges = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 12)]
    groups = {}
    for v, n in zip(vals, nreq):
        groups.setdefault(bucket_label(n, edges), []).append(v)
    # order buckets by their lower edge
    order = sorted(groups, key=lambda k: int(k.split("–")[0].split()[0]))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(order)))
    for lbl, col in zip(order, cmap):
        gx, gy = cdf(groups[lbl])
        ax2.plot(gx, gy, drawstyle="steps-post", lw=2, color=col,
                 label=f"{lbl} (n={len(groups[lbl])}, med {np.median(groups[lbl]):.0f}ms)")
    ax2.set_title(f"CDF grouped by #requests per program\n{args.title}")
    ax2.set_xlabel("program e2e serving latency (ms)")
    ax2.set_ylabel("cumulative fraction of programs")
    ax2.set_ylim(0, 1.02)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")
    print(f"  programs={len(recs)}  median={median:.1f}ms  p90={p90:.1f}ms  p99={p99:.1f}ms")
    print(f"  request-count buckets: " + ", ".join(f"{k}:{len(groups[k])}" for k in order))


if __name__ == "__main__":
    main()
