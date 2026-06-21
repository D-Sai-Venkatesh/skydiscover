"""CDF of per-request queue wait (ms), from `sim --dump-waits`.

Two panels: a log-x view (so both the near-zero bulk and the long tail show) and a
linear view zoomed to the body. Marks mean / median / p90 / p99 so you can see how
skewed the wait is.

Usage: python plot_wait_cdf.py --in <waits>.json --out wait_cdf.png --title "..."
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def cdf(v):
    x = np.sort(np.asarray(v, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="wait_cdf.png")
    ap.add_argument("--title", default="per-request queue wait")
    args = ap.parse_args()

    w = np.asarray(json.load(open(args.inp)), dtype=float)
    mean, med = float(w.mean()), float(np.median(w))
    p90, p99 = float(np.percentile(w, 90)), float(np.percentile(w, 99))
    marks = [(med, "#2ca02c", "median %.0f ms" % med),
             (mean, "#9467bd", "mean %.0f ms" % mean),
             (p90, "#ff7f0e", "p90 %.0f ms" % p90),
             (p99, "#d62728", "p99 %.0f ms" % p99)]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.2))

    # log-x (clip near-zero to 0.5ms so log works); shows bulk + tail together
    x, y = cdf(np.clip(w, 0.5, None))
    axL.plot(x, y, drawstyle="steps-post", color="#1f77b4", lw=2, label=f"all requests (n={len(w)})")
    for v, c, lbl in marks:
        axL.axvline(max(v, 0.5), color=c, ls="--", lw=1, alpha=0.85, label=lbl)
    axL.set_xscale("log")
    axL.set_title(f"CDF of per-request queue wait (log x)\n{args.title}")
    axL.set_xlabel("queue wait (ms, log scale)")
    axL.set_ylabel("cumulative fraction of requests")
    axL.set_ylim(0, 1.02)
    axL.grid(True, which="both", alpha=0.3)
    axL.legend(loc="upper left", fontsize=9)

    # linear, zoomed to the body (0..p99) so the shape near the median is visible
    x, y = cdf(w)
    axR.plot(x, y, drawstyle="steps-post", color="#1f77b4", lw=2)
    for v, c, lbl in marks:
        axR.axvline(v, color=c, ls="--", lw=1, alpha=0.85, label=lbl)
    axR.set_xlim(0, p99 * 1.05)
    axR.set_title(f"CDF of per-request queue wait (linear, 0..p99)\n{args.title}")
    axR.set_xlabel("queue wait (ms)")
    axR.set_ylabel("cumulative fraction of requests")
    axR.set_ylim(0, 1.02)
    axR.grid(True, alpha=0.3)
    axR.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")
    print(f"  n={len(w)}  mean={mean:.1f}  median={med:.1f}  p90={p90:.1f}  p99={p99:.1f} ms")
    print(f"  fraction with ~no wait (<1ms): {(w < 1).mean():.1%};  <100ms: {(w < 100).mean():.1%}")


if __name__ == "__main__":
    main()
