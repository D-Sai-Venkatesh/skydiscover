"""Evaluator for circle_packing_go (Go port of circle_packing).

Builds the candidate .go file with `go build`, runs the binary, parses the
JSON output (centers, radii, sum_radii), validates the packing in Python,
and returns the same metrics shape as the Python circle_packing benchmark.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
import traceback

import numpy as np

# Mirrors circle_packing/evaluator.py constants
TARGET_VALUE = 2.635  # AlphaEvolve result for n=26
EXPECTED_N = 26

# go.mod that ships with the candidate when building.
_GO_MOD = "module circle_packing_go\n\ngo 1.22\n"


def validate_packing(centers, radii):
    """Validate that circles don't overlap and lie inside the unit square.

    Mirrors circle_packing/evaluator.py:validate_packing exactly so the
    correctness criterion is identical between the Python and Go benchmarks.
    """
    n = centers.shape[0]

    if np.isnan(centers).any():
        print("NaN values detected in circle centers")
        return False
    if np.isnan(radii).any():
        print("NaN values detected in circle radii")
        return False

    for i in range(n):
        if radii[i] < 0:
            print(f"Circle {i} has negative radius {radii[i]}")
            return False
        if np.isnan(radii[i]):
            print(f"Circle {i} has nan radius")
            return False

    for i in range(n):
        x, y = centers[i]
        r = radii[i]
        if x - r < -1e-6 or x + r > 1 + 1e-6 or y - r < -1e-6 or y + r > 1 + 1e-6:
            print(f"Circle {i} at ({x}, {y}) with radius {r} is outside the unit square")
            return False

    for i in range(n):
        for j in range(i + 1, n):
            dist = np.sqrt(np.sum((centers[i] - centers[j]) ** 2))
            if dist < radii[i] + radii[j] - 1e-6:
                print(f"Circles {i} and {j} overlap: dist={dist}, r1+r2={radii[i]+radii[j]}")
                return False

    return True


def _build_and_run(program_path, build_timeout=60, run_timeout=30):
    """Compile the candidate Go file and run the resulting binary.

    Returns (centers ndarray, radii ndarray, reported_sum) on success.
    Raises RuntimeError with a readable message on compile or run failure.
    """
    workdir = tempfile.mkdtemp(prefix="cp_go_")
    try:
        shutil.copy(program_path, os.path.join(workdir, "main.go"))
        with open(os.path.join(workdir, "go.mod"), "w") as f:
            f.write(_GO_MOD)

        binary_path = os.path.join(workdir, "candidate")
        build = subprocess.run(
            ["go", "build", "-o", binary_path, "."],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=build_timeout,
        )
        if build.returncode != 0:
            raise RuntimeError(f"go build failed:\n{build.stderr or build.stdout}")

        run = subprocess.run(
            [binary_path],
            capture_output=True,
            text=True,
            timeout=run_timeout,
        )
        if run.returncode != 0:
            raise RuntimeError(
                f"binary exited {run.returncode}; stderr=\n{run.stderr}"
            )

        try:
            data = json.loads(run.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"binary did not emit valid JSON: {e}\nstdout was:\n{run.stdout[:500]}"
            )

        for key in ("centers", "radii", "sum_radii"):
            if key not in data:
                raise RuntimeError(f"missing key {key!r} in JSON output")

        centers = np.asarray(data["centers"], dtype=float)
        radii = np.asarray(data["radii"], dtype=float)
        return centers, radii, float(data["sum_radii"])
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _zero_metrics(eval_time=0.0, error=None):
    out = {
        "sum_radii": 0.0,
        "target_ratio": 0.0,
        "validity": 0.0,
        "eval_time": float(eval_time),
        "combined_score": 0.0,
    }
    if error is not None:
        out["error"] = error
    return out


def evaluate(program_path):
    """Evaluate one Go candidate and return circle-packing metrics."""
    start = time.time()
    try:
        centers, radii, reported_sum = _build_and_run(program_path)
    except subprocess.TimeoutExpired as e:
        print(f"Timeout: {e}")
        return _zero_metrics(eval_time=time.time() - start, error="timeout")
    except RuntimeError as e:
        print(f"Build/run failure: {e}")
        return _zero_metrics(eval_time=time.time() - start, error=str(e)[:200])
    except Exception as e:  # noqa: BLE001 — keep the outer harness alive
        print(f"Unexpected evaluator failure: {e}")
        traceback.print_exc()
        return _zero_metrics(eval_time=time.time() - start, error=str(e)[:200])

    eval_time = time.time() - start

    if np.isnan(centers).any() or np.isnan(radii).any():
        print("NaN values detected in solution")
        return _zero_metrics(eval_time=eval_time, error="nan")

    shape_valid = centers.shape == (EXPECTED_N, 2) and radii.shape == (EXPECTED_N,)
    if not shape_valid:
        print(
            f"Invalid shapes: centers={centers.shape}, radii={radii.shape}, "
            f"expected ({EXPECTED_N}, 2) and ({EXPECTED_N},)"
        )
        return _zero_metrics(eval_time=eval_time, error="bad_shape")

    valid = validate_packing(centers, radii)
    sum_radii = float(np.sum(radii)) if valid else 0.0

    if abs(sum_radii - reported_sum) > 1e-6 and valid:
        print(f"Warning: reported sum {reported_sum} != computed sum {sum_radii}")

    target_ratio = sum_radii / TARGET_VALUE if valid else 0.0
    validity = 1.0 if valid else 0.0
    combined_score = target_ratio * validity

    print(
        f"Evaluation: valid={valid}, sum_radii={sum_radii:.6f}, "
        f"target={TARGET_VALUE}, ratio={target_ratio:.6f}, time={eval_time:.2f}s"
    )

    return {
        "sum_radii": float(sum_radii),
        "target_ratio": float(target_ratio),
        "validity": float(validity),
        "eval_time": float(eval_time),
        "combined_score": float(combined_score),
    }


def evaluate_stage1(program_path):
    """First-stage cascade evaluation. Same single-run shape as full eval."""
    return evaluate(program_path)


def evaluate_stage2(program_path):
    """Second-stage cascade evaluation."""
    return evaluate(program_path)
