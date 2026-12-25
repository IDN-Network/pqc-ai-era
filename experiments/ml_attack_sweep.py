"""Sweep the ML distinguisher across lattice dimensions.

This reproduces Table 1 / Figure 1 of the paper: the distinguishing
advantage of a learned model collapses toward zero as the dimension ``n``
grows, illustrating why decision-LWE resists ML-style attacks.

Run with:  python experiments/ml_attack_sweep.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ml.lwe_attack import run_experiment  # noqa: E402


def main() -> None:
    rows = []
    print(f"{'n':>5} {'sigma':>6} {'train_acc':>10} {'test_acc':>9} {'advantage':>10}")
    for n in (2, 4, 8, 16, 32, 64, 128):
        res = run_experiment(n=n, q=3329, sigma=3.0, num_samples=16000, seed=0)
        rows.append(res)
        print(
            f"{res['n']:>5} {res['sigma']:>6.1f} "
            f"{res['train_accuracy']:>10.3f} {res['test_accuracy']:>9.3f} "
            f"{res['advantage']:>10.3f}"
        )

    out_path = os.path.join(os.path.dirname(__file__), "ml_attack_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
