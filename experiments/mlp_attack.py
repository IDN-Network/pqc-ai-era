"""Run the MLP distinguisher against decision-LWE.

Run with:  python experiments/mlp_attack.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ml.mlp import run_mlp_experiment  # noqa: E402


def main() -> None:
    result = run_mlp_experiment()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
