"""Demonstrate majority decoding of a toy repetition code.

Run with:  python experiments/hqc_encoding.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pqc.encoding import flip_indices, majority_decode, repeat_encode  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=16, dtype=np.int64)
    repeats = 5
    encoded = repeat_encode(bits, repeats)
    noisy = flip_indices(encoded, [0, 6, 17])
    decoded = majority_decode(noisy, repeats)
    recovered = int(np.array_equal(bits, decoded))
    print(f"message bits     : {bits.tolist()}")
    print(f"repeats          : {repeats}")
    print(f"flipped indices  : [0, 6, 17]")
    print(f"recovered        : {bool(recovered)}")


if __name__ == "__main__":
    main()
