"""Noise budget of homomorphic XOR on Regev LWE ciphertexts.

Adding ciphertexts is free, but the noise terms accumulate. This experiment
XORs ``k`` independent ciphertexts and measures how often the result still
decrypts correctly. The collapse point is the empirical noise budget, which
is the reason FHE schemes need *bootstrapping* (see paper/frontier-survey.md,
Section 3.2).

Run with:  python experiments/homomorphic_noise_budget.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pqc import LWEParams, RegevPKE  # noqa: E402


def run(k_values=(1, 2, 4, 8, 16, 32, 64), trials: int = 20, msg_len: int = 16) -> list[dict]:
    rng = np.random.default_rng(0)
    results = []
    for k in k_values:
        pke = RegevPKE(LWEParams.toy(), seed=int(rng.integers(1 << 31)))
        pke.keygen()
        ok = 0
        for _ in range(trials):
            msgs = [bytes(rng.integers(0, 256, size=msg_len, dtype=np.uint8)) for _ in range(k)]
            expected = bytes(
                np.bitwise_xor.reduce(np.array([list(m) for m in msgs], dtype=np.uint8), axis=0)
            )
            combined = pke.xor_many([pke.encrypt(m) for m in msgs])
            ok += pke.decrypt(combined) == expected
        results.append({"k": k, "success_rate": ok / trials})
    return results


def main() -> None:
    print(f"{'k (ciphertexts XORed)':>22} {'success rate':>14}")
    for row in run():
        print(f"{row['k']:>22} {row['success_rate']:>14.2f}")


if __name__ == "__main__":
    main()
