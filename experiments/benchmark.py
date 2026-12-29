"""Micro-benchmarks for the lattice primitives.

Run with:  python experiments/benchmark.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pqc import LWEParams, NegacyclicNTT, RegevPKE, RingLWEKEM, RingLWEParams  # noqa: E402


def _time(fn, repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1e3  # ms / op


def bench_regev(repeats: int = 20) -> dict:
    pke = RegevPKE(LWEParams.toy(), seed=0)
    keygen_ms = _time(pke.keygen, repeats)
    pke.keygen()
    msg = b"benchmark"
    enc_ms = _time(lambda: pke.encrypt(msg), repeats)
    ct = pke.encrypt(msg)
    dec_ms = _time(lambda: pke.decrypt(ct), repeats)
    return {"scheme": "Regev-LWE (toy)", "keygen_ms": keygen_ms,
            "encrypt_ms": enc_ms, "decrypt_ms": dec_ms}


def bench_ringlwe(repeats: int = 50) -> dict:
    kem = RingLWEKEM(RingLWEParams.toy(), seed=0)
    keygen_ms = _time(kem.keygen, repeats)
    kem.keygen()
    encaps_ms = _time(kem.encapsulate, repeats)
    ct, _ = kem.encapsulate()
    decaps_ms = _time(lambda: kem.decapsulate(ct), repeats)
    return {"scheme": "Ring-LWE KEM (toy)", "keygen_ms": keygen_ms,
            "encapsulate_ms": encaps_ms, "decapsulate_ms": decaps_ms}


def bench_ntt(repeats: int = 20) -> dict:
    transform = NegacyclicNTT()
    poly = [i % transform.q for i in range(transform.n)]
    forward_ms = _time(lambda: transform.forward(poly), repeats)
    spectrum = transform.forward(poly)
    inverse_ms = _time(lambda: transform.inverse(spectrum), repeats)
    return {"scheme": "Negacyclic NTT", "forward_ms": forward_ms, "inverse_ms": inverse_ms}


def main() -> None:
    for result in (bench_regev(), bench_ringlwe(), bench_ntt()):
        scheme = result.pop("scheme")
        print(f"\n{scheme}")
        for op, ms in result.items():
            print(f"  {op:<16} {ms:8.3f} ms/op")


if __name__ == "__main__":
    main()
