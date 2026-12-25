"""Correctness tests for the lattice primitives and the ML distinguisher."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ml.lwe_attack import run_experiment  # noqa: E402
from pqc import LWEParams, RegevPKE, RingLWEKEM, RingLWEParams  # noqa: E402


def test_regev_roundtrip():
    pke = RegevPKE(LWEParams.toy(), seed=1)
    pke.keygen()
    message = b"PQC"
    ct = pke.encrypt(message)
    assert pke.decrypt(ct) == message


def test_regev_multiple_messages():
    pke = RegevPKE(LWEParams.toy(), seed=2)
    pke.keygen()
    for msg in [b"\x00", b"\xff", b"lattice", b"ai-era"]:
        assert pke.decrypt(pke.encrypt(msg)) == msg


def test_homomorphic_xor_of_two_ciphertexts():
    pke = RegevPKE(LWEParams.toy(), seed=5)
    pke.keygen()
    a, b = b"\x0f\xa5\x00\xff", b"\xf0\x5a\x3c\xff"
    combined = pke.xor_ciphertexts(pke.encrypt(a), pke.encrypt(b))
    assert pke.decrypt(combined) == bytes(x ^ y for x, y in zip(a, b))


def test_homomorphic_xor_many():
    pke = RegevPKE(LWEParams.toy(), seed=6)
    pke.keygen()
    msgs = [b"\x01\x02", b"\x10\x20", b"\x80\x40", b"\x03\x0c"]
    expected = bytes(
        msgs[0][i] ^ msgs[1][i] ^ msgs[2][i] ^ msgs[3][i] for i in range(2)
    )
    combined = pke.xor_many([pke.encrypt(m) for m in msgs])
    assert pke.decrypt(combined) == expected


def test_homomorphic_xor_length_mismatch():
    import pytest

    pke = RegevPKE(LWEParams.toy(), seed=7)
    pke.keygen()
    with pytest.raises(ValueError):
        pke.xor_ciphertexts(pke.encrypt(b"\x00"), pke.encrypt(b"\x00\x00"))


def test_ringlwe_kem_agreement():
    kem = RingLWEKEM(RingLWEParams.toy(), seed=3)
    kem.keygen()
    ciphertext, shared_enc = kem.encapsulate()
    shared_dec = kem.decapsulate(ciphertext)
    assert shared_enc == shared_dec
    assert len(shared_enc) == 32


def test_ringlwe_kem_many_rounds():
    kem = RingLWEKEM(RingLWEParams.toy(), seed=4)
    kem.keygen()
    agreements = 0
    trials = 30
    for _ in range(trials):
        ct, k_enc = kem.encapsulate()
        if kem.decapsulate(ct) == k_enc:
            agreements += 1
    # Toy params have tiny decryption-failure probability; require all-correct.
    assert agreements == trials


def test_poly_mul_negacyclic():
    from pqc.ringlwe import poly_mul

    q = 3329
    # x * x^(n-1) = x^n = -1 in the negacyclic ring.
    n = 4
    a = np.array([0, 1, 0, 0])  # x
    b = np.array([0, 0, 0, 1])  # x^3
    prod = poly_mul(a, b, q)
    expected = np.array([-1 % q, 0, 0, 0])
    assert np.array_equal(prod, expected)


def test_decision_lwe_no_advantage():
    # A secure-ish dimension should leave the linear distinguisher at chance.
    res = run_experiment(n=64, q=3329, sigma=3.0, num_samples=8000, seed=0)
    assert res["advantage"] < 0.05
