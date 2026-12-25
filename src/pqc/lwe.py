"""Regev (2005) LWE public-key encryption.

This is the canonical plain-LWE scheme. Security reduces to the decision
Learning-With-Errors problem, which is believed hard for both classical
and quantum adversaries -- the reason it anchors the post-quantum
transition discussed in the paper.

Reference: O. Regev, "On lattices, learning with errors, random linear
codes, and cryptography", STOC 2005 / JACM 2009.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import utils


@dataclass(frozen=True)
class LWEParams:
    """Parameters for the Regev scheme.

    Attributes:
        n:     Lattice dimension / secret length (the security parameter).
        m:     Number of LWE samples in the public key (``>= 2 n log q``).
        q:     Prime-ish modulus.
        sigma: Standard deviation of the discrete Gaussian noise.
    """

    n: int = 256
    m: int = 640
    q: int = 4093
    sigma: float = 3.2

    @staticmethod
    def toy() -> "LWEParams":
        """Small, fast parameters for tests and demos (NOT secure)."""
        return LWEParams(n=64, m=160, q=3329, sigma=2.0)


class RegevPKE:
    """Bit-wise Regev LWE public-key encryption."""

    def __init__(self, params: LWEParams, seed: int | None = None) -> None:
        self.params = params
        self._rng = utils.get_rng(seed)
        self._sk: np.ndarray | None = None
        self._pk: tuple[np.ndarray, np.ndarray] | None = None

    # -- key generation ------------------------------------------------
    def keygen(self) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Generate ``(public_key, secret_key)``.

        ``A in Z_q^{m x n}``, ``s in Z_q^n``, ``b = A s + e (mod q)``.
        Public key is ``(A, b)``; secret key is ``s``.
        """
        p = self.params
        A = utils.sample_uniform((p.m, p.n), p.q, self._rng)
        s = utils.sample_uniform((p.n,), p.q, self._rng)
        e = utils.sample_gaussian_int((p.m,), p.sigma, self._rng)
        b = (A @ s + e) % p.q
        self._sk = s
        self._pk = (A, b)
        return self._pk, self._sk

    # -- single-bit primitives ----------------------------------------
    def _encrypt_bit(self, bit: int) -> tuple[np.ndarray, int]:
        p = self.params
        assert self._pk is not None, "call keygen() first"
        A, b = self._pk
        # Random subset-sum selector r in {0,1}^m.
        r = self._rng.integers(0, 2, size=p.m, dtype=np.int64)
        u = (r @ A) % p.q
        v = int((r @ b + bit * (p.q // 2)) % p.q)
        return u, v

    def _decrypt_bit(self, u: np.ndarray, v: int) -> int:
        p = self.params
        assert self._sk is not None, "secret key missing"
        dec = (v - u @ self._sk) % p.q
        return int(utils.decode_msg_to_bits(np.array(dec), p.q))

    # -- byte-oriented API --------------------------------------------
    def encrypt(self, message: bytes) -> list[tuple[np.ndarray, int]]:
        """Encrypt ``message`` bit by bit, returning a list of ciphertexts."""
        bits = utils.bytes_to_bits(message)
        return [self._encrypt_bit(int(b)) for b in bits]

    def decrypt(self, ciphertext: list[tuple[np.ndarray, int]]) -> bytes:
        """Decrypt a list of per-bit ciphertexts back into bytes."""
        bits = np.array([self._decrypt_bit(u, v) for (u, v) in ciphertext])
        return utils.bits_to_bytes(bits)
