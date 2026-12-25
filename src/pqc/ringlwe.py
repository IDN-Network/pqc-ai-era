"""A compact Ring-LWE / Kyber-style CPA-secure KEM (toy).

We work in the negacyclic ring ``R_q = Z_q[x] / (x^n + 1)`` with ``n`` a
power of two. The design mirrors the CPA-secure core of CRYSTALS-Kyber
(ML-KEM, FIPS 203) with module rank ``k = 1`` and schoolbook polynomial
multiplication instead of the NTT, trading speed for readability.

This is a teaching / research reference: it is *not* constant time and
does not implement the Fujisaki-Okamoto transform that gives Kyber its
CCA security. See ``paper/main.md`` for the threat-model discussion.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from . import utils


@dataclass(frozen=True)
class RingLWEParams:
    """Parameters for the Ring-LWE KEM.

    Attributes:
        n:   Ring degree (power of two); also the shared-secret bit length.
        q:   Modulus.
        eta: Centered-binomial parameter for secret/noise sampling.
    """

    n: int = 256
    q: int = 3329
    eta: int = 2

    @staticmethod
    def toy() -> "RingLWEParams":
        """Small, fast parameters for tests and demos (NOT secure)."""
        return RingLWEParams(n=128, q=3329, eta=2)


def poly_mul(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """Multiply two polynomials in ``Z_q[x] / (x^n + 1)``.

    Uses the identity ``x^n = -1`` to fold the degree-``2n`` product back
    down to degree ``< n`` (negacyclic convolution).
    """
    n = a.shape[0]
    full = np.convolve(a, b).astype(np.int64)  # length 2n - 1
    res = full[:n].copy()
    # Fold the high half: degree i+n maps to -1 * degree i (x^n = -1).
    high = full[n:]  # degrees n .. 2n-2, length n-1
    res[: high.shape[0]] -= high
    return res % q


class RingLWEKEM:
    """CPA-secure key-encapsulation mechanism over Ring-LWE."""

    def __init__(self, params: RingLWEParams, seed: int | None = None) -> None:
        self.params = params
        self._rng = utils.get_rng(seed)
        self._a: np.ndarray | None = None
        self._s: np.ndarray | None = None
        self._b: np.ndarray | None = None

    # -- key generation ------------------------------------------------
    def keygen(self) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Return ``((a, b), s)`` where ``b = a*s + e``."""
        p = self.params
        a = utils.sample_uniform((p.n,), p.q, self._rng)
        s = utils.sample_cbd((p.n,), p.eta, self._rng) % p.q
        e = utils.sample_cbd((p.n,), p.eta, self._rng) % p.q
        b = (poly_mul(a, s, p.q) + e) % p.q
        self._a, self._s, self._b = a, s, b
        return (a, b), s

    # -- internal PKE --------------------------------------------------
    def _encrypt(self, msg_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params
        assert self._a is not None and self._b is not None, "call keygen() first"
        r = utils.sample_cbd((p.n,), p.eta, self._rng) % p.q
        e1 = utils.sample_cbd((p.n,), p.eta, self._rng) % p.q
        e2 = utils.sample_cbd((p.n,), p.eta, self._rng) % p.q
        u = (poly_mul(self._a, r, p.q) + e1) % p.q
        encoded = utils.encode_bits_to_msg(msg_bits, p.q)
        v = (poly_mul(self._b, r, p.q) + e2 + encoded) % p.q
        return u, v

    def _decrypt(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        p = self.params
        assert self._s is not None, "secret key missing"
        noisy = (v - poly_mul(u, self._s, p.q)) % p.q
        return utils.decode_msg_to_bits(noisy, p.q)

    # -- KEM API -------------------------------------------------------
    def encapsulate(self) -> tuple[tuple[np.ndarray, np.ndarray], bytes]:
        """Generate a ciphertext and the matching shared secret."""
        p = self.params
        msg_bits = self._rng.integers(0, 2, size=p.n, dtype=np.int64)
        u, v = self._encrypt(msg_bits)
        shared = self._kdf(msg_bits)
        return (u, v), shared

    def decapsulate(self, ciphertext: tuple[np.ndarray, np.ndarray]) -> bytes:
        """Recover the shared secret from a ciphertext."""
        u, v = ciphertext
        msg_bits = self._decrypt(u, v)
        return self._kdf(msg_bits)

    @staticmethod
    def _kdf(msg_bits: np.ndarray) -> bytes:
        """Derive a 256-bit shared secret from the recovered message."""
        payload = utils.bits_to_bytes(
            np.resize(msg_bits, ((msg_bits.size + 7) // 8) * 8)
        )
        return hashlib.sha256(payload).digest()
