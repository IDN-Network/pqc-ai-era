"""Sampling, rounding and encoding helpers for lattice primitives."""

from __future__ import annotations

import numpy as np

# A single module-level RNG keeps the examples reproducible while still
# allowing callers to inject their own generator for experiments.
_DEFAULT_RNG = np.random.default_rng()


def get_rng(seed: int | None = None) -> np.random.Generator:
    """Return a NumPy ``Generator``; deterministic when ``seed`` is given."""
    if seed is None:
        return _DEFAULT_RNG
    return np.random.default_rng(seed)


def sample_uniform(shape, q: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform samples in ``Z_q`` with the given ``shape``."""
    return rng.integers(0, q, size=shape, dtype=np.int64)


def sample_cbd(shape, eta: int, rng: np.random.Generator) -> np.ndarray:
    """Centered binomial distribution with parameter ``eta``.

    A draw is ``sum(a_i) - sum(b_i)`` for ``eta`` fair coin pairs, giving
    a small, symmetric noise term in ``[-eta, eta]``. This is the noise
    distribution used by Kyber and friends.
    """
    a = rng.integers(0, 2, size=(*np.atleast_1d(shape), eta), dtype=np.int64)
    b = rng.integers(0, 2, size=(*np.atleast_1d(shape), eta), dtype=np.int64)
    return (a.sum(axis=-1) - b.sum(axis=-1)).reshape(shape)


def sample_gaussian_int(shape, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Discrete-ish Gaussian noise by rounding a continuous Gaussian."""
    return np.rint(rng.normal(0.0, sigma, size=shape)).astype(np.int64)


def center_mod(x: np.ndarray, q: int) -> np.ndarray:
    """Map residues into the centered range ``(-q/2, q/2]``."""
    x = np.mod(x, q)
    return np.where(x > q // 2, x - q, x)


def encode_bits_to_msg(bits: np.ndarray, q: int) -> np.ndarray:
    """Encode bits in ``{0, 1}`` to ``{0, round(q/2)}`` for LWE messages."""
    return (bits.astype(np.int64) * (q // 2)) % q


def decode_msg_to_bits(vals: np.ndarray, q: int) -> np.ndarray:
    """Inverse of :func:`encode_bits_to_msg`: threshold around ``q/4``."""
    centered = np.abs(center_mod(vals, q))
    return (centered > q // 4).astype(np.int64)


def bytes_to_bits(data: bytes) -> np.ndarray:
    """Little-endian-per-byte expansion of ``data`` into a bit array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr, bitorder="little").astype(np.int64)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Inverse of :func:`bytes_to_bits`; length must be a multiple of 8."""
    packed = np.packbits(bits.astype(np.uint8), bitorder="little")
    return packed.tobytes()


def constant_time_equal(left: bytes, right: bytes) -> bool:
    """Compare two byte strings without leaking the first differing index.

    Length mismatches return False immediately because the lengths are not
    treated as secret. Equal-length inputs are scanned in full.
    """
    if len(left) != len(right):
        return False
    diff = 0
    for a, b in zip(left, right):
        diff |= a ^ b
    return diff == 0
