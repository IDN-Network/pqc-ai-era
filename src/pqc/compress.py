"""Coefficient compression and decompression as used by ML-KEM.

FIPS 203 reduces ciphertext size by rounding each coefficient from
``Z_q`` onto a ``d``-bit integer and later lifting it back. The maps are
lossy: decompress(compress(x)) is close to x, not necessarily equal.
This module implements the integer versions of those maps so the rounding
behaviour can be inspected without a full KEM.

Reference: NIST FIPS 203, Section 4.2.1.
"""

from __future__ import annotations


def compress(value: int, bits: int, q: int) -> int:
    """Return ``Compress_d(value)`` for modulus ``q``.

    Args:
        value: Coefficient, reduced modulo ``q`` internally.
        bits: Target width ``d``, with ``1 <= d < 12`` for ML-KEM-like ``q``.
        q: Odd prime modulus.
    """
    if bits <= 0 or bits >= 16:
        raise ValueError("bits must be in 1..15")
    if q <= 2:
        raise ValueError("q must be greater than 2")
    x = int(value) % q
    # round((2^d / q) * x) mod 2^d, computed with integer arithmetic.
    rounded = ((x << bits) + q // 2) // q
    return rounded & ((1 << bits) - 1)


def decompress(value: int, bits: int, q: int) -> int:
    """Return ``Decompress_d(value)`` for modulus ``q``."""
    if bits <= 0 or bits >= 16:
        raise ValueError("bits must be in 1..15")
    if q <= 2:
        raise ValueError("q must be greater than 2")
    y = int(value) & ((1 << bits) - 1)
    return (q * y + (1 << (bits - 1))) >> bits


def compress_poly(poly: list[int], bits: int, q: int) -> list[int]:
    """Compress every coefficient of ``poly``."""
    return [compress(c, bits, q) for c in poly]


def decompress_poly(poly: list[int], bits: int, q: int) -> list[int]:
    """Decompress every coefficient of ``poly``."""
    return [decompress(c, bits, q) for c in poly]


def max_compression_error(bits: int, q: int) -> int:
    """Return the largest absolute error of decompress(compress(x)) over Z_q.

    The theoretical bound is ``ceil(q / 2^{d+1})``. This helper measures it
    exhaustively and is intended for small educational moduli.
    """
    worst = 0
    for x in range(q):
        recovered = decompress(compress(x, bits, q), bits, q)
        diff = abs(recovered - x)
        diff = min(diff, q - diff)
        if diff > worst:
            worst = diff
    return worst
