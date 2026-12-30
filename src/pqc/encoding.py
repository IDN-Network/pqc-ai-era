"""Toy repetition-code helpers used as a teaching stand-in for HQC.

HQC (Hamming Quasi-Cyclic) is a code-based KEM. Its inner code is not a
simple repetition code, but majority decoding of a repeated bit is the
smallest illustration of "add redundancy, then vote out a few flips".
This module is for research notebooks, not for protecting real data.
"""

from __future__ import annotations

import numpy as np


def repeat_encode(bits: np.ndarray, repeats: int) -> np.ndarray:
    """Repeat each bit ``repeats`` times.

    ``repeats`` must be a positive odd integer so majority decoding has a
    unique winner.
    """
    if repeats <= 0 or repeats % 2 == 0:
        raise ValueError("repeats must be a positive odd integer")
    bits = np.asarray(bits, dtype=np.int64).reshape(-1)
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("bits must be 0 or 1")
    return np.repeat(bits, repeats)


def majority_decode(encoded: np.ndarray, repeats: int) -> np.ndarray:
    """Decode a repetition codeword by per-block majority vote."""
    if repeats <= 0 or repeats % 2 == 0:
        raise ValueError("repeats must be a positive odd integer")
    encoded = np.asarray(encoded, dtype=np.int64).reshape(-1)
    if encoded.size % repeats != 0:
        raise ValueError("encoded length must be a multiple of repeats")
    blocks = encoded.reshape(-1, repeats)
    return (blocks.sum(axis=1) > (repeats // 2)).astype(np.int64)


def flip_indices(encoded: np.ndarray, indices: list[int]) -> np.ndarray:
    """Return a copy of ``encoded`` with the listed bit indices flipped."""
    out = np.asarray(encoded, dtype=np.int64).copy().reshape(-1)
    for index in indices:
        if index < 0 or index >= out.size:
            raise IndexError("flip index out of range")
        out[index] ^= 1
    return out
