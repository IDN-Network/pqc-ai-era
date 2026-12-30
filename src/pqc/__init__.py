"""Post-quantum cryptography building blocks (lattice-based).

This package provides compact, readable reference implementations of
lattice-based primitives used as running examples in the accompanying
paper ``paper/main.md``:

* :mod:`pqc.lwe`     - Regev LWE public-key encryption (plain LWE).
* :mod:`pqc.ringlwe` - A Ring-LWE / Kyber-style CPA-secure KEM (toy).
* :mod:`pqc.ntt`     - Negacyclic NTT prototype for polynomial products.
* :mod:`pqc.compress` - ML-KEM style coefficient compression maps.
* :mod:`pqc.encoding` - Toy repetition-code helpers used as an HQC teaching aid.
* :mod:`pqc.utils`   - Sampling, rounding and encoding helpers.

The goal is clarity and testability for research, not production use or
constant-time / side-channel resistance.
"""

from .compress import compress, decompress
from .encoding import majority_decode, repeat_encode
from .hybrid import combine_secrets
from .lwe import LWEParams, RegevPKE
from .ntt import NegacyclicNTT
from .ringlwe import RingLWEParams, RingLWEKEM

__all__ = [
    "LWEParams",
    "RegevPKE",
    "RingLWEParams",
    "RingLWEKEM",
    "combine_secrets",
    "NegacyclicNTT",
    "compress",
    "decompress",
    "repeat_encode",
    "majority_decode",
]

__version__ = "0.1.0"
