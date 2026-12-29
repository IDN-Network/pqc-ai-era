"""Hybrid key combiner for classical and post-quantum shared secrets.

A widely used construction for the post-quantum transition is to combine a
classical key-exchange secret with a post-quantum one:

    K = SHA-256(k_classic || k_pq || context)

The combiner stays secure as long as at least one of the two inputs remains
secret, which is why hybrid handshakes such as X25519MLKEM768 are deployed
during migration. This module implements only the combiner. It does not
implement X25519 or ML-KEM.
"""

from __future__ import annotations

import hashlib


def combine_secrets(
    classical_secret: bytes,
    pq_secret: bytes,
    context: bytes = b"IDN-HYBRID-KEM-v1",
) -> bytes:
    """Return a 32-byte hybrid secret derived from both inputs.

    Args:
        classical_secret: Output of a classical key exchange.
        pq_secret: Output of a post-quantum KEM.
        context: Domain-separation label mixed into the hash.

    Returns:
        A 32-byte digest.

    Raises:
        ValueError: If either secret is empty.
    """
    if not classical_secret or not pq_secret:
        raise ValueError("both classical and post-quantum secrets are required")
    if len(classical_secret) < 16 or len(pq_secret) < 16:
        raise ValueError("each hybrid secret must be at least 16 bytes")
    digest = hashlib.sha256()
    digest.update(classical_secret)
    digest.update(pq_secret)
    digest.update(context)
    return digest.digest()
