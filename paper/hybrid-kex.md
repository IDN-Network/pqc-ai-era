# Hybrid Key Exchange Notes

During the post-quantum migration, deployments rarely switch from a classical
handshake to a post-quantum handshake in a single step. A hybrid key exchange
runs both and derives the session key from the two shared secrets together.

## Why hybrid

- A classical secret (for example X25519) protects traffic if the lattice
  assumption behind ML-KEM later turns out to be weaker than expected.
- A post-quantum secret protects stored ciphertext against "harvest now,
  decrypt later" once a cryptographically relevant quantum computer exists.
- The combined key is intended to remain secret if either input remains secret.

## Combiner

The research helper in `src/pqc/hybrid.py` uses the concatenation-and-hash
construction:

```
K = SHA-256(k_classic || k_pq || context)
```

with a domain-separation label so that secrets produced for one protocol are
not reused as keys for another.

## Scope

This note and the helper are study material. They do not implement X25519,
ML-KEM, or a TLS handshake, and they are not a substitute for a reviewed
hybrid construction such as `X25519MLKEM768`.
