# ML-DSA Notes: Signatures After the Lattice Transition

This note complements `paper/main.md` and `paper/frontier-survey.md`. It
records the role of ML-DSA (FIPS 204, derived from CRYSTALS-Dilithium) in
the post-quantum migration and how it relates to the lattice experiments
in this repository. It is study material, not a signature implementation.

## What ML-DSA is for

ML-KEM agrees on a shared secret. ML-DSA authenticates messages. After a
cryptographically relevant quantum computer exists, RSA and ECDSA
signatures become forgeable, so software updates, TLS certificates and
on-chain account keys need a replacement. NIST published FIPS 204 in
August 2024 together with ML-KEM and SLH-DSA.

ML-DSA has three parameter sets (ML-DSA-44, ML-DSA-65, ML-DSA-87). Larger
sets raise the Module-LWE / Module-SIS security level at the cost of
larger public keys and signatures. Signatures are kilobytes rather than
the 64 bytes of Ed25519, which matters for bandwidth-constrained systems
and for blockchains that pay per byte of calldata.

## Design sketch

The scheme is a Fiat-Shamir with aborts construction over module lattices:

1. **Key generation.** Sample a public matrix `A` and short secret vectors
   `(s1, s2)`. Publish `t = A s1 + s2` together with a seed that expands `A`.
2. **Signing.** Sample a short masking vector `y`, compute `w = A y`, hash
   the message with a commitment derived from `w` to obtain a challenge
   `c`, and form `z = y + c s1`. Restart if `z` or the low bits of `w`
   would leak information about the secret (the "abort").
3. **Verification.** Recompute a commitment from `A`, `z`, `c` and `t`,
   and accept only if the challenge hash matches and `z` is short.

Security relies on Module-LWE for the public key and Module-SIS for
unforgeability. Those are the same families of assumptions studied by the
LWE distinguisher in `src/ml`.

## Why this repository does not ship a toy signer

A readable Dilithium-style signer needs rejection sampling, hint packing,
SHAKE expanders and constant-time comparisons. A half-finished version
would be easy to misuse and hard to test against FIPS 204 known-answer
vectors. The implementation track therefore stays with KEMs, NTT
arithmetic, compression maps (`src/pqc/compress.py`) and ML distinguishers.

## AI-era observations

- Learning-based attacks on ML-DSA target **implementations**: nonce reuse,
  leaky rejection sampling, and side channels on the NTT, not the Module-SIS
  problem itself.
- Larger signatures interact badly with systems that were sized for ECDSA.
  Migration plans need updated size limits, fee models and certificate
  chain budgets.
- Hybrid certificates (classical plus ML-DSA) are the conservative path
  during the transition, analogous to hybrid KEMs.

## References

- NIST, FIPS 204, Module-Lattice-Based Digital Signature Standard, 2024.
- Ducas, Kiltz, Lepoint, Lyubashevsky, Schwabe, Seiler, Stehle.
  CRYSTALS-Dilithium: A Lattice-Based Digital Signature Scheme.
- NIST, FIPS 203, Module-Lattice-Based Key-Encapsulation Mechanism, 2024.
