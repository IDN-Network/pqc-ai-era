# HQC notes: code-based KEMs after ML-KEM

Hamming Quasi-Cyclic (HQC) is a code-based key-encapsulation mechanism
selected by NIST as a backup to ML-KEM (FIPS 203). Lattice KEMs remain the
primary migration path; HQC exists so that a future lattice cryptanalysis
breakthrough would not collapse the whole post-quantum portfolio.

## What HQC relies on

HQC is built on the hardness of decoding a random quasi-cyclic linear
code. Public keys look like noisy codewords. Encapsulation hides a
message inside an error vector whose weight is kept small enough for a
concatenated decoder (typically a repetition inner code plus a
Reed–Solomon or Reed–Muller outer code, depending on the parameter set).

Unlike ML-KEM, HQC does not use Module-LWE. A machine-learning
distinguisher trained on decision-LWE therefore says nothing direct about
HQC. The relevant attack surface is decoding, information-set decoding,
and implementation leakage during syndrome computation.

## Why a toy repetition code appears in this repository

`src/pqc/encoding.py` implements majority decoding of a repeated bit. It
is not HQC. It only shows the redundancy idea: if a bit is copied an odd
number of times, a minority of flips can still be voted out. Real HQC
parameter sets use much stronger concatenated codes and carefully chosen
error weights.

## Migration notes

- Keep ML-KEM as the default KEM unless a product has a code-based
  requirement or a diversity requirement.
- If HQC is added, treat it as a second independent assumption, usually
  behind a hybrid combiner of the kind described in `hybrid-kex.md`.
- Side channels remain the practical AI-era risk: timing of the decoder
  and of constant-weight sampling can leak more than the public-key
  mathematics.

## References

- NIST, "HQC: Hamming Quasi-Cyclic" specification drafts.
- Melchor et al., HQC original design papers.
- NIST IR 8545 / later status reports on the additional KEM process.
