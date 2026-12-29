# Post-Quantum Cryptography in the AI Era: Lattice Assumptions Under Learning-Based Cryptanalysis

**A research-and-implementation study**

---

## Abstract

The simultaneous maturation of large-scale quantum computing and modern
machine learning (ML) reshapes the threat model for deployed
cryptography. Shor's algorithm renders RSA and elliptic-curve systems
insecure against a cryptographically relevant quantum computer, while
data-driven ML raises the separate question of whether learned models can
shortcut the hard problems underlying *post-quantum* schemes. This paper
(i) surveys the lattice assumptions that anchor NIST's standardized
post-quantum algorithms, (ii) gives compact reference implementations of
Regev LWE encryption and a Kyber-style Ring-LWE KEM, and (iii) reports an
empirical study in which learning-based distinguishers are trained
against the decision-LWE problem. Our experiments show that a learned
distinguisher's advantage stays statistically indistinguishable from zero
across dimensions, consistent with the conjectured hardness of LWE, and we discuss
where ML *does* constitute a real threat: implementation side channels
rather than the mathematics. All claims are reproducible with the code in
this repository.

**Keywords:** post-quantum cryptography, learning with errors, lattice
cryptography, machine learning cryptanalysis, ML-KEM.

---

## 1. Introduction

Public-key cryptography currently deployed on the Internet relies on the
hardness of integer factorization and the discrete logarithm problem.
Shor's quantum algorithm solves both in polynomial time [Shor1997], so a
sufficiently large fault-tolerant quantum computer would break TLS key
exchange, code signing, and most digital-signature infrastructure. In
response, NIST ran a multi-year standardization process that in 2024
produced the first post-quantum standards: ML-KEM (FIPS 203, derived from
CRYSTALS-Kyber), ML-DSA (FIPS 204, Dilithium), and SLH-DSA (FIPS 205,
SPHINCS+) [NIST2024].

The "AI era" introduces a second, independent question. Machine learning
has repeatedly found structure that humans missed, including in
cryptographic settings: neural distinguishers improved differential
cryptanalysis of the block cipher Speck [Gohr2019], and ML has been used
to automate power-analysis side-channel attacks [Maghrebi2016]. It is
therefore natural to ask: **can learning-based methods weaken the lattice
assumptions on which post-quantum security now rests?**

This paper takes a research-plus-implementation stance on that question.
We contribute:

1. A concise account of the Learning With Errors (LWE) and Ring-LWE
   assumptions and how they map onto standardized schemes (Section 2).
2. Readable, tested reference implementations of Regev's LWE public-key
   encryption and a Kyber-style Ring-LWE KEM (Section 3, `src/pqc`).
3. An empirical ML-cryptanalysis study of decision-LWE, including a
   dimension sweep showing the distinguishing advantage stays at the
   noise floor (Section 4, `src/ml`).
4. A threat-model discussion separating the *mathematical* hardness of
   lattices (robust to ML) from *implementation* weaknesses (where ML is
   a genuine and growing threat) (Section 5).

---

## 2. Background

### 2.1 The Learning With Errors problem

Let `q` be a modulus, `n` the dimension, and `chi` a narrow error
distribution over `Z_q` (typically a discrete Gaussian or centered
binomial). Fix a secret `s` in `Z_q^n`. An LWE sample is

```
(a, b) = (a, <a, s> + e mod q),   a <- U(Z_q^n),  e <- chi.
```

- **Search-LWE:** given many samples, recover `s`.
- **Decision-LWE:** given a sample, decide whether it is of the above
  form or drawn uniformly from `Z_q^{n+1}`.

Regev proved a quantum reduction from worst-case lattice problems
(GapSVP, SIVP) to average-case LWE [Regev2009], which is why LWE is
believed hard even for quantum adversaries. The best known attacks
(lattice reduction via BKZ, and the "primal"/"dual" embeddings) run in
time exponential in `n` for the parameter regimes used by standards
[APS2015].

### 2.2 Ring- and Module-LWE

Plain LWE has large keys (`O(n^2)` field elements). Structured variants
work in a polynomial ring `R_q = Z_q[x]/(x^n + 1)`, replacing the random
matrix by a single random ring element and shrinking keys to `O(n)`.
Ring-LWE [LPR2013] and its Module-LWE generalization are the basis of
ML-KEM/Kyber. The added algebraic structure has not, to date, yielded
attacks better than those against plain LWE for the standardized
parameters, though it motivates ongoing scrutiny.

### 2.3 Why machine learning might help -- and the prior record

ML excels at detecting statistical structure. Gohr's neural distinguisher
against round-reduced Speck [Gohr2019] showed that a network can learn a
better-than-classical distinguisher for a symmetric primitive, and later
work extended the idea. For lattices, the most direct line of work is
SALSA and its successors [Wenger2022], which use transformers to attack
LWE with *very sparse or small* secrets; these do not threaten standard
dense-secret parameters but sharpened the community's attention on
ML-for-lattices. Our experiments below complement that literature with a
simple, fully reproducible distinguisher baseline.

---

## 3. Reference Implementations

The `src/pqc` package implements two primitives, prioritizing clarity and
testability over speed or constant-time behavior.

### 3.1 Regev LWE public-key encryption (`pqc.lwe`)

- **KeyGen:** sample `A <- Z_q^{m x n}`, `s <- Z_q^n`, `e <- chi^m`; set
  `b = A s + e`. Public key `(A, b)`, secret key `s`.
- **Encrypt(bit):** pick `r <- {0,1}^m`; output `u = r^T A`,
  `v = r^T b + bit * floor(q/2)`.
- **Decrypt:** compute `v - u s mod q`; decode to `0` if close to `0`, to
  `1` if close to `q/2`.

Messages are encrypted bit by bit (`encrypt`/`decrypt` operate on
`bytes`). Correctness holds as long as the accumulated noise stays below
`q/4`.

### 3.2 Ring-LWE KEM (`pqc.ringlwe`)

A Kyber-style CPA-secure key-encapsulation mechanism with module rank
`k = 1` and schoolbook negacyclic multiplication in `Z_q[x]/(x^n+1)`:

- **KeyGen:** `a <- R_q`, `s, e <- CBD_eta`; `b = a*s + e`.
- **Encapsulate:** sample a random message `m in {0,1}^n`, encrypt it
  (`u = a*r + e_1`, `v = b*r + e_2 + encode(m)`), derive the shared
  secret `K = SHA256(m)`.
- **Decapsulate:** recover `m` from `v - u*s`, recompute `K`.

This omits the Fujisaki-Okamoto transform, so it targets CPA (not CCA)
security and is intended for study, not deployment.

---

## 4. ML Cryptanalysis of Decision-LWE

### 4.1 Setup

We cast decision-LWE as supervised binary classification. Each example is
a feature vector `[a_1, ..., a_n, b]` rescaled to `[-1, 1]`; label `1`
marks genuine LWE samples and label `0` marks uniform samples (see
`src/ml/lwe_attack.py`). We train a logistic-regression distinguisher by
batch gradient descent and measure the held-out **advantage**
`|test_accuracy - 0.5|`. An advantage bounded away from `0` would
constitute an empirical break; an advantage near `0` is consistent with
hardness.

A linear model is deliberately chosen as the *baseline* attacker: if any
affine function of a single sample leaked the label, LWE would be trivially
broken. Stronger attackers (MLPs, transformers) are relevant mainly in the
small-secret regime studied by SALSA [Wenger2022] and are out of scope for
this baseline.

### 4.2 Dimension sweep

`experiments/ml_attack_sweep.py` trains the distinguisher for
`n in {2, 4, 8, 16, 32, 64, 128}` with `q = 3329`, `sigma = 3.0`, and
16,000 samples. A representative run (seed `0`) gives:

| `n`   | train accuracy | test accuracy | advantage |
|-------|----------------|---------------|-----------|
| 2     | 0.510          | 0.502         | 0.002     |
| 4     | 0.503          | 0.507         | 0.007     |
| 8     | 0.518          | 0.495         | 0.005     |
| 16    | 0.515          | 0.494         | 0.006     |
| 32    | 0.521          | 0.514         | 0.014     |
| 64    | 0.535          | 0.498         | 0.002     |
| 128   | 0.543          | 0.508         | 0.008     |

Two effects stand out. First, the held-out advantage sits within noise of
`0` at every dimension: a single-sample affine distinguisher extracts no
usable signal, because each `b = <a, s> + e` is marginally (near-)uniform
over `Z_q` once `a` is random. Second, the small but growing gap between
*train* and *test* accuracy as `n` rises is pure overfitting — the model
memorizes training noise in a higher-dimensional feature space yet still
generalizes at chance. The unit test `test_decision_lwe_no_advantage`
asserts test advantage `< 0.05` at `n = 64`.

### 4.3 Interpretation

A near-zero advantage across all dimensions is exactly what the LWE
hardness conjecture predicts for a weak attacker: additive noise `e` over a
uniform inner product leaves each sample marginally (near-)uniform, so no
low-complexity per-sample statistic separates the classes. This does
**not** prove LWE is hard -- no such proof exists -- but it shows that
off-the-shelf learning gives no free lunch against properly parameterized
instances, matching the broader literature. Meaningful ML attacks in the
SALSA line instead exploit *many correlated samples* and *structured
secrets*, neither of which is present here.

---

## 5. Where AI Is Actually a Threat

The takeaway is not that ML is irrelevant to post-quantum security, but
that the risk lives at a different layer:

- **Implementation side channels.** ML-driven power/EM analysis and
  profiled template attacks are highly effective against naive
  implementations of Kyber and Dilithium [Maghrebi2016]. Constant-time
  code, masking, and shuffling remain essential.
- **Small/structured secrets.** Transformer-based attacks (SALSA and
  successors) threaten sparse- or small-secret LWE, underscoring the
  importance of standardized parameter choices [Wenger2022].
- **Protocol and migration errors.** "Harvest now, decrypt later" makes
  today's captured traffic a future liability; hybrid classical+PQ key
  exchange and crypto-agility are the practical mitigations.

AI is therefore best viewed as an *amplifier of implementation mistakes*
and an *automation tool for existing attack classes*, not as a solvent for
the underlying lattice mathematics.

---

## 6. Reproducibility

```bash
pip install -r requirements.txt
pytest -q                               # correctness of all primitives
python experiments/benchmark.py         # timing micro-benchmarks
python experiments/ml_attack_sweep.py   # decision-LWE advantage vs. n
python experiments/mlp_attack.py        # MLP distinguisher baseline
```

Related notes: `paper/hybrid-kex.md` (hybrid combiners), `paper/ml-dsa.md`
(signature migration) and the compression maps in `src/pqc/compress.py`.

All randomness is seeded; see `src/pqc/utils.get_rng`.

---

## 7. Conclusion

We surveyed the lattice foundations of standardized post-quantum
cryptography, implemented Regev-LWE encryption and a Ring-LWE KEM, and ran
a reproducible ML-cryptanalysis study of decision-LWE. The learned
distinguisher's advantage stays at the noise floor across dimensions, supporting
the view that the hardness assumptions themselves are robust to naive
learning. The real AI-era risk is concentrated in implementation side
channels and migration practice, which is where defensive engineering
effort should go.

---

## References

- [Shor1997] P. W. Shor. "Polynomial-Time Algorithms for Prime
  Factorization and Discrete Logarithms on a Quantum Computer." *SIAM J.
  Computing*, 1997.
- [Regev2009] O. Regev. "On Lattices, Learning with Errors, Random Linear
  Codes, and Cryptography." *Journal of the ACM*, 2009.
- [LPR2013] V. Lyubashevsky, C. Peikert, O. Regev. "On Ideal Lattices and
  Learning with Errors over Rings." *Journal of the ACM*, 2013.
- [NIST2024] NIST. FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), FIPS 205
  (SLH-DSA). 2024.
- [APS2015] M. Albrecht, R. Player, S. Scott. "On the Concrete Hardness of
  Learning with Errors." *Journal of Mathematical Cryptology*, 2015.
- [Gohr2019] A. Gohr. "Improving Attacks on Round-Reduced Speck32/64 Using
  Deep Learning." *CRYPTO*, 2019.
- [Wenger2022] E. Wenger et al. "SALSA: Attacking Lattice Cryptography with
  Transformers." *NeurIPS*, 2022.
- [Maghrebi2016] H. Maghrebi, T. Portigliatti, E. Prouff. "Breaking
  Cryptographic Implementations Using Deep Learning Techniques."
  *SPACE*, 2016.
