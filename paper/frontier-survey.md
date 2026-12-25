# Frontier Encryption in 2025-2026: A Survey on Algorithms, Principles, and the Role of AI

This note surveys the most active frontiers in modern cryptography and asks
two questions for each: how the AI era changes the threat landscape, and
whether machine learning can actually break the underlying primitives. It
complements the main study in `paper/main.md`.

Status information is taken from the sources listed in the References
section (accessed December 2026). Where a claim comes from a single source it
is attributed inline.

---

## 0. Overview

Three lines of work currently dominate the frontier:

| Direction | Goal | Maturity (late 2026) |
|-----------|------|----------------------|
| Post-quantum cryptography (PQC) | Resist attacks by quantum computers | Standardized and deployed |
| Fully homomorphic encryption (FHE) | Compute directly on ciphertexts | Standardization in progress; fast algorithmic progress |
| Quantum key distribution (QKD) | Key agreement secured by physics | Niche, hardware-dependent deployment |

---

## 1. ML-KEM (FIPS 203, derived from CRYSTALS-Kyber)

### 1.1 What it is
A key-encapsulation mechanism (KEM) used to agree on a shared secret over an
insecure channel. NIST published FIPS 203, FIPS 204 (ML-DSA) and FIPS 205
(SLH-DSA) on 13 August 2024. ML-KEM is the only post-quantum key-agreement
standard that is finalized. According to Cloudflare's 2025 report, a hybrid
key exchange `X25519MLKEM768` now carries the majority of human-initiated
HTTPS traffic on its network [CF2025].

### 1.2 How it works
Arithmetic happens in the polynomial ring `R_q = Z_q[x]/(x^n+1)` with
`q = 3329` and `n = 256`. The public key is `b = A*s + e`, where `A` is
public, `s` is the secret, and `e` is small noise. Encapsulation hides a random
message under the noise; decapsulation removes the noise and recovers the
message, from which the shared key is derived by a hash function. The
security reduces to the Module Learning With Errors (Module-LWE) problem.
Fast implementations use the Number Theoretic Transform (NTT) to reduce
polynomial multiplication from O(n^2) to O(n log n).

### 1.3 Impact of AI
- Machine learning has been used to attack LWE with transformers (SALSA
  line of work [Wenger2022]). These attacks succeed only on sparse or small
  secrets, which the standardized parameters avoid.
- The more practical risk is side-channel analysis. Profiled, learning-based
  power and electromagnetic attacks can be effective against implementations
  that are not constant-time or masked [Maghrebi2016].

### 1.4 Can AI break it?
- The mathematics: no evidence that machine learning gives a meaningful
  advantage against standard Module-LWE parameters. Our own distinguisher
  experiments in `src/ml` show advantage at the noise floor across dimensions.
- Implementations: yes, a poorly protected implementation can leak its key.
  The defence is constant-time code, masking and shuffling.

---

## 2. HQC (selected as the backup KEM in March 2025)

### 2.1 What it is
On 11 March 2025 NIST selected HQC as a fifth algorithm for general encryption,
as a backup to ML-KEM. NIST plans a draft standard around 2026 and a final
standard in 2027 [NIST2025]. NIST chose it deliberately: it rests on a
different mathematical foundation.

### 2.2 How it works
HQC is built on quasi-cyclic error-correcting codes rather than lattices. A
ciphertext is a codeword with an added error, and decryption uses a decoder for
the code to remove the error. Its cost is higher: according to Cloudflare, the
lowest-level HQC-1 needs about 7 kB on the wire, close to double ML-KEM-1024's
3 kB, and HQC's highest level needs roughly 21 kB [CF2025].

### 2.3 Impact of AI and can AI break it?
No known machine-learning attack on the code-based problem exists. Cloudflare
notes that a breakthrough affecting the shared algebraic structure of ML-KEM
and HQC might affect both, but this is speculation and not a current finding.
The main value of HQC is diversification: it protects against a catastrophic
result on lattices.

---

## 3. Fully Homomorphic Encryption (CKKS, TFHE)

### 3.1 What it is
FHE allows arbitrary computation on encrypted data without decrypting it. CKKS
targets approximate arithmetic on real or complex vectors and is therefore the
natural choice for machine learning. TFHE targets fast boolean and
programmable-lookup operations. Standardization is active: ISO/IEC 28033-1
(general) reached the final draft stage, and ISO/IEC 28033-4 on lookup-table
based homomorphic encryption was published in December 2026 [ISO2026].

### 3.2 How it works
Both schemes are built on Ring-LWE. Each homomorphic multiplication grows the
noise, so the ciphertext must eventually be refreshed. The refresh step,
bootstrapping, homomorphically evaluates the decryption circuit and is the main
performance bottleneck. Recent results include:

- **SHIP** (EUROCRYPT 2025): a shallow, highly parallel CKKS bootstrapping that
  runs in 215 ms on a 32-core CPU in ring degree 2^16 for real vectors. It is
  reported as 2.5x faster than the lowest HEaaN latency observed on 48 cores
  [Cheon2025].
- **Level-conserving rescaling** (ePrint 2025/1403): saves one modulus level
  in CoeffsToSlots and gives 20-35% higher bootstrapping throughput, with 11.9%
  to 15.2% smaller rotation keys [Eprint1403].
- **PaCo** (ePrint 2025/886): reformulates CKKS bootstrapping with blind
  rotations and partial CoeffToSlot, with logarithmic complexity in the number
  of slots [Eprint886].
- **High-precision CKKS via discrete CKKS** (ACM, 2025): a non-iterative
  80-bit-precision bootstrapping at ring degree 2^16. The authors report 64%
  higher throughput than Meta-BTS at this precision [ACM2025].
- **SCORE** (ePrint 2025/1983): a SlotToCoeff optimization for real vectors that
  gives up to 2x speedup over the original algorithms [Eprint1983].

### 3.3 Impact of AI
AI is primarily a beneficiary here. FHE makes privacy-preserving machine
learning practical: a model can run inference, and in some settings train,
on encrypted inputs. Conversely, the computational demand of AI motivates
hardware acceleration of FHE.

### 3.4 Can AI break it?
- The mathematics: CKKS and TFHE reduce to Ring-LWE, so the same argument as
  for ML-KEM applies. No machine-learning attack on standard parameters is
  known.
- The specific pitfall is approximation error. Li and Micciancio showed in
  EUROCRYPT 2021 that CKKS decryption leaks information through its
  approximation errors when the noise is not flooded [Li2021]. Secure parameter
  choices for CKKS therefore require enough precision to hide the noise, which
  is exactly what the high-precision bootstrapping work addresses.

---

## 4. Quantum Key Distribution (QKD)

### 4.1 What it is
QKD is a protocol family (for example BB84) that transmits a key using
single-photon quantum states. It is not an algorithm in the usual sense.

### 4.2 How it works
The no-cloning theorem implies that an eavesdropper disturbs the quantum
states, and the disturbance can be detected by comparing a sample of the
transmitted bits. Security comes from physics rather than computational
hardness.

### 4.3 Impact of AI and can AI break it?
In theory the protocol is information-theoretically secure, and neither
machine learning nor a quantum computer changes that. In practice,
implementation flaws in detectors, sources and classical post-processing can
be exploited, and AI can help find such side channels. The attack then targets
the device rather than the protocol.

---

## 5. Cross-Cutting Conclusions

1. No frontier primitive has been broken by machine learning at standard
   parameters. The mathematical problems (Module-LWE, code decoding, Ring-LWE
   for FHE) remain unbroken by known classical or quantum algorithms, and
   learning-based attacks have so far been limited to sparse or small secrets.
2. AI's real threat is at the implementation layer: side channels, insecure
   constant-time practice, and parameter mistakes (for example CKKS noise
   flooding).
3. Defensive recommendations: adopt standardized algorithms (ML-KEM today,
   HQC as backup), use hybrid classical plus post-quantum key exchange,
   follow constant-time and masking guidelines, and choose FHE parameters that
   account for approximation error.

---

## 6. Comparison

| Primitive | Mathematical basis | Standard status | Can ML break the math? | Main practical risk |
|-----------|--------------------|-----------------|------------------------|---------------------|
| ML-KEM (FIPS 203) | Module-LWE | Final, 2024 | No (no known attack) | Side channels |
| HQC | Quasi-cyclic codes | Selected 2025, final 2027 | No (no known attack) | Size and speed; shared-structure speculation |
| CKKS / TFHE | Ring-LWE | Standardization in progress | No (no known attack) | Approximation error and parameter choice |
| QKD (BB84) | Quantum physics | Niche deployment | Not applicable to the protocol | Device side channels |

---

## References

- [CF2025] Cloudflare, "State of the post-quantum Internet in 2025",
  https://blog.cloudflare.com/pq-2025/ (28 October 2025).
- [NIST2025] NIST, "NIST Selects HQC as Fifth Algorithm for Post-Quantum
  Encryption", https://www.nist.gov/news-events/news/2025/03/nist-selects-hqc-fifth-algorithm-post-quantum-encryption
  (11 March 2025). See also NIST CSRC PQC project page,
  https://csrc.nist.gov/Projects/Post-Quantum-Cryptography
- [ISO2026] ISO/IEC 28033-4:2026, Homomorphic Encryption Lookup Tables,
  https://standards.iteh.ai/catalog/standards/iso/bbf95e3b-7628-4d28-adbe-08ddc6f2f15a/iso-iec-28033-4-2026
  (published 13 December 2026). ISO/IEC FDIS 28033-1,
  https://www.iso.org/standard/87638.html
- [Cheon2025] J. H. Cheon, G. Hanrot, J. Kim, D. Stehle, "SHIP: A Shallow and
  Highly Parallelizable CKKS Bootstrapping Algorithm", EUROCRYPT 2025,
  https://acm-stag.literatumonline.com/doi/10.1007/978-3-031-91131-6_14
- [Eprint1403] "Faster Bootstrapping for CKKS with Less Modulus Consumption",
  ePrint 2025/1403, https://eprint.iacr.org/2025/1403
- [Eprint886] "PaCo: Bootstrapping for CKKS via Partial CoeffToSlot",
  ePrint 2025/886, https://eprint.iacr.org/2025/886.pdf
- [ACM2025] "Leveraging Discrete CKKS to Bootstrap in High Precision",
  ACM, 2025, https://dl.acm.org/doi/10.1145/3719027.3765080
- [Eprint1983] "SCORE: A SlotToCoeff Optimization for Real-Vector Encryption
  in CKKS", ePrint 2025/1983, https://eprint.iacr.asia/2025/1983.pdf
- [Li2021] H. Li, D. Micciancio, "On the Security of Homomorphic Encryption on
  Approximate Numbers", EUROCRYPT 2021.
- [Wenger2022] E. Wenger et al., "SALSA: Attacking Lattice Cryptography with
  Transformers", NeurIPS 2022.
- [Maghrebi2016] H. Maghrebi, T. Portigliatti, E. Prouff, "Breaking
  Cryptographic Implementations Using Deep Learning Techniques", SPACE 2016.
