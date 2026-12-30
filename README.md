# pqc-ai-era

**Post-Quantum Cryptography in the AI Era** — a research-and-implementation
project studying whether machine learning can weaken the lattice
assumptions behind NIST's post-quantum standards.

This repository pairs a short research paper with compact, tested Python
reference implementations and reproducible experiments.

## What's inside

| Path | Contents |
|------|----------|
| `paper/main.md` | The research paper: background, method, results, threat model, references. |
| `src/pqc/lwe.py` | Regev (2005) LWE public-key encryption. |
| `src/pqc/ringlwe.py` | Kyber-style Ring-LWE CPA-secure KEM (toy). |
| `src/pqc/ntt.py` | Negacyclic NTT prototype for fast polynomial multiplication. |
| `src/pqc/compress.py` | ML-KEM style coefficient compression and decompression. |
| `src/pqc/encoding.py` | Toy repetition-code encode / majority-decode helpers. |
| `src/pqc/utils.py` | Sampling (uniform, CBD, Gaussian), rounding, encoding. |
| `paper/frontier-survey.md` | Survey of 2025-2026 frontier encryption: ML-KEM, HQC, CKKS/TFHE, QKD, and the role of AI. |
| `paper/hybrid-kex.md` | Notes on hybrid classical plus post-quantum key exchange. |
| `paper/ml-dsa.md` | Notes on ML-DSA signatures and migration constraints. |
| `paper/hqc.md` | Notes on the HQC code-based KEM and why it is a lattice backup. |
| `src/pqc/hybrid.py` | SHA-256 combiner for classical and post-quantum shared secrets. |
| `src/ml/lwe_attack.py` | Decision-LWE dataset + logistic-regression distinguisher. |
| `src/ml/mlp.py` | One-hidden-layer MLP distinguisher for the same dataset. |
| `src/pqc/lwe.py` | Also provides additively homomorphic XOR on LWE ciphertexts (`xor_ciphertexts`, `xor_many`). |
| `experiments/benchmark.py` | Timing micro-benchmarks. |
| `experiments/ml_attack_sweep.py` | Distinguisher advantage vs. dimension `n`. |
| `experiments/homomorphic_noise_budget.py` | Decryption success vs. number of XORed ciphertexts (noise budget). |
| `experiments/mlp_attack.py` | MLP distinguisher accuracy on decision-LWE. |
| `experiments/hqc_encoding.py` | Majority-decode demo for the toy repetition code. |
| `tests/test_pqc.py` | Correctness tests for every primitive. |

## Research question

Shor's algorithm breaks RSA/ECC on a quantum computer, so the world is
migrating to lattice-based schemes (ML-KEM, ML-DSA). Separately, ML has
cracked open problems humans missed. **Does learning-based cryptanalysis
threaten the lattice assumptions themselves?** We train distinguishers on
the decision-LWE problem and measure their advantage over random guessing.

**Finding:** the advantage stays at the noise floor (within ~0.01 of
chance) across every dimension tested, consistent with LWE hardness. The
genuine AI-era risk lives in
*implementation side channels*, not the mathematics — see the paper's
threat-model section.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Verify all primitives are correct
pytest -q

# 2. Benchmark the schemes
python experiments/benchmark.py

# 3. Reproduce the ML-attack dimension sweep
python experiments/ml_attack_sweep.py

# 4. Homomorphic XOR noise budget
python experiments/homomorphic_noise_budget.py

# 5. Stronger MLP distinguisher
python experiments/mlp_attack.py

# 6. Toy repetition-code decoding
python experiments/hqc_encoding.py
```

### Minimal usage

```python
import sys; sys.path.insert(0, "src")
from pqc import RingLWEKEM, RingLWEParams

kem = RingLWEKEM(RingLWEParams.toy(), seed=0)
kem.keygen()
ciphertext, shared_a = kem.encapsulate()
shared_b = kem.decapsulate(ciphertext)
assert shared_a == shared_b   # both parties agree on a 256-bit key
```

## Status and scope

These are **teaching/research** implementations: readable, seeded, and
tested, but *not* constant-time and *not* hardened (the Ring-LWE KEM is
CPA-only, without the Fujisaki–Okamoto transform). Do not use them to
protect real data. For production, use a vetted ML-KEM/ML-DSA library.

## License

MIT — see `LICENSE`.
