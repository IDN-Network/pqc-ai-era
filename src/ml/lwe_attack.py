"""ML distinguisher for the decision-LWE problem.

The decision-LWE assumption states that samples ``(a, <a, s> + e mod q)``
are computationally indistinguishable from uniform samples ``(a, u)``.
A successful distinguisher -- a classifier that beats 50% accuracy by a
non-negligible margin on held-out data -- would directly break the
assumption. We build a labelled dataset and train a logistic-regression
distinguisher to empirically measure any such advantage.

The implementation uses only NumPy so it runs anywhere; an optional
scikit-learn MLP path is provided for a stronger (still empirically
futile) attack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Allow running both as a package (``python -m ml.lwe_attack``) and as a
# loose script, by tolerating either import style for the PQC helpers.
try:  # pragma: no cover - import plumbing
    from pqc import utils
except ImportError:  # pragma: no cover
    from ..pqc import utils  # type: ignore


@dataclass
class DecisionLWEDataset:
    """Generate labelled decision-LWE samples.

    Label ``1`` -> genuine LWE sample ``(a, <a, s> + e)``.
    Label ``0`` -> uniform sample ``(a, u)``.

    Features are the concatenation ``[a_1, ..., a_n, b]`` rescaled to
    ``[-1, 1]`` so the linear model is well conditioned.
    """

    n: int = 64
    q: int = 3329
    sigma: float = 3.0
    seed: int | None = 0

    def generate(self, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
        rng = utils.get_rng(self.seed)
        s = utils.sample_uniform((self.n,), self.q, rng)

        half = num_samples // 2
        a = utils.sample_uniform((num_samples, self.n), self.q, rng)

        # Positive (true LWE) half.
        e = utils.sample_gaussian_int((half,), self.sigma, rng)
        b_pos = (a[:half] @ s + e) % self.q
        # Negative (uniform) half.
        b_neg = utils.sample_uniform((num_samples - half,), self.q, rng)
        b = np.concatenate([b_pos, b_neg])

        y = np.concatenate([np.ones(half), np.zeros(num_samples - half)])

        features = np.column_stack([a, b]).astype(np.float64)
        features = 2.0 * features / self.q - 1.0  # scale to [-1, 1]

        perm = rng.permutation(num_samples)
        return features[perm], y[perm]


class LogisticDistinguisher:
    """Batch-gradient logistic regression in pure NumPy."""

    def __init__(self, lr: float = 0.5, epochs: int = 400, seed: int = 0) -> None:
        self.lr = lr
        self.epochs = epochs
        self._rng = np.random.default_rng(seed)
        self._w: np.ndarray | None = None
        self._b: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticDistinguisher":
        m, d = X.shape
        self._w = np.zeros(d)
        self._b = 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(X @ self._w + self._b)
            grad_w = X.T @ (p - y) / m
            grad_b = float(np.mean(p - y))
            self._w -= self.lr * grad_w
            self._b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self._w is not None, "call fit() first"
        return self._sigmoid(X @ self._w + self._b)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = (self.predict_proba(X) >= 0.5).astype(np.float64)
        return float(np.mean(preds == y))


def run_experiment(
    n: int = 64,
    q: int = 3329,
    sigma: float = 3.0,
    num_samples: int = 20000,
    seed: int = 0,
) -> dict:
    """Train a distinguisher and report its held-out advantage.

    Returns a dict with train/test accuracy and the distinguishing
    advantage ``|test_acc - 0.5|`` over random guessing.
    """
    ds = DecisionLWEDataset(n=n, q=q, sigma=sigma, seed=seed)
    X, y = ds.generate(num_samples)
    split = int(0.8 * len(y))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    model = LogisticDistinguisher(seed=seed).fit(X_tr, y_tr)
    train_acc = model.accuracy(X_tr, y_tr)
    test_acc = model.accuracy(X_te, y_te)
    return {
        "n": n,
        "q": q,
        "sigma": sigma,
        "num_samples": num_samples,
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "advantage": abs(test_acc - 0.5),
    }


if __name__ == "__main__":  # pragma: no cover
    import json

    result = run_experiment()
    print(json.dumps(result, indent=2))
