"""A tiny NumPy MLP used as a stronger decision-LWE distinguisher.

The logistic baseline in ``lwe_attack.py`` is affine. This module adds a
one-hidden-layer network so the same labelled dataset can be attacked with
a non-linear model. On properly parameterized LWE the extra capacity still
does not produce a meaningful held-out advantage; the point of the
experiment is to record that negative result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class MLPDistinguisher:
    """One hidden layer, ReLU activation, binary cross-entropy."""

    hidden: int = 32
    lr: float = 0.05
    epochs: int = 80
    seed: int = 0

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._w1: np.ndarray | None = None
        self._b1: np.ndarray | None = None
        self._w2: np.ndarray | None = None
        self._b2: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPDistinguisher":
        n_samples, n_features = X.shape
        scale = 1.0 / np.sqrt(n_features)
        self._w1 = self._rng.normal(0.0, scale, size=(n_features, self.hidden))
        self._b1 = np.zeros(self.hidden)
        self._w2 = self._rng.normal(0.0, 1.0 / np.sqrt(self.hidden), size=(self.hidden,))
        self._b2 = 0.0

        for _ in range(self.epochs):
            hidden_pre = X @ self._w1 + self._b1
            hidden = np.maximum(hidden_pre, 0.0)
            logits = hidden @ self._w2 + self._b2
            probs = _sigmoid(logits)

            dlogits = (probs - y) / n_samples
            grad_w2 = hidden.T @ dlogits
            grad_b2 = float(np.sum(dlogits))
            dhidden = np.outer(dlogits, self._w2)
            dhidden[hidden_pre <= 0.0] = 0.0
            grad_w1 = X.T @ dhidden
            grad_b1 = dhidden.sum(axis=0)

            self._w2 -= self.lr * grad_w2
            self._b2 -= self.lr * grad_b2
            self._w1 -= self.lr * grad_w1
            self._b1 -= self.lr * grad_b1
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._w1 is None or self._b1 is None or self._w2 is None:
            raise RuntimeError("call fit() first")
        hidden = np.maximum(X @ self._w1 + self._b1, 0.0)
        return _sigmoid(hidden @ self._w2 + self._b2)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        preds = (self.predict_proba(X) >= 0.5).astype(np.float64)
        return float(np.mean(preds == y))


def run_mlp_experiment(
    n: int = 64,
    q: int = 3329,
    sigma: float = 3.0,
    num_samples: int = 8000,
    seed: int = 0,
) -> dict:
    """Train the MLP distinguisher and report held-out advantage."""
    from ml.lwe_attack import DecisionLWEDataset

    ds = DecisionLWEDataset(n=n, q=q, sigma=sigma, seed=seed)
    X, y = ds.generate(num_samples)
    split = int(0.8 * len(y))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    model = MLPDistinguisher(seed=seed).fit(X_tr, y_tr)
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
