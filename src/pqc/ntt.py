"""Negacyclic number-theoretic transform (NTT) prototype.

Lattice schemes such as ML-KEM and ML-DSA multiply polynomials in
``Z_q[x] / (x^n + 1)`` using an NTT. This module implements a complete
radix-2 negacyclic NTT in plain Python integers so that every butterfly is
easy to follow.

The default parameters (``n = 256``, ``q = 7681``) support a full transform.
ML-KEM's modulus ``q = 3329`` has no primitive 512-th root of unity, so
FIPS 203 stops one layer early; that variant is out of scope here.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    d = 2
    while d * d <= value:
        if value % d == 0:
            return False
        d += 1
    return True


def find_root(order: int, q: int) -> int:
    """Return a primitive ``order``-th root of unity modulo ``q``."""
    if (q - 1) % order != 0:
        raise ValueError(f"q - 1 must be divisible by {order}")
    for base in range(2, q):
        root = pow(base, (q - 1) // order, q)
        # For a power-of-two order, root^(order/2) == -1 proves primitivity.
        if pow(root, order // 2, q) == q - 1:
            return root
    raise ValueError(f"no primitive {order}-th root of unity modulo {q}")


def _bit_reverse(index: int, bits: int) -> int:
    return int(f"{index:0{bits}b}"[::-1], 2)


@dataclass(frozen=True)
class NegacyclicNTT:
    """Forward and inverse NTT over ``Z_q[x] / (x^n + 1)``.

    Attributes:
        n: Transform length (a power of two, at least 2).
        q: Prime modulus with ``2n`` dividing ``q - 1``.
    """

    n: int = 256
    q: int = 7681
    _zetas: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.n < 2 or self.n & (self.n - 1):
            raise ValueError("n must be a power of two and at least 2")
        if not _is_prime(self.q):
            raise ValueError("q must be prime")
        psi = find_root(2 * self.n, self.q)
        bits = self.n.bit_length() - 1
        zetas = tuple(pow(psi, _bit_reverse(i, bits), self.q) for i in range(self.n))
        object.__setattr__(self, "_zetas", zetas)

    def _check(self, poly: list[int]) -> list[int]:
        if len(poly) != self.n:
            raise ValueError(f"expected {self.n} coefficients, got {len(poly)}")
        return [int(c) % self.q for c in poly]

    def forward(self, poly: list[int]) -> list[int]:
        """Transform coefficients into the NTT domain (bit-reversed order)."""
        a = self._check(poly)
        q = self.q
        k = 1
        length = self.n // 2
        while length >= 1:
            for start in range(0, self.n, 2 * length):
                zeta = self._zetas[k]
                k += 1
                for j in range(start, start + length):
                    t = zeta * a[j + length] % q
                    a[j + length] = (a[j] - t) % q
                    a[j] = (a[j] + t) % q
            length //= 2
        return a

    def inverse(self, poly: list[int]) -> list[int]:
        """Map NTT-domain values back to coefficients."""
        a = self._check(poly)
        q = self.q
        k = self.n - 1
        length = 1
        while length < self.n:
            for start in range(0, self.n, 2 * length):
                zeta = q - self._zetas[k]
                k -= 1
                for j in range(start, start + length):
                    t = a[j]
                    a[j] = (t + a[j + length]) % q
                    a[j + length] = zeta * (t - a[j + length]) % q
            length *= 2
        n_inv = pow(self.n, -1, q)
        return [c * n_inv % q for c in a]

    def multiply(self, left: list[int], right: list[int]) -> list[int]:
        """Return the negacyclic product ``left * right``."""
        fa = self.forward(left)
        fb = self.forward(right)
        product = [x * y % self.q for x, y in zip(fa, fb)]
        return self.inverse(product)
