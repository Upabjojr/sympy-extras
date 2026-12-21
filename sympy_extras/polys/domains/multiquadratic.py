r"""Multiquadratic extensions $K(\sqrt{d_1}, \dots, \sqrt{d_k})$ of a field
$K$ of characteristic zero, for integers $d_i$ which are independent
modulo squares (distinct primes, and $-1$ for the imaginary unit).

An element is a combination of the $2^k$ products of the generators: a
dictionary from the subset (a bit mask) to its nonzero coefficient in
$K$. The product of two basis elements is the basis element of the
symmetric difference of the subsets times the product of the $d_i$ in
their intersection. The inverse comes from the conjugations: with
$\sigma$ the automorphism changing the sign of the last generator present
in $a$, the norm $a\, \sigma(a)$ lies in the field without that
generator, and $a^{-1} = \sigma(a)\, (a\, \sigma(a))^{-1}$ [1]_.

The $d_i$ being distinct primes (and $-1$), the $2^k$ products are
linearly independent over $K \supseteq \mathbb{Q}$ whenever $K$ is a
field of rational functions over $\mathbb{Q}$ (Besicovitch), so the
structure is a field and a nonzero dictionary is a nonzero number.

Examples
========

>>> from fractions import Fraction
>>> from sympy_extras.polys.domains import QQ
>>> from sympy_extras.polys.domains.multiquadratic import MultiquadraticField
>>> F = MultiquadraticField(QQ, [2, 3])
>>> a = F.add(F.generator(0), F.generator(1))            # sqrt(2) + sqrt(3)
>>> F.to_str(F.mul(a, a)), F.to_str(F.invert(a))
('5 + 2*sqrt(6)', '-1*sqrt(2) + sqrt(3)')
>>> F.mul(a, F.invert(a)) == F.one
True

**Higher roots.** With ``indices`` the generators are the real positive
roots $d_i^{1/n_i}$ of primes (the imaginary unit keeps the index 2) and
the basis is that of the products $\prod d_i^{e_i/n_i}$, $0 \le e_i <
n_i$, linearly independent over $\mathbb{Q}$ too [2]_ (the real field
they generate has the degree $\prod n_i$, and the imaginary unit is not
in it): an element is keyed by the mixed-radix number of its exponents
(the bit mask when every index is 2), and the inverse is the solution of
the linear system of the multiplication over $K$.

>>> C = MultiquadraticField(QQ, [2], [3])                # 2**(1/3)
>>> r = C.generator(0)
>>> F.to_str(F.one), C.to_str(C.mul(r, C.mul(r, r))), C.to_str(C.invert(C.add(r, C.one)))
('1', '2', '1/3 + -1/3*2**(1/3) + 1/3*2**(2/3)')

References
==========

.. [1] H. Cohen, *A Course in Computational Algebraic Number Theory*,
       Springer, 1993, Section 4.2 (arithmetic in number fields) and
       Section 4.3 (norms and conjugates).
.. [2] A. S. Besicovitch, *On the linear independence of fractional
       powers of integers*, Journal of the London Mathematical Society 15
       (1940), 3-6.
"""
from __future__ import annotations

from typing import Generic, Optional, Sequence, TypeVar

from .domain import Domain

__all__ = ['MultiquadraticField']

T = TypeVar('T')


def _root_str(d: int, e: int, n: int) -> str:
    """``d**(e/n)`` as a string."""
    if n == 2 and e == 1:
        return 'sqrt(%d)' % d
    return '%d**(%d/%d)' % (d, e, n) if e != n else str(d)


class MultiquadraticField(Domain[dict[int, T]], Generic[T]):
    """``K(sqrt(d_1), ..., sqrt(d_k))`` over the field ``ground``, with
    ``radicands`` distinct primes, possibly with ``-1``."""

    is_field = True
    is_ordered = False

    def __init__(self, ground: Domain[T], radicands: Sequence[int], indices: Optional[Sequence[int]] = None) -> None:
        if not ground.is_field or ground.characteristic != 0:
            raise ValueError('%s is not a field of characteristic zero' % ground.name)
        if len(set(radicands)) != len(radicands) or any(d in (0, 1) for d in radicands):
            raise ValueError('the radicands %s are not independent' % (list(radicands),))
        roots = [2] * len(radicands) if indices is None else list(indices)
        if len(roots) != len(radicands) or any(n < 2 for n in roots) \
                or any(n != 2 and d < 0 for d, n in zip(radicands, roots)):
            raise ValueError('the indices %s do not fit the radicands %s' % (roots, list(radicands)))
        self.ground: Domain[T] = ground
        self.radicands: list[int] = list(radicands)
        self.indices: list[int] = roots
        #: the indices are all 2: the keys are bit masks
        self.quadratic: bool = all(n == 2 for n in roots)
        weights: list[int] = []
        w = 1
        for n in roots:
            weights.append(w)
            w *= n
        #: the weight of each exponent in a key, and the dimension
        self.weights: list[int] = weights
        self.dimension: int = w
        self.name = '%s(%s)' % (ground.name, ', '.join(_root_str(d, 1, n) for d, n in zip(radicands, roots)))

    def digits(self, key: int) -> list[int]:
        """The exponents of the generators in the basis element ``key``."""
        result: list[int] = []
        for n in self.indices:
            key, e = divmod(key, n)
            result.append(e)
        return result

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, MultiquadraticField) and other.ground == self.ground
                and other.radicands == self.radicands and other.indices == self.indices)

    def __hash__(self) -> int:
        return hash(('MultiquadraticField', self.ground, tuple(self.radicands), tuple(self.indices)))

    @property
    def zero(self) -> dict[int, T]:
        return {}

    @property
    def one(self) -> dict[int, T]:
        return {0: self.ground.one}

    def generator(self, i: int) -> dict[int, T]:
        """``radicands[i]**(1/indices[i])``."""
        return {self.weights[i]: self.ground.one}

    def from_ground(self, c: T) -> dict[int, T]:
        return {} if self.ground.is_zero(c) else {0: c}

    def from_int(self, n: int) -> dict[int, T]:
        return self.from_ground(self.ground.from_int(n))

    def is_zero(self, a: dict[int, T]) -> bool:
        return not a

    def is_one(self, a: dict[int, T]) -> bool:
        return len(a) == 1 and 0 in a and self.ground.is_one(a[0])

    def is_unit(self, a: dict[int, T]) -> bool:
        return bool(a)

    def add(self, a: dict[int, T], b: dict[int, T]) -> dict[int, T]:
        K = self.ground
        result = dict(a)
        for mask, c in b.items():
            known = result.get(mask)
            if known is None:
                result[mask] = c
                continue
            total = K.add(known, c)
            if K.is_zero(total):
                del result[mask]
            else:
                result[mask] = total
        return result

    def neg(self, a: dict[int, T]) -> dict[int, T]:
        return {mask: self.ground.neg(c) for mask, c in a.items()}

    def sub(self, a: dict[int, T], b: dict[int, T]) -> dict[int, T]:
        return self.add(a, self.neg(b))

    def _square_part(self, common: int) -> int:
        product = 1
        i = 0
        while common:
            if common & 1:
                product *= self.radicands[i]
            common >>= 1
            i += 1
        return product

    def _product_key(self, m1: int, m2: int) -> tuple[int, int]:
        """The key of the product of two basis elements and the integer
        factor which the carries bring out."""
        key, factor = 0, 1
        for d, n, w in zip(self.radicands, self.indices, self.weights):
            e = (m1 // w) % n + (m2 // w) % n
            if e >= n:
                e -= n
                factor *= d
            key += e*w
        return key, factor

    def mul(self, a: dict[int, T], b: dict[int, T]) -> dict[int, T]:
        K = self.ground
        result: dict[int, T] = {}
        if not self.quadratic:
            for m1, c1 in a.items():
                for m2, c2 in b.items():
                    mask, factor = self._product_key(m1, m2)
                    value = K.mul(c1, c2)
                    if factor != 1:
                        value = K.mul(value, K.from_int(factor))
                    known = result.get(mask)
                    if known is not None:
                        value = K.add(known, value)
                    if K.is_zero(value):
                        result.pop(mask, None)
                    else:
                        result[mask] = value
            return result
        for m1, c1 in a.items():
            for m2, c2 in b.items():
                value = K.mul(c1, c2)
                common = m1 & m2
                if common:
                    value = K.mul(value, K.from_int(self._square_part(common)))
                mask = m1 ^ m2
                known = result.get(mask)
                if known is not None:
                    value = K.add(known, value)
                if K.is_zero(value):
                    result.pop(mask, None)
                else:
                    result[mask] = value
        return result

    def conjugate(self, a: dict[int, T], i: int) -> dict[int, T]:
        """The image under the automorphism ``sqrt(d_i) -> -sqrt(d_i)``
        (of a generator of index 2)."""
        if self.indices[i] != 2:
            raise ValueError('the generator %d is not a square root' % i)
        w = self.weights[i]
        return {mask: (self.ground.neg(c) if (mask // w) % 2 else c) for mask, c in a.items()}

    def _invert_linear(self, a: dict[int, T]) -> dict[int, T]:
        """The solution ``x`` of ``a*x = 1``: Gauss-Jordan elimination on
        the matrix of the multiplication by ``a`` over the ground field."""
        K = self.ground
        D = self.dimension
        # rows[i][j]: the coefficient of the basis element i in a*e_j, then the right-hand side
        rows: list[list[T]] = [[K.zero] * (D + 1) for _ in range(D)]
        for j in range(D):
            for i, c in self.mul(a, {j: K.one}).items():
                rows[i][j] = c
        rows[0][D] = K.one
        for column in range(D):
            pivot = next((r for r in range(column, D) if not K.is_zero(rows[r][column])), None)
            if pivot is None:
                raise ZeroDivisionError('division by zero in %s' % self.name)
            rows[column], rows[pivot] = rows[pivot], rows[column]
            scale = K.invert(rows[column][column])
            rows[column] = [K.mul(scale, c) for c in rows[column]]
            for r in range(D):
                factor = rows[r][column]
                if r != column and not K.is_zero(factor):
                    rows[r] = [K.sub(c, K.mul(factor, p)) for c, p in zip(rows[r], rows[column])]
        return {i: rows[i][D] for i in range(D) if not K.is_zero(rows[i][D])}

    def invert(self, a: dict[int, T]) -> dict[int, T]:
        if not a:
            raise ZeroDivisionError('division by zero in %s' % self.name)
        if not self.quadratic:
            if len(a) == 1 and 0 in a:
                return {0: self.ground.invert(a[0])}
            return self._invert_linear(a)
        highest = max(a).bit_length() - 1
        if highest < 0:
            return {0: self.ground.invert(a[0])}
        conjugate = self.conjugate(a, highest)
        return self.mul(conjugate, self.invert(self.mul(a, conjugate)))

    def exquo(self, a: dict[int, T], b: dict[int, T]) -> dict[int, T]:
        if not a:
            if not b:
                raise ZeroDivisionError('division by zero in %s' % self.name)
            return {}
        return self.mul(a, self.invert(b))

    def quo(self, a: dict[int, T], b: dict[int, T]) -> dict[int, T]:
        return self.exquo(a, b)

    def rem(self, a: dict[int, T], b: dict[int, T]) -> dict[int, T]:
        if not b:
            raise ZeroDivisionError('division by zero in %s' % self.name)
        return {}

    def gcd(self, a: dict[int, T], b: dict[int, T]) -> dict[int, T]:
        return {} if not a and not b else self.one

    def size(self, a: dict[int, T]) -> int:
        return sum(self.ground.size(c) for c in a.values()) + len(a)

    def to_str(self, a: dict[int, T]) -> str:
        if not a:
            return '0'
        parts: list[str] = []
        for mask in sorted(a):
            coefficient = self.ground.to_str(a[mask])
            if not mask:
                parts.append(coefficient)
                continue
            if self.quadratic:
                radical = 'sqrt(%d)' % self._square_part(mask)
            else:
                radical = '*'.join(_root_str(d, e, n) for d, e, n in zip(self.radicands, self.digits(mask), self.indices)
                                   if e)
            parts.append(radical if self.ground.is_one(a[mask]) else '%s*%s' % (coefficient, radical))
        return ' + '.join(parts)
