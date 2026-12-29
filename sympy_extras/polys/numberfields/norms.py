r"""The norm of a univariate polynomial over a number field by evaluation
and interpolation.

Let `K = \mathbb{Q}(\alpha)` of degree `k`, `m` the monic minimal
polynomial of `\alpha` with the roots `\alpha_1, \ldots, \alpha_k`, and
`f = \sum_i f_i(\alpha) x^i \in K[x]` of degree `n`. Its norm

.. math:: N(f) = \operatorname{Res}_\alpha(m, f) = \prod_{j=1}^k f^{(j)}(x),

`f^{(j)}` the conjugate of `f` with `\alpha_j` for `\alpha`, has rational
coefficients and degree `k n` (its leading coefficient is the norm of the
leading coefficient of `f`). Its value at a rational `a` is the norm of
the element `f(a)` of `K`, the product of its conjugates (``m`` monic:
the resultant does not depend on the degree of `f(a)` in `\alpha`), so
that `N(f)` is the polynomial interpolating these norms at `k n + 1`
points: Newton's divided differences over the rationals, exactly. It
replaces the resultant of two polynomials in `\alpha` over `\mathbb{Q}[x]`
by `k n + 1` resultants over `\mathbb{Q}` (Collins's evaluation method
for resultants, the points being rational instead of residues modulo
primes).

References
==========

.. [Collins] G. E. Collins, *The calculation of multivariate polynomial
   resultants*, J. ACM 18 (1971), 515–532 (evaluation and interpolation).
"""
from __future__ import annotations

from fractions import Fraction

from ..domains.algebraicfield import AlgebraicField

__all__ = ['dup_norm']


def _points(count: int) -> list[int]:
    """``0, 1, -1, 2, -2, ...``: the first ``count`` of them."""
    return [(j + 1) // 2 if j % 2 else -(j // 2) for j in range(count)]


def _value(f: list[list[Fraction]], a: int, K: AlgebraicField) -> list[Fraction]:
    """``f(a)`` by Horner's rule."""
    total: list[Fraction] = []
    scalar = [Fraction(a)] if a else []
    for c in f:
        total = K.add(K.mul(total, scalar), c) if total else c
    return total


def dup_norm(f: list[list[Fraction]], K: AlgebraicField) -> list[Fraction]:
    """The norm of ``f`` (a dense polynomial over ``K``, highest degree
    first) as a dense polynomial over the rationals, by the norms of its
    values at ``deg(N) + 1`` integers and Newton's interpolation.

    >>> from fractions import Fraction
    >>> from sympy_extras.core import sqrt, Integer
    >>> from sympy_extras.polys.domains.algebraicfield import AlgebraicField
    >>> from sympy_extras.polys.numberfields.norms import dup_norm
    >>> K = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], sqrt(Integer(2)))
    >>> dup_norm([K.one, K.alpha], K)  # (x + sqrt(2)) (x - sqrt(2))
    [Fraction(1, 1), Fraction(0, 1), Fraction(-2, 1)]
    """
    if not f:
        return []
    degree = K.degree * (len(f) - 1)
    points = _points(degree + 1)
    values = [K.norm(_value(f, a, K)) for a in points]
    # Newton's divided differences: values[j] becomes f[a_0, ..., a_j]
    for level in range(1, degree + 1):
        for j in range(degree, level - 1, -1):
            values[j] = (values[j] - values[j - 1]) / (points[j] - points[j - level])
    # the Newton form to the monomials, from the innermost term
    result: list[Fraction] = [values[degree]]
    for j in range(degree - 1, -1, -1):
        # result * (x - a_j) + values[j]
        a = points[j]
        shifted = result + [Fraction(0)]
        for i in range(1, len(shifted)):
            shifted[i] -= a * result[i - 1]
        shifted[-1] += values[j]
        result = shifted
    while result and not result[0]:
        result.pop(0)
    return result
