r"""Logarithmic parts written as sums over the roots of a polynomial.

The logarithmic part of an integral (rational, or algebraic by Trager's
algorithm) is a sum `\sum_\rho \rho \log v_\rho` over the residues
`\rho` of the integrand. When the residues are the roots of an
irreducible polynomial `R(z)` of degree three or more, writing each root
in closed form (Cardano's formulas, the generator of a field of degree
eight) gives an answer of many lines, or none at all when the roots have
no radicals; the form of the algorithms of Lazard, Rioboo and Trager
[Bronstein]_ (and of Mathematica's ``RootSum``) is instead

.. math:: \sum_{R(\alpha) = 0} \alpha \log v(\alpha, x, y),

`v(z, x, y)` a function whose coefficients are polynomials in `z` with
rational coefficients, computed once over the field `\mathbb{Q}(\alpha)
= \mathbb{Q}[z]/(R)` for a generic root `\alpha`: the conjugates of
`\alpha` give the conjugate functions, because the integrand is defined
over the rationals. This module holds what the integrators share for that
form:

- the **choice of the form** (:func:`written_explicitly`, the option
  ``rootsum`` of :func:`rootsum_form`): the residues of an irreducible
  factor `R` are written explicitly when `\deg R \le 2`, or when `R` is an
  even quartic `a z^4 + b z^2 + c` whose roots generate a field of degree
  four (Galois group `V_4` or `C_4`: `a c` or `a c (b^2 - 4 a c)` a
  square), whose roots are written with two square roots, or a binomial
  `a z^d + c`; a sum over the roots of every other factor. ``rootsum=True`` writes a sum for every
  factor of degree two or more, ``rootsum=False`` the explicit form always
  (the closed forms of the roots, which may not exist);
- the **number field of a generic root** (:func:`root_field`) written in
  the variable of the sum, so that its elements are the polynomials in `z`
  of the summand;
- the **trace** `\operatorname{Tr}_{\mathbb{Q}(\alpha)(x)/\mathbb{Q}(x)}`
  of a rational function of `x` over `\mathbb{Q}(\alpha)`
  (:func:`trace_of_fraction`), the sum of its conjugates, by the norm of
  the denominator (a resultant) and Newton's power sums: the exact sum of
  the logarithmic derivatives of the terms, which the integrators compare
  with the integrand;
- the **sum** itself (:func:`logarithm_sum`), a
  :class:`~sympy_extras.polys.rootoftools.RootSum` node of
  `\text{scale}\, z \log(\text{argument})`, whose derivative
  (``RootSum.diff``) and numerical value (``RootSum.evalf``) are those of
  the sum of its terms.

The sum is an antiderivative wherever none of its logarithms crosses its
branch cut; like the explicit form, it may differ from a continuous
antiderivative by a piecewise constant (docs/conventions.md).

Examples
========

>>> from fractions import Fraction
>>> from sympy_extras.integrals.logsums import written_explicitly
>>> written_explicitly([Fraction(1), Fraction(0), Fraction(-2)], None)
True
>>> written_explicitly([Fraction(1), Fraction(0), Fraction(1), Fraction(1)], None)
False
>>> written_explicitly([Fraction(1), Fraction(0), Fraction(1), Fraction(1)], False)
True

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I*, 2nd ed.,
   Springer, 2005, sections 2.5 and 2.6 (the Lazard–Rioboo–Trager
   algorithm and the sum over the roots of the Rothstein–Trager
   resultant); *Symbolic integration tutorial*, ISSAC 1998, section 2.4
   (Trager's algorithm for algebraic functions).
.. [Trager] B. M. Trager, *Integration of algebraic functions*, PhD
   thesis, MIT, 1984.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Lambda
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.polys import densebasic
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.euclidtools import dup_resultant
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.rootoftools import RootSum

__all__ = ['rootsum_form', 'rootsum_choice', 'written_explicitly', 'root_field', 'trace', 'trace_of_fraction',
           'element_expr', 'poly_expr', 'expression_sum', 'logarithm_sum', 'smallest_scaling']

#: an element of a number field: its coordinates in the powers of the
#: generator, highest first
Number = list[Fraction]

#: the form of the logarithmic parts asked for: ``True`` a sum over the
#: roots of every factor of degree two or more, ``False`` explicit
#: logarithms always, ``None`` the rule of :func:`written_explicitly`
_CHOICE: Final[ContextVar[Optional[bool]]] = ContextVar('rootsum', default=None)


@contextmanager
def rootsum_form(choice: Optional[bool]) -> Iterator[None]:
    """Within the block, the logarithmic parts of the algebraic integrators
    are written as sums over the roots (``True``), explicitly (``False``)
    or by the rule of :func:`written_explicitly` (``None``, the default).

    >>> from sympy_extras.integrals.logsums import rootsum_choice, rootsum_form
    >>> with rootsum_form(True):
    ...     rootsum_choice()
    True
    >>> rootsum_choice() is None
    True
    """
    token = _CHOICE.set(choice)
    try:
        yield
    finally:
        _CHOICE.reset(token)


def rootsum_choice() -> Optional[bool]:
    """The form asked for by the enclosing :func:`rootsum_form`."""
    return _CHOICE.get()


def _is_square(q: Fraction) -> bool:
    """Whether the rational ``q`` is the square of a rational."""
    if q < 0:
        return False
    return math.isqrt(q.numerator)**2 == q.numerator and math.isqrt(q.denominator)**2 == q.denominator


def written_explicitly(T: Sequence[Fraction], choice: Optional[bool]) -> bool:
    """Whether the roots of the irreducible polynomial ``T`` (rational
    coefficients, highest degree first) are written explicitly in a
    logarithmic part rather than summed over: always for a linear ``T`` or
    with ``choice`` ``False``; never with ``choice`` ``True``; otherwise
    (``None``) when the roots have short closed forms: ``deg T <= 2``, a
    binomial ``a z**d + c`` (the roots ``(-c/a)**(1/d)`` times the roots of
    unity), or an even quartic ``a z**4 + b z**2 + c`` whose roots
    generate a field of degree four (``a*c`` or ``a*c*(b**2 - 4*a*c)`` a
    square: the Galois groups ``V4`` and ``C4``, the roots written with two
    square roots).

    >>> from fractions import Fraction as Q
    >>> from sympy_extras.integrals.logsums import written_explicitly
    >>> written_explicitly([Q(9), Q(0), Q(3), Q(0), Q(1)], None)   # (+-1 +- sqrt(3)*I)/(2*sqrt(3))
    True
    >>> written_explicitly([Q(1), Q(0), Q(-2), Q(0), Q(-1)], None)  # +-sqrt(1 +- sqrt(2)): degree 8
    False
    >>> written_explicitly([Q(1), Q(0), Q(0), Q(0), Q(0), Q(0), Q(3)], None)  # binomial
    True
    >>> written_explicitly([Q(1), Q(0), Q(-2)], True)
    False
    """
    d = len(T) - 1
    if d <= 1 or choice is False:
        return True
    if choice is True:
        return False
    if d == 2 or all(c == 0 for c in T[1:-1]):
        return True
    if d == 4 and T[1] == 0 and T[3] == 0:
        a, b, c = Fraction(T[0]), Fraction(T[2]), Fraction(T[4])
        return _is_square(a * c) or _is_square(a * c * (b * b - 4 * a * c))
    return False


def root_field(T: Sequence[Fraction], t: Symbol) -> AlgebraicField:
    """The field `\\mathbb{Q}[t]/(T)` of a generic root of the irreducible
    ``T`` (rational coefficients, highest first, degree at least two),
    its generator written as the variable ``t`` of the sum, so that its
    elements are written as polynomials in ``t``.

    >>> from fractions import Fraction as Q
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals.logsums import root_field
    >>> K = root_field([Q(2), Q(0), Q(1), Q(1)], Symbol('t'))
    >>> K.to_expr(K.mul(K.alpha, K.mul(K.alpha, K.alpha)))
    -t/2 - 1/2
    """
    lc = Fraction(T[0])
    return AlgebraicField([Fraction(c) / lc for c in T], t)


def power_sums(K: AlgebraicField) -> list[Fraction]:
    """Newton's power sums `p_0, \\ldots, p_{d-1}` of the roots of the
    minimal polynomial of the generator of ``K`` (``d = [K : Q]``)."""
    e = K.minpoly  # monic, highest first: t**d + e[1] t**(d-1) + ... + e[d]
    d = K.degree
    sums: list[Fraction] = [Fraction(d)]
    for k in range(1, d):
        total = k * e[k]
        for i in range(1, k):
            total += e[i] * sums[k - i]
        sums.append(-total)
    return sums


def trace(c: Number, K: AlgebraicField, sums: Sequence[Fraction]) -> Fraction:
    """The trace of the element ``c`` of ``K`` over the rationals, the sum
    of its conjugates (``sums`` from :func:`power_sums`).

    >>> from fractions import Fraction as Q
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals.logsums import power_sums, root_field, trace
    >>> K = root_field([Q(1), Q(0), Q(-1), Q(-1)], Symbol('t'))
    >>> trace(K.mul(K.alpha, K.alpha), K, power_sums(K))
    2
    """
    n = len(c) - 1
    return sum((a * sums[n - i] for i, a in enumerate(c) if a), Fraction(0))


def _bivariate(p: DensePoly[Number], K: AlgebraicField) -> list[list[Fraction]]:
    """The polynomial ``p`` in ``x`` over ``K`` as a polynomial in the
    generator over ``QQ[x]`` (dense, highest degree first)."""
    d = K.degree
    n = p.degree
    columns: list[list[Fraction]] = [[Fraction(0)] * (n + 1) for _ in range(d)]
    for i, c in enumerate(p.rep):
        m = len(c) - 1
        for j, a in enumerate(c):
            if a:
                # the coefficient of generator**(m - j) x**(n - i)
                columns[m - j][i] = a
    R = PolynomialRing(QQ, p.gen.name)
    return densebasic.dup_strip([densebasic.dup_strip(columns[k], QQ) for k in range(d - 1, -1, -1)], R)


def norm(p: DensePoly[Number], K: AlgebraicField) -> DensePoly[Fraction]:
    """The norm of the polynomial ``p`` in ``x`` over ``K``, the product of
    its conjugates: the resultant in the generator of its minimal
    polynomial and ``p``, a polynomial in ``x`` over the rationals.

    >>> from fractions import Fraction as Q
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals.logsums import norm, root_field
    >>> from sympy_extras.polys.polyclasses import DensePoly
    >>> x = Symbol('x')
    >>> K = root_field([Q(1), Q(0), Q(-2)], Symbol('t'))
    >>> norm(DensePoly([K.one, K.alpha], K, x), K).to_expr()
    x**2 - 2
    """
    R = PolynomialRing(QQ, p.gen.name)
    minpoly: list[list[Fraction]] = [[c] if c else [] for c in K.minpoly]
    value: list[Fraction] = dup_resultant(minpoly, _bivariate(p, K), R)
    return DensePoly(value, QQ, p.gen)


def lifted(p: DensePoly[Fraction], K: AlgebraicField) -> DensePoly[Number]:
    """A polynomial over the rationals as one over ``K``."""
    return DensePoly([K.from_rational(c) for c in p.rep], K, p.gen)


def trace_of_fraction(A: DensePoly[Number], B: DensePoly[Number], K: AlgebraicField
                      ) -> tuple[DensePoly[Fraction], DensePoly[Fraction]]:
    """The trace over `\\mathbb{Q}(x)` of the rational function ``A/B`` of
    `\\mathbb{Q}(\\alpha)(x)` (``K = Q(alpha)``): ``(numerator,
    denominator)`` with ``A/B`` summed over the conjugates of ``alpha``,
    as ``Tr(A*N(B)/B)/N(B)``, ``N(B)`` the norm of ``B``.

    >>> from fractions import Fraction as Q
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals.logsums import root_field, trace_of_fraction
    >>> from sympy_extras.polys.polyclasses import DensePoly
    >>> x = Symbol('x')
    >>> K = root_field([Q(1), Q(0), Q(-2)], Symbol('t'))
    >>> num, den = trace_of_fraction(DensePoly([K.one], K, x), DensePoly([K.one, K.alpha], K, x), K)
    >>> num.to_expr(), den.to_expr()        # 1/(x + sqrt(2)) + 1/(x - sqrt(2))
    (2*x, x**2 - 2)
    """
    N = norm(B, K)
    cofactor = lifted(N, K).exquo(B)
    product = A * cofactor
    sums = power_sums(K)
    numerator = DensePoly([trace(c, K, sums) for c in product.rep], QQ, A.gen)
    return DensePoly(densebasic.dup_strip(numerator.rep, QQ), QQ, A.gen), N


def element_expr(c: Number, t: Expr) -> Expr:
    """The element ``c`` of a number field as a polynomial in ``t``."""
    n = len(c) - 1
    parts: list[Expr] = []
    for i, a in enumerate(c):
        if a:
            k = n - i
            q = Rational(a.numerator, a.denominator)
            parts.append(q if k == 0 else mul(q, t if k == 1 else pow(t, Integer(k))))
    return add(*parts) if parts else Integer(0)


def poly_expr(p: DensePoly[Number], t: Expr) -> Expr:
    """The polynomial ``p`` in its generator over a number field, the
    coefficients as polynomials in ``t``."""
    n = p.degree
    parts: list[Expr] = []
    x = p.gen
    for i, c in enumerate(p.rep):
        if c:
            k = n - i
            value = element_expr(c, t)
            parts.append(value if k == 0 else mul(value, x if k == 1 else pow(x, Integer(k))))
    return add(*parts) if parts else Integer(0)


def _size(polys: Sequence[DensePoly[Number]]) -> int:
    """The number of digits of the coefficients (a measure of how long the
    printed polynomials are)."""
    total = 0
    for p in polys:
        for c in p.rep:
            for a in c:
                if a:
                    total += len(str(a.numerator)) + len(str(a.denominator)) + 1
    return total


def smallest_scaling(polys: list[DensePoly[Number]], K: AlgebraicField) -> list[DensePoly[Number]]:
    """``polys`` multiplied by the constant of ``K`` among one and the
    inverses of their leading coefficients which gives the shortest
    coefficients (the argument of a logarithm is defined up to a constant
    factor)."""
    best = polys
    best_size = _size(polys)
    for p in polys:
        if p.is_zero or K.is_one(p.LC):
            continue
        inverse = K.invert(p.LC)
        candidate = [q.mul_ground(inverse) for q in polys]
        size = _size(candidate)
        if size < best_size:
            best, best_size = candidate, size
    return best


def expression_sum(T: Sequence[Fraction], t: Symbol, body: Expr) -> Expr:
    """``RootSum(T(t), Lambda(t, body))``, the sum of ``body`` over the
    roots ``t`` of ``T`` (rational coefficients, highest first), the
    polynomial with integer coprime coefficients and a positive leading
    one.

    >>> from fractions import Fraction as Q
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.logsums import expression_sum
    >>> t, x = Symbol('t'), Symbol('x')
    >>> expression_sum([Q(1, 2), Q(0), Q(1, 3), Q(1)], t, t**2*log(x - t))
    RootSum(3*t**3 + 2*t + 6, Lambda(t, t**2*log(-t + x)))
    """
    common = 1
    for c in T:
        common = math.lcm(common, Fraction(c).denominator)
    integers = [int(Fraction(c) * common) for c in T]
    content = 0
    for a in integers:
        content = math.gcd(content, a)
    if integers[0] < 0:
        content = -content
    n = len(integers) - 1
    polynomial = add(*[mul(Integer(a // content), pow(t, Integer(n - i))) for i, a in enumerate(integers) if a])
    return RootSum(polynomial, Lambda(t, body), t)


def logarithm_sum(T: Sequence[Fraction], t: Symbol, scale: Rational, argument: Expr) -> Expr:
    """``RootSum(T(t), Lambda(t, scale*t*log(argument)))``, the sum of
    ``scale*t*log(argument)`` over the roots ``t`` of ``T`` (rational
    coefficients, highest first), the polynomial with integer coprime
    coefficients and a positive leading one.

    >>> from fractions import Fraction as Q
    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.integrals.logsums import logarithm_sum
    >>> t, x = Symbol('t'), Symbol('x')
    >>> logarithm_sum([Q(1, 2), Q(0), Q(1, 3), Q(1)], t, Rational(1), x - t)
    RootSum(3*t**3 + 2*t + 6, Lambda(t, t*log(-t + x)))
    """
    return expression_sum(T, t, mul(scale, t, log(argument)))
