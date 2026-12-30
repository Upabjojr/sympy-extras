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

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core._precision import working_digits
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Lambda, expand, expand_mul
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.complexes import Im, Re
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions.elementary.trigonometric import atan
from sympy_extras.polys import densebasic
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.euclidtools import dup_resultant
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.polytools import factor, factor_list
from sympy_extras.polys.rootoftools import RootSum

__all__ = ['rootsum_form', 'rootsum_choice', 'written_explicitly', 'root_field', 'trace', 'trace_of_fraction',
           'element_expr', 'poly_expr', 'expression_sum', 'logarithm_sum', 'smallest_scaling', 'RealRadicals',
           'real_logarithm', 'normal_radicals']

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


# The real form of logarithms with complex coefficients

def normal_radicals(e: Expr) -> Expr:
    """``e`` with every power of an integer with two prime factors or more
    to a fractional exponent written as the product of the powers of its
    primes (``12**(1/3)`` as ``2**(2/3)*3**(1/3)``), so that the terms of
    the same number written differently (``18**(1/3)`` and
    ``2**(1/3)*3**(2/3)``) are collected.

    >>> from sympy_extras.core import Integer, Rational, Symbol
    >>> from sympy_extras.integrals.logsums import normal_radicals
    >>> x = Symbol('x')
    >>> e = Integer(18)**Rational(1, 3)*x/6 + Integer(2)**Rational(1, 3)*Integer(3)**Rational(2, 3)*x/3
    >>> normal_radicals(e)
    2**(1/3)*3**(2/3)*x/2
    """
    from sympy_extras.ntheory.factor_ import factorint
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        base, exponent = node.base, node.exp
        if isinstance(base, Integer) and base.p > 1 and isinstance(exponent, Rational) \
                and not isinstance(exponent, Integer):
            primes = factorint(base.p)
            if len(primes) > 1:
                rule[node] = mul(*[pow(Integer(p), mul(Integer(k), exponent)) for p, k in primes.items()])
    if not rule:
        return e
    return as_expr(e._xreplace_evaluated(rule))


#: the rational points at which a real domain of the radicals is sought
_SAMPLE_POINTS: Final[tuple[Fraction, ...]] = tuple(
    Fraction(p) for p in ('1/2', '2', '3', '5', '10', '1/3', '-1/2', '-2', '-3', '-5', '-10', '3/2', '7/10',
                          '100', '1/10', '-1/10', '-3/2', '-100'))


class RealRadicals:
    """The variable `x` and the radicals `g_k = b_k^{1/q_k}` of a real
    integrand as real symbols: ``X`` for `x` and ``radicals`` the tuples
    ``(W_k, b_k, q_k, g_k)``, `b_k` written in ``X`` and the `W` of the
    radicals before (nested radicals), `g_k` the radical as an
    expression in ``x``. On an interval of `x` where every `b_k` is
    positive, the principal radicals are real, so that the real part of
    a logarithm written in these symbols, taken as if they were real
    (:func:`real_logarithm`), is a real function whose derivative is the
    real part of the derivative of the logarithm.

    >>> from sympy_extras.core import Dummy, Symbol, sqrt
    >>> from sympy_extras.integrals.logsums import RealRadicals
    >>> x = Symbol('x')
    >>> X, W = Dummy('x', real=True), Dummy('w', real=True)
    >>> real = RealRadicals(x, X, [(W, X + 1, 2, sqrt(x + 1))])
    >>> real.real_point()
    1/2
    >>> real.back(W**2 + X)
    2*x + 1
    """

    def __init__(self, x: Symbol, X: Symbol, radicals: list[tuple[Symbol, Expr, int, Expr]]) -> None:
        self.x: Final[Symbol] = x
        self.X: Final[Symbol] = X
        self.radicals: Final[list[tuple[Symbol, Expr, int, Expr]]] = radicals
        back: dict[Basic, Basic] = {X: x}
        for W, _, _, original in radicals:
            back[W] = original
        self._back: Final[dict[Basic, Basic]] = back
        self._point: Optional[Fraction] = None
        self._point_known = False

    def back(self, e: Expr) -> Expr:
        """``e`` in ``x`` and the radicals themselves."""
        return as_expr(e._xreplace_evaluated(self._back))

    def real_point(self) -> Optional[Fraction]:
        """A rational `x` at which every radical is a positive real
        number (so that they are on an interval around it), or ``None``
        when none of a few sample points is one."""
        if self._point_known:
            return self._point
        self._point_known = True
        for point in _SAMPLE_POINTS:
            values = {self.x: Rational(point.numerator, point.denominator)}
            for _, _, _, original in self.radicals:
                value = reliable_complex(original, 20, values)
                if value is None or abs(value.imag) > 1e-15 or value.real <= 1e-15:
                    break
            else:
                self._point = point
                return point
        return None

    def _reduced(self, p: Expr) -> Expr:
        """The polynomial ``p`` in ``X`` and the `W` with every power
        `W_k^j`, `j \\ge q_k`, reduced by `W_k^{q_k} = b_k` when `b_k` is a
        polynomial (the last radicals first, whose bases hold the earlier
        ones)."""
        others = [self.X] + [W for W, _, _, _ in self.radicals]
        for W, base, q, _ in reversed(self.radicals):
            if not base.is_polynomial(*others):
                continue
            collected: dict[int, list[Expr]] = {}
            for term in Add.make_args(expand(p)):
                k = 0
                rest: list[Expr] = []
                for factor_ in Mul.make_args(term):
                    if factor_ == W:
                        k += 1
                    elif isinstance(factor_, Pow) and factor_.base == W and isinstance(factor_.exp, Integer) \
                            and factor_.exp.p >= 0:
                        k += factor_.exp.p
                    elif factor_.has(W):
                        return p
                    else:
                        rest.append(factor_)
                collected.setdefault(k, []).append(mul(*rest))
            if all(k < q for k in collected):
                continue
            p = expand(add(*[mul(add(*terms), pow(W, Integer(k % q)), pow(base, Integer(k // q)))
                             for k, terms in collected.items()]))
        return p

    def log_of_factors(self, p: Expr) -> Expr:
        """``log(p)`` for the polynomial ``p`` in ``X`` and the `W`, as the
        sum of the logarithms of its irreducible factors once reduced
        modulo the relations of the radicals (the constant factor, a
        constant of integration, dropped)."""
        reduced = self._reduced(expand(p))
        symbols_ = [self.X] + [W for W, _, _, _ in self.radicals]
        if not reduced.has(*symbols_):
            return Integer(0)
        if any(isinstance(node, Pow) and not node.free_symbols for node in reduced.atoms(Pow)):
            # algebraic coefficients: not factored
            return log(reduced)
        try:
            coefficient, factors = factor_list(reduced, *symbols_)
        except (ValueError, TypeError, NotImplementedError, ArithmeticError):
            return log(reduced)
        total = add(*[mul(multiplicity, log(factor_)) for factor_, multiplicity in factors])
        if coefficient.has(*symbols_):
            # a polynomial with algebraic coefficients is not factored
            total = add(total, log(coefficient))
        return total

    def runs(self, expressions: list[Expr]) -> Optional[list[list[list[mpmath.mpf]]]]:
        """The values of ``expressions`` (real, in ``X`` and the `W`) at
        the points of :func:`_sign_points` inside the real domain (where
        every radical is a positive real number), by runs of neighbouring
        points; ``None`` when one has no numerical value there or is not
        real."""
        from .definite import _numeric_function
        try:
            functions = [_numeric_function(self.back(e), self.x) for e in expressions]
            radicals = [_numeric_function(original, self.x) for _, _, _, original in self.radicals]
        except ValueError:
            return None
        runs: list[list[list[mpmath.mpf]]] = []
        run: list[list[mpmath.mpf]] = []
        with working_digits(30):
            for point in _sign_points():
                try:
                    inside = all(_positive(r(point)) for r in radicals)
                    values = [mpmath.mpc(f(point)) for f in functions] if inside else None
                except (ValueError, ZeroDivisionError, ArithmeticError):
                    return None
                if values is None:
                    if run:
                        runs.append(run)
                    run = []
                    continue
                if any(abs(v.imag) > 1e-15 * max(abs(v), 1) for v in values):
                    return None
                run.append([v.real for v in values])
        if run:
            runs.append(run)
        return runs

    def arctangent(self, numerator: Expr, denominator: Expr) -> Expr:
        """An argument of ``denominator + I*numerator`` up to a piecewise
        constant: ``atan(N'/D')`` with ``D' = D + t*N`` and ``N' = N -
        t*D`` (the argument of ``(D + I*N)*(1 - I*t)``) for the first
        ``t`` of :data:`_ROTATIONS` (``t`` infinite: ``-atan(D/N)``) with
        the fewest changes of sign of ``D'`` at the points of the real
        domain of :meth:`runs`, away from the zeros and poles of ``D +
        I*N`` (:func:`_through_zero`), so that the arctangent jumps the
        fewest times there; ``atan(N/D)`` first. The choice of the form
        only: all are antiderivatives of the same function wherever they
        are defined (a zero of ``D'`` between two neighbouring points, or
        beyond the last one, is not seen)."""
        def written(a: Expr, b: Expr) -> Expr:
            try:
                return atan(factor(a) / factor(b))
            except (ValueError, TypeError, NotImplementedError, ArithmeticError):
                return atan(a / b)
        found = self.runs([numerator, denominator])
        if found is None:
            return written(numerator, denominator)
        runs = [part for run in found for part in _through_zero(run)]
        best: Optional[Fraction] = Fraction(0)
        fewest = sum(_sign_changes(run, best) for run in runs)
        for t in _ROTATIONS:
            if not fewest:
                break
            changes = sum(_sign_changes(run, t) for run in runs)
            if changes < fewest:
                best, fewest = t, changes
        if best is None:
            return -written(denominator, numerator)
        if best == 0:
            return written(numerator, denominator)
        r = Rational(best.numerator, best.denominator)
        return written(expand(numerator - r * denominator), expand(denominator + r * numerator))


def _through_zero(run: list[list[mpmath.mpf]]) -> list[list[list[mpmath.mpf]]]:
    """The run of values ``[N, D]`` cut where ``D + I*N`` turns by more
    than ``2.5`` radians between two neighbouring points (it passes near
    zero: a zero or a pole of the function, where every argument jumps)."""
    parts: list[list[list[mpmath.mpf]]] = []
    part: list[list[mpmath.mpf]] = []
    before: Optional[mpmath.mpf] = None
    for n, d in run:
        angle = mpmath.atan2(n, d)
        if before is not None:
            turn = angle - before
            while turn > mpmath.pi:
                turn -= 2 * mpmath.pi
            while turn <= -mpmath.pi:
                turn += 2 * mpmath.pi
            if abs(turn) > 2.5:
                parts.append(part)
                part = []
        part.append([n, d])
        before = angle
    if part:
        parts.append(part)
    return parts


def _sign_changes(run: list[list[mpmath.mpf]], t: Optional[Fraction]) -> int:
    """How many times ``D + t*N`` (``N`` when ``t`` is ``None``) changes
    sign along the values ``[N, D]`` of a run."""
    previous = 0
    changes = 0
    for n, d in run:
        value = n if t is None else d + n * mpmath.mpf(t.numerator) / t.denominator
        if abs(value) < 1e-20 * max(abs(n), abs(d), 1):
            continue
        sign = 1 if value > 0 else -1
        if previous and sign != previous:
            changes += 1
        previous = sign
    return changes


#: the slopes ``t`` of the rotations tried for an arctangent (``None``
#: infinite), the simplest first
_ROTATIONS: Final[tuple[Optional[Fraction], ...]] = (
    Fraction(0), None, Fraction(1), Fraction(-1), Fraction(2), Fraction(-2), Fraction(1, 2), Fraction(-1, 2),
    Fraction(3), Fraction(-3), Fraction(1, 3), Fraction(-1, 3))


def _positive(value: object) -> bool:
    """Whether the mpmath number ``value`` is a positive real number."""
    z = mpmath.mpc(value)
    return bool(z.real > 0 and abs(z.imag) <= 1e-15 * abs(z))


#: the points at which the sign of the arguments of an arctangent is read:
#: ``tan`` of a grid of the angles in ``(-pi/2, pi/2)``, which covers the
#: real line (denser near the origin), and ``+-10**k`` beyond it
_SIGN_GRID: Final[int] = 600


def _sign_points() -> list[mpmath.mpf]:
    """The points of the real line at which the signs are read, in
    increasing order."""
    points = [mpmath.tan(mpmath.pi * (mpmath.mpf(j) + mpmath.mpf(1) / 2) / _SIGN_GRID - mpmath.pi / 2)
              for j in range(_SIGN_GRID)]
    tail = [mpmath.mpf(10)**k for k in range(3, 13)]
    return [-p for p in reversed(tail)] + points + tail


def real_logarithm(c: Expr, U: Expr, V: Expr, real: RealRadicals) -> Optional[Expr]:
    """The real part of ``c*log(U/V)`` where `x` and the radicals of
    ``real`` are real, written in `x` and the radicals: with `c = c_r +
    i c_i`, `U = U_r + i U_i` and `V = V_r + i V_i` (polynomials in the
    real symbols of ``real`` with algebraic coefficients),

    .. math:: \\frac{c_r}{2} \\left(\\log(U_r^2 + U_i^2) - \\log(V_r^2 + V_i^2)
              \\right) - c_i (\\arg U - \\arg V),

    the logarithms of the moduli split into the factors of the norms
    (:meth:`RealRadicals.log_of_factors`), the arguments as arctangents
    (:meth:`RealRadicals.arctangent`), a constant argument (`U_r` or
    `U_i` zero) dropped. When the derivative of a sum of logarithms is
    real on an interval of the real domain (a real integrand), the sum of
    their real parts is an antiderivative there, hence everywhere: its
    derivative and the integrand are algebraic functions of `x` and the
    radicals which agree on an interval. ``None`` when no real domain is
    found or a real and an imaginary part are not separated.

    >>> from sympy_extras.core import Dummy, I, Rational, Symbol, sqrt
    >>> from sympy_extras.integrals.logsums import RealRadicals, real_logarithm
    >>> x = Symbol('x')
    >>> X, W = Dummy('x', real=True), Dummy('w', real=True)
    >>> real = RealRadicals(x, X, [(W, X**2 + 2, 2, sqrt(x**2 + 2))])
    >>> real_logarithm(I/2, 1 - I*X*W, X**2 + 1, real)
    atan(x*sqrt(x**2 + 2))/2
    """
    if real.real_point() is None:
        return None
    c_r, c_i = c.as_real_imag()
    U_r, U_i = (expand(part) for part in expand(U).as_real_imag())
    V_r, V_i = (expand(part) for part in expand(V).as_real_imag())
    if any(part.has(Re, Im, I) for part in (c_r, c_i, U_r, U_i, V_r, V_i)):
        return None
    contribution: Expr = Integer(0)
    if c_r != 0:
        contribution = add(contribution, mul(c_r, Rational(1, 2),
                                             add(real.log_of_factors(add(pow(U_r, Integer(2)), pow(U_i, Integer(2)))),
                                                 mul(Integer(-1), real.log_of_factors(
                                                     add(pow(V_r, Integer(2)), pow(V_i, Integer(2))))))))
    if c_i != 0:
        for numerator, denominator, sign in ((U_i, U_r, Integer(-1)), (V_i, V_r, Integer(1))):
            if numerator != 0 and denominator != 0:
                contribution = add(contribution, mul(sign, c_i, real.arctangent(numerator, denominator)))
    total = add(*[expand_mul(part, deep=False) for part in Add.make_args(contribution)])
    return real.back(total)
