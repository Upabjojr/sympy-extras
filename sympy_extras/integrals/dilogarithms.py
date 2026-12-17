"""Definite integrals of logarithms over simple poles, in real dilogarithms.

``log(P(x))*R(x)`` over a range, for rational functions ``P`` and ``R``
whose factors over the field of their coefficients are linear or
quadratic, is evaluated directly between the ends, with no
antiderivative whose branches have to be followed: each term below is a
function which is continuous on the whole range, so that its values at
the two ends give the integral.

On the real line ``log(P)`` is ``log(Abs(P))``, plus ``I*pi`` where ``P <
0``. The partial fractions of ``R`` leave the derivative of a rational
function ``S``, which is integrated by parts into a rational integral
(``log(Abs(P))*S' = (S*log(Abs(P)))' - S*P'/P``), and simple poles
``1/(x - s)``, ``s`` real or one of a pair ``alpha +- I*beta``. With
``log(Abs(P))`` the sum of ``log(Abs(x - r))`` over the zeros ``r`` of
``P``, with their multiplicities, the terms are

- for a real pole ``s``

  .. math::

      \\int \\frac{\\log|x - r|}{x - s}\\,dx = \\log|s - r| \\log|x - s|
          - \\mathrm{Re}\\,\\mathrm{Li}_2\\Bigl(\\frac{x - s}{r - s}\\Bigr),

  which is ``log(Abs(x - s))**2/2`` for ``r = s``. The sum over the
  zeros has the factor ``log(Abs(P(s)))``, and nothing singular is left
  at a pole with ``P(s) = 1``, where the integrand is regular;

- for a pole ``s = alpha + I*beta``, ``beta > 0``, and a real zero ``r``

  .. math::

      \\log|x - r| \\log\\frac{x - s}{r - s}
          + \\mathrm{Li}_2\\Bigl(\\frac{x - r}{s - r}\\Bigr);

- for such a pole and a zero ``r = gamma + I*delta`` on the same side of
  the real line, ``delta > 0``,

  .. math::

      \\tfrac12 \\log^2(x - s)
          + \\mathrm{Li}_2\\Bigl(\\frac{r - s}{x - s}\\Bigr),

  and for its conjugate

  .. math::

      \\log(s - \\bar r)\\log(x - s)
          - \\mathrm{Li}_2\\Bigl(\\frac{x - s}{\\bar r - s}\\Bigr).

No argument of a dilogarithm crosses the cut ``(1, oo)`` for a real
``x``: that of the third form would have to be a real number above 1,
``x``, ``r`` and ``s`` on one line with the real point ``x`` between ``r``
and ``s``, which are on the same side of it; those of the second and of
the last are real at ``x = r`` (the value 0) or at a point between a
pole and a zero on different sides of the line, where they are below 1.
These are the identities of [Lewin]_, chapters 1 and 5, with their
branches fixed on the real line. An integral over a pair of conjugate
poles is ``B`` times the real part plus ``C`` times the imaginary part
of the value at ``s``, for the residue ``(B - I*C)/2``; the value is
written with ``re(polylog(2, u))`` and ``im(polylog(2, u))``, the
elementary parts with real logarithms and arctangents, and the
dilogarithm of a real number above 1 by its inversion formula.

At an infinite end the squares and the first powers of ``log(Abs(x))``
cancel in a convergent integral, and the constant terms are its value
there.

The signs of the discriminants and the order of the real zeros, of the
poles and of the ends are read at a sample of the parameters
(:mod:`.definite` calls the function in each cell of the space of the
parameters, where they are constant, and checks the value against the
quadrature).

The module is native: it works on the core and the typed polynomials,
and SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols, Integer, oo
>>> from sympy_extras.functions import log
>>> from sympy_extras.integrals.dilogarithms import logarithm_over_poles
>>> x = symbols('x')
>>> s = symbols('s', positive=True)
>>> logarithm_over_poles(log(x)/(x**2 + s**2), x, Integer(0), oo)
pi*log(s)/(2*s)

References
==========

.. [Lewin] L. Lewin, *Polylogarithms and Associated Functions*, North
   Holland, 1981.
.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th ed., 2.171, 4.291, 4.295.
"""
from __future__ import annotations

from typing import Final, Optional

import mpmath

from sympy_extras.core._precision import working_digits
from sympy_extras.core.add import Add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import DefinedFunction, diff, expand
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import I, Integer, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.complexes import im, re
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.functions.elementary.trigonometric import atan
from sympy_extras.functions.special.zeta_functions import polylog
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel, factor_list

from .logarithmic import Sample, partial_fraction_terms, polynomial_in, sign_at

__all__ = ['logarithm_over_poles', 'RangeValues', 'Undecided', 'is_zero', 'normal_form']

#: the zeros of the argument and the poles beyond which the value, with
#: a dilogarithm for each pair of them at each end, is not written
_MAX_PAIRS: Final = 12


class Undecided(Exception):
    """The integral diverges, a sign is not known, or a factor has a degree above two."""


class _RealPoint:
    """A real zero or pole, with its ``weight``: the multiplicity of the
    zero, or the residue at the pole."""

    __slots__ = ('point', 'weight')

    def __init__(self, point: Expr, weight: Expr) -> None:
        self.point: Final[Expr] = point
        self.weight: Final[Expr] = weight


class _Pair:
    """A pair ``alpha +- I*beta``, ``beta > 0``: of zeros with the
    multiplicity ``B`` (``C`` is 0), or of poles in ``(B*(x - alpha) +
    C*beta)/((x - alpha)**2 + beta**2)``."""

    __slots__ = ('alpha', 'beta', 'B', 'C')

    def __init__(self, alpha: Expr, beta: Expr, B: Expr, C: Expr) -> None:
        self.alpha: Final[Expr] = alpha
        self.beta: Final[Expr] = beta
        self.B: Final[Expr] = B
        self.C: Final[Expr] = C


class _Fractions:
    """A rational function as the derivative of the rational function
    ``primitive`` and simple poles."""

    __slots__ = ('primitive', 'poles', 'pairs')

    def __init__(self, primitive: Expr, poles: list[_RealPoint], pairs: list[_Pair]) -> None:
        self.primitive: Final[Expr] = primitive
        self.poles: Final[list[_RealPoint]] = poles
        self.pairs: Final[list[_Pair]] = pairs


class _Argument:
    """The argument of a logarithm, ``lead`` times the powers of its
    monic ``factors``, and its zeros."""

    __slots__ = ('expression', 'lead', 'factors', 'real', 'pairs')

    def __init__(self, expression: Expr, lead: Expr, factors: list[_Factor]) -> None:
        self.expression: Final[Expr] = expression
        self.lead: Final[Expr] = lead
        self.factors: Final[list[_Factor]] = factors
        self.real: Final[list[_RealPoint]] = [zero for factor in factors for zero in factor.real]
        self.pairs: Final[list[_Pair]] = [pair for factor in factors for pair in factor.pairs]


class _Factor:
    """A monic linear or quadratic factor with its multiplicity
    ``weight`` (negative in a denominator) and its zeros, of the same
    weight."""

    __slots__ = ('polynomial', 'weight', 'real', 'pairs')

    def __init__(self, polynomial: Expr, weight: Expr, real: list[_RealPoint], pairs: list[_Pair]) -> None:
        self.polynomial: Final[Expr] = polynomial
        self.weight: Final[Expr] = weight
        self.real: Final[list[_RealPoint]] = real
        self.pairs: Final[list[_Pair]] = pairs


class _Complex:
    """The real and the imaginary part of a number."""

    __slots__ = ('real', 'imaginary')

    def __init__(self, real: Expr, imaginary: Expr) -> None:
        self.real: Final[Expr] = real
        self.imaginary: Final[Expr] = imaginary

    def plus(self, other: _Complex) -> _Complex:
        return _Complex(self.real + other.real, self.imaginary + other.imaginary)

    def minus(self, other: _Complex) -> _Complex:
        return _Complex(self.real - other.real, self.imaginary - other.imaginary)

    def times(self, other: _Complex) -> _Complex:
        return _Complex(self.real * other.real - self.imaginary * other.imaginary,
                        self.real * other.imaginary + self.imaginary * other.real)

    def scaled(self, c: Expr) -> _Complex:
        return _Complex(c * self.real, c * self.imaginary)

    def half_square(self) -> _Complex:
        return _Complex((self.real**2 - self.imaginary**2) / 2, self.real * self.imaginary)


_NOTHING: Final = _Complex(S.Zero, S.Zero)


def is_zero(e: Expr) -> bool:
    """Whether ``e`` is zero, by its canonical form."""
    if e == 0:
        return True
    if e.is_number is True and e.is_zero is False:
        return False
    try:
        expanded = expand(e)
        if expanded == 0:
            return True
        if expanded.is_polynomial() and not any(not node.free_symbols for node in expanded.atoms(Pow)) \
                and not expanded.atoms(DefinedFunction) and expanded.free_symbols:
            # (a polynomial with rational coefficients, written out)
            return False
        return cancel(expanded) == 0
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return False


def normal_form(e: Expr) -> Expr:
    """A rational function of the parameters in lowest terms; an
    algebraic one as it is."""
    if not e.free_symbols or not e.is_rational_function():
        return e
    if e.is_polynomial():
        # (what cancel() gives, without its search for signs)
        return expand(e)
    try:
        return cancel(e)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return e


class RangeValues:
    """Signs, zeros and values at the ends of a range, in the cell of
    the ``sample`` of the parameters."""

    def __init__(self, x: Symbol, lower: Expr, upper: Expr, sample: Sample) -> None:
        self.x: Final[Symbol] = x
        self.lower: Final[Expr] = lower
        self.upper: Final[Expr] = upper
        self.sample: Final[Sample] = sample

    # -- signs and elementary parts ----------------------------------------------

    def sign(self, e: Expr) -> int:
        """The sign of ``e``, 0 when it is zero by its canonical form."""
        if is_zero(e):
            return 0
        found = sign_at(e, self.sample)
        if found is None:
            raise Undecided
        return found

    def log_abs(self, e: Expr) -> Expr:
        """``log(Abs(e))`` for ``e`` which is not zero."""
        s = self.sign(e)
        if s == 0:
            raise Undecided
        return log(normal_form(e if s > 0 else -e))

    def number(self, e: Expr) -> mpmath.mpf:
        """The value of a real number at the sample."""
        if e == oo:
            return mpmath.inf
        if e == -oo:
            return -mpmath.inf
        at = e if self.sample is None else e.xreplace(dict(self.sample))
        if not isinstance(at, Expr) or at.free_symbols:
            raise Undecided
        with working_digits(30):
            number = numeric_value(at, mpmath.mp.prec)
            if number is None or abs(mpmath.im(number)) > mpmath.mpf(10)**(-20) * (1 + abs(number)):
                raise Undecided
            return mpmath.mpf(mpmath.re(number))

    def order(self, first: Expr, second: Expr) -> int:
        """The sign of ``first - second``, infinite ends allowed."""
        if first == second:
            return 0
        if first == oo or second == -oo:
            return 1
        if first == -oo or second == oo:
            return -1
        return self.sign(first - second)

    def in_range(self, point: Expr) -> bool:
        """Whether a real point is in the closed range."""
        return self.order(point, self.lower) >= 0 and self.order(point, self.upper) <= 0

    def zeros(self, D: Expr) -> tuple[list[Expr], Optional[tuple[Expr, Expr]]]:
        """The zeros of a linear or quadratic polynomial: the real ones,
        or ``(alpha, beta)`` with ``beta > 0`` for ``alpha +- I*beta``."""
        d = polynomial_in(D, self.x)
        if d is None or d.degree() not in (1, 2):
            raise Undecided
        if d.degree() == 1:
            return [normal_form(-d.nth(0) / d.nth(1))], None
        a, b, c = d.nth(2), d.nth(1), d.nth(0)
        middle = normal_form(-b / (2 * a))
        square = normal_form((b**2 - 4 * a * c) / (4 * a**2))
        s = self.sign(square)
        if s == 0:
            raise Undecided
        if s > 0:
            return [middle - sqrt(square), middle + sqrt(square)], None
        return [], (middle, sqrt(-square))


class _Definite(RangeValues):
    """The values of the terms of the integral at the ends of the range."""

    def dilogarithm(self, u: Expr) -> Expr:
        """The real part of ``polylog(2, u)`` for a real ``u``."""
        u = normal_form(u)
        s = self.sign(u - 1)
        if s <= 0:
            return polylog(2, u)
        return pi**2 / 3 - log(u)**2 / 2 - polylog(2, 1 / u)

    def complex_dilogarithm(self, p: Expr, q: Expr, m: Expr, n: Expr) -> _Complex:
        """``polylog(2, (p + I*q)/(m + I*n))``, never on its cut."""
        if is_zero(q * m - p * n):
            return _Complex(self.dilogarithm(p / m if not is_zero(m) else q / n), S.Zero)
        if is_zero(p) and is_zero(m):
            value = polylog(2, normal_form(q / n))
            return _Complex(value, S.Zero)
        if is_zero(m):
            # ((p + I*q)/(I*n) is (q - I*p)/n)
            argument = normal_form(q / n) - I * normal_form(p / n)
        else:
            argument = (p + I * q) / (m + I * n)
        value = polylog(2, argument)
        return _Complex(re(value), im(value))

    # -- partial fractions ---------------------------------------------------------

    def fractions(self, f: Expr) -> _Fractions:
        """The rational function ``f`` as the derivative of a rational
        function and simple poles."""
        terms = partial_fraction_terms(f, self.x)
        if terms is None:
            raise Undecided
        x = self.x
        primitive: Expr = S.Zero
        poles: list[_RealPoint] = []
        pairs: list[_Pair] = []
        for numerator, D, k in terms:
            if k == 0:
                p = polynomial_in(numerator, x)
                if p is None:
                    raise Undecided
                for (n,), c in p.terms():
                    primitive = primitive + c * x**(n + 1) / (n + 1)
                continue
            d, p = polynomial_in(D, x), polynomial_in(numerator, x)
            if d is None or p is None or d.degree() not in (1, 2) or p.degree() >= d.degree():
                raise Undecided
            if d.degree() == 1:
                if k > 1:
                    primitive = primitive + numerator * D**(1 - k) / ((1 - k) * d.nth(1))
                else:
                    poles.append(_RealPoint(normal_form(-d.nth(0) / d.nth(1)), normal_form(numerator / d.nth(1))))
                continue
            a, b, c = d.nth(2), d.nth(1), d.nth(0)
            B, C = p.nth(1), p.nth(0)
            if k > 1:
                # the reduction of [GR]_ 2.171 down to the first power
                delta = normal_form(4 * a * c - b**2)
                primitive = primitive - B / (2 * a * (k - 1)) * D**(1 - k)
                rest = normal_form(C - B * b / (2 * a))
                for j in range(k, 1, -1):
                    primitive = primitive + rest * (2 * a * x + b) / ((j - 1) * delta * D**(j - 1))
                    rest = normal_form(rest * 2 * a * (2 * j - 3) / ((j - 1) * delta))
                B, C = S.Zero, rest
                if is_zero(C):
                    continue
            real, pair = self.zeros(D)
            if pair is not None:
                alpha, beta = pair
                pairs.append(_Pair(alpha, beta, normal_form(B / a), normal_form((B * alpha + C) / a) / beta))
                continue
            first, second = real
            distance = second - first
            for r, width in ((first, -distance), (second, distance)):
                residue = (normal_form((B * (first + second) / 2 + C) / a) / width + normal_form(B / a) / 2)
                if not is_zero(residue):
                    poles.append(_RealPoint(r, residue))
        return _Fractions(primitive, poles, pairs)

    # -- the integral of a rational function ----------------------------------------

    def _angle(self, y: Expr, pair: _Pair) -> Expr:
        """The inverse tangent of ``(y - alpha)/beta``."""
        if y == oo:
            return pi / 2
        if y == -oo:
            return -pi / 2
        return atan(normal_form((y - pair.alpha) / pair.beta))

    def _modulus(self, y: Expr, pair: _Pair) -> Expr:
        """``log((y - alpha)**2 + beta**2)``, without ``log(y)`` at infinity."""
        if y in (oo, -oo):
            return S.Zero
        if is_zero(y - pair.alpha):
            return 2 * log(pair.beta)
        return log(normal_form(expand((y - pair.alpha)**2 + pair.beta**2)))

    def rational_at(self, parts: _Fractions, y: Expr, cancelled: bool) -> Expr:
        """The primitive of a rational function at ``y``, without
        ``log(Abs(y - s))`` at a pole ``s = y`` when that is
        ``cancelled`` by another term."""
        total = self.rational_function_at(parts.primitive, y)
        for pole in parts.poles:
            if y in (oo, -oo):
                continue
            if is_zero(y - pole.point):
                if not cancelled:
                    raise Undecided
                continue
            total = total + pole.weight * self.log_abs(y - pole.point)
        for pair in parts.pairs:
            total = total + pair.B * self._modulus(y, pair) / 2 + pair.C * self._angle(y, pair)
        return total

    def rational_function_at(self, g: Expr, y: Expr) -> Expr:
        """The value of a rational function, finite, at ``y``."""
        if not g.has(self.x):
            return g
        if y in (oo, -oo):
            numerator, denominator = cancel(g).as_numer_denom()
            p, q = polynomial_in(numerator, self.x), polynomial_in(denominator, self.x)
            if p is None or q is None or p.degree() > q.degree():
                raise Undecided
            return normal_form(p.LC() / q.LC()) if p.degree() == q.degree() else S.Zero
        value = g.subs(self.x, y)
        if value.has(nan, zoo, oo):
            raise Undecided
        return normal_form(value)

    # -- the logarithm over the poles ------------------------------------------------

    def log_abs_at(self, P: _Argument, y: Expr) -> Expr:
        """``log(Abs(P(y)))`` at a finite point ``y``, without the
        ``log(Abs(x - r))`` of the zeros ``r = y``: the logarithm of the
        value of each factor, or of the distances from its zeros where
        one of them is zero or the point is not a rational function of
        the parameters."""
        total = self.log_abs(P.lead)
        for factor in P.factors:
            away = [zero for zero in factor.real if not is_zero(zero.point - y)]
            if len(away) == len(factor.real) and (factor.pairs or y.is_rational_function(*y.free_symbols)):
                total = total + factor.weight * self.log_abs(expand(factor.polynomial.subs(self.x, y)))
                continue
            for zero in away:
                total = total + zero.weight * self.log_abs(y - zero.point)
        return total

    def over_pole(self, pole: _RealPoint, P: _Argument, inside: bool) -> Expr:
        """The integral of ``log(Abs(P))/(x - s)`` for a real ``s``."""
        s = pole.point
        # (with the integrand regular at s: P(s) = 1, which the caller
        # found, and the term with log(Abs(x - s)) is zero)
        constant = S.Zero if inside else self.log_abs_at(P, s)
        meeting: Expr = S.Zero
        for zero in P.real:
            if is_zero(zero.point - s):
                meeting = meeting + zero.weight
        total: Expr = S.Zero
        for y, side in ((self.upper, 1), (self.lower, -1)):
            at: Expr = S.Zero
            if y not in (oo, -oo) and not is_zero(y - s):
                distance = self.log_abs(y - s)
                at = at + constant * distance + meeting * distance**2 / 2
            for zero in P.real:
                if is_zero(zero.point - s):
                    continue
                if y in (oo, -oo):
                    up = (self.sign(zero.point - s) > 0) == (y == oo)
                    square = self.log_abs(zero.point - s)**2 / 2
                    at = at + zero.weight * (square + (-pi**2 / 3 if up else pi**2 / 6))
                else:
                    at = at - zero.weight * self.dilogarithm((y - s) / (zero.point - s))
            for pair in P.pairs:
                if y in (oo, -oo):
                    angle = self._angle(s, pair) + (-pi / 2 if y == oo else pi / 2)
                    at = at + pair.B * (pi**2 / 3 + self._modulus(s, pair)**2 / 4 - angle**2)
                else:
                    value = self.complex_dilogarithm(y - s, S.Zero, pair.alpha - s, pair.beta)
                    at = at - 2 * pair.B * value.real
            total = total + side * at
        return total

    def over_pair(self, pair: _Pair, P: _Argument) -> Expr:
        """The integral of ``log(Abs(P))*(B*(x - alpha) + C*beta)/((x -
        alpha)**2 + beta**2)``."""
        total = _NOTHING
        for y, side in ((self.upper, 1), (self.lower, -1)):
            infinite = y in (oo, -oo)
            at = _NOTHING
            # log(y - s), without log(Abs(y)) at infinity
            here = _Complex(self._modulus(y, pair) / 2, self._angle(y, pair) - pi / 2)
            if P.lead not in (S.One, S.NegativeOne):
                at = at.plus(here.scaled(self.log_abs(P.lead)))
            for zero in P.real:
                r = zero.point
                if infinite:
                    angle = self._angle(r, pair) + (-pi / 2 if y == oo else pi / 2)
                    logarithm = _Complex(-self._modulus(r, pair) / 2, -angle)
                    value = logarithm.half_square().scaled(S.NegativeOne).minus(_Complex(pi**2 / 6, S.Zero))
                elif is_zero(y - r):
                    continue
                else:
                    there = _Complex(self._modulus(r, pair) / 2, self._angle(r, pair) - pi / 2)
                    value = here.minus(there).scaled(self.log_abs(y - r)).plus(
                        self.complex_dilogarithm(y - r, S.Zero, pair.alpha - r, pair.beta))
                at = at.plus(value.scaled(zero.weight))
            for other in P.pairs:
                value = here.half_square()
                apart = other.alpha - pair.alpha
                if not infinite:
                    value = value.plus(self.complex_dilogarithm(apart, other.beta - pair.beta,
                                                                y - pair.alpha, -pair.beta))
                height = normal_form(pair.beta + other.beta)
                turn = pi / 2 if is_zero(apart) else pi / 2 + atan(normal_form(apart / height))
                between = _Complex(log(height) if is_zero(apart) else log(normal_form(expand(apart**2 + height**2))) / 2,
                                   turn)
                value = value.plus(between.times(here))
                if infinite:
                    logarithm = _Complex(-between.real, -turn if y == oo else pi - turn)
                    value = value.plus(logarithm.half_square()).plus(_Complex(pi**2 / 6, S.Zero))
                else:
                    value = value.minus(self.complex_dilogarithm(pair.alpha - y, pair.beta, -apart, height))
                at = at.plus(value.scaled(other.B))
            total = total.plus(at.scaled(side * S.One))
        return pair.B * total.real + pair.C * total.imaginary

    # -- the integral ------------------------------------------------------------------

    def argument(self, expression: Expr) -> _Argument:
        """The argument of a logarithm, a rational function, by its factors."""
        lead: Expr = S.One
        found: list[_Factor] = []
        for part, power in zip(expression.as_numer_denom(), (1, -1)):
            constant, factors = factor_list(part, self.x)
            lead = lead * constant**power
            for factor, m in factors:
                weight = Integer(power * int(m))
                p = polynomial_in(factor, self.x)
                if p is None:
                    raise Undecided
                lead = lead * p.LC()**weight
                if p.degree() == 0:
                    continue
                points, pair = self.zeros(factor)
                found.append(_Factor(expand(factor / p.LC()), weight, [_RealPoint(r, weight) for r in points],
                                     [] if pair is None else [_Pair(pair[0], pair[1], weight, S.Zero)]))
        return _Argument(expression, normal_form(lead), found)

    def logarithm(self, expression: Expr, R: Expr) -> Expr:
        """The integral of ``log(expression)*R``."""
        P = self.argument(cancel(expression))
        if self.lower == -oo or self.upper == oo:
            top, bottom = (polynomial_in(part, self.x) for part in R.as_numer_denom())
            if top is None or bottom is None or bottom.degree() < top.degree() + 2:
                raise Undecided
        parts = self.fractions(R)
        if (len(P.real) + len(P.pairs)) * (len(parts.poles) + len(parts.pairs)) > _MAX_PAIRS:
            raise Undecided
        total: Expr = S.Zero
        if parts.primitive != 0:
            total = total + self._by_parts(parts.primitive, P)
        for pole in parts.poles:
            inside = self.in_range(pole.point)
            if inside and not is_zero(P.expression.subs(self.x, pole.point) - 1):
                # (the integral diverges, but for an argument which is 1 at the pole)
                raise Undecided
            total = total + pole.weight * self.over_pole(pole, P, inside)
        for pair in parts.pairs:
            total = total + self.over_pair(pair, P)
        return total + I * pi * self._where_negative(P, parts)

    def _by_parts(self, primitive: Expr, P: _Argument) -> Expr:
        """The integral of ``log(Abs(P))*S'`` for a rational ``S``."""
        _, denominator = cancel(primitive).as_numer_denom()
        if denominator.has(self.x):
            # (a higher pole in the range: the integral diverges, or is
            # regular there in a way the terms do not show)
            for factor, _ in factor_list(denominator, self.x)[1]:
                if factor.has(self.x) and any(self.in_range(point) for point in self.zeros(factor)[0]):
                    raise Undecided
        rest = self.fractions(cancel(primitive * diff(P.expression, self.x) / P.expression))
        total: Expr = S.Zero
        for y, side in ((self.upper, 1), (self.lower, -1)):
            at = self.rational_function_at(primitive, y)
            if y in (oo, -oo):
                # (S*log(P) tends to 0 with S, which is all of a convergent integral)
                if not is_zero(at):
                    raise Undecided
            elif not is_zero(at):
                total = total + side * at * self.log_abs_at(P, y)
            total = total - side * self.rational_at(rest, y, True)
        return total

    def _where_negative(self, P: _Argument, parts: _Fractions) -> Expr:
        """The integral of the rational function ``parts`` over the part
        of the range on which the argument of the logarithm is negative."""
        inside = [(self.number(zero.point), zero) for zero in P.real
                  if self.order(zero.point, self.lower) > 0 and self.order(zero.point, self.upper) < 0]
        inside.sort(key=lambda item: item[0])
        nodes = [self.lower] + [zero.point for _, zero in inside] + [self.upper]
        total: Expr = S.Zero
        for first, second in zip(nodes[:-1], nodes[1:]):
            sign = self.sign(P.lead)
            for zero in P.real:
                # (the zeros from the end of this piece on are above it)
                odd = isinstance(zero.weight, Integer) and zero.weight.p % 2 == 1
                if odd and self.order(zero.point, second) >= 0:
                    sign = -sign
            if sign < 0:
                total = total + self.rational_at(parts, second, False) - self.rational_at(parts, first, False)
        return total


def _logarithm_terms(f: Expr, x: Symbol) -> Optional[list[tuple[Optional[Expr], Expr]]]:
    """``f`` as a sum of rational functions of ``x``, each with the
    argument of the logarithm it is multiplied by (``None`` for the
    rational term); ``None`` for another shape."""
    expanded = f if not isinstance(f, Mul) or not any(isinstance(part, Add) and part.has(Log) for part in f.args) \
        else expand(f)
    found: list[tuple[Optional[Expr], Expr]] = []
    for term in Add.make_args(expanded):
        argument: Optional[Expr] = None
        rest: Expr = S.One
        for factor in Mul.make_args(term):
            if isinstance(factor, Log) and factor.has(x) and argument is None:
                inner = factor.args[0]
                if not isinstance(inner, Expr) or not inner.is_rational_function(x):
                    return None
                argument = inner
            else:
                rest = rest * factor
        if not rest.is_rational_function(x) or any(node.has(x) for node in rest.atoms(Log)):
            return None
        for i, (other, g) in enumerate(found):
            if other == argument:
                found[i] = (other, g + rest)
                break
        else:
            found.append((argument, rest))
    return found


def logarithm_over_poles(f: Expr, x: Symbol, lower: Expr, upper: Expr, sample: Sample = None) -> Optional[Expr]:
    """``Integral(f, (x, lower, upper))`` for a sum ``f`` of logarithms
    of rational functions times rational functions, ``lower < upper``,
    in real logarithms, arctangents and dilogarithms; ``None`` for
    another shape, a factor of a degree above two which is not a product
    over the field of the coefficients, or a term which diverges. The signs on which
    the form depends are known from the assumptions of the symbols, or
    read at the ``sample`` of the parameters: the value is then that of
    the cell of the sample.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.dilogarithms import logarithm_over_poles
    >>> x = symbols('x')
    >>> s = symbols('s', positive=True)
    >>> logarithm_over_poles(log(x + s)/(x + s + 1), x, Integer(0), Integer(1))
    -log(s + 1)**2/2 + log(s + 2)**2/2 - polylog(2, 1/(s + 1)) + polylog(2, 1/(s + 2))
    >>> logarithm_over_poles(log(x - 2)/x, x, Integer(0), Integer(1)) is None
    True
    """
    if not f.has(Log) or any(isinstance(node.base, Log) for node in f.atoms(Pow) if isinstance(node, Pow)):
        return None
    terms = _logarithm_terms(f, x)
    if terms is None:
        return None
    integral = _Definite(x, lower, upper, sample)
    total: Expr = S.Zero
    try:
        for argument, g in terms:
            # (the factors without x may have logarithms of their own)
            constant, factor = g.as_independent(x, as_Add=False)
            rational = cancel(factor)
            if rational == 0:
                continue
            if argument is None:
                parts = integral.fractions(rational)
                for pole in parts.poles:
                    if integral.in_range(pole.point):
                        return None
                total = total + constant * (integral.rational_at(parts, upper, False)
                                            - integral.rational_at(parts, lower, False))
            else:
                total = total + constant * integral.logarithm(argument, rational)
    except (Undecided, BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return None
    return None if total.has(nan, zoo, oo) else total
