"""Definite integrals with the square root of a quadratic, in real forms.

``R(x)*Q(x)**(n/2)`` over a range, for a rational function ``R`` and a
polynomial ``Q`` of degree one or two, or the product of such half-integer
powers of polynomials whose product has a degree of at most two, is
evaluated directly between the ends. The range is cut at the real zeros
of the radicands. On a piece each radicand ``u`` keeps its sign, and its
principal half power ``u**(n/2)`` is ``Abs(u)**(n/2)``, times ``I**n``
where ``u < 0``, so that the integrand is a constant power of ``I`` times
``R1(x)/sqrt(Q)`` with ``Q > 0`` on the piece. With ``Q = A*x**2 + B*x +
C``, the partial fractions of ``R1`` are reduced to first powers
([GR]_ 2.263, 2.264, 2.268)

.. math::

    n A \\int \\frac{x^n}{\\sqrt Q} &= x^{n-1} \\sqrt Q
        - (n - \\tfrac12) B \\int \\frac{x^{n-1}}{\\sqrt Q}
        - (n - 1) C \\int \\frac{x^{n-2}}{\\sqrt Q}, \\\\
    (k - 1) Q(s) \\int \\frac{dx}{(x-s)^k \\sqrt Q} &=
        -\\frac{\\sqrt Q}{(x-s)^{k-1}}
        - (k - \\tfrac32) Q'(s) \\int \\frac{dx}{(x-s)^{k-1} \\sqrt Q}
        - (k - 2) A \\int \\frac{dx}{(x-s)^{k-2} \\sqrt Q},

(the second also for a zero ``s`` of ``Q``, where it gives the integral of
the power ``k - 1``), and the integrals which are left are, for a pole
``s`` outside the range, ([GR]_ 2.261, 2.266)

.. math::

    \\int \\frac{dx}{\\sqrt Q} &= \\frac{1}{\\sqrt A} \\log|2 \\sqrt{A Q} + Q'(x)|
        \\quad (A > 0), \\qquad
        -\\frac{1}{\\sqrt{-A}} \\arcsin\\frac{Q'(x)}{\\sqrt{B^2 - 4AC}} \\quad (A < 0), \\\\
    \\int \\frac{dx}{(x - s) \\sqrt Q} &= -\\frac{1}{\\sqrt{W}}
        \\log\\left|\\frac{2W + Q'(s)(x - s) + 2\\sqrt{W Q}}{x - s}\\right| \\quad (W = Q(s) > 0), \\\\
        &= \\frac{1}{\\sqrt{-W}} \\arctan\\frac{2W + Q'(s)(x - s)}{2 \\sqrt{-W Q}} \\quad (W < 0).

The arguments of these logarithms vanish nowhere unless ``Q`` is a
square, so that every term is continuous on a piece, and their signs do
not change with the parameters while the discriminant of ``Q``, the
order of its zeros, of the poles and of the ends, and the sign of ``W``
do not: they are read at a sample of the parameters, as those are
(:mod:`.definite` calls the function in each cell of the space of the
parameters and checks the value against the quadrature). A pair of
complex poles has no value here.

The module is native: it works on the core and the typed polynomials,
and SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols, sqrt, Integer, Rational
>>> from sympy_extras.integrals.quadraticradicals import quadratic_radical_integral
>>> x, a = symbols('x a', real=True)
>>> f = 1/((x + 2)*sqrt(a - x**2))
>>> quadratic_radical_integral(f, x, Integer(0), Integer(1), {a: Integer(2)})
-atan(sqrt(a)/sqrt(4 - a))/sqrt(4 - a) + atan((2*a + 4)/(2*sqrt(4 - a)*sqrt(a - 1)))/sqrt(4 - a)

References
==========

.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th ed., 2.26.
"""
from __future__ import annotations

from typing import Final, Optional

import mpmath

from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.trigonometric import asin, atan
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel, factor_list

from .dilogarithms import RangeValues, Undecided, is_zero, normal_form
from .logarithmic import Sample, partial_fraction_terms, polynomial_in

__all__ = ['quadratic_radical_integral']

#: the powers of a pole and of the variable beyond which the reduction is not written
_MAX_POWER: Final = 8


class _Quadratic:
    """``A*x**2 + B*x + C``, positive on the piece; ``C`` at the origin
    ``s`` by :meth:`at`."""

    __slots__ = ('expression', 'A', 'B', 'C')

    def __init__(self, expression: Expr, A: Expr, B: Expr, C: Expr) -> None:
        self.expression: Final[Expr] = expression
        self.A: Final[Expr] = A
        self.B: Final[Expr] = B
        self.C: Final[Expr] = C

    def at(self, s: Expr) -> Expr:
        return normal_form(expand(self.A * s**2 + self.B * s + self.C))

    def slope(self, s: Expr) -> Expr:
        return normal_form(expand(2 * self.A * s + self.B))


class _Piece(RangeValues):
    """The integral of ``R1(x)/sqrt(Q)`` between two points of the
    range, ``Q > 0`` between them."""

    def __init__(self, x: Symbol, lower: Expr, upper: Expr, Q: _Quadratic, sample: Sample) -> None:
        RangeValues.__init__(self, x, lower, upper, sample)
        self.Q: Final[_Quadratic] = Q
        #: the roots and the integrals of the first powers by the symbols
        #: which stand for them in the reduction, whose result is linear
        #: in each of them
        self._named: Final[dict[Dummy, Expr]] = {}

    def _name(self, e: Expr) -> Expr:
        """The symbol which stands for ``e``."""
        if e.is_number is True and isinstance(e, Rational):
            return e
        for symbol, named in self._named.items():
            if named == e:
                return symbol
        symbol = Dummy('e%d' % len(self._named))
        self._named[symbol] = e
        return symbol

    def _collected(self, total: Expr) -> Expr:
        """``total`` with one coefficient for each root and integral."""
        rest = expand(total)
        found: Expr = S.Zero
        for symbol, e in self._named.items():
            coefficient = rest.coeff(symbol, 1)
            rest = rest - expand(coefficient * symbol)
            found = found + normal_form(coefficient) * e
        rest = expand(rest)
        if rest.free_symbols & set(self._named):
            raise Undecided
        return found + normal_form(rest)

    def _root(self, y: Expr) -> Expr:
        """``sqrt(Q(y))`` at an end of the piece."""
        value = self.Q.at(y)
        return S.Zero if is_zero(value) else sqrt(value)

    def _algebraic(self, y: Expr, s: Expr, k: int) -> Expr:
        """``sqrt(Q)/(y - s)**k``, ``k >= 1``."""
        if y in (oo, -oo):
            if k == 1:
                # (a linear Q grows like the root of y)
                return S.Zero if is_zero(self.Q.A) else (sqrt(self.Q.A) if y == oo else -sqrt(self.Q.A))
            return S.Zero
        if is_zero(y - s):
            raise Undecided
        return self._name(self._root(y)) / (y - s)**k

    def _over_distance(self, y: Expr, s: Expr, W: Expr, sign: int) -> Expr:
        """The primitive of ``1/((x - s)*sqrt(Q))`` at ``y``."""
        slope = self.Q.slope(s)
        root = sqrt(W if sign > 0 else -W)
        if y in (oo, -oo):
            side = 1 if y == oo else -1
            if is_zero(self.Q.A):
                # (Q'(s)*(x - s) over x - s, the root is of a lower order)
                if sign > 0:
                    return -self.log_abs(slope) / root
                raise Undecided
            steep = sqrt(self.Q.A)
            if sign > 0:
                return -self.log_abs(slope + side * 2 * root * steep) / root
            return atan(side * slope / (2 * root * steep)) / root
        at = self._root(y)
        top = normal_form(expand(2 * W + slope * (y - s)))
        if sign > 0:
            return -(self.log_abs(top + 2 * root * at) - self.log_abs(y - s)) / root
        if at == 0:
            return self.sign(top) * S.Pi / (2 * root)
        return atan(top / (2 * root * at)) / root

    def over_powers(self, s: Expr, k: int) -> Expr:
        """The integral of ``1/((x - s)**k*sqrt(Q))``."""
        if k == 0:
            return self.powers(0)
        W, slope = self.Q.at(s), self.Q.slope(s)
        if k > _MAX_POWER:
            raise Undecided
        if is_zero(W):
            # (the identity of the power k + 1, in which Q(s) is zero)
            if is_zero(slope):
                raise Undecided
            total = -(self._algebraic(self.upper, s, k) - self._algebraic(self.lower, s, k))
            if k > 1:
                total = total - (k - 1) * self.Q.A * self.over_powers(s, k - 1)
            return total / ((k - S.Half) * slope)
        if k == 1:
            sign = self.sign(W)
            return self._name(self._over_distance(self.upper, s, W, sign)
                              - self._over_distance(self.lower, s, W, sign))
        total = -(self._algebraic(self.upper, s, k - 1) - self._algebraic(self.lower, s, k - 1))
        if not is_zero(slope):
            total = total - (k - Rational(3, 2)) * slope * self.over_powers(s, k - 1)
        if k > 2 and not is_zero(self.Q.A):
            total = total - (k - 2) * self.Q.A * self.over_powers(s, k - 2)
        return total / ((k - 1) * W)

    def _primitive(self, y: Expr) -> Expr:
        """The primitive of ``1/sqrt(Q)`` at ``y``, for ``A`` not zero."""
        A, slope = self.Q.A, self.Q.slope(y)
        if self.sign(A) > 0:
            return self.log_abs(2 * sqrt(A) * self._root(y) + slope) / sqrt(A)
        discriminant = normal_form(self.Q.B**2 - 4 * A * self.Q.C)
        return -asin(slope / sqrt(discriminant)) / sqrt(-A)

    def powers(self, n: int) -> Expr:
        """The integral of ``x**n/sqrt(Q)`` over a finite piece."""
        if self.lower == -oo or self.upper == oo or n > _MAX_POWER:
            raise Undecided
        A, B, C = self.Q.A, self.Q.B, self.Q.C
        if is_zero(A):
            # ((n + 1/2)*B*M(n) = x**n*sqrt(Q) - n*C*M(n - 1))
            total = self._monomial(n)
            if n > 0:
                total = total - n * C * self.powers(n - 1)
            return total / ((n + S.Half) * B)
        if n == 0:
            return self._name(self._primitive(self.upper) - self._primitive(self.lower))
        total = self._monomial(n - 1) - (n - S.Half) * B * self.powers(n - 1)
        if n > 1:
            total = total - (n - 1) * C * self.powers(n - 2)
        return total / (n * A)

    def _monomial(self, n: int) -> Expr:
        return self.upper**n * self._name(self._root(self.upper)) - self.lower**n * self._name(self._root(self.lower))

    def _over_radicand(self, k: int, b: Expr, c: Expr) -> Expr:
        """The integral of ``(b*x + c)/Q**(k + 1/2)`` for ``Q`` with no
        zero at the ends ([GR]_ 2.263)."""
        A, B, C = self.Q.A, self.Q.B, self.Q.C
        delta = normal_form(4 * A * C - B**2)
        if is_zero(delta) or is_zero(A):
            raise Undecided
        total = -b / (A * (2 * k - 1)) * (self._root_power(self.upper, k) - self._root_power(self.lower, k))
        rest = normal_form(c - b * B / (2 * A))
        for j in range(k, 0, -1):
            values = [self._slope_over_root(y, j) for y in (self.upper, self.lower)]
            total = total + 2 * rest * (values[0] - values[1]) / ((2 * j - 1) * delta)
            rest = normal_form(rest * 8 * A * (j - 1) / ((2 * j - 1) * delta))
        return total

    def _root_power(self, y: Expr, k: int) -> Expr:
        """``Q(y)**(1/2 - k)``."""
        if y in (oo, -oo):
            return S.Zero
        root = self._root(y)
        if root == 0:
            raise Undecided
        return self._name(root) / self.Q.at(y)**k

    def _slope_over_root(self, y: Expr, k: int) -> Expr:
        """``Q'(y)*Q(y)**(1/2 - k)``."""
        if y in (oo, -oo):
            if k > 1:
                return S.Zero
            return 2 * sqrt(self.Q.A) if y == oo else -2 * sqrt(self.Q.A)
        return self.Q.slope(y) * self._root_power(y, k)

    def integral(self, R1: Expr) -> Expr:
        """The integral of ``R1/sqrt(Q)``."""
        terms = partial_fraction_terms(R1, self.x)
        if terms is None:
            raise Undecided
        total: Expr = S.Zero
        for numerator, D, k in terms:
            p = polynomial_in(numerator, self.x)
            if p is None:
                raise Undecided
            if k == 0:
                for (n,), c in p.terms():
                    total = total + c * self.powers(int(n))
                continue
            d = polynomial_in(D, self.x)
            if d is None or p.degree() >= d.degree():
                raise Undecided
            if d.degree() == 1:
                s = normal_form(-d.nth(0) / d.nth(1))
                self._outside(s)
                total = total + numerator / d.nth(1)**k * self.over_powers(s, k)
                continue
            if d.degree() == 2:
                ratio = normal_form(d.nth(2) / self.Q.A) if not is_zero(self.Q.A) else S.Zero
                if ratio != 0 and is_zero(expand(D - ratio * self.Q.expression)):
                    total = total + self._over_radicand(k, p.nth(1), p.nth(0)) / ratio**k
                    continue
            if k > 1:
                raise Undecided
            real, pair = self.zeros(D)
            if pair is not None:
                raise Undecided
            B, C = p.nth(1) / d.nth(2), p.nth(0) / d.nth(2)
            first, second = real
            width = second - first
            for s, distance in ((first, -width), (second, width)):
                self._outside(s)
                total = total + (B * s + C) / distance * self.over_powers(s, 1)
        return self._collected(total)

    def _outside(self, s: Expr) -> None:
        """The pole is not in the closed piece, where the integral
        diverges (at a zero of ``Q`` at an end too)."""
        if self.in_range(s):
            raise Undecided


def _half_powers(f: Expr, x: Symbol) -> Optional[tuple[Expr, list[tuple[Expr, int]]]]:
    """``f`` as ``(R, [(u, n), ...])`` for ``R*u**(n/2)*...`` with odd
    ``n`` and polynomials ``u``, ``R`` a rational function; ``None`` for
    another shape."""
    nodes = [node for node in f.atoms(Pow) if isinstance(node, Pow) and node.has(x)
             and isinstance(node.exp, Rational) and node.exp.q != 1]
    if not nodes or any(not isinstance(node.exp, Rational) or node.exp.q != 2 for node in nodes):
        return None
    found: list[tuple[Expr, int]] = []
    rest: Expr = S.One
    for factor in Mul.make_args(f):
        if isinstance(factor, Pow) and isinstance(factor.exp, Rational) and factor.exp.q == 2 and factor.has(x):
            if polynomial_in(factor.base, x) is None:
                return None
            found.append((factor.base, int(factor.exp.p)))
        else:
            rest = rest * factor
    if not found or any(isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q != 1
                        and node.has(x) for node in rest.atoms(Pow)) or not rest.is_rational_function(x):
        return None
    return rest, found


def quadratic_radical_integral(f: Expr, x: Symbol, lower: Expr, upper: Expr, sample: Sample = None) -> Optional[Expr]:
    """``Integral(f, (x, lower, upper))``, ``lower < upper``, for a
    rational function times half-integer powers of polynomials whose
    product has a degree of at most two in ``x``, in real logarithms and
    inverse trigonometric functions (times a power of ``I`` where the
    radicand is negative); ``None`` for another shape, with a pair of
    complex poles, or when the integral diverges. The signs on which
    the form depends are known from the assumptions of the symbols, or
    read at the ``sample`` of the parameters: the value is then that of
    the cell of the sample.

    >>> from sympy_extras.core import symbols, sqrt, Integer, oo
    >>> from sympy_extras.integrals.quadraticradicals import quadratic_radical_integral
    >>> x = symbols('x')
    >>> quadratic_radical_integral(1/(x*sqrt(x**2 + 1)), x, Integer(1), oo)
    -log(2) + log(2 + 2*sqrt(2))
    >>> quadratic_radical_integral(1/(x*sqrt(x**2 + 1)), x, Integer(0), oo) is None
    True
    """
    parts = _half_powers(f, x)
    if parts is None:
        return None
    R, radicands = parts
    product: Expr = S.One
    for u, _ in radicands:
        product = product * u
    whole = polynomial_in(expand(product), x)
    if whole is None or whole.degree() not in (1, 2):
        return None
    constant, rational = R.as_independent(x, as_Add=False)
    values = RangeValues(x, lower, upper, sample)
    try:
        zeros: list[tuple[mpmath.mpf, Expr]] = []
        for u, _ in radicands:
            for factor, _ in factor_list(u, x)[1]:
                if factor.has(x):
                    zeros.extend((values.number(r), r) for r in values.zeros(factor)[0])
        zeros.sort(key=lambda item: item[0])
        nodes = [lower]
        for _, zero in zeros:
            if values.order(zero, nodes[-1]) > 0 and values.order(zero, upper) < 0:
                nodes.append(zero)
        nodes.append(upper)
        total: Expr = S.Zero
        for first, second in zip(nodes[:-1], nodes[1:]):
            middle = _between(values.number(first), values.number(second))
            R1 = rational
            Q: Expr = S.One
            phase: Expr = S.One
            for u, n in radicands:
                inside = values.number(u.subs(x, middle))
                if inside == 0:
                    return None
                positive = u if inside > 0 else -u
                if inside < 0:
                    phase = phase * I**n
                # Abs(u)**(n/2) = Abs(u)**((n + 1)/2)/sqrt(Abs(u))
                R1 = R1 * positive**((n + 1) // 2)
                Q = Q * positive
            q = polynomial_in(expand(Q), x)
            if q is None:
                return None
            quadratic = _Quadratic(q.as_expr(), q.nth(2), q.nth(1), q.nth(0))
            total = total + phase * _Piece(x, first, second, quadratic, sample).integral(cancel(R1))
    except (Undecided, BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return None
    total = constant * total
    return None if total.has(nan, zoo, oo) else total


def _between(first: mpmath.mpf, second: mpmath.mpf) -> Rational:
    """A rational number between two numbers, infinite ones allowed."""
    if mpmath.isinf(first) and mpmath.isinf(second):
        return S.Zero
    if mpmath.isinf(second):
        return Integer(int(mpmath.floor(first)) + 2)
    if mpmath.isinf(first):
        return Integer(int(mpmath.ceil(second)) - 2)
    scale = 1
    while True:
        low, high = int(mpmath.floor(first * scale)) + 1, int(mpmath.ceil(second * scale)) - 1
        if low <= high:
            return Rational((low + high) // 2, scale)
        scale *= 2
