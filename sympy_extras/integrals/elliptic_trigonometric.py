r"""Indefinite elliptic integrals of trigonometric and hyperbolic functions.

``R(sin(u), cos(u), sqrt(g))`` with a rational function ``R``, a linear
``u = a*x + b`` and one square root of a radicand ``g`` of one of the forms

* ``p + q*sin(u)**2`` (also written with ``cos(u)**2``, ``sin(u)*cos(u)``,
  ``cos(2*u)``, ``sin(2*u)``: the radicand is brought to ``A + B*sin(t)**2``
  by ``t = u`` or ``t = u - pi/4``),
* ``p + q*cos(u)`` and ``p + q*sin(u)`` (the half angle, ``t = u/2`` or
  ``t = u/2 - pi/4``: ``cos(u) = 1 - 2*sin(t)**2``),
* ``p + q*sinh(u)**2``, ``p + q*cosh(u)**2`` and ``p + q*cosh(u)`` (the
  Gudermannian ``t = atan(sinh(u))``, after the half angle for
  ``cosh(u)``: ``sinh(u) = tan(t)``, ``cosh(u) = 1/cos(t)``,
  ``du = dt/cos(t)``, so that ``p + q*sinh(u)**2 = (p + (q - p)*sin(t)**2)/cos(t)**2``),

is integrated in terms of Legendre's incomplete integrals ``elliptic_f(phi,
m)``, ``elliptic_e(phi, m)``, ``elliptic_pi(n, phi, m)`` (SymPy's parameter
``m = k**2``) and elementary functions
(:func:`trigonometric_elliptic_antiderivative`).

The algorithm
=============

With ``s = sin(t)``, ``c = cos(t)`` and ``D = sqrt(A + B*s**2)`` the
integrand becomes ``R0(s, c) + T(s, c)/D``, ``R0`` and ``T`` rational, and
``T = T_e(s**2) + s*T_o(s**2) + c*T_1(s)`` modulo ``c**2 = 1 - s**2``:

* ``R0`` is a rational function of ``sin(u)`` and ``cos(u)``, integrated by
  :func:`~.indefinite.indefinite_integral` in ``x``;
* ``s*T_o(s**2)/D dt`` is ``-T_o(1 - v**2)/sqrt(A + B - B*v**2) dv`` with
  ``v = cos(t)`` and ``c*T_1(s)/D dt`` is ``T_1(v)/sqrt(A + B*v**2) dv``
  with ``v = sin(t)``: rational functions of ``v`` and the square root of a
  quadratic, integrated in ``v`` (elementary) and put back;
* ``T_e(s**2)/D dt`` is ``U(w) dw/(2*y)`` on the elliptic curve
  ``y**2 = w*(1 - w)*(1 - m*w)`` with ``w = s**2`` (``y = s*c*sqrt(1 -
  m*s**2)``), after ``D = sqrt(A)*sqrt(1 - m*s**2)``. Hermite's reduction on
  the curve (:func:`sine_reduction`) writes it as the derivative of
  ``s*c*sqrt(1 - m*s**2)*Q(s**2)`` plus ``(alpha + beta*w + sum_r
  gamma_r/(w - r))/sqrt(1 - m*w)``: with ``h = w*(1 - w)*(1 - m*w)``,

  .. math::

      \frac{d}{dt}\left[s c \sqrt{1 - m s^2}\, Q(s^2)\right]
      = \frac{h'(w) Q(w) + 2 h(w) Q'(w)}{\sqrt{1 - m w}},

  so that a pole of order ``j + 1 >= 2`` at a point ``r`` with ``h(r) !=
  0`` is lowered by ``Q = (w - r)**(-j)`` (its leading coefficient is
  ``-2*j*h(r)``), a pole of order ``j >= 1`` at a root ``0, 1, 1/m`` of
  ``h`` disappears (``(1 - 2*j)*h'(r)``), and a power ``w**(k + 2)`` by ``Q
  = w**k`` (``(2*k + 3)*m``) [Bronstein, section 3 of the tutorial;
  the recurrences of Byrd–Friedman 280-290 in one]. What is left is
  ``alpha*F + beta*(F - E)/m - sum_r gamma_r/r*Pi(1/r)`` (Legendre's
  forms, Byrd–Friedman 110).
  The poles ``r`` are found in the field of the constants
  (:func:`~._ellipticfractions.constant_field`: the rational numbers, the
  number field of the square roots of the discriminants of the quadratic
  factors of the denominator, the rational functions of the parameters);
  a denominator with an irreducible factor of a higher degree is refused.

Real forms
==========

With the signs of ``A`` and ``A + B`` (the values of the radicand at
``s = 0`` and ``s = 1``) decided, the answer is written so that it is
real where the integrand is (DLMF 19.7):

* ``A > 0``, ``A + B > 0``: the radicand is positive, ``m = -B/A < 1``,
  the amplitude is ``t`` itself (``m < 0`` is kept: ``elliptic_f(t, m)`` is
  real for ``m < 0``, Mathematica's choice too). The antiderivative is
  continuous on the whole real line, across ``t = pi/2 + k*pi`` too, except
  at the poles of the integrand (and the elementary terms of the odd parts,
  whose integrator may write a jump of an ``atan``);
* ``A > 0``, ``A + B < 0``: real where ``sin(t)**2 < 1/m``, around ``t =
  k*pi``; the reciprocal modulus (DLMF 19.7.4) with the amplitude
  ``phi = asin(sqrt(m)*sin(t))`` and the parameter ``1/m``, times the sign
  ``cos(t)/sqrt(cos(t)**2)`` of ``cos(t)``, constant on each interval
  (``1/sqrt(1 - 4*sin(x)**2)`` gives
  ``cos(x)*elliptic_f(asin(2*sin(x)), 1/4)/(2*sqrt(cos(x)**2))``);
* ``A < 0``, ``A + B > 0``: real around ``t = pi/2 + k*pi``; the same after
  ``t = t' + pi/2``, with ``phi = -asin(sqrt(m')*cos(t))``;
* ``A < 0``, ``A + B < 0``: the integrand is imaginary on the real line;
  the answer of ``-A - B*s**2`` times ``sqrt(-A - B*s**2)/sqrt(A +
  B*s**2)``, constant on each region where the integrand is analytic;
* a characteristic ``n > 1`` (a pole of the integrand on the real line)
  is replaced by ``m/n`` (the relation of DLMF 19.7.9, with the logarithm
  checked here by differentiation): ``Pi(n) = F - Pi(m/n) +
  log(((c*Delta + p*s)/(c*Delta - p*s))**2)/(4*p)``, ``p = sqrt((n -
  1)*(n - m)/n)``. The square is positive on the real line, so that the
  logarithm is real there and analytic next to it, continuous across
  ``t = pi/2 + k*pi`` (``elliptic_pi(n, t, m)`` itself, and the logarithm
  of the quotient, have a constant imaginary part beyond the first
  pole);
* with parameters whose signs are not known the form of the first case is
  kept, ``m = -B/A`` and the factor ``sqrt(1 - m*s**2)/sqrt(A + B*s**2)``
  (``1/sqrt(A)`` for ``A > 0``), which is constant on each region where the
  integrand is analytic: an antiderivative, not real everywhere it could be.

Every answer is checked by differentiation at real points where the
integrand is real before it is returned.

The module is native: SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import sin, cos, cosh, sqrt
>>> from sympy_extras.integrals.elliptic_trigonometric import trigonometric_elliptic_antiderivative
>>> x = symbols('x')
>>> trigonometric_elliptic_antiderivative(sqrt(1 - sin(x)**2/2), x)
elliptic_e(x, 1/2)
>>> trigonometric_elliptic_antiderivative(sin(x)**2/sqrt(1 - sin(x)**2/3), x)
-3*elliptic_e(x, 1/3) + 3*elliptic_f(x, 1/3)
>>> trigonometric_elliptic_antiderivative(1/((1 + sin(x)**2)*sqrt(2 - sin(x)**2)), x)
sqrt(2)*elliptic_pi(-1, x, 1/2)/2
>>> trigonometric_elliptic_antiderivative(sqrt(cosh(x)), x)
2*sqrt(cosh(x))*tanh(x/2) - 2*elliptic_e(atan(sinh(x/2)), -1) + 2*elliptic_f(atan(sinh(x/2)), -1)

References
==========

.. [BF] P. F. Byrd, M. D. Friedman, *Handbook of Elliptic Integrals for
   Engineers and Scientists*, 2nd ed., Springer, 1971, 110 (Legendre's
   forms), 280-290 (integrals of ``sin`` and ``cos``).
.. [DLMF] NIST Digital Library of Mathematical Functions, 19.2 (the
   definitions), 19.6 (the special cases ``n = m``, ``n = 1``), 19.7.4
   (the reciprocal modulus), 19.7.9 (the characteristics ``n`` and
   ``m/n``).
.. [Br] M. Bronstein, *Symbolic Integration Tutorial*, ISSAC 1998,
   section 3 (Hermite's reduction on an algebraic curve).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Final, Optional

import mpmath

from sympy_extras._timeout import attempt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Integer, NegativeInfinity, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import atan2
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Coth, Csch, Sech, Sinh, Tanh, cosh, sinh, tanh
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan, asin, atan, cos, sin
from sympy_extras.functions.special.elliptic_integrals import elliptic_e, elliptic_f, elliptic_pi
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, factor_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import fraction, radsimp

from ._ellipticfractions import Fractions, constant_field

__all__ = ['SineReduction', 'sine_reduction', 'trigonometric_elliptic_antiderivative']

_COUNTER: Final = itertools.count()

#: what the polynomial layer raises on an expression it cannot take
_FAILURES: Final = (BasePolynomialError, ValueError, TypeError, ZeroDivisionError, NotImplementedError,
                    ArithmeticError, RecursionError)

#: the largest multiple of the argument expanded (``sin(12*x)``)
_MAX_MULTIPLE: Final = 12

_TRIGONOMETRIC: Final = (Sin, Cos, Tan, Cot, Sec, Csc)
_HYPERBOLIC: Final = (Sinh, Cosh, Tanh, Coth, Sech, Csch)


def _fresh(name: str) -> Dummy:
    """A dummy with a name of its own (the typed polynomials map their
    symbols by name)."""
    return Dummy('%s%d' % (name, next(_COUNTER)))


def _replaced(e: Basic, rule: dict[Basic, Basic]) -> Expr:
    return as_expr(e._xreplace_evaluated(rule))


# ---------------------------------------------------------------------------
# Hermite's reduction on the curve y**2 = w*(1 - w)*(1 - m*w)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SineReduction:
    """The reduction of ``Integral(U(sin(t)**2)/sqrt(1 - m*sin(t)**2), t)``:

    ``sin(t)*cos(t)*sqrt(1 - m*sin(t)**2)*algebraic(sin(t)**2) +
    first*elliptic_f(t, m) + second*elliptic_e(t, m) + sum(c*elliptic_pi(n,
    t, m) for c, n in third)``, with ``algebraic`` a rational function of
    the variable ``w`` given to :func:`sine_reduction`."""
    first: Expr
    second: Expr
    third: tuple[tuple[Expr, Expr], ...]
    algebraic: Expr


def _branch_point(field: Fractions, p: Expr, m: Expr) -> Optional[bool]:
    """Whether ``p`` is one of the roots ``0``, ``1``, ``1/m`` of ``h``
    (``None`` when the field cannot tell)."""
    decided: list[Optional[bool]] = [field.is_zero(p), field.is_zero(p - 1), field.is_zero(m*p - 1)]
    if any(d is True for d in decided):
        return True
    if any(d is None for d in decided):
        return None
    return False


def _split_field(U: Expr, w: Symbol, m: Expr) -> Optional[tuple[Fractions, list[tuple[Expr, dict[int, Expr]]],
                                                                  dict[int, Expr]]]:
    """The field of the constants of ``U`` and ``m`` in which the
    denominator of ``U`` splits, with the partial fractions of ``U``:
    the poles ``p`` with the coefficients ``{k: c}`` of ``c/(w - p)**k``,
    and the polynomial part by degree. The square roots of the
    discriminants of the quadratic factors of the denominator are adjoined;
    ``None`` for a factor of a higher degree or a discriminant with
    parameters."""
    extra: list[Expr] = []
    for attempt_ in range(2):
        field = constant_field([U, m] + extra, [w])
        parts = field.partial_fractions(U)
        if parts is not None:
            poles: list[tuple[Expr, dict[int, Expr]]] = []
            for alpha, beta, powers in parts.poles:
                p = field.normal(-beta/alpha)
                poles.append((p, {k: field.normal(c/alpha**k) for k, c in powers.items()}))
            return field, poles, dict(parts.polynomial)
        if attempt_ == 1:
            return None
        _, denominator = fraction(cancel(U))
        try:
            _, factors = factor_list(denominator, w)
        except _FAILURES:
            return None
        for factor_, _ in factors:
            degree = Poly(factor_, w).degree()
            if degree > 2:
                return None
            if degree == 2:
                a2, a1, a0 = Poly(factor_, w).all_coeffs()
                discriminant = expand(a1**2 - 4*a2*a0)
                if discriminant.free_symbols:
                    return None
                extra.append(sqrt(discriminant))
        if not extra:
            return None
    return None


def sine_reduction(U: ExprLike, w: Symbol, m: ExprLike) -> Optional[SineReduction]:
    """Hermite's reduction of ``Integral(U(sin(t)**2)/sqrt(1 - m*sin(t)**2),
    t)`` for a rational function ``U(w)``: see :class:`SineReduction` and
    the module documentation. ``None`` when the denominator of ``U`` does
    not split over the field of the constants with the square roots of the
    discriminants of its quadratic factors, or ``m`` is ``0`` or ``1``.

    The poles of ``U`` at the roots ``0``, ``1`` and ``1/m`` of ``h =
    w*(1 - w)*(1 - m*w)`` go into the algebraic part entirely: the third
    kind of characteristic ``0``, ``1`` or ``m`` never appears.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.integrals.elliptic_trigonometric import sine_reduction
    >>> w = symbols('w')
    >>> r = sine_reduction(w**2, w, Rational(1, 2))
    >>> r.first, r.second, r.third, r.algebraic
    (10/3, -4, (), 2/3)
    >>> r = sine_reduction(1/(w*(1 + w)), w, Rational(1, 2))
    >>> r.first, r.second, r.third, r.algebraic
    (1, -1, ((-1, -1),), -1/w)

    The first is ``Integral(sin(t)**4/sqrt(1 - sin(t)**2/2), t) =
    2*sin(t)*cos(t)*sqrt(1 - sin(t)**2/2)/3 + 10*elliptic_f(t, 1/2)/3 -
    4*elliptic_e(t, 1/2)``, the second has ``-cos(t)*sqrt(1 -
    sin(t)**2/2)/sin(t) - elliptic_pi(-1, t, 1/2)``.
    """
    U_, m_ = to_expr(U), to_expr(m)
    if m_.is_zero is True or (m_ - 1).is_zero is True:
        return None
    split = _split_field(U_, w, m_)
    if split is None:
        return None
    field, poles, polynomial = split
    normal = field.normal

    def h(p: Expr) -> Expr:
        return normal(p*(1 - p)*(1 - m_*p))

    def h1(p: Expr) -> Expr:
        return normal(1 - 2*(1 + m_)*p + 3*m_*p**2)

    def h2(p: Expr) -> Expr:
        return normal(-2*(1 + m_) + 6*m_*p)

    algebraic: list[Expr] = []

    def add_polynomial(k: int, c: Expr) -> None:
        polynomial[k] = normal(polynomial.get(k, S.Zero) + c)

    third: list[tuple[Expr, Expr]] = []
    for p, laurent in poles:
        branch = _branch_point(field, p, m_)
        if branch is None:
            return None
        while True:
            orders = [k for k, c in laurent.items() if field.is_zero(c) is not True]
            if not orders:
                break
            top = max(orders)
            if not branch and top == 1:
                # (p is not 0, a branch point)
                c = laurent[1]
                third.append((normal(-c/p), normal(1/p)))
                break
            j = top if branch else top - 1
            # the Laurent series of L[(w - p)**(-j)] = h'(w)*(w - p)**(-j) + 2*h(w)*((w - p)**(-j))'
            series = {j + 1: normal(-2*j*h(p)), j: normal((1 - 2*j)*h1(p)), j - 1: normal((1 - j)*h2(p)),
                      j - 2: normal((3 - 2*j)*m_)}
            leading = series[top]
            if field.is_zero(leading) is not False:
                return None
            factor_ = normal(laurent[top]/leading)
            algebraic.append(factor_/(w - p)**j)
            for order, c in series.items():
                term = normal(-factor_*c)
                if order >= 1:
                    laurent[order] = normal(laurent.get(order, S.Zero) + term)
                elif order == 0:
                    add_polynomial(0, term)
                else:
                    # (w - p)**1
                    add_polynomial(1, term)
                    add_polynomial(0, normal(-p*term))
    while True:
        degrees = [k for k, c in polynomial.items() if field.is_zero(c) is not True]
        top = max(degrees) if degrees else -1
        if top < 2:
            break
        k = top - 2
        # L[w**k] = (2*k + 1)*w**k - (2*k + 2)*(1 + m)*w**(k + 1) + (2*k + 3)*m*w**(k + 2)
        factor_ = normal(polynomial[top]/((2*k + 3)*m_))
        algebraic.append(factor_*w**k)
        add_polynomial(k + 2, normal(-factor_*(2*k + 3)*m_))
        add_polynomial(k + 1, normal(factor_*(2*k + 2)*(1 + m_)))
        add_polynomial(k, normal(-factor_*(2*k + 1)))
    a0, a1 = polynomial.get(0, S.Zero), polynomial.get(1, S.Zero)
    first = normal(a0 + a1/m_)
    second = normal(-a1/m_)
    Q = cancel(add(*algebraic)) if algebraic else S.Zero
    return SineReduction(first, second, tuple(third), as_expr(Q))


# ---------------------------------------------------------------------------
# The integrand as a rational function of sin(u), cos(u) and one square root
# ---------------------------------------------------------------------------

def _linear(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(a, b)`` with ``e = a*x + b``, ``a`` nonzero."""
    a = expand(e.diff(x))
    if a.has(x) or a.is_zero is not False:
        return None
    b = expand(e - a*x)
    if b.has(x):
        return None
    return a, b


def _radicand(f: Expr, x: Symbol) -> Optional[Expr]:
    """The base ``g`` of the half-integer powers of ``f`` which depend on
    ``x``; ``None`` when there is none, several, or a power of another
    non-integer exponent of a base with ``x``."""
    found: Optional[Expr] = None
    for node in f.atoms(Pow):
        if not isinstance(node, Pow) or not node.base.has(x):
            continue
        exponent = node.exp
        if isinstance(exponent, Integer):
            continue
        if not isinstance(exponent, Rational) or exponent.q != 2 or exponent.has(x):
            return None
        if found is None:
            found = node.base
        elif node.base != found:
            return None
    return found


def _multiple_angle(k: int, S_: Expr, C_: Expr, hyperbolic: bool) -> tuple[Expr, Expr]:
    """``(sin(k*u), cos(k*u))`` as polynomials in ``S_ = sin(u)``, ``C_ =
    cos(u)`` (``sinh``, ``cosh`` with ``hyperbolic``)."""
    n = abs(k)
    sine: list[Expr] = []
    cosine: list[Expr] = []
    for j in range(n + 1):
        term = Integer(math.comb(n, j))*C_**(n - j)*S_**j
        if j % 2:
            sine.append(term if hyperbolic or (j - 1) % 4 == 0 else -term)
        else:
            cosine.append(term if hyperbolic or j % 4 == 0 else -term)
    s_k = add(*sine) if sine else S.Zero
    c_k = add(*cosine) if cosine else S.Zero
    return (as_expr(-s_k) if k < 0 else as_expr(s_k)), as_expr(c_k)


@dataclass(frozen=True)
class _Angle:
    """The common argument ``u = a*x + b`` of the trigonometric (or
    hyperbolic) functions of the integrand and the rewriting of each of
    them as a rational function of ``S = sin(u)``, ``C = cos(u)``."""
    u: Expr
    a: Expr
    hyperbolic: bool
    rule: dict[Basic, Basic]


def _angle(f: Expr, x: Symbol, S_: Dummy, C_: Dummy) -> Optional[_Angle]:
    """The common argument of the functions of ``f``, all of them
    trigonometric or all hyperbolic of arguments ``k*u`` with integers
    ``k``."""
    nodes = [node for node in f.atoms(*(_TRIGONOMETRIC + _HYPERBOLIC)) if node.has(x)]
    if not nodes:
        return None
    hyperbolic = isinstance(nodes[0], _HYPERBOLIC)
    if any(isinstance(node, _HYPERBOLIC) != hyperbolic for node in nodes):
        return None
    lines: list[tuple[Expr, Expr]] = []
    for node in nodes:
        if not isinstance(node, Expr) or len(node.args) != 1:
            return None
        line = _linear(as_expr(node.args[0]), x)
        if line is None:
            return None
        lines.append(line)
    a0 = lines[0][0]
    ratios: list[Fraction] = []
    for a, _ in lines:
        ratio = cancel(a/a0)
        if not isinstance(ratio, Rational):
            return None
        ratios.append(Fraction(ratio.p, ratio.q))
    numerators = math.gcd(*[r.numerator for r in ratios])
    denominators = math.lcm(*[r.denominator for r in ratios])
    unit = Fraction(numerators, denominators)
    multiples = [int(r/unit) for r in ratios]
    if any(abs(k) > _MAX_MULTIPLE for k in multiples):
        return None
    a_u = cancel(a0*Rational(unit.numerator, unit.denominator))
    offset: Optional[Expr] = None
    for (_, b), k in zip(lines, multiples):
        if b.is_zero is True:
            continue
        candidate = cancel(b/k)
        if offset is None:
            offset = candidate
        elif expand(offset - candidate) != 0:
            return None
    if offset is not None:
        for (_, b), k in zip(lines, multiples):
            if expand(b - k*offset) != 0:
                return None
    u = a_u*x + (offset if offset is not None else S.Zero)
    rule: dict[Basic, Basic] = {}
    for node, k in zip(nodes, multiples):
        s_k, c_k = _multiple_angle(k, S_, C_, hyperbolic)
        if isinstance(node, (Sin, Sinh)):
            rule[node] = s_k
        elif isinstance(node, (Cos, Cosh)):
            rule[node] = c_k
        elif isinstance(node, (Tan, Tanh)):
            rule[node] = s_k/c_k
        elif isinstance(node, (Cot, Coth)):
            rule[node] = c_k/s_k
        elif isinstance(node, (Sec, Sech)):
            rule[node] = 1/c_k
        else:
            rule[node] = 1/s_k
    return _Angle(u, a_u, hyperbolic, rule)


def _coefficients(e: Expr, y: Symbol) -> Optional[list[Expr]]:
    """The coefficients of the polynomial ``e`` in ``y``, the constant one
    first."""
    if e.is_polynomial(y) is not True:
        return None
    try:
        coefficients = Poly(expand(e), y).all_coeffs()
    except _FAILURES:
        return None
    return list(reversed(coefficients))


def _square_root_parts(e: Expr, y: Symbol, square: Expr) -> Optional[tuple[Expr, Expr]]:
    """``(e0, e1)`` with ``e = e0 + e1*y`` for a rational function ``e`` of
    ``y`` and ``y**2 = square``, ``e0`` and ``e1`` free of ``y``."""
    numerator, denominator = fraction(together(e))
    pairs: list[tuple[Expr, Expr]] = []
    for polynomial in (numerator, denominator):
        coefficients = _coefficients(polynomial, y)
        if coefficients is None:
            return None
        even: list[Expr] = []
        odd: list[Expr] = []
        for k, c in enumerate(coefficients):
            (odd if k % 2 else even).append(c*square**(k//2))
        pairs.append((add(*even) if even else S.Zero, add(*odd) if odd else S.Zero))
    (n0, n1), (d0, d1) = pairs
    norm = expand(d0**2 - d1**2*square)
    if norm == 0:
        return None
    e0 = cancel((n0*d0 - n1*d1*square)/norm)
    e1 = cancel((n1*d0 - n0*d1)/norm)
    if e0.has(y) or e1.has(y):
        return None
    return e0, e1


def _even_part(e: Expr, s: Symbol, w: Symbol) -> Optional[Expr]:
    """The rational function ``E(w)`` with ``E(s**2) = e(s)`` for an even
    ``e``."""
    numerator, denominator = fraction(cancel(e))
    parts: list[Expr] = []
    for polynomial in (numerator, denominator):
        coefficients = _coefficients(polynomial, s)
        if coefficients is None or any(c != 0 for c in coefficients[1::2]):
            return None
        parts.append(add(*[c*w**(k//2) for k, c in enumerate(coefficients) if k % 2 == 0]))
    return cancel(parts[0]/parts[1])


# ---------------------------------------------------------------------------
# The substitutions to t with a radicand A + B*sin(t)**2
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Substitution:
    """``x -> t``: ``S = sin(u)`` and ``C = cos(u)`` (or ``sinh``, ``cosh``)
    in ``s = sin(t)``, ``c = cos(t)``; ``dx = jacobian*dt``; ``sqrt(g) =
    scale*sqrt(A + B*s**2)``; ``t``, ``sin(t)`` and ``cos(t)`` as functions of
    ``x``."""
    S: Expr
    C: Expr
    jacobian: Expr
    scale: Expr
    A: Expr
    B: Expr
    t: Expr
    sine: Expr
    cosine: Expr


def _substitution(g: Expr, angle: _Angle, S_: Dummy, C_: Dummy, s: Dummy, c: Dummy) -> Optional[_Substitution]:
    """The substitution which brings the radicand ``g(S, C)`` to ``A +
    B*sin(t)**2`` (see the module documentation)."""
    square = (1 + S_**2) if angle.hyperbolic else (1 - S_**2)
    parts = _square_root_parts(g, C_, square)
    if parts is None:
        return None
    g0, g1 = parts
    c0 = _coefficients(g0, S_)
    c1 = _coefficients(g1, S_)
    if c0 is None or c1 is None or len(c0) > 3 or len(c1) > 2:
        return None
    p0, p1, p3 = (c0 + [S.Zero]*3)[:3]
    p2, p4 = (c1 + [S.Zero]*2)[:2]
    u, a = angle.u, angle.a
    # (a coefficient with parameters is taken to be nonzero: its zeros are the special values of the parameters)
    z1, z2, z3, z4 = [q.is_zero is True for q in (p1, p2, p3, p4)]
    if angle.hyperbolic:
        if z1 and z2 and z4 and not z3:
            return _Substitution(s/c, 1/c, 1/(a*c), 1/c, p0, p3 - p0, atan(sinh(u)), tanh(u), 1/cosh(u))
        if z1 and z3 and z4 and not z2:
            v = u/2
            return _Substitution(2*s/c**2, (1 + s**2)/c**2, 2/(a*c), 1/c, p0 + p2, p2 - p0, atan(sinh(v)), tanh(v),
                                 1/cosh(v))
        return None
    if z1 and z2 and z4 and not z3:
        return _Substitution(s, c, 1/a, S.One, p0, p3, u, sin(u), cos(u))
    if z1 and z3 and z4 and not z2:
        v = u/2
        return _Substitution(2*s*c, 1 - 2*s**2, 2/a, S.One, p0 + p2, -2*p2, v, sin(v), cos(v))
    if z2 and z3 and z4 and not z1:
        v = u/2 - pi/4
        return _Substitution(1 - 2*s**2, -2*s*c, 2/a, S.One, p0 + p1, -2*p1, v, sin(v), cos(v))
    if z1 and z2 and z3 and not z4:
        v = u - pi/4
        return _Substitution((s + c)/sqrt(2), (c - s)/sqrt(2), 1/a, S.One, p0 + p4/2, -p4, v, sin(v), cos(v))
    if z3 and z4 and not z1 and not z2 and _sign(p1) is not None and _sign(p2) is not None:
        # p1*sin(u) + p2*cos(u) = R*cos(u - delta), cos(delta) = p2/R, sin(delta) = p1/R: the half
        # angle t = (u - delta)/2, sin(u) = sin(2*t + delta), cos(u) = cos(2*t + delta)
        R = sqrt(p1**2 + p2**2)
        delta = atan2(p1, p2)
        sin2, cos2 = 2*s*c, 1 - 2*s**2
        v = (u - delta)/2
        return _Substitution(sin2*p2/R + cos2*p1/R, cos2*p2/R - sin2*p1/R, 2/a, S.One, p0 + R, -2*R, v, sin(v),
                             cos(v))
    return None


# ---------------------------------------------------------------------------
# The elliptic part and its real forms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Form:
    """The amplitude ``phi`` (a function of ``x``) and the parameter ``m``
    of the Legendre forms, with ``U`` the integrand of
    :func:`sine_reduction` in ``phi``; the constant ``factor`` of the whole
    part, the sign ``sign`` (constant on each interval) of its elliptic
    integrals, ``sine = sin(phi)`` and ``product =
    sign*cos(phi)*sqrt(1 - m*sin(phi)**2)``, these three written with the
    symbols ``s = sin(t)``, ``c = cos(t)`` and ``r = sqrt(A + B*s**2)``; and
    whether the characteristics ``n > 1`` are to be replaced (the real
    forms)."""
    U: Expr
    m: Expr
    phi: Expr
    factor: Expr
    sign: Expr
    sine: Expr
    product: Expr
    real: bool


def _constant(e: Expr) -> Expr:
    """The constant ``e`` in a short form: with the radicals out of the
    denominators for a number, cancelled with parameters."""
    if e.free_symbols:
        return cancel(e)
    return radsimp(e)


def _sign(e: Expr) -> Optional[int]:
    """The sign of a real number ``e``, ``None`` when unknown or not real."""
    if e.free_symbols or e.is_extended_real is not True:
        return None
    if e.is_positive is True:
        return 1
    if e.is_negative is True:
        return -1
    return 0 if e.is_zero is True else None


def _forms(U: Expr, w: Symbol, A: Expr, B: Expr, t: Expr, s: Dummy, c: Dummy, r: Dummy,
           values: dict[Basic, Basic]) -> Optional[_Form]:
    """The Legendre form of ``Integral(U(sin(t)**2)/sqrt(A + B*sin(t)**2),
    t)``, ``values`` the functions of ``x`` which ``s``, ``c`` and ``r``
    stand for."""
    first, last = _sign(A), _sign(A + B)
    if A.is_zero is True or B.is_zero is True or (A + B).is_zero is True:
        return None
    sine, cosine = _replaced(s, values), _replaced(c, values)
    if first == 1 and last == 1:
        m = _constant(-B/A)
        return _Form(U, m, t, 1/sqrt(A), S.One, s, c*r/sqrt(A), True)
    if first == 1 and last == -1:
        # DLMF 19.7.4, sin(phi) = sqrt(m)*sin(t): sqrt(1 - sin(phi)**2/m) = |cos(t)|
        m = _constant(-B/A)
        U_ = cancel(_replaced(U, {w: w/m}))
        return _Form(U_, _constant(1/m), asin(sqrt(m)*sine), 1/(sqrt(A)*sqrt(m)), c/sqrt(c**2), sqrt(m)*s,
                     c*r/sqrt(A), True)
    if first == -1 and last == 1:
        # t = t' + pi/2: sin(t') = -cos(t), cos(t') = sin(t), the radicand A + B - B*sin(t')**2
        A_, B_ = A + B, -B
        m = _constant(-B_/A_)
        U_ = cancel(_replaced(U, {w: 1 - w/m}))
        return _Form(U_, _constant(1/m), asin(-sqrt(m)*cosine), 1/(sqrt(A_)*sqrt(m)), s/sqrt(s**2), -sqrt(m)*c,
                     s*r/sqrt(A_), True)
    if first == -1 and last == -1:
        m = _constant(-B/A)
        opposite = sqrt(-A - B*s**2)
        return _Form(U, m, t, opposite/(r*sqrt(-A)), S.One, s, c*opposite/sqrt(-A), True)
    if A.free_symbols or B.free_symbols:
        m = _constant(-B/A)
        if A.is_positive is True:
            return _Form(U, m, t, 1/sqrt(A), S.One, s, c*r/sqrt(A), False)
        delta = sqrt(1 - m*s**2)
        return _Form(U, m, t, delta/r, S.One, s, c*delta, False)
    return None


def _paired(factors: list[tuple[Expr, int]], y: Dummy, other: Dummy) -> list[tuple[Expr, int]]:
    """The factors with the powers of ``(y - 1)*(y + 1)`` written as powers
    of ``-other**2`` (``s**2 - 1 = -c**2``)."""
    minus = [k for f, k in factors if expand(f - (y - 1)) == 0]
    plus = [k for f, k in factors if expand(f - (y + 1)) == 0]
    if not minus or not plus:
        return factors
    k = min(minus[0], plus[0])
    kept: list[tuple[Expr, int]] = []
    for f, j in factors:
        if expand(f - (y - 1)) == 0 or expand(f - (y + 1)) == 0:
            if j > k:
                kept.append((f, j - k))
            continue
        kept.append((f, j))
    kept.append((-other**2, k))
    return kept


def _tidy(e: Expr, s: Dummy, c: Dummy) -> Expr:
    """``e`` with ``s**2 - 1`` written ``-c**2`` and ``c**2 - 1`` written
    ``-s**2`` in its numerator and denominator."""
    numerator, denominator = fraction(cancel(e))
    rebuilt: list[Expr] = []
    for polynomial in (numerator, denominator):
        try:
            constant, factors = factor_list(polynomial)
        except _FAILURES:
            return e
        counted: list[tuple[Expr, int]] = []
        for f, k in factors:
            if not isinstance(k, Integer):
                return e
            counted.append((f, int(k)))
        pairs = _paired(_paired(counted, s, c), c, s)
        product: Expr = constant
        for f, j in pairs:
            product = product*f**j
        rebuilt.append(product)
    return as_expr(rebuilt[0]/rebuilt[1])


def _legendre(form: _Form, reduction: SineReduction, w: Symbol, s: Dummy, c: Dummy,
              values: dict[Basic, Basic]) -> Expr:
    """The elliptic part from the reduction in the form."""
    m, phi = form.m, form.phi
    integrals: list[Expr] = [reduction.first*elliptic_f(phi, m), reduction.second*elliptic_e(phi, m)]
    logarithms: list[Expr] = []
    for coefficient, n in reduction.third:
        if form.real and _sign(n - 1) == 1 and _sign(m - 1) == -1:
            # DLMF 19.7.9: Pi(n) + Pi(m/n) = F + log((c*Delta + p*s)/(c*Delta - p*s))/(2*p); the
            # logarithm of the square, positive on the real line, is real there and analytic next to it
            # (the quotient is negative between the poles); the sign of the form is taken out of the
            # logarithm: the quotient with -c is the inverse
            p = sqrt(_constant((n - 1)*(n - m)/n))
            integrals.append(coefficient*(elliptic_f(phi, m) - elliptic_pi(_constant(m/n), phi, m)))
            quotient = (form.product + p*form.sine)/(form.product - p*form.sine)
            logarithms.append(coefficient*log(quotient**2)/(4*p))
        else:
            integrals.append(coefficient*elliptic_pi(n, phi, m))
    algebraic = _tidy(form.factor*form.sine*form.product*_replaced(reduction.algebraic, {w: form.sine**2}), s, c)
    total = form.factor*(form.sign*add(*integrals) + add(*logarithms)) + algebraic
    return _replaced(total, values)


# ---------------------------------------------------------------------------
# The whole integral
# ---------------------------------------------------------------------------

def _antiderivative_of(f: Expr, x: Symbol) -> Optional[Expr]:
    """An antiderivative of an integrand without the radical by the
    methods of :mod:`.indefinite`."""
    from .indefinite import indefinite_integral
    from .integral import is_unevaluated
    if f.is_zero is True:
        return S.Zero
    found = indefinite_integral(f, x, special_values=False)
    if is_unevaluated(found):
        return None
    return found


def _odd_parts(T0: Expr, T1: Expr, s: Dummy, A: Expr, B: Expr, values: dict[Basic, Basic],
               c: Dummy, r: Dummy) -> Optional[Expr]:
    """The elementary integrals of ``s*T_o(s**2)/D`` (``v = cos(t)``),
    ``c*T_e(s**2)/D`` (``v = sin(t)``) and ``s*c*T_o(s**2)/D`` (``v =
    sin(t)**2``) for ``T0 = ... + s*T_o(s**2)`` and ``T1 = T_e(s**2) +
    s*T_o(s**2)``."""
    v = _fresh('v')
    total: list[Expr] = []
    integrands: list[tuple[Expr, Expr, Expr, Expr]] = []
    odd = cancel((T0 - _replaced(T0, {s: -s}))/2)
    if odd != 0:
        # s*dt = -dv, s**2 = 1 - v**2
        integrand = cancel(-_replaced(odd/s, {s: sqrt(1 - v**2)}))
        integrands.append((integrand, A + B - B*v**2, c, S.One))
    even1 = cancel((T1 + _replaced(T1, {s: -s}))/2)
    if even1 != 0:
        integrands.append((cancel(_replaced(even1, {s: v})), A + B*v**2, s, S.One))
    odd1 = cancel((T1 - _replaced(T1, {s: -s}))/2)
    if odd1 != 0:
        # s*c*dt = dv/2, s**2 = v
        integrand = cancel(_replaced(odd1/s, {s: sqrt(v)})/2)
        integrands.append((integrand, A + B*v, s**2, S.One))
    for integrand, radicand, value, _ in integrands:
        if integrand.has(sqrt(v), sqrt(1 - v**2)):
            return None
        found = _antiderivative_of(integrand/sqrt(radicand), v)
        if found is None:
            return None
        total.append(_back(found, v, _replaced(value, values), radicand, _replaced(r, values)))
    return add(*total) if total else S.Zero


def _back(F: Expr, v: Dummy, value: Expr, radicand: Expr, root: Expr) -> Expr:
    """``F(v)`` at ``v = value``, the square root of the radicand written
    with ``root`` (its value there)."""
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Pow):
        if isinstance(node, Pow) and node.base.has(v) and isinstance(node.exp, Rational) and node.exp.q == 2 \
                and expand(node.base - radicand) == 0:
            rule[node] = root**(2*node.exp)
    if rule:
        F = _replaced(F, rule)
    return _replaced(F, {v: value})


def _rewritten(f: Expr, x: Symbol) -> Optional[Expr]:
    """The antiderivative of :func:`trigonometric_elliptic_antiderivative`
    before its check."""
    g = _radicand(f, x)
    if g is None:
        return None
    D_ = _fresh('D')
    rule: dict[Basic, Basic] = {}
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and node.base == g and isinstance(node.exp, Rational) and node.exp.q == 2:
            rule[node] = D_**(2*node.exp)
    f_D = _replaced(f, rule)
    S_, C_ = _fresh('S'), _fresh('C')
    angle = _angle(f_D + g, x, S_, C_)
    if angle is None:
        return None
    f_SC, g_SC = _replaced(f_D, angle.rule), _replaced(g, angle.rule)
    if f_SC.has(x) or g_SC.has(x):
        return None
    s, c, r, w = _fresh('s'), _fresh('c'), _fresh('r'), _fresh('w')
    substitution = _substitution(g_SC, angle, S_, C_, s, c)
    if substitution is None:
        return None
    parts = _square_root_parts(f_SC, D_, g_SC)
    if parts is None:
        return None
    R0, R1 = parts
    if R1 == 0:
        return None
    pieces: list[Expr] = []
    if R0 != 0:
        if angle.hyperbolic:
            back: dict[Basic, Basic] = {S_: sinh(angle.u), C_: cosh(angle.u)}
        else:
            back = {S_: sin(angle.u), C_: cos(angle.u)}
        found = _antiderivative_of(_replaced(R0, back), x)
        if found is None:
            return None
        pieces.append(found)
    A, B = substitution.A, substitution.B
    T = cancel(_replaced(R1*g_SC, {S_: substitution.S, C_: substitution.C})*substitution.jacobian/substitution.scale)
    split = _square_root_parts(T, c, 1 - s**2)
    if split is None:
        return None
    T0, T1 = split
    scale = cancel(_replaced(substitution.scale, {s: substitution.sine, c: substitution.cosine}))
    values: dict[Basic, Basic] = {s: substitution.sine, c: substitution.cosine,
                                  r: sqrt(g)/scale if scale != 1 else sqrt(g)}
    odd = _odd_parts(T0, T1, s, A, B, values, c, r)
    if odd is None:
        return None
    pieces.append(odd)
    even = cancel((T0 + _replaced(T0, {s: -s}))/2)
    if even != 0:
        U = _even_part(even, s, w)
        if U is None:
            return None
        form = _forms(U, w, A, B, substitution.t, s, c, r, values)
        if form is None:
            return None
        reduction = sine_reduction(form.U, w, form.m)
        if reduction is None:
            return None
        pieces.append(_legendre(form, reduction, w, s, c, values))
    return add(*pieces)


#: the real points of the check, both signs, across several periods and
#: next to the multiples of pi/2
_POINTS: Final[tuple[Rational, ...]] = (
    Rational(-37, 10), Rational(-19, 10), Rational(-13, 10), Rational(-2, 5), Rational(-1, 20), Rational(1, 20),
    Rational(3, 5), Rational(13, 10), Rational(3, 2), Rational(8, 5), Rational(19, 10), Rational(31, 10),
    Rational(41, 10), Rational(47, 10))


def _parameter_values(f: Expr, x: Symbol) -> list[dict[Basic, Basic]]:
    parameters = sorted((p for p in f.free_symbols if isinstance(p, Symbol) and p != x), key=lambda p: p.name)
    if not parameters:
        return [{}]
    return [{p: Rational(2*k + 3 + 5*shift, 7 + 2*shift) for k, p in enumerate(parameters)} for shift in range(2)]


def _value(e: Expr, at: dict[Basic, Basic]) -> Optional[mpmath.mpc]:
    """The value of ``e`` at the point, at two precisions which agree (a
    hidden zero under a root, decided by the rounding, does not)."""
    point = attempt(lambda: _replaced(e, at), settings.timeout, native=True)
    if point is None or point.free_symbols or point.has(nan, zoo, oo, NegativeInfinity):
        return None
    low = numeric_value(point, 128)
    high = numeric_value(point, 256)
    if low is None or high is None or not mpmath.isfinite(low) or not mpmath.isfinite(high):
        return None
    with working_precision(256):
        if abs(low - high) > max(mpmath.mpf(1), abs(high))*mpmath.mpf(2)**-100:
            return None
    return mpmath.mpc(high)


#: the points of the check which agree at each sample of the parameters
_ENOUGH: Final = 6


def _checks(F: Expr, f: Expr, x: Symbol) -> bool:
    """Whether ``F' - f`` vanishes at the real points of :data:`_POINTS`
    where ``f`` is a finite real number, at least two of them, for sample
    values of the parameters; where ``f`` is real at fewer than two of
    them (an imaginary integrand, the radicand negative on the real line),
    at those where it is a finite number."""
    difference = F.diff(x) - f
    for real in (True, False):
        tested = 0
        for values in _parameter_values(f, x):
            agreed = 0
            for point in _POINTS:
                if agreed >= _ENOUGH:
                    break
                at = dict(values)
                at[x] = point
                value = _value(f, at)
                if value is None:
                    continue
                with working_precision(256):
                    size = abs(value)
                    if size < mpmath.mpf(10)**-20 or (real and abs(mpmath.im(value)) > size*mpmath.mpf(10)**-20):
                        continue
                residual = _value(difference, at)
                if residual is None:
                    continue
                with working_precision(256):
                    if abs(residual) > max(mpmath.mpf(1), size)/mpmath.mpf(10)**20:
                        return False
                agreed += 1
            tested += agreed
        if tested >= 2:
            return True
    return False


def trigonometric_elliptic_antiderivative(f: ExprLike, x: Symbol) -> Optional[Expr]:
    """An antiderivative of ``R(sin(u), cos(u), sqrt(g))`` (or of ``sinh``,
    ``cosh``) in Legendre's elliptic integrals and elementary functions,
    ``u`` linear in ``x``, ``g`` one of the radicands of the module
    documentation: ``p + q*sin(u)**2``, ``p + q*cos(u)``, ``p + q*sin(u)``,
    ``p + q*sinh(u)**2``, ``p + q*cosh(u)`` and those which reduce to them.
    ``None`` for another integrand, a denominator whose roots in
    ``sin(t)**2`` are not in a quadratic field over the constants, or an
    answer which does not check by differentiation.

    The answer is real where the integrand is when the signs of the values
    ``A`` and ``A + B`` of the reduced radicand ``A + B*sin(t)**2`` at ``t =
    0`` and ``t = pi/2`` are known (see the module documentation for the
    amplitudes and where the answer is continuous); with parameters of
    unknown signs it is the form for ``A > 0`` with a factor constant on
    each region where the integrand is analytic.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sin, cos, sqrt
    >>> from sympy_extras.integrals.elliptic_trigonometric import trigonometric_elliptic_antiderivative
    >>> x = symbols('x')
    >>> trigonometric_elliptic_antiderivative(1/sqrt(1 + 3*sin(x)**2), x)
    elliptic_f(x, -3)
    >>> trigonometric_elliptic_antiderivative(1/sqrt(1 - 4*sin(x)**2), x)
    cos(x)*elliptic_f(asin(2*sin(x)), 1/4)/(2*sqrt(cos(x)**2))
    """
    f_ = to_expr(f)
    found = _rewritten(f_, x)
    if found is None or found.has(nan, zoo):
        return None
    if not _checks(found, f_, x):
        return None
    return found
