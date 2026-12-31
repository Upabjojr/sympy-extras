r"""Definite integrals whose ends are plain (complex) parameters: the
integral along the straight segment from ``a`` to ``b``.

An end ``b`` which is not known to be real makes ``Integral(f, (x, a, b))``
the integral along the segment `[a, b]` of the complex plane (for a real
``b`` it is the usual one). Its value is `F(b) - F(a)` for an
antiderivative `F` analytic on a neighbourhood of the segment, which
holds only where the segment avoids the singular points of the integrand
and the cuts of `F`: the methods of :mod:`.definite` read the range as
real, and an antiderivative of the real line (``log(Abs(x))`` for
``1/x``) gave ``log(Abs(b))`` for every ``b``, wrong for every non-real
``b`` and for a negative one, where the segment passes through the pole.

Two rules:

1. **Rational integrands**, by partial fractions over the roots of the
   denominator: with the ratio `z_k = (b - r_k)/(a - r_k)`,

   .. math::

       \int_a^b \frac{dx}{x - r} = \log z, \qquad
       \int_a^b \frac{dx}{(x - r)^m} = \frac{(b - r)^{1 - m} -
       (a - r)^{1 - m}}{1 - m},

   the principal logarithm being right exactly when `z \notin (-\infty,
   0]`: `(x - r)/(a - r)` runs along the segment from `1` to `z`, which
   meets the cut `(-\infty, 0]` exactly when `z` lies on it, and the pole
   `r` is on the closed segment exactly then too. The condition is that
   every `z_k \notin (-\infty, 0]`, written ``(re(z) > 0) | Ne(im(z),
   0)``.
2. **The values of the other methods** for such ends are kept under the
   condition that the segment avoids every singular point of the
   integrand (the zeros of the bases of negative and fractional powers,
   of the arguments of logarithms, the branch points of the inverse
   trigonometric and hyperbolic functions), after checking them by
   quadrature along the segment at complex values of the ends; a value
   with a form of the real line in the parameters of the ends (``Abs``,
   ``arg``, ``re``, ``im``, ``sign``, ``Heaviside``, ``floor``) or an
   integrand whose singular points are not found is refused.

The module is native: SymPy is not imported.

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.segments import segment_rational_integral
>>> x, b = symbols('x b')
>>> segment_rational_integral(1/x, x, 1, b)
ConditionalValue(log(b), (re(b) > 0) | Ne(im(b), 0))
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Sequence

import mpmath

from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import diff, expand
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, or_, to_boolean
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.complexes import Abs, Arg, Im, Re, Sign, im
from sympy_extras.functions.elementary.exponential import Exp, Log, log
from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Asinh, Atanh, Cosh, Sinh
from sympy_extras.functions.elementary.integers import Ceiling, Floor
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Asin, Atan, Cos, Sin
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselK, BesselY
from sympy_extras.functions.special.error_functions import (ChiNode, CiNode, EiNode, Erf, Erfc, Erfi, FresnelC, FresnelS,
                                                            ShiNode, SiNode)
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.sets.sets import Reals

from .conditions import ConditionalValue, decide
from .plainparameters import positive_real_parts

__all__ = ['end_parameters', 'segment_rational_integral', 'not_on_segment', 'singular_points', 'checked_on_segment']

_FAILURES: Final = (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError,
                    ArithmeticError)
#: the forms of the real line, wrong for a complex end
_REAL_FORMS: Final = (Abs, Arg, Re, Im, Sign, Heaviside, Floor, Ceiling)
#: the functions with no singular point (of an argument without one)
_ENTIRE: Final = (Exp, Sin, Cos, Sinh, Cosh, Erf, Erfc, Erfi, SiNode, ShiNode, FresnelS, FresnelC)
#: the largest degree of a polynomial whose roots are looked for
_MAX_DEGREE: Final = 6
#: the sample values of a plain end for the quadratures along the segment
_SAMPLES: Final = ((0.6, 0.8), (-0.9, -0.7), (1.3, -0.4), (-0.4, 1.2))
_PREC: Final = 60


def end_parameters(x: Symbol, a: Expr, b: Expr, assumptions: Assumptions = None) -> list[Symbol]:
    """The symbols of the ends which are not known to be real, sorted by
    name.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.integrals.segments import end_parameters
    >>> x, b, c = symbols('x b c')
    >>> end_parameters(x, Integer(1), b + c, c > 0)
    [b]
    """
    found: list[Symbol] = []
    for p in sorted((a.free_symbols | b.free_symbols) - {x}, key=lambda s: s.name):
        if isinstance(p, Symbol) and p.is_extended_real is not True and ask(element(p, Reals), assumptions) is not True \
                and not _fixed_real(p, assumptions):
            found.append(p)
    return found


def _fixed_real(p: Symbol, assumptions: Assumptions) -> bool:
    """Whether an equation of the assumptions in ``p`` alone has only real
    roots (``Eq(b**2 - 3, 0)``: the isolated values of the cases)."""
    if assumptions is None or isinstance(assumptions, (Boolean, bool)):
        items: list[object] = [] if assumptions is None else [assumptions]
    else:
        items = list(assumptions)
    for item in items:
        if not isinstance(item, Eq) or item.free_symbols != {p}:
            continue
        try:
            polynomial = Poly(expand(item.lhs - item.rhs), p)
            found = roots(polynomial, p)
        except _FAILURES:
            continue
        if isinstance(found, dict) and found and sum(found.values()) == polynomial.degree() \
                and all(r.is_extended_real is True for r in found):
            return True
    return False


def not_on_segment(s: Expr, a: Expr, b: Expr, plain: Sequence[Symbol]) -> Optional[Boolean]:
    """The condition that the point ``s`` is not on the closed segment
    from ``a`` to ``b``: ``(b - s)/(a - s)`` (or ``(a - s)/(b - s)``, the
    one whose reduced denominator is free of the ``plain`` parameters:
    ``I*p`` and the segment from ``0`` to ``p`` give the number ``1 + I``)
    is not in ``(-oo, 0]``; ``None`` when neither is free of them or ``s``
    is an end.

    >>> from sympy_extras.core import symbols, Integer, I
    >>> from sympy_extras.integrals.segments import not_on_segment
    >>> b = symbols('b')
    >>> not_on_segment(I, Integer(0), b, [b])
    (im(b) < 1) | Ne(re(b), 0)
    """
    for near, far in ((a, b), (b, a)):
        if expand(near - s) == 0:
            continue
        try:
            ratio = cancel((far - s) / (near - s))
        except _FAILURES:
            continue
        if ratio.as_numer_denom()[1].has(*plain):
            continue
        z = expand(ratio)
        imaginary = expand(im(z))
        if imaginary.could_extract_minus_sign():
            imaginary = expand(-imaginary)
        return or_(ne(imaginary, 0), positive_real_parts([z]))
    return None


def _zeros(target: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The zeros in ``x`` of a polynomial, all of them, or ``None``."""
    try:
        p = Poly(target, x)
    except _FAILURES:
        return None
    if p.degree() <= 0:
        return []
    if p.degree() > _MAX_DEGREE:
        return None
    try:
        found = roots(p, x)
    except _FAILURES:
        return None
    if not isinstance(found, dict) or sum(found.values()) != p.degree():
        return None
    return list(found.keys())


def _targets(e: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The expressions whose zeros are the singular points of ``e``, or
    ``None`` for a node with unknown singular points."""
    if not e.has(x):
        return []
    if e == x:
        return []
    found: list[Expr] = []
    if isinstance(e, (Add, Mul)):
        for arg in e.args:
            inner = _targets(as_expr(arg), x)
            if inner is None:
                return None
            found.extend(inner)
        return found
    if isinstance(e, Pow):
        base, exponent = e.base, e.exp
        if exponent.has(x):
            if base.has(x):
                return None
            return _targets(exponent, x)
        inner = _targets(base, x)
        if inner is None:
            return None
        if not (isinstance(exponent, Integer) and exponent.p >= 0):
            inner.append(base)
        return inner
    if not e.args:
        return None
    if isinstance(e, (BesselJ, BesselI, BesselY, BesselK)) and not e.args[0].has(x):
        # entire for an integer order of J and I, a branch point at 0
        # otherwise
        argument = as_expr(e.args[1])
        inner = _targets(argument, x)
        if inner is None:
            return None
        order = e.args[0]
        if isinstance(e, (BesselJ, BesselI)) and isinstance(order, Integer):
            return inner
        return inner + [argument]
    argument = as_expr(e.args[0])
    if len(e.args) != 1:
        return None
    inner = _targets(argument, x)
    if inner is None:
        return None
    if isinstance(e, _ENTIRE):
        return inner
    if isinstance(e, (Log, CiNode, ChiNode, EiNode)):
        return inner + [argument]
    if isinstance(e, (Atan, Acot)):
        return inner + [argument - I, argument + I] + ([argument] if isinstance(e, Acot) else [])
    if isinstance(e, Asinh):
        return inner + [argument - I, argument + I]
    if isinstance(e, (Asin, Acos, Atanh, Acoth, Acosh)):
        return inner + [argument - 1, argument + 1] + ([argument] if isinstance(e, Acoth) else [])
    return None


def singular_points(f: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The singular points of ``f`` in ``x`` in the complex plane: the
    zeros of the bases of negative and fractional powers and of the
    arguments of logarithms, the branch points of the inverse
    trigonometric and hyperbolic functions; ``None`` when a function with
    other singular points occurs or the zeros of a polynomial are not
    found.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.functions import log, atan
    >>> from sympy_extras.integrals.segments import singular_points
    >>> x = symbols('x')
    >>> singular_points(log(x)/(x**2 + 1) + sqrt(x - 2), x)
    [2, -I, I, 0]
    """
    targets = _targets(f, x)
    if targets is None:
        return None
    points: list[Expr] = []
    for target in targets:
        zeros = _zeros(target, x)
        if zeros is None:
            return None
        for z in zeros:
            if all(expand(z - p) != 0 for p in points):
                points.append(z)
    return points


def segment_rational_integral(f_: ExprLike, x: Symbol, a_: ExprLike, b_: ExprLike,
                              assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` along the segment from ``a`` to ``b`` for a
    rational ``f`` whose denominator has explicit roots and finite ends of
    which one at least is not known to be real: rule 1 of the module, by
    partial fractions, under the condition that the segment avoids the
    poles; ``None`` otherwise.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.segments import segment_rational_integral
    >>> x, b = symbols('x b')
    >>> segment_rational_integral(1/(x**2 + 1), x, 0, b)
    ConditionalValue(-I*log(I*(b - I))/2 + I*log(-I*(b + I))/2, ((im(b) > -1) | Ne(re(b), 0)) & ((im(b) < 1) | Ne(re(b), 0)))
    """
    f, a, b = to_expr(f_), to_expr(a_), to_expr(b_)
    if any(end in (oo, -oo, zoo) or end.has(x) for end in (a, b)):
        return None
    plain = end_parameters(x, a, b, assumptions)
    if not plain or f.is_rational_function(x) is not True or f.has(*plain):
        return None
    try:
        g = cancel(f)
        numerator, denominator = g.as_numer_denom()
        n, d = Poly(numerator, x), Poly(denominator, x)
        quotient, remainder = n.div(d)
    except _FAILURES:
        return None
    if d.degree() > _MAX_DEGREE:
        return None
    try:
        found = roots(d, x)
    except _FAILURES:
        return None
    if not isinstance(found, dict) or sum(found.values()) != d.degree():
        return None
    # the polynomial part
    total: Expr = S.Zero
    for (k,), c in quotient.terms():
        total = add(total, mul(c, (b**(k + 1) - a**(k + 1)) / (k + 1)))
    proper = remainder.as_expr() / denominator
    conditions: list[Boolean] = []
    for r, multiplicity in found.items():
        condition = not_on_segment(r, a, b, plain)
        if condition is None:
            return None
        conditions.append(condition)
        try:
            regular = cancel(proper * (x - r)**multiplicity)
        except _FAILURES:
            return None
        derivative = regular
        for j in range(multiplicity):
            # the coefficient of (x - r)**(j - multiplicity)
            m = multiplicity - j
            c = cancel(derivative.subs(x, r) / factorial(j))
            if c.has(nan, zoo):
                return None
            if c != 0:
                if m == 1:
                    total = add(total, mul(c, log((b - r) / (a - r))))
                else:
                    total = add(total, mul(c, ((b - r)**(1 - m) - (a - r)**(1 - m)) / (1 - m)))
            derivative = diff(derivative, x)
    condition = decide(and_(*conditions), assumptions)
    if condition is None or isinstance(condition, BooleanFalse):
        return None
    return ConditionalValue(total, condition)


def _real_forms(e: Expr, plain: Sequence[Symbol]) -> bool:
    """Whether ``e`` has a form of the real line in the ``plain``
    parameters."""
    return any(isinstance(node, _REAL_FORMS) and node.has(*plain) for node in e.atoms(*_REAL_FORMS))


def _exact(z: complex) -> Expr:
    """A complex float as an exact number."""
    real, imaginary = Fraction(z.real).limit_denominator(10**15), Fraction(z.imag).limit_denominator(10**15)
    return add(Rational(real.numerator, real.denominator), mul(I, Rational(imaginary.numerator, imaginary.denominator)))


def _segment_quadrature(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[mpmath.mpc]:
    """The integral of a numerical ``f`` along the segment, or ``None``."""
    start, end = numeric_value(a, _PREC), numeric_value(b, _PREC)
    if start is None or end is None:
        return None

    def g(t: mpmath.mpf) -> mpmath.mpc:
        point = start + t * (end - start)
        value = numeric_value(as_expr(f.subs(x, _exact(complex(point)))), _PREC)
        if value is None:
            raise ValueError("no value")
        return value * (end - start)

    try:
        return mpmath.quad(g, [0, 1])
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None


def checked_on_segment(found: Optional[ConditionalValue], f: Expr, x: Symbol, a: Expr, b: Expr,
                       assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """A value of the other methods for ends not known to be real (rule
    2 of the module): ``found`` under the condition that the segment
    avoids the singular points of ``f``, when no value has a form of the
    real line in the parameters of the ends and the values agree with
    quadratures along the segment at complex values of the ends; ``None``
    otherwise. ``found`` itself for real ends or infinite ones.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.functions import log, Abs
    >>> from sympy_extras.integrals.conditions import ConditionalValue
    >>> from sympy_extras.integrals.segments import checked_on_segment
    >>> x, b = symbols('x b')
    >>> print(checked_on_segment(ConditionalValue(log(Abs(b))), 1/x, x, Integer(1), b))
    None
    >>> checked_on_segment(ConditionalValue(log(b)**2/2), log(x)/x, x, Integer(1), b)
    ConditionalValue(log(b)**2/2, (re(b) > 0) | Ne(im(b), 0))
    """
    if found is None or any(end in (oo, -oo, zoo) for end in (a, b)):
        return found
    plain = end_parameters(x, a, b, assumptions)
    if not plain:
        return found
    cases = found.cases()
    pairs = [(found.value, found.condition)] if cases is None else cases
    segment_condition: Optional[Boolean] = None
    kept: list[tuple[Expr, Boolean]] = []
    changed = False
    for value, condition in pairs:
        if all(ask(element(p, Reals), _with(assumptions, condition)) is True for p in plain):
            # a case of real ends (1/x over (p, q) for p, q > 0): the
            # range is real, as the methods read it
            kept.append((value, condition))
            continue
        changed = True
        if _real_forms(value, plain):
            continue
        if segment_condition is None:
            segment_condition = _avoids_singular_points(f, x, a, b, plain)
            if segment_condition is None:
                return None
        restricted = decide(and_(condition, segment_condition), assumptions)
        if restricted is None or isinstance(restricted, BooleanFalse):
            continue
        kept.append((value, restricted))
    if not changed:
        return found
    if not kept:
        return None
    result = ConditionalValue(kept[0][0], kept[0][1]) if len(kept) == 1 and cases is None \
        else ConditionalValue(Piecewise(*kept), or_(*[c for _, c in kept]))
    if len(plain) == 1 and not (f.free_symbols - {x}) and not _agrees_on_segment(result, f, x, a, b, plain[0]):
        return None
    return result


def _with(assumptions: Assumptions, condition: Boolean) -> list[Boolean]:
    """The assumptions and the condition, as a list."""
    found: list[Boolean] = [condition]
    if assumptions is None:
        return found
    if isinstance(assumptions, (Boolean, bool)):
        return found + [to_boolean(assumptions)]
    return found + [to_boolean(item) for item in assumptions]


def _avoids_singular_points(f: Expr, x: Symbol, a: Expr, b: Expr, plain: Sequence[Symbol]) -> Optional[Boolean]:
    """The condition that the segment avoids the singular points of
    ``f`` not at its ends, or ``None`` when they are not found."""
    points = singular_points(f, x)
    if points is None:
        return None
    conditions: list[Boolean] = []
    for s in points:
        if any(expand(s - end) == 0 for end in (a, b)):
            # (a singular point at an end: its integrability was decided
            # by the methods)
            continue
        condition = not_on_segment(s, a, b, plain)
        if condition is None:
            return None
        conditions.append(condition)
    return and_(*conditions)


def _agrees_on_segment(found: ConditionalValue, f: Expr, x: Symbol, a: Expr, b: Expr, p: Symbol) -> bool:
    """Whether the value agrees with the quadrature along the segment at
    the complex samples of ``p`` where its condition holds (the cuts of an
    antiderivative which the segment crosses)."""
    for real, imaginary in _SAMPLES:
        value: Basic = _exact(complex(real, imaginary))
        rule: dict[Basic, Basic] = {p: value}
        holds = found.condition.subs(rule)
        if not isinstance(holds, BooleanTrue):
            continue
        number = numeric_value(as_expr(found.as_piecewise(nan).subs(rule)), _PREC)
        expected = _segment_quadrature(f, x, as_expr(a.subs(rule)), as_expr(b.subs(rule)))
        if number is None or expected is None:
            continue
        if abs(number - expected) > mpmath.mpf(10)**-8 * max(1, abs(expected)):
            return False
    return True
