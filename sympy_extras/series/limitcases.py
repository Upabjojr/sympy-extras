"""The cases of a limit at the isolated values of its parameters.

``limit(x/(x + b), x, 0)`` is ``0`` for every ``b`` but ``b = 0``, where
the expression is ``1``: the limit functions of the package return the
generic value, as SymPy's ``limit`` and Mathematica's ``Limit`` do, and
with ``cases=True`` the values of the parameters at which the limit
differs from it get cases of their own, before the generic value:
``Piecewise((1, Eq(b, 0)), (0, True))``.

The candidates are found by the machinery of the closed forms of the
package (:func:`sympy_extras._special_values.special_points`), applied
to the parts of the expression which decide its behaviour at the point:
with the variable written ``x0 + t`` (``1/t`` at infinity), the lowest
coefficient in ``t`` of the numerator and of the denominator of every
sum and product which is a rational function of ``t`` (the coefficient
which vanishes where the leading term changes: ``b`` in ``t + b``, in
``b*t`` and, at infinity, in ``b*x + 2``), the coefficients of the terms
of the other sums (``b`` in ``exp(x) + b``, whose term ``exp(x)`` leads
at ``-oo`` where ``b = 0``), the exponents with parameters (``a`` in
``x**a``), and the zeros of the denominators of the generic value
itself. At each candidate point the limit of the expression
written there is computed (with its own cases, so that the cases cascade:
``x/(x**2 + b*x + c)`` at ``c = 0``, then ``b = 0``) and compared with
the generic value at the point; a case is written only where they differ
or the generic value is undefined. An expression which is undefined for
every value of the variable at the point (``sin(a*x)/(b*x)`` at ``b =
0``) has no limit there: its case is ``nan``. A point at which the limit
is not found gets no case. The points are those of
:func:`~sympy_extras._special_values.special_points`: real, and with
``settings.complex_special_values`` the exact complex roots of linear and
quadratic factors for a parameter not known to be real (``x/(x + a**2 +
1)`` at ``0`` is ``1`` at ``a = I`` and ``a = -I``).

The search has a budget of its own, ``_BUDGET_SHARE`` of the time limit
of the settings; the points not reached in time get no case.

The module works on the objects of the core and imports no SymPy.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.core.limits import limit
>>> b, x = symbols('b x')
>>> limit(x/(x + b), x, 0), limit(x/(x + b), x, 0, cases=True)
(0, Piecewise((1, Eq(b, 0)), (0, True)))
"""
from __future__ import annotations

from typing import Callable, Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import preorder_traversal
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand
from sympy_extras.core.limits import Limit
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, nan, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.settings import settings

__all__ = ['limit_cases', 'LimitAt']

#: the limit of the expression at a point of the parameters (with its own
#: cases), ``None`` when it is not found
LimitAt = Callable[[dict[Symbol, Expr]], Optional[Expr]]

#: the share of ``settings.timeout`` given to the cases of one limit
_BUDGET_SHARE: Final = 0.1
#: the most candidate points tried
_MAX_POINTS: Final = 6
#: the most parts of the expression looked into
_MAX_PARTS: Final = 16


def _parameters(expr: Expr, z: Symbol, z0: Expr) -> list[Symbol]:
    return sorted((s for s in expr.free_symbols | z0.free_symbols if s != z), key=lambda s: s.name)


def _lowest_coefficient(p: Expr, t: Dummy) -> Optional[Expr]:
    """The coefficient of the lowest power of ``t`` in the polynomial
    ``p`` (``None`` when ``p`` is no polynomial in ``t`` or has no
    ``t``)."""
    if not p.has(t) or p.is_polynomial(t) is not True:
        return None
    degrees: dict[int, list[Expr]] = {}
    for term in Add.make_args(expand(p)):
        coefficient, exponent = as_expr(term).as_coeff_exponent(t)
        if not isinstance(exponent, Integer) or coefficient.has(t):
            return None
        degrees.setdefault(exponent.p, []).append(coefficient)
    for degree in sorted(degrees):
        c = expand(add(*degrees[degree]))
        if c != 0:
            return c
    return None


def _candidate_parts(expr: Expr, z: Symbol, z0: Expr, parameters: set[Symbol]) -> list[Expr]:
    """The parts of ``expr`` whose zeros in the parameters are candidates
    (see the module documentation)."""
    t = Dummy('t', positive=True)
    if isinstance(z0, Infinity):
        image: Expr = 1/t
    elif isinstance(z0, NegativeInfinity):
        image = -1/t
    else:
        image = z0 + t
    shifted = as_expr(expr._xreplace_evaluated({z: image}))
    parts: list[Expr] = []

    def keep(c: Expr) -> None:
        if c.free_symbols & parameters and not c.has(t) and c not in parts and len(parts) < _MAX_PARTS:
            parts.append(c)

    for node in preorder_traversal(shifted):
        if len(parts) >= _MAX_PARTS:
            break
        if not isinstance(node, Expr) or not node.has(t):
            continue
        if isinstance(node, Pow) and not node.exp.has(t):
            keep(node.exp)
        if node is shifted or isinstance(node, (Add, Mul)):
            numerator, denominator = node.as_numer_denom()
            for p in (numerator, denominator):
                c = _lowest_coefficient(p, t)
                if c is None and not p.has(t):
                    # a side free of t: where it vanishes the quotient is no power of t (acot(a*x) at oo is acot(a/t),
                    # 0, and pi/2 at a = 0, which had no case)
                    c = p
                if c is not None:
                    keep(c)
    # the coefficients of the terms of the sums which are no polynomials in t: where one vanishes the term which
    # leads may be another one (exp(x)/(exp(x) + b) at -oo is 0, and 1 at b = 0, which was not seen)
    for node in preorder_traversal(shifted):
        if len(parts) >= _MAX_PARTS:
            break
        if isinstance(node, Add) and node.has(t) and node.is_polynomial(t) is not True:
            for term in node.args:
                if isinstance(term, Expr):
                    keep(term.as_independent(t, as_Add=False)[0])
    return parts


def _same_value(special: Expr, generic: Expr) -> Optional[bool]:
    """Whether two limit values are the same; ``None`` when undecided."""
    if special == generic:
        return True
    if generic.has(nan, zoo) or special.has(nan, zoo):
        return False
    if special.is_infinite or generic.is_infinite:
        return special == generic
    from sympy_extras.simplify.simplify import simplify
    difference = attempt(lambda: simplify(special - generic), settings.timeout, native=True)
    if difference is None:
        return None
    if difference == 0:
        return True
    if difference.is_number and difference.is_zero is False:
        return False
    return None


def _flattened(special: Expr, condition: Boolean) -> list[tuple[Expr, Boolean]]:
    """The value at a point as cases under the point's ``condition``."""
    if isinstance(special, Piecewise):
        return [(pair.expr, and_(condition, pair.cond)) for pair in special.args]
    return [(special, condition)]


def limit_cases(generic: Expr, expr: Expr, z: Symbol, z0: Expr, at: LimitAt,
                assumptions: Optional[list[Boolean]] = None) -> Expr:
    """``generic``, the limit of ``expr`` as ``z`` tends to ``z0``, with
    a case before it for each isolated value of the parameters at which
    the limit ``at(point)`` of the expression written there differs from
    it (see the module documentation); ``generic`` itself when there is
    none, or when it is an unevaluated ``Limit``.

    >>> from sympy_extras.core import Integer, symbols
    >>> from sympy_extras.core.limits import limit
    >>> from sympy_extras.series.limitcases import limit_cases
    >>> b, x = symbols('b x')
    >>> e = x/(x - b)
    >>> limit_cases(limit(e, x, 1), e, x, Integer(1), lambda point: limit(e.xreplace(point), x, 1))
    Piecewise((oo, Eq(b, 1)), (1/(1 - b), True))
    """
    from sympy_extras._special_values import (Point, complex_point, point_assumptions, point_condition,
                                              replaced_at_point, special_points)
    parameters = _parameters(expr, z, z0)
    if not parameters or isinstance(generic, Limit) or generic.has(Limit):
        return generic
    end: Optional[float] = None if settings.timeout is None else _BUDGET_SHARE * settings.timeout

    def search() -> list[tuple[Expr, Boolean, int]]:
        points: list[Point] = []
        parts = _candidate_parts(expr, z, z0, set(parameters))
        branches = [pair.expr for pair in generic.args] if isinstance(generic, Piecewise) else [generic]
        for part in [1/c for c in parts] + branches:
            for point in special_points(part, parameters, assumptions):
                if point not in points and not any(v.has(z) for v in point.values()):
                    points.append(point)
        # (the complex points, with settings.complex_special_values, after the real ones of every part: they never
        # take their places among the _MAX_POINTS tried)
        points = [point for point in points if not complex_point(point)] + [point for point in points
                                                                            if complex_point(point)]
        found: list[tuple[Expr, Boolean, int]] = []
        for point in points[:_MAX_POINTS]:
            if point_assumptions(point, assumptions) is None:
                continue
            try:
                instance = replaced_at_point(expr, point)
                generic_at = replaced_at_point(generic, point)
            except (ValueError, TypeError, ZeroDivisionError, PoleError):
                continue
            special: Optional[Expr]
            if instance.has(nan, zoo):
                special = nan                   # undefined for every value of the variable: no limit
            else:
                special = at(point)
            if special is None or isinstance(special, Limit) or special.has(Limit, AccumBounds):
                continue
            for value, condition in _flattened(special, point_condition(point)):
                # (a branch of the value at the point which the generic value gives there needs no case: the
                # generic one of (a*x + 1)/(b*x + 2) at a = 0 is 0, a/b there)
                if _same_value(value, generic_at) is True:
                    continue
                if all(condition != other[1] for other in found):
                    found.append((value, condition, len(condition.atoms(Eq))))
        return found

    cases = attempt(search, end, native=True)
    if not cases:
        return generic
    # (the cases with more equations first, as the closed forms of the package)
    cases.sort(key=lambda case: -case[2])
    pieces: list[tuple[Expr, Boolean]] = [(value, condition) for value, condition, _ in cases]
    if isinstance(generic, Piecewise):
        pieces.extend((pair.expr, pair.cond) for pair in generic.args)
    else:
        pieces.append((generic, true))
    return piecewise(*pieces)
