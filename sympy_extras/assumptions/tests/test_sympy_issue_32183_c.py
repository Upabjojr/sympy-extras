"""The exact range of a product of intervals with open ends
(sympy/sympy#32183 TI8, SymPy's ``SetExpr`` products; here
:func:`~sympy_extras.assumptions.intervals.monotone_range`), checked by
enumeration of the attained values, and the ranges of functions with a
jump or a pole (TI10, SymPy's ``imageset`` of ``acot``)."""
from __future__ import annotations

from fractions import Fraction
from itertools import product

from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.relational import Gt
from sympy_extras.functions import acot, arg, exp, floor, tan
from sympy_extras.assumptions.analysis import decide_relational, signs_multivariate
from sympy_extras.assumptions.facts import Facts
from sympy_extras.assumptions.intervals import Box, Openness, corner_signs, monotone_range
from sympy_extras.sets import Interval, interval

x, y = Symbol('x'), Symbol('y')


def _box(a: int, b: int, c: int, d: int) -> Box:
    return {x: (Integer(a), Integer(b)), y: (Integer(c), Integer(d))}


def test_unattained_corner_with_a_vanishing_partial_derivative() -> None:
    # TI8: x*y on [0, 1] x (-1, 0] was Interval(-1, 0), although -1 = 1*(-1) needs y = -1; the partial
    # derivatives vanish on the box, so that the open corner was taken for an attained one
    assert monotone_range(x*y, _box(0, 1, -1, 0), {x: (False, False), y: (True, False)}) == \
        Interval(Integer(-1), Integer(0), True, False)
    assert monotone_range(x*y, _box(-1, 0, 0, 1), {x: (False, False), y: (False, True)}) == \
        Interval(Integer(-1), Integer(0), True, False)
    assert monotone_range(x*y, _box(0, 1, 0, 1), {x: (False, False), y: (False, True)}) == \
        Interval(Integer(0), Integer(1), False, True)
    # the value at an open corner is attained along a face where the function is constant: x*y = 0 at x = 0
    assert monotone_range(x*y, _box(0, 1, 0, 1), {x: (False, False), y: (True, False)}) == interval(0, 1)
    # the sign of x*y - 1 under 0 <= x <= 1, 0 <= y < 1 is -1 only (it was {-1, 0})
    facts = Facts([x >= 0, x <= 1, y >= 0, y < 1])
    assert signs_multivariate(x*y - 1, [x, y], facts) == frozenset([-1])
    # the infimum 0 of exp(-x)*y for x >= 0, 1 <= y <= 2 is a limit at x = oo, where the slope in x tends to 0:
    # the range was Interval(0, 2)
    found = monotone_range(exp(-x)*y, {x: (Integer(0), oo), y: (Integer(1), Integer(2))},
                           {x: (False, True), y: (False, False)})
    assert found is None or found == Interval(Integer(0), Integer(2), True, False)


def test_products_of_intervals_by_enumeration() -> None:
    # every box with ends in -1, 0, 1 and every choice of open ends: the attained values of x*y found on a
    # grid which contains every corner and every point of the axes (the extremes of x*y on a box are at the
    # corners, and on an edge only where it is constant, which is on an axis)
    def grid(lo: int, hi: int, lo_open: bool, hi_open: bool) -> list[Fraction]:
        points = [Fraction(k, 2) for k in range(2*lo, 2*hi + 1)]
        return [p for p in points if (p > lo or not lo_open) and (p < hi or not hi_open)]

    ends = [(a, b) for a in range(-1, 2) for b in range(-1, 2) if a < b]
    answered = 0
    for (a, b), (c, d) in product(ends, ends):
        for xl, xr, yl, yr in product([False, True], repeat=4):
            openness: Openness = {x: (xl, xr), y: (yl, yr)}
            found = monotone_range(x*y, _box(a, b, c, d), openness)
            if found is None:
                continue
            values = {p*q for p in grid(a, b, xl, xr) for q in grid(c, d, yl, yr)}
            corners = [Fraction(p*q) for p in (a, b) for q in (c, d)]
            low, high = min(corners), max(corners)
            expected = Interval(Rational(low.numerator, low.denominator), Rational(high.numerator, high.denominator),
                                low not in values, high not in values)
            assert found == expected, ((a, b, xl, xr), (c, d, yl, yr), found, expected)
            answered += 1
    # the 64 boxes on which x*y is monotone in both variables (no range with 0 strictly inside)
    assert answered == 64


def test_functions_with_a_jump_or_a_pole_are_not_monotone() -> None:
    r = Symbol('r', real=True)
    closed: Openness = {r: (False, False)}
    # TI10: acot(r) on [-1, 1] was EmptySet (its derivative -1/(r**2 + 1) is negative, but it jumps from -pi/2 to
    # pi/2 at 0, where acot(0) = pi/2), and the signs of acot(r) - 1/2 were {1} (acot(-1) = -pi/4)
    box: Box = {r: (Integer(-1), Integer(1))}
    assert monotone_range(acot(r), box, closed) is None
    assert corner_signs(acot(r) - Rational(1, 2), box, closed) is None
    # tan(r) on [1, 2] (a pole at pi/2) was EmptySet; arg(r) on [-1, 1] (pi, then 0) was {pi}
    assert monotone_range(tan(r), {r: (Integer(1), Integer(2))}, closed) is None
    assert monotone_range(arg(r), box, closed) is None
    assert monotone_range(floor(r), {r: (Integer(0), Integer(2))}, closed) is None
    # the relation acot(r) + s > 0 under -1 <= r <= 1, 0 <= s <= 1/10 was True; it fails at r = -1, s = 0
    s = Symbol('s', real=True)
    facts = Facts([r >= -1, r <= 1, s >= 0, s <= Rational(1, 10)])
    assert decide_relational(Gt(acot(r) + s, 0), facts) is not True
