"""Regression tests of the defects of the simplification of ``Piecewise``
listed in sympy/sympy#32180 (group C: SI2, SI11). The values are compared
with those of the input at the isolated points and on a grid, with exact
rationals."""
from __future__ import annotations

from fractions import Fraction

from sympy_extras.core import Eq, Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.functions import abs_, piecewise
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise_intervals, piecewise_simplify
from sympy_extras.simplify.simplify import simplify

x = Symbol('x', real=True)
y = Symbol('y', real=True)


def _grid() -> list[Expr]:
    points: list[Expr] = [Integer(k) for k in range(-5, 6)]
    return points + [Rational(k, 7) for k in range(-30, 31, 3)]


def _same_values(a: Expr, b: Expr, point: dict[Basic, Basic]) -> bool:
    return a.subs(point) == b.subs(point)


def test_SI2_the_isolated_points_of_a_non_strict_condition_stay() -> None:
    # sympy/sympy#32180 SI2: 3, 0 and Piecewise((1, x >= 3), (0, True)),
    # which lost the points x = 0 and x = 1 where the input is 1
    cases = [(piecewise((1, abs_(x) <= 0), (3, True)), Integer(0)),
             (piecewise((1, x**2 <= 0), (0, True)), Integer(0)),
             (piecewise((1, (x - 3)*(x - 1)**2 >= 0), (0, True)), Integer(1))]
    for e, point in cases:
        assert e.subs(x, point) == 1
        for found in (simplify(e), piecewise_simplify(e)):
            assert found.subs(x, point) == 1
            for value in _grid():
                assert _same_values(found, e, {x: value})


def test_SI2_piecewise_intervals_refuses_the_equations_on_demand() -> None:
    # the equations of the solved relations are dropped for an integral,
    # and reported with err_on_Eq
    e = piecewise((1, (x - 3)*(x - 1)**2 >= 0), (0, True))
    assert isinstance(e, Piecewise)
    ok, _ = piecewise_intervals(e, x, err_on_Eq=True)
    assert not ok
    ok, pieces = piecewise_intervals(e, x)
    assert ok and isinstance(pieces, list)
    e = piecewise((1, abs_(x) <= 0), (3, True))
    assert isinstance(e, Piecewise)
    ok, _ = piecewise_intervals(e, x, err_on_Eq=True)
    assert not ok
    # without isolated points the intervals are still found
    e = piecewise((1, x**2 >= 1), (0, True))
    assert isinstance(e, Piecewise)
    ok, pieces = piecewise_intervals(e, x, err_on_Eq=True)
    assert ok and isinstance(pieces, list)


def test_SI11_a_second_condition_with_another_symbol() -> None:
    # sympy/sympy#32180 SI11: TypeError: did not evaluate to a bool: 2 < y
    cases = [piecewise((1, x > 2), (2, x >= y), (0, True)), piecewise((1, x > 0), (2, x >= y)),
             piecewise((1, x > 2), (2, x > y), (0, True))]
    for e in cases:
        found = simplify(e)
        for xv in _grid():
            for yv in (Integer(-1), Integer(2), Rational(5, 2), Integer(3)):
                assert _same_values(found, e, {x: xv, y: yv})
    # also inside an equation
    eq = Eq(piecewise((1, x > 2), (2, x >= y), (0, True)), y)
    found_eq = eq.simplify()
    for xv in _grid():
        for yv in (Integer(0), Integer(1), Integer(2)):
            assert found_eq.subs({x: xv, y: yv}) == eq.subs({x: xv, y: yv})


def test_SI2_values_on_the_grid_are_exact() -> None:
    # the expanded condition of the third case is the same polynomial
    for k in range(-40, 41):
        t = Fraction(k, 4)
        assert ((t - 3)*(t - 1)**2 >= 0) == (t**3 - 5*t**2 + 7*t >= 3)
