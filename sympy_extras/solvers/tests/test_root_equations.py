"""Tests of the conditions between a principal root of the parameter and
a number, written as the value of the parameter: a case under
``Ne((-a)**(1/3), -1 + sqrt(3))`` names the exceptional point by an
equation which the reader has to solve; it is ``Ne(a, 10 - 6*sqrt(3))``.

The principal root ``w**(1/n)`` is the number ``t`` exactly where ``t``
is its own principal root of ``t**n``, which holds for ``t >= 0``, and
``w = t**n``; it is no negative number. The values are checked exactly:
the root of the value found is the number, by the minimal polynomial of
their difference."""
from __future__ import annotations

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Dummy, Eq, Integer, Ne, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, and_
from sympy_extras.core.relational import eq
from sympy_extras.polys.numberfields.minpoly import minimal_polynomial
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.sets import finite_set, union
from sympy_extras.solvers.solvers import root_equation
from sympy_extras.solvers.transcendental import parameter_condition

x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)
_THIRD = Rational(1, 3)


def _is_zero(e: Expr) -> bool:
    w = Dummy('w')
    return minimal_polynomial(e, w) == w


def test_the_exceptional_point_of_a_cube_root_as_a_value_of_the_parameter() -> None:
    # was left as Ne((-a)**(1/3), -1 + sqrt(3))
    point = 10 - 6*sqrt(3)
    assert root_equation((-a)**_THIRD - (-1 + sqrt(3))) == eq(a, point)
    assert parameter_condition(Ne((-a)**_THIRD, -1 + sqrt(3))) == Ne(a, point)
    assert parameter_condition(Eq((-a)**_THIRD, -1 + sqrt(3))) == eq(a, point)
    # exactly: the cube root of minus the value is the number
    assert _is_zero(as_expr((-point)**_THIRD - (-1 + sqrt(3))))
    # beside other conditions on a real parameter
    assert parameter_condition(and_(r < 0, Ne((-r)**_THIRD, -1 + sqrt(3)))) == and_(r < 0, Ne(r, point))


def test_root_equations() -> None:
    cases: list[tuple[Expr, Expr, Symbol]] = [
        (sqrt(a) - 3, Integer(9), a), (2*sqrt(a + 1) - 3, Rational(5, 4), a), (a**_THIRD - 2, Integer(8), a),
        ((1 - 2*a)**Rational(1, 4) - sqrt(2), Rational(-3, 2), a), (3 - sqrt(r), Integer(9), r),
        (sqrt(a), Integer(0), a), ((-a)**_THIRD + 1 - sqrt(3), 10 - 6*sqrt(3), a)]
    for e, value, symbol in cases:
        found = root_equation(e)
        assert found == eq(symbol, value), (e, found)
        assert _is_zero(as_expr(e.subs(symbol, value))), (e, value)
    # a principal root is no negative number: no value of the parameter (a = 1 is none: sqrt(1) = 1)
    assert isinstance(root_equation(sqrt(a) + 1), BooleanFalse)
    assert isinstance(root_equation(a**_THIRD + 2), BooleanFalse)
    assert isinstance(parameter_condition(Ne(a**_THIRD, -2)), BooleanTrue)
    assert isinstance(parameter_condition(Eq(sqrt(a), 1 - sqrt(2))), BooleanFalse)
    # a radicand which is not linear in one symbol: the equation on the radicand
    assert root_equation(sqrt(a**2 - 1) - 2) == eq(a**2 - 1, 4)
    # not of the form: two roots, a number which is not real, another parameter
    b = Symbol('b')
    for other in (sqrt(a) + sqrt(a + 1) - 2, sqrt(a) - b, a - 3, a**2 - 3, a**Rational(2, 3) - 1):
        assert root_equation(other) is None, other
    from sympy_extras.core import I
    assert root_equation(sqrt(a) - I) is None


def test_a_real_root_which_a_statement_excludes() -> None:
    # solve(x**3 - a, x, Ne(x, 2), domain=Reals) had the condition Ne(a**(1/3), 2) on its first case
    assert solve(x**3 - a, x, Ne(x, 2), domain=Reals) == union(
        condition_set(x, and_(a >= 0, Ne(a, 8)), finite_set(a**_THIRD)),
        condition_set(x, a <= 0, finite_set(-(-a)**_THIRD)))
    # x**2 = a beside Ne(x, 3): sqrt(a) is 3 at a = 9, -sqrt(a) never
    assert solve(x**2 - a, x, Ne(x, 3), domain=Reals) == union(
        condition_set(x, and_(a >= 0, Ne(a, 9)), finite_set(sqrt(a))),
        condition_set(x, a >= 0, finite_set(-sqrt(a))))
    # the statement an equation: the value of the parameter
    found = solve(x**3 + a, x, Eq(x, sqrt(3) - 1), domain=Reals)
    assert found == condition_set(x, eq(a, 10 - 6*sqrt(3)), finite_set((-10 + 6*sqrt(3))**_THIRD))
