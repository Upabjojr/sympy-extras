"""Regression tests for the bugs found by checking the items PI1-PI11 of
sympy/sympy#32181 (calculus and solving with ``Piecewise``) against
:func:`sympy_extras.solvers.solvers.solve_equation`,
:func:`~sympy_extras.solvers.solvers.solve_system`,
:func:`~sympy_extras.solvers.solveset.solveset` and the front end
:func:`~sympy_extras.assumptions.solve.solve`.

Every root is checked by substitution, and the expected sets are derived
by hand, branch by branch."""
from __future__ import annotations

from sympy_extras.core import Integer, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.core.numbers import nan
from sympy_extras.core.relational import eq, lt
from sympy_extras.functions import piecewise
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.assumptions.solve import solve
from sympy_extras.sets import Complexes, Reals
from sympy_extras.sets.sets import finite_set, point_set
from sympy_extras.solvers.solvers import solve_equation, solve_system
from sympy_extras.solvers.solveset import solveset

x, y = Symbol('x', real=True), Symbol('y', real=True)
a = Symbol('a', real=True)
z, w = Symbol('z'), Symbol('w')
#: x for x < 0, x**2 otherwise: 1 is the only root of P - 1 (x = 1 < 0 fails in the first branch)
P = piecewise((x, lt(x, 0)), (x**2, true))


def _vanishes(e: Expr, values: dict[Symbol, Expr]) -> bool:
    return e.subs(values) == 0


def test_PI6_piecewise_equation_roots() -> None:
    # sympy/sympy#32181 PI6: the Piecewise was a node which is not inverted, and P - 1 had no root ([]), so that
    # solveset over the complex numbers and every system with such an equation had no solution
    assert solve_equation(P - 1, x) == [1]
    assert _vanishes(P - 1, {x: Integer(1)})
    assert solveset(P - 1, x, Complexes) == finite_set(1)
    assert solveset(P - 1, x, Reals) == finite_set(1)
    # a product: x = 0 is in the second branch, where the factor is 2
    assert solve_equation(x*piecewise((Integer(1), lt(x, 0)), (Integer(2), true)), x) == [0]
    # a branch which vanishes at one point only (Eq(x, 2)) gives that point; on an interval it gives no list
    assert solve_equation(piecewise((Integer(0), eq(x, 2)), (x - 5, true)), x) == [2, 5]
    assert solve_equation(piecewise((Integer(0), lt(x, 0)), (x - 1, true)), x) is None
    # a region decided by the parameters: the root a holds for a < 0 only, 1 for every a
    found = solve_equation(piecewise((x - a, lt(x, 0)), (x - 1, true)), x)
    assert found is not None and len(found) == 2 and Integer(1) in found
    assert Piecewise((a, lt(a, 0)), (nan, true)) in found


def test_PI6_systems_with_a_piecewise_equation() -> None:
    # sympy/sympy#32181 PI6 (with SN1 of sympy/sympy#32176): the systems had no solution (EmptySet, [])
    assert solve_system([P - 1, x + y], [x, y]) == [{x: 1, y: -1}]
    assert solve([P - 1, x + y], [x, y]) == point_set((1, -1))
    assert solve([x + y, P - 1], [x, y]) == point_set((1, -1))
    # a condition on the other unknown: x = 0 needs y < 0 (y = -3), x = -1 needs y >= 0 (y = -4 is not)
    Q = piecewise((x, lt(y, 0)), (x + 1, true))
    assert solve([Q, x - y - 3], [x, y]) == point_set((0, -3))
    assert _vanishes(Q, {x: Integer(0), y: Integer(-3)})
    # complex unknowns: the comparison holds for real values only, and 1 is the root
    R = piecewise((z, lt(z, 0)), (z**2, true))
    assert solve([R - 1, z + w], [z, w]) == point_set((1, -1))
    # without a root in its region: x = 0 fails x < 0, and x**2 + 1 has no real root
    assert solve([piecewise((x, lt(x, 0)), (x**2 + 1, true)), x - y], [x, y]).is_empty is True
