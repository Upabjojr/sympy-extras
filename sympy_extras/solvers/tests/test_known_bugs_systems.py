"""Regression tests of systems, integer equations and factors which were
left unsolved (sympy/sympy#31275 V235, V277, #31017)."""
from __future__ import annotations

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, Tuple, cbrt, sqrt
from sympy_extras.polys.polytools import factor
from sympy_extras.sets import EmptySet, Integers
from sympy_extras.sets.sets import point_set
from sympy_extras.solvers.solvers import solve_system

x, y = Symbol('x'), Symbol('y')


def test_integer_points_of_an_ellipse() -> None:
    found = solve(Eq(x**2 + y**2 + 3*x - 5, 0), [x, y], domain=Integers)
    assert found == point_set(*[Tuple(u, v) for u, v in ((-4, -1), (-4, 1), (1, -1), (1, 1))])
    m, n = Symbol('m', integer=True), Symbol('n', integer=True)
    for f in (m**2 + n**2 - 25, 3*m**2 - 2*m*n + 5*n**2 + m - 7*n - 40, m**2/2 + n**2/3 - 5, -m**2 - m*n - n**2 + 7,
              m**2 + n**2 - 3, m**2 + n**2 + 1):
        listed = [Tuple(u, v) for u in range(-15, 16) for v in range(-15, 16) if f.subs({m: u, n: v}) == 0]
        assert solve(Eq(f, 0), [m, n]) == (point_set(*listed) if listed else EmptySet), f


def test_system_of_exponential_binomials() -> None:
    m, n = Symbol('m', real=True), Symbol('n', real=True)
    system = [2**m - 2**(2*n), 4*2**m - 2**(4*n)]
    assert solve_system(system, [m, n]) == [{m: Integer(2), n: Integer(1)}]
    assert solve_system([2**m + 2**n, m - n], [m, n]) != [{m: Integer(0), n: Integer(0)}]
    assert solve_system([2**m + 3**n, 2**m - 1], [m, n]) == []
    # (over the complex numbers there are more: left unsolved)
    u, v = Symbol('u'), Symbol('v')
    assert solve_system([2**u - 2**(2*v), 4*2**u - 2**(4*v)], [u, v]) is None


def test_factors_over_a_field_of_a_high_degree() -> None:
    field = [sqrt(Integer(2)), I, cbrt(Integer(2)), Integer(-1)**Rational(1, 5)]
    assert factor(x**2 - 2, extension=field) == (x - sqrt(2))*(x + sqrt(2))
