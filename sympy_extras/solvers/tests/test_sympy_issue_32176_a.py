"""Regression tests for the bugs found by checking the bug dump
sympy/sympy#32176 (systems of equations, linear systems) against this
package, group A: ``solve_equation``, ``solve_system`` and the linear
helpers. Every solution is checked by substitution."""
from __future__ import annotations

from sympy_extras.core import Float, I, Integer, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, log, sin
from sympy_extras.solvers.linsolve import numeric_linear_solution, solve_linear_unique
from sympy_extras.solvers.solvers import Solution, solve_equation, solve_system

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
#: zero, without being written 0
H = (a + 1)**2 - a**2 - 2*a - 1
S1 = sin(Integer(1))**2 + cos(Integer(1))**2 - 1


def _zero(e: Expr) -> bool:
    return e.equals(Integer(0)) is True


def _solves(solution: Solution, equations: list[Expr], free: dict[Symbol, Expr]) -> bool:
    """Whether the solution, its free unknowns at the values ``free``, solves the equations."""
    values = {k: v.subs(free) for k, v in solution.items()}
    values.update(free)
    return all(_zero(e.subs(values)) for e in equations)


def test_SL3_vanishing_factor_of_one_equation() -> None:
    # sympy/sympy#32176 SL3: H*x is zero for every x (as 0 = 0, no solution is listed: SymPy's convention), and
    # [0] was its solution; H*x = 1 has none
    assert solve_equation(H*x, x) == []
    assert solve_equation(H*x - 1, x) == []
    # the systems were right
    assert solve_system([H*x, x + y - 1], [x, y]) == [{x: 1 - y}]
    assert solve_system([H*x - 1, x + y - 1], [x, y]) == []


def test_SL5_dependent_transcendental_coefficients() -> None:
    # sympy/sympy#32176 SL5: sin(2) = 2*sin(1)*cos(1), the first equation is sin(1) times the left side of the
    # second with another right side: no solution. Both values were zoo
    assert solve_system([sin(Integer(1))*x + sin(Integer(2))*y - 1, x + 2*cos(Integer(1))*y - 1], [x, y]) == []
    assert solve_system([log(Integer(6))*x + y - 1, (log(Integer(2)) + log(Integer(3)))*x + y - 2], [x, y]) == []
    # S1*x = 1 is 0 = 1: the root was zoo
    assert solve_system([S1*x - 1], [x]) == []
    assert solve_equation(S1*x - 1, x) == []
    # the second equation is the first divided by 2**a (4**a = (2**a)**2): a line, not the point (2**(-a), 0)
    equations = [2**a*x + 4**a*y - 1, x + 2**a*y - 2**(-a)]
    found = solve_system(equations, [x, y])
    assert found is not None and len(found) == 1 and y not in found[0]
    for k in range(-2, 3):
        for t in (Integer(0), Rational(3, 7), Integer(5)):
            assert _solves(found[0], equations, {a: Integer(k), y: t})
    # x + y = 1 twice: the line, not the point (1, 0)
    equations = [x + y - 1, x + (sin(a)**2 + cos(a)**2)*y - 1]
    found = solve_system(equations, [x, y])
    assert found == [{x: 1 - y}]


def test_SL5_vanishing_leading_coefficient_of_a_polynomial() -> None:
    # (a leading coefficient which is zero: the root of the linear equation left)
    assert solve_equation(S1*x**2 + x - 1, x) == [Integer(1)]
    found = solve_system([S1*x**2 + x - y, y - 1], [x, y])
    assert found == [{x: Integer(1), y: Integer(1)}]


def test_SL6_vanishing_numeric_coefficient() -> None:
    # sympy/sympy#32176 SL6: the coefficients are exactly zero; the solution of the third was (x, 1), which
    # is right
    c = (1 + I)**2 - 2*I
    assert solve_equation(c*x - 1, x) == []
    assert solve_equation((1/(sqrt(2) - 1) - sqrt(2) - 1)*x - 1, x) == []
    assert solve_system([c*x + y - 1], [x, y]) == [{y: Integer(1)}]


def test_SL8_non_commutative_symbols_are_refused() -> None:
    # sympy/sympy#32176 SL8: solve_linear_unique gave B*A**(-1) for A*X = B (A**(-1)*B is the solution),
    # solve_equation and solve_system raised AttributeError
    A, B, X = (Symbol(name, commutative=False) for name in 'ABX')
    assert solve_linear_unique([A*X - B], [X]) is None
    assert solve_linear_unique([X*A + X - B], [X]) is None
    assert numeric_linear_solution([X - 1, A]) is None
    assert solve_equation(A*X - X*A - B, X) is None
    assert solve_equation(A*X*B - 1, X) is None
    assert solve_system([A*X - X*A - B], [X]) is None
    # the commutative ones as before
    assert solve_linear_unique([a*x - 1, y - x], [x, y]) == [1/a, 1/a]


def test_SP8_flags_checked_at_the_exact_roots() -> None:
    # sympy/sympy#32176 SP8: 4.0 is not told to be prime, and was a root of p**2 = 16.0 for a prime p; the
    # system kept p = 4 (and -4) even with exact coefficients
    p = Symbol('p', prime=True)
    e = Symbol('e', even=True)
    assert solve_equation(p**2 - Float(16.0), p) == []
    assert solve_equation(p**2 - 16, p) == []
    assert solve_system([p**2 - Float(16.0), y - p], [p, y]) == []
    assert solve_system([p**2 - 16, y - p], [p, y]) == []
    assert solve_system([e - Float(1.0), y - e], [e, y]) == []
    assert solve_system([e - 1, y - e], [e, y]) == []
    # the roots which have the flags are kept, written with floats
    found = solve_equation(p**2 - Float(9.0), p)
    assert found is not None and len(found) == 1 and abs(complex(found[0]) - 3) < 1e-12
    assert solve_system([p**2 - 9, y - p], [p, y]) == [{p: Integer(3), y: Integer(3)}]
    q = Symbol('q', positive=True)
    found = solve_equation(q**2 - Float(2.0), q)
    assert found is not None and len(found) == 1 and abs(complex(found[0]) - 2**0.5) < 1e-12


def test_SP1_a_point_given_again_in_another_form() -> None:
    # sympy/sympy#32176 SP1: solve_system gave the 9 points of [(y**3 - 3*y + 1)*(y**3 - 4*y + 1),
    # (y**3 - 4*y + 1)*(x**2 - 1), (y**3 - 3*y + 1)*x, x*(x**2 - 1)] as 12, x = 0 being written sqrt(h) and
    # -sqrt(h) for h a polynomial in a Cardano root which vanishes. The system takes minutes: the forms are
    # built here. h is 0 ((1 + sqrt(2))**2 = 3 + 2*sqrt(2)), and (sqrt(2) + sqrt(3))**2 = 5 + 2*sqrt(6)
    from sympy_extras.solvers.solvers import _distinct_points
    h = (1 + sqrt(2))**2 - 2*sqrt(2) - 3
    r = sqrt(2) + sqrt(3)
    found = _distinct_points([{x: sqrt(h), y: r}, {x: -sqrt(h), y: sqrt(5 + 2*sqrt(6))}, {x: Integer(1), y: r},
                              {x: 1 + Rational(1, 10**8), y: r}])
    # the last two are distinct points, however close
    assert found == [{x: Integer(0), y: r}, {x: Integer(1), y: r}, {x: 1 + Rational(1, 10**8), y: r}]


def test_SP1_every_point_of_a_system_with_a_cubic() -> None:
    # sympy/sympy#32176 SP1 (SymPy lost points): x = 0, y = 4, and x = +-sqrt(4 - r) for the three roots r of
    # y**3 - 3*y + 1, checked against the roots of mpmath
    import mpmath
    found = solve_system([x*(y**3 - 3*y + 1), x**2 + y - 4], [x, y])
    assert found is not None and len(found) == 7
    values = [(complex(s[x].evalf(30)), complex(s[y].evalf(30))) for s in found]
    expected = [(0j, 4 + 0j)] + [(sign*complex(mpmath.sqrt(4 - r)), complex(r))
                                  for r in mpmath.polyroots([1, 0, -3, 1], extraprec=50) for sign in (1, -1)]
    expected.sort(key=lambda p: (p[0].real, p[0].imag, p[1].real, p[1].imag))
    values.sort(key=lambda p: (p[0].real, p[0].imag, p[1].real, p[1].imag))
    assert all(abs(p[0] - q[0]) < 1e-12 and abs(p[1] - q[1]) < 1e-12 for p, q in zip(values, expected))


def test_SL5_solveset_over_the_complex_numbers() -> None:
    # sympy/sympy#32176 SL5, through the coefficients of solve_equation: solveset gave {nan} for
    # S1*x**2 + x - 1 = 0 (S1 = 0: the root is 1) and {1/S1} for S1*x - 1 = 0, which has no root
    from sympy_extras.sets import Complexes, ConditionSet, EmptySet, FiniteSet
    from sympy_extras.solvers.solveset import solveset
    assert solveset(S1*x**2 + x - 1, x, Complexes) == FiniteSet(Integer(1))
    # (left unsolved, or no root)
    found = solveset(S1*x - 1, x, Complexes)
    assert found is EmptySet or isinstance(found, ConditionSet)
