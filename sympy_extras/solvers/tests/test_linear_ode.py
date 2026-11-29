from __future__ import annotations

from sympy import Function, exp, sqrt, simplify, Eq, Rational, cancel, S, besseli, besselj, besselk
from sympy.abc import x
from sympy.testing.pytest import raises

from sympy_extras.solvers.linear_ode_sympy import (LinearOperator, polynomial_solutions, rational_solutions,
    hyperexponential_solutions, reduce_order_linear, dsolve_linear)

y = Function('y')(x)


def _solves(L: LinearOperator, solution: object) -> bool:
    from sympy_extras._typing_sympy import as_expr
    return simplify(L(as_expr(solution))) == 0


def test_operator() -> None:
    L = LinearOperator.from_equation(Eq(x*y.diff(x, 2), (x + 2)*y.diff(x) - 2*y), y)
    assert L.coefficients == [2, -x - 2, x] and L.order == 2
    assert L(x**2 + 2*x + 2) == 0
    L = LinearOperator.from_equation(y.diff(x, 2) + y.diff(x)/x + y, y)
    assert L.coefficients == [x, 1, x]
    raises(ValueError, lambda: LinearOperator.from_equation(y.diff(x) - y**2, y))
    raises(ValueError, lambda: LinearOperator.from_equation(y.diff(x) - exp(x)*y, y))
    T = L.transformed(1/x)
    assert all(c.is_polynomial(x) for c in T.coefficients)


def test_polynomial_solutions() -> None:
    L = LinearOperator.from_equation(x*y.diff(x, 2) - (x + 2)*y.diff(x) + 2*y, y)
    assert polynomial_solutions(L) == [x**2 + 2*x + 2]
    # Legendre's equation with n = 3
    L = LinearOperator.from_equation((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 12*y, y)
    [p] = polynomial_solutions(L)
    assert cancel(p/(5*x**3 - 3*x)).is_constant(x)
    # a two dimensional space
    L = LinearOperator.from_equation(y.diff(x, 3), y)
    assert len(polynomial_solutions(L)) == 3
    assert polynomial_solutions(LinearOperator([S(-2), S.Zero, S.One], x)) == []
    assert polynomial_solutions(LinearOperator.from_equation(y.diff(x) - y, y)) == []


def test_rational_solutions() -> None:
    L = LinearOperator.from_equation(x**2*y.diff(x, 2) + 4*x*y.diff(x) + 2*y, y)
    assert set(rational_solutions(L)) == {1/x, 1/x**2}
    L = LinearOperator.from_equation((x**2 + 1)*y.diff(x, 2) + 2*x*y.diff(x) - 2*y, y)
    # solutions x and x*atan(x) + 1: only x is rational
    assert rational_solutions(L) == [x]
    L = LinearOperator.from_equation((x - 1)**2*y.diff(x, 2) + (x - 1)*y.diff(x) - y, y)
    found = rational_solutions(L)
    assert len(found) == 2 and all(_solves(L, s) for s in found)
    # denominators with an irreducible quadratic factor
    L = LinearOperator.from_equation((x**2 + 1)**2*y.diff(x, 2) + 4*x*(x**2 + 1)*y.diff(x) + 2*(x**2 + 1)*y + 0*y, y)
    found = rational_solutions(L)
    assert all(_solves(L, s) for s in found)


def test_hyperexponential_solutions() -> None:
    L = LinearOperator.from_equation(4*x**2*y.diff(x, 2) + 4*x*y.diff(x) - y, y)
    assert set(hyperexponential_solutions(L)) == {sqrt(x), 1/sqrt(x)}
    # Euler equation with exponents 1/3 and -1
    L = LinearOperator.from_equation(3*x**2*y.diff(x, 2) + 5*x*y.diff(x) - y, y)
    found = hyperexponential_solutions(L)
    assert len(found) == 2 and all(_solves(L, s) for s in found)
    # the hypergeometric equation with a, b, c = 1/2, 1/2, 3/2: (1-x^2) solutions
    L = LinearOperator.from_equation(x*(1 - x)*y.diff(x, 2) + (Rational(3, 2) - 3*x)*y.diff(x) - y/4, y)
    found = hyperexponential_solutions(L)
    assert all(_solves(L, s) for s in found)
    # not Fuchsian: nothing is attempted
    assert hyperexponential_solutions(LinearOperator.from_equation(y.diff(x, 2) - x*y, y)) == []


def test_reduce_order() -> None:
    L = LinearOperator.from_equation(y.diff(x, 2) - 3*y.diff(x) + 2*y, y)
    M = reduce_order_linear(L, exp(x))
    assert M.order == 1 and M.coefficients == [-1, 1]
    raises(ValueError, lambda: reduce_order_linear(L, x))


def test_dsolve_linear() -> None:
    found = dsolve_linear(x*y.diff(x, 2) - (x + 2)*y.diff(x) + 2*y, y)
    assert found == [x**2 + 2*x + 2, exp(x)]
    found = dsolve_linear(x**2*y.diff(x, 2) + 4*x*y.diff(x) + 2*y, y)
    assert set(found) == {1/x, 1/x**2}
    L = LinearOperator.from_equation((x**2 + 1)*y.diff(x, 2) + 2*x*y.diff(x) - 2*y, y)
    found = dsolve_linear((x**2 + 1)*y.diff(x, 2) + 2*x*y.diff(x) - 2*y, y)
    assert len(found) == 2 and all(_solves(L, s) for s in found)
    # third order with a rational and an exponential solution: reduction of order
    L = LinearOperator.from_equation(x*y.diff(x, 3) - (x + 3)*y.diff(x, 2) + 3*y.diff(x) - 0*y, y)
    found = dsolve_linear(x*y.diff(x, 3) - (x + 3)*y.diff(x, 2) + 3*y.diff(x), y)
    assert len(found) == 3 and all(_solves(L, s) for s in found)
    # Bessel of order 1/2 through Kovacic
    L = LinearOperator.from_equation(x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - Rational(1, 4))*y, y)
    found = dsolve_linear(x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - Rational(1, 4))*y, y, use_dsolve=False)
    assert len(found) == 2 and all(_solves(L, s) for s in found)
    # Airy: no Liouvillian solution; Bessel functions of order 1/3
    found = dsolve_linear(y.diff(x, 2) - x*y, y, use_dsolve=False)
    assert len(found) == 2 and all(s.has(besseli) or s.has(besselj) or s.has(besselk) for s in found)


def test_a_truncated_series_is_not_accepted_as_a_solution() -> None:
    # sympy-extras#37: the guard on dsolve's answer checked for Integral
    # but not for Order, so a truncated power series was returned as two
    # exact solutions, neither of which satisfies the equation.
    from sympy import Function, Eq, Order, expand
    from sympy.abc import x
    from sympy_extras.solvers.linear_ode_sympy import dsolve_linear
    y = Function('y')(x)
    ode = Eq(y.diff(x, 2) + (-2*x**2 - x + 1)*y.diff(x) + 3*y, 0)
    for s in dsolve_linear(ode, y) or []:
        assert not s.has(Order)
        assert expand(s.diff(x, 2) + (-2*x**2 - x + 1)*s.diff(x) + 3*s) == 0, s


def test_second_order_reduction_before_kovacic() -> None:
    from sympy_extras._timeout import clock
    from sympy import log
    from sympy_extras.solvers.linear_ode_sympy import _solve_operator
    # the rational solution (x - 1)/x gives the second one, with a log, by
    # a reduction of order; Kovacic's algorithm used to run first and to
    # take the whole time limit (30 s) on this operator (the scalar
    # equation of a gauge transformed system in test_linear_systems)
    L = LinearOperator([x**2 - 4, -x**3 + 4*x, x**4 - x**3 + 4*x**2], x)
    start = clock()
    found = _solve_operator(L, Function('y')(x), True, True)
    assert clock() - start < 15
    assert len(found) == 2 and all(cancel(L(s)) == 0 for s in found) and found[1].has(log)


def test_equation_whose_reduction_sympy_cannot_solve() -> None:
    # the bug (an audit against Mathematica 12.2): dsolve_linear raised
    # IndexError on y'''' + y'''/(x + 2) + q*y'' = 0: the equation in y'
    # left after the reduction by 1 went to SymPy's dsolve, whose power
    # series for the equation in y'' came out as Eq(g(x), O(1)), and
    # dsolve(Eq(f(x).diff(x), O(1)), f(x)) raises IndexError (SymPy 1.14).
    # The solutions of the equation in y'' are not Liouvillian (Kovacic),
    # so 1 and x are all the closed forms: a partial basis
    q = (3*x**3 + 16*x**2 + 28*x + 17)/(x**4 + 6*x**3 + 13*x**2 + 12*x + 4)
    L = LinearOperator([S.Zero, S.Zero, q, 1/(x + 2), S.One], x)
    solutions = dsolve_linear(L(y), y)
    assert len(solutions) == 2 and all(_solves(L, s) for s in solutions)
    assert simplify(solutions[1]/solutions[0]).has(x)


def test_sympy_dsolve_index_error_gives_a_partial_basis(monkeypatch: object) -> None:
    # the workaround of the SymPy bug above, where it is not avoided:
    # SymPy's dsolve raising IndexError leaves the solutions found
    import pytest
    import sympy.solvers.ode
    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    def failing(equation: object, f: object) -> object:
        raise IndexError('list index out of range')

    monkeypatch.setattr(sympy.solvers.ode, 'dsolve', failing)
    # the equation in y'' of the test above: no Liouvillian solution, so
    # dsolve is asked
    q = (3*x**3 + 16*x**2 + 28*x + 17)/(x**4 + 6*x**3 + 13*x**2 + 12*x + 4)
    L = LinearOperator([q, 1/(x + 2), S.One], x)
    assert dsolve_linear(L(y), y) == []
