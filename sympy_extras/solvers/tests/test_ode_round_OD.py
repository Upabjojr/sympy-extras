"""ODE round, task OD: linear equations with special function solutions.

Every solution is checked here by substitution, numerically, at several
points and values of the parameters (never by the solver's own check)."""
from __future__ import annotations

from typing import Optional

from sympy_extras.core import Function, Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.power import sqrt
from sympy_extras.functions import (Hyper, MeijerG, Piecewise, chebyshevt, chebyshevu, cos, elliptic_e, elliptic_k,
                                    hermite, hyper, legendre, sin)
from sympy_extras.solvers.linear_ode import dsolve_linear
from sympy_extras.solvers.ode import solve_ode
from sympy_extras.solvers.special import special_solutions, whittaker_w
from sympy_extras.solvers.special_check import solves_by_special_odes

x = Symbol('x')
y = Function('y')(x)
a, b, c, k, m, n = (Symbol(name) for name in ('a', 'b', 'c', 'k', 'm', 'n'))
_POINTS = (Rational(3, 10), Rational(7, 10))


def _vanishes(equation: Expr, solution: Expr, values: Optional[list[dict[Basic, Basic]]] = None,
              points: tuple[Rational, ...] = _POINTS) -> bool:
    """The residual is 0 at the points, for each assignment of the
    parameters."""
    residual = equation.subs(y, solution).doit()
    scale = solution
    for assignment in values or [{}]:
        for point in points:
            at: dict[Basic, Basic] = dict(assignment)
            at[x] = point
            value = complex(residual.subs(at).evalf(30))
            size = abs(complex(scale.subs(at).evalf(30)))
            if abs(value) > 1e-12*max(1.0, size):
                return False
    return True


def _independent(equation: Expr, found: list[Expr], at: dict[Basic, Basic], where: Rational = Rational(2, 5)) -> bool:
    """The Wronskian at a point is not 0."""
    u, v = found
    w = (u*v.diff(x) - v*u.diff(x)).doit()
    point: dict[Basic, Basic] = dict(at)
    point[x] = where
    return abs(complex(w.subs(point).evalf(30))) > 1e-8


def _check(equation: Expr, found: Optional[list[Expr]], values: list[dict[Basic, Basic]]) -> None:
    assert found is not None and len(found) == 2, found
    for s in found:
        assert _vanishes(equation, s, values), s
    assert _independent(equation, found, values[0])


_GENERIC: list[dict[Basic, Basic]] = [{a: Rational(3, 10), b: Rational(17, 10), c: Rational(23, 10), k: Rational(2, 7),
                                       m: Rational(5, 11), n: Rational(2, 5)},
                                      {a: Rational(-7, 3), b: Rational(5, 4), c: Rational(1, 6), k: Rational(-3, 5),
                                       m: Rational(1, 3), n: Rational(13, 6)}]


def test_legendre_of_general_degree() -> None:
    # gave one solution, a 2F1 of (1 - x)/2 divided by sqrt(x**2 - 1)
    equation = (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + n*(n + 1)*y
    found = special_solutions(equation, y)
    _check(equation, found, _GENERIC)
    assert found is not None and found[0] == legendre(n, x)


def test_legendre_where_the_solution_at_infinity_fails() -> None:
    # at n = -1, -2, ... the solution at infinity of exponent n + 1 was the
    # polynomial legendre(-n - 1, x) = legendre(n, x) (one solution only),
    # and at n = -3/2, -5/2, ... its 2F1 had the lower parameter 2*n + 2 a
    # nonpositive integer: there the other exponent, -n, is taken
    equation = (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + n*(n + 1)*y
    found = special_solutions(equation, y)
    assert found is not None and len(found) == 2 and isinstance(found[1], Piecewise)
    # at x > 1, where 2/(x + 1) is inside the disc of the 2F1 (fast to evaluate)
    points = (Rational(3, 2), Rational(3))
    for value in (Integer(-1), Integer(-2), Integer(-3), Rational(-5, 2), Rational(-3, 2), Rational(-1, 2), Integer(0),
                  Integer(2), Rational(2, 5)):
        at = equation.subs(n, value)
        pair = [s.subs(n, value) for s in found]
        assert all(_vanishes(at, s, None, points) for s in pair), (value, pair)
        assert _independent(at, pair, {}, Rational(2)), (value, pair)
    # the general solution of solve_ode, at those values too (its case at
    # n = 1/2 and n = -3/2 in elliptic integrals comes from the isolated
    # values of the generic branch)
    general = solve_ode(equation, y)[0].rhs
    C1, C2 = Symbol('C1'), Symbol('C2')
    for value in (Integer(-1), Integer(-2), Rational(1, 2)):
        at = equation.subs(n, value)
        g = general.subs(n, value)
        pair = [g.diff(C1), g.diff(C2)]
        assert all(_vanishes(at, s, None, points) for s in pair), (value, pair)
        assert _independent(at, pair, {}, Rational(2)), (value, pair)


def test_complete_elliptic_integrals() -> None:
    # gave nothing
    equation = x*(1 - x**2)*y.diff(x, 2) + (1 - 3*x**2)*y.diff(x) - x*y
    found = special_solutions(equation, y)
    assert found == [elliptic_k(x**2), elliptic_k(1 - x**2)]
    _check(equation, found, [{}])
    # E(k**2) and K(1 - k**2) - E(1 - k**2) (DLMF 19.4.2)
    equation = x*(1 - x**2)*y.diff(x, 2) + (1 - x**2)*y.diff(x) + x*y
    found = special_solutions(equation, y)
    assert found == [elliptic_e(x**2), elliptic_k(1 - x**2) - elliptic_e(1 - x**2)]
    _check(equation, found, [{}])
    # the parameter m = k**2 itself
    equation = x*(1 - x)*y.diff(x, 2) + (1 - 2*x)*y.diff(x) - y/4
    found = special_solutions(equation, y)
    assert found == [elliptic_k(x), elliptic_k(1 - x)]
    _check(equation, found, [{}])


def test_kummer_with_integer_b() -> None:
    # 1 - b an integer: the second solution was missing (M_{k,-mu} is
    # undefined); it is Whittaker's W, a Meijer G-function
    equation = x*y.diff(x, 2) + (1 - x)*y.diff(x) - y/3
    found = special_solutions(equation, y)
    _check(equation, found, [{}])
    assert found is not None and found[0] == hyper((Rational(1, 3),), (1,), x)
    assert found[1].has(MeijerG)
    equation = x*y.diff(x, 2) + (2 - x)*y.diff(x) - y/3
    _check(equation, special_solutions(equation, y), [{}])


def test_whittaker_w() -> None:
    t = Symbol('t')
    w = whittaker_w(k, m, t)
    equation = Function('w')(t).diff(t, 2) + (-Rational(1, 4) + k/t + (Rational(1, 4) - m**2)/t**2)*Function('w')(t)
    residual = equation.subs(Function('w')(t), w).doit()
    for at in _GENERIC:
        point: dict[Basic, Basic] = dict(at)
        point[t] = Rational(3, 2)
        assert abs(complex(residual.subs(point).evalf(30))) < 1e-15


def test_laguerre_of_general_index() -> None:
    # the second solution is W_{-kappa, mu}(-x) at kappa - mu - 1/2 = n in
    # Naturals0 (where W_{kappa, mu}(x) is a multiple of the first)
    equation = x*y.diff(x, 2) + (1 - x)*y.diff(x) + n*y
    found = special_solutions(equation, y)
    _check(equation, found, _GENERIC)
    assert found is not None and isinstance(found[1], Piecewise)
    for value in (Integer(0), Integer(2)):
        at: list[dict[Basic, Basic]] = [{n: value}]
        assert _vanishes(equation, found[1], at)
        assert _independent(equation, [found[0].subs(n, value), found[1].subs(n, value)], at[0])


def test_hermite_of_general_index() -> None:
    equation = y.diff(x, 2) - 2*x*y.diff(x) + 2*n*y
    found = special_solutions(equation, y)
    _check(equation, found, _GENERIC)
    assert found is not None and found[0] == hermite(n, x)
    for value in (Integer(1), Integer(2)):
        at: list[dict[Basic, Basic]] = [{n: value}]
        assert _vanishes(equation, found[1], at)
        assert _independent(equation, [found[0].subs(n, value), found[1].subs(n, value)], at[0])


def test_gauss_with_integer_c_through_solve_ode() -> None:
    # c = 1: logarithmic at 0, the second solution at 1. solve_ode gave
    # nothing: its check could not prove the derivatives of the 2F1 (the
    # functions of shifted parameters), and dropped the solutions
    equation = x*(1 - x)*y.diff(x, 2) + (1 - (Rational(1, 4) + Rational(1, 3) + 1)*x)*y.diff(x) - y/12
    found = special_solutions(equation, y)
    _check(equation, found, [{}])
    solved = solve_ode(equation, y)
    assert len(solved) == 1
    general = solved[0].rhs
    C1, C2 = Symbol('C1'), Symbol('C2')
    assert _vanishes(equation, general, [{C1: Rational(2, 3), C2: Rational(-5, 7)}])
    assert general.has(Hyper)


def test_gauss_with_parameters_and_named_families() -> None:
    equation = x*(1 - x)*y.diff(x, 2) + (c - (a + b + 1)*x)*y.diff(x) - a*b*y
    found = special_solutions(equation, y)
    _check(equation, found, _GENERIC)
    assert found is not None and found[0] == hyper((a, b), (c,), x)
    equation = (1 - x**2)*y.diff(x, 2) - x*y.diff(x) + n**2*y
    found = special_solutions(equation, y)
    _check(equation, found, _GENERIC)
    assert found == [chebyshevt(n, x), sqrt(1 - x)*sqrt(x + 1)*chebyshevu(n - 1, x)]


def test_quadratic_transformation() -> None:
    # a symmetric invariant with four singular points: x -> x**2
    equation = x*(1 - x**2)*y.diff(x, 2) + (Rational(1, 2) - Rational(5, 2)*x**2)*y.diff(x) - x*y/3
    found = special_solutions(equation, y)
    _check(equation, found, [{}])
    assert found is not None
    for s in found:
        assert [h.argument for h in s.atoms(Hyper) if isinstance(h, Hyper)] == [x**2], s


def test_reduction_of_order_by_hermite_reduction() -> None:
    # the second solutions were y1 times quotients by y1**2, or Ei at the
    # roots of y1
    equation = y.diff(x, 2) - 2*x*y.diff(x) + 6*y
    found = dsolve_linear(equation, y, special_values=False)
    assert str(found[1]) == '2*(1 - x**2)*exp(x**2) + sqrt(pi)*(2*x**3 - 3*x)*erfi(x)'
    _check(equation, found, [{}])
    equation = x*y.diff(x, 2) + (1 - x)*y.diff(x) + 3*y
    found = dsolve_linear(equation, y, special_values=False)
    assert str(found[1]) == '(-x**2 + 8*x - 11)*exp(x) + (x**3 - 9*x**2 + 18*x - 6)*Ei(x)'
    _check(equation, found, [{}])
    equation = (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 12*y
    found = dsolve_linear(equation, y, special_values=False)
    assert str(found[1]) == '30*x**2 + 3*(5*x**3 - 3*x)*(log(x - 1) - log(x + 1)) - 8'
    _check(equation, found, [{}])


def test_real_forms() -> None:
    # gave exp(-I*x)/x and exp(I*x)/x
    equation = y.diff(x, 2) + 2*y.diff(x)/x + y
    found = dsolve_linear(equation, y, special_values=False)
    assert found == [cos(x)/x, sin(x)/x]
    equation = y.diff(x, 2) + 2*y.diff(x)/x + k**2*y
    found = dsolve_linear(equation, y, special_values=False)
    assert found == [cos(k*x)/x, sin(k*x)/x]
    _check(equation, found, _GENERIC)


def test_special_check_proves_and_refuses() -> None:
    kummer = x*y.diff(x, 2) + (b - x)*y.diff(x) - a*y
    assert solves_by_special_odes(kummer, y, hyper((a,), (b,), x))
    assert solves_by_special_odes(kummer, y, x**(1 - b)*hyper((a - b + 1,), (2 - b,), x))
    # not solutions: never proved
    assert not solves_by_special_odes(kummer, y, hyper((a,), (b,), 2*x))
    assert not solves_by_special_odes(kummer, y, hyper((a,), (b + 1,), x))
    elliptic = x*(1 - x**2)*y.diff(x, 2) + (1 - 3*x**2)*y.diff(x) - x*y
    assert solves_by_special_odes(elliptic, y, elliptic_k(x**2))
    assert not solves_by_special_odes(elliptic, y, elliptic_e(x**2))
