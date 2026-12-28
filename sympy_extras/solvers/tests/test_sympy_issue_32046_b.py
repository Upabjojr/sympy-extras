"""Regression tests of sympy/sympy#32046, group B: systems of ODEs, the
driver ``solve_ode`` and its initial conditions, the checkers and the PDE
solver. Every solution is checked here by substitution at sample points,
independently of the checks of the solvers."""
from __future__ import annotations

from sympy_extras.core import Derivative, Eq, Function, Integer, Rational, Subs, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.functions import cos, exp, log, sin, sqrt
from sympy_extras.solvers.ode import check_ode_solution, solve_ode
from sympy_extras.solvers.ode_systems import check_ode_system
from sympy_extras.solvers.pde import check_pde_solution, pdsolve_lie

t = Symbol('t')
C1, C2 = Symbol('C1'), Symbol('C2')
X, Y = Function('x'), Function('y')
x, y = X(t), Y(t)


def _value(e: Expr) -> complex:
    return complex(e.evalf(30))


def _solves(ode: Expr, y: AppliedUndef, value: Expr, points: tuple[Rational, ...] = (Rational(1, 3), Rational(-2, 7))
            ) -> bool:
    """Whether ``y = value`` solves ``ode = 0`` at the sample points."""
    s = y.args[0]
    assert isinstance(s, Symbol)
    residual = ode.subs(y.diff(s), value.diff(s)).subs(y, value)
    return all(abs(_value(residual.subs(s, p))) < 1e-20 for p in points)


def test_check_ode_system_every_family() -> None:
    # sympy/sympy#32046 DY9: with two families one after the other, only the
    # first equation of each function was substituted, so a wrong family
    # after a right one was accepted (True)
    system = [Eq(x.diff(t), x*y**4), Eq(y.diff(t), y**3)]
    wrong = [Eq(x, C1*t), Eq(y, C2 + 5)]
    right = [Eq(x, C1*exp(-1/(4*(C2 + t)))), Eq(y, sqrt(2)*sqrt(-1/(C2 + t))/2)]
    assert check_ode_system(system, right) is True
    assert check_ode_system(system, wrong) is False
    assert check_ode_system(system, right + wrong) is False
    assert check_ode_system(system, wrong + right) is False
    assert check_ode_system(system, right + right) is True
    # a list which is not made of families is not decided
    assert check_ode_system(system, right + [wrong[0]]) is None


def test_check_ode_system_not_solved() -> None:
    # sympy/sympy#32046 DY16: an equation not solved for its function raised
    # ValueError (2*x(t) is not an unknown function)
    system = [Eq(x.diff(t), y), Eq(y.diff(t), -x)]
    solution = [Eq(x, C1*sin(t) + C2*cos(t)), Eq(y, C1*cos(t) - C2*sin(t))]
    assert check_ode_system(system, solution, [x, y]) is True
    assert check_ode_system(system, [Eq(2*x, 2*C1*sin(t) + 2*C2*cos(t)), solution[1]]) is True
    assert check_ode_system(system, [Eq(2*x, 2*C1*sin(t) + 2*C2*cos(t)), solution[1]], [x, y]) is True
    assert check_ode_system(system, [Eq(2*x, 2*C1*sin(t) + 3*C2*cos(t)), solution[1]]) is False


def test_check_ode_system_positive_axis_only() -> None:
    # sympy/sympy#32046 DD10: f = 2*t*log(t) - 2*t was said to solve
    # f' = log(t**2) (True), but the residual is 2*pi*I for t < 0: the
    # answer is None, as check_ode_solution's for such solutions
    f, g = Function('f')(t), Function('g')(t)
    assert check_ode_system([f.diff(t) - log(t**2), g.diff(t) - 1],
                            [Eq(f, 2*t*log(t) - 2*t), Eq(g, t)]) is None
    assert check_ode_system([f.diff(t) - log(1/t), g.diff(t) - 1], [Eq(f, t - t*log(t)), Eq(g, t)]) is None
    assert check_ode_system([Eq(x.diff(t), log(t**2) - 2*log(t)), Eq(y.diff(t), 0)],
                            [Eq(x, C2), Eq(y, C1)]) is None
    # a solution on the whole line is still True
    assert check_ode_system([f.diff(t) - log(t**2), g.diff(t) - 1],
                            [Eq(f, t*log(t**2) - 2*t), Eq(g, t)]) is True
    # the residual at t = -2 of the solution of the positive axis is 2*pi*I
    residual = (2*t*log(t) - 2*t).diff(t) - log(t**2)
    assert abs(complex(residual.subs(t, Rational(-2)).evalf()) - 2j*3.141592653589793) < 1e-12


def test_unknown_at_other_arguments() -> None:
    # sympy/sympy#32046 DD4: y(1), y(0), y(x - 1), Subs(y', x, 0) were taken
    # for coefficients: C1*sin(x) + C2*cos(x) + f(1) for f'' + f = f(1), which
    # solves it only where C1*sin(1) + C2*cos(1) = 0
    s = Symbol('s')
    f = Function('f')
    F = f(s)
    zero, one = Integer(0), Integer(1)
    assert solve_ode(F.diff(s, 2) + F - f(one), F) == []
    assert solve_ode(F.diff(s) - F + s*f(zero), F) == []
    assert solve_ode(F.diff(s) - f(s - 1), F) == []
    assert solve_ode(F.diff(s) - F + Subs(F.diff(s), s, zero), F) == []
    # and the checker takes the unknown at the other arguments for the solution there
    assert check_ode_solution(F.diff(s, 2) + F - f(one), Eq(F, C1*sin(s) + C2*cos(s) + f(one)), F) is False
    assert check_ode_solution(F.diff(s) - F + s*f(zero), Eq(F, C1*exp(s) + (s + 1)*f(zero)), F) is False
    assert check_ode_solution(F.diff(s) - F + s*f(zero), Eq(F, C1*(s + 1)), F) is True
    assert check_ode_solution(F.diff(s, 2) + F - f(one), Eq(F, C1 + C2*sin(s - 1)), F) is True


def test_derivative_as_substitution() -> None:
    # sympy/sympy#32046 DD9: Subs(Derivative(f(a), a), a, x) was taken for a
    # function of order 0 and no solution was found
    s, a = Symbol('s'), Symbol('a')
    f = Function('f')
    found = solve_ode(Subs(Derivative(f(a), a), a, s) - f(s), f(s))
    assert len(found) == 1
    value = found[0].rhs
    assert (value.diff(s) - value).simplify() == 0 and value.has(C1)


def test_pde_unknown_at_other_arguments() -> None:
    # sympy/sympy#32046 DD5: u(x, 0), u(y, x), u(0, 0) were taken for known
    # source terms: F(y - x)*exp(-x) - u(0, 0) for u_x + u_y + u + u(0, 0) = 0,
    # whose value at (0, 0) is F(0) - u(0, 0), not u(0, 0)
    p, q = Symbol('p'), Symbol('q')
    f, G = Function('f'), Function('G')
    u = f(p, q)
    zero = Integer(0)
    assert pdsolve_lie(u.diff(p) + u.diff(q) + f(p, zero), u) == []
    assert pdsolve_lie(u.diff(p) + u.diff(q) + f(q, p), u) == []
    pde = u.diff(p) + u.diff(q) + u + f(zero, zero)
    assert pdsolve_lie(pde, u) == []
    assert check_pde_solution(pde, u, G(q - p)*exp(-p) - f(zero, zero)) is False
    assert check_pde_solution(pde, u, C1*exp(-p) - f(zero, zero)) is False
    # a solution: u(0, 0) = C1/2
    assert check_pde_solution(pde, u, C1*exp(-p) - C1/2) is True

