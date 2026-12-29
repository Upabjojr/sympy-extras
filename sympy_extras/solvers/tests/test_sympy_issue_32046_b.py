"""Regression tests of sympy/sympy#32046, group B: systems of ODEs, the
driver ``solve_ode`` and its initial conditions, the checkers and the PDE
solver. Every solution is checked here by substitution at sample points,
independently of the checks of the solvers."""
from __future__ import annotations

import pytest

from sympy_extras.core import Derivative, E, Eq, Function, GoldenRatio, Integer, Rational, Subs, Symbol, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.functions import Ei, Piecewise, atan, cos, exp, log, sin, sqrt
from sympy_extras.solvers.ode import check_ode_solution, solve_ode
from sympy_extras.solvers.ode_systems import check_ode_system, solve_ode_system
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


def test_conditions_on_translates_of_a_family() -> None:
    # sympy/sympy#32046 DD17: y' = cos(y)**2 with y(0) = pi had no solution
    # ([]), the family atan(C1 + x) taking the values of (-pi/2, pi/2) only:
    # the translates by the period pi of the equation in y are solutions too
    s = Symbol('s')
    f = Function('f')
    F = f(s)
    zero = Integer(0)
    ode = F.diff(s) - cos(F)**2
    found = solve_ode(ode, F, ics={f(zero): pi})
    assert len(found) == 1 and _solves(ode, F, found[0].rhs)
    assert abs(_value(found[0].rhs.subs(s, zero)) - _value(pi)) < 1e-25
    assert abs(_value(found[0].rhs.subs(s, Integer(1))) - _value(pi + atan(Integer(1)))) < 1e-25
    ode = cos(F)*F.diff(s) - 1
    found = solve_ode(ode, F, ics={f(zero): 2*pi})
    assert len(found) == 1 and _solves(ode, F, found[0].rhs, (Rational(1, 3), Rational(-1, 2)))
    assert abs(_value(found[0].rhs.subs(s, zero)) - _value(2*pi)) < 1e-25
    # the values the family takes are found as before
    assert [e.rhs for e in solve_ode(F.diff(s) - cos(F)**2, F, ics={f(zero): zero})] == [atan(s)]


def test_conditions_on_constant_solutions() -> None:
    # sympy/sympy#32046 DD18: y' = y**2 - y - 1 with y(0) = GoldenRatio gave
    # the implicit general solution with log(GoldenRatio - 1/2 - sqrt(5)/2), a
    # logarithm of 0, and raised NotImplementedError for y(0) = (1 + sqrt(5))/2:
    # the solution is the constant one, unique (Picard-Lindelof)
    s = Symbol('s')
    f = Function('f')
    F = f(s)
    zero = Integer(0)
    ode = F.diff(s) - (F**2 - F - 1)
    for value in (GoldenRatio, (1 + sqrt(5))/2):
        found = solve_ode(ode, F, ics={f(zero): value})
        assert len(found) == 1 and found[0].lhs == F
        assert abs(_value(found[0].rhs) - _value(GoldenRatio)) < 1e-25 and not found[0].rhs.has(s)
    found = solve_ode(F.diff(s) - (F**2 - 2), F, ics={f(zero): sqrt(3 - 2*sqrt(2)) + 1})
    assert len(found) == 1 and not found[0].rhs.has(s)
    assert abs(_value(found[0].rhs) - _value(sqrt(2))) < 1e-25


def _system_holds(equations: list[Eq], family: list[Eq], ics: dict[Basic, Expr]) -> bool:
    """Whether ``family`` solves the equations at sample points (exactly
    zero residuals or below 1e-20) and takes the values of ``ics``."""
    values = {s.lhs: s.rhs for s in family}
    for e in equations:
        residual = e.lhs - e.rhs
        for f, v in values.items():
            residual = residual.subs(f.diff(t), v.diff(t))
        for f, v in values.items():
            residual = residual.subs(f, v)
        if any(abs(_value(residual.subs(t, p))) > 1e-20 for p in (Rational(1, 3), Rational(7, 5))):
            return False
    for key, value in ics.items():
        f = [s.lhs for s in family if s.lhs.func == key.func][0]
        if abs(_value(values[f].subs(t, key.args[0]) - value)) > 1e-25:
            return False
    return True


def test_system_initial_conditions() -> None:
    # sympy/sympy#32046 DY1: solve_ode_system had no initial conditions; SymPy's
    # dsolve applies them before the integrals of the solution are done and
    # returns x(0) = -1/2 for x(0) = 0, a constant left, or NotAlgebraic
    z = Function('z')(t)
    zero = Integer(0)
    eqs = [Eq(x.diff(t), sin(t) - y), Eq(y.diff(t), x + cos(2*t))]
    ics: dict[Basic, Expr] = {X(zero): zero, Y(zero): zero}
    found = solve_ode_system(eqs, [x, y], ics=ics)
    assert len(found) == 1 and _system_holds(eqs, found[0], ics)
    assert abs(_value(found[0][0].rhs.subs(t, Integer(1)) - (sin(1)/2 - cos(1)/3 + cos(2)/3))) < 1e-25
    eqs = [Eq(x.diff(t), x - y), Eq(y.diff(t), z + 1/(t + 1)), Eq(z.diff(t), 0)]
    ics = {X(zero): Integer(1), Y(zero): zero, z.func(zero): zero}
    found = solve_ode_system(eqs, [x, y, z], ics=ics)
    assert len(found) == 1 and _system_holds(eqs, found[0], ics)
    expected = (E*Ei(-1) + 1)*exp(t) - exp(t + 1)*Ei(-t - 1) + log(t + 1)
    assert not found[0][0].rhs.free_symbols - {t}
    assert abs(_value((found[0][0].rhs - expected).subs(t, Rational(3, 2)))) < 1e-25
    eqs = [Eq(x.diff(t), y + t), Eq(y.diff(t), z + 1), Eq(z.diff(t), 0)]
    found = solve_ode_system(eqs, [x, y, z], ics={X(zero): Integer(1), Y(zero): zero, z.func(zero): Integer(2)})
    assert [s.rhs for s in found[0]] == [2*t**2 + 1, 3*t, Integer(2)]
    eqs = [Eq(x.diff(t), t + x + y), Eq(y.diff(t), y + exp(t))]
    ics = {X(zero): Integer(1), Y(zero): Integer(2)}
    found = solve_ode_system(eqs, [x, y], ics=ics)
    assert len(found) == 1 and _system_holds(eqs, found[0], ics)


def test_system_conditions_cases_and_free_constants() -> None:
    # sympy/sympy#32046 DY1: the conditions of a system, with the cases of a
    # parameter (the eigenvalues of x'' = -k**2*x on [0, pi]) and the constants
    # the conditions leave free
    k = Symbol('k')
    zero = Integer(0)
    eqs = [Eq(x.diff(t), y), Eq(y.diff(t), -k**2*x)]
    found = solve_ode_system(eqs, [x, y], ics={X(zero): zero, X(pi): zero})
    assert len(found) == 1
    u = found[0][0].rhs
    assert isinstance(u, Piecewise)
    # k = 3: a multiple of sin(3*t), not zero; k = 1/2: zero
    at_three = u.subs(k, Integer(3))
    assert at_three != 0 and (at_three/sin(3*t)).diff(t).simplify() == 0
    assert u.subs(k, Rational(1, 2)) == 0
    eqs = [Eq(x.diff(t), y), Eq(y.diff(t), -x)]
    found = solve_ode_system(eqs, [x, y], ics={X(zero): Integer(1)})
    member = [Eq(s.lhs, s.rhs.subs(C1, Rational(2, 3))) for s in found[0]]
    assert len(found) == 1 and _system_holds(eqs, member, {X(zero): Integer(1)})
    assert found[0][0].rhs.has(C1) and not found[0][0].rhs.has(C2)
    # no solution: x = C1*cos(t) + C2*sin(t) has x(pi) = -x(0)
    assert solve_ode_system(eqs, [x, y], ics={X(zero): zero, X(pi): Integer(1)}) == []
    # a family given by a first integral (Lotka-Volterra): not applied
    with pytest.raises(NotImplementedError):
        solve_ode_system([Eq(x.diff(t), x - x*y), Eq(y.diff(t), -y + x*y)], [x, y],
                         ics={X(zero): Integer(1), Y(zero): Integer(2)})
