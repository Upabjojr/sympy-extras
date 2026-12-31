"""Initial and boundary value problems: ``solve_ode(..., ics=...)`` and
:mod:`sympy_extras.solvers.ivp` (task OE of the ODE round).

Before this round ``solve_ode`` had no ``ics`` argument: every test here
failed with ``TypeError``. Each solution is checked by substitution into
the equation and into each condition (its limit at a singular point or at
infinity), at random values of the constants left and of the parameters,
in every case of the parameters at a value inside it.
"""
from __future__ import annotations

import random
from typing import Mapping, Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Eq, Function, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, Derivative, Subs
from sympy_extras.core.limits import limit
from sympy_extras.core.logic import And, BooleanTrue
from sympy_extras.core.numbers import nan
from sympy_extras.core.relational import Equality
from sympy_extras.functions import Piecewise, besselj, cos, exp, log, sin, tan
from sympy_extras.functions.elementary.piecewise import ExprCondPair
from sympy_extras.functions.special.bessel import airyai
from sympy_extras.sets.sets import Contains
from sympy_extras.solvers.ivp import Condition, apply_conditions, initial_conditions
from sympy_extras.solvers.ode import solve_ode
from sympy_extras.solvers.solvers import solve_equation
from sympy.testing.pytest import raises

x = Symbol('x')
k, lam, L, a, b = Symbol('k'), Symbol('lam'), Symbol('L'), Symbol('a'), Symbol('b')
f = Function('y')
y = f(x)


def d(n: int, point: ExprLike) -> Expr:
    """The key of the condition on the ``n``-th derivative at ``point``."""
    return y.diff(x, n).subs(x, point)


def _value(e: Expr) -> Optional[complex]:
    return reliable_complex(e, 30)


def _close(e: Expr) -> bool:
    v = _value(e)
    return v is not None and abs(v) < 1e-15


def _point(condition: Basic) -> dict[Basic, Basic]:
    """Values of the parameters inside a case of a Piecewise."""
    values: dict[Basic, Basic] = {}
    for part in (condition.args if isinstance(condition, And) else (condition,)):
        if isinstance(part, Equality) and isinstance(part.lhs, Symbol):
            values[part.lhs] = part.rhs
        elif isinstance(part, Contains):
            member = part.args[0]
            assert isinstance(member, Expr)
            [s] = sorted(member.free_symbols - set(values), key=lambda s: s.name)
            assert isinstance(s, Symbol)
            # the member 3 or -3 of the integers
            [values[s]] = solve_equation(member - 3, s, cases=False) or solve_equation(member + 3, s, cases=False) or []
    return values


def pieces(rhs: Expr) -> list[tuple[Expr, Basic]]:
    """The values and conditions of a ``Piecewise``."""
    found: list[tuple[Expr, Basic]] = []
    for p in rhs.args:
        assert isinstance(p, ExprCondPair)
        found.append((p.expr, p.cond))
    return found


def _cases(rhs: Expr) -> list[tuple[Expr, dict[Basic, Basic]]]:
    if isinstance(rhs, Piecewise) and not any(c.has(x) for _, c in pieces(rhs)):
        return [(e, {} if isinstance(c, BooleanTrue) else _point(c)) for e, c in pieces(rhs)]
    return [(rhs, {})]


def check(ode: Expr, ics: Mapping[Basic, ExprLike], solution: Eq, seed: int = 0) -> None:
    """``solution`` satisfies the equation and each condition, in each case
    (a ``nan`` case has no solution to check)."""
    assert solution.lhs == y
    rng = random.Random(seed)
    for value, point in _cases(solution.rhs):
        if value == nan:
            continue
        free = sorted((value.free_symbols | ode.free_symbols) - {x} - set(point), key=lambda s: s.name)
        for _ in range(2):
            values: dict[Basic, Basic] = {s: Rational(rng.randint(100, 900), 97) for s in free}
            values.update(point)
            u = value.xreplace(values)
            residual = ode.xreplace(values).subs(y, u).doit()
            for t in (Rational(3, 10), Rational(7, 10), Rational(6, 5)):
                assert _close(residual.subs(x, t)), (solution, residual, t)
            points = [_where(key) for key in ics]
            for key, given in ics.items():
                at = _where(key)
                g = u.diff(x, _order(key))
                # (the limit from the left when the other points are left of the point)
                left = all(p.is_number and not p.has(oo) and (p - at).is_negative for p in points if p != at) \
                    and len(set(points)) > 1
                at = at.xreplace(values)
                there = g.subs(x, at) if not at.has(oo) else limit(g, x, at)
                if there.has(nan) or not there.is_finite:
                    there = limit(g, x, at, '-' if left else '+')
                assert _close(there - to_expr(given).xreplace(values)), (solution, key, there)


def _order(key: Basic) -> int:
    if isinstance(key, Subs):
        derivative = key.expr
        assert isinstance(derivative, Derivative)
        return int(derivative.variable_count[0][1])
    return 0


def _where(key: Basic) -> Expr:
    if isinstance(key, Subs):
        return key.point[0]
    assert isinstance(key, AppliedUndef)
    return key.args[0]


def solved(ode: Expr, ics: Mapping[Basic, ExprLike], **kwargs: bool) -> list[Eq]:
    found = solve_ode(ode, y, ics=ics, **kwargs)
    for s in found:
        check(ode, ics, s)
    return found


def same(a: Expr, b: Expr) -> bool:
    return all(_close((a - b).subs(x, t)) for t in (Rational(1, 3), Rational(2, 5), Rational(-9, 7)))


def test_conditions_are_parsed() -> None:
    assert [(c.point, c.order, c.value) for c in initial_conditions({f(0): 1, d(2, pi): 3, f(oo): 0}, y)] == \
        [(0, 0, 1), (pi, 2, 3), (oo, 0, 0)]
    raises(ValueError, lambda: initial_conditions({f(x): 1}, y))
    raises(ValueError, lambda: initial_conditions({Function('z')(0): 1}, y))
    raises(ValueError, lambda: initial_conditions({f(0): x}, y))
    assert repr(Condition(0, 1, 2)) == 'Condition(point=0, order=1, value=2)'


def test_linear_initial_value_problems() -> None:
    # (no ics argument before: TypeError)
    [s] = solved(y.diff(x) - y, {f(0): 1})
    assert s.rhs == exp(x)
    [s] = solved(y.diff(x, 2) + y, {f(0): 0, d(1, 0): 1})
    assert s.rhs == sin(x)
    [s] = solved(y.diff(x, 2) + 2*y.diff(x) + y, {f(0): 1, d(1, 0): 0})
    assert same(s.rhs, (1 + x)*exp(-x))
    [s] = solved(y.diff(x, 2) + 4*y - sin(x), {f(0): 0, d(1, 0): 0})
    assert same(s.rhs, sin(x)/3 - sin(2*x)/6)
    [s] = solved(y.diff(x, 3) - y, {f(0): 1, d(1, 0): 0, d(2, 0): 0})
    assert same(s.rhs, (exp(x) + 2*exp(-x/2)*cos(sqrt(3)*x/2))/3)
    [s] = solved(y.diff(x, 4), {f(1): 1, d(1, 1): 0, d(2, 1): 0, d(3, 1): 6})
    assert same(s.rhs, 1 + (x - 1)**3)
    [s] = solved(x**2*y.diff(x, 2) - 2*x*y.diff(x) + 2*y, {f(1): 0, d(1, 1): 1})
    assert same(s.rhs, x**2 - x)


def test_symbolic_values_and_points() -> None:
    [s] = solved(y.diff(x, 2) + y, {f(0): a, d(1, 0): b})
    assert same(s.rhs, a*cos(x) + b*sin(x))
    x0, y0 = Symbol('x0'), Symbol('y0')
    [s] = solved(y.diff(x) - y, {f(x0): y0})
    assert (s.rhs - y0*exp(x - x0)).expand() == 0


def test_cases_of_the_parameters() -> None:
    # the resonance k = 1 of the general solution keeps its case
    [s] = solved(y.diff(x) - k*y - exp(x), {f(0): 0})
    assert isinstance(s.rhs, Piecewise) and pieces(s.rhs)[0][1] == Eq(k, 1) and pieces(s.rhs)[0][0] == x*exp(x)
    [s] = solved(y.diff(x, 2) + k**2*y, {f(0): 1, d(1, 0): 0})
    assert isinstance(s.rhs, Piecewise) and pieces(s.rhs)[0][1] == Eq(k, 0) and pieces(s.rhs)[0][0] == 1
    # (cases=False, from special_values=False: the generic solution only)
    [s] = solved(y.diff(x) - k*y - exp(x), {f(0): 0}, special_values=False)
    assert not isinstance(s.rhs, Piecewise)


def test_nonlinear_first_order() -> None:
    [s] = solved(y.diff(x) - y**2, {f(0): 1})
    assert same(s.rhs, 1/(1 - x))
    [s] = solved(y.diff(x) - x/y, {f(0): -1})
    assert same(s.rhs, -sqrt(x**2 + 1))
    [s] = solved(y.diff(x) + y - x*y**3, {f(0): -1})
    assert _close(s.rhs.subs(x, 0) + 1)
    # two members of the family: y = 1 + x and y = 1 - x
    found = solved(y - x*y.diff(x) - y.diff(x)**2, {f(0): 1})
    assert sorted(str(s.rhs) for s in found) == ['1 - x', 'x + 1']


def test_solutions_outside_the_family() -> None:
    # y = 1/(-C1 - x) never takes the value 0: the limit C1 -> oo does
    [s] = solved(y.diff(x) - y**2, {f(0): 0})
    assert s.rhs == 0
    # the logistic equation: y = exp(x)/(C1 + exp(x)); 0 at C1 -> oo, 1 at C1 = 0
    assert [s.rhs for s in solved(y.diff(x) - y*(1 - y), {f(0): 0})] == [0]
    assert [s.rhs for s in solved(y.diff(x) - y*(1 - y), {f(0): 1})] == [1]


def test_implicit_solutions() -> None:
    C1 = Symbol('C1')
    [s] = apply_conditions([Eq(f(x)**2 + x**2, C1)], y*y.diff(x) + x, y, {f(0): 2})
    assert s == Eq(f(x)**2 + x**2, 4)
    # a condition on the derivative of a relation: asin(y) = C1 + x
    [s] = apply_conditions([Eq(sin(f(x)) - x, C1)], cos(y)*y.diff(x) - 1, y, {f(0): 0, d(1, 0): 1})
    assert s.lhs - s.rhs == sin(f(x)) - x


def test_conditions_at_singular_points() -> None:
    # (C1 + sin(x))/x has a limit at 0 only for C1 = 0, where it is 1
    [s] = solved(x*y.diff(x) + y - cos(x), {f(0): 1})
    assert same(s.rhs, sin(x)/x)
    assert solved(x*y.diff(x) + y - cos(x), {f(0): 2}) == []
    # C1/x + C2*x: C1 = 0 by the limit at 0
    [s] = solved(x**2*y.diff(x, 2) + x*y.diff(x) - y, {f(0): 0, f(1): 1})
    assert s.rhs == x
    # C1 + C2*log(x): bounded at 0
    [s] = solved(x*y.diff(x, 2) + y.diff(x), {f(0): 1})
    assert s.rhs == 1
    # Bessel: the Y0 part diverges at 0
    [s] = solved(x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y, {f(0): 1})
    assert s.rhs == besselj(0, x)
    # Legendre: the second solution has a logarithm at 1
    [s] = solved((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 6*y, {f(1): 1})
    assert same(s.rhs, (3*x**2 - 1)/2)


def test_conditions_at_infinity() -> None:
    [s] = solved(y.diff(x, 2) - y, {f(0): 1, f(oo): 0})
    assert s.rhs == exp(-x)
    [s] = solved(y.diff(x, 2) - y, {f(0): 1, f(-oo): 0})
    assert s.rhs == exp(x)
    # every solution of y'' + 2*y' + y = 0 tends to 0
    [s] = solved(y.diff(x, 2) + 2*y.diff(x) + y, {f(oo): 0})
    assert len(s.rhs.free_symbols) == 3


def test_the_side_of_a_limit() -> None:
    # C1*exp(1/x) tends to 0 from the left of 0 for every C1, and diverges from the right: the side of the
    # other condition is taken (raised NotImplementedError: the two-sided limit was not found)
    [s] = solved(x**2*y.diff(x) + y, {f(0): 0, f(-1): 1})
    assert same(s.rhs, exp(1 + 1/x))
    assert solved(x**2*y.diff(x) + y, {f(0): 0, f(1): 1}) == []
    # the Airy function Ai, the solution which decays at oo, through sqrt(x) at 0 (raised NotImplementedError)
    [s] = solved(y.diff(x, 2) - x*y, {f(0): 1, f(oo): 0})
    assert all(_close((s.rhs - airyai(x)/airyai(0)).subs(x, t)) for t in (Rational(1, 3), Rational(5, 2)))


def test_boundary_value_problems() -> None:
    [s] = solved(y.diff(x, 2) + y, {f(0): 0, f(pi/2): 1})
    assert s.rhs == sin(x)
    # infinitely many solutions, and none
    [s] = solved(y.diff(x, 2) + y, {f(0): 0, f(pi): 0})
    assert s.rhs == Symbol('C1')*sin(x)
    assert solved(y.diff(x, 2) + y, {f(0): 0, f(pi): 1}) == []
    [s] = solved(y.diff(x, 2) + y, {f(0): 1, f(pi): -1})
    assert same(s.rhs.subs(Symbol('C1'), 0), cos(x))
    [s] = solved(y.diff(x, 2) - 6*x, {f(0): 0, f(1): 0})
    assert same(s.rhs, x**3 - x)
    [s] = solved(y.diff(x, 4) - 1, {f(0): 0, d(1, 0): 0, f(1): 0, d(2, 1): 0})
    assert same(s.rhs, x**4/24 - 5*x**3/48 + x**2/16)
    [s] = solved(y.diff(x, 3), {f(0): 0, f(1): 0, f(2): 1})
    assert same(s.rhs, x*(x - 1)/2)


def test_eigenvalue_problems() -> None:
    C1 = Symbol('C1')
    # y'' + k**2*y = 0, y(0) = y(pi) = 0: the family C1*sin(k*x) at the nonzero integers k
    [s] = solved(y.diff(x, 2) + k**2*y, {f(0): 0, f(pi): 0})
    rhs = s.rhs
    assert isinstance(rhs, Piecewise)
    assert [str(c) for _, c in pieces(rhs)] == ['Eq(k, 0)', 'Contains(k, Integers)', 'True']
    assert [e for e, _ in pieces(rhs)] == [0, C1*sin(k*x), 0]
    # forced: the even k have a family, the odd ones no solution
    [s] = solved(y.diff(x, 2) + k**2*y - 1, {f(0): 0, f(pi): 0})
    conditions = [str(c) for _, c in pieces(s.rhs)]
    assert conditions[:3] == ['Eq(k, 0)', 'Contains(k/2, Integers)', 'Contains(k/2 - 1/2, Integers)']
    assert pieces(s.rhs)[2][0] == nan
    # the eigenvalues of y'' + lam*y = 0 with y'(0) = y'(pi) = 0 are the squares, found through sqrt(-lam) and
    # written with sqrt(lam) (solvers round, task IVP: Contains(I*sqrt(-lam), Integers) before)
    [s] = solved(y.diff(x, 2) + lam*y, {d(1, 0): 0, d(1, pi): 0})
    assert [str(c) for _, c in pieces(s.rhs)] == ['Eq(lam, 0)', 'Contains(sqrt(lam), Integers)', 'True']
    assert pieces(s.rhs)[1][0] == C1*cos(sqrt(lam)*x)
    assert pieces(s.rhs)[0][0] == C1 and pieces(s.rhs)[2][0] == 0
    # a positive frequency: the general solution in sines and cosines
    w = Symbol('w', positive=True)
    [s] = solve_ode(y.diff(x, 2) + w**2*y, y, ics={f(0): 0, f(pi): 0})
    assert str(s.rhs) == 'Piecewise((C1*sin(w*x), Contains(w, Integers)), (0, True))'
    # the length of the interval: no solution at L in pi*Z
    [s] = solved(y.diff(x, 2) + y, {f(0): 0, f(L): 1})
    assert str(pieces(s.rhs)[0][1]) == 'Contains(L/pi, Integers)' and pieces(s.rhs)[0][0] == nan


def test_integrals_of_the_solution_are_definite() -> None:
    # the solution of y' = sign(x) was Integral(sign(x), x): its conditions were not applied (the indefinite
    # integral is no function); it is the integral from the point of the condition
    from sympy_extras.functions import sign
    from sympy_extras.integrals.integral import Integral
    [s] = solve_ode(y.diff(x) - sign(x), y, ics={f(0): 0})
    nodes = [n for n in s.rhs.atoms(Integral)] if s.rhs.has(Integral) else []
    assert all(isinstance(n, Integral) and n.bounds is not None for n in nodes)
    for t in (Rational(1, 2), Rational(-3, 2)):
        assert _close(s.rhs.subs(x, t).evalf(30) - abs(t))


def test_names_of_the_constants_are_kept_apart() -> None:
    # a parameter of the conditions named C1 is not a constant of the solution
    C1 = Symbol('C1')
    [s] = solve_ode(y.diff(x) - y, y, ics={f(0): C1})
    assert s.rhs == C1*exp(x)


def test_conditions_which_cannot_be_applied() -> None:
    # exp(I*x**2) and exp(-I*x**2) oscillate at oo without a common period: not decided
    raises(NotImplementedError, lambda: solve_ode(x*y.diff(x, 2) - y.diff(x) + 4*x**3*y, y, ics={f(oo): 0}))
    assert solve_ode(y.diff(x) - y, y, ics={}) == solve_ode(y.diff(x) - y, y)


def test_periodic_parts_at_infinity() -> None:
    # C1*sin(x) + C2*cos(x) has a limit at oo only when it is 0 (raised NotImplementedError: two oscillating parts)
    [s] = solved(y.diff(x, 2) + y, {f(oo): 0})
    assert s.rhs == 0
    # (the forced oscillation exp(-x) tends to 0; y(0) = 1 too: no solution)
    assert solved(y.diff(x, 2) + y - exp(-x), {f(oo): 0, f(0): 1}) == []
    assert solved(y.diff(x, 4) - y, {f(oo): 0, f(0): 1, d(1, 0): 0}) == []


def test_sympy_face() -> None:
    import sympy
    from sympy_extras.solvers.ode_sympy import solve_ode as solve_ode_sympy
    X = sympy.Symbol('x')
    F = sympy.Function('y')
    [s] = solve_ode_sympy(F(X).diff(X, 2) + F(X), F(X), ics={F(0): 0, F(X).diff(X).subs(X, 0): 1})
    assert s == sympy.Eq(F(X), sympy.sin(X))


def test_tan_and_log_forms() -> None:
    # (implicit relations of the first order solvers stay implicit)
    [s] = solve_ode(y.diff(x) - y**2 - 1, y, ics={f(0): 0})
    assert s.lhs.has(f(x)) and _close((s.lhs - s.rhs).subs(f(x), tan(Rational(1, 3))).subs(x, Rational(1, 3)))
    [s] = solved(y.diff(x, 2) - y.diff(x)**2, {f(0): 0, d(1, 0): 1})
    assert same(s.rhs, -log(1 - x))
