"""ODE round, task OC: linear equations with discontinuous or
distributional right-hand sides (Heaviside, DiracDelta and its
derivatives, sign, Abs, Min, Max, Piecewise), and the Laplace transform
method.

Every solution is checked here independently of the solvers' own checks:
the residual at sample points inside each interval between the jump
points (random values of the constants), and at each jump point the jumps
of ``y, y', ..., y^(n-1)``, measured from one-sided values at ``p -+
10**-20``, against the jumps the equation requires (Green's function: the
jump of ``y^(n-1)`` is the weight of the delta over the leading
coefficient, the others zero; a ``DiracDelta(x - p, 1)`` makes ``y^(n-2)``
jump instead).
"""
from __future__ import annotations

import random
from typing import Mapping, Optional, Sequence

from sympy_extras.core import E, Eq, Function, Integer, Rational, Symbol, pi
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import (Abs, DiracDelta, Heaviside, Max, Min, Piecewise, cos, exp, sign, sin,
                                    sinh)
from sympy_extras.functions.elementary.piecewise import piecewise_fold
from sympy_extras.integrals.integral import Integral
from sympy_extras.solvers.dsolve import linear_coefficients

x = Symbol('x')
y = Function('y')(x)
xr = Symbol('xr', real=True)


def _number(e: Expr) -> complex:
    value = e.evalf(50)
    assert not value.free_symbols, e
    return complex(value)


def _has_integral(e: Basic) -> bool:
    return any(isinstance(node, Integral) or (node._is_foreign_node() and node._compare_name() == 'Integral')
               for node in preorder_traversal(e))


def _constants(e: Expr) -> list[Symbol]:
    return sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s.name[:1] == 'C' and s.name[1:].isdigit()),
                  key=lambda s: s.name)


def _verified(equation: Expr, solution: Eq, points: Sequence[Expr], jumps: Mapping[int, Sequence[Expr]],
              left: Optional[Expr] = None) -> None:
    """Assert that ``solution`` solves the linear ``equation`` on the line
    (on ``x > left`` with ``left``): the residual at sample points around
    and between the ``points``, and the jumps there (``jumps[i]`` at
    ``points[i]``, zero when not given)."""
    assert solution.lhs == y
    rhs = solution.rhs
    assert isinstance(rhs, Expr)
    assert not _has_integral(rhs), rhs
    found = linear_coefficients(equation, y)
    assert found is not None
    coefficients = [c.subs(x, xr) for c in found[0]]
    forcing = found[1].subs(x, xr)
    n = len(coefficients) - 1
    R = rhs.subs(x, xr)
    derivatives = [R]
    for _ in range(n):
        derivatives.append(diff(derivatives[-1], xr))
    generator = random.Random(5)
    ordered = sorted(points, key=lambda p: _number(p).real)
    samples: list[Expr] = []
    if ordered:
        samples += [ordered[0] - Rational(7, 10), ordered[0] - Rational(1, 3)]
        samples += [(p + q)/2 for p, q in zip(ordered, ordered[1:])]
        samples += [ordered[-1] + Rational(2, 5), ordered[-1] + Rational(11, 10)]
    else:
        samples = [Rational(3, 10), Rational(13, 10)]
    if left is not None:
        samples = [s for s in samples if _number(s - left).real > 0] + [left + Rational(1, 7)]
    for _ in range(2):
        values: dict[Basic, Basic] = {c: Rational(generator.randint(-9, 9), generator.randint(2, 5))
                                      for c in _constants(rhs)}
        for s in samples:
            residual = -forcing
            for c, d in zip(coefficients, derivatives):
                residual = residual + c*d
            value = residual._xreplace_evaluated(values).subs(xr, s)
            assert isinstance(value, Expr)
            assert abs(_number(value)) < 1e-10, (s, value)
        epsilon = Rational(1, 10**20)
        for i, p in enumerate(points):
            expected = jumps.get(i, [])
            for j in range(n):
                derivative = derivatives[j]._xreplace_evaluated(values)
                assert isinstance(derivative, Expr)
                measured = _number(derivative.subs(xr, p + epsilon) - derivative.subs(xr, p - epsilon))
                want = _number(expected[j]) if j < len(expected) else 0j
                assert abs(measured - want) < 1e-12, (p, j, measured, want)


def _solved(equation: Expr) -> Eq:
    from sympy_extras.solvers.ode import solve_ode
    found = solve_ode(equation, y)
    assert len(found) == 1, found
    return found[0]


def test_heaviside_right_hand_side() -> None:
    # solve_ode gave no solution: the solution of dsolve, (1 - cos(x - 1))*Heaviside(x - 1) + ..., was not proved,
    # the deltas of its second derivative not reduced
    equation = y.diff(x, 2) + y - Heaviside(x - 1)
    solution = _solved(equation)
    _verified(equation, solution, [Integer(1)], {})
    assert solution.rhs.has(Heaviside) and not solution.rhs.has(Piecewise)


def test_dirac_right_hand_side() -> None:
    # unevaluated integrals Integral(cos(x)*DiracDelta(x - 1), x): the quadratures of variation of parameters had no
    # delta; now Green's function sin(x - 1)*Heaviside(x - 1), whose derivative jumps by 1 at 1
    equation = y.diff(x, 2) + y - DiracDelta(x - 1)
    _verified(equation, _solved(equation), [Integer(1)], {0: [Integer(0), Integer(1)]})
    equation = y.diff(x, 2) + 3*y.diff(x) + 2*y - DiracDelta(x - 1)
    _verified(equation, _solved(equation), [Integer(1)], {0: [Integer(0), Integer(1)]})
    # a delta of a scaled argument: DiracDelta(2*x - 2) = DiracDelta(x - 1)/2
    equation = y.diff(x, 2) + y - DiracDelta(2*x - 2)
    _verified(equation, _solved(equation), [Integer(1)], {0: [Integer(0), Rational(1, 2)]})
    # two deltas, and the beam y'''' = delta whose third derivative jumps
    equation = y.diff(x, 2) + y - DiracDelta(x - pi) - DiracDelta(x - 2*pi)
    _verified(equation, _solved(equation), [pi, 2*pi], {0: [Integer(0), Integer(1)], 1: [Integer(0), Integer(1)]})
    equation = y.diff(x, 4) - DiracDelta(x - 1)
    _verified(equation, _solved(equation), [Integer(1)], {0: [Integer(0)]*3 + [Integer(1)]})


def test_derivative_of_dirac_right_hand_side() -> None:
    # y'' + y = DiracDelta(x - 1, 1): y itself jumps by 1 (unevaluated integrals before)
    equation = y.diff(x, 2) + y - DiracDelta(x - 1, 1)
    _verified(equation, _solved(equation), [Integer(1)], {0: [Integer(1), Integer(0)]})


def test_first_order_dirac() -> None:
    # Integral(DiracDelta(x), x) and Integral(exp(x)*DiracDelta(x - 1), x) were left
    equation = y.diff(x) - DiracDelta(x)
    solution = _solved(equation)
    _verified(equation, solution, [Integer(0)], {0: [Integer(1)]})
    equation = y.diff(x) + y - DiracDelta(x - 1)
    _verified(equation, _solved(equation), [Integer(1)], {0: [Integer(1)]})


def test_sign_and_abs_right_hand_sides() -> None:
    # Integral(sign(x), x), Integral(Abs(x), x), Integral(exp(-x)*Abs(x)/2, x) were left; the antiderivatives
    # are Abs(x) and x*Abs(x)/2, the particular solution of y'' - y = Abs(x) is sinh(Abs(x)) - Abs(x)
    C1 = Symbol('C1')
    equation = y.diff(x) - sign(x)
    solution = _solved(equation)
    assert solution == Eq(y, C1 + Abs(x))
    equation = y.diff(x) - Abs(x)
    solution = _solved(equation)
    assert solution == Eq(y, C1 + x*Abs(x)/2)
    equation = y.diff(x, 2) - y - Abs(x)
    solution = _solved(equation)
    _verified(equation, solution, [Integer(0)], {})
    assert solution.rhs.has(sinh(Abs(x)))
    for equation in [y.diff(x) + y - sign(x - 1), y.diff(x, 2) + y - sign(x), y.diff(x, 2) + y - x*Abs(x - 1)]:
        point = Integer(1) if equation.has(x - 1) else Integer(0)
        _verified(equation, _solved(equation), [point], {})


def test_piecewise_right_hand_side_gives_a_continuous_solution() -> None:
    # the bug (a wrong solution): y = C1*exp(-x) + Piecewise((1, x < 1), (0, True)) for y' + y = Piecewise((1, x <
    # 1), (0, True)), which jumps at 1 (so y' has a delta there): the Integral of the Piecewise of variation of
    # parameters was folded into Piecewise((Integral(exp(x), x), x < 1), (Integral(0, x), True)) and integrated
    # branch by branch; the solver's check differentiated the Piecewise branch by branch
    P = Piecewise((1, x < 1), (Integer(0), True))
    equation = y.diff(x) + y - P
    solution = _solved(equation)
    _verified(equation, solution, [Integer(1)], {})
    pairs: list[tuple[Expr, list[Expr]]] = [
            (y.diff(x) + 2*y - Piecewise((x, x < 1), (1, True)), [Integer(1)]),
            (y.diff(x) + y - Piecewise((exp(-x), x < 2), (0, True)), [Integer(2)]),
            (y.diff(x, 2) + 4*y - Piecewise((sin(x), x < pi), (0, True)), [pi]),
            (y.diff(x, 2) - 3*y.diff(x) + 2*y - Piecewise((1, x < 1), (x, x < 2), (0, True)), [Integer(1), Integer(2)]),
            (y.diff(x, 3) - Piecewise((1, x < 0), (-1, True)), [Integer(0)])]
    for equation, points in pairs:
        _verified(equation, _solved(equation), points, {})


def test_min_max_right_hand_sides() -> None:
    # unevaluated Integral(exp(x)*Max(0, x), x) and the like
    pairs: list[tuple[Expr, list[Expr]]] = [
            (y.diff(x) + y - Max(x, 0), [Integer(0)]),
            (y.diff(x) - Min(x, 1), [Integer(1)]),
            (y.diff(x, 2) - y.diff(x) - Min(x, 0), [Integer(0)]),
            (y.diff(x, 2) + y - Max(1 - Abs(x), 0), [Integer(-1), Integer(0), Integer(1)])]
    for equation, points in pairs:
        solution = _solved(equation)
        _verified(equation, solution, points, {})
        assert solution.rhs.has(Piecewise)


def test_heaviside_family() -> None:
    # no solution before (the solver's check did not prove them): steps of negative slope, products of steps,
    # symbolic points, resonant pieces, third and fourth order
    a = Symbol('a', positive=True)
    pairs: list[tuple[Expr, list[Expr]]] = [
            (y.diff(x) + y - Heaviside(1 - x), [Integer(1)]),
            (y.diff(x) - Heaviside(x - 1)*Heaviside(2 - x), [Integer(1), Integer(2)]),
            (y.diff(x, 2) + 4*y - (Heaviside(x - pi) - Heaviside(x - 2*pi)), [pi, 2*pi]),
            (y.diff(x, 2) + y - Heaviside(x - 1)*sin(x), [Integer(1)]),
            (y.diff(x, 2) - 4*y - exp(x)*Heaviside(x - 2), [Integer(2)]),
            (y.diff(x, 3) - y.diff(x) - Heaviside(x - 1), [Integer(1)])]
    for equation, points in pairs:
        solution = _solved(equation)
        _verified(equation, solution, points, {})
        assert solution.rhs.has(Heaviside)
    equation = y.diff(x, 2) + y - Heaviside(x - a)
    solution = _solved(equation)
    _verified(equation.subs(a, Rational(3, 2)), Eq(y, solution.rhs.subs(a, Rational(3, 2))), [Rational(3, 2)], {})


def test_heaviside_with_a_parameter_has_its_case() -> None:
    # y'' + k**2*y = Heaviside(x - 1): unevaluated integrals before; now the case k = 0 too
    from sympy_extras.core.relational import Eq as Equation
    k = Symbol('k')
    equation = y.diff(x, 2) + k**2*y - Heaviside(x - 1)
    solution = _solved(equation)
    assert isinstance(solution.rhs, Piecewise)
    assert solution.rhs.args[0].cond == Equation(k, 0)
    for value in [Integer(0), Rational(3, 2)]:
        at = solution.rhs.subs(k, value)
        _verified(equation.subs(k, value), Eq(y, at), [Integer(1)], {})


def test_variable_coefficients() -> None:
    # Euler's equations and others with steps: no solution or unevaluated integrals before; the jump of y' is the
    # weight of the delta over the leading coefficient
    cases: list[tuple[Expr, list[Expr], dict[int, list[Expr]]]] = [
            (x*y.diff(x) + y - Heaviside(x - 1), [Integer(1)], {}),
            (x**2*y.diff(x, 2) - 2*y - Heaviside(x - 1), [Integer(1)], {}),
            (x**2*y.diff(x, 2) + x*y.diff(x) - y - DiracDelta(x - 2), [Integer(2)],
             {0: [Integer(0), Rational(1, 4)]}),
            (x*y.diff(x, 2) + y.diff(x) - DiracDelta(x - 1), [Integer(1)], {0: [Integer(0), Integer(1)]}),
            (x**2*y.diff(x, 2) + x*y.diff(x) - y - sign(x - 1), [Integer(1)], {})]
    for equation, points, jumps in cases:
        _verified(equation, _solved(equation), points, jumps, left=Integer(0))


def test_check_rejects_a_solution_which_jumps() -> None:
    # the bug: check_ode_solution proved the Piecewise solution branch by branch, so the jumping one passed
    from sympy_extras.solvers.ode import check_ode_solution
    C1 = Symbol('C1')
    P = Piecewise((1, x < 1), (Integer(0), True))
    equation = y.diff(x) + y - P
    assert check_ode_solution(equation, Eq(y, C1*exp(-x) + P), y) is False
    assert check_ode_solution(equation, Eq(y, C1*exp(-x) + Piecewise((1, x < 1), (exp(1 - x), True))), y) is True
    # and a Green's function with the wrong weight
    equation = y.diff(x, 2) + y - DiracDelta(x - 1)
    assert check_ode_solution(equation, Eq(y, 2*sin(x - 1)*Heaviside(x - 1)), y) is False
    assert check_ode_solution(equation, Eq(y, sin(x - 1)*Heaviside(x - 1)), y) is True


def test_piecewise_fold_keeps_conditions_on_bound_variables() -> None:
    # the bug (as SymPy's piecewise_fold, issue #25): Integral(Piecewise((exp(x), x < 1), (0, True)), (x, 0, 2)) was
    # folded into Piecewise((Integral(exp(x), (x, 0, 2)), x < 1), ...), whose value is -1 + exp(2) for x < 1, not
    # -1 + E; the indefinite integral into an antiderivative which jumps at 1
    P = Piecewise((exp(x), x < 1), (Integer(0), True))
    definite = Integral(P, x, Integer(0), Integer(2))
    assert piecewise_fold(definite) == definite
    assert piecewise_fold(definite).doit() == E - 1
    folded = piecewise_fold(exp(-x)*Integral(P, x))
    assert not isinstance(folded, Piecewise)
    # a condition on a free symbol is still folded out
    a = Symbol('a')
    inner = Integral(Piecewise((x, a < 1), (Integer(0), True)), x, Integer(0), Integer(1))
    assert isinstance(piecewise_fold(inner), Piecewise)


def test_step_antiderivatives() -> None:
    from sympy_extras.solvers.distributional import step_antiderivative, step_form
    assert step_antiderivative(cos(x)*DiracDelta(x - 1), x) == cos(1)*Heaviside(x - 1)
    assert step_antiderivative(sign(x), x) == Abs(x)
    assert step_antiderivative(Abs(x), x) == x*Abs(x)/2
    # continuous across the jump: exp(x) left of 1, E right of it
    assert step_antiderivative(exp(x)*Piecewise((1, x < 1), (Integer(0), True)), x) == \
        Piecewise((exp(x), x < 1), (E, True))
    # by parts: sin(x)*DiracDelta(x - 2, 1) = sin(2)*DiracDelta(x - 2, 1) - cos(2)*DiracDelta(x - 2)
    assert step_antiderivative(sin(x)*DiracDelta(x - 2, 1), x) == \
        sin(2)*DiracDelta(x - 2) - cos(2)*Heaviside(x - 2)
    # points which are not ordered: no step form
    a, b = Symbol('a'), Symbol('b')
    assert step_form(Heaviside(x - a)*Heaviside(x - b), x) is None
    # a mass where another factor jumps: no step form
    assert step_form(Heaviside(x - 1)*DiracDelta(x - 1), x) is None


def _initial_values(solution: Eq, t: Symbol, order: int) -> list[complex]:
    rhs = solution.rhs
    assert isinstance(rhs, Expr)
    tr = Symbol('tr', real=True)
    value = rhs.subs(t, tr)
    found: list[complex] = []
    for j in range(order):
        derivative = diff(value, tr, j) if j else value
        found.append(_number(derivative.subs(tr, Rational(1, 10**20))))
    return found


def test_laplace_initial_value_problems() -> None:
    from sympy_extras.solvers.distributional import distributional_check
    from sympy_extras.solvers.laplace_ode import dsolve_laplace
    t = Symbol('t')
    u = Function('y')(t)
    zero: dict[Basic, Expr] = {u.subs(t, 0): Integer(0), u.diff(t).subs(t, 0): Integer(0)}
    # (1 - cos(t - 1))*Heaviside(t - 1): Boyce-DiPrima, section 6.4
    found = dsolve_laplace(u.diff(t, 2) + u - Heaviside(t - 1), u, zero)
    assert found == Eq(u, (1 - cos(t - 1))*Heaviside(t - 1))
    cases: list[tuple[Expr, dict[Basic, Expr]]] = [
        (u.diff(t, 2) + 4*u - (Heaviside(t - pi) - Heaviside(t - 2*pi)), {u.subs(t, 0): Integer(1),
                                                                         u.diff(t).subs(t, 0): Integer(0)}),
        (u.diff(t, 2) + 2*u.diff(t) + 2*u - DiracDelta(t - pi), {u.subs(t, 0): Integer(1),
                                                                 u.diff(t).subs(t, 0): Integer(0)}),
        (u.diff(t) + u - Piecewise((1, t < 1), (Integer(0), True)), {u.subs(t, 0): Integer(2)}),
        (u.diff(t, 2) + u - DiracDelta(t - 1, 1), {u.subs(t, 0): Integer(0), u.diff(t).subs(t, 0): Integer(1)}),
        (u.diff(t, 2) + 2*u.diff(t) + 5*u - exp(-t)*Heaviside(t - 2), {u.subs(t, 0): Integer(0),
                                                                        u.diff(t).subs(t, 0): Integer(3)})]
    for equation, ics in cases:
        solution = dsolve_laplace(equation, u, ics)
        assert solution is not None, equation
        assert distributional_check(equation, solution.rhs, u, Integer(0)) is True, solution
        order = len(ics)
        expected = [_number(ics[u.subs(t, 0)])] + ([_number(ics[u.diff(t).subs(t, 0)])] if order > 1 else [])
        measured = _initial_values(solution, t, order)
        assert all(abs(m - e) < 1e-12 for m, e in zip(measured, expected)), (measured, expected)
    # a delta at 0 acts on the initial values at 0-: y'' + y = DiracDelta(t), y(0-) = y'(0-) = 0 is sin(t) for t > 0
    assert dsolve_laplace(u.diff(t, 2) + u - DiracDelta(t), u, zero) == Eq(u, sin(t))
    # the general solution: the constants are y(0-), y'(0-)
    general = dsolve_laplace(u.diff(t, 2) + 3*u.diff(t) + 2*u - DiracDelta(t - 1), u)
    assert general is not None
    assert distributional_check(u.diff(t, 2) + 3*u.diff(t) + 2*u - DiracDelta(t - 1), general.rhs, u,
                                Integer(0)) is True
    C1, C2 = Symbol('C1'), Symbol('C2')
    values = {C1: Integer(3), C2: Integer(-2)}
    at = Eq(u, general.rhs.subs(values))
    assert all(abs(m - e) < 1e-12 for m, e in zip(_initial_values(at, t, 2), [3, -2]))


def test_laplace_systems() -> None:
    from sympy_extras.solvers.distributional import distributional_check
    from sympy_extras.solvers.laplace_ode import dsolve_laplace_system
    t = Symbol('t')
    u, v = Function('u')(t), Function('v')(t)
    equations = [u.diff(t) - v, v.diff(t) + u - Heaviside(t - 1)]
    found = dsolve_laplace_system(equations, [u, v], {u.subs(t, 0): 0, v.subs(t, 0): 0})
    assert found == [Eq(u, (1 - cos(t - 1))*Heaviside(t - 1)), Eq(v, sin(t - 1)*Heaviside(t - 1))]
    equations = [u.diff(t) - 2*u + v - DiracDelta(t - 1), v.diff(t) - u - Heaviside(t - 2)]
    general = dsolve_laplace_system(equations, [u, v])
    assert general is not None
    values = {u: general[0].rhs, v: general[1].rhs}
    # each equation with the other solution substituted is an equation in one unknown
    first = equations[0].subs(v, values[v])
    second = equations[1].subs(u, values[u])
    assert isinstance(first, Expr) and isinstance(second, Expr)
    assert distributional_check(first.doit(), values[u], u, Integer(0)) is True
    assert distributional_check(second.doit(), values[v], v, Integer(0)) is True
    # a system which is not normal: no solution
    assert dsolve_laplace_system([u.diff(t) + v.diff(t) - 1, u.diff(t) + v.diff(t) + u], [u, v]) is None


def test_inverse_laplace_rational() -> None:
    from sympy_extras.solvers.laplace_ode import inverse_laplace_rational
    t, s = Symbol('t'), Symbol('s')
    # (s + 3)/((s + 1)*(s**2 + 1)) = 1/(s + 1) + (2 - s)/(s**2 + 1) (partial fractions by hand)
    assert inverse_laplace_rational((s + 3)/((s + 1)*(s**2 + 1)), s, t) == exp(-t) + 2*sin(t) - cos(t)
    # the polynomial part: s**2/(s + 1) = s - 1 + 1/(s + 1)
    assert inverse_laplace_rational(s**2/(s + 1), s, t) == DiracDelta(t, 1) - DiracDelta(t) + exp(-t)
    assert inverse_laplace_rational(1/s**3, s, t) == t**2/2
