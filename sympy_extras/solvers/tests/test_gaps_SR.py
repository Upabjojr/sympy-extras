"""Regression tests of the gaps round, task SR: equations with radicals of
several bases and with nested radicals, with and without parameters
(:mod:`sympy_extras.solvers.radical_equations`).

Every answer is checked independently of the solver: at values of the
parameters (real of both signs and complex) each solution is substituted
into the equation at 60 digits (mpmath, principal branches), and every
root which the secant method finds from a grid of starting points is in
the answer."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras.core import I, Rational, Symbol, sqrt
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Not, Or
from sympy_extras.core.numbers import ComplexInfinity, NaN
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.sets.fancysets import Complexes
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import EmptySet, FiniteSet, Reals, Set, Union
from sympy_extras.solvers.solvers import radical_condition, radical_degree_values, solve_equation
from sympy_extras.solvers.solveset import solveset
from sympy_extras.assumptions.solve import solve

x = Symbol('x')
a = Symbol('a')
b = Symbol('b')
R = Rational

#: an equation as a function of the unknown and the values of the parameters
MpEquation = Callable[[mpmath.mpc, Sequence[mpmath.mpc]], mpmath.mpc]


def _number(e: Expr) -> mpmath.mpc:
    found = numeric_value(e, 220)
    assert found is not None, e
    return mpmath.mpc(found)


def _truth(condition: Boolean) -> bool:
    """A condition at numbers, its relations decided by values at 60
    digits (none of the values of the tests is on the border of one)."""
    if isinstance(condition, (BooleanTrue, BooleanFalse)):
        return isinstance(condition, BooleanTrue)
    if isinstance(condition, (And, Or)):
        truths = [_truth(c) for c in condition.args if isinstance(c, Boolean)]
        return all(truths) if isinstance(condition, And) else any(truths)
    if isinstance(condition, Not):
        inner = condition.args[0]
        assert isinstance(inner, Boolean)
        return not _truth(inner)
    assert isinstance(condition, Relational), condition
    difference = as_expr(condition.lhs - condition.rhs)
    if difference.has(NaN, ComplexInfinity):
        return False
    with working_digits(60):
        d = _number(difference)
        small = mpmath.mpf(10)**-40
        if isinstance(condition, (Eq, Ne)):
            return (abs(d) < small) == isinstance(condition, Eq)
        assert abs(d.imag) < small, condition
        r = d.real
    return {Lt: r < -small, Le: r < small, Gt: r > small, Ge: r > -small}[type(condition)]


def _elements(s: Set) -> list[Expr]:
    """The elements of a set at numbers for the parameters: finite sets,
    and the sets of their unions whose conditions hold."""
    if s == EmptySet:
        return []
    if isinstance(s, Union):
        return [e for part in s.args if isinstance(part, Set) for e in _elements(part)]
    if isinstance(s, ConditionSet):
        return _elements(s.base_set) if _truth(s.condition) else []
    assert isinstance(s, FiniteSet), s
    return [as_expr(e) for e in s.elements]


def _grid_roots(f: Callable[[mpmath.mpc], mpmath.mpc], real: bool) -> list[mpmath.mpc]:
    """The roots found by the secant method from a grid of starting points
    (the residual below ``1e-30`` at 60 digits); over the reals the real
    ones at which every radicand is real and nonnegative (see ``f``)."""
    found: list[mpmath.mpc] = []
    for re in (-9, -4, -1.5, -0.4, 0.3, 1.2, 3, 7, 15):
        for im in (-8, -2, -0.5, 0, 0.5, 2, 8):
            try:
                z = mpmath.mpc(mpmath.findroot(f, mpmath.mpc(re, im), tol=mpmath.mpf(10)**-45, maxsteps=200))
            except (ValueError, ZeroDivisionError):
                continue
            if abs(z) > 10**8 or abs(f(z)) > mpmath.mpf(10)**-30:
                continue
            if real and abs(z.imag) > mpmath.mpf(10)**-30:
                continue
            if not any(abs(z - w) < mpmath.mpf(10)**-15*max(1, abs(z)) for w in found):
                found.append(z)
    return found


def _check(f: MpEquation, result: Set, parameters: Sequence[Symbol], values: Sequence[Sequence[Expr]],
           real: bool = False, radicands: Callable[[mpmath.mpc, Sequence[mpmath.mpc]], Sequence[mpmath.mpc]]
           = lambda z, p: []) -> None:
    """Each solution of ``result`` at the values of the parameters solves
    the equation, and each root found numerically is one of them."""
    for point in values:
        at = result
        for p, v in zip(parameters, point):
            s = at.subs(p, v)
            assert isinstance(s, Set)
            at = s
        elements = _elements(at)
        with working_digits(60):
            numbers = [_number(v) for v in point]

            def g(z: mpmath.mpc) -> mpmath.mpc:
                return f(z, numbers)

            solutions = [_number(e) for e in elements]
            for z in solutions:
                assert abs(g(z)) < mpmath.mpf(10)**-40, (result, point, z)
                if real:
                    assert abs(z.imag) < mpmath.mpf(10)**-40, (result, point, z)
                    assert all(abs(r.imag) < mpmath.mpf(10)**-40 and r.real > -mpmath.mpf(10)**-40
                               for r in radicands(z, numbers)), (result, point, z)
            for z in _grid_roots(g, real):
                if real and not all(abs(r.imag) < mpmath.mpf(10)**-30 and r.real > -mpmath.mpf(10)**-30
                                    for r in radicands(z, numbers)):
                    continue
                assert any(abs(z - w) < mpmath.mpf(10)**-20*max(1, abs(z)) for w in solutions), (result, point, z)


#: values of one parameter: real of both signs, complex, the ends of the intervals of the real conditions
_VALUES: list[list[Expr]] = [[R(1, 3)], [R(3)], [R(-3)], [R(-1, 2)], [R(1)], [R(-1)], [R(1, 2) + I/3],
                             [R(-3, 4) + 2*I/3], [1 - I], [-2 + 3*I]]
_REAL_VALUES: list[list[Expr]] = [v for v in _VALUES if v[0].is_real is True]


def _sqrt_sum(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
    return mpmath.sqrt(z) + mpmath.sqrt(z + p[0]) - 1


def test_two_square_roots_with_a_parameter() -> None:
    # sqrt(x) + sqrt(x + a) = 1 was the ConditionSet of the equation: (a - 1)**2/4 is its root where
    # (1 - a)/2 and (1 + a)/2 are principal square roots
    _check(_sqrt_sum, solve(sqrt(x) + sqrt(x + a) - 1, x), [a], _VALUES)
    _check(_sqrt_sum, solveset(sqrt(x) + sqrt(x + a) - 1, x, Complexes), [a], _VALUES)


def test_two_square_roots_with_a_parameter_over_the_reals() -> None:
    # (the ConditionSet of the equation: -1 <= a <= 1 over the reals)
    _check(_sqrt_sum, solve(sqrt(x) + sqrt(x + a) - 1, x, domain=Reals), [a], _REAL_VALUES, True,
           lambda z, p: [z, z + p[0]])


def test_roots_whose_sum_is_a_parameter() -> None:
    # sqrt(x) + sqrt(x + 1) = a: ((a**2 - 1)/(2*a))**2 where both radicals are principal (a >= 1 over the reals)
    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z) + mpmath.sqrt(z + 1) - p[0]

    e = sqrt(x) + sqrt(x + 1) - a
    _check(f, solve(e, x), [a], _VALUES)
    _check(f, solve(e, x, domain=Reals), [a], _REAL_VALUES + [[R(2)], [R(1, 2)]], True, lambda z, p: [z, z + 1])


def test_difference_of_roots_with_two_parameters() -> None:
    # sqrt(x + a) - sqrt(x) = b was unsolved: (a - b**2)**2/(4*b**2) under its condition
    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z + p[0]) - mpmath.sqrt(z) - p[1]

    values: list[list[Expr]] = [[R(3), R(1)], [R(1), R(3)], [R(-2, 5), R(1, 2) + I/3], [1 + I, R(-1, 2)],
                                [R(-3), -I], [R(5), R(-2)]]
    _check(f, solve(sqrt(x + a) - sqrt(x) - b, x), [a, b], values)


def test_nested_radicals_over_the_complex_numbers() -> None:
    # sqrt(x + sqrt(x)) = 2 was unsolved over the complex numbers (solved over the reals only); the root
    # 9/2 + sqrt(17)/2 of the eliminant needs sqrt(x) = -1/2 - sqrt(17)/2, which is not the principal root
    assert solve(sqrt(x + sqrt(x)) - 2, x) == FiniteSet(R(9, 2) - sqrt(17)/2)

    def f1(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z - mpmath.sqrt(z + 1)) - 1

    def f2(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.root(z + mpmath.sqrt(z), 3) - 2

    def f3(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z) + mpmath.sqrt(z + mpmath.sqrt(z)) - 2

    _check(f1, solve(sqrt(x - sqrt(x + 1)) - 1, x), [], [[]])
    _check(f2, solve((x + sqrt(x))**R(1, 3) - 2, x), [], [[]])
    _check(f3, solve(sqrt(x) + sqrt(x + sqrt(x)) - 2, x), [], [[]])


def test_radical_of_a_reciprocal() -> None:
    # sqrt(x) + sqrt(1/x) = 2 was unsolved (a base whose numerator is a number)
    assert solve(sqrt(x) + sqrt(1/x) - 2, x) == FiniteSet(1)
    assert solve(sqrt(x) + sqrt(1/x) - 2, x, domain=Reals) == FiniteSet(1)


def test_condition_of_a_root_by_the_values_of_the_radicals() -> None:
    # the roots a + (1 +- sqrt(4*a + 1))/2 of sqrt(x) = x - a had the residual itself for their condition
    # (Eq(-sqrt(4*a + 1) + sqrt(2)*sqrt(2*a + sqrt(4*a + 1) + 1) - 1, 0)): now the value (1 +- sqrt(4*a + 1))/2
    # of sqrt(x) in the sector of the principal roots, which is checked here against the residual
    e = sqrt(x) - x + a
    for sign in (1, -1):
        root = a + (1 + sign*sqrt(4*a + 1))/2
        condition = radical_condition(e, x, root)
        assert condition is not None and not condition.has(sqrt(2))
        for value in [R(2), R(-1, 8), R(-3), I, R(-1, 2) + I, R(5, 2) - 2*I]:
            holds = condition.subs(a, value)
            assert isinstance(holds, Boolean)
            with working_digits(60):
                z = _number(as_expr(root.subs(a, value)))
                residual = abs(mpmath.sqrt(z) - z + _number(value))
            assert _truth(holds) == bool(residual < mpmath.mpf(10)**-40), (sign, value, holds, residual)


def test_isolated_value_where_the_eliminant_drops_its_degree() -> None:
    # sqrt(x) = a*x + 1 had the roots (1 - 2*a +- sqrt(1 - 4*a))/(2*a**2), not defined at a = 0, where x = 1
    # is one; the case a = 0 is its own
    e = sqrt(x) - a*x - 1
    assert radical_degree_values(e, x) == [(a, 0)]
    at_zero = [r.subs(a, 0) for r in solve_equation(e, x) or []]
    assert 1 in at_zero
    # (the generic roots are not numbers at a = 0, where their conditions are not decided: such a root gets
    # no case of its own, docs/conventions.md; x = 1 is there)
    found = solveset(e, x, Complexes)
    assert FiniteSet(1) in found.subs(a, 0).args
    assert solve(e, x, domain=Reals).subs(a, 0) == FiniteSet(1)

    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z) - p[0]*z - 1

    _check(f, found, [a], _VALUES + [[R(1, 4)]])
    # no case where the equation is not defined: 1/(u*a) at a = 0 (the cases had zoo in them)
    u, y = Symbol('u'), Symbol('y')
    assert radical_degree_values(2*u/(3*sqrt(1/(u*a))) - a*y - b - x, u) == []


def test_roots_of_a_difference_over_the_reals() -> None:
    # sqrt(x) - sqrt(x - 1) = a over the reals: ((a**2 + 1)/(2*a))**2 for 0 < a <= 1
    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z) - mpmath.sqrt(z - 1) - p[0]

    found = solve(sqrt(x) - sqrt(x - 1) - a, x, domain=Reals)
    _check(f, found, [a], _REAL_VALUES + [[R(1, 5)]], True, lambda z, p: [z, z - 1])
    assert found.subs(a, R(1, 2)) == FiniteSet(R(25, 16))
    assert found.subs(a, 2) == EmptySet


def test_piecewise_roots_are_cases_of_the_radicals() -> None:
    # solve_equation gives each root of sqrt(x) + sqrt(x + a) = 1 under its condition (it gave None)
    roots = solve_equation(sqrt(x) + sqrt(x + a) - 1, x)
    assert roots is not None and len(roots) == 1 and isinstance(roots[0], Piecewise)
    assert roots[0].subs(a, R(1, 3)) == R(1, 9)
    assert isinstance(roots[0].subs(a, 3), NaN)
