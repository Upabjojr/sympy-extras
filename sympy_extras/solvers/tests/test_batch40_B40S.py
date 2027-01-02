"""Regression tests of batch 40, task B40S (solvers).

* Equations with radicals whose eliminant is free of the unknown but not
  of the parameters (``sqrt(x + a) = sqrt(x)``): solutions only where it
  vanishes, as cases; the factors free of the unknown of an eliminant and
  the statements ``Ne(e, 0)`` of the generic conditions get cases too (the
  answers had no solution at ``a = 0`` for ``a*sqrt(x) = 2*a``, ``x -
  a*sqrt(x) = 2*a**2``, ``b*sqrt(x) + a*sqrt(x + 1) = 1``: wrong).
* Rounding functions: equations in the native ``solveset``, the floor of
  a linear argument in residue classes (``sin(pi*floor(x)/2) > 0``),
  offsets which are not rational (``Mod(x + 1, pi) < 1``).

Every answer is checked independently of the solver: membership of sample
points, real of both signs and complex, against the equation evaluated by
mpmath at 60 digits with the principal branches (over the reals each
radical real, its radicand nonnegative), at values of the parameters of
both signs, complex and at the special values."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras.core import I, Rational, Symbol, pi, sqrt
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Not, Or
from sympy_extras.core.mod import Mod
from sympy_extras.core.numbers import ComplexInfinity, NaN, oo
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational
from sympy_extras.functions import ceiling, cos, floor, frac, sin
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import Complexes, ComplexesClass
from sympy_extras.sets.sets import (Complement, Contains, EmptySet, EmptySetClass, FiniteSet, Intersection,
                                    Interval, Reals, RealsClass, Set, Union, interval, union)
from sympy_extras.solvers.inequalities import inequality_set
from sympy_extras.solvers.solveset import solveset
from sympy_extras.assumptions.solve import solve

x = Symbol('x')
a = Symbol('a')
b = Symbol('b')
xr = Symbol('x', real=True)
R = Rational

_SMALL = mpmath.mpf(10)**-40


def _ropen(start: ExprLike, end: ExprLike) -> Set:
    return interval(start, end, False, True)


def _lopen(start: ExprLike, end: ExprLike) -> Set:
    return interval(start, end, True, False)


def _open(start: ExprLike, end: ExprLike) -> Set:
    return interval(start, end, True, True)


def _number(e: Expr) -> mpmath.mpc:
    found = numeric_value(e, 220)
    assert found is not None, e
    return mpmath.mpc(found)


def _truth(condition: Boolean) -> bool:
    """A condition at numbers, its relations decided by values at 60
    digits; a relation with an undefined side does not hold."""
    if isinstance(condition, (BooleanTrue, BooleanFalse)):
        return isinstance(condition, BooleanTrue)
    if isinstance(condition, (And, Or)):
        truths = [_truth(c) for c in condition.args if isinstance(c, Boolean)]
        return all(truths) if isinstance(condition, And) else any(truths)
    if isinstance(condition, Not):
        inner = condition.args[0]
        assert isinstance(inner, Boolean)
        return not _truth(inner)
    if isinstance(condition, Contains):
        element, where = condition.args
        assert isinstance(where, Set)
        return _member(where, as_expr(element))
    assert isinstance(condition, Relational), condition
    difference = as_expr(condition.lhs - condition.rhs)
    if difference.has(NaN, ComplexInfinity):
        return False
    with working_digits(60):
        d = _number(difference)
        if isinstance(condition, (Eq, Ne)):
            return (abs(d) < _SMALL) == isinstance(condition, Eq)
        if abs(d.imag) > _SMALL:
            return False
        r = d.real
    return {Lt: r < -_SMALL, Le: r < _SMALL, Gt: r > _SMALL, Ge: r > -_SMALL}[type(condition)]


def _member(s: Set, point: Expr) -> bool:
    """Whether the number ``point`` is in ``s`` (parameters substituted),
    decided numerically."""
    z = _number(point)
    if isinstance(s, EmptySetClass):
        return False
    if isinstance(s, ComplexesClass):
        return True
    if isinstance(s, RealsClass):
        return abs(z.imag) < _SMALL
    if isinstance(s, Union):
        return any(_member(p, point) for p in s.args if isinstance(p, Set))
    if isinstance(s, Intersection):
        return all(_member(p, point) for p in s.args if isinstance(p, Set))
    if isinstance(s, Complement):
        first, second = s.args
        assert isinstance(first, Set) and isinstance(second, Set)
        return _member(first, point) and not _member(second, point)
    if isinstance(s, ConditionSet):
        if not _member(s.base_set, point):
            return False
        condition = s.condition.subs(s.sym, point)
        assert isinstance(condition, Boolean)
        return _truth(condition)
    if isinstance(s, FiniteSet):
        return any(abs(_number(as_expr(e)) - z) < mpmath.mpf(10)**-30*max(1, abs(z)) for e in s.elements)
    assert isinstance(s, Interval), s
    if abs(z.imag) > _SMALL:
        return False
    low = None if s.start == -oo else _number(s.start).real
    high = None if s.end == oo else _number(s.end).real
    t = z.real
    if low is not None and (t < low - _SMALL or (s.left_open and t < low + _SMALL)):
        return False
    if high is not None and (t > high + _SMALL or (s.right_open and t > high - _SMALL)):
        return False
    return True


#: an equation at a point and at values of the parameters, ``None`` where it is not defined
MpEquation = Callable[[mpmath.mpc, Sequence[mpmath.mpc]], mpmath.mpc]

_POINTS = [R(0), R(1, 7), R(1), R(3), R(9), R(-1, 3), R(-2), R(9, 4), I, R(1, 2) - I, -1 + 2*I]


def _check(f: MpEquation, result: Set, parameters: Sequence[Symbol], values: Sequence[Sequence[Expr]],
           real: bool, radicands: Callable[[mpmath.mpc, Sequence[mpmath.mpc]], Sequence[mpmath.mpc]],
           points: Sequence[Expr] = ()) -> None:
    """At each value of the parameters, each sample point (and each point
    given) is in the answer exactly when it solves the equation (over the
    reals: a real point at which every radicand is real and nonnegative,
    positive under a negative exponent, see ``radicands``)."""
    for value in values:
        at: Set = result
        for p, v in zip(parameters, value):
            s = at.subs(p, v)
            assert isinstance(s, Set)
            at = s
        with working_digits(60):
            numbers = [_number(v) for v in value]
            for point in list(_POINTS) + list(points):
                z = _number(point)
                if real and abs(z.imag) > _SMALL:
                    continue
                defined = all(abs(r.imag) < _SMALL and r.real > -_SMALL for r in radicands(z, numbers)) \
                    if real else True
                try:
                    holds = defined and abs(f(z, numbers)) < mpmath.mpf(10)**-30
                except ZeroDivisionError:
                    holds = False
                assert _member(at, point) == holds, (result, value, point)


_VALUES: list[list[Expr]] = [[R(0)], [R(1, 3)], [R(-2)], [R(3)], [R(1, 2) + I/3], [-1 + I]]
_REAL_VALUES: list[list[Expr]] = [v for v in _VALUES if v[0].is_real is True]


# ---------------------------------------------------------------------------
# item 3: an eliminant free of the unknown

def test_eliminant_free_of_the_unknown() -> None:
    # sqrt(x + a) = sqrt(x): the eliminant is a; it was the ConditionSet of the equation
    e = sqrt(x + a) - sqrt(x)
    assert solveset(e, x, Complexes) == ConditionSet(x, Eq(a, 0), Complexes)
    assert solveset(e, x, Reals) == ConditionSet(x, Eq(a, 0), interval(0, oo))

    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z + p[0]) - mpmath.sqrt(z)

    _check(f, solveset(e, x, Complexes), [a], _VALUES, False, lambda z, p: [])
    _check(f, solveset(e, x, Reals), [a], _REAL_VALUES, True, lambda z, p: [z + p[0], z])


def test_eliminant_free_of_the_unknown_two_parameters() -> None:
    e = sqrt(x + a) - sqrt(x + b)
    assert solveset(e, x, Complexes) == ConditionSet(x, Eq(a, b), Complexes)
    ar, br = Symbol('a', real=True), Symbol('b', real=True)
    assert solveset(sqrt(x + ar) - sqrt(x + br), x, Reals) == ConditionSet(x, Eq(ar, br), interval(-br, oo))

    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z + p[0]) - mpmath.sqrt(z + p[1])

    values: list[list[Expr]] = [[R(1), R(1)], [R(-2), R(-2)], [R(1), R(2)], [I, I], [R(1, 3), -I]]
    _check(f, solveset(e, x, Complexes), [a, b], values, False, lambda z, p: [])


def test_eliminant_free_of_the_unknown_roots_and_poles() -> None:
    # sqrt(x + a) + sqrt(x) = 0 at a = 0 only, where x = 0; a pole stays out of the whole plane
    assert solveset(sqrt(x + a) + sqrt(x), x, Complexes) == ConditionSet(x, Eq(a, 0), FiniteSet(0))
    e = (sqrt(x + a) - sqrt(x))/(x - 1)
    found = solveset(e, x, Complexes)
    assert found == ConditionSet(x, Eq(a, 0), Complement(Complexes, FiniteSet(1)))
    # (a denominator which is a product of radicals: its zeros are those of the radicands)
    assert solveset(1/sqrt(x + a) - 1/sqrt(x), x, Complexes) == \
        ConditionSet(x, Eq(a, 0), Complement(Complexes, FiniteSet(0)))
    assert solveset(1/sqrt(x + a) - 1/sqrt(x), x, Reals) == ConditionSet(x, Eq(a, 0), _open(0, oo))

    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return (mpmath.sqrt(z + p[0]) - mpmath.sqrt(z))/(z - 1)

    _check(f, found, [a], _VALUES, False, lambda z, p: [])


def test_roots_of_a_parameter_of_the_eliminant() -> None:
    # the eliminant a**2 - 1: the cases a = -1 and a = 1
    e = sqrt(x + a**2 - 1) - sqrt(x)
    assert solveset(e, x, Complexes) == ConditionSet(x, Eq(a, -1) | Eq(a, 1), Complexes)
    assert solveset(e, x, Reals) == ConditionSet(x, Eq(a, -1) | Eq(a, 1), interval(0, oo))


def test_case_of_a_difference_of_roots_over_the_reals() -> None:
    # sqrt(x + a) - sqrt(x) = b at b = 0 was the ConditionSet of the equation (status_SR P5 over the reals)
    e = sqrt(x + a) - sqrt(x) - b
    found = solveset(e, x, Reals)
    assert isinstance(found, Union)
    assert ConditionSet(x, Eq(a, 0) & Eq(b, 0), interval(0, oo)) in found.args
    assert ConditionSet(x, Eq(a, 0) & Eq(b, 0), Complexes) in solveset(e, x, Complexes).args

    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z + p[0]) - mpmath.sqrt(z) - p[1]

    values: list[list[Expr]] = [[R(0), R(0)], [R(3), R(1)], [R(1), R(0)], [R(-2), R(1)], [R(5), R(-2)]]
    _check(f, found, [a, b], values, True, lambda z, p: [z + p[0], z])


def test_factor_of_the_eliminant_free_of_the_unknown() -> None:
    # a*sqrt(x) = 2*a: the eliminant a**2*(4 - x); over the complex numbers the answer was {4}, with no
    # solution at a = 0, where every x is one (wrong)
    e = a*sqrt(x) - 2*a
    found = solveset(e, x, Complexes)
    assert found == union(ConditionSet(x, Eq(a, 0), Complexes), FiniteSet(4))

    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return p[0]*mpmath.sqrt(z) - 2*p[0]

    _check(f, found, [a], _VALUES, False, lambda z, p: [])
    # sqrt(x + a) - sqrt(x) + a*b = 0: every x at a = 0 (the eliminant a**2*(4*b**2*x - (a*b**2 - 1)**2))

    def g(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(z + p[0]) - mpmath.sqrt(z) + p[0]*p[1]

    values: list[list[Expr]] = [[R(0), R(1, 3)], [R(0), R(0)], [R(0), I], [R(3), R(1, 3)], [R(1, 2), R(-2)]]
    _check(g, solveset(sqrt(x + a) - sqrt(x) + a*b, x, Complexes), [a, b], values, False, lambda z, p: [])
    _check(g, solveset(sqrt(x + a) - sqrt(x) + a*b, x, Reals), [a, b], values[:2] + values[3:], True,
           lambda z, p: [z + p[0], z])


def test_values_excluded_by_the_generic_conditions() -> None:
    # x - a*sqrt(x) - 2*a**2 = 0 had no solution at a = 0 (the conditions Ne(a, 0) of the generic roots),
    # where x = 0 is one; b*sqrt(x) + a*sqrt(x + 1) = 1 had none at a = 0 (x = 1/b**2) nor at b = 0
    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return z - p[0]*mpmath.sqrt(z) - 2*p[0]**2

    found = solveset(x - a*sqrt(x) - 2*a**2, x, Complexes)
    assert FiniteSet(0) in [s.base_set for s in found.args if isinstance(s, ConditionSet)
                            and s.condition == Eq(a, 0)]
    _check(f, found, [a], _VALUES, False, lambda z, p: [], [R(4), R(1, 9)])

    def g(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return p[1]*mpmath.sqrt(z) + p[0]*mpmath.sqrt(z + 1) - 1

    e = b*sqrt(x) + a*sqrt(x + 1) - 1
    values: list[list[Expr]] = [[R(0), R(1, 3)], [R(0), R(2)], [R(1, 2), R(0)], [R(2), R(1)]]
    _check(g, solveset(e, x, Complexes), [a, b], values, False, lambda z, p: [], [R(1, 4), R(3)])
    _check(g, solveset(e, x, Reals), [a, b], values, True, lambda z, p: [z, z + 1], [R(1, 4), R(3)])


def test_front_end_keeps_the_equation() -> None:
    # solve passes generic=True: the cases of the eliminant are not made there (the complex cases,
    # restricted to the reals, would keep x < 0 at a = 0); the equation stays, over the reals on [0, oo)
    found = solve(sqrt(x + a) - sqrt(x), x, domain=Reals)
    assert found != EmptySet
    assert isinstance(found, ConditionSet) and found.base_set == interval(0, oo)


# ---------------------------------------------------------------------------
# item 1: rounding functions

def _check_periodic(formula: Callable[[mpmath.mpf], bool], found: Set) -> None:
    """Membership of rational points of both signs against the formula."""
    with working_digits(60):
        for k in range(-60, 61):
            point = R(k, 7)
            z = _number(point)
            assert _member(found, point) == formula(z.real), (found, point)


def test_rounding_equations_in_solveset() -> None:
    # they were left unsolved by solveset (solve solved them)
    found = solveset(Eq(floor(sin(xr)), 0), xr, Reals)
    assert found == ConditionSet(xr, Contains(Mod(xr, 2*pi), union(_ropen(0, pi/2),
                                                                     _lopen(pi/2, pi))), Reals)
    _check_periodic(lambda t: mpmath.floor(mpmath.sin(t)) == 0, found)
    assert solveset(Eq(floor(xr**2), 1), xr, Reals) == union(_ropen(1, sqrt(2)), _lopen(-sqrt(2), -1))
    assert solveset(Eq(sin(floor(xr)), 0), xr, Reals) == _ropen(0, 1)


def test_floor_in_residue_classes() -> None:
    # a function of floor(x) with an integer period: periodic in x (was left unsolved)
    found = inequality_set(sin(pi*floor(xr)/2) > 0, xr)
    assert found == ConditionSet(xr, Contains(Mod(xr, 4), _ropen(1, 2)), Reals)
    _check_periodic(lambda t: mpmath.sin(mpmath.pi*mpmath.floor(t)/2) > _SMALL, found)
    found = inequality_set(cos(pi*floor(xr)/3) > R(1, 3), xr)
    assert found == ConditionSet(xr, Contains(Mod(xr, 6), union(_ropen(0, 2), _ropen(5, 6))), Reals)
    _check_periodic(lambda t: mpmath.cos(mpmath.pi*mpmath.floor(t)/3) > mpmath.mpf(1)/3, found)
    found = inequality_set(cos(pi*ceiling(xr)/2) > 0, xr)
    assert found == ConditionSet(xr, Contains(Mod(xr, 4), union(FiniteSet(0), _open(3, 4))), Reals)
    _check_periodic(lambda t: mpmath.cos(mpmath.pi*mpmath.ceil(t)/2) > _SMALL, found)
    found = inequality_set(sin(pi*floor(R(1, 2) - xr/2)/2) >= 0, xr)
    _check_periodic(lambda t: mpmath.sin(mpmath.pi*mpmath.floor(mpmath.mpf(1)/2 - t/2)/2) > -_SMALL, found)
    assert found == ConditionSet(xr, Contains(Mod(xr, 8), union(Interval(0, 1), _open(3, 8))), Reals)


def test_translated_offsets() -> None:
    # offsets which are not rational: Mod(x + 1, pi) < 1 was left unsolved
    found = inequality_set(Mod(xr + 1, pi) < 1, xr)
    assert found == ConditionSet(xr, Contains(Mod(xr, pi), _ropen(pi - 1, pi)), Reals)
    _check_periodic(lambda t: (t + 1) - mpmath.pi*mpmath.floor((t + 1)/mpmath.pi) < 1, found)
    found = inequality_set(frac(xr + sqrt(2)) < R(1, 2), xr)
    assert found == ConditionSet(xr, Contains(Mod(xr, 1), union(_ropen(0, R(3, 2) - sqrt(2)),
                                                                 _ropen(2 - sqrt(2), 1))), Reals)
    _check_periodic(lambda t: (t + mpmath.sqrt(2)) - mpmath.floor(t + mpmath.sqrt(2)) < mpmath.mpf(1)/2, found)
    found = inequality_set(Mod(xr + 4, pi) < 1, xr)
    _check_periodic(lambda t: (t + 4) - mpmath.pi*mpmath.floor((t + 4)/mpmath.pi) < 1, found)
    found = inequality_set(Mod(xr + 1, pi) + Mod(xr + 1, 2*pi) > 3, xr)
    _check_periodic(lambda t: (t + 1) - mpmath.pi*mpmath.floor((t + 1)/mpmath.pi)
                    + (t + 1) - 2*mpmath.pi*mpmath.floor((t + 1)/(2*mpmath.pi)) > 3, found)


def test_scaled_ends_expanded() -> None:
    # the end was 2*pi*(1/(2*pi) + 1/2)
    assert inequality_set(Mod(xr + pi, 2*pi) < 1, xr) == \
        ConditionSet(xr, Contains(Mod(xr, 2*pi), _ropen(pi, 1 + pi)), Reals)


def test_refusals_without_an_indexed_union() -> None:
    # unions over the integers which are not periodic (no such set): the formula stays (docs/conventions.md)
    for formula in (sin(floor(xr)) > 0, Mod(xr**2, 1) < R(1, 2)):
        assert inequality_set(formula, xr) == ConditionSet(xr, formula, Reals)
    assert solveset(sin(floor(xr)) > 0, xr, Reals) == ConditionSet(xr, sin(floor(xr)) > 0, Reals)


def test_parameters_left_at_a_value() -> None:
    # a*sqrt(x) + b at a = 0: every x under Eq(b, 0) (the case kept its form of the gaps round)
    found = solveset(Eq(a*sqrt(x) + b, 0), x, Complexes)
    assert isinstance(found, Union) and ConditionSet(x, Eq(a, 0) & Eq(b, 0), Complexes) in found.args
    # sqrt(2*c) = sqrt(2*c*x*(x - 1))/(x - 1): EmptySet for c != 0, every x but 1 at c = 0
    c = Symbol('c')
    e = sqrt(2)*sqrt(c) - sqrt(2*c*x**2 - 2*c*x)/(x - 1)
    assert solveset(e, x, Complexes) == ConditionSet(x, Eq(c, 0), Complement(Complexes, FiniteSet(1)))

    def f(z: mpmath.mpc, p: Sequence[mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(2)*mpmath.sqrt(p[0]) - mpmath.sqrt(2*p[0]*z**2 - 2*p[0]*z)/(z - 1)

    _check(f, solveset(e, x, Complexes), [c], _VALUES, False, lambda z, p: [])
