"""Tests of the solution sets which were intersections of intervals with
symbolic ends: the inequalities with functions defined by cases
(``Abs(x) > a`` was ``Union(Intersection(Interval(0, oo),
Interval.open(a, oo)), Intersection(Interval.open(-oo, 0),
Interval.open(-oo, -a)))``) and the solutions under a statement on the
unknown. They are intervals under conditions on the parameters now.

The oracle is independent of the solver: each function is written again
as a Python function of a ``Fraction``, and at each value of the
parameter the membership of the points ``k/4`` of ``[-6, 6]`` in the
solution set (by substitution, which evaluates the conditions and the
intervals) is compared with the inequality evaluated exactly at the
point. The values of the parameter and the points are on both sides of
every end and on the ends."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.core.relational import Ge, Gt, Le, Lt
from sympy_extras.functions import Abs, max_, min_
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import Intersection, Set, interval
from sympy_extras.solvers.transcendental import interval_cases

x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)

_POINTS = [Fraction(k, 4) for k in range(-24, 25)]
_VALUES = [Fraction(k, 2) for k in range(-8, 9)] + [Fraction(1, 3), Fraction(-7, 3), Fraction(9, 4)]

_OPERATORS: dict[str, Callable[[Fraction, Fraction], bool]] = {
    '<': lambda p, q: p < q, '<=': lambda p, q: p <= q, '>': lambda p, q: p > q, '>=': lambda p, q: p >= q}


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _member(solutions: Set, point: Fraction) -> bool:
    inside = solutions.contains(_rational(point))
    assert isinstance(inside, (BooleanTrue, BooleanFalse)), (solutions, point, inside)
    return isinstance(inside, BooleanTrue)


def _check(found: Set, parameter: Symbol, holds: Callable[[Fraction, Fraction], bool]) -> None:
    """The set at each value of the parameter is the set of the points
    at which ``holds(point, value)``."""
    assert not found.has(Intersection), found
    assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), found
    for value in _VALUES:
        at_value = found.subs(parameter, _rational(value))
        assert isinstance(at_value, Set), (found, value)
        for point in _POINTS:
            assert _member(at_value, point) == holds(point, value), (found, value, at_value, point)


_INEQUALITIES: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction], Fraction]]] = [
    (lambda p: Abs(x) - p, lambda t: abs(t)),
    (lambda p: Abs(x - 1) - p, lambda t: abs(t - 1)),
    (lambda p: Abs(x) + x - p, lambda t: abs(t) + t),
    (lambda p: max_(x, 1) - p, lambda t: max(t, Fraction(1))),
    (lambda p: min_(x, 2*x) - p, lambda t: min(t, 2*t)),
    (lambda p: Abs(x - 1) + Abs(x + 1) - p, lambda t: abs(t - 1) + abs(t + 1)),
    (lambda p: Abs(x - 1) - Abs(x + 1) - p, lambda t: abs(t - 1) - abs(t + 1)),
    (lambda p: 2*Abs(x - 1) - 3*Abs(x + 2) + x - p, lambda t: 2*abs(t - 1) - 3*abs(t + 2) + t),
]


def _relation(e: Expr, op: str) -> Boolean:
    zero = Integer(0)
    relations: dict[str, Boolean] = {'<': Lt(e, zero), '<=': Le(e, zero), '>': Gt(e, zero), '>=': Ge(e, zero)}
    return relations[op]


def test_inequalities_with_functions_defined_by_cases() -> None:
    for build, function in _INEQUALITIES:
        for op, compare in _OPERATORS.items():
            for parameter in (a, r):
                # solve(Abs(x) > a, x, domain=Reals) was a union of intersections of intervals with the
                # ends 0 and a, -a
                found = solve(_relation(build(parameter), op), x, domain=Reals)
                _check(found, parameter, lambda t, v: compare(function(t) - v, Fraction(0)))


def test_a_statement_on_the_unknown_beside_the_cases() -> None:
    for build, function in _INEQUALITIES[:4]:
        for op, compare in (('>', _OPERATORS['>']), ('<=', _OPERATORS['<='])):
            # under x > 1 these were ConditionSet(x, x > 1, Intersection(...)), a condition on the unknown
            found = solve(_relation(build(a), op), x, x > 1, domain=Reals)
            _check(found, a, lambda t, v: t > 1 and compare(function(t) - v, Fraction(0)))
            found = solve(_relation(build(a), op), x, [x >= -2, x < 3], domain=Reals)
            _check(found, a, lambda t, v: -2 <= t < 3 and compare(function(t) - v, Fraction(0)))


def test_interval_cases() -> None:
    first, second = interval(0, oo), interval(r, oo, True, True)
    assert interval_cases(Intersection(first, second)) == [(r < 0, first), (r >= 0, second)]
    # equal ends: the open one; ends which are ordered for every value: no case
    assert interval_cases(Intersection(interval(r, 1), interval(r, 2, True))) == [(BooleanTrue(), interval(r, 1, True))]
    assert interval_cases(Intersection(interval(-oo, r), interval(r - 1, oo))) == [(BooleanTrue(), interval(r - 1, r))]
    # an interval which is empty wherever its condition holds is left out
    cases = interval_cases(Intersection(interval(1, 2), interval(r, r + 5)))
    for value in _VALUES:
        at_value = [(condition.subs(r, _rational(value)), members.subs(r, _rational(value))) for condition, members in cases]
        sets = [members for condition, members in at_value if isinstance(condition, BooleanTrue)]
        assert all(isinstance(condition, (BooleanTrue, BooleanFalse)) for condition, _ in at_value)
        for point in _POINTS:
            inside = any(isinstance(members, Set) and _member(members, point) for members in sets)
            assert inside == (1 <= point <= 2 and value <= point <= value + 5), (cases, value, point)
    # another set as it is
    assert interval_cases(Reals) == [(BooleanTrue(), Reals)]
