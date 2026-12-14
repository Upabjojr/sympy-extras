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
from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_
from sympy_extras.core.relational import Ge, Gt, Le, Lt, Ne, eq
from sympy_extras.functions import Abs, max_, min_
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import Intersection, Set, finite_set, interval, union
from sympy_extras.solvers.tests._grid import members
from sympy_extras.solvers.transcendental import _tidy, alternatives, interval_cases, truth_alone

x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)

_POINTS = sorted(set(
    [Fraction(k, 4) for k in range(-24, 25)]))
_VALUES = [Fraction(k, 2) for k in range(-8, 9)] + [Fraction(1, 3), Fraction(-7, 3), Fraction(9, 4)]

_OPERATORS: dict[str, Callable[[Fraction, Fraction], bool]] = {
    '<': lambda p, q: p < q, '<=': lambda p, q: p <= q, '>': lambda p, q: p > q, '>=': lambda p, q: p >= q}


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _check(found: Set, parameter: Symbol, holds: Callable[[Fraction, Fraction], bool]) -> None:
    """The set at each value of the parameter is the set of the points
    at which ``holds(point, value)``."""
    assert not found.has(Intersection), found
    assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), found
    for value in _VALUES:
        at_value = found.subs(parameter, _rational(value))
        assert isinstance(at_value, Set), (found, value)
        # (the membership of the sorted points by bisection on the ends of the intervals, exactly: see _grid)
        for point, inside in zip(_POINTS, members(at_value, _POINTS)):
            assert inside == holds(point, value), (found, value, at_value, point)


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
        at_value = [(condition.subs(r, _rational(value)), piece.subs(r, _rational(value))) for condition, piece in cases]
        assert all(isinstance(condition, (BooleanTrue, BooleanFalse)) for condition, _ in at_value)
        inside = [members(piece, _POINTS) for condition, piece in at_value
                  if isinstance(condition, BooleanTrue) and isinstance(piece, Set)]
        for index, point in enumerate(_POINTS):
            assert any(row[index] for row in inside) == (1 <= point <= 2 and value <= point <= value + 5), \
                (cases, value, point)
    # another set as it is
    assert interval_cases(Reals) == [(BooleanTrue(), Reals)]


def test_conditions_on_one_parameter_as_intervals() -> None:
    # a condition whose solution set is a union of intervals and points was left as it was, and so was
    # one with a bound which is not a rational number (the end of a condition solved before)
    half = Rational(1, 2)
    root = Rational(3, 2) - sqrt(17)/2
    assert _tidy((r >= 0) & (-r**2 + r <= 0)) == (eq(r, 0) | (r >= 1))
    assert _tidy((r > -3) & (r > root)) == (r > root)
    assert _tidy((r <= 0) & (r < -sqrt(2))) == (r < -sqrt(2))
    assert _tidy((r > 0) & (r - sqrt(2) >= 0) & (r - 2 <= 0)) == ((r <= 2) & (r >= sqrt(2)))
    assert _tidy((r > 1) & (r < sqrt(2)) & (r > 5)) == BooleanFalse()
    # the points which a condition leaves out stay inequations: Ne(a, 0) is not (a < 0) | (a > 0)
    assert _tidy(Ne(r, 0)) == Ne(r, 0)
    assert _tidy(Ne(r**2, 1) & (r > -3)) == ((r > -3) & Ne(r, -1) & Ne(r, 1))
    assert sorted(alternatives(_tidy(r**2 - 4 > 0)), key=str) == [r < -2, r > 2]
    assert truth_alone(r**2 + 1 > 0) == (True, True)
    assert truth_alone((r > 1) & (r < sqrt(2)) & (r > 5)) == (True, False)
    assert truth_alone((r > 1) & (r < sqrt(2))) == (True, None)
    # (not decided by solving: another parameter, a symbol with a sign)
    assert truth_alone((r > 1) & (a < 2)) == (False, None)
    assert truth_alone(Symbol('p', positive=True) - 1 > 0) == (False, None)
    conditions: list[Boolean] = [
        (r >= 0) & (-r**2 + r <= 0), (r > -3) & (r > root), (r**2 > 2) | eq(r, half), Ne(r**2, 1) & (r > -3),
        ((r >= -Rational(1, 4)) & (r < 0)) | ((r > 0) & (r < sqrt(3))), (r**2 - 2 >= 0) & (r <= sqrt(5)) & Ne(r, 2),
        (r > 0) & (r - 2 <= 0) & (((r < 0) & (r + Rational(1, 4) >= 0)) | ((r > 0) & (r - sqrt(2) < 0))),
    ]
    for condition in conditions:
        tidied = _tidy(condition)
        assert tidied != condition, condition
        for value in _VALUES + [Fraction(141, 100), Fraction(142, 100), Fraction(-141, 100), Fraction(-142, 100),
                                Fraction(173, 100), Fraction(174, 100), Fraction(223, 100), Fraction(224, 100),
                                Fraction(-56, 100), Fraction(-57, 100)]:
            assert tidied.subs(r, _rational(value)) == condition.subs(r, _rational(value)), (condition, tidied, value)
    # the alternatives of a condition are conditions of their own in an answer, an inequation stays one
    assert solve(x**2 - r*x + 1 < 0, x, domain=Reals) == union(
        condition_set(x, r > 2, interval(r/2 - sqrt(r**2/4 - 1), r/2 + sqrt(r**2/4 - 1), True, True)),
        condition_set(x, r < -2, interval(r/2 - sqrt(r**2/4 - 1), r/2 + sqrt(r**2/4 - 1), True, True)))
    b = Symbol('b')
    # (with the case in which the coefficient vanishes: every real number where b vanishes with it)
    assert solve(eq(a*x, b), x, domain=Reals) == union(
        condition_set(x, and_(eq(a, 0), eq(b, 0)), Reals), condition_set(x, Ne(a, 0), finite_set(b/a)))
