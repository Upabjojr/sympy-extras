"""Systems of inequalities in several unknowns which are integers, positive,
... by their flags, by a statement or by the domain.

The solutions are compared with the relations at each point of a grid of
rational numbers: a point is a solution when the relations hold and the
coordinates have the flags."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from typing import Callable, Sequence

import math

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Ne, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.functions import exp, log, sin, sqrt
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, to_boolean
from sympy_extras.sets import Integers, Naturals, Reals
from sympy_extras.sets.conditionset import ConditionSet, _asked_of_numbers
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import Contains, EmptySet, EmptySetClass, PointSet, ProductSet, Set, Union
from sympy_extras.solvers.tests._grid import rational

m, n = Symbol('m', integer=True), Symbol('n', integer=True)
p, q = Symbol('p', positive=True), Symbol('q', positive=True)
x, y, r = Symbol('x'), Symbol('y'), Symbol('r')
HALVES = [Fraction(i, 2) for i in range(-7, 8)]

Point = tuple[Fraction, Fraction]


def _is_member(found: Set, point: Point) -> bool:
    """Whether a point with rational coordinates is in a set of points."""
    if isinstance(found, EmptySetClass):
        return False
    if isinstance(found, Union):
        return any(_is_member(part, point) for part in found.args if isinstance(part, Set))
    values = [rational(v) for v in point]
    if isinstance(found, PointSet):
        return any(list(element.args) == values for element in found.points)
    if isinstance(found, ProductSet):
        inside = [to_boolean(s.contains(v)) for s, v in zip(found.sets, values)]
        assert all(isinstance(c, (BooleanTrue, BooleanFalse)) for c in inside), (found, point)
        return all(isinstance(c, BooleanTrue) for c in inside)
    if isinstance(found, ImageSet):
        (t,) = found.variables
        return any(list(found.image._xreplace_evaluated({t: Integer(i)}).args) == values for i in range(-20, 21))
    assert isinstance(found, ConditionSet), found
    # (outside the base set the condition may divide by zero: the base comes first)
    if not _is_member(found.base_set, point):
        return False
    rule: dict[Basic, Basic] = {u: v for u, v in zip(found.symbols, values)}
    holds = _asked_of_numbers(to_boolean(found.condition._xreplace_evaluated(rule)))
    assert isinstance(holds, (BooleanTrue, BooleanFalse)), (found, point, holds)
    return isinstance(holds, BooleanTrue)


def _check(found: Set, holds: Callable[[Fraction, Fraction], bool]) -> None:
    for point in product(HALVES, HALVES):
        assert _is_member(found, point) is holds(*point), (found, point)


def _check_parameter(found: Set, holds: Callable[[Fraction, Fraction, Fraction], bool],
                     values: Sequence[Fraction]) -> None:
    for value in values:
        at_value = found.subs(r, rational(value))
        assert isinstance(at_value, Set)
        for point in product(HALVES, HALVES):
            assert _is_member(at_value, point) is holds(point[0], point[1], value), (found, value, point)


def _integer(*values: Fraction) -> bool:
    return all(v.denominator == 1 for v in values)


def test_the_flags_of_the_unknowns_of_a_system_of_inequalities() -> None:
    # all the real points, with negative numbers for positive unknowns: the flags were not read
    _check(solve([m**2 + n**2 < 5, m > n], [m, n]), lambda s, t: _integer(s, t) and s**2 + t**2 < 5 and s > t)
    _check(solve([p + q < 2], [p, q]), lambda s, t: s > 0 and t > 0 and s + t < 2)
    _check(solve([m > p], [m, p]), lambda s, t: _integer(s) and s > t > 0)
    _check(solve([Ne(m, n)], [m, n]), lambda s, t: _integer(s, t) and s != t)
    k, e = Symbol('k', integer=True, positive=True), Symbol('e', even=True)
    _check(solve([k + e < 3, e > -3], [k, e]),
           lambda s, t: _integer(s, t/2) and s > 0 and t > -3 and s + t < 3)
    u = Symbol('u', prime=True)
    _check(solve([u + m < 5, m > 0], [u, m]), lambda s, t: _integer(s, t) and s in (2, 3) and t > 0 and s + t < 5)


def test_the_flags_beside_a_parameter() -> None:
    values = [Fraction(i, 2) for i in (-3, 0, 1, 2, 5)]
    for cases in (False, True):
        _check_parameter(solve([p + q < r], [p, q], r > -10, Reals, cases),
                         lambda s, t, v: s > 0 and t > 0 and s + t < v, values)
        _check_parameter(solve([m + n < r, m > 0, n > -2], [m, n], Contains(r, Reals), cases=cases),
                         lambda s, t, v: _integer(s, t) and s > 0 and t > -2 and s + t < v, values)
        _check_parameter(solve([m**2 <= r, Eq(n, 2*m)], [m, n], Contains(r, Reals), cases=cases),
                         lambda s, t, v: _integer(s, t) and s**2 <= v and t == 2*s, values)
        # (a statement on the parameter which is no relation)
        _check_parameter(solve([x + y < r, x > 0, y > 0], [x, y], Contains(r, Integers), Reals, cases),
                         lambda s, t, v: s > 0 and t > 0 and s + t < v, [Fraction(v) for v in (-1, 0, 1, 3)])


def test_isolated_points_beside_a_parameter() -> None:
    values = [Fraction(i) for i in (-1, 0, 1, 2, 4)]
    for cases in (False, True):
        _check_parameter(solve([Eq(m**2, r), Eq(n, m - 1)], [m, n], Contains(r, Reals), cases=cases),
                         lambda s, t, v: _integer(s, t) and s**2 == v and t == s - 1, values)
        _check_parameter(solve([Eq(p**2, r), Eq(q, 3 - p)], [p, q], Contains(r, Reals), cases=cases),
                         lambda s, t, v: s > 0 and t > 0 and s**2 == v and t == 3 - s, values + [Fraction(9)])


def test_the_domain_and_statements() -> None:
    # NotImplementedError
    relations = [x + y < 4, x > 0, y > 0]
    _check(solve(relations, [x, y], domain=Integers),
           lambda s, t: _integer(s, t) and s > 0 and t > 0 and s + t < 4)
    _check(solve(relations, [x, y], Contains(x, Integers), domain=Reals),
           lambda s, t: _integer(s) and s > 0 and t > 0 and s + t < 4)
    _check(solve([x + y < 4], [x, y], domain=Naturals),
           lambda s, t: _integer(s, t) and s > 0 and t > 0 and s + t < 4)


def test_infinitely_many_solutions_of_equations() -> None:
    # the whole circle and the whole hyperbola for integers, negative q for a positive q
    _check(solve([Eq(m**2 + n**2, 5)], [m, n]), lambda s, t: _integer(s, t) and s**2 + t**2 == 5)
    _check(solve([Eq(m*n, 3)], [m, n]), lambda s, t: _integer(s, t) and s*t == 3)
    _check(solve([Eq(p + q, 2)], [p, q]), lambda s, t: s > 0 and t > 0 and s + t == 2)
    # every integer k for a positive k
    k, e = Symbol('k', integer=True, positive=True), Symbol('e', even=True)
    _check(solve([Eq(k + e, 3)], [k, e]), lambda s, t: _integer(s, t/2) and s > 0 and s + t == 3)


def test_the_names_of_the_unknowns_are_not_mixed_up() -> None:
    # a parameter with the name of an unknown
    other = Symbol('m')
    found = solve([m + n < other, m > 0, n > 0], [m, n], domain=Reals)
    at_four = found.subs(other, 4)
    assert isinstance(at_four, Set)
    _check(at_four, lambda s, t: _integer(s, t) and s > 0 and t > 0 and s + t < 4)


def test_one_unknown_bounded_by_functions_of_the_other() -> None:
    # NotImplementedError: relations which are not polynomial
    def f(s: Fraction) -> float:
        return math.exp(s)
    _check(solve([exp(m) < n], [m, n]), lambda s, t: _integer(s, t) and f(s) < t)
    _check(solve([exp(m) < n], [n, m]), lambda t, s: _integer(s, t) and f(s) < t)
    _check(solve([exp(m) < n, n < 3], [m, n]), lambda s, t: _integer(s, t) and f(s) < t < 3)
    _check(solve([n >= 2**m, n + m <= 3], [m, n]), lambda s, t: _integer(s, t) and t >= 2**s and s + t <= 3)
    _check(solve([exp(m) >= n, m**2 < 5], [m, n]), lambda s, t: _integer(s, t) and f(s) >= t and s**2 < 5)
    _check(solve([Ne(exp(m), n), n > 0], [m, n]), lambda s, t: _integer(s, t) and f(s) != t and t > 0)
    _check(solve([2*n > sin(m), n < 2], [m, n]), lambda s, t: _integer(s, t) and 2*t > math.sin(s) and t < 2)
    _check(solve([exp(x) < y], [x, y], domain=Reals), lambda s, t: f(s) < t)
    _check(solve([exp(x) < y], [x, y], domain=Naturals), lambda s, t: _integer(s, t) and s > 0 and f(s) < t)
    k = Symbol('k', integer=True, positive=True)
    _check(solve([exp(k) < 30, n > log(k)], [k, n]), lambda s, t: _integer(s, t) and s in (1, 2, 3) and t > math.log(s))
    assert solve([exp(m) < n, n < 0], [m, n]) == EmptySet
    # every bound is below every other one: the condition on the first unknown
    assert str(solve([exp(m) < n, n < 10], [m, n])) == \
        'ConditionSet((m, n), (n < 10) & (n > exp(m)) & (m < log(10)), ProductSet(Integers, Integers))'


def test_bounds_which_are_real_for_some_values_of_the_other_unknown() -> None:
    _check(solve([log(m) < n], [m, n]), lambda s, t: _integer(s, t) and s > 0 and math.log(s) < t)
    _check(solve([sqrt(m) <= n], [m, n]), lambda s, t: _integer(s, t) and s >= 0 and math.sqrt(s) <= t)
    _check(solve([sqrt(2 - m) > n, m > -3], [m, n]),
           lambda s, t: _integer(s, t) and -3 < s <= 2 and math.sqrt(2 - s) > t)
    # log(-1)**2 = -pi**2 is real, and log(-1) is not 1: not solved rather than without these points
    for relation in ((m + 3)*log(m) < n, to_boolean(Ne(log(m), n))):
        with pytest.raises(NotImplementedError):
            solve([relation], [m, n])
    # (these were refused: no relation bounds an unknown linearly; the unknowns are now solved one after the
    # other by the univariate solver, which keeps m = -1 for log(m)**2)
    _check(solve([log(m)**2 < n], [m, n]),
           lambda s, t: _integer(s, t) and ((s > 0 and math.log(s)**2 < t) or (s == -1 and -math.pi**2 < t)))
    _check(solve([exp(m*n) < 3], [m, n]), lambda s, t: _integer(s, t) and math.exp(s*t) < 3)


def test_bounds_with_a_parameter() -> None:
    _check_parameter(solve([exp(m) + n < r, n > -3], [m, n], Contains(r, Reals)),
                     lambda s, t, v: _integer(s, t) and math.exp(s) + t < v and t > -3, [Fraction(-2), Fraction(1, 2), Fraction(4)])
