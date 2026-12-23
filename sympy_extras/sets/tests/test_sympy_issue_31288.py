"""The findings of sympy/sympy#31288 on the native sets: symbolic finite
sets subtracted, ends of intervals equal by value but not as written,
intervals which may be empty."""
from __future__ import annotations

from itertools import product as pairs

from sympy_extras.core import Expr, Float, Integer, Rational, Symbol, false, sqrt, true
from sympy_extras.sets import EmptySet, FiniteSet, Set, complement, finite_set, interval, union

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
HALF = Rational(1, 2)
POINTS: list[Expr] = [Rational(i, 4) for i in range(-13, 18)] + [sqrt(2)]


def _members(s: Set) -> list[bool]:
    found = [s.contains(p) for p in POINTS]
    assert all(c is true or c is false for c in found), s
    return [c is true for c in found]


def _at(s: Set, u: Expr, v: Expr) -> Set:
    value = s.subs(x, u).subs(y, v)
    assert isinstance(value, Set)
    return value


def test_an_element_equal_to_an_undecided_one_is_subtracted() -> None:
    # A1: {x, 1} - {1} was {x}, which is {1} at x = 1; {2, x} - {2, 0} was {x} - {0}, {2} at x = 2
    assert complement(finite_set(x, 1), finite_set(1)) == complement(finite_set(x), finite_set(1))
    assert complement(finite_set(x, 1), finite_set(1)).subs(x, 1) is EmptySet
    assert complement(finite_set(2, x), finite_set(2, 0)).subs(x, 2) is EmptySet
    assert complement(finite_set(1, 2), finite_set(1)) == finite_set(2)


def test_finite_sets_subtracted_at_values() -> None:
    sets = [finite_set(x, 1), finite_set(y, 2), finite_set(x, y), finite_set(x, 1, 2), finite_set(1, 2), finite_set(x)]
    values = [Integer(0), Integer(1), Integer(2)]
    for a, b in pairs(sets, sets):
        difference = complement(a, b)
        for u, v in pairs(values, values):
            expected = [p and not q for p, q in zip(_members(_at(a, u, v)), _members(_at(b, u, v)))]
            assert _members(_at(difference, u, v)) == expected, (a, b, u, v)


def test_ends_equal_by_value() -> None:
    # A2: the union was [0, 1], with 1/2 in neither of the intervals
    joined = union(interval(0, HALF, False, True), interval(0.5, 1, True))
    assert joined.contains(HALF) is false and joined.contains(0.25) is true and joined.contains(1) is true
    # one of the two ends closed: one interval
    assert union(interval(0, HALF), interval(0.5, 1, True)) == interval(0, 1)
    # Interval(0.5, 1/2) was no finite set, and removing it removed nothing
    assert isinstance(interval(0.5, HALF), FiniteSet)
    assert interval(0.5, HALF, True) is EmptySet
    assert (interval(0, 1) - interval(0.5, HALF)).contains(HALF) is false
    assert isinstance(interval(0, 1.0) & interval(1, 2), FiniteSet)
    assert interval(1, 1.0).is_subset(union(finite_set(1), interval(-1, 0))) is True
    # an end 0 of the closed interval, 0.0 of the open one
    assert union(interval(0, 1), interval(0.0, 2, True, True)).contains(0) is true
    # {1/2} is no proper subset of {0.5}
    assert finite_set(HALF).is_proper_subset(finite_set(0.5)) is False
    assert interval(0, 1).is_proper_subset(interval(0, 2)) is True


def test_operations_with_float_ends_at_points() -> None:
    ends: list[Expr] = [Integer(0), HALF, Float(0.5), Float(1.0), Integer(1)]
    intervals = [interval(a, b, left, right) for a, b in ((ends[0], ends[1]), (ends[2], ends[4]), (ends[1], ends[3]))
                 for left in (False, True) for right in (False, True)]
    for a, b in pairs(intervals, intervals):
        in_a, in_b = _members(a), _members(b)
        assert _members(a | b) == [p or q for p, q in zip(in_a, in_b)], (a, b)
        assert _members(a & b) == [p and q for p, q in zip(in_a, in_b)], (a, b)
        assert _members(a - b) == [p and not q for p, q in zip(in_a, in_b)], (a, b)


def test_relation_of_a_union_of_intervals_which_may_be_empty() -> None:
    # A5: (0, x) | (x, 2) was 0 < z < 2 with z != x, wrong at x = 3, where it is (0, 3)
    found = union(interval(0, x, True, True), interval(x, 2, True, True)).as_relational(z)
    assert found.subs({x: Integer(3), z: Rational(5, 2)}) is true
    assert found.subs({x: Integer(-1), z: Rational(-1, 2)}) is true
    assert found.subs({x: Integer(1), z: Integer(1)}) is false
    # known not to be empty: the short form
    assert len(union(interval(0, 1, True, True), interval(1, 2, True, True)).as_relational(z).args) == 3


def test_an_interval_which_may_be_empty_is_a_subset_perhaps() -> None:
    # A6: False, though [0, x] is empty at x = -1 and [x, 1] is {1} at x = 1
    assert interval(0, x).is_subset(interval(1, 2)) is None
    assert interval(x, 1).is_subset(union(finite_set(1), interval(-3, -2))) is None
    assert interval(0, 3).is_subset(interval(1, 2)) is False
    assert interval(0, 3).is_subset(union(interval(1, 2), finite_set(0, 3))) is False
    w = Symbol('w', real=True, nonzero=True)
    assert interval(0, w).is_finite_set is None
    assert interval(0, w).is_subset(finite_set(1)) is None
    assert interval(0, Symbol('p', positive=True)).is_finite_set is False
