"""The Rust port of the fixes of sympy/sympy#31288 in
``sympy_extras.sets`` against the Python one: symbolic finite sets
subtracted, ends of intervals equal by value but not as written, intervals
which may be empty."""
from __future__ import annotations

from itertools import product as pairs
from typing import Any

from sympy_extras.core import Expr, Float, Integer, Rational, Symbol
from sympy_extras.core.logic import false, true
from sympy_extras.sets import Set, complement, finite_set, intersection, interval, union

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
HALF = Rational(1, 2)


def call(name: str, *args: Any) -> Any:
    """The operation of the port, on arguments which may have floats."""
    return rc.logic_call('floats', [Symbol(name), *args])


def rust_interval(a: Expr, b: Expr, left: bool = False, right: bool = False) -> Any:
    return call('interval', a, b, true if left else false, true if right else false)


def test_finite_sets_subtracted() -> None:
    # A1: {x, 1} - {1} was {x}, which is {1} at x = 1
    sets: list[Set] = [finite_set(x, 1), finite_set(y, 2), finite_set(x, y), finite_set(x, 1, 2), finite_set(1, 2),
                       finite_set(x), finite_set(1), finite_set(2, x), finite_set(2, 0)]
    for a, b in pairs(sets, sets):
        assert call('complement', a, b) == complement(a, b), (a, b)


def test_ends_equal_by_value() -> None:
    # A2: the union of [0, 1/2) and (0.5, 1] was [0, 1]
    ends: list[Expr] = [Integer(0), HALF, Float(0.5), Float(1.0), Integer(1)]
    for a, b in pairs(ends, ends):
        for left, right in pairs((False, True), repeat=2):
            assert rust_interval(a, b, left, right) == interval(a, b, left, right), (a, b, left, right)
    intervals = [interval(a, b, left, right) for a, b in ((ends[0], ends[1]), (ends[2], ends[4]), (ends[1], ends[3]))
                 for left in (False, True) for right in (False, True)]
    for c, d in pairs(intervals, intervals):
        assert call('union', c, d) == union(c, d), (c, d)
        assert call('intersection', c, d) == intersection(c, d), (c, d)
        assert call('complement', c, d) == complement(c, d), (c, d)
    joined = union(interval(0, 1), interval(Float(0.0), 2, True, True))
    assert call('union', interval(0, 1), interval(Float(0.0), 2, True, True)) == joined


def test_subsets() -> None:
    # {1/2} is no proper subset of {0.5}; A6: [0, x] is empty at x = -1 and [x, 1] is {1} at x = 1
    p, w = Symbol('p', positive=True), Symbol('w', real=True, nonzero=True)
    cases: list[tuple[Set, Set]] = [
        (finite_set(HALF), finite_set(0.5)), (interval(0, 1), interval(0, 2)), (interval(0, x), interval(1, 2)),
        (interval(1, Float(1.0)), union(finite_set(1), interval(-1, 0))),
        (interval(x, 1), union(finite_set(1), interval(-3, -2))), (interval(0, 3), interval(1, 2)),
        (interval(0, 3), union(interval(1, 2), finite_set(0, 3))), (interval(0, w), finite_set(1)),
        (interval(0, p), finite_set(1)), (interval(0, p), interval(1, 2)),
        (interval(2, 3), union(interval(0, 1), interval(4, 5)))]
    for a, b in cases:
        assert call('is_subset', a, b) is a.is_subset(b), (a, b)
        assert call('is_proper_subset', a, b) is a.is_proper_subset(b), (a, b)
        assert call('is_proper_subset', a, a) is False


def test_finite_intervals() -> None:
    w, p = Symbol('w', real=True, nonzero=True), Symbol('p', positive=True)
    for s in (interval(0, w), interval(0, p), interval(0, x), interval(0, 1), finite_set(x)):
        assert call('is_finite_set', s) is s.is_finite_set, s


def test_relation_of_a_union_of_intervals_which_may_be_empty() -> None:
    # A5: (0, x) | (x, 2) was 0 < z < 2 with z != x, wrong at x = 3, where it is (0, 3)
    for s in (union(interval(0, x, True, True), interval(x, 2, True, True)),
              union(interval(0, 1, True, True), interval(1, 2, True, True)),
              union(interval(0, 1, False, True), interval(1, 2, True, False))):
        assert call('as_relational', s, z) == s.as_relational(z), s
