"""The findings of sympy/sympy#32183, group A (the basic classes and the
Boolean operations), on the native sets: images under projections and
signatures which unpack tuples (TA3), ends of intervals equal by value but
written differently (TA5), bounds of unions with members which may be empty
(TA7), tuples in image sets (TA21); and the items which were right here
already (TA8, TA12, TA13, TA19), against the definitions."""
from __future__ import annotations

import random
from fractions import Fraction
from itertools import product as pairs
from typing import Callable, Optional

from sympy_extras.core import Expr, Integer, Rational, Symbol, Tuple, false, oo, sqrt, true
from sympy_extras.core.numbers import NegativeInfinity
from sympy_extras.sets import (EmptySet, FiniteSet, ImageSet, Integers, Interval, Naturals, Set, SetOfSets, Union,
                               complement, finite_set, image_set, intersection, interval, point_set, product_set,
                               set_of_sets, union)
from sympy_extras.sets.powerset import PowerSet
from sympy.testing.pytest import raises

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
a, b = Symbol('a'), Symbol('b')
r, s = Symbol('r', real=True), Symbol('s', real=True)
HALF = Rational(1, 2)


def _number(e: Expr) -> Fraction:
    """A rational number of the core as a fraction (the oracles compute
    with fractions, not with the code under test)."""
    p, q = e.as_numer_denom()
    assert isinstance(p, Integer) and isinstance(q, Integer), e
    return Fraction(p.p, q.p)


def _elements(found: Set) -> set[Fraction]:
    assert isinstance(found, FiniteSet), found
    return {_number(e) for e in found.elements}


# TA3 ------------------------------------------------------------------


def test_image_under_a_projection_which_unpacks_pairs() -> None:
    # TA3: the image of {1, 2} x {5, 6} under ((x, y),) -> x was {x}: the pair (x, y) is no free symbol of x, and
    # the function was taken for a constant (SymPy returned the product itself, taking it for the identity)
    found = image_set(((x, y),), x, product_set(finite_set(1, 2), finite_set(5, 6)))
    assert found != finite_set(x)
    pairs_of_factors = [(p, q) for p in (1, 2) for q in (5, 6)]
    assert _elements(found) == {Fraction(p) for p, q in pairs_of_factors}
    assert _elements(image_set(((x, y),), y, product_set(finite_set(1, 2), finite_set(5, 6)))) == \
        {Fraction(q) for p, q in pairs_of_factors}
    # the first components of [0, 1] x [5, 6] are [0, 1], which contains 1/2
    found = image_set(((x, y),), x, product_set(interval(0, 1), interval(5, 6)))
    assert found == interval(0, 1) and found.contains(HALF) is true
    assert image_set(((x, y),), x, product_set(Integers, Naturals)) == Integers
    # SymPy's form of the same function on two base sets: the projection too (SymPy leaves it unevaluated)
    assert image_set((x, y), x, Integers, Naturals) == Integers
    assert image_set((x, y), y, interval(0, 1), finite_set(3)) == finite_set(3)


def test_image_under_a_signature_which_unpacks_points() -> None:
    # a finite set of pairs: the union of the images at the pairs, by enumeration
    points = [(1, 2), (3, 5), (-2, 4)]
    found = image_set(((x, y),), x + y, finite_set(*points))
    assert _elements(found) == {Fraction(p + q) for p, q in points}
    # a product: a variable on each factor (the image of finite sets is not enumerated)
    found = image_set(((x, y), z), x*z, product_set(finite_set(1, 2), finite_set(0)), finite_set(3, 4))
    assert found == ImageSet(Tuple(x, y, z), x*z, finite_set(1, 2), finite_set(0), finite_set(3, 4))
    found = image_set(((x, y), z), x*z, finite_set((1, 0), (2, 0)), finite_set(3, 4))
    assert found == union(finite_set(3, 4), image_set(z, 2*z, finite_set(3, 4)))
    nested = image_set(((x, (y, z)),), x + y*z, finite_set(Tuple(1, Tuple(2, 3)), Tuple(4, Tuple(5, 6))))
    assert _elements(nested) == {Fraction(1 + 2*3), Fraction(4 + 5*6)}
    # a union of products: the union of the images
    found = image_set(((x, y),), y, union(product_set(interval(0, 1), finite_set(7)),
                                           product_set(interval(2, 3), finite_set(8))))
    assert _elements(found) == {Fraction(7), Fraction(8)}
    # an empty set of pairs has an empty image; a parameter which may empty a factor keeps the image unevaluated
    assert image_set(((x, y),), x, EmptySet) is EmptySet
    assert image_set((x, y), x, interval(0, 1), EmptySet) is EmptySet
    kept = image_set((x, y), x, interval(0, 1), interval(0, r))
    assert isinstance(kept, ImageSet)
    assert kept.subs(r, -1) is EmptySet and kept.subs(r, 1) == interval(0, 1)


def test_signatures_which_do_not_match() -> None:
    # pairs of another length, a set of tuples which is not decomposed, a variable which is not a symbol
    raises(ValueError, lambda: image_set(((x, y),), x, product_set(Integers, Integers, Integers)))
    raises(ValueError, lambda: image_set(((x, y),), x, finite_set((1, 2, 3))))
    raises(NotImplementedError, lambda: image_set(((x, y),), x, ImageSet(Tuple(z), Tuple(z, z), Integers)))
    # (it was {x}: a variable which is a number is no variable)
    raises(TypeError, lambda: image_set(Tuple(Integer(1)), x, interval(0, 1)))


# TA5 ------------------------------------------------------------------

A5, B5 = (1 + sqrt(2))**2, 3 + 2*sqrt(2)


def test_ends_equal_by_value_written_differently() -> None:
    # TA5: [3 + 2*sqrt(2), 9] | ((1 + sqrt(2))**2, 10) was ((1 + sqrt(2))**2, 10): the rounding error of the
    # hidden zero (1 + sqrt(2))**2 - 3 - 2*sqrt(2) was taken for a sign, and the closed end was lost
    for joined in (union(interval(B5, 9), interval(A5, 10, True, True)),
                   union(interval(A5, 9), interval(B5, 10, True, True))):
        assert joined.contains(B5) is true and joined.contains(A5) is true
        assert joined.contains(10) is false and joined.contains(Rational(19, 2)) is true
        assert joined.contains(5) is false
    # 3 + 2*sqrt(2) is in neither [0, a) nor (b, 9] (the membership was a relation which is false)
    apart = union(interval(0, A5, False, True), interval(B5, 9, True))
    assert apart.contains(B5) is false and apart.contains(A5) is false and apart.contains(1) is true
    assert intersection(interval(0, A5, False, True), interval(B5, 9, True)) is EmptySet
    # Interval(a, b) is the one-point set {a}, of measure 0 (it was an interval of measure -a + b, unsimplified)
    point = interval(A5, B5)
    assert isinstance(point, FiniteSet) and len(point) == 1 and point.measure == 0
    assert interval(A5, B5, True) is EmptySet and interval(B5, A5, False, True) is EmptySet
    # two of the 16 wrong memberships of the sweep below before the fix: 2 was in [0, 2) | (2, 9) and in
    # [0, 2) - (2, 9), with 2 written (sqrt(3) - 1)*(sqrt(3) + 1)
    two = (sqrt(3) - 1)*(sqrt(3) + 1)
    assert union(interval(0, 2, False, True), interval(two, 9, True, True)).contains(2) is false
    assert complement(interval(0, 2, False, True), interval(two, 9, True, True)).contains(two) is false


# forms of equal numbers, each with its value given by hand
FORMS: list[tuple[Expr, float]] = [(Integer(0), 0.0), (Integer(2), 2.0), ((sqrt(3) - 1)*(sqrt(3) + 1), 2.0),
                                   (A5, 5.828), (B5, 5.828), (sqrt(17 + 12*sqrt(2)), 5.828), (Integer(9), 9.0)]
POINTS5 = FORMS + [(Integer(-1), -1.0), (Integer(1), 1.0), (Integer(4), 4.0), (Integer(7), 7.0), (Integer(10), 10.0)]
Spec = tuple[float, float, bool, bool]


def _in_spec(spec: Spec, v: float) -> bool:
    start, end, left_open, right_open = spec
    return (start < v or (start == v and not left_open)) and (v < end or (v == end and not right_open))


def test_operations_on_ends_written_differently() -> None:
    # every decided membership of a union, intersection and difference of two intervals with ends among equal
    # numbers in different forms agrees with the definition (undecided memberships of finite sets aside)
    intervals: list[tuple[Set, Spec]] = []
    for (u, vu), (w, vw) in pairs(FORMS, FORMS):
        if vu <= vw:
            for left_open, right_open in pairs((False, True), (False, True)):
                intervals.append((interval(u, w, left_open, right_open), (vu, vw, left_open, right_open)))
    operations: list[tuple[Callable[[Set, Set], Set], Callable[[bool, bool], bool]]] = [
        (union, lambda p, q: p or q), (intersection, lambda p, q: p and q), (complement, lambda p, q: p and not q)]
    rng = random.Random(3)
    for _ in range(15):
        (s1, p1), (s2, p2) = rng.choice(intervals), rng.choice(intervals)
        for operation, rule in operations:
            found = operation(s1, s2)
            for point, v in POINTS5:
                got = found.contains(point)
                if got is true or got is false:
                    assert (got is true) == rule(_in_spec(p1, v), _in_spec(p2, v)), (s1, s2, found, point)


# TA7 ------------------------------------------------------------------


def test_bounds_of_a_union_with_a_member_which_may_be_empty() -> None:
    # TA7: the supremum of [0, 1] | [5, x] was Max(1, x), 3 at x = 3, where [5, 3] is empty and the supremum is 1
    u = union(interval(0, 1), interval(5, r))
    assert u.sup.subs(r, 3) == 1 and u.sup.subs(r, 7) == 7 and u.sup.subs(r, 5) == 5
    v = union(interval(r, 1), interval(5, 6))
    assert v.inf.subs(r, 3) == 5 and v.inf.subs(r, -2) == -2 and v.inf.subs(r, 1) == 1
    # an open end: (5, x] is empty at x = 5
    assert union(interval(0, 1), interval(5, r, True)).sup.subs(r, 5) == 1
    # [0, a] | [0, 3]: Max(3, a) for every real a (an empty [0, a] has a < 0), no case needed
    from sympy_extras.functions.elementary.miscellaneous import max_
    assert union(interval(0, r), interval(0, 3)).sup == max_(3, r)
    # (found with TA7) the measure of [0, x] was x, -1 at x = -1, where the interval is empty
    closed, half_open, unit = interval(0, r), interval(r, s, True), interval(r, r + 1)
    assert isinstance(closed, Interval) and isinstance(half_open, Interval) and isinstance(unit, Interval)
    for k in range(-2, 3):
        assert closed.measure.subs(r, k) == max(0, k)
        assert half_open.measure.subs({r: Integer(k), s: Integer(1)}) == max(0, 1 - k)
    assert unit.measure == 1


def _bound_by_definition(members: list[Spec], lowest: bool) -> float:
    """The infimum or supremum of a union of intervals, the empty ones left
    out (the bounds of the empty set, oo and -oo, when all are)."""
    ends = [(start if lowest else end) for start, end, left_open, right_open in members
            if start < end or (start == end and not (left_open or right_open))]
    if not ends:
        return float('inf') if lowest else float('-inf')
    return min(ends) if lowest else max(ends)


def _value(e: Expr) -> float:
    if e == oo:
        return float('inf')
    if e == NegativeInfinity():
        return float('-inf')
    return float(_number(e))


def test_bounds_of_unions_with_symbolic_ends_at_values() -> None:
    # random unions of two or three intervals with ends among numbers and two real symbols: the bound, at each
    # value of the symbols on a grid, is that of the members which are not empty there
    ends: list[Expr] = [Integer(0), Integer(1), Integer(3), r, s]
    grid = [Integer(-1), Integer(0), HALF, Integer(1), Integer(3), Integer(4)]
    rng = random.Random(7)
    checked = 0
    for _ in range(25):
        shapes = [(rng.choice(ends), rng.choice(ends), rng.random() < 0.5, rng.random() < 0.5)
                  for _ in range(rng.randint(2, 3))]
        members = [interval(u, w, lo, ro) for u, w, lo, ro in shapes]
        joined = union(*members)
        if not isinstance(joined, Union):
            # (a lone interval keeps its ends as its bounds, as in SymPy, even where it may be empty)
            continue
        for lowest in (True, False):
            try:
                bound = joined.inf if lowest else joined.sup
            except NotImplementedError:
                continue
            for vr, vs in pairs(grid, grid):
                rule: dict[Symbol, Expr] = {r: vr, s: vs}
                at = bound.subs(rule)
                assert isinstance(at, Expr)
                specs = [(_value(u.subs(rule)), _value(w.subs(rule)), lo, ro) for u, w, lo, ro in shapes]
                assert _value(at) == _bound_by_definition(specs, lowest), (members, lowest, rule, bound)
                checked += 1
    assert checked > 500


# TA21 -----------------------------------------------------------------


def test_tuples_in_image_sets_of_numbers() -> None:
    # TA21: SymPy raised AttributeError; here the first was already false, the second was left unevaluated
    assert ImageSet(Tuple(a, b), a, Integers, Integers).contains((1, 2)) is false
    pairs_of_integers = ImageSet(Tuple(a, b), Tuple(a, b), Integers, Integers)
    assert pairs_of_integers.contains(Tuple(Tuple(1, 2), 3)) is false
    assert pairs_of_integers.contains(Tuple(finite_set(1), 3)) is false
    assert ImageSet(Tuple(a, b), Tuple(a + 1, b), interval(0, 1), Integers).contains(Tuple(Tuple(1, 2), 3)) is false
    # a coordinate on a set of points, or of sets, may be a tuple, or a set: not decided
    on_points = ImageSet(Tuple(a, b), Tuple(a, b), point_set((1, 2)), Integers)
    undecided = on_points.contains(Tuple(Tuple(1, 2), 3))
    assert undecided is not true and undecided is not false
    on_sets = ImageSet(Tuple(a, b), Tuple(a, b), set_of_sets(finite_set(1)), Integers)
    undecided = on_sets.contains(Tuple(finite_set(1), 3))
    assert undecided is not true and undecided is not false


# items right here already ---------------------------------------------


def test_items_already_right() -> None:
    # TA8: {{}, {1}, {2}, {3}} is no power set: the rewrite leaves it as it is
    sets_ = set_of_sets(EmptySet, finite_set(1), finite_set(2), finite_set(3))
    assert isinstance(sets_, SetOfSets) and sets_.rewrite(PowerSet) == sets_ and len(sets_) == 4
    # TA12: [x, y] x {1} is a subset of {(1, 1)} for x = y = 1 or x > y only: undecided, without iterating
    p = product_set(interval(r, s), finite_set(1))
    assert p.is_subset(point_set((1, 1))) is None
    for u, w in pairs(range(-1, 3), range(-1, 3)):
        # (by the definition: a subset when empty, u > w, or when [u, w] is {1})
        expected = u > w or u == w == 1
        at = p.subs({r: Integer(u), s: Integer(w)})
        assert isinstance(at, Set) and at.is_subset(point_set((1, 1))) is expected, (u, w)
    assert product_set(intersection(Naturals, interval(0, r)), finite_set(1)).is_subset(point_set((5, 1))) is None
    # TA13: {1} is a subset of {1, 2}, {3} is not
    from sympy_extras.sets import Contains
    power = PowerSet(finite_set(1, 2))
    assert Contains(finite_set(z), power).subs(z, 1) is true and Contains(finite_set(z), power).subs(z, 3) is false
    # TA19: one form of the union of the products whatever the order, the membership that of the definition
    p1 = product_set(interval(1, 2, True, True), interval(1, 2, False, True))
    p2 = product_set(finite_set(0), interval(1, 2, False, True))
    p3 = product_set(interval(0, 2, True, True), interval(0, 2, False, True))
    forms = [union(union(p1, p2), p3), union(p1, union(p2, p3)), union(p3, p2, p1), union(p2, union(p3, p1))]
    assert all(f == forms[0] for f in forms)
    quarters = [Rational(k, 4) for k in range(-2, 11)]
    for qu, qw in pairs(quarters, quarters):
        fu, fw = _number(qu), _number(qw)
        expected = (1 < fu < 2 and 1 <= fw < 2) or (fu == 0 and 1 <= fw < 2) or (0 < fu < 2 and 0 <= fw < 2)
        found: Optional[bool] = None
        got = forms[0].contains(Tuple(qu, qw))
        if got is true or got is false:
            found = got is true
        assert found == expected, (qu, qw)
