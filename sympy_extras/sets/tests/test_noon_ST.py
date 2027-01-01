"""Noon round, task ST: the images ``a*k + b`` of the integers (the
families) with numbers and with parameters, the lattices ``a*m + b*n + c``,
the polynomial images, the named sets and the condition sets with
parameters. Every answer is checked against the definition of the set:
the points ``a*j + b`` for integers ``j`` written out, the memberships
decided by Python's integers and fractions, or the values of the
parameters put in."""
from __future__ import annotations

from fractions import Fraction

from sympy_extras.core import Eq, Expr, I, Integer, Ne, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.sets import (Complexes, ConditionSet, EmptySet, FiniteSet, ImageSet, Integers, Intersection,
                               Interval, Naturals, Naturals0, Rationals, Reals, Set, Union, complement,
                               condition_set, contains, finite_set, image_set, intersection, interval, union)

k, m, n = Symbol('k'), Symbol('m'), Symbol('n')
a, b, x = Symbol('a'), Symbol('b'), Symbol('x')


def _family(step: Expr, offset: Expr) -> Set:
    return image_set(k, step*k + offset, Integers)


def _set(s: object) -> Set:
    assert isinstance(s, Set), s
    return s


def _truth(c: Boolean) -> bool:
    assert c is true or c is false, c
    return c is true


def _same_integers(s: Set, member: set[int], span: int = 30) -> None:
    """``s`` has exactly the integers of ``member`` in ``[-span, span]``."""
    for j in range(-span, span + 1):
        assert _truth(contains(Integer(j), s)) == (j in member), (s, j)


def test_membership_of_a_family_with_a_symbol() -> None:
    # Contains(x, ImageSet(Lambda(k, 2*pi*k), Integers)) was left as it is: the index x/(2*pi) in the integers
    found = contains(x, _family(2*pi, Integer(0)))
    assert found == contains(x/(2*pi), Integers)
    for j in range(-3, 4):
        assert found.subs(x, 2*pi*j) is true
        assert found.subs(x, 2*pi*j + 1) is false


def test_membership_with_parameters() -> None:
    # Contains(3, ImageSet(Lambda(k, a*k + b), Integers)) was left as it is: a condition on a and b, with the case
    # a = 0 where the image is {b}
    found = contains(3, _family(a, b))
    for fa in (Fraction(0), Fraction(1), Fraction(2), Fraction(1, 2), Fraction(-3)):
        for fb in (Fraction(0), Fraction(1), Fraction(3), Fraction(1, 2)):
            truth = (fb == 3) if fa == 0 else ((3 - fb)/fa).denominator == 1
            at = {a: Rational(fa.numerator, fa.denominator), b: Rational(fb.numerator, fb.denominator)}
            assert found.subs(at) is (true if truth else false), (fa, fb)


def test_membership_of_numbers_decided_by_value() -> None:
    # log(3)/log(2) was undecided in the integers, and log(3) in the image log(2)*k of the integers
    assert contains(log(3)/log(2), Integers) is false
    assert contains(log(8)/log(2), Integers) is true
    assert contains(log(3), _family(log(2), Integer(0))) is false
    assert contains(log(8), _family(log(2), Integer(0))) is true
    # (a float stays undecided, as in SymPy)
    assert not isinstance(contains(Rational(1, 2) + Rational(3, 2), Integers), Ne)


def test_membership_of_polynomial_images() -> None:
    # 4 in ImageSet(Lambda(k, k**2), Integers) was left undecided (SymPy says True)
    squares = image_set(k, k**2, Integers)
    _same_integers(squares, {j*j for j in range(7)})
    assert contains(Rational(1, 4), squares) is false and contains(sqrt(2), squares) is false
    assert contains(I, squares) is false
    shifted = image_set(k, k**2 + 1, Naturals)
    _same_integers(shifted, {j*j + 1 for j in range(1, 7)})
    assert contains(Rational(1, 4), image_set(k, k**2, Rationals)) is true
    assert contains(2 + I, image_set(k, k**3 - k, Complexes)) is true


def test_membership_of_lattices() -> None:
    # Contains(1 + 2*I, ImageSet(Lambda((m, n), m + I*n), Integers, Integers)) was left as it is
    gaussian = image_set((m, n), m + n*I, Integers, Integers)
    for u in range(-3, 4):
        for v in range(-3, 4):
            assert contains(u + v*I, gaussian) is true
            assert contains(u + v*I + Rational(1, 2), gaussian) is false
            assert contains(u + (v + Rational(1, 3))*I, gaussian) is false
    assert contains(pi, gaussian) is false
    skew = image_set((m, n), 2*m + (1 + I)*n + 1, Integers, Integers)
    for u in range(-3, 4):
        for v in range(-3, 4):
            assert contains(2*u + (1 + I)*v + 1, skew) is true
            assert contains(2*u + (1 + I)*v, skew) is false
    found = contains(x, gaussian)
    assert found.subs(x, 2 - 3*I) is true and found.subs(x, Rational(1, 2)) is false


def test_lattices_with_rational_ratios_are_families() -> None:
    # ImageSet(Lambda((m, n), 2*m + 3*n), Integers, Integers) stayed as it is: it is the integers
    assert image_set((m, n), 2*m + 3*n, Integers, Integers) == Integers
    even = image_set((m, n), 6*m + 4*n + 1, Integers, Integers)
    assert isinstance(even, ImageSet) and len(even.variables) == 1
    _same_integers(even, {j for j in range(-30, 31) if j % 2 == 1})
    periods = image_set((m, n), 2*pi*m + 3*pi*n, Integers, Integers)
    for j in range(-5, 6):
        assert contains(pi*j, periods) is true and contains(pi*j + pi/2, periods) is false
    assert contains(6, image_set((m, n), 2*m + 4*n, Integers, Integers)) is true
    assert contains(3, image_set((m, n), 2*m + 4*n, Integers, Integers)) is false


def test_intersection_of_families() -> None:
    # the intersections of two images of the integers were left as they were
    assert intersection(_family(Integer(2), Integer(0)), _family(Integer(3), Integer(0))) == _family(Integer(6), Integer(0))
    assert intersection(_family(Integer(2), Integer(1)), _family(Integer(4), Integer(0))) is EmptySet
    assert intersection(_family(2*pi, Integer(0)), _family(pi, pi/2)) is EmptySet
    assert intersection(_family(2*pi, pi/2), _family(pi, pi/2)) == _family(2*pi, pi/2)
    assert intersection(_family(Rational(1, 2), Integer(0)), Integers) == Integers
    assert intersection(_family(2*pi, Integer(0)), Integers) == finite_set(0)
    found = intersection(_family(Integer(4), Integer(3)), _family(Integer(6), Integer(1)))
    _same_integers(found, {j for j in range(-30, 31) if j % 4 == 3 and j % 6 == 1})
    # an irrational ratio of the steps: at most one common point
    assert intersection(_family(sqrt(2), Integer(0)), _family(Integer(1), Integer(0))) == finite_set(0)
    assert intersection(_family(sqrt(2), Integer(1)), _family(Integer(1), Rational(1, 2))) is EmptySet


def test_intersection_of_families_with_parameters() -> None:
    # SymPy raises KeyError for ImageSet(Lambda(k, a*k), Integers) & ImageSet(Lambda(k, 2*a*k), Integers)
    found = intersection(_family(a, Integer(0)), _family(2*a, Integer(0)))
    assert found == _family(2*a, Integer(0))
    # two families whose offsets differ by a parameter: a condition set on it
    shifted = intersection(_family(a, Integer(0)), _family(a, Integer(1)))
    for va in (Integer(1), Rational(1, 3), Integer(-1), Integer(2), Rational(2, 3)):
        at = shifted.subs(a, va)
        truth = (1/Fraction(va.p, va.q)).denominator == 1
        assert (at == _family(va, Integer(0))) if truth else at is EmptySet, (va, at)
    assert shifted.subs(a, 0) is EmptySet
    # the case where the steps vanish: 2*a*k & (2*a*m + a) is empty for a != 0, {0} at a = 0
    disjoint = intersection(_family(2*a, Integer(0)), _family(2*a, a))
    assert disjoint.subs(a, 1) is EmptySet and disjoint.subs(a, 0) == finite_set(0)
    # a parameter in the denominators of the steps (which never vanish)
    assert intersection(_family(pi/a, Integer(0)), _family(2*pi/a, pi/a)) == _family(2*pi/a, pi/a)


def test_intersection_with_the_natural_numbers_the_reals_and_intervals() -> None:
    # SymPy gives {0} for ImageSet(Lambda(k, 2*k), Integers) & Interval(0, oo)
    half = intersection(_family(Integer(2), Integer(0)), interval(0, oo))
    _same_integers(half, {j for j in range(0, 31, 2)})
    assert half == image_set(k, 2*k, Naturals0)
    below = intersection(_family(pi, Integer(0)), interval(-oo, 1))
    for j in range(-6, 3):
        assert contains(pi*j, below) is (true if j <= 0 else false)
    assert intersection(_family(2*pi, Integer(0)), interval(0, 10)) == finite_set(0, 2*pi)
    assert intersection(_family(Integer(2), Integer(1)), Interval(1, 5, True, False)) == finite_set(3, 5)
    _same_integers(intersection(_family(Integer(2), Integer(0)), Naturals), {j for j in range(2, 31, 2)})
    _same_integers(intersection(_family(Integer(3), Integer(1)), Naturals0), {j for j in range(1, 31, 3)})
    assert intersection(_family(2*pi*I, log(2)), Reals) == finite_set(log(2))
    assert intersection(_family(2*pi*I, log(2) + I), Reals) is EmptySet
    assert intersection(_family(2*pi, Integer(0)), Reals) == _family(2*pi, Integer(0))
    assert intersection(image_set(k, k**2 - 3*k, Integers), interval(-2, 4)) == finite_set(-2, 0, 4)


def test_intersection_of_lattices() -> None:
    gaussian = image_set((m, n), m + n*I, Integers, Integers)
    assert intersection(gaussian, Reals) == Integers
    _same_integers(intersection(image_set((m, n), 2*m + (1 + I)*n, Integers, Integers), Reals),
                   {j for j in range(-30, 31) if j % 2 == 0})
    assert intersection(image_set((m, n), m + 2*n*I + I, Integers, Integers), Reals) is EmptySet


def test_union_of_families() -> None:
    # the unions of images of the integers were left as they were
    assert union(_family(Integer(2), Integer(0)), _family(Integer(2), Integer(1))) == Integers
    assert union(_family(2*pi, Integer(0)), _family(2*pi, pi)) == _family(pi, Integer(0))
    assert union(*[_family(Integer(3), Integer(j)) for j in range(3)]) == Integers
    assert union(_family(Integer(2), Integer(0)), _family(Integer(4), Integer(0))) == _family(Integer(2), Integer(0))
    four = union(*[_family(2*pi, pi/4 + j*pi/2) for j in range(4)])
    assert four == _family(pi/2, pi/4)
    kept = union(_family(2*pi, Integer(0)), _family(2*pi, pi/2))
    assert isinstance(kept, Union)
    assert union(_family(2*a, Integer(0)), _family(2*a, a)) == _family(a, Integer(0))


def test_complement_of_families() -> None:
    # Integers - ImageSet(Lambda(k, 2*k), Integers) was left as it was
    odd = complement(Integers, _family(Integer(2), Integer(0)))
    _same_integers(odd, {j for j in range(-31, 32) if j % 2})
    assert complement(_family(pi, Integer(0)), _family(2*pi, Integer(0))) == _family(2*pi, pi)
    assert complement(_family(2*pi, Integer(0)), _family(2*pi, pi)) == _family(2*pi, Integer(0))
    three = complement(Integers, _family(Integer(3), Integer(1)))
    _same_integers(three, {j for j in range(-30, 31) if j % 3 != 1})
    assert complement(_family(2*pi, Integer(0)), finite_set(1)) == _family(2*pi, Integer(0))
    assert complement(Naturals, finite_set(0, Rational(1, 2))) == Naturals
    assert complement(_family(2*pi, Integer(0)), Integers) == complement(_family(2*pi, Integer(0)), finite_set(0))


def test_subsets_of_families() -> None:
    assert _family(Integer(4), Integer(2)).is_subset(_family(Integer(2), Integer(0))) is True
    assert _family(Integer(2), Integer(0)).is_subset(Integers) is True
    assert Integers.is_subset(_family(Integer(2), Integer(0))) is False
    assert _family(Integer(2), Integer(1)).is_subset(_family(Integer(4), Integer(1))) is False
    assert _family(2*pi, Integer(0)).is_subset(Reals) is True
    assert _family(2*pi*I, Integer(1)).is_subset(Reals) is False
    assert _family(Integer(2), Integer(0)).is_subset(interval(0, oo)) is False
    assert interval(0, 1).is_subset(_family(Rational(1, 2), Integer(0))) is False
    assert _family(a, Integer(0)).is_subset(Integers) is None


def test_named_sets() -> None:
    # Naturals.is_subset(Integers) was None, and their intersection was left as it was
    order = [Naturals, Naturals0, Integers, Rationals, Reals, Complexes]
    for i, s in enumerate(order):
        for j, t in enumerate(order):
            assert s.is_subset(t) is (i <= j), (s, t)
            assert intersection(s, t) == order[min(i, j)]
            assert union(s, t) == order[max(i, j)]
    assert intersection(Complexes, interval(0, 1)) == interval(0, 1)
    assert interval(0, 1).is_subset(Rationals) is False
    # the integers in an interval stay as they are (the counterpart of SymPy's Range)
    assert isinstance(intersection(Integers, interval(0, 5)), Intersection)


def test_condition_sets_with_parameters() -> None:
    # Intersection(ConditionSet(x, x > a, Reals), Interval(-1, 1)) was left as it was (SymPy's rule)
    c = condition_set(x, x > a, Reals)
    found = intersection(c, interval(-1, 1))
    assert isinstance(found, ConditionSet) and found.base_set == interval(-1, 1)
    both = intersection(c, condition_set(x, x < b, interval(0, 5)))
    assert isinstance(both, ConditionSet)
    for va, vb, point, truth in ((0, 2, 1, True), (1, 2, 1, False), (-1, 0, Rational(1, 2), False),
                                 (-1, 6, 5, True), (-1, 6, 6, False)):
        assert _set(both.subs({a: va, b: vb})).contains(point) is (true if truth else false), (va, vb, point)
    assert union(condition_set(x, Eq(a, 0), Complexes), condition_set(x, Ne(a, 0), Complexes)) == Complexes
    left = complement(c, interval(0, 1))
    assert isinstance(left, ConditionSet)
    for va, point, truth in ((-1, Rational(1, 2), False), (-1, 2, True), (3, 2, False), (-5, -2, True)):
        assert _set(left.subs(a, va)).contains(point) is (true if truth else false)
    # a bound unknown which occurs in the other set is renamed
    renamed = intersection(c, interval(0, x))
    assert isinstance(renamed, ConditionSet) and renamed.sym != x
    assert _set(renamed.subs({a: 0, x: 2})).contains(1) is true
    assert _set(renamed.subs({a: 0, x: 2})).contains(3) is false


def test_as_relational_of_a_family() -> None:
    relation = image_set(k, 2*k + 1, Naturals0).as_relational(x)
    for j in range(-4, 10):
        assert relation.subs(x, j) is (true if j >= 1 and j % 2 == 1 else false)


def test_members_of_operations_agree() -> None:
    # a sweep: the results of the operations against the memberships of the points in the operands
    steps = [Integer(1), Integer(2), Integer(3), Rational(3, 2), pi, 2*pi, pi/2, 2*pi*I]
    offsets = [Integer(0), Integer(1), Rational(1, 2), pi/2, I]
    families = [_family(p, q) for p in steps for q in offsets][::3]
    points = [p*Integer(j) + q for p in steps[:4] for q in offsets[:3] for j in (-3, 2)]
    for A in families[:4]:
        for B in families[::4]:
            meet, join, left = intersection(A, B), union(A, B), complement(A, B)
            for point in points:
                u, v = contains(point, A), contains(point, B)
                if not (u in (true, false) and v in (true, false)):
                    continue
                for result, truth in ((meet, u is true and v is true), (join, u is true or v is true),
                                      (left, u is true and v is false)):
                    found = contains(point, result)
                    assert found in (true, false) or isinstance(result, (Intersection, Union, FiniteSet)), (result, point)
                    if found in (true, false):
                        assert (found is true) == truth, (A, B, result, point)


def test_complement_of_families_with_a_step_which_may_vanish() -> None:
    # (a*k + b) - (3*a*k + b) was the two other residues for every a, {b} at a = 0 where both families are {b}
    left = complement(_family(a, b), _family(3*a, b))
    assert left.subs(a, 0) is EmptySet
    at = _set(left.subs({a: 2, b: 1}))
    _same_integers(at, {j for j in range(-30, 31) if j % 2 == 1 and j % 6 != 1})


def test_offsets_which_are_multiples_of_the_step_are_reduced() -> None:
    # the union of (2*pi*k + pi)/a and 2*pi*k/a was pi*k/a + pi/a, the same set written with an offset
    assert union(_family(2*pi/a, pi/a), _family(2*pi/a, Integer(0))) == _family(pi/a, Integer(0))
    assert union(_family(2*a, 3*a), _family(2*a, Integer(0))) == _family(a, Integer(0))
    assert union(_family(2*I, 3*I), _family(2*I, Integer(0))) == _family(I, Integer(0))


def test_union_of_condition_sets_of_memberships_of_one_expression() -> None:
    # two condition sets Mod(x, 2*pi) in (0, pi/4] and in (pi/4, pi/2) unite in the one membership of the union of
    # the intervals (the solvers' periodic answers), not the Or of the two
    from sympy_extras.core import mod
    from sympy_extras.sets import Contains
    e = mod(x, 2*pi)
    found = union(condition_set(x, Contains(e, Interval(0, pi/4, True, False)), Reals),
                  condition_set(x, Contains(e, Interval(pi/4, pi/2, True, True)), Reals))
    assert found == condition_set(x, Contains(e, Interval(0, pi/2, True, True)), Reals)


def test_union_of_condition_sets_on_the_unknown_stays_a_union() -> None:
    # an Or of two conditions on the unknown is no simpler than the union, which the solvers read as pieces (the
    # Or made solve(sin(x) > sqrt(a), x, domain=Reals) give up); cases on the parameters alone are joined
    y = Symbol('y')
    from sympy_extras.core import Tuple
    from sympy_extras.sets import ProductSet
    assert isinstance(union(condition_set(x, x > a, Reals), condition_set(x, x < b, Reals)), Union)
    plane = ProductSet(Reals, Reals)
    pair = union(condition_set(Tuple(x, y), y > 1, plane), condition_set(Tuple(x, y), y < x, plane))
    assert isinstance(pair, Union)
    assert union(condition_set(x, a > 0, Reals), condition_set(x, b > 0, Reals)) == \
        condition_set(x, (a > 0) | (b > 0), Reals)
