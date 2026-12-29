"""Regression tests of the known bugs, batch 33, in the sets
(Upabjojr/sympy-extras#75): finite sets of tuples are built by
``finite_set`` (``FiniteSet(Tuple(1, 2))`` raised a bare ``TypeError``, so
that the power set of ``{(1, 2), (3, 4)}`` could not be built from SymPy's
spelling), and a tuple is an element of a set: membership, union,
intersection, complement and products of sets of points, every answer
checked against Python's sets of tuples by brute force."""
from __future__ import annotations

from itertools import product
from random import Random

from sympy_extras._testing import untyped
from sympy_extras.core import Integer, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.sets import (Complement, ConditionSet, Contains, FiniteSet, Intersection, PointSet, PowerSet,
                               ProductSet, Reals, Set, complement, finite_set, intersection, interval, point_set,
                               product_set, union)
from sympy_extras.sets.fancysets import Integers
from sympy.testing.pytest import raises

x, y = Symbol('x'), Symbol('y')
r = Symbol('r', real=True)

Point = tuple[int, int]


def _point(p: Point) -> Tuple:
    return Tuple(Integer(p[0]), Integer(p[1]))


def _points(ps: set[Point]) -> Set:
    return finite_set(*[_point(p) for p in sorted(ps)])


def _grid(n: int) -> list[Point]:
    return [(u, v) for u in range(n) for v in range(n)]


def _as_python(s: Set) -> set[Point]:
    """The points of a finite set of points (empty for EmptySet)."""
    found: set[Point] = set()
    for a in s.args:
        assert isinstance(a, Tuple), s
        u, v = a.args
        assert isinstance(u, Integer) and isinstance(v, Integer), s
        found.add((u.p, v.p))
    return found


def test_finite_sets_of_tuples_are_built() -> None:
    # FiniteSet((1, 2), (3, 4)), SymPy's spelling, raised "an expression is
    # expected, got (1, 2)": finite_set builds the set of points, and the
    # class FiniteSet (of expressions) names it in its TypeError
    A = finite_set((1, 2), (3, 4))
    assert isinstance(A, PointSet) and A == point_set(_point((1, 2)), _point((3, 4))) and len(A) == 2
    assert finite_set(Tuple(1, 2), (1, 2)) == point_set(_point((1, 2)))
    assert 'finite_set' in str(raises(TypeError, lambda: untyped(FiniteSet)(Tuple(1, 2))).value)
    # elements of several kinds: the union of a finite set of each kind
    mixed = finite_set(1, (1, 2), finite_set(3))
    for element, expected in ((Integer(1), true), (_point((1, 2)), true), (finite_set(3), true),
                              (Integer(2), false), (_point((2, 1)), false), (finite_set(1), false)):
        assert mixed.contains(element) is expected, element


def test_power_set_of_points() -> None:
    # PowerSet(FiniteSet((1, 2), (3, 4))) could not be built; its
    # membership is decided only where it is decidable (a symbol may stand
    # for a point: SymPy leaves {x} undecided too)
    A = finite_set((1, 2), (3, 4))
    p = PowerSet(A)
    assert p.contains(finite_set(x)) == Contains(finite_set(x), p)
    assert p.contains(finite_set((x, 2))) == Contains(finite_set((x, 2)), p)
    assert p.contains(finite_set((1, 2))) is true and p.contains(A) is true
    assert p.contains(finite_set((1, 5))) is false and p.contains(finite_set(1)) is false
    assert p.contains(finite_set(r)) is false  # a real symbol is no point
    assert p.contains(_point((1, 2))) is false  # a tuple is no set
    assert len(list(p)) == 4 and all(p.contains(s) is true for s in p)


def test_membership_of_tuples() -> None:
    # A.contains(Tuple(1, 2)) raised TypeError for every set
    A = finite_set((1, 2), (3, 4))
    assert A.contains(_point((1, 2))) is true and A.contains(_point((1, 5))) is false
    assert A.contains(Tuple(1, 2, 3)) is false
    for s in (interval(0, 5), Reals, Integers, finite_set(1, 2), finite_set(r)):
        assert s.contains(_point((1, 2))) is false, s
    # a symbol in a finite set may stand for a tuple (SymPy: Eq(x, (1, 2)))
    assert finite_set(x).contains(_point((1, 2))) == Contains(_point((1, 2)), finite_set(x))
    assert Contains(_point((1, 2)), Reals).doit() is false
    # the condition of a point with a symbol holds exactly at the points of
    # A, checked at every integer pair of a grid
    condition = A.contains(Tuple(x, y))
    assert isinstance(condition, Boolean)
    for u, v in _grid(6):
        at = condition.subs({x: Integer(u), y: Integer(v)})
        assert (at is true) == ((u, v) in {(1, 2), (3, 4)}) and at in (true, false), (u, v, at)


def test_operations_on_finite_sets_of_points_by_brute_force() -> None:
    # A | B, A & B and A - B of two sets of points stayed unevaluated
    rng = Random(33)
    for _ in range(40):
        a = {(rng.randint(0, 3), rng.randint(0, 3)) for _ in range(rng.randint(1, 5))}
        b = {(rng.randint(0, 3), rng.randint(0, 3)) for _ in range(rng.randint(1, 5))}
        A, B = _points(a), _points(b)
        assert _as_python(union(A, B)) == a | b
        assert _as_python(intersection(A, B)) == a & b
        assert _as_python(complement(A, B)) == a - b
        assert A.is_subset(B) is (a <= b)
        for q in _grid(4):
            assert A.contains(_point(q)) is (true if q in a else false)
            assert union(A, B).contains(_point(q)) is (true if q in a | b else false)


def test_products_of_sets() -> None:
    # a tuple in a product of sets raised TypeError; the product of finite
    # sets was not iterable
    P = product_set(finite_set(1, 3), finite_set(2, 4))
    pairs = set(product((1, 3), (2, 4)))
    assert isinstance(P, ProductSet) and len(P) == 4 and {(int(str(t.args[0])), int(str(t.args[1]))) for t in P} == pairs
    for q in _grid(5):
        assert P.contains(_point(q)) is (true if q in pairs else false), q
    assert P.contains(Tuple(1, 2, 3)) is false
    assert product_set(interval(0, 1), Reals).contains(Tuple(Integer(1)/2, Integer(7))) is true
    # P & A, A - P, A | P, the subsets (SymPy's answers)
    A = finite_set((1, 2), (3, 4))
    assert intersection(P, A) == A and complement(A, P) == finite_set() and union(P, A) == P
    assert A.is_subset(P) is True and finite_set((1, 5)).is_subset(P) is False
    assert intersection(P, finite_set((3, 4), (5, 6))) == finite_set((3, 4))
    # the product of the intersections (SymPy's rule), checked by brute force
    Q = product_set(finite_set(1, 3), interval(0, 5))
    R = product_set(interval(2, 4), finite_set(2, 7))
    both = intersection(Q, R)
    assert both == product_set(finite_set(3), finite_set(2))
    for q in _grid(8):
        expected = Q.contains(_point(q)) is true and R.contains(_point(q)) is true
        assert both.contains(_point(q)) is (true if expected else false), q
    assert P.is_subset(product_set(interval(0, 3), interval(2, 4))) is True
    assert P.is_subset(product_set(interval(0, 3), interval(3, 4))) is False
    assert intersection(P, product_set(finite_set(1), finite_set(2), finite_set(3))) == finite_set()


def test_condition_sets_of_points() -> None:
    P = product_set(finite_set(1, 3), finite_set(2, 4))
    below = ConditionSet(Tuple(x, y), x < y, P)
    for q in _grid(5):
        expected = q in set(product((1, 3), (2, 4))) and q[0] < q[1]
        assert below.contains(_point(q)) is (true if expected else false), q
    # a set of numbers given by a condition has no tuple as an element
    assert ConditionSet(x, x > 0, Reals).contains(_point((1, 2))) is false
    assert ConditionSet(Tuple(x, y), x < y, P).contains(Tuple(1, 2, 3)) is false


def test_unions_and_complements_with_symbols_stay_open() -> None:
    A = finite_set((1, 2), (3, 4))
    # (x, 2) may be (1, 2): nothing is decided wrongly, (3, 4) is surely kept
    assert complement(A, finite_set((x, 2))) == union(Complement(finite_set((1, 2)), finite_set((x, 2))),
                                                      finite_set((3, 4)))
    found = intersection(A, finite_set((x, 2)))
    assert isinstance(found, Intersection) and found.has(_point((1, 2))) and not found.has(_point((3, 4)))
    s: Basic = union(A, finite_set((x, y)))
    assert isinstance(s, PointSet) and len(s) == 3
