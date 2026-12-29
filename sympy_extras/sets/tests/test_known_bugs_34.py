"""Regression tests of the known bugs, batch 34, in the sets: SymPy's
finite sets of elements of several kinds (``FiniteSet(1, Tuple(1, 2))``)
and of tuples of tuples or of sets are converted to the native finite
sets which batch 33 made (they stayed foreign ``SymPySetNode`` objects),
and back to SymPy's ``FiniteSet``; a ``Contains`` of a tuple is converted
too. Every membership is checked against SymPy's own ``contains``. And
the functions and the methods of the sets take a Python tuple as a point
and a Python set as the finite set of its elements, as SymPy does; the
answers are compared with SymPy's and with Python's set operations."""
from __future__ import annotations

from random import Random
from typing import Union as TUnion

import sympy
from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy_extras.core import Eq, Integer, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import false, true
from sympy_extras.interop import SymPySetNode, from_sympy, to_sympy
from sympy_extras.sets import (Contains, PointSet, Reals, Set, Union, complement, condition_set, contains,
                               finite_set, image_set, intersection, interval, point_set, product_set, set_of_sets,
                               union)
from sympy_extras.sets.sets import SetOfSets

ST = sympy.Tuple


def _native(e: sympy.Basic) -> Set:
    converted = from_sympy(e)
    assert isinstance(converted, Set) and not isinstance(converted, SymPySetNode), (e, converted)
    return converted


def _same_members(native: Set, foreign: sympy.Set, candidates: list[sympy.Basic]) -> None:
    """Every candidate is an element of both sets or of neither."""
    for c in candidates:
        expected = foreign.contains(c)
        found = native.contains(_element(from_sympy(c)))
        assert expected in (sympy.true, sympy.false), (foreign, c)
        assert (found is true) == (expected is sympy.true), (native, c, found)


def _element(b: Basic) -> TUnion[Expr, Tuple, Set]:
    assert isinstance(b, (Integer, Tuple, Set)), b
    return b


def test_mixed_finite_sets_are_native() -> None:
    # from_sympy(FiniteSet(1, Tuple(1, 2))) was a foreign SymPySetNode: the native union of a set of each kind
    mixed = sympy.FiniteSet(1, ST(1, 2))
    native = _native(mixed)
    assert native == finite_set(1, (1, 2))
    assert isinstance(native, Union)
    candidates: list[sympy.Basic] = [sympy.Integer(1), sympy.Integer(2), ST(1, 2), ST(2, 1), ST(1, 2, 3),
                                     sympy.FiniteSet(1)]
    _same_members(native, mixed, candidates)
    three = sympy.FiniteSet(1, sympy.FiniteSet(3), ST(1, 2))
    native_three = _native(three)
    assert native_three == finite_set(1, finite_set(3), (1, 2))
    _same_members(native_three, three, candidates + [sympy.FiniteSet(3), sympy.Integer(3)])


def test_tuples_of_tuples_and_of_sets_are_native() -> None:
    # (a tuple with a tuple or a set as a coordinate stayed foreign: only tuples of expressions were converted)
    nested = sympy.FiniteSet(ST(1, ST(2, 3)), ST(4, 5))
    native = _native(nested)
    assert isinstance(native, PointSet) and native == finite_set(Tuple(1, Tuple(2, 3)), (4, 5))
    _same_members(native, nested, [ST(1, ST(2, 3)), ST(1, ST(3, 2)), ST(4, 5), ST(1, 2)])
    of_sets = sympy.FiniteSet(ST(1, sympy.FiniteSet(2)))
    assert isinstance(_native(of_sets), PointSet)
    sets_and_numbers = _native(sympy.FiniteSet(sympy.Interval(0, 1), 1))
    assert isinstance(sets_and_numbers, Union)
    assert any(isinstance(s, SetOfSets) for s in sets_and_numbers.sets)


def test_mixed_finite_sets_back_to_sympy() -> None:
    # to_sympy(finite_set(1, (1, 2)), evaluate=False) was Union({1}, {(1, 2)}): SymPy's FiniteSet(1, (1, 2))
    native = finite_set(1, (1, 2), finite_set(3))
    expected = sympy.FiniteSet(1, ST(1, 2), sympy.FiniteSet(3))
    for evaluate in (True, False):
        converted = to_sympy(native, evaluate=evaluate)
        assert isinstance(converted, sympy.FiniteSet) and set(converted.args) == set(expected.args), converted
    assert to_sympy(native) == expected
    assert from_sympy(to_sympy(native)) == native
    # a union of two finite sets of the same kind is no FiniteSet of several kinds: it stays a union unevaluated
    two = Union(finite_set(1), finite_set(2))
    assert isinstance(to_sympy(two, evaluate=False), sympy.Union)


def test_random_mixed_finite_sets_round_trip() -> None:
    # random finite sets of numbers, points and sets: the native set has the same members as SymPy's and converts
    # back to it
    rng = Random(34)
    pool: list[sympy.Basic] = [sympy.Integer(k) for k in range(3)] + [ST(a, b) for a in range(2) for b in range(2)] \
        + [sympy.FiniteSet(k) for k in range(2)] + [ST(0, ST(0, 1)), ST(1, sympy.FiniteSet(0))]
    for _ in range(40):
        chosen = rng.sample(pool, rng.randint(1, 5))
        foreign = sympy.FiniteSet(*chosen)
        native = _native(foreign)
        _same_members(native, foreign, pool)
        fresh = finite_set(*[_element(from_sympy(c)) for c in chosen])
        assert native == fresh, (foreign, native, fresh)
        back = to_sympy(fresh)
        assert isinstance(back, sympy.FiniteSet) and set(back.args) == set(foreign.args), (foreign, back)


def test_contains_of_a_tuple_is_native() -> None:
    # sympy.Contains(Tuple(1, 2), S) was a foreign SymPyBooleanNode: the native Contains takes a tuple
    s = sympy.FiniteSet(ST(1, 2), ST(3, 4))
    for point, holds in ((ST(1, 2), True), (ST(1, 3), False)):
        converted = from_sympy(sympy.Contains(point, s, evaluate=False))
        assert isinstance(converted, Contains), converted
        assert (converted.doit() is true) == holds
        assert to_sympy(converted).doit() == sympy.Contains(point, s)
    symbolic = from_sympy(sympy.Contains(ST(sympy.Symbol('x'), 2), s, evaluate=False))
    assert isinstance(symbolic, Contains)
    assert symbolic.args[0] == Tuple(Symbol('x'), 2)


# ---------------------------------------------------------------------------
# SymPy's other spellings: a Python tuple is a point, a Python set or frozenset the finite set of its elements
# (SymPy's sympify converts them); the functions and the methods of Set raised TypeError or AttributeError


def _sympy_agrees(native: Basic, foreign: sympy.Basic) -> None:
    converted = to_sympy(native)
    assert converted == foreign, (native, converted, foreign)


def test_python_tuples_are_points() -> None:
    # finite_set((1, 2)).contains((1, 2)), contains((1, 2), ...) and (Reals x Reals).contains((1, 2)) raised
    # TypeError (an expression is expected), point_set((1, 2)) dropped the Python tuple
    A = finite_set((1, 2), (3, 4))
    SA = sympy.FiniteSet((1, 2), (3, 4))
    for p, holds in (((1, 2), True), ((3, 4), True), ((1, 3), False), ((1, 2, 3), False)):
        assert (A.contains(p) is true) == holds and (contains(p, A) is true) == holds
        _sympy_agrees(A.contains(p), SA.contains(p))
    plane = product_set(Reals, Reals)
    assert plane.contains((1, 2)) is true and interval(0, 1).contains((1, 2)) is false
    _sympy_agrees(plane.contains((1, 2)), (sympy.S.Reals**2).contains((1, 2)))
    assert point_set((1, 2), (1, 2), (0, 1)) == point_set(Tuple(0, 1), Tuple(1, 2))
    # the unknowns of a condition set: each point checked by substitution
    x, y = Symbol('x'), Symbol('y')
    found = condition_set((x, y), Eq(x, y), finite_set((1, 1), (1, 2), (3, 3)))
    assert found == point_set(Tuple(1, 1), Tuple(3, 3))
    assert condition_set((x, y), Eq(x, y), plane) == condition_set(Tuple(x, y), Eq(x, y), plane)
    # the variables and the image of an image set, as SymPy's Lambda takes them
    assert image_set(x, x**2, interval(0, 2)) == interval(0, 4)
    _sympy_agrees(image_set(x, x**2, interval(0, 2)), sympy.imageset(sympy.Symbol('x'), sympy.Symbol('x')**2,
                                                                       sympy.Interval(0, 2)))
    assert image_set((x, y), x + y, Reals, Reals) == image_set(Tuple(x, y), x + y, Reals, Reals)
    image = image_set((x,), (x, 2*x), finite_set(1))
    assert image == image_set(Tuple(x), Tuple(x, 2*x), finite_set(1))
    X = sympy.Symbol('x')
    _sympy_agrees(image, sympy.ImageSet(sympy.Lambda(X, ST(X, 2*X)), sympy.FiniteSet(1)))


def test_python_sets_are_finite_sets() -> None:
    # union({1, 2}, Interval(0, 1)) raised TypeError (Input args to Union must be Sets), complement and
    # condition_set AttributeError, product_set and image_set TypeError (unhashable type: 'set')
    x = Symbol('x')
    I01 = interval(0, 1)
    SI01 = sympy.Interval(0, 1)
    pairs: list[tuple[Set, sympy.Basic]] = [
        (union({1, 2}, I01), sympy.Union({1, 2}, SI01)),
        (intersection({1, 2}, I01), sympy.Intersection({1, 2}, SI01)),
        (complement({1, 2}, I01), sympy.Complement({1, 2}, SI01)),
        (complement(I01, {1}), sympy.Complement(SI01, {1})),
        (product_set({1, 2}, {3}), sympy.ProductSet({1, 2}, {3})),
        (I01.union({2}), SI01.union({2})), (I01.intersect({1, 2}), SI01.intersect({1, 2})),
        (I01.complement({1, 2}), SI01.complement({1, 2})),
        (I01 | {2}, SI01 | {2}), (I01 & {1, 2}, SI01 & {1, 2}), (I01 - {1}, SI01 - {1}),
        (condition_set(x, Eq(x**2, 1), {1, 2}), sympy.FiniteSet(1)),
        (image_set(x, x**2, {1, 2, -2}), sympy.ImageSet(sympy.Lambda(sympy.Symbol('x'), sympy.Symbol('x')**2),
                                                         {1, 2, -2})),
        (union({(1, 2)}, finite_set((3, 4))), sympy.FiniteSet((1, 2), (3, 4))),
        (finite_set(frozenset({1, 2}), 3), sympy.FiniteSet(sympy.FiniteSet(1, 2), 3)),
        (set_of_sets(frozenset({1}), finite_set(2)), sympy.FiniteSet(sympy.FiniteSet(1), sympy.FiniteSet(2))),
    ]
    for native, foreign in pairs:
        _sympy_agrees(native, foreign)
    assert contains(1, {1, 2}) is true and contains(3, {1, 2}) is false
    assert finite_set(finite_set(1)).contains({1}) is true
    # a list is no set, in SymPy either
    raises(TypeError, lambda: untyped(union)([1, 2], I01))


def test_python_sets_against_python_set_operations() -> None:
    # random Python sets of integers: union, intersection and complement as Python computes them
    rng = Random(3434)
    for _ in range(40):
        a = set(rng.sample(range(6), rng.randint(0, 5)))
        b = frozenset(rng.sample(range(6), rng.randint(0, 5)))
        assert union(a, b) == finite_set(*(a | b))
        assert intersection(a, finite_set(*b)) == finite_set(*(a & b))
        assert complement(a, b) == finite_set(*(a - b))
        assert finite_set(*a) - b == finite_set(*(a - b))
