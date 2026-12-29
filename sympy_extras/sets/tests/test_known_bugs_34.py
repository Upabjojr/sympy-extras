"""Regression tests of the known bugs, batch 34, in the sets: SymPy's
finite sets of elements of several kinds (``FiniteSet(1, Tuple(1, 2))``)
and of tuples of tuples or of sets are converted to the native finite
sets which batch 33 made (they stayed foreign ``SymPySetNode`` objects),
and back to SymPy's ``FiniteSet``; a ``Contains`` of a tuple is converted
too. Every membership is checked against SymPy's own ``contains``."""
from __future__ import annotations

from random import Random
from typing import Union as TUnion

import sympy

from sympy_extras.core import Integer, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.interop import SymPySetNode, from_sympy, to_sympy
from sympy_extras.sets import Contains, PointSet, Set, Union, finite_set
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
