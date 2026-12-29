"""Regression tests of the known bugs, batch 30, in the sets: a symbol (or
an undefined function applied) may stand for a tuple, so that it is no
element of a set of points only when its assumptions make it a number."""
from __future__ import annotations

from sympy_extras.core import Function, Symbol, Tuple
from sympy_extras.core.logic import false
from sympy_extras.sets import (Complement, Contains, Intersection, PowerSet, Reals, condition_set, complement,
    finite_set, intersection, point_set, product_set, union)

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
t = Symbol('t', real=True)
f = Function('f')
P = point_set(Tuple(1, 2), Tuple(3, 4))


def test_a_symbol_may_be_a_point() -> None:
    # {x} was no element of the power set of {(1, 2), (3, 4)} (False):
    # x = (1, 2) makes it one; SymPy leaves it undecided
    assert PowerSet(P).contains(finite_set(x)) == Contains(finite_set(x), PowerSet(P))
    assert P.contains(x) == Contains(x, P) and P.contains(f(x)) == Contains(f(x), P)
    assert finite_set(x).is_subset(P) is None and point_set(Tuple(1, 2)).is_subset(finite_set(x)) is None
    # (an expression which is no symbol, a set, a real symbol are no points)
    assert P.contains(x + 1) is false and P.contains(finite_set(1)) is false and P.contains(t) is false
    assert PowerSet(P).contains(finite_set(x + 1)) is false
    assert point_set(Tuple(1, 2)).is_subset(finite_set(1)) is False


def test_set_operations_with_a_symbol_and_points() -> None:
    # the intersection of {(1, 2), (3, 4)} and {x} was EmptySet, {x} - {(1,
    # 2), (3, 4)} was {x}
    assert isinstance(intersection(P, finite_set(x)), Intersection)
    assert complement(finite_set(x), P) == Complement(finite_set(x), P)
    assert intersection(P, finite_set(1)) == intersection(P, finite_set(t))
    assert complement(finite_set(x, 1), P) == union(finite_set(1), Complement(finite_set(x), P))


def test_condition_set_of_points_and_a_symbol() -> None:
    # a symbol was no element of a set of points given by a condition
    # (SymPy says False too, though its Eq of a tuple and a symbol is
    # undecided)
    c = condition_set(Tuple(x, y), x > y, product_set(Reals, Reals))
    assert c.contains(z) == Contains(z, c) and c.contains(z + 1) is false
    # (a condition on points of a set of numbers has none)
    assert condition_set(Tuple(x, y), x > y, Reals).contains(z) is false
