"""The findings of group C of sympy/sympy#32183 (images of sets, condition
sets) on the native sets: substitutions of the bound variables of
``ImageSet`` and ``ConditionSet`` (TI7), images of empty sets (TI5), an
undefined function as the unknown of a condition set (TI15) and finite
base sets with elements which are not real (TI16)."""
from __future__ import annotations

from sympy.testing.pytest import raises

from sympy_extras.core import Derivative, Expr, Function, I, Integer, Rational, Symbol, Tuple, false, true
from sympy_extras.sets import (Complexes, ConditionSet, EmptySet, ImageSet, Integers, Naturals, Reals, Set,
    condition_set, finite_set, image_set, interval)

x, y, n, m = Symbol('x'), Symbol('y'), Symbol('n'), Symbol('m')


def _subs(s: Set, old: Expr, new: Expr) -> Set:
    value = s.subs(old, new)
    assert isinstance(value, Set)
    return value


def test_image_set_substitution_keeps_the_bound_variable() -> None:
    squares = image_set(n, n**2, Naturals)
    # TI7: the bound n was replaced by 10, which made {n**2 : n in Naturals} the set {100}
    assert _subs(squares, n, Integer(10)) == squares
    # TI7: the outer set of the issue at n = 10 was {y + 10 : y in {100}}, the inner set having lost its variable
    outer = image_set(y, y + n, squares)
    assert outer.free_symbols == {n}
    assert _subs(outer, n, Integer(10)) == image_set(y, y + 10, squares)
    # a value of the bound variable raised TypeError (the variables of an ImageSet are symbols, got (3,))
    assert _subs(outer, y, Integer(3)) == outer
    # TI7: renaming n to the free y captured it: {n*y} became the set of the squares {y**2}
    assert _subs(image_set(n, n*y, Naturals), n, y) == image_set(n, n*y, Naturals)
    # TI7: a bound variable which also occurs, free, in the base set: only that occurrence is replaced (the
    # result was {2}, the image of the point n = 1); t**2 + t maps [0, 1] onto [0, 2]
    assert _subs(image_set(n, n**2 + n, interval(0, n)), n, Integer(1)) == interval(0, 2)
    # an expression of the bound variable is not replaced either (n**2 + y was y + z)
    z = Symbol('z')
    assert _subs(image_set(n, n**2 + y, Naturals), n**2, z) == image_set(n, n**2 + y, Naturals)
    # a fresh symbol renames the variable, and replaces its free occurrences in the base set
    renamed = _subs(image_set(n, n**2 + n, interval(0, n)), n, m)
    assert isinstance(renamed, ImageSet) and renamed.variables == (m,) and renamed.base_sets == (interval(0, m),)
    # the free symbols are still substituted
    assert _subs(image_set(n, n**2 + y, Naturals), y, Integer(1)) == image_set(n, n**2 + 1, Naturals)


def test_condition_set_substitution_keeps_the_bound_unknown() -> None:
    c = condition_set(x, x < y, Reals)
    # TI7: renaming x to the free y captured it: the set {x < y} became ConditionSet(y, y < y, Reals)
    d = _subs(c, x, y)
    assert d == c
    assert d.contains(0).subs(y, 1) is true and d.contains(2).subs(y, 1) is false
    # TI7: the free n of the base set was not replaced when the bound n was given a value
    e = _subs(condition_set(n, n > 0, interval(-1, n)), n, Integer(1))
    members = [e.contains(p) for p in (Rational(-1, 2), Integer(0), Rational(1, 2), Integer(1), Rational(3, 2))]
    assert members == [false, false, true, true, false]
    # a fresh symbol renames the unknown
    assert _subs(c, x, m) == condition_set(m, m < y, Reals)


def test_image_of_an_empty_set() -> None:
    # TI5: in SymPy 3 is in ImageSet(Lambda((x, y), x), Integers, EmptySet); here it was undecided
    assert ImageSet(Tuple(x, y), x, Integers, EmptySet).contains(3) is false
    assert ImageSet(Tuple(x, y), Tuple(x, Integer(1)), Integers, EmptySet).contains(Tuple(3, 1)) is false
    assert ImageSet(Tuple(x, y), x, Integers, EmptySet).is_empty is True
    assert image_set((x, y), x, finite_set(3), EmptySet) is EmptySet
    assert image_set(x, x**2, EmptySet) is EmptySet


def test_undefined_function_as_the_unknown() -> None:
    f = Function('f')
    # TI15: the unknown f(x) raised TypeError (SymPy builds the set, and its contains and as_relational raise)
    c = condition_set(f(x), f(x) < 1, Reals)
    assert c.contains(0) is true and c.contains(2) is false and c.contains(I) is false
    assert isinstance(c, ConditionSet) and c.as_relational(Integer(0)) is true
    assert condition_set(f(x), f(x) < 1, finite_set(0, 2)) == finite_set(0)
    # the argument x of f(x) may occur free in the condition
    d = condition_set(f(x), f(x) < x, Reals)
    assert d.free_symbols == {x}
    assert d.contains(1).subs(x, 2) is true and d.contains(3).subs(x, 2) is false
    raises(TypeError, lambda: condition_set(f(x), Derivative(f(x), x) < 1, Reals))


def test_finite_base_with_an_element_which_is_not_real() -> None:
    # TI16 (SymPy raises TypeError): an inequality does not hold at I, as for the contains of the same set
    assert _subs(condition_set(x, x < 2, finite_set(1, 3, y)), y, I) == finite_set(1)
    assert condition_set(x, x < 2, finite_set(1, 3, I)) == finite_set(1)
    assert condition_set(x, x < 2, Complexes).contains(I) is false
