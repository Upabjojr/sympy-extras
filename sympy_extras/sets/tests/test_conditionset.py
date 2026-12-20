"""Condition sets, images of sets, Cartesian products and finite sets of
points against SymPy's (the oracle): the evaluation of the constructors,
the printing and the conversion both ways."""
from __future__ import annotations

import sympy


from sympy_extras.core import Dummy, I, Integer, Symbol, Tuple, sqrt
from sympy_extras.core.logic import false, true
from sympy_extras.interop import SymPySetNode, from_sympy, to_sympy
from sympy_extras.sets import (ConditionSet, Complexes, EmptySet, ImageSet, Integers, Intersection, PointSet,
    ProductSet, Reals, condition_set, finite_set, image_set, interval, point_set, product_set)

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
sx, sy, sa = sympy.Symbol('x'), sympy.Symbol('y'), sympy.Symbol('a')


def test_condition_set_evaluates_as_sympy() -> None:
    cases = [
        (condition_set(x, x > 0, finite_set(-1, 2, a)), sympy.ConditionSet(sx, sx > 0, sympy.FiniteSet(-1, 2, sa))),
        (condition_set(x, x > 0, finite_set(-1, 2)), sympy.ConditionSet(sx, sx > 0, sympy.FiniteSet(-1, 2))),
        (condition_set(x, a > 0, Reals), sympy.ConditionSet(sx, sa > 0, sympy.S.Reals)),
        (condition_set(x, true, interval(0, 1)), sympy.ConditionSet(sx, sympy.true, sympy.Interval(0, 1))),
        (condition_set(x, x > 0, EmptySet), sympy.ConditionSet(sx, sx > 0, sympy.S.EmptySet)),
        (condition_set(x, x < 1, condition_set(x, x > 0, Reals)),
         sympy.ConditionSet(sx, sx < 1, sympy.ConditionSet(sx, sx > 0, sympy.S.Reals))),
        (condition_set(Tuple(x, y), x < y, product_set(Reals, Reals)),
         sympy.ConditionSet((sx, sy), sx < sy, sympy.ProductSet(sympy.S.Reals, sympy.S.Reals))),
    ]
    for ours, theirs in cases:
        assert str(ours) == str(theirs), (ours, theirs)
        assert to_sympy(ours) == theirs


def test_equations_between_numbers_decided() -> None:
    # ConditionSet(x, Eq(sqrt(x + 3), x), {1/2 + sqrt(13)/2}) stayed (SymPy keeps it): the equation at the
    # element is decided exactly (a minimal polynomial), as an inequation is, and a false one by its value
    from sympy_extras.core.relational import Eq, Ne
    root = Integer(1)/2 + sqrt(13)/2
    assert condition_set(x, Eq(sqrt(x + 3), x), finite_set(root)) == finite_set(root)
    assert condition_set(x, Eq(sqrt(x + 3), x), finite_set(root, Integer(1)/2 - sqrt(13)/2)) == finite_set(root)
    assert condition_set(x, Ne(sqrt(x + 3), x), finite_set(root)) is EmptySet
    assert condition_set(x, Eq(sqrt(x + 3), x), finite_set(root, a)) == condition_set(x, Eq(sqrt(x + 3), x), finite_set(a)) \
        .union(finite_set(root))


def test_condition_set_membership() -> None:
    c = ConditionSet(x, x > 0, interval(-1, 1))
    half = Integer(1)/2
    assert c.contains(half) is true and c.contains(-half) is false and c.contains(Integer(2)) is false
    assert str(c.contains(a)) == str(sympy.ConditionSet(sx, sx > 0, sympy.Interval(-1, 1)).contains(sa))
    assert ConditionSet(Tuple(x, y), x < y, Reals).contains(a) is false
    assert c.free_symbols == set()
    assert ConditionSet(x, x > a, Reals).free_symbols == {a}
    assert ConditionSet(Tuple(x, y), x < y, Reals).symbols == (x, y)


def test_images_products_and_points() -> None:
    n = Dummy('n', integer=True)
    image = image_set(Tuple(n), 2*n, Integers)
    assert isinstance(image, ImageSet) and str(image) == 'ImageSet(Lambda(_n, 2*_n), Integers)'
    assert image_set(Tuple(n), n, Integers) == Integers
    assert image_set(Tuple(n), Integer(3), Integers) == finite_set(3)
    assert image_set(Tuple(n), Tuple(3, 4), Integers) == point_set(Tuple(3, 4))
    # SymPy's signature check: one base set for each variable
    m = Dummy('m', integer=True)
    try:
        image_set(Tuple(n, m), Tuple(n, m), product_set(Integers, Integers))
    except ValueError:
        pass
    else:
        raise AssertionError('the signature does not match the base sets')
    assert product_set(Reals, EmptySet) == EmptySet and isinstance(product_set(Reals, Complexes), ProductSet)
    points = point_set(Tuple(1, 2), Tuple(0, x), Tuple(1, 2))
    assert isinstance(points, PointSet) and len(points) == 2 and str(points) == '{(0, x), (1, 2)}'
    assert point_set() == EmptySet


def test_conversions_round_trip() -> None:
    k, t0 = sympy.Dummy('k', integer=True), sympy.Symbol('t0')
    for theirs in [sympy.ConditionSet(sx, sx > 0, sympy.FiniteSet(-sympy.sqrt(sa), sympy.sqrt(sa))),
                   sympy.ConditionSet((sx, sy), sx < sy, sympy.ProductSet(sympy.S.Reals, sympy.S.Reals)),
                   sympy.ImageSet(sympy.Lambda(k, 2*k*sympy.pi), sympy.S.Integers),
                   sympy.ImageSet(sympy.Lambda(t0, sympy.Tuple(44 - 5*t0, 3*t0 - 22)), sympy.S.Integers),
                   sympy.FiniteSet((1, 2), (sx, 3)), sympy.ProductSet(sympy.S.Reals, sympy.S.Integers),
                   sympy.Range(-3, 4)]:
        ours = from_sympy(theirs)
        assert to_sympy(ours) == theirs, theirs
    assert isinstance(from_sympy(sympy.Range(-3, 4)), SymPySetNode)
    # SymPy's Interval(-oo, oo) equals its Reals, and is not converted to it
    assert type(to_sympy(from_sympy(sympy.Interval(-sympy.oo, sympy.oo)))) is sympy.Interval
    assert to_sympy(from_sympy(sympy.S.Reals)) is sympy.S.Reals


def test_sets_of_complex_numbers_are_ordered() -> None:
    # the bug: the infimum of {-I, I} raised ValueError (Min of numbers
    # which are not comparable), which the key of the order of the sets of
    # an intersection did not catch (SymPy's does)
    found = Intersection(finite_set(-I, I, sqrt(2)), Reals)
    assert len(found.args) == 2


def test_condition_set_substitution_condition_first() -> None:
    # issue #25: a parameter value which makes the condition false gives
    # the empty set, also when it makes the base set invalid (SymPy raises
    # ValueError: Non-real intervals are not supported)
    u = condition_set(x, a >= 0, interval(-sqrt(a), sqrt(a)))
    assert u.subs(a, -1) == EmptySet
    assert u._xreplace_evaluated({a: Integer(-1)}) == EmptySet
    assert u.subs(a, 4) == interval(-2, 2)
    b = Symbol('b')
    c = condition_set(x, (b >= -2) & (b < 2), finite_set(2))
    assert c.subs(b, 1) == finite_set(2) and c.subs(b, 3) == EmptySet
    # the bound symbol is not replaced by a value
    assert u.subs(x, 3) == u


def test_union_of_an_open_interval_with_a_finite_set_with_a_symbol() -> None:
    # sympy/sympy#31017 C4 (issue #25): SymPy's Union(Interval.open(-1, 1), FiniteSet(x, 1)) raises
    # TypeError "did not evaluate to a bool: Eq(x, -1)", asking whether the symbol is the open end;
    # the end which is an element closes the interval, the symbol stays an element
    from sympy_extras.core import Rational
    from sympy_extras.core.relational import Eq
    from sympy_extras.sets import union
    u = union(interval(-1, 1, True, True), finite_set(x, 1))
    assert u == union(finite_set(x), interval(-1, 1, True, False))
    assert u.contains(Integer(1)) == true and u.contains(Rational(1, 2)) == true
    assert u.contains(Integer(-1)) == Eq(x, Integer(-1)) and u.contains(Integer(3)) == Eq(x, Integer(3))
    assert u.subs(x, 0) == interval(-1, 1, True, False)
    both = union(union(interval(-1, 1, True, True), finite_set(x, Rational(1, 2), -1)),
                 union(finite_set(1), interval(0, 2)))
    assert both == union(finite_set(x), interval(-1, 2))


def test_a_condition_between_numbers_which_are_not_real_is_no_error() -> None:
    # ((a >= 0) & (b < -sqrt(a))).subs(a, -1) raised TypeError('invalid comparison of non-real -I'): the
    # conditions of the cylindrical cases of solve(..., cases=True) could not be substituted outside
    # their cylinder. A false member decides a conjunction (a true one a disjunction) whatever the others
    from sympy_extras.core.basic import Basic, NonRealComparison
    from sympy_extras.core.logic import and_, or_
    from sympy.testing.pytest import raises
    b = Symbol('b')
    rules: list[dict[Basic, Basic]] = [{a: Integer(-1)}, {a: Integer(-1), b: Integer(0)}]
    for guarded in (and_(a >= 0, b < -sqrt(a)), and_(b < -sqrt(a), a >= 0), and_(a >= 0, b < sqrt(a), b >= -sqrt(a))):
        assert guarded.subs(a, -1) is false
        assert guarded.subs({a: Integer(-1), b: Integer(0)}) is false
        assert guarded._xreplace_evaluated(rules[0]) is false
    assert or_(a < 0, b < -sqrt(a)).subs(a, -1) is true
    assert and_(a >= 0, b < -sqrt(a)).subs({a: Integer(4), b: Integer(-3)}) is true
    # (the relation alone is the error of SymPy still)
    raises(NonRealComparison, lambda: (b < -sqrt(a)).subs(a, -1))
    raises(TypeError, lambda: and_(b > 0, b < -sqrt(a)).subs(a, -1))
    # a set whose condition is such a relation is empty there: no number satisfies it
    for values in rules:
        assert condition_set(x, b < -sqrt(a), finite_set(-sqrt(a), sqrt(a))).subs(values) == EmptySet
        assert condition_set(x, b < -sqrt(a), finite_set(-sqrt(a), sqrt(a)))._xreplace_evaluated(values) == EmptySet
    assert condition_set(x, b < -sqrt(a), Reals).subs({a: Integer(4), b: Integer(-3)}) == Reals


def test_an_element_at_which_a_relation_is_not_real_is_dropped() -> None:
    # ConditionSet(x, asin(x) <= 1/2, {-3*pi/4}) raised NonRealComparison (asin(-3*pi/4) is not real):
    # solve((asin(x) <= 1/2) & Eq(tan(x), 1), x, domain=Interval(-6, 6)) failed with it
    from sympy_extras.core import Eq, Rational, pi
    from sympy_extras.functions import asin, tan
    from sympy_extras.assumptions.solve import solve
    assert condition_set(x, asin(x) <= Rational(1, 2), finite_set(-3*pi/4, Rational(1, 4))) == finite_set(
        Rational(1, 4))
    found = solve((asin(x) <= Rational(1, 2)) & Eq(tan(x), 1), x, domain=interval(-6, 6))
    assert found.contains(-3*pi/4) == False and found.contains(pi/4) == False


def test_nested_conditions_which_contradict_each_other() -> None:
    # ConditionSet(x, Eq(c, 0), ConditionSet(x, Ne(c, 0), {1})) was
    # ConditionSet(x, False, {1}) (the conditions joined into False after
    # the test of the constructor): it is the empty set
    from sympy_extras.core import Eq, Ne
    from sympy_extras.sets.conditionset import condition_set
    from sympy_extras.sets.sets import finite_set
    x, c = Symbol('x'), Symbol('c')
    assert condition_set(x, Eq(c, 0), condition_set(x, Ne(c, 0), finite_set(Integer(1)))) == EmptySet
