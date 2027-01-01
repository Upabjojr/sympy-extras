"""The findings of sympy/sympy#32183, group B (``Range``, the number sets,
``ComplexRegion``: TF1-TF13), on the native sets and on SymPy's ``Range``
and ``ComplexRegion`` converted by ``from_sympy`` (a ``SymPySetNode``,
the only counterpart of those classes here). Every answer is checked
against a predicate written from the definition of the set (Python's
``range`` and fractions), not against the code under test."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import sympy

from sympy_extras.core import Expr, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.logic import false, true
from sympy_extras.interop import SymPySetNode, from_sympy
from sympy_extras.sets import (Complexes, Integers, Intersection, Interval, Naturals, Naturals0, Reals, Set,
                               complement, finite_set, intersection, interval, union)

Predicate = Callable[[Fraction], bool]
HALVES: list[Fraction] = [Fraction(k, 2) for k in range(-24, 25)]


def _wrapped(s: sympy.Basic) -> Set:
    converted = from_sympy(s)
    assert isinstance(converted, SymPySetNode), (s, converted)
    return converted


def _set(s: sympy.Basic) -> Set:
    converted = from_sympy(s)
    assert isinstance(converted, Set), (s, converted)
    return converted


def _number(v: Fraction) -> Expr:
    return Rational(v.numerator, v.denominator)


def _check_members(s: Set, member: Predicate) -> None:
    """No sample point has a decided membership which contradicts the
    definition."""
    for v in HALVES:
        found = s.contains(_number(v))
        assert not (found is true and not member(v)), (s, v)
        assert not (found is false and member(v)), (s, v)


def test_tf6_fuzzy_properties_of_a_symbolic_range_are_undecided() -> None:
    # TF6: SymPy's Range(x, y).is_finite_set raises ValueError('Invalid method for symbolic Range'), which the
    # wrapper passed on, and is_subset and the is_finite_set of a union with it raised as well
    x, y = sympy.Symbol('x'), sympy.Symbol('y')
    n = sympy.Symbol('n', integer=True)
    for r in (sympy.Range(x, y), sympy.Range(n, x)):
        wrapped = _wrapped(r)
        assert wrapped.is_finite_set is None
        assert wrapped.is_empty is None
        assert wrapped.is_subset(Integers) is None
        assert wrapped.is_subset(_wrapped(sympy.Range(n, n + 3))) is None
        assert wrapped.is_proper_subset(Reals) is None
        assert union(wrapped, finite_set(1)).is_finite_set is None
        assert isinstance(intersection(Complexes, wrapped), Intersection)
        assert isinstance(complement(wrapped, _wrapped(sympy.Range(0, n))), Set)


def _integers(v: Fraction) -> bool:
    return v.denominator == 1


def test_tf9_relations_of_the_sets_of_integers() -> None:
    # TF9: SymPy's Range(-oo, oo).as_relational fails an assertion; here Integers (the counterpart) and Naturals,
    # Naturals0 had no as_relational (NotImplementedError), nor the unions and intersections with them
    x = Symbol('x')
    cases: list[tuple[Set, Predicate]] = [
        (Integers, _integers),
        (Naturals, lambda v: _integers(v) and v >= 1),
        (Naturals0, lambda v: _integers(v) and v >= 0),
        (union(Integers, finite_set(Rational(1, 2))), lambda v: _integers(v) or v == Fraction(1, 2)),
        (Intersection(Naturals, Interval(-3, 2)), lambda v: _integers(v) and 1 <= v <= 2),
        (complement(Integers, Naturals0), lambda v: _integers(v) and v < 0),
    ]
    for s, member in cases:
        relation = s.as_relational(x)
        for v in HALVES:
            value = relation.subs(x, _number(v))
            assert value is (true if member(v) else false), (s, v, value)
        # irrational and infinite values are no integers (Eq(floor(x), x) alone does not say it for oo)
        for w in (sqrt(2), pi, oo, -oo):
            assert relation.subs(x, w) is false, (s, w)


def test_tf2_tf7_tf8_subsets_of_symbolic_ranges_are_never_wrong() -> None:
    # TF2: SymPy says False for Range(0, k) <= Range(1, 5), which holds at k = 0; TF7, TF8: SymPy raises. Here the
    # subset tests of the wrapped ranges are undecided, and true only where every value of the symbols allows it
    k = sympy.Symbol('k', integer=True, nonnegative=True)
    n, m = sympy.Symbol('n', integer=True), sympy.Symbol('m', integer=True)
    p = sympy.Symbol('p', integer=True, positive=True)
    possibly_empty = [(sympy.Range(0, k), sympy.Range(1, 5)), (sympy.Range(2, n), sympy.Range(5, 10)),
                      (sympy.Range(n, m), sympy.Range(n + 1, m)), (sympy.Range(0, p), sympy.FiniteSet(0, 1)),
                      (sympy.Range(n, n + p), sympy.FiniteSet(n, sympy.Symbol('x')))]
    for a, b in possibly_empty:
        assert _wrapped(a).is_subset(_set(b)) is None, (a, b)
        assert _wrapped(a).is_proper_subset(_set(b)) is None, (a, b)
    for a_ in (sympy.Range(0, k), sympy.Range(-1, n)):
        assert _wrapped(a_).is_subset(Naturals) is not False
        assert _wrapped(a_).is_subset(Naturals0) is not False
    assert _wrapped(sympy.Range(0, n)).is_subset(interval(0, 5)) is None
    assert _wrapped(sympy.Range(0, n)).is_subset(Reals) is not False
    assert _wrapped(sympy.Range(n, sympy.oo)).is_subset(Reals) is not False


def test_tf3_tf4_disjoint_ranges_and_regions_have_no_common_element() -> None:
    # TF3, TF4: SymPy's intersections of disjoint ranges and regions are a null Range and a ComplexRegion of the
    # empty set, which is_disjoint does not recognise; here they stay unevaluated, with no element
    pairs: list[tuple[sympy.Basic, sympy.Basic, Predicate]] = [
        (sympy.Range(-2, 4, 2), sympy.Range(1, 13, 3), lambda v: False),
        (sympy.Range(0, 4, 2), sympy.Range(1, 5, 2), lambda v: False),
        (sympy.Range(-3, -sympy.oo, -2), sympy.Range(-4, sympy.oo, 5), lambda v: False),
        (sympy.Range(0), sympy.Integers, lambda v: False),
    ]
    for a, b, member in pairs:
        _check_members(intersection(_set(a), _set(b)), member)
    c1 = _wrapped(sympy.ComplexRegion(sympy.Interval(0, 1)*sympy.Interval(0, 1)))
    c2 = _wrapped(sympy.ComplexRegion(sympy.Interval(2, 3)*sympy.Interval(0, 1)))
    met = intersection(c1, c2)
    assert met.is_empty is not False
    for point in (Integer(0), Rational(1, 2), Integer(2)):
        assert met.contains(point) is not true


def test_tf5_number_sets_met_with_symbolic_intervals() -> None:
    # TF5: SymPy raises TypeError for Naturals & Interval(x, oo) and Integers | Interval(z, 5); here they are
    # unevaluated, and right at the values of the symbols
    x, z = Symbol('x', real=True), Symbol('z')
    n = Symbol('n', integer=True)
    cases: list[tuple[Set, Predicate, Expr, Expr]] = [
        (intersection(Integers, interval(x, oo)), lambda v: _integers(v) and v >= Fraction(-3, 2), x, Rational(-3, 2)),
        (intersection(Naturals, interval(0, x)), lambda v: _integers(v) and 1 <= v <= 5, x, Integer(5)),
        (intersection(Naturals, interval(x, oo)), lambda v: _integers(v) and v >= 3, x, Integer(3)),
        (intersection(Naturals0, interval(n, 5)), lambda v: _integers(v) and 0 <= v <= 5, n, Integer(-2)),
        (intersection(Integers, interval(z, 5)), lambda v: _integers(v) and 2 <= v <= 5, z, Integer(2)),
        (union(Integers, interval(z, 5)), lambda v: _integers(v) or 2 <= v <= 5, z, Integer(2)),
    ]
    for s, member, symbol, value in cases:
        if isinstance(s, Intersection):
            # (a half-integer is in none of the intersections, whatever the symbol)
            assert s.contains(Rational(1, 2)) is not true
        at = s.subs(symbol, value)
        assert isinstance(at, Set)
        _check_members(at, member)


def test_tf13_origin_of_a_polar_region() -> None:
    # TF13: SymPy's polar region contains 0 and Tuple(0, 0) but not Tuple(0, pi); here the number 0 is an element
    # and no tuple membership is decided wrongly
    c = _wrapped(sympy.ComplexRegion(sympy.Interval(0, 1)*sympy.Interval(0, sympy.pi/2), polar=True))
    assert c.contains(Integer(0)) is true
    for theta in (Integer(0), pi, pi/4):
        assert c.contains(Tuple(0, theta)) is not false
    assert Complexes.contains(Tuple(0, pi)) is false


def _sympy_members(s: sympy.Basic, symbol: sympy.Symbol, value: sympy.Expr, member: Predicate) -> None:
    """The SymPy set at a value of its symbol has the elements of the
    definition among the sample points."""
    at = s.subs(symbol, value)
    assert isinstance(at, sympy.Set), (s, at)
    for v in HALVES:
        found = at.contains(sympy.Rational(v.numerator, v.denominator))
        assert found in (sympy.true, sympy.false), (at, v, found)
        assert (found is sympy.true) == member(v), (s, value, v)


def test_tf5_tf7_number_sets_with_symbolic_ends_go_to_sympy() -> None:
    # TF5: to_sympy evaluates the native set with SymPy's rules, whose (Naturals, Interval) rule raised TypeError
    # (cannot determine truth value of Relational: x > 1) for a symbolic end; TF7: the (Complexes, Range) rule
    # raised ValueError (cannot tell if Range is null or not). The native sets are already simplified: they are
    # converted unevaluated when SymPy's rules raise
    from sympy_extras.interop import to_sympy
    x, z = Symbol('x', real=True), Symbol('z')
    n = Symbol('n', integer=True)
    sx, sz, sn = sympy.Symbol('x', real=True), sympy.Symbol('z'), sympy.Symbol('n', integer=True)
    cases: list[tuple[Set, sympy.Symbol, sympy.Expr, Predicate]] = [
        (intersection(Naturals, interval(x, oo)), sx, sympy.Rational(5, 2), lambda v: _integers(v) and v >= 3),
        (intersection(Naturals0, interval(n, 5)), sn, sympy.Integer(-2), lambda v: _integers(v) and 0 <= v <= 5),
        (intersection(Integers, interval(z, 5)), sz, sympy.Integer(2), lambda v: _integers(v) and 2 <= v <= 5),
        (union(Integers, interval(z, 5)), sz, sympy.Rational(3, 2), lambda v: _integers(v) or 1.5 <= v <= 5),
        (complement(Naturals, interval(x, oo)), sx, sympy.Integer(3), lambda v: _integers(v) and 1 <= v < 3),
    ]
    for s, symbol, value, member in cases:
        _sympy_members(to_sympy(s), symbol, value, member)
    met = to_sympy(intersection(Complexes, _set(sympy.Range(0, sympy.Symbol('m', integer=True)))))
    assert isinstance(met, sympy.Set)


def test_tf5_integer_solutions_with_a_parameter_in_the_sympy_face() -> None:
    # TF5 through the face of solve: solve(x > a, x, domain=S.Naturals) raised SymPy's TypeError (cannot determine
    # truth value of Relational: a > 1) when the native solution set was converted
    from sympy_extras.assumptions.solve_sympy import Statement, solve
    x, a = sympy.Symbol('x'), sympy.Symbol('a', real=True)
    cases: list[tuple[Statement, sympy.Set, Callable[[Fraction, Fraction], bool]]] = [
        (x > a, sympy.S.Naturals, lambda v, w: _integers(v) and v >= 1 and v > w),
        (x > a, sympy.S.Naturals0, lambda v, w: _integers(v) and v >= 0 and v > w),
        ((x >= a) & (x < 5), sympy.S.Naturals, lambda v, w: _integers(v) and v >= 1 and w <= v < 5),
        (x > a, sympy.S.Integers, lambda v, w: _integers(v) and v > w),
    ]
    for statement, domain, member in cases:
        found = solve(statement, x, domain=domain)
        for w in (Fraction(-7, 2), Fraction(0), Fraction(5, 2), Fraction(6)):
            _sympy_members(found, a, sympy.Rational(w.numerator, w.denominator), lambda v: member(v, w))
