"""Regression test for the finding V224 of sympy/sympy#31275 on the
native sets: the image of an intersection with symbolic endpoints."""
from __future__ import annotations

from fractions import Fraction

from sympy_extras.core import Integer, Rational, Symbol, Tuple
from sympy_extras.sets import ConditionSet, ImageSet, Intersection, image_set, intersection, interval
from sympy_extras.sets.sets import EmptySet, FiniteSet, Interval
from sympy_extras.functions.elementary.miscellaneous import max_, min_

t = Symbol('t')
x, y = Symbol('x', real=True), Symbol('y', real=True)


def test_image_of_an_intersection_with_symbolic_endpoints() -> None:
    # sympy/sympy#31275 V224 (open bugs, group C)
    # the image of [-2, 0] & [x, y] under t**2 is [Min(0, y)**2, Max(-2, x)**2], empty when
    # Max(-2, x) > Min(0, y); SymPy's XFAIL expected [0, 4] & [Min(x**2, y**2), Max(x**2, y**2)], wrong at
    # (x, y) = (-1, 1). It was left unevaluated.
    base = intersection(interval(-2, 0), interval(x, y))
    assert isinstance(base, Intersection)
    found = image_set(Tuple(t), t**2, base)
    assert isinstance(found, ConditionSet)
    assert found.condition == (max_(-2, x) <= min_(0, y))
    assert found.base_set == Interval(min_(0, y)**2, max_(-2, x)**2)
    # against the image of the numerical intersection, sampled
    values = [Rational(v, 2) for v in range(-7, 6)]
    for xv in values:
        for yv in values:
            at = found.subs({x: xv, y: yv})
            low, high = max(Fraction(-2), Fraction(xv.p, xv.q)), min(Fraction(0), Fraction(yv.p, yv.q))
            if low > high:
                assert at == EmptySet, (xv, yv, at)
            elif low == high:
                assert at == FiniteSet(Integer(int(low**2)) if (low**2).denominator == 1
                                       else Rational((low**2).numerator, (low**2).denominator)), (xv, yv)
            else:
                lo2, hi2 = high**2, low**2
                assert at == Interval(Rational(lo2.numerator, lo2.denominator),
                                      Rational(hi2.numerator, hi2.denominator)), (xv, yv, at)


def test_image_of_intervals_under_monotone_polynomials() -> None:
    assert image_set(Tuple(t), t**2, interval(-2, 0)) == interval(0, 4)
    assert image_set(Tuple(t), t**3, interval(x, y)) == interval(x**3, y**3)
    decreasing = image_set(Tuple(t), 1 - t**3, interval(x, y))
    assert isinstance(decreasing, ConditionSet) and decreasing.base_set == interval(1 - y**3, 1 - x**3)
    assert image_set(Tuple(t), t**3 - 2*t, interval(1, 2)) == interval(-1, 4)
    # not monotone: unevaluated
    assert isinstance(image_set(Tuple(t), t**2, interval(-2, 3)), ImageSet)
    assert isinstance(image_set(Tuple(t), t**3 - 2*t, interval(-1, 2)), ImageSet)
    # an open end is not handled
    assert isinstance(image_set(Tuple(t), t**2, Interval(0, 1, True)), ImageSet)
