"""Regression test for the finding V224 of sympy/sympy#31275 on the
native sets: the image of an intersection with symbolic endpoints."""
from __future__ import annotations

from sympy_extras.core import Symbol, Tuple
from sympy_extras.sets import ImageSet, Intersection, image_set, intersection, interval

t = Symbol('t')
x, y = Symbol('x', real=True), Symbol('y', real=True)


def test_image_of_an_intersection_with_symbolic_endpoints() -> None:
    # sympy/sympy#31275 V224
    # the image of [-2, 0] & [x, y] under t**2 is [Min(0, y)**2, Max(-2, x)**2] (empty when
    # Max(-2, x) > Min(0, y)), not [0, 4] & [Min(x**2, y**2), Max(x**2, y**2)], which is wrong at
    # (x, y) = (-1, 1): the image stays unevaluated, on the unevaluated intersection
    base = intersection(interval(-2, 0), interval(x, y))
    assert isinstance(base, Intersection)
    found = image_set(Tuple(t), t**2, base)
    assert isinstance(found, ImageSet)
    assert found.image == t**2 and found.base_sets == (base,)
    # and the intersection with numbers in place of x, y is the one of the expected value
    assert intersection(interval(-2, 0), interval(-1, 1)) == interval(-1, 0)
