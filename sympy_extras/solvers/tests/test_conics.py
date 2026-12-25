"""Tests of the integer zeros of ternary quadratic forms (sympy/sympy#31275
V236), against a search of all the small vectors."""
from __future__ import annotations

import math
import random

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Symbol, Tuple
from sympy_extras.core.expr import as_expr
from sympy_extras.core.numbers import Float
from sympy_extras.sets import Integers, ImageSet, Union
from sympy_extras.sets.sets import PointSet
from sympy_extras.solvers.conics import Family, TernaryForm, cone_families, cone_point

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')


def _value(form: TernaryForm, v: tuple[int, int, int]) -> int:
    a, b, c, d, e, f = form
    return a*v[0]**2 + b*v[1]**2 + c*v[2]**2 + d*v[0]*v[1] + e*v[0]*v[2] + f*v[1]*v[2]


def _at(family: Family, p: int, q: int) -> tuple[int, int, int]:
    X, Y, Z = (g[0]*p*p + g[1]*p*q + g[2]*q*q for g in family)
    return X, Y, Z


def _check(form: TernaryForm, box: int = 9, reach: int = 40) -> None:
    families = cone_families(form)
    assert families is not None, form
    small = {(u, v, w) for u in range(-box, box + 1) for v in range(-box, box + 1) for w in range(-box, box + 1)
             if _value(form, (u, v, w)) == 0}
    if not families:
        assert small == {(0, 0, 0)}, form
        return
    for family in families:
        for p in range(-3, 4):
            for q in range(-3, 4):
                assert _value(form, _at(family, p, q)) == 0, (form, family)
    # every primitive solution is a value of a family, up to the sign (k = 1 or -1)
    missing = {v for v in small if v != (0, 0, 0) and math.gcd(*v) == 1}
    for p in range(-reach, reach + 1):
        for q in range(-reach, reach + 1):
            for family in families:
                X, Y, Z = _at(family, p, q)
                missing.discard((X, Y, Z))
                missing.discard((-X, -Y, -Z))
    assert not missing, (form, sorted(missing)[:3])


def test_families_of_classic_cones() -> None:
    assert cone_families((2, 1, -2, 0, 0, 0)) == [((1, 0, -2), (0, 4, 0), (1, 0, 2)),
                                                  ((-1, 0, 2), (0, 4, 0), (1, 0, 2))]
    for form in [(2, 1, -2, 0, 0, 0), (1, 1, -1, 0, 0, 0), (3, 5, -2, 0, 0, 0), (1, 1, -1, 1, 0, 0),
                 (0, 0, -1, 1, 0, 0), (1, -7, 0, 0, 0, 3)]:
        _check(form)


def test_only_the_zero_vector() -> None:
    assert cone_point((1, 1, -3, 0, 0, 0)) == (True, None)
    assert cone_families((1, 1, -3, 0, 0, 0)) == []
    assert cone_families((1, 1, 1, 0, 0, 0)) == []


def test_degenerate_forms_are_refused() -> None:
    # a pair of planes (x*y = 0) has the determinant 0
    assert cone_families((0, 0, 0, 1, 0, 0)) is None


def test_random_forms() -> None:
    rng = random.Random(7)
    for _ in range(60):
        form = (rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5),
                rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5))
        if cone_families(form) is not None:
            _check(form, box=7, reach=30)


def test_solve_writes_the_families() -> None:
    # sympy/sympy#31275 V236
    # 2*x**2 + y**2 = 2*z**2 was a condition on the integers, with no solution listed
    found = solve(Eq(2*x**2 + y**2, 2*z**2), [x, y, z], domain=Integers)
    assert isinstance(found, Union)
    for family in found.args:
        assert isinstance(family, ImageSet)
        k, p, q = family.variables
        point = family.image
        assert isinstance(point, Tuple)
        for values in [(1, 1, 1), (2, 3, -1), (-1, 5, 2)]:
            X, Y, Z = (as_expr(c.subs({k: Integer(values[0]), p: Integer(values[1]), q: Integer(values[2])}))
                       for c in point.args)
            assert 2*X**2 + Y**2 - 2*Z**2 == 0
    only = solve(Eq(x**2 + y**2, 3*z**2), [x, y, z], domain=Integers)
    assert isinstance(only, PointSet) and only.points == (Tuple(Integer(0), Integer(0), Integer(0)),)


def test_solve_returns_no_decimals() -> None:
    # the second real solution of this system has no known closed form: no decimal is returned for it
    a, b = Symbol('a'), Symbol('b')
    try:
        found = solve([2**a + 2**b - 3, 4**a + 9**b - 5], [a, b])
    except NotImplementedError:
        return
    assert not found.atoms(Float)
