"""The known bugs of batch 33 in the Rust port: tuples as elements of sets
and the operations of finite sets of points, ``acot`` and ``acoth`` at an
argument which may be zero, the numerical value of a sum with a closed form
and the Riccati equation whose second solution is a non-elementary integral.
(The domain of ``Poly.monic``, documented in that batch, is unchanged.) The results are compared with those of the Python
functions."""
from __future__ import annotations

from random import Random
from typing import Optional

import pytest

from sympy_extras.core import Eq, Function, I, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions import acot, acoth, cos, exp, factorial
from sympy_extras.integrals.integral import Integral
from sympy_extras.sets import (Complexes, ConditionSet, EmptySet, ImageSet, Integers, Naturals, PowerSet, Reals, Set,
                               UniversalSet, complement, finite_set, intersection, interval, product_set, union)
from sympy_extras.sets.sets import ProductSet

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
p, r = Symbol('p', positive=True), Symbol('r', real=True)


def _same(got: Basic, wanted: Basic) -> None:
    assert got == wanted and str(got) == str(wanted), (got, wanted)


POINTS: list[Tuple] = [Tuple(1, 2), Tuple(3, 4), Tuple(1, 5), Tuple(x, 2), Tuple(x, y), Tuple(1, 2, 3), Tuple(r, 4),
                       Tuple(Rational(1, 2), 7), Tuple(finite_set(1), 2), Tuple(Tuple(1, 2), 3)]
ELEMENTS: list[Basic] = [*POINTS, Integer(1), Integer(3), x, r, pi, finite_set(1), finite_set(3), finite_set((1, 2)),
                         EmptySet]
A, B = finite_set((1, 2), (3, 4)), finite_set((3, 4), (5, 6))
P = product_set(finite_set(1, 3), finite_set(2, 4))
SETS: list[Set] = [
    A, B, P, finite_set((x, 2)), finite_set((x, y), (1, 2)), finite_set((1, 2, 3)), finite_set(1, 3), finite_set(x, 1),
    finite_set(r), finite_set(finite_set(1), finite_set(3)), finite_set(1, (1, 2), finite_set(3)), EmptySet,
    UniversalSet, Reals, Integers, Naturals, Complexes, interval(0, 5), product_set(interval(0, 1), Reals),
    product_set(finite_set(1, 3), interval(0, 5)), product_set(interval(2, 4), finite_set(2, 7)),
    product_set(finite_set(1), finite_set(2), finite_set(3)), product_set(interval(0, r), finite_set(2)),
    PowerSet(A), PowerSet(finite_set(1, 3)), ConditionSet(Tuple(x, y), x < y, P), ConditionSet(x, x > 0, Reals),
    ConditionSet(Tuple(x, y), Eq(x, exp(y)), Reals), ImageSet(Tuple(x), Tuple(x, x + 1), Integers),
    ImageSet(Tuple(x), 2*x, Integers), union(A, interval(0, 1)), finite_set(Tuple(1, finite_set(1)))]



@pytest.mark.parametrize('s', SETS, ids=str)
def test_membership(s: Set) -> None:
    for e in ELEMENTS:
        assert isinstance(e, (Expr, Tuple, Set))
        try:
            wanted: Basic = s.contains(e)
        except (TypeError, NotImplementedError) as raised:
            with pytest.raises(type(raised)):
                rc.logic_call('contains', [e, s])
            continue
        _same(rc.logic_call('contains', [e, s]), wanted)


@pytest.mark.parametrize('s', SETS, ids=str)
def test_operations(s: Set) -> None:
    for t in SETS:
        for name, f in (('union', union), ('intersection', intersection), ('complement', complement)):
            try:
                wanted: Basic = f(s, t)
            except (TypeError, NotImplementedError) as raised:
                with pytest.raises(type(raised)):
                    rc.logic_call(name, [s, t])
                continue
            got = rc.logic_call(name, [s, t])
            # (a complement of a condition set by a set with its unknown free has new dummies, since the noon round)
            assert (got == wanted or got.dummy_eq(wanted)) and str(got) == str(wanted), (name, s, t, got, wanted)
        try:
            subset: Optional[bool] = s.is_subset(t)
        except (TypeError, NotImplementedError) as raised:
            with pytest.raises(type(raised)):
                rc.logic_call('is_subset', [s, t])
            continue
        assert rc.logic_call('is_subset', [s, t]) is subset, (s, t)


def test_finite_sets_of_elements_of_any_kind() -> None:
    for elements in (ELEMENTS, POINTS, [Integer(2), Integer(1), Integer(2)], [Tuple(1, 2), Tuple(1, 2)],
                     [finite_set(1), Integer(3)], []):
        _same(rc.logic_call('finite_set', list(elements)),
              finite_set(*[e for e in elements if isinstance(e, (Expr, Tuple, Set))]))


def test_random_sets_of_points() -> None:
    rng = Random(33)
    for _ in range(40):
        a, b = [{(rng.randint(0, 3), rng.randint(0, 3)) for _ in range(rng.randint(1, 5))} for _ in range(2)]
        s, t = finite_set(*sorted(a)), finite_set(*sorted(b))
        for name, found in (('union', a | b), ('intersection', a & b), ('complement', a - b)):
            _same(rc.logic_call(name, [s, t]), finite_set(*sorted(found)))
        assert rc.logic_call('is_subset', [s, t]) is (a <= b)


def test_products_are_iterated() -> None:
    for s in (P, product_set(finite_set(1), A, finite_set(x, 2))):
        assert isinstance(s, ProductSet)
        assert list(rc.logic_call('product_elements', [s]).args) == list(s)
    with pytest.raises(TypeError, match='not finite'):
        rc.logic_call('product_elements', [product_set(finite_set(1), Reals)])


ARGUMENTS: list[Expr] = [
    1 - 2*x, -x, -x - I*x, I*(1 - 2*x), I*x, -I*x, -p, I*p, -I*p, p, -r, I*r, -2*r**2 - 1, I*(r**2 + 1), Integer(-3),
    Rational(-1, 2), 2*x - 1, -pi, I, -2*I, -1 - I, -x**2, -p - 1, 1 - p, x*y, -exp(x), -exp(r), oo, -oo]


def test_acot_and_acoth_at_an_argument_which_may_be_zero() -> None:
    for a in ARGUMENTS:
        _same(rc.acot(a), acot(a))
        _same(rc.acoth(a), acoth(a))
    half = Rational(1, 2)
    assert rc.acot(1 - 2*x).subs(x, half) == pi/2 and rc.acoth(I*(1 - 2*x)).subs(x, half) == I*pi/2


k = Symbol('k', integer=True)
TINY = Rational(1, 10**25)
SUMS: list[Expr] = [
    Sum((k - 1)/2**k, (k, 0, oo)), Sum((k**2 - 1)/factorial(k), (k, 0, oo)), Sum((k - 5)/k**3, (k, 1, oo)),
    Sum((k - 3)*(k + 2)*Rational(2, 3)**k, (k, 2, oo)), Sum(1/k**2, (k, 1, oo)), Sum(1/(k**2 + 1), (k, 0, oo)),
    Sum(k, (k, 1, 10)), Sum((k - 1)/2**k + TINY/2**k, (k, 0, oo)), Sum(1/k**k, (k, 1, oo)),
    Sum(cos(k)/k**4, (k, 1, 20)), Sum(exp(-k**2), (k, 1, oo)), 2*Sum((k - 1)/2**k, (k, 0, oo)),
    1 + Sum((k - 1)/2**k, (k, 0, oo)), Sum(x/2**k, (k, 0, oo)), Sum(1/(k**3 + k + 1), (k, 0, oo))]


@pytest.mark.parametrize('s', SUMS, ids=str)
def test_values_of_sums(s: Expr) -> None:
    for digits in (15, 30):
        got, wanted = rc.logic_call('evalf', [s, Integer(digits), Tuple()]), s.evalf(digits)
        # (the last digit apart)
        assert str(got.evalf(digits - 2)) == str(wanted.evalf(digits - 2)), (got, wanted)


def test_riccati_with_a_nonelementary_integral() -> None:
    from sympy_extras.solvers.first_order import riccati_ode
    X = Symbol('X')
    f = Function('f')(X)
    c = (-8*X**4 + 18*X**3 + 8*X**2 - 15*X - 19)/(X**2 - 4*X + 4)
    equation = f.diff(X) - f - 2*f**2 - c
    found = rc.logic_call('first_order', [Symbol('riccati_ode'), equation, f, Symbol('yes'), Integer(10)])
    assert found == riccati_ode(equation, f) and found.has(Integral)
