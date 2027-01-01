"""Tests of the inequalities, and of the equations with infinitely many
solutions, in an unknown which is an integer, positive, even, ... by its
flags, by a statement or by the domain. The flags were only read at the
elements of a finite set: ``solve(n**2 < 9, n)`` was ``Interval.open(-3,
3)`` for an integer ``n``, ``solve(p > r, p)`` was ``Interval.open(r,
oo)`` for a positive ``p``, and with ``domain=Integers`` an inequality
with a parameter was left unsolved.

The oracle is the formula on fractions, with the property of the
unknown, at integers and at numbers which are not."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Optional, Sequence

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Ne, Rational, Symbol, oo
from sympy_extras.core.containers import Tuple
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.functions import sin
from sympy_extras.sets import Integers, Naturals, Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import Contains, EmptySet, Set, finite_set, intersection, interval, point_set
from sympy_extras.solvers.tests._grid import rational

a, x = Symbol('a'), Symbol('x')
r, s = Symbol('r', real=True), Symbol('s', real=True)
n = Symbol('n', integer=True)

_POINTS = [Fraction(k) for k in range(-7, 8)] + [Fraction(1, 2), Fraction(-5, 2), Fraction(1, 3), Fraction(60), Fraction(-60)]
_VALUES = [Fraction(k) for k in (0, 1, -1, 2, -2, 3, 4, -4, 9, -8, 8)] + [Fraction(1, 2), Fraction(-1, 2), Fraction(7, 3)]


def _integer(t: Fraction) -> bool:
    return t.denominator == 1


def _check(found: Set, unknown: Symbol, parameter: Symbol, holds: Callable[[Fraction, Fraction], bool],
           values: Sequence[Fraction] = tuple(_VALUES)) -> None:
    for value in values:
        at_value = found.subs(parameter, rational(value))
        assert isinstance(at_value, Set), (found, value)
        for t in _POINTS:
            inside = at_value.contains(rational(t))
            assert isinstance(inside, (BooleanTrue, BooleanFalse)), (found, value, t, inside)
            assert isinstance(inside, BooleanTrue) == holds(t, value), (found, value, t)


def test_an_inequality_in_an_integer_unknown() -> None:
    # (the bounded intersection with the integers is written as its members since the solvers round)
    assert solve(n**2 < 9, n) == finite_set(*[Integer(i) for i in range(-2, 3)])
    assert solve(n > r, n) == intersection(Integers, interval(r, oo, True, True))
    assert solve((n > 0) & (n < 1), n) == EmptySet
    assert solve(Eq(0*n, 0), n) == Integers and solve(n**2 + 1 > 0, n) == Integers
    assert solve(n**2 < r, n) == condition_set(n, r > 0, intersection(Integers, interval(-r**Rational(1, 2),
                                                                                        r**Rational(1, 2), True, True)))
    formulas: list[tuple[Boolean, Callable[[Fraction, Fraction], bool]]] = [
        (n**2 < r, lambda t, v: t**2 < v), (r*n > 1, lambda t, v: v*t > 1), (n**3 - r >= 0, lambda t, v: t**3 >= v),
        (Ne(n, r), lambda t, v: t != v), (n**3 - n > r, lambda t, v: t**3 - t > v),
        ((n > r) | Eq(n, 0), lambda t, v: t > v or t == 0), ((n > r) | Eq(2*n, r), lambda t, v: t > v or 2*t == v)]
    for formula, holds in formulas:
        _check(solve(formula, n), n, r, lambda t, v: _integer(t) and holds(t, v))
        _check(solve(formula, n, n > -2), n, r, lambda t, v: _integer(t) and holds(t, v) and t > -2)
        _check(solve(formula, n, n <= r), n, r, lambda t, v: _integer(t) and holds(t, v) and t <= v)
        _check(solve(formula, n, cases=True), n, r, lambda t, v: _integer(t) and holds(t, v))
        # an unknown without flags: a statement, or the domain (the parameters are integers then too)
        of_x = formula._xreplace_evaluated({n: x})
        assert isinstance(of_x, Boolean)
        _check(solve(of_x, x, Contains(x, Integers)), x, r, lambda t, v: _integer(t) and holds(t, v))
        _check(solve(of_x, x, domain=Integers), x, r, lambda t, v: _integer(t) and holds(t, v),
               [v for v in _VALUES if _integer(v)])
        _check(solve(of_x, x, domain=Naturals), x, r, lambda t, v: _integer(t) and t > 0 and holds(t, v),
               [v for v in _VALUES if _integer(v) and v > 0])


def test_an_equation_in_an_integer_unknown_under_statements() -> None:
    assert solve(n**2 - 4, n, n > r).subs(r, 0) == finite_set(2)
    _check(solve(n**2 - n - 6, n, n <= r), n, r, lambda t, v: t in (-2, 3) and t <= v)
    _check(solve(2*n - r, n, n > 1), n, r, lambda t, v: _integer(t) and 2*t == v and t > 1)
    _check(solve(n**2 - r, n, n < r), n, r, lambda t, v: _integer(t) and t**2 == v and t < v)
    # every integer is a solution at r = s = 0: that case was missing
    found = solve(r*n - s, n)
    _check(_at(found, 0), n, r, lambda t, v: _integer(t) and v*t == 0)
    _check(_at(found, 2), n, r, lambda t, v: _integer(t) and v*t == 2)
    _check(_at(solve(r*n - s, n, cases=True), 0), n, r, lambda t, v: _integer(t) and v*t == 0)
    _check(_at(solve(r*n**2 + n - s, n), 1), n, r, lambda t, v: _integer(t) and v*t**2 + t == 1)
    assert solve(r*n - 1, n) == condition_set(n, Contains(1/r, Integers), finite_set(1/r))
    # the integer roots of a cubic: undecided at r = 1 (the root of x**3 - x - 1 is no integer)
    found = solve(n**3 - n - r, n)
    assert [found.subs(r, v) for v in (0, 6, -24, 1)] == [finite_set(-1, 0, 1), finite_set(2), finite_set(-3), EmptySet]
    for found in (solve(x**3 + a*x + a**2 - 1, x, [x <= -1, Contains(x, Integers)], domain=Reals),
                  solve(x**3 + a*x + a**2 - 1, x, [x <= -1, Contains(x, Integers), Contains(x, Reals), Contains(a, Reals)])):
        assert [found.subs(a, v) for v in (-1, 2, 0, 3)] == [finite_set(-1), finite_set(-1), finite_set(), EmptySet]
    # (TypeError: the double and the simple root 9/8, -9/16 at r = -27/32 are no integers)
    k = Symbol('k', integer=True, positive=True)
    found = solve(k**3 + 2*r*k**2 + r**2, k)
    assert [found.subs(r, v) for v in (-1, Rational(-27, 32), 0, -8)] == [finite_set(1), EmptySet, EmptySet, EmptySet]
    # a candidate which is no integer beside statements with parameters was a TypeError
    for cases in (False, True):
        assert solve(1 - 4*n**2, n, [Ne(n, r), s*n >= 0], cases=cases) == EmptySet


def test_the_integer_roots_of_a_binomial() -> None:
    # the three complex cube roots, each under the condition that it is an integer: not decided at r = -4
    found = solve(x**3 - 2*a, x, domain=Integers)
    assert [found.subs(a, v) for v in (4, -4, 0, 3)] == [finite_set(2), finite_set(-2), finite_set(0), EmptySet]


def test_a_statement_on_the_unknown_is_no_fact_about_the_parameter() -> None:
    # the statement was asked of a candidate under itself, and held: {0} for every r (y**2 <= 2*r says
    # r >= 0), {r} for a positive p and a negative r
    y, p = Symbol('y', real=True), Symbol('p', positive=True)
    _check(solve(y, y, y**2 <= 2*r), y, r, lambda t, v: t == 0 and v >= 0)
    _check(solve(y**2 - y, y, y**2 <= 2*r), y, r, lambda t, v: t in (0, 1) and t**2 <= 2*v)
    _check(solve(n*(n + r - 2), n, n**2 <= 2*r), n, r,
           lambda t, v: _integer(t) and t*(t + v - 2) == 0 and t**2 <= 2*v)
    _check(solve(p - r, p, p <= r), p, r, lambda t, v: t == v and t > 0)
    _check(solve(x, x, x**2 < a), x, a, lambda t, v: t == 0 and v > 0)
    z = Symbol('z', real=True)
    found = solve([Eq(y, 0), Eq(z, 1)], [y, z], y**2 <= 2*r)
    assert found.subs(r, -1) == EmptySet and found.subs(r, 1) == point_set(Tuple(Integer(0), Integer(1)))


def _at(found: Set, value: int) -> Set:
    at_value = found.subs(s, Integer(value))
    assert isinstance(at_value, Set)
    return at_value


def test_the_other_flags() -> None:
    flags: list[tuple[str, Callable[[Fraction], bool], Optional[Set]]] = [
        ('positive', lambda t: t > 0, interval(0, 3, True, True)),
        ('negative', lambda t: t < 0, interval(-3, 0, True, True)),
        ('nonnegative', lambda t: t >= 0, interval(0, 3, False, True)),
        ('nonzero', lambda t: t != 0, None),
        ('even', lambda t: _integer(t) and t.numerator % 2 == 0, None),
        ('odd', lambda t: _integer(t) and t.numerator % 2 == 1, None),
        ('rational', lambda t: True, None), ('noninteger', lambda t: not _integer(t), None),
        ('prime', lambda t: t in (2, 3, 5, 7), None)]
    for name, has, expected in flags:
        u = Symbol('u', **{name: True}) if name != 'nonzero' else Symbol('u', nonzero=True, real=True)
        found = solve(u**2 < 9, u)
        assert expected is None or found == expected, (name, found)
        _check(found, u, r, lambda t, v: has(t) and t**2 < 9, [Fraction(0)])
        # solve(p > r, p) had negative numbers for a positive p, and solve(p**2 > r, p) was a TypeError
        _check(solve(u > r, u), u, r, lambda t, v: has(t) and t > v)
        _check(solve(u**2 > r, u), u, r, lambda t, v: has(t) and t**2 > v)
        _check(solve(u**2 - u > 0, u, u <= r), u, r, lambda t, v: has(t) and t**2 > t and t <= v)
    p = Symbol('p', positive=True)
    assert solve(Eq(0*p, 0), p) == interval(0, oo, True, True)
    # an identity beside a statement with a parameter was ConditionSet(x, (x > 0) & (x > b), Reals)
    assert solve(Eq(0*x, 0), x, x > r) == interval(r, oo, True, True)


def test_a_parameter_which_is_not_known_to_be_real() -> None:
    found = solve(n > a, n)
    assert found.subs(a, Rational(1, 2)) == intersection(Integers, interval(Rational(1, 2), oo, True, True))
    _check(found, n, a, lambda t, v: _integer(t) and t > v)


def test_a_periodic_inequality_over_the_integers() -> None:
    from math import sin as value_of_sin
    found = solve(sin(n) > 0, n)
    assert isinstance(found, ConditionSet) and found.base_set == Integers
    for k in range(-8, 16):
        assert isinstance(found.contains(Integer(k)), BooleanTrue) == (value_of_sin(k) > 0), k
    assert isinstance(found.contains(Rational(1, 2)), BooleanFalse)
    assert solve(x**2 < 9, x, domain=Reals) == interval(-3, 3, True, True)
