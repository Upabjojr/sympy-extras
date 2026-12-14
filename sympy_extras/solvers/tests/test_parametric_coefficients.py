"""Tests of the inequalities which are linear or quadratic in the unknown
with the parameter in the leading coefficient: ``r*x < 1`` was
``ConditionSet(x, r*x < 1, Reals)``, and so were ``r*x**2 - 1 < 0``,
``a*x**2 + x - 1 >= 0`` and ``(r - 1)*x**2 + r*x + 1 > 0``. They are
intervals under conditions on the parameter now: by cases on the sign of
the leading coefficient (where it vanishes the inequality of the lower
degree is solved) and of the discriminant, every boundary a case of its
own.

The oracle is independent of the solver: each function is written again
as a Python function of two ``Fraction``, and at each value of the
parameter the membership of the points of a grid in the solution set (by
substitution, which evaluates the conditions and the intervals) is
compared with the inequality evaluated exactly at the point. The values
of the parameter are on both sides of every value at which the shape of
the solution set changes (the zeros of the leading coefficient, of the
discriminant and of the coefficient of the linear inequality left where
the leading one vanishes) and on these values."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Rational, Symbol, oo, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.relational import Ge, Gt, Le, Lt, eq
from sympy_extras.functions import Abs, Im, Re
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import EmptySet, Intersection, Set, finite_set, interval, union
from sympy_extras.solvers.solvers import sign_statement
from sympy_extras.solvers.tests._grid import members, slow_members

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
r = Symbol('r', real=True)

_POINTS = sorted(set(
    [Fraction(k, 4) for k in range(-16, 17)] + [Fraction(k, 3) for k in (-8, -4, -2, -1, 1, 2, 4, 8)]
    + [Fraction(k, 10) for k in (-31, -29, -21, -19, -11, -9, -1, 1, 9, 11, 19, 21, 29, 31)]
    + [Fraction(-6), Fraction(6), Fraction(-100), Fraction(100)]))
_VALUES = [Fraction(k, 2) for k in range(-10, 11)] + [Fraction(k, 4) for k in (-13, -9, -5, -3, -1, 1, 3, 5, 9, 13)] \
    + [Fraction(1, 3), Fraction(-7, 3), Fraction(-1, 100), Fraction(1, 100), Fraction(99, 100), Fraction(101, 100),
       Fraction(-99, 100), Fraction(-101, 100), Fraction(199, 100), Fraction(201, 100), Fraction(399, 100),
       Fraction(401, 100), Fraction(-26, 100), Fraction(-24, 100), Fraction(-1, 8), Fraction(1, 8)]

_OPERATORS: dict[str, Callable[[Fraction, Fraction], bool]] = {
    '<': lambda p, q: p < q, '<=': lambda p, q: p <= q, '>': lambda p, q: p > q, '>=': lambda p, q: p >= q}


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _solved(found: Set) -> None:
    assert not found.has(Intersection), found
    assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), found


def _check(found: Set, parameter: Symbol, holds: Callable[[Fraction, Fraction], bool]) -> None:
    """The set at each value of the parameter is the set of the points
    at which ``holds(point, value)``."""
    _solved(found)
    for value in _VALUES:
        at_value = found.subs(parameter, _rational(value))
        assert isinstance(at_value, Set), (found, value)
        # (the membership of the sorted points by bisection on the ends of the intervals, exactly: see _grid)
        for point, inside in zip(_POINTS, members(at_value, _POINTS)):
            assert inside == holds(point, value), (found, value, at_value, point)


def _relation(e: Expr, op: str) -> Boolean:
    return {'<': Lt, '<=': Le, '>': Gt, '>=': Ge}[op](e, 0)


#: the left sides ``f(x, p)`` of ``f op 0``, and the same functions of two fractions; the leading
#: coefficients vanish at 0, 1, -1, 2, -1/2, the discriminants at -1/4, 0, 4, -1, 1, 2
_LINEAR: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
    (lambda p: p*x - 1, lambda t, v: v*t - 1),
    (lambda p: p*x, lambda t, v: v*t),
    (lambda p: (p - 1)*x + p, lambda t, v: (v - 1)*t + v),
    (lambda p: (p**2 - 1)*x + p - 1, lambda t, v: (v**2 - 1)*t + v - 1),
    (lambda p: (2*p + 1)*x - p**2, lambda t, v: (2*v + 1)*t - v**2),
    (lambda p: (p**2 + 1)*x - p, lambda t, v: (v**2 + 1)*t - v),
    (lambda p: -p**2*x + 1, lambda t, v: -v**2*t + 1),
]

_QUADRATIC: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
    (lambda p: p*x**2 - 1, lambda t, v: v*t**2 - 1),
    (lambda p: p*x**2 + x - 1, lambda t, v: v*t**2 + t - 1),
    (lambda p: (p - 1)*x**2 + p*x + 1, lambda t, v: (v - 1)*t**2 + v*t + 1),
    (lambda p: p*x**2 + p*x + 1, lambda t, v: v*t**2 + v*t + 1),
    (lambda p: p*x**2 - 2*x + p, lambda t, v: v*t**2 - 2*t + v),
    (lambda p: (p**2 - 1)*x**2 + 2*p*x + 1, lambda t, v: (v**2 - 1)*t**2 + 2*v*t + 1),
    (lambda p: p*x**2, lambda t, v: v*t**2),
    (lambda p: p*x**2 + p, lambda t, v: v*t**2 + v),
    (lambda p: (p - 2)*x**2 + (p - 2)*x + p - 2, lambda t, v: (v - 2)*t**2 + (v - 2)*t + v - 2),
    (lambda p: p**2*x**2 - 1, lambda t, v: v**2*t**2 - 1),
    (lambda p: -p*x**2 + x + p, lambda t, v: -v*t**2 + t + v),
    (lambda p: (p + 1)*x**2 - 2*p*x + p - 1, lambda t, v: (v + 1)*t**2 - 2*v*t + v - 1),
    (lambda p: (p**2 - p)*x**2 + (p - 1)*x, lambda t, v: (v**2 - v)*t**2 + (v - 1)*t),
    (lambda p: (2*p + 1)*x**2 + 2*x + p, lambda t, v: (2*v + 1)*t**2 + 2*t + v),
]


def test_linear_inequalities_with_the_parameter_in_the_coefficient() -> None:
    for index, (build, function) in enumerate(_LINEAR):
        for op, compare in _OPERATORS.items():
            # (a symbol without flags is a real number over the reals: the first ones with it too)
            for parameter in ((r, a) if index < 2 else (r,)):
                found = solve(_relation(build(parameter), op), x, domain=Reals)
                _check(found, parameter, lambda t, v: compare(function(t, v), Fraction(0)))


def test_quadratic_inequalities_with_the_parameter_in_the_leading_coefficient() -> None:
    for index, (build, function) in enumerate(_QUADRATIC):
        for op, compare in _OPERATORS.items():
            for parameter in ((r, a) if index < 3 else (r,)):
                found = solve(_relation(build(parameter), op), x, domain=Reals)
                _check(found, parameter, lambda t, v: compare(function(t, v), Fraction(0)))


def test_the_form_of_the_cases() -> None:
    # the three cases of the sign of the coefficient, the one in which it vanishes at its value
    assert solve(r*x < 1, x, domain=Reals) == union(
        condition_set(x, r > 0, interval(-oo, 1/r, True, True)),
        condition_set(x, r < 0, interval(1/r, oo, True, True)), condition_set(x, eq(r, 0), Reals))
    found = solve(r*x**2 - 1 < 0, x, domain=Reals)
    assert found == condition_set(x, r <= 0, Reals).union(
        condition_set(x, r > 0, interval(-1/sqrt(r), 1/sqrt(r), True, True)))
    # a discriminant which is a square: the roots without a radical, in their order on each side of
    # the values at which they meet (r = 2) and at which the leading coefficient vanishes (r = 1)
    found = solve((r - 1)*x**2 + r*x + 1 > 0, x, domain=Reals)
    assert found == union(
        condition_set(x, (r >= 1) & (r <= 2), interval(-1, oo, True, True)),
        condition_set(x, (r > 1) & (r < 2), interval(-oo, -1/(r - 1), True, True)),
        condition_set(x, r >= 2, interval(-oo, -1, True, True)),
        condition_set(x, r > 2, interval(-1/(r - 1), oo, True, True)),
        condition_set(x, r < 1, interval(-1, -1/(r - 1), True, True)))
    # no real x for some values of the parameter, every real x for others
    assert solve(r*x**2 + r > 0, x, domain=Reals) == condition_set(x, r > 0, Reals)
    assert solve((r - 2)*x**2 + (r - 2)*x + r - 2 <= 0, x, domain=Reals) == condition_set(x, r <= 2, Reals)


def test_the_assumptions_on_the_parameter_choose_the_case() -> None:
    assert solve(r*x < 1, x, r > 0, domain=Reals) == interval(-oo, 1/r, True, True)
    assert solve(r*x < 1, x, r < 0, domain=Reals) == interval(1/r, oo, True, True)
    assert solve(r*x**2 + x - 1 >= 0, x, r < -1, domain=Reals) == EmptySet
    assert solve(r*x**2 - 1 < 0, x, r > 0, domain=Reals) == interval(-1/sqrt(r), 1/sqrt(r), True, True)


def test_a_statement_on_the_unknown_beside_the_inequality() -> None:
    for build, function in _LINEAR[:4] + _QUADRATIC[:5]:
        for op, compare in (('<', _OPERATORS['<']), ('>=', _OPERATORS['>='])):
            found = solve(_relation(build(r), op), x, x >= 0, domain=Reals)
            _check(found, r, lambda t, v: t >= 0 and compare(function(t, v), Fraction(0)))
            found = solve(_relation(build(r), op), x, [x > -2, x <= 1], domain=Reals)
            _check(found, r, lambda t, v: -2 < t <= 1 and compare(function(t, v), Fraction(0)))


def test_two_parameters() -> None:
    # the conditions are not one interval of one parameter: the signs of the coefficients as they are
    values = [Fraction(k, 2) for k in range(-4, 5)]
    cases: list[tuple[Expr, Callable[[Fraction, Fraction, Fraction], Fraction]]] = [
        (a*x - b, lambda t, u, v: u*t - v),
        (a*x**2 + b, lambda t, u, v: u*t**2 + v),
        (a*x**2 + b*x + 1, lambda t, u, v: u*t**2 + v*t + 1),
        (a*x**2 + x + b, lambda t, u, v: u*t**2 + t + v),
    ]
    for e, function in cases:
        for op, compare in _OPERATORS.items():
            found = solve(_relation(e, op), x, domain=Reals)
            _solved(found)
            for first in values:
                at_first = found.subs(a, _rational(first))
                assert isinstance(at_first, Set)
                for second in values:
                    at_value = at_first.subs(b, _rational(second))
                    assert isinstance(at_value, Set), (found, first, second)
                    for point, inside in zip(_POINTS, members(at_value, _POINTS)):
                        assert inside == compare(function(point, first, second), Fraction(0)), \
                            (found, first, second, at_value, point)


def test_an_irrational_boundary() -> None:
    found = solve((r**2 - 2)*x < 1, x, domain=Reals)
    _check(found, r, lambda t, v: (v**2 - 2)*t < 1)
    at_boundary = found.subs(r, sqrt(2))
    assert at_boundary == Reals
    assert found.subs(r, -sqrt(2)) == Reals
    assert solve((r**2 - 2)*x > 1, x, domain=Reals).subs(r, sqrt(2)) == EmptySet
    assert found.subs(r, Rational(7, 5)) == interval(-Rational(25), oo, True, True)


def test_the_grid_oracle_agrees_with_contains() -> None:
    # the membership by bisection which the oracles of these tests use, against Set.contains at each
    # point: ends which are rational, irrational, infinite, open and closed, and finite sets
    sets: list[Set] = [
        Reals, EmptySet, interval(-1, 1), interval(-1, 1, True, True), interval(-oo, Rational(1, 3), True, False),
        interval(-sqrt(2), sqrt(3), False, True), interval((1 - sqrt(5))/2, oo, True, True),
        union(interval(-3, -sqrt(2), True, True), interval(Rational(1, 4), 2, True, False), finite_set(-6, sqrt(2), 3)),
        finite_set(Rational(-1, 3), Rational(1, 7), sqrt(5) - 2), union(interval(-oo, -4, True, True), interval(4, oo)),
    ]
    for found in (solve(r*x**2 + x - 1 >= 0, x, domain=Reals), solve((r - 1)*x**2 + r*x + 1 > 0, x, domain=Reals)):
        for value in _VALUES[::5]:
            at_value = found.subs(r, _rational(value))
            assert isinstance(at_value, Set)
            sets.append(at_value)
    for members_of in sets:
        assert members(members_of, _POINTS) == slow_members(members_of, _POINTS), members_of


def test_an_inequality_under_a_statement_with_the_parameter_in_its_bound() -> None:
    # the statement was not read as a region: solve(x**2 < 4, x, x < r, domain=Reals) was
    # ConditionSet(x, (r > x) & (x**2 < 4), Reals)
    assert solve(x**2 < 4, x, x < r, domain=Reals) == union(
        condition_set(x, (r <= 2) & (r > -2), interval(-2, r, True, True)),
        condition_set(x, r > 2, interval(-2, 2, True, True)))
    # (without a domain the statement makes the unknown and the parameter real)
    assert solve(x**2 < 4, x, x < a) == solve(x**2 < 4, x, x < a, domain=Reals)
    inequalities: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
        (lambda p: x**2 - 4, lambda t, v: t**2 - 4),
        (lambda p: x**3 - x, lambda t, v: t**3 - t),
        (lambda p: x**2 - 2*x - 2 - p, lambda t, v: t**2 - 2*t - 2 - v),
        (lambda p: Abs(x) - 2, lambda t, v: abs(t) - 2),
        (lambda p: Abs(x - p) - 1, lambda t, v: abs(t - v) - 1),
    ] + _LINEAR[:3] + _QUADRATIC[:5] + [_QUADRATIC[11]]
    bounds: list[tuple[Callable[[Symbol], list[Boolean]], Callable[[Fraction, Fraction], bool]]] = [
        (lambda p: [x < p], lambda t, v: t < v),
        (lambda p: [x >= p - 1], lambda t, v: t >= v - 1),
        (lambda p: [x <= 2*p, x > -1], lambda t, v: t <= 2*v and t > -1),
        (lambda p: [x > -p, x < p], lambda t, v: -v < t < v),
    ]
    for build, function in inequalities:
        for op, compare in (('<', _OPERATORS['<']), ('>=', _OPERATORS['>='])):
            for statements, inside in bounds:
                found = solve(_relation(build(r), op), x, statements(r), domain=Reals)
                _check(found, r, lambda t, v: inside(t, v) and compare(function(t, v), Fraction(0)))


def test_the_sign_of_a_root_over_a_denominator_with_the_parameter() -> None:
    # the root (-b + sqrt(d))/(2*a) of a quadratic with the parameter in its leading coefficient
    # beside the end of a region: the comparison was written on the real and imaginary parts of the
    # quotient (and the answer was not a set at some values of the parameter)
    e = (r + sqrt(12 - 3*r**2) + 2)/(2*r**2 + 2*r - 4)
    for op, compare in _OPERATORS.items():
        statement = sign_statement(e, op)
        assert not statement.has(Re) and not statement.has(Im), statement
        for value in _VALUES:
            radicand = 12 - 3*value**2
            denominator = 2*value**2 + 2*value - 4
            expected = radicand >= 0 and denominator != 0 and compare(
                Fraction((float(value) + float(radicand)**0.5 + 2)/float(denominator)), Fraction(0))
            assert (statement.subs(r, _rational(value)) == true) == expected, (op, value, statement)
    found = solve(x**2*(r**2 + r - 2) + x*(-r - 2) + 1 <= 0, x, x >= 0, domain=Reals)
    _check(found, r, lambda t, v: t >= 0 and (v**2 + v - 2)*t**2 - (v + 2)*t + 1 <= 0)


def test_a_discriminant_of_one_sign_for_every_value_of_the_parameter() -> None:
    # a number for leading coefficient and a discriminant which is zero or negative whatever the
    # parameter: these were left unsolved too (ConditionSet(x, (r + x)**2 > 0, Reals))
    assert solve((x + r)**2 > 0, x, domain=Reals) == union(interval(-oo, -r, True, True), interval(-r, oo, True, True))
    assert solve((x + r)**2 <= 0, x, domain=Reals) == finite_set(-r)
    assert solve(x**2 + r**2 + 1 > 0, x, domain=Reals) == Reals
    assert solve(x**2 + r**2 + 1 <= 0, x, domain=Reals) == EmptySet
    cases: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
        (lambda p: (x + p)**2, lambda t, v: (t + v)**2),
        (lambda p: x**2 + p**2 + 1, lambda t, v: t**2 + v**2 + 1),
        (lambda p: -x**2 + 2*p*x - p**2, lambda t, v: -(t - v)**2),
        (lambda p: x - p**2 - p - 1, lambda t, v: t - v**2 - v - 1),
    ]
    for build, function in cases:
        for op, compare in _OPERATORS.items():
            found = solve(_relation(build(r), op), x, domain=Reals)
            _check(found, r, lambda t, v: compare(function(t, v), Fraction(0)))
            found = solve(_relation(build(r), op), x, x < r, domain=Reals)
            _check(found, r, lambda t, v: t < v and compare(function(t, v), Fraction(0)))
