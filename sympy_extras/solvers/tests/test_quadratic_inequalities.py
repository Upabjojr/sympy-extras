"""Tests of the inequalities which are quadratic in the unknown with a
real parameter, and of those which are quadratic in ``Abs(x)`` or mix
``Abs`` with a quadratic: ``x**2 - 1 < r`` was ``ConditionSet(x, r >
x**2 - 1, Reals)``, and so were ``Abs(x**2 - 1) < r``, ``x**2 - Abs(x) -
r > 0``, ``Abs(x)**2 - 3*Abs(x) + r < 0``. They are intervals under
conditions on the parameter now.

The oracle is independent of the solver: each function is written again
as a Python function of two ``Fraction``, and at each value of the
parameter the membership of the points of a grid in the solution set (by
substitution, which evaluates the conditions and the intervals) is
compared with the inequality evaluated exactly at the point. The values
of the parameter are on both sides of every value at which the shape of
the solution set changes (the zeros of the discriminants, the values at
which a root meets the end of a region) and on these values."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.core.relational import Ge, Gt, Le, Lt
from sympy_extras.functions import Abs
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import EmptySetClass, Intersection, Interval, Set, Union as SetUnion, interval
from sympy_extras.solvers.solvers import sign_statement
from sympy_extras.solvers.tests._grid import members

x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)

_POINTS = sorted(set(
    [Fraction(k, 4) for k in range(-16, 17)] + [Fraction(k, 3) for k in (-8, -4, -2, -1, 1, 2, 4, 8)]
    + [Fraction(k, 10) for k in (-31, -29, -21, -19, -11, -9, -1, 1, 9, 11, 19, 21, 29, 31)] + [Fraction(-6), Fraction(6)]))
_VALUES = [Fraction(k, 2) for k in range(-8, 9)] + [Fraction(k, 4) for k in (-13, -9, -5, -3, -1, 1, 3, 5, 9, 13)] \
    + [Fraction(1, 3), Fraction(-7, 3), Fraction(-1, 100), Fraction(1, 100), Fraction(99, 100), Fraction(101, 100)]

_OPERATORS: dict[str, Callable[[Fraction, Fraction], bool]] = {
    '<': lambda p, q: p < q, '<=': lambda p, q: p <= q, '>': lambda p, q: p > q, '>=': lambda p, q: p >= q}


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _check(found: Set, parameter: Symbol, holds: Callable[[Fraction, Fraction], bool]) -> None:
    """The set at each value of the parameter is the set of the points
    at which ``holds(point, value)``."""
    assert not found.has(Intersection), found
    assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), found
    for value in _VALUES:
        at_value = found.subs(parameter, _rational(value))
        assert isinstance(at_value, Set), (found, value)
        # (the membership of the sorted points by bisection on the ends of the intervals, exactly: see _grid)
        for point, inside in zip(_POINTS, members(at_value, _POINTS)):
            assert inside == holds(point, value), (found, value, at_value, point)


def _relation(e: Expr, op: str) -> Boolean:
    return {'<': Lt, '<=': Le, '>': Gt, '>=': Ge}[op](e, 0)


#: the left sides ``f(x, p)`` of ``f op 0``, and the same functions of two fractions
_QUADRATICS: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
    (lambda p: x**2 - 1 - p, lambda t, v: t**2 - 1 - v),
    (lambda p: x**2 - x - p, lambda t, v: t**2 - t - v),
    (lambda p: x**2 - p*x, lambda t, v: t**2 - v*t),
    (lambda p: (x - p)*(x - 1), lambda t, v: (t - v)*(t - 1)),
    (lambda p: x**2 - p*x + 1, lambda t, v: t**2 - v*t + 1),
    (lambda p: p - x**2, lambda t, v: v - t**2),
    (lambda p: -2*x**2 + p*x + 1, lambda t, v: -2*t**2 + v*t + 1),
    (lambda p: x**2 - 2*p*x + p**2 - 1, lambda t, v: t**2 - 2*v*t + v**2 - 1),
    (lambda p: x**2 + 2*x + p**2, lambda t, v: t**2 + 2*t + v**2),
]

_WITH_ABS: list[tuple[Callable[[Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
    (lambda p: Abs(x**2 - 1) - p, lambda t, v: abs(t**2 - 1) - v),
    (lambda p: Abs(x)**2 - p*Abs(x), lambda t, v: abs(t)**2 - v*abs(t)),
    (lambda p: x**2 - Abs(x) - p, lambda t, v: t**2 - abs(t) - v),
    (lambda p: Abs(x**2 - p) - 1, lambda t, v: abs(t**2 - v) - 1),
    (lambda p: x**2 - 2*Abs(x - 1) - p, lambda t, v: t**2 - 2*abs(t - 1) - v),
    (lambda p: Abs(x)**2 - 3*Abs(x) + p, lambda t, v: abs(t)**2 - 3*abs(t) + v),
    (lambda p: Abs(x**2 - x) - p*x, lambda t, v: abs(t**2 - t) - v*t),
    (lambda p: x*Abs(x) - 3*x + p, lambda t, v: t*abs(t) - 3*t + v),
]


def test_quadratic_inequalities_with_a_parameter() -> None:
    for index, (build, function) in enumerate(_QUADRATICS):
        for op, compare in _OPERATORS.items():
            # (a symbol without flags is a real number over the reals: the first ones with it too)
            for parameter in ((r, a) if index < 3 else (r,)):
                found = solve(_relation(build(parameter), op), x, domain=Reals)
                _check(found, parameter, lambda t, v: compare(function(t, v), Fraction(0)))


def test_the_natural_form_of_a_quadratic_inequality() -> None:
    assert solve(x**2 - 1 < r, x, domain=Reals) == condition_set(x, r > -1, interval(-sqrt(r + 1), sqrt(r + 1), True, True))
    # a discriminant which is a square: the roots without a radical, in their order
    found = solve(x**2 - r*x < 0, x, domain=Reals)
    assert found == condition_set(x, r > 0, interval(0, r, True, True)).union(
        condition_set(x, r < 0, interval(r, 0, True, True)))


def test_inequalities_with_abs_and_a_quadratic() -> None:
    # without a parameter (these were solved already)
    assert solve(Abs(x)**2 - 3*Abs(x) + 2 < 0, x, domain=Reals) == interval(-2, -1, True, True).union(
        interval(1, 2, True, True))
    for index, (build, function) in enumerate(_WITH_ABS):
        for op, compare in _OPERATORS.items():
            for parameter in ((r, a) if index < 3 else (r,)):
                found = solve(_relation(build(parameter), op), x, domain=Reals)
                _check(found, parameter, lambda t, v: compare(function(t, v), Fraction(0)))


def test_a_statement_on_the_unknown_beside_a_quadratic_inequality() -> None:
    for build, function in _QUADRATICS[:6] + _WITH_ABS[:4]:
        for op, compare in (('<', _OPERATORS['<']), ('>=', _OPERATORS['>='])):
            found = solve(_relation(build(r), op), x, x >= 0, domain=Reals)
            _check(found, r, lambda t, v: t >= 0 and compare(function(t, v), Fraction(0)))
            found = solve(_relation(build(r), op), x, [x > -2, x <= 1], domain=Reals)
            _check(found, r, lambda t, v: -2 < t <= 1 and compare(function(t, v), Fraction(0)))


def test_sign_statements_of_roots() -> None:
    # the comparisons of the ends of the intervals: a real factor which is not rational, a root beside
    # an expression in the parameter, two roots
    assert sign_statement(sqrt(2)*sqrt(r) - 1, '>') == (r - Rational(1, 2) > 0)
    assert sign_statement(r**Rational(1, 3) - 1, '>=') == (r - 1 >= 0)
    assert sign_statement(sqrt(r) - sqrt(r + 1), '>') == BooleanFalse()
    cases: list[tuple[Expr, Callable[[float], float]]] = [
        (sqrt(r) - sqrt(r + 1), lambda v: v**0.5 - (v + 1)**0.5),
        (2*sqrt(r) - sqrt(r + 3), lambda v: 2*v**0.5 - (v + 3)**0.5),
        (-sqrt(2)*sqrt(r) + sqrt(3 - r), lambda v: -(2*v)**0.5 + (3 - v)**0.5),
        (r/2 - sqrt(r**2/4 - 1), lambda v: v/2 - (v**2/4 - 1)**0.5),
        (sqrt(r) - r, lambda v: v**0.5 - v),
        (3 - 2**Rational(1, 3)*r**Rational(1, 3), lambda v: 3 - (2*v)**(1/3)),
    ]
    for e, function in cases:
        for op, compare in _OPERATORS.items():
            statement = sign_statement(e, op)
            for value in _VALUES:
                number: complex = function(float(value))
                # (the values at which the expression vanishes are rational, and exact in floats; the
                # root of a negative number is a complex number in Python)
                expected = not isinstance(number, complex) and compare(Fraction(number), Fraction(0))
                got = statement.subs(r, _rational(value))
                assert isinstance(got, (BooleanTrue, BooleanFalse)), (e, op, value, got)
                assert isinstance(got, BooleanTrue) == expected, (e, op, value, statement)


def test_an_interval_under_a_condition_is_not_empty_there() -> None:
    # [0, 1/2 - sqrt(r + 1/4)) was left under r > -1/4, and is empty for r >= 0: the condition that the
    # interval is not empty is joined where the two are a plain condition on the parameter
    quarter, half = Rational(1, 4), Rational(1, 2)
    found = solve(x**2 - Abs(x) - r > 0, x, domain=Reals)
    assert condition_set(x, (r > -quarter) & (r < 0), interval(0, half - sqrt(r + quarter), False, True)) in found.args
    assert condition_set(x, (r > -quarter) & (r < 0), interval(sqrt(r + quarter) - half, 0, True, True)) in found.args
    # an interval which is empty wherever its condition holds is left out: [0, -sqrt(r + 1/4) - 1/2)
    found = solve(x**2 - Abs(x) - r > 0, x, x >= 0, domain=Reals)
    assert not any(isinstance(piece, ConditionSet) and piece.base_set == interval(0, -sqrt(r + quarter) - half, False, True)
                   for piece in found.args)
    for build, _ in _QUADRATICS[:5] + _WITH_ABS:
        for op in ('<', '>='):
            for found in (solve(_relation(build(r), op), x, domain=Reals),
                          solve(_relation(build(r), op), x, [x > -2, x <= 1], domain=Reals)):
                for piece in (found.args if isinstance(found, SetUnion) else (found,)):
                    if not isinstance(piece, ConditionSet) or not isinstance(piece.base_set, Interval):
                        continue
                    for value in _VALUES:
                        if piece.condition.subs(r, _rational(value)) == BooleanTrue():
                            assert not isinstance(piece.base_set.subs(r, _rational(value)), EmptySetClass), \
                                (found, piece, value)
