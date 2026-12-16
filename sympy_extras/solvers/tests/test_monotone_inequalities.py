"""Tests of the inequalities ``q(x) + c op 0`` with a monotone
polynomial ``q`` of odd degree and a parameter in ``c``: ``solve(x**3 -
a > 0, x, domain=Reals)`` was ``ConditionSet(x, a - x**3 < 0, Reals)``,
and so were ``x**3 + x - a > 0`` and ``x**5 - a < 0``. The solutions
are the half-line from the one real root: the real ``n``-th root of a
binomial by cases on the sign of its radicand (``a**(1/3)`` under ``a
>= 0``, ``-(-a)**(1/3)`` under ``a < 0``), the indexed real root of
another polynomial.

The oracle is independent of the solver: each left side is a Python
function of two ``Fraction``, evaluated exactly at the points of a grid
for each value of the parameter, on both sides of the values at which
the root is a point of the grid and on them (cubes and fifth powers)."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import Set, interval, union
from sympy_extras.solvers.tests._grid import members

x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)

_POINTS = sorted(set([Fraction(k, 4) for k in range(-16, 17)] + [Fraction(k, 3) for k in (-8, -4, -2, -1, 1, 2, 4, 8)]
                     + [Fraction(-50), Fraction(50)]))
#: the values of the parameter: cubes, fifth powers and values of x**3 + x at points of the grid (the root
#: is a point there), and values between them
_VALUES = sorted(set([Fraction(k, 2) for k in range(-8, 9)] + [Fraction(k) for k in (-32, -27, -10, 10, 27, 32, 64, -64)]
                     + [Fraction(1, 8), Fraction(-1, 8), Fraction(27, 8), Fraction(-27, 64), Fraction(1, 32),
                        Fraction(5, 8), Fraction(-5, 8), Fraction(1, 100), Fraction(-1, 100), Fraction(30), Fraction(-2)]))

_OPERATORS: dict[str, Callable[[Fraction], bool]] = {
    '<': lambda v: v < 0, '<=': lambda v: v <= 0, '>': lambda v: v > 0, '>=': lambda v: v >= 0}


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _relation(e: Expr, op: str) -> Boolean:
    return {'<': e < 0, '<=': e <= 0, '>': e > 0, '>=': e >= 0}[op]


#: the left sides ``f(x, p)`` of ``f op 0``, and the same functions of two fractions
_SIDES: list[tuple[Callable[[Symbol, Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
    (lambda u, p: u**3 - p, lambda t, v: t**3 - v),
    (lambda u, p: u**3 + u - p, lambda t, v: t**3 + t - v),
    (lambda u, p: u**5 - p, lambda t, v: t**5 - v),
    (lambda u, p: p - 2*u**3 + 1, lambda t, v: v - 2*t**3 + 1),
    (lambda u, p: -u**5 - u**3 - p, lambda t, v: -t**5 - t**3 - v),
    (lambda u, p: u**3 - 3*u**2 + 3*u - p, lambda t, v: t**3 - 3*t**2 + 3*t - v),
    (lambda u, p: u**3 + p**2 - 4, lambda t, v: t**3 + v**2 - 4),
]


def _solved(found: Set) -> bool:
    return not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet))


def test_a_monotone_polynomial_inequality_with_a_parameter_is_solved_by_its_real_root() -> None:
    # was ConditionSet(x, a - x**3 < 0, Reals)
    assert solve(x**3 - a > 0, x, domain=Reals) == union(
        condition_set(x, a >= 0, interval(a**Rational(1, 3), oo, True, True)),
        condition_set(x, a < 0, interval(-(-a)**Rational(1, 3), oo, True, True)))
    for build, value_at in _SIDES:
        for op in _OPERATORS:
            for parameter, domain in ((a, Reals), (r, None), (a, None)):
                found = solve(_relation(build(x, parameter), op), x, domain=domain)
                assert _solved(found), found
                for value in _VALUES:
                    at_value = found.subs(parameter, _rational(value))
                    assert isinstance(at_value, Set), (found, value)
                    expected = [_OPERATORS[op](value_at(p, value)) for p in _POINTS]
                    assert members(at_value, _POINTS) == expected, (found, value, at_value)


def test_the_real_root_of_a_negative_number_is_not_the_principal_one() -> None:
    # x**3 > -8: the bound is -2, where the principal cube root of -8 is 1 + sqrt(3)*I
    found = solve(x**3 - r > 0, x)
    assert found.subs(r, -8) == interval(-2, oo, True, True)
    assert found.subs(r, 8) == interval(2, oo, True, True)
    assert found.subs(r, 0) == interval(0, oo, True, True)
    assert solve(x**5 - r <= 0, x).subs(r, -32) == interval(-oo, -2)


def test_under_a_statement_on_the_unknown() -> None:
    found = solve(x**3 - r > 0, x, x < 2)
    assert _solved(found), found
    for value in _VALUES:
        at_value = found.subs(r, _rational(value))
        assert isinstance(at_value, Set), (found, value)
        assert members(at_value, _POINTS) == [p**3 - value > 0 and p < 2 for p in _POINTS], (found, value, at_value)


def test_a_polynomial_which_is_not_monotone_is_solved_by_cases() -> None:
    # x**3 - 3*x has two turning points: one root or three, by the value of the parameter (both were left
    # unsolved; see test_higher_inequalities)
    assert _solved(solve(x**3 - 3*x - r > 0, x))
    assert _solved(solve(x**4 - r > 0, x, domain=Reals))
    assert solve(x**3 - Integer(8) > 0, x) == interval(2, oo, True, True)
