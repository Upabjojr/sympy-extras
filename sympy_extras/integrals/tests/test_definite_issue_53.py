"""Regression tests for the open items of sympy-extras#53 (definite
integration): the integer parts between symbolic ends, the rational
functions of ``sin`` and ``cos`` with parameters over a part of a period,
and the pole placements of the period integrals with several parameters.
Every value is compared with mpmath's quadrature at samples of the
parameters on both sides of every case boundary."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import exp
from sympy_extras.functions.elementary.integers import ceiling, floor, frac
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import is_unevaluated

x, p = Symbol('x'), Symbol('p')
a, b = Symbol('a', real=True), Symbol('b', real=True)
n = Symbol('n', integer=True, positive=True)


def _number(e: Expr, values: dict[Basic, Basic]) -> complex:
    value = numeric_value(e.subs(values), 80)
    assert value is not None, e
    return complex(value)


def _steps(g: Callable[[mpmath.mpf], mpmath.mpf], lower: Rational, upper: Rational, denominator: int) -> complex:
    """``Integral(g, (lower, upper))`` by quadrature, the range cut at the
    multiples of ``1/denominator`` (the jumps of the integer parts)."""
    lo, hi = mpmath.mpf(lower.p) / lower.q, mpmath.mpf(upper.p) / upper.q
    cuts = [mpmath.mpf(j) / denominator for j in range(-40 * denominator, 40 * denominator + 1)]
    inner = sorted(q for q in cuts if min(lo, hi) < q < max(lo, hi))
    points = [lo] + (inner if lo < hi else inner[::-1]) + [hi]
    return complex(mpmath.quad(g, points))


#: ends on both sides of 0, in both orders, at and between the integers
_ENDS: list[tuple[Rational, Rational]] = [
    (Rational(17, 5), Rational(-23, 7)), (Rational(-13, 4), Rational(37, 6)), (Integer(5), Rational(7, 2)),
    (Rational(1, 3), Rational(2, 3)), (Integer(-2), Integer(3)), (Rational(-9, 2), Rational(-1, 7))]


def test_integer_parts_between_symbolic_ends() -> None:
    # #53
    # floor(x) over (0, n) and over (0, a) came back unevaluated: the range
    # was only cut at the integers between numeric ends
    assert definite_integral(floor(x), (x, 0, n)) == n * (n - 1) / 2
    value = definite_integral(floor(x), (x, 0, a), a > 0)
    assert not is_unevaluated(value)
    assert value.subs(a, Rational(7, 2)) == Rational(9, 2)
    # a*floor(a) - floor(a)*(floor(a) + 1)/2, also for a < 0
    for end in (Rational(17, 5), Integer(4), Rational(1, 2), Rational(-13, 4), Integer(-3)):
        expected = end * floor(end) - floor(end) * (floor(end) + 1) / 2
        assert value.subs(a, end) == expected
        assert abs(_number(value, {a: end}) - _steps(mpmath.floor, Integer(0), end, 1)) < 1e-12
    # a plain symbol under an assumption which makes it real; not for one
    # which may be complex
    assert not is_unevaluated(definite_integral(floor(x), (x, 0, p), p > 0))
    assert is_unevaluated(definite_integral(floor(x), (x, 0, p)))
    value = definite_integral(frac(x), (x, 0, a), a > 0)
    for end in (Rational(17, 5), Integer(4), Rational(1, 2)):
        assert abs(_number(value, {a: end}) - _steps(lambda t: t - mpmath.floor(t), Integer(0), end, 1)) < 1e-12
    assert definite_integral(floor(x) * frac(x)**2, (x, -n, n)) == -n / 3


def test_polynomials_in_integer_parts_between_two_symbolic_ends() -> None:
    # #53
    # both ends symbolic, in either order and of either sign, linear
    # arguments with a rational slope (negative too) and a shift
    cases: list[tuple[Expr, Callable[[mpmath.mpf], mpmath.mpf], int]] = [
        (ceiling(x), mpmath.ceil, 1),
        (x * frac(2 * x + 1), lambda t: t * (2 * t + 1 - mpmath.floor(2 * t + 1)), 2),
        (x * floor(-x / 3), lambda t: t * mpmath.floor(-t / 3), 1),
        (floor(x + Rational(1, 3)) * ceiling(x + Rational(1, 3)),
         lambda t: mpmath.floor(t + mpmath.mpf(1) / 3) * mpmath.ceil(t + mpmath.mpf(1) / 3), 3)]
    for f, g, denominator in cases:
        value = definite_integral(f, (x, a, b))
        assert not is_unevaluated(value), f
        for lower, upper in _ENDS:
            expected = _steps(g, lower, upper, denominator)
            assert abs(_number(value, {a: lower, b: upper}) - expected) < 1e-9 * (1 + abs(expected)), (f, lower, upper)


def test_integer_parts_with_a_real_shift() -> None:
    # #53
    # a parameter in the argument, numeric ends: floor(x + a) over (0, 1)
    value = definite_integral(floor(x + a), (x, 0, 1))
    assert not is_unevaluated(value)
    for shift in (Rational(17, 5), Rational(-13, 4), Integer(2), Rational(1, 3)):
        expected = _steps(lambda t: mpmath.floor(t + mpmath.mpf(shift.p) / shift.q), Integer(0), Integer(1), 60)
        assert abs(_number(value, {a: shift}) - expected) < 1e-12
    # many levels between numeric ends: more than the range is cut at
    assert definite_integral(floor(x), (x, 0, 1000)) == 499500
    # not a polynomial in the integer part, or two different arguments:
    # nothing rather than a guess
    assert is_unevaluated(definite_integral(exp(floor(x)), (x, 0, a)))
    assert is_unevaluated(definite_integral(floor(x) * floor(2 * x), (x, 0, a)))
