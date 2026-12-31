"""Limits with bounded oscillations: the exact bounds of the accumulation
points, against the values of the functions at large arguments."""
from __future__ import annotations

import random
from typing import Callable

import mpmath

from sympy_extras.core import Expr, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import (abs_, acos, asinh, atan, cos, cosh, exp, floor, frac, log, max_, min_, sign, sin,
                                    sinh, tan, tanh)

x = Symbol('x')
Numeric = Callable[[mpmath.mpf], mpmath.mpf]


def _value(e: Expr) -> mpmath.mpf:
    return mpmath.mpf(str(e.evalf(25)))


def _sampled(f: Numeric, start: int) -> tuple[mpmath.mpf, mpmath.mpf]:
    """The least and the greatest value on points after ``start``."""
    generator = random.Random(1)
    with mpmath.workdps(30):
        values = [f(mpmath.mpf(start) + mpmath.mpf(generator.random())*60) for _ in range(3000)]
    return min(values), max(values)


def test_exact_bounds() -> None:
    # Abs(sin(x)) had the limit Abs(AccumBounds(-1, 1)), sin(x)**2 + cos(x)**2 had AccumBounds(0, 2), the
    # sum of sin(x) and cos(x) AccumBounds(-2, 2): SymPy 1.14 answers the same
    half = Rational(1, 2)
    s, c = mpmath.sin, mpmath.cos
    cases: list[tuple[Expr, Numeric]] = [
        (abs_(sin(x)), lambda t: abs(s(t))),
        (abs_(2*sin(x) + 1), lambda t: abs(2*s(t) + 1)),
        (abs_(sin(x))**3, lambda t: abs(s(t))**3),
        (sqrt(abs_(sin(x))), lambda t: mpmath.sqrt(abs(s(t)))),
        ((2*sin(x) + 1)**4, lambda t: (2*s(t) + 1)**4),
        (sqrt(2 + sin(x)), lambda t: mpmath.sqrt(2 + s(t))),
        (exp(-sin(x)), lambda t: mpmath.exp(-s(t))),
        (2**sin(x), lambda t: 2**s(t)),
        (log(2 + sin(x)), lambda t: mpmath.log(2 + s(t))),
        (cos(2*sin(x)), lambda t: c(2*s(t))),
        (atan(sin(x)), lambda t: mpmath.atan(s(t))),
        (acos(sin(x)), lambda t: mpmath.acos(s(t))),
        (sinh(sin(x)), lambda t: mpmath.sinh(s(t))),
        (cosh(sin(x) + 2), lambda t: mpmath.cosh(s(t) + 2)),
        (asinh(sin(x)), lambda t: mpmath.asinh(s(t))),
        (sign(sin(x)), lambda t: mpmath.sign(s(t))),
        (frac(sin(x)), lambda t: mpmath.frac(s(t))),
        (frac(sin(x)/4 + half), lambda t: mpmath.frac(s(t)/4 + half.p/mpmath.mpf(half.q))),
        (max_(sin(x), 0), lambda t: max(s(t), mpmath.mpf(0))),
        (min_(sin(x), 0), lambda t: min(s(t), mpmath.mpf(0))),
        (atan(x) + sin(x), lambda t: mpmath.atan(t) + s(t)),
        (sin(x) + cos(x), lambda t: s(t) + c(t)),
        (sin(x)*cos(x), lambda t: s(t)*c(t)),
        (sin(x) - sin(x + 1), lambda t: s(t) - s(t + 1)),
        (sin(x)**2 + cos(x), lambda t: s(t)**2 + c(t)),
        (sin(x) + cos(2*x), lambda t: s(t) + c(2*t)),
        (sin(x)*sin(2*x), lambda t: s(t)*s(2*t)),
        (cos(x)**3 - cos(x), lambda t: c(t)**3 - c(t)),
        (sin(x)/(2 + cos(x)), lambda t: s(t)/(2 + c(t))),
        ((2 + sin(x))/(3 + cos(x)), lambda t: (2 + s(t))/(3 + c(t))),
        (1/(2 + sin(x) + cos(x)), lambda t: 1/(2 + s(t) + c(t))),
        (exp(sin(x) + cos(x)), lambda t: mpmath.exp(s(t) + c(t))),
        (sin(2*x)/sin(x), lambda t: s(2*t)/s(t)),
        (x*(sin(x + 1/x) - sin(x)), lambda t: t*(s(t + 1/t) - s(t))),
        (cos(x)*cos(x + 1/x), lambda t: c(t)*c(t + 1/t)),
        (tanh(x*sin(x)), lambda t: mpmath.tanh(t*s(t))),
    ]
    for e, f in cases:
        found = limit(e, x, oo)
        assert isinstance(found, AccumBounds), e
        low, high = _sampled(f, 10**7)
        least, most = _value(found.min), _value(found.max)
        size = 1 + abs(least) + abs(most)
        assert least - 1e-6*size <= low and high <= most + 1e-6*size, (e, found, low, high)
        assert low - least < 0.02*size and most - high < 0.02*size, (e, found, low, high)


def test_a_constant_behind_the_waves() -> None:
    assert limit(sin(x)**2 + cos(x)**2, x, oo) == 1
    a = Symbol('a', real=True)
    assert limit(sin(x)**2 + cos(x)**2 + a, x, oo) == a + 1
    assert limit(sin(sqrt(x + 1)) - sin(sqrt(x)), x, oo) == 0
    assert limit(x*(sin(x + 1/x) - sin(x) - cos(x)/x), x, oo) == 0
    assert limit(sign(sin(x) + 2), x, oo) == 1 and limit(sign(sin(x) - 2), x, oo) == -1
    # exp(x*log(b)) and the series of atan at infinity raised, or mixed the logarithms of the bounds
    assert limit((Rational(1, 2) + sin(x)/4)**x, x, oo) == 0
    assert limit(atan(2*x + x*sin(x)), x, oo) == pi/2
    assert limit(atan(x*(1 + sin(x))), x, oo) == AccumBounds(0, pi/2)


def test_from_the_left() -> None:
    # exp(AccumBounds(0, 2)) was taken at -AccumBounds(0, 2) from the left: AccumBounds(exp(-2), 1), where
    # the values of exp(sin(1/x) + 1) are in [1, exp(2)] (SymPy 1.14 has the same error)
    for direction in '+-':
        assert limit(exp(sin(1/x) + 1), x, 0, direction) == AccumBounds(1, exp(Integer(2)))
    # the sign of x matters here
    assert limit(exp(x*log(sin(1/x) + 1)), x, 0, '-') == AccumBounds(1, oo)
    assert limit(exp(x*log(sin(1/x) + 1)), x, 0, '+') == AccumBounds(0, 1)


def test_unbounded_powers() -> None:
    # these raised TypeError ("the order oo*sign(AccumBounds(-1, 1)) + 2 is not a number")
    assert limit(exp(x*sin(x)), x, oo) == AccumBounds(0, oo)
    assert limit((2 + sin(x))**x, x, oo) == AccumBounds(1, oo)
    assert limit((2 + sin(x))**(-x), x, oo) == AccumBounds(0, 1)
    assert limit(x**(sin(x) - 2), x, oo) == 0
    assert limit(x*abs_(sin(x)), x, oo) == AccumBounds(0, oo)


def test_poles_on_the_way() -> None:
    # a pole of the oscillation next to a term which tends to 0 or to oo: every value is taken on the way
    # (exp(-x)*tan(x) had the limit 0, (x + tan(x))/x the limit 1, x + tan(x) the limit oo)
    for e in ((x + tan(x))/x, x + tan(x), 1/(x + tan(x)), tan(x)/x + sin(x), x + log(1 + sin(x))):
        assert isinstance(limit(e, x, oo), Limit), e
    assert limit(exp(-x)*tan(x), x, oo) == limit(-tan(x)/x, x, oo) == limit(1/(x*sin(x)), x, oo) == AccumBounds(-oo, oo)
    assert limit(exp(-x)/(1 + cos(x)), x, oo) == limit(1/(x*sin(x)**2), x, oo) == AccumBounds(0, oo)
    assert limit(log(1 + sin(x))/x, x, oo) == AccumBounds(-oo, 0)
    with mpmath.workdps(400):
        # (the value -2 is taken next to the point where sin(x) is -1)
        pole = 63*mpmath.pi/2 + 8*mpmath.pi
        near = pole + mpmath.acos(1 - mpmath.exp(-2*pole))
        assert abs(mpmath.log(1 + mpmath.sin(near))/near + 2) < 1e-6
    assert limit(tan(x), x, oo) == limit(tan(x) + 1/x, x, oo) == AccumBounds(-oo, oo)
    assert limit(atan(tan(x)), x, oo) == AccumBounds(-pi/2, pi/2)
    # 1/y over [0, 1] when y is negative at times: (1, oo) was the answer
    assert isinstance(limit(1/(sin(x)**2 - 1/x), x, oo), Limit)
    assert (sin(x)**2 - 1/x).subs(x, 1000*pi).evalf() < 0
    assert limit(1/(sin(x)**2 + 1/x), x, oo) == limit(1/sin(x)**2, x, oo) == AccumBounds(1, oo)
    # x**2*(1 + sin(x)) - x is -x where sin(x) is -1: (0, oo) was the answer
    assert limit(x**2*(1 + sin(x)) - x, x, oo) == AccumBounds(-oo, oo)
    assert limit(x*(1 + sin(x)), x, oo) == AccumBounds(0, oo)


def test_jumps_stay() -> None:
    # 0 at an end of the bounds of the argument: the sign may be 0, or the other one, on the way
    assert not isinstance(limit(sign(sin(x)**2 - 1/x), x, oo), AccumBounds)
    # floor(sin(x)) takes -1, 0 and 1 (at pi/2 + 2*pi*k), its accumulation values: the hull is exact (series round,
    # task LM; it was floor(AccumBounds(-1, 1)))
    assert limit(floor(sin(x)), x, oo) == AccumBounds(-1, 1)


def test_waves_inside_functions_with_a_vanishing_term() -> None:
    # sqrt(2) and sqrt(2) + 1 and sqrt(2): the series of atan(sin(x)) by logarithms of complex bounds, which cancel
    low, high = sqrt(2 - pi/4), sqrt(2 + pi/4)
    assert limit(sqrt(atan(sin(x + 1/x)) + 2) - exp(-x), x, oo) == AccumBounds(low, high)
    assert limit(sqrt(atan(sin(x)) + 2) + 1 - 2*exp(-x), x, oo) == AccumBounds(low + 1, high + 1)
    assert limit(sqrt(atan(x*sin(x)) + 2), x, oo) != sqrt(2)
    # RecursionError
    from sympy_extras.functions import besselj, erf
    assert limit(erf(sin(x)) + exp(-x), x, oo) == AccumBounds(-erf(1), erf(1))
    assert isinstance(limit(besselj(0, sin(x)), x, oo), Limit)
    # (values next to the limit, for a convergent one)
    assert limit(sin(x)/x + atan(x), x, oo) == pi/2
    # CoercionFailed
    assert limit(cos(2*x) - cos(x + 1/x) + atan(3), x, oo) == AccumBounds(Rational(-9, 8) + atan(3), 2 + atan(3))
