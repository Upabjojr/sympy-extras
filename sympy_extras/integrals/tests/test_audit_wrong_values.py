"""Regression tests of the wrong values which a random audit of
:func:`~sympy_extras.integrals.definite.definite_integral` and
:func:`~sympy_extras.integrals.indefinite.indefinite_integral` found
(December 2026): every value is compared with mpmath's quadrature, or an
antiderivative with a difference quotient, at sample values of the
parameters inside every case and at the isolated values."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import cos, exp, sin
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral

x = Symbol('x')
a = Symbol('a', real=True)


def _value_at(value: Expr, at: Rational) -> Optional[complex]:
    """The number ``value`` gives at ``a = at``; ``None`` for the
    unevaluated integral."""
    found = value.subs({a: at})
    if found.has(Integral):
        return None
    assert not found.has(nan, zoo, oo), (value, at, found)
    number = numeric_value(found, 80)
    assert number is not None, (value, at)
    return complex(number)


def _check(value: Expr, f: Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf], at: Rational) -> None:
    found = _value_at(value, at)
    assert found is not None, (value, at)
    with mpmath.workdps(30):
        s = mpmath.mpf(at.p) / at.q
        expected = complex(mpmath.quad(lambda t: f(t, s), [0, 1, mpmath.inf]))
    assert abs(found - expected) < 1e-9 * (1 + abs(expected)), (value, at, found, expected)


def test_zeros_of_a_periodic_denominator_inside_the_strip() -> None:
    # pi*a/sin(pi*a), the value for -1 < a < 1, had no case at a = 0
    # (nan there, where the integral is 1): the zeros of sin(pi*a) are
    # infinitely many, and only those inside the strip of the condition
    # are isolated values of the case
    value = definite_integral(x**a / (1 + x)**2, (x, 0, oo))
    for at in (Integer(0), Rational(1, 3), Rational(-2, 3)):
        _check(value, lambda t, s: t**s / (1 + t)**2, at)
    # pi*(1 - a)/(4*cos(pi*a/2)) for -1 < a < 3 at a = 1 (0/0, the integral is 1/2)
    value = definite_integral(x**a / (x**2 + 1)**2, (x, 0, oo))
    for at in (Integer(1), Integer(0), Rational(5, 2)):
        _check(value, lambda t, s: t**s / (t**2 + 1)**2, at)
    # a condition written with Max and Min: Max(0, a) < Min(1, a + 1); the
    # value pi*(2**a - 1)/sin(pi*a) at a = 0 is log(2)
    value = definite_integral(x**a / ((x + 1) * (x + 2)), (x, 0, oo))
    for at in (Integer(0), Rational(1, 2), Rational(-1, 2)):
        _check(value, lambda t, s: t**s / ((t + 1) * (t + 2)), at)


def _fourier(f: Callable[[mpmath.mpf], mpmath.mpc], omega: int) -> complex:
    with mpmath.workdps(30):
        return complex(mpmath.quadosc(f, [-mpmath.inf, 0], omega=omega)
                       + mpmath.quadosc(f, [0, mpmath.inf], omega=omega))


def test_cosine_transform_of_a_rational_function_with_complex_coefficients() -> None:
    # the value was the real part of the residue sum, right only for a real
    # rational factor: -pi*exp(-6)/2 + sqrt(3)*pi*exp(-3*sqrt(3))/3, the
    # integral of the real part of the integrand alone
    value = definite_integral((1 + I * x**2) * cos(3 * x) / ((x**2 + 3) * (x**2 + 4)), (x, -oo, oo))
    found = numeric_value(value, 80)
    assert found is not None
    expected = _fourier(lambda t: (1 + 1j * t**2) * mpmath.cos(3 * t) / ((t**2 + 3) * (t**2 + 4)), 3)
    assert abs(complex(found) - expected) < 1e-12, (value, expected)
    value = definite_integral((x + I) * sin(2 * x) / ((x**2 + 1) * (x**2 + 4)), (x, -oo, oo))
    found = numeric_value(value, 80)
    assert found is not None
    expected = _fourier(lambda t: (t + 1j) * mpmath.sin(2 * t) / ((t**2 + 1) * (t**2 + 4)), 2)
    assert abs(complex(found) - expected) < 1e-12, (value, expected)


def test_differentiation_in_a_parameter_which_may_be_complex() -> None:
    # -Ei(-a) was the value under Abs(arg(a)) < pi/2: the primitive in the
    # parameter was taken along the real line, across the cut of Ei(-a),
    # and off it the value was wrong by I*pi (at a = 1 - I the integral is
    # expint(1, 1 - I) = 0.00028 + 0.17932*I)
    p = Symbol('p')
    value = definite_integral(exp(-p / x) / x, (x, 0, 1))
    with mpmath.workdps(30):
        for at, point in ((1 - I, mpmath.mpc(1, -1)), (Integer(2), mpmath.mpf(2))):
            found = value.subs({p: at})
            if found.has(Integral):
                # not claimed there: right
                continue
            number = numeric_value(found, 80)
            assert number is not None, (value, at)
            expected = mpmath.quad(lambda t: mpmath.exp(-point / t) / t, [0, 1])
            assert abs(complex(number) - complex(expected)) < 1e-12, (value, at, number, expected)
    # the value for real a > 0 is still given
    positive = Symbol('q', positive=True)
    value = definite_integral(exp(-positive / x) / x, (x, 0, 1))
    assert not value.has(Integral), value


def test_divergent_integral_times_a_parameter_at_its_zero() -> None:
    # oo*a, the integral of a*exp(1/x) over (0, 1), was nan at a = 0,
    # where the integrand is 0 and so is the integral
    for f, lower, upper in ((a * exp(1 / x), Integer(0), Integer(1)), (a * x * exp(x), Integer(0), oo),
                            ((a**2 - 1) / x, Integer(0), Integer(1))):
        value = definite_integral(f, (x, lower, upper))
        for at in (Integer(0), Integer(1), Integer(-1)):
            if f.subs({a: at}) == 0:
                assert value.subs({a: at}) == 0, (f, value, at)
        assert value.subs({a: Integer(2)}) == oo, (f, value)
        assert value.subs({a: Integer(-2)}) in (oo, -oo), (f, value)


def _slope(F: Expr, at: Rational) -> complex:
    """The difference quotient of ``F`` in ``x`` at ``at``, at 60 digits."""
    h = Rational(1, 10**20)
    plus = numeric_value(F.subs({x: at + h}), 200)
    minus = numeric_value(F.subs({x: at - h}), 200)
    assert plus is not None and minus is not None, (F, at)
    with mpmath.workdps(60):
        return complex((plus - minus) / (2 * (mpmath.mpf(1) / 10**20)))


def test_antiderivative_where_a_radical_base_vanishes_on_an_interval() -> None:
    # (x + sqrt(a + x**2))**2/8 - a**2/(8*(x + sqrt(a + x**2))**2) + ... was
    # the antiderivative of sqrt(x**2 + a) for every a: at a = 0 it is
    # (x + Abs(x))**2/8, constant for x < 0 where the integrand is -x
    p = Symbol('p')
    for f, expected in ((sqrt(x**2 + p), lambda t: abs(t)), (x**2 * sqrt(x**2 + p), lambda t: t**2 * abs(t))):
        F = indefinite_integral(f, x).subs({p: Integer(0)})
        for at in (Rational(-3, 2), Rational(5, 7)):
            slope = _slope(F, at)
            value = float(expected(float(at)))
            assert abs(slope - value) < 1e-12, (f, F, at, slope)
