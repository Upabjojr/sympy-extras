"""Regression tests of the definite integrals of a logarithm over a
denominator which vanishes at 1, and of those whose value is a
dilogarithm:

- ``log(t**2)/(t**2 - 1)`` over ``(0, 1)`` and ``(0, oo)`` and
  ``log(t)/(t**2 - 1)`` over ``(1, oo)`` and ``(0, oo)`` came back
  unevaluated (the logarithm of a power was not split on a positive
  range, the change of variable ``t = 1/u`` gave up after the Mellin
  transform, and the range ``(0, oo)`` is not cut at the removable
  singularity 1);
- ``log(t**2 + a)/(t**2 - 1)`` with a real ``a`` converges at ``a = 0``
  only (elsewhere the pole at 1 has the residue ``log(a + 1)/2``): the
  value there is a case, the other values of ``a`` claim nothing;
- ``log(1 - a*t)/t`` over ``(0, 1)`` was ``-polylog(2,
  -a*exp_polar(I*pi))``, a polar number in a dilogarithm.

Every value is compared with mpmath's quadrature, on both sides of
every case and at the isolated values."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import ExpPolar, Piecewise, PolarLift, exp_polar, log, polylog
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.marichev import principal_polylogarithms

t = Symbol('t')
a = Symbol('a', real=True)


def _float(point: Rational) -> mpmath.mpf:
    return mpmath.mpf(point.p)/point.q


def _value_at(value: Expr, point: Optional[Rational] = None) -> Optional[complex]:
    """The number the value gives at the value of the parameter;
    ``None`` where it is the unevaluated integral, an infinity or
    undefined."""
    at = value if point is None else value.subs(a, point)
    assert not isinstance(at, Piecewise), (value, point)
    if at.has(Integral, oo, -oo, nan, zoo):
        return None
    number = numeric_value(at, 60)
    assert number is not None, (value, point)
    return complex(number)


def _close(found: Optional[complex], expected: complex, where: object) -> None:
    assert found is not None, where
    assert abs(found - expected) < 1e-9*max(1.0, abs(expected)), (where, found, expected)


def test_logarithm_of_a_power_over_a_removable_pole() -> None:
    integrand: Callable[[mpmath.mpf], mpmath.mpf] = lambda u: mpmath.log(u**2)/(u**2 - 1)
    found = definite_integral(log(t**2)/(t**2 - 1), (t, 0, 1))
    assert found == pi**2/4
    _close(_value_at(found), complex(mpmath.quad(integrand, [0, 0.5, 1])), found)
    found = definite_integral(log(t**2)/(t**2 - 1), (t, 0, oo))
    assert found == pi**2/2
    _close(_value_at(found), complex(mpmath.quad(integrand, [0, 0.5, 1, 2, mpmath.inf])), found)
    # other powers, on a range of positive numbers only
    found = definite_integral(log(t**3)/(t - 1), (t, 0, 1))
    assert found == pi**2/2
    _close(_value_at(found), complex(mpmath.quad(lambda u: mpmath.log(u**3)/(u - 1), [0, 0.5, 1])), found)


def test_logarithm_over_a_removable_pole_on_the_half_line() -> None:
    integrand: Callable[[mpmath.mpf], mpmath.mpf] = lambda u: mpmath.log(u)/(u**2 - 1)
    found = definite_integral(log(t)/(t**2 - 1), (t, 1, oo))
    assert found == pi**2/8
    _close(_value_at(found), complex(mpmath.quad(integrand, [1, 2, mpmath.inf])), found)
    found = definite_integral(log(t)/(t**2 - 1), (t, 0, oo))
    assert found == pi**2/4
    _close(_value_at(found), complex(mpmath.quad(integrand, [0, 0.5, 1, 2, mpmath.inf])), found)


def test_logarithm_with_a_parameter_over_a_pole_removable_at_one_value() -> None:
    for upper, value in ((Integer(1), pi**2/4), (oo, pi**2/2)):
        found = definite_integral(log(t**2 + a)/(t**2 - 1), (t, 0, upper))
        assert isinstance(found, Piecewise), found
        # the value at a = 0, where the pole at 1 is removable
        _close(_value_at(found, Integer(0)), complex(_value_at(value) or 0), found)
        assert found.subs(a, Integer(0)) == value
        # the integral diverges at the other values (the residue log(a + 1)/2 at the pole): no value
        # is claimed on either side of 0, nor where the logarithm is complex
        for point in (Rational(1, 2), Integer(2), Rational(-1, 2), Integer(-1), Integer(-3)):
            assert _value_at(found, point) is None, (found, point)


def test_dilogarithms_without_polar_numbers() -> None:
    values = [Integer(-3), Integer(-1), Rational(-1, 2), Integer(0), Rational(1, 2), Integer(1), Integer(2), Integer(5)]
    for sign in (-1, 1):
        # log(1 - a*t)/t and log(1 + a*t)/t: -polylog(2, a) and -polylog(2, -a) for every real a (beyond
        # the branch point, a > 1 for the first, the logarithm is the principal one and the value complex)
        found = definite_integral(log(1 + sign*a*t)/t, (t, 0, 1))
        assert found == -polylog(2, -sign*a), found
        assert not found.has(ExpPolar, PolarLift), found
        for point in values:
            s = sign*_float(point)
            ends = [0, 1] if s >= -1 else [0, -1/s, 1]
            expected = complex(mpmath.quad(lambda u: mpmath.log(1 + s*u)/u, ends))
            _close(_value_at(found, point), expected, (found, point))
    found = definite_integral(log(1 + t)/t, (t, 0, 1))
    assert found == pi**2/12
    _close(_value_at(found), complex(mpmath.quad(lambda u: mpmath.log(1 + u)/u, [0, 1])), found)


def test_logarithm_over_a_pole_with_a_parameter() -> None:
    found = definite_integral(log(t)/(t - a), (t, 0, 1))
    assert isinstance(found, Piecewise), found
    # outside [0, 1) the pole is off the range (at a = 1 it is removable): polylog(2, 1/a)
    for point in (Integer(-2), Rational(-1, 2), Rational(-1, 100), Integer(1), Rational(101, 100), Rational(3, 2),
                  Integer(3)):
        c = _float(point)
        expected = complex(mpmath.quad(lambda u: mpmath.log(u)/(u - c), [0, 0.5, 1]))
        _close(_value_at(found, point), expected, (found, point))
    # inside, the pole has the residue log(a), and at 0 the integrand is log(t)/t: no value
    for point in (Integer(0), Rational(1, 100), Rational(1, 2), Rational(99, 100)):
        assert _value_at(found, point) is None, (found, point)


def test_principal_polylogarithms() -> None:
    assert principal_polylogarithms(-polylog(2, -a*exp_polar(I*pi))) == -polylog(2, a)
    assert principal_polylogarithms(polylog(3, a*exp_polar(2*I*pi)) + 1) == polylog(3, a) + 1
    # nothing polar: as it is
    assert principal_polylogarithms(polylog(2, a)) == polylog(2, a)
