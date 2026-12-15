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
  -a*exp_polar(I*pi))``, a polar number in a dilogarithm;
- ``log(t)/(t**2 - 1)`` had no antiderivative, and its integrals over
  ``(1, 2)`` and ``(0, 2)`` came back unevaluated; the antiderivative of
  ``log(1 - a*t)/t`` was ``-polylog(2, a*t*exp_polar(2*I*pi))``; and
  ``log(t)**2/((t - 1)*(t + 2))`` over ``(0, oo)``, which folds onto
  ``log(u)**2/(2*u**2 + 5*u + 2)`` over ``(0, 1)``, a difference of
  trilogarithms, was unevaluated (a power of a logarithm of a linear
  function times a rational function with linear factors is integrated
  in polylogarithms).

Every value is compared with mpmath's quadrature, on both sides of
every case and at the isolated values."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.settings import settings
from sympy_extras._timeout import clock
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff, expand, expand_func
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import ExpPolar, Piecewise, PolarLift, PolyLog, exp_polar, log, polylog
from sympy_extras.integrals.antiderivative import antiderivative, one_sided_limit
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral, is_antiderivative, verified_antiderivative
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.logarithmic import limit_at_infinity, limit_at_point, logarithm_power_times_rational
from sympy_extras.integrals.marichev import principal_polylogarithms
from sympy_extras.polys.polytools import cancel

t = Symbol('t')
a = Symbol('a', real=True)
b = Symbol('b')
c = Symbol('c')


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


def _differentiates_to(F: Expr, f: Expr, exactly: bool = True) -> None:
    """``F' = f``: exactly (the polylogarithms of order one of the
    derivative written as logarithms, the difference cancelled), and at
    complex points off the cuts."""
    difference = diff(F, t) - f
    if exactly:
        assert cancel(expand_func(difference)) == 0, (F, f)
    values = {b: Rational(3, 7) + I/3, c: Rational(-5, 4) + 2*I/7}
    for point in (Rational(1, 3) + I/5, Rational(-7, 4) + I/2, Rational(5, 2) - I/3, Rational(-1, 5) - 3*I/4):
        number = numeric_value(difference.subs(values).subs(t, point), 40)
        assert number is not None and abs(complex(number)) < 1e-9, (F, f, point, number)


def test_logarithm_power_times_rational_antiderivatives() -> None:
    # the forms
    assert logarithm_power_times_rational(log(t)/(t + 1), t) == log(t)*log(t + 1) + polylog(2, -t)
    assert logarithm_power_times_rational(log(1 - b*t)/t, t) == -polylog(2, b*t)
    assert logarithm_power_times_rational(log(t)/(t - 1), t) == -polylog(2, 1 - t)
    assert logarithm_power_times_rational(log(t)/(t**2 - 1), t) \
        == -log(t)*log(t + 1)/2 - polylog(2, -t)/2 - polylog(2, 1 - t)/2
    assert logarithm_power_times_rational(log(t)**2/(t - 1), t) \
        == log(t)**2*log(1 - t) + 2*log(t)*polylog(2, t) - 2*polylog(3, t)
    # a pole at the zero of the argument of the logarithm, and one of a higher order (by parts)
    assert logarithm_power_times_rational(log(t + 1)/(t + 1), t) == log(t + 1)**2/2
    assert logarithm_power_times_rational(log(t + 1)**2/(3*t + 3), t) == log(t + 1)**3/9
    # every one differentiates to its integrand, exactly
    for f in (log(t)/(t + 1), log(1 - b*t)/t, log(t)/(t - 1), log(t)/(t**2 - 1), log(t)**2/(t - 1),
              log(t)**2/((t - 1)*(t + 2)), log(t)**2/(2*t**2 + 5*t + 2), t**2*log(t)/(t + 1),
              log(b*t + c)/(t - 1), log(t)**3/(t + 1)**2, 3*log(t)/(b*t + 1), log(t + 1)**2/(3*t + 3),
              log(t)/(t - b), log(t - c)**2/((t - b)*(t + 1))):
        F = logarithm_power_times_rational(f, t)
        assert F is not None and not F.has(Integral), f
        _differentiates_to(F, f)
    # a positive value c of the linear function at the pole: the form
    # log(c)*log(t - r) - polylog(2, 1 - L/c), which is real where the
    # logarithm is (log(L/c) is log(L) - log(c) there, which the exact
    # test does not expand)
    assert logarithm_power_times_rational(log(t)/(t - 2), t) == log(2)*log(t - 2) - polylog(2, 1 - t/2)
    for f in (log(t)/(t - 2), log(2*t + 3)/(t*(t - 1)**2), log(5 - t)/(t**2 - 4), log(2 - 3*t)**2/(t**2*(t + 1))):
        F = logarithm_power_times_rational(f, t)
        assert F is not None, f
        _differentiates_to(F, f, False)
    # other shapes are declined: a quadratic factor, a logarithm of a
    # quadratic, two logarithms, no logarithm
    for f in (log(t)/(t**2 + 1), log(t**2 + 1)/(t + 1), log(t)*log(t + 1)/t, 1/(t + 1), log(b)/(t + 1)):
        assert logarithm_power_times_rational(f, t) is None, f


def test_indefinite_integrals_in_polylogarithms() -> None:
    # the bug: unevaluated
    f = log(t)/(t**2 - 1)
    F = indefinite_integral(f, t)
    assert F == -log(t)*log(t + 1)/2 - polylog(2, -t)/2 - polylog(2, 1 - t)/2
    _differentiates_to(F, f)
    assert antiderivative(f, t) == F
    # the bug: -polylog(2, a*t*exp_polar(2*I*pi)), for a real parameter and for a complex one
    for p in (a, b):
        f = log(1 - p*t)/t
        F = indefinite_integral(f, t)
        assert F == -polylog(2, p*t), F
        assert not F.has(ExpPolar, PolarLift)
        _differentiates_to(F.subs(p, b), f.subs(p, b))
    for f in (log(t)/(t + 1), log(t)/(1 - t), log(t)**2/((t - 1)*(t + 2))):
        F = indefinite_integral(f, t)
        assert not F.has(Integral, ExpPolar, PolarLift), (f, F)
        _differentiates_to(F, f)
    # the Meijer route, which a quadratic argument is left to, comes
    # back on the plane too, and is checked like the other forms
    f = log(b*t**2 + 1)/t
    found = verified_antiderivative(f, t)
    assert found is not None and found[0] == -polylog(2, -b*t**2)/2, found
    assert is_antiderivative(found[0], f, t) is True
    _differentiates_to(found[0], f)
    # an elementary antiderivative keeps its form
    assert indefinite_integral(log(t)/t, t) == log(t)**2/2


def test_logarithm_over_a_removable_pole_on_a_bounded_range() -> None:
    # the bug: unevaluated over (1, 2) and over (0, 2) (the pole at 1 is
    # removable, and inside the second range)
    integrand: Callable[[mpmath.mpf], mpmath.mpf] = lambda u: mpmath.log(u)/(u**2 - 1)
    found = definite_integral(log(t)/(t**2 - 1), (t, 1, 2))
    assert expand(found + (polylog(2, -2) + log(2)*log(3))/2) == 0, found
    _close(_value_at(found), complex(mpmath.quad(integrand, [1, 1.5, 2])), found)
    found = definite_integral(log(t)/(t**2 - 1), (t, 0, 2))
    assert not found.has(Integral), found
    _close(_value_at(found), complex(mpmath.quad(integrand, [0, 0.5, 1, 2])), found)
    _close(_value_at(found), complex(_value_at(pi**2/8 - (polylog(2, -2) + log(2)*log(3))/2) or 0), found)
    # the ranges which had their values keep them
    assert definite_integral(log(t)/(t**2 - 1), (t, 0, 1)) == pi**2/8
    assert definite_integral(log(t)/(t**2 - 1), (t, 0, oo)) == pi**2/4
    # other ranges and poles, against the quadrature
    for f, lower, upper, kernel, nodes in (
            (log(t)/(t + 1), Integer(1), Integer(3), lambda u: mpmath.log(u)/(u + 1), [1, 2, 3]),
            (log(t)/(t - 1), Rational(1, 2), Integer(3), lambda u: mpmath.log(u)/(u - 1), [0.5, 1, 3]),
            (log(t + 2)/(t + 1), Integer(0), Integer(1), lambda u: mpmath.log(u + 2)/(u + 1), [0, 0.5, 1]),
            (log(t)/(t - 3), Integer(1), Integer(2), lambda u: mpmath.log(u)/(u - 3), [1, 1.5, 2]),
            (log(2 - t)/(t*(t + 1)), Rational(1, 2), Integer(1), lambda u: mpmath.log(2 - u)/(u*(u + 1)),
             [0.5, 0.75, 1])):
        found = definite_integral(f, (t, lower, upper))
        assert not found.has(Integral), (f, found)
        _close(_value_at(found), complex(mpmath.quad(kernel, nodes)), (f, found))


def test_squared_logarithm_in_trilogarithms() -> None:
    # the bug: unevaluated (the range folded onto (0, 1) at the removable pole 1)
    value = 2*(polylog(3, Rational(-1, 2)) - polylog(3, -2))/3
    integrand: Callable[[mpmath.mpf], mpmath.mpf] = lambda u: mpmath.log(u)**2/((u - 1)*(u + 2))
    found = definite_integral(log(t)**2/((t - 1)*(t + 2)), (t, 0, oo))
    assert expand(found - value) == 0, found
    _close(_value_at(found), complex(mpmath.quad(integrand, [0, 0.5, 1, 2, 10, 100, mpmath.inf])), found)
    folded: Callable[[mpmath.mpf], mpmath.mpf] = lambda u: mpmath.log(u)**2/(2*u**2 + 5*u + 2)
    found = definite_integral(log(t)**2/(2*t**2 + 5*t + 2), (t, 0, 1))
    assert expand(found - value) == 0, found
    _close(_value_at(found), complex(mpmath.quad(folded, [0, 0.5, 1])), found)


def test_polylogarithms_have_their_limits_at_infinity() -> None:
    # the limits of the dilogarithms at infinity were not found, and the
    # antiderivative in polylogarithms was withheld from the ranges with
    # an infinite end: the inversion formulas give them
    # (logarithmic.limit_at_infinity), on every side of the cuts
    # (the limit against the function at 10**60, to thirty digits: the
    # powers of the logarithm, of the size 10**6 there, cancel)
    with mpmath.workdps(50):
        far = Integer(10)**60
        for f in (log(t)/((t + a)*(t + 1)), log(t)**2/((t + a)*(t + 2)), log(2*t + 3)/((t + a)*(t + 1)),
                  log(t)/((t - a)*(t + 1)), log(t)**2/((t - a)*(t + 2)), log(t)/((t + a)*(t + 1)**2)):
            F = logarithm_power_times_rational(f, t)
            assert F is not None and F.has(PolyLog), f
            limit = limit_at_infinity(F, t)
            assert limit is not None and not limit.has(t), f
            for point in (Rational(1, 3), Rational(5, 2), Rational(-7, 3), Rational(9, 4)):
                expected = numeric_value(F.subs(a, point).subs(t, far), mpmath.mp.prec)
                found = numeric_value(limit.subs(a, point), mpmath.mp.prec)
                assert expected is not None and found is not None, (f, point)
                assert abs(found - expected) < mpmath.mpf(10)**(-30), (f, point, found, expected)
    # a limit which is not finite, and a polylogarithm of another order
    assert limit_at_infinity(polylog(2, -t), t) is None
    assert limit_at_infinity(polylog(4, -t) - polylog(4, -2*t), t) is None
    assert antiderivative(log(t)/(t**2 - 1), t) is not None


def test_logarithm_over_two_linear_factors_on_the_half_line() -> None:
    # the bug: log(t)/((t + a)*(t + 1)) over (0, oo) had its value
    # log(a)**2/(2*(a - 1)) for a > 0, or the case a = -1 alone, as the
    # machine was loaded or the call ran under pytest: no method had the
    # antiderivative for an infinite end, three searches for it took
    # eleven seconds, and the case a > 0 of the methods on the whole line
    # (the residues, six seconds of the seven and a half of a case) was
    # lost when it ran a little slower. The antiderivative in
    # dilogarithms with its limits has the cells in two seconds
    started = clock()
    found = definite_integral(log(t)/((t + a)*(t + 1)), (t, 0, oo))
    spent = (clock() - started)/settings.time_scale
    assert isinstance(found, Piecewise), found
    for point in (Rational(1, 10), Rational(1, 2), Integer(1), Rational(3, 2), Integer(3)):
        number = _float(point)
        expected = complex(mpmath.quad(lambda u: mpmath.log(u)/((u + number)*(u + 1)), [0, 0.5, 1, 2, 10, mpmath.inf]))
        _close(_value_at(found, point), expected, (found, point))
    # at a = -1 the pole at 1 is removable; for another negative a, and at 0, the integral diverges
    _close(_value_at(found, Integer(-1)), complex(mpmath.pi**2/4), found)
    for point in (Integer(-3), Rational(-1, 2), Integer(0)):
        assert _value_at(found, point) is None, (found, point)
    # (it took the whole limit of thirty seconds)
    assert settings.timeout is None or spent < settings.timeout/2, spent


def test_logarithm_over_linear_factors_on_a_half_line_without_parameters() -> None:
    # the bug: log(t + 1)/((t + 1)*(t + 2)) over (0, oo), pi**2/12, came
    # back unevaluated after eighteen seconds (its antiderivative
    # log(t + 1)**2/2 - log(t + 1)*log(t + 2) - polylog(2, -t - 1) had no
    # limit at infinity), and with it the case a = 1 of
    # log(t + 1)/((t + a)*(t + 2)); one_sided_limit expands the
    # polylogarithms there by the inversion formulas
    half = mpmath.mpf(1)/2
    cases: list[tuple[Expr, Integer, Callable[[mpmath.mpf], mpmath.mpf], list[float]]] = [
        (log(t + 1)/((t + 1)*(t + 2)), Integer(0), lambda u: mpmath.log(u + 1)/((u + 1)*(u + 2)), [0, 1, 10]),
        (log(2*t + 1)/((t + Rational(1, 2))*(t + 3)), Integer(0),
         lambda u: mpmath.log(2*u + 1)/((u + half)*(u + 3)), [0, 1, 10]),
        (log(t)**2/((t + 1)*(t + 2)), Integer(0), lambda u: mpmath.log(u)**2/((u + 1)*(u + 2)), [0, 1, 10]),
        (log(t)/((t - 1)*(t + 2)), Integer(0), lambda u: mpmath.log(u)/((u - 1)*(u + 2)), [0, 0.5, 1, 2, 10]),
        (log(t)/((t - 1)*(t + 2)), Integer(2), lambda u: mpmath.log(u)/((u - 1)*(u + 2)), [2, 10]),
    ]
    assert expand(definite_integral(cases[0][0], (t, 0, oo)) - pi**2/12) == 0
    for f, lower, integrand, breaks in cases:
        found = definite_integral(f, (t, lower, oo))
        assert not found.has(Integral), (f, found)
        with mpmath.workdps(30):
            number = numeric_value(found, mpmath.mp.prec + 20)
            assert number is not None, (f, found)
            expected = mpmath.quad(integrand, breaks + [mpmath.inf])
            assert abs(number - expected) < mpmath.mpf(10)**(-25), (f, found, number, expected)
    F = log(t + 1)**2/2 - log(t + 1)*log(t + 2) - polylog(2, -t - 1)
    assert one_sided_limit(F, t, oo, '-') == pi**2/6
    # (complex coefficients, where a lower term chooses the side of a cut, are left to the limits)
    assert one_sided_limit(polylog(2, -t), t, oo, '-') in (None, -oo)


def test_logarithm_with_a_parameter_in_its_slope_over_a_linear_factor() -> None:
    # the bug: log(a*t + 1)/(t + 1) over (0, 1) came back unevaluated
    # after thirty-five seconds (with the case a = 0 alone): in the cell
    # a < -1 the limits of the antiderivative log(s + 2)*log(t + 1) -
    # polylog(2, (s + 1)*(t + 1)/(s + 2)) at the zero 1/(s + 1) of the
    # logarithm, where the argument of the dilogarithm is 1, were not
    # found in the time of a step, four times over, and the other cells
    # were not reached
    s = Symbol('s', positive=True)
    F = log(s + 2)*log(t + 1) - polylog(2, (s*t + s + t + 1)/(s + 2))
    for direction in ('+', '-'):
        assert limit_at_point(F, t, 1/(s + 1), direction) == log(1 + 1/(s + 1))*log(s + 2) - pi**2/6
    # a logarithm at its zero beside a factor which vanishes there
    G = log(t)*log(1 + t) + polylog(2, -t)
    assert limit_at_point(G, t, Integer(0), '+') == 0
    assert limit_at_point(log(t)*log(2 + t), t, Integer(0), '+') is None
    started = clock()
    found = definite_integral(log(a*t + 1)/(t + 1), (t, 0, 1))
    spent = (clock() - started)/settings.time_scale
    assert isinstance(found, Piecewise), found
    for point in (Integer(-3), Rational(-3, 2), Integer(-1), Rational(-1, 2), Rational(-1, 10), Integer(0),
                  Rational(1, 10), Rational(1, 2), Integer(1), Rational(3, 2), Integer(3)):
        number = _float(point)
        breaks = [0, 1] if number >= -1 else [0, -1/number, 1]
        expected = complex(mpmath.quad(lambda u: mpmath.log(number*u + 1)/(u + 1), breaks))
        _close(_value_at(found, point), expected, (found, point))
    assert settings.timeout is None or spent < settings.timeout/2, spent
