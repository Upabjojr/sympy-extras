"""The Rust port against the Python on the calls of
``sympy_extras/integrals/tests/test_definite_logarithms_dilogarithms.py``
and of the new tests of ``test_marichev_native.py``: the logarithms over a
denominator which vanishes at 1 (``log(x**n)`` on a positive range, the
range folded at 1, ``x = 1/u`` going on after the Mellin transform), the
polylogarithms of a power of a logarithm of a linear function times a
rational function (``logarithmic.logarithm_power_times_rational``, a
method of ``indefinite`` and of the antiderivatives on every range), their
limits at infinity by the inversion formulas (``limit_at_infinity``,
``one_sided_limit``) and at a zero of a logarithm (``limit_at_point``),
``marichev.principal_polylogarithms``, the large values of Legendre's
reduction which ``tidy`` leaves alone, ``takes_time`` and ``tidy`` within
a spent ``SharedTime``. The numbers of the dummies are not compared."""
from __future__ import annotations

import re
from typing import Optional

import pytest

from sympy_extras.core import I, Integer, Rational, S, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.functions import asin, atan, elliptic_e, elliptic_f, elliptic_k, exp_polar, gamma, log, polylog
from sympy_extras.integrals.antiderivative import antiderivative, one_sided_limit
from sympy_extras.integrals.definite import _folded_at_one, _logarithms_of_powers, definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral, verified_antiderivative
from sympy_extras.integrals.logarithmic import (limit_at_infinity, limit_at_point,
                                                logarithm_power_times_rational)
from sympy_extras.integrals.marichev import (SharedTime, _legendre_reduction, checked_tidy, principal_polylogarithms,
                                             takes_time, tidy)
from ..conftest import load

rc = load("sympy_extras_rs.core")

t = Symbol('t')
u = Symbol('u', positive=True)
a = Symbol('a', real=True)
b = Symbol('b')
c = Symbol('c')
k = Symbol('k')
NONE = Symbol('NONE')


def _norm(r: object) -> str:
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(r))


def _rust(op: str, args: list[Basic]) -> str:
    try:
        return _norm(rc.logic_call(op, args))
    except NotImplementedError as e:
        if 'not ported' in str(e):
            pytest.skip(str(e)[:100])
        raise


def _python(found: Optional[object]) -> str:
    return _norm(NONE if found is None else found)


# -- the antiderivatives in polylogarithms (logarithmic)

POWERS: list[Expr] = [
    log(t) / (t + 1), log(1 - b * t) / t, log(t) / (t - 1), log(t) / (t**2 - 1), log(t)**2 / (t - 1),
    log(t + 1) / (t + 1), log(t + 1)**2 / (3 * t + 3), log(t)**2 / ((t - 1) * (t + 2)),
    log(t)**2 / (2 * t**2 + 5 * t + 2), t**2 * log(t) / (t + 1), log(b * t + c) / (t - 1), log(t)**3 / (t + 1)**2,
    3 * log(t) / (b * t + 1), log(t) / (t - b), log(t - c)**2 / ((t - b) * (t + 1)), log(t) / (t - 2),
    log(2 * t + 3) / (t * (t - 1)**2), log(5 - t) / (t**2 - 4), log(2 - 3 * t)**2 / (t**2 * (t + 1)),
    # declined: a quadratic factor, a logarithm of a quadratic, two logarithms, no logarithm
    log(t) / (t**2 + 1), log(t**2 + 1) / (t + 1), log(t) * log(t + 1) / t, 1 / (t + 1), log(b) / (t + 1),
]


@pytest.mark.parametrize('case', range(len(POWERS)))
def test_logarithm_power_times_rational(case: int) -> None:
    f = POWERS[case]
    assert _rust('logarithmic', [Symbol('power'), f, t]) == _python(logarithm_power_times_rational(f, t))


INDEFINITE: list[Expr] = [
    log(t) / (t**2 - 1), log(1 - a * t) / t, log(1 - b * t) / t, log(t) / (t + 1), log(t) / (1 - t),
    log(t)**2 / ((t - 1) * (t + 2)), log(t) / t,
]


@pytest.mark.parametrize('case', range(len(INDEFINITE)))
def test_indefinite_integral(case: int) -> None:
    f = INDEFINITE[case]
    found = _rust('indefinite', [Symbol('integral'), f, t, true])
    assert found == _python(indefinite_integral(f, t))


def test_verified_antiderivative_on_the_plane() -> None:
    # the Meijer route, which a quadratic argument is left to, comes back on the plane
    f = log(b * t**2 + 1) / t
    found = verified_antiderivative(f, t)
    expected = NONE if found is None else Tuple(found[0], Symbol(found[1].replace(' ', '_')))
    assert _rust('indefinite', [Symbol('verified'), f, t]) == _python(expected)


def test_antiderivative_on_every_range() -> None:
    # (the argument bounded is gone: the polylogarithms are offered for the ranges with an infinite end too)
    for f in (log(t) / (t**2 - 1), log(t) / ((t + a) * (t + 1)), log(t + 1) / ((t + 1) * (t + 2))):
        assert _rust('antiderivative', [Symbol('antiderivative'), f, t]) == _python(antiderivative(f, t)), f


# -- the limits of the polylogarithms (logarithmic.limit_at_infinity, limit_at_point, one_sided_limit)

AT_INFINITY: list[Expr] = [
    log(t) / ((t + a) * (t + 1)), log(t)**2 / ((t + a) * (t + 2)), log(2 * t + 3) / ((t + a) * (t + 1)),
    log(t) / ((t - a) * (t + 1)), log(t)**2 / ((t - a) * (t + 2)), log(t) / ((t + a) * (t + 1)**2),
]


@pytest.mark.parametrize('case', range(len(AT_INFINITY)))
def test_limit_at_infinity_of_polylogarithms(case: int) -> None:
    F = logarithm_power_times_rational(AT_INFINITY[case], t)
    assert F is not None
    assert _rust('logarithmic', [Symbol('infinity'), F, t, NONE]) == _python(limit_at_infinity(F, t))


def test_limit_at_infinity_declined_and_doctest() -> None:
    s = Symbol('s', positive=True)
    for F in (polylog(2, -t), polylog(4, -t) - polylog(4, -2 * t),
              log(t) * log(t + 1) + polylog(2, -t) - log(t) * log(1 + t / s) - polylog(2, -t / s),
              log(t + 1)**2 / 2 - log(t + 1) * log(t + 2) - polylog(2, -t - 1), log(t) / (t + 1) + atan(2 * t)):
        assert _rust('logarithmic', [Symbol('infinity'), F, t, NONE]) == _python(limit_at_infinity(F, t)), F


def test_limit_at_point_of_a_dilogarithm() -> None:
    s = Symbol('s', positive=True)
    F = log(s + 2) * log(t + 1) - polylog(2, (s * t + s + t + 1) / (s + 2))
    for direction in ('+', '-'):
        found = _rust('logarithmic', [Symbol('point'), F, t, 1 / (s + 1), Symbol(direction), NONE])
        assert found == _python(limit_at_point(F, t, 1 / (s + 1), direction)), direction
    for G in (log(t) * log(1 + t) + polylog(2, -t), log(t) * log(2 + t)):
        found = _rust('logarithmic', [Symbol('point'), G, t, Integer(0), Symbol('+'), NONE])
        assert found == _python(limit_at_point(G, t, Integer(0), '+')), G


def test_one_sided_limit_at_infinity() -> None:
    for F in (log(t + 1)**2 / 2 - log(t + 1) * log(t + 2) - polylog(2, -t - 1), polylog(2, -t)):
        found = _rust('antiderivative', [Symbol('limit'), F, t, oo, Symbol('-')])
        assert found == _python(one_sided_limit(F, t, oo, '-')), F


# -- the definite integrals

DEFINITE: list[tuple[Expr, Expr, Expr]] = [
    # a logarithm of a power over a removable pole
    (log(t**2) / (t**2 - 1), Integer(0), Integer(1)),
    (log(t**2) / (t**2 - 1), Integer(0), oo),
    (log(t**3) / (t - 1), Integer(0), Integer(1)),
    # on the half-line, folded at 1, and x = 1/u after the Mellin transform
    (log(t) / (t**2 - 1), Integer(1), oo),
    (log(t) / (t**2 - 1), Integer(0), oo),
    # a parameter: converges at a = 0 only
    (log(t**2 + a) / (t**2 - 1), Integer(0), Integer(1)),
    (log(t**2 + a) / (t**2 - 1), Integer(0), oo),
    # dilogarithms without polar numbers
    (log(1 - a * t) / t, Integer(0), Integer(1)),
    (log(1 + a * t) / t, Integer(0), Integer(1)),
    (log(1 + t) / t, Integer(0), Integer(1)),
    (log(t) / (t - a), Integer(0), Integer(1)),
    # bounded ranges, by the polylogarithms
    (log(t) / (t**2 - 1), Integer(1), Integer(2)),
    (log(t) / (t**2 - 1), Integer(0), Integer(2)),
    (log(t) / (t**2 - 1), Integer(0), Integer(1)),
    (log(t) / (t + 1), Integer(1), Integer(3)),
    (log(t) / (t - 1), Rational(1, 2), Integer(3)),
    (log(t + 2) / (t + 1), Integer(0), Integer(1)),
    (log(t) / (t - 3), Integer(1), Integer(2)),
    (log(2 - t) / (t * (t + 1)), Rational(1, 2), Integer(1)),
    # trilogarithms
    (log(t)**2 / ((t - 1) * (t + 2)), Integer(0), oo),
    (log(t)**2 / (2 * t**2 + 5 * t + 2), Integer(0), Integer(1)),
]


#: the cases whose values the Rust checks cannot confirm: its polylogarithms
#: have no numerical value off the unit disc (``polylog(2, -3)``; mpmath's
#: ``polylog`` has, by the inversion formulas), so that the quadrature
#: checks of the values, and the comparison of Slater's two series on both
#: sides of the circle, find nothing (a gap of the port of the special
#: functions; expected to fail until it is filled)
NO_POLYLOG_NUMBERS: frozenset[int] = frozenset({7, 8, 11, 12, 14, 16, 19, 20})


@pytest.mark.parametrize('case', [
    pytest.param(case, marks=pytest.mark.xfail(strict=True, reason='no Rust polylog off the unit disc'))
    if case in NO_POLYLOG_NUMBERS else case for case in range(len(DEFINITE))])
def test_definite_integral(case: int) -> None:
    f, lower, upper = DEFINITE[case]
    found = _rust('definite', [Symbol('integral'), f, t, lower, upper, Tuple(), Tuple()])
    assert found == _norm(definite_integral(f, (t, lower, upper)))


#: the polylogarithms at infinity and at the zero of a logarithm (test_definite_logarithms_dilogarithms.py)
POLYLOGARITHM_LIMITS: list[tuple[Expr, Expr, Expr]] = [
    (log(t + 1) / ((t + 1) * (t + 2)), Integer(0), oo),
    (log(2 * t + 1) / ((t + Rational(1, 2)) * (t + 3)), Integer(0), oo),
    (log(t)**2 / ((t + 1) * (t + 2)), Integer(0), oo),
    (log(t) / ((t - 1) * (t + 2)), Integer(0), oo),
    (log(t) / ((t - 1) * (t + 2)), Integer(2), oo),
    (log(t) / ((t + a) * (t + 1)), Integer(0), oo),
    (log(a * t + 1) / (t + 1), Integer(0), Integer(1)),
]


#: the same gap: the value of log(t)/((t - 1)*(t + 2)) over (0, oo) in polylog(2, -2) is not confirmed (the Rust
#: finds the equal (log(2)**2 + pi**2)/6 by another method), and the cells 0 < a < 1 and a > 1 of log(a*t + 1)/(t + 1)
#: over (0, 1), whose dilogarithms are off the unit disc, have no value (those of a < 0 agree with the quadrature)
NO_POLYLOG_NUMBERS_AT_LIMITS: frozenset[int] = frozenset({3, 6})


@pytest.mark.parametrize('case', [
    pytest.param(case, marks=pytest.mark.xfail(strict=True, reason='no Rust polylog off the unit disc'))
    if case in NO_POLYLOG_NUMBERS_AT_LIMITS else case for case in range(len(POLYLOGARITHM_LIMITS))])
def test_definite_integral_by_the_limits_of_polylogarithms(case: int) -> None:
    f, lower, upper = POLYLOGARITHM_LIMITS[case]
    found = _rust('definite', [Symbol('integral'), f, t, lower, upper, Tuple(), Tuple()])
    assert found == _norm(definite_integral(f, (t, lower, upper)))


HELPERS: list[Expr] = [
    log(t) / (t**2 - 1), log(t)**2 / ((t - 1) * (t + 2)), log(t) / (t - 1)**2, log(t) / (t**2 - 4),
    log(t**2 + a) / (t**2 - 1), 1 / (t + 1),
]


@pytest.mark.parametrize('case', range(len(HELPERS)))
def test_folded_at_one_and_logarithms_of_powers(case: int) -> None:
    f = HELPERS[case]
    found = _rust('definite', [Symbol('helper'), Symbol('folded_at_one'), f, t, u])
    assert found == _python(_folded_at_one(f, t, u))
    g = f + log(t**2) / (t + 1) + log(t**Rational(3, 2))
    found = _rust('definite', [Symbol('helper'), Symbol('logarithms_of_powers'), g, t])
    assert found == _python(_logarithms_of_powers(g, t))


# -- marichev: polylogarithms on the plane, the values left as the reduction wrote them, the shared time

def _legendre_value() -> Expr:
    r = a**Rational(1, 3)
    value: Expr = Integer(0)
    for n in range(1, 9):
        m = (n + sqrt(3) * r) / (2 * n + 4)
        phi = asin(sqrt((r**2 + n) / (r**2 + n + 1)))
        value = value + (r**2 - n * r + sqrt(3) * n) / (r + n) * (elliptic_f(phi, m) - n * elliptic_e(phi, m))
    return value


def test_principal_polylogarithms() -> None:
    for value in (-polylog(2, -a * exp_polar(I * pi)), polylog(3, a * exp_polar(2 * I * pi)) + 1, polylog(2, a)):
        found = _rust('marichev', [Symbol('principal_polylogarithms'), value])
        assert found == _python(principal_polylogarithms(value)), value


def test_legendre_reduction_and_takes_time() -> None:
    r = a**Rational(1, 3)
    large: Expr = Integer(0)
    for n in range(1, 40):
        large = large + (r**2 - n * r + sqrt(3) * n) / (r + n) * log(r + n)
    short = elliptic_k(a / (a + 1)) * (a**2 + 2 * a + 1) / (a + 1)
    for value in (_legendre_value(), short, large, Integer(2), a, a**2 + 1):
        found = _rust('marichev', [Symbol('legendre_reduction'), value])
        assert found == _python(S.true if _legendre_reduction(value) else S.false), value
        found = _rust('marichev', [Symbol('takes_time'), value])
        assert found == _python(S.true if takes_time(value) else S.false), value
    value = _legendre_value()
    facts = Tuple(a > 0)
    assert _rust('marichev', [Symbol('tidy'), value, facts, true]) == _python(tidy(value, [a > 0]))
    assert _rust('marichev', [Symbol('checked_tidy'), value, facts, true]) == _python(checked_tidy(value, [a > 0]))
    assert _rust('marichev', [Symbol('tidy'), short, Tuple(), true]) == _python(tidy(short))


def test_tidy_within_the_shared_time() -> None:
    f = gamma(a + 1) / gamma(a) + sqrt(a**2)
    g = -polylog(2, -k * exp_polar(I * pi))
    for value in (f, g):
        for seconds, cases in ((0, 1), (20, 1)):
            for op, function in (('tidy', tidy), ('checked_tidy', checked_tidy)):
                shared = SharedTime(float(seconds), cases)
                shared.next_case()
                found = _rust('marichev', [Symbol(op), value, Tuple(), true, Integer(seconds), Integer(cases)])
                assert found == _python(function(value, None, S.true, shared)), (value, seconds, op)


def test_counts() -> None:
    assert len(POWERS) == 24 and len(INDEFINITE) == 7 and len(DEFINITE) == 21 and len(HELPERS) == 6
    assert len(AT_INFINITY) == 6 and len(POLYLOGARITHM_LIMITS) == 7
