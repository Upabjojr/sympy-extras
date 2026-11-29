"""Tests of the closed forms of trigonometric series
(:mod:`sympy_extras.concrete.fouriersums`), against the polylogarithm on
the unit circle computed by mpmath: ``sum(exp(I*a*k)/k**s) = polylog(s,
exp(I*a))``."""
from __future__ import annotations

import math

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, pi
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.fouriersums import fourier_series_sum
from sympy_extras.functions import cos, sin, sqrt

k = Symbol('k', integer=True)
a = Symbol('a', real=True)


def _reference(sine: bool, alpha: float, s: int, beta: float = 0.0) -> float:
    z = mpmath.polylog(s, mpmath.exp(1j*alpha))*mpmath.exp(1j*beta)
    return float(z.imag if sine else z.real)


def _float(e: Expr) -> float:
    return float(e.evalf(20))


def test_fourier_series_of_bernoulli_polynomials() -> None:
    # sum(sin(alpha*k)/k**s) for odd s and sum(cos(alpha*k)/k**s) for even s and s = 1, at numbers and with
    # a symbol in the frequency (floor): Sum(sin(k)/k, (k, 1, oo)).doit() stayed a Sum
    alphas: list[Expr] = [Integer(1), Integer(2), Integer(7), Integer(-3), Rational(1, 2), Integer(13), 2*pi + 1,
                          Rational(-31, 4)]
    for alpha in alphas:
        for s in (1, 2, 3, 4, 5):
            for sine in (True, False):
                wave = sin if sine else cos
                found = fourier_series_sum(wave(alpha*k)/k**s, k, Integer(1))
                if s % 2 == (0 if sine else 1) and not (s == 1 and not sine):
                    assert found is None
                    continue
                assert found is not None
                expected = _reference(sine, _float(alpha), s)
                assert abs(_float(found) - expected) < 1e-12, (alpha, s, sine)
                symbolic = fourier_series_sum(wave(a*k)/k**s, k, Integer(1))
                assert symbolic is not None
                assert abs(_float(as_expr(symbolic.subs(a, alpha))) - expected) < 1e-12, (alpha, s, sine)


def test_fourier_series_known_values() -> None:
    assert fourier_series_sum(sin(k)/k, k, Integer(1)) == (pi - 1)/2
    assert fourier_series_sum(cos(2*k)/k**2, k, Integer(1)) == pi**2/6 - pi + 1
    assert Sum(sin(k)/k, (k, 1, oo)).doit() == (pi - 1)/2
    assert Sum(sin(2*k)/k, (k, 1, oo)).doit() == pi/2 - 1
    assert abs(_float(Sum(cos(k)/k**2, (k, 1, oo)).doit()) - _reference(False, 1.0, 2)) < 1e-12
    # the multiples of 2*pi are a case of the sawtooth: every term is 0 there
    found = fourier_series_sum(sin(a*k)/k, k, Integer(1))
    assert found is not None and found.subs(a, 0) == 0 and found.subs(a, 4*pi) == 0
    assert abs(_float(as_expr(found.subs(a, 4*pi + 1))) - (math.pi - 1)/2) < 1e-12
    # and the harmonic series for the cosines
    harmonic = fourier_series_sum(cos(a*k)/k, k, Integer(1))
    assert harmonic is not None and harmonic.subs(a, 2*pi) == oo
    assert abs(_float(as_expr(harmonic.subs(a, 3))) + math.log(2*math.sin(1.5))) < 1e-12


def test_fourier_series_with_phases_signs_and_products() -> None:
    found = fourier_series_sum(sin(2*k + 1)/k, k, Integer(3))
    assert found is not None
    assert abs(_float(found) - (_reference(True, 2.0, 1, 1.0) - math.sin(3) - math.sin(5)/2)) < 1e-12
    # (-1)**k adds pi to the frequency
    found = fourier_series_sum((-1)**k*cos(3*k)/k**2, k, Integer(1))
    assert found is not None and abs(_float(found) - float(mpmath.polylog(2, -mpmath.exp(3j)).real)) < 1e-12
    assert fourier_series_sum((-1)**k*sin(k)/k, k, Integer(1)) == Rational(-1, 2)
    found = fourier_series_sum(sin(k)*cos(2*k)/k, k, Integer(1))
    assert found is not None and abs(_float(found) - (_reference(True, 3.0, 1) - _reference(True, 1.0, 1))/2) < 1e-12


def test_fourier_series_not_of_this_kind() -> None:
    # Clausen functions, no wave, another power of the index, a frequency which is not known to be real
    assert fourier_series_sum(sin(k)/k**2, k, Integer(1)) is None
    assert fourier_series_sum(1/k**2, k, Integer(1)) is None
    assert fourier_series_sum(sin(k)/sqrt(k), k, Integer(1)) is None
    assert fourier_series_sum(sin(Symbol('z')*k)/k, k, Integer(1)) is None
    assert fourier_series_sum(sin(k)/k, k, Integer(0)) is None
    assert fourier_series_sum(sin(k)/k, k, Symbol('m', integer=True, positive=True)) is None
    assert Sum(sin(k)/k**2, (k, 1, oo)).doit() == Sum(sin(k)/k**2, (k, 1, oo))
