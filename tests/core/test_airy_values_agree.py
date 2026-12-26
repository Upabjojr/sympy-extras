"""Numeric values of the Airy and Bessel functions at large arguments in
the Rust port against mpmath: every sector of the plane, both sides of the
switch from the power series to the asymptotic one, and the time (the bug:
``airyai(101)`` had no value and the quadrature of ``airyai(x)**2`` over
``(0, oo)`` took a minute, the series losing ``4/3*z**(3/2)`` nats)."""

from __future__ import annotations

import time
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import mpmath
import pytest

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.functions import (airyai, airyaiprime, airybi, airybiprime, besselj, besselk, erf, erfc, erfi, expint,
                                     fresnelc, fresnels, lowergamma, uppergamma)
from sympy_extras.settings import settings

rc: Any = pytest.importorskip('sympy_extras_rs.core')

FUNCTIONS: dict[str, tuple[Callable[[Expr], Expr], Callable[[mpmath.mpc], mpmath.mpc]]] = {
    'ai': (airyai, mpmath.airyai), 'bi': (airybi, mpmath.airybi),
    'aiprime': (airyaiprime, lambda z: mpmath.airyai(z, derivative=1)),
    'biprime': (airybiprime, lambda z: mpmath.airybi(z, derivative=1))}

DIRECTIONS: list[tuple[int, int]] = [(1, 0), (4, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-4, 7), (-1, 1), (-4, 1), (-1, 0),
                                     (-3, -1), (-1, -2), (0, -1), (2, -3)]


def _agrees(e: Expr, expected: mpmath.mpc, prec: int) -> bool:
    found = rc.numeric_value(e, prec)
    assert found is not None, e
    re, im = (Fraction(part) for part in found)
    value = mpmath.mpc(mpmath.mpf(re.numerator)/re.denominator, mpmath.mpf(im.numerator)/im.denominator)
    return bool(abs(value - expected) <= mpmath.ldexp(abs(expected), 12 - prec))


@pytest.mark.parametrize('name', sorted(FUNCTIONS))
@pytest.mark.parametrize('scale', [Rational(5, 2), Rational(31, 3), Integer(25), Integer(130)])
def test_airy_in_every_sector(name: str, scale: Rational) -> None:
    function, exact = FUNCTIONS[name]
    for u, v in DIRECTIONS:
        with mpmath.workprec(160):
            z = mpmath.mpc(u, v)*scale.p/scale.q
            expected = exact(z)
            assert _agrees(function((Integer(u) + Integer(v)*I)*scale), expected, 100), (name, scale, u, v)


def test_airy_at_huge_arguments_is_fast() -> None:
    spent = 0.0
    for k in (2, 3, 4):
        for name in ('ai', 'aiprime'):
            function, exact = FUNCTIONS[name]
            e = function(Integer(10**k))
            start = time.monotonic()
            assert rc.numeric_value(e, 90) is not None
            spent += time.monotonic() - start
            with mpmath.workprec(300):
                assert _agrees(e, exact(mpmath.mpf(10**k)), 90), (name, k)
    assert spent < 2


def test_more_than_a_thousand_bits() -> None:
    with mpmath.workprec(2100):
        assert _agrees(airyai(Integer(300)), mpmath.airyai(300), 2000)
        assert _agrees(besselk(Integer(1), Integer(2000)), mpmath.besselk(1, 2000), 2000)
        assert _agrees(besselj(Integer(1), Integer(3000)), mpmath.besselj(1, 3000), 2000)


ERROR_FUNCTIONS: dict[str, tuple[Callable[[Expr], Expr], Callable[[mpmath.mpc], mpmath.mpc]]] = {
    'erf': (erf, mpmath.erf), 'erfc': (erfc, mpmath.erfc), 'erfi': (erfi, mpmath.erfi),
    'fresnels': (fresnels, mpmath.fresnels), 'fresnelc': (fresnelc, mpmath.fresnelc),
    'uppergamma': (lambda u: uppergamma(Rational(1, 3), u), lambda u: mpmath.gammainc(mpmath.mpf(1)/3, u)),
    'lowergamma': (lambda u: lowergamma(Rational(1, 3), u), lambda u: mpmath.gammainc(mpmath.mpf(1)/3, 0, u)),
    'expint': (lambda u: expint(Rational(4, 3), u), lambda u: mpmath.expint(mpmath.mpf(4)/3, u)),
    'besselk': (lambda u: besselk(Rational(1, 3), u), lambda u: mpmath.besselk(mpmath.mpf(1)/3, u))}


@pytest.mark.parametrize('name', sorted(ERROR_FUNCTIONS))
@pytest.mark.parametrize('scale', [Rational(3, 2), Rational(29, 3), Rational(150, 7), Integer(90)])
def test_error_functions_in_every_sector(name: str, scale: Rational) -> None:
    # the bug: no value of erf, erfc and the Fresnel integrals beyond 60
    function, exact = ERROR_FUNCTIONS[name]
    for u, v in DIRECTIONS:
        with mpmath.workprec(160):
            z = mpmath.mpc(u, v)*scale.p/scale.q
            if v == 0:
                z = z.real
            expected = exact(z)
            assert _agrees(function((Integer(u) + Integer(v)*I)*scale), expected, 100), (name, scale, u, v)


def test_error_functions_of_an_imaginary_argument_are_imaginary() -> None:
    for e in (erf(2000*I), fresnels(700*I), fresnelc(700*I)):
        found = rc.numeric_value(e, 80)
        assert found is not None and Fraction(found[0]) == 0 and Fraction(found[1]) != 0, e


def test_huge_real_arguments() -> None:
    assert Fraction(rc.numeric_value(erf(Integer(10**12)), 80)[0]) == 1
    assert Fraction(rc.numeric_value(erf(-Integer(10**12)), 80)[0]) == -1
    spent = 0.0
    for k in (1500, 10**4, 10**5):
        e = uppergamma(Rational(1, 3), Integer(k))
        start = time.monotonic()
        assert rc.numeric_value(e, 90) is not None
        spent += time.monotonic() - start
        with mpmath.workprec(200):
            assert _agrees(e, mpmath.gammainc(mpmath.mpf(1)/3, k), 90), k
    assert spent < settings.time_scale


def test_quadrature_over_a_half_line() -> None:
    x = Symbol('x')
    start = time.monotonic()
    for f, value in ((erfc(2*x), 1/(2*mpmath.sqrt(mpmath.pi))),
                     (airyai(x)**2, mpmath.cbrt(3)/(3*mpmath.gamma(mpmath.mpf(1)/3)**2))):
        found = rc.logic_call('definite', [Symbol('quadrature'), f, x, Integer(0), oo, Tuple()])
        assert found != Symbol('NONE'), f
        assert abs(float(found.args[0]) - float(value)) < 1e-12, f
    assert time.monotonic() - start < 5*settings.time_scale
