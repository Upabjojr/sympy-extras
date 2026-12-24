"""Numerical values where mpmath 1.3 is wrong, refuses or does not end."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import assoc_legendre, gegenbauer
from sympy_extras.functions.special.polynomials import Legendre
from sympy_extras.functions.special.zeta_functions import LerchPhi, Stieltjes


def _value(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, 100)
    assert value is not None, e
    return value


def _close(found: mpmath.mpc, expected: mpmath.mpc) -> bool:
    return bool(abs(found - expected) < mpmath.mpf(2)**(-85)*abs(expected))


def test_lerchphi_of_a_complex_shift() -> None:
    with mpmath.workprec(100):
        # it was 1938261.04 + 683399.42*I
        first = _value(LerchPhi(Integer(-3), Rational(-41, 4), -4*I))
        assert mpmath.almosteq(first, mpmath.mpc('489824.11', '599987.82'), 1e-7)
        # inside the unit disc, by the defining series
        for order in (mpmath.mpf(2), mpmath.mpf(5)/2):
            a = mpmath.mpc(-1.5, -2)
            series = mpmath.fsum(mpmath.mpf(-2)**(-k)*mpmath.power(a + k, -order) for k in range(130))
            s = Integer(2) if order == 2 else Rational(5, 2)
            assert _close(_value(LerchPhi(Rational(-1, 2), s, Rational(-3, 2) - 2*I)), series)
        # outside, with a pole of the gamma function (s = 1): Phi(z, s, a) = z*Phi(z, s, a + 1) + a**(-s)
        z = Rational(5, 2)
        shifted = _value(LerchPhi(z, Integer(1), I/3 + 1))*mpmath.mpf(5)/2 + 1/mpmath.mpc(0, mpmath.mpf(1)/3)
        assert _close(_value(LerchPhi(z, Integer(1), I/3)), shifted)


@pytest.mark.parametrize("a", [1 + I, (1 + 2*I)/3, Rational(-1, 2), Rational(-7, 2) + I, 3 + 20*I])
def test_stieltjes_of_another_shift(a: Expr) -> None:
    with mpmath.workprec(100):
        at = _value(a) if a.has(I) else mpmath.mpc(-0.5)
        # stieltjes(0, a) = -digamma(a); the quadrature did not end for a negative a
        assert _close(_value(Stieltjes(Integer(0), a)), -mpmath.digamma(at))
        for n in (1, 2):
            shifted = _value(Stieltjes(Integer(n), a + 1)) + mpmath.log(at)**n/at
            assert _close(_value(Stieltjes(Integer(n), a)), shifted)
    assert numeric_value(Stieltjes(Integer(1), Rational(1, 3)), 80) is not None


def test_orthogonal_functions() -> None:
    # TypeError: the order 3 + 0j
    assert _value(Legendre(Integer(3), Rational(1, 2))) == mpmath.mpf(-7)/16
    # inf for a complex order m
    for m in (Integer(-1) + I, Rational(-1, 2), Rational(-1, 2) - 3*I):
        assert _value(assoc_legendre(Rational(1, 2), m, 1)) == 0
    # a pole of gamma(n + 2*a): ValueError
    for n, a in ((Rational(-1, 2), Rational(-41, 4)), (Rational(1, 3), Rational(-5, 3))):
        e = gegenbauer(n, a, Rational(-1, 2))
        assert numeric_value(e, 80) is None and e.evalf() == e


def test_derivative_of_meijerg_with_simplified_differences() -> None:
    # sin(a)**2 - (-cos(a)**2) is 1 after simplify only: TypeError
    from sympy_extras.functions import cos, log, sin
    from sympy_extras.functions.special.hyper import meijerg
    a, x, z = Symbol('a'), Symbol('x'), Symbol('z')
    s, c = sin(a)**2, -cos(a)**2
    e = meijerg([x], [s], [c], [], z)
    assert e.diff(x) == log(z)*e + meijerg([x], [s, c + 1], [c, c], [], z)
    # the finite differences of mpmath.meijerg at a = 1, x = 1/3, z = 1/5
    value = e.diff(x).subs({a: Integer(1), x: Rational(1, 3), z: Rational(1, 5)}).evalf(15)
    assert abs(complex(value) - 10.465173948396) < 1e-10
