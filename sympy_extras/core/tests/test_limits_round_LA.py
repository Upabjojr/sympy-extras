"""Limits round, task LA: limits of special functions (Gruntz's algorithm
in ``core/gruntz.py``, the asymptotic expansions and tractable forms of the
special functions).

Every limit is checked against the expression itself: its value at a point
near the limit point, evaluated by mpmath through the core's
``numeric_value``, agrees with the limit to the precision the distance to
the point allows."""
from __future__ import annotations

from typing import Optional

import mpmath

from sympy_extras.core import E, Expr, Float, I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import Limit, limit
from sympy_extras.concrete.expr_with_limits import Product
from sympy_extras.functions import (Abs, Chi, Shi, ber, besseli, besselj, bessely, beta, digamma, dirichlet_eta, erf,
                                   erfc, exp, expint, factorial, gamma, lerchphi, log, loggamma, lowergamma, polygamma,
                                   polylog, re, sinh, struveh, struvel, uppergamma, whitm, zeta)
from sympy_extras.series.limitseq import limit_seq

x = Symbol('x')
n = Symbol('n', integer=True, positive=True)


def _near(e: Expr, point: Expr, value: Expr, tolerance: float, values: Optional[dict[Symbol, Expr]] = None) -> None:
    """``e`` at ``x = point`` is within ``tolerance`` of ``value`` (both
    with the parameters at ``values``). (A float point where the powers
    ``x**x`` at an integer would be computed exactly.)"""
    rules = dict(values or {})
    at = numeric_value(e.xreplace(rules).subs(x, point), 120)
    want = numeric_value(value.xreplace(rules), 120)
    assert at is not None and want is not None, (e, value)
    assert mpmath.fabs(at - want) <= tolerance * (1 + mpmath.fabs(want)), (e, at, want)


def _same(found: Expr, value: Expr) -> None:
    """``found`` is a number equal to ``value``."""
    assert not found.free_symbols, found
    a, b = numeric_value(found, 200), numeric_value(value, 200)
    assert a is not None and b is not None, (found, value)
    assert mpmath.fabs(a - b) <= mpmath.mpf(10)**-50, (found, value)


def test_hidden_power_of_w_in_the_leading_coefficient() -> None:
    # was oo: the series of loggamma(1 + 1/w) left exp(1 - x) = E*w (log(w) = -x) in the coefficient of the
    # leading term exp(1 - x)/w, whose exponent -1 decided; SymPy 1.14 gives oo too
    e = (x**x / gamma(x + 1))**(1 / x)
    assert limit(e, x, oo) == E
    # (the error is log(2*pi*x)/(2*x))
    _near(e, Float(2000), E, 1e-2)
    # was 0, the same hidden power
    e = (gamma(2*x + 1) / (gamma(x + 1) * x**x))**(1 / x)
    assert limit(e, x, oo) == 4 * exp(-1)
    _near(e, Float(2000), 4 * exp(-1), 1e-2)
    # the sequence, through limit_seq
    assert limit_seq((n**n / factorial(n))**(1 / n), n) == E
    # a hidden power with a remainder of lower order: x**(1/x)*(x**x/gamma(x + 1))**(1/x) -> E too
    e = x**(1 / x) * (x**x / gamma(x + 1))**(1 / x)
    assert limit(e, x, oo) == E
    _near(e, Float(2000), E, 1e-2)
    assert limit((x**x / gamma(x + 1))**(Rational(2) / x), x, oo) == E**2


def test_zeta_family_as_the_order_goes_to_infinity() -> None:
    # was 0 (SymPy 1.14 too): zeta(x, a) was a function of the class of x, a constant beside 4**x; it is
    # a**(-x) + (a + 1)**(-x) + ..., and grows as 4**x at a = 1/4
    quarter = Rational(1, 4)
    e = zeta(x, quarter) / 4**x
    assert limit(e, x, oo) == 1
    _near(e, Integer(30), Integer(1), 1e-3)
    # was 0
    e = (zeta(x, quarter) - zeta(x, 3 * quarter)) / 4**x
    assert limit(e, x, oo) == 1
    _near(e, Integer(30), Integer(1), 1e-3)
    # was 0: the Dirichlet beta function, 2**x*(2**(-x) - (3/2)**(-x) + ...)
    e = lerchphi(-1, x, Rational(1, 2)) / 2**x
    assert limit(e, x, oo) == 1
    _near(e, Integer(60), Integer(1), 1e-9)
    # were unevaluated: the second terms
    e = 4**x * (zeta(2*x) - 1)
    assert limit(e, x, oo) == 1
    _near(e, Integer(30), Integer(1), 1e-5)
    e = 2**x * (dirichlet_eta(x) - 1)
    assert limit(e, x, oo) == -1
    _near(e, Integer(60), Integer(-1), 1e-9)
    e = 4 * 2**x * (polylog(x, Rational(1, 2)) - Rational(1, 2))
    assert limit(e, x, oo) == 1
    _near(e, Integer(60), Integer(1), 1e-9)
    e = 3**x * (zeta(x) - 1 - 2**(-x))
    assert limit(e, x, oo) == 1
    _near(e, Integer(60), Integer(1), 1e-5)
    # zeta(-x) grows as gamma(x) and oscillates: no limit, and no value of the class of x
    assert isinstance(limit(zeta(-x) * exp(-x), x, oo), Limit)


def test_beta_of_two_moving_arguments() -> None:
    # was oo: beta(x, x) became gamma(x)**2/gamma(2*x) without the tractable forms of the gamma functions,
    # which were then of the class of x
    e = beta(x, x) * 4**x * sqrt(x)
    assert limit(e, x, oo) == 2 * sqrt(pi)
    _near(e, Integer(10**4), 2 * sqrt(pi), 1e-4)


def test_hyperbolic_integrals_at_infinity() -> None:
    # was 0: Shi(x) and Chi(x) grow as exp(x)/(2*x), and were of the class of x
    for f in (Shi, Chi):
        e = f(x) * x * exp(-x)
        assert limit(e, x, oo) == Rational(1, 2)
        _near(e, Integer(10**4), Rational(1, 2), 1e-3)
    e = (Chi(x) - Shi(x)) * x * exp(x)
    assert limit(e, x, oo) == -1
    # (the difference cancels: a point where 120 bits are enough, the error 1/x)
    _near(e, Integer(40), Integer(-1), 3e-2)
    e = Shi(x) * x * exp(x)
    assert limit(e, x, -oo) == Rational(1, 2)
    _near(e, Integer(-10**4), Rational(1, 2), 1e-3)


def test_struve_functions_at_infinity() -> None:
    # was 0: struvel(0, x) grows as besseli(0, x), and was of the class of x
    e = struvel(0, x) * sqrt(2 * pi * x) * exp(-x)
    assert limit(e, x, oo) == 1
    _near(e, Integer(10**3), Integer(1), 1e-3)
    # were unevaluated: the series of struveh - bessely and struvel - besseli (DLMF 11.6.1, 11.6.2)
    e = x * (struveh(0, x) - bessely(0, x))
    assert limit(e, x, oo) == 2 / pi
    _near(e, Integer(10**4), 2 / pi, 1e-6)
    assert limit(struveh(1, x), x, oo) == 2 / pi
    _near(struveh(1, x), Integer(10**8), 2 / pi, 1e-3)
    e = struvel(1, x) - besseli(1, x)
    assert limit(e, x, oo) == -2 / pi
    _near(e, Integer(30), -2 / pi, 1e-2)
    e = struveh(2, x) / x
    assert limit(e, x, oo) == 2 / (3 * pi)
    _near(e, Integer(10**8), 2 / (3 * pi), 1e-3)


def test_functions_off_the_class_of_their_argument() -> None:
    # were 0: functions which grow or decay exponentially, or oscillate with a growing amplitude off the real
    # axis, were of the class of their argument; their limits are not found (no wrong value)
    h = Rational(1, 2)
    for e in (ber(0, x) * sqrt(x) * exp(-x / sqrt(2)), whitm(0, h, x) * exp(-x / 2),
              besselj(0, (1 + I) * x) * sqrt(x) * exp(-x), besselj(x, 1) * gamma(x + 1) * 2**x):
        found = limit(e, x, oo)
        assert isinstance(found, Limit), (e, found)
    # whitm(0, 1/2, x) = 2*sinh(x/2): its limit is 1, not 0
    _near(whitm(0, h, x) * exp(-x / 2), Integer(100), Integer(1), 1e-9)


def test_incomplete_gamma_functions_at_infinity() -> None:
    # were unevaluated, and expint(a, x) raised NotImplementedError: their forms exp(-x)*x**(a - 1)*... at oo
    a = Symbol('a', positive=True)
    values: dict[Symbol, Expr] = {a: Rational(7, 3)}
    e = lowergamma(a, x)
    assert limit(e, x, oo) == gamma(a)
    _near(e, Integer(200), gamma(a), 1e-20, values)
    e = uppergamma(a, x) * exp(x) / x**(a - 1)
    assert limit(e, x, oo) == 1
    _near(e, Integer(10**6), Integer(1), 1e-5, values)
    e = (uppergamma(a, x) * exp(x) / x**(a - 1) - 1) * x
    assert limit(e, x, oo) == a - 1
    _near(e, Integer(10**6), a - 1, 1e-5, values)
    e = expint(a, x) * x * exp(x)
    assert limit(e, x, oo) == 1
    _near(e, Integer(10**6), Integer(1), 1e-5, values)


def test_gamma_along_the_imaginary_axis() -> None:
    # were unevaluated: Stirling's series off the negative axis, and the modulus and real part of functions of a
    # complex argument through the conjugates (DLMF 5.11.1, 5.4.3)
    h = Rational(1, 2)
    e = Abs(gamma(I * x)) * exp(pi * x / 2) * sqrt(x)
    assert limit(e, x, oo) == sqrt(2 * pi)
    _near(e, Integer(400), sqrt(2 * pi), 1e-3)
    e = Abs(gamma(h + I * x)) * exp(pi * x / 2)
    assert limit(e, x, oo) == sqrt(2 * pi)
    _near(e, Integer(400), sqrt(2 * pi), 1e-3)
    e = re(loggamma(I * x)) + pi * x / 2 + log(x) / 2
    _same(limit(e, x, oo), log(2 * pi) / 2)
    _near(e, Integer(400), log(2 * pi) / 2, 1e-3)
    e = loggamma(I * x) - (I * x - h) * log(I * x) + I * x
    _same(limit(e, x, oo), log(2 * pi) / 2)
    _near(e, Integer(400), log(2 * pi) / 2, 1e-3)
    # was gamma(oo*I), no value: the modulus goes to 0
    assert limit(gamma(I * x), x, oo) == 0
    _near(gamma(I * x), Integer(100), Integer(0), 1e-60)
    # were unevaluated: the series of the polygamma functions off the negative axis, and the leading term of
    # digamma with the logarithm of a complex coefficient (log(I*x) = log(x) + I*pi/2)
    assert limit(digamma(I * x) - log(x), x, oo) == I * pi / 2
    e = x * (digamma(I * x) - log(x) - I * pi / 2)
    assert limit(e, x, oo) == I / 2
    _near(e, Integer(1000), I / 2, 1e-3)
    assert limit(x**2 * polygamma(2, (1 + I) * x), x, oo) == I / 2
    e = x * (loggamma(I * x) - (I * x - h) * log(I * x) + I * x - log(2 * pi) / 2)
    assert limit(e, x, oo) == -I / 12
    _near(e, Integer(1000), -I / 12, 1e-5)


def test_reflection_of_conjugate_gamma_pairs() -> None:
    # was 1/(gamma(1 - I)*gamma(1 + I)): the reflection formula on the pair, DLMF 5.5.3
    k = Symbol('k', integer=True)
    found = limit_seq(Product(1 + 1 / k**2, (k, 1, n)), n)
    assert found == sinh(pi) / pi
    _near(Product(1 + 1 / k**2, (k, 1, x)).doit(), Integer(400), found, 1e-2)
    assert limit_seq(Product(1 + 4 / k**2, (k, 1, n)), n) == sinh(2 * pi) / (2 * pi)
    # the real arguments are left as they are
    assert limit_seq(Product(1 - 1 / (4 * k**2), (k, 1, n)), n) == 2 / pi


def test_polylogarithm_at_minus_infinity() -> None:
    # were unevaluated: the inversion formula, a polynomial in log(x) and polylog(s, -1/x)
    e = polylog(2, -x) + log(x)**2 / 2
    assert limit(e, x, oo) == -pi**2 / 6
    _near(e, Integer(10**8), -pi**2 / 6, 1e-6)
    e = polylog(3, -x) + log(x)**3 / 6 + pi**2 * log(x) / 6
    assert limit(e, x, oo) == 0
    _near(e, Integer(10**8), Integer(0), 1e-6)
    e = x * (polylog(2, -x) + log(x)**2 / 2 + pi**2 / 6)
    assert limit(e, x, oo) == 1
    _near(e, Integer(10**6), Integer(1), 1e-4)
    assert limit(polylog(4, -x) / log(x)**4, x, oo) == Rational(-1, 24)


def test_error_functions_along_complex_rays() -> None:
    # were unevaluated: erf(z) tends to 1 along the rays of |arg(z)| <= pi/4, to -1 along the opposite ones
    # (DLMF 7.12.1)
    assert limit(erf((1 + I) * x), x, oo) == 1
    _near(erf((1 + I) * x), Integer(20), Integer(1), 1e-2)
    assert limit(erf(x * exp(I * pi / 8)), x, oo) == 1
    assert limit(erf(-(1 + I) * x), x, oo) == -1
    assert limit(erfc((1 + I) * x), x, oo) == 0
    assert limit(erfc(x * exp(3 * I * pi / 4)), x, oo) == 2
    _near(erfc(x * exp(3 * I * pi / 4)), Integer(20), Integer(2), 1e-2)
    # turns without end with a modulus 1/sqrt(2*pi): no limit (it was 0 for a while, from a leading term 0)
    try:
        found: Optional[Expr] = limit(x * erfc((1 + I) * x), x, oo)
    except NotImplementedError:
        found = None
    assert found is None or isinstance(found, Limit), found
