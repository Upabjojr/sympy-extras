"""Gaps round, task LS: the incomplete gamma functions with both arguments
going to infinity (DLMF 8.11.6, 8.11.7 and Temme's uniform expansion,
8.12), and the Bessel functions ``besselk``, ``bessely``, ``hankel1``,
``hankel2`` at 0 with a symbolic or complex order (DLMF 10.2, 10.7, 10.27,
10.30). Every expansion is checked against mpmath at 60 digits, at several
points, with its error shrinking as its order term says."""
from __future__ import annotations

from typing import Callable

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core._precision import working_digits
from sympy_extras.core.coreerrors import UnknownSignError
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order
from sympy_extras.functions import (besseli, besselj, besselk, bessely, cos, exp, gamma, hankel1, hankel2, lowergamma,
                                    uppergamma)
from sympy_extras.functions.elementary.piecewise import Piecewise

x = Symbol('x')
h = Rational(1, 2)

Exact = Callable[[mpmath.mpc], mpmath.mpc]


def _truncated(series: Expr) -> Expr:
    """The series with its order terms (in products too) replaced by 0."""
    return series.xreplace({o: Integer(0) for o in series.atoms(Order)})


def _point(t: mpmath.mpc) -> Expr:
    """The exact binary number (or complex number) of ``t``."""
    def exact(v: mpmath.mpf) -> Expr:
        # (man_exp gives the modulus of the mantissa: the sign apart)
        man, ex = mpmath.mpf(v).man_exp
        sign = -1 if v < 0 else 1
        return Integer(sign*int(man))*Integer(2)**int(ex) if man else Integer(0)
    return exact(t.real) + I*exact(t.imag)


def _value(e: Expr, t: mpmath.mpc) -> mpmath.mpc:
    value = numeric_value(e.xreplace({x: _point(t)}), 260)
    assert value is not None, e
    return mpmath.mpc(value)


def _relative_errors(series: Expr, exact: Exact, points: list[mpmath.mpc]) -> list[mpmath.mpf]:
    """``|T - f|/|f|`` at the points, ``T`` the series without its order
    terms, ``f`` from mpmath at 60 digits."""
    assert series.has(Order), series
    truncated = _truncated(series)
    errors = []
    with working_digits(60):
        for t in points:
            # (t is a binary number: the point of the series is t itself)
            f = exact(t)
            errors.append(abs(_value(truncated, t) - f)/abs(f))
    return errors


def _shrinks(errors: list[mpmath.mpf], factor: float) -> None:
    """Each error at most the previous one divided by ``factor``: the
    points are in a geometric sequence, and the order term says how fast
    the error goes down along it."""
    for before, after in zip(errors, errors[1:]):
        assert after*factor <= before, errors


def _upper(a: mpmath.mpf, z: mpmath.mpf) -> mpmath.mpf:
    # (mpmath's gammainc stops with NoConvergence beyond 2**12 there)
    return mpmath.gamma(a) - _lower(a, z) if z < a + 4*mpmath.sqrt(a) else mpmath.gammainc(a, z)


def _lower(a: mpmath.mpf, z: mpmath.mpf) -> mpmath.mpf:
    # z**a*exp(-z)/a*1F1(1; a + 1; z) (DLMF 8.5.1, 13.6.5)
    return z**a*mpmath.exp(-z)/a*mpmath.hyp1f1(1, a + 1, z, maxterms=10**6)


def _at_infinity(e: Expr, n: int, exact: Callable[[mpmath.mpf], mpmath.mpf], factor: float) -> Expr:
    """The series of ``e`` at ``oo`` to ``n`` terms, checked at ``2**8``,
    ``2**10``, ``2**12``."""
    series = e.series(x, oo, n)
    points = [mpmath.mpc(2)**k for k in (8, 10, 12)]
    _shrinks(_relative_errors(series, lambda t: exact(t.real), points), factor)
    return series


# ---------------------------------------------------------------------------
# incomplete gamma functions, both arguments to +oo


def test_uppergamma_x_plus_one_x_at_infinity() -> None:
    # Temme's transition region (z - a = O(sqrt(a))): uppergamma(x + 1, x) ~ gamma(x + 1)/2, the relative error
    # of the series to O(x**-3) goes down as x**-3 (by 64 from one point to the next)
    series = _at_infinity(uppergamma(x + 1, x), 3, lambda t: _upper(t + 1, t), 30)
    assert series.has(sqrt(2)*sqrt(pi)/2)
    series = _at_infinity(lowergamma(x + 1, x), 3, lambda t: _lower(t + 1, t), 30)


def test_incomplete_gamma_in_the_transition_region() -> None:
    _at_infinity(uppergamma(x, x), 3, lambda t: _upper(t, t), 30)
    _at_infinity(lowergamma(x, x), 3, lambda t: _lower(t, t), 30)
    # (x**-2: by 16)
    _at_infinity(uppergamma(x + Rational(1, 3), x - 1), 2, lambda t: _upper(t + mpmath.mpf(1)/3, t - 1), 8)


def test_incomplete_gamma_tails() -> None:
    # DLMF 8.11.6, 8.11.7 (z/a away from 1), and gamma(a) minus the other function
    _at_infinity(uppergamma(x, 2*x), 3, lambda t: _upper(t, 2*t), 30)
    _at_infinity(lowergamma(2*x, x), 3, lambda t: _lower(2*t, t), 30)
    _at_infinity(uppergamma(2*x, x), 3, lambda t: _upper(2*t, t), 30)
    _at_infinity(lowergamma(x, 2*x), 3, lambda t: _lower(t, 2*t), 30)
    # z/a going to infinity: the terms in powers of 1/z, not of a/(z - a)**2 (which stopped at one term)
    _at_infinity(uppergamma(x, x**2), 3, lambda t: _upper(t, t*t), 30)


def test_incomplete_gamma_limits() -> None:
    # Gruntz's algorithm with the forms _gammashift and _gammatail (MRV sets of a function of two moving
    # arguments raised NotImplementedError)
    assert limit((uppergamma(x, x)/gamma(x) - h)*sqrt(x), x, oo) == -sqrt(2)/(6*sqrt(pi))
    assert limit((uppergamma(x + 1, x) - x*uppergamma(x, x))*exp(x)/x**x, x, oo) == 1
    assert limit((uppergamma(x, 2*x)*exp(2*x)*x/(2*x)**x - 1)*x, x, oo) == -2
    assert limit((lowergamma(x, x/2)*exp(x/2)*x/(x/2)**x - 2)*x, x, oo) == -4


# ---------------------------------------------------------------------------
# Bessel functions at 0, symbolic and complex orders

nup = Symbol('nup', positive=True)
nun = Symbol('nun', negative=True)
nur = Symbol('nur', real=True)
s = Symbol('s', positive=True, noninteger=True)
sn = Symbol('sn', negative=True, noninteger=True)

_SMALL = [mpmath.mpf(10)**-k for k in (8, 16, 32)]


def _leading(e: Expr, exact: Exact, rule: dict[Symbol, Expr]) -> None:
    """The ratio of the function to its leading term tends to 1."""
    term = e.as_leading_term(x).xreplace(rule)
    with working_digits(60):
        ratios = [abs(exact(mpmath.mpc(t))/_value(term, mpmath.mpc(t)) - 1) for t in _SMALL]
    assert ratios[-1] < 1e-6 and ratios[-1] <= ratios[0], (e, ratios)


def test_bessel_leading_terms_of_complex_orders() -> None:
    one_i = mpmath.mpc(1, 1)
    assert besselk(1 + I, x).as_leading_term(x) == 2**I*x**(-1 - I)*gamma(1 + I)
    _leading(besselk(1 + I, x), lambda t: mpmath.besselk(one_i, t), {})
    _leading(besselk(-h - I, x), lambda t: mpmath.besselk(mpmath.mpc(-0.5, -1), t), {})
    _leading(bessely(1 + I, x), lambda t: mpmath.bessely(one_i, t), {})
    _leading(bessely(-1 + I, x), lambda t: mpmath.bessely(mpmath.mpc(-1, 1), t), {})
    _leading(hankel2(-h + I, x), lambda t: mpmath.hankel2(mpmath.mpc(-0.5, 1), t), {})


def test_bessel_leading_terms_of_negative_orders() -> None:
    # re(nu) < 0: the part of (z/2)**nu (DLMF 10.2.3 with 10.4.7, 10.27.4), at the integers too
    assert bessely(nun, x).as_leading_term(x) == -x**nun*cos(pi*nun)*gamma(-nun)/(2**nun*pi)
    for value in (Rational(-5, 4), Rational(-3, 10), Integer(-2)):
        v = mpmath.mpf(value.p)/value.q
        _leading(bessely(nun, x), lambda t: mpmath.bessely(v, t), {nun: value})
        _leading(hankel1(nun, x), lambda t: mpmath.hankel1(v, t), {nun: value})
        _leading(besselk(nun, x), lambda t: mpmath.besselk(v, t), {nun: value})


def test_bessel_leading_terms_refused() -> None:
    with pytest.raises(UnknownSignError, match='sign of re'):
        besselk(Symbol('nu'), x).as_leading_term(x)
    with pytest.raises(UnknownSignError, match='sign of nur'):
        bessely(nur, x).as_leading_term(x)
    # re(nu) = 0: an oscillation in log(x), no leading term
    with pytest.raises(NotImplementedError):
        besselk(I, x).as_leading_term(x)


def _bessel_series(e: Expr, exact: Exact, rule: dict[Symbol, Expr]) -> None:
    """The series to ``O(x**4)`` in each part: checked on the rays of
    arguments 0, 1, -2, 3 and pi (the cut, where both sides take the
    principal branch), the relative error divided by ``|x|**4`` bounded
    (the terms of a complex order turn with ``log(x)``: the error does not
    go down by the same factor at every step) and the error down by more
    than ``10**4`` from the first point to the last."""
    series = e.series(x, 0, 4).xreplace(rule)
    assert not series.has(type(e)), series
    for theta in (0, 1, -2, 3, mpmath.pi):
        with working_digits(60):
            points = [mpmath.mpf(2)**-k*mpmath.expj(theta) for k in (4, 6, 8)]
        errors = _relative_errors(series, exact, points)
        scaled = [error/abs(t)**4 for error, t in zip(errors, points)]
        assert max(scaled[1:]) <= 4*scaled[0] and errors[-1]*10**4 < errors[0], (e, theta, errors)


def test_bessel_series_of_symbolic_orders() -> None:
    def at(f: Callable[[mpmath.mpf, mpmath.mpc], mpmath.mpc], value: Rational) -> Exact:
        return lambda t: f(mpmath.mpf(value.p)/value.q, t)
    _bessel_series(besselk(s, x), at(mpmath.besselk, Rational(5, 4)), {s: Rational(5, 4)})
    _bessel_series(bessely(s, x), at(mpmath.bessely, Rational(3, 10)), {s: Rational(3, 10)})
    _bessel_series(hankel1(s, x), at(mpmath.hankel1, Rational(27, 10)), {s: Rational(27, 10)})
    _bessel_series(hankel2(sn, x), at(mpmath.hankel2, Rational(-5, 4)), {sn: Rational(-5, 4)})
    _bessel_series(bessely(sn, x), at(mpmath.bessely, Rational(-27, 10)), {sn: Rational(-27, 10)})
    _bessel_series(besselj(-s, x), at(mpmath.besselj, Rational(-5, 4)), {s: Rational(5, 4)})
    _bessel_series(besseli(-s, x), at(mpmath.besseli, Rational(-5, 2)), {s: Rational(5, 2)})
    _bessel_series(besselk(Rational(1, 3) + I, x), lambda t: mpmath.besselk(mpmath.mpc(1, 3)/3, t), {})
    _bessel_series(hankel1(-Rational(1, 3) + I, x), lambda t: mpmath.hankel1(mpmath.mpc(-1, 3)/3, t), {})


def test_bessel_series_refused_at_possible_integers() -> None:
    # at the integers the function has logarithmic terms and the coefficients of the two parts have poles
    with pytest.raises(NotImplementedError, match='known not to be an integer'):
        besselk(nup, x).series(x, 0, 3)
    # (an order of unknown sign: the expression itself, as for the series of other terms whose form depends on
    # a sign)
    nu = Symbol('nu')
    assert bessely(nu, x).series(x, 0, 3) == bessely(nu, x)


def test_bessel_limits_at_zero() -> None:
    assert limit(x**nup*besselk(nup, x), x, 0) == 2**(nup - 1)*gamma(nup)
    assert limit(x**(-nun)*besselk(nun, x), x, 0) == 2**(-nun - 1)*gamma(-nun)
    assert limit(x**(-nun)*bessely(nun, x), x, 0) == -cos(pi*nun)*gamma(-nun)/(2**nun*pi)
    assert limit(x**(1 + I)*besselk(1 + I, x), x, 0) == 2**I*gamma(1 + I)
    assert limit(x**(1 + I)*hankel2(1 + I, x), x, 0) == 2**(1 + I)*I*gamma(1 + I)/pi
    assert limit(x**nur*besselk(nur, x), x, 0, cases=True) == \
        Piecewise((2**(nur - 1)*gamma(nur), nur > 0), (oo, True))
