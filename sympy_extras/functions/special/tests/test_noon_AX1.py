"""Regression tests of the noon round, task AX1: the facts (``is_*``) of the
special functions, found by the randomised cross-check of the assumptions
against numerical values at sample points; each value is checked with
mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.functions import beta, erf2, gamma, multigamma


def _gamma_sign(arg: Basic) -> int:
    """The sign of ``gamma(arg)`` at a rational ``arg`` by mpmath."""
    assert isinstance(arg, Rational)
    return 1 if mpmath.gamma(mpmath.mpf(arg.p) / arg.q) > 0 else -1


def test_gamma_sign_of_a_noninteger_argument_of_unknown_sign() -> None:
    y = Symbol('y', odd=True)
    half = Rational(1, 2)
    e = gamma(y + half)
    # gamma(y + 1/2) was is_positive False, is_nonpositive True for an odd y (SymPy's rule: the parity of
    # floor(y + 1/2), which gives the sign on the negative axis only): gamma(3/2) = sqrt(pi)/2 > 0 at y = 1
    assert _gamma_sign((y + half).subs(y, 1)) == 1 and _gamma_sign((y + half).subs(y, -1)) == -1
    assert e.is_positive is None and e.is_negative is None
    assert e.is_nonpositive is None and e.is_nonnegative is None
    assert e.is_real is True and e.is_zero is False
    assert (sqrt(2)*e).is_positive is None
    assert gamma(y + Rational(1, 3)).is_positive is None
    # an even floor gives a positive value on both sides of 0: gamma(1/2), gamma(-3/2) = 4*sqrt(pi)/3
    ev = Symbol('e', even=True)
    assert _gamma_sign((ev + half).subs(ev, 0)) == 1 and _gamma_sign((ev + half).subs(ev, -2)) == 1
    assert gamma(ev + half).is_positive is True
    # an odd floor on the negative axis: gamma(-1/2) = -2*sqrt(pi), gamma(-5/2) < 0
    m = Symbol('m', odd=True, negative=True)
    assert _gamma_sign((m + half).subs(m, -1)) == -1 and _gamma_sign((m + half).subs(m, -3)) == -1
    assert gamma(m + half).is_negative is True and gamma(m + half).is_positive is False
    # an odd floor on the positive axis: positive
    q = Symbol('q', odd=True, positive=True)
    assert _gamma_sign((q + half).subs(q, 1)) == 1 and gamma(q + half).is_positive is True


def test_beta_of_an_argument_which_is_not_real() -> None:
    # beta(a, 2) = 1/(a*(a + 1)) was is_real False for a which is not real: at a = -1/2 + I it is -4/5
    assert abs(mpmath.beta(mpmath.mpc(-0.5, 1), 2) + mpmath.mpf(4) / 5) < 1e-12
    assert abs(mpmath.im(mpmath.beta(mpmath.mpc(1, 1), 2))) > mpmath.mpf(1) / 10
    for a in (Symbol('a', real=False), Symbol('a', complex=True, real=False)):
        assert beta(a, Integer(2)).is_real is None and beta(Integer(2), a).is_real is None
    # real arguments away from the poles, of both signs: real (beta(-1/2, 2) = -4)
    assert abs(mpmath.beta(-0.5, 2) + 4) < 1e-12 and mpmath.beta(0.5, 2) > 0
    assert beta(Symbol('x', positive=True), Integer(2)).is_real is True


def test_multigamma_of_a_half_integer_with_an_order_of_unknown_size() -> None:
    # multigamma(x, p) = pi**(p*(p - 1)/4)*gamma(x)*gamma(x - 1/2)*...*gamma(x - (p - 1)/2)
    p = Symbol('p', integer=True, positive=True)
    half = Rational(1, 2)
    # multigamma(-1/2, p) was is_real False: at p = 1 it is gamma(-1/2) = -2*sqrt(pi), real
    assert abs(mpmath.gamma(-0.5) + 2 * mpmath.sqrt(mpmath.pi)) < 1e-12
    assert multigamma(-half, Integer(1)) == -2*sqrt(pi)
    assert multigamma(-half, p).is_real is None
    # an order p + 1 >= 2 takes in gamma(-1), a pole
    assert multigamma(-half, p + 1).is_real is False
    # at a pole of gamma itself whatever the order
    n = Symbol('n', integer=True, nonpositive=True)
    assert multigamma(n, p).is_real is False
    # no pole: 2*x is not an integer, or 2*x > p - 1 (gamma(1/3), gamma(-1/6), ... are real)
    assert mpmath.gamma(mpmath.mpf(1) / 3) > 0 and mpmath.gamma(-mpmath.mpf(1) / 6) < 0
    assert multigamma(Rational(1, 3), p).is_real is True


def test_erf2_of_distinct_arguments_off_the_real_line() -> None:
    x = Symbol('x')
    # erf2(x, x + 1) = erf(x + 1) - erf(x) was is_zero False for every x; off the real line erf takes
    # a value twice: at x = -1/2 + t*I, 2*re(erf(1/2 + t*I)) vanishes for t = 3.30911...
    t = mpmath.findroot(lambda u: mpmath.re(mpmath.erf(mpmath.mpc(0.5, u))), 3.3)
    point = mpmath.mpc(-0.5, t)
    assert abs(mpmath.erf(point + 1) - mpmath.erf(point)) < 1e-10 * abs(mpmath.erf(point))
    assert erf2(x, x + 1).is_zero is None
    # erf is increasing on the real line: of real arguments of both signs, erf2 of distinct ones is not 0
    assert all(mpmath.erf(u + 1) - mpmath.erf(u) > 0 for u in (-3, -0.5, 0.5, 3))
    r = Symbol('r', real=True)
    assert erf2(r, r + 1).is_zero is False and erf2(x, x).is_zero is True
