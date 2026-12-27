"""Tests of the conditions of validity of the theorems on G-functions in
:mod:`sympy_extras.integrals.meijerint` (task MF of the Meijer G work):
each value is compared with an mpmath quadrature of the integrand, each
refusal is of an integral which diverges."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_value
from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.functions import (besseli, cosh, elliptic_e, elliptic_k, exp, meijerg, sinh, sqrt)
from sympy_extras.integrals.meijerint import (_g, _inverted, _left_supported, _right_supported,
                                              meijerint_definite)

x = Symbol('x')
a = Symbol('a')
R = Rational
Mp = Callable[[mpmath.mpf], mpmath.mpf]


def _quad(f: Mp, lo: float, hi: Optional[float]) -> complex:
    """The integral of ``f`` over ``(lo, hi)`` (``hi`` None for infinity),
    with the substitution ``t = end + h*u**6`` at both ends of a finite
    range, which makes the algebraic and logarithmic end singularities
    smooth."""
    with mpmath.workdps(25):
        if hi is None:
            return complex(mpmath.quad(f, [lo, lo + 1, lo + 4, mpmath.inf]))
        left, right = mpmath.mpf(lo), mpmath.mpf(hi)
        h = (right - left) / 2

        def near(end: mpmath.mpf, sign: int) -> Mp:
            def g(u: mpmath.mpf) -> mpmath.mpf:
                t = end + sign * h * u**6
                return mpmath.mpf(0) if t in (left, right) else f(t) * 6 * h * u**5
            return g
        return complex(mpmath.quad(near(left, 1), [0, 0.5, 1]) + mpmath.quad(near(right, -1), [0, 0.5, 1]))


def _value(e: Expr, values: Optional[dict[Symbol, Expr]] = None) -> complex:
    v = reliable_value(e, 15, values)
    assert v is not None
    return complex(v)


def _close(u: complex, v: complex) -> bool:
    return abs(u - v) <= 1e-9 * max(1.0, abs(v))


def _check(f: Expr, lo: Expr, hi: Expr, integrand: Mp, cond: Boolean = true) -> None:
    found = meijerint_definite(f, x, lo, hi)
    assert found is not None, f
    assert found[1] == cond
    upper = None if hi == oo else float(_value(hi).real)
    assert _close(_value(found[0]), _quad(integrand, float(_value(lo).real), upper)), (f, found)


def test_case_5_of_prudnikov_gave_a_value_to_a_divergent_integral() -> None:
    # (1 - 2*x)**(-3/2)*(1 - x)**2 over (0, 1/2), as G-functions: case 5 of
    # [P] 2.24.1 (Re(mu + rho) < 1 for sigma != omega) gave
    # -1/(12*sqrt(pi)); the integral diverges at x = 1/2
    f = meijerg([], [R(-1, 2)], [0], [], 2 * x) * meijerg([], [3], [0], [], x)
    assert meijerint_definite(f, x, Integer(0), oo) is None


def test_singular_point_outside_the_range() -> None:
    # the same functions with the scales exchanged: the singular point of
    # (1 - x)**(-3/2) is outside (0, 1/2), where (1 - 2*x)**2 vanishes
    f = meijerg([], [R(-1, 2)], [0], [], x) * meijerg([], [3], [0], [], 2 * x)
    _check(f, Integer(0), oo,
           lambda t: (1 - t)**-1.5 * (1 - 2 * t)**2 / (2 * mpmath.gamma(-0.5)) if t < 0.5 else mpmath.mpf(0))


def test_singular_points_at_the_same_end() -> None:
    # G^{2,0}_{2,2}(x) ~ (1 - x)**(13/6)/Gamma(13/6) times (1 - x)**(-9/4): the
    # product is integrable at 1 (Re(mu + rho) < 1), each factor alone not
    # by the case 4 of [P] (refused before)
    g1 = meijerg([], [2, R(3, 2)], [0, R(1, 3)], [], x)
    g2 = meijerg([], [R(-5, 4)], [0], [], x)

    def integrand(t: mpmath.mpf) -> mpmath.mpf:
        return mpmath.meijerg([[], [2, 1.5]], [[0, mpmath.mpf(1) / 3], []], t) \
            * (1 - t)**-2.25 / mpmath.gamma(-1.25)
    found = meijerint_definite(g1 * g2, x, Integer(0), oo)
    assert found is not None and found[1] == true
    assert _close(_value(found[0]), _quad(integrand, 0, 1))
    # with (1 - x)**(7/6): the product is (1 - x)**(-13/12) at 1
    g1 = meijerg([], [1, R(3, 2)], [0, R(1, 3)], [], x)
    assert meijerint_definite(g1 * g2, x, Integer(0), oo) is None


def test_finite_ranges_outside_the_sector() -> None:
    # integrals over (0, b) are those of heaviside(b - x)*f(x); [P] has no
    # case for an f outside the sector of its Mellin-Barnes integral
    # (exp(x), besseli, cosh, (2 - x)**a) or with its singular point at the
    # end of the range (elliptic_k(x) on (0, 1)): all these were refused
    _check(sqrt(x) * exp(x), Integer(0), Integer(1), lambda t: mpmath.sqrt(t) * mpmath.exp(t))
    _check(sqrt(x) * exp(x), Integer(0), Integer(2), lambda t: mpmath.sqrt(t) * mpmath.exp(t))
    _check(exp(2 * x) / sqrt(x), Integer(0), Integer(1), lambda t: mpmath.exp(2 * t) / mpmath.sqrt(t))
    _check(besseli(0, x) * sqrt(1 - x), Integer(0), Integer(1), lambda t: mpmath.besseli(0, t) * mpmath.sqrt(1 - t))
    _check(x * besseli(1, 2 * x), Integer(0), Integer(1), lambda t: t * mpmath.besseli(1, 2 * t))
    _check(cosh(x) / sqrt(1 - x), Integer(0), Integer(1), lambda t: mpmath.cosh(t) / mpmath.sqrt(1 - t))
    _check(sinh(x) / x, Integer(0), Integer(1), lambda t: mpmath.sinh(t) / t)
    _check(sqrt(2 - x) / sqrt(1 - x), Integer(0), Integer(1), lambda t: mpmath.sqrt(2 - t) / mpmath.sqrt(1 - t))
    _check((1 - x)**R(3, 2) * (2 - x)**R(1, 3), Integer(0), Integer(1),
           lambda t: (1 - t)**1.5 * mpmath.cbrt(2 - t))


def test_elliptic_integrals_over_the_unit_interval() -> None:
    # K(x) = G(-x)/2 has its singular point at x = 1, the end of the range
    _check(elliptic_k(x), Integer(0), Integer(1), mpmath.ellipk)
    _check(x * elliptic_k(x), Integer(0), Integer(1), lambda t: t * mpmath.ellipk(t))
    _check(x * elliptic_k(x**2), Integer(0), Integer(1), lambda t: t * mpmath.ellipk(t**2))
    _check(elliptic_k(x) / sqrt(1 - x), Integer(0), Integer(1), lambda t: mpmath.ellipk(t) / mpmath.sqrt(1 - t))
    _check(sqrt(x) * elliptic_e(x), Integer(0), Integer(1), lambda t: mpmath.sqrt(t) * mpmath.ellipe(t))


def test_conditions_on_a_parameter() -> None:
    # the condition is the integrability at the end of the range
    for f, integrand in ((exp(x) * (1 - x)**a, lambda t, s: mpmath.exp(t) * (1 - t)**s),
                         (elliptic_k(x) * (1 - x)**a, lambda t, s: mpmath.ellipk(t) * (1 - t)**s)):
        found = meijerint_definite(f, x, Integer(0), Integer(1))
        assert found is not None
        value, cond = found
        assert cond.subs(a, R(-1, 2)) == true and cond.subs(a, R(-3, 2)) != true
        for s in (R(-1, 2), R(1, 3), Integer(2)):
            assert _close(_value(value.subs(a, s)), _quad(lambda t: integrand(t, mpmath.mpf(s.p) / s.q), 0, 1))


def test_supported_on_one_side() -> None:
    assert _left_supported(_g([], [R(1, 2)], [0], [], x))
    assert not _left_supported(_g([R(1, 2)], [], [], [0], x))
    assert _right_supported(_g([R(1, 2)], [], [], [0], x))
    assert not _right_supported(_g([], [], [0], [], x))
    assert _left_supported(_g([], [1, 2], [0, R(1, 2)], [], x))


def test_inverted_pair_has_the_same_product() -> None:
    # G1(2*x)*G2(3*x) at x = 1/t is 2**(-2)*t**2 times the inverted pair at t
    g1 = _g([], [R(3, 2)], [0], [], 2 * x)
    g2 = _g([], [], [R(1, 3)], [R(-1, 3)], 3 * x)
    f1, f2 = _inverted(g1, g2, x)
    for point in (R(7, 10), R(5, 2), Integer(4)):
        lhs = (g1 * g2).subs(x, 1 / point) / point**2
        rhs = (f1 * f2).subs(x, point) / 4
        assert _close(_value(lhs), _value(rhs))
