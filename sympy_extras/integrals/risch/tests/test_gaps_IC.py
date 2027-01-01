"""Gaps round, task IC: the logarithmic part of a real rational function
whose roots of the polynomials of Lazard, Rioboo and Trager have no parts
written without ``I`` (a quartic whose resolvent cubic is a casus
irreducibilis, sympy/sympy#32193 group B), or are not found in radicals,
with logarithms of arguments of degree two or more in ``x``: the
antiderivative was complex and jumped on the real line where the
integrand is continuous. It is real and continuous now, the pairs of
conjugate roots written through their real parts as real algebraic
numbers (:func:`~sympy_extras.integrals.risch.rationaltools.real_parts_form`).

Every antiderivative is differentiated exactly and the derivative
evaluated at 300 bits at real points of both signs and at complex points,
and its differences over the intervals of a grid of the real line are
compared with mpmath's quadrature of the integrand (a jump would show in
one of them)."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core._precision import working_digits
from sympy_extras.core.expr import Expr
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import Atan, Log, atan, log
from sympy_extras.integrals.risch.rationaltools import log_to_real, ratint, real_parts_form
from sympy_extras.polys.complexrootof import ComplexRootOf
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.rootoftools import RootSum

x, t = Symbol('x'), Symbol('t')
u = x - 1/x

_BITS = 300


def _value(e: Expr) -> mpmath.mpc:
    found = numeric_value(e, _BITS)
    assert found is not None, e
    return found


def _check_antiderivative(F: Expr, f: Expr, grid: list[Rational]) -> None:
    """``F' == f`` at 300 bits at real points of both signs and complex
    points, and ``F(b) - F(a)`` the quadrature of ``f`` over the intervals
    of ``grid`` (no pole of ``f`` in them)."""
    assert not F.has(I)
    derivative = F.diff(x)
    for point in (Rational(-21, 10), Rational(-7, 10), Rational(-1, 1000), Rational(3, 5), Rational(19, 10),
                  Rational(4, 5) + I/2, -Rational(6, 5) - 3*I/10):
        assert abs(_value(derivative.subs(x, point)) - _value(f.subs(x, point))) < mpmath.mpf(10)**-80
    fs = str(f)
    numerator, denominator = cancel(f).as_numer_denom()
    top = [_mp_rational(c) for c in Poly(numerator, x).all_coeffs()]
    bottom = [_mp_rational(c) for c in Poly(denominator, x).all_coeffs()]
    with working_digits(30):
        def integrand(v: mpmath.mpf) -> mpmath.mpf:
            return mpmath.polyval(top, v)/mpmath.polyval(bottom, v)
        for lower, upper in zip(grid, grid[1:]):
            exact = _value(F.subs(x, upper) - F.subs(x, lower))
            numeric = mpmath.quad(integrand, [mpmath.mpf(lower.p)/lower.q, mpmath.mpf(upper.p)/upper.q])
            assert abs(exact - numeric) < 1e-12, (fs, lower, upper, exact, numeric)


def _mp_rational(c: Expr) -> mpmath.mpf:
    assert isinstance(c, Rational)
    return mpmath.mpf(c.p)/c.q


def _grid(low: int, high: int, steps: int) -> list[Rational]:
    return [Rational(low*steps + (high - low)*k, steps) for k in range(steps + 1)]


def test_casus_irreducibilis_quartic() -> None:
    # sympy/sympy#32193 B, RT1: the logarithmic part is a sum over the
    # roots of 229*t**4 + 18*t**2 + 8*t + 1, whose radicals have complex
    # cube roots; the antiderivative was complex logarithms which jumped by
    # 5.37 on the real line (f has no real pole)
    f = (-x**4 - 2*x**2)/(x**8 - 8*x**6 - x**5 + 25*x**4 + 2*x**3 - 32*x**2 + 16)
    F = ratint(f, x)
    assert F.has(Atan) and F.has(ComplexRootOf)
    _check_antiderivative(F, f, _grid(-6, 6, 24))


def test_casus_irreducibilis_quartic_of_a_rational_argument() -> None:
    # 1/(u**4 + u + 1) times u' for u = x - 1/x (jump 5.37 before)
    f = cancel((1 + 1/x**2)/(u**4 + u + 1))
    F = ratint(f, x)
    assert not F.has(RootSum)
    grid = [g for g in _grid(-6, 6, 24) if g != 0]
    _check_antiderivative(F, f, [g for g in grid if g < 0])
    _check_antiderivative(F, f, [g for g in grid if g > 0])


def test_roots_not_in_radicals() -> None:
    # 1/(u**5 - u + 1) times u': the roots of the quintic are not found in
    # radicals; the RootSum of logarithms of quadratics jumped by 5.17
    f = cancel((1 + 1/x**2)/(u**5 - u + 1))
    F = ratint(f, x)
    assert not F.has(RootSum) and F.has(Atan)
    # the real poles: -1.7415..., 0.5742..., and 0
    _check_antiderivative(F, f, _grid(-6, -2, 8))
    _check_antiderivative(F, f, [Rational(-3, 2), Rational(-1), Rational(-1, 2), Rational(-1, 10)])
    _check_antiderivative(F, f, [Rational(1, 10), Rational(1, 2)])
    _check_antiderivative(F, f, _grid(1, 6, 10))


def test_quadratic_composition() -> None:
    f = cancel((2*x + 1)/((x**2 + x)**4 + (x**2 + x) + 1))
    F = ratint(f, x)
    _check_antiderivative(F, f, _grid(-5, 4, 18))


def test_linear_arguments_keep_their_form() -> None:
    # the logarithms of linear polynomials x - c, c not real, do not jump:
    # the sum over the roots of a quintic stays a RootSum
    F = ratint(1/(x**5 - x + 1), x)
    assert F.has(RootSum)


def test_real_parts_form() -> None:
    assert real_parts_form(x**2 + t, t**2 + 1, x, t) == 2*atan(x**2)
    # a real root of q: its logarithm r*log(h(r, x)); here q = (t - 1)*(t**2 + 1)
    found = real_parts_form(x**2 + t, (t - 1)*(t**2 + 1), x, t)
    assert found == log(x**2 + 1) + 2*atan(x**2)
    # not rational data: refused
    assert real_parts_form(x**2 + t*Symbol('c'), t**2 + 1, x, t) is None
    # the derivative of the form is that of the sum over the roots
    h, q = x**2 + x*(t**3 - t) - 2, 229*t**4 + 18*t**2 + 8*t + 1
    F = real_parts_form(h, q, x, t)
    assert F is not None and not F.has(I)
    point = Rational(7, 10)
    with working_digits(100):
        # the roots of q by mpmath at 100 digits
        p = mpmath.mpf(7)/10
        expected = mpmath.mpc(0)
        for r in mpmath.polyroots([229, 0, 18, 8, 1], maxsteps=200, extraprec=400):
            expected += r*(2*p + r**3 - r)/(p**2 + p*(r**3 - r) - 2)
        assert abs(_value(F.diff(x).subs(x, point)) - expected) < mpmath.mpf(10)**-80


def test_log_to_real_by_the_real_parts() -> None:
    # log_to_real itself: the quartic of the issue with the argument of
    # ratint's logarithmic part
    h = x**2 + x*(-2061*t**3/64 + 687*t**2/64 - 391*t/64 - Rational(27, 64)) - 2
    q = 229*t**4 + 18*t**2 + 8*t + 1
    found = log_to_real(h, q, x, t)
    assert found is not None and not found.has(I) and found.has(Log)
    assert found == real_parts_form(h, q, x, t)
