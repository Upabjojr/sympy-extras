"""Integration round 31, task L1: indefinite integrals of rational functions
of ``x`` and of the square root of a cubic or quartic in Legendre's
elliptic integrals (:mod:`sympy_extras.integrals.elliptic_indefinite`).

Every answer is checked against mpmath: its derivative at real points of
the intervals where the integrand is real and at complex points next to
them, and its increment over a subinterval against ``mpmath.quad`` of the
integrand (which catches a jump inside an interval)."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.core import I, Rational, Symbol, lt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import and_, true
from sympy_extras.core.relational import gt
from sympy_extras.functions import acos, asin, atan, elliptic_f, elliptic_pi, exp, piecewise, sqrt
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticF, EllipticPi
from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative

x = Symbol('x')
k = Symbol('k', positive=True)
a = Symbol('a', positive=True)
b = Symbol('b', positive=True)

MpFunction = Callable[[mpmath.mpf], mpmath.mpc]


def _value(e: Expr, point: Expr, values: Optional[dict[Symbol, Expr]] = None) -> complex:
    at: dict[Symbol, Expr] = {x: point}
    if values is not None:
        at.update(values)
    found = reliable_complex(e, 30, at)
    assert found is not None, (e, point)
    return found


def _check_derivative(F: Expr, f: Expr, points: Sequence[Expr], values: Optional[dict[Symbol, Expr]] = None) -> None:
    """``F' == f`` at the points (and at complex points next to them for
    one square root)."""
    derivative = F.diff(x)
    for point in points:
        expected = _value(f, point, values)
        got = _value(derivative, point, values)
        assert abs(got - expected) < 1e-12 * max(1.0, abs(expected)), (F, point, got, expected)


def _check_increment(F: Expr, f: MpFunction, lower: Expr, upper: Expr,
                     values: Optional[dict[Symbol, Expr]] = None) -> None:
    """``F(upper) - F(lower)`` against the quadrature of ``f``."""
    with mpmath.workdps(30):
        expected = complex(mpmath.quad(f, [mpmath.mpf(float(lower)), mpmath.mpf(float(upper))]))
    got = _value(F, upper, values) - _value(F, lower, values)
    assert abs(got - expected) < 1e-10 * max(1.0, abs(expected)), (F, lower, upper, got, expected)


def _antiderivative(f: Expr, assumptions: Assumptions = None) -> Expr:
    found = elliptic_antiderivative(f, x, assumptions)
    assert found is not None, f
    assert found.has(EllipticF) or found.has(EllipticE) or found.has(EllipticPi), found
    return found


def _r(p: int, q: int = 1) -> Rational:
    return Rational(p, q)


def test_cubic_with_one_real_root() -> None:
    # was: no antiderivative (Trager proves it is not elementary)
    f = 1/sqrt(x**3 + 1)
    F = _antiderivative(f)
    assert F == 3**_r(3, 4)*elliptic_f(acos((-x - 1 + sqrt(3))/(x + 1 + sqrt(3))), sqrt(3)/4 + _r(1, 2))/3
    _check_derivative(F, f, [_r(-1, 2), _r(0), _r(3), _r(17, 2), _r(1) + I/3, _r(-1, 2) - I/5])
    _check_increment(F, lambda t: 1/mpmath.sqrt(t**3 + 1), _r(-9, 10), _r(7))


def test_cubic_second_kind() -> None:
    f = x/sqrt(1 - x**3)
    F = _antiderivative(f)
    _check_derivative(F, f, [_r(-5), _r(-1, 2), _r(0), _r(9, 10), _r(-2) + I/7])
    _check_increment(F, lambda t: t/mpmath.sqrt(1 - t**3), _r(-6), _r(99, 100))


def test_even_quartic_four_real_roots_jacobi() -> None:
    f = 1/sqrt((1 - x**2)*(1 - 4*x**2))
    F = _antiderivative(f)
    assert F == piecewise((elliptic_f(asin(2*x), _r(1, 4))/2, and_(gt(x, -_r(1, 2)), lt(x, _r(1, 2)))),
                          (-elliptic_f(asin(1/x), _r(1, 4))/2, true))
    _check_derivative(F, f, [_r(-2, 5), _r(1, 10), _r(9, 20), _r(-3), _r(11, 10), _r(7)])
    _check_increment(F, lambda t: 1/mpmath.sqrt((1 - t**2)*(1 - 4*t**2)), _r(-2, 5), _r(9, 20))
    _check_increment(F, lambda t: 1/mpmath.sqrt((1 - t**2)*(1 - 4*t**2)), _r(11, 10), _r(9))
    _check_increment(F, lambda t: 1/mpmath.sqrt((1 - t**2)*(1 - 4*t**2)), _r(-9), _r(-11, 10))


def test_quartic_two_real_roots() -> None:
    f = x**2/sqrt(1 - x**4)
    F = _antiderivative(f)
    _check_derivative(F, f, [_r(-9, 10), _r(0), _r(1, 3), _r(1, 2) + I/4])
    _check_increment(F, lambda t: t**2/mpmath.sqrt(1 - t**4), _r(-99, 100), _r(19, 20))
    g = sqrt(1 - x**4)
    G = _antiderivative(g)
    assert G.has(x*sqrt(1 - x**4)/3)
    _check_derivative(G, g, [_r(-9, 10), _r(0), _r(1, 3), _r(1, 2) + I/4])
    _check_increment(G, lambda t: mpmath.sqrt(1 - t**4), _r(-1, 2), _r(19, 20))


def test_third_kind_with_a_pole() -> None:
    f = 1/((x - 2)*sqrt(x**3 - x))
    F = _antiderivative(f)
    assert F.has(elliptic_pi(_r(1, 3), asin(sqrt(x + 1)), _r(1, 2)))
    _check_derivative(F, f, [_r(-9, 10), _r(-1, 2), _r(-1, 10), _r(11, 10), _r(3, 2), _r(5, 2), _r(11)])
    _check_increment(F, lambda t: 1/((t - 2)*mpmath.sqrt(t**3 - t)), _r(-9, 10), _r(-1, 10))
    _check_increment(F, lambda t: 1/((t - 2)*mpmath.sqrt(t**3 - t)), _r(11, 10), _r(19, 10))
    _check_increment(F, lambda t: 1/((t - 2)*mpmath.sqrt(t**3 - t)), _r(21, 10), _r(30))


def test_third_kind_beyond_its_pole_is_continuous() -> None:
    # Pi(n) with n sin(theta)**2 = 1 at the removable point x = -3 of the
    # integrand: the real form keeps the antiderivative continuous there
    # (mpmath's continuation of Pi beyond the pole jumps by an imaginary
    # constant, as the logarithm of the odd part does)
    f = (x + 1)/((x - 3)**2*sqrt(x**4 - 1))
    F = _antiderivative(f)
    _check_derivative(F, f, [_r(-7, 2), _r(-5, 2), _r(-3, 2), _r(3, 2), _r(5), _r(-2) + I/9])
    _check_increment(F, lambda t: (t + 1)/((t - 3)**2*mpmath.sqrt(t**4 - 1)), _r(-5), _r(-2))
    assert abs(_value(F, _r(-301, 100)).imag) < 1e-20
    assert abs(_value(F, _r(-299, 100)).imag) < 1e-20


def test_four_real_roots_cross_ratio() -> None:
    f = 1/sqrt(x*(x - 1)*(x - 2)*(x - 3))
    F = _antiderivative(f)
    assert isinstance(F, Piecewise)
    _check_derivative(F, f, [_r(11, 10), _r(3, 2), _r(19, 10), _r(-1), _r(1, 2), _r(7, 2), _r(10)])
    _check_increment(F, lambda t: 1/mpmath.sqrt(t*(t - 1)*(t - 2)*(t - 3)), _r(11, 10), _r(19, 10))
    _check_increment(F, lambda t: 1/mpmath.sqrt(t*(t - 1)*(t - 2)*(t - 3)), _r(31, 10), _r(8))


def test_no_real_roots() -> None:
    f = 1/sqrt((x**2 + 1)*(x**2 + 4))
    F = _antiderivative(f)
    assert F == elliptic_f(atan(x), _r(3, 4))/2
    g = 1/sqrt(x**4 + 1)
    G = _antiderivative(g)
    _check_derivative(G, g, [_r(-5), _r(-1), _r(0), _r(1), _r(7), _r(1, 2) + I/3])
    # through x = -1, where the Mobius map has its pole
    _check_increment(G, lambda t: 1/mpmath.sqrt(t**4 + 1), _r(-6), _r(5))


def test_irreducible_factors_split_with_radicals() -> None:
    # x**3 + 2 by its real cube root, x**4 + 3*x**2 + 1 by Ferrari's method
    for f, mp in [(1/sqrt(x**3 + 2), lambda t: 1/mpmath.sqrt(t**3 + 2)),
                  ((x**2 + 1)/sqrt(x**4 + 3*x**2 + 1), lambda t: (t**2 + 1)/mpmath.sqrt(t**4 + 3*t**2 + 1)),
                  (1/sqrt(x**4 - 2), lambda t: 1/mpmath.sqrt(t**4 - 2))]:
        F = _antiderivative(f)
        _check_increment(F, mp, _r(13, 10), _r(6))


def test_elementary_parts() -> None:
    # the elementary part split off by Trager's reduction, the rational
    # part by the rational integrator
    f = x + 1/sqrt(x**3 + 1) + 1/(x*sqrt(x**3 + 1))
    F = _antiderivative(f)
    assert F.has(x**2/2)
    _check_derivative(F, f, [_r(-1, 2), _r(1, 3), _r(3), _r(2) + I/5])
    assert elliptic_antiderivative(1/(x*sqrt(x**3 + 1)), x) is not None


def test_parameters() -> None:
    f = 1/sqrt((1 - x**2)*(1 - k**2*x**2))
    F = _antiderivative(f, lt(k, 1))
    assert F == piecewise((elliptic_f(asin(x), k**2), and_(gt(x, -1), lt(x, 1))),
                          (-elliptic_f(asin(1/(k*x)), k**2), true))
    _check_derivative(F, f, [_r(-1, 2), _r(1, 3), _r(4), _r(-5)], {k: _r(1, 3)})
    g = 1/sqrt((x**2 + a**2)*(x**2 + b**2))
    G = _antiderivative(g, lt(a, b))
    assert G == elliptic_f(atan(x/a), (b**2 - a**2)/b**2)/b
    h = 1/sqrt(x**3 + a**3)
    H = _antiderivative(h)
    _check_derivative(H, h, [_r(-1, 2), _r(1, 3), _r(4)], {a: _r(3, 4)})
    _check_increment(H, lambda t: 1/mpmath.sqrt(t**3 + mpmath.mpf(27)/64), _r(-1, 2), _r(4), {a: _r(3, 4)})


def test_several_square_roots() -> None:
    # the product of the roots is sqrt(P) up to a sign on each interval
    f = 1/(sqrt(x)*sqrt(x**2 - 1))
    F = _antiderivative(f)
    _check_derivative(F, f, [_r(-9, 10), _r(-1, 2), _r(-1, 10), _r(11, 10), _r(5)])
    _check_increment(F, lambda t: 1/(mpmath.sqrt(t)*mpmath.sqrt(t**2 - 1)), _r(-9, 10), _r(-1, 10))
    g = sqrt((1 - x**2)/(4 - x**2))
    G = _antiderivative(g)
    _check_derivative(G, g, [_r(-1, 2), _r(1, 3), _r(-3), _r(5)])
    _check_increment(G, lambda t: mpmath.sqrt((1 - t**2)/(4 - t**2)), _r(-9, 10), _r(9, 10))
    _check_increment(G, lambda t: mpmath.sqrt((1 - t**2)/(4 - t**2)), _r(-7), _r(-3))


def test_refusals() -> None:
    # not of this kind, or the roots not found in real radicals
    assert elliptic_antiderivative(1/sqrt(x**5 + 1), x) is None
    assert elliptic_antiderivative(1/sqrt(x**2 + 1), x) is None
    assert elliptic_antiderivative(exp(x)/sqrt(x**3 + 1), x) is None
    assert elliptic_antiderivative(1/sqrt((x - 1)**2*(x + 1)*(x + 2)), x) is None
    assert elliptic_antiderivative(1/sqrt(x**4 + x + 1), x) is None
    assert elliptic_antiderivative(1/sqrt(x**3 - 3*x + 1), x) is None


def test_products_of_radicals_in_the_constants() -> None:
    # sqrt(5)*sqrt(10) = 5*sqrt(2) in the map of the interval through
    # infinity, sqrt(2)*sqrt(65) = sqrt(130) in the poles of the even part:
    # both were constants outside the field, and the integrals were refused
    f = (x**2 + 2*x + 3)/sqrt((x - 2)*(x + 3)*(x**2 + 1))
    F = _antiderivative(f)
    _check_derivative(F, f, [_r(-7), _r(-4), _r(3), _r(9)])
    _check_increment(F, lambda t: (t**2 + 2*t + 3)/mpmath.sqrt((t - 2)*(t + 3)*(t**2 + 1)), _r(5, 2), _r(9))
    g = 3*x/(sqrt((x**2 - 2*x + 5)*(x**2 + 2*x + 2))*(x**2 + 2))
    G = _antiderivative(g)
    _check_derivative(G, g, [_r(-3), _r(0), _r(1, 2), _r(4)])
    _check_increment(G, lambda t: 3*t/(mpmath.sqrt((t**2 - 2*t + 5)*(t**2 + 2*t + 2))*(t**2 + 2)), _r(-3), _r(4))


def test_several_roots_change_their_sign_at_infinity() -> None:
    # sqrt(x)*sqrt(x**3 + 1) is sqrt(x**4 + x) for x > 0 and its opposite
    # for x < -1: the interval through infinity is cut there (it was
    # refused, its check failing on one side)
    f = sqrt(x)/sqrt(x**3 + 1) + sqrt(x)*sqrt(x**3 + 1)
    F = elliptic_antiderivative(f, x)
    assert F is not None
    assert isinstance(F, Piecewise)
    _check_derivative(F, f, [_r(1, 2), _r(3), _r(-2), _r(-7)])
    _check_increment(F, lambda t: mpmath.sqrt(t)/mpmath.sqrt(t**3 + 1) + mpmath.sqrt(t)*mpmath.sqrt(t**3 + 1),
                     _r(-5), _r(-3, 2))


def test_variable_with_assumptions() -> None:
    # the cells are found for a plain variable (a positive x made the
    # checks at the negative points of the other cell fail)
    xp = Symbol('x', positive=True)
    f = 1/sqrt(xp**3 - xp)
    F = elliptic_antiderivative(f, xp)
    assert F is not None
    assert F == sqrt(2)*elliptic_f(asin(sqrt(xp - 1)/sqrt(xp)), _r(1, 2))
