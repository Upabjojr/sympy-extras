"""Regression tests of the known bugs of batch 28: the branches of a
hypergeometric expansion, the values of Meijer G-functions at their
singular point 1, polar numbers left in the values of ``meijerint``, the
table entry of ``Heaviside(1 - c*x)``, the numerical check of integrands
oscillating like ``sin(sqrt(x**2 + 1))`` and the time of the
``sqrt(2 + 2*sin(x))`` example of the conventions. Every closed form is
compared with mpmath (functions or quadrature written independently),
at real, negative and complex points where there is a variable."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex, reliable_value
from sympy_extras._timeout import clock
from sympy_extras.core import Catalan, I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.functions import (Heaviside, atan, besselj, cos, elliptic_k, exp_polar, floor, im, log, re, sin,
                                    sqrt)
from sympy_extras.functions.elementary.exponential import ExpPolar
from sympy_extras.functions.special.hyper import Hyper, MeijerG, hyper, meijerg
from sympy_extras.integrals.antiderivative import _on_the_real_line, antiderivative_integral, quick_shape
from sympy_extras.integrals.definite import _asymptotic_frequency, definite_integral, verify_numerically
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.meijerint import _principal_arguments, meijerint_definite
from sympy_extras.settings import configure, settings
from sympy_extras.simplify.hyperexpand import _single_series_at_one, hyperexpand
from sympy_extras.simplify.hypersum import special_constants

R = Rational
ZERO = Integer(0)
ONE = Integer(1)

x = Symbol('x')
a = Symbol('a', positive=True)
b = Symbol('b', positive=True)

Integrand = Callable[[mpmath.mpf], mpmath.mpf]


def _number(e: Expr, digits: int = 20) -> complex:
    found = reliable_complex(e, digits)
    assert found is not None, e
    return found


def _close(found: complex, expected: complex, tolerance: float = 1e-12) -> bool:
    return abs(found - expected) <= tolerance * max(1.0, abs(expected))


def _quad(integrand: Integrand, points: list[mpmath.mpf]) -> complex:
    with mpmath.workdps(25):
        return complex(mpmath.quad(integrand, points))


def _mp_meijerg(an: Sequence[Expr], aother: Sequence[Expr], bm: Sequence[Expr], bother: Sequence[Expr],
                z: mpmath.mpf) -> complex:
    def mp(e: Expr) -> mpmath.mpf:
        found = reliable_value(e, 30)
        assert found is not None
        return mpmath.mpf(str(found))
    with mpmath.workdps(20):
        return complex(mpmath.meijerg([[mp(e) for e in an], [mp(e) for e in aother]],
                                      [[mp(e) for e in bm], [mp(e) for e in bother]], z))


#: points of every sector of the plane (|arg x| < pi/6 was the only right one), the negative axis among them
_SECTOR_POINTS = (R(9, 10), R(1, 2) + R(4, 5)*I, R(-3, 5) + R(4, 5)*I, -1 + I/5, R(-4, 5), R(-7, 10) - I/2,
                  R(1, 2) - R(9, 10)*I, R(3, 10) + R(1, 10)*I)


def test_hyperexpand_of_a_power_argument_on_every_sheet() -> None:
    # the bug: hyperexpand(hyper([2/3], [5/3], -x**6)) was
    # x**(-4)*lowergamma(2/3, x**6)*2/3, the power x**(-4) of the expansion
    # at -x**6 taken on another branch than the (x**6)**(-2/3) the
    # function needs: right only for |arg x| < pi/6 (off by 1.4 at arg x = 1)
    f = hyper([R(2, 3)], [R(5, 3)], -x**6)
    e = hyperexpand(f)
    assert not e.has(Hyper)
    for point in _SECTOR_POINTS:
        found = _number(e.subs(x, point))
        z = complex(_number(point))
        with mpmath.workdps(25):
            expected = complex(mpmath.hyp1f1(mpmath.mpf(2)/3, mpmath.mpf(5)/3, -mpmath.mpc(z)**6))
        assert _close(found, expected), (point, found, expected)


def test_meijerg_at_one_by_one_series() -> None:
    # the bug: a G-function at its singular point 1 (p - m - n even) had no
    # value, nan in SymPy and mpmath; meijerint_definite of
    # elliptic_k(-x**2)/(1 + x**2) over (0, oo) was meijerg(..., 1)/4
    g = meijerg([R(1, 2), R(1, 2), R(1, 2)], [], [ZERO, R(1, 2)], [ZERO], ONE)
    e = hyperexpand(g)
    assert not e.has(MeijerG, Hyper)
    assert _close(_number(e), _number(8*Catalan))
    # (mpmath has nan at 1 itself)
    assert _close(_number(e), _mp_meijerg([R(1, 2)]*3, [], [ZERO, R(1, 2)], [ZERO], 1 - mpmath.mpf(10)**-9), 1e-7)
    value, condition = meijerint_definite(elliptic_k(-x**2)/(1 + x**2), x, ZERO, oo) or (None, None)
    assert value is not None and condition is not None and not value.has(MeijerG)
    with mpmath.workdps(25):
        expected = complex(mpmath.quad(lambda t: mpmath.ellipk(-t**2)/(1 + t**2), [0, 1, mpmath.inf]))
    assert _close(_number(value), expected)


def test_meijerg_at_one_by_log_2() -> None:
    # the bug: meijerint_definite(atan(x)/(x*(1 + x**2)), x, 0, oo) was a
    # G-function at 1 (nan numerically), the value pi*log(2)/2
    value, condition = meijerint_definite(atan(x)/(x*(1 + x**2)), x, ZERO, oo) or (None, None)
    assert value is not None and condition is not None and not value.has(MeijerG)
    expected = _quad(lambda t: mpmath.atan(t)/(t*(1 + t**2)), [0, 1, mpmath.inf])
    assert _close(_number(value), expected)
    assert _close(_number(value), _number(pi*log(2)/2))


def _mellin_barnes_at_one(an: Sequence[Expr], bm: Sequence[Expr], b3: Expr) -> complex:
    """``G^{2,3}_{3,3}(1 | an; bm, b3)`` as its Mellin-Barnes integral along
    ``re(s) = c`` between the poles, with mpmath (DLMF 16.17.1): it
    converges exponentially at 1 since ``c* = 2``."""
    def mp(c: Expr) -> mpmath.mpf:
        return mpmath.mpf(_number(c).real)
    c = (max(mp(e) for e in an) - 1 + min(mp(e) for e in bm))/2

    def integrand(t: mpmath.mpf) -> mpmath.mpc:
        s = mpmath.mpc(c, t)
        return (mpmath.gamma(mp(bm[0]) - s)*mpmath.gamma(mp(bm[1]) - s)*mpmath.gamma(1 - mp(an[0]) + s)
                * mpmath.gamma(1 - mp(an[1]) + s)*mpmath.gamma(1 - mp(an[2]) + s)*mpmath.rgamma(1 - mp(b3) + s))
    with mpmath.workdps(25):
        return complex(mpmath.quad(integrand, [-mpmath.inf, 0, mpmath.inf])/(2*mpmath.pi))


def test_meijerg_at_one_series_formula() -> None:
    # the reduction of G^{2,3}_{3,3}(1) (and of its inversion G^{3,2}_{3,3})
    # to one 3F2 at 1, at generic parameters, against the Mellin-Barnes
    # integral at 1 written with mpmath
    for an, bm, b3 in (([R(1, 3), R(1, 4), R(1, 5)], [R(1, 2), R(7, 2)], R(1, 9)),
                       ([R(2, 5), R(-1, 4), R(1, 7)], [R(3, 5), R(5, 2)], R(-2, 9))):
        with configure(numerical_checks=False):
            found = _single_series_at_one(an, [], bm, [b3], True)
            inverted = _single_series_at_one([1 - c for c in bm], [1 - b3], [1 - c for c in an], [], True)
        assert found is not None and inverted is not None
        expected = _mellin_barnes_at_one(an, bm, b3)
        assert _close(_number(found, 15), expected, 1e-12)
        assert _close(_number(inverted, 15), expected, 1e-12)
    # no value from the series where the parameters miss its conditions
    assert _single_series_at_one([R(2, 3), R(3, 4), R(2, 7)], [], [R(4, 5), R(1, 3)], [R(8, 9)], True) is None


def test_meijerg_at_one_new_values() -> None:
    # the bug: these G-functions at 1 stayed unevaluated (nan in mpmath):
    # by one 3F2 at 1 (pi**3, pi**2/6) and by the limit from inside of the
    # closed form of the inverted function (1)
    h = R(1, 2)
    for an, bm, b3, value in (([ONE, ONE, ONE], [h, h], ZERO, pi**3), ([ONE, ONE, ONE], [ONE, ONE], ZERO, pi**2/6)):
        e = hyperexpand(meijerg(an, [], bm, [b3], ONE))
        assert e == value
        assert _close(_mellin_barnes_at_one(an, bm, b3), _number(value), 1e-12)
    # G^{3,2}_{3,3}(1 | 1, 1; 1; 1, 1, 1) = G^{2,3}_{3,3}(1 | 0, 0, 0; 0, 0; 0)
    e = hyperexpand(meijerg([ONE, ONE], [ONE], [ONE, ONE, ONE], [], ONE))
    assert not e.has(MeijerG, Hyper)
    assert _close(_number(e), _mellin_barnes_at_one([ZERO, ZERO, ZERO], [ZERO, ZERO], ZERO), 1e-12)


def test_special_constants_of_3f2_at_one() -> None:
    # the bug: the three 3F2 at 1 whose values are Catalan's constant and
    # log(2) stayed unevaluated
    h, t = R(1, 2), R(3, 2)
    table = (([h, h, h], [ONE, t], 4*Catalan/pi), ([ONE, h, ONE], [t, t], 2*Catalan), ([h, h, h], [t, t], pi*log(2)/2))
    for ap, bq, value in table:
        assert hyperexpand(hyper(ap, bq, ONE)) == value
        with mpmath.workdps(30):
            expected = complex(mpmath.hyp3f2(*[mpmath.mpf(_number(c).real) for c in (*ap, *bq)], 1))
        assert _close(_number(value), expected, 1e-15)
    assert len(special_constants()) == len(table)


def test_no_polar_numbers_in_meijerint_values() -> None:
    # the bug: the value of cos(x**2)*besselj(0, x) over (0, oo) had
    # besseli(1/2, exp_polar(I*pi/2)/8), a polar number on the principal
    # sheet that unpolarify keeps inside a branched function
    value, _ = meijerint_definite(cos(x**2)*besselj(0, x), x, ZERO, oo) or (None, None)
    assert value is not None and not value.has(ExpPolar)
    with mpmath.workdps(25):
        # int_0^oo exp(-p*x**2)*J0(x) = sqrt(pi/(4*p))*exp(-1/(8*p))*I0(1/(8*p)) at p = -I
        expected = complex(mpmath.sqrt(mpmath.pi)/2*mpmath.besselj(0, mpmath.mpf(1)/8)
                           * mpmath.cos(mpmath.pi/4 - mpmath.mpf(1)/8))
    assert _close(_number(value), expected)
    value, _ = meijerint_definite(sin(x**2)*besselj(1, x)/x, x, ZERO, oo) or (None, None)
    assert value is not None and not value.has(ExpPolar)
    with mpmath.workdps(25):
        expected = complex(mpmath.quadosc(lambda t: mpmath.sin(t**2)*mpmath.besselj(1, t)/t, [0, mpmath.inf],
                                          zeros=lambda n: mpmath.sqrt(mpmath.pi*n)))
    assert _close(_number(value), expected)
    # a polar number on the cut, or of a factor of unknown sign, stays
    for e in (besselj(R(1, 3), exp_polar(I*pi)*a), besselj(R(1, 3), exp_polar(-I*pi)*a),
              besselj(R(1, 3), exp_polar(I*pi/2)*x)):
        assert _principal_arguments(e) == e
    e = besselj(R(1, 3), exp_polar(I*pi/2)*a)
    assert _principal_arguments(e) == besselj(R(1, 3), I*a)
    e = _principal_arguments(besselj(R(1, 3), exp_polar(-I*pi/3)/7))
    assert not e.has(ExpPolar) and _close(_number(e), _number(besselj(R(1, 3), (R(1, 2) - sqrt(3)*I/2)/7)))


def test_heaviside_of_one_minus_c_x() -> None:
    # the bug: the table had no entry for Heaviside(1 - c*x) with c != 1
    # (the matcher binds it to Heaviside(t - b) with b = -1, p = -c): the
    # integrals over (0, 1/c) of the Bessel function had no value
    for c, end in ((ONE*2, mpmath.mpf(1)/2), (R(1, 2), mpmath.mpf(2))):
        value, condition = meijerint_definite(Heaviside(1 - c*x)*besselj(0, x), x, ZERO, oo) or (None, None)
        assert value is not None and condition is not None
        assert _close(_number(value), _quad(lambda t: mpmath.besselj(0, t), [0, end]))
    value, _ = meijerint_definite(cos(x)*Heaviside(1 - 2*x), x, ZERO, oo) or (None, None)
    assert value is not None and _close(_number(value), _number(sin(R(1, 2))))


def test_oscillation_of_asymptotically_linear_arguments() -> None:
    # the bug: definite_integral(sin(sqrt(x**2 + 1))/sqrt(x**2 + 1), (x, 0,
    # oo)) stayed unevaluated: the numerical check of the Meijer value had
    # an oscillatory quadrature for monomial arguments of sin and cos only
    assert _asymptotic_frequency(sqrt(x**2 + 1), x) == 1
    assert _asymptotic_frequency(2*sqrt(x**2 + 9), x) == 2
    assert _asymptotic_frequency(x**2, x) is None and _asymptotic_frequency(log(x), x) is None
    assert _asymptotic_frequency(sqrt(x), x) is None
    # the general value pi*besselj(0, a*b)/2 is checked, a wrong one refused
    for av, bv in ((ONE, ONE), (R(3, 2), R(1, 3)), (ONE*3, ONE*2)):
        f = sin(av*sqrt(x**2 + bv**2))/sqrt(x**2 + bv**2)
        assert verify_numerically(pi*besselj(0, av*bv)/2, f, x, ZERO, oo) is True
        assert verify_numerically(pi*besselj(0, av*bv)/3, f, x, ZERO, oo) is False
        with mpmath.workdps(25):
            av_, bv_ = mpmath.mpf(_number(av).real), mpmath.mpf(_number(bv).real)
            reference = complex(mpmath.quadosc(lambda t: mpmath.sin(av_*mpmath.sqrt(t**2 + bv_**2))
                                               / mpmath.sqrt(t**2 + bv_**2), [0, mpmath.inf], omega=av_))
        assert _close(_number(pi*besselj(0, av*bv)/2), reference, 1e-10)
    value = definite_integral(sin(sqrt(x**2 + 1))/sqrt(x**2 + 1), (x, ZERO, oo))
    assert isinstance(value, Expr) and not value.has(Integral, MeijerG)
    assert _close(_number(value), _number(pi*besselj(0, ONE)/2))


def test_half_angle_example_of_the_conventions() -> None:
    # the bug: definite_integral(sqrt(2 + 2*sin(x)), (x, 0, 2*pi)) took a
    # minute: the floor((re(x)/2 + pi/4)/pi) of its antiderivative was not
    # located on the real range (re(x) unsolved), the antiderivative was
    # refused, and the quarter periods were tried by every method first
    F = _on_the_real_line(floor(re(x)/pi) + im(x), x, ZERO, 2*pi)
    assert F == floor(x/pi)
    assert _on_the_real_line(re(x), x, I, ONE) == re(x)
    assert quick_shape(sqrt(2 + 2*sin(x)), x) and quick_shape(3*sqrt(1 - cos(2*x + 1)), x)
    assert not quick_shape(sqrt(2 + sin(x)), x)
    found = antiderivative_integral(sqrt(2 + 2*sin(x)), x, ZERO, 2*pi)
    assert found is not None and found.value == 8
    started = clock()
    assert definite_integral(sqrt(2 + 2*sin(x)), (x, ZERO, 2*pi)) == 8
    assert clock() - started < 10*settings.time_scale
    # the values over other ranges, the jumps of the floor inside them
    for lo, hi in ((ZERO, 3*pi), (-pi, R(5, 2)*pi), (R(1, 3), R(17, 3))):
        value = definite_integral(sqrt(2 + 2*sin(x)), (x, lo, hi))
        assert isinstance(value, Expr)
        expected = _quad(lambda t: mpmath.sqrt(2 + 2*mpmath.sin(t)),
                         [_number(lo).real, *[(4*k + 3)*mpmath.pi/2 for k in range(-2, 3)
                                               if _number(lo).real < (4*k + 3)*mpmath.pi/2 < _number(hi).real],
                          _number(hi).real])
        assert _close(_number(value), expected), (lo, hi, value)
