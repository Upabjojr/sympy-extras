"""Series round, task AS2: the asymptotic expansions at infinity of the
Bessel family, the confluent functions, the hypergeometric and Meijer G
functions in every direction (each against mpmath at large arguments)."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core._precision import working_digits
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.order import Order
from sympy_extras.functions import (
    airyaiprime, airybi, airybiprime, angerj, ber, besseli, besselj, besselk, bessely, exp, hankel1, hankel2,
    elliptic_pi, hyper, jn, ker, lommels1, meijerg, pcfd, pcfu, pcfv, sqrt, struveh, struvel, webere, whitm, whitw,
    yn)
from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselK, besselis, besselks

x = Symbol('x')
a = Symbol('a')
b = Symbol('b')
nu = Symbol('nu', positive=True)

Exact = Callable[[mpmath.mpf], mpmath.mpc]


def _truncated(series: Expr) -> Expr:
    """The series with its order terms (in products too) replaced by 0."""
    return series.xreplace({o: Integer(0) for o in series.atoms(Order)})


def _error(series: Expr, exact: Exact, point: int) -> float:
    """``|T(point) - f(point)|``, ``T`` the series without its order terms."""
    value = numeric_value(_truncated(series).xreplace({x: Integer(point)}), 80)
    assert value is not None, series
    return float(abs(mpmath.mpc(value) - exact(mpmath.mpf(point))))


def _agrees(series: Expr, exact: Exact, size: Exact, points: tuple[int, ...] = (60, 120), order: float = 3) -> None:
    """The series has its order terms, no unevaluated function, and its
    error at the points is below ``size*point**(-order)`` (times a margin)."""
    assert series.has(Order), series
    for point in points:
        bound = 50*float(abs(size(mpmath.mpf(point))))*point**(-order)
        assert _error(series, exact, point) < bound, (series, point)


def _without(series: Expr, *kinds: type[Basic]) -> bool:
    return not any(series.atoms(kind) for kind in kinds)


def test_bessel_j_y_hankel_at_infinity() -> None:
    def amplitude(t: mpmath.mpf) -> mpmath.mpf:
        return 1/mpmath.sqrt(t)
    s = besselj(0, x).series(x, oo, 3)
    assert _without(s, BesselJ)
    _agrees(s, lambda t: mpmath.besselj(0, t), amplitude)
    _agrees(bessely(2, x).series(x, oo, 3), lambda t: mpmath.bessely(2, t), amplitude)
    _agrees(besselj(Rational(1, 3), x).series(x, oo, 3), lambda t: mpmath.besselj(mpmath.mpf(1)/3, t), amplitude)
    _agrees(hankel1(1, x).series(x, oo, 3), lambda t: mpmath.hankel1(1, t), amplitude)
    _agrees(hankel2(Rational(1, 3), x).series(x, oo, 3), lambda t: mpmath.hankel2(mpmath.mpf(1)/3, t), amplitude)


def test_bessel_on_both_sides_of_the_cut() -> None:
    # on the negative axis from above (the principal value) and from below
    third = mpmath.mpf(1)/3

    def amplitude(t: mpmath.mpf) -> mpmath.mpf:
        return 1/mpmath.sqrt(t)
    _agrees(bessely(Rational(1, 3), -x).series(x, oo, 3), lambda t: mpmath.bessely(third, -t), amplitude)
    below = besselj(Rational(1, 3), -x - I).series(x, oo, 3)
    _agrees(below, lambda t: mpmath.besselj(third, -t - 1j), amplitude)
    _agrees(hankel1(Rational(1, 3), -x - I).series(x, oo, 3), lambda t: mpmath.hankel1(third, -t - 1j), amplitude)


def test_bessel_on_complex_rays() -> None:
    third = mpmath.mpf(1)/3
    turn = exp(3*I*pi/4)
    mp_turn = mpmath.exp(3j*mpmath.pi/4)
    _agrees(besseli(0, turn*x).series(x, oo, 3), lambda t: mpmath.besseli(0, mp_turn*t),
            lambda t: mpmath.exp(t*abs(mpmath.re(mp_turn)))/mpmath.sqrt(t))
    _agrees(besselk(Rational(1, 3), I*x).series(x, oo, 3), lambda t: mpmath.besselk(third, 1j*t),
            lambda t: 1/mpmath.sqrt(t))
    # the Stokes line of I: both exponentials
    _agrees(besseli(Rational(1, 3), I*x).series(x, oo, 3), lambda t: mpmath.besseli(third, 1j*t),
            lambda t: 1/mpmath.sqrt(t))
    _agrees(besselj(0, exp(I*pi/4)*x).series(x, oo, 3), lambda t: mpmath.besselj(0, mpmath.exp(1j*mpmath.pi/4)*t),
            lambda t: mpmath.exp(t*mpmath.sin(mpmath.pi/4))/mpmath.sqrt(t))


def test_spherical_bessel_at_infinity() -> None:
    # integer orders: the closed form j_2(x) = (3/x**3 - 1/x)*sin(x) - 3*cos(x)/x**2, cut at x**(-3)
    _agrees(jn(2, x).series(x, oo, 3), lambda t: mpmath.sqrt(mpmath.pi/(2*t))*mpmath.besselj(2.5, t),
            lambda t: mpmath.mpf(1))
    _agrees(yn(Rational(1, 3), x).series(x, oo, 3),
            lambda t: mpmath.sqrt(mpmath.pi/(2*t))*mpmath.bessely(mpmath.mpf(5)/6, t), lambda t: 1/t)


def test_airy_derivatives_and_stokes_lines() -> None:
    _agrees(airyaiprime(x).series(x, oo, 3), lambda t: mpmath.airyai(t, derivative=1),
            lambda t: mpmath.exp(-2*t**1.5/3)*t**0.25, points=(20, 40))
    _agrees(airybiprime(-x).series(x, oo, 3), lambda t: mpmath.airybi(-t, derivative=1),
            lambda t: t**0.25, points=(20, 40))
    on_line = exp(I*pi/3)
    _agrees(airybi(on_line*x).series(x, oo, 3), lambda t: mpmath.airybi(mpmath.exp(1j*mpmath.pi/3)*t),
            lambda t: t**(-0.25), points=(20, 40))


def test_struve_anger_weber_lommel_at_infinity() -> None:
    _agrees(struveh(0, x).series(x, oo, 3), lambda t: mpmath.struveh(0, t), lambda t: 1/mpmath.sqrt(t))
    _agrees(struvel(0, x).series(x, oo, 3), lambda t: mpmath.struvel(0, t),
            lambda t: mpmath.exp(t)/mpmath.sqrt(t), order=1.5)
    _agrees(angerj(Rational(1, 2), x).series(x, oo, 3), lambda t: mpmath.angerj(0.5, t), lambda t: 1/mpmath.sqrt(t))
    _agrees(webere(0, x).series(x, oo, 3), lambda t: mpmath.webere(0, t), lambda t: 1/mpmath.sqrt(t))
    # s_{3/2, 1/2}(x) = sqrt(x) - sin(x)/sqrt(x): the series ends
    s = lommels1(Rational(3, 2), Rational(1, 2), x).series(x, oo, 3)
    assert not s.has(Order)
    value = numeric_value(s.xreplace({x: Integer(30)}), 80)
    assert value is not None
    assert abs(mpmath.mpc(value) - mpmath.lommels1(1.5, 0.5, 30)) < 1e-10


def test_kelvin_at_infinity() -> None:
    def big(t: mpmath.mpf) -> mpmath.mpf:
        return mpmath.exp(t/mpmath.sqrt(2))/mpmath.sqrt(t)
    _agrees(ber(0, x).series(x, oo, 3), lambda t: mpmath.ber(0, t), big)
    _agrees(ker(0, x).series(x, oo, 3), lambda t: mpmath.ker(0, t), lambda t: 1/big(t))


def test_whittaker_at_infinity() -> None:
    k, m = Rational(1, 3), Rational(1, 4)
    mk, mm = mpmath.mpf(1)/3, mpmath.mpf(1)/4
    _agrees(whitw(k, m, x).series(x, oo, 3), lambda t: mpmath.whitw(mk, mm, t),
            lambda t: mpmath.exp(-t/2)*t**mk)
    _agrees(whitm(k, m, x).series(x, oo, 3), lambda t: mpmath.whitm(mk, mm, t),
            lambda t: mpmath.exp(t/2)*t**(-mk))
    # beyond pi/2 the part of W leads; on the imaginary axis both parts
    _agrees(whitm(k, m, -x).series(x, oo, 3), lambda t: mpmath.whitm(mk, mm, -t),
            lambda t: mpmath.exp(t/2)*t**mk)
    _agrees(whitm(k, m, I*x).series(x, oo, 3), lambda t: mpmath.whitm(mk, mm, 1j*t), lambda t: t**mk)


def test_parabolic_cylinder_at_infinity() -> None:
    third = mpmath.mpf(1)/3
    # (the expansions are in 1/x**2: the errors at the order x**(-4))
    _agrees(pcfd(Rational(1, 3), x).series(x, oo, 3), lambda t: mpmath.pcfd(third, t),
            lambda t: mpmath.exp(-t**2/4)*t**third, points=(8, 12), order=4)
    # the growing part beyond 3*pi/4
    _agrees(pcfd(Rational(1, 3), -x).series(x, oo, 3), lambda t: mpmath.pcfd(third, -t),
            lambda t: mpmath.exp(t**2/4)*t**(-third - 1), points=(8, 12), order=4)
    _agrees(pcfu(Rational(1, 3), x).series(x, oo, 3), lambda t: mpmath.pcfu(third, t),
            lambda t: mpmath.exp(-t**2/4)*t**(-third - mpmath.mpf(1)/2), points=(8, 12), order=4)
    _agrees(pcfv(Rational(1, 3), x).series(x, oo, 3), lambda t: mpmath.pcfv(third, t),
            lambda t: mpmath.exp(t**2/4)*t**(third - mpmath.mpf(1)/2), points=(8, 12), order=4)


def test_hyper_with_a_symbolic_parameter_at_infinity() -> None:
    # was a TypeError (cannot determine truth value of 3 < a + 3)
    s = hyper([a], [b], -x).series(x, oo, 3)
    assert s.has(Order)
    value = numeric_value(_truncated(s).xreplace({a: Rational(1, 3), b: Rational(7, 5), x: Integer(200)}), 80)
    assert value is not None
    expected = mpmath.hyp1f1(mpmath.mpf(1)/3, mpmath.mpf(7)/5, -200)
    assert abs(mpmath.mpc(value) - expected) < 1e-6*abs(expected)


def test_hyper_waves_at_minus_infinity() -> None:
    third = mpmath.mpf(1)/3
    _agrees(hyper([], [Rational(1, 3)], -x).series(x, oo, 3), lambda t: mpmath.hyp0f1(third, -t),
            lambda t: t**(-mpmath.mpf(1)/12), order=1.5)
    # 1F2(1; 3/2, 2; -x) = (1 - cos(2*sqrt(x)))/(2*x)
    _agrees(hyper([1], [Rational(3, 2), 2], -x).series(x, oo, 3), lambda t: mpmath.hyp1f2(1, 1.5, 2, -t),
            lambda t: 1/t, order=1.5)


def test_hyper_on_complex_rays() -> None:
    third = mpmath.mpf(1)/3
    _agrees(hyper([Rational(1, 3)], [Rational(5, 2)], I*x).series(x, oo, 3),
            lambda t: mpmath.hyp1f1(third, 2.5, 1j*t), lambda t: t**(-third))
    _agrees(hyper([Rational(1, 3)], [Rational(5, 2)], exp(I*pi/4)*x).series(x, oo, 3),
            lambda t: mpmath.hyp1f1(third, 2.5, mpmath.exp(1j*mpmath.pi/4)*t),
            lambda t: mpmath.exp(t/mpmath.sqrt(2))*t**(third - 2.5))


def test_meijerg_without_residues_on_the_line() -> None:
    # G^{1,0}_{0,1}(z) = exp(-z), on the line |arg(z)| = delta*pi = pi/2
    s = meijerg([], [], [0], [], I*x).series(x, oo, 3)
    value = numeric_value(_truncated(s).xreplace({x: Integer(10)}), 80)
    assert value is not None
    assert abs(mpmath.mpc(value) - mpmath.exp(-10j)) < 1e-12


def test_besselk_helper_leading_term() -> None:
    # was NotImplementedError (_besselk has no _eval_as_leading_term routine)
    lead = besselks(nu, x).as_leading_term(x)
    value = numeric_value(lead.xreplace({nu: Rational(5, 4), x: Rational(1, 10**6)}), 80)
    assert value is not None
    expected = mpmath.gamma(1.25)/2*(mpmath.mpf(10)**6*2)**1.25
    assert abs(mpmath.mpc(value) - expected) < 1e-10*abs(expected)


def test_besselk_helper_at_a_finite_point_in_gruntz() -> None:
    # was PoleError "besselk(0, X) oscillates in the leading coefficient": the leading term of the helper
    # _besselk(0, X - w), w = exp(-X), was written out as exp(X)*besselk(0, X), the exp(X) went into the power of
    # w and gruntz met besselk(0, X) in the coefficient. At a point which is not 0 the helpers stay (K_0 of a
    # positive argument going to oo decays as sqrt(pi/(2*X))*exp(-X), it does not oscillate)
    X = Symbol('X', positive=True)
    w = Symbol('w', positive=True)
    for helper in (besselks(0, X - w), besselis(0, X - w)):
        assert not helper.as_leading_term(w).has(BesselK, BesselI)
    assert gruntz(exp(2*X)*(besselk(0, X - exp(-X)) - besselk(0, X))*sqrt(2*X/pi), X, oo) == 1
    with working_digits(120):
        t = mpmath.mpf(100)
        difference = mpmath.besselk(0, t - mpmath.exp(-t)) - mpmath.besselk(0, t)
        value = mpmath.exp(2*t)*difference*mpmath.sqrt(2*t/mpmath.pi)
        assert abs(value - 1) < 0.01


def test_mellin_strip_of_besselj_minus_one() -> None:
    # was unevaluated: since besselj has its expansion at oo, the series of besselj(0, 1/y) at 0 has
    # oscillating factors (it raised PoleError before) and the order of decay at oo of besselj(0, x) - 1, which
    # the Mellin transform of a sum needs, was not found; it is the bound 3/2 of the oscillation, 0 for the sum
    from sympy_extras.functions.elementary.piecewise import piecewise_fold
    from sympy_extras.integrals.brackets import _order_at_infinity
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.marichev import _decay
    t = Symbol('t', positive=True)
    s = Symbol('s')
    assert _order_at_infinity(besselj(0, t), t) == Rational(3, 2)
    assert _decay(besselj(0, t) - 1, t) == 0
    value = definite_integral(t**(s - 1)*(besselj(0, t) - 1), (t, 0, oo))
    point = Rational(-1, 3)
    number = numeric_value(piecewise_fold(value.xreplace({s: point})), 80)
    assert number is not None
    with working_digits(30):
        p = mpmath.mpf(-1)/3
        expected = (mpmath.quad(lambda u: u**(p - 1)*(mpmath.besselj(0, u) - 1), [0, 1])
                    + mpmath.quadosc(lambda u: u**(p - 1)*mpmath.besselj(0, u), [1, mpmath.inf], omega=1) + 1/p)
        assert abs(mpmath.mpc(number) - expected) < 1e-12


def test_square_root_argument() -> None:
    _agrees(besselj(0, sqrt(x)).series(x, oo, 2), lambda t: mpmath.besselj(0, mpmath.sqrt(t)),
            lambda t: t**(-0.25), points=(400, 1600), order=1)


def test_elliptic_pi_near_m_one() -> None:
    # was a PoleError; DLMF 19.12 with the equation in m
    third = mpmath.mpf(1)/3
    s = elliptic_pi(Rational(1, 3), 1 - x).series(x, 0, 3)
    for point in (Rational(1, 200), Rational(1, 400)):
        value = numeric_value(_truncated(s).xreplace({x: point}), 80)
        assert value is not None
        h = mpmath.mpf(point.p)/point.q
        assert abs(mpmath.mpc(value) - mpmath.ellippi(third, 1 - h)) < 50*h**3*abs(mpmath.log(h))
    s = elliptic_pi(-2, 1 - x**2).series(x, 0, 3)
    value = numeric_value(_truncated(s).xreplace({x: Rational(1, 100)}), 80)
    assert value is not None
    assert abs(mpmath.mpc(value) - mpmath.ellippi(-2, 1 - mpmath.mpf(1)/10**4)) < 1e-4


def test_elliptic_pi_at_minus_infinity() -> None:
    _agrees(elliptic_pi(-x, Rational(1, 3)).series(x, oo, 2), lambda t: mpmath.ellippi(-t, mpmath.mpf(1)/3),
            lambda t: 1/mpmath.sqrt(t), order=1.5)


def test_gauss_function_at_one_with_symbolic_parameters() -> None:
    # was NotImplementedError (hyper has no series at the singular point 1); DLMF 15.8.10, generic a and b
    s = hyper([a, b], [a + b], x).series(x, 1, 3, dir='-')
    rule = {a: Rational(1, 3), b: Rational(7, 5), x: 1 - Rational(1, 1000)}
    value = numeric_value(_truncated(s).xreplace(rule), 80)
    assert value is not None
    expected = mpmath.hyp2f1(mpmath.mpf(1)/3, 1.4, mpmath.mpf(1)/3 + 1.4, 1 - mpmath.mpf(1)/1000)
    assert abs(mpmath.mpc(value) - expected) < 1e-6


def test_limits_through_the_confluent_tails() -> None:
    # were unevaluated: Whittaker W, pcfd and the Hankel functions in a tractable form for Gruntz's algorithm
    from sympy_extras.core.limits import limit
    third, quarter = Rational(1, 3), Rational(1, 4)
    assert limit(whitw(third, quarter, x)*exp(x/2)*x**(-third), x, oo) == 1
    assert limit(pcfd(third, x)*exp(x**2/4)*x**(-third), x, oo) == 1
    found = limit(sqrt(x)*hankel1(0, x)*exp(-I*x), x, oo)
    value = numeric_value(found, 80)
    assert value is not None
    assert abs(mpmath.mpc(value) - mpmath.sqrt(2/mpmath.pi)*mpmath.exp(-1j*mpmath.pi/4)) < 1e-12


def test_struve_with_a_symbolic_order() -> None:
    # (z/2)**(nu - 1) is a factor of the tail: the order term relative to it (was a TypeError in the series)
    order = Symbol('order')
    s = struveh(order, x).series(x, oo, 3)
    assert s.has(Order)
    value = numeric_value(_truncated(s).xreplace({order: Rational(5, 4), x: Integer(100)}), 80)
    assert value is not None
    assert abs(mpmath.mpc(value) - mpmath.struveh(1.25, 100)) < 1e-6


def test_numeric_value_of_a_tractable_helper() -> None:
    # the bug: the numeric hook of the helpers of rewrite_tractable made a
    # Float of an mpmath number, a TypeError (series round, task GR)
    import mpmath
    from sympy_extras.core import Integer
    from sympy_extras.functions.special._tractable import UpperGammaTail
    helper = UpperGammaTail(Integer(2), Integer(3))
    value = helper.numeric([mpmath.mpc(2), mpmath.mpc(3)])
    assert value is not None
    # exp(z)*z**(1 - a)*uppergamma(a, z) at a = 2, z = 3: 4/3
    assert abs(complex(value) - 4 / 3) < 1e-12
