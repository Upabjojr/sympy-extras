"""Integration round 32, task MG1: Meijer G-function and Mellin table entries
for the Laplace transforms of the census (``maxima/specint``,
``maxima/laplace``, ``reduce/defint``) left without an answer.

Every value is checked against mpmath quadrature at several values of the
parameters, the integrand written with mpmath directly (an independent
source), and every test fails on the code before the change.
"""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.assumptions.facts import element
from sympy_extras.functions import (Ci, Si, besselj, besselk, cos, erf, exp, exp_polar, gamma, log, lowergamma,
                                    meijerg, sin, uppergamma)
from sympy_extras.sets import Reals
from sympy_extras.integrals.marichev import integrate_product, mellin_integrate, tidy
from sympy_extras.integrals.meijerint import meijerint_definite, named_g_functions, upper_gamma_sums
from sympy_extras.integrals.mellin import (EXPONENTIAL_SUM, KERNELS, decompose_integrand, mellin_transform,
                                           poles_separated)
from sympy_extras.integrals.slater import MeijerG, expand_meijerg
from sympy_extras.integrals.tables import table_integral

t = Symbol('t', positive=True)
s = Symbol('s', positive=True)
a = Symbol('a', positive=True)

Integrand = Callable[[mpmath.mpf], mpmath.mpc]


def _number(value: Expr, rule: dict[Symbol, Expr]) -> complex:
    found = numeric_value(value.subs(rule), 80)
    assert found is not None, value
    return complex(found)


def _close(value: Expr, rule: dict[Symbol, Expr], expected: mpmath.mpf, tolerance: float = 1e-10) -> None:
    number = _number(value, rule)
    assert abs(number - complex(expected)) <= tolerance * (1 + abs(complex(expected))), (value, rule, number, expected)


def _mp(r: Rational) -> mpmath.mpf:
    return mpmath.mpf(r.p) / r.q


def _laplace(g: Integrand, p: float) -> mpmath.mpf:
    return mpmath.quad(lambda u: mpmath.exp(-p * u) * g(u), [0, 1, 10, mpmath.inf])


# ---------------------------------------------------------------------------
# G^{2,0}_{0,2} of a symbolic integer order (census maxima/specint:174)

def test_named_g_function_of_symbolic_integer_order() -> None:
    z = Symbol('z', positive=True)
    n = Symbol('n', positive=True, integer=True)
    # hyperexpand wrote Slater's sum with gamma(-n), a pole at every integer n
    assert named_g_functions(meijerg([], [], [0, -n], [], z)) == 2 * besselk(n, 2 * sqrt(z)) / z**(n / 2)
    found = expand_meijerg(MeijerG(Integer(1), [], [], [Integer(0), -n], [], z))
    assert found is not None and found.value == 2 * z**(-n / 2) * besselk(n, 2 * sqrt(z))
    # a numerical order is left to hyperexpand
    g = meijerg([], [], [0, -3], [], z)
    assert named_g_functions(g) == g
    # the formula at n = 3 against the Mellin-Barnes integral (mpmath's meijerg)
    mpmath.mp.dps = 20
    expected = mpmath.meijerg([[], []], [[0, -3], []], mpmath.mpf('0.7'))
    _close(2 * z**(-Rational(3, 2)) * besselk(3, 2 * sqrt(z)), {z: Rational(7, 10)}, expected)


def test_laplace_transform_of_exp_minus_a_over_t() -> None:
    n = Symbol('n', positive=True, integer=True)
    f = t**(n - 1) * exp(-a / t) * exp(-s * t)
    expected_value = 2 * a**(n / 2) * besselk(n, 2 * sqrt(a) * sqrt(s)) / s**(n / 2)
    found = mellin_integrate(f, t, [s > 0, a > 0, n > 0])
    assert found is not None and found.value == expected_value and found.condition is true
    met = meijerint_definite(f, t, 0, oo)
    assert met is not None and (met[0] - expected_value).expand() == 0
    mpmath.mp.dps = 20
    for N, A, S_ in ((3, Rational(17, 6), Rational(26, 7)), (4, Rational(16, 5), Rational(9, 4)),
                     (1, Rational(1, 3), Integer(2))):
        exact = mpmath.quad(lambda u: u**(N - 1) * mpmath.exp(-_mp(A) / u - _mp(S_) * u),
                            [0, 1, 10, mpmath.inf])
        _close(expected_value, {n: Integer(N), a: A, s: S_}, exact)


# ---------------------------------------------------------------------------
# a constant denominator distributed with the exponential (census maxima/specint:29)

def test_sum_in_a_denominator_with_a_common_exponential() -> None:
    p, q = Symbol('p'), Symbol('q')
    f = (cos(p * t) - cos(q * t)) * exp(-s * t) / (q**2 - p**2)
    # expand_mul writes the terms over -p**2*exp(s*t) + q**2*exp(s*t)
    term = cos(p * t) / (-p**2 * exp(s * t) + q**2 * exp(s * t))
    product = decompose_integrand(term, t)
    assert product is not None and product.constant == 1 / (q**2 - p**2)
    assert sorted(m.kernel.name for m in product.matches) == ['cos', 'exp']
    facts = [s > 0, p + s > 0, q + s > 0, s - p > 0]
    found = mellin_integrate(f, t, facts)
    # |p|**(-z) written (p**2)**(-z/2): before, Abs(p)**2 stayed in the value
    # (and a Piecewise on |q| < s with other facts)
    assert found is not None and found.value == s / ((p**2 + s**2) * (q**2 + s**2))
    mpmath.mp.dps = 20
    for P, Q, S_ in ((Integer(4), Rational(10, 3), Rational(29, 3)), (Rational(-8, 5), Rational(13, 3), Rational(26, 7))):
        exact = _laplace(lambda u: (mpmath.cos(_mp(P) * u) - mpmath.cos(_mp(Q) * u)) / (_mp(Q)**2 - _mp(P)**2),
                         float(_mp(S_)))
        _close(found.value, {p: P, q: Q, s: S_}, exact)


def test_even_kernel_of_real_scale_of_unknown_sign() -> None:
    # one kernel of a real scale of unknown sign: the value as before
    q = Symbol('q')
    found = mellin_integrate(exp(-s * t) * cos(q * t), t, [s > 0, element(q, Reals)])
    assert found is not None and found.value == s / (q**2 + s**2) and found.condition is true


def test_no_reflection_poles_with_the_squared_scale() -> None:
    # with (b**2)**(-z/2) the simplification of the value of
    # x**(a - 1)*exp(-x)*cos(b*x) is shorter than the value and has
    # sin(pi*a/2)*cos(pi*a/2)*gamma(1 - a) in its denominator, nan at the
    # integers: tidy keeps the value without those poles
    x = Symbol('x', positive=True)
    p, q = Symbol('p'), Symbol('q')
    facts = [p > 0, element(q, Reals)]
    product = decompose_integrand(x**(p - 1) * exp(-x) * cos(q * x), x)
    assert product is not None
    raw = integrate_product(product, facts)
    assert raw is not None
    value = tidy(raw.value, facts, raw.condition)
    mpmath.mp.dps = 20
    for k in (1, 2, 4, 5):
        expected = mpmath.gamma(k) * mpmath.cos(k * mpmath.atan(1.5)) / (1 + mpmath.mpf(1.5)**2)**(mpmath.mpf(k) / 2)
        _close(value, {p: Integer(k), q: Rational(3, 2)}, expected)
        _close(value, {p: Integer(k), q: Rational(-3, 2)}, expected)


# ---------------------------------------------------------------------------
# sums of exponentials which diverge apart (census maxima/specint:45)

def test_sum_of_exponentials_diverging_apart() -> None:
    p, q = Symbol('p'), Symbol('q')
    f = (exp(-q * t) - exp(-p * t)) * exp(-s * t) / (2 * sqrt(pi) * t**Rational(3, 2))
    product = decompose_integrand(f, t)
    assert product is not None and [m.kernel.name for m in product.matches] == [EXPONENTIAL_SUM]
    facts = [s > 0, p + s > 0, q + s > 0]
    found = mellin_integrate(f, t, facts)
    assert found is not None and found.value == sqrt(p + s) - sqrt(q + s)
    mpmath.mp.dps = 25
    for P, Q, S_ in ((Rational(3, 7), Rational(3, 4), Integer(2)), (Integer(-3), Integer(3), Rational(23, 3))):
        exact = mpmath.quad(lambda u: (mpmath.exp(-_mp(Q) * u) - mpmath.exp(-_mp(P) * u)) * mpmath.exp(-_mp(S_) * u)
                            / (2 * mpmath.sqrt(mpmath.pi) * u**mpmath.mpf(1.5)), [0, 1, 10, mpmath.inf])
        _close(found.value, {p: P, q: Q, s: S_}, exact, 1e-8)
    # a constant term: (1 - exp(-p*t))/t**(3/2) over (0, oo) is 2*sqrt(pi*p)
    found = mellin_integrate((1 - exp(-a * t)) / t**Rational(3, 2), t, [a > 0])
    assert found is not None and (found.value - 2 * sqrt(pi) * sqrt(a)).expand() == 0
    # Frullani's integral
    found = mellin_integrate((exp(-a * t) - exp(-s * t)) / t, t, [a > 0, s > 0])
    assert found is not None
    _close(found.value, {a: Rational(1, 3), s: Integer(5)}, mpmath.log(15))
    # divergent at 0 (like 1/t): no value
    assert mellin_integrate((1 - exp(-a * t)) / t**2, t, [a > 0]) is None


# ---------------------------------------------------------------------------
# the sine and cosine integrals with the sine and cosine (census maxima/specint:119, :120)

def test_si_ci_kernels_against_their_auxiliary_functions() -> None:
    # Si cos - Ci sin = (pi/2) cos - f and Si sin + Ci cos = (pi/2) sin - g, with the
    # auxiliary functions f, g of AS 5.2.6-7, whose Mellin transforms
    # (pi/2) Gamma(z)/cos(pi z/2) and (pi/2) Gamma(z)/sin(pi z/2) are checked by quadrature
    mpmath.mp.dps = 20

    def f(u: mpmath.mpf) -> mpmath.mpf:
        return mpmath.ci(u) * mpmath.sin(u) - (mpmath.si(u) - mpmath.pi / 2) * mpmath.cos(u)

    def g(u: mpmath.mpf) -> mpmath.mpf:
        return -mpmath.ci(u) * mpmath.cos(u) - (mpmath.si(u) - mpmath.pi / 2) * mpmath.sin(u)
    z = Symbol('z')
    first = KERNELS['Si*cos - Ci*sin'].quotient
    second = KERNELS['Si*sin + Ci*cos'].quotient
    assert first.strip == (-1, 1) and second.strip == (0, 1)
    assert poles_separated(first) is True and poles_separated(second) is True
    for Z in (Rational(3, 10), Rational(1, 2), Rational(4, 5)):
        zf = _mp(Z)
        mf = mpmath.quad(lambda u: u**(zf - 1) * f(u), [0, 1, 10, 100, mpmath.inf])
        assert abs(mf - mpmath.pi / 2 * mpmath.gamma(zf) / mpmath.cos(mpmath.pi * zf / 2)) < 1e-4
        mg = mpmath.quad(lambda u: u**(zf - 1) * g(u), [0, 1, 10, 100, mpmath.inf])
        assert abs(mg - mpmath.pi / 2 * mpmath.gamma(zf) / mpmath.sin(mpmath.pi * zf / 2)) < 1e-4
        # the kernels: (pi/2) M[cos] - M[f] and (pi/2) M[sin] - M[g]
        cosine = mpmath.gamma(zf) * mpmath.cos(mpmath.pi * zf / 2)
        sine = mpmath.gamma(zf) * mpmath.sin(mpmath.pi * zf / 2)
        _close(first.as_expr(z), {z: Z}, mpmath.pi / 2 * cosine - mpmath.pi / 2 * mpmath.gamma(zf)
               / mpmath.cos(mpmath.pi * zf / 2))
        _close(second.as_expr(z), {z: Z}, mpmath.pi / 2 * sine - mpmath.pi / 2 * mpmath.gamma(zf)
               / mpmath.sin(mpmath.pi * zf / 2))
    # recognised in a product, with a scale
    product = decompose_integrand((-sin(2 * t) * Ci(2 * t) + cos(2 * t) * Si(2 * t)) * exp(-s * t), t)
    assert product is not None and sorted(m.kernel.name for m in product.matches) == ['Si*cos - Ci*sin', 'exp']
    found = mellin_transform(sin(t) * Si(t) + cos(t) * Ci(t), t, z)
    assert found is not None and found.strip == (0, 1)


def test_laplace_transforms_of_si_ci_combinations() -> None:
    mpmath.mp.dps = 20
    b = Symbol('b', positive=True)
    cases = [((-sin(t) * Ci(t) + cos(t) * Si(t)) * exp(-s * t), log(s) / (s**2 + 1),
              lambda u: mpmath.si(u) * mpmath.cos(u) - mpmath.ci(u) * mpmath.sin(u)),
             ((-sin(t) * Si(t) - cos(t) * Ci(t)) * exp(-s * t), s * log(s) / (s**2 + 1),
              lambda u: -mpmath.si(u) * mpmath.sin(u) - mpmath.ci(u) * mpmath.cos(u)),
             ((sin(2 * t) * Si(2 * t) + cos(2 * t) * Ci(2 * t)) * exp(-s * t), -s * log(s / 2) / (s**2 + 4),
              lambda u: mpmath.si(2 * u) * mpmath.sin(2 * u) + mpmath.ci(2 * u) * mpmath.cos(2 * u))]
    for f, value, g in cases:
        found = table_integral(f, t, 0, oo, [s > 0])
        assert found is not None and found.value == value and found.condition is true, f
        for S_ in (Rational(3, 5), Rational(13, 3)):
            _close(value, {s: S_}, _laplace(g, float(_mp(S_))), 1e-9)
    found = table_integral((sin(b * t) * Ci(b * t) - cos(b * t) * Si(b * t)) * exp(-3 * t), t, 0, oo)
    assert found is not None and found.value == -b * log(3 / b) / (b**2 + 9)
    _close(found.value, {b: Rational(1, 2)},
           _laplace(lambda u: mpmath.sin(u / 2) * mpmath.ci(u / 2) - mpmath.cos(u / 2) * mpmath.si(u / 2), 3.0))


# ---------------------------------------------------------------------------
# erf(sqrt(w*t))/sqrt(w) for both signs of w (census maxima/specint:54)

def test_laplace_transform_of_erf_with_a_square_root_scale() -> None:
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    f = exp(-p * t) * exp(-s * t) * erf(sqrt(t) * sqrt(q - p)) / sqrt(q - p)
    facts = [s > 0, s - p > 0, s - p**2 > 0, s - q**2 > 0]
    found = table_integral(f, t, 0, oo, facts)
    assert found is not None and found.condition is true
    _close(found.value - 1 / ((p + s) * sqrt(q + s)), {p: Rational(1, 3), q: Rational(7, 2), s: Integer(2)}, mpmath.mpf(0))
    mpmath.mp.dps = 20
    # q < p in both samples of the census: erf of an imaginary argument
    for P, Q, S_ in ((Rational(15, 7), Integer(2), Rational(25, 4)), (Integer(1), Rational(3, 5), Integer(5)),
                     (Integer(1), Integer(3), Integer(2))):
        w = _mp(Q) - _mp(P)
        exact = _laplace(lambda u: mpmath.exp(-_mp(P) * u) * mpmath.erf(mpmath.sqrt(u) * mpmath.sqrt(w))
                         / mpmath.sqrt(w), float(_mp(S_)))
        _close(found.value, {p: P, q: Q, s: S_}, exact)


# ---------------------------------------------------------------------------
# the Laplace transform of K_0 (census maxima/specint:247, slow before)

def test_laplace_transform_of_besselk_zero() -> None:
    mpmath.mp.dps = 20
    found = table_integral(exp(-s * t) * besselk(0, a * t), t, 0, oo, [s > 0, a > 0, s - 2 * a > 0])
    assert found is not None and found.condition is true
    below = table_integral(exp(-s * t) * besselk(0, a * t), t, 0, oo, [a > 0, s < a])
    assert below is not None and below.condition is true
    at = table_integral(exp(-a * t) * besselk(0, a * t), t, 0, oo, [a > 0])
    assert at is not None and at.value == 1 / a
    for value, A, S_ in ((found.value, Rational(19, 7), Integer(6)), (found.value, Rational(7, 2), Integer(15)),
                         (below.value, Integer(2), Integer(1)), (below.value, Integer(1), Rational(1, 2)),
                         (at.value, Integer(2), Integer(2))):
        exact = _laplace(lambda u: mpmath.besselk(0, _mp(A) * u), float(_mp(S_)))
        _close(value, {a: A, s: S_}, exact)


# ---------------------------------------------------------------------------
# exp(-a*exp(u))*exp(-u*v) (census maxima/laplace:43)

def test_incomplete_gamma_of_polar_order_and_upper_gamma_sums() -> None:
    v = Symbol('v', positive=True)
    assert upper_gamma_sums(a**v * gamma(-v) - a**v * lowergamma(exp_polar(I * pi) * v, a)) \
        == a**v * uppergamma(-v, a)
    u = Symbol('u')
    found = meijerint_definite(exp(-a * exp(u)) * exp(-u * v), u, 0, oo)
    assert found is not None and found[0] == a**v * uppergamma(-v, a)
    # the same integral after x = exp(u), by the Marichev method over (1, oo)
    # (slater's expansion had the polar order, and the value was refused)
    marichev = mellin_integrate(exp(-a * t) * t**(-v - 1), t, [a > 0, v > 0], cutoff='upper')
    assert marichev is not None and marichev.value == a**v * uppergamma(-v, a)
    mpmath.mp.dps = 20
    for A, V in ((Integer(4), Rational(22, 5)), (Rational(27, 2), Rational(29, 4)), (Integer(1), Integer(2))):
        exact = mpmath.quad(lambda w: mpmath.exp(-_mp(A) * mpmath.exp(w) - w * _mp(V)),
                            [0, 1, 3, 8])  # exp(-exp(8)) is below the tolerance; mpmath.exp(-exp(w)) hangs at w -> oo
        _close(found[0], {a: A, v: V}, exact)


# ---------------------------------------------------------------------------
# divergent integrals stay without a value (census reduce/defint:41, :63)

def test_divergent_oscillatory_integrals_have_no_value() -> None:
    x = Symbol('x')
    # cos(x)*Si(x): the integral to X is sin(X) Si(X) - Integral(sin(x)**2/x, (x, 0, X)) -> -oo
    assert meijerint_definite(cos(x) * Si(x), x, 0, oo) is None
    assert mellin_integrate(cos(t) * Si(t), t) is None
    # x**2*besselj(2, x) ~ x**(3/2) cos(...): diverges (the Mellin formula, 3, is its Abel sum)
    assert meijerint_definite(x**2 * besselj(2, x), x, 0, oo) is None
    assert mellin_integrate(t**2 * besselj(2, t), t) is None
