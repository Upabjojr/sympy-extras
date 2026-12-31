"""Series round, task FA: residues, Fourier series and Padé approximants.

Every expected value is checked independently: residues by a contour
integral of mpmath on a small circle (or a large one for the point at
infinity), Fourier coefficients by mpmath's quadrature, Padé approximants
by the Taylor coefficients of mpmath. Each test failed on the code before
the round (master c4582f74)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Union

import mpmath
import pytest
import sympy

from sympy_extras.core._precision import working_digits
from sympy_extras.core import E, EulerGamma, I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.functions import (
    Heaviside, abs_, besseli, beta, cos, cosh, cot, exp, factorial, gamma, harmonic, log, lowergamma, piecewise,
    polygamma, sign, sin, sinh, sqrt, tan, zeta)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.integral import Integral
from sympy_extras.interop import sympy_expr, to_sympy
from sympy_extras.series.approximants import (
    corresponding_fraction, corresponding_fraction_coefficients, taylor_coefficients, thiele_interpolate)
from sympy_extras.series.fourier import FourierSeries, fourier_cosine_series, fourier_series, fourier_sine_series
from sympy_extras.series.fouriercoefficients import (
    FourierCoefficients, fourier_coefficients, fourier_sum_at, half_range_coefficients)
from sympy_extras.series.residues import residue

z = Symbol('z')
n = Symbol('n', integer=True, nonnegative=True)

MpFunction = Callable[[mpmath.mpc], Union[mpmath.mpc, mpmath.mpf]]


def contour(f: MpFunction, center: Union[int, complex, mpmath.mpc], radius: Union[float, str]) -> complex:
    """``1/(2 pi i)`` times the integral of ``f`` on the circle, by mpmath."""
    with working_digits(30):
        r = mpmath.mpf(radius)
        c = mpmath.mpmathify(center)
        value = mpmath.quad(lambda t: f(c + r*mpmath.expj(t))*r*mpmath.expj(t), mpmath.linspace(0, 2*mpmath.pi, 9))
        return complex(value/(2*mpmath.pi))


def value(e: Expr) -> complex:
    return complex(e.evalf(30))


def same(e: Expr, number: complex) -> bool:
    return abs(value(e) - number) < 1e-12*max(1.0, abs(number))


# ---------------------------------------------------------------- residues

def test_residue_at_infinity() -> None:
    # z/(z - 1) had the residue 0 at oo (the shift by oo), the others raised NotImplementedError
    cases: list[tuple[Expr, MpFunction]] = [
        (z/(z - 1), lambda t: t/(t - 1)),
        (z**3/(z**4 + 1), lambda t: t**3/(t**4 + 1)),
        (1/z, lambda t: 1/t),
        (exp(1/z), lambda t: mpmath.exp(1/t)),
        (z**2 + 1/z**2, lambda t: t**2 + 1/t**2),
        (sin(z)/z**4, lambda t: mpmath.sin(t)/t**4),
    ]
    for e, f in cases:
        got = residue(e, z, oo)
        assert same(got, -contour(f, 0, 10)), e
    assert residue(z/(z - 1), z, oo) == -1
    assert residue(sin(z)/z**4, z, oo) == Rational(1, 6)


def test_residue_of_gamma_and_polygamma_at_a_symbolic_pole() -> None:
    # the series of gamma(z - n) took gamma(-n) for a finite value: the residues were 0
    g = residue(gamma(z), z, -n)
    p = residue(polygamma(0, z), z, -n)
    assert p == -1
    assert residue(polygamma(1, z), z, -n) == 0
    for k in range(5):
        assert same(g.subs(n, Integer(k)), contour(mpmath.gamma, -k, '0.25'))
    shifted = residue(gamma(2*z + 1), z, -(n + 1)/2)
    for k in range(3):
        assert same(shifted.subs(n, Integer(k)), contour(lambda t: mpmath.gamma(2*t + 1), -(k + 1)/2, '0.2'))


def test_residue_at_a_symbolic_integer_of_unknown_sign_is_refused() -> None:
    m = Symbol('m', integer=True)
    with pytest.raises(NotImplementedError):
        residue(gamma(z), z, m)
    # (a point which is not an integer is generic: no pole)
    assert residue(gamma(z), z, -n - Rational(1, 2)) == 0


def test_residue_at_a_branch_point_is_refused() -> None:
    # sqrt(z) had the residue 0 (the expansion O(sqrt(z)) read as a Laurent series)
    with pytest.raises(NotImplementedError):
        residue(sqrt(z), z, 0)
    with pytest.raises(NotImplementedError):
        residue(sqrt(z)*exp(z), z, 0)
    # sqrt(z**2) is z or -z by the half plane (the series read it as z: the residue was 1)
    with pytest.raises(NotImplementedError):
        residue(sqrt(z**2)/z**2, z, 0)
    # (the cut of sqrt(z) cancels in these: they are meromorphic)
    assert residue(cosh(sqrt(z))/z, z, 0) == 1
    assert residue(sin(sqrt(z))/z**Rational(3, 2), z, 0) == 1


def test_residue_of_functions_written_with_gamma() -> None:
    # PoleError from the series of beta, lowergamma and harmonic at their poles
    assert residue(beta(z, Rational(1, 2)), z, 0) == 1
    assert same(residue(beta(z, Rational(1, 2)), z, -1), contour(lambda t: mpmath.beta(t, 0.5), -1, '0.25'))
    assert residue(lowergamma(z, 1), z, 0) == 1
    assert residue(harmonic(z), z, -2) == -1
    assert residue(factorial(z), z, -3) == Rational(1, 2)


@pytest.mark.parametrize('e, f, radius, expected', [
    (exp(1/z)/(1 - z), lambda t: mpmath.exp(1/t)/(1 - t), '0.5', E - 1),
    (exp(1/z)/(z*(1 - z)), lambda t: mpmath.exp(1/t)/(t*(1 - t)), '0.5', E),
    (exp(1/z**2)/(1 - z), lambda t: mpmath.exp(1/t**2)/(1 - t), '0.5', E - 1),
    (sin(1/z)/(z - 2), lambda t: mpmath.sin(1/t)/(t - 2), '0.5', -sin(Rational(1, 2))),
    (exp(z + 1/z), lambda t: mpmath.exp(t + 1/t), '1', besseli(1, 2)),
    (cos(z)*exp(1/z), lambda t: mpmath.cos(t)*mpmath.exp(1/t), '1', None),
])
def test_residue_at_an_essential_singularity_by_the_product_of_laurent_series(
        e: Expr, f: MpFunction, radius: str, expected: Union[Expr, None]) -> None:
    # NotImplementedError ("not sure of order of O(exp(1/z))", PoleError) before
    got = residue(e, z, 0)
    if expected is not None:
        assert got == expected
    assert same(got, contour(f, 0, radius))


def test_residue_values_kept() -> None:
    # (no change: the values of the probe which were right before)
    assert residue(gamma(z)**2, z, -1) == 2 - 2*EulerGamma
    assert residue(zeta(z)**2, z, 1) == 2*EulerGamma
    assert residue(cot(z)**3, z, 0) == -1
    assert residue(1/(z**2 + 1)**3, z, I) == -3*I/16
    assert residue(pi/(z**2*sin(pi*z)), z, 0) == pi**2/6


# ---------------------------------------------------------------- Fourier series

x = Symbol('x')
k_index = Symbol('n', integer=True, positive=True)
RealFunction = Callable[[mpmath.mpf], Union[mpmath.mpf, mpmath.mpc, int, float]]


def reference(f: RealFunction, low: float, high: float, k: int, breaks: tuple[float, ...] = ()) -> tuple[complex, complex]:
    """``(a_k, b_k)`` on ``(low, high)`` by mpmath's quadrature."""
    with working_digits(30):
        lo, hi = mpmath.mpf(low), mpmath.mpf(high)
        period = hi - lo
        w = 2*mpmath.pi/period
        nodes = [lo] + [mpmath.mpf(b) for b in breaks] + [hi]
        a = 2/period*mpmath.quad(lambda t: f(t)*mpmath.cos(k*w*t), nodes)
        b = 2/period*mpmath.quad(lambda t: f(t)*mpmath.sin(k*w*t), nodes)
        return complex(a), complex(b)


def check_coefficients(c: FourierCoefficients, f: RealFunction, low: float, high: float,
                       breaks: tuple[float, ...] = (), values: Union[dict[Symbol, Expr], None] = None, order: int = 6) -> None:
    given = values or {}
    a0, _ = reference(f, low, high, 0, breaks)
    assert same(c.a0.subs(given), a0)
    for k in range(1, order + 1):
        a, b = reference(f, low, high, k, breaks)
        assert same(c.an.subs(given).subs(c.n, Integer(k)), a), (k, c.an)
        assert same(c.bn.subs(given).subs(c.n, Integer(k)), b), (k, c.bn)


def test_fourier_coefficients_at_a_resonance() -> None:
    # x*sin(x): NotImplementedError ("not a polynomial") in fourier_coefficients, an unevaluated Integral after
    # 100 s in fourier_series; the general formula divides by n**2 - 1
    c = fourier_coefficients(x*sin(x), x, (-pi, pi), k_index)
    assert isinstance(c.an, Piecewise)
    assert c.coefficients(1)[0] == Rational(-1, 2)
    check_coefficients(c, lambda t: t*mpmath.sin(t), -float(mpmath.pi), float(mpmath.pi))
    s = fourier_series(x*sin(x), (x, -pi, pi))
    assert isinstance(s, FourierSeries) and not s.has(Integral)
    assert s.term(1) == -cos(x)/2 and s.term(0) == 1
    # x*sin(x)**2: the resonance at n = 2
    c2 = fourier_coefficients(x*sin(x)**2, x, (-pi, pi), k_index)
    check_coefficients(c2, lambda t: t*mpmath.sin(t)**2, -float(mpmath.pi), float(mpmath.pi))
    # x*sin(pi*x/L) on (-L, L): the resonance at n = 1 with the period a parameter
    L = Symbol('L', positive=True)
    cL = fourier_coefficients(x*sin(pi*x/L), x, (-L, L), k_index)
    check_coefficients(cL, lambda t: t*mpmath.sin(mpmath.pi*t/1.5), -1.5, 1.5, values={L: Rational(3, 2)})


def test_fourier_coefficients_with_a_parameter_in_the_frequency() -> None:
    # cos(a*x): the case a = n (an unevaluated Integral before)
    a = Symbol('a', positive=True)
    c = fourier_coefficients(cos(a*x), x, (-pi, pi), k_index)
    assert c.an.subs({a: Integer(3)}).subs(k_index, Integer(3)) == 1
    assert c.an.subs({a: Integer(3)}).subs(k_index, Integer(2)) == 0
    check_coefficients(c, lambda t: mpmath.cos(0.7*t), -float(mpmath.pi), float(mpmath.pi), values={a: Rational(7, 10)})
    # exp(b*x)*sin(x), b real: the case b = 0 and n = 1, and the mean at b = 0
    b = Symbol('b', real=True)
    e = fourier_coefficients(exp(b*x)*sin(x), x, (-pi, pi), k_index)
    check_coefficients(e, lambda t: mpmath.exp(0.7*t)*mpmath.sin(t), -float(mpmath.pi), float(mpmath.pi),
                       values={b: Rational(7, 10)})
    check_coefficients(e, mpmath.sin, -float(mpmath.pi), float(mpmath.pi), values={b: Integer(0)})
    m = fourier_coefficients(exp(b*x), x, (-pi, pi), k_index)
    assert m.a0.subs(b, 0) == 2


def test_fourier_coefficients_of_exponentials_and_hyperbolic_functions() -> None:
    # NotImplementedError ("not a polynomial") before
    check_coefficients(fourier_coefficients(exp(x), x, (-pi, pi)), mpmath.exp, -float(mpmath.pi), float(mpmath.pi))
    # the exponentials at the ends of a symmetric interval in hyperbolic form, as from the definite integrals
    assert fourier_coefficients(exp(x), x, (-pi, pi)).a0 == 2*sinh(pi)/pi
    assert fourier_coefficients(cosh(x), x, (-1, 1)).a0 == 2*sinh(1)
    hyperbolic = fourier_series(exp(x), (x, -pi, pi))
    assert isinstance(hyperbolic, FourierSeries)
    assert hyperbolic.truncate(2) == sinh(pi)/pi + sin(x)*sinh(pi)/pi - cos(x)*sinh(pi)/pi
    # the numerators with their common factors taken out, as from the definite integrals
    cubic = fourier_series(x**3, (x, -1, 1))
    assert isinstance(cubic, FourierSeries)
    assert str(cubic.truncate(1)) == '-2*(6 - pi**2)*sin(pi*x)/pi**3'
    check_coefficients(fourier_coefficients(sinh(2*x), x, (0, 1)), lambda t: mpmath.sinh(2*t), 0.0, 1.0)
    check_coefficients(fourier_coefficients(cos(x)**3*exp(x), x, (-pi, pi)), lambda t: mpmath.cos(t)**3*mpmath.exp(t),
                       -float(mpmath.pi), float(mpmath.pi))
    # a complex function
    check_coefficients(fourier_coefficients(x*exp(I*x), x, (-pi, pi)), lambda t: t*mpmath.expj(t),
                       -float(mpmath.pi), float(mpmath.pi))


def test_fourier_coefficients_with_parameters_in_the_breakpoints() -> None:
    # the condition c > x (Piecewise's form of x < c) was refused
    c = Symbol('c', positive=True)
    step = piecewise((1, x < c), (0, True))
    decided = fourier_coefficients(step, x, (0, 2*pi), k_index, assumptions=[c < 2*pi])
    assert decided.a0 == c/pi
    check_coefficients(decided, lambda t: 1 if t < 1.3 else 0, 0.0, 2*float(mpmath.pi), (1.3,), {c: Rational(13, 10)})
    # without the assumption the pieces end at Min(c, 2*pi): right for every c
    general = fourier_coefficients(step, x, (0, 2*pi), k_index)
    check_coefficients(general, lambda t: 1 if t < 1.3 else 0, 0.0, 2*float(mpmath.pi), (1.3,), {c: Rational(13, 10)})
    check_coefficients(general, lambda t: 1, 0.0, 2*float(mpmath.pi), (), {c: Integer(7)})
    # two parameters
    a, b = Symbol('a', positive=True), Symbol('b', positive=True)
    box = fourier_coefficients(piecewise((0, x < a), (1, x < a + b), (0, True)), x, (0, a + b + 1), k_index)
    check_coefficients(box, lambda t: 1 if 0.5 <= t < 1.2 else 0, 0.0, 2.2, (0.5, 1.2), {a: Rational(1, 2), b: Rational(7, 10)})
    # lower bounds: x > 0 was refused
    ramp = fourier_coefficients(piecewise((x, x > 0), (0, True)), x, (-1, 1), k_index)
    check_coefficients(ramp, lambda t: t if t > 0 else 0, -1.0, 1.0, (0.0,))


def test_fourier_coefficients_of_absolute_values_signs_and_steps() -> None:
    pi_f = float(mpmath.pi)
    # |x|, |sin x| (its a_1 = 0 at the resonance), |cos x|, sign(x) x**2, x Heaviside(x): NotImplementedError before
    check_coefficients(fourier_coefficients(abs_(x), x, (-pi, pi)), abs, -pi_f, pi_f, (0.0,))
    absolute_sine = fourier_coefficients(abs_(sin(x)), x, (-pi, pi), k_index)
    assert absolute_sine.coefficients(1) == (0, 0)
    check_coefficients(absolute_sine, lambda t: abs(mpmath.sin(t)), -pi_f, pi_f, (0.0,))
    check_coefficients(fourier_coefficients(abs_(cos(x)), x, (-pi, pi)), lambda t: abs(mpmath.cos(t)),
                       -pi_f, pi_f, (-pi_f/2, pi_f/2))
    check_coefficients(fourier_coefficients(sign(x)*x**2, x, (-pi, pi)), lambda t: t**2 if t > 0 else -t**2,
                       -pi_f, pi_f, (0.0,))
    check_coefficients(fourier_coefficients(x*Heaviside(x), x, (-1, 1)), lambda t: t if t > 0 else 0, -1.0, 1.0, (0.0,))


def test_half_range_series() -> None:
    pi_f = float(mpmath.pi)
    sine = half_range_coefficients(x*(pi - x), x, (0, pi), 'sine', k_index)
    assert sine.an == 0 and (sine.bn - 4*(1 - (-1)**k_index)/(pi*k_index**3)).expand() == 0
    cosine = half_range_coefficients(sin(x), x, (0, pi), 'cosine', k_index)
    check_coefficients(cosine, lambda t: abs(mpmath.sin(t)), -pi_f, pi_f, (0.0,))
    s = fourier_sine_series(1, (x, 0, pi))
    assert s.truncate(2) == 4*sin(x)/pi + 4*sin(3*x)/(3*pi)
    c = fourier_cosine_series(x, (x, 0, pi))
    assert c.truncate(2) == pi/2 - 4*cos(x)/pi
    with pytest.raises(ValueError):
        half_range_coefficients(x, x, (1, 2))


def test_sum_of_the_series_at_a_point() -> None:
    square = piecewise((-1, x < 0), (1, True))
    s = fourier_series(square, (x, -pi, pi))
    assert isinstance(s, FourierSeries)
    assert [s.sum_at(p) for p in (0, pi, pi/2, -pi, 3*pi, -pi/2)] == [0, 0, 1, 0, 0, -1]
    saw = fourier_series(x, (x, -pi, pi))
    assert isinstance(saw, FourierSeries)
    assert [saw.sum_at(p) for p in (pi, 1, 7)] == [0, 1, 7 - 2*pi]
    assert fourier_sum_at(x**2 + x, x, (-pi, pi), 3*pi) == pi**2
    c = Symbol('c', positive=True)
    assert fourier_sum_at(piecewise((1, x < c), (0, True)), x, (0, 2*pi), c, [c < 2*pi]) == Rational(1, 2)
    # the partial sums at the jump tend to the mean (Dirichlet), the series of x at pi: all terms vanish
    assert saw.truncate(8).subs(x, pi) == 0


# ---------------------------------------------------------------- continued fractions

def test_corresponding_fraction_of_known_functions() -> None:
    # (missing before) Cuyt et al., Handbook of Continued Fractions, (11.1.2): exp(z) = 1 + z/(1 - z/2/(1 + z/6/(1 -
    # z/6/(1 + z/10/(1 - z/10/...))))), and Lambert's fraction of tan
    c0, pairs = corresponding_fraction_coefficients(taylor_coefficients(exp(x), x, 9))
    expected = [Integer(1), Rational(-1, 2), Rational(1, 6), Rational(-1, 6), Rational(1, 10), Rational(-1, 10),
                Rational(1, 14), Rational(-1, 14)]
    assert c0 == 1 and pairs == [(e, 1) for e in expected]
    _, lambert = corresponding_fraction_coefficients(taylor_coefficients(tan(x), x, 10))
    assert lambert == [(Integer(1), 1)] + [(Rational(-1, (2*k - 1)*(2*k + 1)), 2) for k in range(1, 5)]
    # a rational function has a finite fraction
    assert corresponding_fraction_coefficients([1, 1, 1, 1, 1, 1]) == (Integer(1), [(Integer(1), 1), (Integer(-1), 1)])
    assert corresponding_fraction(1/(1 - x), x, 6) == 1 + x/(1 - x)
    # the convergents are the Padé approximants of the staircase (checked on SymPy's series)
    sx = sympy.Symbol('x')
    for f, sf in ((exp(x), sympy.exp(sx)), (log(1 + x), sympy.log(1 + sx)), (cos(x), sympy.cos(sx))):
        for n in range(2, 7):
            r = sympy_expr(to_sympy(corresponding_fraction(f, x, n)))
            assert sympy.series(sf - r, sx, 0, n).removeO() == 0, (f, n)


def test_thiele_interpolation() -> None:
    # (missing before) the values at the points, and the rational function through them
    points = [(Integer(k), Rational(k**2 + 1, k + 3)) for k in range(5)]
    r = thiele_interpolate(points, x)
    assert r is not None
    assert all(r.subs(x, p) == v for p, v in points)
    assert (r - (x**2 + 1)/(x + 3)).cancel() == 0
    data = [(Integer(k), Rational(2*k - 1, k**2 + 2)) for k in range(-2, 3)]
    oracle = sympy.polys.polyfuncs.rational_interpolate([(int(p), sympy.Rational(int(v.p), int(v.q))) for p, v in data], 2,
                                                       X=sympy.Symbol('x'))
    t = thiele_interpolate(data, x)
    assert t is not None and sympy.simplify(sympy_expr(to_sympy(t)) - oracle) == 0
    # an infinite inverse difference
    assert thiele_interpolate([(1, 1), (2, 2), (3, 1)], x) is None
    with pytest.raises(ValueError):
        thiele_interpolate([(1, 1), (1, 2)], x)
