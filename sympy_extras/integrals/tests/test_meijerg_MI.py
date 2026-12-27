"""Tests of the inverse transforms through G-functions (task MI): the inverse
Laplace transform of :func:`meijerint_inversion` with the rules of
:mod:`sympy_extras.integrals.meijer_transforms`, the inverse Mellin
transform over a strip, and the Hankel, sine and cosine transforms.

Every value is checked numerically: an inverse Laplace transform by its
forward transform (mpmath quadrature at two points) and, where Talbot's
method applies, by ``mpmath.invertlaplace``; an inverse Mellin transform by
its forward Mellin transform at a point of the strip; the other transforms
by quadrature. The parameters are set to sample values, generic and not."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath
import pytest
import sympy

from sympy_extras.core import I, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.functions import (Heaviside, atan, besseli, besselj, besselk, beta, cos, exp, exp_polar, gamma, log,
                                    sin)
from sympy_extras.functions.elementary.exponential import ExpPolar
from sympy_extras.functions.special.bessel import BesselI, BesselJ
from sympy_extras.integrals.meijer_transforms import (cosine_transform, hankel_transform, inverse_cosine_transform,
                                                      inverse_hankel_transform, inverse_mellin_transform,
                                                      inverse_sine_transform, rotate_bessel, sine_transform)
from sympy_extras.integrals.meijerint import meijerint_inversion
from sympy_extras.interop import sympy_expr, to_sympy

x, t, s = Symbol('x'), Symbol('t'), Symbol('s')
a, b = Symbol('a', positive=True), Symbol('b', positive=True)
nu = Symbol('nu', positive=True)
R = Rational

#: the sample values of the parameters: generic ones, and others below 1
SAMPLES: list[dict[str, sympy.Rational]] = [
    {'a': sympy.Rational(3, 2), 'b': sympy.Rational(5, 2), 'nu': sympy.Rational(1, 3)},
    {'a': sympy.Rational(1, 2), 'b': sympy.Rational(1, 5), 'nu': sympy.Rational(7, 3)},
]


def _heaviside(u: mpmath.mpf, h0: mpmath.mpf = mpmath.mpf(0.5)) -> mpmath.mpf:
    return mpmath.mpf(1) if u > 0 else (h0 if u == 0 else mpmath.mpf(0))


def _sympy(e: Expr, values: dict[str, sympy.Rational]) -> sympy.Expr:
    """``e`` as a SymPy expression, the parameters at ``values`` and the
    polar numbers as ordinary ones."""
    found = sympy_expr(to_sympy(e))
    rule: dict[sympy.Basic | complex, sympy.Expr | complex] = {
        sym: values[sym.name] for sym in found.free_symbols if isinstance(sym, sympy.Symbol) and sym.name in values}
    return sympy_expr(sympy.unpolarify(found.subs(rule)).replace(sympy.exp_polar, sympy.exp))


def _function(e: sympy.Expr, variable: str) -> Callable[[mpmath.mpf], mpmath.mpc]:
    found: Callable[[mpmath.mpf], mpmath.mpc] = sympy.lambdify(
        sympy.Symbol(variable), e, modules=[{'Heaviside': _heaviside}, 'mpmath'])
    return found


def _breakpoints(e: sympy.Expr) -> list[mpmath.mpf]:
    points: list[mpmath.mpf] = [mpmath.mpf(0)]
    for h in e.atoms(sympy.Heaviside):
        for v in sympy.solve(h.args[0], sympy.Symbol('t')):
            if v.is_positive:
                points.append(mpmath.mpf(float(v)))
    return sorted(set(points)) + [mpmath.inf]


def _laplace_error(f: Expr, F: Expr, values: dict[str, sympy.Rational], talbot: bool = True) -> float:
    """The largest relative difference between ``F`` and the Laplace
    transform of ``f`` by quadrature at ``s = 3, 5``, and between ``f`` and
    the inverse transform of ``F`` by Talbot's method at ``t = 7/10, 19/10``
    (with ``talbot``)."""
    fs, Fs = _sympy(f, values), _sympy(F, values)
    func, transform = _function(fs, 't'), _function(Fs, 'x')
    points = _breakpoints(fs)
    worst = 0.0
    with mpmath.workdps(20):
        for s0 in (3, 5):
            value = mpmath.quad(lambda u: func(u) * mpmath.exp(-s0 * u), points)
            expected = transform(mpmath.mpf(s0))
            worst = max(worst, abs(complex(value) - complex(expected)) / max(1.0, abs(complex(expected))))
    if talbot:
        with mpmath.workdps(25):
            for t0 in (mpmath.mpf(7) / 10, mpmath.mpf(19) / 10):
                inverse = mpmath.invertlaplace(transform, t0, method='talbot')
                expected = func(t0)
                worst = max(worst, abs(complex(inverse) - complex(expected)) / max(1.0, abs(complex(expected))))
    return worst


def _holds(cond: Boolean, values: dict[str, sympy.Rational]) -> bool:
    found = to_sympy(cond)
    if isinstance(found, bool):
        return found
    assert isinstance(found, sympy.Basic)
    rule: dict[sympy.Basic | complex, sympy.Basic | complex] = {
        sym: values[sym.name] for sym in found.free_symbols if isinstance(sym, sympy.Symbol) and sym.name in values}
    return bool(found.subs(rule))


def _check_inverse(F: Expr, talbot: bool = True, expected_cond: Optional[Boolean] = None) -> Expr:
    found = meijerint_inversion(F, x, t)
    assert found is not None, F
    value, cond = found
    if expected_cond is not None:
        assert cond == expected_cond, (F, cond)
    for values in SAMPLES:
        if _holds(cond, values):
            assert _laplace_error(value, F, values, talbot) < 1e-8, (F, values)
    return value


def test_positive_shifts_are_refused() -> None:
    # exp(c*x) with c > 0 is no Laplace transform: the inverse Heaviside(t +
    # 2) was given for exp(2*x)/x (whose transform is 1/x), DiracDelta(t + 2)
    # for exp(2*x), Heaviside(t + I) for exp(I*x)/x
    assert meijerint_inversion(exp(2 * x) / x, x, t) is None
    assert meijerint_inversion(exp(2 * x), x, t) is None
    assert meijerint_inversion(exp(I * x) / x, x, t) is None
    assert meijerint_inversion(exp(a * x) / (x + 1), x, t) is None
    c = Symbol('c', real=True)
    found = meijerint_inversion(exp(-c * x) / x, x, t)
    assert found is not None
    assert found[0] == Heaviside(t - c) and str(found[1]) == 'c >= 0'
    assert str(meijerint_inversion(exp(-2 * x), x, t)) == '(DiracDelta(t - 2), True)'


@pytest.mark.parametrize('F', [
    1 / sqrt(x + a), exp(-a / x) / sqrt(x), exp(a / x) / sqrt(x), (x + a)**(-nu), exp(-a / x) / x**nu,
    exp(a / x) / x**nu, exp(-a * sqrt(x)) / sqrt(x)], ids=str)
def test_the_forward_transform_condition(F: Expr) -> None:
    # refused before (the conditions of Luke's inversion theorems): checked
    # by the convergence of the forward transform of the result
    _check_inverse(F, expected_cond=true)


def test_powers() -> None:
    m = Symbol('m')
    found = meijerint_inversion(1 / x**m, x, t)
    assert found is not None
    assert found[0] == t**(m - 1) * Heaviside(t) / gamma(m)
    assert str(found[1]) == 're(m) > 0'
    # (the condition was nu >= 1)
    _check_inverse(1 / x**nu, expected_cond=true)
    _check_inverse(gamma(nu) * exp(-a * x) / x**nu, talbot=False, expected_cond=true)
    # a polynomial is the transform of no function
    assert meijerint_inversion(x**2, x, t) is None
    assert meijerint_inversion(sqrt(x), x, t) is None


def test_sums_with_different_shifts() -> None:
    value = _check_inverse((1 - exp(-a * x)) / x, talbot=False)
    assert value == Heaviside(t) - Heaviside(t - a)
    _check_inverse((1 - exp(-a * x)) / x**2, talbot=False)
    _check_inverse((exp(-a * x) - exp(-b * x)) / x, talbot=False)
    _check_inverse(exp(-a * x) / sqrt(x), talbot=False)
    _check_inverse(exp(-a * x) / (x**2 + 2 * x + 2), talbot=False)


def test_completed_squares() -> None:
    assert meijerint_inversion(1 / (x**2 + 2 * x + 2), x, t) == (exp(-t) * sin(t) * Heaviside(t), true)
    assert meijerint_inversion((x + 1) / ((x + 1)**2 + 4), x, t) == (exp(-t) * cos(2 * t) * Heaviside(t), true)
    for F in [1 / (x**2 + 2 * a * x + a**2 + b**2), x / (x**2 + 2 * x + 5)**2, 1 / (x**2 + 3 * x + 7)]:
        _check_inverse(F)
    # (Talbot's contour does not suit the branch points of the root)
    value = _check_inverse(1 / sqrt(x**2 + 2 * x + 5), talbot=False)
    assert value == exp(-t) * besselj(0, 2 * t) * Heaviside(t)


@pytest.mark.parametrize('F', [
    gamma(x) / gamma(x + a), gamma(x) / gamma(x + 2), beta(x, a), gamma(x + b) / gamma(x + a + b),
    gamma(2 * x) / gamma(2 * x + a), gamma(x) / (x + a) / gamma(x + a),
    gamma(x) / ((x**2 + 1) * gamma(x + 1))], ids=str)
def test_gamma_quotients(F: Expr) -> None:
    # as Mellin transforms over (0, 1): the transforms of functions of exp(-t)
    _check_inverse(F)


def test_gamma_quotient_values() -> None:
    assert meijerint_inversion(gamma(x) / gamma(x + a), x, t) == \
        ((1 - exp(-t))**(a - 1) * Heaviside(t) / gamma(a), true)
    # (growing, not a Laplace transform; a quotient with a pole on the
    # right, which no transform has)
    assert meijerint_inversion(gamma(x), x, t) is None
    assert meijerint_inversion(gamma(x) * gamma(1 - x), x, t) is None


@pytest.mark.parametrize('F', [
    log(1 + a / x), log(1 + 1 / x), log((x + a) / (x + b)), log(1 + a**2 / x**2),
    log((x**2 + a**2) / (x**2 + b**2)), atan(a / x) / x], ids=str)
def test_logarithms(F: Expr) -> None:
    # by the derivative rule L[g(t)/t] = Integral(G(u), (u, s, oo))
    _check_inverse(F)


def test_logarithm_values() -> None:
    found = meijerint_inversion(log((x + a) / (x + b)), x, t)
    assert found is not None and found[1] == true
    assert sympy.simplify(sympy_expr(to_sympy(found[0])) - sympy_expr(to_sympy(
        (exp(-b * t) - exp(-a * t)) * Heaviside(t) / t))) == 0
    # no limit 0 at infinity: no function
    assert meijerint_inversion(log(x), x, t) is None


def test_a_wrong_rewriting_is_refused() -> None:
    # the table rewrote (sqrt(x**2 + a**2) - x)**nu/sqrt(x**2 + a**2) as the
    # function with + x (the matching of sqrt(p_) against -1), and the
    # inverse a**nu*besselj(-nu, a*t) was accepted
    # since the matcher no longer takes -1 for sqrt(1) (known-bugs batch, the rewriting it caused is gone),
    # the inverse is found: a**nu*besselj(nu, a*t), checked by the forward transform (quadrature); Talbot's
    # method is left out: mpmath's principal sqrt(s**2 + a**2) has its cut across Talbot's contour
    F = (sqrt(x**2 + a**2) - x)**nu / sqrt(x**2 + a**2)
    found = meijerint_inversion(F, x, t)
    assert found is not None
    for values in SAMPLES:
        assert _laplace_error(found[0], F, values, talbot=False) < 1e-8


def test_bessel_functions_of_real_arguments() -> None:
    # the expansion gave besseli(nu - 1, 2*sqrt(a)*sqrt(t)*exp_polar(I*pi/2))
    # times exp(I*pi*(1/2 - nu/2))*exp(I*pi*(nu - 1)/2)
    value = _check_inverse(exp(-a / x) / x**nu, expected_cond=true)
    assert str(value) == 'a**(1/2 - nu/2)*t**(nu/2 - 1/2)*Heaviside(t)*besselj(nu - 1, 2*sqrt(a)*sqrt(t))'
    w = Symbol('w', positive=True)
    for turn in (R(1, 2), R(-1, 2)):
        for kind in (besseli, besselj):
            e = kind(nu, w * exp_polar(turn * I * pi))
            rotated = rotate_bessel(e)
            assert not rotated.has(ExpPolar) and rotated.has(BesselJ if kind is besseli else BesselI)
            for order, point in [(R(1, 3), R(3, 2)), (R(-5, 2), R(1, 4)), (R(2), R(7, 3))]:
                rule = {nu: order, w: point}
                first, second = to_sympy(e.xreplace(rule)), to_sympy(rotated.xreplace(rule))
                assert abs(complex(sympy.N(first, 20)) - complex(sympy.N(second, 20))) < 1e-15


def test_old_results_are_kept() -> None:
    assert meijerint_inversion(1 / x, x, t) == (Heaviside(t), true)
    assert meijerint_inversion(1 / sqrt(x), x, t) == (Heaviside(t) / (sqrt(pi) * sqrt(t)), true)
    assert str(meijerint_inversion(exp(-a * x) / x, x, t)) == '(Heaviside(-a + t), True)'


# ---------------------------------------------------------------------------
# the inverse Mellin transform

def _mellin_error(f: Expr, F: Expr, s0: sympy.Rational, values: dict[str, sympy.Rational]) -> float:
    """The relative difference between ``F(s0)`` and the Mellin transform
    of ``f`` at ``s0`` by quadrature: over ``(0, 1)``, and over ``(1, oo)``
    as the integral of ``u**(-s0 - 1)*f(1/u)`` over ``(0, 1)``, so that the
    algebraic decay at infinity is an endpoint singularity."""
    fs = _sympy(f, values)
    func = _function(fs, 'x')
    expected = complex(sympy.N(_sympy(F, values).subs(sympy.Symbol('s'), s0), 30))
    with mpmath.workdps(40):
        e = mpmath.mpf(s0.p) / s0.q
        value = mpmath.quad(lambda u: func(u) * u**(e - 1), [0, 1]) \
            + mpmath.quad(lambda u: func(1 / u) * u**(-e - 1), [0, 1])
    return abs(complex(value) - expected) / max(1.0, abs(expected))


@pytest.mark.parametrize('F, strip, s0', [
    (gamma(s), (0, oo), R(1, 2)), (gamma(s), (-1, 0), R(-1, 2)), (gamma(s), (-2, -1), R(-3, 2)),
    (1 / s, (0, oo), R(1, 2)), (1 / s, (-oo, 0), R(-1, 2)), (pi / sin(pi * s), (0, 1), R(1, 3)),
    (pi / (2 * cos(pi * s / 2)), (-1, 1), R(1, 3)), (1 / (s * (s + 1)), (0, oo), R(1, 2)),
    (1 / (s * (s + 1)), (-1, 0), R(-1, 2)), (gamma(s) * gamma(a - s) / gamma(a), (0, a), R(1, 5)),
    (gamma(s / 2), (0, oo), R(1, 2)), (2**s * gamma(s), (0, oo), R(1, 2)), (1 / s**2, (0, oo), R(1, 2)),
    (gamma(s) / gamma(s + a), (0, oo), R(1, 2))], ids=str)
def test_inverse_mellin_transform(F: Expr, strip: tuple[Expr, Expr], s0: sympy.Rational) -> None:
    found = inverse_mellin_transform(F, s, x, strip)
    assert found is not None
    value, cond = found
    assert cond == true
    for values in SAMPLES:
        assert _mellin_error(value, F, s0, values) < 1e-8


def test_inverse_mellin_values() -> None:
    # (SymPy: 'Gammas partially over the strip' for the gamma function over
    # (-1, 0) and for the cosine)
    assert inverse_mellin_transform(gamma(s), s, x, (-1, 0)) == (exp(-x) - 1, true)
    assert inverse_mellin_transform(pi / (2 * cos(pi * s / 2)), s, x, (-1, 1)) == (x / (x**2 + 1), true)
    # the residues on both sides: a Piecewise in x < 1, x > 1, the mean of the
    # one-sided limits at the jump
    found = inverse_mellin_transform(1 / s, s, x, (0, oo))
    assert found is not None and str(found[0]) == 'Piecewise((1, x < 1), (0, x > 1), (1/2, True))'
    # continuous at x = 1: one point less
    found = inverse_mellin_transform(1 / (s * (s + 1)), s, x, (0, oo))
    assert found is not None and str(found[0]) == 'Piecewise((1 - x, x <= 1), (0, True))'
    # a pole in the strip
    assert inverse_mellin_transform(gamma(s), s, x, (-R(1, 2), R(1, 2))) is None


# ---------------------------------------------------------------------------
# the Hankel, sine and cosine transforms

r, k, w = (Symbol(name, positive=True) for name in ('r', 'k', 'w'))


def _oscillatory_error(value: Expr, integrand: Callable[[mpmath.mpf], mpmath.mpc], factor: float,
                       period: float, values: dict[str, sympy.Rational], point: dict[str, sympy.Rational]) -> float:
    """The relative difference between ``value`` at ``point`` and
    ``factor`` times the integral of ``integrand`` over ``(0, oo)``: by
    ``quad`` over the first period (an endpoint singularity at 0) and
    ``quadosc`` after it."""
    combined = dict(values)
    combined.update(point)
    expected = complex(sympy.N(_sympy(value, combined), 20))
    with mpmath.workdps(25):
        found = factor * (mpmath.quad(integrand, [0, period])
                          + mpmath.quadosc(integrand, [period, mpmath.inf], period=period))
    return abs(complex(found) - expected) / max(1.0, abs(expected))


def _kernel_error(f: Expr, variable: str, value: Expr, kernel: str, order: sympy.Rational,
                  values: dict[str, sympy.Rational]) -> float:
    """The relative difference between ``value`` at the transform variable
    ``7/5`` and the transform of ``f`` by ``mpmath.quadosc``."""
    q = sympy.Rational(7, 5)
    func = _function(_sympy(f, values), variable)
    if kernel == 'hankel':
        def integrand(u: mpmath.mpf) -> mpmath.mpc:
            return func(u) * mpmath.besselj(order, q * u) * u
        factor = 1.0
    elif kernel == 'sine':
        def integrand(u: mpmath.mpf) -> mpmath.mpc:
            return func(u) * mpmath.sin(q * u)
        factor = float(mpmath.sqrt(2 / mpmath.pi))
    else:
        def integrand(u: mpmath.mpf) -> mpmath.mpc:
            return func(u) * mpmath.cos(q * u)
        factor = float(mpmath.sqrt(2 / mpmath.pi))
    other = {'r': 'k', 'k': 'r', 't': 'w', 'w': 't'}[variable]
    return _oscillatory_error(value, integrand, factor, float(2 * mpmath.pi / q), values, {other: q})


@pytest.mark.parametrize('f, order', [
    (exp(-r**2), 0), (exp(-a * r) / r, 0), (1 / r, 0), (exp(-a * r), 1), (1 / (r**2 + a**2), 0),
    (r * exp(-a * r**2), 1)], ids=str)
def test_hankel_transform(f: Expr, order: int) -> None:
    found = hankel_transform(f, r, k, order)
    assert found is not None
    value, cond = found
    assert cond == true
    for values in SAMPLES:
        assert _kernel_error(f, 'r', value, 'hankel', sympy.Integer(order), values) < 1e-7


def test_hankel_values() -> None:
    assert hankel_transform(exp(-r**2), r, k, 0) == (exp(-k**2 / 4) / 2, true)
    assert inverse_hankel_transform(exp(-k**2 / 4) / 2, k, r, 0) == (exp(-r**2), true)
    assert hankel_transform(1 / (r**2 + a**2), r, k, 0) == (besselk(0, a * k), true)


@pytest.mark.parametrize('f, kind', [
    (exp(-a * t), 'sine'), (1 / t, 'sine'), (t / (t**2 + a**2), 'sine'), (exp(-a * t) / t, 'sine'),
    (t**(-R(1, 2)), 'sine'), (exp(-a * t), 'cosine'), (1 / (t**2 + a**2), 'cosine'), (exp(-a * t**2), 'cosine'),
    (t**(-R(1, 3)), 'cosine')], ids=str)
def test_sine_and_cosine_transforms(f: Expr, kind: str) -> None:
    found = (sine_transform if kind == 'sine' else cosine_transform)(f, t, w)
    assert found is not None
    value, cond = found
    assert cond == true
    for values in SAMPLES:
        assert _kernel_error(f, 't', value, kind, sympy.Integer(0), values) < 1e-7


def test_sine_and_cosine_values() -> None:
    assert sine_transform(exp(-a * t), t, w) == (sqrt(2) * w / (sqrt(pi) * (a**2 + w**2)), true)
    assert cosine_transform(exp(-a * t), t, w) == (sqrt(2) * a / (sqrt(pi) * (a**2 + w**2)), true)
    # the normalisation makes them their own inverses
    assert inverse_sine_transform(sqrt(2) * w / (sqrt(pi) * (a**2 + w**2)), w, t) == (exp(-a * t), true)
    assert inverse_cosine_transform(sqrt(2) * a / (sqrt(pi) * (a**2 + w**2)), w, t) == (exp(-a * t), true)
    # t**(-nu): a condition on the exponent
    found = sine_transform(t**(-nu), t, w)
    assert found is not None and str(found[1]) == 'nu < 2'
