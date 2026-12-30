"""Integration round 31, task L2: indefinite elliptic integrals of
trigonometric and hyperbolic functions
(:mod:`sympy_extras.integrals.elliptic_trigonometric`).

Every antiderivative is checked by differentiation at real points of both
signs (across ``pi/2 + k*pi`` too) and at complex points, by its reality
where the integrand is real, by its continuity across ``pi/2 + k*pi``, and
against independent values: mpmath's quadrature of the definite integrals
and the classical closed forms ``Integral(1/sqrt(cos(x)), (x, 0, pi/2)) =
gamma(1/4)**2/(2*sqrt(2*pi))`` and ``Integral(sqrt(cos(x)), (x, 0, pi/2)) =
(2*pi)**(3/2)/gamma(1/4)**2`` (Gradshteyn–Ryzhik 3.621.1, 3.621.3 with
``mu = 1/2`` and ``mu = 3/2``), ``K(m)`` and ``E(m)`` for the complete
integrals."""
from __future__ import annotations

from fractions import Fraction
from typing import Optional, Union

import mpmath
import pytest

from sympy_extras.core import Rational, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.numbers import I, pi
from sympy_extras.functions import (asin, asinh, atan, cos, cosh, elliptic_e, elliptic_f, elliptic_pi, exp, sin, sinh,
                                    sqrt, tan, tanh)
from sympy_extras.integrals.elliptic_trigonometric import sine_reduction, trigonometric_elliptic_antiderivative

x = Symbol('x')
w = Symbol('w')
k = Symbol('k')
a = Symbol('a')
b = Symbol('b')

#: real points of both signs, several periods, next to pi/2 and pi
REAL = [Rational(n, 10) for n in (-41, -33, -27, -16, -9, -2, 3, 7, 11, 14, 15, 16, 17, 19, 23, 29, 31, 34, 38, 52, 61)]
#: complex points next to the real line
COMPLEX = [Rational(7, 10) + Rational(3, 10)*I, Rational(-13, 10) + Rational(1, 5)*I, 2 - Rational(1, 4)*I,
           Rational(29, 10) + Rational(1, 10)*I]


def _value(e: Expr, point: Expr, values: Optional[dict[Basic, Basic]] = None) -> Optional[mpmath.mpc]:
    rule: dict[Basic, Basic] = {x: point}
    if values:
        rule.update(values)
    found = numeric_value(as_expr(e._xreplace_evaluated(rule)), 120)
    if found is None or not mpmath.isfinite(found):
        return None
    with mpmath.workprec(120):
        return mpmath.mpc(found)


def _exact(t: Union[float, mpmath.mpf]) -> Expr:
    q = Fraction(mpmath.nstr(t, 40)) if isinstance(t, mpmath.mpf) else Fraction(str(t))
    return Rational(q.numerator, q.denominator)


def _real(v: mpmath.mpc) -> bool:
    return bool(abs(mpmath.im(v)) <= mpmath.mpf(10)**-25*max(1, abs(v)))


def _antiderivative(f: Expr) -> Expr:
    F = trigonometric_elliptic_antiderivative(f, x)
    assert F is not None
    return F


def _check(f: Expr, F: Expr, values: Optional[dict[Basic, Basic]] = None, complex_points: bool = True,
           real_answer: bool = True, step: int = 1) -> None:
    """``F' = f`` at the real points where ``f`` is finite (at least four
    of them; every ``step``-th point) and at the complex points; ``F``
    real where ``f`` is."""
    derivative = F.diff(x)
    tested = 0
    for point in REAL[::step] + (COMPLEX if complex_points else []):
        expected = _value(f, point, values)
        if expected is None:
            continue
        found = _value(derivative, point, values)
        assert found is not None, (f, point)
        with mpmath.workprec(120):
            assert abs(found - expected) <= mpmath.mpf(10)**-20*max(1, abs(expected)), (f, F, point, found, expected)
        tested += 1
        if real_answer and point in REAL and _real(expected):
            value = _value(F, point, values)
            assert value is not None and _real(value), (f, F, point, value)
    assert tested >= 4


def _continuous(f: Expr, F: Expr, centres: list[Expr]) -> None:
    """``F`` continuous at the centres where ``f`` is finite and real:
    ``F(c + h) - F(c - h)`` is ``2*h*f(c)`` to the first order."""
    h = Rational(1, 10**15)
    for c in centres:
        middle = _value(f, c)
        if middle is None or not _real(middle) or abs(middle) < 1e-10:
            # (a zero of the radicand is a branch point)
            continue
        left, right = _value(F, c - h), _value(F, c + h)
        assert left is not None and right is not None
        with mpmath.workprec(120):
            assert abs(right - left - 2*mpmath.mpf(10)**-15*middle) < mpmath.mpf(10)**-25, (f, F, c)


QUARTERS = [pi/2 + n*pi for n in range(-2, 2)] + [n*pi for n in range(-1, 3)]


def _quadrature(f: Expr, F: Expr, lower: float, upper: float) -> None:
    """``F(upper) - F(lower)`` against mpmath's quadrature of ``f``."""
    def integrand(t: mpmath.mpf) -> mpmath.mpc:
        found = numeric_value(f.subs(x, _exact(t)), 60)
        assert found is not None
        return mpmath.mpc(found)
    with mpmath.workdps(20):
        expected = mpmath.quad(integrand, [lower, upper])
    upper_value = _value(F, _exact(upper))
    lower_value = _value(F, _exact(lower))
    assert upper_value is not None and lower_value is not None
    assert abs((upper_value - lower_value) - expected) < mpmath.mpf(10)**-12*max(1, abs(expected)), (f, F)


# ---------------------------------------------------------------------------
# The examples of the task
# ---------------------------------------------------------------------------

def test_reciprocal_modulus_region() -> None:
    f = 1/sqrt(1 - 4*sin(x)**2)
    F = _antiderivative(f)
    assert F == cos(x)*elliptic_f(asin(2*sin(x)), Rational(1, 4))/(2*sqrt(cos(x)**2))
    _check(f, F)
    # real on (-pi/6, pi/6) + k*pi, where the integrand is
    _quadrature(f, F, -0.4, 0.5)
    _quadrature(f, F, 2.8, 3.6)


def test_second_kind() -> None:
    f = sqrt(1 - sin(x)**2/2)
    F = _antiderivative(f)
    assert F == elliptic_e(x, Rational(1, 2))
    _check(f, F)
    _continuous(f, F, QUARTERS)
    _quadrature(f, F, -1.0, 4.5)


def test_power_of_the_sine() -> None:
    f = sin(x)**2/sqrt(1 - sin(x)**2/3)
    F = _antiderivative(f)
    assert F == 3*elliptic_f(x, Rational(1, 3)) - 3*elliptic_e(x, Rational(1, 3))
    _check(f, F)
    _continuous(f, F, QUARTERS)


def test_third_kind() -> None:
    f = 1/((1 + sin(x)**2)*sqrt(2 - sin(x)**2))
    F = _antiderivative(f)
    assert F == elliptic_pi(-1, x, Rational(1, 2))/sqrt(2)
    _check(f, F)
    _continuous(f, F, QUARTERS)
    _quadrature(f, F, -2.0, 5.0)


def test_inverse_square_root_of_the_cosine() -> None:
    f = 1/sqrt(cos(x))
    F = _antiderivative(f)
    assert F == sqrt(2)*cos(x/2)*elliptic_f(asin(sqrt(2)*sin(x/2)), Rational(1, 2))/sqrt(cos(x/2)**2)
    _check(f, F)
    # Gradshteyn-Ryzhik 3.621.1 (mu = 1/2): gamma(1/4)**2/(2*sqrt(2*pi))
    value = _value(F, pi/2)
    assert value is not None
    with mpmath.workprec(120):
        assert abs(value - mpmath.gamma(mpmath.mpf(1)/4)**2/(2*mpmath.sqrt(2*mpmath.pi))) < mpmath.mpf(10)**-30


def test_square_root_of_the_cosine() -> None:
    f = sqrt(cos(x))
    F = _antiderivative(f)
    _check(f, F)
    # Gradshteyn-Ryzhik 3.621.1 (mu = 3/2): (2*pi)**(3/2)/gamma(1/4)**2
    value = _value(F, pi/2)
    assert value is not None
    with mpmath.workprec(120):
        assert abs(value - (2*mpmath.pi)**(mpmath.mpf(3)/2)/mpmath.gamma(mpmath.mpf(1)/4)**2) < mpmath.mpf(10)**-30
    _quadrature(f, F, 5.0, 7.0)


def test_square_root_of_the_hyperbolic_cosine() -> None:
    f = sqrt(cosh(x))
    F = _antiderivative(f)
    assert F == (2*sqrt(cosh(x))*tanh(x/2) - 2*elliptic_e(atan(sinh(x/2)), -1)
                 + 2*elliptic_f(atan(sinh(x/2)), -1))
    _check(f, F)
    _quadrature(f, F, -3.0, 2.0)


def test_complete_integrals() -> None:
    # F(pi/2) and E(pi/2) are K(m) and E(m)
    for m in (Rational(1, 3), Rational(-2), Rational(7, 8)):
        F = _antiderivative(1/sqrt(1 - m*sin(x)**2))
        G = _antiderivative(sqrt(1 - m*sin(x)**2))
        f_value, g_value = _value(F, pi/2), _value(G, pi/2)
        assert f_value is not None and g_value is not None
        with mpmath.workprec(120):
            assert abs(f_value - mpmath.ellipk(m.p/mpmath.mpf(m.q))) < mpmath.mpf(10)**-30
            assert abs(g_value - mpmath.ellipe(m.p/mpmath.mpf(m.q))) < mpmath.mpf(10)**-30


# ---------------------------------------------------------------------------
# Hermite's reduction on the curve
# ---------------------------------------------------------------------------

def test_sine_reduction_against_quadrature() -> None:
    cases: list[tuple[Expr, Rational]] = [
        (w**2, Rational(1, 2)), (w**3 + 1, Rational(-3)), (1/(w*(1 + w)), Rational(1, 2)),
        (1/(1 - w)**2, Rational(1, 3)), (1/(1 - Rational(1, 3)*w)**2, Rational(1, 3)),
        ((w + 2)/(w - 3)**3, Rational(2, 5)), (1/(1 + w + w**2), Rational(1, 2)), (1/(w**2 - 2), Rational(1, 4))]
    lower, upper = mpmath.mpf('0.4'), mpmath.mpf('0.9')
    for U, m in cases:
        reduction = sine_reduction(U, w, m)
        assert reduction is not None, U
        mm = mpmath.mpf(m.p)/m.q

        def at(e: Expr, point: mpmath.mpf) -> mpmath.mpc:
            found = numeric_value(e.subs(w, _exact(point)), 100)
            assert found is not None
            return mpmath.mpc(found)

        def total(t: mpmath.mpf) -> mpmath.mpc:
            assert reduction is not None
            s, c = mpmath.sin(t), mpmath.cos(t)
            value = (s*c*mpmath.sqrt(1 - mm*s**2)*at(reduction.algebraic, s**2)
                     + at(reduction.first, mpmath.mpf(0))*mpmath.ellipf(t, mm)
                     + at(reduction.second, mpmath.mpf(0))*mpmath.ellipe(t, mm))
            for coefficient, n in reduction.third:
                nn = numeric_value(n, 100)
                assert nn is not None
                value += at(coefficient, mpmath.mpf(0))*mpmath.ellippi(nn, t, mm)
            return mpmath.mpc(value)

        expected = mpmath.quad(lambda u: at(U, mpmath.sin(u)**2)/mpmath.sqrt(1 - mm*mpmath.sin(u)**2), [lower, upper])
        assert abs(total(upper) - total(lower) - expected) < 1e-14, (U, m, expected)


def test_sine_reduction_branch_points() -> None:
    # the poles at 0, 1 and 1/m go into the algebraic part: no characteristic 0, 1 or m
    reduction = sine_reduction(1/(w*(1 - w)*(1 - 2*w/3)**2), w, Rational(2, 3))
    assert reduction is not None and reduction.third == ()
    assert sine_reduction(1, w, 1) is None
    assert sine_reduction(1/(1 + w + w**3), w, Rational(1, 2)) is None


# ---------------------------------------------------------------------------
# The real forms
# ---------------------------------------------------------------------------

def test_reflected_region() -> None:
    # real around pi/2 + k*pi: t = t' + pi/2 and the reciprocal modulus
    f = 1/sqrt(3*sin(x)**2 - 1)
    F = _antiderivative(f)
    assert F.has(asin(sqrt(6)*cos(x)/2))
    _check(f, F)
    _quadrature(f, F, 1.0, 2.0)
    _quadrature(f, F, 4.0, 5.2)


def test_negative_radicand() -> None:
    f = 1/sqrt(-1 - sin(x)**2)
    F = _antiderivative(f)
    assert F == sqrt(sin(x)**2 + 1)*elliptic_f(x, -1)/sqrt(-sin(x)**2 - 1)
    _check(f, F, real_answer=False)


def test_characteristic_beyond_one() -> None:
    # Pi(2) through Pi(1/6) and a logarithm of a square: real and continuous on the real line off the poles
    f = 1/((1 - 2*sin(x)**2)*sqrt(1 - sin(x)**2/3))
    F = _antiderivative(f)
    assert F.has(elliptic_pi(Rational(1, 6), x, Rational(1, 3))) and not F.has(elliptic_pi(2, x, Rational(1, 3)))
    _check(f, F)
    _continuous(f, F, QUARTERS)
    _quadrature(f, F, 1.0, 2.0)
    # inside the region of the reciprocal modulus
    g = 1/((1 - 8*sin(x)**2)*sqrt(1 - 4*sin(x)**2))
    G = _antiderivative(g)
    _check(g, G)
    _quadrature(g, G, 3.2, 3.4)


def test_imaginary_modulus_kept() -> None:
    # m < 0: elliptic_f(x, m) is real and continuous on the real line
    f = 1/sqrt(1 + 3*sin(x)**2)
    F = _antiderivative(f)
    assert F == elliptic_f(x, -3)
    _check(f, F)
    _continuous(f, F, QUARTERS)


def test_complex_characteristics() -> None:
    f = 1/((1 + sin(x)**2 + sin(x)**4)*sqrt(1 - sin(x)**2/2))
    F = _antiderivative(f)
    _check(f, F)
    _continuous(f, F, QUARTERS)


# ---------------------------------------------------------------------------
# The substitutions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('f', [
    sqrt(5 - 4*cos(x)), 1/sqrt(2 + sin(x)), 1/sqrt(1 + cos(x)/2), cos(2*x)/sqrt(2 - cos(x)), sqrt(sin(x)),
    1/sqrt(1 - sin(2*x)/2), sqrt(1 - sin(3*x)**2/2), 1/sqrt(2 + sin(x) + cos(x)), 1/sqrt(1 + 3*cos(x) + 4*sin(x)),
    1/sqrt(sin(x) + cos(x))])
def test_half_angles_and_shifts(f: Expr) -> None:
    F = _antiderivative(f)
    _check(f, F)
    _continuous(f, F, QUARTERS)


@pytest.mark.parametrize('f', [
    1/sqrt(1 + sinh(x)**2/2), 1/sqrt(cosh(x)), sqrt(1 + 2*cosh(x)**2), cosh(x)**2/sqrt(1 + sinh(x)**2/2),
    sinh(x)**2/sqrt(cosh(x)), 1/sqrt(2*cosh(x) - 1)])
def test_hyperbolic(f: Expr) -> None:
    F = _antiderivative(f)
    _check(f, F)
    _quadrature(f, F, -1.5, 2.5)


@pytest.mark.parametrize('f', [
    1/(sin(x)**2*sqrt(1 - sin(x)**2/2)), 1/(cos(x)**2*sqrt(1 - sin(x)**2/2)), sqrt(1 - sin(x)**2/2)**3,
    1/sqrt(1 - sin(x)**2/2)**3, 1/((2 - sin(x)**2)**2*sqrt(1 - sin(x)**2/2)), 1/(sqrt(1 - sin(x)**2/2) + 1),
    sin(x)**4/sqrt(1 - 4*sin(x)**2), tan(x)*sqrt(1 - sin(x)**2/2), 1/((2 + sin(x))*sqrt(1 - sin(x)**2/2)),
    sin(x) + sqrt(1 - sin(x)**2/2)])
def test_rational_functions(f: Expr) -> None:
    F = _antiderivative(f)
    _check(f, F)


def test_elementary_parts() -> None:
    assert _antiderivative(sin(x)/sqrt(1 + cos(x)**2)) == -asinh(cos(x))
    f = cos(x)**3/sqrt(1 + sin(x)**2)
    _check(f, _antiderivative(f))
    assert _antiderivative(sin(2*x)/sqrt(1 + sin(x)**2)) == 2*sqrt(sin(x)**2 + 1)
    assert _antiderivative(sqrt(1 - sin(x)**2/2) + sin(x)) == elliptic_e(x, Rational(1, 2)) - cos(x)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def test_parameters() -> None:
    assert _antiderivative(1/sqrt(1 - k**2*sin(x)**2)) == elliptic_f(x, k**2)
    assert _antiderivative(sqrt(1 + k*sin(x)**2)) == elliptic_e(x, -k)
    assert _antiderivative(1/((1 + k*sin(x)**2)*sqrt(1 - sin(x)**2/2))) == elliptic_pi(-k, x, Rational(1, 2))
    samples: list[dict[Basic, Basic]] = [{a: Rational(1, 3), b: Rational(2, 5)}, {a: Rational(5, 2), b: Rational(-3, 7)},
                                         {a: Rational(-2), b: Rational(7, 3)}, {a: Rational(1, 2) + I/3, b: Rational(2)}]
    for f in (sqrt(a + b*sin(x)**2), sin(x)**2/sqrt(a - b*sin(x)**2), 1/sqrt(a + b*cos(x))):
        F = _antiderivative(f)
        for values in samples:
            # an antiderivative at every sample, not real everywhere it could be
            _check(f, F, values, real_answer=False, step=3)


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('f', [
    x*sqrt(1 - sin(x)**2/2),               # not a function of sin and cos alone
    exp(x)*sqrt(1 - sin(x)**2/2),
    sqrt(sinh(x)),                          # sinh(u) to the first power: a cubic under the root
    sqrt(1 + sin(x) + sin(x)**2),           # a quartic in tan(x/2)
    sqrt(1 - sin(x)**2),                    # cos(x)**2: no elliptic integral
    sqrt(sin(x)**2),
    sqrt(1 - sin(x)**2/2)*sqrt(sin(x)),     # two radicands
    1/((1 + sin(x)**2 + sin(x)**6)*sqrt(1 - sin(x)**2/2)),  # an irreducible cubic in sin(x)**2
    sin(x)**2])
def test_refused(f: Expr) -> None:
    assert trigonometric_elliptic_antiderivative(f, x) is None


def test_hook_check() -> None:
    # the answers pass the check of indefinite_integral
    from sympy_extras.integrals.indefinite import is_antiderivative
    f = 1/sqrt(1 - 4*sin(x)**2)
    assert is_antiderivative(_antiderivative(f), f, x) is True
