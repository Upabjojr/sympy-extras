"""Regression tests for the findings of sympy/sympy#31287 (bugs of
``sympy.integrals``) which this package had too, named by their number
there. The antiderivatives are differentiated and compared with the
integrand at points on both sides of the cuts; the definite integrals and
the transforms are compared with values of ``mpmath.quad``."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath
import pytest

from sympy_extras.core import E, EulerGamma, Expr, I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import to_complex
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.functions import (ChebyshevT, DiracDelta, Ei, Heaviside, Jacobi, Piecewise, abs_, atan,
                                    besselj, cos, cosh, erfc, exp, exp_polar, gamma, hyper, log, meijerg, sin, sqrt)
from sympy_extras.functions.elementary.exponential import ExpPolar
from sympy_extras.functions.special.error_functions import Expint
from sympy_extras.integrals.conditions import lower_parameters_defined
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.deltafunctions import deltaintegrate
from sympy_extras.integrals.heurisch import heurisch_cases
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.manualintegrate import manualintegrate
from sympy_extras.integrals.meijerint import (ConditionalExpr, meijer_antiderivative, meijerint_definite,
                                              meijerint_indefinite, meijerint_inversion)
from sympy_extras.integrals.risch.rationaltools import ratint
from sympy_extras.integrals.risch.rde import rischDE, weak_normalizer
from sympy_extras.integrals.risch.risch import risch_integrate
from sympy_extras.integrals.risch.tests.test_prde import DE_of, P

x, t, s, a, b, n, y = (Symbol(name) for name in 'xtsabny')
R = Rational
Point = dict[Basic, Basic]
Antiderivative = Callable[[Expr, Symbol], Optional[Expr]]

REAL: Sequence[Expr] = (R(-17, 7), Integer(-2), R(-3, 10), R(3, 10), Integer(1), R(9, 4))
COMPLEX: Sequence[Expr] = (R(3, 10) + R(9, 10) * I, -1 + I / 2)


def _at(e: Expr, point: Point) -> Expr:
    value = e.subs(point)
    assert isinstance(value, Expr)
    return value


def _check(f: Expr, F: Optional[Expr], values: Optional[Point] = None,
           points: Sequence[Expr] = (*REAL, *COMPLEX)) -> None:
    """``F' = f`` at the points where ``f`` is a number, at the values of
    the parameters."""
    assert F is not None and not F.has(Integral)
    at, compared = values or {}, 0
    f, dF = _at(f, at), _at(F, at).diff(x)
    for point in points:
        try:
            expected = to_complex(_at(f, {x: point}))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        found = to_complex(_at(dF, {x: point}))
        assert abs(found - expected) < 1e-8 * (1 + abs(expected)), (f, F, point, found, expected)
        compared += 1
    assert compared >= 2


def _close(e: Expr, expected: complex, tolerance: float = 1e-8) -> None:
    value = to_complex(e)
    assert abs(value - expected) < tolerance * (1 + abs(expected)), (e, value, expected)


def _found(pair: Optional[ConditionalExpr]) -> ConditionalExpr:
    assert pair is not None
    return pair


# ---------------------------------------------------------------------------
# manualintegrate

@pytest.mark.parametrize('f', [1 / sqrt(3 * sin(x)**2 - 1), sqrt(3 * sin(x)**2 - 1), 1 / sqrt(2 - 3 * sin(x)**2),
                               1 / sqrt(-1 - 3 * sin(x)**2)])
def test_M1_elliptic_with_negative_constant(f: Expr) -> None:
    _check(f, manualintegrate(f, x))


def test_M2_quadratic_radical_with_a_vanishing_constant() -> None:
    p, q = Symbol('p', real=True), Symbol('q', real=True)
    f = 1 / sqrt(p * x**2 + q)
    for values in ({p: R(3, 2), q: Integer(0)}, {p: R(3, 2), q: Integer(-1)}, {p: Integer(0), q: Integer(2)}):
        _check(f, manualintegrate(f, x), {k: v for k, v in values.items()}, REAL)


def test_M3_logarithm_of_a_reciprocal() -> None:
    for f in (log(1 / x) / x, log(1 / x)**2 / x, log(1 / x) / x**2):
        _check(f, manualintegrate(f, x))


def test_M4_chebyshev_of_order_minus_one() -> None:
    F = manualintegrate(ChebyshevT(n, x), x)
    for order in (-1, 1, 3):
        _check(ChebyshevT(n, x), F, {n: Integer(order)})


@pytest.mark.parametrize('f, value', [(x**2 / (a * x**2 + 1), 0), (x**3 / (a * x + 1), 0), (x * atan(a * x), 0),
                                      (x * Heaviside(a * x + 1), 0), (x**2 / ((a - 1) * x + 1), 1)])
def test_M8_vanishing_leading_coefficient(f: Expr, value: int) -> None:
    F = manualintegrate(f, x)
    _check(f, F, {a: Integer(value)}, REAL)
    _check(f, F, {a: Integer(3)}, (R(3, 10), Integer(1), R(9, 4)))


def test_M9_jacobi_with_a_vanishing_sum() -> None:
    f = Jacobi(n, a, -n - a, x)
    for order in (1, 2, 3):
        _check(f, manualintegrate(f, x), {n: Integer(order), a: R(1, 3)})


# ---------------------------------------------------------------------------
# Meijer G-functions

def test_I1_meijer_antiderivative_left_of_a_negative_point() -> None:
    c = Symbol('c', negative=True)
    f = exp(-(x - c)**2)
    F = meijer_antiderivative(f, x)
    if F is not None:
        _check(f, F, {c: Integer(-1)}, REAL)
    g = 1 / sqrt(x - c)
    pair = meijerint_indefinite(g, x)
    if pair is not None:
        _check(g, pair[0], {c: Integer(-1)}, (R(-1, 2), R(1, 2), Integer(2)))


def test_G1_powers_of_a_radical_need_a_positive_shift() -> None:
    from sympy_extras.integrals.meijerint import rewrite_single
    c = Symbol('c', real=True)
    pair = rewrite_single((sqrt(x + c**2) - c)**R(1, 3), x)
    if pair is not None:
        assert isinstance(pair[1].subs(c, -2), BooleanFalse)


def test_G3_exponential_integral_of_a_negative_multiple() -> None:
    xp = Symbol('x', positive=True)
    for f in (Ei(-xp), Ei(-xp / 2) / sqrt(xp), xp**2 * Ei(-7 * xp / 5), Ei(xp)):
        value, condition = _found(meijerint_indefinite(f, xp))
        assert isinstance(condition, BooleanTrue)
        _check(f.subs(xp, x), value.subs(xp, x), points=(R(3, 10), Integer(1), R(9, 4)))
    # x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x) has the derivative Ei(-x) + I*pi
    # for x < 0, -2*sqrt(x)*expint(1, x/2) + 2*sqrt(2*pi)*erfc(sqrt(x/2)) for Ei(-x/2)/sqrt(x) misses by 2.22 at
    # x = -2 and by 0.88 + 1.08*I at 1 + 5*I: they were refused for an x not known positive; they are now
    # written with the principal Ei of the integrand (task MH), x*Ei(-x) + exp(-x), right everywhere
    for f in (Ei(-x), x**2 * Ei(-7 * x / 5), Ei(-x / 2) / sqrt(x)):
        value, condition = _found(meijerint_indefinite(f, x))
        assert not value.has(ExpPolar, Expint)
        _check(f, value)
    xr = Symbol('x', real=True)
    for f in (Ei(-xr / 2) / sqrt(xr), Ei(x)):
        value, condition = _found(meijerint_indefinite(f, xr if f.has(xr) else x))
        _check(f.subs(xr, x), value.subs(xr, x), points=(R(3, 10), Integer(1), R(9, 4)))
    # expint(1, x/2) is -Ei(-x/2) on the real line only: the antiderivative of Ei(-x/2)/sqrt(x)
    # had the derivative Ei(-x/2)/sqrt(x) + I*pi/sqrt(x) above it (- below), and was refused for a complex x
    # (open bugs, group A); with Ei it is right off the line too
    value, condition = _found(meijerint_indefinite(Ei(-x / 2) / sqrt(x), x))
    assert value == 2 * sqrt(x) * Ei(-x / 2) + 2 * sqrt(2) * sqrt(pi) * erfc(sqrt(2) * sqrt(x) / 2)
    value, condition = _found(meijerint_definite(exp(-x**2) * Ei(-x), x, Integer(0), oo))
    assert isinstance(condition, BooleanTrue)
    # mpmath.quad(lambda x: exp(-x**2)*ei(-x), [0, inf])
    _close(value, -0.769941518677365)


def test_table_entries_of_an_absolute_value() -> None:
    # Abs(b - p*x)**(-a) and log(Abs(p*x - a)) hold for p*b > 0 alone
    for f in (abs_(x + 3)**R(-1, 3), log(abs_(x + 3)), log(abs_(2 * I * x - 3))):
        assert meijerint_indefinite(f, x) is None
    _close(definite_integral(exp(-x) * abs_(x + 3)**R(-1, 3), (x, 0, oo)), 0.6369724769)
    _close(definite_integral(exp(-x) * log(abs_(x + 3)), (x, 0, oo)), 1.360696029)


def test_G4_condition_of_the_hyperbolic_cosine() -> None:
    value, condition = _found(meijerint_definite(exp(-s * x) * cosh(x), x, Integer(0), oo))
    assert isinstance(condition.subs(s, -2), BooleanFalse)
    assert isinstance(condition.subs(s, 2), BooleanTrue)
    _close(_at(value, {s: Integer(2)}), 2 / 3)


def test_G5_exponential_with_a_negative_parameter() -> None:
    k = Symbol('k', negative=True)
    f = exp(-2 * I * pi * k * x) / (x**2 + 1)
    value, condition = _found(meijerint_definite(f, x, -oo, oo))
    assert not isinstance(condition, BooleanFalse)
    # pi*exp(-2*pi*|k|)
    _close(_at(value, {k: R(-7, 10)}), float(mpmath.pi * mpmath.exp(-mpmath.pi * 7 / 5)))


def test_G6_antecedents_with_more_upper_parameters() -> None:
    assert meijerint_definite(meijerg([R(1, 2)], [], [], [], x), x, Integer(0), oo) is None


def test_G9_bessel_function_of_a_negative_integer_order() -> None:
    p, q, r = Symbol('p', positive=True), Symbol('q', positive=True), Symbol('r', real=True)
    f = x**r * exp(-p * x) * besselj(n, q * x)
    value = definite_integral(f, (x, 0, oo))
    at: Point = {p: Integer(1), q: R(1, 2), r: R(5, 2)}
    # the value was 0 at n = -2; mpmath.quad gives 0.841726236951531, that of n = 2
    _close(_at(value, {**at, n: Integer(-2)}), 0.841726236951531)
    _close(_at(value, {**at, n: Integer(2)}), 0.841726236951531)
    _close(_at(value, {**at, r: R(1, 2), n: R(1, 3)}), 0.534115560395521)
    pair = meijerint_definite(f, x, Integer(0), oo)
    if pair is not None and isinstance(pair[1].subs({**at, n: Integer(-2)}), BooleanTrue):
        # J(-n) = (-1)**n*J(n): the value holds at n = -2 and n = -3 too
        _close(pair[0].subs({**at, n: Integer(-2)}), 0.841726236951531)
        _close(pair[0].subs({**at, n: Integer(-3)}), -0.379575730543851)


def test_G9_conditions_are_on_the_parameters_of_the_value() -> None:
    assert lower_parameters_defined(hyper([1], [R(1, 2)], x)) == []
    assert len(lower_parameters_defined(hyper([1], [n + 1], x) / gamma(n + 1))) == 1
    alpha = Symbol('alpha')
    bound = hyper([1], [alpha + 1], x).diff(alpha).subs(alpha, 0)
    assert isinstance(bound, Expr) and lower_parameters_defined(bound) == []


def test_inversion_with_the_logarithm_of_a_polar_number() -> None:
    # log(7/10*exp_polar(I*pi)) was I*pi + log(-7*exp_polar(I*pi)/10), 2*I*pi too much in this transform
    assert log(2 * exp_polar(I * pi)) == log(2) + I * pi
    value, _ = _found(meijerint_inversion(log(1 + 1 / s) / s, s, t))
    # EulerGamma + log(t) - Ei(-t)
    for point in (R(7, 10), R(5, 2)):
        _close(_at(value, {t: point}), to_complex(EulerGamma + log(point) - Ei(-point)))


# ---------------------------------------------------------------------------
# series of integrals, integrals of deltas

@pytest.mark.parametrize('integral', [
    Integral(exp(t), t, x, 1), Integral(cos(t), t, x, 1), Integral(cos(t), t, 1, x), Integral(exp(t) / t, t, x, 1),
    Integral(exp(-t), t, x, oo), Integral(cos(t), t, 1, x + 1), Integral(exp(t), t, x, x**2),
    Integral(exp(t), t, 0, x**2), Integral(1 / t**2, t, x, 1), Integral(exp(-x * t), t, 0, x)])
def test_I7_series_of_an_integral(integral: Integral) -> None:
    point: Point = {x: R(1, 20)}
    _close(_at(integral.series(x, 0, 4).removeO(), point), to_complex(_at(integral, point)), 1e-5)


def test_I7_constant_and_leading_terms() -> None:
    assert (Integral(exp(t), t, x, 1).series(x, 0, 3).removeO() - (-1 + E - x - x**2 / 2)).expand() == 0
    assert Integral(sin(t), t, 0, x).as_leading_term(x) == x**2 / 2
    assert Integral(cos(t), t, 0, x).as_leading_term(x) == x
    assert Integral(1 / t**2, t, x, 1).as_leading_term(x) == 1 / x


@pytest.mark.parametrize('power, slope, constant, order', [
    (1, 2, -1, 1), (2, -2, 2, 1), (3, -3, 2, 2), (2, 1, -1, 0), (4, -2, 1, 0), (4, 2, 3, 3)])
def test_I9_derivative_of_a_delta_with_a_slope(power: int, slope: int, constant: int, order: int) -> None:
    f = x**power * DiracDelta(slope * x + constant, order)
    F = deltaintegrate(f, x)
    assert F is not None
    # (-1)**n f^(n)(p)/(c**n*|c|)
    derivative = (x**power).diff((x, order)) if order else x**power
    expected = (-1)**order * _at(derivative, {x: R(-constant, slope)}) / (Integer(slope)**order * abs(slope))
    assert _at(F, {x: Integer(50)}) - _at(F, {x: Integer(-50)}) == expected


def test_I9_every_term_of_the_parts() -> None:
    assert deltaintegrate(x * DiracDelta(x, 2), x) == -2 * DiracDelta(x)
    assert deltaintegrate(y * DiracDelta(x, 1), x) == y * DiracDelta(x)
    assert deltaintegrate(sin(x) * DiracDelta(x, 3), x) == Heaviside(x) - 3 * DiracDelta(x, 1)


# ---------------------------------------------------------------------------
# Risch

def test_R5_restart_of_the_exponential_part() -> None:
    f = x**x * exp(x) * exp(x / 2 + 1)
    found = risch_integrate(f, x)
    assert found.free_symbols == {x}
    g = f.diff(x)
    _check(g, risch_integrate(g, x), points=(R(3, 10), R(9, 4), R(3, 10) + R(5, 2) * I))


def test_R6_weak_normalizer() -> None:
    DE = DE_of([P(1, x)])
    assert weak_normalizer(P(2, x), P(x, x), DE)[0] == P(x**2, x)
    # f = 1 + 1/(x*(2*x - 1)**2), residue 1 at 0, in two representations; y = 1/x solves Dy + f*y = g
    f = 1 + 1 / (x * (2 * x - 1)**2)
    g_num, g_den = ((1 / x).diff(x) + f / x).together().as_numer_denom()
    for c in (1, 4):
        fa, fd = P((4 * x**3 - 4 * x**2 + x + 1) / c, x), P((4 * x**3 - 4 * x**2 + x) / c, x)
        assert weak_normalizer(fa, fd, DE)[0] == P(x, x)
        ya, yd = rischDE(fa, fd, P(g_num.expand(), x), P(g_den.expand(), x), DE)
        assert (ya.as_expr() / yd.as_expr() * x).cancel() == 1


# ---------------------------------------------------------------------------
# cases of the parameters

@pytest.mark.parametrize('f, values', [
    (exp(x) * exp(x * sin(a)), [7 * pi / 2, -pi / 2, Integer(1)]),
    (sin(x * sin(a)) * cos(x), [5 * pi / 2, -pi / 2, Integer(1)]),
    (exp(x) * exp(x * (a + sin(a) - 1)), [Integer(0), Integer(1)]),
    (cos(x * cos(a)), [3 * pi / 2, Integer(1)]),
    (1 / (1 + x * sin(a)), [Integer(0), Integer(1)])])
@pytest.mark.parametrize('method', [heurisch_cases, indefinite_integral])
def test_H1_zeros_of_a_function_of_the_parameter(f: Expr, values: list[Expr], method: Antiderivative) -> None:
    F = method(f, x)
    for value in values:
        _check(f, F, {a: value}, (R(3, 10), R(9, 4), R(3, 10) + I / 2))


def test_H2_zeros_which_are_no_elementary_numbers() -> None:
    F = indefinite_integral(exp(x) * exp(x * (a + log(a))), x)
    assert isinstance(F, Piecewise) and any(pair.expr == x for pair in F.args)


def test_H1_definite_integrals() -> None:
    value = definite_integral(exp(x * sin(a)), (x, 0, 1))
    assert _at(value, {a: pi}) == 1
    _close(_at(value, {a: Integer(1)}), 1.568416319)
    assert _at(definite_integral(cos(x * cos(a)), (x, 0, 2)), {a: pi / 2}) == 2


@pytest.mark.parametrize('f, values', [
    (1 / ((x - a) * (x - 1) * (x + 2)), {a: Integer(4)}), (1 / ((x - a) * (x**2 + 1)), {a: Integer(0)}),
    (1 / ((x - 2 * a) * (x**2 - 2)), {a: Integer(0)}), ((x + 1) / ((x**2 + a) * (x - b)), {a: Integer(2), b: Integer(0)})])
def test_H3_no_spurious_poles(f: Expr, values: Point) -> None:
    _check(f, ratint(f, x), values)


def test_H3_lowest_terms() -> None:
    F = ratint(1 / ((x - a) * (x - 1) * (x + 2)), x)
    assert str(F) == 'log(x + 2)/(3*(a + 2)) - log(x - 1)/(3*(a - 1)) + log(-a + x)/((a - 1)*(a + 2))'
