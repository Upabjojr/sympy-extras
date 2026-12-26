"""Regression tests of the open bugs of group B (integrals without an
answer, one slow integral; 2026-12 list): each names the SymPy issue or
the audit item and checks the value independently (mpmath's quadrature,
differentiation), not its printed form."""
from __future__ import annotations

import random
import time

import mpmath

from sympy_extras.core import E, I, Integer, Rational, Symbol, Float, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Abs, asin, cos, exp, log
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions.special.delta_functions import DiracDelta
from sympy_extras.integrals import definite as D
from sympy_extras.integrals.conditions import sample_values
from sympy_extras.integrals.definite import definite_integral, set_integral, verify_numerically
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.integrals.manualintegrate import manualintegrate
from sympy_extras.sets import FiniteSet, Interval, Reals, Union

x = Symbol('x')
z = Symbol('z')
t = Symbol('t')


def _number(value: Expr, values: dict[Symbol, Expr] = {}) -> complex:
    found = numeric_value(value.subs(list(values.items())) if values else value, 120)
    assert found is not None, value
    return complex(found)


def test_sympy_31029_logarithmic_substitution() -> None:
    f = 1/(x*sqrt(1 - log(x)**2))
    F = manualintegrate(f, x)
    assert F == asin(log(x))
    assert definite_integral(f, (x, 1, E)) == pi/2


def test_sympy_30869_a_rational_coefficient_made_a_parameter() -> None:
    f = log((1 + cos(x)/2)/(1 - cos(x)/2))/cos(x)
    value = definite_integral(f, (x, 0, pi))
    assert value == pi**2/3
    with mpmath.workdps(30):
        g = lambda u: mpmath.log((1 + mpmath.cos(u)/2)/(1 - mpmath.cos(u)/2))/mpmath.cos(u)
        assert abs(mpmath.quad(g, [0, mpmath.pi/2, mpmath.pi]) - mpmath.pi**2/3) < mpmath.mpf(10)**-25


def test_sympy_30869_whole_shorter_periods() -> None:
    # the derivative in the parameter: over (0, pi), half the period 2*pi
    p = Symbol('p', positive=True)
    assert definite_integral(1/(1 - p**2*cos(x)**2), (x, 0, pi), [p < 1]) == pi/sqrt(1 - p**2)


def test_sympy_30448_trigonometric_over_a_linear_denominator() -> None:
    a, b = Symbol('a'), Symbol('b')
    f = (exp(I*x) + exp(-I*x) + 1)/(a + b*x)
    value = definite_integral(f, (x, 0, 2*pi))
    assert isinstance(value, Piecewise)
    # b = 0, the value of the issue, and the removable singularities at
    # x = 2*pi/3 and 4*pi/3 (2*cos(x) + 1 = 0)
    checks: list[tuple[Expr, Expr, complex, complex]] = [
        (Integer(1), Integer(0), 1, 0), (Integer(1), Integer(1), 1, 1), (1 + I, Integer(2), 1 + 1j, 2),
        (Integer(-10), Integer(1), -10, 1), (Integer(3), -Rational(1, 5), 3, -0.2), (2*I, Integer(-1), 2j, -1),
        (-1 + I/2, Integer(1), -1 + 0.5j, 1), (-2*pi/3, Integer(1), complex(-2*mpmath.pi/3), 1),
        (-8*pi/3, Integer(2), complex(-8*mpmath.pi/3), 2)]
    for a_value, b_value, a_number, b_number in checks:
        here = value.subs([(a, a_value), (b, b_value)])
        assert not is_unevaluated(here), (a_value, b_value)
        expected = mpmath.quad(lambda u: (2*mpmath.cos(u) + 1)/(a_number + b_number*u),
                               [0, 2*mpmath.pi/3, 4*mpmath.pi/3, 2*mpmath.pi])
        assert abs(_number(here) - complex(expected)) < 1e-10, (a_value, b_value)
    # the integral diverges where the pole -a/b is in the range: no value
    assert is_unevaluated(value.subs([(a, Integer(-2)), (b, Integer(1))]))


def test_sympy_31320_finite_sum_of_delta_functions() -> None:
    y = Symbol('y')
    assert definite_integral(Sum(DiracDelta(x - y), (y, 1, 3))/2, (x, 0, 5)) == Rational(3, 2)
    assert definite_integral(Sum(DiracDelta(x - y), (y, 1, 3)), (x, 0, 5)) == 3


def test_sympy_22487_cosines_of_x_and_x_squared() -> None:
    f = (cos(x**2) - cos(x))/x**2
    expected = mpmath.pi - mpmath.sqrt(2*mpmath.pi)
    assert abs(_number(definite_integral(f, (x, -oo, oo))) - complex(expected)) < 1e-12
    assert abs(_number(definite_integral(f, (x, 0, oo))) - complex(expected/2)) < 1e-12
    # the quadrature which checks the value: the chirp cos(x**2) in u = x**2
    found = D._quadrature(f, x, Integer(0), oo)
    assert found is not None and abs(found - complex(expected/2)) < 1e-8


def test_sympy_6416_selberg_integral_at_beta_zero() -> None:
    for t1, t2, t3 in ((Symbol('t1', real=True), Symbol('t2', real=True), Symbol('t3', real=True)),
                       (Symbol('t1'), Symbol('t2'), Symbol('t3'))):
        f = Abs((t1 - t2)*(t1 - t3)*(t2 - t3))
        assert f.integrate((t1, 0, 1), (t2, 0, 1), (t3, 0, 1)) == Rational(1, 30)
        inner = definite_integral(f, (t1, 0, 1))
        for u, v in ((Rational(1, 5), Rational(4, 5)), (Rational(7, 8), Rational(3, 4)),
                     (Rational(-1, 2), Rational(1, 3)), (Integer(2), Rational(-1, 3))):
            expected = abs(float(u - v))*mpmath.quad(lambda s: abs((s - float(u))*(s - float(v))),
                                                      sorted({0, 1} | {float(w) for w in (u, v) if 0 < w < 1}))
            assert abs(_number(inner, {t2: u, t3: v}) - complex(expected)) < 1e-12, (u, v)


def test_sympy_6416_samples_at_distinct_values() -> None:
    # the old value of the order t2 > t3 for the whole square, confirmed at
    # samples with t2 = t3, where every order gives 0
    t1, t2, t3 = Symbol('t1', real=True), Symbol('t2', real=True), Symbol('t3', real=True)
    f = Abs((t1 - t2)*(t1 - t3)*(t2 - t3))
    wrong = (t2 - t3)*(6*t2*t3 - 3*t2 - 3*t3 + 2)/6
    square = (t2 > 0) & (t3 > 0) & (t2 < 1) & (t3 < 1)
    assert verify_numerically(wrong, f, t1, Integer(0), Integer(1), [square], samples=3, inside=[t2, t3]) is False
    rng = random.Random(5)
    points = [sample_values([t2, t3], [square], rng) for _ in range(6)]
    assert sum(1 for p in points if p is not None and p[t2] != p[t3]) >= 4


def test_sympy_9189_union_of_intervals() -> None:
    assert set_integral(Integer(1), x, Union(Interval(1, 2), Interval(3, 5))) == 3
    assert set_integral(x, x, Union(Interval(0, 2), Interval(1, 3))) == Rational(9, 2)
    assert set_integral(exp(-x**2), x, Reals) == sqrt(pi)
    assert set_integral(x**2, x, Union(Interval(-1, 0), FiniteSet(5), Interval(2, 3))) == Rational(20, 3)


def test_sympy_14637_decimals_quickly() -> None:
    v = Symbol('v')
    f = Float('9.06603243541811e-6')*v**2*exp(-Float('2.26650810885453e-6')*v**2)
    started = time.time()
    value = definite_integral(f, (v, Float('10360.5809078537'), oo))
    assert time.time() - started < 60
    with mpmath.workdps(60):
        a, b, c = mpmath.mpf('9.06603243541811e-6'), mpmath.mpf('2.26650810885453e-6'), mpmath.mpf('10360.5809078537')
        exact = a*(c*mpmath.exp(-b*c**2)/(2*b) + mpmath.sqrt(mpmath.pi)*mpmath.erfc(mpmath.sqrt(b)*c)/(4*b**1.5))
        assert abs(_number(value) - complex(exact)) < 1e-12*float(exact)


def test_audit_w5_branch_cuts_of_nested_powers() -> None:
    with mpmath.workdps(30):
        cuts = sorted({0, 1} | {mpmath.exp(-(4*k + 2)*mpmath.pi) for k in range(12)})
        expected = mpmath.quad(lambda u: mpmath.power(mpmath.power(u, 0.5j), 1j), cuts)
    assert abs(_number(definite_integral((z**(I/2))**I, (z, 0, 1))) - complex(expected)) < 1e-12
    e = mpmath.exp
    expected = -(-2*e(2*mpmath.pi) + 2 + 4*mpmath.pi*e(mpmath.pi))/(1 - e(2*mpmath.pi))
    assert abs(_number(definite_integral(log(z**I)**2, (z, 0, 1))) - complex(expected)) < 1e-12
    assert abs(_number(definite_integral(log(z)/z**2, (z, -I, -1))) - complex(1 + mpmath.pi/2 - 1j*mpmath.pi + 1j)) \
        < 1e-12


def test_jumps_on_the_cut_of_an_exponential_power() -> None:
    # exp(I*t)**I is exp(-t) only for -pi < t <= pi: the values were 1 -
    # exp(-4*pi) and 2 - 2*exp(-2*pi), wrong
    expected = complex(2*mpmath.exp(mpmath.pi) - 2*mpmath.exp(-mpmath.pi))
    assert abs(_number(definite_integral(exp(I*t)**I, (t, 0, 4*pi))) - expected) < 1e-12
    assert abs(_number(definite_integral(exp(-I*t/2)**I, (t, 0, 4*pi))) - expected) < 1e-12
    quad = mpmath.quad(lambda u: mpmath.power(mpmath.exp(-0.5j*u), 1j)*mpmath.exp(-u), [0, 2*mpmath.pi, 4*mpmath.pi])
    assert abs(_number(definite_integral(exp(-I*t/2)**I*exp(-t), (t, 0, 4*pi))) - complex(quad)) < 1e-12
    assert definite_integral(log(exp(I*t))**2, (t, 0, 4*pi)) == -4*pi**3/3


def _check_antiderivative(f: Expr, F: Expr, parameters: list[tuple[Symbol, ...]],
                          values: list[tuple[Expr, ...]]) -> None:
    """``F' = f`` at real, negative and complex points for each parameter
    value, the special ones included."""
    assert not is_unevaluated(F), F
    points = [Rational(1, 3), Integer(-3), 1 + 2*I, -1 - I/2, 3*I]
    checked = 0
    for value in values:
        rule = list(zip(parameters[0], value))
        here, integrand = F.subs(rule), f.subs(rule)
        derivative = here.diff(x)
        for point in points:
            found = numeric_value(derivative.subs(x, point), 60)
            expected = numeric_value(integrand.subs(x, point), 60)
            if expected is None:
                continue
            assert found is not None, (value, point)
            assert abs(complex(found) - complex(expected)) < 1e-12*max(1, abs(complex(expected))), (value, point)
            checked += 1
    assert checked > 3*len(values)


def test_sympy_30441_binomial_differentials() -> None:
    a, b = Symbol('a'), Symbol('b')
    values: list[tuple[Expr, ...]] = [(Integer(2), Integer(3)), (Integer(-2), Integer(3)), (Integer(0), Integer(3)),
                                      (1 + I, Integer(-2)), (Integer(2), Integer(0)), (Rational(1, 3), I)]
    for f in (1/(x*(a + b*x**2)**Rational(3, 2)), x**3*(a + b*x**2)**Rational(1, 3),
              1/(x*sqrt(a + b*x**3)), x**5*(a + b*x**3)**Rational(2, 3)):
        _check_antiderivative(f, manualintegrate(f, x), [(a, b)], values)


def test_sympy_30441_partial_fractions_undefined_at_a_parameter() -> None:
    # 1/(x**2*(x**2 - a)) = 1/(a*(x**2 - a)) - 1/(a*x**2) except at a = 0
    a = Symbol('a')
    f = 1/(x**2*(x**2 - a))
    F = manualintegrate(f, x)
    assert F.subs(a, 0) == -1/(3*x**3)
    _check_antiderivative(f, F, [(a,)], [(Integer(2),), (Integer(-3),), (I,)])


def test_sympy_30438_root_of_a_linear_fraction() -> None:
    a, b, c, d = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('d')
    f = sqrt((a*x + b)/(c*x + d))
    values: list[tuple[Expr, ...]] = [
        (Integer(2), Integer(3), Integer(5), Integer(7)), (Integer(-2), Integer(3), Integer(1), Integer(1)),
        (Integer(0), Integer(3), Integer(1), Integer(2)), (1 + I, Integer(-2), I, Integer(3)),
        # a*d = b*c: a constant; c = 0: a square root of a linear function
        (Integer(2), Integer(1), Integer(4), Integer(2)), (Integer(3), Integer(0), Integer(0), Integer(2)),
        (Integer(1), Integer(2), Integer(0), Integer(-1)), (Integer(2), Integer(-1), Integer(1), Integer(0))]
    _check_antiderivative(f, manualintegrate(f, x), [(a, b, c, d)], values)
    g = x*sqrt((x + a)/(x + b))
    _check_antiderivative(g, manualintegrate(g, x), [(a, b)], [(Integer(1), Integer(3)), (I, Integer(-2))])


def test_reciprocal_powers_of_a_quadratic() -> None:
    a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
    f = (c*x**2 + b*x + a)**-3
    values: list[tuple[Expr, ...]] = [
        (Integer(2), Integer(3), Integer(5)), (Integer(1), Integer(2), Integer(1)),
        (Integer(3), Integer(0), Integer(0)), (Integer(1), Integer(2), Integer(0)), (1 + I, Integer(-2), I)]
    _check_antiderivative(f, manualintegrate(f, x), [(a, b, c)], values)
