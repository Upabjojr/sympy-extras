"""Regression tests of SymPy's open "Wrong Result" issues on integration
(group B of the 2026-12 audit): each names the SymPy issue and checks the
value numerically, not its printed form."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, Float, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import DiracDelta, Si, exp, log, sin
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral, is_antiderivative
from sympy_extras.integrals.integral import Integral, is_unevaluated
from sympy_extras.integrals.meijerint import meijerint_indefinite
from sympy_extras._numeric import reliable_value

x = Symbol('x')
x0 = Symbol('x0')
v = Symbol('v')


def _close(value: Expr, expected: complex, tolerance: float = 1e-12) -> bool:
    z = numeric_value(value, 80)
    return z is not None and abs(complex(z) - expected) <= tolerance * max(1.0, abs(expected))


def _vanishes(difference: Expr, values: dict[Symbol, Expr]) -> bool:
    residual = reliable_value(difference, 20, values)
    if residual is None:
        return False
    z = numeric_value(residual, 60)
    return z is not None and abs(complex(z)) < 1e-15


def test_sympy_4706_evalf_with_a_removable_singularity() -> None:
    # Integral(sin(x)/x, (x, -1, 1)).evalf() was left unevaluated: the
    # tanh-sinh rule evaluates the integrand at the centre 0, where it is 0/0
    value = Integral(sin(x)/x, x, -1, 1).evalf(30)
    z = numeric_value(value, 120)
    assert z is not None
    with mpmath.workdps(40):
        assert abs(z - 2*mpmath.quad(lambda t: mpmath.sin(t)/t, [0, 1])) < mpmath.mpf(10)**-28
    assert definite_integral(sin(x)/x, (x, -1, 0)) == Si(1)
    assert definite_integral(sin(x)/x, (x, 0, -1)) == -Si(1)


def test_sympy_4706_meijerint_indefinite_of_a_negative_variable() -> None:
    # the antiderivative of sin(d)/d for a negative d was -Si(d), whose
    # derivative is -sin(d)/d (SymPy's root cause of the issue)
    d = Symbol('d', negative=True)
    for f in (sin(d)/d, sin(3*d)/d, sqrt(-d)*exp(d), sin(d)/sqrt(-d), d*sin(d)):
        found = meijerint_indefinite(f, d)
        assert found is not None, f
        for point in (Rational(-3, 2), Rational(-1, 3), Integer(-5)):
            assert _vanishes(found[0].diff(d) - f, {d: point}), (f, point)


def test_sympy_17546_quadrature_of_a_delta_function() -> None:
    # Integral(x**3*DiracDelta(x - 2), (x, 0, 3)).evalf() was 0.0: the
    # quadrature never sees the delta; it is left unevaluated, doit gives 8
    integral = Integral(x**3*DiracDelta(x - 2), x, 0, 3)
    assert isinstance(integral.evalf(), Integral)
    assert integral.doit() == 8


def test_sympy_14637_integral_with_decimals() -> None:
    # v**2*exp(-1.0*v**2) over (10, oo) was 1.86e-43 - 2.16e-14*sqrt(pi),
    # about -3.8e-14, for 1.869e-43: the decimals cancelled in the closed form
    value = definite_integral(v**2*exp(Float(-1.0)*v**2), (v, 10, oo))
    with mpmath.workdps(40):
        expected = 5*mpmath.exp(-100) + mpmath.sqrt(mpmath.pi)*mpmath.erfc(10)/4
    z = numeric_value(value, 80)
    assert z is not None and abs(z - expected) < expected * mpmath.mpf(10)**-13


def test_sympy_23494_decimal_exponent() -> None:
    # (1 - x**2)**0.5/(4*x) over (1/sqrt(2), 1) was left unevaluated (SymPy
    # gives the value with the wrong sign); with 1/2 it is
    # -sqrt(2)/8 + log(1 + sqrt(2))/4
    value = definite_integral((1 - x**2)**Float(0.5)/(4*x), (x, 1/sqrt(2), 1))
    assert isinstance(value, Float) and _close(value, 0.0435667014582489)
    exact = definite_integral((1 - x**2)**Rational(1, 2)/(4*x), (x, 1/sqrt(2), 1))
    assert _close(exact - (-sqrt(2)/8 + log(1 + sqrt(2))/4), 0.0)


def test_sympy_12626_parameter_of_either_sign() -> None:
    # the integral of exp(-(x - x0)**2)/sqrt(x) over (0, oo) was the value
    # for x0 > 0 for every x0, complex for x0 < 0
    value = definite_integral(exp(-(x - x0)**2)/sqrt(x), (x, 0, oo))
    for point in (Integer(1), Integer(-1), Rational(1, 3), Rational(-5, 2), Integer(0)):
        with mpmath.workdps(30):
            p = float(point)
            expected = mpmath.quad(lambda t: mpmath.exp(-(t - p)**2)/mpmath.sqrt(t), [0, 1, 10, mpmath.inf])
        assert _close(value.subs(x0, point), complex(expected), 1e-10), point
    assert isinstance(value, Piecewise)


def test_sympy_13280_power_of_an_exponential() -> None:
    # the antiderivative of x*exp(x)**x was exp(x**2)/2, whose derivative is
    # x*exp(x**2), not x*exp(x)**x for |im(x)| > pi (3126.7 + 7878.0*I off
    # at x = -1 + 5*I): left unevaluated for a complex x
    from sympy_extras.core.power import Pow
    f = x*Pow(exp(x), x)
    assert is_antiderivative(exp(x**2)/2, f, x) is False
    assert is_unevaluated(indefinite_integral(f, x))
    # right for a real x
    r = Symbol('r', real=True)
    assert indefinite_integral(r*Pow(exp(r), r), r) == exp(r**2)/2
    # log(exp(x)) keeps its right antiderivative
    F = indefinite_integral(log(exp(x)), x)
    for point in (Rational(1, 2) + 4*I, Rational(-3, 2) + 5*I):
        assert _vanishes(F.diff(x) - log(exp(x)), {x: point})


def test_sympy_18060_and_30319_meijerint_indefinite_for_negative_x() -> None:
    # SymPy's antiderivatives, Piecewise((I*acosh(1/x), 1/Abs(x**2) > 1),
    # (-asin(1/x), True)) for 1/(x*sqrt(x**2 - 1)) among them, are wrong
    # for x < -1: the port returns no antiderivative rather than those
    for f in (1/(x*sqrt(x**2 - 1)), 1/(x*sqrt(x**2 - 2)), sqrt(x**2 - 1)/x):
        found = meijerint_indefinite(f, x)
        if found is None:
            continue
        for point in (Rational(-333, 64), Rational(-3, 2), Rational(3, 2)):
            assert _vanishes(found[0].diff(x) - f, {x: point}), (f, point)
    # the antiderivative of the package is right on both sides
    F = indefinite_integral(1/(x*sqrt(x**2 - 1)), x)
    for point in (Rational(-333, 64), Rational(-3, 2), Rational(3, 2), Rational(333, 64)):
        assert _vanishes(F.diff(x) - 1/(x*sqrt(x**2 - 1)), {x: point})
    assert definite_integral(1/x/sqrt(x*x - 1), (x, -oo, -2)) == -pi/6
