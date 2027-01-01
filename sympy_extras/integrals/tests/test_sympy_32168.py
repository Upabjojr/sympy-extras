"""Regression tests of sympy/sympy#32168 (numerical evaluation), group B:
the quadrature of ``Integral.evalf``. Each value is compared with a closed
form evaluated by mpmath at 50 digits, never through the code tested."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Abs, Heaviside, cos, exp, floor, gamma, log
from sympy_extras.integrals._evalf import _agree
from sympy_extras.integrals.integral import Integral

x = Symbol('x')
y = Symbol('y')


def _relative_error(value: Expr, expected: mpmath.mpc) -> mpmath.mpf:
    """The relative error of a float of the core against ``expected``."""
    assert value.is_Number, value
    with working_digits(50):
        z = numeric_value(value, 200)
        assert z is not None
        return abs(z - expected) / abs(expected)


def test_sympy_32168_EB1_small_values_have_the_digits_given() -> None:
    # mpmath's quadrature stops at an absolute error 2**-prec, which was
    # taken for a relative one: Integral(exp(-x**2)/10**60, (x, 0, 2)) was
    # 8.82081265511050e-61 for 8.82081390762422e-61 (7 digits of 15),
    # 1/(1 + x**2)/10**30 over (1, 5/2) right to 10 digits
    with working_digits(50):
        tiny, small = mpmath.mpf(10)**-60, mpmath.mpf(10)**-30
        cases = [
            (exp(-x**2)/Integer(10)**60, Integer(0), Integer(2), mpmath.sqrt(mpmath.pi)*mpmath.erf(2)/2*tiny),
            (1/(1 + x**2)/Integer(10)**30, Integer(1), Rational(5, 2), (mpmath.atan(mpmath.mpf(5)/2) - mpmath.pi/4)*small),
            (cos(x)**2/Integer(10)**60, Integer(0), Integer(2), (1 + mpmath.sin(4)/4)*tiny),
            (sqrt(x)/Integer(10)**30, Integer(0), Integer(3), 2*mpmath.sqrt(3)*small),
            # (four digits: 1.77264154594494e-100)
            (exp(-x**2)/Integer(10)**100, -oo, oo, mpmath.sqrt(mpmath.pi)*mpmath.mpf(10)**-100),
            # the lines of the issue
            (exp(-x**2)/Integer(10)**30, Integer(0), Integer(3), mpmath.sqrt(mpmath.pi)*mpmath.erf(3)/2*small),
            (exp(-x), Integer(100), Integer(101), mpmath.exp(-100) - mpmath.exp(-101)),
            (Heaviside(x - Rational(1, 3))/Integer(10)**20, Integer(0), Integer(1), mpmath.mpf(2)/3/mpmath.mpf(10)**20),
        ]
        expected = [mpmath.mpc(e) for _, _, _, e in cases]
    for (f, a, b, _), reference in zip(cases, expected):
        value = Integral(f, x, a, b).evalf()
        assert _relative_error(value, reference) < 1e-14, (f, value)


def test_sympy_32168_EB1_large_values_have_the_digits_given() -> None:
    # SymPy reported 50! and 2*10**20/3 without a digit; mpmath caps its
    # error estimate at 1, whatever the size of the value
    with working_digits(60):
        factorial50 = mpmath.mpc(mpmath.factorial(50))
        third = mpmath.mpc(2*mpmath.mpf(10)**20/3)
    value = Integral(exp(-x)*x**50, x, 0, oo).evalf(50)
    assert _relative_error(value, factorial50) < 1e-49
    value = Integral(10**20*Heaviside(x - Rational(1, 3)), x, 0, 1).evalf()
    assert _relative_error(value, third) < 1e-14


def test_sympy_32168_EB1_a_small_imaginary_part_has_its_digits() -> None:
    # each part integrated on its own, at its own scale
    with working_digits(50):
        expected = mpmath.mpf(10)**-30 * mpmath.sqrt(mpmath.pi)*mpmath.erf(2)/2
    value = Integral(1 + I*exp(-x**2)/Integer(10)**30, x, 0, 2).evalf()
    z = numeric_value(value, 200)
    assert z is not None
    assert mpmath.re(z) == 2
    with working_digits(50):
        assert abs(mpmath.im(z) - expected) < 1e-14 * expected


def test_sympy_32168_EB1_confirmation_is_relative() -> None:
    # two values of 1e-60 agreed on no digit under the absolute floor 2**-prec
    with working_digits(30):
        a, b = mpmath.mpc(mpmath.mpf('1e-60')), mpmath.mpc(mpmath.mpf('1.0000001e-60'))
        assert not _agree(a, b, 53)
        assert _agree(a, a * (1 + mpmath.mpf(2)**-60), 53)
        # a part below 2**-prec times the modulus is rounding noise
        assert _agree(mpmath.mpc(1, 1e-40), mpmath.mpc(1, 2e-40), 53)


def test_sympy_32168_EB12_inner_integral_depending_on_the_outer_variable() -> None:
    # the inner integral was mpmath.quad with no check and no node at the
    # kink y = x: 0.533288722365201 for 8/15
    value = Integral(Integral(sqrt(Abs(y - x)), y, 0, 1), x, 0, 1).evalf()
    with working_digits(30):
        expected = mpmath.mpc(mpmath.mpf(8)/15)
    assert _relative_error(value, expected) < 1e-14


def test_sympy_32168_EB12_function_of_a_kinked_integral() -> None:
    # SymPy doubled its working precision without end; J = 13/2 - 3*sqrt(2)
    J = Integral(Abs(x - sqrt(2)), x, 0, 3)
    with working_digits(50):
        j = mpmath.mpf(13)/2 - 3*mpmath.sqrt(2)
        expected = [mpmath.mpc(j), mpmath.mpc(mpmath.gamma(j))]
    assert _relative_error(J.evalf(), expected[0]) < 1e-14
    assert _relative_error(gamma(J).evalf(), expected[1]) < 1e-14


def test_sympy_32168_EB3_singularity_at_the_midpoint() -> None:
    # SymPy gave -oo and raised TypeError (zoo at the node 0)
    with working_digits(50):
        expected = [mpmath.mpc(-2), mpmath.mpc(mpmath.ei(1) - mpmath.ei(-1))]
    assert _relative_error(Integral(log(Abs(x)), x, -1, 1).evalf(), expected[0]) < 1e-14
    assert _relative_error(Integral((exp(x) - 1)/x, x, -1, 1).evalf(), expected[1]) < 1e-14
    # divergent: no value
    assert isinstance(Integral(1/x, x, -1, 1).evalf(), Integral)


def test_sympy_32168_EB6_limit_given_by_a_quadrature() -> None:
    J = Integral(Abs(x - sqrt(2)), x, 0, 3)
    with working_digits(50):
        expected = mpmath.mpc((mpmath.mpf(13)/2 - 3*mpmath.sqrt(2))**2/2)
    assert _relative_error(Integral(x, x, 0, J).evalf(), expected) < 1e-14


def test_sympy_32168_EB10_floor_in_the_integrand() -> None:
    # SymPy raised AttributeError
    assert _relative_error(Integral(floor(x), x, 0, Rational(11, 2)).evalf(), mpmath.mpc(12.5)) < 1e-14
    assert _relative_error(Integral(x - floor(x), x, 0, Rational(7, 2)).evalf(), mpmath.mpc(1.625)) < 1e-14
