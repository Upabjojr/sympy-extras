"""The methods of integration round 32 reached through
:func:`~sympy_extras.integrals.definite.definite_integral`: each was
tested by its own module, and these check that the hooks in
``definite.py`` reach it (before them, each integral below was
unevaluated or a value for part of the parameters only)."""
import mpmath

from sympy_extras.core import I, Rational, Symbol, oo, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import Abs, Piecewise, cos, exp, gamma, hermite, log, sign, sin, sqrt
from sympy_extras.functions.special.elliptic_integrals import elliptic_e
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import Integral, is_unevaluated

x = Symbol('x')
z = Symbol('z')


def test_principal_value_asked_for() -> None:
    # task CR2: cauchy_principal_value when principal_value=True
    a = Symbol('a', positive=True)
    b = Symbol('b', positive=True)
    assert definite_integral(cos(a*x)/(b**2 - x**2), (x, -oo, oo), principal_value=True) == pi*sin(a*b)/b


def test_end_with_the_integration_variable() -> None:
    # task CP2, hook C: the bound variable renamed, the z of the end free
    found = definite_integral(1/z, (z, 1, z))
    assert isinstance(found, Piecewise)
    assert found.args[0].expr == log(z)


def test_absolute_value_of_a_complex_function() -> None:
    # task CP2, hook A: |exp(I*z) - 2| = sqrt(5 - 4*cos(z))
    assert definite_integral(Abs(exp(I*z) - 2), (z, 0, 1)) == 2*elliptic_e(Rational(1, 2), -8)


def test_oscillatory_product_with_a_frequency_of_either_sign() -> None:
    # task CR1: the cases a > 0, a < 0, a = 0 joined (the canonical forms
    # had a > 0 alone)
    a = Symbol('a', real=True)
    assert definite_integral(sin(a*x)/x, (x, 0, oo)) == pi*sign(a)/2
    assert definite_integral(x*sin(a*x)/(x**2 + 1), (x, -oo, oo)) == pi*sign(a)*exp(-Abs(a))


def test_complex_integrand_across_a_branch_cut() -> None:
    # task CP1: the antiderivative made continuous along the range
    found = definite_integral(sqrt(1/(z - I))*log(z), (z, 1, 2))
    assert not found.has(Integral)
    number = numeric_value(found, 120)
    assert number is not None
    value = complex(number)
    reference = complex(mpmath.quad(lambda t: mpmath.sqrt(1/(t - 1j))*mpmath.log(t), [1, 2]))
    assert abs(value - reference) < 1e-12


def test_family_of_symbolic_order() -> None:
    # task MG2: A&S 29.3.46 for every s > 0 (a value for s >= 1 only before)
    n = Symbol('n', integer=True, nonnegative=True)
    s = Symbol('s', positive=True)
    found = definite_integral(hermite(2*n, sqrt(x))*exp(-s*x)/sqrt(x), (x, 0, oo))
    assert found == s**(-n - Rational(1, 2))*(4 - 4*s)**n*gamma(n + Rational(1, 2))


def test_gaussian_times_a_laurent_polynomial() -> None:
    # task SE: GR 3.325
    assert definite_integral(exp(-x**2 - 1/x**2), (x, 0, oo)) == sqrt(pi)*exp(-2)/2


def test_no_unevaluated_sum_as_a_value() -> None:
    # task SE: x**x over (0, 1) is the sum of (-1)**(n + 1)*n**(-n), which
    # has no closed form: definite_integral does not return the Sum
    # (docs/conventions.md, an open question of behaviour)
    found = definite_integral(x**x, (x, 0, 1))
    assert is_unevaluated(found) and found == Integral(x**x, x, 0, 1)
