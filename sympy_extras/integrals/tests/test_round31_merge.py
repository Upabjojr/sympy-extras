"""The hooks of integration round 31: the new methods reach
``indefinite_integral`` (through :data:`METHODS`), ``special_solutions`` and
``dsolve_linear``."""

from sympy_extras.core import Function, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import atan, exp, sin, sqrt
from sympy_extras.integrals.indefinite import verified_antiderivative

x = Symbol('x')


def _method(f: Expr, name: str) -> Expr:
    found = verified_antiderivative(f, x, methods=[name])
    assert found is not None and found[1] == name
    return found[0]


def test_special_function_methods_are_in_the_list() -> None:
    # each answer is checked by verified_antiderivative itself
    assert 'erf' in str(_method(exp(-x**2 + x), 'error functions'))
    assert 'Ei' in str(_method(exp(x)/x**2, 'logarithmic integrals'))
    assert 'polylog' in str(_method(atan(x)/x, 'polylogarithms'))
    assert 'elliptic_e' in str(_method(sqrt(1 - sin(x)**2/2), 'trigonometric elliptic'))
    assert 'elliptic_f' in str(_method(1/sqrt((1 - x**2)*(1 - 4*x**2)), 'elliptic'))


def test_the_binomial_form_is_kept_before_the_elliptic_one() -> None:
    # 1/sqrt(x**3 + 1) keeps its 2F1 form: the elliptic method comes after
    # the binomial one
    found = verified_antiderivative(1/sqrt(x**3 + 1), x)
    assert found is not None and found[1] == 'binomial'


def test_pullbacks_and_third_order_equations_are_reached() -> None:
    from sympy_extras.solvers.linear_ode import dsolve_linear
    from sympy_extras.solvers.special import special_solutions
    y = Function('y')(x)
    franel = x*(1 - 7*x - 8*x**2)*y.diff(x, 2) + (1 - 14*x - 24*x**2)*y.diff(x) + (-2 - 8*x)*y
    found = special_solutions(franel, y)
    assert found is not None and len(found) == 2 and all('hyper' in str(s) for s in found)
    bessel = dsolve_linear(x*(x**2 + 1)**2*y.diff(x, 2) + (x**4 - 1)*y.diff(x)
                           + 4*x**3*((x**2 + 1)**2 - Rational(4, 25))*y, y)
    assert len(bessel) == 2 and all('besselj' in str(s) for s in bessel)
    n = Rational(1, 3)
    square = dsolve_linear(x**2*y.diff(x, 3) + 3*x*y.diff(x, 2) + (4*x**2 + 1 - 4*n**2)*y.diff(x) + 4*x*y, y)
    assert len(square) == 3 and all('besselj' in str(s) for s in square)


def test_creative_telescoping_comes_before_the_slow_strategies() -> None:
    # exp(t*cos(x)) over (0, pi) is pi*besseli(0, t); the Laplace, parametric
    # and series strategies took the whole time limit before Chyzak's
    # algorithm was reached (integration round 31, task D4)
    from sympy_extras.core import pi
    from sympy_extras.functions import besseli, cos
    from sympy_extras.integrals.definite import definite_integral
    t = Symbol('t', positive=True)
    assert definite_integral(exp(t*cos(x)), (x, 0, pi)) == pi*besseli(0, t)
