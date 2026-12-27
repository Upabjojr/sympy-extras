"""Regression tests of the open bugs of group H on integrals (the kinks of
an integrand as nodes of the quadrature which checks a definite value)."""
import mpmath

from sympy_extras.core import Integer, Symbol, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, sin, sqrt
from sympy_extras.integrals.definite import _numeric_kinks, _quadrature, definite_integral


def _number(e: Expr) -> complex:
    value = numeric_value(e, 100)
    assert value is not None, e
    return complex(value)


def test_kink_of_a_double_zero_is_a_node_sympy_5677() -> None:
    # sqrt(2 + 2*sin(x)) over (0, 2*pi) stayed unevaluated: the endpoint value 8 was found, but the
    # quadrature which checks it was not trusted, the kink at 3*pi/2 (a double zero of 1 + sin(x), no
    # sign change) not being a node of its subdivision
    x = Symbol('x')
    assert definite_integral(sqrt(2 + 2*sin(x)), (x, 0, 2*pi)) == 8


def test_kinks_found_numerically() -> None:
    # the double zero of 1 + sin(x) and the sign changes of an absolute value, without the exact points
    x = Symbol('x')
    with mpmath.workdps(30):
        kinks = _numeric_kinks(sqrt(2 + 2*sin(x)), x, mpmath.mpf(0), 2*mpmath.pi)
        assert len(kinks) == 1 and abs(kinks[0] - 3*mpmath.pi/2) < 1e-12
        kinks = _numeric_kinks(abs(cos(x)) + x, x, mpmath.mpf(-1), mpmath.mpf(5))
        assert len(kinks) == 2 and abs(kinks[0] - mpmath.pi/2) < 1e-20 and abs(kinks[1] - 3*mpmath.pi/2) < 1e-20
    # no argument which vanishes: no node
    assert _numeric_kinks(sqrt(3 + sin(x)), x, mpmath.mpf(0), mpmath.mpf(7)) == []
    # the quadrature alone, the kink not given
    value = _quadrature(sqrt(1 + sin(x)), x, Integer(-2), Integer(5))
    assert value is not None
    with mpmath.workdps(30):
        expected = mpmath.quad(lambda t: mpmath.sqrt(1 + mpmath.sin(t)), [-2, -mpmath.pi/2, 3*mpmath.pi/2, 5])
    assert abs(value - complex(expected)) < 1e-12


def test_kink_inside_a_shifted_sine() -> None:
    # sqrt(1 - sin(2*x)) over (0, pi) = the integral of |sin(x) - cos(x)| = 2*sqrt(2) was left
    # unevaluated for the same reason (the kink at pi/4)
    x = Symbol('x')
    value = definite_integral(sqrt(1 - sin(2*x)), (x, 0, pi))
    assert value == 2*sqrt(2)
    assert abs(_number(value) - 2*2**0.5) < 1e-14
