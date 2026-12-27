"""Open bugs, group E: the integrals which the native ``Poly`` over ``EX``
and over ``ZZ[pi]`` makes possible (sympy-extras#75)."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Abs
from sympy_extras.integrals.definite import _absolute_value_orders

x = Symbol('x')
a = Symbol('a', real=True)


def test_absolute_value_orders_with_pi_and_sqrt2_coefficients() -> None:
    # the pieces x*pi*(x - a) were refused (Poly(pi*x**2, x): CoercionFailed,
    # "not ported"), and the integral was left to the slower generic paths
    for c, numeric in ((pi, mpmath.pi), (sqrt(2), mpmath.sqrt(2))):
        found = _absolute_value_orders(c*x*Abs(x - a), x, Integer(0), Integer(1), {})
        assert found is not None
        for point in (Rational(-3, 2), Rational(1, 3), Rational(4, 5), Integer(3)):
            value = found.value._xreplace_evaluated({a: point})
            assert isinstance(value, Expr)
            got = numeric_value(value, 100)
            assert got is not None
            p = float(point)
            ends = sorted({0.0, 1.0} | ({p} if 0 < p < 1 else set()))
            expected = numeric*mpmath.quad(lambda t: t*abs(t - p), ends)
            assert abs(got - expected) < 1e-12, (c, point, value)
