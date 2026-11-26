"""Regression tests for the findings V305, V307 and V308 of
sympy/sympy#31275 (wrong expectations of SymPy's Wester tests) on the
native integrators: the values are checked against mpmath's quadrature."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Rational, Symbol, oo, order
from sympy_extras.functions import Ei, besselj, exp, gamma
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.mellin import mellin_transform

x, s, t = Symbol('x'), Symbol('s'), Symbol('t')
p = Symbol('p', positive=True)


def test_wester_w10_as_typed() -> None:
    # sympy/sympy#31275 V305
    # the integrand of the test is x/(1 + x + x**2 + x**4): its integral is -0.34109..., not the
    # 2.3903... of 1/(1 + x + x**2 + x**3 + x**4) which the test expects
    found = definite_integral(x/(1 + x + x**2 + x**4), (x, -oo, oo))
    quadrature = mpmath.quad(lambda u: u/(1 + u + u**2 + u**4), [-mpmath.inf, 0, mpmath.inf])
    assert abs(complex(found.evalf()) - complex(quadrature)) < 1e-12
    assert abs(complex(found.evalf()) + 0.341092224442717) < 1e-12


def test_exponential_integral_at_infinity() -> None:
    # sympy/sympy#31275 V307
    # E1(x) = exp(-x)*(1/x - 1/x**2 + 2/x**3 - 6/x**4 + ...): exponentially small, so that its
    # series in powers of 1/x has no term, where the test expects 1/x - 1/x**2 + 2/x**3 + 6/x**4
    found = definite_integral(exp(-t)/t, (t, p, oo))
    assert found == -Ei(-p)
    assert abs(complex(found.subs(p, 30).evalf()) - complex(mpmath.e1(30))) < 1e-25
    assert found.series(p, oo, 5) == order(p**(-5), (p, oo))


def test_mellin_transform_of_a_bessel_function_is_positive() -> None:
    # sympy/sympy#31275 V308
    found = mellin_transform(besselj(3, x)/x**3, x, s)
    assert found is not None
    assert found.transform == 2**s*gamma(s/2)/(16*gamma(4 - s/2))
    assert found.strip == (0, Rational(9, 2))
    # the integral at s = 1/3 is positive: 0.0897...
    assert abs(complex(found.transform.subs(s, Rational(1, 3)).evalf()) - 0.0897) < 1e-4
