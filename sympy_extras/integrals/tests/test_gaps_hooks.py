"""The gaps-round hook of definite_integral: Fourier integrals whose poles
cross the real line as the plain parameters vary (task IC, hooked at the
merge in conditional_integral)."""

from __future__ import annotations

import mpmath

from sympy_extras.core import I, Rational, Symbol, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import sin
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.definite import definite_integral

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')


def test_sine_with_crossing_poles_through_definite_integral() -> None:
    # it stopped at the parametric poles after 90-210 s, unevaluated
    found = definite_integral(x*sin(a*x)/(x**2 - b**2), (x, 0, oo))
    assert isinstance(found, Piecewise)
    mpmath.mp.dps = 30
    for av, bv in ((Rational(13, 10), Rational(7, 10) + I/2), (Rational(-2), Rational(-1, 3) - I)):
        value = numeric_value(found.subs({a: av, b: bv}), 100)
        assert value is not None
        A, B = mpmath.mpf(float(av)), mpmath.mpc(complex(bv))
        want = mpmath.quadosc(lambda t: t*mpmath.sin(A*t)/(t**2 - B**2), [0, mpmath.inf], omega=abs(A))
        assert abs(complex(value) - complex(want)) < 1e-12
