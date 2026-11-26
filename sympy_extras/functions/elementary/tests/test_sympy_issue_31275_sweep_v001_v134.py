"""Regression tests for the findings V78-V83 of sympy/sympy#31275 in the
elementary functions: the expected values of SymPy's tests which were
wrong or never compared, checked numerically here."""
from __future__ import annotations

import math

from sympy_extras.core import I, Rational, Symbol, pi
from sympy_extras.core.evalf import to_complex, to_float
from sympy_extras.functions import (Piecewise, abs_, atan, cos, exp_polar, log, periodic_argument, polar_lift,
                                    principal_branch, sin)
from sympy_extras.functions.elementary.piecewise import piecewise_intervals

x = Symbol('x')


def test_periodic_argument_of_a_lifted_number() -> None:
    # sympy/sympy#31275 V78
    # SymPy's test compares periodic_argument(polar_lift(2 + I), pi) with itself: its value is
    # the argument atan(1/2) of 2 + I, which lies in (-pi/2, pi/2]
    lifted = periodic_argument(polar_lift(2 + I), pi)
    plain = periodic_argument(2 + I, pi)
    expected = math.atan(0.5)
    assert abs(to_float(lifted.evalf()) - expected) < 1e-14
    assert abs(to_float(plain.evalf()) - expected) < 1e-14
    assert abs(to_float(atan(Rational(1, 2)).evalf()) - expected) < 1e-14
    # with the periods 2*pi and 3*pi the lift is removed
    assert periodic_argument(polar_lift(2 + I), 2*pi) == periodic_argument(2 + I, 2*pi)
    assert periodic_argument(polar_lift(2 + I), 3*pi) == periodic_argument(2 + I, 3*pi)


def test_principal_branch_keeps_the_absolute_value() -> None:
    # sympy/sympy#31275 V79
    # the XFAIL test of SymPy expects 0: (1 + I)**2 = 2*I, of absolute value 2, with the argument
    # pi/2 reduced by the period pi/2 to 0
    value = principal_branch((1 + I)**2, pi/2)
    assert value == 2*exp_polar(0)
    assert abs(to_complex(value.evalf()) - 2) < 1e-14
    assert abs_(value) == 2


def test_expansion_of_a_product_with_a_logarithm_of_a_product() -> None:
    # sympy/sympy#31275 V80
    # the XFAIL test of SymPy expects y*log(x) + y*log(y + z) + z*log(x) + z*log(y + z), with z
    # in the place of x: the difference is (x - z)*log(x*(y + z))
    p, q, r = Symbol('x', positive=True), Symbol('y', positive=True), Symbol('z', positive=True)
    expanded = (log(p*(q + r))*(p + q)).expand(mul=True, log=True)
    assert expanded == p*log(p) + p*log(q + r) + q*log(p) + q*log(q + r)
    values = {p: 2, q: 3, r: 5}
    assert abs(to_float(expanded.subs(values).evalf()) - 5*math.log(16)) < 1e-13
    wrong = q*log(p) + q*log(q + r) + r*log(p) + r*log(q + r)
    assert abs(to_float((expanded - wrong).subs(values).evalf()) + 3*math.log(16)) < 1e-13


def test_intervals_of_a_piecewise_with_a_periodic_condition() -> None:
    # sympy/sympy#31275 V83
    # SymPy: (True, [(0, pi, -cos(x), 0), (-oo, oo, cos(x), 1)]), the condition sin(x) >= 0 taken
    # for the interval [0, pi] only, and wrong integrals from it. The condition holds on every
    # [2*k*pi, (2*k + 1)*pi]: no finite list of intervals
    f = Piecewise((-cos(x), sin(x) >= 0), (cos(x), True))
    found = piecewise_intervals(f, x)
    assert found[0] is False
    # in [2*pi, 3*pi] the first piece applies
    assert f.subs(x, 9*pi/4).doit() == -cos(pi/4)
    assert f.subs(x, -pi/4).doit() == cos(pi/4)
