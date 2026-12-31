"""Regression tests for the bugs fixed while merging integration round 32:
wrong values found by the agents on master, fixed at their causes."""

from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import exp
from sympy_extras.functions.special.bessel import besselk
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.integrals.laplace import laplace_rules
from sympy_extras.integrals.marichev import mellin_integrate
from sympy_extras.integrals.slater import MeijerG, expand_meijerg

t = Symbol('t')
s = Symbol('s', positive=True)


def _value(e: Expr) -> complex:
    found = numeric_value(e, 100)
    assert found is not None, e
    return complex(found)


def test_slater_expansion_on_the_unit_circle_with_cancelling_terms() -> None:
    # the bug: the two terms of the Slater series of G^{2,2}_{2,2}(1 | 3/4,
    # 5/4; 3/4, 5/4) are pi*hyper((1,), (), 1) and -pi*hyper((1,), (), 1),
    # each infinite; they cancelled to 0 before the check of convergence.
    # The sum at |z| < 1 is pi*z**(3/4)/(1 + sqrt(z)), pi/2 at z = 1
    g = MeijerG(Integer(1), [Rational(3, 4), Rational(5, 4)], [], [Rational(3, 4), Rational(5, 4)], [], Integer(1))
    found = expand_meijerg(g)
    assert found is not None
    assert abs(_value(found.value) - float(mpmath.pi/2)) < 1e-12


def test_mellin_integral_of_a_bessel_k_of_half_order() -> None:
    # sqrt(t)*exp(-t)*besselk(1/2, t) is sqrt(pi/2)*exp(-2*t): the integral
    # is sqrt(2*pi)/4, was 0 by the Parseval route
    f = sqrt(t)*exp(-t)*besselk(Rational(1, 2), t)
    expected = float(mpmath.sqrt(2*mpmath.pi)/4)
    found = mellin_integrate(f, t)
    assert found is None or abs(_value(found.value) - expected) < 1e-12
    value = definite_integral(f, (t, 0, oo))
    assert is_unevaluated(value) or abs(_value(value) - expected) < 1e-12


def test_laplace_multiplication_rule_with_a_divergent_transform() -> None:
    # the bug: L[t**2*h] = H''(s) with H = L[besselk(3/2, t)] = oo (not
    # integrable at 0), whose derivative is 0; the integral of
    # t**2*exp(-t)*besselk(3/2, t) over (0, oo), 7*pi/32, was 0
    found = laplace_rules(t**2*besselk(Rational(3, 2), t), t, s)
    assert found is None or found.value != 0
    value = definite_integral(t**2*exp(-t)*besselk(Rational(3, 2), t), (t, 0, oo))
    assert is_unevaluated(value) or abs(_value(value) - float(7*mpmath.pi/32)) < 1e-12
    assert value != 0
