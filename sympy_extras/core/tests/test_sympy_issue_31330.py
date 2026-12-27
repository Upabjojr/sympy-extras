"""sympy/sympy#31330: high derivatives of ``exp(P(x))``, ``P`` a polynomial,
by the recurrence ``Q_(k+1) = Q_k' + Q_k P'`` on polynomials (the 60th
derivative of ``exp(x**3 - 2*x)`` took 4 s, 12 s before the native core)."""
from __future__ import annotations

import time

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, diff, expand
from sympy_extras.functions.elementary.exponential import exp
from sympy_extras.settings import settings

x, a = Symbol('x'), Symbol('a')


def test_issue_31330_sixtieth_derivative_is_fast() -> None:
    start = time.perf_counter()
    d = diff(exp(x**3 - 2*x), x, 60)
    assert time.perf_counter() - start < 0.4 * settings.time_scale
    # the leading term: (3 x**2)**60
    assert d.args[0] == exp(x**3 - 2*x) or d.args[1] == exp(x**3 - 2*x)
    q = expand(d / exp(x**3 - 2*x))
    assert q.coeff(x, 120) == Integer(3)**60
    assert diff(exp(x**3 - 2*x), x, 3) == \
        (27*x**6 - 54*x**4 + 54*x**3 + 36*x**2 - 36*x - 2)*exp(x**3 - 2*x)


def test_issue_31330_against_numerical_derivatives() -> None:
    mpmath.mp.dps = 40
    try:
        cases = [(exp(x**3 - 2*x), lambda t: mpmath.exp(t**3 - 2*t), 9),
                 (exp(Rational(3, 7)*x**3 + x**2/3 - 3), lambda t: mpmath.exp(mpmath.mpf(3)/7*t**3 + t**2/3 - 3), 7),
                 (exp(-x**4 + I*x), lambda t: mpmath.exp(-t**4 + 1j*t), 6)]
        for e, f, n in cases:
            d = diff(e, x, n)
            for t in (Rational(7, 10), Rational(-3, 2), Rational(1, 3)):
                expected = mpmath.diff(f, mpmath.mpf(t.p)/t.q, n)
                got = complex(d.subs(x, t).evalf(30))
                assert abs(got - complex(expected)) <= 1e-12 * max(1.0, abs(complex(expected)))
    finally:
        mpmath.mp.dps = 15


def test_issue_31330_parameters_and_other_shapes() -> None:
    # coefficients with a parameter (a fraction field), the other shapes unchanged
    e = exp(a*x**2 + x/a)
    d2 = diff(e, x, 2)
    assert expand(d2 - (2*a + (2*a*x + 1/a)**2)*e) == 0
    assert diff(exp(2*x), x, 5) == 32*exp(2*x)
    assert diff(exp(x**2), x) == 2*x*exp(x**2)
    assert diff(exp(x)*x, x, 2) == x*exp(x) + 2*exp(x)
