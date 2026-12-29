"""Regression tests of the known bugs, batch 31, in the integrals: the
integral of ``atan(1/(x - c))`` over ``(0, 1)`` for a real ``c``, whose
case ``c = 0`` lies between two open cases, and the integration
algorithms inside ``with evaluate(False):`` (sympy/sympy#32043 GP17). The
values are compared with an mpmath quadrature, split at the jump of the
integrand."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Expr, Integer, Rational, S, Symbol, evaluate, pi
from sympy_extras.core._precision import working_digits
from sympy_extras.functions import atan, log
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.antiderivative import _arctangent_shape
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral

x = Symbol('x')


def _quadrature(c: Fraction) -> mpmath.mpf:
    with working_digits(30):
        point = mpmath.mpf(c.numerator)/c.denominator

        def f(t: mpmath.mpf) -> mpmath.mpf:
            return mpmath.atan(1/(t - point)) if t != point else mpmath.mpf(0)
        ends = [0, point, 1] if 0 < c < 1 else [0, 1]
        return mpmath.quad(f, ends)


def test_arctangent_of_a_reciprocal_at_every_real_point() -> None:
    c = Symbol('c', real=True)
    found = definite_integral(atan(1/(x - c)), (x, 0, 1))
    # (the case c = 0, between c < 0 and 0 < c < 1, was the unevaluated integral: the ends of strict
    # inequalities were no candidates of the isolated values, and the integral there took 10 s)
    assert not found.has(Integral)
    assert isinstance(found, Piecewise)
    for value in (Fraction(-7, 2), Fraction(-1), Fraction(-1, 100), Fraction(0), Fraction(1, 100), Fraction(1, 3),
                  Fraction(1, 2), Fraction(99, 100), Fraction(1), Fraction(1001, 1000), Fraction(3, 2), Fraction(5)):
        got = reliable_complex(found.subs(c, Rational(value.numerator, value.denominator)), 25)
        assert got is not None and abs(got - complex(_quadrature(value))) < 1e-15, value


def test_arctangent_of_a_reciprocal_at_zero() -> None:
    # (atan(1/x) over (0, 1) took 10 s on the Mellin route; pi/2 - atan(x) has its antiderivative at once)
    assert definite_integral(atan(1/x), (x, 0, 1)) == pi/4 + log(2)/2
    value = reliable_complex(definite_integral(atan(1/x), (x, 0, 1)), 25)
    assert value is not None and abs(value - complex(_quadrature(Fraction(0)))) < 1e-15
    assert _arctangent_shape(pi/2 - x**2*atan(2*x + 1), x)
    assert not _arctangent_shape(atan(x)*atan(x + 1), x)


def _same_inside(compute: Callable[[], Expr]) -> None:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)


def test_integrals_inside_the_block() -> None:
    with evaluate(False):
        e = (Integer(1) + 3)*S.Half + x*x + (x + 1)**2
        r = (Integer(1) + 1)/(x*x + 1)
    # (indefinite_integral and definite_integral never returned inside the block)
    _same_inside(lambda: indefinite_integral(e, x))
    _same_inside(lambda: definite_integral(e, (x, 0, 1)))
    _same_inside(lambda: Integral(e, x, 0, 1).doit())
    _same_inside(lambda: Integral(r, x).doit())
    _same_inside(lambda: e.integrate((x, 0, 1)))
    assert definite_integral(e, (x, 0, 1)) == Rational(14, 3)
