"""Regression tests of the known bugs, batch 30, in the definite integrals:
the integral of ``atan(1/(x - c))`` over ``(0, 1)`` for ``0 < c < 1``,
where the antiderivative jumps at ``x = c``, and the Bessel function
``J_0`` of the integral of ``sin(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2)``
over ``(0, oo)``. Every value is compared with an mpmath quadrature, split
at the jump of the integrand."""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Rational, Symbol, oo, pi
from sympy_extras.core._precision import working_digits
from sympy_extras.core.expr import Expr
from sympy_extras.functions import atan, sin, sqrt
from sympy_extras.functions.special.bessel import BesselJ
from sympy_extras.integrals.antiderivative import antiderivative, one_sided_limit, real_logarithms
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import Integral

x = Symbol('x')


def _value(e: Expr) -> complex:
    found = reliable_complex(e, 20)
    assert found is not None, e
    return found


def _arctangent_quadrature(c: Fraction) -> float:
    with working_digits(25):
        point = mpmath.mpf(c.numerator) / c.denominator
        ends = [mpmath.mpf(0), point, mpmath.mpf(1)] if 0 < c < 1 else [mpmath.mpf(0), mpmath.mpf(1)]
        return float(mpmath.quad(lambda t: mpmath.atan(1 / (t - point)), ends))


def test_arctangent_across_its_jump() -> None:
    # the case 0 < c < 1 was the unevaluated integral: the limits of the
    # antiderivative x*atan(1/(x - c)) - c*atan(c - x) + ... at the jump
    # x = c were none (the limit at a symbolic point replaced the c of the
    # expression by a dummy and not that of the point); the value at c =
    # 1/2 is 0
    c = Symbol('c', positive=True)
    f = atan(1/(x - c))
    found = antiderivative(f, x, None)
    assert found is not None
    F = real_logarithms(found, x)
    below, above = one_sided_limit(F, x, c, '-', [c < 1]), one_sided_limit(F, x, c, '+', [c < 1])
    assert below is not None and above is not None and (below - above).expand() == -pi*c
    value = definite_integral(f, (x, 0, 1))
    assert not value.has(Integral)
    for p, q in ((1, 7), (1, 3), (1, 2), (2, 3), (9, 10), (99, 100), (1, 1), (11, 10), (3, 1), (17, 2)):
        at = value.subs(c, Rational(p, q))
        assert abs(_value(at) - _arctangent_quadrature(Fraction(p, q))) < 1e-12, (p, q, at)
    assert abs(_value(value.subs(c, Rational(1, 2)))) < 1e-15


def _bessel_quadrature(a: Fraction, b: Fraction) -> float:
    with working_digits(20):
        p, q = mpmath.mpf(a.numerator) / a.denominator, mpmath.mpf(b.numerator) / b.denominator
        return float(mpmath.quadosc(lambda t: mpmath.sin(p*mpmath.sqrt(t**2 + q**2))/mpmath.sqrt(t**2 + q**2),
                                    [0, mpmath.inf], omega=p))


def test_bessel_j0_under_statements() -> None:
    # under the statements a > 0 and b > 0 the integral was unevaluated
    # (pi*besselj(0, a*b)/2 for positive symbols): the theorems on Meijer
    # G-functions read the assumptions of the symbols only
    a, b = Symbol('a'), Symbol('b')
    value = definite_integral(sin(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2), (x, 0, oo), [a > 0, b > 0])
    assert value.has(BesselJ) and not value.has(Integral)
    for (p, q), (r, s) in (((1, 1), (1, 1)), ((2, 1), (3, 1)), ((1, 2), (1, 4)), ((37, 10), (13, 10))):
        at = value.subs({a: Rational(p, q), b: Rational(r, s)})
        assert abs(_value(at) - _bessel_quadrature(Fraction(p, q), Fraction(r, s))) < 1e-12, (p, q, r, s)
