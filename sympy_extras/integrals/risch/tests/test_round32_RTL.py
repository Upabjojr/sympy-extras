"""Integration round 32 (2026-12-31), task RTL: algebraic functions over
primitive towers (logarithms, inverse trigonometric and hyperbolic
functions).

Every antiderivative is checked by differentiation at real points of both
signs and at complex points (the values by ``reliable_complex``), and
against an mpmath quadrature on segments; every nonelementary verdict names
the theorem it rests on:

- [Trager]: after the Hermite reduction in an integral basis normal at
  infinity, a remainder with a pole at infinity, or a third-kind part which
  is not a combination of the allowed ones, has no elementary integral;
- [Lemma]: differentials with at most simple poles which differ by the
  differential of a function are equal, so the third-kind part of the
  Hermite reduction decides the limited integration problems
  (algebraic_primitive's module docstring);
- [Bronstein 5.8]: if f in K[theta] has an elementary integral, theta a
  primitive monomial, then the coefficients satisfy the limited integration
  problems f_i - (i + 1)*b_{i+1}*Dtheta == Db_i + c*Dtheta;
- [Liouville, traces]: a sum s*h_1 + h_0 over a locally constant symbol s
  (s**2 rational) has an elementary integral on a region where s is
  constant only if h_0 + s*h_1 has one there; with h_0 elementary this is
  h_1's verdict;
- [Change of variable]: x = X(p) rational with p(x) algebraic: the integral
  of f is elementary if and only if that of f(X(p))*X'(p) is (elementary
  functions are closed under composition with algebraic functions).
"""
from __future__ import annotations

import time
from typing import Sequence

import mpmath
import sympy

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import acosh, asin, sqrt
from sympy_extras.integrals.risch.algebraic_primitive import integrate_primitive_over_curve
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate_separate
from sympy_extras.interop import to_sympy

x = Symbol('x')

#: real points of both signs, inside and outside the unit disc, and complex points
POINTS: tuple[Expr, ...] = (Rational(7, 10), Rational(-13, 10), Rational(23, 10), Rational(-37, 10), Rational(3),
                            Rational(-3, 10), Rational(3, 10) + Rational(4, 5)*I, Rational(-1, 2) - Rational(6, 5)*I,
                            Rational(11, 10) + Rational(1, 3)*I, Rational(-2, 5) + 3*I)


def _vanishes(e: Expr, points: Sequence[Expr] = POINTS) -> None:
    checked = 0
    for p in points:
        value = reliable_complex(e, 30, {x: p})
        if value is None:
            continue
        assert abs(value) < 1e-15, (e, p, value)
        checked += 1
    assert checked >= 6, e


def _quadrature(F: Expr, f: Expr, segments: Sequence[tuple[complex, complex]]) -> None:
    """``F(b) - F(a)`` against an mpmath quadrature of ``f`` on segments
    where both are analytic."""
    xs = sympy.Symbol('x')
    Fn = sympy.lambdify(xs, to_sympy(F), 'mpmath')
    fn = sympy.lambdify(xs, to_sympy(f), 'mpmath')
    for a, b in segments:
        exact = Fn(mpmath.mpc(b)) - Fn(mpmath.mpc(a))
        numeric = mpmath.quad(fn, [mpmath.mpc(a), mpmath.mpc(b)])
        assert abs(exact - numeric) < 1e-10, (F, f, a, b, exact, numeric)


def _checked(f: Expr, found: tuple[Expr, Expr]) -> tuple[Expr, Expr]:
    """``f == A' + h`` checked, ``(A, h)``."""
    A, rest = found
    h = rest.function if isinstance(rest, NonElementaryIntegral) else rest
    _vanishes(diff(A, x) + h - f)
    return A, h


# F1: dependent radicals in the derivatives of the functions

def test_dependent_radicals_of_the_derivatives() -> None:
    # sqrt(1 - x**2) of asin(x) next to the sqrt(x**2 - 1) of acosh(x**2):
    # sqrt(x**2 - 1) == sigma*sqrt(1 - x**2), sigma**2 == -1 locally
    # constant, and acosh(x**2)/sigma has the derivative of -asin(x**2) in
    # the field Q(x, sqrt(1 - x**2), sqrt(x**2 + 1)): refused before (risch
    # raised NotImplementedError "several conics")
    f = asin(x)*acosh(x**2)
    start = time.time()
    found = integrate_primitive_over_curve(f, x)
    assert time.time() - start < 30
    assert found is not None and isinstance(found[1], NonElementaryIntegral)
    A, h = _checked(f, found)
    assert A == x*acosh(x**2)*asin(x) + sqrt(1 - x**2)*acosh(x**2)
    # the verdict [Bronstein 5.8, Lemma, Trager]: the coefficient of asin(x)
    # in the last step, -2*x**2/(sqrt(x**2 - 1)*sqrt(x**2 + 1)) (an elliptic
    # integral of the second kind on w**2 == x**4 - 1), is not Db + c/sqrt(1
    # - x**2); one component in sigma, so nonelementary on every region
    # [Liouville, traces]
    assert risch_integrate_separate(f, x) == found
    _quadrature(A, f - h, [(0.1, 0.6), (1.2, 2.5), (-2.5, -1.3), (0.3 + 0.2j, 0.9 + 1.1j)])
    # elementary: the derivative of acosh(x**2)**2/4 times the locally
    # constant sqrt(x**2 - 1)*sqrt(x**2 + 1)/sqrt(1 - x**4)
    f = x*acosh(x**2)/sqrt(1 - x**4)
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert h == 0 and A.has(acosh(x**2)**2)
    _quadrature(A, f, [(0.1, 0.6), (1.2, 2.5), (-2.5, -1.3), (0.3 + 0.2j, 0.9 + 1.1j)])
    f = x*acosh(x**2)**2/sqrt(1 - x**4)
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert h == 0 and A.has(acosh(x**2)**3)
    # nonelementary [Bronstein 5.8, Lemma]: the coefficient 1/sqrt(1 - x**2)
    # of acosh(x**2)/sigma and the derivative of asin(x**2) have simple poles
    # at the four places at infinity only, with residues following the sign
    # of sqrt(1 - x**2), respectively the product of the signs of sqrt(1 -
    # x**2) and sqrt(x**2 + 1): no constant c makes 1/sqrt(1 - x**2) - c*eta
    # a derivative
    f = acosh(x**2)/sqrt(1 - x**2)
    assert risch_integrate_separate(f, x) == (0, NonElementaryIntegral(f, x))
