"""Integration round 30 (2026-12-30), task B1: primitive monomials over an
algebraic base (:mod:`sympy_extras.integrals.risch.algebraic_primitive`).

Every antiderivative is checked by differentiation at real points of both
signs and at complex points (the values by ``reliable_complex``); every
nonelementary verdict names the theorem it rests on:

- [Trager]: after the Hermite reduction in an integral basis normal at
  infinity, a remainder with a pole at infinity, or a third-kind part which
  is not a combination of the allowed ones, has no elementary integral;
- [Lemma]: differentials with at most simple poles which differ by the
  differential of a function are equal, so the third-kind part of the
  Hermite reduction decides the limited integration problems;
- [Bronstein 5.8]: if f in K[theta] has an elementary integral, theta a
  primitive monomial, then the coefficients satisfy the limited integration
  problems f_i - (i + 1)*b_{i+1}*Dtheta == Db_i + c*Dtheta."""
from __future__ import annotations

from typing import Sequence

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import acosh, sqrt
from sympy_extras.integrals.risch.algebraic_primitive import _square_root_classes
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate_separate

x = Symbol('x')

#: real points of both signs, inside and outside the unit disc, and complex points
POINTS: tuple[Expr, ...] = (Rational(7, 10), Rational(-13, 10), Rational(23, 10), Rational(-37, 10), Rational(3),
                            Rational(3, 10) + Rational(4, 5)*I, Rational(-1, 2) - Rational(6, 5)*I,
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


def _separate(f: Expr) -> tuple[Expr, Expr]:
    """``risch_integrate_separate`` with ``f == A' + h`` checked."""
    A, rest = risch_integrate_separate(f, x)
    h: Expr = rest.function if isinstance(rest, NonElementaryIntegral) else Rational(0)
    _vanishes(diff(A, x) + h - f)
    return A, rest


def test_integer_powers_of_a_dependent_radicand() -> None:
    # sqrt(x**2 - 1) depends on the sqrt(x - 1)*sqrt(x + 1) of the
    # derivative of acosh(x) and is rewritten through a locally constant
    # sigma; the square (x**2 - 1)**(-2) of the second term was rewritten
    # too, as if it were (x**2 - 1)**(-2/2): the remainder came out
    # acosh(x)/((x - 1)*(x + 1)) and the derivative of the two parts was off
    # by 0.19 at x = 3
    f = sqrt(x**2 - 1)*acosh(x) + acosh(x)/(x**2 - 1)**2
    A, rest = _separate(f)
    # the coefficient 1/(x**2 - 1)**2 of acosh(x) is not b' + c/sqrt(x**2 -
    # 1): its third-kind part has residues at x = 1 and x = -1 [Lemma,
    # Bronstein 5.8]; the sigma component is elementary
    assert rest == NonElementaryIntegral(acosh(x)/(x**2 - 1)**2, x)
    assert A.has(acosh(x)**2)
    # integer powers in the numerator, and the half-odd powers next to them
    _separate(sqrt(x**2 - 1)*acosh(x) + (x**2 - 1)**2*acosh(x))
    _separate((x**2 - 1)**Rational(3, 2)*acosh(x) + acosh(x)/(x**2 - 1)**3)
    _separate(x*acosh(x)**2/(x**2 - 1)**3 + sqrt(x**2 - 1)*acosh(x))
    # the rewrite itself: the square roots only
    theta = Symbol('theta')
    eta = 1/(sqrt(x - 1)*sqrt(x + 1))
    g, classes = _square_root_classes([eta], sqrt(x**2 - 1)*theta + theta/(x**2 - 1)**2, x)
    assert len(classes) == 1
    assert g.has((x**2 - 1)**(-2))
    assert not g.has(sqrt(x**2 - 1))
