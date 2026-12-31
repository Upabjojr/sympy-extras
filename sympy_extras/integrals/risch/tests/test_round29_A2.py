"""Integration round 2026-12-29, task A2: primitive monomials (logarithms,
arc-tangents, inverse trigonometric and hyperbolic functions of algebraic
functions) over an algebraic function field of any genus
(:mod:`sympy_extras.integrals.risch.algebraic_primitive`).

Every integrand here made ``risch_integrate`` raise ``NotImplementedError``
before ("Couldn't find an elementary transcendental extension", "not a
Moebius function of x: its curve is not a conic", "several conics", "not
the one of the conic"). Every antiderivative is checked by differentiation
at real points of both signs and at complex points (the values by
``reliable_complex``), some also by an mpmath quadrature; every
nonelementary verdict names the theorem it rests on:

- [Trager]: after the Hermite reduction in an integral basis normal at
  infinity, a remainder with a pole at infinity has no elementary integral
  (Trager's thesis, 1984; Bronstein's tutorial, section 2);
- [Lemma]: differentials with at most simple poles which differ by the
  differential of a function are equal (a pole of order k of w gives dw a
  pole of order k + 1), so the third-kind part of the Hermite reduction is
  unique and decides the limited integration problems;
- [Bronstein 5.8]: if f in K[theta] has an elementary integral, theta a
  primitive monomial, then the coefficients satisfy the limited integration
  problems f_i - (i + 1)*b_{i+1}*Dtheta == Db_i + c*Dtheta (Liouville's
  theorem; no special polynomials in the primitive case)."""
from __future__ import annotations

from typing import Sequence

import mpmath
import sympy
from pytest import raises

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import (acos, acosh, acot, acsch, asec, asech, asin, asinh, atan, atanh, exp, log,
                                    sqrt)
from sympy_extras.integrals.risch.algebraic_primitive import (_degree, integrate_primitive_over_curve,
                                                              limited_integrate_on_curve, third_kind_part)
from sympy_extras.integrals.risch.arcs import integrate_by_conic
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate
from sympy_extras.interop import to_sympy

x = Symbol('x')

#: real points of both signs, inside and outside the unit disc, and complex points
POINTS: tuple[Expr, ...] = (Rational(7, 10), Rational(-13, 10), Rational(23, 10), Rational(-37, 10),
                            Rational(3, 10) + Rational(4, 5)*I, Rational(-1, 2) - Rational(6, 5)*I,
                            Rational(11, 10) + Rational(1, 3)*I, Rational(-2, 5) + 3*I)

Y = sqrt(x**3 + 1)


def _vanishes(e: Expr, points: Sequence[Expr] = POINTS) -> None:
    checked = 0
    for p in points:
        value = reliable_complex(e, 30, {x: p})
        if value is None:
            continue
        assert abs(value) < 1e-15, (e, p, value)
        checked += 1
    assert checked >= 5, e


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


def _elementary(f: Expr) -> Expr:
    F = risch_integrate(f, x)
    assert not F.has(NonElementaryIntegral), (f, F)
    _vanishes(diff(F, x) - f)
    return F


def _nonelementary(f: Expr) -> tuple[Expr, Expr]:
    """The verdict and the elementary part checked: ``f == A' + h``."""
    A, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral), (f, A, rest)
    if A != 0:
        _vanishes(diff(A, x) - (f - rest.function))
    return A, rest.function


def test_arguments_on_an_elliptic_curve() -> None:
    # asin(x**2) was refused ("not a Moebius function of x: its curve is
    # not a conic"); by parts, the remainder -2*x**2/sqrt(1 - x**4) has a
    # pole at infinity after the Hermite reduction: not elementary [Trager]
    A, h = _nonelementary(asin(x**2))
    assert A == x*asin(x**2)
    _vanishes(h + 2*x**2/sqrt(1 - x**4))
    assert integrate_by_conic(asin(x**2), x) == (A, NonElementaryIntegral(h, x))
    # elementary ones: the substitution t = x**2 in disguise, and powers
    assert _elementary(x*asin(x**2)) == x**2*asin(x**2)/2 + sqrt(1 - x**4)/2
    _elementary(x*acos(x**2))
    _elementary(x**3*asinh(x**2))
    _elementary(x*asec(x**2))
    _elementary(x*acsch(x**2))
    _elementary(x*asin(x**2)**2)
    F = _elementary(x*asin(x**2))
    _quadrature(F, x*asin(x**2), [(0.1, 0.6), (-0.7, -0.2), (0.1 + 0.2j, 0.4 + 0.3j)])
    # asin(x**2)**2: the coefficient of asin(x**2) after the first step,
    # -4*x**2/sqrt(1 - x**4), has no third-kind part of the form
    # c*2*x/sqrt(1 - x**4) plus a derivative [Trager, Lemma, Bronstein 5.8]
    _nonelementary(asin(x**2)**2)


def test_logarithms_over_an_elliptic_curve() -> None:
    # log(x)/sqrt(x**3 + 1): the coefficient of log(x) must be b' + c/x with
    # b in QQ(x, y), but 1/sqrt(x**3 + 1) is a differential of the first
    # kind, not a derivative plus c/x [Lemma, Bronstein 5.8]
    assert risch_integrate_separate(log(x)/Y, x) == (0, NonElementaryIntegral(log(x)/Y, x))
    # sqrt(x**3 + 1): its Hermite reduction leaves 3/(5*sqrt(x**3 + 1))
    _nonelementary(log(x)*Y)
    _nonelementary(x*log(x)/Y)
    _nonelementary(atan(x)/Y)
    # the coefficient 1/(x*sqrt(x**3 + 1)) has an elementary integral with
    # log((y - 1)/(y + 1)), not c*log(x): the next step would need a
    # dilogarithm [Lemma, Bronstein 5.8]
    _nonelementary(log(x)/(x*Y))
    _nonelementary(x**2*log(x)**3/Y)
    # elementary: derivatives of products, a logarithm of the curve in the
    # last step, and a nonzero constant c (the 1/x of the coefficient)
    assert _elementary(diff(log(x)*Y, x)) == Y*log(x)
    assert _elementary(diff(log(x)**2*Y, x)) == Y*log(x)**2
    _elementary(diff(atan(x)*Y, x))
    F = _elementary(x**2*log(x)/Y)
    assert F.has(log(x)) and len(F.atoms(type(log(x)))) == 2
    F = _elementary(log(x)*(1/x + 3*x**2/(2*Y)))
    assert F.has(log(x)**2)
    _quadrature(F, log(x)*(1/x + 3*x**2/(2*Y)), [(0.5, 2.0), (1.0 + 0.5j, 2.0 + 1.0j)])


def test_logarithms_of_algebraic_functions() -> None:
    # log(1 + sqrt(x**3 + 1)): by parts the remainder is
    # -3/2 + 3/(2*sqrt(x**3 + 1)), an elliptic integral of the first kind
    # (no pole, no residue: [Trager])
    A, h = _nonelementary(log(1 + Y))
    assert A == x*log(1 + Y) - 3*x/2
    _vanishes(h - 3/(2*Y))
    # acot of an algebraic function (a logarithm over QQ(i))
    _elementary(x**2*acot(Y)/Y)
    # atanh(x**2) with a square root of x: genus 0, elementary
    _elementary(sqrt(x)*atanh(x**2))


def test_two_conics() -> None:
    # asin(x)*asinh(x) was refused ("several conics"): by parts twice the
    # remainder is 2*x**2/sqrt(1 - x**4) in disguise, on the elliptic curve
    # of sqrt(1 - x**2) and sqrt(1 + x**2): not elementary [Trager]
    A, h = _nonelementary(asin(x)*asinh(x))
    assert A == x*asin(x)*asinh(x) + sqrt(1 - x**2)*asinh(x) - sqrt(x**2 + 1)*asin(x)
    _vanishes(h - 2*x**2/(sqrt(1 - x**2)*sqrt(1 + x**2)))
    _nonelementary(asin(x)*asin(2*x))
    # an elementary one: the constants of two levels (c = 1 for both
    # functions in the last coefficient)
    assert _elementary(diff(asin(x)*asinh(x), x)) == asin(x)*asinh(x)
    assert _elementary(diff(x*asin(x)*asinh(x) + asin(x), x)) == x*asin(x)*asinh(x) + asin(x)
    # log(x) and asin(x**2): the coefficient of log(x) in the last step,
    # -2*x**2/sqrt(1 - x**4), fails Trager's criterion
    A, h = _nonelementary(log(x)*asin(x**2))
    assert A == x*log(x)*asin(x**2) - x*asin(x**2)


def test_other_square_roots() -> None:
    # sqrt(x)*asin(x) was refused ("not the one of the conic"): the curve of
    # sqrt(x) and sqrt(1 - x**2) has genus one; the remainder is a
    # differential of the first kind [Trager]
    A, h = _nonelementary(sqrt(x)*asin(x))
    assert A == 2*x**Rational(3, 2)*asin(x)/3 + 4*sqrt(x)*sqrt(1 - x**2)/9
    _vanishes(h + 2/(9*sqrt(x)*sqrt(1 - x**2)))
    # a lone sqrt(x - 1) with acosh(x): genus 0, elementary
    F = _elementary(acosh(x)/sqrt(x - 1))
    assert F == 2*sqrt(x - 1)*acosh(x) - 4*sqrt(x + 1)
    _quadrature(F, acosh(x)/sqrt(x - 1), [(1.5, 3.0), (2.0 + 1.0j, 3.0 + 0.5j)])
    _elementary(sqrt(x - 1)*acosh(x))
    _elementary(x*sqrt(x + 1)*acosh(x))
    _nonelementary(sqrt(x)*asech(x))
    # sqrt(x)*asin(x)**2: the coefficient of asin(x) after the first step
    # has a first-kind part [Lemma, Bronstein 5.8]
    assert risch_integrate_separate(sqrt(x)*asin(x)**2, x)[0] == 0


def test_dependent_square_roots() -> None:
    # sqrt(x**2 - 1) next to the sqrt(x - 1)*sqrt(x + 1) of acosh(x) was
    # refused (dependent radicals: no field for the curve algorithm); it is
    # sigma*sqrt(x - 1)*sqrt(x + 1), sigma locally constant (sigma**2 == 1:
    # 1 for x > 1, -1 for x < -1), and the integral sigma times that of
    # x*acosh(x)/(sqrt(x - 1)*sqrt(x + 1))
    for f in [sqrt(x**2 - 1)*acosh(x), x*acosh(x)/sqrt(x**2 - 1), acosh(x)/sqrt(4*x**2 - 4),
              x*acosh(x)**2/sqrt(x**2 - 1), x*sqrt(x**4 - 1)*acosh(x**2)]:
        F = _elementary(f)
        _vanishes(diff(F, x) - f, [Rational(-37, 10), Rational(-13, 10), Rational(-6, 5) + I/10,
                                   Rational(23, 10), Rational(3, 2) - I/5])
    F = _elementary(x*acosh(x)/sqrt(x**2 - 1))
    _quadrature(F, x*acosh(x)/sqrt(x**2 - 1), [(1.5, 3.0), (-3.0, -1.5)])
    # one component left, sigma*h with h nonelementary: so is sigma*h on
    # every region where sigma is constant [Lemma, Bronstein 5.8]
    _nonelementary(sqrt(x**2 - 1)*acosh(x)/x)
    # two components: (1 + sigma)*h vanishes where sigma == -1, so no
    # verdict for the whole plane
    raises(NotImplementedError, lambda: risch_integrate((sqrt(x**2 - 1) + sqrt(x - 1)*sqrt(x + 1))*acosh(x)/x, x))


def test_constant_factors() -> None:
    # the curves are over QQ: a constant factor (I, pi, sqrt(2)) was
    # refused by the field of the curve, it is taken out first
    assert risch_integrate_separate(I*log(x)/Y, x) == (0, NonElementaryIntegral(I*log(x)/Y, x))
    assert _elementary(sqrt(2)*diff(log(x)*Y, x)) == sqrt(2)*Y*log(x)
    F = _elementary(pi*x*asin(x**2))
    _vanishes(F - pi*(x**2*asin(x**2) + sqrt(1 - x**4))/2)


def test_third_kind_part() -> None:
    # unique: the 1/x of the integrand whatever the derivative added [Lemma]
    G, r = third_kind_part(1/x + 3*x**2/(2*Y), x) or (Integer(0), Integer(0))
    assert (G, r) == (Y, 1/x)
    G, r = third_kind_part(diff(x/Y, x) + 1/Y, x) or (Integer(0), Integer(0))
    _vanishes(G - x/Y)
    _vanishes(r - 1/Y)
    # rational: Horowitz-Ostrogradsky and the polynomial part
    G, r = third_kind_part(x**2 + 1/x**2 + 1/(x + 1), x) or (Integer(0), Integer(0))
    assert r == 1/(x + 1)
    _vanishes(diff(G, x) - x**2 - 1/x**2)
    # a pole at infinity after the reduction: not elementary [Trager]
    assert third_kind_part(x**2/sqrt(1 - x**4), x) is None
    raises(NotImplementedError, lambda: third_kind_part(sqrt(x**3 + Symbol('a')), x))
    raises(NotImplementedError, lambda: third_kind_part(exp(x)/Y, x))


def test_limited_integration() -> None:
    found = limited_integrate_on_curve(2/x + 3*x**2/(2*Y), [1/x], x)
    assert found == (Y, [2])
    # several parameters: g == b' + c1*eta1 + c2*eta2
    eta1, eta2 = 1/sqrt(1 - x**2), 1/sqrt(1 + x**2)
    W = x*sqrt(1 - x**2)*sqrt(1 + x**2)
    g = diff(W, x) + 3*eta1 - eta2/2
    found = limited_integrate_on_curve(g, [eta1, eta2], x)
    assert found is not None
    b, c = found
    assert c == [3, Rational(-1, 2)]
    _vanishes(diff(b - W, x))
    # no solution: a first-kind differential [Lemma], and a pole at
    # infinity [Trager]
    assert limited_integrate_on_curve(1/Y, [1/x], x) is None
    assert limited_integrate_on_curve(x**2/sqrt(1 - x**4), [eta1], x) is None


def test_refused() -> None:
    # asin and acos of one argument are dependent; a logarithm of a
    # logarithm, a parameter: NotImplementedError as before (a logarithm in
    # a denominator, 1/(log(x)*Y), is decided since round 32, task RTL:
    # see test_round32_RTL.py)
    for f in [asin(x**2)*acos(x**2), log(log(x))/Y, Symbol('a')*log(x)/Y]:
        assert integrate_primitive_over_curve(f, x) is None, f
        raises(NotImplementedError, lambda: risch_integrate(f, x))
    # a denominator whose coefficients are not rational numbers
    f = 1/((x + log(x))*Y)
    assert integrate_primitive_over_curve(f, x) is None
    raises(NotImplementedError, lambda: risch_integrate(f, x))
    # with an exponential: not this module's (exp(x)*log(x)/Y is proved not
    # elementary by algebraic_exponential.py since round 30, task E1)
    assert integrate_primitive_over_curve(exp(x)*log(x)/Y, x) is None
    # no function of the kind: not this module's
    assert integrate_primitive_over_curve(Y, x) is None
    # cbrt(2*x**2 - 2)/cbrt(x**2 - 1) is the constant cbrt(2): the field of
    # the two cube roots has more constants than the rationals, and _degree
    # says so (the integrands are decided since integration round 30,
    # task B1, through the locally constant quotient: test_round30_B1.py)
    assert _degree([x*(x**2 - 1)**Rational(1, 3)], x) == 3
    assert _degree([(x**2 - 1)**Rational(1, 3)*(2*x**2 - 2)**Rational(1, 3)], x) is None
    assert _degree([(2*x**3 + 2)**Rational(1, 3)], x) == 3
    assert _degree([(2*x**3 + 6*x**2 + 6*x + 2)**Rational(1, 3)], x) is None
    assert _degree([sqrt(x)*asin(x), 1/sqrt(1 - x**2)], x) == 4
    # fields of degree 8 (sqrt(x), sqrt(x**2 - 1), sqrt(x**2 + 1)): refused
    # in round 29, decided since round 30 (isotypic components)
    assert _degree([sqrt(x)/(sqrt(x**2 - 1)*sqrt(x**2 + 1))], x) == 8
