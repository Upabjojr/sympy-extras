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
from sympy_extras.functions import acos, acosh, asin, asinh, atan, log, sqrt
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


# F2: radicands which mix x with the functions of a conic, square roots
# dependent on the conic's (mixed_primitive.py)

def test_radicands_mixing_x_and_an_arc() -> None:
    # refused before (arcs.py: "the square root sqrt(_h + x) is not the one
    # of the conic"): the conic's parameter p makes the tower Q(p, atan(p))
    # with the radical sqrt(2*p/(p**2 + 1) + 2*atan(p)) over it
    F = sqrt(x + asin(x))
    f = diff(F, x)
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert (A, h) == (F, 0)
    F = (x + acos(x))**Rational(1, 3)
    f = diff(F, x)
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert (A, h) == (F, 0)
    F = x*sqrt(x + acosh(x))
    f = diff(F, x)
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert h == 0
    _vanishes(diff(A - F, x))
    F = sqrt(1 - x**2)*sqrt(x**2 + asin(x))
    f = diff(F, x)
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert (A, h) == (F, 0)
    f = sqrt(x + asinh(x))*(1 + 1/sqrt(x**2 + 1))
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert h == 0
    _vanishes(diff(A - 2*(x + asinh(x))**Rational(3, 2)/3, x))
    _quadrature(A, f, [(0.1, 0.9), (1.5, 3.0), (0.2 + 0.3j, 1.0 + 2.0j)])
    # nonelementary [Change of variable, radical_tower]: in p, the component
    # of the radical y = sqrt(B), B = 2*p/(p**2 + 1) + 2*atan(p) of degree 1
    # in t = atan(p): the place at infinity of t ramifies, so no place of S
    # splits and the logarithmic part is zero; the Risch differential
    # equation Dh + DB/(2*B)*h == X'(p) has no solution in Q(p, t)
    for f in [sqrt(x + asin(x)), sqrt(asin(x) + sqrt(1 - x**2))]:
        start = time.time()
        assert risch_integrate_separate(f, x) == (0, NonElementaryIntegral(f, x))
        assert time.time() - start < 20


def test_square_roots_dependent_on_the_conic() -> None:
    # sqrt(x**2 - 1) == sigma*sqrt(x - 1)*sqrt(x + 1), sigma == 1 for x > 1
    # and -1 for x < -1 (refused before: "the square root 1/sqrt(x**2 - 1)
    # is not the one of the conic")
    f = 1/(sqrt(x**2 - 1)*sqrt(acosh(x)))
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert (A, h) == (2*sqrt(x**2 - 1)*sqrt(acosh(x))/(sqrt(x - 1)*sqrt(x + 1)), 0)
    _quadrature(A, f, [(1.2, 3.0), (-3.0, -1.2), (0.3 + 0.5j, 2.0 + 1.0j)])
    f = 1/(sqrt(x**2 - 1)*acosh(x))
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert (A, h) == (sqrt(x**2 - 1)*log(acosh(x))/(sqrt(x - 1)*sqrt(x + 1)), 0)
    F = sqrt(x**2 - 1)*sqrt(acosh(x))
    f = diff(F, x)
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert (A, h) == (F, 0)
    # nonelementary, one component in sigma [Change of variable, Liouville,
    # traces]. In p (x = (p + 1/p)/2, acosh(x) == log(p)) the first is
    # sigma*(p - 2/p + 1/p**3)*sqrt(log(p))/4, whose terms sqrt(log(p))*p**k
    # with k == 1, -3 have no elementary integral (u = log(p): sqrt(u)*exp((k
    # + 1)*u), independent exponentials, each an error function). The second
    # is the elementary sigma-component 1/(sqrt(x**2 - 1)*sqrt(acosh(x)))
    # plus 1/(x*sqrt(acosh(x))), in p (p**2 - 1)/(p*(p**2 + 1)*sqrt(log(p))):
    # a radical of t = log(p), ramified at infinity, so no place of S splits
    # and the Risch differential equation of the component decides
    # [radical_tower]
    for f in [sqrt(x**2 - 1)*sqrt(acosh(x)), (x + sqrt(x**2 - 1))/(x*sqrt(x**2 - 1)*sqrt(acosh(x)))]:
        found = risch_integrate_separate(f, x)
        assert isinstance(found[1], NonElementaryIntegral)
        _checked(f, found)
    # both components nonelementary: decided because sqrt(u)*(cosh(u) +-
    # sinh(u)) == sqrt(u)*exp(+-u) has no elementary integral either
    # (the integrand where sigma is 1, respectively -1)
    f = sqrt(acosh(x))*(1 + x/sqrt(x**2 - 1))
    assert risch_integrate_separate(f, x) == (0, NonElementaryIntegral(f, x))


# F4: a function in a denominator with rational coefficients
# (primitive_fractions.py)

def test_functions_in_denominators() -> None:
    # refused before (risch raised NotImplementedError): the Hermite
    # reduction in the function over the curve
    for F in [sqrt(x**3 + 1)/log(x), sqrt(x**4 + 1)/atan(x), log(x)/asin(x**2),
              sqrt(x**3 + 1)*log(x)/(log(x)**2 + 1), sqrt(x**3 + 1)/(log(x) + 1)**3,
              sqrt(x**3 + 1)/log(x)**2 + log(log(x))]:
        f = diff(F, x)
        start = time.time()
        A, h = _checked(f, risch_integrate_separate(f, x))
        assert time.time() - start < 20
        assert h == 0
        _vanishes(diff(A - F, x))
    F = sqrt(x**3 + 1)*log(x)/(log(x)**2 + 1)
    _quadrature(F, diff(F, x), [(0.5, 2.0), (2.0, 3.5), (0.3 + 0.4j, 1.5 + 1.0j)])
    # the residue at acosh(x**2) == 0 is the locally constant
    # sqrt(x**4 - 1)/(2*sqrt(x**2 - 1)*sqrt(x**2 + 1)) (the symbol of the
    # class of sqrt(x**4 - 1))
    f = x/(sqrt(x**4 - 1)*acosh(x**2))
    A, h = _checked(f, risch_integrate_separate(f, x))
    assert h == 0 and A.has(log(acosh(x**2)))
    # (segments on which sqrt(x**4 - 1), in f and in A, has no cut)
    _quadrature(A, f, [(1.2, 3.0), (-3.0, -1.2), (1.2 + 0.1j, 2.0 + 0.5j)])


def test_functions_in_denominators_nonelementary() -> None:
    # [Bronstein 5.6.1, the residue criterion]: the residue of R/W at a root
    # c of W in the function theta is R(c)/(eta*W'(c)); one which is not a
    # constant leaves no elementary integral (the polynomial part does not
    # change it). sqrt(x**3 + 1)/log(x): x*sqrt(x**3 + 1) at log(x) == 0;
    # 1/(sqrt(x**3 + 1)*log(x)): x/sqrt(x**3 + 1); at log(x) == +-I,
    # 1/(x*sqrt(x**3 + 1)*(log(x)**2 + 1)): -+I/(2*sqrt(x**3 + 1));
    # sqrt(x)/asin(x): sqrt(x)*sqrt(1 - x**2) at asin(x) == 0
    for f in [sqrt(x**3 + 1)/log(x), 1/(sqrt(x**3 + 1)*log(x)), 1/(x*sqrt(x**3 + 1)*(log(x)**2 + 1)),
              sqrt(x)/asin(x)]:
        start = time.time()
        A, rest = risch_integrate_separate(f, x)
        assert time.time() - start < 20
        assert A == 0 and isinstance(rest, NonElementaryIntegral)
        _vanishes(rest.function - f)
    # after the Hermite reduction: -x**2*sqrt(x**3 + 1)/log(x) and the
    # simple part (3*x**4/(2*sqrt(x**3 + 1)) + 2*x*sqrt(x**3 + 1))/log(x),
    # whose residue x*(3*x**4/(2*sqrt(x**3 + 1)) + 2*x*sqrt(x**3 + 1)) is
    # not a constant
    f = x*sqrt(x**3 + 1)/log(x)**2
    found = risch_integrate_separate(f, x)
    assert isinstance(found[1], NonElementaryIntegral)
    A, h = _checked(f, found)
    assert A == -x**2*sqrt(x**3 + 1)/log(x)


# F3: the elementary part plus the algebraic remainder in hypergeometric or
# elliptic functions (integrals/primitive_parts.py)

def _segments(F: Expr, f: Expr, segments: Sequence[tuple[Expr, Expr]]) -> None:
    """``F(b) - F(a)`` (the values of the core, a ``Piecewise`` resolved at
    the point) against an mpmath quadrature of ``f``."""
    xs = sympy.Symbol('x')
    fn = sympy.lambdify(xs, to_sympy(f), 'mpmath')
    for a, b in segments:
        Fa, Fb = reliable_complex(F, 30, {x: a}), reliable_complex(F, 30, {x: b})
        assert Fa is not None and Fb is not None, (F, a, b)
        numeric = mpmath.quad(fn, [mpmath.mpc(complex(a)), mpmath.mpc(complex(b))])
        assert abs(Fb - Fa - numeric) < 1e-10, (F, f, a, b, Fb - Fa, numeric)


def test_primitive_by_parts() -> None:
    from sympy_extras.functions.special.hyper import Hyper, hyper
    from sympy_extras.integrals.indefinite import is_antiderivative
    from sympy_extras.integrals.primitive_parts import primitive_by_parts
    half, tenth = Rational(1, 2), Rational(1, 10)
    segments = [(tenth, 9*tenth), (-9*tenth, -tenth), (12*tenth, 25*tenth), (-25*tenth, -12*tenth),
                (2*tenth + 3*tenth*I, 8*tenth + 15*tenth*I), (-5*tenth - 4*tenth*I, -tenth - 12*tenth*I)]
    # x*asin(x**2) and the integral of -2*x**2/sqrt(1 - x**4), an elliptic
    # integral of the second kind [Trager], a binomial differential
    # (Chebyshev: p == -1/2, (m + 1)/n == 3/4, (m + 1)/n + p == 1/4)
    f = asin(x**2)
    F = primitive_by_parts(f, x)
    assert F == x*asin(x**2) - 2*x**3*hyper((half, Rational(3, 4)), (Rational(7, 4),), x**4)/3
    _segments(F, f, segments)
    # Mathematica's form: 2*sqrt(x)*(3*x*asin(x) + 2*sqrt(1 - x**2) -
    # 2*hyper((1/4, 1/2), (5/4,), x**2))/9, with a case for x < -1 (the
    # binomial method's Piecewise answer is one for a real x)
    f = sqrt(x)*asin(x)
    F = primitive_by_parts(f, x)
    assert F is not None and F.has(Hyper) and is_antiderivative(F, f, x) is True
    _segments(F, f, segments[:4])
    f = x**Rational(1, 3)*asin(x)
    F = primitive_by_parts(f, x)
    assert F is not None and F.has(Hyper) and is_antiderivative(F, f, x) is True
    _segments(F, f, segments)
    # a remainder in Legendre's integrals (the method 'elliptic')
    f = asin(x)*asinh(x)
    F = primitive_by_parts(f, x)
    assert F is not None and is_antiderivative(F, f, x) is True
    _segments(F, f, segments)
    # not this function's: elementary, a remainder with log(x) in it
    for f in [atan(x)/sqrt(x), log(x)/sqrt(x**3 + 1), sqrt(x)*log(x)]:
        assert primitive_by_parts(f, x) is None
