"""Tests of the indefinite integration through G-functions (task MH of the
Meijer G-function work): antiderivatives right off the positive axis
(:mod:`sympy_extras.integrals.meijer_branches`), sums, polynomials times
G-functions and products integrated by parts
(:mod:`sympy_extras.integrals.meijer_products`). Every antiderivative is
checked by its derivative at positive, negative and complex points, some by
quadrature along a segment of the complex plane (mpmath)."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_value
from sympy_extras.core import I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.evalf import to_complex
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.core.relational import Ne
from sympy_extras.functions import (Chi, Ci, Ei, Si, besselj, cos, erf, exp, expint, log, lowergamma, meijerg, sin,
                                    sinh)
from sympy_extras.functions.elementary.exponential import ExpPolar, exp_polar
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.error_functions import EiNode, Expint
from sympy_extras.functions.special.gamma_functions import LowerGamma
from sympy_extras.functions.special.hyper import MeijerG
from sympy_extras.integrals.meijer_branches import (_normalized, constants, continued, exponential_integrals_as,
                                                     in_integrand_terms, monomial, unchanged_by_continuation)
from sympy_extras.integrals.meijer_products import expanded_terms, integrate_by_parts, power_antiderivative
from sympy_extras.integrals.meijerint import meijerint_indefinite

x = Symbol('x')
a = Symbol('a')

#: points on both sides of the cuts, on the negative axis and off the real line
POINTS: tuple[Expr, ...] = (Rational(1, 3), Integer(3), Integer(-3), Rational(-1, 2), 2 + I / 10, -1 + I, -2 - 3 * I,
                            5 * I, -I / 3)


def _found(f: Expr) -> Expr:
    found = meijerint_indefinite(f, x)
    assert found is not None, f
    assert found[1] is true
    return found[0]


def _wrong_points(F: Expr, f: Expr, values: Optional[dict[Symbol, Expr]] = None) -> list[Expr]:
    """The points of :data:`POINTS` at which ``F' - f`` is not zero (``f``
    defined there)."""
    wrong: list[Expr] = []
    derivative = F.diff(x)
    for point in POINTS:
        at: dict[Symbol, Expr] = dict(values or {})
        at[x] = point
        value = reliable_value(f, 20, at)
        if value is None:
            continue
        residual = reliable_value(derivative - f, 20, at)
        if residual is None or abs(to_complex(residual)) > 1e-12 * max(1.0, abs(to_complex(value))):
            wrong.append(point)
    return wrong


def _quadrature(F: Expr, f: Callable[[mpmath.mpc], mpmath.mpc], start: complex, end: complex) -> bool:
    """``F(end) - F(start)`` against the integral of ``f`` (written with
    mpmath's functions) along the segment, by mpmath's quadrature."""
    total = complex(mpmath.quad(lambda t: f(start + (end - start) * t) * (end - start), [0, 1]))
    upper = reliable_value(F, 20, {x: _rational(end.real) + I * _rational(end.imag)})
    lower = reliable_value(F, 20, {x: _rational(start.real) + I * _rational(start.imag)})
    assert upper is not None and lower is not None
    return abs(to_complex(upper) - to_complex(lower) - total) < 1e-8 * max(1.0, abs(total))


def _rational(v: float) -> Expr:
    """``v``, a binary fraction, as a rational number."""
    return Rational(int(v * 2**20), 2**20)


def test_entire_integrand_continued() -> None:
    # erf(x**3) was refused for a complex x (its lowergamma(2/3, x**6) is wrong
    # off |arg(x)| < pi/6), sin(x)*besselj(0, x) too (a G-function of x**(-2)
    # on the principal sheet): both are now entire, as the integrands
    F = _found(erf(x**3))
    assert F.has(LowerGamma) and not _wrong_points(F, erf(x**3))
    assert _quadrature(F, lambda z: mpmath.erf(z**3), 0.25, 1.0 + 1.25j)
    assert _quadrature(F, lambda z: mpmath.erf(z**3), -0.5 + 0.5j, -1.5 - 0.25j)
    f = sin(x) * besselj(0, x)
    F = _found(f)
    assert not F.has(MeijerG) and not _wrong_points(F, f)
    # the antiderivative is x*(besselj(0, x)*sin(x) - besselj(1, x)*cos(x)) + C
    G = x * (besselj(0, x) * sin(x) - besselj(1, x) * cos(x))
    for point in (Rational(1, 2), -2 + I, 3 * I):
        difference = reliable_value(F - G, 20, {x: point})
        assert difference is not None and abs(to_complex(difference)) < 1e-15


def test_branch_of_the_integrand() -> None:
    # refused for an x not known positive: the forms of the positive axis,
    # x*Ei(x*exp_polar(I*pi)) - I*pi*x + exp(-x) for Ei(-x) (derivative
    # Ei(-x) + I*pi for x < 0), -2*sqrt(x)*expint(1, x/2) + ... for
    # Ei(-x/2)/sqrt(x) (expint(1, u) is -Ei(-u) for u > 0 only),
    # x*log(x**4)/2 for Ci(x**2), x**(8/3) for x*besselj(1/3, x**2)
    F = _found(Ei(-x))
    assert F == x * Ei(-x) + exp(-x)
    for f in (x**2 * Ei(-7 * x / 5), Ei(-x / 2) / sqrt(x), Ci(x**2), x * Chi(x**2), x * besselj(Rational(1, 3), x**2)):
        F = _found(f)
        assert not F.has(ExpPolar) and not _wrong_points(F, f), (f, F)
    assert _found(x * Chi(x**2)) == x**2 * Chi(x**2) / 2 - sinh(x**2) / 2


def test_pieces_of_a_piecewise() -> None:
    # Piecewise((acosh(x - I), Abs((x - I)**2) > 1), (-I*asin(x - I), True))
    # was refused: the pieces hold on parts of the line x - I > 0 only;
    # log(u + sqrt(u**2 - 1)) has the derivative 1/sqrt(u**2 - 1) wherever
    # the radical is analytic
    f = 1 / sqrt((x - I)**2 - 1)
    F = _found(f)
    assert not isinstance(F, Piecewise) and not _wrong_points(F, f)
    # (a segment on one side of the cuts of the integrand, re(x) = 0 and the
    # segment from -1 + I to 1 + I)
    assert _quadrature(F, lambda z: 1 / mpmath.sqrt((z - 1j)**2 - 1), 2.0 + 0.5j, 0.5 - 1.5j)
    # Ei(x) was Piecewise((x*Ei(x) - exp(x), Abs(x) < 1), (<two G-functions> + x*Ei(x) + I*pi*x - exp(x), True)),
    # found in 147 s, the numerical checks of the G-functions; its first piece is right everywhere
    assert _found(Ei(x)) == x * Ei(x) - exp(x)


def test_products_by_parts() -> None:
    # the products of two G-functions were refused
    F = _found(x * exp(-x**2) * erf(x))
    assert F == sqrt(2) * erf(sqrt(2) * x) / 4 - exp(-x**2) * erf(x) / 2
    # the integrand again among the terms of G*h' (lambda = 1 and 2)
    assert _found(exp(-x**2) * erf(x)) == sqrt(pi) * erf(x)**2 / 4
    assert _found(exp(-x**2) * erf(x)**2) == sqrt(pi) * erf(x)**3 / 6
    assert _found(sin(x) * Si(x)) == -cos(x) * Si(x) + Si(2 * x) / 2
    for f in (erf(x)**2, x * erf(x)**2, exp(-x) * Ei(x)):
        F = _found(f)
        assert not _wrong_points(F, f), (f, F)
    assert _quadrature(_found(x * erf(x)**2), lambda z: z * mpmath.erf(z)**2, -1.0 + 0.5j, 1.5 - 0.75j)


def test_polynomial_times_g_functions() -> None:
    # (x + 1)*sin(x) and the others were refused: the integrand is not one
    # G-function times a power
    for f in ((x + 1) * sin(x), (x**2 + 2 * x + 3) * besselj(0, x), (x + 1)**2 * erf(x**3),
              sin(x) + x * besselj(0, x)):
        F = _found(f)
        assert not _wrong_points(F, f), (f, F)


def test_powers_and_parameters() -> None:
    # x**a was a Piecewise on |x| < 1 with G-functions; SymPy's case a = -1
    F = _found(x**a)
    assert F == Piecewise((x**(a + 1) / (a + 1), Ne(a, -1)), (log(x), true))
    assert _found(Integer(3)) == 3 * x
    # x**a*erf(x) was refused; by parts, generic in a (the case a = -1 is
    # indefinite_integral's), right at negative and fractional a
    f = x**a * erf(x)
    F = _found(f)
    for value in (Rational(3, 7), Rational(-1, 2), Rational(-5, 2), Integer(2)):
        assert not _wrong_points(F.subs(a, value), f.subs(a, value)), value


def test_monomial() -> None:
    assert monomial(7 * x**6 * exp_polar(I * pi) / 5, x) == (pi, Rational(7, 5), Integer(6))
    assert monomial(x, x) == (Integer(0), Integer(1), Integer(1))
    for u in (x + 1, sin(x), x**x, Integer(2)):
        assert monomial(u, x) is None


def test_rewritings() -> None:
    # the continuation of the positive axis: x**6 has the argument 6*arg(x)
    assert continued(lowergamma(Rational(2, 3), x**6), x) == x**4 * (x**6)**Rational(-2, 3) \
        * lowergamma(Rational(2, 3), x**6)
    assert continued(log(x**2) / 2, x) == log(x)
    assert continued(sqrt(x**2), x) == x
    # the principal branches with the constants of the positive axis:
    # Ei(x*exp_polar(I*pi)) = Ei(-x) + I*pi for x > 0; (x**6)**(2/3) is
    # x**4 there
    assert constants(Ei(x * exp_polar(I * pi)), x) == Ei(-x) + I * pi
    assert constants((x * exp_polar(-I * pi))**Rational(1, 3), x) == x**Rational(1, 3) * exp(-I * pi / 3)
    assert constants((x**6)**Rational(2, 3), x) == (x**6)**Rational(2, 3)
    assert constants(Ei(-x), x) == Ei(-x)
    # E_1 and Ei
    assert exponential_integrals_as(expint(1, x / 2), EiNode) == I * pi - Ei(x * exp_polar(I * pi) / 2)
    assert constants(exponential_integrals_as(expint(1, x / 2), EiNode), x) == -Ei(-x / 2)
    assert exponential_integrals_as(Ei(x), Expint) == I * pi - expint(1, x * exp_polar(-I * pi))
    # the logarithms and powers in the monomial of the integrand
    assert in_integrand_terms(x * log(x**4) / 2, Ci(x**2), x) == x * log(x**2)
    assert in_integrand_terms(x**Rational(8, 3), besselj(Rational(1, 3), x**2), x) == x**2 * (x**2)**Rational(1, 3)
    assert unchanged_by_continuation(erf(x**3), x)
    assert not unchanged_by_continuation(Ei(-x), x)


def test_normalized_parameters() -> None:
    half = Rational(1, 2)
    # the pairs which cancel, and b_h exchanged with b_k when b_k - b_h is a positive integer
    parameters, factor = _normalized(([Rational(3, 4)], [half], [half, -half], [half, Integer(0)]))
    assert parameters == ([Rational(3, 4)], [], [half], [-half, Integer(0)]) and factor == -1
    # the G-function is the same: at z = 2/3
    g = meijerg([Rational(3, 4)], [], [-half], [half, Integer(0)], Rational(2, 3))
    h = meijerg([Rational(3, 4)], [], [half], [-half, Integer(0)], Rational(2, 3))
    first, second = reliable_value(g, 20), reliable_value(-h, 20)
    assert first is not None and second is not None
    assert abs(to_complex(first) - to_complex(second)) < 1e-15


def test_expanded_terms_and_powers() -> None:
    assert expanded_terms((x**2 + 1) * besselj(0, x), x) == [besselj(0, x), x**2 * besselj(0, x)]
    assert expanded_terms(sin(x) * cos(x) / x, x) == [sin(2 * x) / (2 * x)]
    assert expanded_terms(x * besselj(0, x), x) is None
    assert power_antiderivative(3 * x**a, x) == 3 * x**(a + 1) / (a + 1)
    assert power_antiderivative(2 / x, x) == 2 * log(x)
    assert power_antiderivative(Integer(5), x) == 5 * x
    assert power_antiderivative(sin(x), x) is None
    # by parts with a given integrator
    assert integrate_by_parts(exp(-x**2) * erf(x), x, lambda g: meijerint_indefinite(g, x)) \
        == (sqrt(pi) * erf(x)**2 / 4, true)
    assert integrate_by_parts(besselj(0, x) * exp(-x), x, lambda g: meijerint_indefinite(g, x)) is None


def test_positive_x_unchanged() -> None:
    # for a positive x the forms of the positive axis stay
    p = Symbol('p', positive=True)
    found = meijerint_indefinite(erf(p**3), p)
    assert found is not None and found[0] == p * erf(p**3) - lowergamma(Rational(2, 3), p**6) / sqrt(pi)
    found = meijerint_indefinite(p * besselj(0, p), p)
    assert found == (p * besselj(1, p), true)
