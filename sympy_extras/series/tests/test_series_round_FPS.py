"""Regression tests of the series round, task FPS (formal power series):
each test fails on the code before the round. The series are checked
against the functions evaluated by mpmath at high precision (the error of
the truncation shrinking like the next order) or against coefficients
known from the literature (DLMF), never against the code under test."""
from __future__ import annotations

from fractions import Fraction
from math import comb
from typing import Callable, Optional

import mpmath

from sympy_extras.core import Expr, I, Integer, O, Rational, Symbol, add, expand, nan, oo, zoo
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value, to_complex
from sympy_extras.functions import (atan, bernoulli, besseli, besselj, cos, cosh, cot, coth, digamma, erf, erfc, erfi, exp,
                                    factorial,
                                    harmonic, hyper, lambertw, log, loggamma, lowergamma, polygamma, rf, sec, sech, sin,
                                    sinh, tan, tanh, uppergamma, zeta)
from sympy_extras.polys.polytools import cancel
from sympy_extras.series.formal import FormalPowerSeries, fps

x = Symbol('x')


def _series(e: Expr) -> FormalPowerSeries:
    assert isinstance(e, FormalPowerSeries), e
    return e


def test_essential_singularities_are_refused() -> None:
    # the bug: the limits of the derivatives of exp(-1/w) from the right are all 0, so the exponentially
    # small part of a function was dropped: fps(exp(-x), x, oo) was the zero series, fps(exp(-1/x) + x) the
    # series x, fps(erfc(x), x, oo) zero (at x = 1/8 exp(-8) = 3.4e-4 is not 0)
    for f, point in ((exp(-x), oo), (exp(-1/x) + x, 0), (erfc(x), oo), (erfc(x) + 1/x, oo)):
        assert fps(f, x, point) == f, f
    assert abs(to_complex(exp(-1/x).subs(x, 0.125)) - complex(mpmath.exp(-8))) < 1e-12
    # the expansions of functions of bounded arguments stay
    t = _series(fps(exp(1/x), x, oo)).truncate(3)
    assert t.removeO() == 1 + 1/x + 1/(2*x**2) and t.getO() == O(x**-3, (x, oo))


def _bernoulli_numbers(count: int) -> list[Fraction]:
    """B_0, ..., B_(count - 1) (B_1 = -1/2) by sum_{k <= m} binomial(m + 1, k) B_k = 0."""
    B: list[Fraction] = []
    for m in range(count):
        B.append(Fraction(1) if m == 0 else -sum((Fraction(comb(m + 1, k)) * B[k] for k in range(m)), Fraction(0))
                 / (m + 1))
    return B


def _taylor(f: Expr, n: int) -> list[Expr]:
    """The first ``n`` Taylor coefficients of ``f`` at 0 by exact differentiation (the limit at a removable
    singularity)."""
    from sympy_extras.core.limits import limit
    found: list[Expr] = []
    d = f
    for i in range(n):
        if i:
            d = d.diff(x)
        value = d.subs(x, 0)
        found.append((limit(d, x, 0) if value.has(nan, zoo) else value) / factorial(i))
    return found


def _coefficients(s: FormalPowerSeries, n: int, power: Expr = Integer(0)) -> list[Expr]:
    """The coefficients of ``x**(i + power)``, ``i < n``, of the truncation."""
    p = expand(s.polynomial(n) * x**(-power))
    return [p.coeff(x, i) for i in range(n)]


def _error_order(s: FormalPowerSeries, n: int, reference: Callable[[mpmath.mpc], mpmath.mpc], h: complex,
                 values: Optional[dict[Symbol, Expr]] = None) -> float:
    """``log2`` of the ratio of the errors of the truncation before ``x**n`` at ``h`` and ``h/2`` (at 40
    digits): about the order of the first term left out."""
    p = s.polynomial(n)
    if values:
        p = p.subs(values)
    errors: list[mpmath.mpf] = []
    with working_digits(40):
        for scale in (1, 2):
            re_, im_ = Fraction(h.real).limit_denominator(1000), Fraction(h.imag).limit_denominator(1000)
            point = (Rational(re_.numerator, re_.denominator) + I*Rational(im_.numerator, im_.denominator))/scale
            approximation = numeric_value(p.subs(x, point), 160)
            assert approximation is not None
            exact = mpmath.mpc(mpmath.mpf(re_.numerator)/re_.denominator, mpmath.mpf(im_.numerator)/im_.denominator)/scale
            errors.append(abs(approximation - reference(exact)))
        return float(mpmath.log(errors[0]/errors[1], 2))


def test_bernoulli_and_euler_families() -> None:
    # the bug: fps refused tan, cot, sec, csc, their hyperbolic counterparts and x/(exp(x) -+ 1), whose
    # coefficients are no hypergeometric terms (DLMF 4.19, 4.33, 24.2.1: the Bernoulli and Euler numbers)
    for f in (tan(x), sec(x), tanh(2*x), sech(x), log(cos(x)), log(cosh(3*x)), 1/cos(x)**2, sech(2*x)**2):
        s = _series(fps(f, x))
        assert _coefficients(s, 12) == _taylor(f, 12), f
    references: list[tuple[Expr, Callable[[mpmath.mpc], mpmath.mpc]]] = [
        (x/sin(x), lambda z: z/mpmath.sin(z)), (x*cot(x), lambda z: z*mpmath.cot(z)),
        (x*coth(x), lambda z: z*mpmath.coth(z)), (x/sinh(x), lambda z: z/mpmath.sinh(z))]
    for f, reference in references:
        s = _series(fps(f, x))
        for h in (0.3, 0.2 + 0.2j):
            assert _error_order(s, 12, reference, h) > 11, f
    # the Laurent series: the terms of negative degree
    s = _series(fps(1/sin(x), x))
    assert s.truncate(4) == 1/x + x/6 + 7*x**3/360 + O(x**4)
    s = _series(fps(cot(2*x), x))
    assert s.truncate(4) == 1/(2*x) - 2*x/3 - 8*x**3/45 + O(x**4)
    s = _series(fps(1/sinh(2*x)**2, x))
    assert s.truncate(5) == 1/(4*x**2) - Rational(1, 3) + 4*x**2/15 - 32*x**4/189 + O(x**5)
    # x/(exp(x) - 1) = sum B_n x**n/n! (B_1 = -1/2), x/(exp(x) + 1) = x/(exp(x) - 1) - 2*x/(exp(2*x) - 1)
    B = _bernoulli_numbers(30)
    s = _series(fps(x/(exp(x) - 1), x))
    assert _coefficients(s, 30) == [Rational(b.numerator, b.denominator)/factorial(i) for i, b in enumerate(B)]
    s = _series(fps(x/(exp(x) + 1), x))
    assert _coefficients(s, 30) == [Rational(b.numerator, b.denominator)*(1 - 2**i)/factorial(i)
                                    for i, b in enumerate(B)]
    # the general term itself: the coefficient of x**(2*n - 1) of tan(x)
    n = Symbol('n', integer=True, positive=True)
    s = _series(fps(tan(x), x))
    term = s.ak.formula.subs(s.ak.variables[0], 2*n - 1)
    assert all(term.subs(n, j) == (-1)**(j - 1)*4**j*(4**j - 1)*bernoulli(2*j)/factorial(2*j) for j in range(1, 12))


def test_bessel_hypergeometric_and_incomplete_gamma_families() -> None:
    # the bug: fps refused the Bessel functions (simpleDE finds no equation: their derivatives are not
    # rationally independent), hyper and lowergamma; DLMF 10.2.2, 10.25.2, 16.2.1, 8.7.1
    nu, a, b, c = Symbol('nu'), Symbol('a'), Symbol('b'), Symbol('c')
    s = _series(fps(besselj(0, x), x))
    assert _coefficients(s, 20) == [(-1)**(i//2)/(4**(i//2)*factorial(i//2)**2) if i % 2 == 0 else 0 for i in range(20)]
    s = _series(fps(besseli(1, 2*x), x))
    assert _coefficients(s, 20) == [1/(factorial((i - 1)//2)*factorial((i + 1)//2)) if i % 2 else 0 for i in range(20)]
    # an order which is a symbol: x**nu times a power series in x**2
    s = _series(fps(besselj(nu, x), x))
    third: dict[Symbol, Expr] = {nu: Rational(1, 3)}
    for h in (0.25, 0.25j, 0.2 + 0.15j):
        assert _error_order(s, 12, lambda z: mpmath.besselj(mpmath.mpf(1)/3, z), h, third) > 11
    s = _series(fps(hyper([a, b], [c], x), x))
    k = s.ak.variables[0]
    assert all(cancel(s.ak.formula.subs(k, j) - rf(a, j)*rf(b, j)/(rf(c, j)*factorial(j))) == 0 for j in range(8))
    s = _series(fps(hyper([1, 1], [2], -x**2), x))     # log(1 + x**2)/x**2
    assert _coefficients(s, 20) == [Rational((-1)**(i//2), i//2 + 1) if i % 2 == 0 else 0 for i in range(20)]
    s = _series(fps(lowergamma(a, x), x))
    for h in (0.25, -0.25 + 0.1j):
        assert _error_order(s, 10, lambda z: mpmath.gammainc(mpmath.mpf(1)/3, 0, z), h, {a: Rational(1, 3)}) > 9
    s = _series(fps(uppergamma(a, x), x))
    assert _error_order(s, 10, lambda z: mpmath.gammainc(mpmath.mpf(5)/2, z), 0.25, {a: Rational(5, 2)}) > 9


def test_lambert_w_by_lagrange_inversion() -> None:
    # the bug: fps refused LambertW; W(z) = sum (-n)**(n - 1)*z**n/n! (Lagrange inversion of w*exp(w)), and
    # H(W(z)) by the Lagrange-Bürmann formula: W(z)**2 = sum 2*(-n)**(n - 2)*z**n/(n - 2)!/n,
    # exp(a*W(z)) = sum a*(a - n)**(n - 1)*z**n/n! (DLMF 4.13.5, the generating function of the
    # Abel polynomials)
    s = _series(fps(lambertw(x), x))
    assert _coefficients(s, 30) == [0] + [Integer(-n)**(n - 1)/factorial(n) for n in range(1, 30)]
    s = _series(fps(lambertw(2*x)**2, x))
    assert _coefficients(s, 20) == [0, 0] + [2*Integer(-n)**(n - 2)*2**n/(n*factorial(n - 2)) for n in range(2, 20)]
    s = _series(fps(exp(3*lambertw(x)), x))
    assert _coefficients(s, 20) == [1] + [3*Integer(3 - n)**(n - 1)/factorial(n) for n in range(1, 20)]
    for h in (0.1, 0.1j, -0.15):
        assert _error_order(s, 12, lambda z: mpmath.exp(3*mpmath.lambertw(z)), h) > 11


def test_gamma_family_at_one() -> None:
    # the bug: fps refused loggamma(1 + x), digamma(1 + x), polygamma(1, 1 + x) (DLMF 5.7.3, 5.15.1)
    from sympy_extras.core import EulerGamma
    s = _series(fps(loggamma(1 + x), x))
    assert _coefficients(s, 10) == [0, -EulerGamma] + [(-1)**n*zeta(n)/n for n in range(2, 10)]
    s = _series(fps(digamma(1 + x), x))
    assert _coefficients(s, 10) == [-EulerGamma] + [(-1)**(n + 1)*zeta(n + 1) for n in range(1, 10)]
    s = _series(fps(polygamma(1, 1 + x), x))
    assert _coefficients(s, 10) == [(-1)**n*(n + 1)*zeta(n + 2) for n in range(10)]


def test_holonomic_route() -> None:
    # the bug: fps refused products of Bessel functions; their equation of least order (the closure of
    # D-finite functions) has a recurrence of two terms. J0(x)**2 = sum (-1)**n binomial(2n, n) (x/2)**(2n)/n!**2
    # (DLMF 10.8.3), J0(x)*I0(x) = sum (-1)**n (x/2)**(4n)/(n!**2*(2n)!)*... checked by the Cauchy products
    J = [(-1)**(i//2)/(4**(i//2)*factorial(i//2)**2) if i % 2 == 0 else Integer(0) for i in range(24)]
    Ib = [1/(4**(i//2)*factorial(i//2)**2) if i % 2 == 0 else Integer(0) for i in range(24)]

    def cauchy(u: list[Expr], v: list[Expr]) -> list[Expr]:
        return [add(*[u[i]*v[m - i] for i in range(m + 1)]) for m in range(len(u))]

    assert _coefficients(_series(fps(besselj(0, x)**2, x)), 24) == cauchy(J, J)
    assert _coefficients(_series(fps(besselj(0, x)*besseli(0, x), x)), 24) == cauchy(J, Ib)


def test_finite_sums_in_coefficients_are_written_out() -> None:
    # the bug: the coefficients of a d'Alembertian solution, nested sums at an integer index, were summed
    # symbolically: the x**2 term of atan(x)**2 was x**2*(lerchphi(-1, 1, 2)/2 + log(2)/2 + 1/2) (equal to x**2),
    # and the series took more than 90 s. atan(x)**2 = sum (-1)**(n + 1) (H(2n) - H(n)/2) x**(2n)/n
    s = _series(fps(atan(x)**2, x))
    expected = [Integer(0)]*16
    for m in range(1, 8):
        expected[2*m] = (-1)**(m + 1)*(harmonic(2*m) - harmonic(m)/2)/m
    assert _coefficients(s, 16) == expected


def test_symbolic_multiples_of_series_are_series() -> None:
    # the bug: a*fps(exp(x)) was the product of a and the series (the operators of the expressions took
    # precedence), so that a*fps(exp(x)) - fps(cos(x)) was no series
    a = Symbol('a')
    s = _series(a*_series(fps(exp(x), x)) - _series(fps(cos(x), x)))
    assert s.function == a*exp(x) - cos(x)
    assert expand(s.polynomial(4) - (a - 1 + a*x + (a + 1)*x**2/2 + a*x**3/6)) == 0
    assert isinstance(a - _series(fps(sin(x), x)), FormalPowerSeries)


def test_error_functions_away_from_zero() -> None:
    # erf, erfc and erfi at a point other than 0 were unevaluated (a recurrence of three terms); the coefficients
    # are now those of the derivatives of exp(-z**2), Hermite polynomials
    for f in (erf(1 + x), erfc(Rational(1, 2) - 2*x), erfi(x - 1), 3*x*erf(x + 2)):
        s = _series(fps(f, x))
        assert _coefficients(s, 10) == _taylor(f, 10), f
    # at a symbolic point: erf(a) + 2*exp(-a**2)*(x - a)/sqrt(pi) - 2*a*exp(-a**2)*(x - a)**2/sqrt(pi) + ...
    a = Symbol('a')
    s = _series(fps(erf(x), x, a))
    for v in (Integer(0), Rational(3, 2), -1 + I):
        p = expand(s.polynomial(8).subs(a, v).subs(x, x + v))
        assert all(expand(p.coeff(x, i) - t) == 0 for i, t in enumerate(_taylor(erf(x + v), 8))), v


def test_sums_with_a_named_function() -> None:
    # fps(exp(x) + tan(x)) was exp(x) + tan(x) unevaluated (tan(x) had no formula)
    f = exp(x) + tan(x)
    assert _coefficients(_series(fps(f, x)), 12) == _taylor(f, 12)


def test_exponentials_of_exponentials_by_bell_polynomials() -> None:
    # exp(exp(x) - 1) was unevaluated: its coefficients are bell(k)/k! (a recurrence over all the earlier terms)
    for f in (exp(exp(x) - 1), exp(2*exp(-3*x**2)), x*exp(exp(x)/2)):
        assert _coefficients(_series(fps(f, x)), 12) == _taylor(f, 12), f
    a = Symbol('a')
    s = _series(fps(exp(a*(exp(x) - 1)), x))
    for v in (Integer(-2), Rational(1, 3)):
        p = expand(s.polynomial(8).subs(a, v))
        assert all(expand(p.coeff(x, i) - t) == 0 for i, t in enumerate(_taylor(exp(v*(exp(x) - 1)), 8))), v
