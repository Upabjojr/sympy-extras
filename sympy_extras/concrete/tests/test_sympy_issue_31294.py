"""The findings of sympy/sympy#31294 (sympy.stats) on the sums behind the
moments and the distribution functions, checked against the terms added
one by one and against mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.concrete.gosper import gosper_sum
from sympy_extras.concrete.karr import karr_sum, summation
from sympy_extras.concrete.summations import summation as native_summation
from sympy_extras.core import Expr, Integer, Rational, Symbol, oo, pi
from sympy_extras.functions import binomial, ceiling, exp, factorial, floor, harmonic
from sympy_extras.functions.special.beta_functions import beta

k = Symbol('k')
z = Symbol('z', real=True)
HALF = Rational(1, 2)


def _value(e: object) -> complex:
    assert isinstance(e, Expr)
    return complex(e.evalf())


def test_infinite_moments() -> None:
    # D1: the mean of a Yule-Simon distribution, sum(k*rho*beta(k, rho + 1)), is oo for rho <= 1; it was
    # 1 - oo*beta(oo, 3/2) for rho = 1/2
    assert summation(k*beta(k, 3*HALF)/2, (k, 1, oo)) == oo
    assert summation(k**2*beta(k, 5*HALF), (k, 1, oo)) == oo
    # (at rho = -1/2 the terms do not even form a distribution, but diverge)
    assert summation(beta(k, HALF), (k, 1, oo)) == oo
    # the partial sums grow as sqrt(n)
    partial = [mpmath.nsum(lambda j: j*mpmath.beta(j, 1.5)/2, [1, n], method='d') for n in (100, 400)]
    assert 1.9 < partial[1]/partial[0] < 2.3
    # convergent ones: rho = 3/2 has the mean rho/(rho - 1) = 3
    assert summation(3*HALF*k*beta(k, 5*HALF), (k, 1, oo)) == 3


def test_antidifferences_at_infinity_by_limits() -> None:
    # oo was substituted: nan
    assert karr_sum(k**2/2**k, (k, 1, oo)) == 6
    assert karr_sum(harmonic(k)/(k*(k + 1)), (k, 1, oo)) == pi**2/6
    assert abs(sum(mpmath.harmonic(j)/(j*(j + 1)) for j in range(1, 4000)) - mpmath.pi**2/6) < 3e-3
    assert karr_sum(harmonic(k), (k, 1, oo)) == oo
    assert karr_sum(2**k*k, (k, -oo, -1)) == -2
    w = Symbol('w')
    # oo/(w**2 + oo*w + oo)
    assert karr_sum(1/((k + w)*(k + w + 1)), (k, 1, oo), special_values=False) == 1/(w + 1)
    # no limit, or none known for a parameter of unknown size: (w**oo - w)/(w - 1)
    assert karr_sum((-1)**k*k, (k, 1, oo)) is None
    assert karr_sum(w**k, (k, 1, oo)) is None
    assert gosper_sum(k*beta(k, 3*HALF), (k, Integer(1), oo)) == oo


def test_sums_up_to_floor() -> None:
    # C10: the distribution function of the sum of two uniform variables (a hang in SymPy for three) raised
    # CoercionFailed; it stays a sum, the density of the sum of three has a closed form
    x = Symbol('x', real=True)
    cases: list[tuple[Expr, Expr]] = [((-1)**k*binomial(2, k)*(z - k)**2/2, floor(z)),
                                      ((-1)**k*binomial(3, k)*(z - k)**2/2, floor(z)),
                                      (1/(k + 1), ceiling(z/2)), (k*x**k, ceiling(z/2))]
    for f, top in cases:
        value = native_summation(f, (k, 0, top))
        for point in (Rational(3, 10), Rational(3, 2), Rational(21, 10), Rational(33, 5)):
            rule = {z: point, x: Rational(3, 7)}
            last = top.subs(z, point)
            assert isinstance(last, Integer)
            direct = sum(_value(f.subs(rule).subs(k, j)) for j in range(last.p + 1))
            assert abs(_value(value.subs(rule)) - direct) < 1e-9, (f, top, point)


def test_moments_which_were_right() -> None:
    # D14: the mean of a Poisson variable above 2, by the terms
    top = summation(k*2**k*exp(-2)/factorial(k), (k, 3, oo))
    bottom = summation(2**k*exp(-2)/factorial(k), (k, 3, oo))
    terms = [mpmath.mpf(2)**j/mpmath.factorial(j) for j in range(60)]
    direct = sum(j*terms[j] for j in range(3, 60))/sum(terms[3:])
    assert abs(_value(top/bottom) - complex(direct)) < 1e-12
