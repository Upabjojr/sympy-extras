"""The checks of the closed forms of hypergeometric sums, against the
sums of their terms."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, oo
from sympy_extras.core.add import add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.numbers import ComplexInfinity, NaN
from sympy_extras.concrete._sum_checks import partial_fraction_sum
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions import binomial, gamma, log

k = Symbol('k', integer=True)
n = Symbol('n', integer=True, nonnegative=True)
half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)


def _value(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, 120)
    assert value is not None, e
    return mpmath.mpc(value)


def test_infinite_sums_of_rational_functions() -> None:
    # the first four were nan (SymPy 1.14 too): hyperexpand takes the argument 1 in each term of its formula; the
    # others had log(1 - exp_polar(4*I*pi/3)), which has no numerical value
    assert (Sum(1/((k + half)*(k + 2)), (k, 0, oo)).doit() - Rational(2, 3) - 4*log(2)/3).expand() == 0
    for f in (1/((k + half)*(k + 2)), 1/((k + half)*(k + Rational(3, 2))*(k + 2)), 1/((k + quarter)*(k + third)*(k + 3*half)),
              gamma(k + half)*gamma(k + 1)/(gamma(k + 3*half)*gamma(k + 3)),
              1/((k + third)*(k + 2)), 1/((k + quarter)**2*(k + 3)), (-1)**k/((k + third)**2*(k + 2))):
        found = Sum(f, (k, 0, oo)).doit()
        assert not found.has(Sum, NaN), f
        with mpmath.workdps(30):
            terms = [_value(f.subs(k, j)) for j in range(400)]
            # Richardson's extrapolation of the partial sums (of their means for the alternating one)
            partial = {m: mpmath.fsum(terms[:m]) for m in (99, 100, 199, 200, 399, 400)}
            means = [(partial[m] + partial[m - 1])/2 if f.has((-1)**k) else partial[m] for m in (100, 200, 400)]
            first = [2*means[1] - means[0], 2*means[2] - means[1]]
            assert abs((4*first[1] - first[0])/3 - _value(found)) < 1e-5, (f, found)


def test_sum_at_one_with_cancelled_logarithms() -> None:
    # -6/25 - 4*log(2)/25 + pi**2/5 = 1.6230 in SymPy 1.14 too: hyperexpand cancelled log(1 - sqrt(z)) with
    # log(1 - z) at z = 1, whose difference tends to -log(2)
    found = Sum(1/((k + half)**2*(k + 3)), (k, 0, oo)).doit()
    with mpmath.workdps(30):
        want = mpmath.nsum(lambda j: 1/((j + mpmath.mpf(1)/2)**2*(j + 3)), [0, mpmath.inf])
        assert abs(_value(found) - want) < 1e-12


def test_rational_sum() -> None:
    assert partial_fraction_sum(1/(k + half), k, 0, oo) is None  # (divergent)
    assert partial_fraction_sum(k/(k + half), k, 0, oo) is None
    assert partial_fraction_sum(1/((k - 2)*(k + half)), k, 0, oo) is None  # (a pole in the range)
    assert partial_fraction_sum(1/(k**2 + 1), k, 0, oo) is None  # (no rational poles)
    found = partial_fraction_sum(1/((k - 2)*(k + half)), k, 3, n)
    assert found is not None
    for size in range(2, 8):  # (from the empty sum on)
        exact = add(*[Integer(1)/((j - 2)*(j + half)) for j in range(3, size + 1)])
        assert abs(_value(found.subs(n, size) - exact)) < 1e-30


def test_finite_sums_at_the_integers() -> None:
    # gamma(1 - n/2)/(gamma(1 - n)*gamma(n/2 + 1)) was the first one: undefined for every even n; the second one
    # had lerchphi(1, 1, n + 3), which is infinite
    z = Symbol('z')
    for f, low in (((-1)**k*binomial(n, k)**2, 0), (k/((k + 1)**2*(k + 3)), 1), (1/((k + third)*(k + 2)), 0),
                   ((-1)**k*binomial(n, k)**2, 1), ((-1)**k*binomial(n, k)/(k + z), 1)):
        found = Sum(f, (k, low, n)).doit()
        assert not found.has(Sum), f
        for size in range(1, 8):
            at = found.subs(n, size).subs(z, Rational(7, 5))
            assert not at.has(NaN, ComplexInfinity)
            exact = add(*[f.subs(n, size).subs(k, j).subs(z, Rational(7, 5)) for j in range(low, size + 1)])
            assert abs(_value(at - exact)) < 1e-30, (f, found, size)
    assert Sum((-1)**k*binomial(n, k)**2, (k, 0, n)).doit().subs(n, 0) == 1
    assert not Sum(1/((k + third)*(k + 2)), (k, 0, n)).doit().has(I)


def test_binomial_theorem_at_zero() -> None:
    # b**n*(1 + z/b)**n, undefined at b = 0, where the sum is z**n
    b, z = Symbol('b'), Symbol('z')
    assert Sum(binomial(n, k)*z**k*b**(n - k), (k, 0, n)).doit() == (b + z)**n


def test_empty_sums() -> None:
    # n*(2**n/n - 1/n) and a formula with (z + 1)/(n*z), undefined for n = 0, where the sums are empty
    z = Symbol('z')
    assert Sum(binomial(n, k), (k, 1, n + 1)).doit() == 2**n - 1
    assert Sum(binomial(n, k), (k, 1, n)).doit().subs(n, 0) == 0
    found = Sum((-1)**k*binomial(n, k)/(k + z), (k, 1, n)).doit()
    for size in range(4):
        exact = add(*[((-1)**k*binomial(n, k)/(k + z)).subs(n, size).subs(k, j) for j in range(1, size + 1)])
        assert abs(_value((found - exact).subs(z, Rational(7, 5)).subs(n, size))) < 1e-25
