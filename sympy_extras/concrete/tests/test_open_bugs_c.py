"""Regression tests of the open bugs of group C (2026-12) on sums: each
names the SymPy issue or the audit item, and the values are checked
against direct summation or mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.products import product
from sympy_extras.concrete.summations import summation
from sympy_extras.functions import binomial, factorial, gamma
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.sets.sets import Interval

k, m, a = Symbol('k'), Symbol('m'), Symbol('a')


def test_sympy_31943_sum_of_binomials_to_a_symbolic_limit() -> None:
    # summation(binomial(6, k), (k, 0, m)) was left unevaluated
    found = summation(binomial(6, k), (k, 0, m))
    assert isinstance(found, Piecewise)
    for v in range(-4, 10):
        expected = sum(mpmath.binomial(6, j) for j in range(0, v + 1))
        assert found.subs(m, Integer(v)) == Integer(int(expected)), v
    # Karr's convention with both limits symbolic, the support shifted
    f = k*2**k*binomial(4, k - 1)
    both = summation(f, (k, a, m))
    for lo in range(-3, 7):
        for hi in range(-3, 7):
            assert both.subs({a: Integer(lo), m: Integer(hi)}) == summation(f, (k, Integer(lo), Integer(hi))), (lo, hi)
    assert summation(binomial(5, k), (k, -oo, oo)) == 32


def test_sympy_14587_sum_over_an_interval() -> None:
    # the limits (x, Interval.open(2, 5)) raised ValueError (SymPy took the
    # ends 2 and 5 of the open interval)
    x = Symbol('x')
    assert Sum(x, (x, Interval(2, 5, True, True))) == Sum(x, (x, 3, 4))
    assert summation(x, (x, Interval(2, 5, True, True))) == 7
    assert summation(x, (x, Interval(2, 5))) == 14
    assert summation(x, (x, Interval(Rational(3, 2), Rational(11, 2)))) == 14
    assert summation(x, (x, Interval(Rational(3, 2), 6, False, True))) == 14
    assert product(x, (x, Interval(0, 4, True))) == 24
    assert summation(1/x**2, (x, Interval(0, oo, True, True))) == summation(1/x**2, (x, 1, oo))


def test_sympy_31275_v303_outer_sum_of_wester_r23() -> None:
    # the outer sum stayed unevaluated: its summand is a Piecewise whose
    # last branch is the inner sum itself
    x, y = Symbol('x'), Symbol('y')
    n = Symbol('n')
    inner = summation(factorial(n)/(factorial(k)**2*factorial(n - 2*k))*(x/y)**k*(x*y)**(n - k), (n, 2*k, oo))
    found = summation(inner, (k, 0, oo))
    assert isinstance(found, Piecewise)
    for xv, yv in ((Rational(1, 7), Rational(2, 5)), (Rational(1, 10), Rational(1, 3)), (Rational(-1, 9), Rational(3, 2))):
        value = found.subs({x: xv, y: yv})
        z = numeric_value(value, 60)
        assert z is not None, value
        with mpmath.workdps(30):
            X, Y = mpmath.mpf(xv.p)/xv.q, mpmath.mpf(yv.p)/yv.q
            expected = 1/mpmath.sqrt(X**2*Y**2 - 4*X**2 - 2*X*Y + 1)
            direct = mpmath.nsum(lambda j: mpmath.nsum(
                lambda i: mpmath.factorial(i)/(mpmath.factorial(j)**2*mpmath.factorial(i - 2*j))
                * (X/Y)**j*(X*Y)**(i - j), [2*j, mpmath.inf]), [0, mpmath.inf])
            assert abs(z - expected) < mpmath.mpf(10)**-15
            assert abs(direct - expected) < mpmath.mpf(10)**-12
    # the branch of the sum of the Piecewise summand is the sum itself
    assert summation(Piecewise((gamma(2*k + 1)/factorial(k)**2/8**k, a > 0), (Sum(1/k, (k, 1, a)), True)),
                     (k, 0, oo)).has(Sum)
