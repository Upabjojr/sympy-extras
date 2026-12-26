"""Regression tests for the findings V301 to V303 of sympy/sympy#31275
(wrong expectations of SymPy's Wester tests) on the native ``summation``:
the values are exact finite sums computed here, or the series summed
numerically."""
from __future__ import annotations

from math import comb, factorial as fact

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.functions import binomial, factorial
from sympy_extras.functions.elementary.complexes import unpolarify

x, y = Symbol('x'), Symbol('y')
n, k = Symbol('n', integer=True, positive=True), Symbol('k', integer=True, positive=True)
a, b, c = (Symbol('a', integer=True, positive=True), Symbol('b', integer=True, positive=True),
           Symbol('c', integer=True, positive=True))


def test_alternating_sum_of_squared_binomials_from_one() -> None:
    # sympy/sympy#31275 V301
    # (-1)**n*binomial(2*n, n) is the sum from k = 0: from k = 1 the term 1 is missing
    found = summation((-1)**k*binomial(2*n, k)**2, (k, 1, oo))
    for i in (1, 2, 3, 4):
        exact = sum((-1)**j*comb(2*i, j)**2 for j in range(1, 2*i + 1))
        assert exact == (-1)**i*comb(2*i, i) - 1
        assert unpolarify(found.subs(n, i)) == Integer(exact)


def test_dixon_identity_needs_every_integer() -> None:
    # sympy/sympy#31275 V302
    term = (-1)**k*binomial(a + b, a + k)*binomial(b + c, b + k)*binomial(c + a, c + k)
    from_one = summation(term, (k, 1, oo))
    everywhere = summation(term, (k, -oo, oo))
    for i, j, m in ((1, 1, 1), (2, 2, 2), (1, 2, 3)):
        exact = sum((-1)**q*comb(i + j, i + q)*comb(j + m, j + q)*comb(m + i, m + q) for q in range(1, 4))
        multinomial = fact(i + j + m)//(fact(i)*fact(j)*fact(m))
        assert exact < 0 < multinomial
        value = from_one.subs(a, i).subs(b, j).subs(c, m)
        assert abs(complex(value.evalf()) - exact) < 1e-12
        # over every integer k it is the multinomial coefficient
        value = everywhere.subs(a, i).subs(b, j).subs(c, m)
        assert value == Integer(multinomial)
    assert everywhere == factorial(a + b + c)/(factorial(a)*factorial(b)*factorial(c))
    # (the factors in another order, shifted, and without the sign: another sum)
    moved = 3*(-1)**(k + 1)*binomial(a + b, b - k)*binomial(a + c, c + k)*binomial(b + c, b + k)
    assert summation(moved, (k, -oo, oo)).subs({a: 1, b: 2, c: 3}) == Integer(-180)
    assert summation(term*(-1)**k, (k, -oo, oo)) != everywhere


def test_double_sum_of_wester_r23_is_positive() -> None:
    # sympy/sympy#31275 V303
    # every term is positive for x, y > 0: 1/sqrt((1 - x*y)**2 - 4*x**2), not its opposite
    inner = summation(factorial(n)/(factorial(k)**2*factorial(n - 2*k))*(x/y)**k*(x*y)**(n - k), (n, 2*k, oo))
    found = summation(inner, (k, 0, oo))
    assert found != -1/sqrt(x**2*y**2 - 4*x**2 - 2*x*y + 1)
    value = found.subs(x, Rational(1, 7)).subs(y, Rational(2, 5))
    # (the outer sum is evaluated since the open bugs of group C)
    assert not value.has(Sum)
    expected = 1/sqrt(x**2*y**2 - 4*x**2 - 2*x*y + 1)
    assert abs(complex(value.evalf()) - complex(expected.subs(x, Rational(1, 7)).subs(y, Rational(2, 5)).evalf())) < 1e-12
