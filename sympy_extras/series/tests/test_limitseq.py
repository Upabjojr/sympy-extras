"""Tests of the port of SymPy's ``limit_seq`` on the typed core: the
known limits of SymPy's own tests (``sympy/series/tests/test_limitseq.py``,
the results are facts: hand computations), and the differences."""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/tests/test_limitseq.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the core's objects; the cases with sums whose closed
# forms need SymPy's summation are left out.
# ---------------------------------------------------------------------
from __future__ import annotations

import math

from sympy_extras._testing import untyped
from typing import Callable

from sympy_extras.core import E, EulerGamma, GoldenRatio, I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
from sympy_extras.core.add import add
from sympy_extras.concrete.expr_with_limits import sum_
from sympy_extras.functions import binomial, cos, exp, factorial, fibonacci, gamma, log, sin, subfactorial
from sympy_extras.polys.polytools import cancel
from sympy_extras.series.limitseq import difference_delta as dd, dominant, limit_seq

n, m, k = Symbol('n', integer=True), Symbol('m', integer=True), Symbol('k', integer=True)


def _raises_value_error(f: Callable[..., object], *args: object) -> bool:
    try:
        untyped(f)(*args)
    except ValueError:
        return True
    return False


def test_difference_delta() -> None:
    e = n*(n + 1)
    assert dd(e, n) == 2*n + 2
    assert dd(e*k, n, 2) == k*(4*n + 6)
    assert _raises_value_error(dd, e*k, n, oo)


def test_difference_delta_of_sums() -> None:
    e = sum_(1/k, (k, 1, n))
    assert dd(e, n) == 1/(n + 1)
    assert dd(e, n, 5) == add(*[1/(i + n + 1) for i in range(5)])
    e = sum_(1/k, (k, 1, 3*n))
    assert dd(e, n) == add(*[1/(i + 3*n + 1) for i in range(3)])
    e = n*sum_(1/k, (k, 1, n))
    assert dd(e, n) == 1 + sum_(1/k, (k, 1, n))


def test_difference_delta_of_powers() -> None:
    assert dd(4**n, n) == 3*4**n and dd(4**n, n, 2) == 15*4**n
    assert dd(4**(2*n), n) == 15*4**(2*n) and dd(4**(2*n), n, 2) == 255*4**(2*n)
    assert dd(n**4, n) == (n + 1)**4 - n**4
    assert dd(n**n, n) == (n + 1)**(n + 1) - n**n
    assert dd(n + n*(n + 1), n) == 2*n + 3 and dd(n + n*(n + 1), n, 2) == 4*n + 8


def test_dominant() -> None:
    assert dominant(5*n**3 + 4*n**2 + n + 1, n) == 5*n**3
    assert dominant(2**n + 3**n + n**5, n) == 3**n


def test_limit_seq() -> None:
    assert limit_seq((5*n**3 + 3*n**2 + 4)/(3*n**3 + 4*n - 5), n) == Rational(5, 3)
    e = binomial(2*n, n)/4**n
    assert limit_seq(e, m) == e
    assert limit_seq(Integer(3), n) == 3


def test_alternating_sign() -> None:
    assert limit_seq((-1)**n/n**2, n) == 0
    assert limit_seq((-2)**(n + 1)/(n + 3**n), n) == 0
    assert limit_seq((2*n + (-1)**n)/(n + 1), n) == 2
    assert limit_seq(sin(pi*n), n) == 0
    assert limit_seq(cos(2*pi*n), n) == 1
    assert limit_seq(Rational(-1, 5)**n, n) == 0
    assert limit_seq((I/3)**n, n) == 0
    assert limit_seq(sqrt(n)*(I/2)**n, n) == 0
    assert limit_seq(n**7*(I/3)**n, n) == 0
    assert limit_seq(n/(n + 1) + (I/2)**n, n) == 1


def test_accum_bounds() -> None:
    assert limit_seq((-1)**n, n) == accum_bounds(-1, 1)
    assert limit_seq(cos(pi*n), n) == accum_bounds(-1, 1)
    assert limit_seq(sin(pi*n/2)**2, n) == accum_bounds(0, 1)
    assert limit_seq(2*(-3)**n/(n + 3**n), n) == accum_bounds(-2, 2)
    assert limit_seq(3*n/(n + 1) + 2*(-1)**n, n) == accum_bounds(1, 5)
    # (-2)**n stayed (-2)**n for an odd n (the core's power did not take
    # the parity of the exponent out of a negative base, SymPy's does):
    # the limit came out zoo instead of the bounds
    assert limit_seq((-2)**n, n) == accum_bounds(-oo, oo)


def test_factorials_and_gamma() -> None:
    assert limit_seq(subfactorial(n)/factorial(n), n) == exp(-1)
    assert limit_seq(5**n/factorial(n), n) == 0
    # the core's limit of exp(x)/gamma(x) was oo without SymPy's rewrite of
    # gamma (the tractable form exp(loggamma(x)) was SymPy's only)
    assert limit_seq(2**n/factorial(n), n) == 0
    assert limit_seq(1/gamma(n + Rational(1, 2)), n) == 0
    assert limit_seq(binomial(2*n, n)/4**n, n) == 0


def test_fibonacci() -> None:
    found = limit_seq(fibonacci(n + 1)/fibonacci(n), n)
    assert found is not None and cancel(found - GoldenRatio) == 0


def test_sums() -> None:
    x, y = Symbol('x'), Symbol('y')
    assert limit_seq(sum_(1/x, (x, 1, y)) - log(y), y) == EulerGamma
    assert limit_seq(sum_(1/x, (x, 1, y)) - 1/y, y) == oo


def test_exponential() -> None:
    assert limit_seq((1 + 1/n)**n, n) == E


def test_difference_delta_of_a_sum_with_the_index_in_the_summand() -> None:
    # sympy/sympy#31275, V213: Sum(1/k, (k, 1, n), (m, 1, n)) is n*harmonic(n), with the difference
    # harmonic(n) + 1; SymPy takes the new terms of the outer limit only, with the inner sum at n
    from sympy_extras.functions import harmonic
    e = sum_(1/k, (k, 1, n), (m, 1, n))
    found = dd(e, n)
    for N in (1, 2, 5):
        assert found.subs(n, N).doit() == harmonic(N) + 1
    cases = [sum_(n/k, (k, 1, n)), sum_(k*m, (k, 1, m), (m, 1, n)), sum_(k, (k, n, 2*n)), sum_(n*k, (k, 1, 5)),
             sum_(k**2, (k, 1, 3*n + 1))]
    for e in cases:
        found = dd(e, n)
        for N in (1, 2, 5):
            assert cancel(found.subs(n, N).doit() - (e.subs(n, N + 1).doit() - e.subs(n, N).doit())) == 0, e


def test_sympy_issue_31275_V214_quotient_of_sums() -> None:
    # limit_seq did not return: dominant and the limit of the quotient of two terms with the same sums called
    # each other without end (SymPy's too; its XFAIL test expects 3/7 for the summand 2**k/k*2, a typo of
    # 2**k/k**2: as written the limit is 0)
    from fractions import Fraction
    from math import comb
    from sympy_extras.concrete.expr_with_limits import Sum

    def value(N: int, square: bool) -> Fraction:
        a = sum((Fraction(2**j*comb(2*j, j), j**2) for j in range(1, N + 1)), Fraction(0))
        b = sum((Fraction(2**j, j**2) if square else Fraction(2**(j + 1), j) for j in range(1, N + 1)), Fraction(0))
        c = sum((Fraction(comb(2*j, j)) for j in range(1, N + 1)), Fraction(0))
        return a/(b*c)

    top = Sum(2**k*binomial(2*k, k)/k**2, (k, 1, n))
    last = Sum(binomial(2*k, k), (k, 1, n))
    assert limit_seq(top/(Sum(2**k/k**2, (k, 1, n))*last), n) == Rational(3, 7)
    assert abs(value(300, True) - Fraction(3, 7)) < Fraction(1, 100)
    assert limit_seq(top/(Sum(2**k/k*2, (k, 1, n))*last), n) == 0
    assert abs(300*value(300, False) - Fraction(3, 14)) < Fraction(1, 100)
    # a sum of geometric growth is equivalent to r/(r - 1) times its last term
    assert limit_seq(Sum(2**k/k**2, (k, 1, n))*n**2/2**n, n) == 2
    assert limit_seq(Sum(k**3, (k, 1, n))/Sum(k, (k, 1, n))**2, n) == 1
    # the sums are of polynomial growth and have no closed form: not found, but it returns
    assert limit_seq(Sum(k*log(k), (k, 1, n))/(Sum(1/k, (k, 1, n))*Sum(log(k), (k, 1, n))), n) is None


def test_stolz_cesaro_on_a_sum_against_the_other_factors() -> None:
    # limit_seq(log(n)*Sum(1/log(k + 1), (k, 1, n))/n, n) was None: the differences of the numerator log(n)*Sum and of
    # the denominator n have the sum again. The sum is taken against b(n) = n/log(n), which is monotone and
    # unbounded: the limit is that of 1/log(n + 2)/(b(n + 1) - b(n)), 1
    from sympy_extras.concrete.expr_with_limits import Sum
    m = Symbol('m', integer=True, positive=True)
    k = Symbol('k', integer=True, positive=True)
    assert limit_seq(log(m)*Sum(1/log(k + 1), (k, 1, m))/m, m) == 1
    assert limit_seq(log(m)*Sum(k/log(k + 1), (k, 1, m))/m**2, m) == Rational(1, 2)
    assert limit_seq(m/Sum(1/log(k + 1), (k, 1, m))/log(m), m) == 1
    # a power of a sum of positive terms
    assert limit_seq(m/Sum(sqrt(k), (k, 1, m))**Rational(2, 3), m) == Rational(3, 2)**Rational(2, 3)
    assert limit_seq(sqrt(Sum(k**3, (k, 1, m)))/m**2, m) == Rational(1, 2)
    # the values of the sequences: slowly, towards the limits (1.196 and 0.539 at 2000, 1.133 and 0.528 at 20000)
    for size, first, second in ((2000, 1.196, 0.539), (20000, 1.133, 0.528)):
        partial, weighted = 0.0, 0.0
        for j in range(1, size + 1):
            partial += 1/math.log(j + 1)
            weighted += j/math.log(j + 1)
        assert abs(math.log(size)*partial/size - first) < 2e-3 and abs(math.log(size)*weighted/size**2 - second) < 2e-3
    # a factor which is not known to be monotone is not taken for b
    assert limit_seq((2 + cos(m))*Sum(1/log(k + 1), (k, 1, m))*log(m)/m, m) is None


def test_sympy_issue_31275_V214_convergent_sums() -> None:
    # sympy/sympy#31275 V214, fifth pass: a convergent sum without a closed form was not found (None),
    # and a quotient of two of them was oo, the limit of the quotient of their terms (Stolz and Cesàro
    # without an unbounded denominator; SymPy's limit_seq(Sum(1/k**2, (k, 1, n))/Sum(1/k**3, (k, 1, n)), n)
    # is oo too)
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import besseli, zeta
    f = 1/(k**2*log(k + 1))
    g = 1/(k**3 + k + 1)
    whole, other = Sum(f, (k, 1, oo)), Sum(g, (k, 1, oo))
    assert limit_seq(Sum(f, (k, 1, n)), n) == whole
    assert limit_seq(Sum(f, (k, 1, 2*n)), n) == whole
    assert limit_seq(Sum(f, (k, 1, n))/Sum(g, (k, 1, n)), n) == whole/other
    partial = sum(1/(j**2*math.log(j + 1)) for j in range(1, 2000))/sum(1/(j**3 + j + 1) for j in range(1, 2000))
    assert abs(float((whole/other).evalf(15)) - partial) < 1e-3
    assert limit_seq(Sum(1/k**2, (k, 1, n))/Sum(1/k**3, (k, 1, n)), n) == pi**2/(6*zeta(3))
    assert limit_seq(Sum(f, (k, 1, n))**2 + 1/n, n) == whole**2
    assert limit_seq(Sum(f, (k, 1, n))/n, n) == 0
    # an infinite factor has the sign of the sum
    assert limit_seq(n*Sum(f, (k, 1, n)), n) == oo
    assert limit_seq(n**2*Sum(-f, (k, 1, n))/(n + 1), n) == -oo
    assert limit_seq(Sum(1/k, (k, 1, n))/Sum(f, (k, 1, n)), n) == oo
    assert limit_seq(Sum(1/k, (k, 1, n))*Sum(f, (k, 1, n))/log(n), n) == whole
    assert limit_seq(Sum(sin(k)/k**2, (k, 1, n)), n) == Sum(sin(k)/k**2, (k, 1, oo))
    assert limit_seq(Sum((-1)**k/k, (k, 1, n)), n) == -log(2)
    # the limit which stayed left with the dummy index: Limit(... + besseli(0, 2), _n, oo)
    # (SymPy raises AttributeError: 'TupleArg' object has no attribute 'as_independent')
    assert limit_seq(Sum(1/factorial(k)**2, (k, 0, n)), n) == besseli(0, 2)
    # the speed of convergence decides: by the closed form, or not found
    assert limit_seq(n*(Sum(1/k**2, (k, 1, n)) - pi**2/6), n) == -1
    assert limit_seq(n*(Sum(f, (k, 1, n)) - Sum(f, (k, 1, n + 1))), n) is None
    # (sixth pass) the terms of a convergent series between two limits which tend to infinity: None before
    assert limit_seq(Sum(f, (k, n, 2*n)), n) == 0


def test_sympy_issue_31275_V214_sums_over_moving_ranges() -> None:
    # sympy/sympy#31275 V214, sixth pass: a sum whose two limits, or whose summand, depend on n was None.
    # Cauchy's criterion for a convergent series; a Riemann sum for n*f(n*x, n) = c(n)*g(x) with g continuous
    from sympy_extras.concrete.expr_with_limits import Sum
    assert limit_seq(Sum(1/k, (k, n, 2*n)), n) == log(2)
    assert abs(sum(1/j for j in range(4000, 8001)) - math.log(2)) < 1e-3
    assert limit_seq(Sum(1/k**2, (k, n, 2*n)), n) == 0
    assert limit_seq(Sum((-1)**k/k, (k, n, 2*n)), n) == 0
    assert limit_seq(Sum(1/(n + k), (k, 1, n)), n) == log(2)
    assert limit_seq(Sum(1/k, (k, n + 1, 3*n)), n) == log(3)
    assert limit_seq(Sum(n/(n**2 + k**2), (k, 1, n)), n) == pi/4
    assert abs(sum(4000/(4000**2 + j**2) for j in range(1, 4001)) - math.pi/4) < 1e-3
    assert limit_seq(Sum(k/(n**2 + k**2), (k, 1, n)), n) == log(2)/2
    assert limit_seq(Sum(exp(k/n), (k, 0, n))/n, n) == E - 1
    # a factor in n comes out of the sum: sum(1/sqrt(k), k = n..4*n) is sqrt(n) times a Riemann sum of 1/sqrt(x)
    assert limit_seq(Sum(1/sqrt(k), (k, n, 4*n))/sqrt(n), n) == 2
    assert abs(sum(1/math.sqrt(j) for j in range(4000, 16001))/math.sqrt(4000) - 2) < 1e-3
    # the points k/n in [0, 1]: sqrt is continuous there, not on a neighbourhood
    assert limit_seq(Sum(sqrt(k/n)/n, (k, 1, n)), n) == Rational(2, 3)
    assert limit_seq(Sum(sqrt(k/n)/n, (k, 1, n + 5)), n) is None
    # in an expression
    found = limit_seq(n*Sum(1/k, (k, n, 2*n))/(n + 1) + Sum(1/k**2, (k, 1, n)), n)
    assert found is not None and cancel(found - log(2) - pi**2/6) == 0
    # not a Riemann sum of a continuous function: a pole inside (a singularity at an end and a summand
    # which is not c(n)*g(k/n), None in the sixth pass, are found since the seventh: see below)
    assert limit_seq(Sum(1/(k - n/2), (k, 1, n)), n) is None


def test_stolz_cesaro_with_sums_of_unknown_convergence() -> None:
    # sympy/sympy#31275 V214, sixth pass: an expression with a sum whose convergence is not decided (a sum
    # of sums, a summand which is not of one sign) was None since the fifth pass. The quotient of the
    # differences is the limit when the denominator is strictly monotone and unbounded: n*log(n), n, a
    # divergent sum of positive terms
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import atan
    j = Symbol('j', integer=True)
    assert limit_seq(Sum(Sum(1/j, (j, 1, k)), (k, 1, n))/(n*log(n)), n) == 1
    assert limit_seq(Sum(1/j, (j, 1, k), (k, 1, n))/(n*log(n)), n) == 1
    total, harmonic_ = 0.0, 0.0
    for i in range(1, 20001):
        harmonic_ += 1/i
        total += harmonic_
    assert abs(total/(20000*math.log(20000)) - 1) < 0.05
    assert limit_seq(Sum(Sum(1/j**2, (j, 1, k)), (k, 1, n))/n, n) == pi**2/6
    assert limit_seq(Sum(atan(k), (k, 1, n))/n, n) == pi/2
    assert limit_seq(Sum(1/(k + sin(k)), (k, 1, n))/Sum(1/k, (k, 1, n)), n) == 1
    # the denominator is not known to be monotone and unbounded: a convergent sum (the quotient of the
    # terms, oo, is not the limit), a factor which oscillates
    f = 1/(k**2*log(k + 1))
    assert limit_seq(Sum(Sum(1/j, (j, 1, k)), (k, 1, n))/Sum(f, (k, 1, n))/n**2, n) is None
    # the sum of H_k is n*log(n) + O(n), so the quotient oscillates like 1/(2 + cos(n)): its limit points fill
    # [1/3, 1]
    assert limit_seq(Sum(Sum(1/j, (j, 1, k)), (k, 1, n))/((2 + cos(n))*n*log(n)), n) \
        == accum_bounds(Rational(1, 3), Integer(1))
    # bounds of the quotient of the differences are not the limit: the mean of sin(k)**2 is 1/2, that of
    # cos(k) is 0 (AccumBounds(-1, 1) before), and oo*sign(AccumBounds(0, 2)) was returned for the third
    for e in (Sum(sin(k)**2, (k, 1, n))/n, Sum(cos(k), (k, 1, n))/n, Sum(sin(k)**2, (k, 1, n))/sqrt(n)):
        found = limit_seq(e, n)
        assert found is None or not found.has(AccumBounds), e


def test_exp_log_functions_are_real() -> None:
    # sixth pass: log(-n) and sqrt(-n) were taken for functions of a Hardy field (monotone from some point on)
    from sympy_extras.series.limitseq import _is_exp_log
    assert _is_exp_log(n/log(n + 1), n) and _is_exp_log(sqrt(n**2 - 5)*exp(-n), n) and _is_exp_log(1/(n - 7)**3, n)
    assert not _is_exp_log(log(-n), n) and not _is_exp_log(sqrt(3 - n), n) and not _is_exp_log(log(1/n - 1), n)


def test_riemann_sums_of_improper_integrals() -> None:
    # sympy/sympy#31275 V214, seventh pass: Sum(log(k/n)/n, (k, 1, n)) was None, the integrand log(x) not
    # being continuous on [0, 1]. A function which is monotone next to a singular end, with the points
    # k/n at a constant positive distance c/n from it, has Riemann sums which tend to the improper integral
    from sympy_extras.concrete.expr_with_limits import Sum
    assert limit_seq(Sum(log(k/n)/n, (k, 1, n)), n) == -1
    assert abs(sum(math.log(j/20000) for j in range(1, 20001))/20000 + 1) < 1e-3
    assert limit_seq(Sum(1/sqrt(k*n), (k, 1, n)), n) == 2
    assert abs(sum(1/math.sqrt(j*40000) for j in range(1, 40001)) - 2) < 1e-2
    # the singular end on the right, and both
    assert limit_seq(Sum(log(1 - k/n)/n, (k, 1, n - 1)), n) == -1
    assert limit_seq(Sum(1/sqrt(k*(n - k)), (k, 1, n - 1)), n) == pi
    assert abs(sum(1/math.sqrt(j*(40000 - j)) for j in range(1, 40000)) - math.pi) < 2e-2
    found = limit_seq(Sum(log(k/n)/n, (k, 1, 2*n)), n)
    assert found is not None and abs(float(found) - (2*math.log(2) - 2)) < 1e-12
    # not under the condition: a point of the sum at the singularity, an integral which diverges (the
    # harmonic numbers over n**0 tend to oo by another rule), an integrand which oscillates at the end
    assert limit_seq(Sum(log(k/n)/n, (k, 0, n)), n) is None
    assert limit_seq(Sum(1/k, (k, 1, n)), n) == oo
    assert limit_seq(Sum(sin(n/k)/n, (k, 1, n)), n) is None


def test_sums_of_nearly_equal_terms() -> None:
    # sympy/sympy#31275 V214, seventh pass: Sum(1/sqrt(n**2 + k), (k, 1, n)) was None (the summand is not
    # c(n)*g(k/n)). A summand which is monotone in k, with f(upper)/f(lower) tending to 1, has a sum
    # between n*f(lower) and n*f(upper)
    from sympy_extras.concrete.expr_with_limits import Sum
    assert limit_seq(Sum(1/sqrt(n**2 + k), (k, 1, n)), n) == 1
    assert abs(sum(1/math.sqrt(4000**2 + j) for j in range(1, 4001)) - 1) < 1e-3
    assert limit_seq(Sum(1/(n + sqrt(k)), (k, 1, n)), n) == 1
    assert limit_seq(Sum(1/(n**2 + k), (k, 1, n)), n) == 0
    assert limit_seq(n*Sum(1/(n**2 + k), (k, 1, n)), n) == 1
    assert limit_seq(Sum(exp(k/n**2)/n, (k, 1, n)), n) == 1
    # the bounds differ (a Riemann sum, log(2)), the summand is not known to be monotone
    assert limit_seq(Sum(1/(n + k), (k, 1, n)), n) == log(2)
    # (was None: a pole inside the range, test_rational_sums_with_a_pole_inside_the_range; the sum over all
    # the integers j of 1/(j + 1/4)**2 and of 1/(j + 3/4)**2 is pi**2/sin(pi/4)**2)
    assert limit_seq(Sum(1/(k - n/2 + Rational(1, 4))**2, (k, 1, n)), n) == 2*pi**2
    for size in (4000, 4001):
        assert abs(sum(1/(j - size/2 + 0.25)**2 for j in range(1, size + 1)) - 2*math.pi**2) < 2e-3


def test_power_sums_with_a_symbolic_exponent() -> None:
    # sympy/sympy#31275 V214, seventh pass: Sum(k**a, (k, 1, n))/n**(a + 1) with a symbol a > -1 was None:
    # n**(a + 1) was not taken for a function of a Hardy field (strictly monotone and unbounded for every
    # a > -1), what the theorem of Stolz and Cesàro asks of the denominator
    from sympy_extras.concrete.expr_with_limits import Sum
    a, b, c = Symbol('a', positive=True), Symbol('b', positive=True), Symbol('c', real=True)
    assert limit_seq(Sum(k**a, (k, 1, n))/n**(a + 1), n) == 1/(a + 1)
    assert abs(sum(j**2.5 for j in range(1, 4001))/4000**3.5 - 1/3.5) < 1e-3
    # a = b - 1 > -1
    found = limit_seq(Sum(k**(b - 1), (k, 1, n))/n**b, n)
    assert found is not None and cancel(found - 1/b) == 0
    assert abs(sum(j**-0.5 for j in range(1, 40001))/40000**0.5 - 2) < 2e-2
    # an exponent of unknown sign: the sum converges for c < -1, and the limit is another one
    assert limit_seq(Sum(k**c, (k, 1, n))/n**(c + 1), n) is None


def test_cesaro_means_of_trigonometric_sums() -> None:
    # sympy/sympy#31275 V214, seventh pass: the means of bounded oscillating terms were None (AccumBounds
    # before the sixth pass): the sums of sines and cosines of alpha*k + beta have closed forms
    # (Lagrange's identities), bounded sequences
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.series.limitseq import _trigonometric_sum
    assert limit_seq(Sum(cos(k), (k, 1, n))/n, n) == 0
    assert limit_seq(Sum(sin(k)**2, (k, 1, n))/n, n) == Rational(1, 2)
    assert limit_seq(Sum(sin(k)**2, (k, 1, n))/sqrt(n), n) == oo
    assert limit_seq(Sum(sin(k)**2*cos(k)**2, (k, 1, n))/n, n) == Rational(1, 8)
    assert abs(sum(math.sin(j)**2*math.cos(j)**2 for j in range(1, 20001))/20000 - 1/8) < 1e-3
    assert limit_seq(Sum(sin(2*k + 1)*cos(k), (k, 1, n))/n, n) == 0
    assert limit_seq(Sum(cos(k)**2, (k, n, 2*n))/n, n) == Rational(1, 2)
    # cos(2*pi*k) is 1
    assert limit_seq(Sum(cos(2*pi*k), (k, 1, n))/n, n) == 1
    # the closed forms against the sums
    for f, lower, upper in ((cos(k), 1, 9), (sin(3*k + 1), -2, 5), (sin(k)**2*cos(2*k - 1), 0, 7), (sin(k)**3, 3, 2)):
        closed = _trigonometric_sum(f, k, Integer(lower), Integer(upper))
        assert closed is not None
        direct = sum(float(as_float(f, j)) for j in range(lower, upper + 1))
        assert abs(float(closed) - direct) < 1e-12, f
    # a frequency with a symbol (sin(alpha/2) may vanish): no closed form
    assert _trigonometric_sum(cos(Symbol('c', real=True)*k), k, Integer(1), n) is None


def as_float(f: Expr, j: int) -> Expr:
    return as_expr(f.subs(k, j))


def test_exp_log_functions_with_parameters() -> None:
    # seventh pass: real symbols in the constants only when asked for
    from sympy_extras.series.limitseq import _is_exp_log
    a = Symbol('a', positive=True)
    assert not _is_exp_log(n**(a + 1), n) and _is_exp_log(n**(a + 1), n, parameters=True)
    assert not _is_exp_log(n**Symbol('z'), n, parameters=True)


def _partial_sum(term: Callable[[int, int], float], count: int, upper: int) -> float:
    return math.fsum(term(j, count) for j in range(1, upper + 1))


def _value(e: Expr, symbol: Symbol, at: Expr) -> float:
    return float(as_expr(e.subs(symbol, at)).evalf(20))


def test_riemann_sums_with_a_real_parameter() -> None:
    # Sum(sin(k*x/n)/n, (k, 1, n)) with a symbol x was None: the integrand of the Riemann sum had to be free
    # of symbols. A real parameter is allowed when the integrand is continuous on the interval at every value
    # of it, and the integral comes with its cases (x = 0)
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions.elementary.piecewise import Piecewise
    x, p = Symbol('x', real=True), Symbol('p', positive=True)
    found = limit_seq(Sum(sin(k*x/n)/n, (k, 1, n)), n)
    assert found is not None and isinstance(found, Piecewise)
    for at in (Integer(0), Integer(1), Rational(-5, 2), Integer(7)):
        v = float(at)
        assert abs(_value(found, x, at) - (0.0 if v == 0 else (1 - math.cos(v))/v)) < 1e-12
        assert abs(_partial_sum(lambda j, m: math.sin(j*v/m)/m, 20000, 20000) - _value(found, x, at)) < 1e-3
    found = limit_seq(Sum(cos(k*x/n)/n, (k, 1, n)), n)
    assert found is not None and _value(found, x, Integer(0)) == 1.0
    assert abs(_value(found, x, Integer(3)) - math.sin(3)/3) < 1e-12
    # a wrong limit: 1 (the piece of x = 0 of the closed form of the geometric sum, whose condition
    # Eq(exp(x/n), 1) holds in the limit only); it is (exp(x) - 1)/x
    found = limit_seq(Sum(exp(k*x/n)/n, (k, 1, n)), n)
    assert found is not None and _value(found, x, Integer(0)) == 1.0
    assert abs(_value(found, x, Integer(3)) - (math.exp(3) - 1)/3) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.exp(3*j/m)/m, 20000, 20000) - (math.exp(3) - 1)/3) < 1e-3
    found = limit_seq(Sum(sin(k*x/n)**2/n, (k, 1, n)), n)
    assert found is not None and abs(_value(found, x, Integer(3)) - (6 - math.sin(6))/12) < 1e-12
    found = limit_seq(Sum(k*sin(k*x/n)/n**2, (k, 1, n)), n)
    assert found is not None and abs(_value(found, x, Integer(3)) - (math.sin(3)/3 - math.cos(3))/3) < 1e-12
    # a positive parameter in a denominator
    found = limit_seq(Sum(1/(n + k*p), (k, 1, n)), n)
    assert found is not None and cancel(found - log(p + 1)/p) == 0
    assert abs(_partial_sum(lambda j, m: 1/(m + 3*j), 20000, 20000) - math.log(4)/3) < 1e-3
    found = limit_seq(Sum(n/(n**2 + p*k**2), (k, 1, n)), n)
    assert found is not None and abs(_value(found, p, Integer(3)) - math.atan(math.sqrt(3))/math.sqrt(3)) < 1e-12
    # in an expression with other sums
    found = limit_seq(n*Sum(sin(k*x/n)/n, (k, 1, n))/(n + 1) + Sum(1/k**2, (k, 1, n)), n)
    assert found is not None and abs(_value(found, x, Integer(1)) - (1 - math.cos(1) + math.pi**2/6)) < 1e-12
    # not continuous at every value of the parameter (a pole inside for some), a complex parameter
    z = Symbol('z')
    assert limit_seq(Sum(1/(n + x*k), (k, 1, n)), n) is None
    assert limit_seq(Sum(1/(k - p*n), (k, 1, n)), n) is None
    assert limit_seq(Sum(sin(k*z/n)/n, (k, 1, n)), n) is None


def test_riemann_sums_with_waves_of_a_fixed_frequency() -> None:
    # Sum((-1)**k*f(k/n)/n, (k, 1, n)), Sum(cos(k)*f(k/n)/n, ...), Sum(cos(k*x)/n, ...) were None: the mean of
    # the wave times the integral, 0 unless the frequency is a multiple of 2*pi
    from sympy_extras.concrete.expr_with_limits import Sum
    x = Symbol('x', real=True)
    for f in ((-1)**k*(k/n)**2/n, (-1)**k*exp(k/n)/n, (-1)**k*sqrt(k/n)/n, (-1)**k/n, cos(k)*(k/n)/n,
              sin(pi*k/n)*cos(k)/n, (-1)**k*k/n**2, (-1)**k*cos(k/n)/n, (-1)**k*log(k/n)/n, sin(k*x)/n):
        assert limit_seq(Sum(f, (k, 1, n)), n) == 0, f
    assert abs(_partial_sum(lambda j, m: (-1)**j*math.exp(j/m)/m, 20000, 20000)) < 1e-3
    assert abs(_partial_sum(lambda j, m: math.cos(j)*j/m**2, 20000, 20000)) < 1e-3
    assert abs(_partial_sum(lambda j, m: (-1)**j*math.log(j/m)/m, 20000, 20000)) < 1e-3
    assert abs(_partial_sum(lambda j, m: math.sin(math.pi*j/m)*math.cos(j)/m, 20000, 20000)) < 1e-3
    # a mean which is not zero: sin(k)**2 = 1/2 - cos(2*k)/2, 2 + cos(k)
    found = limit_seq(Sum(sin(k)**2*exp(-k/n)/n, (k, 1, 2*n)), n)
    assert found is not None and abs(float(found) - (1 - math.exp(-2))/2) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.sin(j)**2*math.exp(-j/m)/m, 20000, 40000) - (1 - math.exp(-2))/2) < 1e-3
    assert limit_seq(Sum((2 + cos(k))*(k/n)/n, (k, 1, n)), n) == 1
    # a symbol in the frequency: the multiples of 2*pi are a case
    found = limit_seq(Sum(cos(k*x)/n, (k, 1, n)), n)
    assert found is not None
    for at, expected in ((Integer(0), 1.0), (2*pi, 1.0), (-4*pi, 1.0), (Integer(1), 0.0), (pi, 0.0), (Integer(7), 0.0)):
        assert _value(found, x, at) == expected, at
    assert abs(_partial_sum(lambda j, m: math.cos(7*j)/m, 20000, 20000)) < 1e-3
    found = limit_seq(Sum(cos(k*x + 1)/n, (k, 1, n)), n)
    assert found is not None and abs(_value(found, x, 2*pi) - math.cos(1)) < 1e-12
    assert _value(found, x, Integer(3)) == 0.0
    found = limit_seq(Sum(cos(k*x)**2/n, (k, 1, n)), n)
    assert found is not None
    for at, expected in ((Integer(0), 1.0), (pi, 1.0), (pi/2, 0.5), (Integer(2), 0.5)):
        assert _value(found, x, at) == expected, at
    found = limit_seq(Sum((-1)**k*cos(k*x)/n, (k, 1, n)), n)
    assert found is not None
    for at, expected in ((Integer(0), 0.0), (pi, 1.0), (3*pi, 1.0), (2*pi, 0.0), (Integer(1), 0.0)):
        assert _value(found, x, at) == expected, at
    found = limit_seq(Sum(sin(k*x)*sin(k)/n, (k, 1, n)), n)
    assert found is not None
    for at, expected in ((Integer(1), 0.5), (Integer(-1), -0.5), (1 + 2*pi, 0.5), (Integer(2), 0.0), (Integer(0), 0.0)):
        assert _value(found, x, at) == expected, at
    assert abs(_partial_sum(lambda j, m: math.sin(j)**2/m, 20000, 20000) - 0.5) < 1e-3
    # with an improper integral: 2 at the multiples of 2*pi
    found = limit_seq(Sum(cos(k*x)/sqrt(k*n), (k, 1, n)), n)
    assert found is not None and _value(found, x, Integer(0)) == 2.0 and _value(found, x, Integer(1)) == 0.0
    # not of this kind: a frequency which is not known to be real, a coefficient which is no Riemann sum
    assert limit_seq(Sum(cos(k*Symbol('z'))/n, (k, 1, n)), n) is None
    assert limit_seq(Sum(cos(k)/(k - n/2), (k, 1, n)), n) is None


def test_trigonometric_series_with_a_closed_form() -> None:
    # Sum(sin(k)/k, (k, 1, n)) had the limit Sum(sin(k)/k, (k, 1, oo)), and with a symbol in the frequency
    # None (after 13 s): the Fourier series of the Bernoulli polynomials (concrete.fouriersums)
    from sympy_extras.concrete.expr_with_limits import Sum
    a = Symbol('a', real=True)
    assert limit_seq(Sum(sin(k)/k, (k, 1, n)), n) == (pi - 1)/2
    assert limit_seq(Sum(sin(2*k)/k, (k, 1, n)), n) == pi/2 - 1
    found = limit_seq(Sum(cos(k)/k, (k, 1, n)), n)
    assert found is not None and abs(float(found) + math.log(2*math.sin(0.5))) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.sin(j)/j, 100000, 100000) - (math.pi - 1)/2) < 1e-4
    assert abs(_partial_sum(lambda j, m: math.cos(j)/j, 100000, 100000) + math.log(2*math.sin(0.5))) < 1e-4
    found = limit_seq(Sum(sin(a*k)/k, (k, 1, n)), n)
    assert found is not None
    for at in (Integer(1), Rational(-5, 2), Integer(7), Integer(-13)):
        v = float(at)
        expected = (math.pi - (v % (2*math.pi)))/2
        assert abs(_value(found, a, at) - expected) < 1e-12, at
        assert abs(_partial_sum(lambda j, m: math.sin(j*v)/j, 100000, 100000) - expected) < 1e-3
    assert _value(found, a, Integer(0)) == 0.0 and _value(found, a, 2*pi) == 0.0
    # the harmonic series at the multiples of 2*pi
    found = limit_seq(Sum(cos(k*a)/k, (k, 1, n)), n)
    assert found is not None and found.subs(a, 2*pi) == oo
    assert abs(_value(found, a, Integer(7)) + math.log(2*abs(math.sin(3.5)))) < 1e-12
    # in an expression
    found = limit_seq(Sum(sin(k)/k, (k, 1, n))/Sum(sin(2*k)/k, (k, 1, n)), n)
    assert found is not None and abs(float(found) - (math.pi - 1)/(math.pi - 2)) < 1e-12


def test_riemann_sums_of_integrands_with_removable_singularities() -> None:
    # limit_seq(Sum(sin(k*x/n)/k, (k, 1, n)), n) was None: the integrand sin(x*t)/t of the Riemann sum is not
    # defined at the end 0, and the test of continuity refused it. Its singularity there is removable (the
    # numerator vanishes with the denominator, at every x) and no point k/n of the sum is 0: Si(x)
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import atan, sinh
    x = Symbol('x', real=True)
    found = limit_seq(Sum(sin(k*x/n)/k, (k, 1, n)), n)
    assert found is not None
    for at in (Integer(0), Integer(1), Rational(-5, 2), Integer(7)):
        v = float(at)
        assert abs(_value(found, x, at) - float(mpmath.si(v))) < 1e-12
        assert abs(_partial_sum(lambda j, m: math.sin(j*v/m)/j, 20000, 20000) - float(mpmath.si(v))) < 1e-3
    found = limit_seq(Sum(sin(k*x/n)/k, (k, 1, 2*n)), n)
    assert found is not None and abs(_value(found, x, Integer(3)) - float(mpmath.si(6))) < 1e-12
    found = limit_seq(Sum(sinh(k*x/n)/k, (k, 1, n)), n)
    assert found is not None and abs(_value(found, x, Rational(-5, 2)) - float(mpmath.shi(-2.5))) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.sinh(-2.5*j/m)/j, 20000, 20000) - float(mpmath.shi(-2.5))) < 1e-3
    # without a parameter
    found = limit_seq(Sum((1 - cos(k/n))/k, (k, 1, n)), n)
    assert found is not None and abs(float(found) - (float(mpmath.euler) - float(mpmath.ci(1)))) < 1e-12
    assert abs(_partial_sum(lambda j, m: (1 - math.cos(j/m))/j, 20000, 20000) - float(found)) < 1e-3
    found = limit_seq(Sum((exp(k/n) - 1)/k, (k, 1, n)), n)
    assert found is not None and abs(float(found) - (float(mpmath.ei(1)) - float(mpmath.euler))) < 1e-12
    assert abs(_partial_sum(lambda j, m: (math.exp(j/m) - 1)/j, 20000, 20000) - float(found)) < 1e-3
    found = limit_seq(Sum(log(1 + k/n)/k, (k, 1, n)), n)
    assert found is not None and abs(float(found) - math.pi**2/12) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.log(1 + j/m)/j, 20000, 20000) - math.pi**2/12) < 1e-3
    found = limit_seq(Sum(atan(k/n)/k, (k, 1, n)), n)
    assert found is not None and abs(float(found) - float(mpmath.catalan)) < 1e-12
    # a zero of the denominator of the order 2: the numerator and its derivative vanish there
    found = limit_seq(Sum(n*(1 - cos(k/n))/k**2, (k, 1, n)), n)
    assert found is not None and abs(float(found) - (math.cos(1) + float(mpmath.si(1)) - 1)) < 1e-12
    assert abs(_partial_sum(lambda j, m: m*(1 - math.cos(j/m))/j**2, 20000, 20000) - float(found)) < 1e-3
    # a singularity inside, at an irrational point (no k/n is one)
    c = 1/sqrt(2)
    found = limit_seq(Sum(sin(k/n - c)/(k/n - c)/n, (k, 1, n)), n)
    assert found is not None
    expected = float(mpmath.si(1 - mpmath.sqrt(0.5)) + mpmath.si(mpmath.sqrt(0.5)))
    assert abs(float(found) - expected) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.sin(j/m - 0.5**0.5)/(j/m - 0.5**0.5)/m, 20000, 20000) - expected) < 1e-3
    # the point 0 among the points of the sum (the summand is not defined there); a rational point inside,
    # which k/n is for some n; a pole for one value of the parameter only (the harmonic sum at x = 0)
    assert limit_seq(Sum(sin(k*x/n)/k, (k, 0, n)), n) is None
    half = Rational(1, 2)
    assert limit_seq(Sum(sin(k/n - half)/(k/n - half)/n, (k, 1, n)), n) is None
    assert limit_seq(Sum((k/n)/((k/n)**2 + x**2)/n, (k, 1, n)), n) is None


def test_riemann_sums_with_a_closed_form_which_holds_on_one_side_of_a_parameter() -> None:
    # limit_seq(Sum((exp(k*x/n) - 1)/k, (k, 1, n)), n) would be Ei(x) - log(x) - EulerGamma, the integral of
    # (exp(x*t) - 1)/t over (0, 1) as the integrator gives it for a real x (SymPy 1.14 too): right for x > 0,
    # with an imaginary part -I*pi for x < 0 (the value is Ei(x) - log(-x) - EulerGamma there). The integral
    # is compared with a quadrature on each side of every parameter, and refused when it differs
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    x, p = Symbol('x', real=True), Symbol('p', positive=True)
    found = limit_seq(Sum((exp(k*x/n) - 1)/k, (k, 1, n)), n)
    if found is not None:
        for at in (Integer(2), Rational(-5, 2)):
            v = float(at)
            expected = float(mpmath.ei(v) - mpmath.log(abs(v)) - mpmath.euler)
            assert abs(complex(as_expr(found.subs(x, at)).evalf(20)) - expected) < 1e-12
    found = limit_seq(Sum((exp(k*p/n) - 1)/k, (k, 1, n)), n)
    assert found is not None
    assert abs(_value(found, p, Integer(2)) - float(mpmath.ei(2) - mpmath.log(2) - mpmath.euler)) < 1e-12
    assert abs(_partial_sum(lambda j, m: (math.exp(2*j/m) - 1)/j, 20000, 20000) - _value(found, p, Integer(2))) < 1e-3


def test_riemann_sums_with_a_pole_at_an_end() -> None:
    # limit_seq(Sum(cos(k/n)/k, (k, 1, n)), n) was None: cos(x)/x has a pole at the end 0 and no integral.
    # Without the pole, (cos(x) - 1)/x has Riemann sums, and the sums of the pole are harmonic numbers:
    # the sum is log(n) + Ci(1) + o(1)
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    assert limit_seq(Sum(cos(k/n)/k, (k, 1, n)), n) == oo
    found = limit_seq(Sum(cos(k/n)/k, (k, 1, n)) - log(n), n)
    assert found is not None and abs(float(found.evalf(20)) - float(mpmath.ci(1))) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.cos(j/m)/j, 20000, 20000) - math.log(20000) - float(mpmath.ci(1))) < 1e-4
    found = limit_seq(Sum(exp(k/n)/k, (k, 1, n)) - log(n), n)
    assert found is not None and abs(float(found.evalf(20)) - float(mpmath.ei(1))) < 1e-12
    assert abs(_partial_sum(lambda j, m: math.exp(j/m)/j, 20000, 20000) - math.log(20000) - float(mpmath.ei(1))) < 1e-3
    assert limit_seq(Sum(exp(k/n)/k, (k, 2, 3*n))/log(n), n) == 1
    # (other limits of the sum: the first terms and the length of the interval are in the constant)
    found = limit_seq(Sum(cos(k/n)/k, (k, 3, 2*n)) - log(n), n)
    assert found is not None and abs(float(found.evalf(20)) - float(mpmath.ci(2) - 1.5)) < 1e-12
    near = math.fsum(math.cos(j/20000)/j for j in range(3, 40001)) - math.log(20000)
    assert abs(near - float(mpmath.ci(2) - 1.5)) < 1e-4
    # the upper end, and the two ends
    found = limit_seq(Sum(cos(k/n)/(n - k), (k, 1, n - 1)) - cos(1)*log(n), n)
    expected = math.cos(1)*float(mpmath.ci(1)) + math.sin(1)*float(mpmath.si(1))
    assert found is not None and abs(float(found.evalf(20)) - expected) < 1e-12
    near = math.fsum(math.cos(j/20000)/(20000 - j) for j in range(1, 20000)) - math.cos(1)*math.log(20000)
    assert abs(near - expected) < 1e-3
    assert limit_seq(n*Sum(1/(k*(n - k)), (k, 1, n - 1))/log(n), n) == 2
    assert limit_seq(n*Sum(1/(k*(n - k)), (k, 1, n - 1)) - 2*log(n), n) == 2*EulerGamma
    # a parameter: the value at the parameter 0 has its case, and the form is right on both sides of it
    x = Symbol('x', real=True)
    found = limit_seq(Sum(cos(k*x/n)/k, (k, 1, n)) - log(n), n)
    assert found is not None
    for at in (Rational(7, 10), Rational(-13, 10), Integer(0)):
        v = float(at)
        near = _partial_sum(lambda j, m: math.cos(v*j/m)/j, 20000, 20000) - math.log(20000)
        value = complex(as_expr(found.subs(x, at)).evalf(20))
        assert abs(value.imag) < 1e-12 and abs(value.real - near) < 1e-3
    # (a pole of the order 2 stayed, None: test_riemann_sums_with_a_pole_of_a_higher_order_at_an_end; one
    # inside the interval stays)
    assert limit_seq(Sum(1/(k - n/2), (k, 1, n)), n) is None


def test_riemann_sums_whose_integral_was_not_taken() -> None:
    # limit_seq(Sum(n*(cos(k*a/n) - 1)/k**2, (k, 1, n)), n) was None: the integral of (cos(a*x) - 1)/x**2
    # over (0, 1) comes with the condition Abs(arg(a**(-2))) <= 0, which only says that a is not 0, and an
    # unevaluated case for the rest. The value at a = 0 is computed; the integrator may give it as a case
    # of its own, and it is that of the general form here
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.integrals.integral import Integral
    a = Symbol('a', real=True)
    found = limit_seq(Sum(n*(cos(k*a/n) - 1)/k**2, (k, 1, n)), n)
    assert found is not None and not found.has(Integral)
    for at in (Rational(7, 10), Rational(-13, 10), Integer(0)):
        v = float(at)
        near = _partial_sum(lambda j, m: m*(math.cos(v*j/m) - 1)/j**2, 20000, 20000)
        assert abs(_value(found, a, at) - near) < 1e-3
    # (two conditions of this kind, after the cases a = 1 and a = -1 of the integrator)
    found = limit_seq(Sum(sin(a*k/n)*cos(k/n)/k, (k, 1, n)), n)
    assert found is not None
    for at in (Rational(7, 10), Rational(-13, 10), Integer(1), Integer(-1), Integer(0), Rational(5, 2)):
        v = float(at)
        near = _partial_sum(lambda j, m: math.sin(v*j/m)*math.cos(j/m)/j, 20000, 20000)
        assert abs(_value(found, a, at) - near) < 1e-3
    # limit_seq(Sum(sin(pi*k/n)/(n - k), (k, 1, n - 1)), n) was None: the integral of sin(pi*x)/(1 - x) over
    # (0, 1), whose removable singularity is at the upper end, is not found; from the other end it is Si(pi)
    import mpmath
    found = limit_seq(Sum(sin(pi*k/n)/(n - k), (k, 1, n - 1)), n)
    assert found is not None and abs(float(found.evalf(20)) - float(mpmath.si(mpmath.pi))) < 1e-12
    near = math.fsum(math.sin(math.pi*j/20000)/(20000 - j) for j in range(1, 20000))
    assert abs(near - float(mpmath.si(mpmath.pi))) < 1e-3
    # (the term of k = 0 is 0)
    assert limit_seq(Sum(sin(pi*k/n)/(n - k), (k, 0, n - 1)), n) == found


def test_riemann_sum_with_a_real_parameter_of_either_sign() -> None:
    # the bug: limit_seq(Sum((exp(k*x/n) - 1)/k, (k, 1, n)), n) with a real x was refused (None) by the guard
    # above, because the integral of (exp(x*t) - 1)/t over (0, 1) was wrong for x < 0; with the integral
    # Ei(x) - log(Abs(x)) - EulerGamma (0 at x = 0) the limit is found, on both sides and at 0
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    x = Symbol('x', real=True)
    found = limit_seq(Sum((exp(k*x/n) - 1)/k, (k, 1, n)), n)
    assert found is not None
    for at in (Integer(2), Rational(-5, 2), Rational(1, 3), Integer(-1), Integer(0)):
        v = float(at)
        expected = float(mpmath.ei(v) - mpmath.log(abs(v)) - mpmath.euler) if v != 0 else 0.0
        assert abs(complex(as_expr(found.subs(x, at)).evalf(20)) - expected) < 1e-12, at
        assert abs(_partial_sum(lambda j, m: math.expm1(v*j/m)/j, 20000, 20000) - expected) < 1e-3, at


def test_riemann_sums_with_a_pole_of_a_higher_order_at_an_end() -> None:
    # limit_seq(Sum(n*cos(k/n)/k**2, (k, 1, n))/n**2, n) was None: cos(x)/x**2 has a double pole at the end 0.
    # Without its pole part the function has Riemann sums, and the sums of 1/k**2 are tails of zeta(2):
    # the sum is pi**2*n/6 - cos(1) - Si(1) + o(1); against the partial sums at n = 2000 and 64000
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import zeta
    double = Sum(n*cos(k/n)/k**2, (k, 1, n))
    assert limit_seq(double/n**2, n) == 0 and limit_seq(double/n, n) == pi**2/6
    found = limit_seq(double - n*pi**2/6, n)
    expected = -math.cos(1) - float(mpmath.si(1))
    assert found is not None and abs(float(found.evalf(20)) - expected) < 1e-12
    for size, tolerance in ((2000, 1e-3), (64000, 1e-4)):
        partial = _partial_sum(lambda j, m: m*math.cos(j/m)/j**2, size, size)
        assert abs(partial/size**2) < 2/size and abs(partial/size - math.pi**2/6) < 2/size
        assert abs(partial - size*math.pi**2/6 - expected) < tolerance
    # a simple pole under the double one, and another first point
    found = limit_seq(Sum(n*exp(k/n)/k**2, (k, 2, n)) - n*(pi**2/6 - 1) - log(n), n)
    expected = float(mpmath.ei(1)) - math.e
    assert found is not None and abs(float(found.evalf(20)) - expected) < 1e-12
    for size, tolerance in ((2000, 1e-3), (64000, 1e-4)):
        partial = math.fsum(size*math.exp(j/size)/j**2 for j in range(2, size + 1))
        assert abs(partial - size*(math.pi**2/6 - 1) - math.log(size) - expected) < tolerance
    # the upper end: the sum of k/(n - k)**2 is n*harmonic(n, 2) - harmonic(n)
    assert limit_seq(Sum(k/(n - k)**2, (k, 0, n - 1)) - n*pi**2/6 + log(n), n) == -1 - EulerGamma
    # a pole of the order 3
    triple = Sum(n**2*cos(k/n)/k**3, (k, 1, n))
    assert limit_seq(triple/n**2, n) == zeta(3)
    assert abs(_partial_sum(lambda j, m: m**2*math.cos(j/m)/j**3, 2000, 2000)/2000**2 - float(mpmath.zeta(3))) < 1e-5


def test_riemann_sums_with_a_double_pole_at_the_upper_end_and_a_trigonometric_numerator() -> None:
    # limit_seq(Sum(n*cos(k/n)/(n - k)**2, (k, 0, n - 1))/n, n) was None (after 40 s): without its pole part the
    # function, mirrored for the integral, is (cos(1)*(cos(x) - 1) + sin(1)*(sin(x) - x))/x**2, which was
    # integrated expanded, term by term (cos(1)*cos(x)/x**2 has no integral). Against the partial sums at n =
    # 2000 and 64000
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import Ci, Si
    from sympy_extras.series.limitseq import _angle_sums_expanded, _collected_by_constants
    from sympy_extras.core.symbol import Dummy
    x = Dummy('x')
    collected = _collected_by_constants(cos(1)*cos(x)/x**2 + sin(1)*sin(x)/x**2 - sin(1)/x - cos(1)/x**2, x)
    assert collected == cos(1)*((cos(x) - 1)/x**2) + sin(1)*((sin(x) - x)/x**2)
    cosine = Sum(n*cos(k/n)/(n - k)**2, (k, 0, n - 1))
    assert limit_seq(cosine/n, n) == pi**2*cos(1)/6
    found = limit_seq(cosine - n*cos(1)*pi**2/6 - sin(1)*log(n), n)
    exact = -cos(1) + cos(1)*(1 - cos(1) - Si(1)) + sin(1)*(1 - sin(1) + Ci(1))
    assert found is not None and abs(float((found - exact).evalf(20))) < 1e-12
    expected = float(exact.evalf(20))
    for size, tolerance in ((2000, 1e-3), (64000, 1e-4)):
        partial = math.fsum(size*math.cos(j/size)/(size - j)**2 for j in range(size))
        assert abs(partial/size - math.pi**2*math.cos(1)/6) < 10/size
        assert abs(partial - size*math.cos(1)*math.pi**2/6 - math.sin(1)*math.log(size) - expected) < tolerance
    sine = Sum(n*sin(k/n)/(n - k)**2, (k, 0, n - 1))
    assert limit_seq(sine/n, n) == pi**2*sin(1)/6
    found = limit_seq(sine - n*sin(1)*pi**2/6 + cos(1)*log(n), n)
    exact = -sin(1) + sin(1)*(1 - cos(1) - Si(1)) - cos(1)*(1 - sin(1) + Ci(1))
    assert found is not None and abs(float((found - exact).evalf(20))) < 1e-12
    expected = float(exact.evalf(20))
    for size, tolerance in ((2000, 1e-3), (64000, 1e-4)):
        partial = math.fsum(size*math.sin(j/size)/(size - j)**2 for j in range(size))
        assert abs(partial - size*math.sin(1)*math.pi**2/6 + math.cos(1)*math.log(size) - expected) < tolerance
    # a square of a cosine (the square of the sine, which vanishes at the pole, was found)
    square = Sum(n*cos(pi*k/n)**2/(n - k)**2, (k, 1, n - 1))
    assert limit_seq(square/n, n) == pi**2/6
    found = limit_seq(square - n*pi**2/6, n)
    assert found is not None and abs(float((found + pi*Si(2*pi) + 1).evalf(20))) < 1e-12
    expected = float(found.evalf(20))
    for size, tolerance in ((2000, 3e-3), (64000, 1e-4)):
        partial = _partial_sum(lambda j, m: m*math.cos(math.pi*j/m)**2/(m - j)**2, size, size - 1)
        assert abs(partial - size*math.pi**2/6 - expected) < tolerance
    # another frequency and another last point (cos(2 - 2*x) is not written in powers of cos(x))
    double = Sum(n*cos(2*k/n)/(n - k)**2, (k, 0, n - 2))
    found = limit_seq(double - n*cos(2)*(pi**2/6 - 1) - 2*sin(2)*log(n), n)
    assert found is not None
    expected = float(found.evalf(20))
    for size, tolerance in ((2000, 1e-3), (64000, 1e-4)):
        partial = math.fsum(size*math.cos(2*j/size)/(size - j)**2 for j in range(size - 1))
        assert abs(partial - size*math.cos(2)*(math.pi**2/6 - 1) - 2*math.sin(2)*math.log(size) - expected) < tolerance
    # products and powers (as sums of sines and cosines, the constants of the pole part too)
    assert limit_seq(Sum(n*sin(k/n)*cos(k/n)/(n - k)**2, (k, 0, n - 1))/n, n) == pi**2*sin(1)*cos(1)/6
    assert abs(math.fsum(math.sin(j/64000)*math.cos(j/64000)/(64000 - j)**2 for j in range(64000))
               - math.pi**2*math.sin(2)/12) < 1e-4
    found = limit_seq(Sum(n*sin(k/n)**2/(n - k)**2, (k, 0, n - 1)) - n*sin(1)**2*pi**2/6 + sin(2)*log(n), n)
    assert found is not None
    expected = float(found.evalf(20))
    for size, tolerance in ((2000, 1e-3), (64000, 1e-4)):
        partial = math.fsum(size*math.sin(j/size)**2/(size - j)**2 for j in range(size))
        assert abs(partial - size*math.sin(1)**2*math.pi**2/6 + math.sin(2)*math.log(size) - expected) < tolerance
    assert _angle_sums_expanded(cos(2*(x - 1)), x) == cos(2)*cos(2*x) + sin(2)*sin(2*x)


def test_rational_sums_with_a_pole_inside_the_range() -> None:
    # the bugs: limit_seq(Sum(1/(k - n/2 + 1/3), (k, 1, n)), n) and Sum(1/(k - n + 1/3), (k, 1, 2*n)) were
    # None (a pole of the summand between the limits, which is no point of the sum). The sum of c/(k -
    # r)**m is a difference of polygamma functions, those of an argument which tends to -oo written by the
    # reflection formula: the principal value of the integral and pi*cot(pi*r), the term of the position
    # of the points with respect to the pole, which depends on the class of n when the slope of the pole
    # is no integer
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import cot

    def partial(term: Callable[[int, int], mpmath.mpf], first: Callable[[int], int], last: Callable[[int], int],
                size: int) -> mpmath.mpf:
        return mpmath.fsum(term(j, size) for j in range(first(size), last(size) + 1))

    def number(e: Expr) -> mpmath.mpf:
        value = numeric_value(e, 120)
        assert value is not None
        return value.real

    third, half = mpmath.mpf(1)/3, mpmath.mpf(1)/2
    with mpmath.workdps(30):
        # the slope of the pole is an integer: a limit
        cases: list[tuple[Expr, Expr, Callable[[int, int], mpmath.mpf], Callable[[int], int],
                          Callable[[int], int]]] = [
            (Sum(1/(k - n + Rational(1, 3)), (k, 1, 2*n)), sqrt(3)*pi/3,
             lambda j, size: 1/(j - size + third), lambda size: 1, lambda size: 2*size),
            (Sum(n/((k + n)*(k - n + Rational(1, 3))), (k, 1, 2*n)), sqrt(3)*pi/6 - log(3)/2,
             lambda j, size: size/((j + size)*(j - size + third)), lambda size: 1, lambda size: 2*size),
            (Sum(1/(k - n + sqrt(2)), (k, 1, 2*n)), pi*cot(sqrt(2)*pi),
             lambda j, size: 1/(j - size + mpmath.sqrt(2)), lambda size: 1, lambda size: 2*size),
            (Sum(1/(3*k - 2*n + Rational(1, 2)), (k, n, 2*n)), log(4)/3,
             lambda j, size: 1/(3*j - 2*size + half), lambda size: size, lambda size: 2*size),
            # no pole in the range: the Riemann sums of before and their neighbours
            (Sum(1/(k + n + Rational(1, 3)), (k, 1, n)), log(2),
             lambda j, size: 1/(j + size + third), lambda size: 1, lambda size: size),
            (Sum(1/(k - 2*n - Rational(1, 3)), (k, 1, n)), -log(2),
             lambda j, size: 1/(j - 2*size - third), lambda size: 1, lambda size: size),
            # a pole at an end with a shift, and a pole of the order 2 at the lower end with one
            (Sum(1/(k - n - Rational(1, 3)), (k, 1, n)) + log(n), -3*log(3)/2 - sqrt(3)*pi/6 - EulerGamma,
             lambda j, size: 1/(j - size - third) + mpmath.log(size)/size, lambda size: 1, lambda size: size),
            (Sum(1/(k + Rational(1, 3)), (k, 1, n)) - log(n), -3 + EulerGamma + sqrt(3)*pi/6 + 3*log(3)/2,
             lambda j, size: 1/(j + third) - mpmath.log(size)/size, lambda size: 1, lambda size: size),
            (Sum(n/(k + Rational(1, 2))**2, (k, 1, n)) - n*(pi**2/2 - 4), Integer(-1),
             lambda j, size: size/(j + half)**2 - (mpmath.pi**2/2 - 4), lambda size: 1, lambda size: size),
            (Sum(n/k**2, (k, 1, n)) - n*pi**2/6, Integer(-1),
             lambda j, size: mpmath.mpf(size)/j**2 - mpmath.pi**2/6, lambda size: 1, lambda size: size),
        ]
        for e, expected, term, first, last in cases:
            assert limit_seq(e, n) == expected, e
            # the partial sums approach the value like 1/size
            errors = [abs(partial(term, first, last, size) - number(expected)) for size in (500, 4000)]
            assert errors[1] < errors[0]/4 and errors[1] < 2e-3, (e, errors)
        # the slope is 1/2 or 1/3: one limit for each class of n, bounds for the sequence
        classes: list[tuple[Expr, list[Expr], Callable[[int, int], mpmath.mpf]]] = [
            (Sum(1/(k - n/2 + Rational(1, 3)), (k, 1, n)), [sqrt(3)*pi/3, -sqrt(3)*pi],
             lambda j, size: 1/(j - mpmath.mpf(size)/2 + third)),
            (Sum(1/(2*k - n - Rational(1, 3)), (k, 1, n)), [-sqrt(3)*pi/2, sqrt(3)*pi/6],
             lambda j, size: 1/(2*j - size - third)),
            (Sum(1/(k - n/2 + Rational(1, 3))**2, (k, 1, n)), [4*pi**2/3, 4*pi**2],
             lambda j, size: 1/(j - mpmath.mpf(size)/2 + third)**2),
            (Sum(1/(k - n/3 + Rational(1, 4)), (k, 1, n)),
             [log(2) + pi, log(2) - pi*(2 + sqrt(3)), log(2) - pi*(2 - sqrt(3))],
             lambda j, size: 1/(j - mpmath.mpf(size)/3 + mpmath.mpf(1)/4)),
        ]
        for e, values, term in classes:
            numbers = [number(value) for value in values]
            found = limit_seq(e, n)
            assert isinstance(found, AccumBounds), e
            assert abs(number(found.min) - min(numbers)) < mpmath.mpf(10)**-25, e
            assert abs(number(found.max) - max(numbers)) < mpmath.mpf(10)**-25, e
            period = len(values)
            for j in range(period):
                errors = [abs(partial(term, lambda size: 1, lambda size: size, period*size + j) - numbers[j])
                          for size in (300, 2400)]
                assert errors[1] < errors[0]/4 and errors[1] < 5e-3, (e, j, errors)
    assert limit_seq(Sum(1/(k - n/2 + Rational(1, 3)), (k, 1, n)), n) == accum_bounds(-sqrt(3)*pi, sqrt(3)*pi/3)
    # a term of the sum is not defined for the n of a class: no limit (an integer pole in the range)
    assert limit_seq(Sum(1/(k - n/2 + Rational(1, 2)), (k, 1, n)), n) is None
    assert limit_seq(Sum(1/(k - n/3 + Rational(1, 3)), (k, 1, n)), n) is None
    assert limit_seq(Sum(1/(k - n/2), (k, 1, n)), n) is None
    # an irrational slope: the position of the points has no period
    assert limit_seq(Sum(1/(k - sqrt(2)*n/2 + 1), (k, 1, 2*n)), n) is None      # (CoercionFailed came out)
    # both classes tend to oo
    assert limit_seq(Sum(n/(k - n/2 + Rational(1, 3))**2, (k, 1, n)), n) == oo


def test_digamma_differences_next_to_a_constant() -> None:
    # the limit of 1 - digamma(3*x) + digamma(x) at oo was 1 (SymPy 1.14 too): the leading term of the
    # digamma function of an argument which tends to oo was -log(x) without log(3), and once log(x) is a
    # symbol of its own these terms cancel next to a constant of the same order
    import mpmath
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import digamma, polygamma
    x = Symbol('x', positive=True)
    assert limit(1 - digamma(3*x) + digamma(x), x, oo) == 1 - log(3)
    assert limit(1 + polygamma(0, 3*x + 1) - polygamma(0, x + 1), x, oo) == 1 + log(3)
    assert limit(digamma(3*x) - log(x) + 1, x, oo) == 1 + log(3)
    assert limit(digamma(3*x) - digamma(x), x, oo) == log(3)
    assert digamma(3/x).as_leading_term(x) == log(3) - log(x)
    with mpmath.workdps(30):
        values = [1 - mpmath.digamma(3*t) + mpmath.digamma(t) for t in (mpmath.mpf(10)**6, mpmath.mpf(10)**12)]
        assert abs(values[1] - (1 - mpmath.log(3))) < mpmath.mpf(10)**-11 < abs(values[0] - (1 - mpmath.log(3)))


def test_periodic_waves_by_the_classes_of_the_index() -> None:
    # the bug: limit_seq(cot(pi*n - pi/3), n) was AccumBounds(-oo, oo), the limit of the function of a real
    # variable, although the sequence is the constant -sqrt(3)/3: a trigonometric function of pi*n*p/q + c
    # takes one value on each class of n modulo its period
    import mpmath
    from sympy_extras.functions import cot, sec, tan
    c = Symbol('c', real=True)

    def bounds(e: Expr) -> AccumBounds:
        found = limit_seq(e, n)
        assert isinstance(found, AccumBounds), e
        return found

    def number(e: Expr) -> mpmath.mpf:
        value = numeric_value(e, 120)
        assert value is not None
        return mpmath.re(value)

    assert limit_seq(cot(pi*n - pi/3), n) == -sqrt(3)/3
    assert limit_seq(sin(pi*n/2)**2 + cos(pi*n/2)**2, n) == 1
    assert limit_seq(n*cot(pi*n + c)/(2*n + 1), n) == cot(c)/2
    assert limit_seq(sin(pi*n/2), n) == accum_bounds(-1, 1)
    assert limit_seq(cos(2*pi*n/3) + sin(n)/n, n) == accum_bounds(Rational(-1, 2), 1)
    assert limit_seq(n*sin(pi*n/3)/(n + 1), n) == accum_bounds(-sqrt(3)/2, sqrt(3)/2)
    assert limit_seq(tan(pi*n/4 + pi/8), n) == accum_bounds(-1 - sqrt(2), 1 + sqrt(2))
    # the bounds of a class which has bounds of its own
    assert limit_seq(sin(pi*n/2) + cos(n), n) == accum_bounds(-2, 2)
    assert limit_seq(n*sin(pi*n/2), n) == accum_bounds(-oo, oo)
    # a pole on a class (tan(pi*n/2) at the odd n), values which are not compared: no limit
    assert limit_seq(tan(pi*n/2), n) is None
    assert limit_seq(cos(pi*n/2 + c), n) is None
    # against the terms themselves, over two periods far out
    with mpmath.workdps(30):
        for e in (cot(pi*n - pi/3) + 1/n, n*sin(pi*n/3)/(n + 1), tan(pi*n/4 + pi/8), sec(pi*n/7),
                  cos(2*pi*n/3) + sin(n)/n):
            found = limit_seq(e, n)
            assert found is not None
            low, high = (found.min, found.max) if isinstance(found, AccumBounds) else (found, found)
            terms = [number(as_expr(e.subs(n, Integer(10**6 + j)))) for j in range(28)]
            assert abs(min(terms) - number(low)) < 1e-5 and abs(max(terms) - number(high)) < 1e-5, e
    assert bounds(sec(pi*n/7)).max == sec(3*pi/7)


def test_limit_seq_returns_within_the_time_limit() -> None:
    # the hang: limit_seq(sin(pi*n/2)*log(n)/n + cos(pi*n/2), n) did not return within 100 s. The even
    # and the odd terms do not separate the values of the waves; the limit of the absolute value of a term
    # was tried next, whose differences grow at every trial (now the classes modulo 4)
    import time
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.settings import configure
    assert limit_seq(sin(pi*n/2)*log(n)/n + cos(pi*n/2), n) == accum_bounds(-1, 1)
    assert limit_seq(abs_(sin(pi*n/2))*log(n)/n, n) == 0
    # without a period the limits of the differences are still not found: None when the time is up
    started = time.monotonic()
    with configure(timeout=2.0, time_scale=1.0):
        found = limit_seq(abs_(sin(n))*log(n)/n, n)
    assert found is None or found == 0
    assert time.monotonic() - started < 60


def test_limit_of_a_sum_which_factors_and_expands_again() -> None:
    # the hang (SymPy 1.14 too): the heuristics factor the sum, find no limit of the product, expand it
    # again with ratsimp and take the limit of the sum, without end
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.limits import limit
    from sympy_extras.core.numbers import oo
    from sympy_extras.functions.elementary.complexes import abs_
    x = Symbol('x', positive=True)
    # (the difference of the two moduli takes both signs in every period)
    assert limit(log(x)*(abs_(sin(1/x)) - abs_(sin(1 + 1/x))), x, 0) == AccumBounds(-oo, oo)


def test_rational_sums_with_a_pole_and_a_polynomial_part() -> None:
    # limit_seq(Sum(k/(n*(k - n + 1/3)), (k, 1, 2*n)), n) was None: the partial fractions in k,
    # 1/n + (n - 1/3)/(n*(k - n + 1/3)), have a polynomial part, which is summed by the sums of the powers
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    third, quarter = mpmath.mpf(1)/3, mpmath.mpf(1)/4

    def number(e: Expr) -> mpmath.mpf:
        value = numeric_value(e, 120)
        assert value is not None
        return value.real

    with mpmath.workdps(30):
        cases: list[tuple[Expr, Expr, Expr, Callable[[int, int], mpmath.mpf], int]] = [
            (k/(n*(k - n + Rational(1, 3))), 2*n, 2 + sqrt(3)*pi/3, lambda j, size: j/(size*(j - size + third)), 2),
            (k**2/(n**2*(k - n + Rational(1, 3))), 2*n, 4 + sqrt(3)*pi/3,
             lambda j, size: mpmath.mpf(j)**2/(size**2*(j - size + third)), 2),
            ((k + n)/(n*(k - 2*n + Rational(1, 4))), 3*n, 3 - 3*log(2) + 3*pi,
             lambda j, size: (j + size)/(size*(j - 2*size + quarter)), 3),
        ]
        for term, upper, expected, value, width in cases:
            found = limit_seq(Sum(term, (k, 1, upper)), n)
            assert found is not None and abs(number(found) - number(expected)) < mpmath.mpf(10)**-25, term
            errors = [abs(mpmath.fsum(value(j, size) for j in range(1, width*size + 1)) - number(expected))
                      for size in (500, 4000)]
            assert errors[1] < errors[0]/4 and errors[1] < 1e-3, (term, errors)
    # a fractional slope: the classes of n
    assert limit_seq(Sum(k/(n*(k - n/2 + Rational(1, 3))), (k, 1, n)), n) == \
        accum_bounds(1 - sqrt(3)*pi/2, 1 + sqrt(3)*pi/6)
    # the sum diverges with its polynomial part
    assert limit_seq(Sum(k/(k - n + Rational(1, 3)), (k, 1, 2*n)), n) == oo


def test_interior_pole_of_a_summand_which_is_no_rational_function() -> None:
    # limit_seq(Sum(cos(k/n)/(k - n/2 + 1/3), (k, 1, n)), n) was None: the summand N(k)/(k - r) is
    # (N(k) - N(r))/(k - r), whose sums tend to an integral, plus N(r)/(k - r), the sum of the rational
    # case (the principal value and the position of the points, by the classes of n)
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import Si
    third, half = mpmath.mpf(1)/3, mpmath.mpf(1)/2

    def number(e: Expr) -> mpmath.mpf:
        value = numeric_value(e, 120)
        assert value is not None
        return value.real

    def partial(term: Callable[[int, int], mpmath.mpf], last: int, size: int) -> mpmath.mpf:
        return mpmath.fsum(term(j, size) for j in range(1, last + 1))

    with mpmath.workdps(30):
        # an integer slope: one limit
        found = limit_seq(Sum(cos(k/n)/(k - n + Rational(1, 3)), (k, 1, 2*n)), n)
        assert found is not None and (found - (sqrt(3)*pi*cos(1)/3 - 2*sin(1)*Si(1))).expand() == 0
        errors = [abs(partial(lambda j, size: mpmath.cos(mpmath.mpf(j)/size)/(j - size + third), 2*size, size)
                      - number(found)) for size in (500, 4000)]
        assert errors[1] < errors[0]/4 and errors[1] < 1e-3
        # the slope 1/2: the two classes of n; the slope 2/3: three
        found = limit_seq(Sum(cos(k/n)/(k - n/2 + Rational(1, 3)), (k, 1, n)), n)
        assert isinstance(found, AccumBounds)
        principal = -2*sin(Rational(1, 2))*Si(Rational(1, 2))
        assert abs(number(found.min) - number(principal - sqrt(3)*pi*cos(Rational(1, 2)))) < mpmath.mpf(10)**-25
        assert abs(number(found.max) - number(principal + sqrt(3)*pi*cos(Rational(1, 2))/3)) < mpmath.mpf(10)**-25
        for size, end in ((4000, found.max), (4001, found.min)):
            value = partial(lambda j, total: mpmath.cos(mpmath.mpf(j)/total)/(j - mpmath.mpf(total)/2 + third), size, size)
            assert abs(value - number(end)) < 2e-3, size
        found = limit_seq(Sum(exp(k/n)/(3*k - 2*n + Rational(1, 2)), (k, 1, n)), n)
        assert isinstance(found, AccumBounds)
        values = [partial(lambda j, total: mpmath.exp(mpmath.mpf(j)/total)/(3*j - 2*total + half), size, size)
                  for size in (6000, 6001, 6002)]
        assert abs(max(values) - number(found.max)) < 2e-3 and abs(min(values) - number(found.min)) < 2e-3
        assert number(found.min) + 1 < sorted(values)[1] < number(found.max) - 1
    # a term of the sum is not defined for the even n (the pole at an integer): no limit
    assert limit_seq(Sum(cos(k/n)/(k - n/2), (k, 1, n)), n) is None


def test_interior_poles_with_a_rational_factor() -> None:
    # all of these were None: another factor in the denominator next to the pole inside the range (with no
    # root in the range, a root at n, a second pole), an exponential with a negative exponent (its integral
    # (1 - exp(u))/(u*exp(u)) was not found), a double pole. Against the partial sums, whose error is O(1/n)
    import mpmath
    from sympy_extras.concrete.expr_with_limits import Sum
    third, quarter = Rational(1, 3), Rational(1, 4)
    cases: list[tuple[Expr, int, Callable[[mpmath.mpf, int], mpmath.mpf]]] = [
        (n*cos(k/n)/((k + n)*(k - n + third)), 2,
         lambda j, size: size*mpmath.cos(j/size)/((j + size)*(j - size + mpmath.mpf(1)/3))),
        (n*exp(-k/n)/((k - n + third)*(k - 2*n + quarter)), 3,
         lambda j, size: size*mpmath.exp(-j/size)/((j - size + mpmath.mpf(1)/3)*(j - 2*size + mpmath.mpf(1)/4))),
        (cos(k/n)/(k - n + third)**2, 2, lambda j, size: mpmath.cos(j/size)/(j - size + mpmath.mpf(1)/3)**2)]
    for term, last, f in cases:
        found = limit_seq(Sum(term, (k, 1, last*n)), n)
        assert found is not None, term
        value = numeric_value(found, 100)
        assert value is not None
        errors = [abs(mpmath.fsum(f(mpmath.mpf(j), size) for j in range(1, last*size + 1)) - mpmath.re(value))
                  for size in (500, 4000)]
        assert errors[1] < errors[0]/4 and errors[1] < 1e-3, (term, found, errors)
    # the slope 1/2: a limit for each class of n
    found = limit_seq(Sum(n*cos(k/n)/((k + n)*(k - n/2 + third)), (k, 1, n)), n)
    assert isinstance(found, AccumBounds)
    for size, end in ((4000, found.max), (4001, found.min)):
        value = numeric_value(end, 100)
        assert value is not None
        total = mpmath.fsum(size*mpmath.cos(mpmath.mpf(j)/size)/((j + size)*(j - mpmath.mpf(size)/2 + mpmath.mpf(1)/3))
                            for j in range(1, size + 1))
        assert abs(total - mpmath.re(value)) < 2e-3, size


def test_polygamma_functions_of_an_argument_which_tends_to_minus_infinity() -> None:
    # the bug: the closed form of Sum(n/((k + n)*(k - n + 1/3)), (k, 1, 2*n)), with polygamma(0, 4/3 - n),
    # tended to -log(3)/2: the limit of polygamma(0, 4/3 - n) was taken as that of log(n), without the term
    # pi*cot(pi*(n - 1/3)) = -sqrt(3)*pi/3 of the reflection formula (the pole at k = n - 1/3)
    from sympy_extras.concrete.summations import summation
    from sympy_extras.functions.special.gamma_functions import polygamma
    third = Rational(1, 3)
    assert limit_seq(polygamma(0, n + 1) - polygamma(0, 4*third - n), n) == sqrt(3)*pi/3
    m = Symbol('m', integer=True, positive=True)
    closed = summation(m/((k + m)*(k - m + third)), (k, Integer(1), 2*m))
    assert closed.has(polygamma(0, 4*third - m))
    assert limit_seq(closed, m) == -log(3)/2 + sqrt(3)*pi/6


def test_no_differences_over_a_bounded_denominator() -> None:
    # the bug: the quotient of the differences was taken whatever the denominator, and the limit of
    # fibonacci(n)**(1/n), whose denominator ((2*GoldenRatio - 1)*GoldenRatio**n)**(1/n) tends to
    # GoldenRatio, was 0 (SymPy has the same)
    found = limit_seq(fibonacci(n)**(1/n), n)
    assert found is None or found == GoldenRatio
    assert limit_seq((2**n + 3**n)**(1/n), n) == 3
    assert limit_seq(n**3/2**n, n) == 0


def test_equal_limits_of_the_even_and_odd_terms() -> None:
    # both classes tend to GoldenRatio, written in two ways: the bounds had
    # equal ends (found by the Rust port)
    m = Symbol('m', integer=True, positive=True)
    assert limit_seq(fibonacci(n + 1)/fibonacci(n), n) == GoldenRatio
    assert limit_seq(fibonacci(m + 1)/fibonacci(m), m) == GoldenRatio
    assert limit_seq((-1)**m, m) == AccumBounds(-1, 1)
