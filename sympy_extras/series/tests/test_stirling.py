"""Stirling's series of products of gamma functions at infinity, against
mpmath at large arguments and against known expansions (DLMF 5.11)."""
from __future__ import annotations

from sympy_extras._timeout import clock
from typing import Callable

import mpmath
import pytest

from sympy_extras.core import E, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order
from sympy_extras.functions import beta, binomial, exp, factorial, gamma, log, loggamma, rf
from sympy_extras.series.stirling import stirling_expansion, stirling_limit, stirling_series
from sympy_extras.settings import settings

n, x, a = Symbol('n'), Symbol('x'), Symbol('a')


def _relative_error(series: Expr, variable: Symbol, point: int, exact: mpmath.mpf) -> float:
    """``|series/exact - 1|`` at the point, the order term removed."""
    without = as_expr(series.replace(lambda node: isinstance(node, Order), lambda node: Integer(0)).subs(variable, point))
    value = complex(without.evalf(30))
    return abs(value/complex(exact) - 1)


def test_central_binomial_coefficient() -> None:
    # sympy/sympy#31275 V306, seventh pass: (binomial(2*n, n)/4**n).series(n, oo, 1) and .aseries(n, 2)
    # raised NotImplementedError('MRV set computation for functions in several variables not implemented.'),
    # and the gamma form came out as O(exp(-2*n*log(2)), (n, oo)), which is wrong (the function is
    # 1/sqrt(pi*n)*(1 - 1/(8*n) + 1/(128*n**2) + ...); SymPy 1.14 answers the same)
    central = binomial(2*n, n)/4**n
    assert central.series(n, oo, 1) == 1/(sqrt(pi)*sqrt(n)) + Order(1/n, (n, oo))
    assert central.aseries(n, 2) == 1/(sqrt(pi)*sqrt(n)) - 1/(8*sqrt(pi)*n**Rational(3, 2)) + Order(1/n**2, (n, oo))
    with_gamma = gamma(2*n + 1)/gamma(n + 1)**2/4**n
    assert with_gamma.series(n, oo, 1) == 1/(sqrt(pi)*sqrt(n)) + Order(1/n, (n, oo))
    assert with_gamma.series(n, oo, 3) == central.series(n, oo, 3)
    with mpmath.workdps(40):
        exact = mpmath.binomial(2000, 1000)/mpmath.mpf(4)**1000
    assert _relative_error(central.series(n, oo, 3), n, 1000, exact) < 1e-8
    assert _relative_error(central.series(n, oo, 1), n, 1000, exact) < 1e-3


def test_limit_of_the_central_binomial_coefficient_is_fast() -> None:
    # sympy/sympy#31275 V306, seventh pass: limit(sqrt(n)*binomial(2*n, n)/4**n, n, oo) took 12 s (Gruntz's
    # algorithm on exp(loggamma)); the first term of Stirling's series gives it
    start = clock()
    assert limit(sqrt(n)*binomial(2*n, n)/4**n, n, oo) == 1/sqrt(pi)
    assert limit(factorial(n)/(sqrt(2*pi*n)*(n/E)**n), n, oo) == 1
    assert limit(gamma(x + Rational(1, 2))/(sqrt(x)*gamma(x)), x, oo) == 1
    assert clock() - start < 2*settings.time_scale
    assert limit(gamma(n)/3**n, n, oo) == oo and limit(binomial(2*n, n)/5**n, n, oo) == 0
    assert limit(gamma(n)/n**n, n, oo) == 0 and limit(2**n/gamma(n/2), n, oo) == 0
    assert limit(gamma(n + a)/(gamma(n)*n**a), n, oo) == 1
    # what the first term does not decide is left to the other rules
    assert stirling_limit(gamma(n) + 1, n) is None and stirling_limit(gamma(n**2), n) is None
    assert stirling_limit(gamma(-n), n) is None and stirling_limit(a**n*gamma(n), n) is None
    assert limit(binomial(2*n, n)**(1/n), n, oo) == 4


def test_stirling_series_of_gamma() -> None:
    # sympy/sympy#31275 V306, seventh pass: gamma(x).series(x, oo, 3) raised PoleError('Asymptotic expansion
    # of Gamma around [oo] is not implemented.'). DLMF 5.11.3: sqrt(2*pi)*x**(x - 1/2)*exp(-x)*(1 + 1/(12*x)
    # + 1/(288*x**2) - 139/(51840*x**3) - ...)
    found = stirling_expansion(gamma(x), x, 5)
    assert found is not None
    assert (found.alpha, found.beta, found.gamma, found.constant) == (1, -1, Rational(-1, 2), sqrt(2)*sqrt(pi))
    assert found.coefficients == [1, Rational(1, 12), Rational(1, 288), Rational(-139, 51840), Rational(-571, 2488320)]
    series = gamma(x).series(x, oo, 3)
    assert series == sqrt(2)*sqrt(pi)*x**(x - Rational(1, 2))*exp(-x)*(1 + 1/(12*x) + 1/(288*x**2) + Order(1/x**3, (x, oo)))
    assert gamma(x).aseries(x, 3) == series
    with mpmath.workdps(40):
        assert _relative_error(series, x, 50, mpmath.gamma(50)) < 1e-6
        assert _relative_error(factorial(n).series(n, oo, 4), n, 50, mpmath.factorial(50)) < 1e-7
        assert _relative_error((gamma(x/2)**2).series(x, oo, 3), x, 60, mpmath.gamma(30)**2) < 1e-4
    # loggamma had its expansion: it is the logarithm of this one
    logarithm = complex(loggamma(x).series(x, oo, 2).removeO().subs(x, 1000).evalf(20))
    assert abs(logarithm - complex(mpmath.loggamma(1000))) < 1e-6


def test_stirling_series_of_quotients() -> None:
    # seventh pass: quotients of gamma functions without the factors x**x and exp(x) are ordinary series in
    # powers of x (the terms down to x**(-n)): against the rational functions they are, and DLMF 5.11.13
    assert (gamma(x + 1)/gamma(x)).series(x, oo, 3) == x + Order(1/x**3, (x, oo))
    assert ((x**2 + 1)*gamma(x)/gamma(x + 3)).series(x, oo, 4) == 1/x - 3/x**2 + 8/x**3 + Order(1/x**4, (x, oo))
    assert (x**3*beta(x, 3)).series(x, oo, 3) == 2 - 6/x + 14/x**2 + Order(1/x**3, (x, oo))
    assert (rf(x, 2)/x**2).series(x, oo, 2) == 1 + 1/x + Order(1/x**2, (x, oo))
    half = (gamma(x + Rational(1, 2))/gamma(x)).series(x, oo, 2)
    assert half == sqrt(x) - 1/(8*sqrt(x)) + 1/(128*x**Rational(3, 2)) + Order(1/x**2, (x, oo))
    # a symbolic shift: x**a*(1 + a*(a - 1)/(2*x) + ...)
    shifted = stirling_series(gamma(x + a)/gamma(x), x, 2)
    assert shifted == x**a*(1 + (a**2/2 - a/2)/x + Order(1/x**2, (x, oo)))
    # an exponential factor stays in front
    cases: list[tuple[Expr, Callable[[int], mpmath.mpf]]] = [
        (binomial(3*n, n), lambda k: mpmath.binomial(3*k, k)),
        (gamma(n + Rational(1, 3))*3**n/factorial(2*n), lambda k: mpmath.gamma(k + mpmath.mpf(1)/3)*3**k/mpmath.factorial(2*k))]
    for e, exact in cases:
        series = e.series(n, oo, 3)
        with mpmath.workdps(60):
            assert _relative_error(series, n, 40, exact(40)) < 1e-4, e
    # not products of this kind
    assert stirling_series(gamma(x) + 1, x, 2) is None and stirling_series(gamma(x**2), x, 2) is None
    assert stirling_series(gamma(-x), x, 2) is None and stirling_series(x**2 + 1, x, 2) is None


def test_gamma_quotient_minus_its_power() -> None:
    # the bug: the limit of gamma(x + pi)/gamma(x) - x**pi was not found in a minute, and it was 0, a wrong
    # value, for every positive symbol in the place of pi (the next term is c*(c - 1)/2*x**(c - 1))
    for c, expected in ((pi, oo), (Rational(3, 2), oo), (Integer(1), 0), (pi/4, 0), (Integer(0), 0), (-pi, 0)):
        e = gamma(x + c)/gamma(x) - x**c
        assert limit(e, x, oo) == expected, c
        exact = [mpmath.mpf(0)]*2
        with mpmath.workdps(400):
            power = mpmath.mpf(str(c.evalf(50)))
            for i, digits in enumerate((40, 80)):
                point = mpmath.mpf(10)**digits
                exact[i] = mpmath.exp(mpmath.loggamma(point + power) - mpmath.loggamma(point)) - point**power
        assert exact[1] > exact[0] > 1 if expected == oo else abs(exact[1]) < 1e-8, c
    p = Symbol('p', positive=True)
    with pytest.raises(NotImplementedError, match='sign of p - 1'):
        limit(gamma(x + p)/gamma(x) - x**p, x, oo)


def test_limits_of_sums_of_loggamma_with_a_parameter() -> None:
    # the bug: between 1 and 11 seconds each, in the comparisons of Gruntz's algorithm; DLMF 5.11.8
    assert limit(loggamma(x + a) - (x + a - Rational(1, 2))*log(x) + x, x, oo) == log(2*pi)/2
    assert limit(x*(loggamma(x + a) - loggamma(x) - a*log(x)), x, oo) == a**2/2 - a/2
    assert limit(x**(1 - a)*(gamma(x + a)/gamma(x) - x**a), x, oo) == a**2/2 - a/2
    assert limit(loggamma(2*x) - 2*loggamma(x) - 2*x*log(2), x, oo) == oo
    assert limit(loggamma(x) - x*log(x) + x, x, oo) == -oo
