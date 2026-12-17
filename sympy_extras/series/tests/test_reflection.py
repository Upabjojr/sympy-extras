"""Limits of gamma functions at -oo, against values between the poles."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, pi
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import beta, binomial, digamma, gamma, harmonic, loggamma, polygamma, sin, uppergamma
from sympy_extras.series.reflection import reflected

x = Symbol('x')
half = Rational(1, 2)


def test_reflected() -> None:
    for e in (gamma(-x), gamma(half - 2*x)/x, digamma(-x), polygamma(1, half - x), polygamma(2, -x)*gamma(x + 1)):
        other = reflected(e, x, oo, '-')
        assert other is not None and other != e
        for at in (Rational(17, 5), Rational(29, 7)):
            value = numeric_value((other - e).subs(x, at), 150)
            assert value is not None and abs(value) < mpmath.mpf(10)**-30, e
    assert reflected(loggamma(-x), x, oo, '-') is None
    assert reflected(gamma(x)/x, x, oo, '-') == gamma(x)/x


def test_limits_across_the_poles() -> None:
    # 1, 1, AccumBounds(-oo, oo), a Limit and oo*beta(-oo, 2): Stirling's series used at -oo
    assert limit(gamma(-x)/gamma(-x - 1), x, oo) == -oo
    assert limit(gamma(half - x)/gamma(-x), x, oo) == AccumBounds(-oo, oo)
    assert limit(sin(pi*x)*gamma(-x)*gamma(x + 1), x, oo) == -pi
    assert limit(binomial(-x, 3)/x**3, x, oo) == Rational(-1, 6)
    assert limit(x**2*beta(-x, 2), x, oo) == 1
    assert limit(digamma(half - x) - digamma(-half - x), x, oo) == 0
    # gamma(-oo), oo, oo, 0, zoo, uppergamma(-oo, 1)
    assert limit(gamma(x), x, -oo) == AccumBounds(-oo, oo)
    for e in (digamma(-x), harmonic(-x), polygamma(2, -x)/x, loggamma(-x), uppergamma(-x, 1)):
        assert isinstance(limit(e, x, oo), Limit), e
    assert isinstance(limit(digamma(1/x), x, 0, '-'), Limit)
    assert limit(digamma(x)*Integer(1), x, oo) == oo
