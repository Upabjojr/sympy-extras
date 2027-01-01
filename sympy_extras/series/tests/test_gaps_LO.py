"""Gaps round, task LO: limits at infinity of gamma functions of gamma
functions (``series/enclosures.py`` and its use in ``core/limits.py``).

``log(gamma(log(gamma(x))))`` at ``oo`` was left unevaluated, and the limit
of ``digamma`` of it, or of the quotient of GR's notes in which the first
terms of ``exp(exp(digamma(...)))`` cancel, took minutes or hours in
Gruntz's algorithm. The bounds used are checked here with mpmath, and each
value against the expression at increasing points."""
from __future__ import annotations

import mpmath

from sympy_extras.core import E, EulerGamma, Symbol, oo, sqrt
from sympy_extras.core.limits import limit
from sympy_extras.functions import digamma, exp, gamma, harmonic, log, loggamma
from sympy_extras.series.enclosures import enclosed_limit, limit_by_parts, nested_gamma_functions

x = Symbol('x')
#: a context of its own (the global precision of mpmath is not changed)
M = mpmath.MPContext()
M.dps = 250


def test_the_bounds_hold() -> None:
    # DLMF 5.6.1, 5.9.13 and the bounds of exp(digamma(u)), from 1 + y <= exp(y) <= 1 + y + y**2 for |y| <= 1
    for text in ('0.01', '0.3', '1', '2.5', '7', '40', '1e3', '1e8', '1e20', '1e50'):
        u = M.mpf(text)
        stirling = (u - M.mpf(1)/2)*M.log(u) - u + M.log(2*M.pi)/2
        assert stirling < M.loggamma(u) < stirling + 1/(12*u)
        assert M.log(u) - 1/(2*u) - 1/(12*u**2) < M.digamma(u) < M.log(u) - 1/(2*u)
        if u >= 1:
            assert u - M.mpf(1)/2 - 1/(12*u) < M.exp(M.digamma(u)) < u - M.mpf(1)/2 + 1/(4*u)


def test_nested_gamma_functions_have_a_limit() -> None:
    # was Limit(log(gamma(log(gamma(x)))), x, oo, dir='-')
    assert limit(log(gamma(log(gamma(x)))), x, oo) == oo
    assert limit(gamma(log(gamma(x))), x, oo) == oo
    # log(gamma(L)) ~ L*log(L) with L ~ x*log(x)
    assert limit(log(gamma(log(gamma(x))))/(x*log(x)**2), x, oo) == 1
    for text in ('1e50', '1e200'):
        t = M.mpf(text)
        assert abs(M.loggamma(M.loggamma(t))/(t*M.log(t)**2) - 1) < 0.03
    assert limit(loggamma(loggamma(-x))/(x*log(-x)**2), x, -oo) == -1


def test_digamma_of_nested_gamma_functions() -> None:
    # took more than two minutes (by limit, after the usual route for its time, as in the next test)
    assert enclosed_limit(exp(digamma(log(gamma(log(gamma(x))))))/x, x, oo) == oo
    t = M.mpf(10)**50
    assert M.exp(M.digamma(M.loggamma(M.loggamma(t))))/t > 10**4


def test_the_quotient_of_the_series_round_is_minus_infinity() -> None:
    # GR's example: no answer in hours. exp(exp(digamma(F))) is exp(F - 1/2 + O(1/F)) with F = log(gamma(L)),
    # L = log(gamma(x)), and F grows as x*log(x)**2: the term 2*E*exp(...) dominates 2*x*sqrt(E)
    e = (2*x*sqrt(E) - 2*E*exp(exp(digamma(log(gamma(log(gamma(x))))))) - E)/x
    assert limit(e, x, oo) == -oo
    values = []
    for t in (M.mpf(10), M.mpf(20), M.mpf(50)):
        f = M.exp(M.exp(M.digamma(M.loggamma(M.loggamma(t)))))
        values.append((2*t*M.sqrt(M.e) - 2*M.e*f - M.e)/t)
    assert values[0] > values[1] > values[2] and values[2] < -10**200


def test_where_the_bounds_do_not_pinch_the_usual_route_answers() -> None:
    # exp(exp(harmonic(u) - EulerGamma)) is x*exp(-1/2)*(1 + 1/(24*log(x)) + ...): the quotient goes to 0 as
    # -sqrt(E)/(12*log(x)), between bounds whose limits differ; it took more than three minutes in the bounds
    e = (2*x*sqrt(E) - 2*E*exp(exp(harmonic(harmonic(x) - EulerGamma - 1) - EulerGamma)) - E)/x
    assert limit(e, x, oo) == 0
    assert limit(gamma(gamma(x))/gamma(x), x, oo) == oo


def test_the_helpers() -> None:
    assert nested_gamma_functions(log(gamma(log(gamma(x)))), x)
    assert not nested_gamma_functions(gamma(x)/gamma(x + 1), x)
    assert enclosed_limit(log(gamma(log(gamma(x))))/(x*log(x)**2), x, oo) == 1
    assert limit_by_parts(x - log(x), x) == oo
