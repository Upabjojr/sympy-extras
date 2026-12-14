"""The Rust port of the asymptotic series of the special functions
(``_eval_aseries`` of ``loggamma``, ``polygamma``, ``digamma``,
``trigamma``, ``lowergamma``, ``besseli``, ``besselk``) and of the limits
which need them, against the Python one (``limit(besseli(0, x)*exp(-x)*sqrt(x),
x, oo)`` is left out: the Python one does not return)."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Integer, Rational, Symbol, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.functions import (besseli, besselk, binomial, digamma, exp, factorial, gamma, harmonic, log, loggamma,
                                    lowergamma, polygamma, rf, sqrt, subfactorial, trigamma)

from ..conftest import load

rc = load("sympy_extras_rs.core")

x = Symbol('x')
n = Symbol('n', positive=True, integer=True)


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return str(r)


#: (expression, the point) of the limits
LIMITS: list[tuple[Expr, Expr]] = [
    (loggamma(x) / (x * log(x)), oo),
    (gamma(x + 1) / (sqrt(2 * 3 * x) * x**x * exp(-x)), oo),
    (digamma(x) - log(x), oo),
    (trigamma(x) * x, oo),
    (polygamma(2, x) * x**2, oo),
    (polygamma(0, x + 1) - log(x), oo),
    (5**x / factorial(x), oo),
    (1 / gamma(x + Rational(1, 2)), oo),
    (binomial(2 * x, x) / 4**x, oo),
    (subfactorial(x) / factorial(x), oo),
    (harmonic(x) - log(x), oo),
    (harmonic(x, 2), oo),
    (rf(x, 3) / x**3, oo),
    (gamma(x + 1) / gamma(x), oo),
    (besselk(1, x) * exp(x) * sqrt(x), oo),
    (lowergamma(x, 2) * gamma(x + 1) / 2**x, oo),
    (loggamma(x) - (x - Rational(1, 2)) * log(x) + x, oo),
    (gamma(x) * x**Rational(1, 2) / x**x, oo),
    (factorial(x)**(1 / x) / x, oo),
]

#: (expression, number of terms) of the series at oo in x
SERIES: list[tuple[Expr, int]] = [
    (loggamma(x), 4), (digamma(x), 5), (trigamma(x), 4), (polygamma(2, x), 4), (polygamma(0, x), 1),
    (besseli(0, x) * exp(-x), 3), (besselk(Rational(1, 2), x) * exp(x), 3), (lowergamma(x, 1), 3),
]


@pytest.mark.parametrize('i', range(len(LIMITS)))
def test_limit(i: int) -> None:
    e, p = LIMITS[i]
    py = outcome(lambda: limit(e, x, p))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol('+')]))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs


@pytest.mark.parametrize('i', range(len(SERIES)))
def test_series(i: int) -> None:
    e, k = SERIES[i]
    py = outcome(lambda: e.series(x, oo, k))
    args: list[Basic] = [Symbol('series'), e, x, oo, Integer(k), Symbol('+')]
    rs = outcome(lambda: rc.logic_call('series', args))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs


#: (expression, n, bound, hir) of Expr.aseries (core/series.py:aseries)
ASERIES: list[tuple[Expr, int, int, bool]] = [
    (exp(1 / x + exp(-x**2)), 3, 0, False), (exp(x) / (1 + exp(x)), 3, 0, False), (1 / (1 + exp(x)), 3, 0, False),
    (x * exp(-x), 2, 0, False), (exp(-x) * (x**2 + 1) / x, 3, 0, False), (log(exp(x) + x), 3, 0, False),
    (exp(exp(x) / (1 - 1 / x)), 3, 1, False), (exp(exp(x) / (1 - 1 / x)), 3, 0, False),
    (exp(x + exp(-x)), 3, 1, False), (1 / (exp(x) - 1), 4, 0, False), (exp(2 * x) / (exp(x) + 1)**2, 3, 0, False),
    (exp(1 / x + exp(-x**2)), 3, 0, True), (log(1 + exp(-x)), 3, 0, False), (x**2 * exp(-x) + exp(-2 * x), 3, 0, False),
    (sqrt(exp(x) + 1), 3, 0, False), (exp(-x) / x, 2, 0, False), (gamma(x), 3, 0, False),
]


@pytest.mark.parametrize('i', range(len(ASERIES)))
def test_aseries(i: int) -> None:
    e, k, bound, hir = ASERIES[i]
    py = outcome(lambda: e.aseries(x, k, bound, hir))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('aseries'), e, x, Integer(k), Integer(bound),
                                                  Symbol(str(hir))]))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs, e


#: series at oo through a pole of the expansion at 0 of e(1/x), Python's
#: fallback to aseries
POLE_SERIES: list[tuple[Expr, int]] = [
    (exp(x) / (1 + exp(x)), 3), (1 / (1 + exp(x)), 2), (exp(-x) * x, 2), (log(exp(x) + 1), 3),
]


@pytest.mark.parametrize('i', range(len(POLE_SERIES)))
def test_pole_series(i: int) -> None:
    e, k = POLE_SERIES[i]
    py = outcome(lambda: e.series(x, oo, k))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('series'), e, x, oo, Integer(k), Symbol('+')]))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs, e


def _special_series() -> list[tuple[Expr, Expr, int]]:
    from sympy_extras.functions import Ci, Ei, Si, expint, fresnelc, fresnels
    return [(Si(x), oo, 4), (Ci(x), oo, 4), (Ci(x), -oo, 3), (Ei(x), oo, 4), (Ei(x), -oo, 3), (expint(2, x), oo, 4),
            (expint(Rational(1, 2), x), oo, 3), (fresnels(x), oo, 6), (fresnelc(x), oo, 6), (fresnels(x), -oo, 5),
            (Si(2*x), oo, 3), (Ci(x)*x, oo, 3), (exp(-x)*Ei(x), oo, 4), (Si(x) - pi/2, oo, 5)]


@pytest.mark.parametrize('i', range(14))
def test_special_function_series(i: int) -> None:
    """The asymptotic series of Si, Ci, Ei, expint, fresnels and fresnelc
    (their _eval_aseries raised not ported)."""
    e, point, k = _special_series()[i]
    py = outcome(lambda: e.series(x, point, k))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('series'), e, x, point, Integer(k), Symbol('+')]))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs, e


def test_ei_of_a_real_multiple_series() -> None:
    """The Python work of ae48ed24: the series of Ei(a*x) at 0 for a real a
    of unknown sign has log(Abs(a)) (it had log(a), off by I*pi for a < 0)."""
    from sympy_extras.functions import Ei
    a, q = Symbol('a', real=True), Symbol('q', positive=True)
    for e in (Ei(a*x), Ei(q*x), Ei(-x), Ei(a*x**2)):
        for d in ('+', '-'):
            py = outcome(lambda: e.series(x, 0, 3, dir=d))
            rs = outcome(lambda: rc.logic_call('series', [Symbol('series'), e, x, Integer(0), Integer(3), Symbol(d)]))
            assert rs != 'SKIP', e
            assert py == rs, (e, d)
