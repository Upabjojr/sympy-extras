"""The Rust ports of ``series/limitrules.py`` (limits with cases at the
poles of gamma functions in a parameter, asymptotic forms, moduli) and of
``stirling_sum_limit`` against the Python modules, compared as strings."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.assumptions.limits import limit as limit_under
from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.limits import limit
from sympy_extras.functions import (Ei, beta, binomial, catalan, exp, factorial, factorial2, gamma, harmonic, lambertw,
                                    log, polygamma, zeta)
from sympy_extras.series import limitrules

from ..conftest import load

rc = load("sympy_extras_rs.core")
a, b, c, x = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('x')
n = Symbol('n', integer=True, nonnegative=True)
p = Symbol('p', positive=True)
half, third = Rational(1, 2), Rational(1, 3)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


CASES: list[tuple[Expr, Expr, str]] = [
    # 0 for every b before f4ef9dd2: wrong at the integers where the gamma function has a pole
    (gamma(x - b)*x, Integer(0), '+'), (x*gamma(x + b), Integer(0), '+'), (x*polygamma(0, x + b), Integer(0), '+'),
    (x**2*polygamma(1, x - b), Integer(0), '+'), (gamma(2*x - b)/gamma(x - b), Integer(0), '+'),
    (x*factorial(x - b), Integer(0), '+'), (x*harmonic(x + b), Integer(0), '+'), (x*zeta(x + b), Integer(0), '+'),
    (gamma(-b + 1/x)/x, oo, '-'), (gamma(-n + 1/x)/x, oo, '-'), (x*gamma(x + p), Integer(0), '+'),
    (gamma(x + b), Integer(0), '+'), (x*beta(x + a, b), Integer(0), '+'), (x*binomial(x + a, b), Integer(0), '+'),
    (x*beta(x - 1, Rational(5, 2)), Integer(0), '+'), (x**2*harmonic(b + 2*x)*polygamma(0, b + x), Integer(0), '+'),
    # exponentials of complex arguments
    (x*exp(1/sqrt(-x)), Integer(0), '+'), (x*exp(1/sqrt(-x)), Integer(0), '-'), (exp(-1/sqrt(x))/x, Integer(0), '-'),
    (exp(-1/sqrt(x))/x, Integer(0), '+'), (x**3*exp(-x + I*x), oo, '-'),
    (Ei(1 - I/x), Integer(0), '+'), (Ei(1 - I/x), Integer(0), '-'), (Ei(I/x), Integer(0), '+'),
    # equivalent functions at infinity
    (lambertw(x), oo, '-'), (lambertw(x) - log(x) + log(log(x)), oo, '-'), (exp(lambertw(x))*log(x)/x, oo, '-'),
    (lambertw(x, -1), Integer(0), '-'), (factorial2(1/x), Integer(0), '+'), (factorial2(1/x), Integer(0), '-'),
    (factorial2(x)/factorial(x), oo, '-'), (factorial2(x)*factorial2(x - 1)/factorial(x), oo, '-'),
    (catalan(x - 2), Integer(0), '+'), (catalan(x - 2)/x, Integer(0), '+'), (catalan(x - 2)/catalan(x), oo, '-'),
    (catalan(1/x)*exp(-1/x), Integer(0), '+'), (catalan(1/x) - 1/x, Integer(0), '+'),
    # sums of quotients of gamma functions and powers
    (gamma(x + half)/gamma(x) - sqrt(x), oo, '-'), (gamma(x + third)/gamma(x) - x**third, oo, '-'),
    (x**(2*third)*(gamma(x + third)/gamma(x) - x**third), oo, '-'), (sqrt(x)*(gamma(x + half)/gamma(x) - sqrt(x)), oo, '-'),
    (gamma(x + 3)/gamma(x) - x**3 - 3*x**2, oo, '-'), (gamma(x) - gamma(x + 1), oo, '-'),
    (factorial(x)/x**x + 5, oo, '-'), (gamma(x + 1) - x*gamma(x), oo, '-'),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_limits(i: int) -> None:
    e, point, direction = CASES[i]
    py = outcome(lambda: limit(e, x, point, direction))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, point, Symbol(direction)]))
    assert rs == py, e


def test_rules() -> None:
    names = ['limit_by_gammas', 'with_cases_at_poles', 'modulus_limit', 'equivalent_limit']
    for e, point, direction in CASES:
        got = outcome(lambda: rc.logic_call('series', [Symbol('without_catalan'), e, x, point]))
        assert got == outcome(lambda: limitrules.without_catalan(e, x, point)), e
        for name in names:
            py = outcome(lambda: getattr(limitrules, name)(e, x, point, direction))
            rs = outcome(lambda: rc.logic_call('series', [Symbol(name), e, x, point, Symbol(direction)]))
            assert rs == ('()' if py == 'None' else py), (name, e)


def test_powers_of_infinity_under_assumptions() -> None:
    # the limit stayed unevaluated: the sign of c - b was decided, and oo**(c - b) kept
    for e in (x*gamma(c + x - 1)/gamma(b + x), gamma(x + c)/gamma(x + b), x*gamma(x)/gamma(b + x)):
        py = outcome(lambda: limit_under(e, x, oo))
        rs = outcome(lambda: rc.logic_call('assumption_limits', [Symbol('limit'), e, x, oo, Symbol('+'), Tuple()]))
        assert rs == py, e
