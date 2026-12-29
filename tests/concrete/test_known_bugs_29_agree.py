"""The known bugs of batch 29 in the Rust port: the sums over reversed
ranges with an undefined term, the redundant cases of a sum, the finite
sums of tribonacci numbers and Fibonacci polynomials, Bessel's ``Y_n`` from
a G-function with a repeated parameter and Slater's sums of divergent
series. The Python regression tests (``concrete/tests`` and
``integrals/tests``, ``test_known_bugs_29.py``) are run with the functions
of the Rust port in the place of the Python ones, and the answers of the
two compared."""
from __future__ import annotations

import importlib
from typing import Any

import pytest

from sympy_extras.concrete._sum_checks import term_at, with_range_condition, without_redundant_cases
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Expr, Integer, Rational, Symbol, Tuple, oo, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import to_expr
from sympy_extras.core.relational import Eq
from sympy_extras.functions import binomial, cos, factorial, fibonacci, sqrt, tribonacci
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special.hyper import hyper, meijerg
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.simplify.hyperexpand import _divergent_series, hyperexpand

from ..conftest import load
from .values import has_hidden_zero, same_values

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
k, n = Symbol('k', integer=True), Symbol('n', integer=True)
N, M = Symbol('N', integer=True, nonnegative=True), Symbol('m', integer=True, nonnegative=True)
a, b, c, x, z = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('x'), Symbol('z')
t = Symbol('z', positive=True)
HALF = Rational(1, 2)


def _summation(f: Any, limit: Any) -> Any:
    i, low, high = limit
    return rc.logic_call('summation', [to_expr(f), Tuple(i, to_expr(low), to_expr(high))])


def _sum_doit(s: Any, deep: bool = True, special_values: bool = True) -> Any:
    return rc.logic_call('sum_doit', [s])


def _redundant(value: Any) -> Any:
    return rc.logic_call('series', [Symbol('without_redundant_cases'), value])


def _term_at(f: Any, i: Any, j: Any) -> Any:
    return rc.logic_call('series', [Symbol('term_at'), f, i, j])


def _hyperexpand(e: Any, allow_hyper: bool = False) -> Any:
    return rc.logic_call('hyperexpand', [e, true if allow_hyper else ~true, Symbol('default'), NONE])


def _definite(f: Any, limit: Any) -> Any:
    v, low, high = limit
    return rc.logic_call('definite', [Symbol('integral'), f, v, low, high, Tuple(), Tuple()])


def _divergent(e: Any) -> bool:
    return bool(rc.logic_call('series', [Symbol('divergent_series'), e]) == true)


_DOIT = {'sympy_extras.concrete.summations.sum_doit': _sum_doit}
_SUMS: dict[str, Any] = {**_DOIT, 'summation': _summation, 'without_redundant_cases': _redundant, 'term_at': _term_at}
_G: dict[str, Any] = {'hyperexpand': _hyperexpand, 'definite_integral': _definite, '_divergent_series': _divergent}


def _names(package: str) -> list[tuple[str, str]]:
    # (test_no_reversed_series_where_it_cannot_be_taken counts the calls inside the Python: its sums are below)
    known = importlib.import_module('sympy_extras.%s.tests.test_known_bugs_29' % package)
    return [(package, name) for name in sorted(vars(known)) if name.startswith('test_')
            and name != 'test_no_reversed_series_where_it_cannot_be_taken']


@pytest.mark.parametrize('package, name', _names('concrete') + _names('integrals'))
def test_known(package: str, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.%s.tests.test_known_bugs_29' % package)
    for place, function in (_SUMS if package == 'concrete' else _G).items():
        if '.' in place:
            owner, attribute = place.rsplit('.', 1)
            monkeypatch.setattr(importlib.import_module(owner), attribute, function)
        else:
            assert hasattr(known, place), place
            monkeypatch.setattr(known, place, function)
    getattr(known, name)()


def _agree(got: Basic, wanted: Basic) -> None:
    if got != wanted and (has_hidden_zero(wanted) or str(wanted).count('Sum(') > str(got).count('Sum(')):
        assert same_values(got, wanted), (got, wanted)
        return
    assert got == wanted or got.dummy_eq(wanted), (got, wanted)
    assert str(got) == str(wanted)


_SUMMED: list[tuple[Expr, Any, Any]] = [
    ((-1)**k*binomial(n, k)/(k + 1), 0, n), (1/((k + 1)*(k + 2)), 0, n), (1/(k*(k + 1)), 1, n),
    ((-1)**k*binomial(n, k)/(k + 3), 0, n), ((2*k + 1)/(k**2*(k + 1)**2), 1, n),
    (2**k/(k + 1) - 2**(k + 1)/(k + 2), 0, n), (binomial(2*k, k)/(4**k*(k + 1)), 0, n), (1/((k + 3)*(k + 4)), 0, n),
    ((-1)**k*binomial(n, k)/(k + 2), 0, n - 1), (1/((k + 20)*(k + 21)), 0, n), (k*factorial(k), 0, n),
    (1/(k*(k + 1)), 1, N), (1/(k*(k + 1)), 1, x), (1/((k + b)*(k + b + 1)), 0, n), (k**2, 1, n), (x**k, 0, n),
    (tribonacci(k), 0, n), (tribonacci(k), 3, n), (tribonacci(k), -1, n), (tribonacci(k, x), 0, n),
    (fibonacci(k, x), 1, n), (fibonacci(k, x), 0, n), (fibonacci(k, x)**2, 1, n), (k*tribonacci(k), 0, n),
    (2**k*tribonacci(k), 0, n), (tribonacci(k)/3**k, 0, oo), (z**k*(k + 1)*binomial(n, k), 2, n),
    (z**k*(k**2 - k)*binomial(n, k), 0, n), (binomial(N, k)*binomial(M, N - k), 0, N),
    (k*binomial(n, k), 0, n), (z**k*binomial(n, k), 0, n)]


@pytest.mark.parametrize('case', range(len(_SUMMED)))
def test_sums(case: int) -> None:
    f, low, high = _SUMMED[case]
    limit = (k, to_expr(low), to_expr(high))
    _agree(_summation(f, limit), summation(f, limit))
    _agree(_sum_doit(Sum(f, limit)), Sum(f, limit).doit())


def test_redundant_cases() -> None:
    for value in (piecewise((b*(1 - c) + c*b, Eq(n, 1)), (b**n, True)),
                  piecewise((Integer(1), Eq(b, 0)), (1/(b + 1) + b/(b + 1), True)),
                  piecewise((Integer(1), Eq(b, -1)), (1/(b + 1) + b/(b + 1), True)),
                  piecewise((Integer(2), Eq(b, 0)), (b + 1, True)),
                  piecewise((Integer(0), Eq(x, 0)), (x*x**(-a - 1), True)),
                  piecewise((b, Eq(n, 1) | Eq(n, 2)), (b**n, True)),
                  piecewise((b**2, Eq(n, 2) | Eq(n, 3)), (b**3, Eq(n, 3)), (b**n, True)),
                  piecewise((Integer(1), Eq(b, 0) & Eq(c, 1)), (c, Eq(b, 0)), (b + c, True)),
                  piecewise((c, Eq(b, 0)), (b + c, Eq(c, 2)), (b*c, True)),
                  piecewise((c, Eq(b, 0)), (b + c, c > 2), (c + b**2, True)),
                  piecewise((Integer(0), Eq(n, 0)), (Sum(k, (k, 1, n)), True)), b + c):
        _agree(_redundant(value), without_redundant_cases(value))


def test_range_conditions() -> None:
    for value, f, low, high in ((1 - 1/(n + 2), 1/((k + 1)*(k + 2)), 0, n), (n**2/2 + n/2, k, 1, n),
                                (1 - 1/(x + 2), 1/((k + 1)*(k + 2)), 0, x), (1 - 1/(n + 1), 1/((k + 1)*(k + 2)), 0, n - 1),
                                (b, 1/((k + 1)*(k + 2)), 0, n), (tribonacci(n), tribonacci(k), 0, n)):
        a_, b_ = Integer(low), to_expr(high)
        _agree(rc.logic_call('series', [Symbol('with_range_condition'), value, f, k, a_, b_]),
               with_range_condition(value, f, k, a_, b_))
    for f, j in ((tribonacci(k), -1), (fibonacci(k, x), 0), (tribonacci(k), 4), (1/k, 0), (x**k, 2)):
        _agree(_term_at(f, k, Integer(j)), term_at(f, k, Integer(j)))


def test_g_functions() -> None:
    one, third = Integer(1), Rational(1, 3)
    zero = Integer(0)
    functions = [meijerg([], [HALF], [0, 0], [HALF], t), meijerg([], [HALF], [0, 0], [HALF], a**2*b**2/4),
                 meijerg([], [Rational(5, 6)], [third, Rational(4, 3)], [Rational(5, 6)], z),
                 meijerg([], [Rational(3, 2)], [0, 1], [Rational(3, 2)], t),
                 meijerg([], [-HALF], [-1, 1], [HALF], t), meijerg([], [third], [0, 0], [HALF], t),
                 meijerg([], [HALF], [0, third], [HALF], t),
                 meijerg([zero, zero], [-HALF], [Rational(1, 5), Rational(1, 4), third], [], one),
                 meijerg([Rational(1, 7), third], [Rational(1, 9)], [Rational(1, 5), Rational(1, 4), Rational(2, 3)],
                         [], one),
                 meijerg([Rational(1, 7), third], [-third], [Rational(1, 5), Rational(1, 4), Rational(2, 3)], [], one)]
    functions += [meijerg([], [-Rational(m + 1, 2)], [Rational(m, 2), -Rational(m, 2)], [-Rational(m + 1, 2)], t)
                  for m in range(5)]
    for g in functions:
        for allow in (False, True):
            _agree(_hyperexpand(g, allow), hyperexpand(g, allow_hyper=allow))
    for e in (hyper([HALF, one], [third], one), hyper([HALF, third], [2*one], one), hyper([one, one, one], [], HALF),
              hyper([-2*one, one, one], [], HALF), hyper([HALF, one], [third], HALF), hyper([one, one, one], [], x),
              x + z):
        assert _divergent(e) == _divergent_series(e), e


def test_cosines_of_a_shifted_square_root() -> None:
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    for f in (cos(sqrt(x**2 + 1))/sqrt(x**2 + 1), cos(2*sqrt(x**2 + 9))/sqrt(x**2 + 9),
              cos(p*sqrt(x**2 + q**2))/sqrt(x**2 + q**2)):
        _agree(_definite(f, (x, Integer(0), oo)), definite_integral(f, (x, Integer(0), oo)))
