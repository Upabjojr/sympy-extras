"""The Rust port of ``concrete/_sum_checks.py`` (the checked closed forms of
hypergeometric sums) against the Python module, compared as strings."""
from __future__ import annotations

import pytest

from sympy_extras.concrete._sum_checks import partial_fraction_sum
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Expr, Integer, Rational, Symbol, oo
from sympy_extras.functions import binomial, gamma

from ..conftest import load

rc = load("sympy_extras_rs.core")
k = Symbol('k', integer=True)
n = Symbol('n', integer=True, nonnegative=True)
z, b = Symbol('z'), Symbol('b')
half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)

CASES: list[tuple[Expr, int, Expr]] = [
    # nan before (d1ef31fe), or log(1 - exp_polar(4*I*pi/3))
    (1/((k + half)*(k + 2)), 0, oo), (1/((k + half)*(k + 3*half)*(k + 2)), 0, oo),
    (1/((k + quarter)*(k + third)*(k + 3*half)), 0, oo),
    (gamma(k + half)*gamma(k + 1)/(gamma(k + 3*half)*gamma(k + 3)), 0, oo), (1/((k + third)*(k + 2)), 0, oo),
    (1/((k + quarter)**2*(k + 3)), 0, oo), ((-1)**k/((k + third)**2*(k + 2)), 0, oo),
    # cancelled logarithms at 1
    (1/((k + half)**2*(k + 3)), 0, oo),
    # undefined at the integers
    ((-1)**k*binomial(n, k)**2, 0, n), (k/((k + 1)**2*(k + 3)), 1, n), (1/((k + third)*(k + 2)), 0, n),
    ((-1)**k*binomial(n, k)/(k + z), 1, n),
    (binomial(n, k)*z**k*b**(n - k), 0, n),
    # empty sums (77a536ce)
    (binomial(n, k), 1, n + 1), (binomial(n, k), 1, n),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_closed_forms(i: int) -> None:
    f, low, high = CASES[i]
    e = Sum(f, (k, low, high))
    assert str(rc.logic_call('sum_doit', [e])) == str(e.doit()), e


def test_values_of_a_form_with_a_case_for_the_empty_sum() -> None:
    # (Python's expand leaves the branches of a Piecewise alone, that of the Rust core does not: known difference)
    e = Sum((-1)**k*binomial(n, k)**2, (k, 1, n))
    form = str(e.doit())
    assert form.startswith('Piecewise((0, Eq(n, 0))')
    for size in range(5):
        value = str(e.subs(n, size).doit())
        assert str(rc.logic_call('series', [Symbol('subs'), rc.logic_call('sum_doit', [e]), n, Integer(size)])) == value


def test_partial_fraction_sums() -> None:
    cases: list[tuple[Expr, int, Expr]] = [
        (1/(k + half), 0, oo), (k/(k + half), 0, oo), (1/((k - 2)*(k + half)), 0, oo), (1/(k**2 + 1), 0, oo),
        (1/((k - 2)*(k + half)), 3, n), (1/((k + 1)*(k + half)), 0, oo), (1/(k + 1)**2, 0, n), (1/(2*k + 1)**3, 0, n)]
    for f, low, high in cases:
        py = partial_fraction_sum(f, k, low, high)
        rs = str(rc.logic_call('series', [Symbol('partial_fraction_sum'), f, k, Integer(low), high]))
        assert rs == ('()' if py is None else str(py)), f
