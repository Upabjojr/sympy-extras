"""The Rust port of ``concrete/fouriersums.py`` (the Fourier series of the
Bernoulli polynomials) against the Python one, directly and through
``Sum.doit``."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.fouriersums import fourier_series_sum
from sympy_extras.concrete.summations import sum_doit
from sympy_extras.core import Integer, Symbol, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, sin, sqrt

from ..conftest import load

rc = load("sympy_extras_rs.core")
k = Symbol('k', integer=True)
a = Symbol('a', real=True)


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except Exception as e:
        return type(e).__name__
    return 'None' if r is None or str(r) == 'NONE' else str(r)


def _cases() -> list[tuple[Expr, Expr]]:
    one = Integer(1)
    return [
        (sin(k)/k, one), (cos(2*k)/k**2, one), (sin(2*k)/k, one), (cos(k)/k**2, one), (sin(a*k)/k, one),
        (cos(a*k)/k, one), (sin(2*k + 1)/k, Integer(3)), ((-1)**k*cos(3*k)/k**2, one), ((-1)**k*sin(k)/k, one),
        (sin(k)*cos(2*k)/k, one), (sin(k)/k**2, one), (1/k**2, one), (sin(k)/sqrt(k), one),
        (sin(Symbol('z')*k)/k, one), (sin(k)/k, Integer(0)), (sin(k)/k, Symbol('m', integer=True, positive=True)),
        (cos(k)/k, one), (sin(a*k)/k**3, Integer(2)), (cos(a*k)/k**4, one), (cos(pi*k)/k**2, one),
    ]


@pytest.mark.parametrize('i', range(20))
def test_fourier_series_sum_agrees(i: int) -> None:
    f, lower = _cases()[i]
    py = outcome(lambda: fourier_series_sum(f, k, lower))
    rs = outcome(lambda: rc.logic_call('fourier_series_sum', [f, k, lower]))
    assert py == rs, (f, lower)


@pytest.mark.parametrize('i', range(20))
def test_sum_doit_agrees(i: int) -> None:
    f, lower = _cases()[i]
    e = Sum(f, (k, lower, oo))
    py = outcome(lambda: sum_doit(e))
    rs = outcome(lambda: rc.logic_call('sum_doit', [e]))
    assert py == rs, e


def test_known_values() -> None:
    assert str(rc.logic_call('sum_doit', [Sum(sin(k)/k, (k, 1, oo))])) == str((pi - 1)/2)
    assert str(rc.logic_call('fourier_series_sum', [(-1)**k*sin(k)/k, k, Integer(1)])) == '-1/2'


def test_case_count() -> None:
    assert len(_cases()) == 20
