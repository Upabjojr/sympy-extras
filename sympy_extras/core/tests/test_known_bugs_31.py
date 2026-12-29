"""Regression tests of the known bugs, batch 31 (the algorithms of the core
inside ``with evaluate(False):``, sympy/sympy#32043 GP17)."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Expr, Integer, S, Symbol, distribute, evaluate, global_parameters, oo
from sympy_extras.core.exprtools import factor_terms, gcd_terms
from sympy_extras.core.function import diff, expand, expand_log, expand_mul
from sympy_extras.core.limits import limit
from sympy_extras.core.parameters import evaluating
from sympy_extras.functions import cos, exp, log, sin

x, y = Symbol('x'), Symbol('y')


def _built_in_block() -> Expr:
    with evaluate(False):
        return (Integer(1) + 3)*S.Half + x*x + (x + 1)**2


def _rational_in_block() -> Expr:
    with evaluate(False):
        return (x*x - 1)/(x - 1) + Integer(1)/(x + 1)


def _same_inside(compute: Callable[[], Expr]) -> None:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)


def test_the_decorator_turns_evaluation_on() -> None:
    @evaluating
    def switches() -> tuple[bool, bool]:
        return global_parameters.evaluate, global_parameters.distribute

    with evaluate(False):
        with distribute(False):
            assert switches() == (True, True)
            # (the switches of the block are put back)
            assert (global_parameters.evaluate, global_parameters.distribute) == (False, False)
    assert switches() == (True, True)


def test_the_decorator_restores_the_switches_after_an_error() -> None:
    @evaluating
    def fails() -> None:
        raise ValueError('inside')

    with evaluate(False):
        with pytest.raises(ValueError):
            fails()
        assert global_parameters.evaluate is False
    assert global_parameters.evaluate is True


def test_core_algorithms_inside_the_block() -> None:
    e, r = _built_in_block(), _rational_in_block()
    # (factor_terms gave (1*(1/2)*(1/1 + 1/1)/1**2 + ...)/(1*1), expand 1/2 + 3/2 + ... + 2*x**1*1**1 + 1**2,
    # diff x + x*1 + 2*(0 + 1)*(x + 1)**2/(x + 1)**(-(-1)) + 0, limit stayed a Limit, series raised RecursionError)
    _same_inside(lambda: factor_terms(e))
    _same_inside(lambda: gcd_terms(e))
    _same_inside(lambda: expand(e))
    _same_inside(lambda: expand_mul(e))
    _same_inside(lambda: diff(e, x))
    _same_inside(lambda: limit(r, x, 1))
    _same_inside(lambda: limit(r, x, oo))
    _same_inside(lambda: r.series(x, 0, 3))
    _same_inside(lambda: e.nseries(x, 0, 3))
    _same_inside(lambda: e.integrate((x, 0, 1)))
    assert diff(e, x) == 4*x + 2
    assert limit(r, x, 1) == Integer(5)/2


def test_equals_inside_the_block() -> None:
    e = _built_in_block()
    # (equals ran for ever on the terms rebuilt unevaluated)
    with evaluate(False):
        assert e.equals(2*x**2 + 2*x + 3) is True


def test_functions_inside_the_block() -> None:
    with evaluate(False):
        f = log(x*y) + sin(x)**2 + cos(x)**2 + exp(x + y)
    _same_inside(lambda: expand_log(f, force=True))
    _same_inside(lambda: expand(f))
