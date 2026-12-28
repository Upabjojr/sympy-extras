"""Regression tests of the known bugs, batch 31: the solvers and limits
under assumptions inside ``with evaluate(False):`` (sympy/sympy#32043
GP17)."""
from __future__ import annotations

from typing import Callable, TypeVar

from sympy_extras.assumptions.limits import limit, limit_seq, series
from sympy_extras.assumptions.refine import simplify
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, S, Symbol, evaluate, oo

x = Symbol('x')
n = Symbol('n', integer=True, positive=True)

T = TypeVar('T')


def _same_inside(compute: Callable[[], T]) -> None:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)


def test_solve_and_limits_inside_the_block() -> None:
    with evaluate(False):
        e = (Integer(1) + 3)*S.Half + x*x + (x + 1)**2
        r = (x*x - 1)/(x - 1) + Integer(1)/(x + 1)
        s = (n*n + 1)/((Integer(1) + 1)*n*n)
    # (solve gave ConditionSet(x, Eq((1 + 3)*(1/2) + x*x + (x + 1)**2, 0), Complexes), limit an unevaluated Limit,
    # series raised RecursionError)
    _same_inside(lambda: solve(Eq(e, 0), x))
    _same_inside(lambda: solve(e < 5, x))
    _same_inside(lambda: limit(r, x, 1))
    _same_inside(lambda: limit(r, x, oo))
    _same_inside(lambda: series(r, x, 0, 3))
    _same_inside(lambda: limit_seq(s, n))
    _same_inside(lambda: simplify(e))
    _same_inside(lambda: simplify(e > 0, [x > 0]))
    assert limit(r, x, 1) == Integer(5)/2
    assert limit_seq(s, n) == Integer(1)/2
