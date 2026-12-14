"""The Rust port of ``solvers.transcendental.interval_cases`` and of the
solution sets which were intersections of intervals with symbolic ends
(461b4b70; sympy_extras/solvers/tests/test_interval_cases.py) against the
Python modules: the inequalities with functions defined by cases, alone
and under statements on the unknown."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Symbol, Tuple, oo
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false
from sympy_extras.core.relational import Ge, Gt, Le, Lt
from sympy_extras.functions import Abs, max_, min_
from sympy_extras.sets import Reals
from sympy_extras.sets.sets import Intersection, Set, Union, interval
from sympy_extras.solvers.transcendental import interval_cases

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, a = Symbol('x'), Symbol('a')
r = Symbol('r', real=True)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


SETS: list[Set] = [
    Intersection(interval(0, oo), interval(r, oo, True, True)),
    Intersection(interval(r, 1), interval(r, 2, True)),
    Intersection(interval(-oo, r), interval(r - 1, oo)),
    Intersection(interval(1, 2), interval(r, r + 5)),
    Intersection(interval(0, oo), interval(-oo, r, False, True), interval(r - 3, 2)),
    Union(Intersection(interval(0, oo), interval(r, oo, True, True)),
          Intersection(interval(-oo, 0, True, True), interval(-oo, -r, True, True))),
    Reals,
]


@pytest.mark.parametrize('i', range(len(SETS)))
def test_interval_cases(i: int) -> None:
    s = SETS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('interval_cases'), s]))
    assert got != 'SKIP', s
    assert got == outcome(lambda: Tuple(*[Tuple(c, m) for c, m in interval_cases(s)])), s


def _relation(e: Expr, op: str) -> Boolean:
    zero = Integer(0)
    relations: dict[str, Boolean] = {'<': Lt(e, zero), '<=': Le(e, zero), '>': Gt(e, zero), '>=': Ge(e, zero)}
    return relations[op]


_FUNCTIONS: list[Callable[[Symbol], Expr]] = [
    lambda p: Abs(x) - p,
    lambda p: Abs(x - 1) - p,
    lambda p: Abs(x) + x - p,
    lambda p: max_(x, 1) - p,
    lambda p: min_(x, 2*x) - p,
    lambda p: Abs(x - 1) + Abs(x + 1) - p,
    lambda p: Abs(x - 1) - Abs(x + 1) - p,
    lambda p: 2*Abs(x - 1) - 3*Abs(x + 2) + x - p,
]

Case = tuple[Boolean, Optional[Boolean]]


def _cases() -> list[Case]:
    cases: list[Case] = []
    for build in _FUNCTIONS:
        for op in ('<', '<=', '>', '>='):
            for parameter in (a, r):
                cases.append((_relation(build(parameter), op), None))
    for build in _FUNCTIONS[:4]:
        for op in ('>', '<='):
            cases.append((_relation(build(a), op), x > 1))
            cases.append((_relation(build(a), op), (x >= -2) & (x < 3)))
    return cases


CASES: list[Case] = _cases()


@pytest.mark.parametrize('i', range(len(CASES)))
def test_inequalities_with_functions_defined_by_cases(i: int) -> None:
    formula, assumptions = CASES[i]
    got = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(formula), Tuple(x), Tuple(*([assumptions] if assumptions is not None else [])), Reals, false]))
    assert got != 'SKIP', (formula, assumptions)
    expected = outcome(lambda: solve([formula], [x], assumptions, Reals, False))
    assert got == expected, (formula, assumptions)
