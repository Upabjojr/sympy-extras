"""The Rust port of ``solvers.transcendental.interval_cases`` (with
``_tidy``, ``alternatives``, ``truth_alone`` and ``restricted_to``) and of the
solution sets which were intersections of intervals with symbolic ends
(461b4b70; sympy_extras/solvers/tests/test_interval_cases.py) against the
Python modules: the inequalities with functions defined by cases, alone
and under statements on the unknown."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.relational import Ge, Gt, Le, Lt, Ne, eq
from sympy_extras.functions import Abs, max_, min_
from sympy_extras.sets import Reals
from sympy_extras.sets.sets import Intersection, Set, Union, finite_set, interval
from sympy_extras.solvers.transcendental import _tidy, alternatives, interval_cases, restricted_to, truth_alone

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


_HALF, _ROOT = Rational(1, 2), Rational(3, 2) - sqrt(17)/2

#: conditions on one parameter (ac3e2dea, d1b8b3f7; test_conditions_on_one_parameter_as_intervals): unions of
#: intervals and points, bounds which are not rational numbers, inequations
CONDITIONS: list[Boolean] = [
    (r >= 0) & (-r**2 + r <= 0), (r > -3) & (r > _ROOT), (r <= 0) & (r < -sqrt(2)),
    (r > 0) & (r - sqrt(2) >= 0) & (r - 2 <= 0), (r > 1) & (r < sqrt(2)) & (r > 5), Ne(r, 0), Ne(r**2, 1) & (r > -3),
    r**2 - 4 > 0, r**2 + 1 > 0, (r > 1) & (r < sqrt(2)), (r > 1) & (a < 2), Symbol('p', positive=True) - 1 > 0,
    (r**2 > 2) | eq(r, _HALF), ((r >= -Rational(1, 4)) & (r < 0)) | ((r > 0) & (r < sqrt(3))),
    (r**2 - 2 >= 0) & (r <= sqrt(5)) & Ne(r, 2),
    (r > 0) & (r - 2 <= 0) & (((r < 0) & (r + Rational(1, 4) >= 0)) | ((r > 0) & (r - sqrt(2) < 0))),
]


@pytest.mark.parametrize('i', range(len(CONDITIONS)))
def test_tidy(i: int) -> None:
    c = CONDITIONS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('tidy'), c]))
    assert got != 'SKIP', c
    assert got == outcome(lambda: _tidy(c)), c


@pytest.mark.parametrize('i', range(len(CONDITIONS)))
def test_alternatives(i: int) -> None:
    c = CONDITIONS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('alternatives'), _tidy(c)]))
    assert got != 'SKIP', c
    assert got == outcome(lambda: Tuple(*alternatives(_tidy(c)))), c


@pytest.mark.parametrize('i', range(len(CONDITIONS)))
def test_truth_alone(i: int) -> None:
    c = CONDITIONS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('truth_alone'), c]))
    assert got != 'SKIP', c

    def expected() -> Tuple:
        solved, truth = truth_alone(c)
        return Tuple(true if solved else false, Symbol('NONE') if truth is None else (true if truth else false))
    assert got == outcome(expected), c


#: sets of real solutions in regions which depend on the parameter (d1b8b3f7, restricted_to)
RESTRICTED: list[tuple[Set, list[Boolean]]] = [
    (interval(-2, 2), [x < r]), (interval(-2, 2, True, True), [x >= r - 1]),
    (Union(interval(-oo, -1, True, True), interval(1, oo, True, True)), [x <= 2*r, x > -1]),
    (interval(0, oo), [x > -r, x < r]), (finite_set(Integer(-1), Integer(1)), [x > r]),
]


@pytest.mark.parametrize('i', range(len(RESTRICTED)))
def test_restricted_to(i: int) -> None:
    s, regions = RESTRICTED[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('restricted_to'), s, Tuple(*regions), x]))
    assert got != 'SKIP', (s, regions)

    def expected() -> Basic:
        found = restricted_to(s, regions, x)
        return Symbol('NONE') if found is None else found
    assert got == outcome(expected), (s, regions)


def test_condition_cases_count() -> None:
    assert len(CONDITIONS) == 16 and len(RESTRICTED) == 5
