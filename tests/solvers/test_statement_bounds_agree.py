"""The Rust port against the Python code for the statements on the unknown
whose bound is a function of the parameter (9d3e01d1), the case of the
vanishing leading coefficient over the reals (e11d8852, 21a736a8), the
inequalities without a domain (ba6e3487), the exceptional point of a root
as a value of the parameter (72317346) and the kept consistency checks of
satask (9191ba07)."""
from __future__ import annotations

from typing import Callable, Optional, Union

import pytest

from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Q, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, false, not_, true
from sympy_extras.core.relational import Ge, Gt, Le, Lt, Ne, eq
from sympy_extras.functions import Abs, exp, log, re
from sympy_extras.functions.elementary.trigonometric import atan
from sympy_extras.integrals import antiderivative as ad
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.sets import Set, finite_set, interval, union
from sympy_extras.solvers.solvers import root_equation, sign_statement
from sympy_extras.solvers.transcendental import parameter_condition, restricted_to

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
r, s, t = Symbol('r', real=True), Symbol('s', real=True), Symbol('t', real=True)
xr, p = Symbol('x', real=True), Symbol('p', real=True)
_THIRD = Rational(1, 3)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


def _relation(op: str, lhs: Expr, rhs: Expr) -> Boolean:
    return {'>': Gt, '>=': Ge, '<': Lt, '<=': Le}[op](lhs, rhs)


_BOUNDS: list[Expr] = [log(r), 2*log(r) - 1, -log(r), exp(r), exp(r) - 2, sqrt(r), Abs(r), Abs(r) - 2, atan(r), 1/r]

Case = tuple[Union[Expr, Boolean], Symbol, list[Boolean], Optional[Set], bool]


def _cases() -> list[Case]:
    cases: list[Case] = []
    # 9d3e01d1: a bound which is a function of the parameter
    for bound in _BOUNDS:
        for op in ('>', '<='):
            cases.append((x**3 - x, x, [_relation(op, x, bound)], None, False))
        cases.append((x**3 - x, x, [_relation('>=', x, bound)], Reals, False))
    cases += [
        (x**2 - 1, x, [x > log(r)], None, False), (x**2 - 1, x, [x > exp(r)], None, False),
        (x**2 - 1, x, [x < Abs(r)], None, False), (x**2 - 1, x, [x > sqrt(r)], None, False),
        (x**2 - 1, x, [x <= 1/r], None, False), (x**2 - s, x, [x > log(r)], Reals, False),
        (x**2 - s, x, [x > sqrt(r)], None, False), (x**2 - s, x, [x > sqrt(r)], Reals, False),
        (x - s, x, [x < exp(r)], None, False), (x - a, x, [x < exp(r)], None, False),
        (x**2 < 4, x, [x < log(r)], Reals, False), (x**2 < 4, x, [x >= log(r)], Reals, False),
        (x**2 < 4, x, [x > sqrt(r)], Reals, False), (x**2 < 4, x, [x <= 1/r], Reals, False),
        (x**2 < 4, x, [x < exp(r)], Reals, False),
    ]
    # e11d8852, 21a736a8: the case in which the leading coefficient vanishes
    cases += [
        (a*x - b, x, [x > 0], Reals, False), (a*x - b, x, [x > 0], None, False), (a*x - b, x, [x < a], Reals, False),
        (a*x**2 + b*x + 1, x, [], Reals, False), (a*x**2 + b*x + 1, x, [x > 0], Reals, False),
        (a*x**2 + x + 1, x, [], Reals, False), ((a - 1)*x**2 + b*x + b, x, [], Reals, False),
        ((a + b)*x**2 + x - 1, x, [], Reals, False), ((a**2 - 1)*x - a + 1, x, [], Reals, False),
        (x**2 - a, x, [x > b], None, False), (x**2 - a, x, [x > b], Reals, False), (r*x**2 - 1, x, [x > s], None, False),
        (x**2 - a, x, [x > b], Reals, True), (a*x**2 - x, x, [], Reals, False), (a*x**3 - x, x, [], Reals, False),
        ((a - 1)*x**2 - x*(x - 1)*a, x, [], Reals, False), (eq(t*p**2 - p, 0), p, [], None, False),
        (a*x**2 - x, x, [x >= 0], None, False), (r*x - s, x, [x > 0, x < 1], Reals, False),
        (r*x**2 + x + 1, x, [], Reals, False), (r*x - 1, x, [element(x, Reals)], None, False),
    ]
    # ba6e3487: an inequality without a domain
    cases += [
        (x**2 - 1 < 0, x, [], None, False), (x**2 - a < 0, x, [], None, False), (xr**2 - a < 0, xr, [], None, False),
        (x**2 - r < 0, x, [], None, False), (a*x < 1, x, [], None, False), (a*x > 1, x, [], None, False),
        (a*x**2 - a <= 0, x, [], None, False), ((x - a)*(x - 1) < 0, x, [], None, False), (a*x < b, x, [], None, False),
        (Abs(x) < 1, x, [], None, False), (re(x) > 1, x, [], None, False), (and_(eq(x**2, 4), x > 0), x, [], None, False),
        (and_(Ne(x, 0), x**2 < 1), x, [], None, False), (x**3 - 2*x > 1, x, [], None, False),
    ]
    # 72317346: the exceptional point of a root as a value of the parameter
    cases += [
        (x**3 - a, x, [Ne(x, 2)], Reals, False), (x**2 - a, x, [Ne(x, 3)], Reals, False),
        (x**3 + a, x, [Eq(x, sqrt(3) - 1)], Reals, False),
    ]
    return cases


CASES: list[Case] = _cases()


@pytest.mark.parametrize('i', range(len(CASES)))
def test_solve(i: int) -> None:
    item, unknown, assumptions, domain, cases = CASES[i]
    got = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(item), Tuple(unknown), Tuple(*assumptions), domain if domain is not None else Symbol('NONE'),
        true if cases else false]))
    assert got != 'SKIP', CASES[i]
    expected = outcome(lambda: solve([item], [unknown], assumptions, domain, cases))
    assert got == expected, CASES[i]


SIGNS: list[Expr] = [1 - log(r), log(r), -2*log(r) - 3, log(r)/2 + sqrt(2), log(r**2 - 4), log(r) - sqrt(s),
                     log(a) + 1, 3*log(r) + r, exp(r) - 2, atan(r) - 1]


@pytest.mark.parametrize('i', range(len(SIGNS)))
def test_sign_statement(i: int) -> None:
    e = SIGNS[i]
    for op in ('>', '>=', '<', '<=', 'real', 'nonzero'):
        got = outcome(lambda: rc.logic_call('transcendental', [Symbol('sign_statement'), e, Symbol(op)]))
        assert got == outcome(lambda: sign_statement(e, op)), (e, op)


ROOTS: list[Expr] = [
    (-a)**_THIRD - (-1 + sqrt(3)), sqrt(a) - 3, 2*sqrt(a + 1) - 3, a**_THIRD - 2, (1 - 2*a)**Rational(1, 4) - sqrt(2),
    3 - sqrt(r), sqrt(a), (-a)**_THIRD + 1 - sqrt(3), sqrt(a) + 1, a**_THIRD + 2, sqrt(a**2 - 1) - 2,
    sqrt(a) + sqrt(a + 1) - 2, sqrt(a) - b, a - 3, a**2 - 3, a**Rational(2, 3) - 1]


@pytest.mark.parametrize('i', range(len(ROOTS)))
def test_root_equation(i: int) -> None:
    e = ROOTS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('root_equation'), e]))
    expected = outcome(lambda: root_equation(e))
    assert got == (expected if expected != 'None' else 'NONE'), e


CONDITIONS: list[Boolean] = [
    Ne((-a)**_THIRD, -1 + sqrt(3)), Eq((-a)**_THIRD, -1 + sqrt(3)), and_(r < 0, Ne((-r)**_THIRD, -1 + sqrt(3))),
    Ne(a**_THIRD, -2), Eq(sqrt(a), 1 - sqrt(2)), and_(r > 0, sqrt(r) < 2), 1 - exp(r) > 0, Abs(r) < 1]


@pytest.mark.parametrize('i', range(len(CONDITIONS)))
def test_parameter_condition(i: int) -> None:
    c = CONDITIONS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('parameter_condition'), c]))
    assert got == outcome(lambda: parameter_condition(c)), c


REGIONS: list[list[Boolean]] = [[x < log(r)], [x >= log(r)], [x > sqrt(r)], [x < exp(r)], [x > atan(r)],
                                [x < log(r), x > -1]]


@pytest.mark.parametrize('i', range(len(REGIONS)))
def test_restricted_to(i: int) -> None:
    regions = REGIONS[i]
    solved = interval(-2, 2, True, True)
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('restricted_to'), solved, Tuple(*regions), x]))
    expected = outcome(lambda: restricted_to(solved, regions, x))
    assert got == (expected if expected != 'None' else 'NONE'), regions


def test_the_arctangent_of_a_real_number_is_real() -> None:
    for flags in ({'real': True}, {'positive': True}, {'negative': True}, {'nonnegative': True}, {'zero': False},
                  {'extended_real': True}, {}):
        e = atan(Symbol('r', **flags))
        assert rc.facts(rc.roundtrip(e)) == dict(facts_of(e)), flags


def _zero_sets() -> list[Set]:
    return [solve(a*x - b, x, [x > 0, x < 1], domain=Reals), solve(r*x**2 + x + 1, x, None, domain=Reals),
            condition_set(x, and_(eq(a, 0), eq(b, 0)), interval(0, 1, True, True)),
            condition_set(x, eq(a, 0), finite_set(-1)), condition_set(x, eq(re(a), 0), finite_set(-1)),
            union(finite_set(b/a), condition_set(x, and_(eq(a, 0), eq(b, 0)), Reals))]


ZERO_SETS: list[Set] = _zero_sets()


@pytest.mark.parametrize('i', range(len(ZERO_SETS)))
def test_candidates_at_fixed_parameters(i: int) -> None:
    zeros = ZERO_SETS[i]
    got = outcome(lambda: rc.logic_call('antiderivative', [Symbol('at_fixed_parameters'), zeros, x]))
    assert got == outcome(lambda: ad.at_fixed_parameters(zeros, x)), zeros
    got = outcome(lambda: rc.logic_call('antiderivative', [Symbol('real_candidates'), zeros, x]))
    found = ad.real_candidates(zeros, x)
    expected = outcome(lambda: 'NONE' if found is None else Tuple(*found))
    assert got == expected, zeros


def test_consistency_asked_again() -> None:
    from sympy_extras.assumptions.satask import predicates_consistent
    y = Symbol('y')
    formulas: list[Boolean] = [and_(Q.positive(x), Q.positive(y), Q.negative(x + y)),
                               and_(Q.positive(x), Q.positive(y), Q.positive(x + y)),
                               and_(Q.zero(x*y), not_(Q.zero(x))), and_(Q.zero(x*y), not_(Q.zero(x)), not_(Q.zero(y)))]
    for _ in range(2):
        for f in formulas:
            assert bool(rc.logic_call('satask', [f])) == predicates_consistent(f), f
