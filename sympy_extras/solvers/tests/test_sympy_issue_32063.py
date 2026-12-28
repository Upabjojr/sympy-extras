"""Regression tests for the bugs found by checking the bug dump
sympy/sympy#32063 (inequality solving in SymPy) against this package:
``solve_inequality`` (SymPy's ``_solve_inequality``), ``solveset`` with
relations, ``solve_transcendental`` and the domain rule."""
from __future__ import annotations

from sympy_extras.core import Eq, Integer, Ne, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.functions import asin, log, tan
from sympy_extras.sets import Reals, interval
from sympy_extras.sets.sets import Set
from sympy_extras.solvers.domainrule import lost_conditions, pieces_by_domain_rule
from sympy_extras.solvers.inequalities import solve_inequality
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.transcendental import solve_transcendental

x = Symbol('x', real=True)
y = Symbol('y', real=True)


def _holds(b: Basic, values: dict[Symbol, Rational]) -> bool:
    assert isinstance(b, Boolean), b
    return b.subs(values) is true


def _member(s: Set, v: Expr) -> bool:
    return s.contains(v) is true


def test_IA1_coefficient_of_unknown_sign_not_divided_out() -> None:
    # sympy/sympy#32063 IA1: 1/y**2 is not known positive (it is infinite at y = 0); x/y**2 > 1 came back
    # reversed as x < y**2, false at (x, y) = (5, 1)
    found = solve_inequality(x/y**2 > 1, x)
    assert found == (x/y**2 > 1)
    # an extended positive coefficient may be infinite: p*x > 1 was x < 1/p
    p = Symbol('p', extended_positive=True)
    assert solve_inequality(p*x > 1, x) == (p*x > 1)
    q = Symbol('q', positive=True)
    assert solve_inequality(q*x > 1, x) == (x > 1/q)
    assert solve_inequality(-q*x > 1, x) == (x < -1/q)


def test_IA5_undecided_pole_kept() -> None:
    # sympy/sympy#32063 IA5: x*(y/x - 1) is not defined at x = 0, where x > y may hold (y = -1)
    found = solve_inequality(x*(y/x - 1) < 0, x)
    assert found == ((x > y) & Ne(x, 0))
    assert not _holds(found, {x: Integer(0), y: Integer(-1)})
    assert _holds(found, {x: Integer(1), y: Integer(-1)})
    assert solve_inequality(x*(1/x + 1) >= y, x) == (Ne(x, 0) & (x >= y - 1))
    assert solve_inequality(Eq(x*(2/x - 1), y), x) == (Ne(x, 0) & Eq(x, 2 - y))
    # the decided cases as before
    assert solve_inequality(x*(1/x + 1) >= -3, x) == ((x >= -4) & Ne(x, 0))
    assert solve_inequality(x < x*(2/x - 1), x) == ((x < 1) & Ne(x, 0))


def test_IT2_cancelled_terms_keep_their_domain_solve_inequality() -> None:
    # sympy/sympy#32063 IT2: the terms which cancel in lhs - rhs are not defined everywhere
    assert solve_inequality(1/x < 1 + 1/x, x) == Ne(x, 0)
    assert solve_inequality(2/x + 1 > 2/x, x) == Ne(x, 0)
    assert solve_inequality(log(x) < log(x) + 1, x) == (x > 0)
    assert solve_inequality(asin(x) >= asin(x), x) == ((x >= -1) & (x <= 1))
    found = solve_inequality(sqrt(x) + x > sqrt(x) - 1, x)
    assert not _holds(found, {x: Rational(-1, 2)}) and _holds(found, {x: Integer(0)})
    # sympy/sympy#32063 IA11: the same with a surd or pi in the denominator
    assert solve_inequality(1/(x - sqrt(2)) > 1/(x - sqrt(2)) - 1, x) == Ne(x, sqrt(2))
    assert solve_inequality(1/(x - pi) > 1/(x - pi) - 1, x) == Ne(x, pi)
    assert solve_inequality(Ne(1/(x - 1) + 2, 1/(x - 1)), x) == Ne(x, 1)


def test_IT2_lost_conditions() -> None:
    # sympy/sympy#32063 IT2
    assert lost_conditions(1/x < 1 + 1/x, {x}) == [Ne(x, 0)]
    assert lost_conditions(sqrt(x) + x > sqrt(x) - 1, {x}) == [x >= 0]
    assert lost_conditions(tan(x) < oo, {x}) != []
    # nothing cancels: the solving paths see the conditions in the difference
    assert lost_conditions(1/x > 1, {x}) == []
    assert lost_conditions(log(x) < 2*log(x), {x}) == []
    assert lost_conditions(x**2 < 1, {x}) == []


def test_IT2_pieces_by_domain_rule() -> None:
    # sympy/sympy#32063 IT2: the relation by the difference of its sides, the lost conditions beside it
    assert pieces_by_domain_rule(1/x < 1 + 1/x, 'formula', {x}) == [Ne(x, 0)]
    assert pieces_by_domain_rule((1/x < 1 + 1/x) | (x > 5), 'formula', {x}) is not None
    for rule in ('formula', 'branch'):
        pieces = pieces_by_domain_rule((sqrt(x) + x > sqrt(x) - 1) & (x < 3), rule, {x})
        assert pieces is not None and len(pieces) == 1
        assert not _holds(pieces[0], {x: Rational(-1, 2)}) and _holds(pieces[0], {x: Integer(1)})


def test_IT2_solveset() -> None:
    # sympy/sympy#32063 IT2: sqrt(x) + x > sqrt(x) - 1 was Interval.open(-1, oo)
    assert solveset(sqrt(x) + x > sqrt(x) - 1, x, Reals) == interval(0, oo)
    found = solveset(1/x < 1 + 1/x, x, Reals)
    assert not _member(found, Integer(0))
    assert solveset(sqrt(x) + x > -1, x, Reals) == interval(0, oo)


def test_IT2_solve_transcendental() -> None:
    # sympy/sympy#32063 IT2
    found = solve_transcendental(log(x) < log(x) + 1, x)
    assert found is not None
    assert not _member(found, Integer(-1)) and _member(found, Integer(1))
    found = solve_transcendental(1/x < 1 + 1/x, x)
    assert found is not None
    assert not _member(found, Integer(0)) and _member(found, Integer(-1))
