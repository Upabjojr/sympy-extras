"""The poles which refine must not lose, the simplification of quantified
formulas, the floats in the statements of solve and the measure of the
sets: the Rust port against the Python."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.assumptions.quantifiers import Exists, ForAll
from sympy_extras.assumptions.refine import refine
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Expr, Float, Q, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import abs_, coth, im, re, sqrt, tan
from sympy_extras.sets.sets import EmptySet, FiniteSet, Interval, Reals, Union, finite_set

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
none = Symbol('NONE')


def outcome(call: Callable[[], object]) -> str:
    try:
        return str(call())
    except Exception as e:   # the kind of error must agree
        return type(e).__name__


REFINED: list[tuple[Expr, Boolean]] = [
    (im(1/x), Q.real(x)), (im(1/x), Q.positive(x)), (im(1/x) + abs_(x), Q.real(x)), (re(1/x), Q.real(x)),
    (sqrt(x**(-2)), Q.real(x)), (sqrt(x**(-2)), Q.negative(x)), (im(tan(x)), Q.real(x)), (im(coth(x)), Q.real(x)),
    (im(1/(x - 1)), Q.real(x)), (im(1/(x**2 + 1)), Q.real(x)), (im(x/y), Q.real(x) & Q.positive(y))]


@pytest.mark.parametrize('case', REFINED, ids=str)
def test_refine(case: tuple[Expr, Boolean]) -> None:
    e, given = case
    call = [e, Tuple(given), none]
    assert outcome(lambda: rc.logic_call('assume_refine', call)) == outcome(lambda: refine(e, given))


QUANTIFIED: list[Basic] = [
    ForAll([x], x + x > 2*y), ForAll([x], Eq(x + x, 2*x)), ForAll([x, y], y + 1 > 1), Exists([x], (x > y) & (x > y))]


@pytest.mark.parametrize('e', QUANTIFIED, ids=str)
def test_simplify_of_a_quantifier(e: Basic) -> None:
    assert outcome(lambda: rc.logic_call('simplify', [Symbol('node'), e])) == outcome(e.simplify)


STATEMENTS: list[Boolean] = [Eq(y**2, Float(2.0)), Eq(Float(0.5)*y, 1), y**2 < Float(2.0), Eq(y**2 + Float(1.0), 0)]


@pytest.mark.parametrize('s', STATEMENTS, ids=str)
def test_floats_in_solve(s: Boolean) -> None:
    call = [Symbol('assume_solve'), Tuple(s), Tuple(y), Tuple(), Reals, Symbol('False')]
    assert outcome(lambda: rc.logic_call('floats', call)) == outcome(lambda: solve(s, y, domain=Reals))


def test_measure() -> None:
    for s in (Interval(0, 3), Interval(x, y), Interval(0, oo), finite_set(x, Rational(1))):
        assert isinstance(s, (Interval, FiniteSet))
        assert rc.logic_call('measure', [s]) == s.measure
    for other in (EmptySet, Union(Interval(0, 1), Interval(2, 3))):
        assert not hasattr(other, 'measure')
        with pytest.raises(TypeError, match='measure'):
            rc.logic_call('measure', [other])
