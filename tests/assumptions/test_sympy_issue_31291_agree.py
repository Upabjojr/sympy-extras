"""The findings of sympy/sympy#31291 (``sympy/assumptions``) in the Rust
port: the tests of
``sympy_extras/assumptions/tests/test_sympy_issue_31291.py`` run with the
functions of the port, whose answers are also compared with the Python
ones; the facts of the old assumptions at the infinities."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.assumptions.ask import ask as assume_ask
from sympy_extras.assumptions.facts import normalize
from sympy_extras.assumptions.refine import simplify
from sympy_extras.assumptions.tests import test_sympy_issue_31291 as known
from sympy_extras.core import I, Integer, Q, Rational, Symbol, Tuple, ask, oo, pi, refine, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.power import Pow
from sympy_extras.functions import Abs, exp, im, log, re, sign

from ..conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, n = Symbol('x'), Symbol('y'), Symbol('n')


def called(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def truth(found: Basic) -> Optional[bool]:
    """``None`` is the empty tuple or ``NONE`` in the bridge."""
    return None if found in (Tuple(), NONE) else found == true


def the_ask(proposition: Boolean, assumptions: Boolean = true) -> Optional[bool]:
    found = truth(called('ask', proposition, assumptions))
    assert found is ask(proposition, assumptions), (proposition, assumptions)
    return found


def the_ask_with_relations(query: Boolean, assumptions: Optional[Boolean] = None) -> Optional[bool]:
    given = Tuple() if assumptions is None else Tuple(assumptions)
    found = truth(called('assume_ask', query, given, NONE))
    assert found is assume_ask(query, assumptions), (query, assumptions)
    return found


def the_refine(e: Basic, assumptions: Boolean) -> Basic:
    found = called('refine', e, assumptions)
    assert found == refine(e, assumptions), (e, assumptions)
    return found


def the_simplify(formula: Boolean) -> Basic:
    found = called('assume_simplify', formula, Tuple(), NONE)
    assert found == simplify(formula), formula
    return found


def the_normalize(formula: Boolean) -> Basic:
    found = called('facts', Symbol('normalize'), formula)
    assert found == normalize(formula), formula
    return found


REPLACED: dict[str, Callable[..., object]] = {
    'ask': the_ask, 'ask_with_relations': the_ask_with_relations, 'refine': the_refine, 'simplify': the_simplify,
    'normalize': the_normalize}


@pytest.mark.parametrize('name', sorted(name for name in vars(known) if name.startswith('test_')))
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for function, replacement in REPLACED.items():
        monkeypatch.setattr(known, function, replacement)
    getattr(known, name)()


SYMBOLS: list[Symbol] = [
    x, Symbol('u', infinite=True), Symbol('p', extended_positive=True), Symbol('m', extended_negative=True),
    Symbol('X', extended_real=True), Symbol('q', positive=True), Symbol('s', extended_nonpositive=True),
    Symbol('mi', extended_negative=True, infinite=True), Symbol('pi_', extended_positive=True, infinite=True)]
PREDICATES: list[str] = [
    'zero', 'finite', 'infinite', 'real', 'extended_real', 'rational', 'algebraic', 'positive', 'negative',
    'extended_positive', 'extended_negative', 'extended_nonnegative', 'extended_nonpositive', 'commutative']


@pytest.mark.parametrize('s', SYMBOLS, ids=str)
def test_facts_at_the_infinities(s: Symbol) -> None:
    # exp(u).is_zero was False, (1/u).is_zero None, log(s).is_extended_nonnegative False
    for e in (exp(s), log(s), 1/s, s**-2, 1/sqrt(s), Pow(s, Rational(-1, 3)), s**2, sqrt(s)):
        for predicate in PREDICATES:
            assert truth(called('is', e, Symbol(predicate))) is getattr(e, 'is_' + predicate), (e, predicate)


STATEMENTS: list[Boolean] = [
    Q.zero(x*y), Q.finite(x*y), Q.extended_real(x*y), Q.extended_real(x + y), Q.real(x + y), Q.imaginary(x*y),
    Q.positive(Abs(x)), Q.nonzero(Abs(x)), Q.zero(exp(x)), Q.real(exp(x)), Q.imaginary(log(x)), Q.rational(1/x),
    Q.zero(1/x), Q.real(1/sqrt(x)), Q.extended_real(x**y), Q.extended_nonnegative(x*y), x > 0, x + y > 1]
ASSUMPTIONS: list[Boolean] = [
    true, Q.zero(x), Q.zero(x) & Q.finite(y), Q.zero(x) & Q.infinite(y), Q.extended_real(x) & Q.extended_real(y),
    Q.extended_positive(x) & Q.extended_real(y), Q.imaginary(x) & Q.real(y), Q.imaginary(x) & Q.positive(y),
    Q.negative_infinite(x), Q.positive_infinite(x) & Q.negative_infinite(y), Q.transcendental(x), ~Q.algebraic(x),
    ~Q.imaginary(x), Q.complex(x) & ~Q.zero(x)]


@pytest.mark.parametrize('i', range(len(ASSUMPTIONS)))
def test_statements_under_assumptions(i: int) -> None:
    for statement in STATEMENTS:
        the_ask(statement, ASSUMPTIONS[i])


@pytest.mark.parametrize('i', range(len(ASSUMPTIONS)))
def test_refine_under_assumptions(i: int) -> None:
    expressions: list[Basic] = [sign(x), sign(x*y), sign(I*x), exp(I*pi*x), exp(I*pi*(x + Rational(1, 2))), re(x*y),
                                im(x**2), im(x**y), re(exp(x))]
    for e in expressions:
        the_refine(e, ASSUMPTIONS[i])


def test_bounds_at_infinity_with_a_domain_of_the_symbol() -> None:
    X = Symbol('X', extended_real=True)
    r = Symbol('r', real=True)
    for bound in (X < oo, X > -oo, X <= oo, r < oo, x < oo, X + 1 < oo, x + X > -oo):
        the_normalize(bound)
        for given in (None, Q.real(X), Q.extended_real(X), Q.positive_infinite(X), Q.negative_infinite(X),
                      Q.extended_real(x), X > Integer(3)):
            the_ask_with_relations(bound, given)
