"""The findings of sympy/sympy#31291 (``sympy/logic``) in the Rust port:
the tests of ``sympy_extras/logic/tests/test_sympy_issue_31291.py`` run
with the functions of the port, whose results are also compared with the
Python ones."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.core import Eq, Integer, Ne, Q, Symbol, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import (ITE, And, Boolean, Equivalent, Implies, Not, Or, Xor, and_, false, ite, or_,
                                     true)
from sympy_extras.functions import log
from sympy_extras.logic import anf, boolalg, boolsimp
from sympy_extras.logic.tests import test_sympy_issue_31291 as known

from ..conftest import load

rc = load("sympy_extras_rs.core")
a, b, c, d, x = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('d'), Symbol('x')
X = Symbol('X', extended_real=True)


def called(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def flag(value: bool) -> Basic:
    return true if value else false


def same(name: str, expected: Basic, *args: Basic) -> Basic:
    """The result of the port, equal to the Python one."""
    found = called(name, *args)
    assert found == expected, (name, args)
    return found


def holds(name: str, expected: bool, *args: Basic) -> bool:
    return same(name, flag(expected), *args) == true


def the_ite(condition: Boolean, then: Boolean, otherwise: Boolean) -> Basic:
    return same('ite', ite(condition, then, otherwise), condition, then, otherwise)


def the_is_anf(e: Boolean) -> bool:
    return holds('is_anf', anf.is_anf(e), e)


def the_to_anf(e: Boolean, deep: bool = True) -> Basic:
    return same('to_anf', anf.to_anf(e, deep), e, flag(deep))


def the_is_literal(e: Boolean) -> bool:
    return holds('is_literal', boolalg.is_literal(e), e)


def the_is_cnf(e: Boolean) -> bool:
    return holds('is_cnf', boolalg.is_cnf(e), e)


def the_is_dnf(e: Boolean) -> bool:
    return holds('is_dnf', boolalg.is_dnf(e), e)


def the_is_nnf(e: Boolean, simplified: bool = True) -> bool:
    return holds('is_nnf', boolalg.is_nnf(e, simplified), e, flag(simplified))


def the_simplify_logic(e: Boolean, form: Optional[str] = None) -> Basic:
    return same('simplify_logic', boolalg.simplify_logic(e, form), e, Symbol(form or 'none'), false, Integer(0))


def the_to_nnf(e: Boolean, simplify: bool = True) -> Basic:
    return same('to_nnf', boolalg.to_nnf(e, simplify), e, flag(simplify))


def the_to_cnf(e: Boolean, simplify: bool = False, force: bool = False) -> Basic:
    return same('to_cnf', boolalg.to_cnf(e, simplify, force), e, flag(simplify), flag(force))


def the_to_dnf(e: Boolean, simplify: bool = False, force: bool = False) -> Basic:
    return same('to_dnf', boolalg.to_dnf(e, simplify, force), e, flag(simplify), flag(force))


def the_simplify_boolean(e: Boolean) -> Basic:
    return same('simplify_boolean', boolsimp.simplify_boolean(e), e)


def the_simplify_univariate(e: Boolean, sympy_intervals: bool = False) -> Basic:
    return same('simplify_univariate', boolsimp.simplify_univariate(e, sympy_intervals), e, flag(sympy_intervals))


REPLACED: dict[str, Callable[..., object]] = {
    'ite': the_ite, 'is_anf': the_is_anf, 'to_anf': the_to_anf, 'is_literal': the_is_literal, 'is_cnf': the_is_cnf,
    'is_dnf': the_is_dnf, 'is_nnf': the_is_nnf, 'simplify_logic': the_simplify_logic, 'to_nnf': the_to_nnf,
    'to_cnf': the_to_cnf, 'to_dnf': the_to_dnf, 'simplify_boolean': the_simplify_boolean,
    'simplify_univariate': the_simplify_univariate}


@pytest.mark.parametrize('name', sorted(name for name in vars(known) if name.startswith('test_')))
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for function, replacement in REPLACED.items():
        monkeypatch.setattr(known, function, replacement)
    getattr(known, name)()


FORMULAS: list[Boolean] = [
    Not(Xor(a, b, c)), Xor(a, x > 0, b), Not(Equivalent(a, b, c, d)), Implies(Xor(a, b), Equivalent(b, c)),
    ITE(a, Xor(b, c), d), Not(ITE(x + 1 > 0, b, Not(c))), Or(a, Not(a)), And(Or(a, b), Or(Not(a), c)),
    Not(Or(Q.positive(x + 1), And(a, Not(Eq(x**2, 1))))), Xor(And(a, x > 1), x <= 1, true),
    Equivalent(a, ITE(b, c, d)), And(x > 1, 1 < x)]


@pytest.mark.parametrize('i', range(len(FORMULAS)))
def test_normal_forms(i: int) -> None:
    formula = FORMULAS[i]
    for simplify in (False, True):
        the_to_nnf(formula, simplify)
        the_to_dnf(formula, simplify)
        the_to_cnf(formula, simplify)
    for form in (None, 'cnf', 'dnf'):
        the_simplify_logic(formula, form)
    for deep in (True, False):
        the_to_anf(formula, deep)
    for predicate in (the_is_literal, the_is_cnf, the_is_dnf, the_is_nnf, the_is_anf):
        predicate(formula)


UNIVARIATE: list[Boolean] = [
    and_(X > -oo, X < 1), and_(X < oo, X > 1), or_(X < 1, X > 5), and_(X > -oo, X < oo), or_(X <= 0, X >= 0),
    and_(x > -oo, x < 1), and_(1/x > 1, x < 5), and_(1/x < 1, x > -5), or_(1/x > 0, x < -3), and_(1/X >= 1, X < 5),
    Xor(x < 1, x**2 <= 0), Xor(x > 0, (x - 1)**2 <= 0, x > 3), and_(log(x) > 0, x < 3), or_(x**2 > 4, x < 0)]


@pytest.mark.parametrize('i', range(len(UNIVARIATE)))
def test_univariate_formulas(i: int) -> None:
    the_simplify_univariate(UNIVARIATE[i])
    the_simplify_univariate(UNIVARIATE[i], True)


def test_ite_of_an_equation() -> None:
    for condition in (Eq(a, b), Ne(a, b), Eq(a, 2), Ne(b, 2), Eq(a, d), Ne(b, x + 1), Eq(a + 1, b)):
        for then, otherwise in ((b, c), (a, b), (c, d), (And(a, b), Not(c))):
            the_ite(condition, then, otherwise)
