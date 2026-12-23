"""The findings of sympy/sympy#31291 (sympy/logic) which held here too;
the names of the items are those of the issue."""
from __future__ import annotations

from itertools import product
from typing import Sequence

from sympy_extras.core import Eq, Integer, Ne, Q, Symbol, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import (ITE, And, Boolean, BooleanAtom, Equivalent, Implies, Not, Or, Xor, and_, false,
                                     ite, or_, to_boolean, true)
from sympy_extras.core.relational import Lt
from sympy_extras.logic.anf import is_anf, to_anf
from sympy_extras.logic.boolalg import is_cnf, is_dnf, is_literal, is_nnf, simplify_logic, to_cnf, to_dnf, to_nnf
from sympy_extras.logic.boolsimp import simplify_boolean, simplify_univariate

a, b, c, d, e, x = (Symbol(name) for name in 'abcdex')
X = Symbol('X', extended_real=True)


def table(formula: Boolean, atoms: Sequence[Basic]) -> list[bool]:
    """The truth values of the formula at all the values of its atoms."""
    values: list[bool] = []
    for row in product((true, false), repeat=len(atoms)):
        rule: dict[Basic, Basic] = dict(zip(atoms, row))
        value = to_boolean(formula._xreplace_evaluated(rule).doit())
        assert isinstance(value, BooleanAtom), value
        values.append(bool(value))
    return values


def test_b2_equation_between_two_symbols() -> None:
    # was c, false at a = b = true, c = false where the formula is true
    assert ite(Eq(a, b), b, c) == ITE(Eq(a, b), b, c)
    assert ite(Ne(a, b), b, c) == ITE(Ne(a, b), b, c)
    simplified = simplify_boolean(ITE(Eq(a, b), b, c))
    assert simplified == or_(and_(b, Eq(a, b)), and_(c, Ne(a, b)))
    # a number is no truth value
    assert ite(Eq(b, 2), b, c) == c and ite(Ne(b, 2), b, c) == b


def test_b4_bounds_at_infinity_of_an_extended_real_symbol() -> None:
    # was X < 1, true at X = -oo
    assert simplify_univariate(and_(X > -oo, X < 1), True).subs(X, -oo) == false
    assert simplify_univariate(and_(X > -oo, X < oo), True) == and_(Lt(-oo, X), X < oo)
    assert simplify_univariate(or_(X < 1, X > 5), True) == or_(X < 1, X > 5)
    assert simplify_univariate(and_(X >= -oo, X < 1), True).subs(X, -oo) == true


def test_b7_relations_and_predicates_of_compound_arguments_are_literals() -> None:
    for atom in (x + 1 > 0, Eq(x**2, 1), Q.positive(x + 1)):
        # Not(Q.positive(x + 1)) raised ValueError: Illegal operator
        assert is_literal(atom) and is_literal(Not(atom))
        assert to_nnf(Not(atom)) == Not(atom)
        formula = or_(atom, a)
        assert is_cnf(formula) and is_dnf(formula) and is_nnf(formula)
        assert is_anf(Xor(atom, a)) and is_anf(And(atom, a)) and is_anf(to_anf(Or(atom, a)))
    assert to_cnf(Implies(Q.positive(x + 1), a)) == or_(a, Not(Q.positive(x + 1)))
    # complementary literals are still simplified
    assert simplify_logic(or_(x + 1 > 1, x + 1 <= 1), 'cnf') == true
    assert simplify_logic(Or(a, Not(a)), 'cnf') == true and simplify_logic(And(a, Not(a)), 'dnf') == false


def test_b9_pole_at_an_endpoint() -> None:
    # raised NonRealComparison at x = 0
    assert simplify_univariate(and_(1/x > 1, x < 5), True) == and_(Lt(0, x), x < 1)
    result = simplify_univariate(and_(1/x < 1, x > -5), True)
    for value in (-6, -5, -1, 1, 2):
        expected = value > -5 and Integer(1)/value < 1
        assert result.subs(x, Integer(value)) == (true if bool(expected) else false)


def test_b10_disjunctive_form_of_connectives() -> None:
    # to_dnf of the negation of an Xor of 5 variables did not end
    variables = [Symbol('v%d' % k) for k in range(8)]
    odd = Xor(*variables)
    assert len(to_dnf(Not(odd), force=True).args) == 128 == len(to_dnf(odd, force=True).args)
    assert to_dnf(Not(odd), force=True).subs(dict.fromkeys(variables, false)) == true
    assert to_dnf(Equivalent(a, b, c)) == or_(and_(a, b, c), and_(Not(a), Not(b), Not(c)))
    formulas: list[Boolean] = [
        Not(Xor(a, b, c)), Xor(a, b, c), Not(Xor(a, b, c, d)), Xor(a, a, b), Equivalent(a, b, c),
        Not(Equivalent(a, b, c)), ITE(a, b, c), Not(ITE(a, b, c)), Not(Implies(a, Xor(b, c))),
        Not(Xor(b, c, d, Not(d), Equivalent(d, Not(c)), Implies(d, Not(d)))), Not(ITE(a, Xor(b, c), Equivalent(c, d)))]
    for formula in formulas:
        for normal_form, is_form in ((to_dnf, is_dnf), (to_cnf, is_cnf)):
            result = normal_form(formula)
            assert is_form(result), (formula, result)
            assert table(result, (a, b, c, d)) == table(formula, (a, b, c, d)), (formula, result)


def test_b11_algebraic_normal_form_of_ite() -> None:
    # was ITE(a, b, c)
    assert to_anf(ITE(a, b, c)) == to_anf(or_(and_(a, b), and_(Not(a), c)))
    formulas: list[Boolean] = [ITE(a, b, c), Not(ITE(a, b, c)), ITE(Xor(a, d), ITE(b, c, a), Or(c, d)),
                               And(e, ITE(a, Not(b), c))]
    for formula in formulas:
        result = to_anf(formula)
        assert is_anf(result) and table(result, (a, b, c, d, e)) == table(formula, (a, b, c, d, e))


def test_univariate_formula_false_at_one_point() -> None:
    # was x < 1, true at 0 (found by the random check of B4 and B9)
    formula = Xor(x < 1, x**2 <= 0)
    result = simplify_univariate(formula, True)
    for value in (-1, 0, 1, 2):
        assert result.subs(x, Integer(value)) == (true if value < 1 and value != 0 else false)
