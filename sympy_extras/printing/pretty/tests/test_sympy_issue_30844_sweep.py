"""A second sweep of sympy/sympy#30844 for the pretty printer: the items
(and the snippets of the comments of the issue) which
``test_sympy_issue_30844.py`` does not assert, each with the item it
belongs to and what SymPy prints.
"""
from __future__ import annotations

from sympy_extras.core import And, Derivative, Eq, Implies, Integer, Mul, Not, Or, Pow, Rational, Symbol
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.function import Function
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.printing.pretty import pretty
from sympy_extras.sets.fancysets import Naturals
from sympy_extras.sets.sets import Complement, FiniteSet, Intersection, Interval, Reals, Union

x, y, n, p, q, r = (Symbol(name) for name in 'xynpqr')
f = Function('f')
X, Y, Z = Interval(0, 1), Interval(2, 3), FiniteSet(5)


def _u(*rows: str) -> str:
    return '\n'.join(rows)


def test_derivative_of_a_symbolic_order() -> None:
    # sympy/sympy#30844: Derivative(f(x), (x, n**2)) shows "d**n**2" and "dx**n**2" (a str() of the order
    # inside the picture); the order is a picture, set as an exponent
    assert pretty(Derivative(f(x), (x, n**2))) == _u('  2       ',
                                                     ' n        ',
                                                     'd         ',
                                                     '----(f(x))',
                                                     '   2      ',
                                                     '  n       ',
                                                     'dx        ')
    picture = pretty(Derivative(f(x), (x, n**2)), use_unicode=True)
    assert picture == _u('  2       ',
                         ' n        ',
                         'd         ',
                         '────(f(x))',
                         '   2      ',
                         '  n       ',
                         'dx        ')
    assert '**' not in picture


def test_empty_matrices_of_every_shape() -> None:
    # sympy/sympy#30844: pretty(Array([])) raises IndexError; the shape with no column (those with no row are
    # in test_an_empty_matrix_is_printed)
    assert pretty(ExprMatrix(2, 0, [])) == '[]'
    assert pretty(ExprMatrix(2, 0, []), use_unicode=True) == '[]'


def test_nested_complements_of_the_second_comment() -> None:
    # sympy/sympy#30844, second comment: pprint(Complement(S.Reals, Complement(S.Naturals, {x}))) prints
    # "ℝ \ ℕ \ {x}", an evaluated expression read as the other nesting
    inner = pretty(Complement(Reals, Complement(Naturals, FiniteSet(x))), use_unicode=True)
    outer = pretty(Complement(Complement(Reals, Naturals), FiniteSet(x)), use_unicode=True)
    assert inner == 'ℝ \\ (ℕ \\ {x})' and outer == '(ℝ \\ ℕ) \\ {x}'
    # the union inside an intersection: of the kind of SymmetricDifference(Union(X, Y), Z) -> "X ∪ Y ∆ Z"
    assert pretty(Intersection(X, Union(Y, Z)), use_unicode=True) == '[0, 1] ∩ ([2, 3] ∪ {5})'


def test_one_half_to_a_power_of_the_second_comment() -> None:
    # sympy/sympy#30844, second comment (a regression since SymPy 1.14): Rational(1, 2)**n prints "1/2ⁿ"
    assert pretty(Pow(Rational(1, 2), n), use_unicode=True) == _u('     n', '(1/2) ')
    assert pretty(Pow(Rational(1, 2), n)) == _u('     n', '(1/2) ')
    # an interval of values as a base: closed by its own delimiters
    assert pretty(Pow(AccumBounds(0, 1), 2)) == _u('      2', '<0, 1> ')


def test_not_of_an_equation_and_nested_connectives() -> None:
    # sympy/sympy#30844, root causes 3 and 4 and the second comment (Eq(Not(x), y) and Not(Eq(x, y)) print the
    # same): the negation of an equation, and the connectives inside each other (Eq(And(p, q), r) prints
    # "p ∧ q = r")
    assert pretty(Not(Eq(x, y)), use_unicode=True) == '¬(x = y)'
    assert pretty(And(Or(p, q), r), use_unicode=True) == 'r ∧ (p ∨ q)'
    assert pretty(Implies(And(p, q), r), use_unicode=True) == '(p ∧ q) → r'
    assert pretty(Implies(Implies(p, q), r), use_unicode=True) == '(p → q) → r'
    assert pretty(Implies(p, Implies(q, r)), use_unicode=True) == 'p → (q → r)'


def test_numbers_side_by_side_keep_their_sign_of_multiplication() -> None:
    # sympy/sympy#30844 (LaTeX: MatMul(2, 3, A) -> "2 3 A"; pretty: Mul(x, -1, 2) -> "x⋅-2"): the unevaluated
    # product of numbers keeps every factor and every sign
    assert pretty(Mul(Integer(2), Integer(3), x), use_unicode=True) == '2⋅3⋅x'
    assert pretty(Mul(Integer(2), Integer(3), x)) == '2*3*x'
