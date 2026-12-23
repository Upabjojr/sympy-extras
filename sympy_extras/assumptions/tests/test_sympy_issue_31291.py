"""The findings of sympy/sympy#31291 (sympy/assumptions) which held here
too; the names of the items are those of the issue."""
from __future__ import annotations

from sympy_extras.assumptions.ask import ask as ask_with_relations
from sympy_extras.assumptions.facts import normalize
from sympy_extras.assumptions.refine import simplify
from sympy_extras.core import I, Integer, Q, Rational, Symbol, ask, oo, pi, refine, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import and_, or_, true
from sympy_extras.functions import Abs, exp, im, log, re, sign

x, y, n = Symbol('x'), Symbol('y'), Symbol('n')
X = Symbol('X', extended_real=True)


def test_n1_abs_of_a_number_which_is_not_real() -> None:
    # Q.positive was False: Abs(1 + I) is sqrt(2)
    assert ask(Q.positive(Abs(x)), ~Q.extended_nonzero(x)) is None
    assert ask(Q.positive(Abs(x)), Q.complex(x) & ~Q.zero(x)) is True
    assert ask(Q.positive(Abs(x)), Q.zero(x)) is False
    assert ask(Q.nonzero(x**2), Q.imaginary(x)) is None
    assert ask(Q.zero(x**2), Q.imaginary(x)) is False


def test_n6_a2_negative_powers_of_infinity() -> None:
    # Q.rational(1/x) was False, as was Q.real(1/sqrt(x)) at -oo; the others were None
    for infinite in (Q.infinite, Q.positive_infinite, Q.negative_infinite):
        assert ask(Q.zero(1/x), infinite(x)) is True
        assert ask(Q.finite(1/x), infinite(x)) is True
        assert ask(Q.rational(1/x), infinite(x)) is True
        assert ask(Q.real(1/sqrt(x)), infinite(x)) is True
    assert ask(Q.zero(x**y), Q.infinite(x) & Q.negative(y)) is True
    assert ask(Q.zero(x**y), Q.infinite(x)) is None
    assert ask(Q.zero(2**x), Q.negative_infinite(x)) is not False


def test_h7_log_of_a_number_which_is_not_imaginary() -> None:
    # False: log(-1) is I*pi
    assert ask(Q.imaginary(log(x)), ~Q.imaginary(x)) is None
    assert ask_with_relations(Q.imaginary(log(x)), ~Q.imaginary(x)) is None
    assert ask(Q.imaginary(log(Integer(-1)))) is True
    assert ask(Q.imaginary(log(x)), Q.positive(x)) is False


def test_h8_negative_power_of_zero() -> None:
    # True: 0**(-1/2) is zoo
    for exponent in (Rational(-1, 2), Rational(-1, 3)):
        assert ask_with_relations(Q.real(x**exponent), Q.nonnegative(x)) is None
        assert ask_with_relations(Q.real(x**exponent), Q.zero(x)) is False
        assert ask_with_relations(Q.real(x**exponent), Q.positive(x)) is True
        assert ask_with_relations(Q.real(x**exponent), Q.negative(x)) is False
    assert ask_with_relations(Q.real(x**y), Q.nonnegative(x) & Q.real(y)) is None
    assert ask_with_relations(Q.real(x**y), Q.nonnegative(x) & Q.positive(y)) is True
    assert ask_with_relations(Q.real(1/sqrt(x**2 + y**2)), Q.real(x) & Q.real(y)) is None
    assert ask_with_relations(Q.real(sqrt(x)), x >= 0) is True


def test_h10_extended_reals_are_not_closed() -> None:
    # True: oo - oo and 0*oo are nan
    both = Q.extended_real(x) & Q.extended_real(y)
    for f in (ask, ask_with_relations):
        assert f(Q.extended_real(x + y), both) is None
        assert f(Q.extended_real(x*y), both) is None
        assert f(Q.extended_real(x**y), Q.extended_positive(x) & Q.extended_real(y)) is None  # 1**oo
        assert f(Q.extended_nonnegative(x*y), Q.extended_nonnegative(x) & Q.extended_nonnegative(y)) is None
        assert f(Q.extended_real(x + y), Q.extended_real(x) & Q.real(y)) is True
        assert f(Q.extended_positive(x + y), Q.extended_positive(x) & Q.extended_positive(y)) is True
        assert f(Q.extended_real(x*y), Q.extended_positive(x) & Q.extended_negative(y)) is True
        assert f(Q.extended_real(x*y), Q.extended_real(x) & Q.positive(y)) is True
        assert f(Q.extended_real(x*y), Q.imaginary(x) & Q.real(y)) is None  # 0 at y = 0
    assert ask(Q.extended_real(X + x), Q.extended_real(x)) is None


def test_n7_exp_at_minus_infinity() -> None:
    # Q.zero was False: exp(-oo) is 0
    below = Q.negative_infinite(x)
    assert ask(Q.zero(exp(x)), below) is True
    assert ask(Q.finite(exp(x)), below) is True
    assert ask(Q.real(exp(x)), below) is True
    assert ask(Q.zero(exp(x)), Q.infinite(x)) is None
    assert ask(Q.zero(exp(x)), Q.positive_infinite(x)) is False
    assert exp(Symbol('u', infinite=True)).is_zero is None
    assert exp(x).is_zero is False


def test_h9_log_at_minus_infinity() -> None:
    # were False: log(-oo) is oo
    assert ask(Q.extended_nonnegative(log(x)), Q.extended_nonpositive(x)) is None
    assert ask(Q.positive_infinite(log(x)), Q.extended_nonpositive(x)) is None
    assert ask(Q.extended_positive(log(x)), Q.nonpositive(x)) is False


def test_h10_product_of_zero_and_infinity() -> None:
    # were True: 0*oo is nan
    for assumptions in (Q.zero(x) & Q.positive_infinite(y), Q.zero(x) & Q.extended_nonpositive(y)):
        for predicate in (Q.zero, Q.even, Q.integer, Q.finite, Q.nonnegative):
            assert ask(predicate(x*y), assumptions) is not True
    assert ask(Q.zero(x*y), Q.zero(x)) is True
    assert ask(Q.zero(x*y), Q.zero(x) | Q.zero(y)) is True
    assert ask(Q.zero(x) | Q.zero(y), Q.zero(x*y)) is True


def test_a5_comparison_of_numbers_which_are_not_real() -> None:
    # raised NonRealComparison
    assert ask(Q.gt(1 + I, Integer(0))) is None
    assert ask(Q.le(2 - 3*I, Integer(0))) is None
    assert ask(x > 0, Q.imaginary(x)) is None
    assert ask(x + y > 1, Q.imaginary(x) & Q.positive(y)) is None
    assert ask((x > 0) & Q.real(x), Q.imaginary(x)) is False
    assert ask(Q.gt(Integer(2), Integer(1))) is True


def test_a9_refine_uses_the_assumptions() -> None:
    # unchanged before: the questions were asked without the assumptions
    assert refine(sign(x), Q.positive(x)) == 1
    assert refine(sign(x), Q.negative(x)) == -1
    assert refine(sign(x), Q.real(x)) == sign(x)
    values: list[tuple[Basic, Basic]] = [
        (refine(exp(I*pi*n), Q.even(n)), Integer(1)), (refine(exp(I*pi*n), Q.odd(n)), Integer(-1)),
        (refine(exp(I*pi*(n + Rational(1, 2))), Q.even(n)), I)]
    for value, expected in values:
        assert value == expected
    assert refine(exp(I*pi*n), Q.integer(n)) == exp(I*pi*n)


def test_refine_of_the_parts_of_a_power_ends() -> None:
    # did not end (RecursionError in SymPy)
    assert refine(im(y**x), Q.real(x)) == im(y**x)
    assert refine(re(y**x), Q.composite(x)) == re(y**x)
    assert refine(im(y**2), Q.real(x)) == 2*re(y)*im(y)


def test_b4_bounds_at_infinity() -> None:
    # X < 1 and True: both hold at X = -oo, the formulas do not
    assert simplify(and_(X > -oo, X < 1)) == and_(X > -oo, X < 1)
    assert simplify(and_(X > -oo, X < oo)) == and_(X > -oo, X < oo)
    assert simplify(or_(and_(X > -oo, X < 1), X > 5)) == or_(and_(X > -oo, X < 1), X > 5)
    assert ask_with_relations(X > -oo) is None
    assert ask_with_relations(X > -oo, X < 1) is True       # (an inequality says that X is real)
    assert ask_with_relations(Q.real(X), X > -oo) is None
    assert ask_with_relations(Q.real(X), (X > -oo) & (X < oo)) is True
    for statement, answer in ((x < oo, False), (x > -oo, True), (x <= oo, True)):
        assert ask_with_relations(statement, Q.positive_infinite(x)) is answer
    assert ask_with_relations(x > -oo, Q.negative_infinite(x)) is False
    assert ask_with_relations(x > -oo, Q.extended_real(x)) is None
    # a symbol about which nothing is said is a real number in an inequality
    assert simplify(and_(x > -oo, x < 1)) == (x < 1)
    assert normalize(x < oo) == true
