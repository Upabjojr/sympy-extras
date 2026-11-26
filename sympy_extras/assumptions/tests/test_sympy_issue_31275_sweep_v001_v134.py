"""Regression tests for the findings V1-V32 of sympy/sympy#31275 in the
assumptions: queries which SymPy answers ``True`` or ``False`` although
one value of the symbols allowed by the assumptions (zero, an infinity)
makes the answer the opposite. The right answer is ``None``, and a
definite one once that value is excluded."""
from __future__ import annotations

from sympy_extras.assumptions.ask import ask as decide
from sympy_extras.core import I, Integer, Pow, Q, Symbol, ask, oo, pi, sqrt, zoo
from sympy_extras.functions import cos, log, sin

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')


def test_orthogonal_does_not_imply_positive_definite() -> None:
    # sympy/sympy#31275 V1
    # SymPy: True, from the fact Implies(Q.orthogonal, Q.positive_definite): minus the identity
    # and the rotation by a right angle are orthogonal and not positive definite. (There are no
    # matrix expressions here: the predicates are asked of a noncommutative symbol.)
    matrix = Symbol('X', commutative=False)
    assert ask(Q.positive_definite(matrix), Q.orthogonal(matrix)) is None
    assert decide(Q.positive_definite(matrix), Q.orthogonal(matrix)) is None
    assert ask(Q.positive_definite(matrix), Q.positive_definite(matrix)) is True


def test_finite_power_and_logarithm_of_a_possibly_infinite_argument() -> None:
    # sympy/sympy#31275 V2
    # SymPy: False. Not finite allows x = -oo, where 2**x is 0
    assert Pow(2, -oo).doit() == 0
    assert ask(Q.finite(Pow(2, x)), ~Q.finite(x)) is None
    # sympy/sympy#31275 V3
    # SymPy: True. Not zero allows x = oo, where log(x) is oo
    assert log(oo) == oo
    assert ask(Q.finite(log(x)), ~Q.zero(x)) is None
    assert ask(Q.finite(log(x)), Q.finite(x) & ~Q.zero(x)) is True


def test_finite_power_of_a_sine_with_the_exponent_its_argument() -> None:
    # sympy/sympy#31275 V4
    # the XFAIL test of SymPy expects True: at x = -pi the power is 0**(-pi) = zoo (and at
    # x = -pi/2 for the cosine)
    assert sin(-pi)**(-pi) == zoo and cos(-pi/2)**(-pi/2) == zoo
    assert ask(Q.finite(sin(x)**x)) is None
    assert ask(Q.finite(cos(x)**x)) is None
    assert ask(Q.finite(sin(x)**x), Q.real(x)) is None
    assert ask(Q.finite(cos(x)**x), Q.real(x)) is None


def test_hermitian_products_and_sums_with_a_possibly_zero_term() -> None:
    # SymPy: False for each of them. 0 is hermitian and antihermitian, so that the zero value of
    # a real or antihermitian symbol gives a hermitian (antihermitian) result
    # sympy/sympy#31275 V9
    assert ask(Q.hermitian(I*x), Q.hermitian(x)) is None
    # sympy/sympy#31275 V10
    assert ask(Q.hermitian(I*x), Q.real(x)) is None
    # sympy/sympy#31275 V11
    assert ask(Q.antihermitian(x), Q.real(x)) is None
    # sympy/sympy#31275 V12
    assert ask(Q.antihermitian(x + I), Q.real(x)) is None
    # sympy/sympy#31275 V13
    assert ask(Q.antihermitian(x + y), Q.antihermitian(x) & Q.real(y)) is None
    # sympy/sympy#31275 V14
    assert ask(Q.antihermitian(x + y), Q.imaginary(x) & Q.real(y)) is None
    # sympy/sympy#31275 V15
    assert ask(Q.antihermitian(I*x), Q.antihermitian(x)) is None
    # sympy/sympy#31275 V16
    assert ask(Q.antihermitian(x + y + z), Q.real(x) & Q.imaginary(y) & Q.imaginary(z)) is None


def test_imaginary_and_integer_products_with_a_possibly_zero_factor() -> None:
    # sympy/sympy#31275 V22
    # SymPy: True. I*0 is 0, which is not imaginary
    assert ask(Q.imaginary(I*x), Q.real(x)) is None
    assert ask(Q.imaginary(I*x), Q.real(x) & Q.nonzero(x)) is True
    # sympy/sympy#31275 V23
    # SymPy: True. The real factor may be 0
    assert ask(Q.imaginary(x*y), Q.imaginary(x) & Q.real(y)) is None
    assert ask(Q.imaginary(x*y), Q.imaginary(x) & Q.real(y) & Q.nonzero(y)) is True
    # sympy/sympy#31275 V25
    # SymPy: False. sqrt(2)*0 is the integer 0
    assert ask(Q.integer(sqrt(2)*x), Q.integer(x)) is None
    assert ask(Q.integer(sqrt(2)*x), Q.integer(x) & Q.nonzero(x)) is False
    assert sqrt(2)*Integer(0) == 0


def test_algebraic_power_of_a_possibly_zero_base() -> None:
    # sympy/sympy#31275 V29
    # SymPy: True. 0**(-1) is zoo, which is not algebraic
    assert Pow(0, -1).doit() == zoo
    assert ask(Q.algebraic(x**y), Q.algebraic(x) & Q.rational(y)) is None


def test_reciprocals_of_ordered_numbers() -> None:
    # sympy/sympy#31275 V32
    # the XFAIL test of SymPy expects True with Q.positive(x) for a symbol x which is not in the
    # inequality: a = -1, b = 1 is a counterexample. With a positive (or both negative) it holds
    a, b, c = Symbol('a', real=True), Symbol('b', real=True), Symbol('c', real=True)
    assert ask(1/a >= 1/b, (a <= b) & Q.positive(c) & Q.positive(b)) is None
    assert decide(1/a >= 1/b, (a <= b) & Q.positive(c) & Q.positive(b)) is None
    assert decide(1/a >= 1/b, (a <= b) & Q.positive(a) & Q.positive(b)) is True
    assert decide(1/a >= 1/b, (a <= b) & (a > 0) & (b > 0)) is True
    assert decide(1/a >= 1/b, (a <= b) & (a < 0) & (b < 0)) is True
    assert (1/Integer(-1) >= 1/Integer(1)) == False  # noqa: E712
