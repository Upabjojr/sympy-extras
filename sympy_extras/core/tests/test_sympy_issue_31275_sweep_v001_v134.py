"""Regression tests for the findings V50-V67 of sympy/sympy#31275 in the
core: assumptions which SymPy decides although a value of the symbols
gives the opposite answer, and the properties which SymPy's tests meant
to check and did not (an expression compared with itself, the message of
an ``assert`` in the place of the comparison)."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.core import (Float, Function, I, Integer, Pow, Rational, S, Subs, Symbol, ask, expand)
from sympy_extras.core.evalf import to_complex, to_float
from sympy_extras.core.relational import Ge, Gt, Le, Lt
from sympy_extras.functions import asin, ceiling, floor, log, sin

x, y = Symbol('x'), Symbol('y')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)


def test_quotient_of_noncommutative_expressions() -> None:
    # sympy/sympy#31275 V50
    # SymPy's test compares A/(1 + A) with itself: the inverse multiplies on the right
    e = A/(1 + A)
    assert e == A*(1 + A)**-1
    assert e.args == (A, Pow(1 + A, -1))
    assert e != (1 + A)**-1*A


def test_parity_of_a_third_of_an_even_square() -> None:
    # sympy/sympy#31275 V51
    # SymPy: False. m = 6 gives the even number 12, m = 2 gives 4/3
    m = Symbol('m', even=True)
    e = m**2/3
    assert e.is_even is None
    assert e.subs(m, 6) == 12 and Integer(12).is_even is True
    assert e.subs(m, 2) == Rational(4, 3) and Rational(4, 3).is_even is False


def test_quotient_of_an_even_number_by_an_odd_prime() -> None:
    # sympy/sympy#31275 V52
    # SymPy: False. 6/3 and 0/3 are integers, 2/3 is not
    k = Symbol('k', even=True)
    o = Symbol('o', odd=True, prime=True)
    assert (k/o).is_integer is None
    assert (k/o).subs({k: 6, o: 3}) == 2 and (k/o).subs({k: 2, o: 3}) == Rational(2, 3)


def test_product_of_an_imaginary_number_and_a_number_which_is_not() -> None:
    # sympy/sympy#31275 V53
    # SymPy: False. A complex number which is not imaginary may be 0 (0 is not imaginary), and
    # then the product is the real number 0
    i1 = Symbol('i1', imaginary=True)
    ni = Symbol('ni', imaginary=False, complex=True)
    assert Integer(0).is_imaginary is False and ni.is_zero is None
    assert (i1*ni).is_real is None
    assert (i1*ni).subs(ni, 0) == 0 and (I*ni).subs(ni, 2).is_real is False


def test_negated_symbol_which_is_not_nonnegative() -> None:
    # sympy/sympy#31275 V54
    # the XFAIL test of SymPy expects True: the symbol may be I, and -I is not nonzero (which
    # says real), or -1, and 1 is
    s = Symbol('s', nonnegative=False)
    assert s.is_real is None
    assert (-s).is_nonzero is None
    assert (-s).is_zero is False
    assert (-I).is_nonzero is False and Integer(1).is_nonzero is True


def test_arcsine_of_a_rational_number() -> None:
    # sympy/sympy#31275 V55
    # SymPy: False. asin(0) is the rational number 0
    r = Symbol('r', rational=True)
    rn = Symbol('rn', rational=True, nonzero=True)
    assert asin(Integer(0)) == 0
    assert asin(r).is_rational is None
    assert asin(rn).is_rational is False


def test_logarithm_of_a_small_positive_rational_number() -> None:
    # sympy/sympy#31275 V56
    # SymPy with chop=True: -oo, the argument (9.0e-89) chopped to 0. There is no chop here
    numerator = 3273390607896141870013189696827599152216642046043064789483291368096133796404674554883270092325904157150886684127560071009217256545885393053328527589376
    denominator = 36360291795869936842385267079543319118023385026001623040346035832580600191583895484198508262979388783308179702534403855752855931517013066142992430916562025780021771247847643450125342836565813209972590371590152578728008385990139795377610001
    value = log(Rational(numerator, denominator)).evalf(15)
    assert str(value) == '-202.732554054082'
    with mpmath.workdps(30):
        expected = mpmath.log(mpmath.mpf(numerator)/mpmath.mpf(denominator))
        assert abs(to_float(value) - float(expected)) < 1e-11


def test_is_constant_of_an_undefined_function_of_a_number() -> None:
    # sympy/sympy#31275 V58
    # SymPy's test asserts the bound method (the call is missing)
    f = Function('f')
    assert f(Integer(1)).is_constant() is True
    assert f(x).is_constant() is False
    assert f(x).is_constant(y) is True


def test_subs_of_the_derivative_of_an_undefined_function() -> None:
    # sympy/sympy#31275 V60
    # SymPy's test has the expected value as the message of the assert. The derivative of an
    # undefined function at a point stays a Subs; the sum is the same value in either form
    f = Function('f')
    at_zero = Subs(f(x).diff(x), x, 0)
    assert at_zero.doit() == at_zero
    assert Subs(1 + f(x).diff(x), x, 0).doit() in (1 + at_zero, Subs(1 + f(x).diff(x), x, 0))
    assert Subs(1 + sin(x).diff(x), x, 0).doit() == 2


def test_floor_division_and_remainder_of_negative_floats() -> None:
    # sympy/sympy#31275 V62
    # SymPy's test writes "-4. -4.25" (one number, -8.25) in the list of the dividends, so that
    # -4.0 and -4.25 are never divided. divmod() itself is not supported by the numbers here:
    # the quotient and the remainder are those of Python
    for a in (4., 4.25, 0., -4., -4.25, -8.25):
        for b in (2., 2.5, -2., -2.5):
            quotient, remainder = divmod(a, b)
            assert to_float(Float(a)//Float(b)) == quotient, (a, b)
            assert to_float(Float(a) % Float(b)) == remainder, (a, b)
    for c in (4, 0, -4):
        for d in (2, -2, 3, -3):
            assert Integer(c)//Integer(d) == c//d and Integer(c) % Integer(d) == c % d, (c, d)
    assert Float(-4.25)//Integer(2) == -3 and Float(-4.25) % Integer(2) == 1.75


def test_power_of_a_power_with_a_fractional_exponent() -> None:
    # sympy/sympy#31275 V63
    # SymPy's test compares (x**3)**(2/5) with itself: it is not x**(6/5) (x = -1)
    e = (x**Rational(3))**Rational(2, 5)
    assert e.args == (x**3, Rational(2, 5))
    assert e != x**Rational(6, 5)
    inner = to_complex(e.subs(x, -1).evalf())
    merged = to_complex((x**Rational(6, 5)).subs(x, -1).evalf())
    assert abs(inner - complex(-1)**0.4) < 1e-12
    assert abs(inner - merged) > 1


def test_base_and_exponent_of_a_power_of_one_half() -> None:
    # sympy/sympy#31275 V64
    # SymPy's test asserts p.base only (the comparison is the message). The base and the
    # exponent of as_base_exp() (SymPy 1.14: (2, -x), SymPy master: (1/2, x)) give the power
    p = S.Half**x
    assert isinstance(p, Pow) and (p.base, p.exp) == (S.Half, x)
    base, exponent = p.as_base_exp()
    assert (base, exponent) in ((Integer(2), -x), (S.Half, x))
    for value, expected in ((-2, Integer(4)), (0, Integer(1)), (3, Rational(1, 8))):
        assert Pow(base, exponent).subs(x, value).doit() == p.subs(x, value) == expected
    assert (x**-2).as_base_exp() == (x, -2)
    assert (1/x).as_base_exp() == (x, -1)


def test_comparison_with_the_floor_of_a_symbol_without_assumptions() -> None:
    # sympy/sympy#31275 V65
    # the XFAIL test of SymPy expects x >= floor(x) to be True for a symbol x which may not be
    # real: at 1/2 + I/3 there is no order. The relations stay as they are; with a real symbol
    # they hold at every value
    relations = [x >= floor(x), x < floor(x), x <= ceiling(x), x > ceiling(x)]
    for relation, kind in zip(relations, (Ge, Lt, Le, Gt)):
        assert isinstance(relation, kind)
        assert ask(relation) is None
    with pytest.raises(TypeError):
        (x >= floor(x)).subs(x, Rational(1, 2) + I/3)
    r = Symbol('r', real=True)
    for value in (Rational(5, 2), Integer(3), Rational(-5, 2)):
        assert (r >= floor(r)).subs(r, value) == True  # noqa: E712
        assert (r < floor(r)).subs(r, value) == False  # noqa: E712
        assert (r <= ceiling(r)).subs(r, value) == True  # noqa: E712
        assert (r > ceiling(r)).subs(r, value) == False  # noqa: E712


def test_substitution_of_a_noncommutative_product() -> None:
    # sympy/sympy#31275 V67
    # SymPy's test asserts that the result is not empty
    e = ((1 + A*B)*A*B).subs(A*B, x*A*B)
    assert expand(e) == expand((1 + x*A*B)*x*A*B) == x**2*A*B*A*B + x*A*B
    assert expand(e - x*(x*A*B + 1)*A*B) == 0
