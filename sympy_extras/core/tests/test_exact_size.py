"""The exact numbers of the core have a largest size: a float or a power
which would be an integer of gigabytes is refused, not built inside a
call which no time limit interrupts."""
from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest

from sympy_extras._timeout import clock
from sympy_extras.assumptions.intervals import range_on_box
from sympy_extras.core import Float, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.evalf import evalf, mpf_to_fraction, numeric_value
from sympy_extras.core.numbers import MAX_EXACT_BITS
from sympy_extras.functions import exp


def test_evalf_of_a_value_with_a_huge_exponent_builds_no_exact_number() -> None:
    # a float of the core is an exact dyadic rational: the value of exp(10**10) to 15 digits was
    # made the integer 2**14426950356 (1.8 GB) by Fraction(2)**exponent, squarings of integers of
    # hundreds of megabytes inside single calls of the interpreter, which the signal of a time
    # limit does not interrupt (hours at 100 % of a processor, 2 GB, deaf to the limits). The
    # value is no float of the core: the expression is left as it is
    started = clock()
    for e in (exp(Integer(10)**10), exp(-Integer(10)**10), exp(exp(Integer(50))), pi**(Integer(10)**15)):
        assert evalf(e) == e
        assert evalf(2*e, 30) == 2*e
    # (a sum in which such a value is nothing has its value)
    assert evalf(exp(-Integer(10)**10) + 1, 30) == Float(1, 30)
    # (the numerical value is there for the comparisons)
    value = numeric_value(exp(Integer(10)**10), 53)
    assert value is not None and mpmath.re(value) > mpmath.mpf(10)**1000
    assert (exp(Integer(10)**10) > Integer(10)**100) == True  # noqa: E712
    # a large float which can be written is one
    assert str(evalf(exp(Integer(10)**6), 15)) == '3.03321539680209e+434294'
    assert clock() - started < 30


def test_exact_value_of_an_mpmath_float() -> None:
    # (the conversion by a shift is the one by the power of two)
    for text in ('0', '1', '-1.5', '0.1', '3.25e40', '-7.125e-33'):
        x = mpmath.mpf(text)
        sign, man, exponent, _ = x._mpf_
        expected = Fraction(int(man)) * Fraction(2) ** int(exponent)
        assert mpf_to_fraction(x) == (-expected if sign else expected)
    huge = mpmath.ldexp(mpmath.mpf(3), 10**10)
    tiny = mpmath.ldexp(mpmath.mpf(3), -10**10)
    # (an infinity and a nan were 0, which evalf printed for an infinite value)
    for x in (huge, tiny, -huge, mpmath.inf, -mpmath.inf, mpmath.nan):
        with pytest.raises(OverflowError):
            mpf_to_fraction(x)
    allowed = mpmath.ldexp(mpmath.mpf(3), 10**6)
    assert mpf_to_fraction(allowed) == 3 * 2**(10**6)


def test_float_with_a_huge_decimal_exponent_is_refused() -> None:
    # Float('1e1000000000') was the integer 10**1000000000 (400 MB), computed inside mpmath's
    # reading of the string
    started = clock()
    for text in ('1e1000000000', '-2.5E+1000000000', '1e-1000000000'):
        with pytest.raises(OverflowError):
            Float(text)
    assert Float('1e1000').as_fraction() > 10**999
    assert Float('1.5e-300', 30).as_fraction() < Fraction(1, 10**299)
    assert Float(Rational(1, 3)).as_fraction() == Fraction(6004799503160661, 18014398509481984)
    assert Float(Integer(2**1000 + 1)).as_fraction() == 2**1000
    assert clock() - started < 30


def test_powers_of_numbers_above_the_size_allowed_are_refused() -> None:
    # 3**(10**10) is 2 GB of digits and Float(2.5)**(10**12) was the exact power before its
    # rounding: both ran for hours inside single multiplications; Float(2.0)**Float(1e10) hung too
    started = clock()
    for base, exponent in ((Integer(3), Integer(10)**10), (Integer(3), -Integer(10)**10),
                           (Rational(3, 2), Integer(10)**9), (Integer(7), Rational(10**12, 3)),
                           (Float(2.5), Integer(10)**12), (Float(2.0), Float(1e10)), (Float(2.5), Integer(10)**40)):
        with pytest.raises(OverflowError):
            base**exponent
    with pytest.raises(OverflowError):
        sqrt(Integer(2))**(Integer(10)**12)
    # the powers which are small numbers whatever the exponent, and the ordinary ones
    assert Integer(-1)**(Integer(10)**30) == 1 and Integer(1)**(Integer(10)**30 + 1) == 1
    assert Integer(-1)**(Integer(10)**30 + 1) == -1
    assert Integer(2)**Integer(1000) == Integer(2**1000) and Rational(2, 3)**Integer(-70) == Rational(3**70, 2**70)
    assert Integer(2)**Integer(10**6) == Integer(1 << 10**6)
    assert Integer(8)**Rational(10**4 + 1, 3) == Integer(2)**(10**4 + 1)
    # a float to a large integer power is computed numerically (and is the exact power rounded)
    assert Float(2.5)**Integer(100) == Float(Rational(5**100, 2**100))
    value = Float(1 + 2.0**-20)**Integer(2**20)
    assert isinstance(value, Float) and abs(value.as_fraction() - Fraction(2718280532282396, 10**15)) < Fraction(1, 10**14)
    assert MAX_EXACT_BITS == 1 << 27
    assert clock() - started < 30


def test_range_with_an_end_beyond_the_exact_numbers() -> None:
    # the ends of an enclosure are made exact numbers: exp(exp(x)) on (0, 25) has the upper end
    # exp(7.2e10), an integer of 13 GB
    x = Symbol('x')
    started = clock()
    assert range_on_box(exp(exp(x)), {x: (Integer(0), Integer(25))}) is None
    assert range_on_box(exp(x), {x: (Integer(0), Integer(1))}) is not None
    assert clock() - started < 30
