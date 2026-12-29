"""Known bugs, batch 33: the numerical value of a sum."""

from __future__ import annotations

import mpmath

from sympy_extras.core import Float, Integer, N, Rational, Symbol, oo
from sympy_extras.core._precision import working_digits
from sympy_extras.concrete._evalf import _euler_maclaurin_value, evalf_sum
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions import factorial

k = Symbol('k', integer=True)


def test_sum_with_a_closed_form_is_evaluated_from_it() -> None:
    # Sum((k - 1)/2**k, (k, 0, oo)).evalf() was -6.70016296167952e-23 (and -4.85e-38 to 30 digits), noise of
    # Euler-Maclaurin's summation printed as digits; the sum is 0 (sympy/sympy#32058 SC1)
    s = Sum((k - 1)/2**k, (k, 0, oo))
    assert s.doit() == 0
    for value in (s.evalf(), N(s, 30), s.evalf(50)):
        assert isinstance(value, Float) and value.is_zero is True
    assert float((s + 1).evalf()) == 1.0
    # the other sums of SC1, from their closed forms, against mpmath's sums
    with working_digits(40):
        sums = [((k**2 - 1)/factorial(k), 0, +mpmath.e), ((k - 3)*(k + 2)*Rational(2, 3)**k, 2, mpmath.mpf(16)),
                ((k - 5)/k**3, 1, mpmath.zeta(2) - 5*mpmath.zeta(3))]
    for f, a, expected in sums:
        value = Sum(f, (k, a, oo)).evalf(30)
        assert isinstance(value, Float)
        with working_digits(40):
            assert abs(mpmath.mpf(str(value)) - expected) < mpmath.mpf(10)**-25


def test_euler_maclaurin_value_has_no_digit_below_its_error() -> None:
    # the summation itself: a value below its error at every precision is 0 (it was the rounding noise of the
    # method, -6.0e-20 at 63 bits, -6.2e-39 at 126)
    for prec in (53, 63, 100):
        value = _euler_maclaurin_value((k - 1)/2**k, k, Integer(0), oo, prec)
        assert value == 0
    # a sum inside an expression is summed, not taken from its closed form: 0 as well
    s = Sum((k - 1)/2**k, (k, 0, oo))
    assert (2*s).evalf().is_zero is True
    assert evalf_sum((k - 1)/2**k, k, Integer(0), oo, 53) == 0


def test_euler_maclaurin_value_of_a_small_sum_keeps_its_digits() -> None:
    # a small nonzero sum is summed again with the bits it lacks: its value, not 0
    tiny = Rational(1, 10**25)
    f = (k - 1)/2**k + tiny/2**k
    value = _euler_maclaurin_value(f, k, Integer(0), oo, 53)
    assert value is not None
    expected = 2*mpmath.mpf(10)**-25
    assert abs(value - expected) < expected*mpmath.mpf(10)**-14
    # and a sum of size 1 is as before
    value = _euler_maclaurin_value(1/(k**2 + 1), k, Integer(0), oo, 53)
    assert value is not None
    expected = (1 + mpmath.pi*mpmath.coth(mpmath.pi))/2
    assert abs(value - expected) < mpmath.mpf(10)**-14
