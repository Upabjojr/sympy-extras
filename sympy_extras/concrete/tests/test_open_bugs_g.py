"""Regression tests of the open bugs of group G on sums (older SymPy bug
reports which were left unevaluated)."""
import cmath

from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.summations import summation
from sympy_extras.functions import exp


def test_double_sum_of_exponentials_sympy_5953() -> None:
    # summation(exp(-l1*i - l2*j), (j, 0, i), (i, 0, n)) left the outer sum unevaluated: the summation
    # methods found the sums of powers x**i but not of exponentials exp(-l1*i), and the inner sum was a
    # product with a Piecewise factor
    i, j, n, l1, l2 = (Symbol(s) for s in ('i', 'j', 'n', 'l1', 'l2'))
    value = summation(exp(-l1*i - l2*j), (j, 0, i), (i, 0, n))
    assert not value.has(Sum)
    for a, b in [(Rational(1, 3), Rational(1, 2)), (Integer(0), Rational(1, 2)), (Rational(1, 3), Integer(0)),
                 (Integer(0), Integer(0)), (Rational(1, 2), Rational(-1, 2)), (2*pi*I, Rational(1, 3)),
                 (Rational(1, 3), 2*pi*I), (1 + I, -2 + I/3), (2*pi*I, -2*pi*I), (Integer(1), Integer(-1))]:
        A, B = complex(numeric_value(a, 80) or 0), complex(numeric_value(b, 80) or 0)
        for m in range(5):
            got = numeric_value(value.subs({l1: a, l2: b, n: Integer(m)}), 80)
            expected = sum(cmath.exp(-A*p - B*q) for p in range(m + 1) for q in range(p + 1))
            assert got is not None and abs(complex(got) - expected) < 1e-9
    # (exp(-l1)**i: a power of an exponential)
    assert not summation((i + 1)*exp(-l1)**i, (i, 0, n)).has(Sum)
