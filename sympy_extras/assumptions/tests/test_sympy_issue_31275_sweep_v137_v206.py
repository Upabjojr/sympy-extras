"""Regression test for the finding V193 of sympy/sympy#31275 on the native
interval arithmetic: the enclosure of a power with a fractional exponent on
an interval which contains zero."""
from __future__ import annotations

from sympy_extras.assumptions.intervals import evaluate
from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.functions import Abs

x = Symbol('x')


def test_fractional_power_of_an_interval_around_zero() -> None:
    # sympy/sympy#31275 V193
    # SymPy's plotting interval(-8, 64)**(2.0/3) is [4, 16], which misses
    # the value 0 at x = 0. Here x**(2/3) is not real for x < 0: no
    # enclosure; |x|**(2/3) and (x**2)**(1/3) are enclosed by [0, 16]
    for lower in (-8, -1):
        box = {x: (Integer(lower), Integer(64))}
        assert evaluate(x**Rational(2, 3), box) is None
        for e in (Abs(x)**Rational(2, 3), (x**2)**Rational(1, 3)):
            found = evaluate(e, box)
            assert found is not None
            assert found.a <= 0 and 16 <= found.b < 16.001
    positive = evaluate(x**Rational(2, 3), {x: (Integer(8), Integer(64))})
    assert positive is not None and 3.999 < positive.a <= 4 and 16 <= positive.b < 16.001
