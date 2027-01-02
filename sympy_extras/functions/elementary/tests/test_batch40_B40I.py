"""Batch 40, task B40I: the leading term of ``acot`` at an argument going to
``zoo`` (``acot(zoo/a)`` was the limit of ``acot(1/(a*x))`` at ``0+``).

Every value is checked with mpmath on the way to the point.
"""
from __future__ import annotations

from sympy_extras.core import I, Rational, Symbol, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.functions import acot

x = Symbol('x')
a, b = Symbol('a', real=True), Symbol('b', real=True)


def _complex(e: Expr) -> complex:
    found = numeric_value(e, 120)
    assert found is not None, e
    return complex(found)


def test_acot_of_an_infinite_argument() -> None:
    # acot(w) -> 0 as |w| -> oo in every direction; acot(zoo/a) was given
    A = Symbol('a')
    assert limit(acot(1/(a*x)), x, 0, '+') == 0
    assert limit(acot(1/(A*x)), x, 0, '+') == 0
    assert limit(acot(a/x), x, 0, '+') == 0
    assert limit(acot(x/(a - 1)), x, oo) == 0
    for value in (Rational(3, 2), Rational(-2, 3), 1 + I):
        for small in (Rational(1, 10**6), Rational(1, 10**9)):
            assert abs(_complex(acot(1/(value*small)))) < 10*abs(_complex(value*small))
