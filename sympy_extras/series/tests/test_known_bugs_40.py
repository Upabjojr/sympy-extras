"""Regression tests of known bugs fixed beside batch 40: the cases of
``limit(..., cases=True)`` at the zeros of a side of a quotient free of
the variable (``acot(a*x)`` at ``oo`` is ``acot(a/t)`` with ``t = 1/x``;
it is ``0``, and ``pi/2`` at ``a = 0``, which had no case)."""
from __future__ import annotations

from sympy_extras.core import Symbol, oo, pi
from sympy_extras.core.limits import limit
from sympy_extras.core.relational import Eq
from sympy_extras.functions import acot
from sympy_extras.functions.elementary.piecewise import Piecewise

a, x = Symbol('a'), Symbol('x')


def test_case_at_a_vanishing_constant_numerator() -> None:
    assert limit(acot(a*x), x, oo, cases=True) == Piecewise((pi/2, Eq(a, 0)), (0, True))
    assert limit(acot(a*x), x, -oo, cases=True) == Piecewise((pi/2, Eq(a, 0)), (0, True))
