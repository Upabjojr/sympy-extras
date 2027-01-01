"""Regression tests of the core found with sympy/sympy#32180, group A."""
from __future__ import annotations

from sympy_extras.core import Symbol
from sympy_extras.core.function import expand, expand_power_exp
from sympy_extras.functions import exp


def test_exp_of_noncommuting_terms_is_not_split() -> None:
    # sympy/sympy#32180 ST2 (reached through TR0 of fu): expand wrote exp(a + b) as exp(a)*exp(b) for
    # noncommutative a and b, false for matrices which do not commute (SymPy checks the commutativity)
    a, b = Symbol('a', commutative=False), Symbol('b', commutative=False)
    x, y = Symbol('x'), Symbol('y')
    assert expand(exp(a + b)) == exp(a + b) and expand_power_exp(exp(a + b)) == exp(a + b)
    assert expand(exp(x + y)) == exp(x)*exp(y)
    # a commutative term with one noncommutative one: SymPy keeps them too (the sum is noncommutative)
    assert expand(exp(x + a)) == exp(x + a)
