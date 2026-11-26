"""Regression test for the finding V304 of sympy/sympy#31275 (a test of
SymPy without an assertion) on the native ``limit``."""
from __future__ import annotations

from sympy_extras.core import Integer, Symbol, oo
from sympy_extras.core.limits import limit
from sympy_extras.functions import exp, gamma

n = Symbol('n')


def test_limit_of_the_root_of_the_factorial_over_n() -> None:
    # sympy/sympy#31275 V304
    # Stirling: (n!)**(1/n)/n -> 1/e
    assert limit(1/n*gamma(n + 1)**(1/n), n, oo) == exp(Integer(-1))
