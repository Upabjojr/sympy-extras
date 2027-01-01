"""Regression tests of the exponential found with sympy/sympy#32180, group A."""
from __future__ import annotations

from sympy_extras.core import Integer, Symbol
from sympy_extras.functions import exp
from sympy_extras.simplify.radsimp import radsimp
from sympy_extras.simplify.simplify import simplify


def test_noncommutative_exponential_is_no_denominator() -> None:
    # sympy/sympy#32180 ST5 and ST2: exp(-a).as_numer_denom() was (1, exp(a)) for a noncommutative a, so
    # exp(-a)*b was b/exp(a), which normal, radsimp and simplify put back as b*exp(-a): another matrix
    # when a and b do not commute (SymPy returns (exp(-a), 1))
    a, b = Symbol('a', commutative=False), Symbol('b', commutative=False)
    assert exp(-a).as_numer_denom() == (exp(-a), Integer(1))
    e = exp(-a)*b
    assert e.normal() == e and radsimp(e) == e and simplify(e) == e
    assert ((b + exp(-a))*b).normal() == (b + exp(-a))*b
    # a commutative exponential keeps its denominator
    x = Symbol('x')
    assert exp(-x).as_numer_denom() == (Integer(1), exp(x))
