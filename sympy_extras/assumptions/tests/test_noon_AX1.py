"""Regression tests of the noon round, task AX1: answers of ``ask`` found by
the randomised cross-check of the assumptions against numerical values at
sample points; each value is checked with mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.assumptions.ask import ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core import I, Symbol
from sympy_extras.functions import log
from sympy_extras.sets import Reals


def test_relation_with_a_side_which_stays_not_real() -> None:
    x = Symbol('x')
    # log(x) + I > 0 over the reals raised NonRealComparison out of ask (the polynomial bounds put a real
    # variable for log(x) and compared t + I with 0); log(x) + I is not real at any real x, of either sign
    for u in (2, -2, mpmath.mpf(1) / 3, -mpmath.mpf(1) / 3):
        assert abs(mpmath.im(mpmath.log(u) + 1j)) >= 1
    # nor at a complex point where log(x) + I is real: x = exp(-I) puts it on the real line, outside the domain
    assert abs(mpmath.im(mpmath.log(mpmath.exp(-1j)) + 1j)) < 1e-15
    assert ask(log(x) + I > 0, element(x, Reals)) is None
    assert ask(log(x) + I < 1, x < 0) is None
    assert ask(log(x) + 2*I >= 0, element(x, Reals)) is None
    # a positive x: log(x) is real and the relation between a real and a non-real side does not hold
    assert ask(log(x) + I > 0, x > 0) is False
