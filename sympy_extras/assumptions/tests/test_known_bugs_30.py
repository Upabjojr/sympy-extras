"""Regression tests of the known bugs, batch 30, in the limits under
assumptions: the limits at a symbolic point, whose parameters the
expression shares."""
from __future__ import annotations

from sympy_extras.core import Symbol, oo, pi
from sympy_extras.core.limits import Limit
from sympy_extras.functions import atan, exp, sin
from sympy_extras.assumptions.limits import limit

x, b = Symbol('x'), Symbol('b')
c = Symbol('c', positive=True)


def test_limits_at_a_symbolic_point() -> None:
    # the parameters of the expression were replaced by dummies carrying
    # their assumptions and those of the point were not: the limit of 1/(x -
    # c) at c from above under c < 1 was zoo, that of atan(1/(x - b)) at b
    # AccumBounds(-pi/2, pi/2), that of exp(1/(x - b)) at b from below nan,
    # that of x*atan(1/(x - c)) at c from below an expression in x
    assert limit(1/(x - c), x, c, '+', assumptions=[c < 1]) == oo
    assert limit(1/(x - b), x, b, '-', assumptions=[b < 1]) == -oo
    assert limit(atan(1/(x - b)), x, b, '+') == pi/2
    assert limit(exp(1/(x - b)), x, b, '-', assumptions=[b > 0]) == 0
    assert limit(x*atan(1/(x - c)), x, c, '-', assumptions=[c < 1]) == -pi*c/2
    assert limit(sin(x - b)/(x - b), x, b) == 1
    # (an unevaluated limit stays at the point)
    unknown = limit(x**b*sin(1/(x - b)), x, b, assumptions=[b > 0])
    assert not isinstance(unknown, Limit) or unknown.point == b
