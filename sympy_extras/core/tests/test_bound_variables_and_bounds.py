"""Limits with a variable bound in a node, and the series of the rounding
functions at infinity."""
from __future__ import annotations

import pytest

from sympy_extras.core import Derivative, Function, Integer, Subs, Symbol, oo
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.functions import ceiling, floor, sign


def test_limit_with_a_derivative_at_a_point() -> None:
    # the direction at infinity was changed twice: -oo*sign(...)
    f = Function('f')
    for x in (Symbol('x'), Symbol('X', positive=True)):
        s = Subs(Derivative(f(x), x), x, 0)
        assert (s*x).limit(x, oo) == (s*x + 1).limit(x, oo) == (s*x**2).limit(x, oo) == oo*sign(s)
        assert (s*x).limit(x, -oo) == -oo*sign(s)
        assert (1 + s/x).limit(x, oo) == 1
        # x bound in the node was replaced by exp(x): TypeError
        assert (s*x).limit(x, 0) == 0
        assert (s/x).limit(x, 0) == oo*sign(s)


def test_series_of_the_rounding_functions_at_infinity() -> None:
    # ValueError: Only real AccumulationBounds are supported
    x, r, p = Symbol('x'), Symbol('r', real=True), Symbol('p', positive=True)
    up, down = AccumBounds(Integer(0), Integer(1)), AccumBounds(Integer(-1), Integer(0))
    assert ceiling(x).aseries(x, n=4) == ceiling(x).series(x, oo, 4) == x + up
    assert floor(x).aseries(x, n=4) == floor(x).series(x, oo, 4) == x + down
    assert ceiling(r).aseries(r, n=4) == AccumBounds(r, r + 1)
    # (r + up is one interval; 1/r, with which the series is found, is not known to be real)
    assert str(ceiling(r).series(r, oo, 4)) == 'r + AccumBounds(0, 1)'
    assert ceiling(p).series(p, oo, 4) == AccumBounds(p, p + 1)
    assert str((2*ceiling(x) + 1/x).series(x, oo, 3)) == '1/x + AccumBounds(0, 2) + 2*x + O(x**(-3), (x, oo))'
    assert str((2*floor(p) + 1/p).series(p, oo, 3)) == '1/p + AccumBounds(2*p - 2, 2*p) + O(p**(-3), (p, oo))'


@pytest.mark.parametrize("rounding", [floor, ceiling])
def test_rounding_of_an_infinite_value(rounding: type) -> None:
    from sympy_extras.functions import elliptic_f
    e = elliptic_f(2, 1)
    assert str(rounding(e)) == '%s(elliptic_f(2, 1))' % rounding.__name__
    assert rounding(e).evalf() == rounding(e)


def test_ratsimp_with_an_infinity() -> None:
    # zoo - zoo is nan, not 0: the division of the numerator did not end
    from sympy_extras.core import Rational, zoo
    from sympy_extras.simplify.ratsimp import ratsimp
    x = Symbol('x')
    assert ratsimp(-x/15 + zoo*(2 - 2*x) + Rational(2, 5)).has(zoo)
    assert ratsimp((x**2 + 1)/(x - 1) + 1/x) == x + 1 + (3*x - 1)/(x**2 - x)
