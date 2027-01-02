"""Batch 40, task B40I: the signs of products and quotients of parameters in
limits with ``cases=True`` (``atan(a*b*x)`` and ``atan(x/(a - 1))`` at
``oo`` raised ``UnknownSignError``).

Every value is checked with mpmath on the way to the point.
"""
from __future__ import annotations

from sympy_extras.core import Integer, Rational, Symbol, nan, oo, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.relational import eq
from sympy_extras.functions import Piecewise, atan, exp, sign, tanh

x = Symbol('x')
a, b = Symbol('a', real=True), Symbol('b', real=True)


def _complex(e: Expr) -> complex:
    found = numeric_value(e, 120)
    assert found is not None, e
    return complex(found)


def _pieces_checked(found: Expr, e: Expr, points: list[dict[Symbol, Expr]], at: Expr) -> None:
    """The value of ``found`` at each point of the parameters against ``e``
    at ``x = at``."""
    for point in points:
        value = _complex(found.subs(point))
        near = _complex(e.subs(point).subs(x, at))
        assert abs(value - near) < 1e-6, (point, value, near)


def test_signs_of_products_and_quotients() -> None:
    points: list[dict[Symbol, Expr]] = [{a: Rational(3, 2), b: Rational(2, 3)}, {a: Rational(-3, 2), b: Rational(2, 3)},
                                        {a: Rational(3, 2), b: Rational(-5, 2)}, {a: Rational(-1, 2), b: Rational(-5, 2)},
                                        {a: Integer(0), b: Rational(5, 2)}, {a: Rational(1, 2), b: Integer(0)}]
    found = limit(atan(a*b*x), x, oo, cases=True)
    assert isinstance(found, Piecewise)
    _pieces_checked(found, atan(a*b*x), points, Integer(10)**12)
    found = limit(atan(a*b*x), x, -oo, cases=True)
    _pieces_checked(found, atan(a*b*x), points, -Integer(10)**12)
    found = limit(tanh(a*b*x), x, oo, cases=True)
    _pieces_checked(found, tanh(a*b*x), points, Integer(10)**6)
    exponential = limit(exp(a*b*x), x, oo, cases=True)
    assert exponential.subs({a: 2, b: 3}) == oo and exponential.subs({a: -2, b: 3}) == 0
    assert exponential.subs({a: 0, b: 3}) == 1 and exponential.subs({a: -2, b: -3}) == oo
    # a quotient: the sign of 1/(a - 1) is that of a - 1; at a = 1, where
    # x/(a - 1) is not defined, the case stays (nan, or the limit
    # unevaluated, as at the poles of gamma in test_limits_native.py)
    assert limit(atan(x/(a - 1)), x, oo, cases=True) == Piecewise((nan, eq(a, 1)), (pi*sign(a - 1)/2, True))
    for e, above, below in ((exp(x/(a - 1)), oo, Integer(0)), (tanh(x/(a - 1)), Integer(1), Integer(-1))):
        found = limit(e, x, oo, cases=True)
        assert isinstance(found, Piecewise), (e, found)
        assert [pair.cond for pair in found.args] == [a > 1, eq(a, 1), a < 1], (e, found)
        assert found.args[0].expr == above and found.args[2].expr == below, (e, found)
        assert isinstance(found.args[1].expr, Limit), (e, found)
