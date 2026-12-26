"""Regression tests of SymPy's recent issues on order terms and limits
(opened since 2026-06, group B of the 2026-12 audit)."""
from __future__ import annotations

from sympy_extras.core import Integer, S, Symbol, oo
from sympy_extras.core.limits import limit
from sympy_extras.core.logic import true
from sympy_extras.core.order import Order, order
from sympy_extras.core.relational import ne
from sympy_extras.functions import exp, log
from sympy_extras.functions.elementary.piecewise import Piecewise

n = Symbol('n', positive=True, integer=True)
x, a = Symbol('x'), Symbol('a')


def _order(e: object) -> Order:
    assert isinstance(e, Order)
    return e


def test_sympy_31925_order_of_a_cancelling_sum() -> None:
    # O(exp(1/n) - 1, (n, oo)) was O(1, (n, oo)) (the orders of the two
    # terms, the cancellation lost), O(2*exp(1/n) - 2) was O(1/n): both
    # are O(1/n), which does not contain 1
    h = exp(1/n) - 1
    bound = _order(order(1/n, (n, oo)))
    for e in (h, 2*h):
        assert order(e, (n, oo)) == bound
        assert _order(order(e, (n, oo))).contains(S.One) is False
        assert bound.contains(e) is True
    assert order(exp(x) - 1) == order(x)
    assert order(2*exp(x) - 2) == order(x)


def test_sympy_31923_order_with_an_exponent_depending_on_the_variable() -> None:
    # n**(2 + 1/n) was not in O(n**2, (n, oo)) (the exponents compared as
    # numbers), although n**(1/n) -> 1
    bound = _order(order(n**2, (n, oo)))
    assert bound.contains(n**(2 + 1/n)) is True
    assert bound.contains(order(n**(2 + 1/n), (n, oo))) is True
    assert bound.contains(n**(2 + 1/log(n + 1))) is True
    # fixed exponents keep the shortcut
    assert bound.contains(n**3) is False
    assert bound.contains(n) is True


def test_sympy_30249_limit_of_a_piecewise_with_a_parameter_condition() -> None:
    # limit(Piecewise((0, Ne(a, 0)), (x, True)), x, a) was a, which is
    # wrong for a != 0 (the condition free of x was skipped as false)
    p = Piecewise((S.Zero, ne(a, 0)), (x, true))
    for direction in ('+', '-'):
        value = limit(p, x, a, direction)
        for v in (Integer(-2), Integer(0), Integer(3)):
            assert value.subs(a, v) == 0
    value = limit(p, x, Integer(1))
    assert value.subs(a, Integer(2)) == 0 and value.subs(a, Integer(0)) == 1


def test_sympy_31933_order_of_unbounded_factors() -> None:
    # SymPy's O(1, (x, oo)) contains tan(x) and 1/(1 + floor(sqrt(n)) -
    # sqrt(n)), both unbounded: here tan(x) is kept and undecided, and the
    # second raises NotImplementedError (the mrv of an AccumBounds)
    from sympy.testing.pytest import raises
    from sympy_extras.functions import floor, sin, sqrt, tan
    bound = _order(order(S.One, (x, oo)))
    assert bound.contains(tan(x)) is not True
    assert order(tan(x), (x, oo)) != bound
    raises(NotImplementedError, lambda: _order(order(S.One, (n, oo))).contains(1/(1 + floor(sqrt(n)) - sqrt(n))))
    assert _order(order(exp(x)*sin(x), (x, oo))).contains(exp(x)) is not True
