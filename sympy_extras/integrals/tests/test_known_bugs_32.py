"""Regression tests of the known bugs of batch 32 in the integrals: the
integral of a series with an order term (sympy/sympy#32055 LO5). The
order of the integrated remainder is checked with mpmath: for a remainder
``r`` of the given order, the integral of ``r`` from the point is bounded
by a constant times the integrated order."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, O, Symbol, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.core.order import Order
from sympy_extras.functions import atan, cos, sin
from sympy_extras.integrals.indefinite import indefinite_integral, order_integral
from sympy_extras.integrals.integral import Integral

x = Symbol('x')


def _order_part(e: Expr) -> Expr:
    found = [t for t in e.args if isinstance(t, Order)] if not isinstance(e, Order) else [e]
    assert len(found) == 1, e
    return found[0]


def test_order_term_at_infinity() -> None:
    # integrate(1/x + O(x**-3, (x, oo)), x) stayed unevaluated (SymPy:
    # O(x**(-2)) at 0, which absorbed log(x))
    found = (1/x + O(x**-3, (x, oo))).integrate(x)
    assert found == indefinite_integral(1/x + O(x**-3, (x, oo)), x)
    assert _order_part(found) == O(x**-2, (x, oo))
    assert found.removeO().diff(x) == 1/x
    # the claim behind it: r(t) = 1/(t**3 + 1) is O(t**-3) at oo, and
    # int_x^oo r <= x**-2/2
    for v in (10, 100, 1000):
        tail = mpmath.quad(lambda t: 1/(t**3 + 1), [v, mpmath.inf])
        assert tail*v**2 <= 0.5
    series = atan(x).series(x, oo, 4)
    integrated = series.integrate(x)
    assert _order_part(integrated) == O(x**-3, (x, oo))
    assert (integrated.removeO().diff(x) - series.removeO()).expand() == 0


def test_order_term_at_zero() -> None:
    # the order term at 0 stayed unevaluated too: Integral(x - x**3/6 + O(x**4), x)
    found = sin(x).series(x, 0, 4).integrate(x)
    assert found == x**2/2 - x**4/24 + O(x**5)
    assert O(x**2).integrate(x) == O(x**3)
    assert (2 + O(x)).integrate(x) == 2*x + O(x**2)
    # int_0^x t**4*cos(t) <= x**5/5
    for v in (mpmath.mpf('0.1'), mpmath.mpf('0.01')):
        assert abs(mpmath.quad(lambda t: t**4*mpmath.cos(t), [0, v])) <= v**5/5


def test_order_terms_left_unevaluated() -> None:
    # where the integral of the remainder diverges at the point, or at
    # another point: unevaluated, not a wrong order
    for o in (O(1/x, (x, oo)), O(Integer(1), (x, oo)), O(x**-2), O(1/x)):
        assert order_integral(o, x) is None
        assert isinstance(o.integrate(x), Integral)
    series = cos(x).series(x, pi, 3)
    assert isinstance(series.integrate(x), Integral)
