"""Regression tests of SymPy's "Wrong Result" issues which the core shared
(group A of the sweep: assumptions, core, noncommutative, Piecewise)."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.core import Derivative, Eq, Function, Subs, Integer, Ne, Q, Rational, Symbol, ask, nan, pi
from sympy_extras.functions import cos, exp, sin
from sympy_extras.functions.elementary.piecewise import Piecewise

x, y = Symbol('x'), Symbol('y')


def test_inconsistent_facts_of_other_subjects_raise() -> None:
    # sympy/sympy#25349: the facts about y were not checked, because y is not
    # in the proposition, and the answer was True
    with pytest.raises(ValueError):
        ask(Q.positive(x), Q.positive(x) & Q.positive(y) & Q.zero(y))
    with pytest.raises(ValueError):
        ask(Q.positive(x), Q.positive(x) & Q.positive(y) & ~Q.positive(y))
    assert ask(Q.positive(x), Q.positive(x) & Q.positive(y)) is True
    # a contradiction in one case of a disjunction only drops that case
    assert ask(Q.nonzero(x), (Q.positive(x) & Q.zero(y) & Q.positive(y)) | Q.negative(x)) is True


def test_infinite_symbol_minus_itself_is_nan() -> None:
    # sympy/sympy#27881: x - x was 0 for an infinite x, while oo - oo is nan
    xi = Symbol('x', infinite=True)
    p = Symbol('p', extended_positive=True, finite=False)
    assert xi - xi is nan
    assert 2*xi - xi is nan  # 2*oo - oo
    assert p + 1 - p is nan
    # a symbol without assumptions is generic (finite)
    assert x - x == 0 and x*xi - x*xi == 0
    assert (xi + xi) == 2*xi


def test_power_with_extended_real_exponent_may_be_nan() -> None:
    # sympy/sympy#30619: a**b was extended real (and nonnegative) for a
    # positive a and an extended real b, but 1**oo is nan
    a = Symbol('a', positive=True)
    b = Symbol('b', extended_real=True)
    r = Symbol('r', real=True)
    assert (a**b).is_extended_real is None
    assert (a**b).is_extended_nonnegative is None
    assert (Integer(1)**b).subs(b, Integer(1)) == 1
    assert (a**r).is_positive is True and (a**r).is_extended_real is True
    assert (2**b).is_extended_real is True and (pi**b).is_extended_nonnegative is True
    assert ask(Q.extended_real(x**y), Q.positive(x) & Q.extended_real(y)) is None


def test_is_polynomial_in_a_function() -> None:
    # sympy/sympy#20583: exp(f(x)) was a polynomial in f(x) and in x + 1
    f = Function('f')
    assert exp(f(x)).is_polynomial(f(x)) is False
    assert exp(f(x)).is_polynomial(x + 1) is False
    assert (1 + f(x)).is_polynomial(f(x)) is True
    assert (f(x)**2 + y).is_polynomial(f(x)) is True
    assert ((x + 1)**3).is_polynomial(x + 1) is True
    assert (x**2 + y).is_polynomial(x) is True and sin(y).is_polynomial(x) is True


def _sinc_derivative(n: int) -> float:
    """The n-th derivative of sin(x)/x at 0, by mpmath's numerical
    differentiation of its sinc."""
    with mpmath.workdps(30):
        return float(mpmath.diff(mpmath.sinc, 0, n))


def test_piecewise_derivative_at_an_isolated_point() -> None:
    # sympy/sympy#11402: the branch of sinc at x = 0 was differentiated as
    # the constant 1, which gave 0 for the second derivative at 0 (-1/3)
    pw = Piecewise((sin(x)/x, Ne(x, 0)), (1, True))
    for n in (1, 2, 3, 4):
        at_zero = pw.diff(*([x]*n)).subs(x, 0)
        assert abs(float(at_zero) - _sinc_derivative(n)) < 1e-9, n
    assert pw.diff(x, x).subs(x, 0) == Rational(-1, 3)
    # the point first
    assert Piecewise((1, Eq(x, 0)), (sin(x)/x, True)).diff(x, x).subs(x, 0) == Rational(-1, 3)
    # the point between two branches: the whole derivative was left
    # unevaluated by the first version of the fix
    f = Piecewise((sin(x)/x, x < 0), (1, Eq(x, 0)), (sin(x)/x, True))
    first = f.diff(x)
    assert isinstance(first, Piecewise)
    assert first == Piecewise((cos(x)/x - sin(x)/x**2, x < 0), (0, Eq(x, 0)), (cos(x)/x - sin(x)/x**2, True))
    for n in (1, 2, 3, 4):
        derivative = f.diff(*([x]*n))
        assert isinstance(derivative, Piecewise), n
        assert abs(float(derivative.subs(x, 0)) - _sinc_derivative(n)) < 1e-9, n
    assert f.diff(x, x).subs(x, 0) == Rational(-1, 3)
    # a corner: no derivative at the point
    assert Piecewise((-x, x < 0), (0, Eq(x, 0)), (x, True)).diff(x).subs(x, 0) is nan
    # a limit which is not found leaves the value at the point alone unevaluated
    g = Function('g')
    unknown = Piecewise((g(x), Ne(x, 0)), (1, True)).diff(x)
    assert isinstance(unknown, Piecewise) and isinstance(unknown.args[1].args[0], Subs)
    assert unknown.subs(x, 1) == Derivative(g(x), x).subs(x, 1)
    # a jump at the point: no derivative there
    assert Piecewise((x**2, Ne(x, 0)), (1, True)).diff(x).subs(x, 0) is nan
    assert Piecewise((x**2, Ne(x, 0)), (0, True)).diff(x).subs(x, 0) == 0
    # a condition on a parameter, or an interval, is differentiated as before
    m = Symbol('m')
    assert Piecewise((x**2, Eq(m, 0)), (x, True)).diff(x) == Piecewise((2*x, Eq(m, 0)), (1, True))
    assert Piecewise((x, x < 0), (x**2, True)).diff(x) == Piecewise((1, x < 0), (2*x, True))
