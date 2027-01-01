"""Gaps round, task LO: limits of ``atan`` of an argument which goes to
infinity by the sign of a real parameter (``core/limits.py``,
``core/gruntz.py``), and of powers with an oscillating exponent.

The leading term of ``atan(a*x)`` at ``oo`` is written with logarithms,
``I*log(-I*a)/2 - I*log(I*a)/2``: right for every real ``a`` but not
recognised as ``pi/2`` or ``-pi/2``, so that the limit of ``x*(atan(a*x) -
pi/2)`` was ``oo*sign(I*log(-I*a)/2 - I*log(I*a)/2 - pi/2)``, wrong for
``a > 0`` (``-1/a``). Each value is checked with mpmath at increasing
points for parameters of both signs."""
from __future__ import annotations

from typing import Callable

import mpmath
import pytest

from sympy_extras.core import E, I, Rational, Symbol, nan, oo, pi
from sympy_extras.core.coreerrors import UnknownSignError
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.relational import eq
from sympy_extras.functions import atan, cos, exp, log, sign, sin
from sympy_extras.functions.elementary.piecewise import piecewise

x = Symbol('x')
a = Symbol('a', real=True)


#: a context of its own at 60 digits (the global precision of mpmath is not changed)
M = mpmath.MPContext()
M.dps = 60


def _tends(f: Callable[[mpmath.mpf], mpmath.mpf], value: float, tolerance: float = 1e-9) -> None:
    """``f(t)`` at t = 1e12, 1e24 within ``tolerance`` of ``value``."""
    for t in (M.mpf(10)**12, M.mpf(10)**24):
        assert abs(f(t) - value) < tolerance


def test_atan_of_a_parameter_times_the_variable_is_split_by_its_sign() -> None:
    # was I*log(-I*a)/2 - I*log(I*a)/2, with cases only Eq(a, 0)
    assert limit(atan(a*x), x, oo) == pi*sign(a)/2
    assert limit(atan(1/(a*x)), x, 0, '-') == -pi*sign(a)/2
    assert limit(atan(a*x), x, oo, cases=True) == piecewise((pi/2, a > 0), (0, eq(a, 0)), (-pi/2, a < 0))
    assert limit(atan(a*x), x, -oo, cases=True) == piecewise((-pi/2, a > 0), (0, eq(a, 0)), (pi/2, a < 0))
    assert limit(atan(a/x), x, 0, '+', cases=True) == piecewise((pi/2, a > 0), (0, eq(a, 0)), (-pi/2, a < 0))
    # (atan(x/a) is not defined at a = 0)
    assert limit(atan(x/a), x, oo, cases=True) == piecewise((nan, eq(a, 0)), (pi*sign(a)/2, True))
    assert limit(atan((a - 1)*x), x, oo, cases=True) == piecewise((pi/2, a > 1), (0, eq(a, 1)), (-pi/2, a < 1))
    for value in (0.5, -0.5, 3.0, -3.0):
        _tends(lambda t: M.atan(value*t), (1 if value > 0 else -1)*float(M.pi/2))


def test_the_term_after_the_limit_of_atan_is_not_lost() -> None:
    # the bug: oo*sign(I*log(-I*a)/2 - I*log(I*a)/2 - pi/2) for every a, whose sign is 0 for a > 0
    e = x*(atan(a*x) - pi/2)
    with pytest.raises(UnknownSignError):
        limit(e, x, oo)
    with pytest.raises(UnknownSignError):
        gruntz(e, x, oo)
    assert limit(e, x, oo, cases=True) == piecewise((-1/a, a > 0), (-oo, True))
    _tends(lambda t: t*(M.atan(2*t) - M.pi/2), -0.5)
    assert M.mpf(10)**12*(M.atan(-2*M.mpf(10)**12) - M.pi/2) < -10**12
    assert limit(exp(e), x, oo, cases=True) == piecewise((exp(-1/a), a > 0), (0, True))


def test_a_limit_which_is_the_same_for_both_signs_needs_no_case() -> None:
    # the value for a > 0 and for a < 0 is the same expression: it is the generic limit
    assert limit(atan(a*x) - atan(a*x + 1), x, oo) == 0
    assert limit(x*(atan(a*x) - atan(a*x + 1)), x, oo) == 0
    assert limit(x*(atan(a*x) - pi*sign(a)/2), x, oo) == -1/a
    assert limit(atan(a*x)**2, x, oo) == pi**2/4
    assert limit(atan(a*x)*sign(a), x, oo) == pi/2
    _tends(lambda t: t*(M.atan(2*t) - M.pi/2), -0.5)
    _tends(lambda t: t*(M.atan(-2*t) + M.pi/2), 0.5)
    _tends(lambda t: t*(M.atan(2*t) - M.atan(2*t + 1)), 0.0, 1e-6)


def test_atan_of_a_complex_parameter_keeps_its_logarithms() -> None:
    # a complex c: the value is the logarithmic form, right on every ray (checked at c = 1 + 2*I, 2*I, -3 - I)
    c = Symbol('c')
    found = limit(atan(c*x), x, oo)
    assert found == I*log(-I*c)/2 - I*log(I*c)/2
    for value in (1 + 2j, -1 + 2j, 2j, -2j, -3 - 1j):
        w = mpmath.mpc(value)
        expected = 1j*mpmath.log(-1j*w)/2 - 1j*mpmath.log(1j*w)/2
        assert abs(mpmath.atan(w*mpmath.mpf(10)**20) - expected) < 1e-15


def test_a_power_with_an_oscillating_exponent_in_a_sum_has_no_leading_term() -> None:
    # the order of x**sin(x) swings between 1/x and x, and the series code took it as bounded: the limit of
    # x**sin(x) - x at oo was -oo, where the value is 0 at every x = pi/2 + 2*k*pi (its accumulation points are
    # [-oo, 0]); x**(2*sin(x)) - x and x**sin(x) - x/2 were -oo too, and take every large positive value
    for e, at, wrong in ((x**sin(x) - x, oo, -oo), (x**(2*sin(x)) - x, oo, -oo), (x**cos(x) - x, oo, -oo),
                         (x**sin(x) - x/2, oo, -oo), ((x**sin(x) - x)/x, oo, -1),
                         ((1/x)**sin(1/x) - 1/x, 0, -oo)):
        found = limit(e, x, at)
        assert found != wrong and (isinstance(found, Limit) or isinstance(found, AccumBounds)), (e, found)
    for k in (10**6, 10**12):
        t = M.pi/2 + 2*k*M.pi
        assert abs(t**M.sin(t) - t) < 1e-30
        assert t**(2*M.sin(t)) - t > t and t**M.sin(t) - t/2 > t/3
    # what has an oscillation as its bounds is unchanged
    assert limit(x**sin(x), x, oo) == AccumBounds(0, oo)
    assert limit(x*log(sin(x) + 1), x, oo) == AccumBounds(-oo, oo)


def test_a_negative_base_to_an_oscillating_power_has_no_real_bounds() -> None:
    # x**sin(x) at -oo was AccumBounds(0, oo): the limit of log(x)*sin(x) lost I*pi*sin(x); at sin(x) = 1/2 the
    # value is I*sqrt(-x), and the values turn around 0 with a modulus from 0 to oo
    assert isinstance(limit(x**sin(x), x, -oo), Limit)
    t = -(7*M.pi/6 + 2*10**8*M.pi)
    value = M.power(t, M.sin(t))
    assert abs(value.real) < 1e-10 and value.imag > 10**4
    # a positive base is unchanged
    assert limit((-x)**sin(x), x, -oo) == AccumBounds(0, oo)
    assert limit((sin(x) + 1)**x, x, -oo) == AccumBounds(0, oo)


def test_a_logarithm_of_w_inside_an_exponent_is_no_constant() -> None:
    # found by LS: (x + 1)**(x + 1)/x**x is E*(x + 1/2) + O(1/x), and the limits were oo and -oo. In the last
    # step of Gruntz's algorithm an exponent held log((w + 1)/w), whose log(w) is -x there, and exp(x + 1 -
    # log(w + 1)/w), of the order of 1/w, was expanded as if x were a constant
    e1 = -x + (x + 1)**(x + 1)*exp(-1)/x**x
    e2 = ((x + 1)**(x + 1)*exp(-x - 1) - x**(x + 1)*exp(-x))*exp(x)/x**x
    for e in (e1, e2):
        assert gruntz(e, x, oo) == Rational(1, 2)
        assert limit(e, x, oo) == Rational(1, 2)
    # (it was oo too)
    assert limit((x + 1)**(x + 1)/x**x - E*x, x, oo) == E/2
    for k in (6, 12):
        t = M.mpf(10)**k
        assert abs(-t + (t + 1)**(t + 1)*M.exp(-1)/t**t - M.mpf(1)/2) < 10.0**(-k + 1)
        assert abs(((t + 1)**(t + 1)*M.exp(-t - 1) - t**(t + 1)*M.exp(-t))*M.exp(t)/t**t - M.mpf(1)/2) < 10.0**(-k + 1)
