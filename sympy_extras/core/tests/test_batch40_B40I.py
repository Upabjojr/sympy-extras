"""Batch 40, task B40I: limits left by the gaps round.

* ``x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1)`` at ``oo`` is ``0``
  (``erfc(z) ~ exp(-z**2)/(z*sqrt(pi))`` and ``Re(z**2) = sqrt(2)*x**2 >
  x**2``); the numerical check of the limits of special functions at
  infinity saw rounding noise (``erf(z) - 1`` is ``1 - 1`` at 160 bits) and
  refused it, and for a plain ``x`` Gruntz's algorithm asked for the sign
  of the number ``1 - 2*exp(I*pi/4)``;
* (the leading term of ``acot`` and the signs of products of parameters
  with ``cases=True``: ``functions/elementary/tests`` and
  ``assumptions/tests``, files ``test_batch40_B40I.py``);
* ``x**sin(x) + x`` and ``x**sin(x) - x**2`` by a squeeze of the power.

Every value is checked with mpmath on the way to the point.
"""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Integer, Symbol, oo, pi
from sympy_extras.core.limits import Limit, _values_are_noise, limit
from sympy_extras.functions import erf, erfc, exp, sin, sqrt

x = Symbol('x')
xp = Symbol('x', positive=True)


def test_erf_minus_one_at_infinity() -> None:
    for v in (x, xp):
        e = v*exp(v**2)*(erf(sqrt(2)*v*exp(I*pi/8)) - 1)
        assert limit(e, v, oo) == 0
        assert limit(-v*exp(v**2)*erfc(sqrt(2)*v*exp(I*pi/8)), v, oo) == 0
    # the values, by the reflection erf(z) - 1 = -erfc(z) (mpmath's erfc
    # keeps its relative precision there)
    mpmath.mp.dps = 30
    sizes = [abs(t*mpmath.exp(t**2)*mpmath.erfc(mpmath.sqrt(2)*t*mpmath.exp(1j*mpmath.pi/8))) for t in (5, 10, 20)]
    assert sizes[0] > sizes[1] > sizes[2] and sizes[2] < 1e-30
    # erf(x*exp(I*pi/5)) - 1 grows like exp(x**2*(1 - cos(2*pi/5))) times a turning phase: no limit
    assert isinstance(limit(x*exp(x**2)*(erf(x*exp(I*pi/5)) - 1), x, oo), Limit)


def test_noise_is_seen() -> None:
    assert _values_are_noise(x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1), x, oo, '-')
    assert not _values_are_noise(x*exp(-x), x, oo, '-')
    assert not _values_are_noise(erf(1/x), x, Integer(0), '+')


def test_oscillating_power_squeezed() -> None:
    # x**sin(x) lies between 1/x and x (x > 1): x**sin(x) + x >= x + 1/x
    assert limit(x**sin(x) + x, x, oo) == oo
    assert limit(-x**sin(x) - x, x, oo) == -oo
    # |x**sin(x)| <= |x| beside x**2, at -oo too, where the power is complex
    assert limit(x**sin(x) - x**2, x, oo) == -oo
    assert limit(x**sin(x) - x**2, x, -oo) == -oo
    assert limit(2*x**sin(x) + x**2, x, oo) == oo
    # the values accumulate on [-oo, 0], [0, oo], [1, oo]: no limit
    assert isinstance(limit(x**sin(x) - x, x, oo), Limit)
    assert isinstance(limit(x - x**sin(x), x, oo), Limit)
    assert isinstance(limit(x**(sin(x)/2) + 1, x, oo), Limit)
    assert isinstance(limit(x**sin(x) + x, x, -oo), Limit)
    # the values on the way: at sin(x) = -1 and 1
    mpmath.mp.dps = 30
    for k in (10**3, 10**6):
        low = mpmath.mpf(3)*mpmath.pi/2 + 2*k*mpmath.pi
        high = mpmath.pi/2 + 2*k*mpmath.pi
        assert low**mpmath.sin(low) + low > low - 1 and high**mpmath.sin(high) - high**2 < -high
        minus = -low
        assert mpmath.re(mpmath.power(minus, mpmath.sin(minus)) - minus**2) < -low**2/2
