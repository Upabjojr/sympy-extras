"""Tests of ``BoundedDummy``, the real dummy of an open interval of
rational ends, and of the facts which follow from the interval: the
signs of ``k*d + c``, of gamma between two of its poles and of zeta
between two of its real zeros.

The bug they come from: a parameter confined between two numbers (``0 <
a < 1``) could not be handed to the core's limits, whose symbols know
their sign and nothing of ``a - 1``; written ``a = 1 - q`` with a
positive dummy the other bound was lost, and the limits stayed
unevaluated."""
from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest

from sympy_extras.core import Dummy, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.assumptions import open_interval
from sympy_extras.core.coreerrors import UnknownSignError
from sympy_extras.core.limits import limit
from sympy_extras.core.symbol import BoundedDummy
from sympy_extras.functions import gamma, polylog, zeta

x = Symbol('x')


def test_signs_from_the_interval() -> None:
    d = BoundedDummy('d', Fraction(0), Fraction(1))
    assert d.is_real is True and d.is_positive is True and d.is_integer is False and d.is_zero is False
    assert (d - 1).is_negative is True and (1 - d).is_positive is True and (d - 1).is_zero is False
    assert (2*d - 3).is_negative is True and (d + 5).is_positive is True and (-3*d).is_negative is True
    assert (d - Rational(1, 2)).is_positive is None and (d - Rational(1, 2)).is_negative is None
    assert (2 - d).is_integer is False
    assert str(d) == '_d' and d != BoundedDummy('d', Fraction(0), Fraction(1)) and d == d
    e = BoundedDummy('e', Fraction(-5, 2), Fraction(3))
    assert e.is_real is True and e.is_positive is None and e.is_negative is None and e.is_integer is None
    assert (e + 3).is_positive is True and (e - 3).is_negative is True and (2*e + 5).is_positive is True
    n = BoundedDummy('n', Fraction(-3), Fraction(-2))
    assert n.is_negative is True and n.is_integer is False and (n + 2).is_negative is True
    # (an ordinary dummy says nothing of d - 1, and the name of the class is the one of Dummy in the printers)
    assert (Dummy('p', positive=True) - 1).is_negative is None
    with pytest.raises(ValueError):
        BoundedDummy('d', Fraction(1), Fraction(1))


def test_open_interval_of_affine_expressions() -> None:
    d = BoundedDummy('d', Fraction(1), Fraction(2))
    assert open_interval(d) == (1, 2) and open_interval(1 - d) == (-1, 0)
    assert open_interval(3*d/2) == (Fraction(3, 2), 3) and open_interval(-2*d + 7) == (3, 5)
    assert open_interval(x) is None and open_interval(d**2) is None and open_interval(d + x) is None
    assert open_interval(Integer(3)) is None


def test_gamma_between_two_poles() -> None:
    with mpmath.workdps(30):
        for low in range(-6, 0):
            d = BoundedDummy('d', Fraction(low), Fraction(low + 1))
            sign = mpmath.gamma(mpmath.mpf(low) + mpmath.mpf(1)/3) > 0
            assert gamma(d).is_positive is sign and gamma(d).is_negative is (not sign), low
            # the same through an affine argument: 1 - e for e in (1 - low - 1, 1 - low)
            e = BoundedDummy('e', Fraction(-low), Fraction(1 - low))
            assert gamma(1 - e).is_positive is sign and gamma(1 - e).is_negative is (not sign), low
    wide = BoundedDummy('w', Fraction(-2), Fraction(0))
    assert gamma(wide).is_positive is None and gamma(wide).is_negative is None
    assert gamma(BoundedDummy('p', Fraction(0), Fraction(1))).is_positive is True


def test_zeta_between_two_real_zeros() -> None:
    with mpmath.workdps(30):
        for low, high in ((0, 1), (-2, 0), (-2, 1), (-1, 1), (-4, -2), (-6, -4), (-8, -6), (-10, -8), (-4, -3)):
            d = BoundedDummy('d', Fraction(low), Fraction(high))
            for point in (mpmath.mpf(low) + mpmath.mpf(1)/1000, (mpmath.mpf(low) + high)/2,
                          mpmath.mpf(high) - mpmath.mpf(1)/1000):
                sign = mpmath.zeta(point) > 0
                assert zeta(d).is_positive is sign and zeta(d).is_negative is (not sign), (low, high, point)
    for low, high in ((-3, -1), (-5, -3), (0, 2), (-6, 0)):
        # (a zero or the pole inside: nothing is known)
        d = BoundedDummy('d', Fraction(low), Fraction(high))
        assert zeta(d).is_positive is None and zeta(d).is_negative is None, (low, high)
    assert zeta(BoundedDummy('d', Fraction(1), Fraction(2))).is_positive is True
    # (the Hurwitz zeta is another function)
    assert zeta(BoundedDummy('d', Fraction(0), Fraction(1)), x).is_negative is None


def test_limit_from_the_left_with_a_symbolic_exponent() -> None:
    # the leading term gamma(1 - d)*(-x)**(d - 1/2) of sqrt(1 - x)*polylog(d, x) at 1 from the left is no
    # c*x**e: the limit stayed unevaluated, and the sign of d - 1/2 was not asked for where it decides
    with pytest.raises(UnknownSignError):
        limit(sqrt(1 - x)*polylog(BoundedDummy('d', Fraction(0), Fraction(1)), x), x, 1, '-')
    low = BoundedDummy('d', Fraction(0), Fraction(1, 2))
    high = BoundedDummy('d', Fraction(1, 2), Fraction(1))
    assert limit(sqrt(1 - x)*polylog(low, x), x, 1, '-') == oo
    assert limit(sqrt(1 - x)*polylog(high, x), x, 1, '-') == 0
    assert limit(sqrt(1 - x)*polylog(Rational(1, 2), x), x, 1, '-') == sqrt(pi)
    with mpmath.workdps(60):
        h = mpmath.mpf(10)**-40
        assert mpmath.sqrt(h)*mpmath.polylog(0.25, 1 - h) > 10**9
        assert abs(mpmath.sqrt(h)*mpmath.polylog(0.75, 1 - h)) < 10**-9
        assert abs(mpmath.sqrt(h)*mpmath.polylog(0.5, 1 - h) - mpmath.sqrt(mpmath.pi)) < 10**-9
