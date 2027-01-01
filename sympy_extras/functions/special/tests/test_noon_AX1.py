"""Regression tests of the noon round, task AX1: the facts (``is_*``) of the
special functions, found by the randomised cross-check of the assumptions
against numerical values at sample points; each value is checked with
mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Rational, Symbol, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.functions import gamma


def _gamma_sign(arg: Basic) -> int:
    """The sign of ``gamma(arg)`` at a rational ``arg`` by mpmath."""
    assert isinstance(arg, Rational)
    return 1 if mpmath.gamma(mpmath.mpf(arg.p) / arg.q) > 0 else -1


def test_gamma_sign_of_a_noninteger_argument_of_unknown_sign() -> None:
    y = Symbol('y', odd=True)
    half = Rational(1, 2)
    e = gamma(y + half)
    # gamma(y + 1/2) was is_positive False, is_nonpositive True for an odd y (SymPy's rule: the parity of
    # floor(y + 1/2), which gives the sign on the negative axis only): gamma(3/2) = sqrt(pi)/2 > 0 at y = 1
    assert _gamma_sign((y + half).subs(y, 1)) == 1 and _gamma_sign((y + half).subs(y, -1)) == -1
    assert e.is_positive is None and e.is_negative is None
    assert e.is_nonpositive is None and e.is_nonnegative is None
    assert e.is_real is True and e.is_zero is False
    assert (sqrt(2)*e).is_positive is None
    assert gamma(y + Rational(1, 3)).is_positive is None
    # an even floor gives a positive value on both sides of 0: gamma(1/2), gamma(-3/2) = 4*sqrt(pi)/3
    ev = Symbol('e', even=True)
    assert _gamma_sign((ev + half).subs(ev, 0)) == 1 and _gamma_sign((ev + half).subs(ev, -2)) == 1
    assert gamma(ev + half).is_positive is True
    # an odd floor on the negative axis: gamma(-1/2) = -2*sqrt(pi), gamma(-5/2) < 0
    m = Symbol('m', odd=True, negative=True)
    assert _gamma_sign((m + half).subs(m, -1)) == -1 and _gamma_sign((m + half).subs(m, -3)) == -1
    assert gamma(m + half).is_negative is True and gamma(m + half).is_positive is False
    # an odd floor on the positive axis: positive
    q = Symbol('q', odd=True, positive=True)
    assert _gamma_sign((q + half).subs(q, 1)) == 1 and gamma(q + half).is_positive is True
