"""The exponential, the sine and the cosine of the Rust evaluator in fixed
point (``core/fixed_point.rs``) against mpmath: large, small and complex
arguments, and arguments next to the zeros."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, exp, sin
from ..conftest import load

rc = load("sympy_extras_rs.core")

#: 355/113 and 103993/33102 are next to pi, 11/7 next to pi/2
POINTS: list[Rational] = [Rational(1, 3), Rational(-7, 2), Rational(355, 113), Rational(103993, 33102), Rational(11, 7),
                          Rational(-22, 7), Rational(1000003, 7), Rational(1, 2**60), Rational(-3, 2**90)]


def _mp(q: Rational) -> mpmath.mpf:
    return mpmath.mpf(int(q.p))/int(q.q)


def _close(e: Expr, expected: mpmath.mpc, prec: int) -> bool:
    found = rc.numeric_value(e, prec)
    assert found is not None, e
    re, im = (mpmath.mpf(int(part.numerator))/int(part.denominator) for part in found)
    return bool(abs(mpmath.mpc(re, im) - expected) <= mpmath.mpf(2)**(10 - prec)*abs(expected))


@pytest.mark.parametrize('prec', [53, 100, 340])
@pytest.mark.parametrize('point', POINTS)
def test_real_arguments(point: Rational, prec: int) -> None:
    with mpmath.workprec(prec + 250):
        u = _mp(point)
        assert _close(sin(point), mpmath.mpc(mpmath.sin(u)), prec)
        assert _close(cos(point), mpmath.mpc(mpmath.cos(u)), prec)
        if abs(u) < 10**6:
            assert _close(exp(point), mpmath.mpc(mpmath.exp(u)), prec)


@pytest.mark.parametrize('prec', [53, 100, 340])
def test_complex_arguments(prec: int) -> None:
    for a, b in ((Rational(1, 3), Rational(5, 2)), (Rational(-40, 3), Rational(355, 113)), (Integer(0), Rational(9, 4))):
        with mpmath.workprec(prec + 100):
            w = mpmath.mpc(_mp(a), _mp(b))
            z = a + I*b
            assert _close(exp(z), mpmath.exp(w), prec), z
            assert _close(sin(z), mpmath.sin(w), prec), z
            assert _close(cos(z), mpmath.cos(w), prec), z
