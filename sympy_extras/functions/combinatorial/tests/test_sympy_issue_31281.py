"""Regression tests for the findings K8 and K11 of sympy/sympy#31281 in the
rewrites of the combinatorial functions."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, nan
from sympy_extras.core.evalf import to_complex
from sympy_extras.functions import andre, ff, rf

x = Symbol('x')
k = Symbol('k', integer=True)


def test_factorial_powers_as_gamma_at_complex_arguments() -> None:
    """K8: the condition ``x > 0`` cannot be compared for a complex x."""
    for point in (2 + I, -2 + I, Rational(1, 3) - 2*I, Rational(-5, 2), Rational(7, 2)):
        for order in (-2, 0, 1, 3):
            z = to_complex(point)
            rising = to_complex(rf(x, k).rewrite('gamma').subs({x: point, k: order}))
            falling = to_complex(ff(x, k).rewrite('gamma').subs({x: point, k: order}))
            assert abs(rising - complex(mpmath.rf(z, order))) < 1e-10, (point, order)
            assert abs(falling - complex(mpmath.ff(z, order))) < 1e-10, (point, order)


def test_andre_as_zeta_at_negative_integers() -> None:
    """K11: nan where the function is finite."""
    for order in (-1, -2, -3):
        rewritten = andre(Integer(order)).rewrite('zeta')
        assert not rewritten.has(nan)
