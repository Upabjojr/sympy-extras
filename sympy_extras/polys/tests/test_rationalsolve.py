"""Tests of :func:`~sympy_extras.polys.rationalsolve.solveset_rational`
beyond its doctests: coefficients which are zero without being written 0
(sympy/sympy#32176 SL3, SL5, SL6)."""
from __future__ import annotations

from sympy_extras.core import I, Integer, Symbol, sqrt
from sympy_extras.functions import cos, log, sin
from sympy_extras.polys.rationalsolve import solveset_rational

x = Symbol('x')
a = Symbol('a')
#: zero, without being written 0
H = (a + 1)**2 - a**2 - 2*a - 1
C = (1 + I)**2 - 2*I
S = sin(Integer(1))**2 + cos(Integer(1))**2 - 1


def test_a_vanishing_coefficient_is_not_divided_by() -> None:
    # sympy/sympy#32176 SL6: -1/C (a division by zero) was the solution of C*x - 1 = 0, which has none
    assert solveset_rational(C*x - 1, x) == ([], [])
    assert solveset_rational((1/(sqrt(2) - 1) - sqrt(2) - 1)*x - 1, x) == ([], [])
    # sympy/sympy#32176 SL3, SL5: likewise -1/H and 1/S, and 1/(log(6) - log(2) - log(3))
    assert solveset_rational(H*x - 1, x) == ([], [])
    assert solveset_rational(S*x - 1, x) == ([], [])
    assert solveset_rational((log(Integer(6)) - log(Integer(2)) - log(Integer(3)))*x - 1, x) == ([], [])


def test_a_vanishing_factor_is_not_dropped() -> None:
    # sympy/sympy#32176 SL3: H*x = 0 holds for every x, and 0 was its only solution; None says the set of
    # solutions is not finite
    assert solveset_rational(H*x, x) is None
    assert solveset_rational(S*x*(x - 1), x) is None
    # a vanishing leading coefficient of a quadratic: the root of the linear equation left (the quadratic
    # formula divided by S)
    assert solveset_rational(S*x**2 + x - 1, x) == ([Integer(1)], [])
    assert solveset_rational(S*x**2 + S*x + S, x) is None
    assert solveset_rational(S*x**2 + S*x - 1, x) == ([], [])


def test_coefficients_which_do_not_vanish_are_divided_by() -> None:
    assert solveset_rational(a*x - 1, x) == ([1/a], [])
    assert solveset_rational((sin(a)**2 + cos(a)**2)*x - 1, x) == ([1/(sin(a)**2 + cos(a)**2)], [])
    assert solveset_rational((sqrt(2) - 1)*x**2 - 1, x) is not None
