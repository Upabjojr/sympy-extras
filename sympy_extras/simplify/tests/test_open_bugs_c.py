"""Regression tests of the open bugs of group C (2026-12) on
simplification: each names the SymPy issue; the results are checked
numerically at real and complex points."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import besselj, bessely, ceiling, cos, exp, floor
from sympy_extras.simplify.simplify import besselsimp, simplify
from sympy_extras.simplify.trigsimp import trigsimp

x, y = Symbol('x'), Symbol('y')


def _same(u: Expr, v: Expr, values: list[dict[Symbol, Expr]]) -> bool:
    for point in values:
        a, b = numeric_value(u.subs(point), 80), numeric_value(v.subs(point), 80)
        if a is None or b is None or abs(a - b) > mpmath.mpf(10)**-15*max(1, abs(a)):
            return False
    return True


def test_sympy_30300_floor_plus_ceiling_of_the_negative() -> None:
    assert simplify(floor(x) + ceiling(-x)) == 0
    assert simplify(ceiling(x) + floor(-x)) == 0
    assert simplify(2*floor(x + y) + 2*ceiling(-x - y) + y) == y
    for v in (Rational(5, 2), Rational(-7, 3), Rational(3, 2) - Rational(5, 2)*I, 4):
        assert (floor(x) + ceiling(-x)).subs(x, v) == 0


def test_sympy_30649_complex_exponentials_to_cosine() -> None:
    t1, t2 = Symbol('theta_1'), Symbol('theta_2')
    e = (exp(I*t1)/2 + exp(-I*t1)/2)*cos(t2) + cos(t1)
    points: list[dict[Symbol, Expr]] = [{t1: Rational(1, 3), t2: Rational(-2, 7)},
                                        {t1: Rational(5, 2) + I/3, t2: Rational(1, 9) - 2*I}]
    for found in (trigsimp(e), simplify(e)):
        assert not found.has(exp(I*t1)) and found.has(cos(t1)), found
        assert _same(found, e, points)
    assert trigsimp(e) == (cos(t2) + 1)*cos(t1)
    # the exponentials of real arguments stay
    assert trigsimp(exp(x) + exp(-x)) == exp(x) + exp(-x)


def test_sympy_29905_besselsimp_with_symbolic_orders() -> None:
    a, b = Symbol('a'), Symbol('b')
    e = besselj(a, x) + besselj(a + 1, x) + besselj(a + 2, x) + besselj(b, x) + besselj(b + 1, x) + besselj(b + 2, x)
    found = besselsimp(e)
    assert found == (2*a + x + 2)*besselj(a + 1, x)/x + (2*b + x + 2)*besselj(b + 1, x)/x
    points: list[dict[Symbol, Expr]] = [{a: Rational(1, 3), b: Rational(-5, 4), x: Rational(7, 2)},
                                        {a: Rational(2, 1) + I, b: Rational(1, 2), x: Rational(3, 1) - I/2}]
    assert _same(found, e, points)
    f = bessely(a - 1, x) + bessely(a, x) + bessely(a + 1, x)
    assert _same(besselsimp(f), f, points)
    assert besselsimp(f) == (2*a + x)*bessely(a, x)/x


def test_partial_rewriting_of_imaginary_exponentials_is_not_kept() -> None:
    # the rewriting of sympy/sympy#30649 is kept only when every imaginary
    # exponential is gone: the mix -exp(2*I*x) + 2*exp(I*x)*cos(x) - 1 did
    # not cancel to 0 (the residual of the particular solution of
    # Y' = [[0, 1], [-1, 0]]*Y + [0, 1/cos(x)] in solvers/linear_systems)
    e = (-exp(2*I*x) + exp(I*x)*(exp(I*x) + exp(-I*x)) - 1)/((exp(2*I*x) + 1)*cos(x))
    assert simplify(e) == 0
