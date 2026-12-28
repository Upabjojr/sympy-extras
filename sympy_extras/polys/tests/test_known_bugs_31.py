"""Regression tests of the known bugs, batch 31: the polynomial algorithms
inside ``with evaluate(False):`` (sympy/sympy#32043 GP17), and the
polynomials of products built there."""
from __future__ import annotations

from typing import Callable, TypeVar

from sympy_extras.core import Expr, Integer, Rational, S, Symbol, evaluate
from sympy_extras.polys.numberfields.minpoly import minimal_polynomial
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, discriminant, factor, factor_list, gcd, resultant, sqf_list
from sympy_extras.polys.rationaltools import together
from sympy_extras.functions import sqrt

x, y = Symbol('x'), Symbol('y')

T = TypeVar('T')


def _built_in_block() -> Expr:
    with evaluate(False):
        return (Integer(1) + 3)*S.Half + x*x + (x + 1)**2


def _rational_in_block() -> Expr:
    with evaluate(False):
        return (x*x - 1)/(x - 1) + Integer(1)/(x + 1)


def _same_inside(compute: Callable[[], T]) -> None:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)


def test_polynomial_algorithms_inside_the_block() -> None:
    e, r = _built_in_block(), _rational_in_block()
    # (factor gave 1*1*((1/2)*1*1 + ... + 1*1*(1*1*1*1/(1))**2)**1/(1*1), cancel and ratsimp never
    # returned, apart raised PolynomialError on (x + 1)**(-(-1)))
    _same_inside(lambda: factor(e))
    _same_inside(lambda: e.factor())
    _same_inside(lambda: cancel(r))
    _same_inside(lambda: together(r))
    _same_inside(lambda: apart(r, x))
    _same_inside(lambda: gcd(e, 2*x**2 + 2*x + 3))
    _same_inside(lambda: factor_list(e))
    _same_inside(lambda: sqf_list(e))
    _same_inside(lambda: resultant(e, x - 1, x))
    _same_inside(lambda: discriminant(e, x))
    _same_inside(lambda: roots(e, x))
    _same_inside(lambda: minimal_polynomial(sqrt(2) + 1, x))
    assert factor(e) == 2*x**2 + 2*x + 3
    assert apart(r, x) == x + 1 + 1/(x + 1)


def test_polynomial_of_a_product_built_in_the_block() -> None:
    with evaluate(False):
        square, cube, half = x*x, x**2*x, x**2 + x + Integer(3)/2
    # (Poly(x*x, x) was Poly(x, x): the exponents of a repeated factor were overwritten, and the roots of
    # 2*x**2 + 2*x + 3 built in the block were those of x**2 + 3*x + 3)
    assert Poly(square, x) == Poly(x**2, x)
    assert Poly(cube, x) == Poly(x**3, x)
    assert Poly(square*y, x, y) == Poly(x**2*y, x, y)
    for root in roots(_built_in_block(), x):
        assert (2*root**2 + 2*root + 3).expand() == 0
    # (3/2 built in the block is 3*2**(-1), and 2**(-1) was taken for a generator: the gcd was 1, the
    # domain EX)
    assert Poly(half, x).domain == Poly(x**2 + x + Rational(3, 2), x).domain
    assert gcd(_built_in_block(), half) == x**2 + x + Rational(3, 2)
