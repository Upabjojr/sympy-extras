"""Regression tests for the findings V216 and V217 of sympy/sympy#31275
(wrong expectations of SymPy's test suite) on the native ``Order`` and
``residue``: the values are those of the issue, checked by hand."""
from __future__ import annotations

from sympy_extras.core import I, Integer, Rational, Symbol, oo, order, pi, sqrt
from sympy_extras.functions import exp
from sympy_extras.series.residues import residue

x, z, a = Symbol('x'), Symbol('z'), Symbol('a')


def test_order_at_infinity_absorbs_a_bounded_term() -> None:
    # sympy/sympy#31275 V216
    # exp(1/x) -> 1 at oo, which is O(x) there: the sum is the order term, on both sides
    big = order(x, (x, oo))
    assert big + exp(1/x) == big
    assert exp(1/x) + big == big


def test_residue_away_from_the_pole_and_at_the_pole() -> None:
    # sympy/sympy#31275 V217
    # the pole of exp(z)/(z - I*pi*a/4)**n is at I*pi*a/4: the function is analytic at I*pi*a
    assert residue(exp(z)/(z - pi*I/4*a)**3, z, I*pi*a) == Integer(0)
    assert residue(exp(z)/(z - pi*I/4)**3, z, I*pi) == Integer(0)
    # at the pole, exp(z0)/(n - 1)!: exp(I*pi/4)/2 and exp(3*I*pi/4)/6
    assert residue(exp(z)/(z - pi*I/4)**3, z, I*pi/4) == sqrt(2)/4 + sqrt(2)*I/4
    assert residue(exp(z)/(z - 3*pi*I/4)**4, z, 3*I*pi/4) == (-sqrt(2)/2 + sqrt(2)*I/2)*Rational(1, 6)
    assert residue(exp(z)/(z - 3*pi*I/4)**4, z, 3*I*pi) == Integer(0)
