"""The elements of rings and fraction fields in the printers
(sympy/sympy#30844 LP21a, LP21b, LC15a-b, PS4): an element of a fraction
field raised TypeError (not iterable); the interactive printers took an
element of a ring for a list of monomials and coefficients."""
from __future__ import annotations

from sympy_extras.core import Rational, Symbol
from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import IntegerPolynomialRing, RationalPolynomialRing
from sympy_extras.printing import latex, pretty
from sympy_extras.printing.interactive import native_pretty, repr_latex

x, y = Symbol('x'), Symbol('y')


def test_latex_of_fraction_field_elements() -> None:
    K = SparseFractionField(RationalPolynomialRing(['x', 'y']))
    u = K.from_expr(x/(y - 1))
    assert latex(u) == r'\frac{x}{y - 1}'
    assert latex(K.from_expr(x - Rational(1, 2))) == r'x - \frac{1}{2}'
    assert latex([u]) == r'\left[ \frac{x}{y - 1}\right]'
    Z = SparseFractionField(IntegerPolynomialRing(['x', 'y']))
    assert latex(Z.from_expr((x + 1)/(x*y))) == r'\frac{x + 1}{x y}'
    assert pretty(u) == '  x  \n-----\ny - 1'


def test_interactive_printers_of_ring_and_field_elements() -> None:
    K = SparseFractionField(RationalPolynomialRing(['x', 'y']))
    f = K.ring.ring.from_expr(x - Rational(1, 2))
    assert native_pretty(f, False) == 'x - 1/2'
    assert native_pretty(K.from_expr(x/(y - 1)), False) == '  x  \n-----\ny - 1'
    assert repr_latex(f) == r'$\displaystyle x - \frac{1}{2}$'
