"""Noon round, task PR: polynomials whose coefficients are ``CRootOf``
numbers (the number field of the root, exact zero tests over ``EX``,
the roots of such polynomials)."""
from sympy_extras.core import symbols
from sympy_extras.polys.complexrootof import ComplexRootOf
from sympy_extras.polys.polytools import Poly

x, y = symbols('x y')
#: the real root of y**3 - y - 1 (the plastic number) and a complex one
r = ComplexRootOf(y**3 - y - 1, 0)
c = ComplexRootOf(y**3 - y - 1, 1)


def test_ex_gcd_sees_the_hidden_zero() -> None:
    # was Poly(1, x, domain='EX'): the remainder r**3 - r - 1 of the PRS
    # was not recognised as zero (SymPy gives x - r)
    g = Poly(x**3 - x - 1, x).gcd(Poly(x - r, x))
    assert g.degree() == 1
    assert (g.as_expr() - (x - r)).expand() == 0
    g = Poly(x**3 - x - 1, x).gcd(Poly(x - c, x))
    assert g.degree() == 1


def test_ex_division_remainder_is_zero() -> None:
    # the remainder was the nonzero looking -r - 1 + r**3, which is 0
    q, rem = Poly(x**3 - x - 1, x).div(Poly(x - r, x))
    assert rem.is_zero
    assert q.degree() == 2


def test_ex_hidden_zero_coefficient_dropped() -> None:
    # Poly(x - r - 1 + r**3, x) kept its constant term, which is 0 (SymPy drops it)
    p = Poly(r**3 - r - 1 + x, x)
    assert p.as_expr() == x
    p = Poly((r**3 - r - 1)*x**2 + x, x)
    assert p.degree() == 1
