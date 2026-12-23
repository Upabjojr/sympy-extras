"""Regression tests of the cases of the bug dump sympy/sympy#31289 which the
native polynomial layer shared, and of their siblings."""
from __future__ import annotations

import pytest

from sympy_extras.core import Symbol, sqrt
from sympy_extras.functions.elementary.exponential import exp
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.sparsepolynomialring import IntegerPolynomialRing, IteratedPolynomialRing
from sympy_extras.polys.factortools import dup_zz_cyclotomic_poly
from sympy_extras.polys.orderings import MonomialOrder
from sympy_extras.polys.polyerrors import PolynomialError
from sympy_extras.polys.polytools import Poly, cancel, lcm
from sympy_extras.polys.rings import PolyRing

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')


def test_lcm_has_a_positive_leading_coefficient() -> None:
    # the multivariate lcm had the sign of the product (E10): lcm(-x - y, x) = -x**2 - x*y
    expected = x**2 + x*y
    assert lcm(-x - y, x) == expected
    assert Poly(-x - y, x, y).lcm(Poly(x, x, y)).as_expr() == expected
    assert Poly(x, x, y).lcm(Poly(-x - y, x, y)).as_expr() == expected
    assert Poly(-a*x - y, x, y).lcm(Poly(x, x, y)).as_expr() == a*x**2 + x*y
    for R in (IntegerPolynomialRing(['x', 'y']), IteratedPolynomialRing(IntegerPolynomialRing(['a']), ['x', 'y'])):
        assert R.to_expr(R.lcm(R.from_expr(-x - y), R.from_expr(x))) == expected


def test_exquo_has_the_domain_of_its_coefficients() -> None:
    # x/2 was a polynomial with the domain ZZ
    half = Poly(x, x).exquo(Poly(2, x))
    assert half == Poly(x/2, x) and 'QQ' in repr(half)
    assert 'ZZ' in repr(Poly(2*x*y, x, y).exquo(Poly(2, x, y)))


def test_a_power_as_generator() -> None:
    # Poly(x**2 + 1, x**2) raised, Poly(x**4, x**2) had degree 0 and the coefficient x**4 (C12)
    f = Poly(x**4 + 3*x**2 + 1, x**2)
    assert f.degree() == 2 and f.as_expr() == x**4 + 3*x**2 + 1
    assert Poly(x**4, x**2).degree() == 2
    assert Poly(x**2*y + x**2, x**2).degree() == 1
    assert cancel((x**4 - 1)/(x**2 - 1), x**2) == x**2 + 1
    # x**3 + x is no polynomial in x**2: cancelled in x
    assert cancel((x**3 + x)/(x**2 + 1), x**2) == x
    # x is the square of sqrt(x), not a coefficient
    assert Poly(x + sqrt(x), sqrt(x)).degree() == 2
    # as the generators which are functions
    assert Poly(exp(2*x) + 1, exp(x)).degree() == 2
    for bad in (x**3 + x**2, x**2 + 1/x):
        with pytest.raises(PolynomialError):
            Poly(bad, x**2)


def test_local_orders_are_refused() -> None:
    # the division with remainder does not end for an order with x < 1 (G3)
    local = MonomialOrder('ilex', lambda m: tuple(-e for e in m), False)
    with pytest.raises(ValueError):
        PolyRing(QQ, ['x', 'y'], local)
    assert PolyRing(QQ, ['x', 'y'], MonomialOrder('other', lambda m: (m[1], m[0]), False)).ngens == 2


def test_cyclotomic_index() -> None:
    # dup_zz_cyclotomic_poly(0) was x - 1 (G7)
    for n in (0, -1):
        with pytest.raises(ValueError):
            dup_zz_cyclotomic_poly(n)
    assert dup_zz_cyclotomic_poly(1) == [1, -1]
