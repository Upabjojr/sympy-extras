"""Regression tests of the cases of the bug dump sympy/sympy#32061 (factoring,
square-free decomposition, gcd and roots) which the native polynomial layer
shared. The results are checked by their properties: products expanded
back, square-freeness by the gcd with the derivative, values of roots."""
from __future__ import annotations

from fractions import Fraction

from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.polytools import Poly, cancel, factor, gcd, gcd_list, lcm_list, sqf, sqf_list
from sympy_extras.polys.sqfreetools import dup_sqf_p

x, y, z, n = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('n')


def _product(c: Expr, factors: list[tuple[Expr, Expr]]) -> Expr:
    result = c
    for g, k in factors:
        result = result * g**k
    return result


def _poly_product(c: Expr, factors: list[tuple[Poly, int]]) -> Expr:
    result = c
    for g, k in factors:
        result = result * g.as_expr()**k
    return result


def _squarefree_in(g: Expr, v: Symbol, values: dict[Symbol, Expr]) -> bool:
    """Square-free in ``v`` after the substitution of ``values`` (which
    proves it when the degree in ``v`` is kept)."""
    image = Poly(expand(g.subs(values)) if values else g, v)
    coefficients: list[Fraction] = []
    for c in image.all_coeffs():
        assert isinstance(c, Rational)
        coefficients.append(c.as_fraction())
    return dup_sqf_p(coefficients, QQ)


def test_sqf_list_over_a_polynomial_ring_over_the_rationals() -> None:
    # sympy/sympy#32061 FZ1: Yun's loop over QQ[y] lost the rational units of
    # the gcds: (x + 1)*(x - y)**2 gave (1, [(x/2 + 1/2, 1), (x - y, 2)]),
    # half of the input, the non-monic example 1/93750000000 of it
    e = expand((x + 1)*(x - y)**2)
    e2 = expand((2*x + 3*y)*(x - y)**2*(5*x - y**2 + 1)**3)
    e3 = expand((3 - 3*y)*(x + y)**2)
    for f, domain, multiplicities in [(e, 'QQ[y]', [1, 2]), (e/2, None, [1, 2]), (e2, 'QQ[y]', [1, 2, 3]),
                                      (e3, 'QQ[y]', [2]), (e3/7, None, [2])]:
        p = Poly(f, x, domain=domain) if domain is not None else Poly(f, x)
        assert p.domain == 'QQ[y]'
        c, factors = p.sqf_list()
        assert expand(_poly_product(c, factors) - f) == 0
        assert [k for _, k in factors] == multiplicities
        for g, _ in factors:
            assert _squarefree_in(g.as_expr(), x, {y: Integer(5)})
    c, factors = Poly(e, x, domain='QQ[y]').sqf_list()
    assert (c, [(g.as_expr(), k) for g, k in factors]) == (1, [(x + 1, 1), (x - y, 2)])
    # the multivariate routine, the parameter z in the domain
    e4 = expand((x + y)*(x - y*z)**2)/3
    p4 = Poly(e4, x, y)
    c, factors = p4.sqf_list()
    assert expand(_poly_product(c, factors) - e4) == 0 and c == Rational(1, 3)


def test_sqf_keeps_factors_with_a_non_integer_multiplicity_apart() -> None:
    # sympy/sympy#32061 FZ2: sqf(sqrt(x - 1)*sqrt(x - 2)) was sqrt((x - 2)*(x - 1)),
    # which is sqrt(2) at x = 0 where the input is -sqrt(2)
    e = sqrt(x - 1)*sqrt(x - 2)
    r = sqf(e)
    assert r.subs(x, Integer(0)) == e.subs(x, Integer(0)) == -sqrt(2)
    assert sqf_list(e) == (1, [(x - 2, Rational(1, 2)), (x - 1, Rational(1, 2))])
    # x**n*(x + 1)**n is not (x**2 + x)**n at x = -3, n = 1/2
    e = x**n*(x + 1)**n
    r = sqf(e)
    values = {x: Integer(-3), n: Rational(1, 2)}
    assert r.subs(values) == e.subs(values) == -sqrt(6)
    assert sqf(sqrt(x)*sqrt(y)) == sqrt(x)*sqrt(y)
    # an integer multiplicity still merges: a**k*b**k = (a*b)**k
    k = Symbol('k', integer=True)
    assert sqf_list(x**k*(x + 1)**k) == (1, [(x**2 + x, k)])


def test_sqf_list_of_a_product_of_factors_with_a_common_root() -> None:
    # sympy/sympy#32061 FZ5: the factors of the arguments were merged by
    # multiplicity without being coprime: sqf_list((x**2 - 1)*(x - 1)) was
    # (1, [(x**3 - x**2 - x + 1, 1)]), a factor with the double root 1
    for e, expected in [((x**2 - 1)*(x - 1), (1, [(x + 1, 1), (x - 1, 2)])),
                        ((x**2 - 1)**2*(x - 1)**2, (1, [(x + 1, 2), (x - 1, 4)])),
                        ((x**2 - 1)*(x**2 - x), (1, [(x**2 + x, 1), (x - 1, 2)]))]:
        c, factors = sqf_list(e)
        assert expand(_product(c, factors) - e) == 0
        assert (c, factors) == expected
        for g, _ in factors:
            assert _squarefree_in(g, x, {})
        assert expand(sqf(e) - e) == 0
    assert sqf((x**2 - 1)*(x - 1)) == (x - 1)**2*(x + 1)
    # a shared factor between generators of different polynomials, and a unit
    e = (x**2 - y**2)*(x - y)*(y + 1)
    c, factors = sqf_list(e)
    assert expand(_product(c, factors) - e) == 0
    assert [k for _, k in factors] == [1, 2]
    e = (1 - x)*(x**2 - 1)
    c, factors = sqf_list(e)
    assert expand(_product(c, factors) - e) == 0 and [k for _, k in factors] == [1, 2]


def test_gcd_and_lcm_of_one_element() -> None:
    # sympy/sympy#32061 FE8: one element was returned as it is: gcd_list([-2]) was
    # -2 where gcd_list([-2, -2]) is 2
    assert gcd_list([-2]) == gcd_list([-2, -2]) == 2
    assert gcd_list([-x]) == gcd_list([-x, -x]) == x
    assert gcd_list([Rational(-1, 2)]) == Rational(1, 2)
    assert lcm_list([-2]) == lcm_list([-2, -2]) == 2
    assert lcm_list([-x]) == lcm_list([-x, -x]) == x
    assert gcd_list([]) == 0 and lcm_list([]) == 1


def test_unchanged_neighbours() -> None:
    # the fixes keep the decompositions which were right
    assert sqf_list(2*x**5 + 16*x**4 + 50*x**3 + 76*x**2 + 56*x + 16) == (2, [(x + 1, 2), (x + 2, 3)])
    assert factor(x**2*y - y**3) == y*(x - y)*(x + y)
    assert cancel((x**2 - 1)/(x - 1)) == x + 1
    assert gcd(x**2 + 1, x - I) == x - I
