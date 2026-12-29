"""Regression tests of the cases of the bug dump sympy/sympy#32061 (factoring,
square-free decomposition, gcd and roots) which the native polynomial layer
shared. The results are checked by their properties: products expanded
back, square-freeness by the gcd with the derivative, values of roots."""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.polys.complexrootof import ComplexRootOf, all_roots, rootof
from sympy_extras.polys.domains import QQ, ZZ
from sympy_extras.polys.domains.sparsepolynomialring import IntegerPolynomialRing
from sympy_extras.polys.multifactor import zz_factor
from sympy_extras.polys.polytools import Poly, cancel, factor, factor_list, gcd, gcd_list, lcm_list, sqf, sqf_list
from sympy_extras.polys.rings import PolyRing
from sympy_extras.polys.rootisolation import dup_count_real_roots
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


def test_wang_lifting_prime_keeps_the_images_coprime() -> None:
    # sympy/sympy#32061 FZ6: the prime above the Mignotte bound (16901) made the
    # images x - 131 and x**2 - 2*x + 2 share a root, every lifting failed and
    # the restarts at the same point ended in a RecursionError
    for c, g, k in [(131, -2, 2), (196, -3, 3), (578, -2, 3), (573, 3, 3), (1348, -3, 3)]:
        linear, quadratic = x - c, x**2 + g*x + k + y**2
        f = expand(linear*quadratic)
        coefficient, factors = factor_list(f)
        assert coefficient == 1
        # the quadratic is irreducible: monic in x and x**2 + g*x + k has no rational root
        assert sorted((expand(h) for h, _ in factors), key=str) == sorted([linear, quadratic], key=str)
        assert expand(factor(f) - f) == 0
    f = expand((x - 196 - y**2)*(x**3 - 4*x**2 + 7 + y**2))
    coefficient, factors = factor_list(f)
    assert len(factors) == 2 and expand(_product(coefficient, factors) - f) == 0
    R = PolyRing(ZZ, ['x', 'y'])
    c, ring_factors = zz_factor(R.from_expr(x**3 - 133*x**2 + x*y**2 + 264*x - 131*y**2 - 262))
    assert c == 1 and len(ring_factors) == 2


def test_heuristic_gcd_has_a_positive_leading_coefficient() -> None:
    # sympy/sympy#32061 FE7: when the gcd was found from an interpolated
    # cofactor it had the sign of the argument: gcd(-h, h*(x + 1)) was -h
    h = 5000*x + 5001*y + 1
    f, g = -h, expand(h*(x + 1))
    assert gcd(f, g) == gcd(g, f) == gcd(-f, g) == h
    assert gcd_list([f, g]) == h
    d, cf, cg = Poly(f, x, y).cofactors(Poly(g, x, y))
    assert d.as_expr() == h and expand(d.as_expr()*cf.as_expr() - f) == 0 and expand(d.as_expr()*cg.as_expr() - g) == 0
    p, q = -(5000*x + 5001), expand((5000*x + 5001)*(x + 1))
    assert gcd(p, q) == gcd(q, p) == 5000*x + 5001
    assert Poly(p, x).gcd(Poly(q, x)).as_expr() == 5000*x + 5001
    R = IntegerPolynomialRing(['x', 'y'])
    assert R.to_expr(R.gcd(R.from_expr(f), R.from_expr(g))) == h


def test_gcd_and_lcm_of_one_element() -> None:
    # sympy/sympy#32061 FE8: one element was returned as it is: gcd_list([-2]) was
    # -2 where gcd_list([-2, -2]) is 2
    assert gcd_list([-2]) == gcd_list([-2, -2]) == 2
    assert gcd_list([-x]) == gcd_list([-x, -x]) == x
    assert gcd_list([Rational(-1, 2)]) == Rational(1, 2)
    assert lcm_list([-2]) == lcm_list([-2, -2]) == 2
    assert lcm_list([-x]) == lcm_list([-x, -x]) == x
    assert gcd_list([]) == 0 and lcm_list([]) == 1


def test_count_real_roots_of_an_empty_interval() -> None:
    # sympy/sympy#32061 FR6: inf > sup gave minus the number of roots in (sup, inf]:
    # -1 for x - 2 on (2, 1], -2 for (x - 2)*(x - 3) on (4, 1]
    f = [Fraction(1), Fraction(-2)]
    assert dup_count_real_roots(f, Fraction(1), Fraction(2)) == 1
    assert dup_count_real_roots(f, Fraction(2), Fraction(1)) == 0
    assert dup_count_real_roots(f, Fraction(2), Fraction(2)) == 0
    assert dup_count_real_roots([Fraction(1), Fraction(-5), Fraction(6)], Fraction(4), Fraction(1)) == 0


def test_root_of_a_composite_polynomial_has_the_form_of_its_factor() -> None:
    # sympy/sympy#32061 FR19: rootof of the composite polynomial gave the node
    # CRootOf(x**4 - 32*x**2 + 1280, 0), rootof of that factor 4*CRootOf(x**4 - 2*x**2 + 5, 0)
    quartic = x**4 - 32*x**2 + 1280
    f = expand(quartic*(4*x**5 - 15*x**4 + 24*x**3 - 6*x**2 + 16*x - 21))
    r = rootof(f, 1)
    assert r == rootof(quartic, 0) == 4*ComplexRootOf(x**4 - 2*x**2 + 5, 0)
    value = numeric_value(r, 200)
    assert value is not None
    with working_precision(200):
        assert abs(value**4 - 32*value**2 + 1280) < mpmath.mpf(10)**-40
    assert all_roots(f)[1] == r
    # the node rebuilt by evaluation is the same expression
    assert isinstance(r, Expr) and rootof(x**4 - 2*x**2 + 5, 0) == ComplexRootOf(x**4 - 2*x**2 + 5, 0)


def test_unchanged_neighbours() -> None:
    # the fixes keep the decompositions which were right
    assert sqf_list(2*x**5 + 16*x**4 + 50*x**3 + 76*x**2 + 56*x + 16) == (2, [(x + 1, 2), (x + 2, 3)])
    assert factor(x**2*y - y**3) == y*(x - y)*(x + y)
    assert cancel((x**2 - 1)/(x - 1)) == x + 1
    assert gcd(x**2 + 1, x - I) == x - I
