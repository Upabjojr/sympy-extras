"""``Poly`` over ``EX`` and over composite domains with generators which are
not symbols (``ZZ[pi]``), sympy-extras#75 (open bugs, group E, item 1;
row 6 of the group D status): ``Poly(x - CRootOf(x**5 + x + 1, 0), x)``,
``Poly(x**2 - sqrt(2), x)``, ``Poly(x - pi, x)`` and ``Poly(x*sin(1) + 1,
x)`` raised ``CoercionFailed`` ("not ported yet"). The domains are SymPy's
(``construct_domain``); every result is checked by evaluating both sides
with mpmath at real, negative and complex points."""
from __future__ import annotations

from typing import Union

import mpmath
import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import exp, sin
from sympy_extras.polys.complexrootof import CRootOf
from sympy_extras.polys.polyerrors import CoercionFailed, ExactQuotientFailed
from sympy_extras.polys.polytools import Poly, gcd, resultant, sqf_list

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
r = CRootOf(z**5 + z + 1, 0)
POINTS = [Rational(3, 7), Integer(-2), Rational(1, 3) + 2*I, -Rational(5, 2) - I]


def value(e: Expr, rule: dict[Basic, Basic]) -> mpmath.mpc:
    found = e._xreplace_evaluated(rule)
    assert isinstance(found, Expr)
    result = numeric_value(found, 120)
    assert result is not None, found
    return result


def same(a: Expr, b: Expr, *gens: Symbol) -> bool:
    """``a = b`` at the sample points of the generators."""
    for k, point in enumerate(POINTS):
        rule: dict[Basic, Basic] = {g: POINTS[(k + i) % len(POINTS)] for i, g in enumerate(gens)}
        rule[gens[0]] = point
        if abs(value(a, rule) - value(b, rule)) > mpmath.mpf(10)**-25:
            return False
    return True


def as_expr(p: Union[Poly, Expr]) -> Expr:
    return p.as_expr() if isinstance(p, Poly) else p


def test_the_four_polynomials_of_the_report() -> None:
    cases = [(y - r, 'EX'), (y**2 - sqrt(2), 'EX'), (y - pi, 'ZZ[pi]'), (y*sin(1) + 1, 'ZZ[sin(1)]')]
    for e, domain in cases:
        p = Poly(e, y)
        assert p.domain == domain, (e, p)
        assert same(p.as_expr(), e, y)
    assert Poly(y - r, y).all_coeffs() == [1, -r]
    assert Poly(y**2 - sqrt(2), y).all_coeffs() == [1, 0, -sqrt(2)]
    assert Poly(y*sin(1) + 1, y).LC() == sin(1)
    assert str(Poly(y**2 - sqrt(2), y)) == "Poly(y**2 - sqrt(2), y, domain='EX')"
    assert str(Poly(y - pi, y)) == "Poly(y - pi, y, domain='ZZ[pi]')"


def test_domains_as_sympy_constructs_them() -> None:
    # generators which share a symbol, or an algebraic number: EX
    assert Poly(y*sin(x) + x, y).domain == 'EX'
    assert Poly(y*sqrt(x) + 1, y).domain == 'ZZ[sqrt(x)]'
    assert Poly(E*y**2 + pi*y, y).domain == 'ZZ[E,pi]'
    assert Poly(pi*y**2 + x*y, y).domain == 'ZZ[x,pi]'
    assert Poly(pi*y/2 + exp(x), y).domain == 'QQ[exp(x),pi]'
    assert Poly(y/pi + 1, y).domain == 'ZZ(pi)'
    assert Poly(y**2 + 1, y, domain='EX').domain == 'EX'
    # floats and I are still not ported
    with pytest.raises(CoercionFailed):
        Poly(y - I, y)
    with pytest.raises(CoercionFailed):
        Poly(y*sqrt(2)*I + 1, y)


def test_arithmetic_and_calculus_over_ex() -> None:
    s2 = sqrt(2)
    f = Poly(y**3 - r*y + s2, y)
    g = Poly(s2*y - r, y)
    for result, expected in [(f + g, f.as_expr() + g.as_expr()), (f - g, f.as_expr() - g.as_expr()),
                             (f*g, f.as_expr()*g.as_expr()), (f**3, f.as_expr()**3), (-f, -f.as_expr()),
                             (f.diff(y), 3*y**2 - r)]:
        assert result.domain == 'EX'
        assert same(result.as_expr(), expected, y)
    assert f.degree() == 3 and f.LC() == 1 and f.TC() == s2 and f.length() == 3
    assert f.eval(y, 2) == 8 - 2*r + s2
    assert same(as_expr(f.eval(y, Integer(-1))), -1 + r + s2, y)
    assert Poly(x*y + pi*sqrt(2), x, y).eval(x, 1) == Poly(y + pi*sqrt(2), y, domain='EX')
    assert f == Poly(y**3 - r*y + s2, y) and f != g
    assert Poly(y**2, y, domain='EX') == Poly(y**2, y)


def test_division_over_ex() -> None:
    s2 = sqrt(2)
    f = Poly(y**4 - r*y**2 + s2*y - 1, y)
    for divisor in [Poly(y - s2, y), Poly(r*y**2 + y, y), Poly(s2*y**3 + pi, y)]:
        q, rem = f.div(divisor)
        assert q.domain == rem.domain == 'EX'
        assert rem.degree() < divisor.degree()
        assert same(q.as_expr()*divisor.as_expr() + rem.as_expr(), f.as_expr(), y)
    assert Poly(y**2 - r**2, y).div(Poly(y - r, y)) == (Poly(y + r, y), Poly(0, y, domain='EX'))
    assert Poly(y**2 - 2, y, domain='EX').exquo(Poly(y - s2, y)) == Poly(y + s2, y)
    with pytest.raises(ExactQuotientFailed):
        Poly(y**2 - 3, y, domain='EX').exquo(Poly(y - s2, y))
    # several generators: SymPy's recursive division
    q2, r2 = Poly(x*y - s2*x, x, y).div(Poly(y - s2, x, y))
    assert q2 == Poly(x, x, y, domain='EX') and r2.is_zero


def test_gcd_lcm_and_cofactors_over_ex() -> None:
    s2 = sqrt(2)
    f = Poly((y - s2)*(y + 1)*(y - r), y)
    g = Poly((y - s2)*(y - 3)*(y - r), y)
    h = f.gcd(g)
    assert h.domain == 'EX' and h.degree() == 2 and h.LC() == 1
    assert same(h.as_expr(), (y - s2)*(y - r), y)
    lcm = f.lcm(g)
    assert lcm.degree() == 4 and same(lcm.as_expr(), (y - s2)*(y - r)*(y + 1)*(y - 3), y)
    common, cf, cg = f.cofactors(g)
    assert same(cf.as_expr(), y + 1, y) and same(cg.as_expr(), y - 3, y)
    assert f.monic() == f and Poly(s2*y + 1, y).monic().LC() == 1
    assert Poly(s2*y**2 + y, y).content() == 1 and Poly(s2*y**2 + y, y).primitive()[0] == 1
    assert Poly(y - s2, y).gcd(Poly(y + s2, y)) == Poly(1, y, domain='EX')
    # with explicit generators, as before over the number field of sqrt(2)
    assert gcd(y**2 - 2, y - s2, y) == y - s2
    # several generators
    m = Poly(x*y - s2*x, x, y).gcd(Poly(y**2 - 2, x, y))
    assert same(m.as_expr(), y - s2, y)


def test_resultant_discriminant_and_sqf_over_ex() -> None:
    s2 = sqrt(2)
    assert Poly(y**2 - 2, y, domain='EX').resultant(Poly(y - s2, y)) == 0
    res = Poly(y**2 - r, y).resultant(Poly(y - s2, y))
    assert same(as_expr(res), 2 - r, y)
    p = Poly((y - s2)**2*(y + 1), y)
    assert p.discriminant() == 0
    d = Poly(y**2 + r*y + s2, y).discriminant()
    assert same(as_expr(d), r**2 - 4*s2, y)
    two = Poly(x*y - pi*sqrt(3), x, y).resultant(Poly(x - s2, x, y))
    assert isinstance(two, Poly) and same(two.as_expr(), -(s2*y - pi*sqrt(3)), y)
    c, factors = p.sqf_list()
    assert c == 1 and [k for _, k in factors] == [1, 2]
    assert same(factors[0][0].as_expr(), y + 1, y) and same(factors[1][0].as_expr(), y - s2, y)
    # the function: the multiplicities of the factors over EX
    _, listed = sqf_list((y - s2)**2*(y + 1), y)
    assert sorted(str(k) for _, k in listed) == ['1', '2']
    # no factorisation over EX (SymPy's DomainError): the polynomial itself
    assert Poly(y**2 - 2, y, domain='EX').factor_list() == (1, [(Poly(y**2 - 2, y, domain='EX'), 1)])


def test_composite_domains_with_number_generators() -> None:
    f = Poly(y**2 - pi**2, y)
    assert f.factor_list() == (1, [(Poly(y - pi, y), 1), (Poly(y + pi, y), 1)])
    assert f.gcd(Poly(y - pi, y)) == Poly(y - pi, y)
    assert gcd(y**2 - pi**2, y - pi, y) == y - pi
    q, rem = f.div(Poly(pi*y - 1, y))
    assert q.domain == 'ZZ(pi)' and same(q.as_expr()*(pi*y - 1) + rem.as_expr(), f.as_expr(), y)
    assert resultant(y**2 - pi, y - x, y) == x**2 - pi
    assert Poly(sin(1)*y**2 + y, y).diff(y) == Poly(2*sin(1)*y + 1, y)
    two = Poly(y*x**2 + pi*x, x, y).div(Poly(pi*x + y, x, y))
    assert same(two[0].as_expr()*(pi*x + y) + two[1].as_expr(), y*x**2 + pi*x, x, y)


def test_algebraic_coefficients_keep_their_number_field() -> None:
    # roots, apart: the coefficients in EX go to the number field of sqrt(2)
    # as before (the guards after the constructor, which no longer fails)
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polyroots import roots
    s2 = sqrt(2)
    assert apart(1/((y - s2)*(y + 1)), y) == (s2 - 1)/(y - s2) + (1 - s2)/(y + 1)
    found = roots(y**4 - 2*s2*y**2 + 2, y)
    assert found == {-2**Rational(1, 4): 2, 2**Rational(1, 4): 2}
    quadratic = roots(y**2 - s2*y + 1, y)
    assert isinstance(quadratic, dict) and sum(quadratic.values()) == 2
    for root in quadratic:
        assert abs(value(root**2 - s2*root + 1, {})) < 1e-30
    # with pi the roots come from the composite domain ZZ[pi]
    cubic = roots(y**3 - pi*y + 1, y)
    assert isinstance(cubic, dict) and sum(cubic.values()) == 3
    for root in cubic:
        assert abs(value(root**3 - pi*root + 1, {})) < 1e-25


def test_preprocess_roots_over_ex() -> None:
    # (RootSum's transform of 16*a**(3/2)*t**4 - 4*a*t**2 + sqrt(a), whose
    # Poly is over EX now, read its rational representation: ratint of
    # (2*sqrt(a) - x**2)/(-sqrt(a)*x**2 + a + x**4), issue 26502)
    from sympy_extras.polys.polyroots import preprocess_roots
    a = Symbol('a', positive=True)
    p = Poly(16*a**Rational(3, 2)*y**4 - 4*a*y**2 + sqrt(a), y)
    assert p.domain == 'EX'
    assert preprocess_roots(p) == (1, p)
