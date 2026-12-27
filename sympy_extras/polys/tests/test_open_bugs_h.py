"""Regression tests of the open bugs of group H on polynomials: ``Poly``
over an algebraic number field ``QQ<alpha>`` (the option ``extension``)."""
import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import sqrt
from sympy_extras.polys.polyerrors import CoercionFailed, OptionError
from sympy_extras.polys.polytools import Poly, factor_list, gcd
from sympy.testing.pytest import raises

x, y = Symbol('x'), Symbol('y')
s2, s3 = sqrt(Integer(2)), sqrt(Integer(3))


def _same_values(a: Expr, b: Expr) -> bool:
    # the two expressions at a few complex points of x and y
    for u, v in ((Rational(1, 3), Rational(-2, 7)), (2 + I, Rational(5, 4)), (Rational(-3, 2), 1 - 2*I)):
        p, q = numeric_value(a.subs({x: u, y: v}), 80), numeric_value(b.subs({x: u, y: v}), 80)
        assert p is not None and q is not None
        if abs(mpmath.mpc(p) - mpmath.mpc(q)) > 1e-20:
            return False
    return True


def test_poly_with_an_extension_e_1b() -> None:
    # Poly had no option extension (statusE 1b): Poly(x**2 - 2, x, extension=sqrt(2)) was a TypeError
    p = Poly(x**2 - 2, x, extension=s2)
    assert p.domain == 'QQ<sqrt(2)>' and p.is_algebraic
    c, factors = p.factor_list()
    assert c == 1 and [(g.as_expr(), k) for g, k in factors] == [(x - s2, 1), (x + s2, 1)]
    # extension=True takes the algebraic numbers of the coefficients; none: ZZ, as SymPy
    assert Poly(x**2 - s2*x, x, extension=True).domain == 'QQ<sqrt(2)>'
    assert Poly(x**2 - 2, x, extension=True).domain == 'ZZ'
    assert Poly(x**2 - 2, x, extension=[s2, s3]).domain == 'QQ<sqrt(2) + sqrt(3)>'
    assert Poly(x**2 + 1, x, extension=s2*I).domain == 'QQ<sqrt(2)*I>'
    assert Poly(x*y - s2, x, y, extension=True).gens == (x, y)
    # a coefficient which is not a number (SymPy: CoercionFailed too); both options
    raises(CoercionFailed, lambda: Poly(x**2 + y, x, extension=s2))
    raises(OptionError, lambda: Poly(x**2 - 2, x, domain="QQ", extension=s2))


def test_arithmetic_over_a_number_field() -> None:
    p, q = Poly(x**2 - 2, x, extension=s2), Poly(x - s2, x, extension=True)
    for value, expected in ((p + q, x**2 + x - 2 - s2), (p - q, x**2 - x - 2 + s2), (p*q, (x**2 - 2)*(x - s2)),
                            (q**3, (x - s2)**3), (-q, s2 - x), (p + 1, x**2 - 1), (p.diff(x), 2*x)):
        assert value.domain == 'QQ<sqrt(2)>' and _same_values(value.as_expr(), expected)
    assert p.LC() == 1 and q.all_coeffs() == [1, -s2] and q.eval(x, 1) == 1 - s2 and q.eval(x, s2) == 0
    # a number of another field: the fields joined
    r = p + Poly(x, x, extension=s3)
    assert r.domain == 'QQ<sqrt(2) + sqrt(3)>' and _same_values(r.as_expr(), x**2 + x - 2)
    # a parameter: EX (SymPy: QQ<sqrt(2)>[y], not ported)
    assert (p + y).domain == 'EX'
    # other generators keep the field; a generator made a coefficient gives EX
    r = Poly(x**2 - s2*y, x, y, extension=True)
    assert Poly(r, y, x).domain == 'QQ<sqrt(2)>' and Poly(r, y, x).gens == (y, x)
    assert Poly(r, x).domain == 'EX'
    # equal polynomials over QQ and QQ<sqrt(2)> are equal (SymPy: not)
    assert Poly(x**2 - 2, x) == p and q != p


def test_division_gcd_and_factors_over_a_number_field() -> None:
    p, q = Poly(x**2 - 2, x, extension=s2), Poly(x - s2, x, extension=True)
    quotient, remainder = p.div(q)
    assert quotient.as_expr() == x + s2 and remainder.is_zero
    quotient, remainder = p.div(Poly(2*x + 1, x, extension=s2))
    assert _same_values(quotient.as_expr()*(2*x + 1) + remainder.as_expr(), x**2 - 2) and remainder.degree() == 0
    assert p.exquo(q).as_expr() == x + s2
    assert p.gcd(Poly(x**2 - 2*s2*x + 2, x, extension=True)).as_expr() == x - s2
    assert gcd(p, q) == x - s2
    assert p.lcm(q).as_expr() == x**2 - 2
    c, a, b = Poly(3*x**2 - 6, x, extension=s2).cancel(Poly(2*x - 2*s2, x, extension=True))
    assert c == 1 and a.as_expr() == 3*x + 3*s2 and b.as_expr() == 2
    assert p.resultant(q) == 0 and p.discriminant() == 8
    assert Poly(x**3 - s2*x, x, extension=True).discriminant() == 8*s2
    assert Poly(2*x**2 - 4, x, extension=s2).monic().as_expr() == x**2 - 2
    assert Poly(2*x - 2*s2, x, extension=True).primitive()[0] == 1
    c, factors = Poly((x - s2)**2*(x + 1), x, extension=True).sqf_list()
    assert c == 1 and [(g.as_expr(), k) for g, k in factors] == [(x + 1, 1), (x - s2, 2)]
    c, factors = Poly(2*x**2 - 4, x, extension=s2).factor_list()
    assert c == 2 and [g.as_expr() for g, _ in factors] == [x - s2, x + s2]
    c, factors = Poly(x**2 - 2*y**2, x, y, extension=s2).factor_list()
    assert [g.as_expr() for g, _ in factors] == [x - s2*y, x + s2*y]
    assert factor_list(Poly(x**4 + 1, x, extension=s2)) == (1, [(x**2 - s2*x + 1, 1), (x**2 + s2*x + 1, 1)])
    cube = Integer(2)**Rational(1, 3)
    c, factors = Poly(x**3 - 2, x, extension=cube).factor_list()
    assert [g.as_expr() for g, _ in factors] == [x - cube, x**2 + cube*x + cube**2]
    # every factorisation multiplies back
    for f in (x**4 + 1, x**4 - 5*x**2 + 6, (x**2 - 2)*(x**2 - 3)*x):
        poly = Poly(f, x, extension=[s2, s3])
        c, factors = poly.factor_list()
        product = Poly(c, x, extension=[s2, s3])
        for g, k in factors:
            product = product * g**k
            assert g.degree() >= 1
        assert product == poly


def test_polynomials_in_different_generators() -> None:
    # the domains were not unified: a and pi disappeared, and EX raised CoercionFailed
    a = Symbol('a')
    assert (Poly(x + 1, x)*Poly(a*y + 1, y)).as_expr() == a*x*y + a*y + x + 1
    assert (Poly(x, x) + Poly(pi*y, y)).as_expr() == x + pi*y
    assert (Poly(x, x) + Poly(s2*y, y)).as_expr() == x + s2*y
    assert (Poly(x/a, x) + Poly(y, y)).as_expr() == x/a + y
    # over one number field, whatever the generators
    total = Poly(x - s2, x, extension=True) + Poly(y - s2, y, extension=True)
    assert total.domain == 'QQ<sqrt(2)>' and total.as_expr() == x + y - 2*s2
