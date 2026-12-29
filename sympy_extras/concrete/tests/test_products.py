"""product (Product.doit) against SymPy (the oracle)."""
from __future__ import annotations

import sympy
from sympy import KroneckerDelta, Product as SympyProduct, Rational as R, exp, factorial, oo, sin

from sympy_extras.concrete.products import product
from sympy_extras.interop import to_sympy
from sympy_extras.interop import expr_from_sympy, from_sympy
from sympy_extras.core.symbol import Symbol


def from_sympy_symbol(s: sympy.Symbol) -> Symbol:
    found = from_sympy(s)
    assert isinstance(found, Symbol)
    return found

k = sympy.Symbol('k', integer=True)
n = sympy.Symbol('n', integer=True)
m = sympy.Symbol('m', integer=True, positive=True)
x, y = sympy.symbols('x y')
j = sympy.Symbol('j', integer=True)
CASES = [(k, (k, 1, n)), (x**k, (k, 1, n)), (k**2 + k, (k, 1, 3)), (2, (k, 1, n)), (k + 1, (k, 0, n)), (k**2, (k, 1, n)),
         (2*k, (k, 1, n)), (x*k, (k, 1, m)), (1 + 1/k, (k, 1, n)), (k/(k + 1), (k, 1, n)), (exp(k), (k, 1, n)),
         (k**2 - 1, (k, 2, n)), (k**3 + 2, (k, 1, n)), (sin(k), (k, 1, 4)), (SympyProduct(j, (j, 1, k)), (k, 1, 3)),
         (k, (k, 5, 3)), (k, (k, 1, 0)), (y, (k, 1, n)), (KroneckerDelta(k, j), (k, 1, n)), (k*(k + 1), (k, 1, n)),
         (2**k*k, (k, 1, n)), (x**(2*k + 1), (k, 0, n)), (k**R(1, 2), (k, 1, n)),
         (factorial(k), (k, 1, 3)), (k + x, (k, 1, n)), ((k + 1)**2/k**2, (k, 1, n))]


# deliberate differences: the rising factorials over factorials of a class whose exponents add up to 0 are the
# rational function they are (summation round, task SG): SymPy gives RisingFactorial(2, n)/factorial(n),
# factorial(n)/RisingFactorial(2, n) and their square
# The product of a delta to a symbolic n follows Karr's convention below n = 0 (the reciprocal of the factor at
# k = 0 at n = -1, sympy/sympy#32058 SP8), where SymPy's is 1
DIFFERENT = {str(1 + 1/k): 'n + 1', str(k/(k + 1)): '1/(n + 1)', str((k + 1)**2/k**2): '(n + 1)**2',
             str(KroneckerDelta(k, j)): 'Piecewise((KroneckerDelta(0, n) + KroneckerDelta(1, j)*KroneckerDelta(1, n), '
                                        'n >= 0), (1/(KroneckerDelta(-1, n)*KroneckerDelta(0, j) + KroneckerDelta(0, n)), '
                                        'True))'}


def _expected(f: sympy.Expr, sympy_value: sympy.Expr) -> str:
    return DIFFERENT.get(str(f), str(sympy_value))


def test_product_matches_sympy() -> None:
    for f, (v, lo, hi) in CASES:
        var = from_sympy(v)
        assert isinstance(var, Symbol)
        limits = (var, expr_from_sympy(sympy.sympify(lo)), expr_from_sympy(sympy.sympify(hi)))
        got = product(expr_from_sympy(f), limits)
        assert str(to_sympy(got, evaluate=False)) == _expected(f, sympy.product(f, (v, lo, hi))), (f, v, lo, hi)


def test_product_of_a_delta_over_reversed_ranges() -> None:
    # sympy/sympy#32058 SP8: KroneckerDelta(0, n) + ... was 0 at n = -1, j = 0, for the reciprocal of the factor at
    # k = 0, 1/KroneckerDelta(0, 0) = 1
    got = product(expr_from_sympy(KroneckerDelta(k, j)), (from_sympy_symbol(k), expr_from_sympy(sympy.S(1)),
                                                          expr_from_sympy(n)))
    found = to_sympy(got)
    for nv in range(-3, 4):
        for jv in range(-3, 4):
            if nv >= 0:
                expected = sympy.product(KroneckerDelta(k, jv), (k, 1, nv))
            else:
                # Karr: the reciprocal of the factors from nv + 1 to 0
                expected = 1/sympy.prod([KroneckerDelta(t, jv) for t in range(nv + 1, 1)])
            assert found.subs({n: nv, j: jv}) == expected, (nv, jv)


def test_wallis_product() -> None:
    # SymPy leaves the product of 1 - 1/(4*k**2) from 1 to oo unevaluated (it was a case of the comparison above);
    # it is Wallis' 2/pi, the quotient of gamma functions of the roots
    got = product(expr_from_sympy(1 - 1/(4*k**2)), (from_sympy_symbol(k), expr_from_sympy(sympy.S(1)),
                                                    expr_from_sympy(oo)))
    assert to_sympy(got) == 2/sympy.pi


def test_product_doit_matches_sympy() -> None:
    for f, lim in CASES[:12]:
        p = SympyProduct(f, lim)
        assert str(to_sympy(expr_from_sympy(p).doit(), evaluate=False)) == _expected(f, p.doit()), p


def test_product_of_a_polynomial_with_some_roots_not_found() -> None:
    # SymPy's Product._eval_product took the product of quo(poly, Q.as_poly(k))
    # with Q = prod((n - r)**m), a constant in k: the whole polynomial again,
    # so the native port recursed without end on k**5 - k - 1 (no root
    # found) and SymPy fails with an AttributeError on k*(k**5 - k - 1)
    from sympy_extras.concrete.expr_with_limits import Product
    from sympy_extras.core.numbers import Integer
    nk, nn = Symbol('k', integer=True), Symbol('n', integer=True)
    for f in [nk**5 - nk - 1, nk*(nk**5 - nk - 1), 3*(nk + 2)**2*(nk**5 - nk - 1),
              (nk - 1)*(nk**3 - 2)*(nk**5 - nk - 1)]:
        got = product(f, (nk, Integer(1), nn))
        assert got.has(Product), f
        for top in range(2, 5):
            want = product(f, (nk, Integer(1), Integer(top)))
            assert (got.subs(nn, Integer(top)).doit() - want).expand() == 0, (f, top)


def test_product_of_a_linear_factor_has_a_case_where_its_closed_form_is_undefined() -> None:
    # the bug: the product of a*k + 1 from 1 to n was a**n*RisingFactorial(1 + 1/a, n), undefined at a = 0, where
    # every factor is 1; that of (a + k)/(a*k + 1) was undefined there too, where it is factorial(n)
    from fractions import Fraction
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core import Symbol as CoreSymbol
    kk, nn, a = CoreSymbol('k', integer=True), CoreSymbol('n', integer=True), CoreSymbol('a')
    for term, low in ((a*kk + 1, 1), (a*kk + 1, 0), ((a + kk)/(a*kk + 1), 1), (kk/(a*kk + 1), 1)):
        closed = product(term, (kk, Integer(low), nn))
        for value in (Integer(0), Integer(2), Rational(1, 3)):
            for last in range(low, low + 5):
                direct = Fraction(1)
                for index in range(low, last + 1):
                    factor = term.subs(a, value).subs(kk, Integer(index))
                    assert isinstance(factor, Rational)
                    direct *= Fraction(int(factor.p), int(factor.q))
                got = closed.subs({a: value, nn: Integer(last)})
                assert got == Rational(direct.numerator, direct.denominator), (term, low, value, last, got)


def test_numerical_value_of_a_product_with_integer_bounds() -> None:
    # sympy/sympy#30925: Product(n, (n, 1, 4)).evalf() was the node; the factors are multiplied one by one
    from sympy_extras.core import Float, Rational, oo
    from sympy_extras.concrete.expr_with_limits import Product
    n = Symbol('n', integer=True)
    assert Product(n, (n, 1, 4)).evalf() == Float(24)
    assert Product(n, (n, 1, 0)).evalf() == Float(1)
    value = Product(1/n, (n, 1, 30)).evalf(30)
    assert abs(value - Rational(1, 265252859812191058636308480000000).evalf(30)) < Float(1e-62)
    assert isinstance(Product(1 + 1/n**2, (n, 1, oo)).evalf(), Product)
