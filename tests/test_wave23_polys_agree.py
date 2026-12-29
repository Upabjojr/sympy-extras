"""The polynomial algorithms of the integration round 29 in the Rust port:
the cases of ``sympy_extras/polys/tests/test_round29_T1.py`` (integral bases
of curves of degree 6 and 8, Hermite normal forms modulo a polynomial, the
arithmetic of function fields, modular gcds, norms by interpolation,
Kronecker's products, Laurent series, the evaluation along Puiseux
branches) and of the traces of sums over the roots of a polynomial
(``rootoftools``), compared with Python on the same inputs."""
from __future__ import annotations

import random
from fractions import Fraction
from time import process_time
from typing import Optional

import pytest

from sympy_extras._numeric import _substituted, reliable_complex
from sympy_extras.core import Integer, Lambda, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import log
from sympy_extras.polys import densearith, densebasic, euclidtools
from sympy_extras.polys.domains import QQ, ZZ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField, kronecker_product
from sympy_extras.polys.domains.fractionfield import FracElement, FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.functionfields import Element, _hnf_modulo, _hnf_squarefree, _inverse, function_field
from sympy_extras.polys.numberfields.modgcd import dup_algebraic_gcd, dup_zz_modular_gcd
from sympy_extras.polys.numberfields.norms import dup_norm
from sympy_extras.polys.puiseux import LaurentSeries, puiseux_expansions
from sympy_extras.polys.rootoftools import RootSum
from sympy_extras.polys.tests import test_round29_T1 as known
from sympy_extras.settings import settings

from .conftest import load

rc = load("sympy_extras_rs.core")
rs_field = load("sympy_extras_rs.polys.domains.algebraicfield")
rs_euclid = load("sympy_extras_rs.polys.euclidtools")
rs_domains = load("sympy_extras_rs.polys.domains")
rs_functionfields = load("sympy_extras_rs.polys.functionfields")
rs_modgcd = load("sympy_extras_rs.polys.numberfields.modgcd")
rs_norms = load("sympy_extras_rs.polys.numberfields.norms")
rs_puiseux = load("sympy_extras_rs.polys.puiseux")

x, y = known.x, known.y
Number = list[Fraction]

#: the fields of the Python tests with their Rust versions
FIELDS = [(K, rs_field.AlgebraicField(K.minpoly, K.alpha_expr)) for K in known.FIELDS]


# ---------------------------------------------------------------------------
# function fields

@pytest.mark.parametrize('name, F', [('three_sqrt', known.THREE_SQRT), ('sqrt_fourth', known.SQRT_FOURTH),
                                     ('sqrt_cbrt', known.SQRT_CBRT)])
def test_integral_bases_of_curves_of_degree_six_and_eight(name: str, F: Expr) -> None:
    started = process_time()
    basis = rc.integral_basis(F, x, y)
    elapsed = process_time() - started
    assert str(basis) == known.EXPECTED_BASES[name]
    # (7 s, 128 s and 161 s in Python by the column echelon forms over Q[x])
    assert elapsed <= 6 * settings.time_scale, elapsed


@pytest.mark.parametrize('F', [y**2 - x**3, x*y**2 - 1, x**3*y**2 - x - 1, y**3 - x**2*(x + 1), x**2*y**3 - x*y - 1,
                               (x + 1)**2*y**4 - x, y**4 - x**2*(x - 1)**3, x**4*y**3 + x*y**2 - 1])
def test_bases_of_small_curves(F: Expr) -> None:
    E = function_field(F, x, y, QQ)
    normal = E.normal_basis()
    expected = ([w.as_expr() for w in E.integral_basis()], [w.as_expr() for w in E.local_basis_at_infinity()],
                [w.as_expr() for w in normal], [E.pole_order_at_infinity(w) for w in normal])
    assert rc.function_field_bases(F, x, y) == expected


def test_hermite_forms_modulo_a_squarefree_polynomial() -> None:
    rng = random.Random(29)
    R = PolynomialRing(QQ, 'x')
    for _ in range(60):
        factors: list[list[Fraction]] = []
        D = R.one
        for _ in range(rng.randint(1, 4)):
            f = [Fraction(1), Fraction(rng.randint(-6, 6))] if rng.random() < 0.7 else \
                [Fraction(1), Fraction(0), Fraction(rng.choice([1, 2, 3, 5]))]
            if densebasic.dup_degree(R.gcd(D, f)) == 0:
                factors.append(f)
                D = R.mul(D, f)
        m = rng.randint(1, 5)
        rows = known._random_polynomial_rows(rng, R, D, factors, m)
        expected = _hnf_squarefree(rows, D, m, R, QQ)
        assert rs_functionfields.hnf_squarefree(rows, D, m) == expected, (D, rows)
        assert rs_functionfields.hnf_modulo(rows, D, m) == expected, (D, rows)
        # a modulus which is not squarefree: the Euclidean algorithm only
        square = R.mul(D, D)
        assert rs_functionfields.hnf_modulo(rows, square, m) == _hnf_modulo(rows, square, m, R, QQ), (D, rows)


def _same_fractions(found: list[FracElement[Fraction]], expected: list[FracElement[Fraction]]) -> bool:
    return [(c.numer, c.denom) for c in found] == [(c.numer, c.denom) for c in expected]


def test_function_field_products_and_inverses() -> None:
    rng = random.Random(7)
    for F in [y**3 - x**2*(x + 1), x*y**2 - 1, known.SQRT_CBRT]:
        E = function_field(F, x, y, QQ)
        for _ in range(4):
            coefficients: list[FracElement[Fraction]] = []
            for _ in range(E.n):
                numerator = [Fraction(rng.randint(-5, 5)) for _ in range(rng.randint(0, 3))]
                denominator = [Fraction(1)] + [Fraction(rng.randint(-3, 3)) for _ in range(rng.randint(0, 2))]
                coefficients.append(E.Kx.new(densebasic.dup_strip(numerator, QQ), denominator))
            a, b = Element(E, coefficients), Element(E, list(reversed(coefficients)))
            if a.is_zero():
                with pytest.raises(ZeroDivisionError):
                    rs_functionfields.product_and_inverse(F, x, y, a.coefficients, b.coefficients)
                continue
            product, inverse = rs_functionfields.product_and_inverse(F, x, y, a.coefficients, b.coefficients)
            assert _same_fractions(product, (a * b).coefficients), (F, a, b)
            assert _same_fractions(inverse, a.inverse().coefficients), (F, a)


def test_a_zero_divisor_of_a_reducible_curve() -> None:
    # y**2 - x**2 = (y - x) (y + x)
    F = y**2 - x**2
    E = function_field(F, x, y, QQ)
    a = E.element(y - x)
    with pytest.raises(ZeroDivisionError):
        a.inverse()
    with pytest.raises(ZeroDivisionError):
        rs_functionfields.product_and_inverse(F, x, y, a.coefficients, a.coefficients)


def test_inverse_of_a_matrix_of_rational_functions() -> None:
    F = FractionField(PolynomialRing(QQ, 'x'))
    rng = random.Random(3)
    for n in [1, 2, 3, 4, 2, 3]:
        M = [[F.new(densebasic.dup_strip([Fraction(rng.randint(-4, 4)), Fraction(rng.randint(-4, 4))], QQ),
                    [Fraction(1), Fraction(rng.randint(1, 3))]) for _ in range(n)] for _ in range(n)]
        try:
            expected = _inverse(M, F)
        except ZeroDivisionError:
            with pytest.raises(ZeroDivisionError):
                rs_functionfields.inverse_matrix(M)
            continue
        found = rs_functionfields.inverse_matrix(M)
        assert all(_same_fractions(u, v) for u, v in zip(found, expected)), M


# ---------------------------------------------------------------------------
# number fields and the integers

def test_modular_gcd_over_number_fields() -> None:
    rng = random.Random(61)
    for trial in range(120):
        K, rs = FIELDS[trial % len(FIELDS)]
        f, g = (known._polynomial(rng, K, rng.randint(1, 6)) for _ in range(2))
        if trial % 2:
            h = known._polynomial(rng, K, rng.randint(2, 4))
            if h:
                f, g = densearith.dup_mul(f, h, K), densearith.dup_mul(g, h, K)
        if not f and not g:
            continue
        expected = euclidtools.dup_gcd(f, g, K)
        assert rs.gcd_dense(f, g) == expected, (K, f, g)
        assert rs_modgcd.dup_algebraic_gcd(f, g, rs) == dup_algebraic_gcd(f, g, K), (K, f, g)
        assert rs.lcm_dense(f, g) == euclidtools.dup_lcm(f, g, K), (K, f, g)


def test_norms_by_interpolation() -> None:
    rng = random.Random(17)
    ft = load("sympy_extras_rs.polys.factortools")
    for trial in range(60):
        K, rs = FIELDS[trial % len(FIELDS)]
        f = known._polynomial(rng, K, rng.randint(1, 5 if K.degree < 8 else 3))
        expected = dup_norm(f, K)
        assert rs_norms.dup_norm(f, rs) == expected, (K, f)
        assert ft.dup_ext_norm(f, rs) == expected, (K, f)


def test_modular_gcd_over_the_integers() -> None:
    rng = random.Random(23)

    def polynomial(length: int, size: int) -> list[int]:
        return densebasic.dup_strip([rng.randint(-size, size) for _ in range(length)], ZZ)

    for trial in range(200):
        f, g = polynomial(rng.randint(1, 10), 10**rng.randint(1, 30)), polynomial(rng.randint(1, 10), 10**30)
        if not f or not g:
            continue
        if trial % 2:
            h = polynomial(rng.randint(2, 6), 10**rng.randint(1, 20))
            if h:
                f, g = densearith.dup_mul(f, h, ZZ), densearith.dup_mul(g, h, ZZ)
        if trial % 5 == 0:
            f = [rng.randint(2, 10**6) * v for v in f]
        expected = dup_zz_modular_gcd(f, g)
        assert rs_modgcd.dup_zz_modular_gcd(f, g) == expected, (f, g)
        assert rs_euclid.dup_subresultant_gcd(f, g, rs_domains.ZZ) == expected, (f, g)
        assert rs_euclid.dup_gcd(f, g, rs_domains.ZZ) == expected, (f, g)
    # the gcd of a polynomial of degree 60 and its derivative: seconds by the
    # subresultants
    f = [rng.randint(1, 2**300)] + [rng.randint(-2**300, 2**300) for _ in range(60)]
    derivative = [c * (60 - i) for i, c in enumerate(f[:-1])]
    started = process_time()
    assert rs_euclid.dup_gcd(f, derivative, rs_domains.ZZ) == [1]
    assert process_time() - started <= 0.5 * settings.time_scale


def test_products_and_divisions_over_number_fields() -> None:
    rng = random.Random(5)
    big = 10**40
    cases: list[tuple[list[list[int]], list[list[int]], int, int]] = [
        ([[1, 2], [3]], [[-1, 1], [0, 5]], 2, 3), ([[big, -big]], [[-big, big]], 2, 1),
        ([[1], [], [-7]], [[2], [5]], 1, 9), ([[], []], [[1, 1]], 2, 2)]
    for a, b, k, count in cases:
        assert rs_norms.kronecker_product(a, b, k, count) == kronecker_product(a, b, k, count)
    for trial in range(200):
        K, rs = FIELDS[trial % len(FIELDS)]
        f, g = (known._polynomial(rng, K, rng.randint(1, 9)) for _ in range(2))
        assert rs.dense_mul(f, g) == K.dense_mul(f, g), (K, f, g)
        if g:
            assert rs.dense_div(f, g) == K.dense_div(f, g), (K, f, g)
        else:
            with pytest.raises(ZeroDivisionError):
                rs.dense_div(f, g)
        for c in f:
            assert rs.cleared(c) == K.cleared(c)
        coordinates = [rng.randint(-50, 50) for _ in range(rng.randint(0, 2 * K.degree + 1))]
        assert rs.from_cleared(coordinates, 6) == K.from_cleared(coordinates, 6), (K, coordinates)


# ---------------------------------------------------------------------------
# Laurent series and Puiseux branches

def test_series_products_and_inverses() -> None:
    rng = random.Random(3)

    def series(K: AlgebraicField) -> LaurentSeries:
        v, length = rng.randint(-5, 5), rng.randint(1, 12)
        terms = {v + i * rng.choice([1, 1, 2]): known._element(rng, K) for i in range(length) if rng.random() < 0.8}
        order: Optional[int] = rng.choice([None, v + 3 * length, v + length])
        return LaurentSeries(K, terms, order)

    for trial in range(200):
        K, rs = FIELDS[trial % len(FIELDS)]
        a, b = series(K), series(K)
        c = a * b
        assert rs_puiseux.series_product(rs, a.terms, a.order, b.terms, b.order) == (c.terms, c.order), (K, a, b)
        order = rng.randint(1, 10)
        if a.terms:
            inverse = a.inverse(order)
            assert rs_puiseux.series_inverse(rs, a.terms, a.order, order) == (inverse.terms, inverse.order), (K, a)
        else:
            with pytest.raises(ZeroDivisionError):
                rs_puiseux.series_inverse(rs, a.terms, a.order, order)


@pytest.mark.parametrize('F, point', [
    (y**3 - x**2*(x + 1), Integer(0)), (y**3 - x**2*(x + 1), Integer(-1)), (y**3 - x**2*(x + 1), oo),
    (y**2 - 2 - x, Integer(0)), (y**2 - x**3 - x, sqrt(Integer(2))), (y**4 + (x**2 + x)*y - x**2, Integer(0))])
def test_evaluation_along_branches(F: Expr, point: Expr) -> None:
    branches = puiseux_expansions(F, x, y, point, order=6)
    orders: list[Optional[int]] = [None, 3, 5]
    for G in [y**3 - x**2*(x + 1), (x + 1)**3*y**2 + 2*x*y - 5, x**4*y + Rational(3, 7), y**4 + (x**2 + x)*y - x**2,
              x**3 - 2*x]:
        expected = []
        for branch in branches:
            values = [branch.evaluate_expr(G, order) for order in orders]
            expected.append([(s.terms, s.order) for s in values])
        assert rs_puiseux.evaluate_along_branches(F, x, y, point, 6, G, orders) == expected, G


# ---------------------------------------------------------------------------
# sums over the roots of a polynomial

t = Symbol('t')
S = sqrt(x**2 + 1)


def _root_sum(op: str, *args: Basic) -> Basic:
    found = rc.logic_call('root_sum', [Symbol(op), *args])
    assert isinstance(found, Basic)
    return found


SUMS: list[RootSum] = [
    RootSum(t**3 - t - 1, Lambda(t, t*log(x + t*S)), t),
    RootSum(3*t**3 - t + 1, Lambda(t, t*log(S + t)), t),
    RootSum(t**4 + 1, Lambda(t, log(x - t*S)), t),
    RootSum(961*t**6 - 279*t**4 + 28*t**2 - 1, Lambda(t, t*log(S + t*x)/2), t),
    # rational functions of the symbols: the factored trace over EX
    RootSum(t**3 - t - 1, Lambda(t, t*log(x + t)), t),
    # a number which is not rational in the function: the path of EX
    RootSum(t**3 - 2, Lambda(t, t*log(x + sqrt(Integer(2))*t)), t),
]


@pytest.mark.parametrize('index', range(len(SUMS)))
def test_derivatives_of_sums_over_the_roots(index: int) -> None:
    s = SUMS[index]
    expected = diff(s, x)
    found = _root_sum('diff', s, x)
    assert str(found) == str(expected)
    assert not found.has(RootSum)


#: a function of degree eight in two nested radicals, whose trace is a
#: determinant with too many terms
R1, R2 = sqrt(x), sqrt(1 - sqrt(x))
LARGE = RootSum(t**8 - t**3 + 2, Lambda(t, t*log((t**3*R1 + t*R2 + x)*R2 + t**5*R1**3 + x**2*R2**3 + 1)), t)


def test_large_sums_over_the_roots_stay_nodes() -> None:
    expected = diff(LARGE, x)
    started = process_time()
    found = _root_sum('diff', LARGE, x)
    assert process_time() - started <= 20 * settings.time_scale
    assert expected.has(RootSum) and found.has(RootSum)
    assert str(found) == str(expected)
    # the values are taken at the numerical roots
    for point in (Rational(3, 10), Rational(5, 7)):
        pairs = Tuple(Tuple(x, point))
        value = reliable_complex(expected, 15, {x: point})
        got = rc.logic_call('reliable', [Symbol('complex'), found, Integer(15), pairs])
        assert value is not None and len(got.args) == 2, point
        assert abs(complex(float(got.args[0]), float(got.args[1])) - value) <= 1e-12 * max(1.0, abs(value))


def test_the_substitution_keeps_the_sums_over_the_roots() -> None:
    rule: dict[Basic, Basic] = {x: Rational(1, 3)}
    for s in [SUMS[0], RootSum(t**3 - t - 1, Lambda(t, 1/(t*S + x)), t), LARGE]:
        expected = _substituted(s, rule, {})
        found = rc.logic_call('reliable', [Symbol('substituted'), s, Integer(15), Tuple(Tuple(x, Rational(1, 3)))])
        assert isinstance(expected, RootSum) and str(found) == str(expected), s
