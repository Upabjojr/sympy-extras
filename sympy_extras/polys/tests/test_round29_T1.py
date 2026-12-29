"""Integration round, task T1: the speed of function fields and number
fields.

The integral bases of curves of degree 6 and 8 in a fraction of a second
(seconds to minutes before), checked by integrality, the discriminant and
the Puiseux expansions; and the faster arithmetic giving the same results
as the plain algorithms: the Hermite normal forms modulo a squarefree
polynomial, products and inverses in a function field, the modular gcd
over number fields, the products of polynomials and series over number
fields by Kronecker's substitution, the norms of polynomials over number
fields by interpolation, the modular gcd over the integers, the
evaluation of polynomials along Puiseux branches. Pure-Python arithmetic,
no SymPy."""
from __future__ import annotations

import random
from fractions import Fraction
from time import process_time
from typing import Optional

from sympy_extras.core import Integer, Symbol, oo, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.polys import densearith, densebasic, densetools, euclidtools
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField, kronecker_product
from sympy_extras.polys.domains.fractionfield import FracElement, FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.functionfields import (Element, FunctionField, _hnf_modulo, _hnf_squarefree, _inverse,
                                               function_field)
from sympy_extras.polys.domains.integerring import ZZ
from sympy_extras.polys.numberfields.modgcd import dup_algebraic_gcd, dup_zz_modular_gcd
from sympy_extras.polys.numberfields.norms import dup_norm
from sympy_extras.polys.puiseux import (RATIONALS, LaurentSeries, PuiseuxExpansion, curve_from_expr,
                                        field_from_polynomial, puiseux_expansions)
from sympy_extras.polys.tests.test_functionfields_native import _is_maximal_at
from sympy_extras.settings import settings

x, y = Symbol('x'), Symbol('y')

Number = list[Fraction]

# the minimal polynomials of sqrt(x) + sqrt(x + 1) + sqrt(x + 2),
# sqrt(x + 1) + x**(1/4) and sqrt(x) + (x + 1)**(1/3) over QQ(x)
THREE_SQRT = (9*x**4 - 28*x**3*y**2 + 36*x**3 + 30*x**2*y**4 - 84*x**2*y**2 + 30*x**2 - 12*x*y**6 + 60*x*y**4
              - 68*x*y**2 - 12*x + y**8 - 12*y**6 + 38*y**4 - 12*y**2 + 1)
SQRT_FOURTH = (x**4 - 4*x**3*y**2 + 2*x**3 + 6*x**2*y**4 - 24*x**2*y**2 + 3*x**2 - 4*x*y**6 + 10*x*y**4
               - 24*x*y**2 + 2*x + y**8 - 4*y**6 + 6*y**4 - 4*y**2 + 1)
SQRT_CBRT = (-x**3 + 3*x**2*y**2 - 6*x**2*y + x**2 - 3*x*y**4 - 2*x*y**3 - 6*x*y + 2*x + y**6 - 2*y**3 + 1)

# the bases of the code before the round, computed there in 7 s, 128 s and
# 161 s of processor time
EXPECTED_BASES = {
    'three_sqrt': '[1, y**2, y**3, y**4, y**5, y**6, (-9*x*y**7/256 - 27*x*y**3/16 - 9*y**7/256 + 9*y**5/16'
                  ' - 27*y**3/16 + y)/(x**2 + 2*x - 1/3), y**7]',
    'sqrt_fourth': '[y**2, y**3, y**4, y**5, (4*x*y**6/5 - 4*x*y**4/5 + 76*x*y**2/25 + 29*y**6/25 - 9*y**4/5'
                   ' + 19*y**2/5 + 1)/(x**2 + 9*x/4 + 1), y**6, (439*x**3*y**7/500 - 31*x**3*y**5/25'
                   ' + 76*x**3*y**3/25 + 4427*x**2*y**7/2000 - 359*x**2*y**5/100 + 956*x**2*y**3/125'
                   ' + 4427*x*y**7/2000 - 96*x*y**5/25 + 3949*x*y**3/500 + 699*y**7/500 - 13*y**5/5'
                   ' + 576*y**3/125 + y)/(x**4 + 13*x**3/4 + 17*x**2/4 + 13*x/4 + 1), y**7]',
    'sqrt_cbrt': '[y, y**2, y**3, y**4, (8*x**2*y**5/9 - 128*x**2*y**4/273 + 80*x**2*y**3/91'
                 ' - 128*x**2*y**2/63 + 424*x**2*y/273 + 81*x*y**5/728 + 10*x*y**4/273 - 185*x*y**3/364'
                 ' - 6*x*y**2/7 - 1961*x*y/2184 + 657*y**5/728 - 27*y**4/91 + 5*y**3/4 - 12*y**2/7'
                 ' + 477*y/728 + 1)/(x**3 + 27*x**2/64 + 27*x/32 + 27/64), y**5]',
}


def _check_basis(F: Expr, points: list[Fraction]) -> tuple[FunctionField[Fraction], float]:
    """The integral basis of the curve ``F`` with the seconds it took,
    checked: integral elements, the discriminant of the curve the
    discriminant of the basis times a square, maximal at ``points`` by
    the Puiseux expansions."""
    E = function_field(F, x, y, QQ)
    started = process_time()
    basis = E.integral_basis()
    elapsed = process_time() - started
    assert len(basis) == E.n
    for w in basis:
        assert E.is_integral(w), (F, w)
    power = [Element(E, [E.Kx.zero] * k + [E.Kx.one]) for k in range(E.n)]
    quotient = E.Kx.quo(E.discriminant(power), E.discriminant(basis))
    assert len(quotient.denom) == 1
    index = densebasic.dup_degree(quotient.numer)
    assert index > 0 and index % 2 == 0
    for point in points:
        assert _is_maximal_at(E, basis, point), (F, point)
    return E, elapsed


def test_integral_bases_of_curves_of_degree_six_and_eight() -> None:
    # Trager's algorithm modulo the square factors of the discriminant:
    # the column echelon forms over Q[x] before took 7 s, 128 s and 161 s;
    # now a fraction of a second each
    zero, minus_one, minus_two = Fraction(0), Fraction(-1), Fraction(-2)
    total = 0.0
    for name, F, points in [('three_sqrt', THREE_SQRT, [zero, minus_one, minus_two]),
                            ('sqrt_fourth', SQRT_FOURTH, [zero, minus_one]),
                            ('sqrt_cbrt', SQRT_CBRT, [zero, minus_one])]:
        E, elapsed = _check_basis(F, points)
        total += elapsed
        assert str([w.as_expr() for w in E.integral_basis()]) == EXPECTED_BASES[name]
    assert total <= 6 * settings.time_scale, total


def _random_polynomial_rows(rng: random.Random, R: PolynomialRing[Fraction], D: list[Fraction],
                            factors: list[list[Fraction]], m: int) -> list[list[list[Fraction]]]:
    rows = []
    for _ in range(rng.randint(1, 8)):
        row: list[list[Fraction]] = []
        for _ in range(m):
            if rng.random() < 0.3:
                row.append(R.zero)
                continue
            p = densebasic.dup_strip([Fraction(rng.randint(-9, 9), rng.choice([1, 2, 3]))
                                      for _ in range(rng.randint(1, len(D)))], QQ)
            if rng.random() < 0.5:
                # a multiple of a factor of D: a zero divisor modulo D
                p = R.rem(R.mul(p, rng.choice(factors)), D)
            row.append(p)
        rows.append(row)
    return rows


def test_hermite_forms_modulo_a_squarefree_polynomial() -> None:
    # the Gaussian elimination over K[x]/(D) with the splittings of D and
    # the Chinese remainder theorem give the Hermite normal form of the
    # Euclidean algorithm (it is unique)
    rng = random.Random(29)
    R = PolynomialRing(QQ, 'x')
    for _ in range(150):
        factors: list[list[Fraction]] = []
        D = R.one
        for _ in range(rng.randint(1, 4)):
            f = [Fraction(1), Fraction(rng.randint(-6, 6))] if rng.random() < 0.7 else \
                [Fraction(1), Fraction(0), Fraction(rng.choice([1, 2, 3, 5]))]
            if densebasic.dup_degree(R.gcd(D, f)) == 0:
                factors.append(f)
                D = R.mul(D, f)
        m = rng.randint(1, 5)
        rows = _random_polynomial_rows(rng, R, D, factors, m)
        assert _hnf_squarefree(rows, D, m, R, QQ) == _hnf_modulo(rows, D, m, R, QQ), (D, rows)


def _naive_product(E: FunctionField[Fraction], a: Element[Fraction], b: Element[Fraction]) -> Element[Fraction]:
    Kx = E.Kx
    product = [Kx.zero] * (2 * E.n - 1)
    for i, u in enumerate(a.coefficients):
        for j, v in enumerate(b.coefficients):
            product[i + j] = Kx.add(product[i + j], Kx.mul(u, v))
    return Element(E, E.reduce(product))


def test_function_field_products_and_inverses() -> None:
    # products over common denominators and inverses by fraction-free
    # elimination: the same elements as the arithmetic of fractions
    rng = random.Random(7)
    for F in [y**3 - x**2 * (x + 1), x * y**2 - 1, SQRT_CBRT]:
        E = function_field(F, x, y, QQ)
        Kx = E.Kx
        for _ in range(8):
            coefficients = []
            for _ in range(E.n):
                numerator = [Fraction(rng.randint(-5, 5)) for _ in range(rng.randint(0, 3))]
                denominator = [Fraction(1)] + [Fraction(rng.randint(-3, 3)) for _ in range(rng.randint(0, 2))]
                coefficients.append(Kx.new(densebasic.dup_strip(numerator, QQ), denominator))
            a = Element(E, coefficients)
            b = Element(E, list(reversed(coefficients)))
            assert a * b == _naive_product(E, a, b)
            if not a.is_zero():
                assert a * a.inverse() == E.one()


def test_inverse_of_a_matrix_of_rational_functions() -> None:
    R = PolynomialRing(QQ, 'x')
    F = FractionField(R)
    rng = random.Random(3)
    for n in range(1, 5):
        M: list[list[FracElement[Fraction]]] = [
            [F.new(densebasic.dup_strip([Fraction(rng.randint(-4, 4)), Fraction(rng.randint(-4, 4))], QQ),
                   [Fraction(1), Fraction(rng.randint(1, 3))]) for _ in range(n)] for _ in range(n)]
        try:
            inverse = _inverse(M, F)
        except ZeroDivisionError:
            continue
        for i in range(n):
            for j in range(n):
                total = F.zero
                for k in range(n):
                    total = F.add(total, F.mul(M[i][k], inverse[k][j]))
                assert total == (F.one if i == j else F.zero)


FIELDS: list[AlgebraicField] = [
    RATIONALS,
    field_from_polynomial([Fraction(1), Fraction(0), Fraction(-2)]),
    field_from_polynomial([Fraction(3), Fraction(0), Fraction(0), Fraction(-3), Fraction(1)]),
    # a residue field met in the integration on curves: not monic over ZZ
    field_from_polynomial([Fraction(c) for c in [16384, 0, 20480, 0, 6656, 0, 160, 0, 289]]),
]


def _element(rng: random.Random, K: AlgebraicField) -> Number:
    if rng.random() < 0.2:
        return K.zero
    return K.from_cleared([rng.randint(-200, 200) for _ in range(K.degree)], rng.choice([1, 1, 2, 3, 7, 12]))


def _polynomial(rng: random.Random, K: AlgebraicField, length: int) -> list[Number]:
    return densebasic.dup_strip([_element(rng, K) for _ in range(length)], K)


def test_modular_gcd_over_number_fields() -> None:
    # the monic gcd of the Euclidean algorithm, with a common factor
    # planted half of the time
    rng = random.Random(61)
    for trial in range(120):
        K = FIELDS[trial % len(FIELDS)]
        f, g = _polynomial(rng, K, rng.randint(1, 6)), _polynomial(rng, K, rng.randint(1, 6))
        if trial % 2:
            h = _polynomial(rng, K, rng.randint(2, 4))
            if h:
                f, g = densearith.dup_mul(f, h, K), densearith.dup_mul(g, h, K)
        expected = euclidtools.dup_euclid(f, g, K) if f or g else []
        assert euclidtools.dup_gcd(f, g, K) == expected, (K, f, g)
        if f and g:
            assert dup_algebraic_gcd(f, g, K) == expected, (K, f, g)
            lcm = euclidtools.dup_lcm(f, g, K)
            assert lcm == densetools.dup_monic(densearith.dup_exquo(densearith.dup_mul(f, g, K), expected, K), K)


def _norm_by_resultant(f: list[Number], K: AlgebraicField) -> list[Fraction]:
    """The resultant in ``alpha`` over ``QQ[x]`` (the code before the
    round)."""
    R = PolynomialRing(QQ, 'x')
    n = len(f) - 1
    by_alpha: list[list[Fraction]] = [[] for _ in range(K.degree)]
    for i, c in enumerate(f):
        for j, a in enumerate(c):
            k = len(c) - 1 - j
            by_alpha[K.degree - 1 - k] = densearith.dup_add_term(by_alpha[K.degree - 1 - k], a, n - i, QQ)
    m_x: list[list[Fraction]] = [[c] if c else [] for c in K.minpoly]
    return euclidtools.dup_resultant(m_x, densebasic.dup_strip(by_alpha, R), R)


def test_norms_by_interpolation() -> None:
    rng = random.Random(17)
    for trial in range(60):
        K = FIELDS[trial % len(FIELDS)]
        f = _polynomial(rng, K, rng.randint(1, 5 if K.degree < 8 else 3))
        assert dup_norm(f, K) == (_norm_by_resultant(f, K) if f else [])


def test_modular_gcd_over_the_integers() -> None:
    # the gcd of the contents times the primitive gcd with a positive
    # leading coefficient, as by the subresultants
    rng = random.Random(23)

    def polynomial(length: int, size: int) -> list[int]:
        return densebasic.dup_strip([rng.randint(-size, size) for _ in range(length)], ZZ)

    for trial in range(300):
        f, g = polynomial(rng.randint(1, 10), 10**rng.randint(1, 30)), polynomial(rng.randint(1, 10), 10**30)
        if not f or not g:
            continue
        if trial % 2:
            h = polynomial(rng.randint(2, 6), 10**rng.randint(1, 20))
            if h:
                f, g = densearith.dup_mul(f, h, ZZ), densearith.dup_mul(g, h, ZZ)
        if trial % 5 == 0:
            f = [rng.randint(2, 10**6) * v for v in f]
        expected = euclidtools.dup_subresultant_gcd(f, g, ZZ)
        assert dup_zz_modular_gcd(f, g) == expected, (f, g)
        assert euclidtools.dup_gcd(f, g, ZZ) == expected
    # the gcd of a polynomial of degree 60 and its derivative: seconds by
    # the subresultants, milliseconds now
    f = [rng.randint(1, 2**300)] + [rng.randint(-2**300, 2**300) for _ in range(60)]
    derivative = [c * (60 - i) for i, c in enumerate(f[:-1])]
    started = process_time()
    assert euclidtools.dup_gcd(f, derivative, ZZ) == [1]
    assert process_time() - started <= 0.5 * settings.time_scale


def test_products_and_divisions_over_number_fields() -> None:
    # Kronecker's substitution: the coefficients of the schoolbook product
    rng = random.Random(5)
    assert kronecker_product([[1, 2], [3]], [[-1, 1], [0, 5]], 2, 3) == [[-1, -1, 2], [0, 2, 13], [0, 0, 15]]
    big = 10**40
    assert kronecker_product([[big, -big]], [[-big, big]], 2, 1) == [[-big**2, 2 * big**2, -big**2]]
    for trial in range(200):
        K = FIELDS[trial % len(FIELDS)]
        f, g = _polynomial(rng, K, rng.randint(1, 9)), _polynomial(rng, K, rng.randint(1, 9))
        school: list[Number] = []
        if f and g:
            school = [K.zero] * (len(f) + len(g) - 1)
            for i, a in enumerate(f):
                for j, b in enumerate(g):
                    school[i + j] = K.add(school[i + j], K.mul(a, b))
        assert K.dense_mul(f, g) == school
        if g:
            remainder = _polynomial(rng, K, len(g) - 1)
            assert K.dense_div(densearith.dup_add(school, remainder, K), g) == (f, remainder)


def _naive_series_product(a: LaurentSeries, b: LaurentSeries, order: Optional[int], K: AlgebraicField
                          ) -> dict[int, Number]:
    terms: dict[int, Number] = {}
    for j, c in a.terms.items():
        for k, d in b.terms.items():
            if order is None or j + k < order:
                terms[j + k] = K.add(terms.get(j + k, K.zero), K.mul(c, d))
    return {k: v for k, v in terms.items() if v}


def test_series_products_and_inverses() -> None:
    rng = random.Random(3)
    for trial in range(200):
        K = FIELDS[trial % len(FIELDS)]

        def series() -> LaurentSeries:
            v, length = rng.randint(-5, 5), rng.randint(1, 12)
            terms = {v + i * rng.choice([1, 1, 2]): _element(rng, K) for i in range(length) if rng.random() < 0.8}
            return LaurentSeries(K, terms, rng.choice([None, v + 3 * length, v + length]))

        a, b = series(), series()
        c = a * b
        assert c.terms == _naive_series_product(a, b, c.order, K)
        if a.terms:
            order = rng.randint(1, 10)
            product = a * a.inverse(order)
            assert all((k == 0 and v == K.one) or not v for k, v in product.terms.items())


def _reference_evaluate(branch: PuiseuxExpansion, p: dict[int, dict[int, Number]], order: Optional[int]
                        ) -> LaurentSeries:
    """The evaluation by Horner's rule on the full series (the code
    before the round)."""
    K = branch.field
    xs = branch.x_series()
    ys = branch.series if order is None else branch.series.truncated(order)
    total = LaurentSeries.constant(K, K.zero)
    for i in range(max(p, default=0), -1, -1):
        inner = LaurentSeries.constant(K, K.zero)
        coefficients = p.get(i, {})
        for k in range(max(coefficients, default=0), -1, -1):
            c = coefficients.get(k)
            inner = inner * xs + LaurentSeries.constant(K, K.zero if c is None else branch.embedding(c))
        total = total * ys + inner
    return total


def test_evaluation_along_branches() -> None:
    # the truncated Horner steps and the Taylor shift over the integers
    # give the terms and the order of the plain evaluation
    polynomials = [y**3 - x**2 * (x + 1), (x + 1)**3 * y**2 + 2 * x * y - 5, x**4 * y + Integer(3) / 7,
                   y**4 + (x**2 + x) * y - x**2]
    for F, point in [(y**3 - x**2 * (x + 1), Integer(0)), (y**3 - x**2 * (x + 1), Integer(-1)),
                     (y**3 - x**2 * (x + 1), oo), (y**2 - 2 - x, Integer(0)), (y**2 - x**3 - x, sqrt(Integer(2))),
                     (y**4 + (x**2 + x) * y - x**2, Integer(0))]:
        for branch in puiseux_expansions(F, x, y, point, order=6):
            for G in polynomials:
                p = curve_from_expr(G, x, y, RATIONALS)
                for order in [None, 3, 5]:
                    found = branch.evaluate(p, order)
                    expected = _reference_evaluate(branch, p, order)
                    assert (found.terms, found.order) == (expected.terms, expected.order), (F, point, G, order)
