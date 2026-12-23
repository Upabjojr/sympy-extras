"""Regression tests of the cases of the bug dump sympy/sympy#31289 which the
native polynomial layer shared, and of their siblings."""
from __future__ import annotations

from fractions import Fraction
from typing import TypeVar

import pytest

from sympy_extras.core import Integer, Symbol, sqrt
from sympy_extras.core.function import expand
from sympy_extras.matrices.domainmatrix import DomainMatrix
from sympy_extras.polys.densearith import dup_mul, dup_pow
from sympy_extras.polys.densetools import dup_integrate
from sympy_extras.polys.domains import GF, QQ, ZZ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.expressiondomain import EX, EXR
from sympy_extras.polys.domains.fractionfield import FractionField
from sympy_extras.polys.domains.galoisfield import GaloisField
from sympy_extras.polys.domains.gaussiandomains import QQ_I, ZZ_I, GaussianInteger
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import SparsePolynomialRing
from sympy_extras.polys.euclidtools import dup_discriminant
from sympy_extras.polys.sqfreetools import dup_sqf_list, dup_sqf_p, dup_sqf_part

T = TypeVar('T')
x, y, a = Symbol('x'), Symbol('y'), Symbol('a')

G3 = GF(3)
G3y = PolynomialRing(G3, 'y')
G3Y = FractionField(G3y)


def _product(content: T, factors: list[tuple[list[T], int]], K: Domain[T]) -> list[T]:
    result = [content]
    for g, k in factors:
        result = dup_mul(result, dup_pow(g, k, K), K)
    return result


def test_sqf_list_keeps_the_unit() -> None:
    # the unit of the primitive part was lost: -(x + 1)**2 over ZZ_I gave (1, [(x + 1, 2)]) (T3)
    for unit in ZZ_I.units:
        f = dup_mul([unit], [GaussianInteger(1), GaussianInteger(2), GaussianInteger(1)], ZZ_I)
        content, factors = dup_sqf_list(f, ZZ_I)
        assert content == unit
        assert factors == [([GaussianInteger(1), GaussianInteger(1)], 2)]
    # 4*(x + 1)**2*(x + y) over QQ[y] lost the 4
    Qy = PolynomialRing(QQ, 'y')
    g = PolynomialRing(Qy, 'x').from_expr(expand(4*(x + 1)**2*(x + y)))
    content_y, factors_y = dup_sqf_list(g, Qy)
    assert content_y == [4] and [k for _, k in factors_y] == [1, 2]
    assert _product(content_y, factors_y, Qy) == g


def test_square_free_over_imperfect_domains() -> None:
    # x**3 + y was (x + y)**3 over GF(3)[y] and GF(3)(y), the coefficients taken for their own cube roots (E4)
    f = [[1], [], [], [1, 0]]
    assert dup_sqf_list(f, G3y) == ([1], [(f, 1)])
    assert dup_sqf_part(f, G3y) == f
    assert dup_sqf_p(f, G3y)
    Y = G3Y.from_expr(y)
    F = [G3Y.one, G3Y.zero, G3Y.zero, Y]
    assert dup_sqf_list(F, G3Y) == (G3Y.one, [(F, 1)])
    # (x + y)**3 = x**3 + y**3 is one
    cube = dup_pow([[1], [1, 0]], 3, G3y)
    assert dup_sqf_list(cube, G3y) == ([1], [([[1], [1, 0]], 3)])
    assert not dup_sqf_p(cube, G3y)
    # inseparable and separable factors together, x**9 + y**3 = (x**3 + y)**3
    h = dup_mul(dup_mul(dup_pow(f, 2, G3y), dup_pow([[1], [1, 0]], 3, G3y), G3y), [[1], [1]], G3y)
    content, factors = dup_sqf_list(h, G3y)
    assert factors == [([[1], [1]], 1), (f, 2), ([[1], [1, 0]], 3)]
    assert _product(content, factors, G3y) == h
    assert dup_sqf_list(dup_pow(F, 3, G3Y), G3Y) == (G3Y.one, [(F, 3)])


def test_square_free_over_sparse_and_nested_domains() -> None:
    S = SparsePolynomialRing(GF(2), ['y', 'z'])
    Y, Z = S.ring.gens
    f = [S.one, S.zero, Y*Z + Y**2]
    assert dup_sqf_list(f, S) == (S.one, [(f, 1)])
    g = [S.one, Y + Z]
    assert dup_sqf_list(dup_pow(g, 4, S), S) == (S.one, [(g, 4)])
    # the square root of the generator of GF(4) is its square
    G4y = PolynomialRing(GaloisField(2, 2), 'y')
    alpha = [1, 0]
    h = [[[1]], [], [[1], [], alpha]]
    content, factors = dup_sqf_list(h, G4y)
    assert [k for _, k in factors] == [2] and _product(content, factors, G4y) == h
    SF = SparseFractionField(S)
    F = [SF.one, SF.zero, SF.new(Y, Z)]
    assert dup_sqf_list(F, SF) == (SF.one, [(F, 1)])
    square = dup_pow([SF.one, SF.new(Y, Z)], 2, SF)
    assert dup_sqf_list(square, SF) == (SF.one, [([SF.one, SF.new(Y, Z)], 2)])


def test_square_free_over_galois_fields() -> None:
    # the coefficients of GF(9) were taken for their own cube roots: x**3 + a = (x + a**3)**3
    K = GaloisField(3, 2)
    f = [[1], [], [], [1, 0]]
    content, factors = dup_sqf_list(f, K)
    assert [k for _, k in factors] == [3] and _product(content, factors, K) == f
    Q = QuotientField(G3, [1, 0, 1])
    content, factors = dup_sqf_list(f, Q)
    assert [k for _, k in factors] == [3] and _product(content, factors, Q) == f


def test_discriminant_when_the_characteristic_divides_the_degree() -> None:
    # f' has a lower degree, the resultant missed a power of the leading coefficient (E2): 1 instead of 2
    f = [2, 1, 2, 1]
    assert dup_discriminant([c % 3 for c in f], G3) == dup_discriminant(f, ZZ) % 3 == 2
    assert dup_discriminant([1, 0, 0, 1], G3) == 0
    for p, g in ((2, [3, 1, 1]), (2, [1, 1, 0, 1, 1]), (3, [2, 1, 1, 1]), (3, [2, 0, 1, 1, 1, 0, 2]),
                 (5, [3, 0, 1, 1, 2, 1])):
        assert dup_discriminant([c % p for c in g], GF(p)) == dup_discriminant(g, ZZ) % p
    Zy = PolynomialRing(ZZ, 'y')
    h = PolynomialRing(Zy, 'x').from_expr(2*x**3 + x**2 + y*x + 1)
    assert (dup_discriminant([G3y.convert(c, Zy) for c in h], G3y)
            == G3y.convert(dup_discriminant(h, Zy), Zy))


def test_hidden_zero_in_ex() -> None:
    # EX kept (a + 1)**2 - a**2 - 2*a - 1 as a nonzero element: rref of [[0, 1]] was [[nan, nan]] (M1)
    zero = (a + 1)**2 - a**2 - 2*a - 1
    assert EX.from_expr(zero) == 0 and EX.convert(zero, EX) == 0
    reduced, pivots = DomainMatrix([[EX.from_expr(zero), EX.one]], EX).rref()
    assert pivots == [1] and reduced == DomainMatrix([[EX.zero, EX.one]], EX)
    assert EXR.from_expr(1/(1 + sqrt(2)) - sqrt(2) + 1) == 0
    # the others are kept as they are given
    assert EX.from_expr((a + 1)**2) == (a + 1)**2


def test_conversions_between_characteristics() -> None:
    # 2 of GF(3) was 2 in GF(25), [2] of GF(9) and of GF(3)[y] was 2 in GF(5) (O5)
    with pytest.raises(ValueError):
        GaloisField(5, 2).convert(2, G3)
    with pytest.raises(ValueError):
        GF(5).convert([2], GaloisField(3, 2))
    with pytest.raises(ValueError):
        GF(5).convert([2], G3y)
    with pytest.raises(ValueError):
        FractionField(PolynomialRing(GF(5), 'y')).convert(G3Y.from_int(2), G3Y)
    assert GaloisField(5, 2).convert(2, GF(5)) == [2] and GF(5).convert(7, ZZ) == 2


def test_the_modulus_is_a_prime() -> None:
    # GF(9) was a "field" with the zero divisor 3 a unit (O12)
    for n in (-3, 0, 1, 4, 9, 15, 561):
        with pytest.raises(ValueError):
            GF(n)
    assert GF(2).is_unit(1) and GF(101).mul(GF(101).invert(7), 7) == 1


def test_lcm_of_zero_in_the_gaussian_integers() -> None:
    # raised ZeroDivisionError (O13)
    zero = ZZ_I.zero
    assert ZZ_I.lcm(zero, zero) == zero == ZZ_I.lcm(GaussianInteger(1, 1), zero)
    assert QQ_I.lcm(QQ_I.zero, QQ_I.zero) == QQ_I.zero


def test_fractions_to_polynomials_over_the_field() -> None:
    # x/2 of ZZ(x) was not converted to QQ[x], nor read by ZZ(x) (O9)
    Zx = PolynomialRing(ZZ, 'x')
    K = FractionField(Zx)
    half = K.from_expr(x/2)
    assert K.to_expr(half) == x/2
    assert PolynomialRing(QQ, 'x').convert(half, K) == [Fraction(1, 2), 0]
    with pytest.raises(ValueError):
        PolynomialRing(QQ, 'x').convert(K.from_expr(1/x), K)
    S = SparseFractionField(SparsePolynomialRing(ZZ, ['x']))
    Qx = SparsePolynomialRing(QQ, ['x'])
    assert Qx.to_expr(Qx.convert(S.from_expr(x/2), S)) == x/2
    # the coefficients which vanish are dropped (C2)
    Z, F = SparsePolynomialRing(ZZ, ['x']), SparsePolynomialRing(GF(7), ['x'])
    assert F.convert(Z.from_expr(7*x + 1), Z) == F.one


def test_algebraic_field_of_another_root() -> None:
    # sqrt(2) of QQ<sqrt(2)> became the generator -sqrt(2) of QQ<-sqrt(2)>
    minpoly = [Fraction(1), Fraction(0), Fraction(-2)]
    K, L = AlgebraicField(minpoly, sqrt(Integer(2))), AlgebraicField(minpoly, -sqrt(Integer(2)))
    with pytest.raises(ValueError):
        L.convert(K.from_expr(sqrt(2)), K)
    assert K.convert(K.from_expr(sqrt(2) + 1), K) == K.from_expr(sqrt(2) + 1)


def test_sparse_gcd_over_finite_and_algebraic_fields() -> None:
    # raised NotImplementedError: GF(7) is not ordered
    K = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], sqrt(Integer(2)))
    R, S = SparsePolynomialRing(GF(7), ['x', 'y']), SparsePolynomialRing(K, ['x', 'y'])
    assert R.gcd(R.from_expr(2*x + 2*y), R.from_expr(x**2 - y**2)) == R.from_expr(x + y)
    assert R.gcd(R.zero, R.from_expr(2*x + 4)) == R.from_expr(x + 2)
    assert S.gcd(S.from_expr(2*x + 2*y), S.from_expr(x**2 - y**2)) == S.from_expr(x + y)
    F = SparseFractionField(R)
    assert F.new(R.from_expr(x), R.from_expr(2*y)) == F.new(R.from_expr(4*x), R.from_expr(y))


def test_integral_with_a_zero_coefficient_in_characteristic_p() -> None:
    # 0*x**2 was divided by 3 (C1)
    assert dup_integrate([1, 0, 0, 1], 1, G3) == [1, 0, 0, 1, 0]
    with pytest.raises(ZeroDivisionError):
        dup_integrate([1, 0, 0], 1, G3)
