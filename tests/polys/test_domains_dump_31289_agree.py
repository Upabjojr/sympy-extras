"""The corrections of the native polynomial layer after the bug dump
sympy/sympy#31289 on both implementations: the square-free decomposition
with units and over imperfect domains, the discriminants in characteristic
``p``, the hidden zeros of ``EX``, the prime moduli, the canonical units
over ``GF(p)``. The conversions between domains, which have no binding,
are tested in the Rust modules."""

from __future__ import annotations

import random
from fractions import Fraction
from typing import Any, Callable

import pytest

from ..conftest import load, stable_seed


def mod(impl: str, name: str) -> Any:
    return load(impl + ".polys." + name)


def normal(value: Any) -> Any:
    """Fractions of polynomials as pairs, recursively."""
    if hasattr(value, "numer") and hasattr(value, "denom") and not isinstance(value, Fraction):
        return ("frac", normal(value.numer), normal(value.denom))
    if isinstance(value, (list, tuple)):
        return type(value)(normal(v) for v in value)
    return value


def outcome(call: Callable[[], Any]) -> Any:
    try:
        return ("ok", normal(call()))
    except (ValueError, ZeroDivisionError, NotImplementedError) as e:
        return ("raises", type(e).__name__)


def poly_ring(impl: str, kind: str) -> Any:
    d = mod(impl, "domains")
    ground = d.GF(int(kind[3:-1])) if kind.startswith("GF(") else getattr(d, kind)
    return mod(impl, "domains.polynomialring").PolynomialRing(ground, 'y')


def frac_field(impl: str, kind: str) -> Any:
    return mod(impl, "domains.fractionfield").FractionField(poly_ring(impl, kind))


def product(impl: str, content: Any, factors: list[tuple[Any, int]], K: Any) -> Any:
    a = mod(impl, "densearith")
    result = [content]
    for g, k in factors:
        result = a.dup_mul(result, a.dup_pow(g, k, K), K)
    return result


def test_sqf_list_keeps_the_unit(impl: str) -> None:
    g = mod(impl, "domains.gaussiandomains")
    sqf, G = mod(impl, "sqfreetools"), g.GaussianInteger
    for unit in (G(1), G(-1), G(0, 1), G(0, -1)):
        f = mod(impl, "densearith").dup_mul([unit], [G(1), G(2), G(1)], g.ZZ_I)
        content, factors = sqf.dup_sqf_list(f, g.ZZ_I)
        assert content == unit and factors == [([G(1), G(1)], 2)]
    # 4*(x + 1)**2*(x + y) over QQ[y] lost the 4
    Qy = poly_ring(impl, "QQ")
    q = Fraction
    f = product(impl, [q(4)], [([[q(1)], [q(1)]], 2), ([[q(1)], [q(1), q(0)]], 1)], Qy)
    content, factors = sqf.dup_sqf_list(f, Qy)
    assert content == [4] and [k for _, k in factors] == [1, 2]
    assert product(impl, content, factors, Qy) == f


def test_square_free_over_imperfect_domains(impl: str) -> None:
    sqf = mod(impl, "sqfreetools")
    G3y, G3Y = poly_ring(impl, "GF(3)"), frac_field(impl, "GF(3)")
    f: list[list[int]] = [[1], [], [], [1, 0]]
    assert sqf.dup_sqf_list(f, G3y) == ([1], [(f, 1)])
    assert sqf.dup_sqf_part(f, G3y) == f and sqf.dup_sqf_p(f, G3y)
    F = [G3Y.new(c, [1]) for c in f]
    assert normal(sqf.dup_sqf_list(F, G3Y)) == normal((G3Y.one, [(F, 1)]))
    cube = product(impl, [1], [([[1], [1, 0]], 3)], G3y)
    assert sqf.dup_sqf_list(cube, G3y) == ([1], [([[1], [1, 0]], 3)]) and not sqf.dup_sqf_p(cube, G3y)
    expected = [([[1], [1]], 1), (f, 2), ([[1], [1, 0]], 3)]
    assert sqf.dup_sqf_list(product(impl, [1], expected, G3y), G3y) == ([1], expected)


@pytest.mark.parametrize("kind", ["GF(2)", "GF(3)", "GF(5)", "ZZ", "QQ"])
@pytest.mark.parametrize("fraction", [False, True])
def test_random_square_free_decompositions(rust: Any, kind: str, fraction: bool) -> None:
    rng = random.Random(stable_seed("sqf", kind, fraction))
    p = int(kind[3:-1]) if kind.startswith("GF(") else 0

    def coefficient(size: int) -> list[Any]:
        c: list[Any] = [rng.randrange(p) if p else rng.randint(-3, 3) for _ in range(rng.randint(0, size))]
        if kind == "QQ":
            c = [Fraction(v, rng.randint(1, 2)) for v in c]
        while c and not c[0]:
            c.pop(0)
        return c

    for _ in range(12):
        lead: list[Any] = []
        parts = []
        for _ in range(rng.randint(1, 2)):
            g = [coefficient(2) for _ in range(rng.randint(2, 3))]
            if p and rng.random() < 0.5:
                # a polynomial in x**p
                g = [c for i, h in enumerate(g) for c in ([h] if i == 0 else [[]]*(p - 1) + [h])]
            if not g[0]:
                g[0] = [Fraction(1)] if kind == "QQ" else [1]
            parts.append((g, rng.choice([1, 2, 3, p or 4])))
        while not lead:
            lead = coefficient(2)
        results = []
        for impl in ("sympy_extras", "sympy_extras_rs"):
            sqf, K = mod(impl, "sqfreetools"), poly_ring(impl, kind)
            f = product(impl, lead, parts, K)
            if fraction:
                K = frac_field(impl, kind)
                one = [Fraction(1)] if kind == "QQ" else [1]
                f = [K.new(c, one) for c in f]
            results.append([outcome(lambda: sqf.dup_sqf_list(f, K)), outcome(lambda: sqf.dup_sqf_part(f, K)),
                            outcome(lambda: sqf.dup_sqf_p(f, K))])
        assert results[0] == results[1], (lead, parts)


def test_square_free_over_sparse_rings(rust: Any) -> None:
    from sympy_extras.polys.sqfreetools import dup_sqf_list
    results = []
    for impl in ("sympy_extras", "sympy_extras_rs"):
        S = mod(impl, "domains.sparsepolynomialring").SparsePolynomialRing(mod(impl, "domains").GF(2), ['y', 'z'])
        Y, Z = S.ring.from_dict({(1, 0): 1}), S.ring.from_dict({(0, 1): 1})
        square = [S.one, S.zero, (Y + Z)*(Y + Z)]
        found: list[Any] = []
        for f in ([S.one, S.zero, Y*Z + Y*Y], square, [S.one, S.zero, S.zero, S.zero, (Y + Z)**4]):
            content, factors = dup_sqf_list(f, S) if impl == "sympy_extras" else S.dup_sqf_list(f)
            found.append((dict(content.terms), [([dict(c.terms) for c in g], k) for g, k in factors]))
        found.append([dict(d.terms) for d in S.derivations(Y*Z + Y*Y)])
        found.append(dict(S.pth_root((Y + Z)*(Y + Z)).terms))
        results.append(found)
    assert results[0] == results[1]


def test_square_free_over_galois_fields(rust: Any) -> None:
    from sympy_extras.polys.domains.galoisfield import GaloisField
    from sympy_extras.polys.sqfreetools import dup_sqf_list
    rng = random.Random(stable_seed("galois"))
    for p, n in ((2, 2), (3, 2), (5, 2)):
        K, R = GaloisField(p, n), mod("sympy_extras_rs", "domains.galoisfield").GaloisField(p, n)
        cases: list[list[list[int]]] = [[[1]] + [[]]*(p - 1) + [[1, 0]]]
        elements = list(K.elements())
        for _ in range(6):
            g = [[1], rng.choice(elements), rng.choice(elements)]
            h = [[1], rng.choice(elements)]
            cases.append(product("sympy_extras", rng.choice(elements[1:]) or [1], [(g, p), (h, rng.randint(1, 3))], K))
        for f in cases:
            assert R.dup_sqf_list(f) == dup_sqf_list(f, K), (p, n, f)


def test_discriminant_when_the_characteristic_divides_the_degree(impl: str) -> None:
    d, e = mod(impl, "domains"), mod(impl, "euclidtools")
    assert e.dup_discriminant([1, 0, 0, 1], d.GF(3)) == 0
    for p, g in ((3, [2, 1, 2, 1]), (2, [3, 1, 1]), (2, [1, 1, 0, 1, 1]), (3, [2, 1, 1, 1]),
                 (3, [2, 0, 1, 1, 1, 0, 2]), (5, [3, 0, 1, 1, 2, 1])):
        assert e.dup_discriminant([c % p for c in g], d.GF(p)) == e.dup_discriminant(g, d.ZZ) % p
    # 2*x**3 + x**2 + y*x + 1 over ZZ[y] and over GF(3)[y]
    h: list[list[int]] = [[2], [1], [1, 0], [1]]
    over_integers = [c % 3 for c in e.dup_discriminant(h, poly_ring(impl, "ZZ"))]
    while over_integers and not over_integers[0]:
        over_integers.pop(0)
    assert e.dup_discriminant(h, poly_ring(impl, "GF(3)")) == over_integers


def test_hidden_zero_in_ex(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol, sqrt
    from sympy_extras.core.logic import false, true
    from sympy_extras.polys.domains.expressiondomain import EX, EXR
    rc = load("sympy_extras_rs.core")
    a, x = Symbol('a'), Symbol('x')
    r = sqrt(Integer(2))
    for e in ((a + 1)**2 - a**2 - 2*a - 1, 1/(1 + r) - r + 1, (a + 1)**2, 1/(a + r), a/x - (a*x + a)/(x**2 + x), a,
              Integer(0), r*(r + 1) - 2 - r):
        for domain, flag in ((EX, false), (EXR, true)):
            assert rc.logic_call('ex_domain', [Symbol('from_expr'), flag, e]) == domain.from_expr(e), (e, domain)


def test_the_modulus_is_a_prime(impl: str) -> None:
    GF = mod(impl, "domains").GF
    for n in (0, 1, 4, 9, 15, 561):
        with pytest.raises(ValueError):
            GF(n)
    assert GF(2).is_unit(1) and GF(101).mul(GF(101).invert(7), 7) == 1


def test_lcm_of_zero_in_the_gaussian_integers(impl: str) -> None:
    g = mod(impl, "domains.gaussiandomains")
    zero = g.GaussianInteger(0)
    assert g.ZZ_I.lcm(zero, zero) == zero == g.ZZ_I.lcm(g.GaussianInteger(1, 1), zero)
    assert g.QQ_I.lcm(g.QQ_I.zero, g.QQ_I.zero) == g.QQ_I.zero


def test_sparse_gcd_over_finite_fields(impl: str) -> None:
    R = mod(impl, "domains.sparsepolynomialring").SparsePolynomialRing(mod(impl, "domains").GF(7), ['x', 'y'])
    f, g = R.ring.from_dict({(1, 0): 2, (0, 1): 2}), R.ring.from_dict({(2, 0): 1, (0, 2): 6})
    assert dict(R.gcd(f, g).terms) == {(1, 0): 1, (0, 1): 1}
    assert dict(R.gcd(R.zero, R.ring.from_dict({(1, 0): 2, (0, 0): 4})).terms) == {(1, 0): 1, (0, 0): 2}


def test_integral_with_a_zero_coefficient_in_characteristic_p(impl: str) -> None:
    G3, t = mod(impl, "domains").GF(3), mod(impl, "densetools")
    assert t.dup_integrate([1, 0, 0, 1], 1, G3) == [1, 0, 0, 1, 0]
    with pytest.raises(ZeroDivisionError):
        t.dup_integrate([1, 0, 0], 1, G3)
