"""Integration round 30, task SF: the speed of the factorisation of large
norms.

The norm of degree 144 met by the integral of ``x/((x**3 + 2)*sqrt(x**2 +
3))`` (24 modular factors modulo 13, a leading coefficient of 516 bits)
took more than six minutes in van Hoeij's recombination by the power sums
of the roots, whose bounds grow with the leading coefficient; with the
logarithmic derivatives fed gradually it takes about a second. The
factorisations are checked against SymPy's ``factor_list`` (an
independent implementation, Zassenhaus' algorithm), by the products, and
the pieces (the bounds, the logarithmic derivatives, the partition test,
the modular divisions of the Hensel steps, the choice of the prime, the
square-free test of the norms, the LLL reduction) against their
definitions."""
from __future__ import annotations

import random
from fractions import Fraction

import mpmath
from sympy import Poly, ZZ as SYMPY_ZZ, symbols as sympy_symbols

from sympy_extras._timeout import time_limit
from sympy_extras.core import I, Rational, Symbol, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.function import diff
from sympy_extras.polys.densearith import dup_div, dup_mul, dup_sub
from sympy_extras.polys.densebasic import dup_convert, dup_degree
from sympy_extras.polys.densetools import dup_clear_denoms, dup_compose, dup_diff, dup_primitive, dup_trunc
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.domains.integerring import ZZ
from sympy_extras.polys.euclidtools import dup_gcd
from sympy_extras.polys.factortools import (_cld_bounds, _column_partition, _div_trunc, _good_prime,
                                           _knapsack_recombination, _logarithmic_derivatives, _primes, _qq_sqf_p,
                                           dup_ext_factor, dup_ext_sqf_norm, dup_qq_factor, dup_zz_factor,
                                           dup_zz_hensel_lift, dup_zz_mignotte_bound, dup_zz_van_hoeij)
from sympy_extras.polys.galoistools import gf_factor_sqf
from sympy_extras.polys.lattice import hermite_normal_form, is_lll_reduced, lll_reduction
from sympy_extras.polys.sqfreetools import dup_sqf_p
from sympy_extras.polys.tests.test_factor import _swinnerton_dyer

_x = sympy_symbols('x')

# the field of degree 24 and the polynomial whose shifted norm, of degree
# 144, is the one of the curve x/((x**3 + 2)*sqrt(x**2 + 3)) (captured in
# curves._residue_field)
_MINPOLY = [Fraction(1), Fraction(0), Fraction(20, 31), Fraction(0), Fraction(166, 961), Fraction(0),
            Fraction(621145, 21717639), Fraction(0), Fraction(2514208, 673246809), Fraction(0),
            Fraction(965315, 2318961231), Fraction(0), Fraction(180676356743, 3773246749874568), Fraction(0),
            Fraction(90153895025, 19495108207685268), Fraction(0), Fraction(40965407773, 134299634319609624),
            Fraction(0), Fraction(118920581795, 6316415059290026832), Fraction(0),
            Fraction(72308796545, 65269622279330277264), Fraction(0), Fraction(5086895, 175455973869167412),
            Fraction(0), Fraction(82038134929, 84589430474012039334144)]
_RESIDUES = [[Fraction(1)], [], [Fraction(1, 31)], [], [], [], [Fraction(-1, 90396)]]


def _sympy_factors(f: list[int]) -> tuple[int, list[tuple[list[int], int]]]:
    content, factors = Poly(f, _x, domain=SYMPY_ZZ).factor_list()
    return int(content), sorted(([int(c) for c in g.all_coeffs()], k) for g, k in factors)


def _product(factors: list[list[int]]) -> list[int]:
    result = [1]
    for g in factors:
        result = dup_mul(result, g, ZZ)
    return result


def test_norm_of_degree_144() -> None:
    # more than 6 minutes before; about a second now (the norm itself,
    # interpolated in numberfields/norms.py, takes about as long)
    K = AlgebraicField(_MINPOLY, Symbol('theta'))
    with time_limit(60, native=True):
        s, _, norm = dup_ext_sqf_norm(_RESIDUES, K)
        assert (s, dup_degree(norm)) == (2, 144)
        _, factors = dup_qq_factor(norm, QQ)
    assert [dup_degree(g) for g, _ in factors] == [24, 24, 24, 24, 48]
    _, cleared = dup_clear_denoms(norm, QQ)
    integral = [c.numerator for c in cleared]
    assert _sympy_factors(integral)[1] == sorted(([int(c) for c in g], k) for g, k in factors)


def test_factorisation_over_the_field_of_degree_24() -> None:
    # Trager's algorithm over the field of degree 24 with that norm: four
    # roots and a quadratic factor
    K = AlgebraicField(_MINPOLY, Symbol('theta'))
    with time_limit(60, native=True):
        lc, factors = dup_ext_factor(_RESIDUES, K)
    assert lc == K.one
    assert sorted(dup_degree(g) for g, _ in factors) == [1, 1, 1, 1, 2]
    product = [K.one]
    for g, k in factors:
        assert k == 1
        product = dup_mul(product, g, K)
    assert product == _RESIDUES


def test_curve_with_the_norm_of_degree_144_ends_in_time() -> None:
    # the integral stops at the size of the field of the residues (a
    # splitting field of degree above 12, see curves._residue_field), no
    # longer in the factorisation; an antiderivative, should one come, is
    # checked at real points of both signs and at a complex point
    from sympy_extras.integrals.curves import curve_antiderivative
    x = Symbol('x')
    integrand = x/((x**3 + 2)*sqrt(x**2 + 3))
    with time_limit(120, native=True):
        result = curve_antiderivative(integrand, x)
    if result is not None:
        for point in (Rational(3, 7), Rational(-5, 3), Rational(1, 2) + I*Rational(2, 3)):
            with mpmath.workdps(30):
                derivative = numeric_value(diff(result, x).subs(x, point), 60)
                value = numeric_value(integrand.subs(x, point), 60)
            assert derivative is not None and value is not None
            assert abs(complex(derivative) - complex(value)) < 1e-20


def test_large_leading_coefficients() -> None:
    # the power sums scaled by lc**k needed thousands of digits: more than
    # 2 minutes before (lc of 1589 bits, 20 modular factors)
    s4, s3 = _swinnerton_dyer(4), _swinnerton_dyer(3)
    g1 = dup_primitive(dup_compose(s4, [2**40 + 15, -7], ZZ), ZZ)[1]
    g2 = dup_primitive(dup_compose(s3, [3**25, 2**30 + 1], ZZ), ZZ)[1]
    g3 = dup_primitive(dup_compose(s4, [5**17, 11], ZZ), ZZ)[1]
    f = dup_mul(dup_mul(g1, g2, ZZ), g3, ZZ)
    with time_limit(30, native=True):
        content, factors = dup_zz_factor(f, ZZ)
        p, modular = _good_prime(f)
        assert len(modular) >= 10
        assert dup_zz_van_hoeij(f) == sorted([g1, g2, g3], key=lambda g: (len(g), g))
    assert content == 1
    assert sorted(g for g, _ in factors) == sorted([g1, g2, g3])


def test_swinnerton_dyer_products() -> None:
    s6 = _swinnerton_dyer(6)
    shifted = dup_compose(s6, [1, 1], ZZ)
    f = dup_mul(s6, shifted, ZZ)
    with time_limit(60, native=True):
        assert dup_zz_van_hoeij(_swinnerton_dyer(7)) == [_swinnerton_dyer(7)]
        assert dup_zz_van_hoeij(f) == sorted([s6, shifted], key=lambda g: (len(g), g))


def _random_product(rng: random.Random, kind: int) -> tuple[list[int], list[list[int]]]:
    """A random primitive polynomial and, for the products of
    Swinnerton-Dyer polynomials of ``a x + b`` (irreducible), its factors
    (SymPy needs seconds on some of them)."""
    f = [1]
    known: list[list[int]] = []
    if kind == 0:
        for _ in range(rng.randint(2, 5)):
            f = dup_mul(f, [rng.randint(1, 2**rng.choice([2, 30, 90]))]
                        + [rng.randint(-2**30, 2**30) for _ in range(rng.randint(1, 7))], ZZ)
    elif kind == 1:
        for _ in range(rng.randint(1, 3)):
            sd = _swinnerton_dyer(rng.randint(2, 4))
            g = dup_primitive(dup_compose(sd, [rng.choice([1, 2, 3, 7**9]), rng.randint(-3, 3)], ZZ), ZZ)[1]
            known.append(g)
            f = dup_mul(f, g, ZZ)
    elif kind == 2:
        g = [rng.randint(1, 9)] + [rng.randint(-9, 9) for _ in range(rng.randint(1, 4))]
        f = dup_compose(g, [1] + [0]*rng.choice([2, 3, 4, 6]), ZZ)
    else:
        for _ in range(rng.randint(6, 12)):
            f = dup_mul(f, [rng.randint(1, 2**rng.choice([1, 50])), rng.randint(-2**40, 2**40)], ZZ)
    f = dup_primitive(f, ZZ)[1]
    return ([-c for c in f] if f[0] < 0 else f), known


def test_knapsack_against_sympy() -> None:
    # the recombination forced on every square-free polynomial with two
    # modular factors or more, against SymPy's Zassenhaus (or the factors
    # known by construction)
    rng = random.Random(30)
    forced = 0
    for trial in range(80):
        f, known = _random_product(rng, trial % 4)
        if dup_degree(f) < 2:
            continue
        if known:
            expected = (1, [(g, known.count(g)) for g in sorted({tuple(g): g for g in known}.values())])
        else:
            expected = _sympy_factors(f)
        assert dup_zz_factor(f, ZZ) == (expected[0], sorted(expected[1], key=lambda item: (len(item[0]), item[0])))
        if f[-1] and dup_sqf_p(f, ZZ):
            p, modular = _good_prime(f)
            if len(modular) >= 2:
                assert sorted(_knapsack_recombination(f, p, modular)) == sorted(g for g, _ in expected[1])
                forced += 1
    assert forced >= 50


def test_cld_bounds() -> None:
    # |coefficient of x**j in f g'/g| <= B_j for every factor g, checked on
    # the exact quotients for random products and all their subproducts
    rng = random.Random(7)
    for _ in range(60):
        parts = [[rng.randint(1, 2**rng.choice([1, 20, 60]))] + [rng.randint(-2**rng.choice([3, 40]), 2**40)
                                                                 for _ in range(rng.randint(1, 4))]
                 for _ in range(rng.randint(1, 4))]
        f = _product(parts)
        n = dup_degree(f)
        bounds = _cld_bounds(f)
        assert len(bounds) == n and all(b > 0 for b in bounds)
        for mask in range(1, 2**len(parts)):
            g = _product([parts[i] for i in range(len(parts)) if mask >> i & 1])
            quotient, remainder = dup_div(f, g, ZZ)
            assert not remainder
            derivative = dup_mul(quotient, dup_diff(g, 1, ZZ), ZZ)
            coefficients = list(reversed(derivative)) + [0]*(n - len(derivative))
            assert all(abs(c) <= b for c, b in zip(coefficients, bounds))
    # the top coefficient is lc(f) deg g: the bound n |lc(f)| is attained
    assert _cld_bounds([3, 0, -12])[1] == 6


def test_logarithmic_derivatives() -> None:
    # additive: the sum over the modular factors of a rational factor G is
    # f G'/G modulo m
    s3, s2 = _swinnerton_dyer(3), _swinnerton_dyer(2)
    G = dup_primitive(dup_compose(s3, [5, 1], ZZ), ZZ)[1]
    H = dup_compose(s2, [1, -2], ZZ)
    f = dup_mul(G, H, ZZ)
    p, modular = _good_prime(f)
    lifted, m = dup_zz_hensel_lift(p, f, modular, 2*dup_zz_mignotte_bound(f, ZZ) + 1)
    data = _logarithmic_derivatives(f, lifted, m)
    F = FiniteField(p)
    Gp = dup_convert(G, ZZ, F)
    subset = [i for i, g in enumerate(modular) if not dup_div(Gp, dup_convert(g, ZZ, F), F)[1]]
    assert sum(dup_degree(modular[i]) for i in subset) == dup_degree(G)
    exact = list(reversed(dup_mul(H, dup_diff(G, 1, ZZ), ZZ)))
    for j in range(dup_degree(f)):
        total = sum(data[i][j] for i in subset) - (exact[j] if j < len(exact) else 0)
        assert total % m == 0


def test_column_partition() -> None:
    assert _column_partition([[1, 1, 0], [0, 0, 1]]) == [[0, 1], [2]]
    # the rows are constant on {0, 1} and on {2}
    assert _column_partition([[1, 1, 2], [0, 0, 1]]) == [[0, 1], [2]]
    # three groups for two rows: no partition
    assert _column_partition([[1, 0, 2], [0, 1, 1]]) is None
    assert _column_partition([[1, 1, 1, 1]]) == [[0, 1, 2, 3]]


def test_modular_division_of_the_hensel_steps() -> None:
    # the division reduced along the way gives the exact division truncated
    rng = random.Random(3)
    for _ in range(200):
        M = rng.choice([7**8, 13**16, 2**61 - 1])
        h = [1] + [rng.randint(-M, M) for _ in range(rng.randint(0, 6))]
        if rng.random() < 0.2:
            h[0] = rng.choice([-1, 3])
        f = [rng.randint(-M*M, M*M) for _ in range(rng.randint(1, 20))]
        if h[0] == 3:
            continue
        q, r = dup_div(f, h, ZZ)
        assert _div_trunc(f, h, M) == (dup_trunc(q, M, ZZ), dup_trunc(r, M, ZZ))


def test_choice_of_the_prime() -> None:
    # the prime with the fewest modular factors among the first five good
    # ones, as when every one was factored completely
    rng = random.Random(11)
    for trial in range(30):
        f, _ = _random_product(rng, trial % 3)
        if dup_degree(f) < 2 or not dup_sqf_p(f, ZZ):
            continue
        best: tuple[int, list[list[int]]] = (0, [])
        tried = 0
        for p in _primes():
            if f[0] % p == 0:
                continue
            F = FiniteField(p)
            fp = dup_convert(f, ZZ, F)
            if dup_degree(dup_gcd(fp, dup_diff(fp, 1, F), F)) > 0:
                continue
            _, factors = gf_factor_sqf(fp, F)
            if not best[0] or len(factors) < len(best[1]):
                best = (p, [dup_convert(g, F, ZZ) for g in factors])
            tried += 1
            if tried >= 5 or len(best[1]) == 1:
                break
        assert _good_prime(f) == best


def test_square_free_test_of_the_norms() -> None:
    rng = random.Random(5)
    for _ in range(100):
        f = [Fraction(rng.randint(-20, 20), rng.randint(1, 9)) for _ in range(rng.randint(1, 8))]
        if rng.random() < 0.5:
            g = [Fraction(rng.randint(1, 5), rng.randint(1, 4)), Fraction(rng.randint(-5, 5))]
            f = dup_mul(dup_mul(f, g, QQ), g, QQ)
        while f and f[0] == 0:
            f = f[1:]
        assert _qq_sqf_p(f) == dup_sqf_p(f, QQ)
    assert not _qq_sqf_p([])


def test_lll_reduction_of_knapsack_lattices() -> None:
    # the optimised size reductions and exchanges: reduced bases of the same
    # lattices, with the Gram determinants of the reduced vectors
    rng = random.Random(17)
    for _ in range(40):
        n = rng.randint(2, 12)
        bits = rng.choice([8, 40, 120])
        rows = [[1 if i == j else 0 for j in range(n)] + [rng.randint(-2**bits, 2**bits)] for i in range(n)]
        rows.append([0]*n + [2**bits])
        reduction = lll_reduction(rows)
        assert is_lll_reduced(reduction.basis)
        assert hermite_normal_form(reduction.basis) == hermite_normal_form(rows)
        star = reduction.norms_squared()
        assert star[0] == sum(c*c for c in reduction.basis[0])
        product = Fraction(1)
        for value in star:
            product *= value
        assert product == reduction.gram[-1]
    # a lattice with dependent generators
    assert hermite_normal_form(lll_reduction([[2, 4], [1, 2], [3, 7]]).basis) == [[1, 0], [0, 1]]


def test_hensel_lift_unchanged() -> None:
    # the lifted factors are those of the plain quadratic Hensel steps:
    # f = lc prod g_i modulo m
    f = _swinnerton_dyer(5)
    p, modular = _good_prime(f)
    lifted, m = dup_zz_hensel_lift(p, f, modular, 2*dup_zz_mignotte_bound(f, ZZ) + 1)
    assert m > 2*dup_zz_mignotte_bound(f, ZZ)
    assert not dup_trunc(dup_sub(f, _product(lifted), ZZ), m, ZZ)
    assert all(g[0] == 1 for g in lifted)
