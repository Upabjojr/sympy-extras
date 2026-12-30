"""Integration round of 2026-12-30, task TG: the torsion of the Jacobian
over number fields of any residue degree, the Puiseux expansions of the
deeper levels of the Newton polygon, and the speed of the series on
general curves.

The Puiseux expansions are checked against the numerical roots of the
curve (every classical series, conjugates included, is a root and every
root is reached once), the antiderivatives by differentiation at real
points of both signs and at complex points, the torsion bounds against
point counts by brute force and the known torsion of elliptic curves."""
from __future__ import annotations

import cmath
import random
from fractions import Fraction

import mpmath
import pytest
import sympy

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.numbers import I, oo
from sympy_extras.functions import sqrt
from sympy_extras.integrals.curves import curve_antiderivative, integrate_on_curve, is_nonelementary_on_curve
from sympy_extras.integrals.curves_torsion import (class_number, isolated_root, jacobian_order, residue_degree,
                                                   square_root_torsion_bound, torsion_bound, torsion_divisors)
from sympy_extras.integrals.trager import is_nonelementary_algebraic, trager_antiderivative
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.domains.galoisfield import GaloisField
from sympy_extras.polys.galoistools import gf_factor
from sympy_extras.polys.functionfields import Element, FunctionField
from sympy_extras.polys.puiseux import LaurentSeries, Number, PuiseuxExpansion, puiseux_expansions

x = Symbol('x')
y = Symbol('y')

#: y^2 = x^3 + 1
CUBIC = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]]
#: y^2 = x^5 + x + 1 (genus two)
QUINTIC = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(-1)]]
#: the minimal polynomial of a residue of 1/((x**3 + x + 1)*sqrt(x**3 + 1))
RESIDUES = [Fraction(1), Fraction(0), Fraction(-4, 31), Fraction(0), Fraction(-27, 961), Fraction(0), Fraction(-1, 961)]

#: the minimal polynomial of sqrt(x + 1) + x**(1/4)
RADICAL_SUM = (x**4 - 4*x**3*y**2 + 2*x**3 + 6*x**2*y**4 - 24*x**2*y**2 + 3*x**2 - 4*x*y**6 + 10*x*y**4 - 24*x*y**2
               + 2*x + y**8 - 4*y**6 + 6*y**4 - 4*y**2 + 1)


def _vanishes(e: Expr) -> None:
    """``e`` is zero at real points of both signs and at complex points."""
    rng = random.Random(30)
    checked = 0
    for _ in range(30):
        point = Rational(rng.randint(-300, 300), 100)
        value = reliable_complex(e, 30, {x: point})
        if value is None:
            continue
        assert abs(value) < 1e-15, (e, point, value)
        checked += 1
        if checked >= 4:
            break
    assert checked > 0, e
    for complex_point in [Rational(1, 3) + I / 2, -Rational(7, 5) + 2 * I]:
        value = reliable_complex(e, 30, {x: complex_point})
        if value is not None:
            assert abs(value) < 1e-15, (e, complex_point, value)


def test_puiseux_scale_of_a_deeper_level() -> None:
    # The bug: the expansion of a deeper level of the Newton polygon with
    # Duval's scale lambda != 1 lost the factor lambda**p of s**p (s =
    # lambda*u**q): above x = oo the two places of y = sqrt(x + 1) +
    # x**(1/4), sqrt(x + 1) ~ +sqrt(x) and ~ -sqrt(x), came out as the
    # first one twice. Every classical series t -> zeta*t (zeta**e = 1)
    # of every expansion, at x0 = 10**8, must be one of the eight roots
    # +-sqrt(x0 + 1) + i**k*x0**(1/4), each reached once.
    branches = puiseux_expansions(RADICAL_SUM, x, y, oo, order=3)
    assert sum(b.ramification * b.conjugates for b in branches) == 8
    x0 = 10**8
    roots = [s * cmath.sqrt(x0 + 1) + 1j**k * x0**0.25 for s in (1, -1) for k in range(4)]
    reached = [0] * len(roots)
    for b in branches:
        assert b.field.degree == 1
        scale = float(b.scale[0])
        e = b.ramification
        base = cmath.exp(cmath.log(1 / (scale * x0)) / e)
        for j in range(e):
            t = base * cmath.exp(2j * cmath.pi * j / e)
            value = sum(float(c[0]) * t**k for k, c in b.series.terms.items())
            distances = [abs(value - r) for r in roots]
            closest = min(range(len(roots)), key=lambda i: distances[i])
            assert distances[closest] < 1e-6 * abs(roots[closest])
            reached[closest] += 1
    assert reached == [1] * 8


def test_radical_sum_is_elementary() -> None:
    # The same bug made the residue divisor above x = oo of degree two
    # (both places with residue -4), never principal, and the integral was
    # called non-elementary with the remainder 1/(sqrt(x)*sqrt(x + 1)):
    # x = u**4 turns it into 4*u**3*(sqrt(u**4 + 1) - u)/(u**4 - u**2 + 1),
    # elementary (v = u**2 leaves a square root of a quadratic).
    f = 1 / (sqrt(x + 1) + x**Rational(1, 4))
    result = integrate_on_curve(f, x)
    assert result.nonelementary is False
    assert is_nonelementary_on_curve(f, x) is False
    F = curve_antiderivative(f, x)
    assert F is not None
    _vanishes(diff(F, x) - f)


def _brute_force(f: list[int], index: int, p: int, k: int) -> int:
    """The number of points of the smooth projective model of
    `y^{index} = f(x)` over `\\mathbb{F}_{p^k}`, for `\\deg f` prime to
    ``index`` and larger: the affine points and the one point at
    infinity."""
    F = GaloisField(p, k)
    powers: dict[tuple[int, ...], int] = {}
    for y0 in F.elements():
        key = tuple(F.pow(y0, index))
        powers[key] = powers.get(key, 0) + 1
    count = 1
    for x0 in F.elements():
        value: list[int] = F.zero
        for c in f:
            value = F.add(F.mul(value, x0), F.from_int(c))
        count += powers.get(tuple(value), 0)
    return count


def test_class_numbers_over_extensions_of_the_prime_field() -> None:
    # #J(F_(p^f)) from the L-polynomial over F_p against the points of the
    # curve counted over F_(p^f): an elliptic curve (h = N_1), a curve of
    # genus two (h = (N_1^2 + N_2)/2 - q over F_q, q = p^f)
    for p in [5, 7, 11, 13]:
        for f in [1, 2, 3]:
            assert class_number(CUBIC, p, 1, f) == _brute_force([1, 0, 0, 1], 2, p, f)
    for p in [5, 11]:
        q = p * p
        N1 = _brute_force([1, 0, 0, 0, 1, 1], 2, p, 2)
        N2 = _brute_force([1, 0, 0, 0, 1, 1], 2, p, 4)
        assert class_number(QUINTIC, p, 2, 2) == (N1 * N1 + N2) // 2 - q
    # the L-polynomial of y^2 = x^3 + 1 over F_7 is 1 + 4T + 7T^2
    assert [jacobian_order([1, 4, 7], 7, f) for f in (1, 2, 3)] == [12, 48, 324]


def test_residue_degrees_by_dedekind_kummer() -> None:
    # the least degree of a simple factor modulo p, against the
    # factorisation over GF(p); None when every factor is repeated
    rng = random.Random(7)
    for _ in range(60):
        d = rng.randint(2, 6)
        coefficients = [1] + [rng.randint(-9, 9) for _ in range(d)]
        minpoly = [Fraction(c) for c in coefficients]
        for p in [3, 5, 7, 11]:
            K = FiniteField(p)
            _, factors = gf_factor([c % p for c in coefficients], K)
            simple = [len(g) - 1 for g, k in factors if k == 1]
            assert residue_degree(minpoly, p) == (min(simple) if simple else None)
    # t^2 + t + 1: inert at 5, split at 7, ramified at 3
    cyclotomic = [Fraction(1), Fraction(1), Fraction(1)]
    assert [residue_degree(cyclotomic, p) for p in (3, 5, 7)] == [None, 2, 1]
    assert residue_degree(None, 5) == 1 and residue_degree([Fraction(2), Fraction(1)], 5) == 1
    # rational coefficients: 2*theta is a root of t^2 - 2 (theta^2 = 1/2)
    assert residue_degree([Fraction(1), Fraction(0), Fraction(-1, 2)], 3) == 2


def test_torsion_bound_over_a_field_without_primes_of_degree_one() -> None:
    # E: y^2 = x^3 + 1 has the torsion Z/6 over the rationals, which stays
    # in E(K): the bound over the field K of a root of the residue
    # polynomial (degree six, the primes of residue degree one rare) is a
    # multiple of 6, and the reductions at primes of every residue degree
    # give exactly 6
    assert torsion_bound(CUBIC, 1, RESIDUES) == 6
    assert square_root_torsion_bound([Fraction(1), Fraction(0), Fraction(0), Fraction(1)], RESIDUES) == 6
    # genus zero and a radicand which is not squarefree
    assert square_root_torsion_bound([Fraction(1), Fraction(0), Fraction(1)], RESIDUES) == 1
    assert square_root_torsion_bound([Fraction(1), Fraction(-2), Fraction(1), Fraction(0)], None) is None
    assert torsion_divisors(6) == [2, 3, 6]


def test_isolated_roots() -> None:
    # the roots of an irreducible cubic of trace zero are related (their
    # sum is zero); of a cubic of nonzero trace not, unless the rationals
    # are among the residues (alpha = trace - alpha_2 - alpha_3)
    trace_zero = [Fraction(1), Fraction(0), Fraction(-1), Fraction(-1)]
    trace_one = [Fraction(1), Fraction(-1), Fraction(0), Fraction(-1)]
    assert isolated_root(trace_zero, [trace_zero]) is False
    assert isolated_root(trace_one, [trace_one]) is True
    assert isolated_root(trace_one, [trace_one, [Fraction(1), Fraction(-1)]]) is False
    # an even sextic m(t^2): the roots +-gamma_i with gamma_1, gamma_2,
    # gamma_3 independent (checked numerically by PSLQ below)
    assert isolated_root(RESIDUES, [RESIDUES]) is True
    # a relation sum c_i gamma_i = 0 with integers c_i (one gamma of each
    # pair +-gamma) holds for the real and the imaginary parts, so for
    # Re(gamma_i) + e*Im(gamma_i): PSLQ finds none with small coefficients
    with mpmath.workdps(60):
        roots = mpmath.polyroots([mpmath.mpf(c.numerator) / c.denominator for c in RESIDUES], maxsteps=200,
                                 extraprec=200)
        gammas = [r for r in roots if r.real > 0 or (r.real == 0 and r.imag > 0)]
        assert len(gammas) == 3
        vector = [g.real + mpmath.e * g.imag for g in gammas]
        assert mpmath.pslq(vector, maxcoeff=10**6, maxsteps=10**5) is None


def _division_polynomial_squares(m: int, a: int, b: int, X: sympy.Symbol) -> sympy.Expr:
    """`\\psi_m^2` of `y^2 = x^3 + a x + b` as a polynomial in `x` (its
    roots are the abscissae of the points of order dividing `m`, other
    than the origin), by the recurrences of the division polynomials."""
    Y = sympy.Symbol('Y')
    f = X**3 + a * X + b
    psi: dict[int, sympy.Expr] = {0: sympy.Integer(0), 1: sympy.Integer(1), 2: 2 * Y,
                                  3: 3 * X**4 + 6 * a * X**2 + 12 * b * X - a**2,
                                  4: 4 * Y * (X**6 + 5 * a * X**4 + 20 * b * X**3 - 5 * a**2 * X**2 - 4 * a * b * X
                                              - 8 * b**2 - a**3)}

    def reduced(e: sympy.Expr) -> sympy.Expr:
        poly = sympy.Poly(sympy.expand(e), Y)
        total = sympy.Integer(0)
        for (k,), c in poly.terms():
            total += c * f**(k // 2) * Y**(k % 2)
        return sympy.expand(total)

    for k in range(5, m + 1):
        n = k // 2
        if k % 2:
            psi[k] = reduced(psi[n + 2] * psi[n]**3 - psi[n - 1] * psi[n + 1]**3)
        else:
            psi[k] = reduced(psi[n] * (psi[n + 2] * psi[n - 1]**2 - psi[n - 2] * psi[n + 1]**2) / (2 * Y))
    return reduced(psi[m]**2)


def test_genus_one_over_a_cubic_field_is_not_elementary() -> None:
    # 1/((x**3 + x + 1)*sqrt(x**3 + 1)): the residues +-gamma_i at the places
    # (a_i, +-sqrt(a_i**3 + 1)) above the roots a_i of x**3 + x + 1, gamma_i
    # independent; the class divisor of gamma_1 is P - P' with P = (a_1,
    # sqrt(a_1**3 + 1)) and P' = -P on E: y**2 = x**3 + 1, that is the
    # point 2P. It was searched up to 12 multiples and left undecided; the
    # torsion of E over Q(gamma_1) has an order dividing 6 (the reductions
    # at primes of residue degree 1, 2, 3), 2P is not principal at 1, 2, 3,
    # 6: not torsion, and the integral is not elementary (Trager).
    f = 1 / ((x**3 + x + 1) * sqrt(x**3 + 1))
    assert is_nonelementary_algebraic(f, x) is True
    assert trager_antiderivative(f, x) is None
    # independently: P is not a point of order dividing 12 (2P of order
    # dividing 6), the abscissae of those being the roots of psi_12^2
    X = sympy.Symbol('X')
    psi12 = _division_polynomial_squares(12, 0, 1, X)
    assert sympy.gcd(sympy.Poly(psi12, X), sympy.Poly(X**3 + X + 1, X)).degree() == 0


def test_normal_basis_with_the_coordinates_kept() -> None:
    # normal_basis_of updates the coordinates at infinity with the basis
    # (the speed of 1/(sqrt(x + 1) + x**(1/4))): the same basis and pole
    # orders as FunctionField.normal_basis, over the rationals and over a
    # prime field
    from sympy_extras.integrals.curves_torsion import normal_basis_of
    from sympy_extras.polys.domains import QQ
    from sympy_extras.polys.functionfields import function_field
    curves_ = [y**2 - x**3 - 1, RADICAL_SUM, y**3 - x**4 - 1, y**4 + x**4 - 1, y**3 - x*y - x**5 + 2,
               y**2 - x**6 - x - 1]
    for F in curves_:
        E = function_field(F, x, y, QQ)
        expected = E.normal_basis()
        basis, orders = normal_basis_of(function_field(F, x, y, QQ))
        assert [w.as_expr() for w in basis] == [w.as_expr() for w in expected], F
        assert orders == E.pole_orders_at_infinity(expected), F
        E_p = function_field(F, x, y, FiniteField(101))
        expected_p = E_p.normal_basis()
        basis_p, orders_p = normal_basis_of(function_field(F, x, y, FiniteField(101)))
        assert [w.coefficients for w in basis_p] == [w.coefficients for w in expected_p], F
        assert orders_p == E_p.pole_orders_at_infinity(expected_p), F


def test_kept_series_are_the_series_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    # the series of the basis along a branch are kept and truncated when
    # the branch is asked again at a lower order: equal to the series
    # computed afresh, term by term and in the order known
    from sympy_extras.integrals import curves
    original = curves._basis_series
    asked: list[int] = []

    def checked(E: FunctionField[Number], basis: list[Element[Number]], branch: PuiseuxExpansion, order: int
                ) -> list[LaurentSeries]:
        result = original(E, basis, branch, order)
        fresh = curves._computed_basis_series(E, basis, branch, order)
        assert [(s.terms, s.order) for s in result] == [(s.terms, s.order) for s in fresh]
        asked.append(order)
        return result

    curves._SERIES.clear()
    monkeypatch.setattr(curves, '_basis_series', checked)
    result = integrate_on_curve(1/(sqrt(x + 1) + x**Rational(1, 4)), x)
    assert result.nonelementary is False
    assert len(asked) > 20
