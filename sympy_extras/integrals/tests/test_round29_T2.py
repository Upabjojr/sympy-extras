"""Integration round of 2026-12-29, task T2: Trager's torsion test on a
general curve by reduction modulo primes
(:mod:`sympy_extras.integrals.curves_torsion`), and symbolic parameters
on general curves (:mod:`sympy_extras.integrals.curves_parametric`).

The class numbers are checked against point counts by brute force (the
genus-two formula `h = (N_1^2 + N_2)/2 - p`, the L-polynomial of a smooth
plane quartic from its projective points), the torsion bounds against
the known torsion of elliptic curves over the rationals, the
antiderivatives by differentiation at real, negative and complex
points."""
from __future__ import annotations

import random
from fractions import Fraction

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.numbers import I
from sympy_extras.core.power import pow
from sympy_extras.functions import sqrt
from sympy_extras.integrals import curves
from sympy_extras.integrals.curves import curve_antiderivative, integrate_on_curve, is_nonelementary_on_curve
from sympy_extras.integrals.curves_torsion import (LogarithmField, class_number, combined_bound, genus_of_orders,
                                                   l_polynomial, rational_places, reduce_curve, torsion_bound)
from sympy_extras.polys.domains.galoisfield import GaloisField

x = Symbol('x')

#: y^2 = x^3 + 1
CUBIC = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]]
#: y^2 = x^5 + x + 1 (genus two)
QUINTIC = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(-1), Fraction(-1)]]
#: y^3 = x^4 + 1 (a smooth plane quartic, genus three)
QUARTIC = [[Fraction(1)], [], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(-1)]]
#: x^3 + y^3 = 1 (the Fermat cubic, genus one)
FERMAT = [[Fraction(1)], [], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]]


def _brute_force(f: list[int], index: int, p: int, k: int) -> int:
    """The number of points of the smooth projective model of
    `y^{index} = f(x)` over `\\mathbb{F}_{p^k}`, for `\\deg f` prime to
    ``index`` and larger: the affine points and the one point at
    infinity."""
    F = GaloisField(p, k)
    powers: dict[tuple[int, ...], int] = {}
    for y in F.elements():
        key = tuple(F.pow(y, index))
        powers[key] = powers.get(key, 0) + 1
    count = 1
    for x0 in F.elements():
        value: list[int] = F.zero
        for c in f:
            value = F.add(F.mul(value, x0), F.from_int(c))
        count += powers.get(tuple(value), 0)
    return count


def _vanishes(e: Expr) -> None:
    """``e`` is zero at real points of both signs and at complex points."""
    rng = random.Random(5)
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


def test_logarithm_field_arithmetic() -> None:
    # the field by logarithms agrees with the polynomial representation
    for p, k in [(3, 1), (5, 2), (7, 3), (3, 4)]:
        L = LogarithmField(p, k)
        assert L.q == p**k
        elements = list(L.elements())
        assert len(elements) == L.q and L.zero == 0
        rng = random.Random(p * 10 + k)
        for _ in range(200):
            a, b, c = rng.choice(elements), rng.choice(elements), rng.choice(elements)
            assert L.mul(a, L.add(b, c)) == L.add(L.mul(a, b), L.mul(a, c))
            assert L.add(a, L.neg(a)) == L.zero
            assert L.sub(L.add(a, b), b) == a
            if a:
                assert L.mul(a, L.invert(a)) == L.one
        # the prime field: p ones add to zero, (p - 1)! = -1 (Wilson)
        total = L.zero
        product = L.one
        for i in range(1, p):
            total = L.add(total, L.one)
            product = L.mul(product, L.from_int(i))
        assert L.add(total, L.one) == L.zero and product == L.from_int(-1)
        # every nonzero element satisfies a^(q - 1) = 1
        assert all(L.pow(a, L.q - 1) == L.one for a in elements if a)


def test_class_numbers_of_elliptic_curves() -> None:
    # #E(F_p) for y^2 = x^3 + 1 by counting the points
    for p in [5, 7, 11, 13, 17, 19]:
        assert class_number(CUBIC, p, 1) == _brute_force([1, 0, 0, 1], 2, p, 1)
    # p = 2 is not larger than the degree in y, x^3 + 1 = (x + 1)^3 modulo 3:
    # both refused
    assert class_number(CUBIC, 2, 1) is None and class_number(CUBIC, 3, 1) is None


def test_class_numbers_of_a_genus_two_curve() -> None:
    # h = (N_1^2 + N_2)/2 - p for a curve of genus two
    for p in [5, 11, 13, 17]:
        N1 = _brute_force([1, 0, 0, 0, 1, 1], 2, p, 1)
        N2 = _brute_force([1, 0, 0, 0, 1, 1], 2, p, 2)
        assert class_number(QUINTIC, p, 2) == (N1 * N1 + N2) // 2 - p
    # x^5 + x + 1 has a double root modulo 7: the reduction has genus one
    assert reduce_curve(QUINTIC, 7) is None
    assert class_number(QUINTIC, 7, 2) is None


def test_l_polynomial_of_a_plane_quartic() -> None:
    # the L-polynomial from the projective points over F_p, F_p^2, F_p^3
    for p in [5, 7]:
        counts = [_brute_force([1, 0, 0, 0, 1], 3, p, k) for k in (1, 2, 3)]
        S = [p**k + 1 - counts[k - 1] for k in (1, 2, 3)]
        a = [1]
        for j in (1, 2, 3):
            a.append(-sum(S[i - 1] * a[j - i] for i in range(1, j + 1)) // j)
        expected = a + [p**(3 - j) * a[j] for j in (2, 1, 0)]
        reduced = reduce_curve(QUARTIC, p)
        assert reduced is not None and reduced.genus == 3
        assert l_polynomial(reduced) == expected


def test_singular_models_count_their_places() -> None:
    # y^2 = x^2 (x^3 + 1), a node at the origin, is the field of
    # y^2 = x^3 + 1: the places above the node come from the fibre of the
    # integral closure, and the class numbers agree
    nodal = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)]]
    # y^3 = x^3 (x^3 + 1), a triple point, is the field of the Fermat cubic
    triple = [[Fraction(1)], [], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1), Fraction(0),
                                     Fraction(0), Fraction(0)]]
    for p in [7, 11, 13]:
        assert class_number(nodal, p, 1) == class_number(CUBIC, p, 1)
        assert class_number(triple, p, 1) == class_number(FERMAT, p, 1)
    smooth = reduce_curve(CUBIC, 7)
    singular = reduce_curve(nodal, 7)
    assert smooth is not None and singular is not None
    for k in (1, 2):
        assert rational_places(smooth, LogarithmField(7, k)) == rational_places(singular, LogarithmField(7, k))


def test_genus_and_bounds() -> None:
    assert genus_of_orders([0, 2]) == 1 and genus_of_orders([0, 1, 2, 1]) == 1
    # two elements regular everywhere: the constants are larger than the field
    assert genus_of_orders([0, 0, 1]) is None
    # v_l(B) is the least v_l(h_p) over the primes p != l
    assert combined_bound([(5, 6), (7, 12), (11, 12)]) == 6
    assert combined_bound([(5, 25), (7, 5), (11, 10)]) == 5
    assert combined_bound([(5, 10), (7, 21)]) == 1
    # the torsion of y^2 = x^3 + 1 over the rationals is Z/6, that of the
    # Fermat cubic Z/3 (the bound is attained)
    assert torsion_bound(CUBIC, 1, None) == 6
    assert torsion_bound(FERMAT, 1, None) == 3
    # a rational curve has a trivial Jacobian
    assert torsion_bound([[Fraction(1)], [], [], [Fraction(-1), Fraction(-1), Fraction(0), Fraction(0)]], 0,
                         None) == 1
    # over Q(sqrt(-3)) the 3-torsion of the Fermat cubic is all rational:
    # the bound is a multiple of 9
    bound = torsion_bound(FERMAT, 1, [Fraction(1), Fraction(0), Fraction(3)])
    assert bound is not None and bound % 9 == 0


def test_multiples_tried() -> None:
    assert curves._multiples_after_one(None) == list(range(2, curves.TORSION_BOUND + 1))
    assert curves._multiples_after_one(12) == [2, 3, 4, 6, 12]
    assert curves._multiples_after_one(1) == []


def test_non_torsion_divisor_proves_the_integral_nonelementary() -> None:
    # Before: undecided (None) after the multiples 1, ..., 12 of the residue
    # divisor. The curve y^3 = x^3 + 1 has genus one; the residues of
    # dx/((x - 2) y) at the three places above x = 2 span a space of
    # dimension two over the rationals, and over their field K = Q(zeta,
    # 9^(1/3)) the class numbers of the reductions modulo 61, 67, 73 (63,
    # 63, 81) bound the order of the torsion of J(K) by 9 (the reduction
    # is injective on the torsion prime to p: Katz). No multiple 1, 3, 9
    # of the divisors is principal, so they are not torsion and the
    # integral is not elementary (Trager's theorem: an elementary integral
    # makes every divisor of the residue basis torsion).
    f = 1 / ((x - 2) * pow(x**3 + 1, Rational(1, 3)))
    assert is_nonelementary_on_curve(f, x) is True
    result = integrate_on_curve(f, x)
    assert result.nonelementary is True and result.remainder is not None


def test_torsion_divisors_are_still_found() -> None:
    # the multiples are now the divisors of the bound: the elementary
    # integrals keep their antiderivatives
    for f in [1 / (x * pow(x**3 + 1, Rational(1, 3))), 1 / (x * sqrt(1 - x**3)),
              pow(x**3 + 2, Rational(1, 3)) / x]:
        F = curve_antiderivative(f, x)
        assert F is not None, f
        _vanishes(diff(F, x) - f)
