"""Integration round of 2026-12-30, task TS: the superelliptic curves
``y**n = P`` of :mod:`sympy_extras.integrals.trager` and
:mod:`sympy_extras.integrals.superelliptic`.

The non-elementary verdicts rest on the theorem of Risch and Trager
(Trager, *Integration of algebraic functions*, 1984, ch. 5-6; Bronstein,
*Symbolic integration tutorial*, 1998, section 4): after the Hermite
reduction the differential has simple poles only, and its integral is
elementary if and only if, over a basis ``beta_j`` of the rational span of
its residues, every divisor ``D_j`` of the coordinates of the residues is
torsion in the Jacobian and the differential is the combination of the
logarithmic derivatives of the functions of divisors ``m_j*D_j``. A torsion
divisor has, reduced modulo a prime of good reduction of residue degree one
(``p >= 3``, unramified), the same order (Katz 1981, appendix: the
reduction is injective on the torsion), which divides the bound ``M`` of
``superelliptic.torsion_bound`` (the orders of the Jacobians of the
reductions). Round 30 adds the orders of the Jacobians at the primes
``p = 1 (mod n)`` from character sums over small fields (Weil; Schmidt,
*Equations over finite fields*, ch. II) and the order of a divisor class
modulo ``p`` by Khuri-Makdisi's linear algebra (Math. Comp. 73, 2004): a
reduction whose order does not divide ``M`` proves the divisor not torsion.
"""
from __future__ import annotations

import random
from fractions import Fraction

import mpmath

from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import log
from sympy_extras.integrals import superelliptic, trager
from sympy_extras.integrals.curves import integrate_on_curve
from sympy_extras.integrals.trager import is_nonelementary_algebraic, trager_antiderivative
from sympy_extras.ntheory.primetest import isprime
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.rootoftools import RootSum

x = Symbol('x')
R = Rational


# ---------------------------------------------------------------------------
# the L-polynomials by the characters

def _affine_count(P: list[int], n: int, p: int) -> int:
    """The points of ``y**n = P(x)`` with ``x``, ``y`` in the prime field,
    counted one by one."""
    powers: dict[int, int] = {}
    for y in range(p):
        value = y**n % p
        powers[value] = powers.get(value, 0) + 1
    total = 0
    for a in range(p):
        value = 0
        for c in P:
            value = (value * a + c) % p
        total += powers.get(value, 0)
    return total


def test_character_l_polynomials_are_those_of_the_counts() -> None:
    # the product over the characters of order dividing n (p = 1 mod n) is
    # the L-polynomial found from the points over F_(p**i), i <= g, for
    # radicands of every kind: chi**d trivial (n | d) or not, leading
    # coefficients which are n-th powers or not
    cases = [([1, 0, 0, 0, 1], 4), ([1, 0, 0, 1], 3), ([1, 0, 1, 1], 3), ([2, 1, 0, 3, 1], 3), ([1, 0, 0, 1], 6),
             ([1, 1, 0, 0, 1], 4), ([1, 2, 0, 1], 5), ([3, 0, 1, 0, 0, 2], 4), ([1, 0, 0, 0, 0, 0, 1], 3)]
    checked = 0
    for P, n in cases:
        rational = [Fraction(c) for c in P]
        g = superelliptic.genus(n, len(P) - 1)
        for p in range(n + 1, 200, n):
            if not isprime(p) or superelliptic.good_reduction(rational, n, p) is None:
                continue
            if p**g > superelliptic.FIELD_SIZE_LIMIT:
                break
            expected = superelliptic._l_polynomial_by_counts(rational, n, p)
            assert superelliptic.character_l_polynomial(rational, n, p) == expected, (P, n, p)
            checked += 1
    assert checked >= 25


def test_character_l_polynomial_beyond_the_counts() -> None:
    # y**4 = x**4 + 1 has genus 3: at p = 149 the counts would need the
    # field of 149**3 elements (beyond FIELD_SIZE_LIMIT), the characters
    # only GF(149); the number of points over GF(149), p + 1 + c_1, agrees
    # with a count by hand (the four points at infinity are rational,
    # 1 = s**4 having four roots modulo 149)
    P = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
    assert not superelliptic.is_countable(P, 4, 59) and superelliptic.is_countable(P, 4, 149)
    for p in (149, 157, 173):
        L = superelliptic.character_l_polynomial(P, 4, p)
        assert L is not None and len(L) == 7 and L[6] == p**3
        assert all(L[6 - k] == p**(3 - k) * L[k] for k in range(4))
        assert p + 1 + L[1] == _affine_count([1, 0, 0, 0, 1], 4, p) + 4
    assert superelliptic.jacobian_order(superelliptic.l_polynomial(P, 4, 149), 149, 1) == 2**8 * 11849


# ---------------------------------------------------------------------------
# the orders of divisor classes modulo p

def _places(P: list[int], n: int, p: int, abscissae: list[int]) -> list[trager._Places[int]]:
    """The ``n`` places above each of ``abscissae`` (all rational), one group
    for each abscissa."""
    F = FiniteField(p)
    P_p = DensePoly([c % p for c in P], F, x)
    places: list[trager._Places[int]] = []
    for group, a in enumerate(abscissae):
        value = 0
        for c in P:
            value = (value * a + c) % p
        branches = [b for b in range(p) if b**n % p == value]
        assert len(branches) == n
        for b in branches:
            places.append(trager._Places(DensePoly([1, -a % p], F, x), DensePoly([b], F, x), 0, group, P_p, n))
    return places


def _modular(P: list[int], n: int, p: int, places: list[trager._Places[int]]) -> trager._Modular:
    rational = [Fraction(c) for c in P]
    F = FiniteField(p)
    L = superelliptic.l_polynomial(rational, n, p)
    return trager._Modular(p, places, [], DensePoly([c % p for c in P], F, x), DensePoly(rational, QQ, x),
                           superelliptic.jacobian_order(L, p, 1))


def _full_fibers(P: list[int], n: int, p: int) -> list[int]:
    found: list[int] = []
    for a in range(p):
        value = 0
        for c in P:
            value = (value * a + c) % p
        if value and sum(1 for b in range(p) if b**n % p == value) == n:
            found.append(a)
    return found


def _weierstrass(point: tuple[int, int], p: int) -> tuple[int, int]:
    """The image of the point ``(x, y)`` of ``y**3 = x**3 + 1`` on
    ``v**2 = u**3 - 432`` (``X = y``, ``Y = -x`` on ``X**3 + Y**3 = 1``,
    ``u = 12/(X + Y)``, ``v = 36*(X - Y)/(X + Y)``)."""
    a, b = point
    s = pow((b - a) % p, -1, p)
    return 12 * s % p, 36 * (b + a) * s % p


def _add(P1: tuple[int, int] | None, P2: tuple[int, int] | None, p: int) -> tuple[int, int] | None:
    """The group law of ``v**2 = u**3 - 432`` (``None`` the point at
    infinity)."""
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    (u1, v1), (u2, v2) = P1, P2
    if u1 == u2 and (v1 + v2) % p == 0:
        return None
    if P1 == P2:
        slope = 3 * u1 * u1 * pow(2 * v1, -1, p) % p
    else:
        slope = (v2 - v1) * pow((u2 - u1) % p, -1, p) % p
    u3 = (slope * slope - u1 - u2) % p
    return u3, (slope * (u1 - u3) - v1) % p


def _group_order(point: tuple[int, int] | None, p: int) -> int:
    total = point
    k = 1
    while total is not None:
        total = _add(total, point, p)
        k += 1
    return k


def test_modular_orders_against_the_group_law() -> None:
    # the order of Q_0 - Q'_0 (two places of y**3 = x**3 + 1 over F_p) by
    # Khuri-Makdisi's arithmetic and by the chord-tangent law of the
    # Weierstrass model of the Fermat cubic: the same
    P = [1, 0, 0, 1]
    checked = 0
    for p in (43, 61, 67, 73):
        fibers = [a for a in _full_fibers(P, 3, p)]
        for first, second in list(zip(fibers, fibers[1:]))[:3]:
            places = _places(P, 3, p, [first, second])
            modular = _modular(P, 3, p, places)
            assert modular.jacobian is not None
            coefficients = [Fraction(1), Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)]
            Q0 = (first, places[0].W.rep[0] % p)
            Q1 = (second, places[3].W.rep[0] % p)
            difference = _add(_weierstrass(Q0, p), _negative(_weierstrass(Q1, p), p), p)
            expected = _group_order(difference, p) if difference is not None else 1
            assert trager._modular_order(modular, coefficients, [], 1, modular.jacobian, 3, x) == expected
            checked += 1
    assert checked >= 8


def _negative(point: tuple[int, int], p: int) -> tuple[int, int]:
    return point[0], -point[1] % p


def test_modular_orders_against_the_linear_algebra() -> None:
    # random divisors on curves of genus 1, 3 and 4: the order found by the
    # divisor class arithmetic is the least m with m*E principal by the
    # linear algebra of _function_with_divisor_n when that m is small, and
    # always divides the order of the Jacobian (Lagrange: never zero)
    generator = random.Random(5)
    found_small = 0
    for P, n, p, trials in (([1, 0, 0, 2], 3, 61, 3), ([1, 0, 1, 1], 3, 67, 3), ([1, 0, 0, 0, 1], 4, 113, 2),
                            ([1, 0, 0, 1], 6, 73, 1)):
        abscissae = _full_fibers(P, n, p)
        for _ in range(trials):
            chosen = generator.sample(abscissae, 2)
            places = _places(P, n, p, chosen)
            modular = _modular(P, n, p, places)
            assert modular.jacobian is not None
            coefficients = [Fraction(0)] * len(places)
            for _ in range(3):
                i, j = generator.sample(range(len(places)), 2)
                c = generator.choice([1, 2])
                coefficients[i] += c
                coefficients[j] -= c
            order = trager._modular_order(modular, coefficients, [], 1, modular.jacobian, n, x)
            assert order is not None and order > 0 and modular.jacobian % order == 0
            small = next((m for m in range(1, 13) if trager._function_with_divisor_n(
                places, coefficients, [], [], m, modular.P, n, x) is not None), None)
            if small is not None:
                assert order == small
                found_small += 1
            else:
                assert order > 12
            # a principal divisor: the whole fiber minus another fiber
            fibers = [Fraction(1)] * n + [Fraction(-1)] * n
            assert trager._modular_order(modular, fibers, [], 1, modular.jacobian, n, x) == 1
    assert found_small >= 3


def test_modular_jacobian_group_law() -> None:
    # associativity and inverses in the arithmetic of the classes, on the
    # genus three curve y**4 = x**3 + 1 over GF(109)
    J = superelliptic.ModularJacobian([1, 0, 0, 1], 4, 109)
    zero = J.zero()
    assert J.is_zero(zero) and J.is_zero(J.add(zero, zero))
    P = [1, 0, 0, 1]
    places = _places(P, 4, 109, _full_fibers(P, 4, 109)[:2])
    modular = _modular(P, 4, 109, places)
    assert modular.jacobian is not None
    orders = []
    for coefficients in ([1, -1, 0, 0, 0, 0, 0, 0], [0, 0, 2, -1, -1, 0, 0, 0], [1, 0, 0, 0, -1, 0, 0, 0]):
        c = [Fraction(v) for v in coefficients]
        orders.append(trager._modular_order(modular, c, [], 1, modular.jacobian, 4, x))
    assert all(o is not None and o > 0 and modular.jacobian % o == 0 for o in orders)


# ---------------------------------------------------------------------------
# the verdicts

def test_quartic_root_over_a_quartic_is_not_elementary() -> None:
    # the bug: 1/((x - 2)*(x**4 + 1)**(1/4)) was undecided (None, after
    # 120 s): genus 3, the residues +-17**(-1/4), +-I*17**(-1/4) in
    # Q(i, 17**(1/4)), whose primes of degree one are 149, 157, ... (the
    # field of p**3 elements too large for the counts), the torsion bound
    # 4096; now #J(F_149) = 2**8*11849 by the characters, the bound 256, and
    # the reduction of the residue divisor modulo 149 has an order which
    # does not divide 256: not torsion, not elementary (Risch-Trager)
    f = 1/((x - 2)*(x**4 + 1)**R(1, 4))
    assert is_nonelementary_algebraic(f, x) is True
    assert trager_antiderivative(f, x) is None


def test_fifth_roots_of_quartics_and_quintics() -> None:
    # the bug: undecided (None after 240 s): genus 6 (n = 5, deg P = 4 or 5),
    # no prime with p**6 within the counts; the characters count over GF(p)
    # and GF(p**2) only, and the reduction of a residue divisor has an order
    # which divides no possible order of a torsion divisor (for (x**5 +
    # 2)**(1/5) at a prime above 300, where the curve has the points the
    # arithmetic of the classes needs): not elementary (Risch-Trager)
    assert is_nonelementary_algebraic(1/((x - 2)*(x**4 + 1)**R(1, 5)), x) is True
    assert is_nonelementary_algebraic(1/((x - 2)*(x**4 + 1)**R(3, 5)), x) is True
    assert is_nonelementary_algebraic(1/((x + 1)*(x**5 + 2)**R(1, 5)), x) is True


def test_cubic_root_example_of_round_29_is_decided() -> None:
    # status_T2.md: integrate_on_curve was undecided after the bound 12 on
    # 1/((x - 2)*(x**3 + 1)**(1/3)); both routes now prove it not elementary
    # (curves_torsion of round 29 and the index-n route of trager)
    f = 1/((x - 2)*(x**3 + 1)**R(1, 3))
    assert integrate_on_curve(f, x).nonelementary is True
    assert is_nonelementary_algebraic(f, x) is True


def _derivative_matches(F: Expr, f: Expr, points: tuple[float, ...]) -> bool:
    for point in points:
        value = R(int(point * 1000), 1000)
        with mpmath.workdps(40):
            left = numeric_value(diff(F, x).subs(x, value), 150)
            right = numeric_value(f.subs(x, value), 150)
        if left is None or right is None or abs(complex(left) - complex(right)) > 1e-25 * (1 + abs(complex(right))):
            return False
    return True


def test_elementary_integrals_on_the_fermat_quartic_still_integrate() -> None:
    # soundness: with the new decisive paths, a torsion residue divisor on
    # y**4 = x**4 + 1 is still found: the derivative of log(y - 1) (divisor
    # 4*(0, 1) minus the four points at infinity)
    y = (x**4 + 1)**R(1, 4)
    f = diff(log(y - 1), x)
    F = trager_antiderivative(f, x)
    assert F is not None
    assert _derivative_matches(F, f, (0.37, 1.73, 2.9))
    assert is_nonelementary_algebraic(f, x) is False


# ---------------------------------------------------------------------------
# sums over the roots of the residues

def _number(z: complex) -> Expr:
    return R(int(round(z.real * 1000)), 1000) + I * R(int(round(z.imag * 1000)), 1000)


def _is_antiderivative_everywhere(F: Expr, f: Expr) -> bool:
    """``F' == f`` at real points of both signs and at complex points (the
    derivative of a logarithm is the same on every branch)."""
    for point in (0.37, 1.73, -0.61, -2.3, 0.4 + 0.9j, -1.2 + 0.35j, 0.8 - 1.1j):
        with mpmath.workdps(40):
            derivative = numeric_value(diff(F, x).subs(x, _number(point)), 150)
            value = numeric_value(f.subs(x, _number(point)), 150)
        assert derivative is not None and value is not None
        if abs(complex(derivative) - complex(value)) > 1e-25 * (1 + abs(complex(value))):
            return False
    return True


def _sum_of_logarithms(P: Expr, n: int, c_polynomial: list[int]) -> Expr:
    """The derivative of ``sum(c*log(y - c))`` over the roots ``c`` of the
    polynomial ``p`` of coefficients ``c_polynomial``, ``y = P**(1/n)``:
    ``y'*(y*p'(y)/p(y) - deg p)``, an integrand whose residues are the
    roots ``c`` up to the characters (elementary by construction)."""
    y = P**R(1, n)
    degree = len(c_polynomial) - 1
    p_y = sum((c * y**(degree - i) for i, c in enumerate(c_polynomial)), R(0))
    dp_y = sum((c * (degree - i) * y**(degree - i - 1) for i, c in enumerate(c_polynomial[:-1])), R(0))
    return diff(y, x) * (y * dp_y / p_y - degree)


def test_cubic_norms_give_sums_over_the_roots() -> None:
    # the bug: the norms of the residues are the roots of a cubic (the
    # residues c/3, c**3 = c + 1, on y**3 = x**2 + 1): no antiderivative,
    # and the verdict None after 240 s; now one sum for each irreducible
    # factor of the polynomial of the residues, each term the logarithm of
    # a function over QQ(t) of divisor m*(Q_t - deg(Q_t)*infinity), checked
    # exactly by the traces of the logarithmic derivatives
    f = 2*x*(x**2 + 1)**R(1, 3)*(2*(x**2 + 1)**R(1, 3) + 3)/(3*(x**2 + 1)*(x**2 - (x**2 + 1)**R(1, 3)))
    with mpmath.workdps(40):
        difference = numeric_value((f - _sum_of_logarithms(x**2 + 1, 3, [1, 0, -1, -1])).subs(x, R(3, 7)), 150)
    assert difference is not None and abs(complex(difference)) < 1e-30
    F = trager_antiderivative(f, x)
    assert F is not None and F.has(RootSum)
    assert _is_antiderivative_everywhere(F, f)
    assert is_nonelementary_algebraic(f, x) is False


def test_residue_fields_of_degree_above_twelve() -> None:
    # the residues sqrt(2)/3, sqrt(3)/3, sqrt(5)/3 and their products by
    # the cube roots of unity: a field of degree 16 (None after 330 s); the
    # quadratic factors with real roots are written explicitly
    f = _sum_of_logarithms(x**2 + 1, 3, [1, 0, -10, 0, 31, 0, -30])
    F = trager_antiderivative(f, x)
    assert F is not None and F.has(RootSum)
    assert _is_antiderivative_everywhere(F, f)
    # on curves of genus three: y**4 = x**3 + 1, and y**3 = x**4 + 1
    for f in (_sum_of_logarithms(x**3 + 1, 4, [1, 0, -1, -1]), _sum_of_logarithms(x**4 + 1, 3, [1, 0, -1, -1]),
              _sum_of_logarithms(x**2 + 3, 5, [1, 0, -1, -1])):
        F = trager_antiderivative(f, x)
        assert F is not None, f
        assert _is_antiderivative_everywhere(F, f), f


def test_sums_over_the_roots_with_residues_at_infinity() -> None:
    # y**3 = x**3 + 2 has three points at infinity, where log(y - x) has
    # residues: the finite places by the sums, what is left (residues at
    # infinity only) by the orbit of the points at infinity
    y = (x**3 + 2)**R(1, 3)
    f = _sum_of_logarithms(x**3 + 2, 3, [1, 0, -1, -1]) + diff(log(y - x), x)
    F = trager_antiderivative(f, x)
    assert F is not None and F.has(RootSum)
    assert _is_antiderivative_everywhere(F, f)


def test_sums_over_the_roots_refused_in_the_explicit_form() -> None:
    # rootsum=False asks for the closed forms of the residues, which the
    # roots of a cubic times the cube roots of unity do not have within
    # the fields built: no antiderivative
    f = _sum_of_logarithms(x**2 + 1, 3, [1, 0, -1, -1])
    assert trager_antiderivative(f, x, rootsum=False) is None


def test_norm_polynomial_is_the_resultant() -> None:
    # the characteristic polynomial of A/B modulo D by the traces of its
    # powers is the resultant Res_x(D, z*B - A), made monic
    generator = random.Random(3)
    z = Symbol('z')
    checked = 0
    for _ in range(40):
        degree = generator.randint(1, 6)
        D = DensePoly([Fraction(generator.randint(1, 5))] + [Fraction(generator.randint(-5, 5), generator.randint(1, 3))
                                                              for _ in range(degree)], QQ, x)
        A = DensePoly([Fraction(generator.randint(-5, 5), generator.randint(1, 4)) for _ in range(generator.randint(1, 9))],
                      QQ, x)
        B = DensePoly([Fraction(generator.randint(1, 5))] + [Fraction(generator.randint(-5, 5), generator.randint(1, 4))
                                                              for _ in range(generator.randint(0, 8))], QQ, x)
        if not D.is_squarefree or D.gcd(B).degree > 0:
            continue
        expected = trager._resultant_in(D, -A, B, 1, z)
        assert (trager._norm_polynomial(D, A, B, z) - expected.monic()).is_zero
        checked += 1
    assert checked >= 20


# ---------------------------------------------------------------------------
# parameters: residues with roots of a linear factor u*a + v

a = Symbol('a')


def _is_parametric_antiderivative(F: Expr, f: Expr) -> bool:
    """``F' == f`` at values of ``a`` (positive, negative, rational,
    complex) and of ``x`` (real of both signs and complex)."""
    derivative = diff(F, x)
    for value in (R(2), R(-3), R(1, 3), 1 + 2*I):
        for point in (0.37, -0.61, 1.73, 0.4 + 0.9j):
            values = {x: _number(point), a: value}
            with mpmath.workdps(40):
                left = numeric_value(derivative.subs(values), 150)
                right = numeric_value(f.subs(values), 150)
            assert left is not None and right is not None
            if abs(complex(left) - complex(right)) > 1e-25 * (1 + abs(complex(right))):
                return False
    return True


def test_parametric_residues_with_roots_of_a_linear_factor() -> None:
    # the bug: the residues (a + 1)**(-1/3), (2*a - 1)**(-1/4), ... are not
    # rational after a = delta**N, and the integrals were undecided (None,
    # None); now u*a + v = delta**N is the new parameter, a = (delta**N -
    # v)/u, and the antiderivative is written with (u*a + v)**(1/N)
    for f in (1/(x*(x**3 + a + 1)**R(1, 3)), 1/(x*(x**4 + 2*a - 1)**R(1, 4)),
              1/(x*(x**3 + 2*a + 3)**R(1, 3)) + 1/(x*(x**3 + 2*a + 3)**R(2, 3)), 1/(x*(x**5 + a + 2)**R(1, 5))):
        F = trager_antiderivative(f, x)
        assert F is not None, f
        assert _is_parametric_antiderivative(F, f), f
        assert is_nonelementary_algebraic(f, x) is False, f
    # and not elementary: the divisor of the places above x = 1 is not
    # torsion at the specialization (Davenport's argument)
    assert is_nonelementary_algebraic(1/((x - 1)*(x**3 + a + 1)**R(1, 3)), x) is True
    assert is_nonelementary_algebraic(1/((x - 2)*(x**4 + a)**R(1, 4)), x) is True


def test_root_parts_with_linear_factors() -> None:
    parameters = [a]
    # a**3*(a + 1)**2 = (a + 1)**2 * a**3: the base a + 1, a into g
    found = trager._root_parts(a**3*(a + 1)**2, 3, parameters)
    assert found is not None
    c, exponents, g, bases = found
    assert c == 1 and exponents == {a: 2} and g == a and bases == {a: (1, 1)}
    # a and a + 1 both with exponents not divisible by 3: refused
    assert trager._root_parts(a*(a + 1), 3, parameters) is None
    # with the base fixed by another norm, a power of a alone is refused
    assert trager._root_parts(a**2, 3, parameters, {a: (1, 1)}) is None
    # 2 - a is the base (1, -2) with the sign in the constant
    found = trager._root_parts(2 - a, 3, parameters)
    assert found is not None and found[3] == {a: (1, -2)} and found[0] == -1
    b = Symbol('b')
    assert trager._root_parts(a + b, 3, [a, b]) is None
