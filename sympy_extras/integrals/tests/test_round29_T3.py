"""Integration round of 2026-12-29, task T3: the logarithmic part of the
integrals on the curves ``y**n = P`` of :mod:`sympy_extras.integrals.trager`
(a proved torsion bound by reduction modulo primes, the verdict exposed by
``is_nonelementary_algebraic``, parameters, larger fields of residues).

The non-elementary verdicts rest on the theorem of Risch and Trager
(Trager, *Integration of algebraic functions*, 1984, ch. 5-6; Bronstein,
*Symbolic integration tutorial*, 1998, section 4): after the Hermite
reduction the differential has simple poles only, and its integral is
elementary if and only if, over a basis ``beta_j`` of the rational span of
its residues, every divisor ``D_j`` of the coordinates of the residues is
torsion in the Jacobian and the differential is the combination of the
logarithmic derivatives of the functions of divisors ``m_j*D_j``. A divisor
is torsion if and only if ``M*D_j`` is principal for a multiple ``M`` of the
order of the torsion points of the Jacobian, which the reductions of the
curve modulo two good primes give (the reduction is injective on the
torsion prime to the characteristic: Katz 1981, Silverman VII.3.1).
"""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.evalf import numeric_value
from sympy_extras.integrals import superelliptic, trager
from sympy_extras.integrals.trager import is_nonelementary_algebraic, trager_antiderivative, trager_reduce
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.polyclasses import DensePoly

x = Symbol('x')
R = Rational


# ---------------------------------------------------------------------------
# helpers

def _projective_count(P: list[int], n: int, p: int) -> int:
    """The points over the prime field of the plane curve ``Y**n = P(X, Z)``
    (``P`` of degree ``n``, homogenised), counted one by one: an
    independent count of the points of the smooth curve ``y**n = P(x)``
    when ``P`` is squarefree of degree ``n`` modulo ``p``."""
    count = 0
    for X in range(p):
        value = 0
        for c in P:
            value = (value * X + c) % p
        for Y in range(p):
            if (pow(Y, n, p) - value) % p == 0:
                count += 1
    for Y in range(p):
        if (pow(Y, n, p) - P[0]) % p == 0:
            count += 1
    return count


def _values(F: Expr, f: Expr, point: complex) -> tuple[complex, complex]:
    """``F'`` and ``f`` at ``point``."""
    with mpmath.workdps(40):
        derivative = numeric_value(diff(F, x).subs(x, _number(point)), 150)
        value = numeric_value(f.subs(x, _number(point)), 150)
    assert derivative is not None and value is not None
    return complex(derivative), complex(value)


def _number(z: complex) -> Expr:
    return R(int(round(z.real * 1000)), 1000) + I * R(int(round(z.imag * 1000)), 1000)


def _is_antiderivative_everywhere(F: Expr, f: Expr) -> bool:
    """``F' == f`` numerically at real points of both signs and at complex
    points (where both are analytic, away from the cuts of the
    principal roots: the cuts of ``F`` are those of ``f``)."""
    for point in (0.37, 1.73, -0.61, -2.3, 0.4 + 0.9j, -1.2 + 0.35j, 0.8 - 1.1j):
        derivative, value = _values(F, f, point)
        if abs(derivative - value) > 1e-25 * (1 + abs(value)):
            return False
    return True


# ---------------------------------------------------------------------------
# the numbers of points and the orders of the Jacobians

def test_point_counts_against_the_plane_curve() -> None:
    # y**3 = P with P of degree 3: the plane cubic Y**3 = P(X, Z) is smooth
    # when P is squarefree modulo p, and its points are those of the curve
    for P in ([1, 0, 0, 1], [1, 0, 1, 1], [2, -1, 0, 3], [1, 3, -2, 5]):
        rational = [Fraction(c) for c in P]
        for p in (5, 7, 11, 13, 19, 31):
            if superelliptic.good_reduction(rational, 3, p) is None:
                continue
            [count] = superelliptic.point_counts(rational, 3, p, 1)
            assert count == _projective_count([c % p for c in P], 3, p), (P, p)


def test_jacobian_orders_of_genus_two() -> None:
    # genus 2: #J(F_q) = (N_1**2 + N_2)/2 - q (Stichtenoth, chapter 5)
    P = [Fraction(c) for c in (1, 0, 2, -1, 0, 3)]
    for p in (5, 7, 11, 13):
        if superelliptic.good_reduction(P, 2, p) is None:
            continue
        N1, N2 = superelliptic.point_counts(P, 2, p, 2)
        L = superelliptic.l_polynomial(P, 2, p)
        assert superelliptic.jacobian_order(L, p, 1) == (N1 * N1 + N2) // 2 - p
        # over F_(p**2) the order is the product over the conjugate Frobenius
        assert superelliptic.jacobian_order(L, p, 2) % superelliptic.jacobian_order(L, p, 1) == 0
        assert L[0] == 1 and L[-1] == p**2


def test_torsion_bounds_of_known_curves() -> None:
    # y**2 = x**3 + 1 is the curve 36a1 with torsion Z/6 over Q; the Fermat
    # cubic y**3 = x**3 + 1 (27a1) has torsion Z/3 over Q and (Z/3)**2 over
    # Q(zeta_3): the bound is a multiple of the torsion order
    cubic = [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]
    assert superelliptic.torsion_bound(cubic, 2) == 6
    assert superelliptic.torsion_bound(cubic, 3) == 3
    bound = superelliptic.torsion_bound(cubic, 3, [Fraction(1), Fraction(1), Fraction(1)])
    assert bound is not None and bound % 9 == 0
    # genus 0: every divisor of degree zero is principal
    assert superelliptic.torsion_bound([Fraction(1), Fraction(1)], 5) == 1
    assert superelliptic.genus(4, 3) == 3 and superelliptic.genus(6, 2) == 2


def test_residue_degrees() -> None:
    # Q(zeta_3): p = 1 mod 3 splits, p = 2 mod 3 is inert, 3 ramifies
    cyclotomic = [Fraction(1), Fraction(1), Fraction(1)]
    assert [superelliptic.residue_degree(cyclotomic, p) for p in (3, 5, 7, 11, 13)] == [None, 2, 1, 2, 1]
    assert superelliptic.integral_minimal_polynomial([Fraction(1), Fraction(1, 2), Fraction(1, 3)]) == ([1, 3, 12], 6)


def _weierstrass(point: tuple[int, int], p: int) -> tuple[int, int]:
    """The image of the point ``(x, y)`` of ``y**3 = x**3 + 1`` on
    ``v**2 = u**3 - 432``: with ``X = y``, ``Y = -x`` on the Fermat cubic
    ``X**3 + Y**3 = 1``, ``u = 12/(X + Y)``, ``v = 36*(X - Y)/(X + Y)``."""
    a, b = point
    s = pow((b - a) % p, -1, p)
    return 12 * s % p, 36 * (b + a) * s % p


def _add(P1: tuple[int, int] | None, P2: tuple[int, int] | None, p: int) -> tuple[int, int] | None:
    """The group law of ``v**2 = u**3 - 432`` over the prime field (``None``
    the point at infinity)."""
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


def _order(point: tuple[int, int] | None, p: int) -> int:
    total = point
    k = 1
    while total is not None:
        total = _add(total, point, p)
        k += 1
    return k


def test_orders_of_divisors_modulo_p_against_the_group_law() -> None:
    # the order of Q_0 - Q_1 on y**3 = x**3 + 1 over F_p by the linear algebra
    # of _function_with_divisor_n (the least m with m*(Q_0 - Q_1) principal)
    # and by the group law of the Weierstrass model: the same
    checked = 0
    for p in (13, 19, 31, 37):
        F = FiniteField(p)
        P_p = DensePoly([1, 0, 0, 1], F, x)
        points = [(a, b) for a in range(p) for b in range(p)
                  if (b**3 - a**3 - 1) % p == 0 and b != 0 and (b - a) % p != 0]
        zeta = next(z for z in range(2, p) if pow(z, 3, p) == 1)
        pairs = [(first, second) for first in points for second in points if first[0] != second[0]]
        for first, second in pairs[::max(1, len(pairs) // 4)]:
            # the three places above each abscissa (the branches W, zeta*W,
            # zeta**2*W), the divisor Q_0 - Q_1 on the first of each
            places = [trager._Places(DensePoly([1, -point[0] % p], F, x), DensePoly([point[1] * zeta**l % p], F, x), 0,
                                     group, P_p, 3)
                      for group, point in enumerate((first, second)) for l in range(3)]
            coefficients = [Fraction(1), Fraction(0), Fraction(0), Fraction(-1), Fraction(0), Fraction(0)]
            difference = _add(_weierstrass(first, p), _neg(_weierstrass(second, p), p), p)
            expected = _order(difference, p) if difference is not None else 1
            m = next(m for m in range(1, 4 * p) if trager._function_with_divisor_n(
                places, coefficients, [], [], m, P_p, 3, x) is not None)
            assert m == expected, (p, first, second)
            checked += 1
    assert checked >= 8


def _neg(point: tuple[int, int], p: int) -> tuple[int, int]:
    return point[0], -point[1] % p


# ---------------------------------------------------------------------------
# the verdicts

def test_residue_divisors_proved_not_torsion() -> None:
    # the bug: the torsion search stopped at 12n and left these undecided
    # (None, and 17 s for the last); the residue divisor is proved not
    # torsion (its reductions modulo two primes of degree one have orders
    # which no torsion point has), so by the theorem of Risch and Trager
    # the integrals are not elementary
    for f in (1 / (x * (x**3 + x + 1)**R(1, 3)), 1 / ((x - 2) * (x**3 + 1)**R(1, 3)),
              1 / ((x**2 + 1) * (x**3 + 1)**R(1, 3)), 1 / (x * (x**3 + x + 1)**R(1, 4))):
        assert is_nonelementary_algebraic(f, x) is True, f
        assert trager_antiderivative(f, x) is None, f
        reduced = trager_reduce(f, x)
        assert reduced is not None and reduced[0] == 0, f


def test_a_component_proved_not_elementary() -> None:
    # the integral of one component is elementary, that of the other is not:
    # the remainder is the second component and the verdict is True (the
    # component A_k*y**k is sum(zeta**(-l*k)*f(x, zeta**l*y))/n)
    y = (x**3 + 1)**R(1, 3)
    f = 1 / (x * y) + y / (x - 2)
    reduced = trager_reduce(f, x)
    assert reduced is not None
    F, h = reduced
    assert h != 0 and F != 0
    assert _is_antiderivative_everywhere(F, f - h)
    assert is_nonelementary_algebraic(f, x) is True


def test_elementary_integrals_of_index_n_still_found() -> None:
    # the logarithmic part found with the proved bound, checked at real
    # points of both signs and at complex points
    for f in (1 / (x * (x**3 + 1)**R(1, 3)), 1 / (x * (x**3 - 2)**R(1, 3)), 1 / (x**3 + 1)**R(1, 3),
              1 / (x * (x**4 + 1)**R(1, 4)), 1 / (x * (x**2 + 1)**R(1, 3))):
        F = trager_antiderivative(f, x)
        assert F is not None, f
        assert _is_antiderivative_everywhere(F, f), f
        assert is_nonelementary_algebraic(f, x) is False, f


# ---------------------------------------------------------------------------
# parameters

a, b = Symbol('a'), Symbol('b')


def test_parametric_components_proved_not_elementary() -> None:
    # the bug: a component with parameters was refused at once (None);
    # its Hermite reduction now runs over QQ(a, b) and the logarithmic part
    # is decided at values of the parameters where the reduced
    # differential specializes well. The generic integral is not
    # elementary when it is not at such a value (if it were, the
    # differential would be sum(beta_j/m_j*du_j/u_j) with beta_j among its
    # residues, Risch-Trager, and its specialization too: the curve has
    # good reduction there; Davenport 1981 for transcendental constants)
    for f in (1 / ((x - a) * (x**3 + 1)**R(1, 3)), (x**3 + a)**R(1, 3) / (x - 1),
              1 / ((x - b) * (x**3 + a)**R(1, 3)), 1 / (x * (x**3 + a * x + 1)**R(1, 3))):
        assert is_nonelementary_algebraic(f, x) is True, f
        reduced = trager_reduce(f, x)
        assert reduced is not None and reduced[0] == 0, f
    # a pole of order two at infinity for the generic values (x/y**1 on
    # y**3 = x**3 + a; Chebyshev's theorem agrees: m = 1, n = 3, p = -1/3)
    assert is_nonelementary_algebraic(x / (x**3 + a)**R(1, 3), x) is True


def _is_parametric_antiderivative(F: Expr, f: Expr, values: list[Expr]) -> bool:
    """``F' == f`` at real points of both signs and complex points for
    each value of ``a`` (positive, negative, complex)."""
    return all(_is_antiderivative_everywhere(F.subs(a, v), f.subs(a, v)) for v in values)


def test_parametric_logarithmic_parts() -> None:
    # the bug: the logarithmic part of a component with parameters was
    # refused (None). The norms of the residues are rational functions of
    # the parameters whose n-th roots are rational after a = delta**N; the
    # logarithms are found over Q(zeta, ...)(delta) with the orders of the
    # residue divisors of a specialization (injective on the torsion), and
    # delta = a**(1/N) gives the antiderivative for every a: checked at
    # a = 2, -3 and 1 + 2*I, at real points of both signs and complex ones
    # (Chebyshev: all these binomials are elementary)
    values: list[Expr] = [Rational(2), Rational(-3), 1 + 2 * I]
    for f in (x / (x**3 - a)**R(2, 3), 1 / (x * (x**3 + a)**R(1, 3)), (x**3 + a)**R(-1, 3),
              x**3 / (x**3 + a)**R(1, 3), 1 / (x * (x**4 + a)**R(1, 4)), 1 / (x * (x**3 - a**2)**R(1, 3))):
        F = trager_antiderivative(f, x)
        assert F is not None, f
        assert _is_parametric_antiderivative(F, f, values), f
        assert is_nonelementary_algebraic(f, x) is False, f
    # two parameters, and a pole whose residue has the parameter in it
    F = trager_antiderivative(1 / (x * (a * x**3 + b)**R(1, 3)), x)
    assert F is not None
    assert _is_parametric_antiderivative(F.subs(b, Rational(5, 2)), 1 / (x * (a * x**3 + Rational(5, 2))**R(1, 3)),
                                         values)


def test_no_residue_is_a_differential_of_the_first_kind() -> None:
    # the bug: a reduced differential without residues was left undecided
    # (None); with simple poles only and no residue it is a nonzero
    # differential of the first kind, whose integral is not elementary
    # (Chebyshev agrees for (x**3 + 1)**(-2/3): m = 0, n = 3, p = -2/3)
    assert is_nonelementary_algebraic((x**3 + a)**R(-2, 3), x) is True
    assert is_nonelementary_algebraic((x**3 + 1)**R(-2, 3), x) is True
    # dx/y**2 on y**3 = x**3 + 1 is of the first kind, dx/y has residues at
    # infinity, dx/(x*y**2) a pole at x = 0
    P = DensePoly([Fraction(1), Fraction(0), Fraction(0), Fraction(1)], QQ, x)
    one, zero = DensePoly([Fraction(1)], QQ, x), DensePoly([], QQ, x)
    D_x = DensePoly([Fraction(1), Fraction(0)], QQ, x)
    assert trager._is_first_kind(trager._logarithmic_difference([], one, one, P, 3, 1, x), P, 3)
    assert not trager._is_first_kind(trager._logarithmic_difference([], one, one, P, 3, 2, x), P, 3)
    assert not trager._is_first_kind(trager._logarithmic_difference([], one, D_x, P, 3, 1, x), P, 3)
    assert not trager._is_first_kind(trager._logarithmic_difference([], zero, one, P, 3, 1, x), P, 3)


def test_residue_at_infinity_against_a_contour_integral() -> None:
    # the bug: the series of M/(D*P) at infinity was taken from the constant
    # coefficients instead of the leading ones, right only for palindromic
    # polynomials: the logarithmic part of 1/(x**3 + 2)**(1/3) did not
    # match and the integral was refused (and, once a mismatch proved the
    # integral not elementary, called not elementary). The residue at the
    # point at infinity where y ~ s*x is -(1/(2*pi*I)) times the integral
    # of the differential on a large circle, with y = s*x*(P/(lc*x**d))**(1/n)
    cases = [([Fraction(-2, 3)], [Fraction(1)], [1, 0, 0, 2], 3, 2),
             ([Fraction(1), Fraction(5)], [Fraction(1), Fraction(-3)], [2, 1, 0, 3], 3, 2),
             ([Fraction(3), Fraction(-1), Fraction(2)], [Fraction(2), Fraction(1)], [1, -1, 0, 0, 5, 7], 5, 4),
             ([Fraction(1), Fraction(1)], [Fraction(1)], [3, 0, 1, 0, 0, 0, 2], 3, 1)]
    for M_, D_, P_, n, k in cases:
        M = DensePoly(M_, QQ, x)
        D = DensePoly(D_, QQ, x)
        P = DensePoly([Fraction(c) for c in P_], QQ, x)
        kappa = trager._residue_at_infinity(M, D, P, n, k)
        d = len(P_) - 1
        with mpmath.workdps(30):
            s = mpmath.root(mpmath.mpf(P_[0]), n)

            def poly(c: list[Fraction], z: mpmath.mpc) -> mpmath.mpc:
                total = mpmath.mpc(0)
                for coefficient in c:
                    total = total * z + mpmath.mpf(coefficient.numerator) / coefficient.denominator
                return total

            def omega(theta: mpmath.mpf) -> mpmath.mpc:
                z = 30 * mpmath.expj(theta)
                y = s * z**(d // n) * (poly([Fraction(c) for c in P_], z) / (P_[0] * z**d))**(mpmath.mpf(1) / n)
                return poly(M_, z) * y**k / (poly(D_, z) * poly([Fraction(c) for c in P_], z)) * 1j * z

            integral = mpmath.quad(omega, [0, mpmath.pi / 2, mpmath.pi, 3 * mpmath.pi / 2, 2 * mpmath.pi])
            residue = -integral / (2j * mpmath.pi)
            expected = -s**k * (mpmath.mpf(kappa.numerator) / kappa.denominator)
            assert abs(residue - expected) < 1e-15, (M_, D_, P_, residue, expected)


def test_leading_coefficients_not_palindromic() -> None:
    # the integrals refused because of the residue at infinity (Chebyshev:
    # elementary binomials); checked at real points of both signs and at
    # complex points
    for f in (1 / (x**3 + 2)**R(1, 3), x**3 / (x**3 + 2)**R(1, 3), (2 * x**3 + 3)**R(-1, 3),
              x / (2 * x**3 - 3)**R(2, 3)):
        F = trager_antiderivative(f, x)
        assert F is not None, f
        assert _is_antiderivative_everywhere(F, f), f


def test_good_specializations() -> None:
    # a value of the parameter where a pole of the differential meets a
    # ramified point (a = -1: x + 1 divides x**3 + 1), or two poles meet,
    # is no good specialization
    F = trager._parametric([a])
    P = F.from_expr(x**3 + 1, x)
    reduced = trager._hermite_index_n_over(1 / ((x - a) * (x**3 + 1)), P, 3, 2, x, F)
    assert reduced is not None
    _, M, D = reduced
    bad = trager._specialized([M, D, P], F, {a: Rational(-1)}, x)
    assert bad is not None and not trager._good_specialization(bad, 3, 1)
    good = trager._specialized([M, D, P], F, {a: Rational(2)}, x)
    assert good is not None and trager._good_specialization(good, 3, 1)
    F2 = trager._parametric([a])
    P2 = F2.from_expr(x**3 + 1, x)
    reduced2 = trager._hermite_index_n_over(1 / ((x - a) * (x - 2) * (x**3 + 1)), P2, 3, 2, x, F2)
    assert reduced2 is not None
    _, M2, D2 = reduced2
    met = trager._specialized([M2, D2, P2], F2, {a: Rational(2)}, x)
    assert met is not None and not trager._good_specialization(met, 3, 2)


# ---------------------------------------------------------------------------
# large fields of residues and cubic norms

def _orbit_verdicts(f: Expr) -> list[bool | None]:
    """:func:`trager._orbit_verdict` of each component of ``f`` with a
    logarithmic part."""
    parsed = trager._root_components(f, x)
    assert parsed is not None
    base, n, components = parsed
    P = trager._rationals().from_expr(base, x)
    verdicts: list[bool | None] = []
    for k in range(1, n):
        if components[k] == 0:
            continue
        reduced = trager._hermite_index_n(components[k], P, n, k, x)
        assert reduced is not None
        _, M, D = reduced
        tau = Symbol('tau')
        R_ = trager._resultant_in(D, -(M**n), D.diff()**n * P**(n - k), 1, tau)
        verdicts.append(trager._orbit_verdict(M, D, P, n, k, x, R_))
    return verdicts


def test_one_orbit_proves_not_elementary() -> None:
    # the bug: the field of all the residues has degree 36 (zeta_3, sqrt(2),
    # the cube roots of two conjugate norms), or the norms are the roots of
    # a cubic, and the integrals were refused after 10-30 s. One orbit of
    # places whose norm nu is no n-th power times another norm (checked
    # modulo a prime splitting completely; Kummer theory) spans a direct
    # summand of the residues, so its divisor must be torsion if the
    # integral is elementary (Risch, Trager); it is proved not torsion over
    # QQ(zeta, nu**(1/n)) alone
    for f in (1 / ((x**2 - 2) * (x**3 + 1)**R(1, 3)), 1 / ((x**3 + x + 1) * (x**3 + 2)**R(1, 3)),
              1 / ((x**2 + 2) * (x**3 + 1)**R(1, 3))):
        assert is_nonelementary_algebraic(f, x) is True, f


def test_orbit_verdict_never_calls_elementary_integrals_not_elementary() -> None:
    # the orbit test on integrals known to be elementary (their
    # antiderivatives are found and checked above): never True
    for f in (1 / (x * (x**3 + 2)**R(1, 3)), 1 / ((x - 1) * (x**3 + 1)**R(1, 3)),
              1 / ((x**3 - 2) * (x**3 + 1)**R(1, 3)), 1 / (x * (x**4 + 1)**R(1, 4)), 1 / (x * (x**2 + 1)**R(1, 3)),
              1 / (x * (x**5 + 1)**R(1, 5))):
        assert trager_antiderivative(f, x) is not None, f
        assert True not in _orbit_verdicts(f), f
    # and on integrals proved not elementary by the whole residue divisor
    assert _orbit_verdicts(1 / ((x - 2) * (x**3 + 1)**R(1, 3))) == [True]
    assert _orbit_verdicts(1 / (x * (x**3 + x + 1)**R(1, 3))) == [True]


def test_cyclotomic_polynomials() -> None:
    assert trager._cyclotomic_polynomial(3) == [1, 1, 1]
    assert trager._cyclotomic_polynomial(4) == [1, 0, 1]
    assert trager._cyclotomic_polynomial(6) == [1, -1, 1]
    assert trager._cyclotomic_polynomial(12) == [1, 0, -1, 0, 1]
