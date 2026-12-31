"""Integration round 32 (2026-12-31), task TR: Trager's algorithm on curves
(purely algebraic integrands).

The non-elementary verdicts rest on the theorem of Risch and Trager
(Trager, *Integration of algebraic functions*, 1984, ch. 5-6; Bronstein,
*Symbolic integration tutorial*, 1998, section 4): after the Hermite
reduction the differential has simple poles only, and its integral is
elementary if and only if, over a basis ``beta_j`` of the rational span of
its residues, every divisor ``D_j`` of the coordinates of the residues is
torsion in the Jacobian (and the differential is then the combination of
the logarithmic derivatives). A torsion divisor keeps its order when it is
reduced modulo a prime of good reduction, unramified and of residue degree
one, ``p >= 3`` (Katz 1981, appendix: the reduction is injective on the
torsion; Silverman, *The arithmetic of elliptic curves*, VII.3.1 for genus
one): two reductions of different orders prove a divisor not torsion. The
orders are computed here independently of the library, by Cantor's
algorithm on the Jacobian of ``y**2 = f`` with ``f`` of odd degree
(Cantor, *Computing in the Jacobian of a hyperelliptic curve*, Math. Comp.
48, 1987), an even degree being moved to an odd one by a root of the
radicand sent to infinity.
"""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import sqrt
from sympy_extras.integrals import superelliptic, trager
from sympy_extras.integrals.definite import _numeric_function
from sympy_extras.integrals.trager import is_nonelementary_algebraic, rootsum_antiderivative, trager_antiderivative
from sympy_extras.ntheory.primetest import isprime
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.rootoftools import RootSum

x = Symbol('x')
R = Rational

# ---------------------------------------------------------------------------
# Cantor's algorithm over GF(p): polynomials as lists of residues, lowest
# degree first

Poly_ = list[int]
Divisor = tuple[Poly_, Poly_]


def _trim(a: Poly_) -> Poly_:
    while a and a[-1] == 0:
        a.pop()
    return a


def _add(a: Poly_, b: Poly_, p: int) -> Poly_:
    n = max(len(a), len(b))
    return _trim([((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)])


def _neg(a: Poly_, p: int) -> Poly_:
    return [(-c) % p for c in a]


def _mul(a: Poly_, b: Poly_, p: int) -> Poly_:
    if not a or not b:
        return []
    result = [0] * (len(a) + len(b) - 1)
    for i, c in enumerate(a):
        for j, d in enumerate(b):
            result[i + j] = (result[i + j] + c * d) % p
    return _trim(result)


def _divmod(a: Poly_, b: Poly_, p: int) -> tuple[Poly_, Poly_]:
    rest = list(a)
    quotient = [0] * max(len(a) - len(b) + 1, 1)
    inverse = pow(b[-1], -1, p)
    while len(_trim(rest)) >= len(b):
        k = len(rest) - len(b)
        c = rest[-1] * inverse % p
        quotient[k] = c
        for j, d in enumerate(b):
            rest[j + k] = (rest[j + k] - c * d) % p
    return _trim(quotient), rest


def _monic(a: Poly_, p: int) -> Poly_:
    inverse = pow(a[-1], -1, p)
    return [c * inverse % p for c in a]


def _xgcd(a: Poly_, b: Poly_, p: int) -> tuple[Poly_, Poly_, Poly_]:
    """``g, s, t`` with ``s*a + t*b == g`` monic."""
    r0, r1 = list(a), list(b)
    s0: Poly_ = [1]
    s1: Poly_ = []
    t0: Poly_ = []
    t1: Poly_ = [1]
    while r1:
        q, r = _divmod(r0, r1, p)
        r0, r1 = r1, r
        s0, s1 = s1, _add(s0, _neg(_mul(q, s1, p), p), p)
        t0, t1 = t1, _add(t0, _neg(_mul(q, t1, p), p), p)
    inverse = pow(r0[-1], -1, p)
    return [c * inverse % p for c in r0], [c * inverse % p for c in s0], [c * inverse % p for c in t0]


class _Cantor:
    """The Jacobian of ``y**2 = f`` over GF(p), ``f`` of odd degree ``2g + 1``
    and squarefree modulo ``p``; classes in Mumford's form ``(u, v)``."""

    def __init__(self, f: Poly_, p: int) -> None:
        self.f = [c % p for c in f]
        self.p = p
        self.genus = (len(_trim(list(self.f))) - 2) // 2

    def zero(self) -> Divisor:
        return [1], []

    def point(self, a: int, b: int) -> Divisor:
        return [(-a) % self.p, 1], [b % self.p]

    def negative(self, A: Divisor) -> Divisor:
        return A[0], _neg(A[1], self.p)

    def _reduce(self, u: Poly_, v: Poly_) -> Divisor:
        p = self.p
        while len(u) - 1 > self.genus:
            u = _monic(_divmod(_add(self.f, _neg(_mul(v, v, p), p), p), u, p)[0], p)
            v = _divmod(_neg(v, p), u, p)[1]
        return _monic(u, p), _divmod(v, u, p)[1]

    def add(self, A: Divisor, B: Divisor) -> Divisor:
        p = self.p
        (u1, v1), (u2, v2) = A, B
        d1, e1, e2 = _xgcd(u1, u2, p)
        d, c1, c2 = _xgcd(d1, _add(v1, v2, p), p)
        s1, s2 = _mul(c1, e1, p), _mul(c1, e2, p)
        u = _divmod(_mul(u1, u2, p), _mul(d, d, p), p)[0]
        numerator = _add(_add(_mul(_mul(s1, u1, p), v2, p), _mul(_mul(s2, u2, p), v1, p), p),
                         _mul(c2, _add(_mul(v1, v2, p), self.f, p), p), p)
        return self._reduce(u, _divmod(_divmod(numerator, d, p)[0], u, p)[1])

    def order(self, A: Divisor) -> int:
        B, k = A, 1
        while B[0] != [1]:
            B, k = self.add(B, A), k + 1
        return k

    def combination(self, points: list[tuple[int, int]], coefficients: list[int]) -> Divisor:
        """The class of ``sum(c_i*(P_i - oo))``."""
        total = self.zero()
        for (a, b), c in zip(points, coefficients):
            addend = self.point(a, b) if c > 0 else self.negative(self.point(a, b))
            for _ in range(abs(c)):
                total = self.add(total, addend)
        return total


def _value(f: Poly_, a: int, p: int) -> int:
    return sum(c * pow(a, i, p) for i, c in enumerate(f)) % p


def _odd_model(f: Poly_, e: int, p: int) -> Poly_:
    """``z**d*f(e + 1/z)`` (``d = deg f`` even, ``f(e) = 0`` modulo ``p``): the
    curve ``Y**2 = z**d*f(e + 1/z)`` of odd degree, ``z = 1/(x - e)``,
    ``Y = y*z**(d/2)``."""
    d = len(f) - 1
    total: Poly_ = []
    for i, c in enumerate(f):
        term = [1]
        for _ in range(i):
            term = _mul(term, [1, e], p)
        total = _add(total, [c * t % p for t in [0] * (d - i) + term], p)
    return total


def _square_root(a: int, p: int) -> Optional[int]:
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    return next(r for r in range(1, p) if r * r % p == a)


def _order_modulo(f: list[int], points: list[tuple[int, int]], coefficients: list[int], p: int) -> int:
    """The order of the class of ``sum(c_i*P_i)`` (degree zero) on ``y**2 =
    f`` (``f`` lowest degree first) over GF(p), by Cantor's algorithm."""
    f = [c % p for c in f]
    d = len(f) - 1
    if d % 2:
        return _Cantor(f, p).order(_Cantor(f, p).combination(points, coefficients))
    e = next(e for e in range(p) if _value(f, e, p) == 0)
    J = _Cantor(_odd_model(f, e, p), p)
    moved = []
    for a, b in points:
        z = pow((a - e) % p, -1, p)
        moved.append((z, b * pow(z, d // 2, p) % p))
    return J.order(J.combination(moved, coefficients))


def _orders(f: list[int], places: Callable[[int], Optional[list[tuple[int, int]]]], coefficients: list[int],
            discriminant: int, count: int) -> list[int]:
    """The orders of the reductions modulo the first ``count`` primes of
    good reduction where ``places(p)`` gives the points (``None`` when the
    prime is not of residue degree one for them)."""
    found: list[int] = []
    p = 3
    while len(found) < count:
        p += 2
        if not isprime(p) or discriminant % p == 0:
            continue
        if len(f) % 2 and not any(_value(f, e, p) == 0 for e in range(p)):
            # an even degree without a root modulo p: not moved to an odd one here
            continue
        points = places(p)
        if points is None:
            continue
        found.append(_order_modulo(f, points, coefficients, p))
    return found


# ---------------------------------------------------------------------------
# the orders of the divisor classes modulo p on y**2 = P (index two)

def _modular_places(P: list[int], p: int, abscissae: list[int]) -> list[trager._Places[int]]:
    F = FiniteField(p)
    P_p = DensePoly([c % p for c in P], F, x)
    places: list[trager._Places[int]] = []
    for group, a in enumerate(abscissae):
        value = 0
        for c in P:
            value = (value * a + c) % p
        for b in [b for b in range(p) if b * b % p == value]:
            places.append(trager._Places(DensePoly([1, -a % p], F, x), DensePoly([b], F, x), 0, group, P_p, 2))
    return places


def test_orders_of_index_two_against_cantor() -> None:
    # the orders of random divisor classes of degree zero on curves y**2 = P
    # of genus one and two (odd and even degrees, leading coefficients not
    # squares) by Khuri-Makdisi's arithmetic of superelliptic.ModularJacobian
    # with n = 2 are those of Cantor's algorithm
    generator = random.Random(7)
    checked = 0
    for P in ([1, 0, 0, 0, 1, 1], [2, 0, 1, 0, 0, 3], [1, 0, 0, 0, 1], [3, 0, 1, 0, 2], [1, 1, 0, 0, 0, 0, 1]):
        rational = [Fraction(c) for c in P]
        low = list(reversed(P))
        p = 60
        while True:
            p += 1
            if not isprime(p) or superelliptic.good_reduction(rational, 2, p) is None:
                continue
            if (len(P) - 1) % 2 == 1 or any(_value(low, e, p) == 0 for e in range(p)):
                break
        abscissae = [a for a in range(p) if _square_root(_value(low, a, p), p) not in (None, 0)]
        for _ in range(2):
            places = _modular_places(P, p, generator.sample(abscissae, 3))
            jacobian = superelliptic.jacobian_order(superelliptic.l_polynomial(rational, 2, p), p, 1)
            modular = trager._Modular(p, places, [], DensePoly([c % p for c in P], FiniteField(p), x),
                                      DensePoly(rational, QQ, x), jacobian)
            coefficients = [0] * len(places)
            for _ in range(3):
                i, j = generator.sample(range(len(places)), 2)
                c = generator.choice([1, 2])
                coefficients[i] += c
                coefficients[j] -= c
            order = trager._modular_order(modular, [Fraction(c) for c in coefficients], [], 1, jacobian, 2, x)
            points = [((-place.G.rep[1]) % p, place.W.rep[0] % p) for place in places]
            assert order == _order_modulo(low, points, coefficients, p), (P, p, coefficients)
            checked += 1
    assert checked == 10


# ---------------------------------------------------------------------------
# the verdicts: one square root, undecided before (None)

def test_genus_two_rational_residues_not_torsion() -> None:
    # 1/(x*sqrt(x**5 + x + 1)): the residues +-1 at (0, +-1), the divisor
    # P - P' = 2(P - oo) on a curve of genus two; its reductions modulo 5
    # and 11 have the orders 3 and 22: not torsion, not elementary. The old
    # code stopped after twelve multiples (undecided).
    f = 1/(x*sqrt(x**5 + x + 1))
    assert is_nonelementary_algebraic(f, x) is True
    assert trager_antiderivative(f, x) is None
    low = [1, 1, 0, 0, 0, 1]
    orders = _orders(low, lambda p: [(0, 1), (0, p - 1)], [1, -1], 3381, 3)
    assert len(set(orders)) > 1, orders


def test_genus_two_even_degree_residues_over_a_quadratic_field() -> None:
    # 1/((x - 1)*sqrt(x**6 + 1)): the residues +-1/sqrt(2) at (1, +-sqrt(2)),
    # the divisor over Q(sqrt(2)); its reductions at primes p = 1 (mod 24)
    # (sqrt(2) in GF(p), a root of x**6 + 1 to move to an odd model) have
    # different orders (21 at 73, 12 at 193): not torsion, not elementary
    f = 1/((x - 1)*sqrt(x**6 + 1))
    assert is_nonelementary_algebraic(f, x) is True
    assert trager_antiderivative(f, x) is None

    def places(p: int) -> Optional[list[tuple[int, int]]]:
        r = _square_root(2, p)
        if r is None or p % 24 != 1:
            return None
        return [(1, r), (1, p - r)]
    orders = _orders([1, 0, 0, 0, 0, 0, 1], places, [1, -1], 2**6 * 3**6, 3)
    assert len(set(orders)) > 1, orders


def test_genus_one_residues_over_a_quadratic_field() -> None:
    # 1/((x**2 - 2)*sqrt(x**4 + 1)): the residues +-1/(2*sqrt(10)), the
    # divisor (sqrt2, sqrt5) + (-sqrt2, -sqrt5) - (sqrt2, -sqrt5) - (-sqrt2,
    # sqrt5) over Q(sqrt(10)); its reductions modulo primes p = 1 (mod 40)
    # have different orders: not torsion, not elementary (the old code:
    # undecided)
    f = 1/((x**2 - 2)*sqrt(x**4 + 1))
    assert is_nonelementary_algebraic(f, x) is True

    def places(p: int) -> Optional[list[tuple[int, int]]]:
        r2, r5 = _square_root(2, p), _square_root(5, p)
        if r2 is None or r5 is None or p % 8 != 1:
            return None
        return [(r2, r5), (p - r2, p - r5), (r2, p - r5), (p - r2, r5)]
    orders = _orders([1, 0, 0, 0, 1], places, [1, 1, -1, -1], 2**8 * 5, 3)
    assert len(set(orders)) > 1, orders


# ---------------------------------------------------------------------------
# sums over the roots for the radicands of degree one and two

def _differentiates_back(F: Expr, f: Expr) -> None:
    derivative = diff(F, x)
    checked = 0
    for point in (R(1, 3), R(-5, 7), R(1, 2) + I, R(-2, 3) - 2*I):
        value = reliable_complex(derivative - f, 20, {x: point})
        if value is None:
            continue
        assert abs(value) < 1e-15, (F, point, value)
        checked += 1
    assert checked >= 3, F


def _matches_quadrature(F: Expr, f: Expr, a: Rational, b: Rational) -> None:
    increase = reliable_complex(F.subs(x, b) - F.subs(x, a), 20)
    assert increase is not None
    quadrature = mpmath.quad(_numeric_function(f, x), [mpmath.mpf(a.p) / a.q, mpmath.mpf(b.p) / b.q])
    assert abs(increase.imag) < 1e-12 and abs(increase.real - float(mpmath.re(quadrature))) < 1e-9


def test_sums_over_the_roots_for_quadratic_radicands() -> None:
    # x/((x**3 + 2)*sqrt(x**2 + 3)): the Euler substitutions of the radicals
    # method wrote the roots of the residue polynomial by Cardano's formulas
    # (nested complex radicals, 39 s in indefinite_integral); the sum over the
    # roots of 90396*t**6 + 2916*t**4 - 1 in a fraction of a second
    for f, intervals in ((x/((x**3 + 2)*sqrt(x**2 + 3)), [(R(0), R(1)), (R(-1), R(1, 2))]),
                         (1/((x**3 + x + 1)*sqrt(x + 1)), [(R(0), R(2))]),
                         (sqrt(x**2 + 1)/(x**3 + x + 1), [(R(0), R(1)), (R(1), R(3))])):
        F = rootsum_antiderivative(f, x)
        assert F is not None and F.has(RootSum), f
        _differentiates_back(F, f)
        for a, b in intervals:
            _matches_quadrature(F, f, a, b)
    # quadratic residues, a radicand of degree three, a parameter: not this
    # function's
    assert rootsum_antiderivative(1/((x**2 - 2)*sqrt(x**2 + 1)), x) is None
    assert rootsum_antiderivative(1/((x**3 - 2)*sqrt(x**3 + 1)), x) is None
    assert rootsum_antiderivative(sqrt(1 - x**2), x) is None
    parameter = Symbol('a')
    assert rootsum_antiderivative(1/((x**3 - parameter)*sqrt(x**2 + 1)), x) is None


def test_genus_one_irrational_residue() -> None:
    # 1/((x - 1)*sqrt(x**3 + 1)): the residues +-1/sqrt(2) at (1, +-sqrt(2)),
    # the divisor P - P' = 2P on y**2 = x**3 + 1 over Q(sqrt(2)); its
    # reductions modulo 7 and 17 have the orders 3 and 9: not torsion, not
    # elementary (the old code: undecided)
    f = 1/((x - 1)*sqrt(x**3 + 1))
    assert is_nonelementary_algebraic(f, x) is True

    def places(p: int) -> Optional[list[tuple[int, int]]]:
        r = _square_root(2, p)
        return None if r is None else [(1, r), (1, p - r)]
    orders = _orders([1, 0, 0, 1], places, [1, -1], 27, 3)
    assert len(set(orders)) > 1, orders


def _chord_tangent(P1: Optional[tuple[int, int]], P2: Optional[tuple[int, int]], p: int) -> Optional[tuple[int, int]]:
    """The sum on ``y**2 = x**3 + 1`` over GF(p) (``None`` the point at
    infinity)."""
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    (x1, y1), (x2, y2) = P1, P2
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    slope = (3*x1*x1*pow(2*y1, -1, p) if P1 == P2 else (y2 - y1)*pow(x2 - x1, -1, p)) % p
    x3 = (slope*slope - x1 - x2) % p
    return x3, (slope*(x1 - x3) - y1) % p


def test_cantor_oracle_against_the_chord_tangent_law() -> None:
    # the oracle itself: in genus one the class of P + Q - 2*oo has the
    # order of the point P + Q of the group law
    generator = random.Random(3)
    for p in (31, 37, 43):
        points = [(a, b) for a in range(p) for b in range(1, p) if (b*b - a**3 - 1) % p == 0]
        for _ in range(4):
            P1, P2 = generator.sample(points, 2)
            total = _chord_tangent(P1, P2, p)
            order = 1
            point = total
            while point is not None:
                point = _chord_tangent(point, total, p)
                order += 1
            J = _Cantor([1, 0, 0, 1], p)
            assert J.order(J.add(J.point(*P1), J.point(*P2))) == order


def test_dependent_residues_over_their_splitting_field() -> None:
    # 1/((x**3 - 2)*sqrt(x**3 + 1)): the residues +-a_k/(6*sqrt(3)) at
    # P_k = (a_k, sqrt(3)) and its opposite, a_k the cube roots of 2, are
    # dependent over the rationals (a_0 + a_1 + a_2 = 0), in a field of
    # degree twelve: no class of rational multiples decides (the old code:
    # undecided after 60 s). Over the splitting field the basis a_0, a_1 has
    # the divisor D_1 = P_0 - P_0' - P_2 + P_2' = 2*P_0 - 2*P_2 on
    # y**2 = x**3 + 1, whose reductions at primes p = 1 (mod 12) where 2 is
    # a cube have the orders 3, 6, 21, 7: not torsion, not elementary.
    f = 1/((x**3 - 2)*sqrt(x**3 + 1))
    assert is_nonelementary_algebraic(f, x) is True
    orders = []
    for p in (109, 157, 229, 277):
        a = next(c for c in range(1, p) if pow(c, 3, p) == 2)
        w = next(c for c in range(2, p) if pow(c, 3, p) == 1)
        r = _square_root(3, p)
        assert r is not None
        J = _Cantor([1, 0, 0, 1], p)
        P0, P2 = J.point(a, r), J.point(a*w*w % p, r)
        orders.append(J.order(J.add(J.add(P0, P0), J.negative(J.add(P2, P2)))))
    assert orders == [3, 6, 21, 7]


# ---------------------------------------------------------------------------
# real forms

def test_cube_roots_of_imaginary_norms_in_real_form() -> None:
    # 1/((x**2 + x + 1)*(x**3 + 1)**(1/3)): the cubes of the residues are
    # +-I*sqrt(3)/18; their cube roots were written with I**(1/3) and
    # (-I)**(1/3), which left the logarithms complex (and 26 s). With
    # I**(1/3) = (sqrt(3) + I)/2 the real form: logarithms and arctangents
    f = 1/((x**2 + x + 1)*(x**3 + 1)**R(1, 3))
    F = trager_antiderivative(f, x)
    assert F is not None and not F.has(I)
    _differentiates_back(F, f)
    # the arctangents jump (by a multiple of 2**(2/3)*sqrt(3)*pi/18) near
    # 0.37, -0.27, -0.52, -0.67, -0.92: the real form, like the logarithms,
    # is an antiderivative between its jumps (conventions, "Antiderivatives
    # may jump")
    _matches_quadrature(F, f, R(0), R(1, 3))
    _matches_quadrature(F, f, R(1, 2), R(1))
    _matches_quadrature(F, f, R(-1, 5), R(0))
