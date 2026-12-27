"""Quadratic forms: every result is checked against an independent source
(brute force in a box, the analytic class number formulas, Gauss's
formula for three squares, published class numbers, the product formula
of the Hilbert symbols, Holzer's search of conics.py)."""
from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import product

from sympy_extras.ntheory.quadratic_forms import (BinaryQuadraticForm, Matrix2, anisotropic_place, class_number,
    form_anisotropic_place, fundamental_pell4, hilbert_symbol, hurwitz_class_number, is_isotropic,
    is_locally_isotropic, kronecker_symbol, r2, r3, r4, rational_diagonalization, reduced_forms,
    pell_fundamental_solutions, represents_rationally, squares_r)
from sympy_extras.solvers.conics import cone_point
from sympy_extras.solvers.diophantine import _diop_DN


def _random_sl2(rng: random.Random, steps: int = 6) -> Matrix2:
    m: Matrix2 = (1, 0, 0, 1)
    for _ in range(steps):
        k = rng.randint(-3, 3)
        g: Matrix2 = (1, k, 0, 1) if rng.random() < 0.5 else (0, -1, 1, 0)
        a, b, c, d = m
        e, f, gg, h = g
        m = (a*e + b*gg, a*f + b*h, c*e + d*gg, c*f + d*h)
    return m


def test_definite_reduction_and_equivalence() -> None:
    rng = random.Random(1)
    for _ in range(300):
        a, c = rng.randint(1, 30), rng.randint(1, 30)
        b = rng.randint(-2*math.isqrt(a*c), 2*math.isqrt(a*c))
        f = BinaryQuadraticForm(a, b, c)
        if f.discriminant >= 0:
            continue
        g, M = f.reduction()
        assert g.is_reduced() and f.transform(M) == g and M[0]*M[3] - M[1]*M[2] == 1
        h = f.transform(_random_sl2(rng))
        N = h.equivalence(f)
        assert N is not None and h.transform(N) == f and N[0]*N[3] - N[1]*N[2] == 1
        assert h.reduced() == g
    # properly equivalent forms only: (2, 1, 3) and (2, -1, 3) are improperly equivalent
    assert BinaryQuadraticForm(2, 1, 3).equivalence(BinaryQuadraticForm(2, -1, 3)) is None
    # a negative definite form reduces through its negative
    assert BinaryQuadraticForm(-7, -23, -19).reduced() == BinaryQuadraticForm(-1, -1, -1)


def test_indefinite_reduction_and_equivalence() -> None:
    rng = random.Random(2)
    count = 0
    while count < 150:
        a, b, c = rng.randint(-20, 20), rng.randint(-20, 20), rng.randint(-20, 20)
        f = BinaryQuadraticForm(a, b, c)
        D = f.discriminant
        if D <= 0 or math.isqrt(D)**2 == D:
            continue
        count += 1
        g, M = f.reduction()
        assert g.is_reduced() and f.transform(M) == g and M[0]*M[3] - M[1]*M[2] == 1
        cycle = f.cycle()
        assert all(h.is_reduced() for h in cycle) and len(set(cycle)) == len(cycle)
        h = f.transform(_random_sl2(rng, 8))
        N = h.equivalence(f)
        assert N is not None and h.transform(N) == f
    # x**2 - 3*y**2 and -x**2 + 3*y**2: one class each (h+(12) = 2)
    assert BinaryQuadraticForm(1, 0, -3).equivalence(BinaryQuadraticForm(-1, 0, 3)) is None


# h(D) of imaginary quadratic orders, from the tables (Cohen, Appendix B.4; LMFDB)
IMAGINARY_CLASS_NUMBERS = {-3: 1, -4: 1, -7: 1, -8: 1, -11: 1, -12: 1, -15: 2, -16: 1, -19: 1, -20: 2, -23: 3, -24: 2,
                           -27: 1, -28: 1, -31: 3, -35: 2, -36: 2, -39: 4, -40: 2, -43: 1, -47: 5, -51: 2, -52: 2,
                           -55: 4, -56: 4, -59: 3, -67: 1, -68: 4, -71: 7, -79: 5, -83: 3, -84: 4, -87: 6, -88: 2,
                           -91: 2, -95: 8, -163: 1}

# the real quadratic fields Q(sqrt(d)) of class number 1 for d < 100 (OEIS A003172) and some of class number 2 to 4
REAL_CLASS_ONE = [2, 3, 5, 6, 7, 11, 13, 14, 17, 19, 21, 22, 23, 29, 31, 33, 37, 38, 41, 43, 46, 47, 53, 57, 59, 61, 62,
                  67, 69, 71, 73, 77, 83, 86, 89, 93, 94, 97]
REAL_CLASS_NUMBERS = {10: 2, 15: 2, 26: 2, 30: 2, 34: 2, 35: 2, 39: 2, 42: 2, 51: 2, 55: 2, 65: 2, 66: 2, 70: 2, 79: 3,
                      82: 4, 229: 3}


def _field_discriminant(d: int) -> int:
    return d if d % 4 == 1 else 4*d


def test_class_numbers_from_tables() -> None:
    for D, h in IMAGINARY_CLASS_NUMBERS.items():
        assert class_number(D) == h, D
    for d in range(2, 98):
        if any(d % (p*p) == 0 for p in range(2, 10)):
            continue
        D = _field_discriminant(d)
        if d in REAL_CLASS_ONE:
            assert class_number(D) == 1, d
        elif d in REAL_CLASS_NUMBERS:
            assert class_number(D) == REAL_CLASS_NUMBERS[d], d
        else:
            assert class_number(D) > 1, d
    assert class_number(_field_discriminant(229)) == 3


def _is_fundamental(D: int) -> bool:
    if D % 4 == 1:
        return all(D % (p*p) for p in range(2, math.isqrt(abs(D)) + 1))
    if D % 4 != 0:
        return False
    m = D//4
    return m % 4 in (2, 3) and all(m % (p*p) for p in range(2, math.isqrt(abs(m)) + 1))


def test_dirichlet_class_number_formula() -> None:
    # h(D) = -(1/|D|)*sum(chi(a)*a) for fundamental D < -4 (w = 2)
    for D in range(-5, -400, -1):
        if not _is_fundamental(D):
            continue
        total = sum(kronecker_symbol(D, a)*a for a in range(1, -D))
        assert class_number(D) == Fraction(-total, -D), D
    # h(D)*log(eps) = -(1/2)*sum(chi(a)*log(sin(pi*a/D))) for fundamental D > 0
    for D in range(5, 400):
        if not _is_fundamental(D):
            continue
        t, u = fundamental_pell4(D, norm=-1)
        epsilon = (t + u*math.sqrt(D))/2
        value = -sum(kronecker_symbol(D, a)*math.log(math.sin(math.pi*a/D)) for a in range(1, D))/(2*math.log(epsilon))
        assert abs(value - class_number(D)) < 1e-6, (D, value)


def test_narrow_class_number() -> None:
    for D in [5, 8, 12, 13, 21, 24, 28, 40, 60, 65, 85, 145, 229, 316]:
        t, u = fundamental_pell4(D, norm=-1)
        expected = class_number(D) if t*t - D*u*u == -4 else 2*class_number(D)
        assert class_number(D, narrow=True) == expected == len({frozenset(f.cycle()) for f in reduced_forms(D)})


def test_fundamental_solutions() -> None:
    for D in [5, 8, 12, 13, 17, 21, 28, 33, 44, 61*4, 109, 181, 409]:
        t, u = fundamental_pell4(D)
        assert t*t - D*u*u == 4 and t > 0 and u > 0
        # no smaller u solves t**2 - D*u**2 = 4 (brute force)
        assert u > 10**5 or not any(math.isqrt(4 + D*v*v)**2 == 4 + D*v*v for v in range(1, u))
    # the fundamental solution of x**2 - 61*y**2 = 1 (Fermat's challenge)
    assert fundamental_pell4(4*61) == (2*1766319049, 226153980)


def test_automorphs() -> None:
    for f in [BinaryQuadraticForm(1, 0, 1), BinaryQuadraticForm(1, 1, 1), BinaryQuadraticForm(2, 1, 3),
              BinaryQuadraticForm(3, 3, 3), BinaryQuadraticForm(5, 4, 5)]:
        brute = sorted(m for m in product(range(-3, 4), repeat=4)
                       if m[0]*m[3] - m[1]*m[2] == 1 and f.transform((m[0], m[1], m[2], m[3])) == f)
        assert f.automorphs() == brute, f
    for f in [BinaryQuadraticForm(1, 0, -2), BinaryQuadraticForm(3, 5, -7), BinaryQuadraticForm(4, 2, -3)]:
        W = f.fundamental_automorph()
        assert f.transform(W) == f and W[0]*W[3] - W[1]*W[2] == 1


def test_definite_representations_by_brute_force() -> None:
    for f in [BinaryQuadraticForm(1, 0, 1), BinaryQuadraticForm(1, 1, 1), BinaryQuadraticForm(2, 1, 3),
              BinaryQuadraticForm(3, 2, 5), BinaryQuadraticForm(6, 6, 6), BinaryQuadraticForm(-2, 1, -3),
              BinaryQuadraticForm(4, 4, 5)]:
        for n in list(range(-3, 80)) + [1105, 4900, 2*3*5*7*11*13]:
            bound = math.isqrt(4*abs(n)) + 2
            brute = {(x, y) for x in range(-bound, bound + 1) for y in range(-bound, bound + 1) if f(x, y) == n}
            r = f.representations(n)
            assert r.automorph is None and set(r.points) == brute and len(r.points) == len(brute), (f, n)


def test_indefinite_representations_by_brute_force() -> None:
    box = 400
    for f in [BinaryQuadraticForm(1, 0, -2), BinaryQuadraticForm(3, 5, -7), BinaryQuadraticForm(1, 1, -1),
              BinaryQuadraticForm(2, 0, -5), BinaryQuadraticForm(-4, 2, 3), BinaryQuadraticForm(6, 0, -3)]:
        values: dict[int, set[tuple[int, int]]] = {}
        for x in range(-box, box + 1):
            for y in range(-box, box + 1):
                v = f(x, y)
                if abs(v) <= 60:
                    values.setdefault(v, set()).add((x, y))
        for n in range(-60, 61):
            if n == 0:
                continue
            r = f.representations(n)
            assert r.automorph is not None
            assert r.within(box) == values.get(n, set()), (f, n)


def test_square_discriminant_representations() -> None:
    for f in [BinaryQuadraticForm(1, 0, -1), BinaryQuadraticForm(2, 5, 2), BinaryQuadraticForm(0, 3, 0),
              BinaryQuadraticForm(0, 1, 4)]:
        for n in [1, -6, 12, 35, 60]:
            points = set(f.representations(n).points)
            assert all(f(x, y) == n for x, y in points)
            brute = {(x, y) for x in range(-130, 131) for y in range(-130, 131) if f(x, y) == n}
            assert {(x, y) for x, y in points if abs(x) <= 130 and abs(y) <= 130} == brute, (f, n)


def test_squares_r_by_brute_force() -> None:
    for d in range(1, 6):
        bound = 8
        counts: dict[int, int] = {}
        for v in product(range(-bound, bound + 1), repeat=d):
            s = sum(c*c for c in v)
            if s <= bound*bound:
                counts[s] = counts.get(s, 0) + 1
        for n in range(bound*bound + 1):
            assert squares_r(d, n) == counts.get(n, 0), (d, n)
    assert [r2(n) for n in (0, 1, 2, 3, 5, 25, 65)] == [1, 4, 4, 0, 8, 12, 16]
    assert r4(3) == 32
    # r8 by the convolution of r4 with itself
    for n in range(1, 40):
        assert squares_r(8, n) == sum(r4(k)*r4(n - k) for k in range(1, n)) + 2*r4(n)


def test_three_squares_by_gauss() -> None:
    # Gauss: r3(n) = 12*(H(4n) - 2*H(n)) with the Hurwitz class numbers
    for n in range(1, 400):
        assert r3(n) == 12*(hurwitz_class_number(4*n) - 2*hurwitz_class_number(n)), n
        m = n
        while m % 4 == 0:
            m //= 4
        assert (r3(n) == 0) == (m % 8 == 7)


def test_hilbert_symbols() -> None:
    rng = random.Random(3)
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43]
    for _ in range(400):
        a = rng.choice([-1, 1])*rng.randint(1, 60)
        b = rng.choice([-1, 1])*rng.randint(1, 60)
        c = rng.choice([-1, 1])*rng.randint(1, 60)
        # the product formula (the primes above 60 do not divide a or b: the symbol is 1 there)
        assert math.prod(hilbert_symbol(a, b, p) for p in [0] + primes + [47, 53, 59]) == 1
        for p in [0, 2, 3, 5, 7]:
            assert hilbert_symbol(a, b, p) == hilbert_symbol(b, a, p)
            assert hilbert_symbol(a, b*c, p) == hilbert_symbol(a, b, p)*hilbert_symbol(a, c, p)
            assert hilbert_symbol(a, -a, p) == 1
            if a != 1:
                assert hilbert_symbol(a, 1 - a, p) == 1


def _small_zero(coefficients: list[int], bound: int) -> bool:
    """Whether the diagonal quaternary form has a nonzero zero with
    coordinates at most ``bound`` (meet in the middle)."""
    a, b, c, d = coefficients
    values = range(-bound, bound + 1)
    first: dict[int, bool] = {}
    for x, y in product(values, repeat=2):
        v = a*x*x + b*y*y
        first[v] = first.get(v, False) or bool(x or y)
    for z, w in product(values, repeat=2):
        v = -(c*z*z + d*w*w)
        if v in first and (first[v] or z or w):
            return True
    return False


def test_isotropy_against_holzer() -> None:
    rng = random.Random(4)
    for _ in range(300):
        a = [rng.choice([-1, 1])*rng.randint(1, 40) for _ in range(3)]
        decided, point = cone_point((a[0], a[1], a[2], 0, 0, 0))
        assert decided
        assert is_isotropic(a) == (point is not None), a
        place = anisotropic_place(a)
        if place is not None:
            assert not is_locally_isotropic(a, place)


def test_isotropy_in_four_variables() -> None:
    assert anisotropic_place([1, 1, -3, -3]) is not None and not _small_zero([1, 1, -3, -3], 30)
    assert anisotropic_place([1, 1, 1, -7]) == 2 and not _small_zero([1, 1, 1, -7], 30)
    rng = random.Random(5)
    for _ in range(200):
        a = [rng.choice([-1, 1])*rng.randint(1, 12) for _ in range(4)]
        if anisotropic_place(a) is not None:
            assert not _small_zero(a, 30), a
        else:
            assert _small_zero(a, 30), a


def test_rational_forms() -> None:
    G = [[Fraction(0), Fraction(1, 2), Fraction(1, 2)], [Fraction(1, 2), Fraction(0), Fraction(1, 2)],
         [Fraction(1, 2), Fraction(1, 2), Fraction(0)]]
    d, T = rational_diagonalization(G)
    for i in range(3):
        for j in range(3):
            value = sum(T[k][i]*G[k][l]*T[l][j] for k in range(3) for l in range(3))
            assert value == (d[i] if i == j else 0)
    # x*y + y*z + z*x is isotropic, x**2 + y**2 + z**2 does not represent 7 over Q
    assert form_anisotropic_place(G) is None
    identity = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)]
    assert represents_rationally(identity, Fraction(7)) == 2
    assert represents_rationally(identity, Fraction(7, 4)) == 2
    assert represents_rationally(identity, Fraction(6)) is None


def _same_class(a: tuple[int, int], b: tuple[int, int], D: int, N: int) -> bool:
    """``a`` and ``b`` differ by a unit of norm 1, or its negative."""
    (x, y), (u, v) = a, b
    return any((x*s*u - D*y*s*v) % N == 0 and (x*s*v - y*s*u) % N == 0 for s in (1, -1))


def test_pell_fundamental_solutions_by_brute_force() -> None:
    # one solution in each class, and every solution in a box in one of the classes
    for D in [2, 3, 5, 6, 7, 8, 10, 13, 22, 29, 31, 46, 61, 94, 109, 151]:
        for N in range(-30, 31):
            if N == 0:
                continue
            solutions = pell_fundamental_solutions(D, N)
            assert all(x*x - D*y*y == N for x, y in solutions)
            assert not any(_same_class(solutions[i], solutions[j], D, N)
                           for i in range(len(solutions)) for j in range(i))
            for y in range(0, 60):
                x = math.isqrt(max(N + D*y*y, 0))
                if x*x == N + D*y*y:
                    assert all(any(_same_class((X, Y), s, D, N) for s in solutions)
                               for X in (x, -x) for Y in (y, -y)), (D, N, x, y)


def test_pell_fundamental_solutions_for_large_discriminants() -> None:
    # The period of sqrt(10**10 + 19) is long: SymPy's walk of it for each
    # root took 9 s for N = 1 and more than a minute for N = -3003.
    D = 10**10 + 19
    assert pell_fundamental_solutions(D, -3*7*11*13) == []
    (x, y), = pell_fundamental_solutions(D, 1)
    assert x*x - D*y*y == 1 and x.bit_length() > 1000
    for N in [5*13*17*29*37, -2*3*5*7*11*13*17*19*23, 10**12 + 39]:
        assert all(u*u - D*v*v == N for u, v in pell_fundamental_solutions(D, N))
    # (z + sqrt(8))/28 for z = 8 reaches Q = -2 dividing P + 2, where the
    # floor of (P + sqrt(8))/Q is not that of (P + 2)/Q
    assert pell_fundamental_solutions(8, -28) == [(-2, 2), (2, 2)]


def test_diop_dn_for_large_discriminants() -> None:
    D = 10**10 + 19
    assert _diop_DN(D, -3*7*11*13) == []
    (x, y), = _diop_DN(D, 1)
    assert x*x - D*y*y == 1 and (x, y) == pell_fundamental_solutions(D, 1)[0]


def test_representations_of_zero() -> None:
    # the orbit of (0, 0) under the automorph is a point: the walk never ended
    assert BinaryQuadraticForm(1, 0, -2).representations(0).within(5) == {(0, 0)}
    assert BinaryQuadraticForm(1, 1, -3).representations(0).within(5) == {(0, 0)}
