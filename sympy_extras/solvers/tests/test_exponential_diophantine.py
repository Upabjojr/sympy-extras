"""Pillai's equation and exponential polynomials against known results
and brute force."""
from __future__ import annotations

import random
from fractions import Fraction
from itertools import product
from math import isqrt

from sympy.testing.pytest import raises

from sympy_extras.solvers.exponential_diophantine import (Bounds, Exponents, ExponentFamily, RationalPowerTerm,
                                                          _baker_bound, _common_base, _dependence,
                                                          _fundamental_unit,
                                                          _natural_solutions, _partial_quotients,
                                                          _pell_representatives, _sieve_excludes,
                                                          exponential_polynomial_roots, pillai,
                                                          power_sum_solutions, ramanujan_nagell)

F = Fraction


def test_pillai_known() -> None:
    # Catalan's equation for the bases 2 and 3 (Levi ben Gerson, 1343)
    assert pillai(3, 2, 1) == [(1, 1), (2, 3)]
    assert pillai(2, 3, 1) == [(1, 0), (2, 1)]
    assert pillai(2, 3, -1) == [(1, 1), (3, 2)]
    # |3**x - 2**y| = c has more than one solution with x, y >= 1 for
    # c = 1, 5, 13 only (Pillai 1945, proved by Stroeker and Tijdeman 1982)
    assert pillai(2, 3, 5) == [(3, 1), (5, 3)]
    assert pillai(2, 3, 13) == [(4, 1), (8, 5)]
    assert pillai(3, 2, -5) == [(1, 3), (3, 5)]
    assert pillai(3, 2, -13) == [(1, 4), (5, 8)]
    # 2**x - 5**y = 3 has three solutions; no power of 5 is one more than a power of 7
    assert pillai(2, 5, 3) == [(2, 0), (3, 1), (7, 3)]
    assert pillai(5, 7, 1) == []
    # 13**3 - 3**7 = 10, 13 - 3 = 10 (a pair noticed by Bennett, 2001)
    assert pillai(13, 3, 10) == [(1, 1), (3, 7)]
    # 2**x - 3**y = 2**k - 1 always has (k, 0)
    assert (10, 0) in pillai(2, 3, 1023)


def test_pillai_dependent_bases() -> None:
    assert pillai(4, 2, 12) == [(2, 2)]
    assert pillai(2, 4, 12) == [(4, 1)]
    assert pillai(2, 4, 10) == []
    assert pillai(2, 4, -12) == [(2, 2)]
    assert pillai(8, 4, 48) == [(2, 2)]                # 2**6 - 2**4
    assert pillai(4, 8, -4) == [(1, 1)]
    assert pillai(2, 2, 6) == [(3, 1)]
    assert pillai(2, 2, 7) == [(3, 0)]
    assert pillai(9, 27, 0 + 54) == [(2, 1)]
    assert _common_base(8, 4) == (2, 3, 2)
    assert _common_base(12, 18) is None
    assert _common_base(36, 6) == (6, 2, 1)
    assert _common_base(4, 36) is None


def test_pillai_against_search() -> None:
    rng = random.Random(51)
    for _ in range(120):
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        if rng.random() < 0.6:
            # a difference of two powers, so that there is a solution
            c = a**rng.randint(0, 6) - b**rng.randint(0, 6)
        else:
            c = rng.randint(-200, 200)
        if c == 0:
            continue
        found = pillai(a, b, c)
        expected = [(x, y) for x in range(40) for y in range(40) if a**x - b**y == c]
        assert all(a**x - b**y == c for x, y in found)
        assert [s for s in found if s[0] < 40 and s[1] < 40] == expected
        # nothing beyond the box either (it would be a remarkable identity)
        assert found == expected


def test_pillai_with_coefficients() -> None:
    # 5**3 - 2**7 = -3, 5**3 - 11**2 = 4
    assert pillai(5, 2, -3, s=2) == [(0, 1), (1, 2), (3, 6)]
    assert pillai(5, 11, 4, r=5) == [(0, 0), (2, 2)]
    # a common factor of the coefficients which does not divide c
    assert pillai(2, 3, 5, r=4, s=6) == []
    assert pillai(2, 3, 10, r=2, s=2) == pillai(2, 3, 5)
    # coefficients made of the primes of the bases: two logarithms again
    assert _dependence(2, 3, 4, 9) == (1, 2, -2)
    assert _dependence(4, 9, 6, 1) == (2, 1, 1)
    assert _dependence(2, 3, 5, 1) is None
    assert pillai(2, 3, 3, r=3) == [(1, 1), (2, 2)]             # 3 (2**x - 3**(y - 1)) = 3
    assert pillai(4, 9, 15, r=6) == [(1, 1), (2, 2)]             # 24 - 9 = 96 - 81
    # dependent bases with coefficients: 3 2**x - 5 4**y = 4, 28
    assert pillai(2, 4, 4, r=3, s=5) == [(3, 1)]
    assert pillai(2, 4, 28, r=3, s=5) == [(4, 1)]
    rng = random.Random(53)
    checked = 0
    for _ in range(300):
        a, b, r, s = rng.randint(2, 12), rng.randint(2, 12), rng.randint(1, 9), rng.randint(1, 9)
        if rng.random() < 0.7:
            c = r*a**rng.randint(0, 6) - s*b**rng.randint(0, 6)
        else:
            c = rng.randint(-300, 300)
        if c == 0:
            continue
        checked += 1
        assert pillai(a, b, c, r, s) == [(x, y) for x in range(40) for y in range(40) if r*a**x - s*b**y == c]
    assert checked > 250
    raises(ValueError, lambda: pillai(2, 3, 1, r=0))


def test_pillai_bounds() -> None:
    # the Baker-Wüstholz bound for 3**x - 2**y: about 10**11
    bound = _baker_bound(3, 2, 1)
    assert 10**10 < bound < 10**13
    # log 3/log 2 = [1; 1, 1, 2, 2, 3, 1, 5, 2, 23, 2, 2, 1, 1, 55, ...] (OEIS A028507)
    assert _partial_quotients(2, 3, 10**6, 60)[:15] == [1, 1, 1, 2, 2, 3, 1, 5, 2, 23, 2, 2, 1, 1, 55]
    raises(ValueError, lambda: pillai(1, 3, 2))
    raises(ValueError, lambda: pillai(2, 3, 0))


def test_exponential_polynomial_roots_known() -> None:
    one = [F(1)]
    # 2**n = n**2: n = 2, 4 (the negative solution is not an integer)
    assert exponential_polynomial_roots([(one, F(2)), ([F(-1), F(0), F(0)], F(1))]) == [2, 4]
    # 3**n + 4**n = 5**n
    assert exponential_polynomial_roots([(one, F(3)), (one, F(4)), ([F(-1)], F(5))]) == [2]
    # 2**n = n + 1, 2**n + 2**-n = 5/2, 2**n = 3**n
    assert exponential_polynomial_roots([(one, F(2)), ([F(-1), F(-1)], F(1))]) == [0, 1]
    assert exponential_polynomial_roots([(one, F(2)), (one, F(1, 2)), ([F(-5, 2)], F(1))]) == [-1, 1]
    assert exponential_polynomial_roots([(one, F(2)), ([F(-1)], F(3))]) == [0]
    # a polynomial alone: (n - 3)(n + 5)(2 n - 1)
    assert exponential_polynomial_roots([([F(2), F(3), F(-32), F(15)], F(1))]) == [-5, 3]
    # bases close to one: (11/10)**n = n (no integer solution), (3/2)**n = 9 n/8 (9/4 at 2, 27/8 at 3)
    assert exponential_polynomial_roots([(one, F(11, 10)), ([F(-1), F(0)], F(1))]) == []
    assert exponential_polynomial_roots([(one, F(3, 2)), ([F(-9, 8), F(0)], F(1))]) == [2, 3]
    # a zero far beyond the dominance bound, where the polynomial of the
    # largest base and the rest vanish together:
    # (n - 10**6) 5**n + (n - 10**6) (n - 3) 2**n; the search used to run up to
    # twice the size of the coefficients
    million = 10**6
    assert exponential_polynomial_roots([([F(1), F(-million)], F(5)),
                                         ([F(1), F(-million - 3), F(3*million)], F(2))]) == [million]
    assert exponential_polynomial_roots([([F(1), F(-million)], F(5)), ([F(2)], F(1, 3))]) == []
    # equal bases are merged; the zero sum is refused
    assert exponential_polynomial_roots([(one, F(2)), (one, F(2)), ([F(-4)], F(1))]) == [1]
    raises(ValueError, lambda: exponential_polynomial_roots([(one, F(2)), ([F(-1)], F(2))]))
    raises(ValueError, lambda: exponential_polynomial_roots([(one, F(-2))]))


def test_exponential_polynomial_roots_against_search() -> None:
    rng = random.Random(52)
    for _ in range(150):
        bases = rng.sample([F(1, 3), F(1, 2), F(2, 3), F(1), F(3, 2), F(2), F(3), F(5)], rng.randint(1, 3))
        terms = [([F(rng.randint(-6, 6)) for _ in range(rng.randint(1, 3))], base) for base in bases]
        if rng.random() < 0.7:
            # force a zero at n0: adjust the constant coefficient of the first term
            n0 = rng.randint(-6, 6)
            rest = sum((sum((c*n0**(len(p) - 1 - k) for k, c in enumerate(p)), F(0))*base**n0 for p, base in terms[1:]),
                       F(0))
            p0, base0 = terms[0]
            head = sum((c*n0**(len(p0) - 1 - k) for k, c in enumerate(p0[:-1])), F(0))
            p0[-1] = -rest/base0**n0 - head
        try:
            found = exponential_polynomial_roots(terms)
        except ValueError:
            continue

        def value(n: int) -> Fraction:
            return sum((sum((c*n**(len(p) - 1 - k) for k, c in enumerate(p)), F(0))*base**n for p, base in terms), F(0))

        assert found == [n for n in range(-60, 61) if value(n) == 0]


def test_partial_quotients_which_never_settle_are_given_up() -> None:
    # the digits were doubled until the partial quotients were the same at twice the digits, in a
    # loop without an end: each round costs the logarithms at twice the digits. Quotients which
    # change with the digits (here by construction) now end in an ArithmeticError
    import sympy_extras.solvers.exponential_diophantine as module
    asked: list[int] = []

    def unsettled(a: int, b: int, limit: int, digits: int) -> list[int]:
        asked.append(digits)
        return [digits]

    original = module._partial_quotients
    module._partial_quotients = unsettled
    try:
        raises(ArithmeticError, lambda: module._settled_quotients(2, 3, 10**30))
    finally:
        module._partial_quotients = original
    assert max(asked) <= 4*module._MAX_QUOTIENT_DIGITS
    # the ones which settle are those found before
    assert module._settled_quotients(2, 3, 10**6) == _partial_quotients(2, 3, 10**6, 400)


# ---------------------------------------------------------------------------
# sums of powers (S-unit equations)

ONE = F(1)
FREE: Bounds = (None, None)


def _three(a: int, b: int, c: int, coefficients: tuple[int, int, int] = (1, 1, -1)) -> list[RationalPowerTerm]:
    """The terms of ``r*a**x + s*b**y + t*c**z``."""
    r, s, t = coefficients
    return [(F(r), (F(a), ONE, ONE)), (F(s), (ONE, F(b), ONE)), (F(t), (ONE, ONE, F(c)))]


def _value(terms: list[RationalPowerTerm], n: Exponents) -> Fraction:
    total = F(0)
    for c, bases in terms:
        term = c
        for b, e in zip(bases, n):
            term *= b**e
        total += term
    return total


def _in_family(n: Exponents, families: list[ExponentFamily]) -> bool:
    for offset, directions, nonnegative in families:
        (direction,) = directions
        steps = set()
        on_line = True
        for v, o, w in zip(n, offset, direction):
            if w == 0:
                on_line = on_line and v == o
            elif (v - o) % w:
                on_line = False
            else:
                steps.add((v - o)//w)
        if on_line and len(steps) <= 1 and not (nonnegative and any(t < 0 for t in steps)):
            return True
    return False


def _check_against_box(terms: list[RationalPowerTerm], bounds: list[Bounds], size: int = 6) -> None:
    """Every point and every sample of a family solves the equation in
    the ranges, and every solution in the box is found."""
    points, families = power_sum_solutions(terms, bounds)

    def allowed(n: Exponents) -> bool:
        return all((low is None or v >= low) and (high is None or v <= high) for v, (low, high) in zip(n, bounds))

    for n in points:
        assert _value(terms, n) == 0 and allowed(n)
    for offset, directions, nonnegative in families:
        for t in (range(5) if nonnegative else range(-3, 4)):
            n = tuple(o + t*w for o, w in zip(offset, directions[0]))
            assert _value(terms, n) == 0 and allowed(n)
    for n in product(range(-size, size + 1), repeat=len(bounds)):
        if allowed(n) and _value(terms, n) == 0:
            assert n in points or _in_family(n, families), n


def test_power_sums_known() -> None:
    # 3**x + 4**y = 5**z: (2, 2, 2) is the only solution in positive
    # integers (Sierpinski 1955); 1 + 4 = 5 has x = 0
    assert power_sum_solutions(_three(3, 4, 5), [FREE]*3) == ({(0, 1, 1), (2, 2, 2)}, [])
    # 2**x + 3**y = 5**z: 4 + 1, 2 + 3, 16 + 9
    assert power_sum_solutions(_three(2, 3, 5), [FREE]*3) == ({(2, 0, 1), (1, 1, 1), (4, 2, 2)}, [])
    # 2**x + 7**y = 3**z: 32 + 49 = 81
    assert power_sum_solutions(_three(2, 7, 3), [FREE]*3)[0] == {(1, 0, 1), (3, 0, 2), (1, 1, 2), (5, 2, 4)}
    # 3**x + 5**y = 2**z: 3 + 125 = 128
    assert power_sum_solutions(_three(3, 5, 2), [FREE]*3)[0] == {(0, 0, 1), (1, 0, 2), (1, 1, 3), (3, 1, 5),
                                                                 (1, 3, 7)}


def test_power_sums_against_search() -> None:
    rng = random.Random(23)
    for _ in range(12):
        a, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 12)
        coefficients = (rng.choice([1, 1, 2, -1, 3]), rng.choice([1, 1, -2, 5]), rng.choice([-1, -1, -3, 2]))
        bounds = [rng.choice([FREE, FREE, (0, None), (1, None), (None, 0)]) for _ in range(3)]
        _check_against_box(_three(a, b, c, coefficients), bounds)


def test_power_sums_negative_exponents() -> None:
    # 1/3 + 1/6 = 1/2, and 1/4 + 1/12 = 1/3: the bases share primes
    assert power_sum_solutions(_three(3, 6, 2), [FREE]*3) == ({(-1, -1, -1), (0, 0, 1), (1, 0, 2)}, [])
    assert power_sum_solutions(_three(4, 12, 3), [FREE]*3)[0] == {(-1, -1, -1)}
    # with nonnegative exponents the first one is gone
    assert power_sum_solutions(_three(3, 6, 2), [(0, None)]*3) == ({(0, 0, 1), (1, 0, 2)}, [])
    # pairwise coprime bases: no negative exponent (the valuation at a prime of one base)
    _check_against_box(_three(2, 3, 5), [FREE]*3, 5)
    # 12**x + 12**y = 2**z: the two primes 2 and 3 give the same equation x = y
    assert power_sum_solutions(_three(12, 12, 2), [FREE]*3) == ({(0, 0, 1)}, [])


def test_power_sums_families() -> None:
    # 2**x + 2**y = 2**z for x = y = z - 1, every integer
    assert power_sum_solutions(_three(2, 2, 2), [FREE]*3) == (set(), [((0, 0, 1), ((1, 1, 1),), False)])
    # nonnegative exponents: the family starts at 0
    assert power_sum_solutions(_three(2, 2, 2), [(0, None)]*3) == (set(), [((0, 0, 1), ((1, 1, 1),), True)])
    # 2**x + 4**y = 8**z: x = 2*y, 3*z = x + 1
    points, families = power_sum_solutions(_three(2, 4, 8), [FREE]*3)
    assert points == set() and len(families) == 1
    _check_against_box(_three(2, 4, 8), [FREE]*3, 8)
    # 3**x + 3**y = 3**z has no solution
    assert power_sum_solutions(_three(3, 3, 3), [FREE]*3) == (set(), [])
    # a bounded family is enumerated: 2**x + 2**y = 2**z with z <= 3
    assert power_sum_solutions(_three(2, 2, 2), [(0, None), (0, None), (None, 3)])[0] == {(0, 0, 1), (1, 1, 2),
                                                                                         (2, 2, 3)}


def test_power_sums_two_terms_and_one_unknown() -> None:
    # 2**x*3**y = 6: a linear system for the exponents
    assert power_sum_solutions([(ONE, (F(2), F(3))), (F(-6), (ONE, ONE))], [FREE, FREE]) == ({(1, 1)}, [])
    # 2**x = 4**y: the family x = 2*y
    assert power_sum_solutions([(ONE, (F(2), ONE)), (-ONE, (ONE, F(4)))], [FREE, FREE]) == \
        (set(), [((0, 0), ((2, 1),), False)])
    # 2**x + 3**x = 5**x has the only solution x = 1
    assert power_sum_solutions([(ONE, (F(2),)), (ONE, (F(3),)), (-ONE, (F(5),))], [FREE]) == ({(1,)}, [])
    # four terms: 2**x + 3**y + 5**z = 10 (2 + 3 + 5)
    terms: list[RationalPowerTerm] = [(ONE, (F(2), ONE, ONE)), (ONE, (ONE, F(3), ONE)), (ONE, (ONE, ONE, F(5))),
                                      (F(-10), (ONE, ONE, ONE))]
    _check_against_box(terms, [(0, None)]*3)


def test_sieve_bounds_the_exponents() -> None:
    # no solution of 3**x + 4**y = 5**z has x, y, z >= 3 (congruences alone)
    assert _sieve_excludes([(1, (3, 1, 1)), (1, (1, 4, 1)), (-1, (1, 1, 5))], 3, [3, 3, 3])
    # (2, 2, 2) is a solution: no congruence excludes the exponents >= 2
    assert not _sieve_excludes([(1, (3, 1, 1)), (1, (1, 4, 1)), (-1, (1, 1, 5))], 3, [2, 2, 2])
    # the natural solutions of 2**x + 3**y = 5**z, with the sieve and Pillai's equation
    assert _natural_solutions([(1, (2, 1, 1)), (1, (1, 3, 1)), (-1, (1, 1, 5))], 3) == {(2, 0, 1), (1, 1, 1),
                                                                                       (4, 2, 2)}


# ---------------------------------------------------------------------------
# Ramanujan-Nagell equations

def test_fundamental_unit_and_pell_classes() -> None:
    assert _fundamental_unit(2) == (3, 2)
    assert _fundamental_unit(61) == (1766319049, 226153980)
    for R in (2, 3, 5, 6, 7, 10, 13):
        T, V = _fundamental_unit(R)
        assert T*T - R*V*V == 1
        for N in (-7, -4, -1, 1, 2, 3, 7, 14):
            representatives = _pell_representatives(R, N, (T, V))
            assert all(x*x - R*y*y == N for x, y in representatives)
            # every solution with |y| <= 300 is a representative times a power of the unit
            for y in range(301):
                square = N + R*y*y
                if square < 0 or isqrt(square)**2 != square:
                    continue
                x = isqrt(square)
                reached = False
                for x0, y0 in representatives:
                    for sx, sy in product((1, -1), repeat=2):
                        a, b = sx*x0, sy*y0
                        for _ in range(12):
                            if (abs(a), abs(b)) == (x, y):
                                reached = True
                            a, b = a*T + R*b*V, a*V + b*T
                assert reached, (R, N, x, y)


def test_ramanujan_nagell_against_search() -> None:
    for D in range(-30, 31):
        for K, c in ((1, 2), (1, 3), (2, 3), (1, 5), (3, 2), (-1, 2)):
            if D == 0:
                continue
            found = ramanujan_nagell(D, K, c)
            expected = [(X, n) for n in range(70) for X in [isqrt(max(K*c**n - D, 0))] if X*X == K*c**n - D]
            assert found == sorted(expected), (D, K, c)
    raises(ValueError, lambda: ramanujan_nagell(0, 1, 2))
    raises(ValueError, lambda: ramanujan_nagell(7, 1, 1))
