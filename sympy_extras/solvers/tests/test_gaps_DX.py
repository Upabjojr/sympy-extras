"""Gaps round, task DX: exponential Diophantine equations which were left
unevaluated or slow.

* two cancelling pairs of powers, ``2**x + 3**y = 2**z + 3**w``: the family
  ``x = z, y = w`` has every exponent large, so no congruence bounds them
  (before: ``NotImplementedError`` after about a minute of sieving);
* Størmer's equation with three primes, ``2**x*3**y*5**w + 1 = z**2``
  (before: no answer after minutes);
* a definite norm form equal to a power of a split prime, ``x**2 + y**2 =
  5**n`` (before: ``NotImplementedError``).

Every answer is checked both ways against a search in a box: every member
of the answer solves the equation, and every solution in the box is a
member.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import isqrt
from typing import Callable

from sympy.testing.pytest import raises

from sympy_extras.core import Integer, Rational, Symbol, expand
from sympy_extras.core.expr import Expr
from sympy_extras.solvers.diophantine import diophantine
from sympy_extras.solvers.diophantine_exponential import _coprime_cases
from sympy_extras.solvers.exponential_diophantine import cancelling_pair_solutions

x, y, z, w, n = (Symbol(name, integer=True) for name in 'xyzwn')
xn, yn, zn, wn = (Symbol(name, integer=True, nonnegative=True) for name in 'xyzw')
n_positive = Symbol('n', integer=True, positive=True)
F = Fraction
Point = tuple[int, ...]


def _power(base: int, exponent: int) -> Fraction:
    return F(base)**exponent


def _members(solutions: set[tuple[Expr, ...]], reach: int, low: int = 0, total: int = -1) -> set[Point]:
    """The points, and the members of the families for the parameters in
    ``0..reach`` (nonnegative parameters) or ``low..reach``, with a sum at
    most ``total`` when it is not negative; every member is an integer
    vector."""
    members: set[Point] = set()
    for solution in solutions:
        parameters = sorted({s for v in solution for s in v.free_symbols}, key=str)
        ranges = [range(reach + 1) if p.is_nonnegative else range(low, reach + 1) for p in parameters]
        for values in product(*ranges):
            if 0 <= total < sum(values):
                continue
            mapping: dict[Symbol, Expr] = {p: Integer(v) for p, v in zip(parameters, values)}
            member: list[int] = []
            for v in solution:
                value = expand(v.subs(mapping)) if parameters else v
                assert isinstance(value, Rational) and value.q == 1, (solution, values, value)
                member.append(value.p)
            members.add(tuple(member))
    return members


# ---------------------------------------------------------------------------
# two cancelling pairs

def _four_terms(a: int, b: int, ca: int, cb: int, cz: int, cw: int, exponents: range) -> set[Point]:
    """The solutions of ``ca a**x + cb b**y = cz a**z + cw b**w`` with all
    four exponents in the range (equal sums looked up in a table)."""
    left: dict[Fraction, list[tuple[int, int]]] = {}
    for ex, ey in product(exponents, exponents):
        left.setdefault(ca*_power(a, ex) + cb*_power(b, ey), []).append((ex, ey))
    found: set[Point] = set()
    for ez, ew in product(exponents, exponents):
        for ex, ey in left.get(cz*_power(a, ez) + cw*_power(b, ew), []):
            found.add((ex, ey, ez, ew))
    return found


def _check_four(eq: Expr, syms: tuple[Symbol, ...], a: int, b: int, coefficients: tuple[int, int, int, int],
                exponents: range, reach: int, allowed: Callable[[Point], bool] = lambda p: True
                ) -> set[tuple[Expr, ...]]:
    ca, cb, cz, cw = coefficients
    solutions = diophantine(eq, syms=syms)
    members = _members(solutions, reach, -reach)
    for p in members:
        assert ca*_power(a, p[0]) + cb*_power(b, p[1]) == cz*_power(a, p[2]) + cw*_power(b, p[3]), (eq, p)
    inside = {p for p in members if all(v in exponents for v in p)}
    expected = {p for p in _four_terms(a, b, ca, cb, cz, cw, exponents) if allowed(p)}
    assert inside == expected, (eq, expected - inside, inside - expected)
    return solutions


def test_two_cancelling_pairs() -> None:
    # 2**x + 3**y = 2**z + 3**w: besides x = z, y = w, the numbers with two
    # representations 5, 11, 17, 35 and 259 = 2**8 + 3 = 2**4 + 3**5, each
    # both ways; before: NotImplementedError ("no congruence bounds the
    # exponents") after about a minute
    solutions = _check_four(2**xn + 3**yn - 2**zn - 3**wn, (xn, yn, zn, wn), 2, 3, (1, 1, 1, 1), range(0, 61), 60)
    t0, t1 = (Symbol(name, integer=True, nonnegative=True) for name in ('t_0', 't_1'))
    points = {(1, 1, 2, 0), (2, 0, 1, 1), (3, 1, 1, 2), (1, 2, 3, 1), (4, 0, 3, 2), (3, 2, 4, 0), (5, 1, 3, 3),
              (3, 3, 5, 1), (8, 1, 4, 5), (4, 5, 8, 1)}
    # the parameters are numbered in the order of the unknowns sorted by name
    assert solutions == {tuple(Integer(v) for v in p) for p in points} | {(t1, t0, t1, t0)}
    # with the default order of the unknowns
    a, b, c, d = (Symbol(name, integer=True, nonnegative=True) for name in 'abcd')
    assert (t0, t1, t0, t1) in diophantine(2**a + 3**b - 2**c - 3**d)


def test_two_cancelling_pairs_all_integers() -> None:
    # negative exponents: z = v_2(3**v - 1) >= 1 and y = v_3(2**u - 1) >= 0,
    # so no new point; the family over all the integers
    solutions = _check_four(2**x + 3**y - 2**z - 3**w, (x, y, z, w), 2, 3, (1, 1, 1, 1), range(-12, 40), 40)
    assert len(solutions) == 11


def test_two_cancelling_pairs_variants() -> None:
    _check_four(2**xn + 5**yn - 2**zn - 5**wn, (xn, yn, zn, wn), 2, 5, (1, 1, 1, 1), range(0, 50), 50)
    _check_four(3**xn + 5**yn - 3**zn - 5**wn, (xn, yn, zn, wn), 3, 5, (1, 1, 1, 1), range(0, 40), 40)
    _check_four(4**xn + 3**yn - 4**zn - 3**wn, (xn, yn, zn, wn), 4, 3, (1, 1, 1, 1), range(0, 40), 40)
    _check_four(5**xn + 6**yn - 5**zn - 6**wn, (xn, yn, zn, wn), 5, 6, (1, 1, 1, 1), range(0, 30), 30)
    # coefficients: the pairs cancel on shifted lines (z = x + 1 below)
    solutions = _check_four(2**(xn + 1) + 3**yn - 2**zn - 3**wn, (xn, yn, zn, wn), 2, 3, (2, 1, 1, 1),
                            range(0, 50), 50)
    assert any(any(v.free_symbols for v in s) for s in solutions)
    _check_four(2**xn + 2*3**yn - 2**zn - 2*3**wn, (xn, yn, zn, wn), 2, 3, (1, 2, 1, 2), range(0, 50), 50)
    _check_four(2**xn + 5*3**yn - 2**zn - 5*3**wn, (xn, yn, zn, wn), 2, 3, (1, 5, 1, 5), range(0, 40), 40)
    # a positive lower bound on one unknown and a rational base
    _check_four(2**x + 3**yn - 2**z - 3**wn, (x, yn, z, wn), 2, 3, (1, 1, 1, 1), range(-6, 30), 30,
                lambda p: p[1] >= 0 and p[3] >= 0)
    # (1/2)**x: the solutions of the base 2 with x and z negated
    half = Rational(1, 2)
    solutions = diophantine(half**x + 3**y - half**z - 3**w, syms=(x, y, z, w))
    members = _members(solutions, 30, -30)
    expected = {(-a, b, -c, d) for a, b, c, d in _four_terms(2, 3, 1, 1, 1, 1, range(-10, 31))}
    assert {p for p in members if all(-10 <= v <= 30 for v in (-p[0], p[1], -p[2], p[3]))} == expected
    # bases with a common prime keep refusing, at once
    raises(NotImplementedError, lambda: diophantine(2**xn + 6**yn - 2**zn - 6**wn, syms=(xn, yn, zn, wn)))


def test_cancelling_pair_solutions() -> None:
    # c a**z (a**u - 1) = d b**y (b**v - 1) against a search of z, y in
    # -4..29 and u, v in 1..45
    for c, a, d, b in [(1, 2, 1, 3), (1, 2, 1, 5), (1, 2, 1, 7), (1, 4, 1, 3), (1, 2, 2, 3), (1, 2, 5, 3),
                       (3, 2, 1, 5), (1, 3, 2, 5), (7, 2, 3, 3), (1, 9, 1, 2)]:
        found = cancelling_pair_solutions(c, a, d, b)
        for z0, u, y0, v in found:
            assert c*_power(a, z0)*(a**u - 1) == d*_power(b, y0)*(b**v - 1)
        left: dict[Fraction, list[tuple[int, int]]] = {}
        for z0, u in product(range(-4, 30), range(1, 46)):
            left.setdefault(c*_power(a, z0)*(a**u - 1), []).append((z0, u))
        expected = {(z0, u, y0, v) for y0, v in product(range(-4, 30), range(1, 46))
                    for z0, u in left.get(d*_power(b, y0)*(b**v - 1), [])}
        inside = {s for s in found if -4 <= s[0] < 30 and -4 <= s[2] < 30 and s[1] <= 45 and s[3] <= 45}
        assert inside == expected, ((c, a, d, b), expected - inside)
    assert sorted(cancelling_pair_solutions(1, 2, 1, 3)) == [(1, 1, 0, 1), (1, 2, 1, 1), (3, 1, 0, 2), (3, 2, 1, 2),
                                                             (4, 4, 1, 4)]
    raises(ValueError, lambda: cancelling_pair_solutions(1, 2, 1, 6))


# ---------------------------------------------------------------------------
# Størmer with three primes

def test_stormer_three_primes() -> None:
    # z**2 - 1 = (z - 1)(z + 1) 5-smooth: the primes other than 2 divide one
    # factor only, so the S-unit equation in six unknowns is sixteen in
    # three; before: no answer after minutes
    solutions = diophantine(2**xn*3**yn*5**wn + 1 - z**2, syms=(xn, yn, wn, z))
    values = sorted({abs(s[3].p) for s in solutions if isinstance(s[3], Integer)})
    assert values == [2, 3, 4, 5, 7, 9, 11, 17, 19, 26, 31, 49, 161]
    assert len(solutions) == 26
    for a, b, c, d in solutions:
        assert isinstance(a, Integer) and isinstance(b, Integer) and isinstance(c, Integer)
        assert isinstance(d, Integer) and 2**a.p*3**b.p*5**c.p + 1 == d.p**2
    # every solution with the exponents below 25
    for i, j, k in product(range(25), repeat=3):
        m = 2**i*3**j*5**k + 1
        r = isqrt(m)
        if r*r == m:
            assert (Integer(i), Integer(j), Integer(k), Integer(r)) in solutions
    # the cases: 2 divides both factors at most once, 3 and 5 one of them
    assert len(_coprime_cases([2, 3, 5], 1, (1, 1, 1), [])) == 16


# ---------------------------------------------------------------------------
# a norm form equal to a power of a split prime

def _check_norm_form(eq: Expr, syms: tuple[Symbol, Symbol, Symbol], value: Callable[[int, int, int], Fraction],
                     exponents: range) -> set[tuple[Expr, ...]]:
    """``Q(a, b) = r*B**n``: every member with ``n`` in the range solves
    it, and every solution with ``n`` in the range is a member (the
    representations by a search bounded by the definite form)."""
    solutions = diophantine(eq, syms=syms)
    top = exponents.stop - 1
    # n is at least the sum of the parameters
    members = {m for m in _members(solutions, top, total=top) if m[2] in exponents}
    for a, b, e in members:
        assert value(a, b, e) == 0, (eq, (a, b, e))
    expected: set[Point] = set()
    for e in exponents:
        # Q(a, b) = N: |a|, |b| <= 2 sqrt(N) for the forms below
        N = -value(0, 0, e)
        if N.denominator != 1 or N < 0:
            continue
        bound = 2*isqrt(N.numerator) + 2
        for a in range(-bound, bound + 1):
            # value(a, b, e) is quadratic in b: try the roots
            c0 = value(a, 0, e)
            c1 = value(a, 1, e) - c0
            cm = value(a, -1, e) - c0
            A, B = (c1 + cm)/2, (c1 - cm)/2
            disc = B*B - 4*A*c0
            if disc < 0 or disc.denominator != 1:
                continue
            root = isqrt(disc.numerator)
            if root*root != disc.numerator:
                continue
            for sign in (1, -1):
                other = (-B + sign*root)/(2*A)
                if other.denominator == 1:
                    expected.add((a, other.numerator, e))
    assert members == expected, (eq, expected - members, members - expected)
    return solutions


def test_sum_of_two_squares_power_of_split_prime() -> None:
    # x + y*I = unit*(1 + 2*I)**t_0*(1 - 2*I)**t_1, n = t_0 + t_1 (unique
    # factorisation in Z[I]); before: NotImplementedError ("a definite form
    # equal to a power of a prime which splits")
    solutions = _check_norm_form(x**2 + y**2 - 5**n, (x, y, n), lambda a, b, e: a*a + b*b - _power(5, e),
                                 range(-3, 9))
    assert len(solutions) == 4
    _check_norm_form(x**2 + y**2 - 13**n, (x, y, n), lambda a, b, e: a*a + b*b - _power(13, e), range(-2, 6))
    # a ramified prime beside the split one, a coefficient, a lower bound
    _check_norm_form(x**2 + y**2 - 10**n, (x, y, n), lambda a, b, e: a*a + b*b - _power(10, e), range(-2, 6))
    _check_norm_form(x**2 + y**2 - 20*5**n, (x, y, n), lambda a, b, e: a*a + b*b - 20*_power(5, e),
                     range(-3, 6))
    _check_norm_form(x**2 + y**2 - 5**n_positive, (x, y, n_positive), lambda a, b, e: a*a + b*b - _power(5, e),
                     range(1, 7))
    # an inert prime with an even exponent
    _check_norm_form(x**2 + y**2 - 45**n, (x, y, n), lambda a, b, e: a*a + b*b - _power(45, e), range(-2, 5))


def test_other_norm_forms_power_of_split_prime() -> None:
    _check_norm_form(x**2 + 2*y**2 - 3**n, (x, y, n), lambda a, b, e: a*a + 2*b*b - _power(3, e), range(-2, 9))
    _check_norm_form(x**2 + x*y + y**2 - 7**n, (x, y, n), lambda a, b, e: a*a + a*b + b*b - _power(7, e),
                     range(-2, 7))
    _check_norm_form(x**2 - x*y + y**2 - 7**n, (x, y, n), lambda a, b, e: a*a - a*b + b*b - _power(7, e),
                     range(-2, 7))
    _check_norm_form(x**2 + x*y + 2*y**2 - 2**n, (x, y, n), lambda a, b, e: a*a + a*b + 2*b*b - _power(2, e),
                     range(-2, 11))
    _check_norm_form(3*x**2 + 3*y**2 - 15*5**n, (x, y, n), lambda a, b, e: 3*a*a + 3*b*b - 15*_power(5, e),
                     range(-3, 7))


def test_norm_forms_still_refused() -> None:
    # two split primes, a split prime squared, an order which is not maximal
    raises(NotImplementedError, lambda: diophantine(x**2 + y**2 - 65**n, syms=(x, y, n)))
    raises(NotImplementedError, lambda: diophantine(x**2 + y**2 - 25**n, syms=(x, y, n)))
    raises(NotImplementedError, lambda: diophantine(x**2 + 3*y**2 - 7**n, syms=(x, y, n)))
