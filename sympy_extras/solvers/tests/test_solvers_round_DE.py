"""Solvers round, task DE: exponential Diophantine equations in which a
polynomial in one unknown equals a sum of powers (``2**x + 3**y = z**2``,
``y = 2**x + 3**z``), negative exponents bounded by valuations, and the
points which a family already contains. Every answer is checked by
substitution and against a search in a box; each of these equations
raised ``NotImplementedError`` before (or, for the last test, listed
points twice)."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import isqrt
from typing import Callable

from sympy.testing.pytest import raises

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.solvers.diophantine import diophantine

x, y, z, n = (Symbol(name, integer=True) for name in ('x', 'y', 'z', 'n'))
xn, yn, zn = (Symbol(name, integer=True, nonnegative=True) for name in ('x', 'y', 'z'))
F = Fraction


def _power(base: int, exponent: int) -> Fraction:
    return F(base)**exponent


def _members(solutions: set[tuple[Expr, ...]], reach: int) -> set[tuple[int, ...]]:
    """The points, and the members of the families for parameters in
    ``0..reach`` (nonnegative parameters) or ``-reach..reach``; every
    member must be an integer vector."""
    members: set[tuple[int, ...]] = set()
    for solution in solutions:
        parameters = sorted({s for v in solution for s in v.free_symbols}, key=str)
        ranges = [range(reach + 1) if p.is_nonnegative else range(-reach, reach + 1) for p in parameters]
        for values in product(*ranges):
            mapping: dict[Symbol, Expr] = {p: Integer(v) for p, v in zip(parameters, values)}
            member: list[int] = []
            for v in solution:
                value = v.subs(mapping) if parameters else v
                assert isinstance(value, Rational) and value.q == 1, (solution, values)
                member.append(value.p)
            members.add(tuple(member))
    return members


def _check_square(eq: Expr, syms: tuple[Symbol, Symbol, Symbol], value: Callable[[int, int, int], Fraction],
                  exponents: range, reach: int = 12) -> set[tuple[Expr, ...]]:
    """``eq`` in ``(a, y, b)`` with ``y`` the polynomial unknown: every
    member solves it, and every solution with both exponents in the range
    is a member (``y`` from the exact square root)."""
    solutions = diophantine(eq, syms=syms)
    members = _members(solutions, reach)
    for a, w, b in members:
        assert value(a, w, b) == 0, (eq, (a, w, b))
    expected: set[tuple[int, int, int]] = set()
    for a, b in product(exponents, exponents):
        # value(a, w, b) = c*w**2 + rest: find the w by an integer square root
        rest = value(a, 0, b)
        c = value(a, 1, b) - rest
        target = -rest/c
        if target.denominator != 1 or target < 0:
            continue
        r = isqrt(target.numerator)
        if r*r == target.numerator:
            expected |= {(a, r, b), (a, -r, b)}
    inside = {m for m in members if m[0] in exponents and m[2] in exponents}
    assert inside == expected, (eq, expected - inside, inside - expected)
    return solutions


def test_square_equal_to_two_powers() -> None:
    # 2**x + 3**y = z**2: congruences modulo 3 and 8 leave x and y even,
    # and (z - 2**m)(z + 2**m) = 3**y; before: "no method"
    solutions = _check_square(2**x + 3**z - y**2, (x, y, z),
                              lambda a, w, b: _power(2, a) + _power(3, b) - w*w, range(-6, 40))
    assert solutions == {(Integer(0), Integer(s*2), Integer(1)) for s in (1, -1)} | {
        (Integer(3), Integer(s*3), Integer(0)) for s in (1, -1)} | {
        (Integer(4), Integer(s*5), Integer(2)) for s in (1, -1)}
    # 2**x + 5**y = z**2 (4 + 5, 8 + 1)
    solutions = _check_square(2**x + 5**z - y**2, (x, y, z),
                              lambda a, w, b: _power(2, a) + _power(5, b) - w*w, range(-6, 30))
    assert {(s[0], s[2]) for s in solutions} == {(Integer(2), Integer(1)), (Integer(3), Integer(0))}
    # 3**x - 2**y = z**2 (x, y >= 0): 1, 1, 25, 49 and 0
    solutions = _check_square(3**xn - 2**zn - y**2, (xn, y, zn),
                              lambda a, w, b: _power(3, a) - _power(2, b) - w*w, range(0, 30))
    assert {(s[0], s[2]) for s in solutions} == {(Integer(0), Integer(0)), (Integer(1), Integer(1)),
                                                  (Integer(2), Integer(3)), (Integer(3), Integer(1)),
                                                  (Integer(4), Integer(5))}
    # 3**x + 4**y = z**2: 4**y is a square, (z - 2**y)(z + 2**y) = 3**x
    _check_square(3**x + 4**z - y**2, (x, y, z), lambda a, w, b: _power(3, a) + _power(4, b) - w*w, range(-6, 30))


def test_stormer_equation() -> None:
    # z**2 - 1 = 2**x*3**y: consecutive 3-smooth numbers (Stormer); (z - 1)(z + 1)
    # factored into an S-unit equation; before: "no method"
    solutions = _check_square(2**x*3**z + 1 - y**2, (x, y, z),
                              lambda a, w, b: _power(2, a)*_power(3, b) + 1 - w*w, range(-6, 30))
    assert {(a, abs(w), b) for a, w, b in _members(solutions, 0)} == {
        (0, 2, 1), (3, 3, 0), (3, 5, 1), (4, 7, 1), (5, 17, 2)}


def test_square_families() -> None:
    # y**2 = 3**x + 3**z: 3**m*(1 + 3) with the exponents 2m, 2m + 1 in
    # either order (x = z, a tie of the 3-adic valuations, has 2*3**x)
    t0 = Symbol('t_0', integer=True, nonnegative=True)
    solutions = _check_square(3**x + 3**z - y**2, (x, y, z),
                              lambda a, w, b: _power(3, a) + _power(3, b) - w*w, range(-8, 30), reach=16)
    assert len(solutions) == 4
    assert (2*t0, 2*3**t0, 2*t0 + 1) in solutions
    # y**2 = 2**x*3**z: both exponents even
    solutions = _check_square(2**x*3**z - y**2, (x, y, z),
                              lambda a, w, b: _power(2, a)*_power(3, b) - w*w, range(-6, 20))
    assert len(solutions) == 2


def test_linear_polynomial_equal_to_powers() -> None:
    t0, t1 = (Symbol(name, integer=True, nonnegative=True) for name in ('t_0', 't_1'))
    # y = 2**x + 3**z: the negative exponents give fractions
    assert diophantine(y - 2**x - 3**z, syms=(x, y, z)) == {(t0, 2**t0 + 3**t1, t1)}
    # 3*y = 2**x + 5**z + 1: (-1)**x + (-1)**z + 1 = 0 modulo 3, both even
    solutions = diophantine(3*y - 2**x - 5**z - 1, syms=(x, y, z))
    members = _members(solutions, 10)
    expected = {(a, (2**a + 5**b + 1)//3, b) for a in range(21) for b in range(21) if (2**a + 5**b + 1) % 3 == 0}
    assert {m for m in members if m[0] <= 20 and m[2] <= 20} == expected
    for a, w, b in members:
        assert 3*w == 2**a + 5**b + 1


def test_no_solution_by_congruences() -> None:
    # y**2 = 2**n + 3**n: n even modulo 3, then 4**m + 9**m = ±2 modulo 5
    assert diophantine(y**2 - 2**n - 3**n, syms=(n, y)) == set()


def test_negative_exponents_bounded_one_after_another() -> None:
    # y**2 + 2 = 10**x + 5**z: x >= 0 from the prime 2, then z >= 0 from
    # the prime 5 once 10**x is an integer; before: "no method"
    solutions = _check_square(10**x + 5**z - 2 - y**2, (x, y, z),
                              lambda a, w, b: _power(10, a) + _power(5, b) - 2 - w*w, range(-8, 25))
    assert {(s[0], s[2]) for s in solutions} == {(Integer(0), Integer(1)), (Integer(0), Integer(0)),
                                                  (Integer(1), Integer(0))}


def test_unsupported_shapes_still_raise() -> None:
    # three terms after completing the square: no complete method
    raises(NotImplementedError, lambda: diophantine(1 + 2**n + 2*4**n - y**2, syms=(n, y)))


def test_square_of_two_powers_of_one_prime() -> None:
    # y**2 = 2**x + 2**z: in the class of odd x and z the 2-adic valuation
    # min(x, z) of the sum is odd unless x = z, a tie solved apart (2**(x + 1));
    # before: NotImplementedError (no congruence excludes the class)
    solutions = _check_square(2**xn + 2**zn - y**2, (xn, y, zn),
                              lambda a, w, b: _power(2, a) + _power(2, b) - w*w, range(0, 40), reach=20)
    assert len(solutions) == 6
    # over all the integers 1/2 + 1/2 = 1 too
    solutions = _check_square(2**x + 2**z - y**2, (x, y, z),
                              lambda a, w, b: _power(2, a) + _power(2, b) - w*w, range(-10, 40), reach=20)
    assert (Integer(-1), Integer(1), Integer(-1)) in solutions and len(solutions) == 8


def _check_form(eq: Expr, syms: tuple[Symbol, Symbol, Symbol], value: Callable[[int, int, int], Fraction],
                box: int, exponents: range, reach: int = 12) -> set[tuple[Expr, ...]]:
    """``Q(a, b) = r*B**n``: every member solves it, every solution with
    ``|a|, |b| <= box`` and ``n`` in the range is a member."""
    solutions = diophantine(eq, syms=syms)
    members = _members(solutions, reach)
    for a, b, e in members:
        assert value(a, b, e) == 0, (eq, (a, b, e))
    expected = {(a, b, e) for a in range(-box, box + 1) for b in range(-box, box + 1) for e in exponents
                if value(a, b, e) == 0}
    inside = {m for m in members if abs(m[0]) <= box and abs(m[1]) <= box and m[2] in exponents}
    assert inside == expected, (eq, expected - inside)
    return solutions


def test_definite_form_equal_to_a_power() -> None:
    # x**2 + y**2 = 2**n: p**2 | Q forces p | x, y at the primes of the base
    # (2 ramified, 3 inert), so every solution is B**t times one with n = 0, 1;
    # before: "a quadratic form which does not split, equal to a power"
    solutions = _check_form(x**2 + y**2 - 2**n, (x, y, n), lambda a, b, e: a*a + b*b - _power(2, e), 40,
                            range(-4, 11))
    assert len(solutions) == 8
    solutions = _check_form(x**2 + y**2 - 3**n, (x, y, n), lambda a, b, e: a*a + b*b - _power(3, e), 40,
                            range(-4, 8))
    assert len(solutions) == 4
    # the Eisenstein norm form at the ramified prime 3, and a rational coefficient
    _check_form(x**2 + x*y + y**2 - 3**n, (x, y, n), lambda a, b, e: a*a + a*b + b*b - _power(3, e), 40,
                range(-4, 8))
    _check_form(x**2 + y**2 - 18*2**n, (x, y, n), lambda a, b, e: a*a + b*b - 18*_power(2, e), 40, range(-4, 8))
    # 5 and 13 split: x**2 + y**2 = 65**n has more and more solutions (one split
    # prime, 5**n, is solved by Gaussian factorisation since the gaps round, task DX)
    raises(NotImplementedError, lambda: diophantine(x**2 + y**2 - 65**n, syms=(x, y, n)))
