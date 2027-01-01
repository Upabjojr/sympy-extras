"""Exponential Diophantine equations through ``diophantine`` (task DC):
the answers against a search in a box, the families sampled and
substituted back."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from typing import Callable

from sympy.testing.pytest import raises

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.solvers.diophantine import diophantine
from sympy_extras.solvers.diophantine_exponential import diop_exponential, has_exponential

x, y, z, n = (Symbol(name, integer=True) for name in ('x', 'y', 'z', 'n'))
F = Fraction


def _fraction(value: Expr) -> Fraction:
    assert isinstance(value, Rational), value
    return F(value.p, value.q)


def _power(base: int, exponent: int) -> Fraction:
    return F(base)**exponent


def _members(solutions: set[tuple[Expr, ...]], reach: int) -> set[tuple[Fraction, ...]]:
    """The points, and the members of the families for parameters up to
    ``reach`` in absolute value (``0..reach`` for the nonnegative ones)."""
    members: set[tuple[Fraction, ...]] = set()
    for solution in solutions:
        parameters = sorted({s for v in solution for s in v.free_symbols}, key=str)
        ranges = [range(reach + 1) if p.is_nonnegative else range(-reach, reach + 1) for p in parameters]
        for values in product(*ranges):
            mapping: dict[Symbol, Expr] = {p: Integer(v) for p, v in zip(parameters, values)}
            members.add(tuple(_fraction(v.subs(mapping)) for v in solution))
    return members


def _check(eq: Expr, value: Callable[..., Fraction], box: list[range], reach: int = 12) -> set[tuple[Expr, ...]]:
    """Every member of the answer is an integer solution, and every
    solution in the box is a member."""
    solutions = diophantine(eq)
    members = _members(solutions, reach)
    for member in members:
        assert all(v.denominator == 1 for v in member), (eq, member)
        assert value(*[int(v) for v in member]) == 0, (eq, member)
    expected = {tuple(F(v) for v in point) for point in product(*box) if value(*point) == 0}
    inside = {m for m in members if all(int(v) in r for v, r in zip(m, box))}
    assert inside == expected, (eq, expected - inside)
    return solutions


def test_sums_of_powers() -> None:
    # 2**x + 3**y = 5**z: 4 + 1, 2 + 3, 16 + 9 (Bertok-Hajdu sieve and Pillai's equation)
    assert diophantine(2**x + 3**y - 5**z) == {(Integer(1), Integer(1), Integer(1)), (Integer(2), Integer(0), Integer(1)),
                                                (Integer(4), Integer(2), Integer(2))}
    _check(2**x + 3**y - 5**z, lambda a, b, c: _power(2, a) + _power(3, b) - _power(5, c), [range(-5, 9)]*3)
    # 3**x + 4**y = 5**z
    _check(3**x + 4**y - 5**z, lambda a, b, c: _power(3, a) + _power(4, b) - _power(5, c), [range(-5, 9)]*3)
    # 3**x + 5**y = 2**z: 3 + 125 = 128
    _check(3**x + 5**y - 2**z, lambda a, b, c: _power(3, a) + _power(5, b) - _power(2, c), [range(-4, 9)]*3)
    # Catalan's 3**x - 2**y = 1
    assert diophantine(3**x - 2**y - 1) == {(Integer(1), Integer(1)), (Integer(2), Integer(3))}
    # coefficients: 2*3**x - 5**y = 1 (6 - 5)
    _check(2*3**x - 5**y - 1, lambda a, b: 2*_power(3, a) - _power(5, b) - 1, [range(-6, 15)]*2)


def test_sums_of_powers_negative_exponents_and_assumptions() -> None:
    # 1/3 + 1/6 = 1/2
    assert (Integer(-1), Integer(-1), Integer(-1)) in diophantine(3**x + 6**y - 2**z)
    _check(3**x + 6**y - 2**z, lambda a, b, c: _power(3, a) + _power(6, b) - _power(2, c), [range(-6, 8)]*3)
    p, q, r = (Symbol(name, integer=True, nonnegative=True) for name in ('p', 'q', 'r'))
    assert diophantine(3**p + 6**q - 2**r) == {(Integer(0), Integer(0), Integer(1)), (Integer(1), Integer(0), Integer(2))}
    # 12**x + 12**y = 2**z: the valuations at 2 and at 3 give the same equation
    assert diophantine(12**x + 12**y - 2**z) == {(Integer(0), Integer(0), Integer(1))}


def test_sums_of_powers_families() -> None:
    t = Symbol('t', integer=True)
    assert diophantine(2**x + 2**y - 2**z) == {(t, t, t + 1)}
    _check(2**x + 2**y - 2**z, lambda a, b, c: _power(2, a) + _power(2, b) - _power(2, c), [range(-5, 6)]*3)
    _check(2**x + 4**y - 8**z, lambda a, b, c: _power(2, a) + _power(4, b) - _power(8, c), [range(-6, 9)]*3)
    assert diophantine(3**x + 3**y - 3**z) == set()
    # the family over the nonnegative integers starts at 0
    p, q, r = (Symbol(name, integer=True, nonnegative=True) for name in ('p', 'q', 'r'))
    _check(2**p + 2**q - 2**r, lambda a, b, c: _power(2, a) + _power(2, b) - _power(2, c), [range(0, 8)]*3)
    # two terms: the exponents solve a linear system
    _check(2**x - 4**y, lambda a, b: _power(2, a) - _power(4, b), [range(-8, 9)]*2)
    assert diophantine(2**x*3**y - 6) == {(Integer(1), Integer(1))}


def test_one_unknown() -> None:
    assert diophantine(2**x - x**2) == {(Integer(2),), (Integer(4),)}
    assert diophantine((-2)**x - 4) == {(Integer(2),)}
    assert diophantine(2**(-x) - 8) == {(Integer(-3),)}
    assert diophantine(2**x + 3**x - 5**x) == {(Integer(1),)}


def test_ramanujan_nagell() -> None:
    # x**2 + 7 = 2**n: n = 3, 4, 5, 7, 15 (Nagell 1948)
    solutions = _check(x**2 + 7 - 2**y, lambda a, b: F(a)**2 + 7 - _power(2, b), [range(-200, 201), range(-4, 17)])
    assert {s[1] for s in solutions} == {Integer(3), Integer(4), Integer(5), Integer(7), Integer(15)}
    # x**2 - 17 = 2**n has four solutions
    _check(x**2 - 17 - 2**y, lambda a, b: F(a)**2 - 17 - _power(2, b), [range(-30, 31), range(-4, 12)])
    # x**2 + 2 = 3**n
    _check(x**2 + 2 - 3**y, lambda a, b: F(a)**2 + 2 - _power(3, b), [range(-30, 31), range(-4, 8)])
    # a polynomial which completes to a square: y**2 + y + 1 = 3**x
    _check(y**2 + y + 1 - 3**x, lambda a, b: F(b)**2 + b + 1 - _power(3, a), [range(-4, 10), range(-60, 61)])


def test_polynomial_equal_to_a_power() -> None:
    # 2**x + 3 = y**2: y**2 = 3 has no 2-adic root, so x is bounded
    assert diophantine(2**x + 3 - y**2) == {(Integer(0), Integer(2)), (Integer(0), Integer(-2))}
    _check(3**x + 2 - y**2, lambda a, b: _power(3, a) + 2 - F(b)**2, [range(-4, 12), range(-300, 301)])
    # linear: 5*y = 2**x + 3 in residue classes
    _check(5*y - 2**x - 3, lambda a, b: 5*F(b) - _power(2, a) - 3, [range(-4, 14), range(-2000, 2000)])
    # squares and cubes of powers: families
    _check(y**2 - 2**x, lambda a, b: F(b)**2 - _power(2, a), [range(-4, 13), range(-80, 81)])
    _check(y**3 - 8**x, lambda a, b: F(b)**3 - _power(8, a), [range(-3, 6), range(-40, 41)])
    # Thue equations: y**3 = 2**x + 1 has no solution, y**3 = 2**x - 1 two
    assert diophantine(y**3 - 2**x - 1) == set()
    _check(y**3 - 2**x + 1, lambda a, b: F(b)**3 - _power(2, a) + 1, [range(-4, 20), range(-70, 71)])
    assert diophantine((2*y + 1)**3 - 3**x - 7) == set()


def test_split_quadratic_form_equal_to_a_power() -> None:
    # z**2 - x**2 = 2**y: z - x and z + x are signed powers of 2 of the same parity
    _check(x**2 + 2**y - z**2, lambda a, b, c: F(a)**2 + _power(2, b) - F(c)**2,
           [range(-20, 21), range(-3, 9), range(-20, 21)])
    _check(x**2 - z**2 - 3**y, lambda a, b, c: F(a)**2 - F(c)**2 - _power(3, b),
           [range(-30, 31), range(-3, 6), range(-30, 31)])
    _check(x*z - 2**n, lambda a, b, c: F(b)*c - _power(2, a), [range(-3, 7), range(-40, 41), range(-40, 41)])
    _check(x**2 + 3*x*z + 2*z**2 - 2**n, lambda a, b, c: F(b)**2 + 3*b*c + 2*F(c)**2 - _power(2, a),
           [range(-3, 8), range(-40, 41), range(-40, 41)])
    # a square form: a line of solutions for every power which is a square
    _check((x + z)**2 - 4**n, lambda a, b, c: F(b + c)**2 - _power(4, a), [range(-3, 6), range(-12, 13), range(-12, 13)])
    _check(2*(x - z)**2 - 2**n, lambda a, b, c: 2*F(b - c)**2 - _power(2, a),
           [range(-3, 8), range(-12, 13), range(-12, 13)])


def test_unsupported_shapes_raise() -> None:
    # a definite form at two primes which split (x**2 + z**2 = 2**n is solved since the
    # solvers round, test_solvers_round_DE.py, and 5**n since the gaps round,
    # test_gaps_DX.py), a base which is not a prime power
    raises(NotImplementedError, lambda: diophantine(x**2 + z**2 - 65**n))
    raises(NotImplementedError, lambda: diophantine(x**2 - z**2 - 6**n))
    assert has_exponential(2**x + y, [x, y])
    assert not has_exponential(x**2 + y, [x, y])
    raises(ValueError, lambda: diop_exponential(x**2 + y, [x, y]))
    # an exponent which is not linear in the unknowns
    raises(TypeError, lambda: diop_exponential(2**(x**2) - y, [x, y]))


def test_split_by_parity() -> None:
    # an unknown which the equation leaves free after the split had the value 0 only, or raised ValueError
    n1, t = Symbol('n1', integer=True), Symbol('t', integer=True, nonnegative=True)
    sign = Integer(-1)**x
    assert diop_exponential(sign + y**2 - 1, [x, y]) == {(2*n1, Integer(0))}
    assert diop_exponential(sign - 1, [x]) == {(2*n1,)}
    assert diop_exponential(sign*y - 3, [x, y]) == {(2*n1, Integer(3)), (2*n1 + 1, Integer(-3))}
    assert diop_exponential(sign + 2**y - z**2 - 1, [x, y, z]) == {
        (2*n1, 2*t, 2**t), (2*n1, 2*t, -2**t), (2*n1 + 1, Integer(1), Integer(0))}
    assert diop_exponential(2**y - z**2, [x, y, z]) == {(n1, 2*t, 2**t), (n1, 2*t, -2**t)}
    # the terms which cancel after the split
    assert diop_exponential(sign*z**2 + 2**y - z**2, [x, y, z]) == {
        (2*n1 + 1, 2*t + 1, 2**t), (2*n1 + 1, 2*t + 1, -2**t)}
    # the unknown of the split in a polynomial too
    assert diop_exponential(Integer(-2)**x - x**2, [x]) == {(Integer(2),), (Integer(4),)}
    # the bounds of a free unknown
    p, m = Symbol('p', integer=True, positive=True), Symbol('n1', integer=True, nonnegative=True)
    assert diop_exponential(Integer(-1)**p + y**2 - 1, [p, y]) == {(2*m + 2, Integer(0))}
    raises(ValueError, lambda: diop_exponential(y**2 - 1, [y]))
