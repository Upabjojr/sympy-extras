"""Diophantine equations: every family is checked by substitution and
against the integer points found by brute force in a box, and the
functions ported from SymPy are compared with SymPy (the oracle) where
SymPy is right."""
from __future__ import annotations

from itertools import permutations, product
from math import isqrt, prod
from typing import Callable, Iterator, Optional

from importlib import import_module

import pytest
import sympy

from sympy_extras.core import Integer, Pow, Rational, Symbol, expand
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.solvers.diophantine import (DiophantineEquation, Solution, classify_diop, cornacchia, diop_DN,
    diop_bf_DN, diop_general_pythagorean, diop_general_sum_of_even_powers, diop_general_sum_of_squares, diop_linear,
    diop_quadratic, diop_solve, diop_ternary_quadratic, diophantine, find_DN, partition, permute_signs,
    power_representation, prime_as_sum_of_two_squares, signed_permutations, square_factor, sum_of_four_squares,
    sum_of_squares, sum_of_three_squares, transformation_to_DN)
from sympy_extras.interop import to_sympy
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly

# the module, not the function of the same name which the package exports
sympy_dio = import_module('sympy.solvers.diophantine.diophantine')
sympy_diophantine = sympy_dio.diophantine

x, y, z, w = [Symbol(name, integer=True) for name in 'xyzw']
t = Symbol('t', integer=True)

Polynomial = Callable[..., int]


def integer(e: Expr) -> int:
    """The integer value of ``e``: the negative powers of the quadratic
    units of the Pell families are their conjugates over their norms."""
    v = expand(e)
    replacements: dict[Basic, Basic] = {}
    for p in v.atoms(Pow):
        if isinstance(p, Pow) and isinstance(p.exp, Integer) and p.exp.p < 0 and p.base.has(Pow):
            roots = [r for r in p.base.atoms(Pow) if isinstance(r, Pow) and r.exp == Rational(1, 2)]
            conjugates: dict[Basic, Basic] = {r: -r for r in roots}
            conjugate = to_expr(p.base.subs(conjugates))
            norm = expand(p.base*conjugate)
            replacements[p] = (conjugate/norm)**(-p.exp.p)
    if replacements:
        v = expand(to_expr(v.subs(replacements)))
    assert isinstance(v, Integer), e
    return v.p


def _polynomial(v: Expr, params: list[Symbol]) -> Optional[list[tuple[tuple[int, ...], int]]]:
    """The terms of a value with integer coefficients, polynomial in the
    parameters; ``None`` for another value."""
    if not params:
        return [((), integer(v))]
    try:
        terms = Poly(v, *params).terms()
    except BasePolynomialError:
        return None
    if not all(isinstance(c, Integer) for _, c in terms):
        return None
    return [(m, c.p) for m, c in terms if isinstance(c, Integer)]


def instances(solution: Solution, size: int, exponential: int = 4) -> Iterator[tuple[int, ...]]:
    """The values of a solution at the integers of ``[-size, size]`` for its
    parameters (``[-exponential, exponential]`` for a family with powers
    of a quadratic unit)."""
    params = sorted(set().union(*[v.free_symbols for v in solution]), key=str)
    polynomials = [_polynomial(v, params) for v in solution]
    if all(p is not None for p in polynomials):
        # integer arithmetic: fast enough for the large boxes
        for combo in product(range(-size, size + 1), repeat=len(params)):
            yield tuple(sum(c*prod(a**e for a, e in zip(combo, m)) for m, c in p or []) for p in polynomials)
        return
    powers = any(v.has(Symbol('t', integer=True)) and 'sqrt' in str(v) for v in solution)
    bound = exponential if powers else size
    for combo in product(range(-bound, bound + 1), repeat=len(params)):
        values = dict(zip(params, [Integer(c) for c in combo]))
        yield tuple(integer(to_expr(v.subs(values))) for v in solution)


def check(f: Polynomial, solutions: set[Solution], box: int, size: int = 60, exponential: int = 4) -> None:
    """Every value of the solutions solves ``f = 0`` and every solution in
    ``[-box, box]**d`` is one of them."""
    dimension = len(next(iter(solutions))) if solutions else 0
    found: set[tuple[int, ...]] = set()
    for s in solutions:
        for v in instances(s, size, exponential):
            assert f(*v) == 0, (s, v)
            found.add(v)
    if dimension:
        brute = {v for v in product(range(-box, box + 1), repeat=dimension) if f(*v) == 0}
        assert brute <= found, sorted(brute - found)[:5]


def sympy_set(solutions: set[Solution]) -> set[tuple[sympy.Basic, ...]]:
    return {tuple(sympy.sympify(to_sympy(v)) for v in s) for s in solutions}


def test_classification() -> None:
    cases: list[tuple[Expr, str]] = [
        (4*x + 6*y - 4, 'linear'), (x**2 - 4, 'univariate'), (x**2 + 3*x*y - y + 1, 'binary_quadratic'),
        (x**2 + y**2 - z**2 + x, 'inhomogeneous_ternary_quadratic'),
        (x**2 + 2*y**2 - 3*z**2, 'homogeneous_ternary_quadratic_normal'),
        (x**2 + x*y - z**2, 'homogeneous_ternary_quadratic'),
        (x**2 + y**2 + z**2 + w**2 + x - 3, 'inhomogeneous_general_quadratic'),
        (x*y + z*w, 'homogeneous_general_quadratic'), (x**2 + y**2 + z**2 + w**2 - 7, 'general_sum_of_squares'),
        (4*x**2 + y**2 + z**2 - w**2, 'general_pythagorean'), (x**3 - 2*y**3 - 1, 'cubic_thue'),
        (x**4 + y**4 + z**4 - 17, 'general_sum_of_even_powers'), (x**4 - x*y**3 + 2*y**4 - 1, 'binary_form')]
    for eq, kind in cases:
        assert classify_diop(eq)[2] == kind, eq
        assert kind == 'binary_form' or sympy_dio.classify_diop(to_sympy(eq))[2] == kind, eq
    assert classify_diop(x + 3*y - 4*z + 5)[1] == {Integer(1): 5, x: 1, y: 3, z: -4}
    assert DiophantineEquation(x**3*y + x + 2).kind is None


def test_linear_as_sympy() -> None:
    # the parametrisation of SymPy's Linear.solve, ported
    for eq in [3*x + 5*y - 7, 2*x + 4*y - 3, x + 10*y + 100*z - 321, 4*x + 3*y - 4*z + 5, 6*x + 10*y + 15*z - 1,
               9*x - 12*y + 21*z + 6*w - 3, 7*x - 7]:
        assert sympy_set(diophantine(eq)) == sympy_diophantine(to_sympy(eq)), eq
    assert diop_linear(2*x + 4*y - 3) is None
    assert diop_linear(2*x - 3*y - 5) == (3*Symbol('t_0', integer=True) - 5, 2*Symbol('t_0', integer=True) - 5)


def test_linear_by_brute_force() -> None:
    check(lambda a, b, c: 6*a + 10*b + 15*c - 1, diophantine(6*x + 10*y + 15*z - 1), 6, size=8)
    check(lambda a, b: 12*a - 18*b - 30, diophantine(12*x - 18*y - 30), 30)


def test_syms_order() -> None:
    # SymPy put the values of a reordering by a cycle in the wrong places:
    # syms=(y, z, x) gave (t_1, 10*t_0 + 321, -t_0 - 10*t_1), x + 10*y + 100*z = 32100 + ...
    for a, b, c in diophantine(x + 10*y + 100*z - 321, syms=(y, z, x)):
        assert expand(c + 10*a + 100*b - 321) == 0
    swapped = diophantine(x**2 - 2*y - 7, syms=(y, x))
    assert all(expand(b**2 - 2*a - 7) == 0 for a, b in swapped)


BINARY_QUADRATICS: list[tuple[int, int, int, int, int, int]] = [
    (0, 1, 0, 2, -3, 1),     # simple hyperbolic: x*y + 2*x - 3*y + 1
    (0, 2, 0, 4, 6, 12),     # D*E = B*F: two lines
    (1, -2, 1, -1, 0, 0),    # parabolic: x**2 - 2*x*y + y**2 - x
    (4, -4, 1, 2, -1, -6),   # parabolic, _c == 0: (2x - y)**2 + (2x - y) - 6
    (1, 0, -1, 0, 0, -3),    # square discriminant, finitely many
    (1, -3, 2, -1, 0, 5),
    (2, -1, -1, 3, 3, 0),    # square discriminant, N = 0: two lines
    (1, 0, -4, 1, -2, 0),
    (1, 0, 1, 0, 0, -25),    # definite
    (3, 2, 5, -4, 1, -30),
    (1, 0, -2, 0, 0, -1),    # Pell
    (1, -4, 1, 0, 0, -1),
    (1, 0, -3, 2, 0, -2),    # Pell with a transformation which is not integral
    (3, 0, -5, 0, 0, -7),
]


def test_binary_quadratic_by_brute_force() -> None:
    for A, B, C, D, E, F in BINARY_QUADRATICS:
        eq = A*x**2 + B*x*y + C*y**2 + D*x + E*y + F
        solutions = diophantine(eq)

        def f(a: int, b: int, A: int = A, B: int = B, C: int = C, D: int = D, E: int = E, F: int = F) -> int:
            return A*a*a + B*a*b + C*b*b + D*a + E*b + F
        check(f, solutions, 40, size=60, exponential=6)


def test_pell_with_a_transformation_which_is_not_integral() -> None:
    # x**2 - x*y - y**2 + y = 1: the transformation to X**2 - 5*Y**2 has
    # denominators 10 and 5; the unit of a family is the first power of the
    # fundamental unit which is 1 modulo 10, which gives 30 families (as SymPy)
    def f(a: int, b: int) -> int:
        return a*a - a*b - b*b + b - 1
    solutions = diophantine(x**2 - x*y - y**2 + y - 1)
    assert len(solutions) == 30
    found: set[tuple[int, ...]] = set()
    for solution in solutions:
        for k in range(-2, 3):
            v = tuple(integer(to_expr(e.subs(t, Integer(k)))) for e in solution)
            assert f(*v) == 0
            found.add(v)
    # the solutions with |y| <= 10**6, by the discriminant in x
    brute: set[tuple[int, ...]] = set()
    for b in range(-10**6, 10**6 + 1):
        d = b*b - 4*(-b*b + b - 1)
        r = isqrt(d) if d >= 0 else -1
        brute.update(((b + s)//2, b) for s in (r, -r) if r >= 0 and r*r == d and (b + s) % 2 == 0)
    assert len(brute) > 20 and brute <= found


def test_binary_quadratic_finite_as_sympy() -> None:
    for eq in [x*y + 2*x - 3*y + 1, x**2 - 3*x*y + 2*y**2 - x + 5, x**2 + y**2 - 25, 3*x**2 + 2*x*y + 5*y**2 - 30,
               x**2 - y**2 - 3, x*y - 6, 2*x**2 + 3*y**2 - 35]:
        assert sympy_set(diop_quadratic(eq)) == sympy_dio.diop_quadratic(to_sympy(eq)), eq


def test_pell() -> None:
    for D in [-7, -1, 2, 3, 5, 6, 7, 13, 29, 61, 109, 986]:
        for N in [-12, -4, -1, 1, 2, 4, 9, 20, 25, 100]:
            ours = {(integer(a), integer(b)) for a, b in diop_DN(D, N)}
            theirs = {(int(a), int(b)) for a, b in sympy_dio.diop_DN(D, N)}
            assert ours == theirs, (D, N)
            for a, b in ours:
                assert a*a - D*b*b == N
    assert diop_DN(4, 0) == [(2*t, t)]
    assert diop_DN(0, 9) == [(3, t)]
    assert [tuple(map(int, s)) for s in diop_bf_DN(13, -4)] == [(3, 1), (-3, 1), (36, 10)]


def test_transformation_to_DN() -> None:
    for eq in [x**2 - 3*x*y - y**2 - 2*y + 1, 5*x**2 + x*y - 5*y**2 - 5*y - 4, 3*x**2 - 5*y**2 - 7 + 2*x]:
        P, Q = transformation_to_DN(eq)
        theirs = sympy_dio.transformation_to_DN(to_sympy(eq))
        assert [[to_sympy(v) for v in row] for row in P] == theirs[0].tolist()
        assert [to_sympy(v) for v in Q] == list(theirs[1])
        assert find_DN(eq) == tuple(int(v) for v in sympy_dio.find_DN(to_sympy(eq)))


def test_cornacchia_and_squares() -> None:
    for a, b, m in [(2, 3, 35), (1, 1, 25), (1, 2, 129), (3, 5, 2389), (1, 7, 2**10 + 1)]:
        assert cornacchia(a, b, m) == {(int(u), int(v)) for u, v in sympy_dio.cornacchia(a, b, m)}
    assert square_factor(24) == 2 and square_factor(-36) == 6
    for p in [5, 13, 1000000009, 2**61 - 1, 1009]:
        assert prime_as_sum_of_two_squares(p) == sympy_dio.prime_as_sum_of_two_squares(p)
    for n in list(range(200)) + [44542, 9634, 10**12 + 39]:
        three = sum_of_three_squares(n)
        assert three == sympy_dio.sum_of_three_squares(n)
        four = sum_of_four_squares(n)
        assert sum(v*v for v in four) == n
    assert list(sum_of_squares(25, 2, zeros=True)) == [(3, 4), (0, 5)]
    assert list(partition(5, 3)) == [(1, 1, 3), (1, 2, 2)]
    assert list(power_representation(1729, 3, 2)) == [(9, 10), (1, 12)]
    assert list(power_representation(-1729, 3, 2)) == [(-9, -10), (-1, -12)]


def test_sum_of_squares_with_permute() -> None:
    eq = x**2 + y**2 + z**2 - 14
    solutions = diophantine(eq, permute=True)
    assert {tuple(int(v) for v in s) for s in solutions} == \
        {v for v in product(range(-4, 5), repeat=3) if v[0]**2 + v[1]**2 + v[2]**2 == 14}
    assert diop_general_sum_of_squares(x**2 + y**2 + z**2 + w**2 - 30, None) == \
        {tuple(Integer(v) for v in s) for s in sympy_dio.diop_general_sum_of_squares(to_sympy(
            x**2 + y**2 + z**2 + w**2 - 30), limit=sympy.oo)}


def test_even_powers_with_zeros() -> None:
    # SymPy leaves out the representations with a zero: x**4 + y**4 = 16 had no solution
    assert diophantine(x**4 + y**4 - 16) == {(Integer(0), Integer(2))}
    assert {tuple(int(v) for v in s) for s in diophantine(x**4 + y**4 - 16, permute=True)} == \
        {(0, 2), (0, -2), (2, 0), (-2, 0)}
    assert diop_general_sum_of_even_powers(x**4 + y**4 + z**4 - 17, None) == {(Integer(0), Integer(1), Integer(2))}


def test_permute_only_the_symmetries() -> None:
    # SymPy changed the sign of x in x**2 + y**2 + x - 6 = 0: (-2, 0), (3, 0) came out
    solutions = {tuple(int(v) for v in s) for s in diophantine(x**2 + y**2 + x - 6, permute=True)}
    assert solutions == {v for v in product(range(-5, 6), repeat=2) if v[0]**2 + v[1]**2 + v[0] - 6 == 0}
    # x*y keeps its sign: (x, y) -> (-x, -y) only
    solutions = {tuple(int(v) for v in s) for s in diophantine(x**2 - x*y + y**2 - 7, permute=True)}
    assert solutions == {v for v in product(range(-5, 6), repeat=2) if v[0]**2 - v[0]*v[1] + v[1]**2 == 7}


def test_ternary_quadratic_is_complete() -> None:
    # SymPy's single family (2*p*q, p**2 - q**2, p**2 + q**2) misses (3, 4, 5)
    for eq, f in [(x**2 + y**2 - z**2, lambda a, b, c: a*a + b*b - c*c),
                  (2*x**2 + y**2 - 2*z**2, lambda a, b, c: 2*a*a + b*b - 2*c*c),
                  (x**2 + x*y - 3*z**2 + y*z, lambda a, b, c: a*a + a*b - 3*c*c + b*c),
                  (x**2 - 5*y**2 + 4*z**2 - x*z, lambda a, b, c: a*a - 5*b*b + 4*c*c - a*c)]:
        check(f, diophantine(eq), 12, size=12)
    assert diophantine(x**2 + y**2 - 3*z**2) == {(0, 0, 0)}
    s = diop_ternary_quadratic(x**2 + 3*y**2 - z**2)
    assert s is not None and s[0]**2 + 3*s[1]**2 - s[2]**2 == 0 and s != (0, 0, 0)


def test_degenerate_ternary_quadratic() -> None:
    # (x + y)**2 = 2*z**2 has the kernel only; SymPy raised TypeError
    check(lambda a, b, c: (a + b)**2 - 2*c*c, diophantine((x + y)**2 - 2*z**2), 10, size=12)
    k = Symbol('k', integer=True)
    assert diophantine((x + y)**2 - 2*z**2) == {(-k, k, 0)}


def test_general_pythagorean() -> None:
    a, b, c, d = [Symbol(name, integer=True) for name in 'abcd']
    family = diop_general_pythagorean(a**2 + b**2 + c**2 - d**2)
    assert to_sympy(family[0]) == sympy_dio.diop_general_pythagorean(to_sympy(a**2 + b**2 + c**2 - d**2))[0]
    # diophantine gives the complete families of the quaternary cone (solvers round, task DQ), not SymPy's
    # (each family solves the equation identically; the completeness is checked in test_solvers_round_DQ.py)
    for eq in [x**2 + 4*y**2 + 9*z**2 - w**2, 4*x**2 + y**2 + z**2 - w**2]:
        for solution in diophantine(eq):
            assert expand(to_expr(eq.subs(dict(zip((w, x, y, z), solution))))) == 0


def test_univariate_and_denominators() -> None:
    assert diophantine(x**3 - 6*x**2 + 11*x - 6) == {(Integer(1),), (Integer(2),), (Integer(3),)}
    assert diophantine(2*x**2 - 3*x - 2) == {(Integer(2),)}
    # the root of the denominator is not a solution
    assert diophantine((x**2 - 1)/(x - 1)) == {(Integer(-1),)}
    assert diophantine(Rational(1, 2)*x + y/3 - 1) == diophantine(3*x + 2*y - 6)


def test_assumptions_on_the_unknowns() -> None:
    p, q = Symbol('p', positive=True, integer=True), Symbol('q', positive=True, integer=True)
    assert diophantine(p**2 + q**2 - 25) == {(Integer(3), Integer(4)), (Integer(4), Integer(3))}
    assert diophantine(p**2 + q**2 - 25, permute=True) == {(Integer(3), Integer(4)), (Integer(4), Integer(3))}


def test_binary_forms_by_thue() -> None:
    # SymPy raises NotImplementedError for cubic_thue
    assert diophantine(x**3 - 2*y**3 - 1) == {(Integer(-1), Integer(-1)), (Integer(1), Integer(0))}
    for eq, f in [(x**3 + y**3 - 9, lambda a, b: a**3 + b**3 - 9),
                  (x**3 - y**3 - 7, lambda a, b: a**3 - b**3 - 7),
                  (x**3 + x*y**2 - 10, lambda a, b: a**3 + a*b*b - 10),
                  (x**4 - 2*y**4 - 14, lambda a, b: a**4 - 2*b**4 - 14),
                  (x**4 - 5*x**2*y**2 + 4*y**4 - 4, lambda a, b: a**4 - 5*a*a*b*b + 4*b**4 - 4),
                  ((x - y)**3 - 8, lambda a, b: (a - b)**3 - 8),
                  (x**3 - 3*x*y**2 - y**3 - 1, lambda a, b: a**3 - 3*a*b*b - b**3 - 1)]:
        check(f, diophantine(eq), 25, size=30)
    assert diophantine(x**3 - 3*x*y**2 - y**3 - 1) == {
        (Integer(a), Integer(b)) for a, b in [(-3, 2), (-1, 1), (0, -1), (1, -3), (1, 0), (2, 1)]}


def test_factors_are_merged() -> None:
    solutions = diophantine((x - y)*(x**2 + y**2 - 2*z**2))
    check(lambda a, b, c: (a - b)*(a*a + b*b - 2*c*c), solutions, 6, size=6)
    assert (Symbol('t_0', integer=True), Symbol('t_0', integer=True), Symbol('n1', integer=True)) in solutions
    # a parameter named as an unknown gets an underscore
    t0 = Symbol('t_0', integer=True)
    (s,) = diophantine(2*t0 + 3*y - 5)
    assert s[0].free_symbols == {Symbol('t_0_', integer=True)}


def test_diop_solve_as_sympy() -> None:
    # SymPy returns a tuple for a linear equation, a set for a quadratic one: here always a set
    for eq in [2*x + 3*y - 5, 4*x + 3*y - 4*z + 5]:
        assert sympy_set(diop_solve(eq)) == {sympy_dio.diop_solve(to_sympy(eq))}
    assert sympy_set(diop_solve(x**2 + y**2 - 5)) == sympy_dio.diop_solve(to_sympy(x**2 + y**2 - 5))


def test_signs_and_permutations() -> None:
    assert list(permute_signs((0, 1, 2))) == [(0, 1, 2), (0, -1, 2), (0, 1, -2), (0, -1, -2)]
    assert sorted(signed_permutations((0, 1))) == [(-1, 0), (0, -1), (0, 1), (1, 0)]


def test_signed_permutations_are_unique() -> None:
    # sympy/sympy#32079 UI5: (1, -1) gave 8 tuples of which 4 distinct, (1, 1) and (-2, 0, 2) repeated
    # tuples too: x and -x give the same sign changes; the oracle is the set of every permutation of every
    # sign change, by brute force
    for t in [(1, -1), (1, 1), (-2, 0, 2), (0, 0), (2, -2, 2), (1, 2, -1, 0), (3,), ()]:
        result = list(signed_permutations(t))
        expected = {p for s in permute_signs(t) for p in permutations(s)}
        assert len(result) == len(set(result)) == len(expected)
        assert set(result) == expected
    assert list(signed_permutations((0, 1))) == [(0, 1), (0, -1), (1, 0), (-1, 0)]


def test_square_D_with_negative_N() -> None:
    # sympy/sympy#32025 BQ3: x**2 - 9*y**2 = -5 has (2, 1); the range of y was empty for a square D and N < 0
    assert diop_DN(9, -5) == [(2, 1)]
    assert diop_bf_DN(9, -5) == [(2, 1)]
    for D in [1, 4, 9, 16, 25]:
        for N in range(-30, 31):
            if N == 0:
                continue
            found = {(int(a), int(b)) for a, b in diop_DN(D, N)}
            assert all(a*a - D*b*b == N for a, b in found)
            brute = {(abs(a), abs(b)) for a in range(-60, 61) for b in range(-60, 61) if a*a - D*b*b == N}
            assert brute == found, (D, N)
    # the cases of the issue which diop_bf_DN hands to diop_DN
    assert [diop_bf_DN(D, N) for D, N in [(-1, 5), (-2, 3), (-3, 4), (4, 5), (-2, -3)]] == \
        [[(2, 1), (1, 2)], [(1, 1)], [(1, 1), (2, 0)], [(3, 1)], []]
    assert diop_bf_DN(0, 4) == [(2, t)]


def test_PQa_with_negative_Q() -> None:
    # sympy/sympy#32025 BQ4: the floor of (P + sqrt(D))/Q for Q < 0 dividing P + isqrt(D)
    from itertools import islice
    from sympy_extras.solvers.diophantine import PQa
    assert [a for _, _, a, _, _, _ in islice(PQa(3, 7, 2), 6)] == [0, 1, 1, 1, 2, 2]
    assert [a for _, _, a, _, _, _ in islice(PQa(0, -1, 2), 6)] == [-2, 1, 1, 2, 2, 2]

    def floor_of(P: int, Q: int, D: int) -> int:
        # the largest a with a <= (P + sqrt(D))/Q, by integer comparisons of a*Q - P with sqrt(D)
        def at_most(a: int) -> bool:
            u = a*Q - P
            return (u <= 0 or u*u <= D) if Q > 0 else (u >= 0 and u*u >= D)
        a = (P + isqrt(D))//Q + 2
        while not at_most(a):
            a -= 1
        return a

    for D in [2, 3, 5, 6, 7, 13, 21, 61]:
        for Q0 in [q for q in range(-9, 10) if q]:
            for P0 in range(-10, 11):
                if (P0*P0 - D) % abs(Q0):
                    continue
                terms = list(islice(PQa(P0, Q0, D), 8))
                for i, (P, Q, a, A, B, G) in enumerate(terms[:-1]):
                    assert a == floor_of(P, Q, D), (D, Q0, P0, i)
                    assert G == Q0*A - P0*B and G*G - D*B*B == (-1)**(i + 1)*terms[i + 1][1]*Q0


def test_transformation_to_DN_without_x_squared() -> None:
    # sympy/sympy#32025 BQ5: ZeroDivisionError without x**2 and for parabolas with a linear term
    from fractions import Fraction
    from sympy_extras.solvers.diophantine import _find_DN, _transformation_to_DN
    assert find_DN(x*y - 3*y**2 + 1) == (1, 12)
    assert transformation_to_DN(x*y + 1) == ([[1, 1], [1, -1]], [0, 0])
    for eq in [x + y**2, x**2 + 2*x*y + y**2 + x]:
        with pytest.raises(ValueError):
            find_DN(eq)
    verified = 0
    for a, b, c, d, e, f in product(range(-2, 3), repeat=6):
        if not (a or b or c):
            continue
        try:
            P, Q = _transformation_to_DN(a, b, c, d, e, f)
            D, N = _find_DN(a, b, c, d, e, f)
        except ValueError:
            assert b*b == 4*a*c
            continue
        (p11, p12), (p21, p22) = P
        k = a*p11**2 + b*p11*p21 + c*p21**2
        assert p11*p22 != p12*p21 and k
        for X, Y in product(range(3), repeat=2):
            u, v = p11*X + p12*Y + Q[0], p21*X + p22*Y + Q[1]
            assert a*u*u + b*u*v + c*v*v + d*u + e*v + f == k*Fraction(X*X - D*Y*Y - N)
        verified += 1
    assert verified == 14300


def test_reducible_ternary_forms() -> None:
    # sympy/sympy#32025 TQ7: SymPy's base solution of x*y + x*z had a free symbol; here diop_solve, which does
    # not factor, gave only the kernel line (0, k, -k) of the pair of planes x = 0, y = -z
    assert diop_ternary_quadratic(x*y + x*z) == (0, 1, -1)
    assert diop_ternary_quadratic(x*y + 2*y*z) == (2, 0, -1)
    assert diop_ternary_quadratic((x + y + z)**2) == (1, -1, 0)
    # TQ4: a primitive base solution
    assert diop_ternary_quadratic(2*x**2 + 3*y**2 - 11*z**2) == (-2, 1, 1)
    for eq, f in [(x*y + x*z, lambda a, b, c: a*b + a*c), (x*y + 2*y*z, lambda a, b, c: a*b + 2*b*c),
                  ((x + y)**2 - z**2, lambda a, b, c: (a + b)**2 - c*c), (2*x*z - y*z, lambda a, b, c: 2*a*c - b*c),
                  ((x + y + z)**2, lambda a, b, c: (a + b + c)**2),
                  ((x - 2*y + 3*z)*(2*x + y - z), lambda a, b, c: (a - 2*b + 3*c)*(2*a + b - c))]:
        check(f, diop_solve(eq), 5, size=10)
        check(f, diophantine(eq), 5, size=10)


def points(solutions: set[Solution]) -> set[tuple[int, ...]]:
    return {tuple(integer(v) for v in s) for s in solutions}


def test_permute_after_factoring() -> None:
    # sympy/sympy#32025 SD3: the symmetries of each factor, not of the unfactored equation only
    quartic = {(a, b) for a, b in product(range(-3, 4), repeat=2) if a**4 + b**4 == 17}
    assert points(diophantine((x**4 + y**4 - 17)**2, permute=True)) == quartic
    assert len(quartic) == 8
    solutions = diophantine(x*(x**4 + y**4 - 17), permute=True)
    assert (Integer(0), Symbol('n1', integer=True)) in solutions
    assert {s for s in solutions if all(isinstance(v, Integer) for v in s)} == {
        (Integer(a), Integer(b)) for a, b in quartic}
    sphere = {v for v in product(range(-3, 4), repeat=3) if sum(c*c for c in v) == 5}
    assert points(diophantine((x**2 + y**2 + z**2 - 5)**2, permute=True)) == sphere
    assert len(points(diophantine((x**2 + y**2 + z**2 - 5)*(x**2 + y**2 + z**2 - 6), permute=True))) == 48
    n1 = Symbol('n1', integer=True)
    assert diophantine((x**4 + y**4 - 17)*(z - 1), permute=True) == \
        {(Integer(a), Integer(b), n1) for a, b in quartic} | {(n1, Symbol('n2', integer=True), Integer(1))}
    for eq, f in [((x**4 + y**4 - 17)*(z - 1), lambda a, b, c: (a**4 + b**4 - 17)*(c - 1)),
                  ((x**2 + y**2 + z**2 - 5)*(x*y - 2), lambda a, b, c: (a*a + b*b + c*c - 5)*(a*b - 2))]:
        check(f, diophantine(eq, permute=True), 3, size=5)


def test_assumptions_choose_the_representative() -> None:
    # sympy/sympy#32025 SD4: the representative (2, 3) of x**4 + y**4 = 97 has an even x; (3, 2) is the solution
    xo, xe = Symbol('x', integer=True, odd=True), Symbol('x', integer=True, even=True)
    xp = Symbol('x', integer=True, positive=True)
    assert diophantine(xo**4 + y**4 - 97) == {(Integer(3), Integer(2))}
    assert points(diophantine(xo**4 + y**4 - 97, permute=True)) == {(3, 2), (3, -2), (-3, 2), (-3, -2)}
    assert diophantine(xe**2 + y**2 + z**2 - 14) == {(Integer(2), Integer(1), Integer(3))}
    assert points(diophantine(xe**2 + y**2 + z**2 - 14, permute=True)) == \
        {v for v in product(range(-4, 5), repeat=3) if sum(c*c for c in v) == 14 and v[0] % 2 == 0}
    assert diophantine(xp**2 + y**2 + z**2 - 4) == {(Integer(2), Integer(0), Integer(0))}
    assert diophantine(xp**2 + y**2 + z**2 - 4, permute=True) == {(Integer(2), Integer(0), Integer(0))}
    # a search, not the 10!*2**10 signed permutations: each of the 12 representatives of 30 gets a positive x0
    unknowns = [Symbol('x%d' % i, integer=True, positive=(i == 0)) for i in range(10)]
    solutions = diophantine(sum((u**2 for u in unknowns), Integer(-30)))
    assert len(solutions) == 12
    assert all(sum(integer(v)**2 for v in s) == 30 and integer(s[0]) > 0 for s in solutions)
    # SD5: the images keep the assumptions
    xn = Symbol('x', integer=True, nonpositive=True)
    assert points(diophantine(xp**2 + y**2 - 25, permute=True)) == {(3, 4), (3, -4), (4, 3), (4, -3), (5, 0)}
    assert points(diophantine(xn**4 + y**4 - 17, permute=True)) == {(-1, 2), (-1, -2), (-2, 1), (-2, -1)}
    assert points(diophantine(xp*y - 6, permute=True)) == {(1, 6), (2, 3), (3, 2), (6, 1)}
    assert len(diophantine(xp**2 + y**2 + z**2 - 14, permute=True)) == 24


def test_assumptions_on_projective_families() -> None:
    # sympy/sympy#32025 TQ2: the cone families have a free factor k, so a sign assumption keeps them
    xp, yp, zp = [Symbol(name, integer=True, positive=True) for name in 'xyz']
    found = {v for s in diophantine(xp**2 + xp*yp - zp**2) for v in instances(s, 10)}
    assert all(a*a + a*b - c*c == 0 for a, b, c in found)
    positive = {(a, b, c) for a, b, c in product(range(1, 11), repeat=3) if a*a + a*b == c*c}
    assert (1, 3, 2) in positive and positive <= found
    # SymPy's general Pythagorean family had no such factor: with d < 0 the family d = m1**2 + m2**2 + m3**2 was
    # dropped and (1, 2, 2, -3) lost; the quaternary cone families (solvers round, task DQ) have a free sign
    a, b, c = [Symbol(name, integer=True) for name in 'abc']
    dn = Symbol('d', integer=True, negative=True)
    families = diophantine(a**2 + b**2 + c**2 - dn**2)
    assert any((1, 2, 2, -3) in set(instances(family, 3)) for family in families)
    for family in families:
        for v in instances(family, 2):
            assert v[0]**2 + v[1]**2 + v[2]**2 == v[3]**2


def test_parameters_avoid_every_unknown() -> None:
    # sympy/sympy#32025 SD1: our names were already avoided in a factor, but only those of the factor's own
    # unknowns: in (q - 1)*(a**2 + b**2 - p**2) the cone parameter q was the unknown q
    a, b, p, q = [Symbol(name, integer=True) for name in 'abpq']
    for eq in [(q - 1)*(a**2 + b**2 - p**2), a**2 + b**2 - p**2, p**2 + q**2 - a**2, a*b - p**2]:
        unknowns = eq.free_symbols
        solutions = diophantine(eq)
        assert solutions
        for s in solutions:
            for v in s:
                assert not v.free_symbols & unknowns, (eq, s)
    check(lambda a_, b_, p_, q_: (q_ - 1)*(a_*a_ + b_*b_ - p_*p_), diophantine((q - 1)*(a**2 + b**2 - p**2)), 3,
          size=5)
    t0, n1, n2 = Symbol('t_0', integer=True), Symbol('n1', integer=True), Symbol('n2', integer=True)
    tt = Symbol('t', integer=True)
    for s in diophantine((tt + t0)*(n1 - n2)):
        assert not {v for value in s for v in value.free_symbols} & {tt, t0, n1, n2}, s


def test_trivial_factor_and_identities() -> None:
    # sympy/sympy#32025 SD2: (0, 0, 0) of x**2 + y**2 + z**2 = 0 is kept in a product
    n1 = Symbol('n1', integer=True)
    assert (n1, Integer(0), Integer(0), Integer(0)) in diophantine((x**2 + y**2 + z**2)*(w - 1))
    assert (Integer(0),)*3 in diophantine((x**2 + y**2 + z**2)*(x**2 + y**2 + z**2 - 1))
    assert (Integer(0),)*3 in diophantine((x**2 + y**2 - 3*z**2)*(x*y - 2))
    assert diophantine((w**2 + 2*y**2 - 7)*(x**2 + x*y + 5*y**2 + 2*z**2)) == {(n1, Integer(0), Integer(0), Integer(0))}
    # SD7: x**6 + y**6 = (x**2 + y**2)*(x**4 - x**2*y**2 + y**4)
    assert diophantine(x**6 + y**6) == {(Integer(0), Integer(0))}
    assert diophantine(x**10 + y**10) == {(Integer(0), Integer(0))}
    # SD8: an equation without unknowns has no solution tuples; a Boolean or an inequality is no equation
    from sympy_extras.core import Eq, Gt, eq as equality
    assert diophantine(Eq(x, y)) == {(Symbol('t_0', integer=True),)*2}
    assert diophantine(Eq(x, x)) == set() and diophantine(Eq(2*x, x + x)) == set()
    # a Boolean is not accepted by the signature: called untyped to check the run-time error
    untyped: Callable[..., object] = diophantine
    for bad in [equality(x, x), equality(x + 1, x), Gt(x, 0)]:
        with pytest.raises(TypeError):
            untyped(bad)
