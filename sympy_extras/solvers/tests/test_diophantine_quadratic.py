"""Quadratic Diophantine equations in three or more unknowns (task DA):
every family is checked by substitution and against the integer points
found by brute force in a box; the empty answers against the residues
modulo the obstruction. Each equation solved here raised
``NotImplementedError`` before (or, for the large anisotropic cone, after a
search which could not decide)."""
from __future__ import annotations

import random
from itertools import product
from math import prod
from typing import Callable, Iterator, Optional

import pytest

from sympy_extras.core import Integer, Pow, Rational, Symbol, expand
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly
from sympy_extras.solvers.diophantine import DiophantineEquation, Solution, diophantine
from sympy_extras.solvers.diophantine_quadratic import (integer_points, local_obstruction, quadratic_point,
                                                        rational_parametrization, solve_quadratic)

x, y, z, w = [Symbol(name, integer=True) for name in 'xyzw']
t = Symbol('t', integer=True)

Polynomial = Callable[..., int]


def integer(e: Expr) -> int:
    """The integer value of ``e``, a Pell family at an integer."""
    v = _integral(e)
    assert isinstance(v, Integer), e
    return v.p


def _integral(e: Expr) -> Expr:
    """``e`` expanded, the negative powers of the quadratic units of the
    Pell families written as their conjugates over their norms."""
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
    return v


def _polynomial(v: Expr, params: list[Symbol]) -> Optional[list[tuple[tuple[int, ...], int]]]:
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
    parameters (``[-exponential, exponential]`` for a Pell family)."""
    params = sorted(set().union(*[v.free_symbols for v in solution]), key=str)
    polynomials = [_polynomial(v, params) for v in solution]
    if all(p is not None for p in polynomials):
        for combo in product(range(-size, size + 1), repeat=len(params)):
            yield tuple(sum(c*prod(a**e for a, e in zip(combo, m)) for m, c in p or []) for p in polynomials)
        return
    # a Pell family (powers of a unit in t), polynomial in the other parameters
    others = [s for s in params if s != t]
    for k in range(-exponential, exponential + 1):
        at_k = [_polynomial(_integral(to_expr(v.subs({t: Integer(k)}))), others) for v in solution]
        assert all(q is not None for q in at_k), (solution, k)
        for combo in product(range(-size, size + 1), repeat=len(others)):
            yield tuple(sum(c*prod(a**e for a, e in zip(combo, m)) for m, c in q or []) for q in at_k)


def check(f: Polynomial, solutions: set[Solution], dimension: int, box: int, size: int, exponential: int = 4) -> None:
    """Every value of the solutions solves ``f = 0`` and every solution in
    ``[-box, box]**dimension`` is one of them."""
    found: set[tuple[int, ...]] = set()
    for s in solutions:
        assert len(s) == dimension
        for v in instances(s, size, exponential):
            assert f(*v) == 0, (s, v)
            found.add(v)
    brute = {v for v in product(range(-box, box + 1), repeat=dimension) if f(*v) == 0}
    assert brute <= found, sorted(brute - found)[:5]


def test_task_examples() -> None:
    # x**2 + y**2 + z**2 + x = 7: (2*x + 1)**2 + 4*y**2 + 4*z**2 = 29, an ellipsoid (24 points)
    solutions = diophantine(x**2 + y**2 + z**2 + x - 7)
    brute = {v for v in product(range(-4, 4), repeat=3) if v[0]**2 + v[1]**2 + v[2]**2 + v[0] == 7}
    assert {tuple(integer(e) for e in s) for s in solutions} == brute and len(brute) == 24
    # only (0, 0, 0): x**2 + y**2 - 3*z**2 is anisotropic at 2 and 3
    assert diophantine(x**2 + y**2 - 3*z**2) == {(0, 0, 0)}
    # infinitely many solutions, which are not polynomial families: no partial answer
    for eq in [x*y + y*z + z*x - 1, 2*x**2 - 3*y**2 + 5*z**2 + x*y - 7]:
        with pytest.raises(NotImplementedError):
            diophantine(eq)
    # ... but the solutions in a box and one solution
    assert integer_points(x*y + y*z + z*x - 1, 6) == \
        {v for v in product(range(-6, 7), repeat=3) if v[0]*v[1] + v[1]*v[2] + v[2]*v[0] == 1}
    point = quadratic_point(2*x**2 - 3*y**2 + 5*z**2 + x*y - 7)
    assert point is not None and 2*point[0]**2 - 3*point[1]**2 + 5*point[2]**2 + point[0]*point[1] == 7


def test_definite_quadrics_by_brute_force() -> None:
    cases: list[tuple[Expr, Polynomial, int]] = [
        (x**2 + y**2 + z**2 + x - 7, lambda a, b, c: a*a + b*b + c*c + a - 7, 3),
        (2*x**2 + 3*y**2 + 5*z**2 + x*y - y*z + 4*x - 3*z - 40, lambda a, b, c: 2*a*a + 3*b*b + 5*c*c + a*b - b*c + 4*a - 3*c - 40, 3),
        (-x**2 - y**2 - z**2 - x*y + 2*z + 11, lambda a, b, c: -a*a - b*b - c*c - a*b + 2*c + 11, 3),
        (x**2 + y**2 + z**2 + w**2 + x*y - 10, lambda a, b, c, d: a*a + b*b + c*c + d*d + b*c - 10, 4),
        (w**2 + x**2 + x + y**2 + z**2 - 3, lambda a, b, c, d: a*a + b*b + b + c*c + d*d - 3, 4),
    ]
    for eq, f, n in cases:
        solutions = diophantine(eq)
        assert all(all(isinstance(v, Integer) for v in s) for s in solutions)
        values = {tuple(integer(v) for v in s) for s in solutions}
        assert all(f(*v) == 0 for v in values)
        brute = {v for v in product(range(-8, 9), repeat=n) if f(*v) == 0}
        assert values == brute, eq
    # no point: the minimum of the form is above 0
    assert diophantine(x**2 + y**2 + z**2 + x*y + 1) == set()
    assert diophantine(x**2 + y**2 + z**2 + x*y + y*z + x*z + w**2 + w) == {(0, 0, 0, 0), (-1, 0, 0, 0)}


def test_linear_direction_families() -> None:
    # one unknown appears only linearly: w1 = -G(y)/g with y in the classes modulo g
    cases: list[tuple[Expr, Polynomial, int, int]] = [
        (x**2 + y**2 + z - 7, lambda a, b, c: a*a + b*b + c - 7, 3, 6),
        (x**2 + y**2 + 2*z - 7, lambda a, b, c: a*a + b*b + 2*c - 7, 3, 6),
        (x**2 + 3*y**2 + 5*z - 1, lambda a, b, c: a*a + 3*b*b + 5*c - 1, 3, 6),
        (x*y + 2*z + 1, lambda a, b, c: a*b + 2*c + 1, 3, 6),
        (x**2 - x*y + 3*x + 6*z - 4*y + 2, lambda a, b, c: a*a - a*b + 3*a + 6*c - 4*b + 2, 3, 4),
        (x**2 + y**2 - z**2 + 2*w + 1, lambda a, b, c, d: b*b + c*c - d*d + 2*a + 1, 4, 3),
        (x**2 - 2*y**2 + 3*z + 6*w - 5, lambda a, b, c, d: b*b - 2*c*c + 3*d + 6*a - 5, 4, 3),
    ]
    for eq, f, n, box in cases:
        solutions = diophantine(eq)
        assert solutions
        check(f, solutions, n, box, size=box + 1)
    # (x + y)**2 = 5 - 3*z: no square is 2 modulo 3
    assert diophantine(x**2 + 2*x*y + y**2 + 3*z - 5) == set()


def test_reduction_to_fewer_unknowns() -> None:
    # the kernel of the form is free when b is orthogonal to it
    cases: list[tuple[Expr, Polynomial, int, int, int]] = [
        ((x + w)**2 + y**2 + z**2 - 14, lambda a, b, c, d: (b + a)**2 + c*c + d*d - 14, 4, 4, 5),
        ((x + y)**2 + z**2 - 25, lambda a, b, c: (a + b)**2 + c*c - 25, 3, 8, 9),
        ((x + 2*y)**2 - 2*z**2 - 7, lambda a, b, c: (a + 2*b)**2 - 2*c*c - 7, 3, 5, 6),
        ((x - y)**2 + 3*(x - y)*z - z**2 + 1, lambda a, b, c: (a - b)**2 + 3*(a - b)*c - c*c + 1, 3, 5, 6),
    ]
    for eq, f, n, box, size in cases:
        solutions = diophantine(eq)
        check(f, solutions, n, box, size=size, exponential=5)


def test_cones_with_a_rational_vertex() -> None:
    # x*(x - 1) + y**2 = z*(z - 1): the cone (2x - 1)**2 + (2y)**2 = (2z - 1)**2 with the vertex (1/2, 0, 1/2)
    f: Polynomial = lambda a, b, c: a*a - a + b*b - c*c + c
    solutions = diophantine(x**2 - x + y**2 - z**2 + z)
    check(f, solutions, 3, 5, size=8)
    # an integral vertex: (x - 1)**2 + (y + 2)**2 = 2*(z - 3)**2
    g: Polynomial = lambda a, b, c: (a - 1)**2 + (b + 2)**2 - 2*(c - 3)**2
    check(g, diophantine(expand((x - 1)**2 + (y + 2)**2 - 2*(z - 3)**2)), 3, 6, size=8)
    # (2x + 1)**2 = 4*(y**2 + z**2): odd and even, no point (the vertex (-1/2, 0, 0) is not integral)
    assert diophantine(4*x**2 + 4*x + 1 - 4*y**2 - 4*z**2) == set()
    # an anisotropic cone: its vertex only
    assert diophantine(expand((x - 1)**2 + (y - 2)**2 - 3*(z + 1)**2)) == {(1, 2, -1)}


def test_proofs_of_no_solution() -> None:
    # no rational solution: <1, 1, -3, -3> is anisotropic (Hasse–Minkowski)
    assert diophantine(x**2 + y**2 - 3*z**2 - 3) == set()
    # rational solutions, but none 2-adically integral: x**2 = 2 modulo 4
    assert diophantine(x**2 - 4*y**2 - 4*z**2 - 2) == set()
    # equations of no type: an obstruction modulo 9 (cubes), modulo 16 (fourth powers)
    assert diophantine(x**3 + y**3 + z**3 - 4) == set()
    assert diophantine(x**4 + y**4 + z**4 + w**4 + 16*x*y*z*w - 118) == set()
    cases: list[tuple[Expr, Polynomial, int]] = [
        (x**3 + y**3 + z**3 - 4, lambda a, b, c: a**3 + b**3 + c**3 - 4, 3),
        (x**2 + y**2 + z**2 - 7, lambda a, b, c: a*a + b*b + c*c - 7, 3),
        (x**2 - 4*y**2 - 4*z**2 - 2, lambda a, b, c: a*a - 4*b*b - 4*c*c - 2, 3),
        (x**2 - 2*y**2 - 5, lambda a, b: a*a - 2*b*b - 5, 2)]
    for eq, f, n in cases:
        m = local_obstruction(eq)
        assert m is not None
        # no solution modulo m, by brute force over the residues
        assert not any(f(*v) % m == 0 for v in product(range(m), repeat=n)), eq


def test_local_obstruction_against_residues() -> None:
    rng = random.Random(11)
    symbols = [x, y, z]
    found = 0
    for _ in range(80):
        terms = [(rng.randint(-6, 6), tuple(rng.randint(0, 3) for _ in range(3))) for _ in range(4)]
        constant = rng.randint(-20, 20)
        eq = to_expr(sum((c*prod(s**e for s, e in zip(symbols, m)) for c, m in terms), Integer(constant)))
        if not eq.free_symbols or len(eq.free_symbols) < 3:
            continue
        equation = DiophantineEquation(eq, symbols)

        def f(*v: int, equation: DiophantineEquation = equation) -> int:
            return sum(c*prod(a**e for a, e in zip(v, m)) for m, c in equation.coefficients.items())

        m = local_obstruction(equation)
        if m is None:
            continue
        found += 1
        if m <= 30:
            assert not any(f(*v) % m == 0 for v in product(range(m), repeat=3)), eq
    assert found > 0


def test_integer_points_by_brute_force() -> None:
    rng = random.Random(12)
    for _ in range(25):
        c = [rng.randint(-3, 3) for _ in range(10)]
        eq = to_expr(c[0]*x**2 + c[1]*y**2 + c[2]*z**2 + c[3]*x*y + c[4]*x*z + c[5]*y*z + c[6]*x + c[7]*y + c[8]*z
                     + c[9])
        if DiophantineEquation(eq, [x, y, z]).total_degree != 2:
            continue

        def f(a: int, b: int, d: int, c: list[int] = c) -> int:
            return (c[0]*a*a + c[1]*b*b + c[2]*d*d + c[3]*a*b + c[4]*a*d + c[5]*b*d + c[6]*a + c[7]*b + c[8]*d
                    + c[9])

        assert integer_points(DiophantineEquation(eq, [x, y, z]), 5) == \
            {v for v in product(range(-5, 6), repeat=3) if f(v[0], v[1], v[2]) == 0}


def test_random_quadrics_by_brute_force() -> None:
    # every answer is checked: the families against the box, the empty sets against the box too
    rng = random.Random(13)
    solved = 0
    for _ in range(60):
        c = [rng.randint(-3, 3) for _ in range(10)]
        eq = to_expr(c[0]*x**2 + c[1]*y**2 + c[2]*z**2 + c[3]*x*y + c[4]*x*z + c[5]*y*z + c[6]*x + c[7]*y + c[8]*z
                     + c[9])
        equation = DiophantineEquation(eq, [x, y, z])
        if equation.total_degree != 2 or len(eq.free_symbols) < 3:
            continue

        def f(a: int, b: int, d: int, c: list[int] = c) -> int:
            return (c[0]*a*a + c[1]*b*b + c[2]*d*d + c[3]*a*b + c[4]*a*d + c[5]*b*d + c[6]*a + c[7]*b + c[8]*d
                    + c[9])

        try:
            solutions = solve_quadratic(equation, t)
        except NotImplementedError:
            continue
        solved += 1
        check(f, solutions, 3, 5, size=6, exponential=4)
    assert solved >= 10


def test_large_anisotropic_cone() -> None:
    # Holzer's search is too long for these coefficients (cone_point gives up): the Hilbert symbol at 3 decides
    assert diophantine(1000003*x**2 + 1000117*y**2 - 3*z**2) == {(0, 0, 0)}


def test_rational_parametrization() -> None:
    rng = random.Random(14)
    for eq, point in [(x*y + y*z + z*x - 1, (1, 1, 0)), (2*x**2 - 3*y**2 + 5*z**2 + x*y - 7, (1, 0, 1)),
                      (x**2 + y**2 - z**2 - w**2 - 1, (0, 1, 0, 0))]:
        symbols = sorted(eq.free_symbols, key=str)
        X = rational_parametrization(eq, point)
        d = [Symbol('d_%d' % i) for i in range(len(symbols))]
        for _ in range(10):
            values = {s: Rational(rng.randint(-9, 9), rng.randint(1, 5)) for s in d}
            try:
                X_d = [to_expr(v.subs(values)) for v in X]
            except ZeroDivisionError:
                continue
            if any(not isinstance(v, Rational) for v in X_d):
                continue
            assert to_expr(eq.subs(dict(zip(symbols, X_d)))) == 0
    with pytest.raises(ValueError):
        rational_parametrization(x*y + y*z + z*x - 1, (1, 1, 1))



def _on_quadric(eq: Expr, unknowns: list[Symbol], X: tuple[Expr, ...], parameters: list[Symbol],
                seed: int) -> None:
    """The parametrisation substituted at random rational parameters is a
    zero of ``eq``."""
    rng = random.Random(seed)
    checked = 0
    for _ in range(20):
        values = {s: Rational(rng.randint(-9, 9), rng.randint(1, 5)) for s in parameters}
        try:
            point = [to_expr(v.subs(values)) for v in X]
        except ZeroDivisionError:
            continue
        if any(not isinstance(v, Rational) for v in point):
            continue
        assert to_expr(eq.subs(dict(zip(unknowns, point)))) == 0
        checked += 1
    assert checked >= 10


def test_rational_parametrization_sympy_32050() -> None:
    # sympy/sympy#32050 VI1: the sphere of radius 3 and a hyperboloid, from a rational point
    a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
    spheres: list[tuple[Expr, tuple[int, ...]]] = [(a**2 + b**2 + c**2 - 9, (1, 2, 2)),
                                                   (a**2 + b**2 - c**2 - 1, (1, 0, 0))]
    for eq, point in spheres:
        X = rational_parametrization(eq, point)
        _on_quadric(eq, [a, b, c], X, [Symbol('d_%d' % i) for i in range(3)], 1)
    # VI3: the unknowns d_0, d_1 were also the default parameters
    d0, d1 = Symbol('d_0'), Symbol('d_1')
    X = rational_parametrization(d0**2 + 2*d1**2 - 4, (2, 0))
    assert X[0].free_symbols == {Symbol('d_0_'), Symbol('d_1_')}
    _on_quadric(d0**2 + 2*d1**2 - 4, [d0, d1], X, [Symbol('d_0_'), Symbol('d_1_')], 2)
    # VI3: real parameters named r, s, t give a surface (three independent parameters)
    r, s, t_ = (Symbol(n, real=True) for n in 'rst')
    X = rational_parametrization(a**2 + b**2 + c**2 - 4, (2, 0, 0), parameters=(r, s, t_))
    assert X[1].free_symbols == {r, s, t_}
    _on_quadric(a**2 + b**2 + c**2 - 4, [a, b, c], X, [r, s, t_], 3)
    with pytest.raises(ValueError):
        rational_parametrization(a**2 + b**2 - 4, (2, 0), parameters=(r,))
    # VI14: reducible conics from a regular point: the other line
    X = rational_parametrization(a**2 - b**2, (1, 1))
    assert to_expr(X[0] + X[1]).cancel() == 0
    X = rational_parametrization(a*b, (1, 0))
    assert X[0] == 0
    # VI14: from a singular point the formula was the constant point
    singular: list[tuple[Expr, tuple[int, ...]]] = [(a**2 - b**2, (0, 0)), ((a - b)**2, (1, 1)),
                                                    (a**2 + b**2 - c**2, (0, 0, 0)),
                                                    ((a + 2)*(3*a - b - 6), (-2, -12))]
    for eq, point in singular:
        with pytest.raises(ValueError, match='singular point'):
            rational_parametrization(eq, point)


def test_quadratic_point() -> None:
    assert quadratic_point(x**2 + y**2 + z**2 - 7) is None
    assert quadratic_point(x**2 + y**2 - 3*z**2 - 3) is None
    p = quadratic_point(x*y + y*z + z*x - 1)
    assert p is not None and p[0]*p[1] + p[1]*p[2] + p[2]*p[0] == 1
    p = quadratic_point(x**2 + y**2 + z - 7)
    assert p is not None and p[0]**2 + p[1]**2 + p[2] == 7
