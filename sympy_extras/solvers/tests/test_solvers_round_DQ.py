"""Solvers round, task DQ: quadratic Diophantine equations.

Every family is checked by substitution (the equation expands to 0) and
against the integer points found by brute force in a box (each of them is
a value of a family at small parameters). Each test fails on the code
before the round: the equations raised ``NotImplementedError`` or, for
``x**2 + y**2 + z**2 = w**2``, returned SymPy's family, which misses
``(1, 2, 2, 3)`` and every solution with ``w < 0``."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from typing import Callable

import pytest

from sympy_extras.core import Integer, Symbol, expand
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.polys.polytools import Poly
from sympy_extras.solvers.diophantine import Solution, diop_general_pythagorean, diop_solve, diophantine

w, x, y, z = [Symbol(name, integer=True) for name in 'wxyz']

Polynomial = Callable[..., int]
#: the terms of a polynomial family: (coefficient, exponents of the parameters)
Terms = list[tuple[int, tuple[int, ...]]]


def _terms(value: Expr, parameters: list[Symbol]) -> Terms:
    if not parameters:
        assert isinstance(value, Integer), value
        return [(value.p, ())]
    result: Terms = []
    for monomial, c in Poly(value, *parameters).terms():
        assert isinstance(c, Integer), (value, c)
        result.append((c.p, tuple(monomial)))
    return result


def _evaluate(terms: Terms, point: tuple[int, ...]) -> int:
    total = 0
    for c, m in terms:
        term = c
        for v, e in zip(point, m):
            if e:
                term *= v**e
        total += term
    return total


def values(solution: Solution, size: int) -> set[tuple[int, ...]]:
    """The values of a polynomial family at the integers of ``[-size,
    size]`` for its parameters."""
    parameters = sorted({s for v in solution for s in v.free_symbols if isinstance(s, Symbol)}, key=str)
    polynomials = [_terms(v, parameters) for v in solution]
    return {tuple(_evaluate(p, point) for p in polynomials)
            for point in product(range(-size, size + 1), repeat=len(parameters))}


def _on_a_line(point: tuple[int, ...], solution: Solution, size: int) -> bool:
    """Whether the point is a value of a family which is affine in its
    first two parameters (``p, q`` of a product of two pairs): the others
    in ``[-size, size]``, those two solved for exactly."""
    parameters = sorted({s for v in solution for s in v.free_symbols if isinstance(s, Symbol)}, key=str)
    if len(parameters) < 2 or any(Poly(v, *parameters[:2]).total_degree() > 1 for v in solution if v.free_symbols):
        return False
    polynomials = [_terms(v, parameters) for v in solution]
    for rest in product(range(-size, size + 1), repeat=len(parameters) - 2):
        c0 = [_evaluate(f, (0, 0) + rest) for f in polynomials]
        cp = [_evaluate(f, (1, 0) + rest) - a for f, a in zip(polynomials, c0)]
        cq = [_evaluate(f, (0, 1) + rest) - a for f, a in zip(polynomials, c0)]
        rhs = [v - a for v, a in zip(point, c0)]
        for i in range(len(point)):
            for j in range(i + 1, len(point)):
                det = cp[i]*cq[j] - cp[j]*cq[i]
                if det:
                    P = Fraction(rhs[i]*cq[j] - rhs[j]*cq[i], det)
                    Q = Fraction(cp[i]*rhs[j] - cp[j]*rhs[i], det)
                    if P.denominator == Q.denominator == 1 and \
                            all(a*P + b*Q == r for a, b, r in zip(cp, cq, rhs)):
                        return True
                    break
            else:
                continue
            break
    return False


def check(equation: Expr, f: Polynomial, solutions: set[Solution], dimension: int, box: int, size: int) -> None:
    """Every family solves the equation identically and every solution in
    ``[-box, box]**dimension`` is a value of one of them (at parameters in
    ``[-size, size]``, or with the first two solved for)."""
    unknowns = sorted(equation.free_symbols, key=str)
    found: set[tuple[int, ...]] = set()
    for s in solutions:
        assert len(s) == dimension
        rule: dict[Basic, Basic] = dict(zip(unknowns, s))
        assert expand(to_expr(equation.subs(rule))) == 0, s
        found |= values(s, size)
    brute = {v for v in product(range(-box, box + 1), repeat=dimension) if f(*v) == 0}
    missing = [v for v in sorted(brute - found) if not any(_on_a_line(v, s, 8*size) for s in solutions)]
    assert not missing, missing[:5]


def test_pythagorean_quadruples_are_complete() -> None:
    # was SymPy's family (t1**2 + t2**2 + t3**2, ...), which misses (w, x, y, z) = (3, 1, 2, 2) (x odd) and w < 0
    equation = x**2 + y**2 + z**2 - w**2
    solutions = diophantine(equation)
    check(equation, lambda d, a, b, c: a*a + b*b + c*c - d*d, solutions, 4, 4, 3)
    found = set().union(*[values(s, 3) for s in solutions])
    assert {(3, 1, 2, 2), (-3, 1, 2, 2), (3, 2, 1, 2), (3, 2, 2, 1), (-9, 1, 4, 8)} <= found
    # the classical families: k*(p**2 + q**2 + r**2 + s**2, p**2 + q**2 - r**2 - s**2, 2*(p*r - q*s), 2*(p*s + q*r))
    # with the coordinates exchanged, as k and the parities of p, q, r, s decide
    assert len(solutions) <= 3


@pytest.mark.parametrize('equation, f, box, size', [
    (x*y - z*w, lambda d, a, b, c: a*b - c*d, 3, 4),
    (x**2 + y**2 - z**2 - w**2, lambda d, a, b, c: a*a + b*b - c*c - d*d, 3, 6),
    (x**2 - 2*y**2 - z**2 + 2*w**2, lambda d, a, b, c: a*a - 2*b*b - c*c + 2*d*d, 3, 5),
    (3*w**2 - 3*w*y - 3*x*z + y*z, lambda d, a, b, c: 3*d*d - 3*d*b - 3*a*c + b*c, 2, 4),
    (2*x**2 + 2*y**2 - 2*z**2 - 2*w**2, lambda d, a, b, c: 2*(a*a + b*b - c*c - d*d), 3, 6),
])
def test_split_quaternary_cones(equation: Expr, f: Polynomial, box: int, size: int) -> None:
    # quaternary forms of square discriminant (H + H over Q): x*y = z*w and its images; NotImplementedError before
    solutions = diophantine(equation)
    check(equation, f, solutions, 4, box, size)


def test_xy_equals_zw_is_one_family() -> None:
    p, q, r, s = [Symbol(name, integer=True) for name in 'pqrs']
    # (w, x, y, z) = (p*r, p*s, q*r, q*s) up to the names: every rank-one 2x2 matrix is a column times a row
    (family,) = diophantine(x*y - z*w)
    assert sorted(len(v.free_symbols) for v in family) == [2, 2, 2, 2]


@pytest.mark.parametrize('equation, f, box, size', [
    (x**2 + y**2 + z**2 - 2*w**2, lambda d, a, b, c: a*a + b*b + c*c - 2*d*d, 3, 3),
    (x**2 + x*y + y**2 + z**2 - w**2, lambda d, a, b, c: a*a + a*b + b*b + c*c - d*d, 3, 3),
    (x**2 + 2*y**2 + z**2 - w**2, lambda d, a, b, c: a*a + 2*b*b + c*c - d*d, 3, 3),
    (x**2 + y**2 + 4*z**2 - w**2, lambda d, a, b, c: a*a + b*b + 4*c*c - d*d, 3, 3),
])
def test_quaternary_cones_with_a_norm_form(equation: Expr, f: Polynomial, box: int, size: int) -> None:
    # nonsquare discriminant: Q = H + R with R binary of class number 1; NotImplementedError before (or, for the
    # general Pythagorean x**2 + y**2 + 4*z**2 = w**2, SymPy's incomplete family)
    solutions = diophantine(equation)
    check(equation, f, solutions, 4, box, size)


def test_shifted_quaternary_cones() -> None:
    # vertices (-1, 0, -1, 0) and (-1/2, -1/2, -1/2, -1/2): NotImplementedError before
    for equation, f in [
            (x**2 + y**2 - z**2 - w**2 + 2*x - 2*z, lambda d, a, b, c: a*a + b*b - c*c - d*d + 2*a - 2*c),
            (x**2 + x + y**2 + y - z**2 - z - w**2 - w, lambda d, a, b, c: a*a + a + b*b + b - c*c - c - d*d - d)]:
        check(equation, f, diophantine(equation), 4, 3, 5)


@pytest.mark.parametrize('equation, f', [
    # the binary form left by a hyperbolic plane has a discriminant of class number 2 or 4
    (x**2 + y**2 + z**2 - 5*w**2, lambda d, a, b, c: a*a + b*b + c*c - 5*d*d),
    (x**2 + y**2 + 2*z**2 - 5*w**2, lambda d, a, b, c: a*a + b*b + 2*c*c - 5*d*d),
    (x**2 - w*x - 2*w*y - 2*w**2 - 2*y**2 - 3*z**2, lambda d, a, b, c: a*a - d*a - 2*d*b - 2*d*d - 2*b*b - 3*c*c),
    # shifted to the vertex (-1, 0, 0, 0)
    (x**2 + 2*x + 1 + y**2 + 5*z**2 - w**2, lambda d, a, b, c: (a + 1)**2 + b*b + 5*c*c - d*d),
])
def test_quaternary_cones_of_class_number_above_one(equation: Expr, f: Polynomial) -> None:
    check(equation, f, diophantine(equation), 4, 2, 3)


def test_anisotropic_quaternary_cone() -> None:
    assert diophantine(x**2 + y**2 + z**2 - 7*w**2) == {(Integer(0),)*4}


def test_general_pythagorean_in_five_unknowns_is_refused() -> None:
    # SymPy's family covers the solutions up to a rational factor only: diophantine no longer returns it as the
    # solutions; diop_general_pythagorean still gives it
    v = Symbol('v', integer=True)
    equation = w**2 + x**2 + y**2 + z**2 - v**2
    with pytest.raises(NotImplementedError):
        diophantine(equation)
    with pytest.raises(NotImplementedError):
        diop_solve(equation)
    family = diop_general_pythagorean(equation)
    rule: dict[Basic, Basic] = dict(zip(sorted(equation.free_symbols, key=str), family))
    assert expand(to_expr(equation.subs(rule))) == 0
