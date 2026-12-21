"""Tests of the cases of the parameters of matrix operations. The
oracle: the rank and the solvability of the matrix with the parameter
substituted, by Gaussian elimination in Fractions, at every special value
and at random values; the Jordan form by ``M P = P J`` with ``P``
invertible at the point."""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Optional

from sympy_extras._special_values import replaced_at_point
from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanTrue
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.linalg import LinearSolution, det, elimination_pivots
from sympy_extras.matrices.parametric import parametric_cases

a, b, x = Symbol('a'), Symbol('b'), Symbol('x')


def fraction(e: Expr) -> Fraction:
    assert isinstance(e, Rational), e
    return Fraction(int(e.p), int(e.q))


def point(values: dict[Symbol, Fraction]) -> dict[Symbol, Expr]:
    return {s: Rational(v.numerator, v.denominator) for s, v in values.items()}


def at(M: ExprMatrix, values: dict[Symbol, Fraction]) -> list[list[Fraction]]:
    return [[fraction(replaced_at_point(e, point(values))) for e in M.row(i)] for i in range(M.rows)]


def fraction_rank(rows: list[list[Fraction]]) -> int:
    rows = [list(r) for r in rows]
    r = 0
    for c in range(len(rows[0]) if rows else 0):
        p = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]/rows[r][c]
                rows[i] = [u - f*v for u, v in zip(rows[i], rows[r])]
        r += 1
        if r == len(rows):
            break
    return r


def holds(condition: Boolean, values: dict[Symbol, Fraction]) -> bool:
    rule: dict[Basic, Basic] = {s: Rational(v.numerator, v.denominator) for s, v in values.items()}
    return isinstance(condition._xreplace_evaluated(rule), BooleanTrue)


def first_case(cases: list[tuple[Boolean, int]], values: dict[Symbol, Fraction]) -> Optional[int]:
    for condition, answer in cases:
        if holds(condition, values):
            return answer
    return None


def samples(cases_values: list[Fraction], seed: int) -> list[Fraction]:
    rng = random.Random(seed)
    return cases_values + [Fraction(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(6)]


def check_rank(M: ExprMatrix, special: list[Fraction]) -> None:
    cases = parametric_cases(M, 'rank')
    for v in samples(special, 1):
        found = first_case(cases, {a: v})
        assert found == fraction_rank(at(M, {a: v})), (M, v, cases)


def check_system(A: ExprMatrix, B: ExprMatrix, special: list[Fraction]) -> list[tuple[Boolean, Optional[LinearSolution]]]:
    cases = parametric_cases(A, 'linear_solve', B=B)
    for v in samples(special, 2):
        if v == 2 and A.has(a - 2):
            continue
        matching = [answer for condition, answer in cases if holds(condition, {a: v})]
        assert matching, (v, cases)
        answer = matching[0]
        rows, rhs = at(A, {a: v}), [r[0] for r in at(B, {a: v})]
        solvable = fraction_rank(rows) == fraction_rank([r + [c] for r, c in zip(rows, rhs)])
        assert (answer is not None) == solvable, (v, cases)
        if answer is not None:
            particular = [r[0] for r in at(answer.particular, {a: v})]
            assert all(sum((r[j]*particular[j] for j in range(A.cols)), Fraction(0)) == c for r, c in zip(rows, rhs))
            assert len(answer.nullspace) == A.cols - fraction_rank(rows)
    return cases


def test_rank_at_the_zeros_of_the_pivots() -> None:
    # the bug: rank gives the generic rank, 3, also at a = 0, 3/4 and 2,
    # where it is 2; the cases give each value
    M = ExprMatrix.from_rows([[2 - a, 0, 0], [Rational(-2, 3), a - Rational(3, 4), 0], [0, 0, a]])
    cases = parametric_cases(M, 'rank')
    assert [answer for _, answer in cases] == [2, 2, 2, 3]
    check_rank(M, [Fraction(0), Fraction(3, 4), Fraction(2)])
    check_rank(ExprMatrix.from_rows([[a, 1], [1, a]]), [Fraction(1), Fraction(-1)])
    check_rank(ExprMatrix.from_rows([[a, a**2, 1], [1, a, a - 1]]), [Fraction(0), Fraction(1)])


def test_systems_solvable_at_isolated_values() -> None:
    # the bug: linear_solve gives the generic answer None, and these
    # systems have solutions at a = 0 and at a = 4
    A = ExprMatrix.from_rows([[2, 2, 3], [-2, 4, 1/(a - 2)], [-2, -2, -3]])
    # (no case at a = 2, where the matrix is undefined)
    cases = check_system(A, ExprMatrix.column([1, 0, a - 1]), [Fraction(0)])
    assert cases[-1][1] is None and [c for c, s in cases if s is not None] == [cases[0][0]]
    assert holds(cases[0][0], {a: Fraction(0)})
    A = ExprMatrix.from_rows([[a**2 - 2, 0, 2 - 2*a], [3*a - 3, 6, -3], [a - 1, 2, -1]])
    cases = check_system(A, ExprMatrix.column([0, a - 1, 1]), [Fraction(4), Fraction(1)])
    assert cases[-1][1] is None and holds(cases[0][0], {a: Fraction(4)})
    check_system(ExprMatrix.from_rows([[a, 1], [1, a]]), ExprMatrix.column([1, 1]), [Fraction(1), Fraction(-1)])


def test_jordan_form_where_the_transformation_is_singular() -> None:
    # the bug: the generic P of [[a, 1/4], [-4, 2*a - 3]] is singular at
    # a = 1 (and its entries undefined at a = 5), where the eigenvalues meet
    M = ExprMatrix.from_rows([[a, Rational(1, 4)], [-4, 2*a - 3]])
    cases = parametric_cases(M, 'jordan_form')
    assert len(cases) == 3
    for v in [Fraction(1), Fraction(5), Fraction(0), Fraction(7, 3)]:
        matching = [answer for condition, answer in cases if holds(condition, {a: v})]
        P, J = matching[0]
        Mv, Pv, Jv = (X.applyfunc(lambda e: replaced_at_point(e, point({a: v}))) for X in (M, P, J))
        assert det(Pv) != 0
        assert all(e.expand() == 0 for e in (Mv*Pv - Pv*Jv).entries), v
    # a repeated eigenvalue: [[1, a], [0, 1]] is diagonal at a = 0
    cases = parametric_cases(ExprMatrix.from_rows([[1, a], [0, 1]]), 'jordan_form')
    assert cases[0][0] == holds_point(a, 0) and cases[0][1][1] == ExprMatrix.eye(2)


def holds_point(s: Symbol, v: int) -> Boolean:
    from sympy_extras.core.relational import eq
    return eq(s, Integer(v))


def test_other_operations() -> None:
    M = ExprMatrix.from_rows([[a, 0], [0, 1]])
    assert [c for c, _ in parametric_cases(M, 'eigenvalues')][0] == holds_point(a, 1)
    assert parametric_cases(M, 'minimal_polynomial', x=x)[0][1] == x - 1
    assert parametric_cases(M, 'invariant_factors', x=x)[0][1] == [x - 1, x - 1]
    vectors = parametric_cases(M, 'eigenvectors')
    assert vectors[0][1] == [(Integer(1), 2, [ExprMatrix.column([1, 0]), ExprMatrix.column([0, 1])])]
    # the rank drops at a = 1 and a = -1: the null space grows there
    nulls = parametric_cases(ExprMatrix.from_rows([[a, 1], [1, a]]), 'nullspace')
    assert [len(n) for _, n in nulls] == [1, 1, 0]
    echelons = parametric_cases(ExprMatrix.from_rows([[a, 1, 0], [0, 0, 1]]), 'rref')
    assert [e[1] for _, e in echelons] == [(1, 2), (0, 2)]
    # ldl does not exist where a leading principal minor vanishes
    decompositions = parametric_cases(ExprMatrix.from_rows([[a, 1], [1, 2]]), 'ldl')
    assert decompositions[0][1] is None and decompositions[-1][1] is not None
    factorizations = parametric_cases(ExprMatrix.from_rows([[a, 1], [1, 2]]), 'lu')
    assert factorizations[0][1].permutation == (1, 0) and factorizations[-1][1].permutation == (0, 1)
    orthogonal = parametric_cases(ExprMatrix.from_rows([[1, a], [1, 1]]), 'qr')
    assert orthogonal[0][1][0].cols == 1 and orthogonal[-1][1][0].cols == 2
    # two parameters: the case a = b, and in it b = 0
    cases = parametric_cases(ExprMatrix.from_rows([[a, b], [b, a]]), 'rank')
    for values in ({a: Fraction(0), b: Fraction(0)}, {a: Fraction(2), b: Fraction(2)}, {a: Fraction(2), b: Fraction(-2)},
                   {a: Fraction(0), b: Fraction(3)}, {a: Fraction(1), b: Fraction(3)}):
        found = next(answer for condition, answer in cases if holds(condition, values))
        assert found == fraction_rank(at(ExprMatrix.from_rows([[a, b], [b, a]]), values)), values


def test_elimination_pivots() -> None:
    assert elimination_pivots(ExprMatrix.from_rows([[a, 1], [1, a]])) == [a, a**2 - 1]
    assert elimination_pivots(ExprMatrix.from_rows([[1, 2], [3, 4]])) == []


def test_eigenvalues_where_the_formulas_of_cardano_and_ferrari_fail() -> None:
    # the bug: the eigenvalues of the companion matrices of x**4 + 2*a*x - 3 and x**3 + (2 - a - b)*x + 5 - 3*a
    # + 2*b are Ferrari's and Cardano's roots, nan at a = 0 and at a = 4, b = -2 (where the polynomials are
    # x**4 - 3 and x**3 - 11): no case was made there; checked against mpmath's roots at the points
    import mpmath
    from sympy_extras._numeric import reliable_complex
    companions = [(ExprMatrix.from_rows([[0, 0, 0, 3], [1, 0, 0, -2*a], [0, 1, 0, 0], [0, 0, 1, 0]]),
                   [Integer(3), -2*a, Integer(0), Integer(0)], [{a: Fraction(0)}, {a: Fraction(1)}]),
                  (ExprMatrix.from_rows([[0, 0, -5 + 3*a - 2*b], [1, 0, a + b - 2], [0, 1, 0]]),
                   [-5 + 3*a - 2*b, a + b - 2, Integer(0)], [{a: Fraction(4), b: Fraction(-2)}, {a: Fraction(1), b: Fraction(1)}]),
                  # (x - a - 1)**3 - 2: Cardano's roots were nan for every real a (the coefficient of the
                  # depressed cubic zero but not written 0), SymPy's roots too
                  (ExprMatrix.from_rows([[0, 0, a**3 + 3*a**2 + 3*a + 3], [1, 0, -3*a**2 - 6*a - 3], [0, 1, 3*a + 3]]),
                   [a**3 + 3*a**2 + 3*a + 3, -3*a**2 - 6*a - 3, 3*a + 3], [{a: Fraction(2)}, {a: Fraction(-1, 3)}])]
    for M, column, points in companions:
        cases = parametric_cases(M, 'eigenvalues')
        for values in points:
            answer = next(found for condition, found in cases if holds(condition, values))
            coefficients = [1.0] + [-float(fraction(replaced_at_point(c, point(values)))) for c in reversed(column)]
            mpmath.mp.dps = 30
            wanted = [complex(z) for z in mpmath.polyroots(coefficients, maxsteps=200, extraprec=200)]
            got: list[complex] = []
            for value, m in answer.items():
                z = reliable_complex(value, 20, point(values))
                assert z is not None, (M, values, value)
                got.extend([z] * m)
            assert len(got) == len(wanted)
            for z in got:
                index = min(range(len(wanted)), key=lambda i: abs(wanted[i] - z))
                assert abs(wanted.pop(index) - z) < 1e-9, (M, values, z)
