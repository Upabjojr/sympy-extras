"""Fraction-free linear algebra over typed domains, against SymPy's
matrices on random integer matrices and against the defining identities
over finite fields and polynomial rings."""
from __future__ import annotations

import operator
import random
from fractions import Fraction

import pytest
import sympy

from sympy_extras._testing import untyped
from sympy_extras.matrices.domainmatrix import DomainMatrix
from sympy_extras.polys.domains import GF, QQ, ZZ
from sympy_extras.polys.domains.sparsepolynomialring import IntegerPolynomialRing


def _random_rows(rnd: random.Random, n: int, m: int) -> list[list[int]]:
    return [[rnd.choice([0, 0, 1, -1, 2, 3, -5, 7]) for _ in range(m)] for _ in range(n)]


def test_integer_matrices_against_sympy() -> None:
    rnd = random.Random(1)
    x = sympy.Symbol('x')
    for _ in range(150):
        n, m = rnd.randint(0, 6), rnd.randint(0, 6)
        rows = _random_rows(rnd, n, m)
        A = DomainMatrix(rows, ZZ, m)
        S = sympy.Matrix(n, m, lambda i, j: rows[i][j])
        reduced, den, pivots = A.rref_den()
        expected, expected_pivots = S.rref()
        assert pivots == list(expected_pivots) and den > 0
        assert all(Fraction(reduced.rows[i][j], den) == Fraction(int(expected[i, j].p), int(expected[i, j].q))
                   for i in range(n) for j in range(m))
        assert A.rank() == S.rank()
        basis = A.nullspace()
        assert len(basis) == m - len(pivots)
        assert all(sum(a*b for a, b in zip(r, v)) == 0 for r in rows for v in basis)
        if n == m:
            assert A.det() == S.det()
            assert A.charpoly() == [int(c) for c in S.charpoly(x).all_coeffs()]
            if n:
                adjugate = S.adjugate()
                assert A.adjugate().rows == [[int(adjugate[i, j]) for j in range(n)] for i in range(n)]
            if A.det() != 0:
                N, d = A.inv_den()
                assert A*N == DomainMatrix.eye(n, ZZ).scale(d) == N*A
            else:
                with pytest.raises(ValueError):
                    A.inv_den()


def test_linear_systems_against_sympy() -> None:
    rnd = random.Random(2)
    for _ in range(150):
        n, m, k = rnd.randint(1, 5), rnd.randint(1, 5), rnd.randint(1, 2)
        rows = _random_rows(rnd, n, m)
        A = DomainMatrix(rows, ZZ, m)
        B = DomainMatrix([[rnd.randint(-3, 3) for _ in range(k)] for _ in range(n)], ZZ, k)
        S = sympy.Matrix(n, m, lambda i, j: rows[i][j])
        consistent = all(S.row_join(sympy.Matrix(n, 1, lambda i, j: B.rows[i][c])).rank() == S.rank() for c in range(k))
        solution = A.solve_den(B)
        assert (solution is not None) == consistent
        if solution is not None:
            X, d = solution
            assert A*X == B.scale(d)


def test_fields() -> None:
    rnd = random.Random(3)
    for p in (2, 7, 101):
        K = GF(p)
        for _ in range(40):
            n = rnd.randint(1, 5)
            A = DomainMatrix([[rnd.randrange(p) for _ in range(n)] for _ in range(n)], K)
            determinant = A.det()
            assert determinant == int(sympy.Matrix(A.rows).det()) % p
            if determinant:
                assert A*A.inv() == DomainMatrix.eye(n, K)
            reduced, pivots = A.rref()
            assert all(reduced.rows[i][c] == 1 for i, c in enumerate(pivots)) and len(pivots) == A.rank()
            assert A.charpoly()[-1] == (determinant if n % 2 == 0 else -determinant) % p
    half = DomainMatrix([[Fraction(1, 2), Fraction(1, 3)], [Fraction(1, 4), Fraction(1, 5)]], QQ)
    assert half.det() == Fraction(1, 60) and half*half.inv() == DomainMatrix.eye(2, QQ)
    with pytest.raises(ValueError):
        DomainMatrix([[1, 2], [3, 4]], ZZ).inv()


def test_polynomial_entries() -> None:
    R = IntegerPolynomialRing(['x', 'y'])
    x, y = R.ring.gens
    one = R.one
    # the Vandermonde determinant
    V = DomainMatrix([[one, x, x*x], [one, y, y*y], [one, x + y, (x + y)*(x + y)]], R)
    assert V.det() == (y - x)*(x + y - x)*(x + y - y)
    A = DomainMatrix([[x, y, one], [y, x, y], [one, one, x + y]], R)
    N, d = A.inv_den()
    assert A*N == DomainMatrix.eye(3, R).scale(d) and d in (A.det(), -A.det())
    assert A*A.adjugate() == DomainMatrix.eye(3, R).scale(A.det())
    # Cayley-Hamilton
    coefficients = A.charpoly()
    total = DomainMatrix.zeros(3, 3, R)
    for k, c in enumerate(coefficients):
        total = total + (A**(3 - k)).scale(c)
    assert total == DomainMatrix.zeros(3, 3, R)
    # a singular matrix: the adjugate by Cayley-Hamilton
    singular = DomainMatrix([[x, y, x + y], [one, x, x + one], [y, y, y + y]], R)
    assert singular.det() == R.zero and singular.rank() == 2
    assert singular*singular.adjugate() == DomainMatrix.zeros(3, 3, R)
    assert singular.adjugate() != DomainMatrix.zeros(3, 3, R)
    vector = singular.nullspace()[0]
    assert all(sum((a*b for a, b in zip(row, vector)), R.zero) == R.zero for row in singular.rows)


def test_shapes() -> None:
    empty = DomainMatrix([], ZZ, 3)
    assert empty.shape == (0, 3) and empty.rank() == 0 and len(empty.nullspace()) == 3
    assert DomainMatrix([], ZZ).det() == 1 and DomainMatrix([], ZZ).charpoly() == [1]
    with pytest.raises(ValueError):
        DomainMatrix([[1, 2], [3]], ZZ)
    with pytest.raises(ValueError):
        DomainMatrix([[1, 2, 3]], ZZ).det()
    A = DomainMatrix([[1, 2], [3, 4]], ZZ)
    assert (A + A - A) == A and (-A).rows == [[-1, -2], [-3, -4]] and A.transpose().rows == [[1, 3], [2, 4]]
    assert A**3 == A*A*A and A**0 == DomainMatrix.eye(2, ZZ)


def test_sympy_issue_32185_mixed_domains() -> None:
    """sympy/sympy#32185 DM10, DM13: the operations on two matrices need the
    same domain (no unification, see the class docstring)."""
    Rx, Ry = IntegerPolynomialRing(['x']), IntegerPolynomialRing(['y'])
    A = DomainMatrix([[Rx.ring.gens[0]]], Rx)
    B = DomainMatrix([[Ry.ring.gens[0]]], Ry)
    # DM13: A + B was [[2*x]] over ZZ[x] (A*B [[x**2]], A.hstack(B) [[x, x]]): the y of ZZ[y] is the first
    # generator of its ring and was read as the x of ZZ[x]
    for operation in (lambda: A + B, lambda: A - B, lambda: A * B, lambda: A.hstack(B), lambda: B.solve_den(A)):
        with pytest.raises(ValueError, match=r'matrices over ZZ\[\w\] and ZZ\[\w\]'):
            operation()
    M = DomainMatrix([[1, 2], [3, 4]], ZZ)
    # DM10: a right-hand side over GF(7) was solved over ZZ (the answer x = 0, y = 1/2 labelled ZZ), one over QQ
    # failed inside the elimination with "1 does not divide 0"
    with pytest.raises(ValueError, match=r'matrices over ZZ and GF\(7\)'):
        M.solve_den(DomainMatrix([[1], [2]], GF(7)))
    b = DomainMatrix([[Fraction(1, 3)], [Fraction(1, 2)]], QQ)
    with pytest.raises(ValueError, match='matrices over ZZ and QQ'):
        untyped(M.solve_den)(b)
    with pytest.raises(ValueError, match='matrices over GF'):
        DomainMatrix([[1, 2], [3, 4]], GF(7)) * M
    # the explicit conversion; by Cramer's rule the solution is (-1/6, 1/4) over QQ, and (0, 4) over GF(7)
    # (1*0 + 2*4 = 8 = 1, 3*0 + 4*4 = 16 = 2 mod 7)
    solution = M.convert_to(QQ).solve_den(b)
    assert solution is not None
    X, d = solution
    assert X.domain == QQ and [X.rows[0][0] / d, X.rows[1][0] / d] == [Fraction(-1, 6), Fraction(1, 4)]
    modular = M.convert_to(GF(7)).solve_den(DomainMatrix([[1], [2]], GF(7)))
    assert modular is not None
    X7, d7 = modular
    assert X7.domain == GF(7) and [X7.rows[0][0] * pow(d7, -1, 7) % 7, X7.rows[1][0] * pow(d7, -1, 7) % 7] == [0, 4]
    assert M.convert_to(GF(7)) == DomainMatrix([[1, 2], [3, 4]], GF(7))
    assert DomainMatrix([], ZZ, 3).convert_to(QQ).shape == (0, 3)


def test_sympy_issue_32185_scalars_and_shapes() -> None:
    A = DomainMatrix([[Fraction(1), Fraction(2)], [Fraction(3), Fraction(4)]], QQ)
    # sympy/sympy#32185 DM7: A * 1/2 raised AttributeError ('Fraction' object has no attribute 'nrows'); a scalar
    # is multiplied with scale(c), and A * c is the TypeError of the operator protocol, as A / c
    with pytest.raises(TypeError):
        untyped(operator.mul)(A, Fraction(1, 2))
    with pytest.raises(TypeError):
        untyped(operator.add)(A, 1)
    assert A.scale(Fraction(1, 2)).det() == Fraction(-1, 2)
    # DM9: the inverse of 3 in GF(7) is 5, and [[1, 2], [3, 4]]/3 has the entries 5, 10, 15, 20 mod 7
    G = GF(7)
    assert DomainMatrix([[1, 2], [3, 4]], G).scale(G.invert(3)) == DomainMatrix([[5, 3], [1, 6]], G)
    # DM14 (already right here): no inverse of a tall matrix
    tall = DomainMatrix([[1, 0], [0, 1], [0, 0]], ZZ)
    for method in (tall.inv_den, tall.transpose().inv_den, tall.adjugate):
        with pytest.raises(ValueError, match='not square'):
            method()
    # DM15 (already right here): A**1 is a new matrix
    M = DomainMatrix([[1, 2], [3, 4]], ZZ)
    P = M**1
    assert P == M and P is not M and all(p is not m for p, m in zip(P.rows, M.rows))
