"""Regression tests for the findings V137-V206 of sympy/sympy#31275 which
have a counterpart in the native matrices: the assertions SymPy's tests
meant to make (most of them could not fail there), on ``ExprMatrix`` and
``DomainMatrix``."""
from __future__ import annotations

from fractions import Fraction

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.decompositions import is_hermitian, lu, qr
from sympy_extras.matrices.domainmatrix import DomainMatrix
from sympy_extras.matrices.eigen import diagonalize, eigenvalues, is_diagonalizable, jordan_form
from sympy_extras.matrices.equations import kronecker_product
from sympy_extras.matrices.functions import matrix_power
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.polynomialring import PolynomialRing

x, a, n = Symbol('x'), Symbol('a'), Symbol('n')


def _value(e: Expr) -> complex:
    found = numeric_value(e, 100)
    assert found is not None, e
    return complex(found)


def _is_upper(M: ExprMatrix) -> bool:
    return all(M[i, j] == 0 for i in range(M.rows) for j in range(min(i, M.cols)))


def test_diagonal_matrix_with_a_non_real_eigenvalue() -> None:
    # sympy/sympy#31275 V146
    # diag(1, I) is diagonalizable over the complex numbers only: the
    # diagonal form keeps the eigenvalue I (SymPy's XFAIL expected a real
    # diagonalization to succeed; there is no reals_only here)
    m = ExprMatrix.from_rows([[1, 0], [0, I]])
    assert eigenvalues(m) == {Integer(1): 1, I: 1}
    assert is_diagonalizable(m) is True
    found = diagonalize(m)
    assert found is not None
    P, D = found
    assert sorted(str(D[i, i]) for i in range(2)) == ['1', 'I'] and D[0, 1] == 0 and D[1, 0] == 0
    assert P*D*P.inv() == m


def test_symmetry_is_a_value_not_a_method() -> None:
    # sympy/sympy#31275 V147
    # `assert X.is_symmetric` tested a bound method; the native test is a
    # function returning a bool, False for a matrix which is not symmetric
    assert is_hermitian(ExprMatrix.from_rows([[5, 2], [2, 7]])) is True
    assert is_hermitian(ExprMatrix.from_rows([[5, 3], [2, 7]])) is False


def test_matrix_product() -> None:
    # sympy/sympy#31275 V148
    # the values of the dead `eval('c = a @ b')` branch
    A = ExprMatrix.from_rows([[1, 2], [3, 1], [0, 6]])
    B = ExprMatrix.from_rows([[1, 2], [3, 0]])
    assert A*B == ExprMatrix.from_rows([[7, 2], [6, 6], [18, 0]])
    assert 5*B == ExprMatrix.from_rows([[5, 10], [15, 0]])


def test_jordan_form_gives_back_the_matrix() -> None:
    # sympy/sympy#31275 V149
    # `assert P*J*P.inv()` lost its `== M`
    M = ExprMatrix.from_rows([[1 + x, 1 - x], [1 - x, 1 + x]])
    P, J = jordan_form(M)
    assert J[0, 1] == 0 and J[1, 0] == 0 and {J[0, 0], J[1, 1]} == {Integer(2), 2*x}
    assert P*J*P.inv() == M


def test_power_of_a_jordan_block_with_a_symbolic_exponent() -> None:
    # sympy/sympy#31275 V150
    # the assertion had lost its left hand side; the closed form of the
    # test, compared entry by entry at a point, and an integer power
    block = ExprMatrix.from_rows([[a, 1, 0], [0, a, 1], [0, 0, a]])
    power = matrix_power(block, n)
    expected = ExprMatrix.from_rows([[a**n, a**(n - 1)*n, (a**n*n**2 - a**n*n)/(2*a**2)],
                                     [0, a**n, a**(n - 1)*n],
                                     [0, 0, a**n]])
    point: dict[Symbol, Expr] = {a: Rational(13, 10), n: Rational(13, 5)}
    for i in range(3):
        for j in range(3):
            assert abs(_value(power[i, j].subs(point)) - _value(expected[i, j].subs(point))) < 1e-12, (i, j)
    half = Rational(3, 2)
    numeric = ExprMatrix.from_rows([[half, 1, 0], [0, half, 1], [0, 0, half]])
    integer_point: dict[Symbol, Expr] = {a: half, n: Integer(5)}
    assert power.subs(integer_point) == numeric*numeric*numeric*numeric*numeric


def test_kronecker_product_entries() -> None:
    # sympy/sympy#31275 V174
    # the comparison of nested lists with `>` checked nothing: every entry
    A = ExprMatrix.from_rows([[1, 2, x], [-3, 5, 7]])
    B = ExprMatrix.from_rows([[2, -1], [a, 4], [0, 9]])
    K = kronecker_product(A, B)
    assert K.shape == (6, 6)
    for i in range(2):
        for j in range(3):
            for k in range(3):
                for l in range(2):
                    assert K[3*i + k, 2*j + l] == A[i, j]*B[k, l]


def test_lu_factors_multiply_back() -> None:
    # sympy/sympy#31275 V197
    # the expected factors of SymPy's fflu examples were never compared
    # (and several were wrong): P M = L U on the same matrices
    for rows in ([[4, 3], [6, 3]], [[1, -2], [-3, 4]], [[1, 2], [3, 4], [5, 6]],
                 [[1, 2, 3], [2, 4, 6], [1, 1, 1]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [[0, 1], [2, 3]]):
        M = ExprMatrix.from_rows(rows)
        found = lu(M)
        L, U = found.L, found.U
        assert found.P*M == L*U, rows
        assert L.shape == (M.rows, M.rows) and U.shape == M.shape
        assert all(L[i, i] == 1 for i in range(M.rows)) and _is_upper(L.transpose()) and _is_upper(U), rows


def test_qr_factors_are_orthogonal_and_triangular() -> None:
    # sympy/sympy#31275 V198
    # `assert Q.transpose().matmul(Q).is_diagonal` and `assert R.is_upper`
    # tested bound methods
    for rows in ([[1, -2], [-3, 4]], [[1, 2], [3, 4], [5, 6]], [[2, 0], [0, 3]]):
        M = ExprMatrix.from_rows(rows)
        Q, R = qr(M)
        assert Q.transpose()*Q == ExprMatrix.eye(Q.cols), rows
        assert _is_upper(R), rows
        assert Q*R == M, rows


def test_product_of_polynomial_matrices() -> None:
    # sympy/sympy#31275 V201
    # the products of SymPy's disabled _test_polymatrix, over QQ[x]
    K = PolynomialRing(QQ, 'x')

    def matrix(rows: list[list[Expr]]) -> DomainMatrix[list[Fraction]]:
        return DomainMatrix([[K.from_expr(e) for e in row] for row in rows], K)

    one, zero = Integer(1), Integer(0)
    pm = matrix([[x**2, -x], [x**3, x - 1]])
    v = matrix([[one, zero], [-one, zero]])
    assert pm*v == matrix([[x**2 + x, zero], [x**3 - x + 1, zero]])
    assert v*pm == matrix([[x**2, -x], [-x**2, x]])
