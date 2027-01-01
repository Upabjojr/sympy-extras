"""sympy/sympy#32190, group A: eigenvalues, Jordan form, diagonalisation,
definiteness and functions of matrices with float and symbolic entries.

MX1 was shared: the closed form of ``M**n`` (and of ``exp(t*M)``) of a
matrix of floats with clustered eigenvalues was written with floats of 15
digits, and the terms of its sum over the eigenvalues, of the size of
``1/gap**2``, cancel when ``n`` is given a value (``M**n`` at ``n = 5`` had
79.5 where ``M**5`` is 80). The other items have the right answer here
(floats are the rational numbers they store, the eigenvalues exact); their
tests keep it so. Every expected value is computed by mpmath at 50 digits
or by exact rational arithmetic on the numbers stored, not by the code
under test."""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras.core import Float, I, Integer, Rational, Symbol
from sympy_extras.core._precision import working_digits
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cosh, exp, log
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.decompositions import inertia
from sympy_extras.matrices.eigen import diagonalize, eigenvalues, eigenvectors, is_diagonalizable, jordan_form
from sympy_extras.matrices.functions import float_guard_digits, matrix_exp, matrix_function, matrix_power
from sympy_extras.matrices.linalg import det

n, t, z = Symbol('n'), Symbol('t'), Symbol('z')


def _floats(rows: list[list[float]]) -> ExprMatrix:
    return ExprMatrix.from_rows([[Float(v) for v in row] for row in rows])


def _mp(M: ExprMatrix) -> mpmath.matrix:
    return mpmath.matrix([[mpmath.mpmathify(complex(M[i, j])) for j in range(M.cols)] for i in range(M.rows)])


def _relative_error(found: ExprMatrix, expected: mpmath.matrix) -> mpmath.mpf:
    with working_digits(50):
        return mpmath.mnorm(_mp(found) - expected, mpmath.inf)/mpmath.mnorm(expected, mpmath.inf)


def _fraction_power(rows: list[list[float]], k: int) -> list[list[Fraction]]:
    exact = [[Fraction(v) for v in row] for row in rows]
    size = len(rows)
    result = [[Fraction(int(i == j)) for j in range(size)] for i in range(size)]
    for _ in range(k):
        result = [[sum((result[i][m]*exact[m][j] for m in range(size)), Fraction(0)) for j in range(size)]
                  for i in range(size)]
    return result


CLUSTERED = [[2.0, 1.0, 0.0], [0.0, 2.0000001, 1.0], [0.0, 0.0, 1.9999999]]


def test_32190_MX1_symbolic_power_of_a_float_matrix_with_clustered_eigenvalues() -> None:
    # sympy/sympy#32190 MX1: the closed form of M**n at n = 5 had 79.5 for the entry 80 (relative error 2.6e-3)
    M = _floats(CLUSTERED)
    closed = matrix_power(M, n)
    for k in range(9):
        value = closed.subs(n, Integer(k))
        exact = _fraction_power(CLUSTERED, k)
        expected = mpmath.matrix([[mpmath.mpf(e.numerator)/e.denominator for e in row] for row in exact])
        assert _relative_error(value, expected) < 1e-14
    # the value itself is right as before, and has the precision of the entries
    assert _relative_error(matrix_power(M, 5), mpmath.matrix(CLUSTERED)**5) < 1e-14


def test_32190_MX1_symbolic_exponential_of_a_float_matrix_with_clustered_eigenvalues() -> None:
    # sympy/sympy#32190 MX1: exp(t*M) at t = 1 had the entry 3.6875 for 3.69452804946533 (relative error 3e-3)
    M = _floats(CLUSTERED)
    closed = matrix_exp(M, t)
    with working_digits(50):
        for value in (1, 2, Rational(1, 3)):
            expected = mpmath.expm(mpmath.matrix(CLUSTERED)*mpmath.mpf(float(value)))
            assert _relative_error(closed.subs(t, value), expected) < 1e-14
    a = Symbol('a')
    generic = matrix_function(M, exp(a*z), z)
    with working_digits(50):
        assert _relative_error(generic.subs(a, Integer(1)), mpmath.expm(mpmath.matrix(CLUSTERED))) < 1e-14
    # a pair of complex eigenvalues 2e-6 apart (the closed form with cosines and sines)
    rows = [[1.0, 1.0], [-1e-12, 1.0]]
    rotation = matrix_exp(_floats(rows), t)
    with working_digits(50):
        for value in (1, 3):
            expected = mpmath.expm(mpmath.matrix(rows)*value)
            assert _relative_error(rotation.subs(t, Integer(value)), expected) < 1e-14


def test_32190_MX1_guard_digits() -> None:
    # the cancellation which the guard digits make up for: log10 of the sum of the norms of the components
    assert float_guard_digits(_floats(CLUSTERED)) == 15
    assert float_guard_digits(ExprMatrix.from_rows([[2, 1], [0, 2 + Rational(1, 10**8)]])) == 9
    # none for a normal matrix or a Jordan block: their closed forms keep the precision of the entries
    assert float_guard_digits(ExprMatrix.from_rows([[1, 2], [2, 1]])) == 0
    block = _floats([[1.0, 1.0], [0.0, 1.0]])
    assert float_guard_digits(block) == 0
    assert matrix_exp(block, t) == ExprMatrix.from_rows([[exp(t), t*exp(t)], [0, exp(t)]])
    floats = [number for entry in matrix_power(_floats([[1.0, 2.0], [2.0, 1.0]]), n).entries
              for number in entry.atoms(Float) if isinstance(number, Float)]
    assert floats and all(number.dps == 15 for number in floats)


def test_32190_ME1_complex_hermitian_float_matrix() -> None:
    # sympy/sympy#32190 ME1: the eigenvalues had an imaginary noise of 2e-65, is_indefinite was False
    H = ExprMatrix.from_rows([[Float(1.0), Float(1.0) + Float(3.0)*I], [Float(1.0) - Float(3.0)*I, Float(-1.0)]])
    values = eigenvalues(H)
    assert all(v.is_real for v in values) and sorted(float(v) for v in values) == [-11**0.5, 11**0.5]
    assert inertia(H) == (1, 1, 0)
    M = _floats([[-1.5, -1.5, 2.0], [-3.0, 0.7, -0.2], [1.5, -0.8, 0.0]])
    found = diagonalize(M)
    assert found is not None
    P, D = found
    assert all(e.is_real for e in P.entries + D.entries)
    with working_digits(50):
        A = mpmath.matrix([[-1.5, -1.5, 2.0], [-3.0, 0.7, -0.2], [1.5, -0.8, 0.0]])
        expected = sorted(float(mpmath.re(e)) for e in mpmath.eig(A)[0])
    assert [float(D[i, i]) for i in range(3)] == expected
    C = ExprMatrix.from_rows([[Float(1.5), 2 + I], [Float(0.5)*I, Integer(1)]])
    with working_digits(50):
        s = mpmath.svd_c(mpmath.matrix([[1.5, 2 + 1j], [0.5j, 1]]), compute_uv=False)
    assert [float(v) for v in C.singular_values()] == [float(s[0]), float(s[1])]
    assert abs(float(C.condition_number()) - float(s[0]/s[1])) < 1e-14


def test_32190_ME4_ME9_repeated_eigenvalues_of_float_matrices() -> None:
    # sympy/sympy#32190 ME4: a double eigenvalue was split in two by the rounding noise; ME9: mpmath's QR raised
    M = _floats([[-2.5, 3.0, 1.5, 2.25], [0.75, -1.0, -0.75, -0.375], [-2.25, 1.5, 1.25, 1.875], [-1.5, 3.0, 1.5, 1.25]])
    assert eigenvalues(M) == {Float(-1.0): 2, Float(0.5): 2}
    assert [(m, len(vectors)) for _, m, vectors in eigenvectors(M)] == [(2, 2), (2, 2)]
    assert eigenvalues(_floats([[2.0, -1.0, 1.0], [3.0, -1.5, 1.5], [-2.0, 1.0, -1.0]])) == {Float(-0.5): 1, Integer(0): 2}
    N = _floats([[4.0, 3.0, 5.0, 0.0], [1.0, 2.0, 1.0, 0.0], [-1.0, -3.0, -2.0, 0.0], [-4.0, 0.0, -4.0, -1.0]])
    assert eigenvalues(N) == {Float(-1.0): 2, Float(2.0): 1, Float(3.0): 1}
    assert is_diagonalizable(N)


def test_32190_ME6_ME8_ME12_jordan_forms_and_eigenvalues_of_float_matrices() -> None:
    # sympy/sympy#32190 ME6: P was zero; ME8: PrecisionExhausted; ME12: no return within 400 s
    P, J = jordan_form(_floats([[1.0, 1e-20], [1e-20, 1.0]]))
    assert det(P) == Float(2.0)
    P, J = jordan_form(_floats([[2.0, 1e-17], [0.0, 1.0]]))
    assert det(P) == Float(-1.0) and J == ExprMatrix.from_rows([[Float(1.0), 0], [0, Float(2.0)]])
    assert eigenvalues(_floats([[1.5e16, 1.25], [1.0, 2.5e16]])) == {Float(1.5e16): 1, Float(2.5e16): 1}
    assert eigenvalues(ExprMatrix.from_rows([[Float('1.5', 60)]])) == {Float('1.5', 60): 1}
    C = ExprMatrix.from_rows([[Float(0.5) + Float(1.0)*I, Float(2.0), Float(1.0)], [Float(1.0), Float(1.5)*I, Float(0.5)],
                              [Float(2.0), Float(1.0), Float(1.0) - Float(0.5)*I]])
    P, J = jordan_form(C)
    with working_digits(50):
        A = mpmath.matrix([[0.5 + 1j, 2, 1], [1, 1.5j, 0.5], [2, 1, 1 - 0.5j]])
        assert mpmath.mnorm(A*_mp(P) - _mp(P)*_mp(J), 1) < 1e-13 and abs(mpmath.det(_mp(P))) > 1


def test_32190_MX2_MX4_MX5_functions_of_matrices() -> None:
    # sympy/sympy#32190 MX2: the off-diagonal part was dropped; MX4: cosh at 1 +- I was refused; MX5: RecursionError
    A = ExprMatrix.from_rows([[Float(0.1) + Float(0.2), Float(1.0)], [0, Float(0.3)]])
    assert matrix_function(A, z + 1, z) == ExprMatrix.from_rows([[Float(1.3), Float(1.0)], [0, Float(1.3)]])
    with working_digits(50):
        expected = mpmath.expm(mpmath.matrix([[0.1 + 0.2, 1.0], [0, 0.3]]))
    assert _relative_error(matrix_function(A, exp(z), z), expected) < 1e-14
    with working_digits(50):
        R = mpmath.matrix([[1, -1], [1, 1]])
        assert _relative_error(matrix_function(ExprMatrix.from_rows([[1, -1], [1, 1]]), cosh(z), z), mpmath.cosm(R*1j)) < 1e-14
        logarithm = matrix_function(ExprMatrix.from_rows([[1, 2], [3, 4]]), log(z), z)
        values, vectors = mpmath.eig(mpmath.matrix([[1, 2], [3, 4]]))
        principal = vectors*mpmath.diag([mpmath.log(v) for v in values])*vectors**-1
        assert _relative_error(logarithm, principal) < 1e-14
    power = matrix_power(ExprMatrix.from_rows([[1, 1], [1, 1]]), n)
    assert [power.subs(n, Integer(k)) for k in range(3)] == [ExprMatrix.eye(2), ExprMatrix.from_rows([[1, 1], [1, 1]]),
                                                             ExprMatrix.from_rows([[2, 2], [2, 2]])]
    assert isinstance(power[0, 0], Expr)
