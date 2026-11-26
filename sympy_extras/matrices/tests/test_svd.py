"""The exact singular value decomposition against mpmath's numeric one:
the singular values, the product, and the orthonormality of the factors
(evaluated to 30 digits)."""
from __future__ import annotations

import random

import mpmath
import pytest
import sympy

from sympy_extras.core import Float, I, Integer, Rational, Symbol, sqrt
from sympy_extras.interop import sympy_expr, to_sympy
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.svd import singular_values, svd


def _numeric(M: ExprMatrix) -> mpmath.matrix:
    result = mpmath.matrix(M.rows, M.cols)
    for i in range(M.rows):
        for j in range(M.cols):
            value = complex(sympy.N(sympy_expr(to_sympy(M[i, j])), 30))
            assert abs(value.imag) < 1e-20
            result[i, j] = mpmath.mpf(sympy.re(sympy.N(sympy_expr(to_sympy(M[i, j])), 30)))
    return result


def _close(A: mpmath.matrix, B: mpmath.matrix) -> bool:
    return A.rows == B.rows and A.cols == B.cols and all(abs(A[i, j] - B[i, j]) < 1e-12
                                                         for i in range(A.rows) for j in range(A.cols))


def _check(rows: list[list[int]]) -> None:
    M = ExprMatrix.from_rows(rows)
    U, S, V = svd(M)
    u, s, v = _numeric(U), _numeric(S), _numeric(V)
    A = mpmath.matrix(rows)
    expected = [x for x in mpmath.svd_r(A, compute_uv=False) if x > 1e-12]
    r = len(expected)
    assert S.rows == S.cols == r and U.shape == (M.rows, r) and V.shape == (M.cols, r)
    assert all(abs(s[i, i] - expected[i]) < 1e-12 for i in range(r))
    assert all(s[i, i] >= s[i + 1, i + 1] for i in range(r - 1))
    if r:
        assert _close(u*s*v.T, A) and _close(u.T*u, mpmath.eye(r)) and _close(v.T*v, mpmath.eye(r))
    else:
        assert all(e == 0 for line in rows for e in line)


def test_random_integer_matrices() -> None:
    rnd = random.Random(3)
    for trial in range(30):
        m, n = rnd.randint(1, 3), rnd.randint(1, 3)
        rows = [[rnd.randint(-2, 2) for _ in range(n)] for _ in range(m)]
        if trial % 5 == 0 and m > 1:
            rows[1] = list(rows[0])
        _check(rows)


def test_particular_matrices() -> None:
    # repeated singular values (Gram-Schmidt inside the eigenspace), zero matrix, casus irreducibilis
    for rows in ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 1, 0], [1, -1, 0], [0, 0, 2]], [[2, 2, 2], [2, 2, 2], [2, 2, 2]],
                 [[0, 0], [0, 0]], [[1, 1, 1], [1, -1, 0], [1, 1, -2], [3, 0, 1]], [[-1, 0, 2], [2, 2, -2], [-1, 2, 0]],
                 [[3, 0], [4, 5]], [[1, 2, 3, 4]], [[1], [2], [2]]):
        _check(rows)
    U, S, V = svd(ExprMatrix.from_rows([[3, 0], [4, 5]]))
    assert S == ExprMatrix.from_rows([[3*sqrt(Integer(5)), 0], [0, sqrt(Integer(5))]])
    half = ExprMatrix.from_rows([[Rational(1, 2), 0], [0, Rational(1, 3)]])
    assert svd(half)[1] == half


def test_singular_values() -> None:
    assert singular_values(ExprMatrix.from_rows([[3, 0], [4, 5]])) == [3*sqrt(Integer(5)), sqrt(Integer(5))]
    assert singular_values(ExprMatrix.from_rows([[1, 1], [1, 1]])) == [2, 0]
    # sympy/sympy#30900 M3-4: a 1 by 3 matrix has one singular value, as its transpose (this was [3, 0, 0], as many
    # values as columns, like SymPy: a wide matrix of full rank then had the condition number zoo)
    assert singular_values(ExprMatrix.from_rows([[1, 2, 2]])) == [3]
    assert singular_values(ExprMatrix.from_rows([[1], [2], [2]])) == [3]
    assert singular_values(ExprMatrix.from_rows([[1, 0, 0], [0, 0, 0]])) == [1, 0]
    assert singular_values(ExprMatrix.from_rows([[1, I, 0]])) == [sqrt(Integer(2))]
    a = Symbol('a')
    assert set(singular_values(ExprMatrix.from_rows([[a, 0], [0, 2]]))) == {Integer(2), sqrt(a**2)}
    # (svd of this matrix raised NotImplementedError until the seventh pass: a = 0 is a case now, see
    # test_svd_with_cases_at_the_values_of_lower_rank; three rows are not done)
    with pytest.raises(NotImplementedError):
        svd(ExprMatrix.from_rows([[a, 0], [0, 2], [0, 0]]))


def test_singular_values_without_a_radical_form() -> None:
    # sympy/sympy#31275 (matrices), sixth pass: five distinct singular values whose squares are the roots of an
    # unsolvable quintic. singular_values and svd raised NotImplementedError; they are written with the isolated
    # roots which eigenvalues returns
    from sympy_extras.matrices.linalg import conjugate_transpose
    from sympy_extras.polys.complexrootof import ComplexRootOf
    for corner in (Integer(1), I):
        hard = ExprMatrix.from_rows([[1, corner, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [1, 0, 0, 0, 2]])
        values = singular_values(hard)
        assert len(values) == 5 and all(v.has(ComplexRootOf) for v in values)
        a = mpmath.matrix([[complex(hard[i, j]) for j in range(5)] for i in range(5)])
        expected = mpmath.svd_c(a, compute_uv=False)
        assert all(abs(complex(v.evalf(30)) - complex(e)) < 1e-12 for v, e in zip(values, expected))
        U, S, V = svd(hard)
        assert [S[i, i] for i in range(5)] == values
        u, s, v = (mpmath.matrix([[complex(X[i, j].evalf(30)) for j in range(5)] for i in range(5)]) for X in (U, S, V))
        assert mpmath.norm(u*s*v.H - a) < 1e-10 and mpmath.norm(u.H*u - mpmath.eye(5)) < 1e-10
        assert mpmath.norm(v.H*v - mpmath.eye(5)) < 1e-10
        assert conjugate_transpose(V).shape == (5, 5)


def _symbolic_check(M: ExprMatrix, values: dict[Symbol, Rational], rank: int) -> None:
    from sympy_extras.core.basic import Basic
    rules: dict[Basic, Basic] = {symbol: value for symbol, value in values.items()}

    def numeric(X: ExprMatrix) -> mpmath.matrix:
        return mpmath.matrix([[complex(X[i, j].subs(rules).evalf(30)) for j in range(X.cols)] for i in range(X.rows)])

    U, S, V = svd(M)
    assert S.shape == (rank, rank) and U.shape == (M.rows, rank) and V.shape == (M.cols, rank), M
    a, u, s, v = numeric(M), numeric(U), numeric(S), numeric(V)
    expected = sorted((x for x in mpmath.svd_c(a, compute_uv=False) if x > 1e-12), reverse=True)
    found = sorted((s[i, i].real for i in range(rank)), reverse=True)
    assert len(expected) == rank and all(abs(x - y) < 1e-10 for x, y in zip(found, expected)), M
    assert all(abs(s[i, j]) < 1e-12 for i in range(rank) for j in range(rank) if i != j), M
    assert mpmath.norm(u*s*v.H - a) < 1e-10, M
    assert mpmath.norm(u.H*u - mpmath.eye(rank)) < 1e-10 and mpmath.norm(v.H*v - mpmath.eye(rank)) < 1e-10, M


def test_svd_of_matrices_with_symbols() -> None:
    # sympy/sympy#31275 (matrices), sixth pass: svd of a matrix with symbols raised NotImplementedError. The
    # symbols are real (the convention of singular_values); done for the generic rank 1 and for two rows or two
    # columns, when the assumptions of the symbols keep the rank and the singular vectors from changing
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    r, z, a, b = Symbol('r', real=True), Symbol('z', nonzero=True), Symbol('a'), Symbol('b')
    cases: list[tuple[ExprMatrix, int]] = [
        (ExprMatrix.from_rows([[z, 0], [0, 2]]), 2), (ExprMatrix.from_rows([[p, 1], [0, 1]]), 2),
        (ExprMatrix.from_rows([[p, q], [-q, 2*p]]), 2), (ExprMatrix.from_rows([[p, r], [-r, p]]), 2),
        (ExprMatrix.from_rows([[p, 1], [0, 1], [1, 1]]), 2), (ExprMatrix.from_rows([[p, 0, 1], [1, 1, 1]]), 2),
        (ExprMatrix.from_rows([[p, I], [0, 1]]), 2),
        (ExprMatrix.from_rows([[p, 2*p], [2*p, 4*p]]), 1), (ExprMatrix.from_rows([[a, z, r], [2*a, 2*z, 2*r], [0, 0, 0]]), 1),
        (ExprMatrix.from_rows([[r], [p]]), 1), (ExprMatrix.from_rows([[r, p, 1]]), 1),
        (ExprMatrix.from_rows([[p, I*p], [2, 2*I]]), 1)]
    for values in ({p: Rational(3, 7), q: Rational(5, 3), r: Rational(-2, 5), a: Rational(1, 3), z: Rational(-3, 4)},
                   {p: Rational(9, 2), q: Rational(1, 8), r: Integer(0), a: Integer(0), z: Integer(5)}):
        for M, rank in cases:
            _symbolic_check(M, values, rank)
    U, S, V = svd(ExprMatrix.from_rows([[p, 2*p], [2*p, 4*p]]))
    assert S == ExprMatrix.from_rows([[5*p]]) and U == V == ExprMatrix.from_rows([[1/sqrt(Integer(5))], [2/sqrt(Integer(5))]])
    # the singular vectors may change with the symbols: r = 0 (the Gram matrix is diagonal there); and what
    # is not done (the changes of the rank at a = 0, a = b = 0 are cases since the seventh pass, see below)
    for M in (ExprMatrix.from_rows([[r, 1], [0, 1]]), ExprMatrix.from_rows([[a, I], [0, 1]]),
              ExprMatrix.from_rows([[p, 1, 0], [0, 1, 0], [0, 0, 1]]), ExprMatrix.from_rows([[a, 0], [0, 2], [0, 0]])):
        with pytest.raises(NotImplementedError):
            svd(M)


def _check_with_cases(M: ExprMatrix, values: dict[Symbol, Rational], size: int) -> None:
    """The decomposition of the generic shape at a point: the product, the orthonormal columns, and the
    diagonal against the largest singular values (zeros included at a point of lower rank)."""
    from sympy_extras.core.basic import Basic
    rules: dict[Basic, Basic] = {symbol: value for symbol, value in values.items()}

    def numeric(X: ExprMatrix) -> mpmath.matrix:
        return mpmath.matrix([[complex(X[i, j].subs(rules).evalf(30)) for j in range(X.cols)] for i in range(X.rows)])

    U, S, V = svd(M)
    assert S.shape == (size, size) and U.shape == (M.rows, size) and V.shape == (M.cols, size), M
    a, u, s, v = numeric(M), numeric(U), numeric(S), numeric(V)
    expected = sorted(mpmath.svd_c(a, compute_uv=False), reverse=True)[:size]
    found = sorted((s[i, i].real for i in range(size)), reverse=True)
    assert all(abs(x - y) < 1e-10 for x, y in zip(found, expected)), (M, values)
    assert all(abs(s[i, j]) < 1e-12 for i in range(size) for j in range(size) if i != j), M
    assert mpmath.norm(u*s*v.H - a) < 1e-10, (M, values)
    assert mpmath.norm(u.H*u - mpmath.eye(size)) < 1e-10 and mpmath.norm(v.H*v - mpmath.eye(size)) < 1e-10, (M, values)


def test_svd_with_cases_at_the_values_of_lower_rank() -> None:
    # sympy/sympy#31275 (matrices), seventh pass: svd([[a, 0], [0, 2]]) and svd([[a, b], [2*a, 2*b]]) with
    # plain symbols raised NotImplementedError (the rank is lower at a = 0, at a = b = 0). The rule of the
    # repository: the generic answer with the isolated values as cases. The shape is that of the generic
    # rank, S has a zero there, and the columns of U and V which M*v/sigma does not give are cases
    from sympy_extras.functions.elementary.piecewise import Piecewise
    a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
    p = Symbol('p', positive=True)
    half, third, zero = Rational(1, 2), Rational(-1, 3), Integer(0)
    cases: list[tuple[ExprMatrix, int]] = [
        (ExprMatrix.from_rows([[a, 0], [0, 2]]), 2), (ExprMatrix.from_rows([[a, b], [2*a, 2*b]]), 1),
        (ExprMatrix.from_rows([[a, 0], [0, b]]), 2), (ExprMatrix.from_rows([[0, a], [b, 0]]), 2),
        (ExprMatrix.from_rows([[a, a*b], [c, c*b]]), 1), (ExprMatrix.from_rows([[a, b, 0]]), 1),
        (ExprMatrix.from_rows([[a], [b], [c]]), 1), (ExprMatrix.from_rows([[I*a, 0], [0, b]]), 2),
        # the determinant p - 1 vanishes at p = 1
        (ExprMatrix.from_rows([[p, 1], [1, 1]]), 2), (ExprMatrix.from_rows([[p, 2], [p, 2*p]]), 2)]
    points: list[dict[Symbol, Rational]] = [
        {a: half, b: third, c: Integer(2), p: Integer(3)}, {a: zero, b: third, c: Integer(2), p: Integer(1)},
        {a: half, b: zero, c: zero, p: Integer(1)}, {a: zero, b: zero, c: Integer(-1), p: half},
        {a: zero, b: third, c: zero, p: Integer(1)}, {a: zero, b: zero, c: zero, p: Integer(1)}]
    for M, size in cases:
        for values in points:
            _check_with_cases(M, values, size)
    U, S, V = svd(ExprMatrix.from_rows([[a, 0], [0, 2]]))
    assert S == ExprMatrix.from_rows([[sqrt(a**2), 0], [0, 2]]) and V == ExprMatrix.from_rows([[1, 0], [0, 1]])
    assert isinstance(U[0, 0], Piecewise) and U[0, 0].subs(a, 0) == 1 and U[0, 0].subs(a, -3) == -1
    U, S, V = svd(ExprMatrix.from_rows([[a, b], [2*a, 2*b]]))
    assert U == ExprMatrix.from_rows([[1/sqrt(Integer(5))], [2/sqrt(Integer(5))]]) and S[0, 0] == sqrt(Integer(5))*sqrt(a**2 + b**2)
    # no cases where the assumptions exclude them, as before
    assert not any(isinstance(e, Piecewise) for X in svd(ExprMatrix.from_rows([[p, 0], [0, 2]])) for e in X.entries)


def test_order_of_symbolic_singular_values() -> None:
    # seventh pass: the singular values of a matrix with symbols are in decreasing order when the order is
    # decided for all the values of the symbols (p + 3 > p; p**2 + 1 >= 2*p is decided by ask, not by the core)
    p = Symbol('p', positive=True)
    for M in (ExprMatrix.from_rows([[p, 0], [0, p + 3]]), ExprMatrix.from_rows([[p + 3, 0], [0, p]]),
              ExprMatrix.from_rows([[2*p, 0], [0, p**2 + 2]]), ExprMatrix.from_rows([[p, 1], [0, 1]])):
        U, S, V = svd(M)
        for value in (Rational(1, 3), Integer(1), Integer(7)):
            assert complex(S[0, 0].subs(p, value).evalf(20)).real >= complex(S[1, 1].subs(p, value).evalf(20)).real, M
        _symbolic_check(M, {p: Rational(5, 2)}, 2)


def test_svd_of_float_matrices_with_the_imaginary_unit() -> None:
    # sympy/sympy#31275 (matrices), sixth pass: floats and I together (they were right: this pins them)
    rng = random.Random(5)
    for rows, cols in ((2, 2), (3, 2), (2, 3), (3, 3)):
        data = [[complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(cols)] for _ in range(rows)]
        if rows == 3 and cols == 3:
            data[2] = [2*x for x in data[0]]
        F = ExprMatrix.from_rows([[Float(v.real) + Float(v.imag)*I for v in row] for row in data])
        a = mpmath.matrix(data)
        expected = mpmath.svd_c(a, compute_uv=False)
        values = singular_values(F)
        assert len(values) == min(rows, cols)
        assert all(abs(complex(v) - complex(e)) < 1e-12 for v, e in zip(values, expected))
        U, S, V = svd(F)
        rank = S.rows
        assert rank == (2 if rows == 3 and cols == 3 else min(rows, cols))
        u, s, v = (mpmath.matrix([[complex(X[i, j]) for j in range(X.cols)] for i in range(X.rows)]) for X in (U, S, V))
        assert mpmath.norm(u*s*v.H - a) < 1e-10 and mpmath.norm(u.H*u - mpmath.eye(rank)) < 1e-10
        assert mpmath.norm(v.H*v - mpmath.eye(rank)) < 1e-10
    # a rank 1 matrix of floats and I: the zero singular value is the exact 0
    M = ExprMatrix.from_rows([[Float(1.0)*I, Float(2.0)], [Float(2.0)*I, Float(4.0)]])
    assert singular_values(M) == [Float(5.0), Integer(0)]


def test_singular_values_are_ordered_numerically() -> None:
    # sympy/sympy#30900 M2-10, M3-3: three real roots of a cubic (the radical form goes through complex numbers, and
    # float() of them raised TypeError), four of a quartic; the order is the numerical one
    for rows in ([[-2, 1, 3], [3, 3, -3], [-1, -3, 0]], [[1, 2, 0, 0], [0, 1, 3, 0], [0, 0, 1, 1], [1, 0, 0, 1]]):
        M = ExprMatrix.from_rows(rows)
        values = [complex(sympy_expr(to_sympy(v)).evalf(30)) for v in singular_values(M)]
        assert all(abs(v.imag) < 1e-12 for v in values)
        found = [v.real for v in values]
        assert found == sorted(found, reverse=True)
        gram = sympy.Matrix(rows).T*sympy.Matrix(rows)
        x = sympy.Symbol('x')
        expected = sorted((float(sympy.sqrt(r)) for r in sympy.Poly(gram.charpoly(x).as_expr(), x).nroots(n=30)), reverse=True)
        assert all(abs(u - v) < 1e-9 for u, v in zip(found, expected))
        U, S, V = svd(M)
        diagonal = [complex(sympy_expr(to_sympy(S[i, i])).evalf(30)).real for i in range(S.rows)]
        assert all(abs(u - v) < 1e-9 for u, v in zip(diagonal, expected))
    assert singular_values(ExprMatrix.from_rows([[3, 0], [0, sqrt(Integer(2))]])) == [3, sqrt(Integer(2))]


def test_singular_values_of_complex_matrices() -> None:
    # the eigenvalues of the conjugate transpose times the matrix, not of the transpose times it (which is not
    # Hermitian: sympy/sympy#30900 M2-2, M2-5 are the same slip in SymPy's solvers)
    assert singular_values(ExprMatrix.from_rows([[1, I], [0, 1]])) == [sqrt(sqrt(Integer(5))/2 + Rational(3, 2)),
                                                                     sqrt(Rational(3, 2) - sqrt(Integer(5))/2)]
    assert singular_values(ExprMatrix.from_rows([[1, I], [I, -1]])) == [2, 0]
    assert singular_values(ExprMatrix.from_rows([[1], [I]])) == [sqrt(Integer(2))]
    assert singular_values(ExprMatrix.from_rows([[3*I, 0], [0, 4]])) == [4, 3]


def test_singular_values_of_float_matrices() -> None:
    # sympy/sympy#30900 M3-3 (sympy/sympy#17332): SymPy gives [9.77e-16*I, 14.0, 0] for this matrix of rank 1 (not
    # ordered, and a rounding error as a singular value); here it raised NotImplementedError. The Gram matrix of the
    # numbers stored is exact, and so are its zero eigenvalues
    M = ExprMatrix.from_rows([[Float(1.0*(i + 1)*(j + 1)) for j in range(3)] for i in range(3)])
    assert singular_values(M) == [Float(14.0), Integer(0), Integer(0)]
    rng = random.Random(2)
    for rows, cols in ((2, 2), (3, 3), (5, 5), (2, 4), (4, 2)):
        data = [[rng.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)]
        F = ExprMatrix.from_rows([[Float(v) for v in row] for row in data])
        values = singular_values(F)
        expected = mpmath.svd_r(mpmath.matrix(data), compute_uv=False)
        assert len(values) == min(rows, cols)
        assert all(abs(complex(v) - float(e)) < 1e-12 for v, e in zip(values, expected))
        if rows <= 3:
            U, S, V = svd(F)
            product = U*S*V.transpose()
            assert all(abs(complex(product[i, j]) - data[i][j]) < 1e-10 for i in range(rows) for j in range(cols))


def test_svd_of_matrices_with_the_imaginary_unit() -> None:
    # sympy/sympy#31275 (matrices with I), fifth pass: svd of a matrix with I raised NotImplementedError
    # (the eigenvectors of the Gram matrix were made orthogonal for the bilinear product). With the
    # Hermitian product over QQ(I)[t]/(f): M = U*S*V^*, checked numerically with the conjugate transpose
    from sympy_extras.matrices.linalg import conjugate_transpose

    def numeric(M: ExprMatrix) -> mpmath.matrix:
        return mpmath.matrix([[complex(M[i, j].evalf(30)) for j in range(M.cols)] for i in range(M.rows)])

    rnd = random.Random(3)
    matrices = [ExprMatrix.from_rows([[1, I], [0, 1]]), ExprMatrix.from_rows([[1, I], [I, 1]]),
                ExprMatrix.from_rows([[1 + I, 2], [3, 4 - I], [0, I]]), ExprMatrix.from_rows([[1, I], [I, -1]]),
                ExprMatrix.from_rows([[1, I, 0], [-I, 1, 0], [0, 0, 2]]), ExprMatrix.from_rows([[1, I, 0], [0, 1, I]])]
    for _ in range(4):
        rows, cols = rnd.randint(1, 3), rnd.randint(1, 3)
        matrices.append(ExprMatrix(rows, cols, [rnd.randint(-2, 2) + I*rnd.randint(-2, 2) for _ in range(rows*cols)]))
    for M in matrices:
        U, S, V = svd(M)
        a, u, s, v = numeric(M), numeric(U), numeric(S), numeric(V)
        expected = [x for x in mpmath.svd_c(a, compute_uv=False) if x > 1e-12]
        r = len(expected)
        assert S.rows == S.cols == r and U.shape == (M.rows, r) and V.shape == (M.cols, r), M
        assert all(abs(s[i, i] - expected[i]) < 1e-10 for i in range(r)), M
        assert mpmath.norm(u*s*numeric(conjugate_transpose(V)) - a) < 1e-10, M
        assert mpmath.norm(u.H*u - mpmath.eye(r)) < 1e-10 and mpmath.norm(v.H*v - mpmath.eye(r)) < 1e-10, M
        assert [S[i, i] for i in range(r)] == singular_values(M)[:r], M
    # exactly, for a small one
    M = ExprMatrix.from_rows([[0, I], [0, 0]])
    U, S, V = svd(M)
    assert U*S*conjugate_transpose(V) == M and S == ExprMatrix.from_rows([[1]])
    # with a symbol it is not done
    with pytest.raises(NotImplementedError):
        svd(ExprMatrix.from_rows([[Symbol('a'), I], [0, 1]]))
