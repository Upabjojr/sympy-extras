"""Linear algebra on matrices of expressions, against SymPy's matrices
(random matrices with polynomial and rational entries) and the defining
identities; kernels with relations go through the zero test."""
from __future__ import annotations

import random
from fractions import Fraction

import pytest
import sympy

from sympy_extras.core import Float, I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, sin, sqrt
from sympy_extras.interop import to_sympy
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.linalg import (adjugate, approximate, charpoly, charpoly_coefficients, det, exact_matrix,
                                          float_precision, inverse, linear_solve, normal, nullspace, pseudoinverse, rank, rref)

x, y, z, t = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('t')


def _sympy_matrix(M: ExprMatrix) -> sympy.Matrix:
    return sympy.Matrix(M.rows, M.cols, [to_sympy(e) for e in M.entries])


def _same(a: sympy.Matrix, b: sympy.Matrix) -> bool:
    return a.shape == b.shape and all(sympy.cancel(sympy.together(a[i, j] - b[i, j])) == 0
                                      for i in range(a.rows) for j in range(a.cols))


def _entry(rnd: random.Random, rational: bool) -> Expr:
    choices: list[Expr] = [Integer(0), Integer(1), Integer(-2), Rational(1, 3), x, y, x + y, x*y - 1, x**2, 2*y - x]
    if rational:
        choices += [1/x, y/(x + 1), (x - y)/(y + 2)]
    return rnd.choice(choices)


def _random_matrix(rnd: random.Random, n: int, m: int, rational: bool) -> ExprMatrix:
    return ExprMatrix(n, m, [_entry(rnd, rational) for _ in range(n*m)])


def test_square_matrices_against_sympy() -> None:
    rnd = random.Random(5)
    for trial in range(20):
        n = rnd.randint(1, 4)
        M = _random_matrix(rnd, n, n, trial % 2 == 1)
        S = _sympy_matrix(M)
        determinant = S.det(method='berkowitz')
        assert sympy.cancel(to_sympy(det(M)) - determinant) == 0
        assert sympy.cancel(to_sympy(charpoly(M, t)) - S.charpoly(sympy.Symbol('t')).as_expr()) == 0
        assert _same(_sympy_matrix(adjugate(M)), S.adjugate())
        if sympy.cancel(determinant) != 0:
            assert _same(S*_sympy_matrix(inverse(M)), sympy.eye(n))
        else:
            with pytest.raises(ValueError):
                inverse(M)


def test_rectangular_matrices_against_sympy() -> None:
    rnd = random.Random(6)
    for trial in range(20):
        n, m = rnd.randint(1, 4), rnd.randint(1, 4)
        M = _random_matrix(rnd, n, m, trial % 2 == 1)
        S = _sympy_matrix(M)
        expected, pivots = S.rref(simplify=True)
        reduced, found = rref(M)
        assert found == tuple(pivots) and rank(M) == len(pivots)
        assert _same(_sympy_matrix(reduced), expected)
        basis = nullspace(M)
        assert len(basis) == m - len(pivots)
        for v in basis:
            assert _same(S*_sympy_matrix(v), sympy.zeros(n, 1))
        B = _random_matrix(rnd, n, 1, False)
        solution = linear_solve(M, B)
        consistent = S.row_join(_sympy_matrix(B)).rref(simplify=True)[1][-1:] != (m,)
        assert (solution is not None) == consistent
        if solution is not None:
            assert _same(S*_sympy_matrix(solution.particular), _sympy_matrix(B))
            assert len(solution.nullspace) == m - len(pivots) and solution.is_unique == (len(pivots) == m)


def test_numbers() -> None:
    hilbert = ExprMatrix.from_rows([[Rational(1, i + j + 1) for j in range(5)] for i in range(5)])
    assert det(hilbert) == Rational(1, 266716800000)
    assert inverse(hilbert)[4, 4] == 44100 and inverse(hilbert)*hilbert == ExprMatrix.eye(5)
    assert charpoly_coefficients(ExprMatrix.from_rows([[2, 0], [0, 3]])) == [1, -5, 6]
    assert rank(ExprMatrix.zeros(2, 3)) == 0 and det(ExprMatrix(0, 0, [])) == 1
    with pytest.raises(ValueError):
        det(ExprMatrix.zeros(2, 3))
    with pytest.raises(ValueError):
        inverse(ExprMatrix.from_rows([[1, 2], [2, 4]]))


def test_determinants_hold_under_relations() -> None:
    # polynomial identities in the kernels: no zero test is needed
    rotation = ExprMatrix.from_rows([[cos(t), -sin(t), 0], [sin(t), cos(t), 0], [0, 0, 1]])
    assert det(rotation) == sin(t)**2 + cos(t)**2
    assert (rotation*adjugate(rotation))[0, 1] == 0
    M = ExprMatrix.from_rows([[sqrt(2), 1], [1, sqrt(2)]])
    assert det(M) == 1 and charpoly(M, x).subs(x, sqrt(2) + 1).expand() == 0
    assert det(ExprMatrix.from_rows([[I, 1], [1, I]])) == -2
    assert det(ExprMatrix.from_rows([[sqrt(2), I], [I, sqrt(2)]])) == 3


def test_pivots_are_certified() -> None:
    rotation = ExprMatrix.from_rows([[cos(t), -sin(t)], [sin(t), cos(t)]])
    inverted = inverse(rotation)
    product = _sympy_matrix(rotation)*_sympy_matrix(inverted)
    assert all(sympy.simplify(product[i, j] - (1 if i == j else 0)) == 0 for i in range(2) for j in range(2))
    assert rank(rotation) == 2
    # the second pivot is sin(t)**2 + cos(t)**2 - 1: zero, though not as a polynomial (these operations raised
    # NotImplementedError; test_pivot_proved_zero_by_a_relation)
    hidden = ExprMatrix.from_rows([[sin(t)**2 + cos(t)**2, 1], [1, 1]])
    assert det(hidden) == sin(t)**2 + cos(t)**2 - 1
    assert rank(hidden) == 1


def test_larger_determinant() -> None:
    # 8 x 8 with entries a*x + b*y + c: SymPy needs tens of seconds
    rnd = random.Random(0)
    M = ExprMatrix(8, 8, [rnd.randint(-3, 3)*x + rnd.randint(-3, 3)*y + rnd.randint(-3, 3) for _ in range(64)])
    determinant = det(M)
    S = _sympy_matrix(M)
    points: list[tuple[sympy.Expr, sympy.Expr]] = [(sympy.Integer(2), sympy.Integer(-3)), (sympy.Rational(1, 2), sympy.Integer(5))]
    for p, q in points:
        sx, sy = sympy.Symbol('x'), sympy.Symbol('y')
        assert to_sympy(determinant).subs(sx, p).subs(sy, q) == S.subs(sx, p).subs(sy, q).det()
    assert sympy.Poly(to_sympy(determinant), *sympy.symbols('x y')).total_degree() <= 8


def test_pseudoinverse() -> None:
    rnd = random.Random(8)
    for trial in range(25):
        n, m = rnd.randint(1, 4), rnd.randint(1, 4)
        rows = [[rnd.randint(-2, 2) for _ in range(m)] for _ in range(n)]
        if trial % 3 == 0 and n > 1:
            rows[-1] = [2*e for e in rows[0]]
        M = ExprMatrix.from_rows(rows)
        S = sympy.Matrix(rows)
        P = _sympy_matrix(pseudoinverse(M))
        # the four Penrose conditions
        assert S*P*S == S and P*S*P == P and (S*P).T == S*P and (P*S).T == P*S
    # parameters: the generic rank, with the case x = 1 where it drops to 1
    A = ExprMatrix.from_rows([[x, 1], [1, x], [x, x]])
    pseudo = pseudoinverse(A)
    for value in (Integer(1), Integer(2), Rational(-1, 3)):
        S, P = _sympy_matrix(A.subs(x, value)), _sympy_matrix(pseudo.subs(x, value))
        assert _same(S*P*S, S) and _same(P*S*P, P) and _same((S*P).T, S*P) and _same((P*S).T, P*S)
    assert pseudoinverse(ExprMatrix.zeros(2, 3)) == ExprMatrix.zeros(3, 2)
    square = ExprMatrix.from_rows([[2, 1], [1, 1]])
    assert pseudoinverse(square) == inverse(square) == square.pinv()


def test_imaginary_unit_is_exact() -> None:
    rnd = random.Random(9)

    def entry(parameter: bool) -> Expr:
        choices: list[Expr] = [Integer(0), Integer(1), I, 1 + I, 2 - I, -I, Rational(1, 2) + I/3]
        if parameter:
            choices += [x, x*I, x + I, 1/(x - I)]
        return rnd.choice(choices)

    for trial in range(30):
        n, m = rnd.randint(1, 3), rnd.randint(1, 4)
        M = ExprMatrix(n, m, [entry(trial % 2 == 1) for _ in range(n*m)])
        if trial % 5 == 0 and n > 1:
            # a row which is I times another one
            M = ExprMatrix(n, m, list(M.entries[:m]) + [I*e for e in M.entries[:m]] + list(M.entries[2*m:]))
        S = _sympy_matrix(M)
        expected, pivots = S.rref(simplify=True)
        reduced, found = rref(M)
        assert found == tuple(pivots) and rank(M) == len(pivots)
        assert _same(_sympy_matrix(reduced), expected)
        for v in nullspace(M):
            assert _same(S*_sympy_matrix(v), sympy.zeros(n, 1))
        assert len(nullspace(M)) == m - len(pivots)
        if n == m:
            assert sympy.simplify(to_sympy(det(M)) - S.det()) == 0
            assert sympy.simplify(to_sympy(charpoly(M, t)) - S.charpoly(sympy.Symbol('t')).as_expr()) == 0
            assert _same(_sympy_matrix(adjugate(M)), S.adjugate())
            if len(pivots) == n:
                assert _same(S*_sympy_matrix(inverse(M)), sympy.eye(n))
            else:
                with pytest.raises(ValueError):
                    inverse(M)
        B = ExprMatrix(n, 1, [entry(False) for _ in range(n)])
        solution = linear_solve(M, B)
        consistent = S.row_join(_sympy_matrix(B)).rref(simplify=True)[1][-1:] != (m,)
        assert (solution is not None) == consistent
        if solution is not None:
            assert _same(S*_sympy_matrix(solution.particular), _sympy_matrix(B))
    # the hidden zero 1 + I**2 is seen without the zero test
    assert rank(ExprMatrix.from_rows([[1, I], [I, -1]])) == 1
    assert nullspace(ExprMatrix.from_rows([[1, I], [I, -1]])) == [ExprMatrix.column([-I, 1])]
    assert inverse(ExprMatrix.from_rows([[0, -I], [I, 0]])) == ExprMatrix.from_rows([[0, -I], [I, 0]])


def test_square_roots_are_exact() -> None:
    rnd = random.Random(10)
    two, three = Integer(2), Integer(3)
    choices: list[Expr] = [Integer(0), Integer(1), sqrt(two), sqrt(three), sqrt(Integer(6)), 1 + sqrt(two), I*sqrt(three),
                           sqrt(Rational(1, 2)), sqrt(Integer(8)) - 1, x, x*sqrt(two), Integer(-2), 1/(x + sqrt(three))]
    for trial in range(25):
        n, m = rnd.randint(1, 3), rnd.randint(1, 3)
        entries = [rnd.choice(choices) for _ in range(n*m)]
        if trial % 4 == 0 and n > 1:
            # a row which is sqrt(2) + sqrt(3) times another one
            entries[m:2*m] = [((sqrt(two) + sqrt(three))*e).expand() for e in entries[:m]]
        M = ExprMatrix(n, m, entries)
        S = _sympy_matrix(M)
        expected_rank = S.rank(simplify=True)
        assert rank(M) == expected_rank
        reduced, pivots = rref(M)
        R = _sympy_matrix(reduced)
        assert len(pivots) == expected_rank
        # the echelon form has the same row space: stacking does not raise the rank
        assert S.col_join(R).rank(simplify=True) == expected_rank
        for v in nullspace(M):
            product = S*_sympy_matrix(v)
            assert all(sympy.simplify(product[i, 0]) == 0 for i in range(n))
        assert len(nullspace(M)) == m - expected_rank
        if n == m:
            assert sympy.simplify(to_sympy(det(M)) - S.det()) == 0
            if expected_rank == n:
                product = S*_sympy_matrix(inverse(M))
                assert all(sympy.simplify(product[i, j] - (1 if i == j else 0)) == 0 for i in range(n) for j in range(n))
    hidden = ExprMatrix.from_rows([[sqrt(two), sqrt(three)], [sqrt(Integer(6)), 3]])
    assert det(hidden) == 0 and rank(hidden) == 1 and nullspace(hidden) == [ExprMatrix.column([-sqrt(Integer(6))/2, 1])]
    hadamard = ExprMatrix.from_rows([[1, 1], [1, -1]])/sqrt(two)
    assert inverse(hadamard) == hadamard and det(hadamard) == -1


def test_pseudoinverse_of_complex_matrices() -> None:
    # the conjugate transpose, not the transpose: [[1], [2*I]] gave [[-1/3, -2*I/3]] and [[1, I], [I, -1]] raised
    # "singular" (sympy/sympy#30900 M2-2, M2-5 are the same slip in SymPy's QRsolve and sparse least squares)
    assert pseudoinverse(ExprMatrix.from_rows([[1], [2*I]])) == ExprMatrix.from_rows([[Rational(1, 5), -2*I/5]])
    zero: Expr = Integer(0)
    one, two = zero + 1, zero + 2
    cases: list[list[list[Expr]]] = [[[one, I], [I, -one]], [[one], [2*I]], [[one, I], [I, two]],
                                     [[1 + I, two, zero], [zero, I, 3 - I]], [[I, one], [one, -I], [two, zero]],
                                     [[zero, zero], [zero, zero]]]
    for rows in cases:
        M = ExprMatrix.from_rows(rows)
        P = pseudoinverse(M)
        S, T = _sympy_matrix(M), _sympy_matrix(P)
        # the four conditions of Moore and Penrose
        assert (S*T*S - S).applyfunc(sympy.expand) == sympy.zeros(*S.shape)
        assert (T*S*T - T).applyfunc(sympy.expand) == sympy.zeros(*T.shape)
        assert ((S*T).H - S*T).applyfunc(sympy.expand) == sympy.zeros(S.rows, S.rows)
        assert ((T*S).H - T*S).applyfunc(sympy.expand) == sympy.zeros(S.cols, S.cols)


def test_matrix_data_is_checked() -> None:
    M = ExprMatrix.from_rows([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        ExprMatrix(-1, -1, [1])
    with pytest.raises(ValueError):
        ExprMatrix.from_rows([[1, 2], []])
    # these wrote and read the entries of another row
    for i, j in ((0, 2), (-1, 0), (2, 0), (0, -1)):
        with pytest.raises(IndexError):
            M.with_entry(i, j, 9)
    with pytest.raises(IndexError):
        M.row(2)
    with pytest.raises(IndexError):
        M.row(-1)
    assert M.with_entry(1, 0, 9) == ExprMatrix.from_rows([[1, 2], [9, 4]]) and M.row(1) == (Integer(3), Integer(4))


def _floats(rows: list[list[float]]) -> ExprMatrix:
    return ExprMatrix.from_rows([[Float(v) for v in row] for row in rows])


def _close(e: Expr, value: complex, tolerance: float = 1e-12) -> bool:
    return abs(complex(e) - value) <= tolerance*max(1.0, abs(value))


def test_float_entries_are_exact_numbers() -> None:
    # sympy/sympy#30900 (M3-3, M3-5) and sympy/sympy#6420: a float was a kernel of the polynomial ring (a variable),
    # so that rank, rref, nullspace, inverse and linear_solve raised NotImplementedError('the pivot 0 is not proved
    # nonzero') for every matrix of floats with a zero pivot. Now the floats are the rational numbers they store
    singular = _floats([[1.0*(i + 1)*(j + 1) for j in range(3)] for i in range(3)])
    assert rank(singular) == 1
    echelon, pivots = rref(singular)
    assert pivots == (0,)
    assert [complex(e) for e in echelon.entries] == [1, 2, 3, 0, 0, 0, 0, 0, 0]
    # an exact zero of the echelon form is the integer, not a float
    assert echelon[1, 0] == Integer(0) and isinstance(echelon[0, 0], Float)
    assert det(singular) == 0
    assert len(nullspace(singular)) == 2
    for vector in nullspace(singular):
        assert all(e == 0 for e in (singular * vector).entries)
    with pytest.raises(ValueError):
        inverse(singular)
    # 0.2 is twice 0.1 and 0.6 twice 0.3 as floats: rank 1, exactly
    assert rank(_floats([[0.1, 0.2], [0.3, 0.6]])) == 1
    # the floats of 0.1, 0.7, 0.3, 2.1 are not proportional: the determinant is that of the numbers stored
    # (4.16e-17, where floating point arithmetic gives 2.78e-17), and no tolerance makes the rank 1
    near = _floats([[0.1, 0.7], [0.3, 2.1]])
    exact = Fraction(0.1)*Fraction(2.1) - Fraction(0.7)*Fraction(0.3)
    assert exact != 0 and rank(near) == 2
    assert _close(det(near), float(exact), 1e-14)
    assert _close(inverse(near)[0, 0], float(Fraction(2.1)/exact))


def test_float_linear_system_of_sympy_6420() -> None:
    # sympy/sympy#6420: SymPy's linsolve gives EmptySet for this consistent system with floats (its RR elimination
    # takes a rounding error for a pivot); here it raised NotImplementedError. The solution is (0, -60, 160)
    A = ExprMatrix.from_rows([[0, Float(15.0), Float(10.0)], [1, 1, 1], [0, Float(10.0), Float(5.0)], [Float(-5.0), 0, 0]])
    B = ExprMatrix.column([Float(700.0), Float(100.0), Float(200.0), 0])
    solution = linear_solve(A, B)
    assert solution is not None and solution.is_unique
    assert [complex(e) for e in solution.particular.entries] == [0, -60, 160]
    assert A.solve(B) == solution.particular
    # an inconsistent system of floats has no solution
    assert linear_solve(_floats([[1.0, 2.0], [2.0, 4.0]]), ExprMatrix.column([Float(1.0), Float(3.0)])) is None


def test_float_matrices_against_exact_arithmetic() -> None:
    rng = random.Random(11)
    for n in (2, 3, 4):
        rows = [[rng.uniform(-2, 2) for _ in range(n)] for _ in range(n)]
        M = _floats(rows)
        exact = sympy.Matrix(n, n, [sympy.Rational(Fraction(v).numerator, Fraction(v).denominator) for row in rows for v in row])
        assert _close(det(M), complex(exact.det()))
        inverted, reference = inverse(M), exact.inv()
        assert all(_close(inverted[i, j], complex(reference[i, j]), 1e-10) for i in range(n) for j in range(n))
        adjoint, reference = adjugate(M), exact.adjugate()
        assert all(_close(adjoint[i, j], complex(reference[i, j]), 1e-10) for i in range(n) for j in range(n))
        coefficients = charpoly_coefficients(M)
        reference_coefficients = exact.charpoly().all_coeffs()
        assert all(_close(c, complex(r), 1e-10) for c, r in zip(coefficients, reference_coefficients))
        assert rank(M) == n and nullspace(M) == []
        wide = ExprMatrix(n - 1, n, M.entries[:n*(n - 1)])
        product = wide * pseudoinverse(wide)
        assert all(_close(product[i, j], 1.0 if i == j else 0.0, 1e-9) for i in range(n - 1) for j in range(n - 1))


def test_floats_with_symbols_and_precision() -> None:
    M = ExprMatrix.from_rows([[x, Float(0.5)], [Float(0.25), x]])
    assert det(M) == x**2 - Float(0.125)
    assert rank(M) == 2
    assert float_precision([M]) == 15 and float_precision([ExprMatrix.eye(2)]) is None
    assert exact_matrix(M) == ExprMatrix.from_rows([[x, Rational(1, 2)], [Rational(1, 4), x]])
    # the precision of the result is the largest of the entries
    high = ExprMatrix.from_rows([[Float('0.1', 30), 1], [1, 3]])
    value = det(high)
    assert isinstance(value, Float) and value.dps == 30
    assert str(value) == '-0.700000000000000000000000000000'
    assert approximate(Rational(1, 3)*x, 15) == Float(Rational(1, 3))*x


def test_conjugate_transpose() -> None:
    # sympy/sympy#30900 M2-2, M2-5: the function which pseudoinverse and singular_values use for matrices with I
    # (they used the transpose); equations.adjoint is the same function
    from sympy_extras.matrices.equations import adjoint
    from sympy_extras.matrices.linalg import conjugate_transpose
    M = ExprMatrix.from_rows([[1 + I, 2, 0], [0, -I, 3]])
    expected = ExprMatrix.from_rows([[1 - I, 0], [2, I], [0, 3]])
    assert conjugate_transpose(M) == expected and adjoint(M) == expected
    assert conjugate_transpose(conjugate_transpose(M)) == M
    real = ExprMatrix.from_rows([[1, 2], [3, 4]])
    assert conjugate_transpose(real) == real.transpose()
    # the Gram matrix of the conjugate transpose is Hermitian (that of the transpose is not)
    gram = conjugate_transpose(M)*M
    assert [e.expand() for e in conjugate_transpose(gram).entries] == [e.expand() for e in gram.entries]


def test_rref_of_an_invertible_float_matrix() -> None:
    # sympy/sympy#30900 M3-3 (second pass): the echelon form of a matrix of floats is written with floats, the
    # pivots those of the numbers stored
    echelon, pivots = rref(_floats([[0.5, 1.5], [0.25, 2.0]]))
    assert pivots == (0, 1)
    assert echelon == ExprMatrix.from_rows([[Float(1.0), 0], [0, Float(1.0)]])
    assert isinstance(echelon[0, 0], Float) and isinstance(echelon[1, 1], Float)


def _is_pseudoinverse(M: ExprMatrix, P: ExprMatrix) -> bool:
    """The four conditions of Moore and Penrose, exactly (real entries)."""
    def vanishes(A: ExprMatrix) -> bool:
        return all(normal(e) == 0 for e in A.entries)

    MP, PM = M*P, P*M
    return vanishes(MP*M - M) and vanishes(PM*P - P) and vanishes(MP.transpose() - MP) and vanishes(PM.transpose() - PM)


def test_pseudoinverse_at_the_values_where_the_rank_drops() -> None:
    # pseudoinverse([[1, 0], [0, a]]) was [[1, 0], [0, 1/a]], undefined at a = 0 where the pseudoinverse is
    # [[1, 0], [0, 0]]: the generic rank was taken for every a; the values where the rank drops are cases now
    a = Symbol('a')
    cases: list[tuple[list[list[Expr]], list[Expr]]] = [
        ([[Integer(1), Integer(0)], [Integer(0), a]], [Integer(0)]),
        ([[a, Integer(1)], [Integer(1), a]], [Integer(1), Integer(-1)]),
        ([[Integer(1), a], [Integer(1), Integer(1)], [Integer(0), a - 1]], [Integer(1)]),
        ([[a, Integer(0), Integer(1)], [Integer(0), a, Integer(0)]], [Integer(0)]),
        ([[a**2 - 2, Integer(1)], [Integer(0), Integer(0)]], [sqrt(2), -sqrt(2)]),
    ]
    for rows, special in cases:
        M = ExprMatrix.from_rows(rows)
        P = pseudoinverse(M)
        for value in special + [Integer(3), Rational(-2, 7)]:
            assert _is_pseudoinverse(M.subs(a, value), P.subs(a, value)), (rows, value)
    # the generic value is unchanged, and a matrix whose rank never drops gets no case
    assert pseudoinverse(ExprMatrix.from_rows([[1, 0], [0, a]])).subs(a, 2) == ExprMatrix.from_rows([[1, 0], [0, Rational(1, 2)]])
    assert pseudoinverse(ExprMatrix.from_rows([[1, a]])) == ExprMatrix.from_rows([[1/(a**2 + 1)], [a/(a**2 + 1)]])


def test_singular_matrix_with_cube_roots() -> None:
    # 2**(1/3) and 2**(2/3) were independent kernels: the elimination of a singular matrix chose the
    # pivot 2 - 2**(1/3)*2**(2/3), and every operation raised "the pivot 0 is not proved nonzero"
    import mpmath
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core.power import pow
    from sympy_extras.matrices.decompositions import lu
    c, c2 = pow(Integer(2), Rational(1, 3)), pow(Integer(2), Rational(2, 3))
    M = ExprMatrix.from_rows([[1, c], [c2, 2]])
    assert det(M) == 0 and rank(M) == 1
    echelon, pivots = rref(M)
    assert pivots == (0,) and list(echelon.row(1)) == [0, 0]
    (v,) = nullspace(M)
    assert all(e == 0 for e in (M*v).entries) and v.entries != [0, 0]
    decomposition = lu(M)
    assert decomposition.rank == 1 and all(e == 0 for e in (decomposition.L*decomposition.U - decomposition.P*M).entries)
    # an invertible one: the inverse against mpmath
    A = ExprMatrix.from_rows([[1, c], [c, 2]])
    B = inverse(A)
    m = mpmath.matrix([[1, mpmath.cbrt(2)], [mpmath.cbrt(2), 2]])**-1
    for i in range(2):
        for j in range(2):
            value = reliable_complex(B[i, j], 15)
            assert value is not None and abs(value - complex(m[i, j])) < 1e-12
    # with a symbol, the fourth root of 3 and I: rank 2 (the second row is 2**(2/3) times the first)
    x = Symbol('x')
    q = pow(Integer(3), Rational(1, 4))
    N = ExprMatrix.from_rows([[x, c, q], [c2*x, 2, c2*q], [1, I, 3]])
    assert rank(N) == 2 and det(N) == 0


def test_pivot_zero_by_a_relation_is_named() -> None:
    # the message printed the pivot as 0 ("the pivot 0 is not proved nonzero"): it names the pivot in the kernels
    # (it is raised when the elimination over the field of the structure theorem does not decide either)
    from sympy_extras.core import Add, Mul
    from sympy_extras.core.power import pow
    from sympy_extras.matrices.linalg import _pivot_message
    r, r2 = pow(Integer(-2), Rational(1, 3)), pow(Integer(-2), Rational(2, 3))
    assert 'is zero by a relation between the kernels' in _pivot_message(Add(Integer(-2), Mul(Integer(-1), r, r2)),
                                                                         Integer(0))
    # the matrix of that pivot: rank 1, as (-2)**(1/3)*(-2)**(2/3) = -2 (it raised NotImplementedError)
    R = ExprMatrix.from_rows([[1, r], [r2, -2]])
    assert rank(R) == 1 and rref(R) == (ExprMatrix.from_rows([[1, r], [0, 0]]), (0,))


def test_pivot_proved_zero_by_a_relation() -> None:
    # sympy/sympy#32190 MS8: [[1, 1], [1, sin(t)**2 + cos(t)**2]] is [[1, 1], [1, 1]], and SymPy's inv(method='ADJ')
    # divided the adjugate by the determinant sin(t)**2 + cos(t)**2 - 1. Here the second pivot of the elimination
    # over ZZ[sin(t), cos(t)], that determinant, is proved zero by the structure theorem, and rank, rref, nullspace,
    # inverse and linear_solve raised NotImplementedError. The pivots are now found over the field of an elementary
    # tower, where the relation holds
    from sympy_extras.simplify.structure import is_zero
    c = sin(t)**2 + cos(t)**2
    C = ExprMatrix.from_rows([[1, 1], [1, c]])
    assert rank(C) == 1 and C.rank() == 1
    assert rref(C) == (ExprMatrix.from_rows([[1, 1], [0, 0]]), (0,))
    (v,) = nullspace(C)
    assert v == ExprMatrix.column([-1, 1]) and all(is_zero(e) for e in (C*v).entries)
    with pytest.raises(ValueError, match='singular'):
        inverse(C)
    with pytest.raises(ValueError):
        C.inv()
    assert linear_solve(C, ExprMatrix.column([1, 2])) is None
    solution = linear_solve(C, ExprMatrix.column([3, 3]))
    assert solution is not None and solution.particular == ExprMatrix.column([3, 0])
    assert list(solution.nullspace) == [ExprMatrix.column([-1, 1])]
    # the pseudoinverse of the matrix of ones, 1/4 everywhere (Moore-Penrose: A A^+ A = A)
    assert pseudoinverse(C) == ExprMatrix(2, 2, [Rational(1, 4)]*4)
    # sympy/sympy#32190 MS12: the pseudoinverse of a vector which is zero by a relation is zero; SymPy divided by
    # 2*s (1e128 at t = 1); here it raised NotImplementedError
    s = c - 1
    assert pseudoinverse(ExprMatrix.from_rows([[s, s]])) == ExprMatrix.zeros(2, 1)
    assert ExprMatrix.column([s, s]).pinv() == ExprMatrix.zeros(1, 2)
    assert rank(ExprMatrix.from_rows([[s, s]])) == 0 and rref(ExprMatrix.from_rows([[s, s]]))[1] == ()
    # an invertible matrix whose first pivot is zero by the relation: the inverse is [[-1, 1], [1, 0]]
    H = ExprMatrix.from_rows([[s, 1], [1, 1], [0, 1]])
    assert rank(H) == 2
    found = linear_solve(H, ExprMatrix.column([1, 2, 1]))
    assert found is not None and found.is_unique and found.particular == ExprMatrix.column([1, 1])
    # rank 2 with a column of pivots skipped: rows [1, 2, 3] and [c, 2, 4] = [1, 2, 4]; the entry 2 of the echelon
    # form, 2/(4 - 3*c) as a quotient, is proved rational
    M = ExprMatrix.from_rows([[1, 2, 3], [c, 2, 4], [0, 0, 1]])
    assert rank(M) == 2
    assert rref(M) == (ExprMatrix.from_rows([[1, 2, 0], [0, 0, 1], [0, 0, 0]]), (0, 2))
    assert nullspace(M) == [ExprMatrix.column([-2, 1, 0])]
    assert linear_solve(M, ExprMatrix.column([1, 2, 0])) is None
    # a singular matrix with a symbolic null vector: (-cos(t)/sin(t), 1)
    T = ExprMatrix.from_rows([[sin(t), cos(t)], [-cos(t), sin(t) - 1/sin(t)]])
    assert rank(T) == 1
    (w,) = nullspace(T)
    assert all(is_zero(e) for e in (T*w).entries) and w[1, 0] == 1
