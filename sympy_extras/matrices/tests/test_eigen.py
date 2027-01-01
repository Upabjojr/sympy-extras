"""Eigenvalues and eigenvectors: the defining identity M v = lambda v
modulo the factor, SymPy's eigenvalues and multiplicities, and
diagonalisations multiplied back."""
from __future__ import annotations

import random
from fractions import Fraction

import mpmath
import pytest
import sympy

from sympy_extras.core import Float, I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr, ExprLike
from sympy_extras.interop import sympy_expr, to_sympy
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.eigen import (diagonalize, eigenspaces, eigenvalues, eigenvectors, is_diagonalizable, jordan_chains,
                                         jordan_form)
from sympy_extras.polys.domains import GF, QQ
from sympy_extras.polys.domains.quotientfield import QuotientField

a, b, x = Symbol('a'), Symbol('b'), Symbol('x')


def _sympy_matrix(M: ExprMatrix) -> sympy.Matrix:
    return sympy.Matrix(M.rows, M.cols, [to_sympy(e) for e in M.entries])


def _check_spaces(M: ExprMatrix) -> None:
    """Every basis vector satisfies M v = x v modulo the factor, the
    multiplicities add up to the size, and the dimensions are those of
    the kernels SymPy finds."""
    S = _sympy_matrix(M)
    sx = sympy.Symbol('x')
    spaces = eigenspaces(M, x)
    total = 0
    product = sympy.Integer(1)
    for space in spaces:
        factor = sympy_expr(to_sympy(space.factor))
        degree = sympy.Poly(factor, sx).degree()
        total += degree*space.multiplicity
        product *= factor**space.multiplicity
        assert 1 <= space.geometric_multiplicity <= space.multiplicity
        for vector in space.basis:
            v = _sympy_matrix(vector)
            residual = S*v - sx*v
            for entry in residual:
                numerator = sympy.fraction(sympy.together(entry))[0]
                assert sympy.rem(sympy.expand(numerator), factor, sx) == 0
    assert total == M.rows
    characteristic = S.charpoly(sx).as_expr()
    ratio = sympy.cancel(product/characteristic)
    assert sx not in ratio.free_symbols and ratio != 0


def _diagonalizable(S: sympy.Matrix) -> bool:
    """The squarefree part of the characteristic polynomial annihilates
    the matrix (SymPy's ``is_diagonalizable`` does not return on
    irreducible quartics)."""
    t = sympy.Symbol('t')
    characteristic = S.charpoly(t).as_poly()
    squarefree = sympy.quo(characteristic, sympy.gcd(characteristic, characteristic.diff(t)))
    total = sympy.zeros(S.rows, S.rows)
    for c in squarefree.all_coeffs():
        total = total*S + c*sympy.eye(S.rows)
    return bool(total.expand() == sympy.zeros(S.rows, S.rows))


def test_random_integer_matrices() -> None:
    rnd = random.Random(11)
    for trial in range(40):
        n = rnd.randint(1, 4)
        entries = [rnd.randint(-2, 2) for _ in range(n*n)]
        if trial % 4 == 0 and n > 1:
            # a repeated row: the eigenvalue zero, often defective
            entries[n:2*n] = entries[:n]
        M = ExprMatrix(n, n, entries)
        _check_spaces(M)
        assert is_diagonalizable(M) == _diagonalizable(_sympy_matrix(M))


def test_structured_matrices() -> None:
    # repeated eigenvalues with eigenspaces of several dimensions
    for rows in ([[2, 0, 0], [0, 2, 0], [0, 0, 3]], [[2, 1, 0], [0, 2, 0], [0, 0, 2]], [[2, 1, 0], [0, 2, 1], [0, 0, 2]],
                 [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], [[1, 2], [3, 4]]):
        M = ExprMatrix.from_rows(rows)
        _check_spaces(M)
        S = sympy.Matrix(rows)
        assert is_diagonalizable(M) == S.is_diagonalizable()
        expected = {sympy.simplify(k): v for k, v in S.eigenvals().items()}
        found = {sympy.simplify(to_sympy(k)): v for k, v in eigenvalues(M).items()}
        assert found == expected
        dimensions = sorted(len(vectors) for _, _, vectors in eigenvectors(M))
        assert dimensions == sorted(len(vectors) for _, _, vectors in S.eigenvects())


def test_parameters() -> None:
    for M in (ExprMatrix.from_rows([[a, b], [b, a]]), ExprMatrix.from_rows([[a, 1, 0], [0, a, 0], [0, 0, b]]),
              ExprMatrix.from_rows([[0, a], [b, 0]]), ExprMatrix.from_rows([[1/a, 1], [b, a/(b + 1)]]),
              ExprMatrix.from_rows([[a, 1, 0], [1, a, 1], [0, 1, a]])):
        _check_spaces(M)
    assert eigenvalues(ExprMatrix.from_rows([[a, b], [b, a]])) == {a - b: 1, a + b: 1}
    assert not is_diagonalizable(ExprMatrix.from_rows([[a, 1], [0, a]]))
    assert is_diagonalizable(ExprMatrix.from_rows([[a, 1], [0, b]]))
    from sympy_extras.functions import sin
    # (one function of a symbol counts as a new symbol; sin(a) and sin(2*a) are not independent: they were refused,
    # they are rational functions of tan(a/2) now, test_noon_ME.py; sin(a) and sin(a + 1) are refused)
    [space] = eigenspaces(ExprMatrix.from_rows([[sin(a), 1], [1, sin(2*a)]]), x)
    assert space.multiplicity == 1 and space.geometric_multiplicity == 1
    with pytest.raises(NotImplementedError):
        eigenspaces(ExprMatrix.from_rows([[sin(a), 1], [1, sin(a + 1)]]), x)


def test_diagonalize() -> None:
    rnd = random.Random(12)
    done = 0
    while done < 8:
        n = rnd.randint(2, 3)
        M = ExprMatrix(n, n, [rnd.randint(-2, 2) for _ in range(n*n)])
        S = _sympy_matrix(M)
        try:
            result = diagonalize(M)
        except NotImplementedError:
            continue
        assert (result is not None) == S.is_diagonalizable()
        if result is None:
            continue
        P, D = (_sympy_matrix(m) for m in result)
        assert sympy.simplify(P.det()) != 0
        difference = S*P - P*D
        assert all(sympy.simplify(sympy.expand(e)) == 0 for e in difference)
        done += 1
    P, D = (_sympy_matrix(m) for m in diagonalize(ExprMatrix.from_rows([[a, b], [b, a]])) or ())
    assert sympy.simplify(_sympy_matrix(ExprMatrix.from_rows([[a, b], [b, a]]))*P - P*D) == sympy.zeros(2, 2)


def test_unsolvable_factor() -> None:
    companion = ExprMatrix.from_rows([[0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])
    [space] = eigenspaces(companion, x)
    assert space.factor == x**5 - x - 1 and space.values() is None and space.geometric_multiplicity == 1
    assert is_diagonalizable(companion)
    # (NotImplementedError before the fifth pass on sympy/sympy#31275: the isolated roots now,
    # test_eigenvalues_as_isolated_roots; a factor with a symbol has none)
    assert len(eigenvalues(companion)) == 5
    with pytest.raises(NotImplementedError):
        eigenvalues(ExprMatrix.from_rows([[0, 0, 0, 0, a], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]))
    _check_spaces(companion)
    zero: Expr = Integer(0)
    assert eigenspaces(ExprMatrix(0, 0, []), x) == [] and eigenvalues(ExprMatrix.from_rows([[Rational(1, 2)]])) == {Rational(1, 2): 1}
    assert eigenvalues(ExprMatrix.from_rows([[zero]])) == {zero: 1}


def test_quotient_field() -> None:
    F = QuotientField(QQ, [Fraction(1), Fraction(0), Fraction(1), Fraction(-3)])
    rnd = random.Random(13)
    for _ in range(50):
        u = F.reduce([Fraction(rnd.randint(-5, 5)) for _ in range(3)])
        v = F.reduce([Fraction(rnd.randint(-5, 5)) for _ in range(3)])
        w = F.reduce([Fraction(rnd.randint(-5, 5)) for _ in range(3)])
        assert F.mul(u, F.add(v, w)) == F.add(F.mul(u, v), F.mul(u, w))
        assert F.mul(F.mul(u, v), w) == F.mul(u, F.mul(v, w))
        if u:
            assert F.mul(u, F.invert(u)) == F.one and F.exquo(F.mul(u, v), u) == v
    # GF(9) = GF(3)[t]/(t**2 + 1): the multiplicative group has order 8
    G = QuotientField(GF(3), [1, 0, 1])
    element = G.add(G.generator, G.one)
    assert G.pow(element, 8) == G.one and G.pow(element, 4) != G.one
    # a reducible modulus has zero divisors
    R = QuotientField(QQ, [Fraction(1), Fraction(0), Fraction(-1)])
    with pytest.raises(ValueError):
        R.invert(R.sub(R.generator, R.one))
    with pytest.raises(ValueError):
        QuotientField(QQ, [Fraction(2), Fraction(1)])


def _similar_to_blocks(rnd: random.Random, blocks: list[tuple[int, int]]) -> sympy.Matrix:
    """A matrix with the given Jordan blocks ``(eigenvalue, size)``,
    conjugated by a random unimodular integer matrix."""
    n = sum(size for _, size in blocks)
    J = sympy.zeros(n, n)
    position = 0
    for value, size in blocks:
        for i in range(size):
            J[position + i, position + i] = value
            if i:
                J[position + i - 1, position + i] = 1
        position += size
    P = sympy.eye(n)
    for _ in range(2*n):
        i, j = rnd.randrange(n), rnd.randrange(n)
        if i != j:
            P[i, :] = P[i, :] + rnd.choice([-1, 1])*P[j, :]
    return P*J*P.inv()


def test_jordan_form_of_planted_blocks() -> None:
    rnd = random.Random(21)
    cases = [[(2, 2), (2, 1)], [(1, 3)], [(0, 2), (0, 2)], [(3, 1), (3, 1), (-1, 2)], [(2, 3), (2, 1), (5, 1)],
             [(1, 2), (1, 2), (1, 1)], [(0, 4)], [(7, 1)], [(-2, 2), (4, 3)]]
    for blocks in cases:
        S = _similar_to_blocks(rnd, blocks)
        M = ExprMatrix(S.rows, S.cols, [int(S[i, j]) for i in range(S.rows) for j in range(S.cols)])
        found: list[tuple[int, int]] = []
        for group in jordan_chains(M, x):
            [value] = sympy.solve(sympy_expr(to_sympy(group.factor)), sympy.Symbol('x'))
            found.extend((int(value), size) for size in group.block_sizes)
            assert sum(group.block_sizes) == group.multiplicity
        assert sorted(found) == sorted(blocks)
        P, J = (_sympy_matrix(m) for m in jordan_form(M))
        assert S*P == P*J and P.det() != 0
        assert all(J[i, j] == 0 for i in range(S.rows) for j in range(S.rows) if j not in (i, i + 1))
        assert all(J[i, i + 1] in (0, 1) for i in range(S.rows - 1))


def test_jordan_form_irrational_and_parameters() -> None:
    # a 4 x 4 matrix with minimal polynomial (x**2 - 2)**2: two blocks of size two for sqrt(2) and -sqrt(2)
    C = sympy.Matrix([[0, 2], [1, 0]])
    S = sympy.Matrix(sympy.BlockMatrix([[C, sympy.eye(2)], [sympy.zeros(2, 2), C]]))
    M = ExprMatrix(4, 4, [int(S[i, j]) for i in range(4) for j in range(4)])
    [group] = jordan_chains(M, x)
    assert group.factor == x**2 - 2 and group.multiplicity == 2 and group.block_sizes == [2]
    P, J = (_sympy_matrix(m) for m in jordan_form(M))
    assert sympy.simplify(S*P - P*J) == sympy.zeros(4, 4) and sympy.simplify(P.det()) != 0
    assert sorted(J[i, i + 1] for i in range(3)) == [0, 1, 1]
    # parameters
    A = ExprMatrix.from_rows([[a, 1, 0], [0, a, 0], [0, 0, b]])
    groups = jordan_chains(A, x)
    assert sorted(g.block_sizes for g in groups) == [[1], [2]]
    P, J = (_sympy_matrix(m) for m in jordan_form(A))
    assert sympy.simplify(_sympy_matrix(A)*P - P*J) == sympy.zeros(3, 3) and sympy.simplify(P.det()) != 0
    # a diagonalisable matrix: the Jordan form is diagonal
    D = ExprMatrix.from_rows([[a, b], [b, a]])
    assert all(size == [1] for size in (g.block_sizes for g in jordan_chains(D, x)))
    # the structure without the roots
    companion = ExprMatrix.from_rows([[0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])
    assert [g.block_sizes for g in jordan_chains(companion, x)] == [[1]]
    with pytest.raises(NotImplementedError):
        jordan_form(ExprMatrix.from_rows([[0, 0, 0, 0, a], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]))


def test_imaginary_unit() -> None:
    # the Pauli matrices and a Hermitian matrix: real eigenvalues, found over QQ(i)
    pauli_y = ExprMatrix.from_rows([[0, -I], [I, 0]])
    assert eigenvalues(pauli_y) == {Integer(-1): 1, Integer(1): 1}
    hermitian = ExprMatrix.from_rows([[2, 1 - I], [1 + I, 3]])
    assert eigenvalues(hermitian) == {Integer(1): 1, Integer(4): 1}
    assert eigenvalues(ExprMatrix.from_rows([[a, I], [-I, a]])) == {a - 1: 1, a + 1: 1}
    rnd = random.Random(31)
    choices = [Integer(0), Integer(1), I, 1 + I, -I, 2 - I, Integer(-1)]
    done = 0
    while done < 15:
        n = rnd.randint(2, 3)
        M = ExprMatrix(n, n, [rnd.choice(choices) for _ in range(n*n)])
        S = _sympy_matrix(M)
        sx = sympy.Symbol('x')
        spaces = eigenspaces(M, x)
        characteristic = S.charpoly(sx).as_expr()
        product = sympy.Integer(1)
        for space in spaces:
            factor = sympy_expr(to_sympy(space.factor))
            product *= factor**space.multiplicity
            for vector in space.basis:
                v = _sympy_matrix(vector)
                residual = S*v - sx*v
                for i in range(n):
                    numerator = sympy.fraction(sympy.together(residual[i, 0]))[0]
                    assert sympy.rem(sympy.expand(numerator), factor, sx, extension=sympy.I) == 0
        ratio = sympy.simplify(product/characteristic)
        assert sx not in ratio.free_symbols and ratio != 0
        assert sum(sympy.degree(sympy_expr(to_sympy(space.factor)), sx)*space.multiplicity for space in spaces) == n
        assert is_diagonalizable(M) == _diagonalizable(S)
        try:
            P, J = (_sympy_matrix(m) for m in jordan_form(M))
        except NotImplementedError:
            continue
        difference = S*P - P*J
        assert all(sympy.simplify(sympy.expand(difference[i, j])) == 0 for i in range(n) for j in range(n))
        assert sympy.simplify(P.det()) != 0
        done += 1
    # a Jordan block with a complex eigenvalue
    P, J = (_sympy_matrix(m) for m in jordan_form(ExprMatrix.from_rows([[I, 1], [0, I]])))
    assert J == sympy.Matrix([[sympy.I, 1], [0, sympy.I]])


def test_square_roots() -> None:
    from sympy_extras.functions import sqrt
    two = Integer(2)
    hadamard = ExprMatrix.from_rows([[1, 1], [1, -1]])/sqrt(two)
    assert eigenvalues(hadamard) == {Integer(-1): 1, Integer(1): 1}
    S = _sympy_matrix(hadamard)
    for value, _, vectors in eigenvectors(hadamard):
        for v in vectors:
            residual = S*_sympy_matrix(v) - to_sympy(value)*_sympy_matrix(v)
            assert all(sympy.simplify(residual[i, 0]) == 0 for i in range(2))
    # sqrt(2) cancels in the characteristic polynomial x**2 - 2*x - 1... of [[1, sqrt(2)], [sqrt(2), 1]]
    M = ExprMatrix.from_rows([[1, sqrt(two)], [sqrt(two), 1]])
    assert set(eigenvalues(M)) == {1 - sqrt(two), 1 + sqrt(two)}
    P, J = (_sympy_matrix(m) for m in jordan_form(M))
    difference = _sympy_matrix(M)*P - P*J
    assert all(sympy.simplify(difference[i, j]) == 0 for i in range(2) for j in range(2))
    # NotImplementedError before ("its factorisation over the field they generate is needed"): the
    # roots of x**2 - sqrt(2)*x - 1 are (sqrt(2) -+ sqrt(6))/2
    assert set(eigenvalues(ExprMatrix.from_rows([[sqrt(two), 1], [1, 0]]))) == \
        {(sqrt(two) - sqrt(Integer(6)))/2, (sqrt(two) + sqrt(Integer(6)))/2}


def _floats(rows: list[list[float]]) -> ExprMatrix:
    return ExprMatrix.from_rows([[Float(v) for v in row] for row in rows])


def test_float_jordan_block_is_not_diagonalizable() -> None:
    # sympy/sympy#30900 M3-5: SymPy returns two "independent" eigenvectors ([-1.0, 2.46e-32]) for the Jordan block
    # [[1.0, 1.0], [0, 1.0]], is_diagonalizable() True and a P with det 2.46e-32; here every function raised
    # NotImplementedError (a float was a kernel). The structure is now the exact one of the numbers stored
    M = _floats([[1.0, 1.0], [0.0, 1.0]])
    assert eigenvalues(M) == {Float(1.0): 2}
    [(value, multiplicity, vectors)] = eigenvectors(M)
    assert value == Float(1.0) and multiplicity == 2 and len(vectors) == 1
    assert [complex(e) for e in vectors[0].entries] == [1, 0]
    assert is_diagonalizable(M) is False
    assert diagonalize(M) is None
    P, J = jordan_form(M)
    assert [complex(e) for e in J.entries] == [1, 1, 0, 1]
    assert [complex(e) for e in (M*P - P*J).entries] == [0, 0, 0, 0]
    [space] = eigenspaces(M, x)
    assert space.multiplicity == 2 and space.geometric_multiplicity == 1
    assert [chains.block_sizes for chains in jordan_chains(M, x)] == [[2]]


def test_float_eigenvalues_of_any_degree() -> None:
    # the eigenvalues of a matrix of floats are the exactly isolated roots of its characteristic polynomial: no
    # radicals are needed (a generic 5 by 5 matrix has an irreducible quintic)
    rng = random.Random(5)
    for n in (2, 3, 5):
        rows = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
        M = _floats(rows)
        found = eigenvalues(M)
        assert sum(found.values()) == n
        polynomial = sympy.Matrix(n, n, [sympy.Rational(Fraction(v).numerator, Fraction(v).denominator)
                                         for row in rows for v in row]).charpoly()
        expected = sorted((complex(r) for r in sympy.Poly(polynomial.as_expr()).nroots(n=20)), key=lambda z: (z.real, z.imag))
        values = [complex(v) for v in found]
        assert len(values) == n and all(abs(u - v) < 1e-12 for u, v in zip(values, expected))
        for value, _, vectors in eigenvectors(M):
            [vector] = vectors
            residual = M*vector - vector*value
            assert all(abs(complex(e)) < 1e-10 for e in residual.entries)
        diagonalized = diagonalize(M)
        assert diagonalized is not None
        P, D = diagonalized
        assert all(abs(complex(e)) < 1e-10 for e in (M*P - P*D).entries)


def test_float_eigenvalues_exact_multiplicities() -> None:
    # 1.0*(i+1)*(j+1): rank 1, the eigenvalue 0 twice (exactly) and 14
    M = _floats([[1.0*(i + 1)*(j + 1) for j in range(3)] for i in range(3)])
    assert eigenvalues(M) == {Integer(0): 2, Float(14.0): 1}
    assert is_diagonalizable(M) is True
    # with a symbol: the exact parametric answer, written with floats
    P = ExprMatrix.from_rows([[x, Float(0.5)], [Float(0.5), x]])
    assert eigenvalues(P) == {x - Float(0.5): 1, x + Float(0.5): 1}


def test_gaussian_matrices_with_cubic_and_quartic_factors() -> None:
    # the eigenvalues, the eigenvectors, diagonalize and jordan_form of an exact matrix with I whose
    # characteristic polynomial has a factor of degree 3 or 4 which is irreducible over QQ(I) raised
    # NotImplementedError ("the roots are not expressed in radicals"): they are, by the formulas of Cardano and
    # of Ferrari with complex coefficients, checked against the roots numerically
    import mpmath
    from sympy_extras.matrices.functions import matrix_function
    x = Symbol('x')
    cubic = ExprMatrix.from_rows([[I, 1, 0], [2, 0, 1], [1, I, 3]])
    quartic = ExprMatrix.from_rows([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [I, 1, 0, 2]])
    for M in (cubic, quartic):
        n = M.rows
        assert [space.multiplicity for space in eigenspaces(M, x)] == [1]
        A = mpmath.matrix([[complex(M[i, j]) for j in range(n)] for i in range(n)])
        values = eigenvalues(M)
        assert len(values) == n and all(multiplicity == 1 for multiplicity in values.values())
        expected = [complex(v) for v in mpmath.eig(A)[0]]
        for value in values:
            assert not value.has(x) and min(abs(complex(value.evalf(30)) - w) for w in expected) < 1e-12
        for w in expected:
            assert min(abs(complex(value.evalf(30)) - w) for value in values) < 1e-12
        for value, multiplicity, vectors in eigenvectors(M):
            assert multiplicity == 1 and len(vectors) == 1
            column = mpmath.matrix([complex(vectors[0][i, 0].evalf(30)) for i in range(n)])
            assert mpmath.norm(A*column - complex(value.evalf(30))*column) < 1e-10*mpmath.norm(column)
        found = diagonalize(M)
        assert found is not None
        for P, D in (found, jordan_form(M)):
            Pn = mpmath.matrix([[complex(P[i, j].evalf(30)) for j in range(n)] for i in range(n)])
            Dn = mpmath.matrix([[complex(D[i, j].evalf(30)) for j in range(n)] for i in range(n)])
            assert mpmath.norm(Pn*Dn - A*Pn) < 1e-10 and abs(mpmath.det(Pn)) > 1e-8
    # a function of the matrix, on its spectrum
    inverse_of_shift = matrix_function(cubic, 1/(x + 5), x)
    shifted = mpmath.matrix([[complex(cubic[i, j]) + (5 if i == j else 0) for j in range(3)] for i in range(3)])
    value = mpmath.matrix([[complex(inverse_of_shift[i, j].evalf(30)) for j in range(3)] for i in range(3)])
    assert mpmath.norm(value*shifted - mpmath.eye(3)) < 1e-10
    # a factor of degree 5 has no such formulas, as over the rational numbers: its isolated roots
    # (test_eigenvalues_as_isolated_roots)
    quintic = ExprMatrix.from_rows([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [I, 1, 0, 0, 2]])
    assert len(eigenvalues(quintic)) == 5


def test_eigenvalues_as_isolated_roots() -> None:
    # sympy/sympy#31275 (matrices with I), fifth pass: the eigenvalues, eigenvectors, diagonalize and
    # jordan_form of an exact matrix whose characteristic polynomial has an irreducible factor of degree 5
    # or more, over QQ or over QQ(I), raised NotImplementedError ("the roots are not expressed in
    # radicals"): they are the isolated roots of the factor (for a factor with I, the roots of its norm
    # which are its own), as for a matrix of floats
    import mpmath
    from sympy_extras.polys.complexrootof import ComplexRootOf
    rational = ExprMatrix.from_rows([[0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]])
    gaussian = ExprMatrix.from_rows([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [I, 1, 0, 0, 2]])
    # a rational eigenvalue beside a quintic factor with I
    mixed = ExprMatrix.from_rows([[3, 0, 0, 0, 0, 0]] + [[0] + [gaussian[i, j] for j in range(5)] for i in range(5)])
    for M in (rational, gaussian, mixed):
        n = M.rows
        A = mpmath.matrix([[complex(M[i, j]) for j in range(n)] for i in range(n)])
        expected = [complex(v) for v in mpmath.eig(A)[0]]
        values = eigenvalues(M)
        assert len(values) == n and all(multiplicity == 1 for multiplicity in values.values())
        assert sum(1 for value in values if isinstance(value, ComplexRootOf)) == 5
        for w in expected:
            assert min(abs(complex(value.evalf(30)) - w) for value in values) < 1e-10
        for value, multiplicity, vectors in eigenvectors(M):
            assert multiplicity == 1 and len(vectors) == 1
            column = mpmath.matrix([complex(vectors[0][i, 0].evalf(30)) for i in range(n)])
            assert mpmath.norm(A*column - complex(value.evalf(30))*column) < 1e-9*mpmath.norm(column)
        found = diagonalize(M)
        assert found is not None
        for P, D in (found, jordan_form(M)):
            Pn = mpmath.matrix([[complex(P[i, j].evalf(30)) for j in range(n)] for i in range(n)])
            Dn = mpmath.matrix([[complex(D[i, j].evalf(30)) for j in range(n)] for i in range(n)])
            assert mpmath.norm(Pn*Dn - A*Pn) < 1e-9 and abs(mpmath.det(Pn)) > 1e-8
    # the roots in radicals are not replaced
    from sympy_extras.core import sqrt
    assert eigenvalues(ExprMatrix.from_rows([[0, 2], [1, 0]])) == {-sqrt(Integer(2)): 1, sqrt(Integer(2)): 1}


def test_eigen_of_a_quartic_with_gaussian_quadratic_factors() -> None:
    # the bug: eigenvals, eigenvects, jordan_form and diagonalize raised
    # CoercionFailed "the domain ZZ_I of 3 + sqrt(3)*I is not ported yet": the
    # characteristic polynomial x**4 + 6*x**3 + 16*x**2 + 12*x + 4 splits into
    # quadratics with the coefficients -3 +- sqrt(3)*I, a Poly over a domain the
    # native Poly does not take (fixed in roots_quartic); A v = lambda v at 30 digits
    import mpmath
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.matrices import ExprMatrix
    rows = [[-1, 0, 0, -3], [-2, -2, 0, 3], [3, 2, -1, 0], [3, 2, -1, -2]]
    A = ExprMatrix.from_rows(rows)
    assert sum(A.eigenvals().values()) == 4
    count = 0
    for value, _, vectors in A.eigenvects():
        lam = reliable_complex(value, 30)
        assert lam is not None
        for v in vectors:
            numbers = [reliable_complex(e, 30) for e in v.entries]
            assert all(c is not None for c in numbers)
            vector = mpmath.matrix([complex(c) if c is not None else 0j for c in numbers])
            residual = mpmath.matrix(rows) * vector - lam * vector
            assert mpmath.mnorm(residual, 1) < 1e-10 * mpmath.mnorm(vector, 1)
            count += 1
    assert count == 4
    P, J = A.diagonalize()
    assert all(J.entries[i*4 + j] == 0 for i in range(4) for j in range(4) if i != j)


def _mp(e: Expr) -> mpmath.mpc:
    """The value of a number at 60 digits (the core's reliable value)."""
    from sympy_extras._numeric import reliable_value
    value = reliable_value(e, 60)
    assert value is not None
    re, im = value.as_real_imag()
    return mpmath.mpc(mpmath.mpf(str(re)), mpmath.mpf(str(im)))


def _check_numerically(M: ExprMatrix) -> None:
    """At 50 digits: ``A v = lambda v`` for every eigenvector, the
    eigenvalues distinct and the roots of the characteristic polynomial
    with their multiplicities, and ``M P = P J`` with ``P`` invertible."""
    n = M.rows
    with mpmath.workdps(50):
        A = mpmath.matrix([[_mp(M[i, j]) for j in range(n)] for i in range(n)])
        tolerance = mpmath.mpf(10)**-40
        values: list[mpmath.mpc] = []
        total = 0
        for value, multiplicity, vectors in eigenvectors(M):
            lam = _mp(value)
            assert all(abs(lam - other) > tolerance for other in values)
            values.append(lam)
            total += multiplicity
            assert 1 <= len(vectors) <= multiplicity
            for v in vectors:
                vector = mpmath.matrix([_mp(v[i, 0]) for i in range(n)])
                assert mpmath.mnorm(vector, 1) > tolerance
                assert mpmath.mnorm(A*vector - lam*vector, 1) < tolerance*mpmath.mnorm(vector, 1)
        assert total == n
        point = mpmath.mpc('0.37', '0.11')
        product = mpmath.mpc(1)
        for (_, multiplicity, _), lam in zip(eigenvectors(M), values):
            product *= (point - lam)**multiplicity
        assert abs(product - mpmath.det(point*mpmath.eye(n) - A)) < tolerance
        P, J = jordan_form(M)
        Pn = mpmath.matrix([[_mp(P[i, j]) for j in range(n)] for i in range(n)])
        Jn = mpmath.matrix([[_mp(J[i, j]) for j in range(n)] for i in range(n)])
        assert mpmath.mnorm(A*Pn - Pn*Jn, 1) < tolerance and abs(mpmath.det(Pn)) > tolerance


def test_characteristic_polynomial_with_square_roots() -> None:
    # the bug: eigenvalues, eigenvectors and jordan_form raised NotImplementedError ("the characteristic
    # polynomial ... has irrational coefficients: its factorisation over the field they generate is
    # needed") for every matrix whose characteristic polynomial keeps a square root, even of degree 2
    # (x**2 - 3*x + 2 - sqrt(6)) or with rational roots ((x - 1)*(x - sqrt(2))); it is factored over
    # the number field now (Trager), and the roots of the factors are written in radicals (checked
    # numerically) or, without radicals, are the isolated roots of the norm which are their own
    from sympy_extras.core import sqrt
    s2, s3 = sqrt(Integer(2)), sqrt(Integer(3))
    zero, one = Integer(0), Integer(1)
    cases: list[list[list[ExprLike]]] = [[[one, s2], [s3, Integer(2)]],
             [[s2, one, zero], [zero, s2, one], [one, zero, zero]],
             [[s2, zero], [zero, one]],
             [[s2, one], [zero, s2]],                                     # a Jordan block of sqrt(2)
             [[s2*I, one], [one, s3]],                                    # splits over QQ(I, sqrt(2), sqrt(3))
             [[3, 1, -1], [-1, 3, 2*s2], [-1, 3, 3]],                     # three real roots, by Cardano
             [[1, 1 + s2, 0, s3], [0, 1, s2, 0], [1, 0, 2, 1], [s2, 0, 1, 0]],
             # x**5 - sqrt(2)*x - sqrt(2) - 1: no radicals, the roots of its norm of degree 10
             [[0, 0, 0, 0, 1 + s2], [1, 0, 0, 0, s2], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]]
    for rows in cases:
        _check_numerically(ExprMatrix.from_rows(rows))
    assert eigenvalues(ExprMatrix.from_rows([[s2, 0], [0, 1]])) == {one: 1, s2: 1}
    assert eigenvalues(ExprMatrix.from_rows([[s2, 1], [0, s2]])) == {s2: 2}
    # with a parameter: the roots a -+ 6**(1/4) of (x - a)**2 - sqrt(6), checked at a = 2/3
    M = ExprMatrix.from_rows([[a, s2], [s3, a]])
    assert set(eigenvalues(M)) == {a - Integer(6)**Rational(1, 4), a + Integer(6)**Rational(1, 4)}
    _check_numerically(M.subs(a, Rational(2, 3)))
    for value, _, vectors in eigenvectors(M):
        for v in vectors:
            residual = M*v - v*value
            assert all(sympy.simplify(to_sympy(e)) == 0 for e in residual.entries)


def test_factors_irreducible_over_the_field_of_the_entries() -> None:
    # the bug: a characteristic polynomial with rational coefficients was factored over QQ even when
    # the entries contain I or square roots, and the elimination over K[x]/(factor) failed with
    # ValueError "... are not coprime" on a factor which splits over the field of the entries:
    # x**2 + 1 for [[I, 0], [0, -I]], x**2 - 2 for [[-sqrt(2), 2*sqrt(2)], [0, sqrt(2)]]
    from sympy_extras.core import sqrt
    s2 = sqrt(Integer(2))
    cases: list[list[list[ExprLike]]] = [[[I, 0], [0, -I]], [[-s2, 2*s2], [0, s2]], [[0, 2*I], [I, 0]], [[1, s2], [s2, 1]]]
    for rows in cases:
        M = ExprMatrix.from_rows(rows)
        _check_numerically(M)
        assert all(len(space.basis) == 1 for space in eigenspaces(M, x))
    assert eigenvalues(ExprMatrix.from_rows([[I, 0], [0, -I]])) == {I: 1, -I: 1}
