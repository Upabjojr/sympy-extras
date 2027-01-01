"""Noon round, task MN: the symmetric indefinite factorisation with pivoting
(Bunch and Kaufman for floats), the Smith and Hermite forms over the
integers and the Gaussian integers. The factors are multiplied back in
SymPy (an independent arithmetic) and evaluated with mpmath at real points
of both signs and at complex points; the normal forms are compared with
the gcds of the minors, with :mod:`sympy_extras.polys.lattice` and with
SymPy's ``smith_normal_form``."""
from __future__ import annotations

import random
from itertools import combinations

import pytest
import sympy
from sympy.matrices.normalforms import smith_normal_form as sympy_smith_normal_form
from sympy.polys.domains import ZZ as SYMPY_ZZ
from sympy.polys.domains import ZZ_I as SYMPY_ZZ_I

from sympy_extras.core import Float, I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.interop import from_sympy, to_sympy
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.decompositions import PivotedLDLDecomposition, inertia, ldl, pivoted_ldl
from sympy_extras.matrices.normalforms import hermite_normal_form, is_unimodular, smith_normal_form
from sympy_extras.polys.lattice import hermite_normal_form as lattice_hermite_normal_form
from sympy_extras.polys.lattice import smith_normal_form as lattice_smith_normal_form

x, y = Symbol('x'), Symbol('y')


def _sympy_matrix(M: ExprMatrix) -> sympy.Matrix:
    return sympy.Matrix(M.rows, M.cols, [to_sympy(e) for e in M.entries])


def _entries(S: sympy.Matrix) -> list[sympy.Expr]:
    return [S[i, j] for i in range(S.rows) for j in range(S.cols)]


def _expr_matrix(S: sympy.Matrix) -> ExprMatrix:
    entries: list[Expr] = []
    for e in _entries(S):
        converted = from_sympy(sympy.expand(e))
        assert isinstance(converted, Expr)
        entries.append(converted)
    return ExprMatrix(S.rows, S.cols, entries)


def _zero(e: sympy.Expr) -> bool:
    return bool(sympy.simplify(sympy.expand(sympy.together(e))) == 0)


def _numerically_zero(S: sympy.Matrix, symbols: list[sympy.Symbol], rnd: random.Random) -> bool:
    """The entries vanish at real points of both signs and at complex
    points of the symbols (evaluated with mpmath at 30 digits)."""
    points: list[list[sympy.Expr]] = [
        [sympy.Rational(rnd.randint(1, 300), 100) for _ in symbols],
        [-sympy.Rational(rnd.randint(1, 300), 100) for _ in symbols],
        [sympy.Rational(rnd.randint(-200, 200), 100) + sympy.I*sympy.Rational(rnd.randint(30, 200), 100) for _ in symbols]]
    for point in points:
        values = list(zip(symbols, point))
        for e in _entries(S):
            if abs(complex(sympy.N(e.subs(values), 30))) > 1e-20:
                return False
    return True


def _hermitian_matrix(rnd: random.Random, n: int, kind: str) -> ExprMatrix:
    entries: dict[tuple[int, int], Expr] = {}
    for i in range(n):
        for j in range(i, n):
            choices: list[Expr]
            if kind == 'rational':
                choices = [Integer(0), Integer(0), Integer(0), Integer(1), Integer(-2), Integer(3), Rational(1, 2)]
            elif kind == 'symbolic':
                choices = [Integer(0), Integer(0), Integer(1), Integer(-2), x, y, x + 1, x*y]
            elif kind == 'gaussian':
                choices = [Integer(0), Integer(0), Integer(1), Integer(-2)] + ([] if i == j else [I, 1 + I, 2 - 3*I])
            else:
                choices = [Float(v) for v in (0.0, 0.0, 1.0, -2.5, 1e-18, 3e-9, 7.25, -1e-12, 0.1, -0.1)]
            e = rnd.choice(choices)
            entries[i, j] = e
            entries[j, i] = e.conjugate() if kind == 'gaussian' else e
    return ExprMatrix(n, n, [entries[i, j] for i in range(n) for j in range(n)])


def _check_shape(F: PivotedLDLDecomposition, n: int) -> None:
    assert sorted(F.permutation) == list(range(n)) and sum(F.blocks) == n and set(F.blocks) <= {1, 2}
    starts: list[int] = []
    k = 0
    for b in F.blocks:
        starts.append(k)
        k += b
    block_of = {i: s for s, b in zip(starts, F.blocks) for i in range(s, s + b)}
    for i in range(n):
        for j in range(n):
            if j > i or (j < i and block_of[i] == block_of[j]):
                assert complex(F.L[i, j]) == 0
            if i == j:
                assert complex(F.L[i, j]) == 1
            if block_of[i] != block_of[j]:
                assert complex(F.D[i, j]) == 0


# ---------------------------------------------------------------------------
# the pivoted LDL decomposition

def test_pivoted_ldl_without_leading_pivot() -> None:
    # ldl has no decomposition of [[0, 1], [1, 0]] (its leading minor is zero); the pivoted one is a block of order 2
    M = ExprMatrix.from_rows([[0, 1], [1, 0]])
    with pytest.raises(ValueError):
        ldl(M)
    F = pivoted_ldl(M)
    assert F.blocks == (2,) and F.L == ExprMatrix.eye(2) and F.D == M and F.permutation == (0, 1)
    # a nonzero diagonal entry further down is a pivot of order 1
    N = ExprMatrix.from_rows([[0, 1, 0], [1, 2, 1], [0, 1, 0]])
    G = pivoted_ldl(N)
    assert G.blocks == (1, 1, 1) and G.permutation == (1, 0, 2)
    assert G.P*N*G.P.transpose() == G.L*G.D*G.L.transpose()
    # a singular matrix: a zero column is a zero pivot of order 1
    Z = ExprMatrix.from_rows([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
    H = pivoted_ldl(Z)
    assert H.blocks == (1, 2) and H.D == Z and H.L == ExprMatrix.eye(3)
    with pytest.raises(ValueError):
        pivoted_ldl(ExprMatrix.from_rows([[0, 1], [2, 0]]))
    with pytest.raises(ValueError):
        pivoted_ldl(ExprMatrix.from_rows([[0, 1, 2]]))


def test_pivoted_ldl_of_floats_multiplies_back() -> None:
    # ldl of [[1e-20, 1], [1, 1]] takes the tiny pivot: its rounded factors multiply back to [[1e-20, 1], [1, 0]]
    M = ExprMatrix.from_rows([[Float(1e-20), Float(1.0)], [Float(1.0), Float(1.0)]])
    L, D = ldl(M)
    assert abs(complex((L*D*L.transpose())[1, 1]) - 1) > 0.5
    F = pivoted_ldl(M)
    assert F.permutation == (1, 0)
    assert max(abs(complex(e)) for e in (F.P*M*F.P.transpose() - F.L*F.D*F.L.transpose()).entries) < 1e-15
    # both diagonal entries tiny: a block of order 2 (Bunch and Kaufman's test with alpha = (1 + sqrt(17))/8)
    N = ExprMatrix.from_rows([[Float(1e-20), Float(1.0), Float(0.5)], [Float(1.0), Float(1e-20), Float(0.25)],
                              [Float(0.5), Float(0.25), Float(2.0)]])
    G = pivoted_ldl(N)
    assert G.blocks[0] == 2
    assert max(abs(complex(e)) for e in (G.P*N*G.P.transpose() - G.L*G.D*G.L.transpose()).entries) < 1e-15


def test_pivoted_ldl_random() -> None:
    rnd = random.Random(31)
    for trial in range(80):
        kind = ('rational', 'symbolic', 'gaussian', 'float')[trial % 4]
        n = rnd.randint(1, 5)
        M = _hermitian_matrix(rnd, n, kind)
        F = pivoted_ldl(M)
        _check_shape(F, n)
        S, SL, SD, SP = _sympy_matrix(M), _sympy_matrix(F.L), _sympy_matrix(F.D), _sympy_matrix(F.P)
        # the symbols are real: the conjugate transpose of L is its transpose
        residual = SP*S*SP.T - SL*SD*(SL.H if kind == 'gaussian' else SL.T)
        if kind == 'float':
            scale = max([abs(complex(e)) for e in _entries(S)] + [1e-300])
            assert max([abs(complex(e)) for e in _entries(residual)] + [0.0]) <= 1e-13*n*scale
            continue
        assert all(_zero(e) for e in _entries(residual))
        assert _numerically_zero(residual, sorted(residual.free_symbols, key=str), rnd)
        try:
            L0, D0 = ldl(M)
        except ValueError:
            continue
        # where ldl exists the pivoted decomposition is the same: no row moves
        assert F.permutation == tuple(range(n)) and F.L == L0 and F.D == D0
        if kind != 'symbolic':
            assert inertia(M) == inertia(F.D)


def test_pivoted_ldl_symbolic_at_parameter_values() -> None:
    a = Symbol('a')
    M = ExprMatrix.from_rows([[0, a, 1], [a, 0, a], [1, a, 2]])
    F = pivoted_ldl(M)
    assert F.blocks == (1, 1, 1) and F.permutation == (2, 1, 0)
    residual = _sympy_matrix(F.P*M*F.P.transpose() - F.L*F.D*F.L.transpose())
    rnd = random.Random(32)
    assert all(_zero(e) for e in _entries(residual)) and _numerically_zero(residual, [sympy.Symbol('a')], rnd)


# ---------------------------------------------------------------------------
# the Smith and Hermite forms over the integers and the Gaussian integers

def _gaussian_gcd(a: sympy.Expr, b: sympy.Expr) -> sympy.Expr:
    return SYMPY_ZZ_I.to_sympy(SYMPY_ZZ_I.gcd(SYMPY_ZZ_I.from_sympy(sympy.expand(a)), SYMPY_ZZ_I.from_sympy(sympy.expand(b))))


def _first_quadrant(z: sympy.Expr) -> sympy.Expr:
    for u in (1, sympy.I, -1, -sympy.I):
        w = sympy.expand(u*z)
        re, im = w.as_real_imag()
        if re > 0 and im >= 0:
            return w
    return sympy.expand(z)


def _unimodular(rnd: random.Random, n: int, gaussian: bool) -> sympy.Matrix:
    U = sympy.eye(n)
    for _ in range(5):
        if n < 2:
            break
        i, j = rnd.sample(range(n), 2)
        T = sympy.eye(n)
        T[i, j] = rnd.choice([1, -1, 2, -3] + ([sympy.I, 1 + sympy.I, 2 - sympy.I] if gaussian else []))
        U = T*U
    if n >= 2:
        i, j = rnd.sample(range(n), 2)
        U.row_swap(i, j)
    if gaussian:
        U[0, :] = sympy.I*U[0, :]
    return U.applyfunc(sympy.expand)


def test_smith_and_hermite_over_the_integers() -> None:
    N = ExprMatrix.from_rows([[2, 4, 4], [-6, 6, 12], [10, -4, -16]])
    D = smith_normal_form(N)
    assert D.invariants == [2, 6, 12] and D.U*N*D.V == D.S
    assert is_unimodular(D.U) and is_unimodular(D.V)
    # over Q[x] the same matrix has the invariants 1, 1, 1 (a nonzero determinant)
    assert smith_normal_form(N, x).invariants == [1, 1, 1]
    H, U = hermite_normal_form(ExprMatrix.from_rows([[4, 6], [6, 4]]))
    assert H == ExprMatrix.from_rows([[2, 8], [0, 10]]) and U*ExprMatrix.from_rows([[4, 6], [6, 4]]) == H
    assert is_unimodular(ExprMatrix.from_rows([[2, 3], [1, 2]])) and not is_unimodular(ExprMatrix.from_rows([[2, 0], [0, 1]]))
    # floats holding integers: the exact form, written with floats
    F = smith_normal_form(ExprMatrix.from_rows([[Float(2.0), Float(4.0)], [Float(6.0), Float(8.0)]]))
    assert [complex(e) for e in F.invariants] == [2, 4]
    wrong_rows: list[list[Expr]] = [[x, Integer(1)], [Rational(1, 2), Integer(1)], [_sqrt2(), Integer(1)]]
    for row in wrong_rows:
        wrong = [row]
        with pytest.raises(ValueError):
            smith_normal_form(ExprMatrix.from_rows(wrong))
        with pytest.raises(ValueError):
            hermite_normal_form(ExprMatrix.from_rows(wrong))


def _sqrt2() -> Expr:
    from sympy_extras.functions import sqrt
    return sqrt(Integer(2))


def test_smith_and_hermite_over_the_gaussian_integers() -> None:
    M = ExprMatrix.from_rows([[2, 1 + I], [1 - I, 3]])
    D = smith_normal_form(M)
    assert D.invariants == [1, 4] and (D.U*M*D.V).applyfunc(lambda e: e.expand()) == D.S
    H, U = hermite_normal_form(ExprMatrix.from_rows([[3 + I, 2], [1, 2 - 5*I]]))
    # the determinant 9 - 13*I up to the unit I; 2 - 5*I = (13 + 9*I)*z with z in the box [-1/2, 1/2)**2
    assert H == ExprMatrix.from_rows([[1, 2 - 5*I], [0, 13 + 9*I]])
    assert is_unimodular(ExprMatrix.from_rows([[I, 0], [0, 1]])) and not is_unimodular(ExprMatrix.from_rows([[1 + I, 0], [0, 1]]))


def test_euclidean_forms_random() -> None:
    rnd = random.Random(33)
    for trial in range(60):
        gaussian = trial % 3 == 2
        m, n = rnd.randint(1, 4), rnd.randint(1, 4)
        pool: list[sympy.Expr] = [sympy.Integer(v) for v in (0, 0, 1, -1, 2, -3, 4, 6, -8, 12)]
        if gaussian:
            pool += [sympy.I, 1 + sympy.I, 2 - 3*sympy.I, -1 + 2*sympy.I, 3*sympy.I]
        S = sympy.Matrix(m, n, [rnd.choice(pool) for _ in range(m*n)])
        # the ring is that of the entries: ZZ_I when I is in them
        gaussian = S.has(sympy.I)
        M = _expr_matrix(S)
        units = (1, -1, sympy.I, -sympy.I) if gaussian else (1, -1)
        D = smith_normal_form(M)
        SS, SU, SV = _sympy_matrix(D.S), _sympy_matrix(D.U), _sympy_matrix(D.V)
        assert (SU*S*SV - SS).applyfunc(sympy.expand) == sympy.zeros(m, n)
        assert sympy.expand(SU.det()) in units and sympy.expand(SV.det()) in units
        assert all(SS[i, j] == 0 for i in range(m) for j in range(n) if i != j)
        invariants = [SS[i, i] for i in range(min(m, n)) if SS[i, i] != 0]
        if gaussian:
            # the products of the invariants are the gcds of the minors (the determinantal divisors)
            product: sympy.Expr = sympy.Integer(1)
            for k in range(1, len(invariants) + 1):
                g: sympy.Expr = sympy.Integer(0)
                for rows in combinations(range(m), k):
                    for cols in combinations(range(n), k):
                        g = _gaussian_gcd(g, S.extract(list(rows), list(cols)).det())
                product = sympy.expand(product*invariants[k - 1])
                assert _first_quadrant(product) == _first_quadrant(g)
                assert _first_quadrant(invariants[k - 1]) == invariants[k - 1]
        else:
            assert invariants == lattice_smith_normal_form([[int(v) for v in S.row(i)] for i in range(m)])
            reference = sympy_smith_normal_form(S, domain=SYMPY_ZZ)
            assert invariants == [abs(reference[i, i]) for i in range(min(m, n)) if reference[i, i] != 0]
        H, U = hermite_normal_form(M)
        SH, SU = _sympy_matrix(H), _sympy_matrix(U)
        assert (SU*S - SH).applyfunc(sympy.expand) == sympy.zeros(m, n) and sympy.expand(SU.det()) in units
        # canonical: the same form for every basis of the lattice of the rows
        assert hermite_normal_form(_expr_matrix(_unimodular(rnd, m, gaussian)*S))[0] == H
        if not gaussian:
            nonzero = [[int(v) for v in SH.row(i)] for i in range(m) if any(SH.row(i))]
            assert nonzero == lattice_hermite_normal_form([[int(v) for v in S.row(i)] for i in range(m)])
        if m == n:
            assert is_unimodular(M) == (sympy.expand(S.det()) in units)


# ---------------------------------------------------------------------------
# normal forms with kernels which are not symbols

def _residual_vanishes(R: ExprMatrix, rnd: random.Random) -> bool:
    S = _sympy_matrix(R)
    return _numerically_zero(S, sorted(S.free_symbols, key=str), rnd)


def test_normal_forms_with_kernels() -> None:
    from sympy_extras.functions import cos, exp, sin
    from sympy_extras.matrices.normalforms import frobenius_form, invariant_factors, is_similar, popov_form
    t = Symbol('t')
    rnd = random.Random(34)
    # the normal forms refused entries with sin(t): NotImplementedError('normal forms of a matrix whose entries are not
    # rational functions of symbols, I and square roots of rationals')
    M = ExprMatrix.from_rows([[x - sin(t), 0], [0, x - cos(t)]])
    D = smith_normal_form(M, x)
    assert D.S[0, 0] == 1 and _residual_vanishes(D.U*M*D.V - D.S, rnd)
    assert _residual_vanishes(D.S - ExprMatrix.from_rows([[1, 0], [0, (x - sin(t))*(x - cos(t))]]), rnd)
    for T in (D.U, D.V):
        determinant = _sympy_matrix(T).det()
        assert _zero(sympy.diff(determinant, sympy.Symbol('x'))) and not _zero(determinant)
    # a leading coefficient which is a zero quantity: the entry has degree 1, not 2, and the invariants are 1, x**2
    hidden = sin(t)**2 + cos(t)**2 - 1
    N = ExprMatrix.from_rows([[hidden*x**2 + x, 1], [0, x]])
    E = smith_normal_form(N, x)
    assert E.S == ExprMatrix.from_rows([[1, 0], [0, x**2]]) and _residual_vanishes(E.U*N*E.V - E.S, rnd)
    H, U = hermite_normal_form(ExprMatrix.from_rows([[hidden*x + 1, x], [x, sin(t)]]), x)
    assert _residual_vanishes(U*ExprMatrix.from_rows([[hidden*x + 1, x], [x, sin(t)]]) - H, rnd)
    assert H[0, 0] == 1 and H[1, 0] == 0
    P, V = popov_form(ExprMatrix.from_rows([[hidden*x**3 + x, 1], [x**2, x + 1]]), x)
    assert P == ExprMatrix.from_rows([[x, 0], [0, 1]])
    assert _residual_vanishes(V*ExprMatrix.from_rows([[hidden*x**3 + x, 1], [x**2, x + 1]]) - P, rnd)
    # the rotation: its invariant factor is x**2 - 2*cos(t)*x + 1 as a quantity
    A = ExprMatrix.from_rows([[cos(t), -sin(t)], [sin(t), cos(t)]])
    Q, F = frobenius_form(A)
    assert _residual_vanishes(A*Q - Q*F, rnd) and not _zero(_sympy_matrix(Q).det())
    factors = invariant_factors(A, x)
    assert len(factors) == 1 and _residual_vanishes(ExprMatrix.column([factors[0] - (x**2 - 2*cos(t)*x + 1)]), rnd)
    # similarity decided on the quantities: the invariant factors x - sin(t)**2 - cos(t)**2 and x - 1 are the same
    assert is_similar(ExprMatrix.from_rows([[sin(t)**2 + cos(t)**2, 0], [0, 1]]), ExprMatrix.eye(2))
    assert is_similar(ExprMatrix.from_rows([[exp(t), 1], [0, exp(t)]]), ExprMatrix.from_rows([[exp(t), 0], [1, exp(t)]]))
    assert not is_similar(ExprMatrix.from_rows([[exp(t), 1], [0, exp(t)]]), ExprMatrix.from_rows([[exp(t), 0], [0, exp(t)]]))


# ---------------------------------------------------------------------------
# the cases of the parameters of the normal forms

def test_parametric_normal_forms() -> None:
    from sympy_extras.matrices.normalforms import frobenius_form, popov_form
    from sympy_extras.matrices.parametric import parametric_cases
    a, b = Symbol('a'), Symbol('b')
    rnd = random.Random(35)
    # the Smith form of diag(x - a, x - 1) was only the generic one, diag(1, (x - a)*(x - 1)), wrong at a = 1
    M = ExprMatrix.from_rows([[x - a, 0], [0, x - 1]])
    cases = parametric_cases(M, 'smith_normal_form', x=x)
    assert [str(c) for c, _ in cases] == ['Eq(a, 1)', 'Ne(a, 1)']
    assert cases[0][1].invariants == [x - 1, x - 1]
    generic = cases[1][1]
    assert _residual_vanishes(generic.U*M*generic.V - generic.S, rnd)
    N = ExprMatrix.from_rows([[a*x + 1, x], [x, a]])
    smith = parametric_cases(N, 'smith_normal_form', x=x)
    assert [str(c) for c, _ in smith] == ['Eq(a, 0)', 'Ne(a, 0)'] and smith[0][1].invariants == [1, x**2]
    # the Frobenius form of diag(a, b) changes where the eigenvalues meet, not elsewhere
    frobenius = parametric_cases(ExprMatrix.from_rows([[a, 0], [0, b]]), 'frobenius_form')
    assert [str(c) for c, _ in frobenius] == ['Eq(a, b)', 'Ne(a, b)']
    assert frobenius[0][1][1] == ExprMatrix.from_rows([[b, 0], [0, b]])
    # a transformation which is singular at a = 7/3 only: the form is the same there, with another P
    A = ExprMatrix.from_rows([[a, -1, -3], [0, 2, -1], [a, -1, 0]])
    cases_a = parametric_cases(A, 'frobenius_form')
    assert [str(c) for c, _ in cases_a] == ['Eq(a, 7/3)', 'Ne(a, 7/3)']
    P, F = cases_a[0][1]
    A0 = A.subs(a, Rational(7, 3))
    assert A0*P == P*F and _sympy_matrix(P).det() != 0 and F == frobenius_form(A0)[1]
    # every case holds on its condition: at the case points, and the generic one at random values of both signs and
    # complex values
    for matrix, hermite in ((N, True), (N, False), (ExprMatrix.from_rows([[a*x**2 + 1, x], [x**2, a]]), False),
                            (ExprMatrix.from_rows([[x - a, 1, 0], [0, x - b, 0]]), True)):
        row_cases = (parametric_cases(matrix, 'hermite_normal_form', x=x) if hermite
                     else parametric_cases(matrix, 'popov_form', x=x))
        for condition, (H, U) in row_cases:
            assert _residual_vanishes(U*matrix - H, rnd)
            determinant = _sympy_matrix(U).det()
            assert _zero(sympy.diff(determinant, sympy.Symbol('x'))) and not _zero(determinant)
            if condition == True:
                form = hermite_normal_form if hermite else popov_form
                assert form(matrix.subs(a, 3), x)[0] == H.subs(a, 3)


# ---------------------------------------------------------------------------
# decompositions with entries which are zero by a relation between the kernels

def test_decompositions_take_proved_zeros_as_zeros() -> None:
    from sympy_extras.functions import cos, exp, sin
    from sympy_extras.matrices.decompositions import congruence_diagonalize, lu, qr
    t = Symbol('t')
    rnd = random.Random(36)
    one = sin(t)**2 + cos(t)**2
    M = ExprMatrix.from_rows([[1, 1], [1, one]])
    # lu raised NotImplementedError('the pivot sin(t)**2 + cos(t)**2 - 1 of the elimination is zero by a relation between
    # the kernels of the entries'); the matrix has rank 1
    F = lu(M)
    assert F.rank == 1 and F.U == ExprMatrix.from_rows([[1, 1], [0, 0]])
    assert _residual_vanishes(F.P*M - F.L*F.U, rnd)
    # no ldl (a zero leading minor, as for [[1, 1], [1, 1]]), but a pivoted one and the inertia
    with pytest.raises(ValueError):
        ldl(M)
    G = pivoted_ldl(M)
    assert G.D == ExprMatrix.from_rows([[1, 0], [0, 0]]) and _residual_vanishes(G.P*M*G.P.transpose() - G.L*G.D*G.L.transpose(), rnd)
    assert inertia(M) == (1, 0, 1)
    P, D = congruence_diagonalize(M)
    assert D == ExprMatrix.from_rows([[1, 0], [0, 0]]) and _residual_vanishes(P.transpose()*M*P - D, rnd)
    # dependent columns: Q has one column
    Q, R = qr(M)
    assert Q.cols == 1 and _residual_vanishes(Q*R - M, rnd)
    # a zero quantity on the diagonal is no pivot
    N = ExprMatrix.from_rows([[one - 1, 1, 0], [1, 0, 1], [0, 1, exp(t)]])
    H = pivoted_ldl(N)
    assert H.permutation == (2, 1, 0) and _residual_vanishes(H.P*N*H.P.transpose() - H.L*H.D*H.L.transpose(), rnd)
    K = lu(N)
    assert K.permutation == (1, 0, 2) and _residual_vanishes(K.P*N - K.L*K.U, rnd)
