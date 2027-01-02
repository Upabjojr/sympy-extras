"""Noon round, task ME: eigenvalues and eigenvectors of matrices with
parameters. The oracles: SymPy's rank of ``M - lambda`` and its
eigenvectors at the points, with the values substituted exactly, and
``A v = lambda v`` at 50 digits (mpmath) at real and complex values of
the parameters."""
from __future__ import annotations

import random

import mpmath
import pytest
import sympy

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core._precision import working_digits
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike
from sympy_extras.core.logic import Boolean, BooleanTrue, true
from sympy_extras.core.relational import eq as Eq, ne as Ne
from sympy_extras.functions import sqrt
from sympy_extras.interop import to_sympy
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.parametric import parametric_cases

a, b, x = Symbol('a'), Symbol('b'), Symbol('x')

_Eigenvectors = list[tuple[Expr, int, list[ExprMatrix]]]
_Rows = list[list[ExprLike]]


def _holds(condition: Boolean, point: dict[Symbol, Expr]) -> bool:
    rule: dict[Basic, Basic] = {k: v for k, v in point.items()}
    return isinstance(condition._xreplace_evaluated(rule), BooleanTrue)


def _answer(cases: list[tuple[Boolean, _Eigenvectors]], point: dict[Symbol, Expr]) -> _Eigenvectors:
    for condition, answer in cases:
        if _holds(condition, point):
            return answer
    raise AssertionError('no case holds at %s' % (point,))


def _sympy_at(M: ExprMatrix, point: dict[Symbol, Expr]) -> sympy.Matrix:
    rule = {to_sympy(k): to_sympy(v) for k, v in point.items()}
    return sympy.Matrix(M.rows, M.cols, [to_sympy(e).xreplace(rule) for e in M.entries])


def _mp(e: Expr, point: dict[Symbol, Expr]) -> mpmath.mpc:
    from sympy_extras._numeric import reliable_value
    value = reliable_value(e, 50, point)
    assert value is not None, e
    re, im = value.as_real_imag()
    return mpmath.mpc(mpmath.mpf(str(re)), mpmath.mpf(str(im)))


def _check_answer(M: ExprMatrix, answer: _Eigenvectors, point: dict[Symbol, Expr]) -> None:
    """At the point: every vector satisfies ``A v = lambda v`` at 50
    digits, the vectors of each eigenvalue are independent, and the
    eigenvalues, their algebraic multiplicities and the dimensions of
    their eigenspaces are SymPy's."""
    S = _sympy_at(M, point)
    n = M.rows
    wanted = [(complex(sympy.N(value, 30)), m, len(vectors)) for value, m, vectors in S.eigenvects()]
    found: list[tuple[complex, int, int]] = []
    with working_digits(50):
        A = mpmath.matrix([[_mp(M[i, j], point) for j in range(n)] for i in range(n)])
        for value, m, vectors in answer:
            lam = _mp(value, point)
            for v in vectors:
                column = mpmath.matrix([_mp(v[i, 0], point) for i in range(n)])
                assert mpmath.mnorm(column, 1) > mpmath.mpf(10)**-30
                assert mpmath.mnorm(A*column - lam*column, 1) < mpmath.mpf(10)**-40*mpmath.mnorm(column, 1)
            if len(vectors) > 1:
                V = sympy.Matrix.hstack(*[_sympy_at(v, point) for v in vectors])
                assert V.rank(simplify=True) == len(vectors)
            found.append((complex(lam), m, len(vectors)))
    found.sort(key=lambda z: (round(z[0].real, 9), round(z[0].imag, 9)))
    wanted.sort(key=lambda z: (round(z[0].real, 9), round(z[0].imag, 9)))
    assert len(found) == len(wanted), (point, found, wanted)
    for (u, m, g), (w, k, h) in zip(found, wanted):
        assert abs(u - w) < 1e-12 and m == k and g == h, (point, found, wanted)


def _check_cases(M: ExprMatrix, points: list[dict[Symbol, Expr]]) -> list[tuple[Boolean, _Eigenvectors]]:
    cases = parametric_cases(M, 'eigenvectors')
    rng = random.Random(7)
    parameters = sorted({s for e in M.entries for s in e.free_symbols if isinstance(s, Symbol)}, key=lambda s: s.name)
    samples = list(points) + [{s: Rational(rng.randint(-9, 9), rng.randint(1, 4)) for s in parameters} for _ in range(4)]
    for point in samples:
        _check_answer(M, _answer(cases, point), point)
    return cases


def test_cases_of_a_repeated_eigenvalue_which_is_not_rational() -> None:
    # the bug: the cases of the eigenvectors of a matrix with a repeated eigenvalue which is not rational in the
    # parameters had only the discriminant as a candidate: [[C, b*I], [0, C]], C the companion matrix of
    # x**2 - 2, has one eigenvector for each of sqrt(2) and -sqrt(2), but two at b = 0, and parametric_cases
    # gave [(True, one eigenvector each)]; the same for [[sqrt(2), a], [0, sqrt(2)]] at a = 0, and for the
    # coupling [[1, b], [b, 0]] under the companion matrix of x**2 - 3, with two eigenvectors of -sqrt(3) at
    # b = sqrt(3)/4 (and of sqrt(3) at b = -sqrt(3)/4)
    zero = Integer(0)
    M = ExprMatrix.from_rows([[0, 2, b, 0], [1, 0, 0, b], [0, 0, 0, 2], [0, 0, 1, 0]])
    cases = _check_cases(M, [{b: zero}, {b: Integer(1)}, {b: -sqrt(Integer(2))}])
    assert [len(vectors) for _, _, vectors in _answer(cases, {b: zero})] == [2, 2]
    N = ExprMatrix.from_rows([[sqrt(Integer(2)), a], [0, sqrt(Integer(2))]])
    cases = _check_cases(N, [{a: zero}, {a: Rational(1, 3)}])
    assert [len(vectors) for _, _, vectors in _answer(cases, {a: zero})] == [2]
    three = sqrt(Integer(3))
    P = ExprMatrix.from_rows([[0, 3, 1, b], [1, 0, b, 0], [0, 0, 0, 3], [0, 0, 1, 0]])
    cases = _check_cases(P, [{b: three/4}, {b: -three/4}, {b: zero}, {b: three}])
    assert sorted(len(vectors) for _, _, vectors in _answer(cases, {b: three/4})) == [1, 2]


def _check_at(M: ExprMatrix, points: list[dict[Symbol, Expr]]) -> None:
    """At each point, at 40 digits: ``A v = lambda v`` for the
    eigenvectors, the eigenvalues with their multiplicities are the roots
    of the characteristic polynomial, and ``A P = P J`` with ``P``
    invertible for the Jordan form."""
    from sympy_extras.matrices.eigen import eigenvectors, jordan_form
    n = M.rows
    found = eigenvectors(M)
    P, J = jordan_form(M)
    for point in points:
        with working_digits(40):
            A = mpmath.matrix([[_mp(M[i, j], point) for j in range(n)] for i in range(n)])
            tolerance = mpmath.mpf(10)**-30
            values: list[tuple[mpmath.mpc, int]] = []
            for value, m, vectors in found:
                lam = _mp(value, point)
                values.append((lam, m))
                assert 1 <= len(vectors) <= m
                for v in vectors:
                    column = mpmath.matrix([_mp(v[i, 0], point) for i in range(n)])
                    assert mpmath.mnorm(A*column - lam*column, 1) < tolerance*max(1, mpmath.mnorm(column, 1)), (M, point)
            assert sum(m for _, m in values) == n
            z = mpmath.mpc('0.37', '0.11')
            product = mpmath.mpc(1)
            for lam, m in values:
                product *= (z - lam)**m
            assert abs(product - mpmath.det(z*mpmath.eye(n) - A)) < tolerance*max(1, abs(product)), (M, point)
            Pn = mpmath.matrix([[_mp(P[i, j], point) for j in range(n)] for i in range(n)])
            Jn = mpmath.matrix([[_mp(J[i, j], point) for j in range(n)] for i in range(n)])
            assert mpmath.mnorm(A*Pn - Pn*Jn, 1) < tolerance*max(1, mpmath.mnorm(Pn, 1)) and abs(mpmath.det(Pn)) > tolerance


t = Symbol('t')
_POINTS: list[dict[Symbol, Expr]] = [{t: Rational(7, 10)}, {t: Rational(-13, 10)}, {t: Rational(23, 10)},
                                     {t: Rational(1, 3) + I/2}, {t: -2 - I/5}]


def test_transcendental_constants() -> None:
    # the bug: eigenvalues([[pi, 1], [1, 0]]) raised IndexError (pi, a kernel without arguments, was taken for a
    # function of a symbol); pi and E are transcendental, independent of each other under Schanuel's conjecture
    from sympy_extras.core import E, EulerGamma, pi
    from sympy_extras.matrices.eigen import eigenvalues, is_diagonalizable
    from sympy_extras.settings import configure
    M = ExprMatrix.from_rows([[pi, 1], [1, 0]])
    assert eigenvalues(M) == {pi/2 - sqrt(pi**2 + 4)/2: 1, pi/2 + sqrt(pi**2 + 4)/2: 1}
    _check_at(M, [{}])
    assert eigenvalues(ExprMatrix.from_rows([[E, 1], [0, pi]])) == {E: 1, pi: 1}
    assert not is_diagonalizable(ExprMatrix.from_rows([[pi, 1], [0, pi]]))
    nowhere: list[dict[Symbol, Expr]] = [{}]
    examples: list[tuple[_Rows, list[dict[Symbol, Expr]]]] = [([[pi, 1], [1, E]], nowhere), ([[pi*t, E], [1, t]], _POINTS[:3]),
                                                              ([[pi, 1, 0], [0, pi, 1], [0, 0, E]], nowhere)]
    for rows, points in examples:
        _check_at(ExprMatrix.from_rows(rows), points)
    with configure(assume_schanuel=False):
        with pytest.raises(NotImplementedError):
            eigenvalues(ExprMatrix.from_rows([[pi, 1], [1, E]]))
        assert eigenvalues(ExprMatrix.from_rows([[pi, 1], [0, 1]])) == {Integer(1): 1, pi: 1}
    with pytest.raises(NotImplementedError):
        eigenvalues(ExprMatrix.from_rows([[EulerGamma, 1], [1, 0]]))


def test_roots_of_rationals_in_the_entries() -> None:
    # the eigenvalues of a matrix with a cube root (or a fourth root) of a rational number were refused
    # (NotImplementedError "... I and square roots of rationals"): the characteristic polynomial is factored over
    # the number field of the roots, its coefficients written on the basis of the products of the roots of primes
    from sympy_extras.matrices.eigen import eigenvalues, is_diagonalizable
    c2, c3 = Integer(2)**Rational(1, 3), Integer(3)**Rational(1, 3)
    assert eigenvalues(ExprMatrix.from_rows([[0, c2], [1, 0]])) == {-Integer(2)**Rational(1, 6): 1,
                                                                    Integer(2)**Rational(1, 6): 1}
    assert eigenvalues(ExprMatrix.from_rows([[c2, 1], [0, c2]])) == {c2: 2}
    assert not is_diagonalizable(ExprMatrix.from_rows([[c2, 1], [0, c2]]))
    examples: list[_Rows] = [[[c2, 1], [1, 0]], [[c2, 0], [0, c2**2]], [[c2, 1, 0], [0, 0, 1], [1, 0, 0]],
                             [[Integer(5)**Rational(1, 4), 1], [1, 0]], [[c2 + I, 1], [1, c2 - I]], [[c3, 1], [c2, 0]]]
    for rows in examples:
        _check_at(ExprMatrix.from_rows(rows), [{}])
    _check_at(ExprMatrix.from_rows([[t, c2], [1, t]]), _POINTS[:3])


def test_radicals_of_a_parameter() -> None:
    # the eigenvalues of a matrix with sqrt(a) in its entries were refused ("not rational functions of symbols"):
    # the field of a and sqrt(a) is that of the rational functions of sqrt(a)
    from sympy_extras.matrices.eigen import eigenvalues
    assert eigenvalues(ExprMatrix.from_rows([[sqrt(t), t], [1, sqrt(t)]])) == {Integer(0): 1, 2*sqrt(t): 1}
    assert eigenvalues(ExprMatrix.from_rows([[t**Rational(1, 3), 1], [0, sqrt(t)]])) == {t**Rational(1, 3): 1, sqrt(t): 1}
    examples: list[_Rows] = [[[sqrt(t), 1], [1, 0]], [[sqrt(t + 2), 3], [1, 0]], [[sqrt(t), t], [1, sqrt(t)]],
                             [[t**Rational(1, 3), 1], [0, sqrt(t)]], [[sqrt(t), 1, 0], [0, sqrt(t), 0], [0, 0, t]]]
    for rows in examples:
        _check_at(ExprMatrix.from_rows(rows), _POINTS)


def test_functions_of_the_multiples_of_one_argument() -> None:
    # the eigenvalues of the rotation [[cos(t), -sin(t)], [sin(t), cos(t)]] were refused (two functions of t):
    # the sines, cosines and tangents of the multiples of an argument are rational functions of tan(t/2), the
    # exponentials and hyperbolic functions rational functions of exp(t), written back
    from sympy_extras.functions import cos, cosh, exp, log, sin, sinh, tan, tanh
    from sympy_extras.matrices.eigen import eigenvalues, eigenvectors, is_diagonalizable
    rotation = ExprMatrix.from_rows([[cos(t), -sin(t)], [sin(t), cos(t)]])
    assert eigenvectors(rotation) == [(cos(t) - I*sin(t), 1, [ExprMatrix.column([-I, 1])]),
                                      (cos(t) + I*sin(t), 1, [ExprMatrix.column([I, 1])])]
    assert eigenvalues(ExprMatrix.from_rows([[cos(t), sin(t)], [sin(t), -cos(t)]])) == {Integer(-1): 1, Integer(1): 1}
    assert eigenvalues(ExprMatrix.from_rows([[cosh(t), sinh(t)], [sinh(t), cosh(t)]])) == {exp(-t): 1, exp(t): 1}
    # two rotations by t: a double eigenvalue, diagonalisable or not
    block: _Rows = [[cos(t), -sin(t), 0, 0], [sin(t), cos(t), 0, 0], [0, 0, cos(t), -sin(t)], [0, 0, sin(t), cos(t)]]
    assert is_diagonalizable(ExprMatrix.from_rows(block))
    coupled = [row[:] for row in block]
    coupled[0][2], coupled[1][3] = Integer(1), Integer(1)
    assert not is_diagonalizable(ExprMatrix.from_rows(coupled))
    examples: list[_Rows] = [
        [[cos(t), -sin(t)], [sin(t), cos(t)]], [[cos(t), sin(t)], [sin(t), -cos(t)]],
        [[cosh(t), sinh(t)], [sinh(t), cosh(t)]], [[exp(t), 1], [0, exp(2*t)]], [[sin(t), 1], [1, sin(2*t)]],
        [[sin(t), 1], [1, log(t)]], [[exp(t), sin(t)], [cos(t), exp(-t)]], [[tan(t), 1], [1, sin(2*t)]],
        [[cos(t), -sin(t), 0], [sin(t), cos(t), 0], [0, 0, 1]], [[cos(2*t), sin(t)], [-sin(t), cos(2*t)]],
        [[cos(t), 1, 0], [0, cos(t), sin(t)], [0, 0, cos(t)]], [[sinh(t), cosh(t)], [1, tanh(t)]],
        [[cos(t/2), sin(t)], [-sin(t), cos(t/2)]], [[cos(t) + sin(t), 1], [1, cos(t) - sin(t)]], block, coupled]
    for rows in examples:
        _check_at(ExprMatrix.from_rows(rows), _POINTS)


def test_diagonalisability_with_cases() -> None:
    # parametric_cases had no operation for is_diagonalizable and diagonalize (their generic answers hold but at
    # isolated values, where a repeated eigenvalue gains or loses eigenvectors, or two eigenvalues meet): the
    # cases checked against SymPy's is_diagonalizable at the points and at random values, and (P, D) by M P = P D
    rng = random.Random(3)
    matrices = [ExprMatrix.from_rows([[1, a], [0, 1]]), ExprMatrix.from_rows([[a, 1], [0, 1]]),
                ExprMatrix.from_rows([[0, 2, b, 0], [1, 0, 0, b], [0, 0, 0, 2], [0, 0, 1, 0]]),
                ExprMatrix.from_rows([[a, 1, 0], [0, b, 0], [0, 0, 1]]), ExprMatrix.from_rows([[a, b], [0, a]]),
                ExprMatrix.from_rows([[0, 1], [a, 0]])]
    expected = [[(Eq(a, 0), True), (Ne(a, 0), False)], [(Eq(a, 1), False), (Ne(a, 1), True)],
                [(Eq(b, 0), True), (Ne(b, 0), False)]]
    for k, M in enumerate(matrices):
        cases = parametric_cases(M, 'is_diagonalizable')
        if k < len(expected):
            assert cases == expected[k]
        diagonalised = parametric_cases(M, 'diagonalize')
        parameters = sorted({s for e in M.entries for s in e.free_symbols if isinstance(s, Symbol)}, key=lambda s: s.name)
        specials: list[dict[Symbol, Expr]] = [{s: Integer(0) for s in parameters}, {s: Integer(1) for s in parameters}]
        specials += [{s: Rational(rng.randint(-5, 5), rng.randint(1, 3)) for s in parameters} for _ in range(4)]
        specials += [{parameters[0]: Integer(1), parameters[-1]: Integer(0)}, {parameters[0]: Integer(0), parameters[-1]: Integer(1)}]
        for point in specials:
            S = _sympy_at(M, point)
            wanted = S.is_diagonalizable()
            answer = next(found for condition, found in cases if _holds(condition, point))
            assert answer == wanted, (M, point, cases)
            pair = next(found for condition, found in diagonalised if _holds(condition, point))
            assert (pair is not None) == wanted, (M, point, diagonalised)
            if pair is not None:
                P, D = (_sympy_at(m, point) for m in pair)
                assert P.det() != 0 and sympy.simplify(S*P - P*D) == sympy.zeros(M.rows, M.rows)
                assert all(D[i, j] == 0 for i in range(M.rows) for j in range(M.rows) if i != j)


def test_cases_of_repeated_isolated_roots() -> None:
    # eigenvectors of eigenvalues without radicals (ComplexRootOf) with a parameter: [[C, a*I], [0, C]], C the
    # companion matrix of x**5 - x - 1, has each root twice with one eigenvector, two at a = 0 (no case before,
    # as for the square roots above); the dimensions checked by the singular values of A - lambda at 50 digits
    from sympy_extras.polys.complexrootof import ComplexRootOf
    companion = [[0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]
    rows: list[list[ExprLike]] = [[Integer(0)] * 10 for _ in range(10)]
    for i in range(5):
        for j in range(5):
            rows[i][j] = rows[i + 5][j + 5] = Integer(companion[i][j])
        rows[i][i + 5] = a
    M = ExprMatrix.from_rows(rows)
    cases = parametric_cases(M, 'eigenvectors')
    checks: list[tuple[dict[Symbol, Expr], int]] = [({a: Integer(0)}, 2), ({a: Rational(1, 2)}, 1), ({a: Integer(-3)}, 1)]
    for point, dimension in checks:
        answer = _answer(cases, point)
        assert len(answer) == 5
        with working_digits(50):
            A = mpmath.matrix([[_mp(M[i, j], point) for j in range(10)] for i in range(10)])
            for value, m, vectors in answer:
                assert isinstance(value, ComplexRootOf) and m == 2 and len(vectors) == dimension
                lam = _mp(value, point)
                singular = mpmath.svd_c(A - lam*mpmath.eye(10), compute_uv=False)
                assert sum(1 for s in singular if abs(s) < mpmath.mpf(10)**-40) == dimension
                for v in vectors:
                    column = mpmath.matrix([_mp(v[i, 0], point) for i in range(10)])
                    assert mpmath.mnorm(A*column - lam*column, 1) < mpmath.mpf(10)**-40*mpmath.mnorm(column, 1)
    assert parametric_cases(M, 'is_diagonalizable') == [(Eq(a, 0), True), (Ne(a, 0), False)]


def test_imaginary_unit_in_the_cases() -> None:
    # parametric_cases(M, 'eigenvectors') with I in an entry raised the CoercionFailed of the factorisation (the
    # domain of the Gaussian rationals is not ported into Poly); the noon round refused such entries with
    # NotImplementedError; since batch 40 (task B40M) the cases are those of the norms of the pivots over QQ(I)
    M = ExprMatrix.from_rows([[I, a], [0, I]])
    assert parametric_cases(M, 'eigenvalues') == [(true, {I: 2})]
    assert parametric_cases(M, 'is_diagonalizable') == [(Eq(a, 0), True), (Ne(a, 0), False)]
    assert [c for c, _ in parametric_cases(M, 'jordan_form')] == [Eq(a, 0), Ne(a, 0)]
    assert parametric_cases(M, 'diagonalize')[1] == (Ne(a, 0), None)
