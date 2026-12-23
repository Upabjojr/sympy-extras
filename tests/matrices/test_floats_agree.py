"""The matrices of floats of the Rust port against the Python one: the
algorithms run on the exact values of the floats and round the result,
which the port refused as not ported; and the singular value
decomposition of matrices of Gaussian rationals."""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import pytest

import sympy_extras.matrices.decompositions as DC
import sympy_extras.matrices.eigen as EG
import sympy_extras.matrices.equations as EQ
import sympy_extras.matrices.functions as FN
import sympy_extras.matrices.linalg as LA
import sympy_extras.matrices.normalforms as NF
import sympy_extras.matrices.pencils as PC
import sympy_extras.matrices.riccati as RK
import sympy_extras.matrices.statespace as SS
import sympy_extras.matrices.steps as ST
import sympy_extras.matrices.svd as SV
from sympy_extras.core import Expr, Float, I, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.matrices.markov import MarkovChain

from ..conftest import load
from ..numeric_agreement import assert_close

rc = load("sympy_extras_rs.core")

x = Symbol('x')


def F(rows: Sequence[Sequence[float]]) -> ExprMatrix:
    return ExprMatrix.from_rows([[Float(v) for v in row] for row in rows])


def enc(M: ExprMatrix) -> Tuple:
    return Tuple(Integer(M.rows), Integer(M.cols), Tuple(*M.entries))


def encs(matrices: Sequence[ExprMatrix]) -> Tuple:
    return Tuple(*[enc(M) for M in matrices])


def optional(M: Optional[ExprMatrix]) -> Basic:
    return Symbol('NONE') if M is None else enc(M)


def flag(b: bool) -> Symbol:
    return Symbol(str(b))


def call(family: str, name: str, *args: Union[ExprMatrix, Expr]) -> Basic:
    encoded: list[Basic] = [enc(a) if isinstance(a, ExprMatrix) else a for a in args]
    found = rc.logic_call('floats', [Symbol(family), Symbol(name), *encoded])
    assert isinstance(found, Basic)
    return found


A = F([[0.5, 1.5], [0.25, 2.0]])
A3 = F([[0.5, 1.5, 0.0], [0.25, 2.0, 1.0], [0.1, 0.2, 0.3]])
# 0.2 and 0.6 are twice 0.1 and 0.3 as stored: of rank one
S1 = F([[0.1, 0.2], [0.3, 0.6]])
B = F([[0.0], [1.0]])
C = F([[1.0, 0.0]])
Q = F([[1.0, 0.0], [0.0, 1.0]])
R = F([[1.0]])
H = F([[4.0, 2.0], [2.0, 3.0]])
BLOCK = F([[1.0, 1.0], [0.0, 1.0]])
SQUARE: list[ExprMatrix] = [A, A3, S1, H, BLOCK]


def lu(M: ExprMatrix) -> Basic:
    d = DC.lu(M)
    return Tuple(enc(d.L), enc(d.U), Tuple(*[Integer(k) for k in d.permutation]), Integer(d.rank))


def rref(M: ExprMatrix) -> Basic:
    reduced, pivots = LA.rref(M)
    return Tuple(enc(reduced), Tuple(*[Integer(k) for k in pivots]))


def eigenvalues(M: ExprMatrix) -> Basic:
    return Tuple(*[Tuple(v, Integer(k)) for v, k in EG.eigenvalues(M).items()])


def eigenvectors(M: ExprMatrix) -> Basic:
    return Tuple(*[Tuple(v, Integer(k), encs(vectors)) for v, k, vectors in EG.eigenvectors(M)])


ONE: list[tuple[str, str, Callable[[ExprMatrix], Basic]]] = [
    ('linalg', 'det', LA.det),
    ('linalg', 'adjugate', lambda M: enc(LA.adjugate(M))),
    ('linalg', 'inverse', lambda M: enc(LA.inverse(M))),
    ('linalg', 'rank', lambda M: Integer(LA.rank(M))),
    ('linalg', 'rref', rref),
    ('linalg', 'nullspace', lambda M: encs(LA.nullspace(M))),
    ('linalg', 'pseudoinverse', lambda M: enc(LA.pseudoinverse(M))),
    ('decompositions', 'lu', lu),
    ('decompositions', 'cholesky', lambda M: enc(DC.cholesky(M))),
    ('decompositions', 'ldl', lambda M: encs(DC.ldl(M))),
    ('decompositions', 'qr', lambda M: encs(DC.qr(M))),
    ('decompositions', 'rank_factorization', lambda M: encs(DC.rank_factorization(M))),
    ('decompositions', 'is_positive_definite', lambda M: flag(DC.is_positive_definite(M))),
    ('eigen', 'eigenvalues', eigenvalues),
    ('eigen', 'eigenvectors', eigenvectors),
    ('eigen', 'is_diagonalizable', lambda M: flag(EG.is_diagonalizable(M))),
    ('eigen', 'jordan_form', lambda M: encs(EG.jordan_form(M))),
    ('matfunctions', 'matrix_exp', lambda M: enc(FN.matrix_exp(M))),
    ('matfunctions', 'singular_values', lambda M: Tuple(*SV.singular_values(M))),
    ('matfunctions', 'frobenius_form', lambda M: encs(NF.frobenius_form(M))),
]


@pytest.mark.parametrize('which', range(len(SQUARE)))
@pytest.mark.parametrize('i', range(len(ONE)))
def test_one_matrix(i: int, which: int) -> None:
    family, name, python = ONE[i]
    M = SQUARE[which]
    arguments: list[Union[ExprMatrix, Expr]] = [M, Integer(1)] if name == 'matrix_exp' else [M]
    assert_close(lambda: call(family, name, *arguments), lambda: python(M))


OTHER: list[tuple[str, list[Union[ExprMatrix, Expr]], Callable[[], Basic]]] = [
    ('matrix_power', [A, Integer(3)], lambda: enc(FN.matrix_power(A, 3))),
    ('pencil_polynomial', [A, H, x], lambda: PC.pencil_polynomial(A, H, x)),
    ('generalized_eigenvalues', [A, H], lambda: Tuple(*[Tuple(v, Integer(k)) for v, k in
                                                        PC.generalized_eigenvalues(A, H).items()])),
    ('matrix_minimal_polynomial', [A, x], lambda: NF.matrix_minimal_polynomial(A, x)),
    ('invariant_factors', [A, x], lambda: Tuple(*NF.invariant_factors(A, x))),
    ('is_similar', [A, S1], lambda: flag(NF.is_similar(A, S1))),
    ('is_unimodular', [A, x], lambda: flag(NF.is_unimodular(A, x))),
    ('controllability_matrix', [A, B], lambda: enc(SS.controllability_matrix(A, B))),
    ('is_controllable', [A, B], lambda: flag(SS.is_controllable(A, B))),
    ('transfer_function', [A, B, C, x], lambda: enc(SS.transfer_function(A, B, C, x))),
    ('minimal_realization', [A, B, C], lambda: encs(SS.minimal_realization(A, B, C))),
    ('riccati_solutions', [A, B, Q, R], lambda: encs(RK.riccati_solutions(A, B, Q, R))),
    ('care_solve', [A, B, Q, R], lambda: optional(RK.care_solve(A, B, Q, R))),
    ('lqr', [A, B, Q, R], lambda: encs(RK.lqr(A, B, Q, R))),
    ('dare_solve', [A, B, Q, R], lambda: optional(RK.dare_solve(A, B, Q, R))),
    ('kronecker_product', [A, H], lambda: enc(EQ.kronecker_product(A, H))),
]


@pytest.mark.parametrize('i', range(len(OTHER)))
def test_other_functions(i: int) -> None:
    name, args, python = OTHER[i]
    assert_close(lambda: call('matfunctions', name, *args), python)


def product(M: ExprMatrix, N: ExprMatrix) -> list[complex]:
    return [complex(sum((M[i, k]*N[k, j] for k in range(M.cols)), Integer(0)).evalf(20))
            for i in range(M.rows) for j in range(N.cols)]


def adjoint(M: ExprMatrix) -> ExprMatrix:
    return EQ.adjoint(M)


SVD: list[ExprMatrix] = [
    A, A3, S1, F([[0.5, 1.5, 2.0], [0.25, 2.0, 0.0]]),
    ExprMatrix.from_rows([[Integer(1), I], [Integer(0), Integer(2)]]),
    ExprMatrix.from_rows([[1 + I, Integer(2)], [2*I, 2 + 2*I]]),
    ExprMatrix.from_rows([[Rational(1, 2)*I, Integer(3)]]),
    # the singular values are roots of a cubic
    ExprMatrix.from_rows([[Integer(1), Integer(2), Integer(0)], [Integer(0), Integer(1), Integer(1)],
                          [Integer(1), Integer(0), Integer(3)]]),
]


@pytest.mark.parametrize('i', range(len(SVD)))
def test_svd(i: int) -> None:
    """``M = U S V**H`` and the singular values of the Python: the columns
    are determined up to a common phase, so that they are not compared."""
    M = SVD[i]
    found = call('matfunctions', 'svd', M)
    parts: list[ExprMatrix] = []
    for item in found.args:
        rows, cols, entries = item.args
        assert isinstance(rows, Integer) and isinstance(cols, Integer)
        parts.append(ExprMatrix(int(rows), int(cols), [e for e in entries.args if isinstance(e, Expr)]))
    U, S, V = parts
    middle = ExprMatrix(U.rows, S.cols, [sum((U[i, k]*S[k, j] for k in range(U.cols)), Integer(0))
                                         for i in range(U.rows) for j in range(S.cols)])
    for got, wanted in zip(product(middle, adjoint(V)), M.entries):
        assert abs(got - complex(wanted.evalf(20))) < 1e-10
    _, S_python, _ = SV.svd(M)
    diagonal = [sorted(complex(D[k, k].evalf(20)).real for k in range(min(D.rows, D.cols))) for D in (S, S_python)]
    assert len(diagonal[0]) == len(diagonal[1])
    assert all(abs(u - v) < 1e-10 for u, v in zip(*diagonal))


def encoded_steps(steps: Sequence[ST.Step]) -> Basic:
    return Tuple(*[Tuple(Symbol(str(step.operation)), enc(step.matrix)) for step in steps])


def determinant(M: ExprMatrix) -> Basic:
    d = ST.determinant_steps(M)
    return Tuple(encoded_steps(d.steps), Integer(d.exchanges), Tuple(*d.diagonal), d.value)


STEPS: list[tuple[str, Callable[[ExprMatrix], Basic]]] = [
    ('echelon_steps', lambda M: encoded_steps(ST.echelon_steps(M))),
    ('rref_steps', lambda M: encoded_steps(ST.rref_steps(M))),
    ('inverse_steps', lambda M: encoded_steps(ST.inverse_steps(M))),
    ('determinant_steps', determinant)]


@pytest.mark.parametrize('which', range(len(SQUARE)))
@pytest.mark.parametrize('i', range(len(STEPS)))
def test_steps(i: int, which: int) -> None:
    """The row operations with their rounded factors, and the matrices."""
    name, python = STEPS[i]
    assert_close(lambda: call('matfunctions', name, SQUARE[which]), lambda: python(SQUARE[which]))


def test_solve_steps() -> None:
    assert_close(lambda: call('matfunctions', 'solve_steps', A, B), lambda: encoded_steps(ST.solve_steps(A, B)))


# rows which add to one exactly, as stored; the third chain has two absorbing states
ERGODIC = F([[0.5, 0.25, 0.25], [0.125, 0.5, 0.375], [0.25, 0.25, 0.5]])
TWO = F([[0.75, 0.25], [0.5, 0.5]])
ABSORBING = F([[1.0, 0.0, 0.0], [0.25, 0.5, 0.25], [0.0, 0.0, 1.0]])
# rows which do not add to one: refused
WRONG = F([[0.5, 0.25], [0.5, 0.5]])
MARKOV: list[tuple[str, Callable[[MarkovChain], Basic]]] = [
    ('new', lambda c: enc(c.P)),
    ('is_ergodic', lambda c: flag(c.is_ergodic)),
    ('stationary_distribution', lambda c: enc(c.stationary_distribution())),
    ('stationary_distributions', lambda c: encs(c.stationary_distributions())),
    ('fundamental_matrix', lambda c: enc(c.fundamental_matrix())),
    ('expected_steps', lambda c: enc(c.expected_steps())),
    ('absorption_probabilities', lambda c: enc(c.absorption_probabilities())),
    ('limiting_matrix', lambda c: enc(c.limiting_matrix()))]


@pytest.mark.parametrize('P', [ERGODIC, TWO, ABSORBING, WRONG], ids=['ergodic', 'two', 'absorbing', 'wrong'])
@pytest.mark.parametrize('i', range(len(MARKOV)))
def test_markov(i: int, P: ExprMatrix) -> None:
    name, python = MARKOV[i]

    def rust() -> Basic:
        found = rc.logic_call('floats', [Symbol('calculus'), Symbol('markov'), Symbol(name), enc(P)])
        assert isinstance(found, Basic)
        return found
    assert_close(rust, lambda: python(MarkovChain(P)))


def test_markov_with_arguments() -> None:
    chain = MarkovChain(TWO)
    start = [Float(0.25), Float(0.75)]
    assert_close(lambda: rc.logic_call('floats', [Symbol('calculus'), Symbol('markov'), Symbol('distribution_after'),
                                                  enc(TWO), Tuple(*start), Integer(3)]),
                 lambda: enc(chain.distribution_after(start, 3)))
    assert_close(lambda: rc.logic_call('floats', [Symbol('calculus'), Symbol('markov'), Symbol('mean_hitting_times'),
                                                  enc(TWO), Tuple(Integer(0))]),
                 lambda: enc(chain.mean_hitting_times([0])))
