"""Known bugs, batch 39 (group B): the pivots of the elimination steps of a
matrix of floats."""
import mpmath

from sympy_extras.core import Float, I
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.steps import determinant_steps, inverse_steps, solve_steps

ROWS = [[1.2, 0.9, 0.3], [0.4, 0.3, 0.9], [0.1, 0.2, 0.3]]


def _size(e: Expr) -> float:
    value = numeric_value(e, 80)
    assert value is not None
    return abs(complex(value))


def test_elimination_steps_of_floats_pivot_by_modulus() -> None:
    # the first nonzero entry was the pivot: after the first column, the entry
    # (2, 2) is the rounding residue -4.6e-17 of 0.3 - 0.9/3 in the stored
    # floats, and the steps of sympy/sympy#32190 MS2 scaled a row by 1.1e16;
    # the pivot is now the entry of largest modulus, as in lu
    A = ExprMatrix.from_rows([[(1 + I)*Float(v) for v in row] for row in ROWS])
    b = ExprMatrix.column([Float(0.5), Float(1.0), Float(2.0)])
    steps = solve_steps(A, b)
    assert max(_size(step.operation.factor) for step in steps) < 10
    assert any(step.operation.kind == 'swap' for step in steps)
    # the solution read off the last matrix, against mpmath at 50 digits on
    # the same stored floats
    with working_digits(50):
        reference = mpmath.lu_solve(mpmath.matrix([[complex(1, 1)*v for v in row] for row in ROWS]),
                                    mpmath.matrix([0.5, 1.0, 2.0]))
        expected = [complex(reference[i]) for i in range(3)]
    final = steps[-1].matrix
    for i in range(3):
        value = numeric_value(final[i, 3], 80)
        assert value is not None and abs(complex(value) - expected[i]) < 1e-12
    # the real matrix: its determinant and inverse keep their values
    M = ExprMatrix.from_rows([[Float(v) for v in row] for row in ROWS])
    D = determinant_steps(M)
    assert max(_size(step.operation.factor) for step in D.steps) < 10
    assert abs(_size(D.value) - 0.12) < 1e-14
    inverse = inverse_steps(M)
    assert max(_size(step.operation.factor) for step in inverse) < 100
    last = inverse[-1].matrix
    product = M*ExprMatrix.from_rows([[last[i, j] for j in range(3, 6)] for i in range(3)])
    for i in range(3):
        for j in range(3):
            assert abs(_size(product[i, j]) - (1 if i == j else 0)) < 1e-13
    # an exact matrix keeps the first nonzero pivot (no exchange)
    exact = solve_steps(ExprMatrix.from_rows([[1, 2], [3, 4]]), ExprMatrix.column([1, 1]))
    assert all(step.operation.kind != 'swap' for step in exact)
