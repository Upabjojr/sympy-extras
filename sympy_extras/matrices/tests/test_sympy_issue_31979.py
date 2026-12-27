"""sympy/sympy#31979: ``norm(2)``, ``norm(-2)`` and ``condition_number`` of
small integer matrices (SymPy raises ValueError comparing the radicals of
the singular values); the matrices of this library had no norms at all."""
from __future__ import annotations

from random import Random

import mpmath
import pytest

from sympy_extras.core import I, Integer, Symbol, oo, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.functions.elementary.complexes import Abs
from sympy_extras.matrices import ExprMatrix


def _close(value: Expr, expected: float, tol: float = 1e-9) -> bool:
    return abs(complex(value) - expected) <= tol * max(1.0, abs(expected))


def test_issue_31979_example() -> None:
    M = ExprMatrix.from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
    assert _close(M.norm(2), 17.41250516680859)
    assert _close(M.norm(-2), 0.1968665211174302)
    assert _close(M.condition_number(), 88.44827992069862)
    assert M.norm(1) == 19 and M.norm(oo) == 25
    assert M.norm() == sqrt(Integer(304)) and M.norm('fro') == M.norm()


def test_issue_31979_random_integer_matrices_against_mpmath() -> None:
    rng = Random(25122026)
    for _ in range(12):
        rows = [[rng.randint(-6, 6) for _ in range(3)] for _ in range(3)]
        M = ExprMatrix.from_rows(rows)
        s = sorted(float(v) for v in mpmath.svd_r(mpmath.matrix(rows), compute_uv=False))
        assert _close(M.norm(2), s[-1])
        assert _close(M.norm(-2), s[0], 1e-8)
        if s[0] > 1e-12:
            assert _close(M.condition_number(), s[-1] / s[0], 1e-8)
        else:
            assert M.condition_number() == oo


def test_issue_31979_other_orders_and_vectors() -> None:
    a = Symbol('a')
    v = ExprMatrix.column([3, -4])
    assert v.norm() == 5 and v.norm(2) == 5 and v.norm(1) == 7
    assert v.norm(oo) == 4 and v.norm(-oo) == 3
    assert v.norm(3) == Integer(91)**(Integer(1)/3)
    assert ExprMatrix.from_rows([[1, 2], [2, 4]]).condition_number() == oo
    assert ExprMatrix.from_rows([[1, 0, 0], [0, 10, 0], [0, 0, Integer(1)/10]]).condition_number() == 100
    # a complex matrix: the singular values of [[1, I], [0, 1]] are (sqrt(5) +- 1)/2
    C = ExprMatrix.from_rows([[1, I], [0, 1]])
    assert _close(C.norm(2), (5**0.5 + 1)/2) and _close(C.norm(-2), (5**0.5 - 1)/2)
    # a symbol: the column sums stay a Max
    S = ExprMatrix.from_rows([[a, 1], [0, 1]])
    assert S.norm(1).has(Abs(a))
    with pytest.raises(ValueError):
        ExprMatrix.from_rows([[1, 2], [3, 4]]).norm(3)
    with pytest.raises(ValueError):
        ExprMatrix.from_rows([[1, 2], [3, 4]]).norm(-1)
