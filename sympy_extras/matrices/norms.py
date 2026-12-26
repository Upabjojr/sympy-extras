"""Norms and the condition number of a matrix of expressions.

The table of SymPy's ``MatrixBase.norm`` (sympy/matrices/matrixbase.py),
with the extreme singular values of a matrix of numbers taken by their
numerical order rather than by ``Max``/``Min`` of radicals: SymPy cannot
compare the forms in radicals of the roots of a cubic with three real
roots, written through complex numbers, and raises ``ValueError`` on most
3 x 3 integer matrices (sympy/sympy#31979).

=====  ============================  ==========================
ord    norm of a matrix              norm of a vector
=====  ============================  ==========================
None   Frobenius norm                2-norm
'fro'  Frobenius norm                2-norm
oo     maximum row sum               max(abs(x))
-oo    --                            min(abs(x))
1      maximum column sum            sum(abs(x))
2      largest singular value        2-norm
-2     smallest singular value       sum(abs(x)**-2)**(-1/2)
other  --                            sum(abs(x)**ord)**(1/ord)
=====  ============================  ==========================

A matrix with one row or one column is a vector. The orders marked
``--`` raise ``ValueError``.

Examples
========

>>> from sympy_extras.core import oo
>>> from sympy_extras.matrices import ExprMatrix
>>> A = ExprMatrix.from_rows([[1, 1], [1, 1]])
>>> A.norm(1), A.norm(2), A.norm(-2), A.norm(), A.norm(oo)
(2, 2, 0, 2, 2)
>>> ExprMatrix.column([1, -2]).norm(oo), ExprMatrix.column([-1, 2]).norm(-oo)
(2, 1)
>>> M = ExprMatrix.from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
>>> [round(float(M.norm(k)), 10) for k in (2, -2)], round(float(M.condition_number()), 8)
([17.4125051668, 0.1968665211], 88.44827992)

The condition number of a singular matrix is ``oo``:

>>> A.condition_number()
oo
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/matrices/matrixbase.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing, the extreme singular values of a matrix of
# numbers by their numerical order, oo for a singular matrix
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Optional, Sequence, Union

from sympy_extras._numeric import reliable_complex
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Number, oo
from sympy_extras.core.power import pow, sqrt
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.functions.elementary.miscellaneous import max_, min_

from .dense import ExprMatrix

__all__ = ['norm', 'condition_number']

NormOrder = Union[ExprLike, str, None]

_FROBENIUS = ('f', 'fro', 'frobenius', 'vector')


def _ordered(values: Sequence[Expr]) -> Optional[list[Expr]]:
    """The values (real numbers) in increasing order of their reliable
    numerical values at 30 digits; ``None`` when one has a free symbol or
    no reliable value."""
    keyed: list[tuple[float, int, Expr]] = []
    for i, v in enumerate(values):
        if v.free_symbols:
            return None
        z = reliable_complex(v, 30)
        if z is None:
            return None
        keyed.append((z.real, i, v))
    keyed.sort()
    return [v for _, _, v in keyed]


def _largest(values: Sequence[Expr]) -> Expr:
    ordered = _ordered(values)
    return ordered[-1] if ordered is not None else max_(*values)


def _smallest(values: Sequence[Expr]) -> Expr:
    ordered = _ordered(values)
    return ordered[0] if ordered is not None else min_(*values)


# PORTED FROM SYMPY: sympy/matrices/matrixbase.py:MatrixBase.norm
def norm(M: ExprMatrix, ord: NormOrder = None) -> Expr:
    """The norm of ``M`` of order ``ord`` (see the table of the module);
    ``ValueError`` for an order which is not a norm of a matrix."""
    values = list(M.entries) or [Integer(0)]
    if isinstance(ord, str):
        if ord.lower() not in _FROBENIUS:
            raise ValueError('unknown norm %r' % (ord,))
        return sqrt(add(*[pow(abs_(v), Integer(2)) for v in values]))
    order = None if ord is None else to_expr(ord)
    if M.rows == 1 or M.cols == 1:
        if order is None or order == 2:
            return sqrt(add(*[pow(abs_(v), Integer(2)) for v in values]))
        if order == 1:
            return add(*[abs_(v) for v in values])
        if isinstance(order, Infinity):
            return _largest([abs_(v) for v in values])
        if isinstance(order, NegativeInfinity):
            return _smallest([abs_(v) for v in values])
        if order == 0:
            raise ValueError('a norm of order 0')
        return pow(add(*[pow(abs_(v), order) for v in values]), pow(order, Integer(-1)))
    if order is None:
        return sqrt(add(*[pow(abs_(v), Integer(2)) for v in values]))
    if order == 1:
        return _largest([add(*[abs_(M[i, j]) for i in range(M.rows)]) for j in range(M.cols)])
    if isinstance(order, Infinity):
        return _largest([add(*[abs_(M[i, j]) for j in range(M.cols)]) for i in range(M.rows)])
    if order == 2:
        return _largest(M.singular_values())
    if order == -2:
        return _smallest(M.singular_values())
    raise ValueError('no matrix norm of order %s (1, 2, -2, oo or the Frobenius norm)' % (order,))


# PORTED FROM SYMPY: sympy/matrices/matrixbase.py:MatrixBase.condition_number
def condition_number(M: ExprMatrix) -> Expr:
    """The largest singular value over the smallest: ``oo`` when the
    smallest is zero (a singular square matrix, or one of deficient
    rank; SymPy's ``zoo``), ``0`` for an empty matrix."""
    if not M.entries:
        return Integer(0)
    values = M.singular_values()
    largest, smallest = _largest(values), _smallest(values)
    if isinstance(smallest, Number) and smallest == 0:
        return oo
    return mul(largest, pow(smallest, Integer(-1)))
