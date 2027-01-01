"""Matrices over the field of the Risch algorithm: :class:`FieldMatrix`, an
immutable dense matrix of :class:`~sympy_extras.integrals.risch.tower.
RationalFunction` elements with the operations the parametric problems use
(joins, products, the reduced row echelon form and the nullspace by
Gauss–Jordan elimination over the field).

It takes the place of SymPy's ``PolyMatrix`` (``sympy.polys.polymatrix``),
whose entries were polynomials of the tower: an element of ``k[t]`` is an
element of the field here.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.polymatrix import FieldMatrix
>>> from sympy_extras.integrals.risch.tower import RationalFunction
>>> x = symbols('x')
>>> X = RationalFunction.from_expr(x)
>>> M = FieldMatrix.from_rows([[X, X**2], [1, X]])
>>> M.rref()
(FieldMatrix([[1, x], [0, 0]]), (0,))
>>> M.nullspace()
[FieldMatrix([[-x], [1]])]
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/polys/polymatrix.py (SymPy 1.14 and Aaron Meurer's pull requests)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: rewritten as an immutable typed matrix over the field of the
# tower (RationalFunction entries); the interface of PolyMatrix kept.
# ---------------------------------------------------------------------
from __future__ import annotations

import heapq
from typing import Callable, Final, Iterator, Sequence, TypeGuard, Union, overload

from .tower import RationalFunction

__all__ = ['FieldMatrix', 'Entry']

#: what the constructors take as an entry
Entry = Union[RationalFunction, int]


def _entry(e: Entry) -> RationalFunction:
    if isinstance(e, int):
        return RationalFunction.from_int(e)
    return e


_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)


def _all_fields(entries: Sequence[Entry]) -> TypeGuard[Sequence[RationalFunction]]:
    """Whether every entry is already an element of the field (a test at
    the speed of the interpreter's own loops): the conversion of every
    entry of every intermediate matrix, one call each, took two thirds of
    the time of the parametric problems of ``erf(x)*erf(2*x)``, whose
    relation matrices have millions of entries."""
    return set(map(type, entries)) <= _FIELD_TYPES


_FIELD_TYPES: Final[frozenset[type]] = frozenset({RationalFunction})


class FieldMatrix:
    """An immutable ``rows x cols`` matrix over the field of the tower,
    stored row by row."""

    __slots__ = ('rows', 'cols', '_entries')

    def __init__(self, rows: int, cols: int, entries: Sequence[Entry]) -> None:
        if len(entries) != rows*cols:
            raise ValueError('%d entries for a %dx%d matrix' % (len(entries), rows, cols))
        self.rows: Final[int] = rows
        self.cols: Final[int] = cols
        self._entries: Final[tuple[RationalFunction, ...]] = (
            tuple(entries) if _all_fields(entries) else tuple(_entry(e) for e in entries))

    # -- construction

    @staticmethod
    def from_function(rows: int, cols: int, f: Callable[[int, int], Entry]) -> FieldMatrix:
        return FieldMatrix(rows, cols, [f(i, j) for i in range(rows) for j in range(cols)])

    @staticmethod
    def from_rows(rows: Sequence[Sequence[Entry]], cols: int = 0) -> FieldMatrix:
        """The matrix of a list of rows (``cols`` for an empty list)."""
        if not rows:
            return FieldMatrix(0, cols, [])
        n = len(rows[0])
        if any(len(r) != n for r in rows):
            raise ValueError('rows of different lengths')
        return FieldMatrix(len(rows), n, [e for r in rows for e in r])

    @staticmethod
    def row_vector(entries: Sequence[Entry]) -> FieldMatrix:
        return FieldMatrix(1, len(entries), entries)

    @staticmethod
    def column(entries: Sequence[Entry]) -> FieldMatrix:
        return FieldMatrix(len(entries), 1, entries)

    @staticmethod
    def zeros(m: int, n: int) -> FieldMatrix:
        return FieldMatrix(m, n, [_ZERO]*(m*n))

    @staticmethod
    def eye(n: int) -> FieldMatrix:
        return FieldMatrix(n, n, [_ONE if i == j else _ZERO for i in range(n) for j in range(n)])

    # -- access

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    def __len__(self) -> int:
        return self.rows*self.cols

    def __iter__(self) -> Iterator[RationalFunction]:
        return iter(self._entries)

    def flat(self) -> list[RationalFunction]:
        return list(self._entries)

    def entry(self, i: int, j: int) -> RationalFunction:
        if i < 0:
            i += self.rows
        if j < 0:
            j += self.cols
        if not (0 <= i < self.rows and 0 <= j < self.cols):
            raise IndexError('index (%d, %d) out of range' % (i, j))
        return self._entries[i*self.cols + j]

    def element(self, k: int) -> RationalFunction:
        """The ``k``-th entry in the order of the rows."""
        return self._entries[k]

    def elements(self, key: slice) -> list[RationalFunction]:
        """The entries of a slice, in the order of the rows."""
        return list(self._entries[key])

    @overload
    def __getitem__(self, key: tuple[int, int]) -> RationalFunction: ...
    @overload
    def __getitem__(self, key: tuple[Union[int, slice], slice]) -> FieldMatrix: ...
    @overload
    def __getitem__(self, key: tuple[slice, Union[int, slice]]) -> FieldMatrix: ...

    def __getitem__(self, key: tuple[Union[int, slice], Union[int, slice]]
                    ) -> Union[RationalFunction, FieldMatrix]:
        i, j = key
        if isinstance(i, int) and isinstance(j, int):
            return self.entry(i, j)
        rows = range(self.rows)[i] if isinstance(i, slice) else [range(self.rows)[i]]
        cols = range(self.cols)[j] if isinstance(j, slice) else [range(self.cols)[j]]
        return FieldMatrix(len(rows), len(cols), [self._entries[r*self.cols + c] for r in rows for c in cols])

    def row(self, i: int) -> FieldMatrix:
        return self[i, :]

    def col(self, j: int) -> FieldMatrix:
        return self[:, j]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FieldMatrix):
            return NotImplemented
        return self.shape == other.shape and self._entries == other._entries

    def __hash__(self) -> int:
        return hash((self.shape, self._entries))

    def __repr__(self) -> str:
        rows = [[str(self.entry(i, j)) for j in range(self.cols)] for i in range(self.rows)]
        if not rows:
            return 'FieldMatrix(%d, %d, [])' % (self.rows, self.cols)
        return 'FieldMatrix([%s])' % ', '.join('[%s]' % ', '.join(r) for r in rows)

    __str__ = __repr__

    # -- arithmetic

    def __neg__(self) -> FieldMatrix:
        return FieldMatrix(self.rows, self.cols, [-e for e in self._entries])

    def __add__(self, other: FieldMatrix) -> FieldMatrix:
        if self.shape != other.shape:
            raise ValueError('matrices of shapes %s and %s' % (self.shape, other.shape))
        return FieldMatrix(self.rows, self.cols, [a + b for a, b in zip(self._entries, other._entries)])

    def __sub__(self, other: FieldMatrix) -> FieldMatrix:
        if self.shape != other.shape:
            raise ValueError('matrices of shapes %s and %s' % (self.shape, other.shape))
        return FieldMatrix(self.rows, self.cols, [a - b for a, b in zip(self._entries, other._entries)])

    def __mul__(self, other: Union[FieldMatrix, Entry]) -> FieldMatrix:
        if isinstance(other, FieldMatrix):
            if self.cols != other.rows:
                raise ValueError('matrices of shapes %s and %s' % (self.shape, other.shape))
            entries: list[RationalFunction] = []
            for i in range(self.rows):
                for j in range(other.cols):
                    total = _ZERO
                    for k in range(self.cols):
                        a = self._entries[i*self.cols + k]
                        if a:
                            b = other._entries[k*other.cols + j]
                            if b:
                                total = total + a*b
                    entries.append(total)
            return FieldMatrix(self.rows, other.cols, entries)
        c = _entry(other)
        return FieldMatrix(self.rows, self.cols, [e*c for e in self._entries])

    def __rmul__(self, other: Entry) -> FieldMatrix:
        return self*other

    def __truediv__(self, other: Entry) -> FieldMatrix:
        inverse = _entry(other).invert()
        return self*inverse

    def row_join(self, other: FieldMatrix) -> FieldMatrix:
        if self.rows != other.rows:
            if not len(self) and not self.cols:
                return other
            raise ValueError('row_join of %s and %s' % (self.shape, other.shape))
        entries: list[RationalFunction] = []
        for i in range(self.rows):
            entries.extend(self._entries[i*self.cols:(i + 1)*self.cols])
            entries.extend(other._entries[i*other.cols:(i + 1)*other.cols])
        return FieldMatrix(self.rows, self.cols + other.cols, entries)

    @staticmethod
    def hstack(blocks: Sequence[FieldMatrix]) -> FieldMatrix:
        """The blocks side by side, built at once: a ``row_join`` of one
        column at a time copies the whole matrix each time (the bug: the
        relation matrices of :mod:`.prde` with a hundred columns, joined so,
        took 15 of the 17 seconds of ``erf(x)*erf(2*x)``).

        >>> from sympy_extras.integrals.risch.polymatrix import FieldMatrix
        >>> FieldMatrix.hstack([FieldMatrix.eye(2), FieldMatrix.column([3, 4]), FieldMatrix.zeros(2, 1)])
        FieldMatrix([[1, 0, 3, 0], [0, 1, 4, 0]])
        """
        if not blocks:
            raise ValueError('hstack of no blocks')
        rows = blocks[0].rows
        if any(block.rows != rows for block in blocks):
            raise ValueError('hstack of %s' % ', '.join(str(block.shape) for block in blocks))
        entries: list[RationalFunction] = []
        for i in range(rows):
            for block in blocks:
                entries.extend(block._entries[i*block.cols:(i + 1)*block.cols])
        return FieldMatrix(rows, sum(block.cols for block in blocks), entries)

    def col_join(self, other: FieldMatrix) -> FieldMatrix:
        if self.cols != other.cols:
            if not len(self) and not self.rows:
                return other
            raise ValueError('col_join of %s and %s' % (self.shape, other.shape))
        return FieldMatrix(self.rows + other.rows, self.cols, self._entries + other._entries)

    def applyfunc(self, f: Callable[[RationalFunction], RationalFunction]) -> FieldMatrix:
        return FieldMatrix(self.rows, self.cols, [f(e) for e in self._entries])

    def transpose(self) -> FieldMatrix:
        return FieldMatrix(self.cols, self.rows, [self._entries[i*self.cols + j]
                                                  for j in range(self.cols) for i in range(self.rows)])

    # -- linear algebra over the field

    def _reduced_rows(self, reduced: bool = True) -> tuple[list[dict[int, RationalFunction]], tuple[int, ...]]:
        """The nonzero rows of the reduced row echelon form (of a row
        echelon form with pivots 1 when not ``reduced``: the entries above
        the pivots are left), as maps from the columns to the nonzero
        entries, in the order of their pivot columns, and the pivot
        columns: Gauss–Jordan elimination on sparse rows, the pivot of a
        column taken in the sparsest row which has not been a pivot row
        (the reduced form does not depend on the choice). The relation
        matrices of the parametric problems are large and sparse (1691 x
        1697 with 2966 nonzero entries for ``erf(x)*erf(2*x)``): the
        elimination on dense rows took 600 million tests of entries, and 9
        seconds for that one."""
        rows: list[dict[int, RationalFunction]] = []
        columns: list[set[int]] = [set() for _ in range(self.cols)]
        for i in range(self.rows):
            row: dict[int, RationalFunction] = {}
            for j, e in enumerate(self._entries[i*self.cols:(i + 1)*self.cols]):
                if e is not _ZERO and e:
                    row[j] = e
                    columns[j].add(i)
            rows.append(row)
        used = [False]*self.rows
        pivots: list[int] = []
        pivot_rows: list[int] = []
        for c in range(self.cols):
            if len(pivots) == self.rows:
                break
            candidates = [i for i in columns[c] if not used[i]]
            if not candidates:
                continue
            p = min(candidates, key=lambda i: (len(rows[i]), -min((j for j in rows[i] if j != c), default=self.cols), i))
            used[p] = True
            pivot = rows[p]
            inverse = pivot[c].invert()
            for j in pivot:
                pivot[j] = pivot[j]*inverse
            for i in sorted(columns[c]):
                if i == p or (used[i] and not reduced):
                    continue
                row = rows[i]
                factor = row[c]
                for j, b in pivot.items():
                    value = row.get(j)
                    entry = -(factor*b) if value is None else value - factor*b
                    if entry:
                        row[j] = entry
                        columns[j].add(i)
                    elif value is not None:
                        del row[j]
                        columns[j].discard(i)
            pivots.append(c)
            pivot_rows.append(p)
        return [rows[p] for p in pivot_rows], tuple(pivots)

    def reduced_rows(self) -> tuple[list[dict[int, RationalFunction]], tuple[int, ...]]:
        """The nonzero rows of the reduced row echelon form, sparse (maps
        from the columns to the nonzero entries, in the order of their pivot
        columns), and the pivot columns: a basis of the row space whose row
        with the pivot ``p`` is zero before the column ``p``.

        >>> from sympy_extras.integrals.risch.polymatrix import FieldMatrix
        >>> FieldMatrix.from_rows([[0, 2, 4], [1, 1, 1], [1, 2, 3]]).reduced_rows()
        ([{0: 1, 2: -1}, {1: 1, 2: 2}], (0, 1))
        """
        return self._reduced_rows()

    def rref(self) -> tuple[FieldMatrix, tuple[int, ...]]:
        """The reduced row echelon form and the pivot columns (Gauss–Jordan
        elimination over the field)."""
        reduced, pivots = self._reduced_rows()
        entries = [_ZERO]*(self.rows*self.cols)
        for k, row in enumerate(reduced):
            for j, e in row.items():
                entries[k*self.cols + j] = e
        return FieldMatrix(self.rows, self.cols, entries), pivots

    def nullspace(self) -> list[FieldMatrix]:
        """A basis of the column vectors ``v`` with ``M v = 0``: one for
        each column without a pivot, ``1`` there (SymPy's basis)."""
        # by back substitution in a row echelon form: the reduced form of
        # a banded matrix is dense (1691 rows of up to 1691 entries made
        # from two each), and its elimination was most of the time of
        # erf(x)*erf(2*x)
        echelon, pivots = self._reduced_rows(reduced=False)
        pivot_set = set(pivots)
        # the rows with an entry in each column, off their pivots: the
        # rows a value of the column reaches (the row k has its entries
        # off its pivot in the columns of the pivots of the rows after it,
        # and in the free columns)
        users: dict[int, list[int]] = {}
        for k, (c, row) in enumerate(zip(pivots, echelon)):
            for j in row:
                if j != c:
                    users.setdefault(j, []).append(k)
        basis: list[FieldMatrix] = []
        for free in range(self.cols):
            if free in pivot_set:
                continue
            solution: dict[int, RationalFunction] = {free: _ONE}
            # the rows reached, the last first: a row is reached from the
            # rows after it only, which are done before it
            waiting = [-k for k in users.get(free, [])]
            heapq.heapify(waiting)
            seen = set(waiting)
            while waiting:
                k = -heapq.heappop(waiting)
                c, row = pivots[k], echelon[k]
                total = _ZERO
                for j, e in row.items():
                    if j != c:
                        value = solution.get(j)
                        if value is not None:
                            total = total + e*value
                if not total:
                    continue
                solution[c] = -total
                for user in users.get(c, []):
                    if -user not in seen:
                        seen.add(-user)
                        heapq.heappush(waiting, -user)
            v = [_ZERO]*self.cols
            for j, e in solution.items():
                v[j] = e
            basis.append(FieldMatrix(self.cols, 1, v))
        return basis

    def rank(self) -> int:
        return len(self.rref()[1])
