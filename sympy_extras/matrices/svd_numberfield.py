r"""The exact singular value decomposition over a real algebraic number
field.

The entries of the matrix $M$ are polynomials in a symbol $a$ which
stands for a real root $\alpha$ of an irreducible polynomial $p$ with
rational coefficients, so that they are elements of $K =
\mathbb{Q}[a]/(p)$. All the algebra is done in $K$, once for all the
real roots of $p$:

* the characteristic polynomial of $G = M^T M$ over $K$ is factored
  over $K$ (Trager's algorithm,
  :func:`sympy_extras.polys.factortools.dup_ext_factor`);
* for each irreducible factor $f \ne t$ the eigenvectors of $G$ are
  found by elimination over the field $K[t]/(f)$ and made orthogonal by
  the Gram-Schmidt process without square roots (a sum of squares of
  real numbers which are not all zero is not zero at any real root).

The numbers come last, for each real root $\alpha$ (an *embedding* of
$K$ in the real numbers, given by an isolating interval of the root).
The roots $\lambda$ of $f$ at $a = \alpha$ are real, as eigenvalues of a
real symmetric matrix, and they are roots of the norm of $f$, a
polynomial $g$ with rational coefficients: the real roots of $g$ are
isolated, and those which are not roots of $f$ are discarded by interval
arithmetic, the intervals of $\alpha$ and of the roots being refined
until exactly $\deg f$ of them are left (a root of $g$ where $f$ does
not vanish is recognised at some precision; a root of $f$ is never
discarded). The singular values are put in decreasing order by their
isolating intervals, refined until they are disjoint: the order is
certified, not read from floating point numbers. A root $\lambda$ is
written as an element of $K$ when $f$ has the degree 1, by the formula
of the quadratic equation for the degree 2, and as the indexed real root
(:func:`~sympy_extras.polys.cad.indexedroot.indexed_root`) of $g$
beyond; $\alpha$ is written with the expression given for the embedding.

Examples
========

>>> from sympy_extras.core import Integer, Symbol, sqrt
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.svd_numberfield import real_embeddings, real_field_svd
>>> a = Symbol('a')
>>> field = real_embeddings(a**2 - 2, a)
>>> [embedding.value for embedding in field.embeddings]
[-sqrt(2), sqrt(2)]
>>> M = ExprMatrix.from_rows([[a, 1], [1, a]])
>>> below, above = real_field_svd(M, field)
>>> above[1]
ExprMatrix([[sqrt(2*sqrt(2) + 3), 0], [0, sqrt(3 - 2*sqrt(2))]])
>>> below[2], above[2]
(ExprMatrix([[-sqrt(2)/2, sqrt(2)/2], [sqrt(2)/2, sqrt(2)/2]]), ExprMatrix([[sqrt(2)/2, -sqrt(2)/2], [sqrt(2)/2, sqrt(2)/2]]))

References
==========

.. [1] B. M. Trager, *Algebraic factoring and rational function
       integration*, SYMSAC '76, 219-226.
.. [2] H. Cohen, *A Course in Computational Algebraic Number Theory*,
       Springer, 1993, Sections 3.6.2 (factorisation over number
       fields) and 4.2 (algebraic numbers by their minimal polynomial
       and an approximation).
.. [3] G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., Johns
       Hopkins University Press, 2013, Section 2.4.
"""
from __future__ import annotations

from fractions import Fraction
from functools import cmp_to_key
from typing import Optional, Sequence, TypeVar

from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Integer, Rational, number_from_fraction
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.cad.indexedroot import indexed_root
from sympy_extras.polys.densetools import dup_monic
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.factortools import dup_ext_norm
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rootisolation import dup_isolate_real_roots_sqf, dup_refine_real_root
from sympy_extras.polys.sqfreetools import dup_sqf_part

from .dense import ExprMatrix
from .domainmatrix import DomainMatrix

__all__ = ['Embedding', 'RealField', 'real_embeddings', 'real_field_svd']

T = TypeVar('T')

#: the isolating intervals are refined down to the width 2**-_BITS before a
#: comparison is given up (it was 1 << 14: the bisections of one root down
#: to that width took more than ten minutes, and each comparison refines
#: two of them; numbers of the degrees and sizes met here which differ are
#: apart by far more than 2**-4096)
_BITS = 1 << 12


class Embedding:
    """A real root of the polynomial of a :class:`RealField`: the
    isolating interval ``(low, high)`` (a point for ``low == high``) and
    the expression ``value`` of the root."""

    def __init__(self, low: Fraction, high: Fraction, value: Expr) -> None:
        self.low: Fraction = low
        self.high: Fraction = high
        self.value: Expr = value


class RealField:
    """``QQ[generator]/(polynomial)`` with its real embeddings:
    ``polynomial`` holds the coefficients, highest degree first, of the
    monic irreducible polynomial."""

    def __init__(self, generator: Symbol, polynomial: Sequence[Fraction], embeddings: Sequence[Embedding]) -> None:
        self.generator: Symbol = generator
        self.polynomial: list[Fraction] = list(polynomial)
        self.embeddings: list[Embedding] = list(embeddings)


def real_embeddings(polynomial: Expr, x: Symbol) -> RealField:
    """The field of a polynomial in ``x`` which is irreducible over the
    rational numbers, with all its real roots in increasing order, as
    :func:`~sympy_extras.polys.cad.indexedroot.indexed_root` writes them:
    in radicals for a quadratic polynomial or a binomial, the
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot` otherwise."""
    coefficients: list[Fraction] = []
    for c in Poly(polynomial, x).all_coeffs():
        if not isinstance(c, Rational):
            raise ValueError('%s has a coefficient which is not a rational number' % (polynomial,))
        coefficients.append(c.as_fraction())
    monic = dup_monic(coefficients, QQ)
    intervals = dup_isolate_real_roots_sqf(monic)
    return RealField(x, monic, [Embedding(low, high, indexed_root(polynomial, x, index))
                                for index, (low, high) in enumerate(intervals)])


class _Box:
    """A closed interval of rational numbers."""

    def __init__(self, low: Fraction, high: Fraction) -> None:
        self.low: Fraction = low
        self.high: Fraction = high


def _box_add(x: _Box, y: _Box) -> _Box:
    return _Box(x.low + y.low, x.high + y.high)


def _box_mul(x: _Box, y: _Box) -> _Box:
    products = (x.low*y.low, x.low*y.high, x.high*y.low, x.high*y.high)
    return _Box(min(products), max(products))


def _box_value(coefficients: Sequence[Fraction], x: _Box) -> _Box:
    """An interval which contains the values of the polynomial on ``x``
    (Horner's rule in interval arithmetic)."""
    total = _Box(Fraction(0), Fraction(0))
    for c in coefficients:
        total = _box_add(_box_mul(total, x), _Box(c, c))
    return total


class _RealRoot:
    """A real root of a polynomial with rational coefficients: the
    ``index``-th one in increasing order, in an isolating interval which
    is refined on demand."""

    def __init__(self, polynomial: Sequence[Fraction], low: Fraction, high: Fraction, index: int) -> None:
        self.polynomial: list[Fraction] = list(polynomial)
        self.low: Fraction = low
        self.high: Fraction = high
        self.index: int = index

    def refine(self, bits: int) -> None:
        """Bisections down to a width below ``2**-bits``."""
        self.low, self.high = dup_refine_real_root(self.polynomial, self.low, self.high, Fraction(1, 2**bits))

    def box(self) -> _Box:
        return _Box(self.low, self.high)


def _compare(x: _RealRoot, y: _RealRoot) -> int:
    """The sign of ``x - y``, certified: the intervals are refined until
    they are disjoint."""
    if x.polynomial == y.polynomial:
        # the isolating intervals of the roots of one polynomial are in their order
        return (x.index > y.index) - (x.index < y.index)
    bits = 16
    while not (x.high < y.low or y.high < x.low):
        if bits > _BITS:
            raise NotImplementedError('two singular values are not separated at the precision 2**-%d' % (_BITS,))
        x.refine(bits)
        y.refine(bits)
        bits *= 2
    return -1 if x.high < y.low else 1


def _roots_at(f: Sequence[Sequence[Fraction]], norm: Sequence[Fraction], alpha: _RealRoot) -> list[_RealRoot]:
    """The roots, in increasing order, of the polynomial ``f`` over the
    number field (coefficients: polynomials in its generator) at the real
    root ``alpha`` of the polynomial of the field, where all of them are
    real: they are roots of the square-free ``norm``, and the other real
    roots of the norm are discarded where interval arithmetic shows that
    ``f`` does not vanish."""
    degree = len(f) - 1
    candidates = [_RealRoot(norm, low, high, index) for index, (low, high) in enumerate(dup_isolate_real_roots_sqf(list(norm)))]
    bits = 16
    while len(candidates) > degree:
        if bits > _BITS:
            raise NotImplementedError('the roots of a factor of the characteristic polynomial are not told from their '
                                      'conjugates at the precision 2**-%d' % (_BITS,))
        alpha.refine(bits)
        kept: list[_RealRoot] = []
        for candidate in candidates:
            candidate.refine(bits)
            t = candidate.box()
            total = _Box(Fraction(0), Fraction(0))
            for c in f:
                total = _box_add(_box_mul(total, t), _box_value(c, alpha.box()))
            if total.low <= 0 <= total.high:
                kept.append(candidate)
        candidates = kept
        bits *= 2
    if len(candidates) != degree:
        raise ArithmeticError('%d real roots for a factor of degree %d of the characteristic polynomial of a symmetric '
                              'matrix' % (len(candidates), degree))
    return candidates


def _orthogonal(D: Domain[T], vectors: Sequence[Sequence[T]]) -> list[tuple[list[T], T]]:
    """Gram-Schmidt without normalisation over a field of real numbers
    (or a field of polynomials in a real eigenvalue): the orthogonal
    vectors with their squared norms."""
    def dot(u: Sequence[T], v: Sequence[T]) -> T:
        total = D.zero
        for x, y in zip(u, v):
            if not D.is_zero(x) and not D.is_zero(y):
                total = D.add(total, D.mul(x, y))
        return total

    done: list[tuple[list[T], T]] = []
    for vector in vectors:
        current = list(vector)
        for other, norm in done:
            factor = D.mul(dot(other, current), D.invert(norm))
            if not D.is_zero(factor):
                current = [D.sub(x, D.mul(factor, y)) for x, y in zip(current, other)]
        done.append((current, dot(current, current)))
    return done


def _field_nullspace(matrix: DomainMatrix[T]) -> list[list[T]]:
    """A basis of the null space over a field, one at the free
    coordinate."""
    D = matrix.domain
    reduced, pivots = matrix.rref()
    basis: list[list[T]] = []
    for free in range(matrix.ncols):
        if free in pivots:
            continue
        vector = [D.zero]*matrix.ncols
        vector[free] = D.one
        for i, column in enumerate(pivots):
            vector[column] = D.neg(reduced.rows[i][free])
        basis.append(vector)
    return basis


class _Vectors:
    """An orthogonal pair of singular vectors for all the roots of a
    factor: ``right`` over ``K[t]/(f)`` with its squared norm, and
    ``left = M*right`` (of the squared norm ``t*squared``)."""

    def __init__(self, right: Sequence[list[list[Fraction]]], squared: list[list[Fraction]],
                 left: Sequence[list[list[Fraction]]]) -> None:
        self.right: list[list[list[Fraction]]] = list(right)
        self.squared: list[list[Fraction]] = squared
        self.left: list[list[list[Fraction]]] = list(left)


class _Eigenspaces:
    """The eigenspaces of ``M^T M`` for the roots of one irreducible
    factor ``f`` over the number field, with the square-free part
    ``norm`` of the norm of ``f``."""

    def __init__(self, factor: Sequence[list[Fraction]], norm: Sequence[Fraction], vectors: Sequence[_Vectors]) -> None:
        self.factor: list[list[Fraction]] = list(factor)
        self.norm: list[Fraction] = list(norm)
        self.vectors: list[_Vectors] = list(vectors)


class _Column:
    """A singular value (the square root of ``value``, whose root is
    ``root``) with the entries of its singular vectors."""

    def __init__(self, root: _RealRoot, value: Expr, right: Sequence[Expr], left: Sequence[Expr]) -> None:
        self.root: _RealRoot = root
        self.value: Expr = value
        self.right: list[Expr] = list(right)
        self.left: list[Expr] = list(left)


def _at(K: AlgebraicField, element: Sequence[list[Fraction]], value: Expr) -> Expr:
    """The element of ``K[t]/(f)`` at the root ``value`` of ``f``, by
    Horner's rule."""
    result: Expr = Integer(0)
    for c in element:
        result = result*value + K.to_expr(c)
    return result


def _root_values(K: AlgebraicField, factor: Sequence[list[Fraction]], found: Sequence[_RealRoot], unknown: Symbol) -> list[Expr]:
    """The expressions of the roots ``found`` of the monic ``factor`` (in
    increasing order): in the field for the degree 1, by the formula for
    the degree 2, the indexed real roots of the norm otherwise. ``K``
    writes the elements of the field at the embedding."""
    degree = len(factor) - 1
    if degree == 1:
        return [K.to_expr(K.neg(factor[1]))]
    if degree == 2:
        b, c = factor[1], factor[2]
        discriminant = K.to_expr(K.sub(K.mul(b, b), K.mul(K.from_int(4), c)))
        return [(-K.to_expr(b) - sqrt(discriminant))/2, (-K.to_expr(b) + sqrt(discriminant))/2]
    norm = found[0].polynomial
    top = len(norm) - 1
    polynomial: Expr = Integer(0)
    for k, coefficient in enumerate(norm):
        polynomial = polynomial + number_from_fraction(coefficient)*unknown**(top - k)
    return [indexed_root(polynomial, unknown, root.index) for root in found]


def _eigenspaces(K: AlgebraicField, rows: Sequence[Sequence[list[Fraction]]], cols: int) -> list[_Eigenspaces]:
    """The eigenspaces of ``M^T M`` for its eigenvalues which are not
    zero, ``M`` (``rows``) over the number field."""
    M = DomainMatrix(rows, K, cols)
    gram = M.transpose()*M
    _, factors = K.factor_dense(gram.charpoly())
    spaces: list[_Eigenspaces] = []
    for factor, multiplicity in factors:
        if len(factor) == 2 and not factor[1]:
            continue
        F = QuotientField(K, factor)
        shifted = DomainMatrix([[F.sub(F.from_ground(e), F.generator) if i == j else F.from_ground(e)
                                 for j, e in enumerate(row)] for i, row in enumerate(gram.rows)], F, cols)
        basis = _field_nullspace(shifted)
        if len(basis) != multiplicity:
            raise ArithmeticError('an eigenspace of the dimension %d for the multiplicity %d' % (len(basis), multiplicity))
        vectors: list[_Vectors] = []
        for vector, squared in _orthogonal(F, basis):
            image: list[list[list[Fraction]]] = []
            for row in rows:
                total = F.zero
                for e, v in zip(row, vector):
                    if e and v:
                        total = F.add(total, F.mul(F.from_ground(e), v))
                image.append(total)
            vectors.append(_Vectors(vector, squared, image))
        norm = dup_monic(dup_sqf_part(dup_ext_norm(factor, K), QQ), QQ)
        spaces.append(_Eigenspaces(factor, norm, vectors))
    return spaces


def _null_vectors(K: AlgebraicField, rows: Sequence[Sequence[list[Fraction]]], cols: int, count: int
                  ) -> list[tuple[list[list[Fraction]], list[Fraction]]]:
    """``count`` orthogonal vectors of the null space of the matrix over
    the number field, with their squared norms."""
    basis = _field_nullspace(DomainMatrix(rows, K, cols))
    if len(basis) < count:
        raise ArithmeticError('a null space of the dimension %d where %d vectors are needed' % (len(basis), count))
    return _orthogonal(K, basis)[:count]


def real_field_svd(M: ExprMatrix, field: RealField, size: Optional[int] = None
                   ) -> list[tuple[ExprMatrix, ExprMatrix, ExprMatrix]]:
    """The singular value decompositions ``(U, S, V)`` of the matrix
    ``M``, whose entries are polynomials with rational coefficients in
    the generator of ``field``, at each real root of the polynomial of
    the field (in the order of ``field.embeddings``): ``M = U*S*V.T``
    there, with orthonormal columns and the singular values in decreasing
    order. The decomposition is the compact one (the singular values
    which are not zero); with ``size``, at least the rank, it has
    ``size`` columns: zeros on the diagonal of ``S`` with orthonormal
    vectors of the null spaces of ``M`` and ``M.T``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.svd_numberfield import real_embeddings, real_field_svd
    >>> a = Symbol('a')
    >>> U, S, V = real_field_svd(ExprMatrix.from_rows([[a, 2], [1, a]]), real_embeddings(a**2 - 2, a), 2)[1]
    >>> U, S, V
    (ExprMatrix([[sqrt(6)/3, -sqrt(3)/3], [sqrt(3)/3, sqrt(6)/3]]), ExprMatrix([[3, 0], [0, 0]]), ExprMatrix([[sqrt(3)/3, -sqrt(6)/3], [sqrt(6)/3, sqrt(3)/3]]))
    """
    if M.cols > M.rows:
        return [(U, S, V) for V, S, U in real_field_svd(M.transpose(), field, size)]
    a = field.generator
    K = AlgebraicField(field.polynomial, a)
    try:
        rows = [[K.from_expr(expand(M[i, j])) for j in range(M.cols)] for i in range(M.rows)]
    except (ValueError, BasePolynomialError):
        raise NotImplementedError('the entries of %s are not polynomials in %s with rational coefficients' % (M, a))
    unknown = Symbol('_lambda' if a.name != '_lambda' else '_lambda0')
    spaces = _eigenspaces(K, rows, M.cols)
    rank = sum(len(space.factor) - 1 for space in spaces for _ in space.vectors)
    if size is None:
        size = rank
    if not rank <= size <= M.cols:
        raise ValueError('%d columns for a matrix of the rank %d with %d columns' % (size, rank, M.cols))
    missing = size - rank
    right_null = _null_vectors(K, rows, M.cols, missing) if missing else []
    left_null = _null_vectors(K, [[rows[i][j] for i in range(M.rows)] for j in range(M.cols)], M.rows, missing) if missing else []
    zero: Expr = Integer(0)
    results: list[tuple[ExprMatrix, ExprMatrix, ExprMatrix]] = []
    for embedding in field.embeddings:
        # the elements of the field are written with the root
        E = AlgebraicField(field.polynomial, embedding.value)
        alpha = _RealRoot(field.polynomial, embedding.low, embedding.high, 0)
        columns: list[_Column] = []
        for space in spaces:
            found = _roots_at(space.factor, space.norm, alpha)
            for root, value in zip(found, _root_values(E, space.factor, found, unknown)):
                sigma = sqrt(value)
                for pair in space.vectors:
                    length = sqrt(_at(E, pair.squared, value))
                    columns.append(_Column(root, value, [_at(E, e, value)/length for e in pair.right],
                                           [_at(E, e, value)/(length*sigma) for e in pair.left]))
        columns.sort(key=cmp_to_key(lambda x, y: _compare(y.root, x.root)))
        sigmas = [sqrt(column.value) for column in columns] + [zero]*missing
        left = [column.left for column in columns] + [[E.to_expr(e)/sqrt(E.to_expr(squared)) for e in vector]
                                                      for vector, squared in left_null]
        right = [column.right for column in columns] + [[E.to_expr(e)/sqrt(E.to_expr(squared)) for e in vector]
                                                        for vector, squared in right_null]
        U = ExprMatrix(M.rows, size, [left[j][i] for i in range(M.rows) for j in range(size)])
        V = ExprMatrix(M.cols, size, [right[j][i] for i in range(M.cols) for j in range(size)])
        S = ExprMatrix(size, size, [sigmas[i] if i == j else zero for i in range(size) for j in range(size)])
        results.append((U, S, V))
    return results
