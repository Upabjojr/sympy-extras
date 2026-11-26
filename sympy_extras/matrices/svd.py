r"""Exact singular values and the singular value decomposition.

The singular values of a real matrix $A$ are the square roots of the
eigenvalues of the symmetric matrix $A^T A$, and a decomposition $A = U
\Sigma V^T$ is made of orthonormal eigenvectors $v_i$ of $A^T A$ and the
vectors $u_i = A v_i / \sigma_i$ [1]_. Here it is computed exactly:

* the eigenvectors of $A^T A$ are found once for all the roots of each
  irreducible factor $f$ of its characteristic polynomial, by elimination
  over $\mathbb{Q}[t]/(f)$ (:mod:`sympy_extras.matrices.eigen`);
* inside an eigenspace of dimension greater than one they are made
  orthogonal by the Gram–Schmidt process *without square roots*, which
  stays in that field (the squared norm of a real eigenvector is not
  zero at any root, so it is invertible there);
* the roots $\lambda$ of $f$ are substituted, $\sigma = \sqrt{\lambda}$,
  and each vector is divided by the square root of its squared norm. The
  three real roots of an irreducible cubic are written in Viete's
  trigonometric form, since their radical form goes through complex
  numbers.

Eigenvectors for different eigenvalues of a symmetric matrix are
orthogonal, so nothing else is needed. The decomposition returned is the
compact one: only the nonzero singular values, in decreasing order.

An $m \times n$ matrix has $\min(m, n)$ singular values, zeros included:
:func:`singular_values` takes the eigenvalues of the smaller of $A^* A$
and $A A^*$, which have the same nonzero eigenvalues.

Floating point entries are the rational numbers they store
(:mod:`sympy_extras.matrices.linalg`): the Gram matrix and its
characteristic polynomial are exact, the singular values are the square
roots of its exactly isolated roots, written as floats, and a singular
value which is zero for the numbers stored is the exact ``0`` (never a
rounding error such as ``9.8e-16*I``).

A matrix with symbols (taken to be real) has no decomposition of one
shape: the rank changes with their values, and so do the singular vectors
where two singular values meet. :func:`svd` decomposes the matrices of
generic rank 1 (``M = x y^*``: a row which is not zero gives ``y``) and
those with two rows or two columns (the eigenvectors ``(q, \lambda - p)``
of the Gram matrix ``[[p, q], [\bar q, r]]``), when the assumptions of
the symbols exclude these changes.

Examples
========

>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.svd import singular_values, svd
>>> A = ExprMatrix.from_rows([[3, 0], [4, 5]])
>>> singular_values(A)
[3*sqrt(5), sqrt(5)]
>>> U, S, V = svd(ExprMatrix.from_rows([[2, 0], [0, -3], [0, 0]]))
>>> U, S, V
(ExprMatrix([[0, 1], [-1, 0], [0, 0]]), ExprMatrix([[3, 0], [0, 2]]), ExprMatrix([[0, 1], [1, 0]]))
>>> U*S*V.transpose() == ExprMatrix.from_rows([[2, 0], [0, -3], [0, 0]])
True

References
==========

.. [1] G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., Johns
       Hopkins University Press, 2013, Section 2.4 (the singular value
       decomposition) and Section 8.6.
.. [2] R. A. Horn, C. R. Johnson, *Matrix Analysis*, 2nd ed., Cambridge
       University Press, 2013, Section 2.6.
"""
from __future__ import annotations

from typing import Sequence, TypeVar

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import ImaginaryUnit, Integer, Rational, number_from_fraction, pi
from sympy_extras.core.power import sqrt
from sympy_extras.core.relational import ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions import acos, cos
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.complexrootof import all_roots
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

from .dense import ExprMatrix
from .linalg import (_complex_lift, approximate, approximate_matrix, conjugate_transpose, det, exact_matrix, float_precision,
                     normal, rank)
from .eigen import (_Field, _GaussianField, _RationalField, _characteristic_factors, _column, _extension, _field_nullspace, _fresh_symbol,
                    _shifted, eigenvalues)

__all__ = ['singular_values', 'svd']

T = TypeVar('T')


def _gram(M: ExprMatrix) -> ExprMatrix:
    """``M^* M``, the star being the conjugate transpose."""
    product = conjugate_transpose(M) * M
    return product.applyfunc(normal) if product.has(ImaginaryUnit) else product


def _size(value: Expr) -> float:
    """The numerical value of a real number, for the order: the real
    part, the roots of a polynomial with real roots being written
    through complex numbers by the formulas in radicals."""
    return complex(value).real


def singular_values(M: ExprMatrix) -> list[Expr]:
    """The singular values with their multiplicities (zeros included: as
    many as the smaller of the numbers of rows and columns), the symbols
    taken to be real: the square roots of the eigenvalues of ``M.T * M``
    (of ``M^* M`` with the conjugate transpose, for a matrix with ``I``),
    or of ``M * M.T`` for a matrix with more columns than rows. In
    decreasing order for a matrix of numbers.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.svd import singular_values
    >>> a = Symbol('a')
    >>> singular_values(ExprMatrix.from_rows([[1, 1], [1, 1]])), singular_values(ExprMatrix.from_rows([[a, 0], [0, 2]]))
    ([2, 0], [2, sqrt(a**2)])
    >>> singular_values(ExprMatrix.from_rows([[1, 2, 2]])), singular_values(ExprMatrix.from_rows([[1], [2], [2]]))
    ([3], [3])

    With floats in the entries (the exact numbers they store):

    >>> from sympy_extras.core import Float
    >>> singular_values(ExprMatrix.from_rows([[Float(1.0), Float(2.0)], [Float(2.0), Float(4.0)]]))
    [5.00000000000000, 0]
    """
    digits = float_precision([M])
    if digits is not None:
        return [approximate(v, digits) for v in _singular_values(exact_matrix(M), True)]
    return _singular_values(M, False)


def _singular_values(M: ExprMatrix, numerical: bool) -> list[Expr]:
    values: list[Expr] = []
    # the smaller Gram matrix: min(rows, columns) singular values
    gram = _gram(conjugate_transpose(M)) if M.cols > M.rows else _gram(M)
    if all(isinstance(e, Rational) for e in gram.entries):
        # the real forms of the roots (a cubic with three real roots)
        unknown = _fresh_symbol(gram)
        for factor, multiplicity in _characteristic_factors(gram, unknown)[1]:
            for root in (all_roots(factor, unknown, radicals=False) if numerical else _real_roots(factor, unknown)):
                values.extend([sqrt(root)] * multiplicity)
    else:
        for value, multiplicity in eigenvalues(gram).items():
            values.extend([sqrt(value)] * multiplicity)
    if all(not v.free_symbols for v in values):
        values.sort(key=_size, reverse=True)
    return values


def _orthogonal(field: _Field[T], F: QuotientField[T], vectors: Sequence[list[list[T]]]
                ) -> list[tuple[list[list[T]], list[T]]]:
    """Gram-Schmidt without normalisation over ``F``: the orthogonal
    vectors with their squared norms, for the Hermitian product
    ``sum(conjugate(u_i)*v_i)``: the generator of ``F``, an eigenvalue of
    a Hermitian matrix, is real, so that the conjugate of an element is
    the polynomial of the conjugate coefficients."""
    def dot(u: Sequence[list[T]], v: Sequence[list[T]]) -> list[T]:
        total = F.zero
        for a, b in zip(u, v):
            if a and b:
                total = F.add(total, F.mul(F.reduce([field.conjugate(c) for c in a]), b))
        return total

    done: list[tuple[list[list[T]], list[T]]] = []
    for vector in vectors:
        current = list(vector)
        for other, norm in done:
            factor = F.mul(dot(other, current), F.invert(norm))
            if factor:
                current = [F.sub(a, F.mul(factor, b)) for a, b in zip(current, other)]
        done.append((current, dot(current, current)))
    return done


def _real_roots(factor: Expr, unknown: Symbol) -> list[Expr]:
    """The roots of an irreducible factor of the characteristic
    polynomial of a symmetric matrix of rational numbers, which are real:
    a cubic in the trigonometric form of Viete (the radical form goes
    through complex numbers), the others in radicals."""
    polynomial = Poly(factor, unknown)
    coefficients = polynomial.all_coeffs()
    if polynomial.degree() == 3 and all(isinstance(c, Rational) for c in coefficients):
        a, b, c, d = (v.as_fraction() for v in coefficients if isinstance(v, Rational))
        # x = y - b/(3a): y**3 + p*y + q with p < 0 for three real roots
        p = (3*a*c - b*b)/(3*a*a)
        q = (2*b**3 - 9*a*b*c + 27*a*a*d)/(27*a**3)
        shift = number_from_fraction(-b/(3*a))
        radius = 2*sqrt(number_from_fraction(-p/3))
        angle = acos(number_from_fraction(3*q/(2*p))*sqrt(number_from_fraction(-3/p)))/3
        return [shift + radius*cos(angle - 2*pi*k/3) for k in range(3)]
    found = roots(factor, unknown)
    if not isinstance(found, dict) or sum(found.values()) != polynomial.degree():
        # no radical form (an unsolvable quintic): the isolated roots, as eigenvalues gives them
        return all_roots(factor, unknown, radicals=False)
    return list(found)


def _is_gaussian(e: Expr) -> bool:
    """Whether ``e`` is ``a + b*I`` with rational numbers."""
    if e.free_symbols:
        return False
    re, im = e.as_real_imag()
    return isinstance(re, Rational) and isinstance(im, Rational)


def _singular_vectors(field: _Field[T], gram: ExprMatrix, numerical: bool = False) -> list[tuple[Expr, ExprMatrix]]:
    """``(lambda, v)``: the positive eigenvalues of the Gram matrix with
    orthonormal eigenvectors."""
    unknown = _fresh_symbol(gram)
    _, factors = _characteristic_factors(gram, unknown)
    zero: Expr = Integer(0)
    pairs: list[tuple[Expr, ExprMatrix]] = []
    for factor, _ in factors:
        if factor.subs(unknown, zero) == 0:
            continue
        F = _extension(field, factor, unknown)
        orthogonal = _orthogonal(field, F, _field_nullspace(_shifted(field, F, gram)))
        for value in (all_roots(factor, unknown, radicals=False) if numerical else _real_roots(factor, unknown)):
            for vector, norm in orthogonal:
                column = _column(field, vector, unknown).subs(unknown, value)
                length = sqrt(_column(field, [norm], unknown)[0, 0].subs(unknown, value))
                pairs.append((value, column / length))
    return pairs


def svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """The compact singular value decomposition ``(U, S, V)`` of a matrix
    of rational numbers of rank ``r``: ``M = U * S * V.T`` with ``S`` the
    ``r`` by ``r`` diagonal matrix of the nonzero singular values in
    decreasing order, and ``U`` (``m`` by ``r``) and ``V`` (``n`` by
    ``r``) with orthonormal columns. For a matrix of rational numbers
    and ``I``, ``M = U * S * V^*`` with the conjugate transpose
    (:func:`~sympy_extras.matrices.linalg.conjugate_transpose`) and
    columns orthonormal for the Hermitian product.

    Singular values which are not expressed in radicals are written with
    the isolated roots of their polynomial
    (:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`). A matrix
    of floats is decomposed exactly for the numbers stored (singular
    values of any degree) and the three matrices are written with floats.

    A matrix with symbols, taken to be real, is decomposed when its
    generic rank is 1 or when it has two rows or two columns, provided the
    assumptions of the symbols keep the rank (the shape of the compact
    decomposition) and the singular vectors from changing; the singular
    values are then not ordered. ``NotImplementedError`` otherwise, with
    the quantity which may vanish.

    >>> from sympy_extras.core import Symbol
    >>> p = Symbol('p', positive=True)
    >>> svd(ExprMatrix.from_rows([[p, 0], [0, 2]]))
    (ExprMatrix([[1, 0], [0, 1]]), ExprMatrix([[p, 0], [0, 2]]), ExprMatrix([[1, 0], [0, 1]]))
    >>> svd(ExprMatrix.from_rows([[p, 2*p]]))
    (ExprMatrix([[1]]), ExprMatrix([[sqrt(5)*p]]), ExprMatrix([[sqrt(5)/5], [2*sqrt(5)/5]]))

    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.svd import svd
    >>> U, S, V = svd(ExprMatrix.from_rows([[1, 1], [1, 1]]))
    >>> U, S, V
    (ExprMatrix([[sqrt(2)/2], [sqrt(2)/2]]), ExprMatrix([[2]]), ExprMatrix([[sqrt(2)/2], [sqrt(2)/2]]))
    """
    digits = float_precision([M])
    if digits is not None:
        U, S, V = _svd(exact_matrix(M), True)
        return approximate_matrix(U, digits), approximate_matrix(S, digits), approximate_matrix(V, digits)
    return _svd(M, False)


def _svd(M: ExprMatrix, numerical: bool) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    gram = _gram(M)
    if all(isinstance(e, Rational) for e in M.entries):
        pairs = _singular_vectors(_RationalField(), gram, numerical)
    elif all(_is_gaussian(e) for e in M.entries):
        # the eigenvectors of the Hermitian matrix M^* M over QQ(I)[t]/(f): its characteristic polynomial
        # has rational coefficients and real roots, and a factor irreducible over QQ is irreducible over QQ(I)
        lift = _complex_lift([ImaginaryUnit()])
        if lift is None:
            raise NotImplementedError('the singular value decomposition of %s' % (M,))
        pairs = _singular_vectors(_GaussianField(lift), gram, numerical)
    elif any(e.free_symbols for e in M.entries):
        return _symbolic_svd(M)
    else:
        raise NotImplementedError('the singular value decomposition of a matrix whose entries are not rational numbers, '
                                  'rational numbers and I, or expressions with symbols')
    pairs.sort(key=lambda pair: _size(pair[0]), reverse=True)
    r = len(pairs)
    zero: Expr = Integer(0)
    sigma = [sqrt(value) for value, _ in pairs]
    left = [(M * vector) / s for (_, vector), s in zip(pairs, sigma)]
    U = ExprMatrix(M.rows, r, [left[j][i, 0] for i in range(M.rows) for j in range(r)])
    V = ExprMatrix(M.cols, r, [pairs[j][1][i, 0] for i in range(M.cols) for j in range(r)])
    S = ExprMatrix(r, r, [sigma[i] if i == j else zero for i in range(r) for j in range(r)])
    return U, S, V


def _nonzero(e: Expr) -> bool:
    """Whether ``e`` is known not to vanish for real values of its symbols
    within their assumptions: by the core, then by the decision procedure
    of :func:`sympy_extras.assumptions.ask.ask` (``p**2 - p + 1``)."""
    from sympy_extras.assumptions.ask import ask
    if e.is_zero is not None:
        return e.is_zero is False
    real: dict[Basic, Basic] = {s: Dummy(s.name, real=True) for s in e.free_symbols
                                if isinstance(s, Symbol) and s.is_real is None}
    question = ne(e.xreplace(real), 0)
    return attempt(lambda: ask(question), settings.timeout, native=True) is True


def _symbolic_svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """The compact decomposition of a matrix with symbols, taken to be
    real: of generic rank 1, or with two rows or two columns. The rank
    must be the same for all the values of the symbols (the shape of the
    decomposition is the rank): what must not vanish is asked of the
    assumptions of the symbols, ``NotImplementedError`` otherwise."""
    if M.cols > M.rows:
        V, S, U = _symbolic_svd(conjugate_transpose(M))
        return U, S, V
    generic = rank(M)
    if generic == 1:
        return _rank_one_svd(M)
    if generic == 2 and M.cols == 2:
        return _two_column_svd(M)
    raise NotImplementedError('the singular value decomposition of a matrix with symbols of rank %d with %d rows and %d columns '
                              '(done: rank 1, two rows, two columns)' % (generic, M.rows, M.cols))


def _rank_one_svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """``M = x*y^*`` of rank 1: a row ``r`` of ``M`` which is not zero is
    a multiple of ``y^*``, so that ``V = r^*/|r|``, the singular value is
    the Frobenius norm of ``M`` and ``U = M*V/sigma``."""
    for i in range(M.rows):
        if any(_nonzero(M[i, j]) for j in range(M.cols)):
            break
    else:
        raise NotImplementedError('the singular value decomposition of a matrix of rank 1 needs an entry which is known not to '
                                  'vanish (a symbol declared positive or nonzero): the matrix may be zero, of rank 0, in %s'
                                  % (M,))
    row = ExprMatrix(1, M.cols, [M[i, j] for j in range(M.cols)])
    star = conjugate_transpose(row)
    length = sqrt(normal((row*star)[0, 0]))
    gram = _gram(M)
    sigma = sqrt(normal(add(*[gram[j, j] for j in range(gram.rows)])))
    V = star / length
    U = (M*V) / sigma
    return U.applyfunc(normal), ExprMatrix(1, 1, [sigma]), V.applyfunc(normal)


def _two_column_svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """Two columns, rank 2: the Gram matrix ``[[p, q], [conjugate(q),
    r]]`` has the eigenvalues ``(p + r +- sqrt((p - r)**2 + 4*|q|**2))/2``
    with the eigenvectors ``(q, lambda - p)``, which are not zero and
    orthogonal when ``q`` is not zero; for ``q = 0`` they are the unit
    vectors. ``q`` must be zero identically or known not to vanish, and
    so must the determinant ``p*r - |q|**2``."""
    gram = _gram(M).applyfunc(normal)
    p, q, q_, r = gram[0, 0], gram[0, 1], gram[1, 0], gram[1, 1]
    zero: Expr = Integer(0)
    one: Expr = Integer(1)
    values: list[Expr]
    vectors: list[ExprMatrix]
    if q == 0:
        for value in (p, r):
            if not _nonzero(value):
                raise NotImplementedError('the singular value %s is not known not to vanish (declare the symbols positive or '
                                          'nonzero): the rank, the shape of the compact decomposition, depends on it'
                                          % (sqrt(value),))
        values = [p, r]
        vectors = [ExprMatrix(2, 1, [one, zero]), ExprMatrix(2, 1, [zero, one])]
        if (r - p).is_positive is True:
            values.reverse()
            vectors.reverse()
    else:
        if not _nonzero(q):
            raise NotImplementedError('the singular vectors change where %s vanishes, which is not known not to happen '
                                      '(declare the symbols positive or nonzero)' % (q,))
        determinant = normal(p*r - q*q_)
        if not (M.rows == 2 and _nonzero(det(M))) and not _nonzero(determinant.factor()):
            raise NotImplementedError('the matrix is not known to have rank 2 for all the values of the symbols: %s may '
                                      'vanish' % (determinant.factor(),))
        discriminant = sqrt(normal((p - r)**2 + 4*q*q_))
        values = [(p + r + discriminant)/2, (p + r - discriminant)/2]
        vectors = []
        for value in values:
            length = sqrt(q*q_ + (value - p)**2)
            vectors.append(ExprMatrix(2, 1, [q/length, (value - p)/length]))
    sigma = [sqrt(value) for value in values]
    left = [(M*vector) / s for vector, s in zip(vectors, sigma)]
    U = ExprMatrix(M.rows, 2, [left[j][i, 0] for i in range(M.rows) for j in range(2)])
    V = ExprMatrix(2, 2, [vectors[j][i, 0] for i in range(2) for j in range(2)])
    S = ExprMatrix(2, 2, [sigma[0], zero, zero, sigma[1]])
    return U, S, V
