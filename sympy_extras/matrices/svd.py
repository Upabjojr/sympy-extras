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

A matrix with symbols (taken to be real) has no compact decomposition of
one shape: the rank changes with their values, and so do the singular
vectors where two singular values meet. :func:`svd` decomposes the
matrices of generic rank 1 (``M = x y^*``: a row which is not zero gives
``y``) and those with two rows or two columns (the eigenvectors ``(q,
\lambda - p)`` of the Gram matrix ``[[p, q], [\bar q, r]]``), in the
shape of the generic rank. At the isolated values of the symbols where
the rank is lower (``a = 0`` in ``[[a, 0], [0, 2]]``) the formulas of the
singular values hold, with the value 0, and the columns of ``U`` and
``V`` which ``M v / \sigma`` no longer gives are completed to orthonormal
ones as cases of ``Piecewise`` entries, the isolated values first: the
decomposition is not compact there.

The other matrices with symbols (any generic rank; those of two columns
whose singular vectors change where ``q = 0``) are decomposed when their
entries are polynomials in the symbols with rational coefficients. Let
$G = M^T M$ and $s$ the product of the distinct irreducible factors of
its characteristic polynomial, so that $s(G) = 0$. Where the roots of $s$
are distinct, the orthogonal projector on the eigenspace of a root
$\lambda$ is $N(\lambda) / s'(\lambda)$ with $N(\lambda) = (s(t) / (t -
\lambda))(G)$, a matrix of polynomials in $\lambda$ (for a simple
eigenvalue, the adjugate of $\lambda - G$ up to a factor) [3]_: columns
of it, made orthonormal by the Gram-Schmidt process written with
determinants, are the singular vectors $v$, and $u = M v /
\sqrt{\lambda}$. Everything is computed with polynomials reduced by the
factor of $\lambda$, without fractions. The roots are written by the
formulas up to the degree 2, in the trigonometric form for a cubic and
as indexed real roots
(:class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`, from the
largest) beyond. The formulas fail only where one of these polynomials
in the symbols vanishes: the discriminants and the resultants of the
factors (two singular values meet), their trailing coefficients (a
singular value vanishes) and the resultants of the factors with the Gram
determinants of the chosen columns (with one symbol, other columns are
taken where the first ones fail at a value which is not rational, as
cases with the condition that a polynomial does not vanish). A matrix which is made of blocks, up
to permutations of its rows and columns, is decomposed block by block:
singular values of different blocks may meet. Each irreducible factor of
these polynomials which may vanish at real values within the assumptions
of the symbols must give a symbol as a polynomial in the others (``a =
1``, ``a = b``): the matrix is decomposed again there, with one symbol
less, into the same shape (the singular values which are 0 with
orthonormal vectors of the null spaces of ``M`` and ``M^T``), and that
decomposition is a case of the ``Piecewise`` entries of ``U``, ``S`` and
``V``. With one symbol, the other factors vanish at irrational numbers
(``a**2 = 2``): each of their real roots is a case too (``Eq(a,
sqrt(2))``, ``Eq(a, -sqrt(2))``, ``Eq(a, IndexedRoot(...))`` from the
degree 3), where the matrix of numbers is decomposed exactly over the
number field of the root (:mod:`sympy_extras.matrices.svd_numberfield`). When a
factor gives no case (a curve which is not a graph; a number which is
not rational in a matrix with another symbol) ``NotImplementedError``
is raised: no decomposition is returned which fails on a subset of the
values.

A matrix of numbers which are polynomials in one real algebraic number
(a square root of a rational number, a real
:class:`~sympy_extras.polys.complexrootof.ComplexRootOf` or
:class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`) is decomposed
over the number field as well.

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
.. [3] T. Kato, *Perturbation Theory for Linear Operators*, Springer,
       1995, Chapter I, Section 5 (the eigenprojections as polynomials
       of the operator) and Chapter II (their dependence on a
       parameter).
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product
from typing import Callable, Optional, Sequence, TypeVar

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ImaginaryUnit, Integer, Rational, number_from_fraction, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.logic import Boolean, and_, to_boolean, true
from sympy_extras.core.relational import eq, ge, gt, ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions import acos, cos
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.cad.indexedroot import IndexedRoot, indexed_root
from sympy_extras.polys.complexrootof import ComplexRootOf, all_roots
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, discriminant, factor_list, gcd, resultant
from sympy_extras.polys.rootisolation import dup_isolate_real_roots_sqf, dup_refine_real_root
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

from .dense import ExprMatrix
from .linalg import (_complex_lift, approximate, approximate_matrix, conjugate_transpose, det, exact_matrix, float_precision,
                     normal, nullspace, rank)
from .eigen import (_Field, _GaussianField, _RationalField, _characteristic_factors, _column, _extension, _field_nullspace, _fresh_symbol,
                    _shifted, eigenvalues)
from .svd_numberfield import Embedding, RealField, real_embeddings, real_field_svd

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

    A matrix with symbols, taken to be real, is decomposed in the shape
    of its generic rank ``r``. Where the assumptions of the symbols do
    not keep the rank from being lower, or two singular values from
    meeting with a change of the singular vectors, at isolated values
    (or where a symbol is a polynomial in the others), the entries of
    ``U``, ``S`` and ``V`` have cases (``Piecewise``, those values
    first), ``S`` with zeros on its diagonal where the rank is lower: the
    columns stay orthonormal and ``M = U * S * V.T`` at every value. The
    singular values of a matrix of generic rank above 2 are the square
    roots of the roots of the factors of the characteristic polynomial
    of ``M.T * M``: in radicals for the degrees 1 and 2, in trigonometric
    form for a cubic, and the indexed real roots
    (:class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`) of the
    factors of higher degree. The singular values are in decreasing
    order when the order is decided for all the values of the symbols
    (the roots of one factor are), and in no particular order otherwise.
    With one symbol, the irrational values where they change are cases
    as well (``Eq(a, sqrt(2))``, ``Eq(a, IndexedRoot(a**3 - a - 1, a,
    0))``), with the exact decomposition of the matrix of numbers there.
    ``NotImplementedError`` where the cases are not written: the entries
    are not polynomials in the symbols with rational coefficients (above
    the rank 1 and two rows or columns), or the singular vectors change
    on a set which is not ``symbol = polynomial in the others`` (a
    curve, an irrational value of a symbol when there is another one).

    A matrix of numbers may also have entries which are polynomials with
    rational coefficients in one real algebraic number, the square root
    of a rational number or a real root of a polynomial
    (:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`,
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`):

    >>> from sympy_extras.core import Integer, sqrt
    >>> svd(ExprMatrix.from_rows([[sqrt(Integer(2)), 2], [1, sqrt(Integer(2))]]))
    (ExprMatrix([[sqrt(6)/3], [sqrt(3)/3]]), ExprMatrix([[3]]), ExprMatrix([[sqrt(3)/3], [sqrt(6)/3]]))

    >>> t = Symbol('t')
    >>> U, S, V = svd(ExprMatrix.from_rows([[1, t, 0], [0, 1, 0], [0, 0, t]]))
    >>> S[0, 0], S[2, 2], U[2, 2]
    (Piecewise((1, Eq(t, 0)), (sqrt(t**2/2 + sqrt(t**2*(t**2 + 4))/2 + 1), True)), Piecewise((0, Eq(t, 0)), (sqrt(t**2), True)), Piecewise((1, Eq(t, 0)), (t/sqrt(t**2), True)))

    >>> from sympy_extras.core import Symbol
    >>> p, a = Symbol('p', positive=True), Symbol('a')
    >>> svd(ExprMatrix.from_rows([[p, 0], [0, 2]]))
    (ExprMatrix([[1, 0], [0, 1]]), ExprMatrix([[p, 0], [0, 2]]), ExprMatrix([[1, 0], [0, 1]]))
    >>> svd(ExprMatrix.from_rows([[p, 2*p]]))
    (ExprMatrix([[1]]), ExprMatrix([[sqrt(5)*p]]), ExprMatrix([[sqrt(5)/5], [2*sqrt(5)/5]]))
    >>> svd(ExprMatrix.from_rows([[a, 0], [0, 2]]))
    (ExprMatrix([[Piecewise((1, Eq(a, 0)), (a/sqrt(a**2), True)), 0], [0, 1]]), ExprMatrix([[sqrt(a**2), 0], [0, 2]]), ExprMatrix([[1, 0], [0, 1]]))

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
        return _real_field_svd(M)
    pairs.sort(key=lambda pair: _size(pair[0]), reverse=True)
    r = len(pairs)
    zero: Expr = Integer(0)
    sigma = [sqrt(value) for value, _ in pairs]
    left = [(M * vector) / s for (_, vector), s in zip(pairs, sigma)]
    U = ExprMatrix(M.rows, r, [left[j][i, 0] for i in range(M.rows) for j in range(r)])
    V = ExprMatrix(M.cols, r, [pairs[j][1][i, 0] for i in range(M.cols) for j in range(r)])
    S = ExprMatrix(r, r, [sigma[i] if i == j else zero for i in range(r) for j in range(r)])
    return U, S, V


def _real_field_svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """The compact decomposition of a matrix of numbers which are
    polynomials with rational coefficients in one real algebraic number:
    the square root of a positive rational number or a real root of a
    polynomial (:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`,
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`), see
    :mod:`sympy_extras.matrices.svd_numberfield`."""
    refusal = NotImplementedError('the singular value decomposition of a matrix whose entries are not rational numbers, '
                                  'rational numbers and I, polynomials in one real algebraic number (a square root of a '
                                  'rational number, a real CRootOf or IndexedRoot), or expressions with symbols')
    half: Expr = Rational(1, 2)
    kernels: list[Expr] = []
    for e in M.entries:
        for node in preorder_traversal(e):
            if not isinstance(node, Expr) or node in kernels:
                continue
            if isinstance(node, (ComplexRootOf, IndexedRoot)) or (
                    isinstance(node, Pow) and node.exp == half and isinstance(node.base, Rational)):
                kernels.append(node)
    if len(kernels) != 1 or kernels[0].is_real is not True:
        raise refusal
    kernel = kernels[0]
    a = Dummy('a')
    if isinstance(kernel, ComplexRootOf):
        polynomial, index = kernel.polynomial_root()
        field = real_embeddings(polynomial.as_expr().subs(kernel.variable, a), a)
    elif isinstance(kernel, IndexedRoot):
        # the minimal polynomial and the index among its real roots
        minimal = kernel.polynomial_root()
        if minimal is None:
            raise refusal
        polynomial, index = minimal
        field = real_embeddings(polynomial.as_expr().subs(polynomial.gens[0], a), a)
    elif isinstance(kernel, Pow):
        # irreducible: the core takes the squares out of the square root of a rational number
        index = 1
        field = real_embeddings(a**2 - kernel.base, a)
        if len(field.embeddings) != 2 or any(isinstance(embedding.value, Rational) for embedding in field.embeddings):
            raise refusal
    else:
        raise refusal
    if index >= len(field.embeddings):
        raise refusal
    embedding = field.embeddings[index]
    rule: dict[Basic, Basic] = {kernel: a}
    entries: list[Expr] = []
    for e in M.entries:
        replaced = e.xreplace(rule)
        if not isinstance(replaced, Expr):
            raise refusal
        entries.append(replaced)
    one = RealField(a, field.polynomial, [Embedding(embedding.low, embedding.high, kernel)])
    try:
        return real_field_svd(ExprMatrix(M.rows, M.cols, entries), one)[0]
    except NotImplementedError as error:
        raise refusal from error


def _nonzero(e: Expr, seconds: Optional[float] = None) -> bool:
    """Whether ``e`` is known not to vanish for real values of its symbols
    within their assumptions: by the core, then by the decision procedure
    of :func:`sympy_extras.assumptions.ask.ask` (``p**2 - p + 1``), within
    ``seconds`` when they are given and less than the time limit of the
    settings."""
    from sympy_extras.assumptions.ask import ask
    if e.is_zero is not None:
        return e.is_zero is False
    real: dict[Basic, Basic] = {s: Dummy(s.name, real=True) for s in e.free_symbols
                                if isinstance(s, Symbol) and s.is_real is None}
    question = ne(e.xreplace(real), 0)
    limit = settings.timeout if seconds is None or (settings.timeout is not None and settings.timeout < seconds) else seconds
    return attempt(lambda: ask(question), limit, native=True) is True


def _vanishing(entries: Sequence[Expr]) -> Optional[Boolean]:
    """The condition under which all the entries vanish: ``None`` when
    one of them is known not to, the conjunction of the equations ``e =
    0`` of the others which are not zero identically otherwise."""
    if any(_nonzero(e) for e in entries if e != 0):
        return None
    # without the numerical factors, and without the products which have another entry as a factor
    cores: list[Expr] = []
    for e in entries:
        if e == 0:
            continue
        core = mul(*[f for f in Mul.make_args(e) if f.free_symbols])
        if core not in cores:
            cores.append(core)
    kept = [c for c in cores if not any(other != c and other in Mul.make_args(c) for other in cores)]
    return and_(*[eq(c, 0) for c in kept])


def _by_cases(cases: Sequence[tuple[Boolean, ExprMatrix]]) -> ExprMatrix:
    """The matrix which is the first one whose condition holds, entry by
    entry: a ``Piecewise`` where the entries differ."""
    _, last = cases[-1]
    entries: list[Expr] = []
    for i in range(last.rows):
        for j in range(last.cols):
            values = [matrix[i, j] for _, matrix in cases]
            if all(v == values[0] for v in values):
                entries.append(values[0])
            else:
                entries.append(piecewise(*[(matrix[i, j], condition) for condition, matrix in cases]))
    return ExprMatrix(last.rows, last.cols, entries)


def _unit(size: int, index: int) -> ExprMatrix:
    zero: Expr = Integer(0)
    one: Expr = Integer(1)
    return ExprMatrix(size, 1, [one if i == index else zero for i in range(size)])


def _perpendicular(u: ExprMatrix) -> ExprMatrix:
    """A vector of the plane with the length of ``u`` and orthogonal to
    it for the Hermitian product: ``(conjugate(u_2), -conjugate(u_1))``."""
    star = conjugate_transpose(u)
    return ExprMatrix(2, 1, [star[0, 1], -star[0, 0]])


def _decided(question: Boolean) -> bool:
    """Whether the relation holds for all real values of its symbols
    within their assumptions (:func:`sympy_extras.assumptions.ask.ask`)."""
    from sympy_extras.assumptions.ask import ask
    real: dict[Basic, Basic] = {s: Dummy(s.name, real=True) for s in question.free_symbols
                                if isinstance(s, Symbol) and s.is_real is None}
    asked = to_boolean(question.xreplace(real))
    return attempt(lambda: ask(asked), settings.timeout, native=True) is True


def _symbolic_svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """The decomposition of a matrix with symbols, taken to be real: of
    generic rank 1, or with two rows or two columns. Its shape is that of
    the generic rank ``r``; at the isolated values of the symbols where
    the rank is lower, ``S`` has zeros on its diagonal (the formulas of
    the singular values hold there) and the columns of ``U`` and ``V``
    are completed to orthonormal ones, as cases of ``Piecewise`` entries.
    ``NotImplementedError`` where the cases are not written."""
    if M.cols > M.rows:
        V, S, U = _symbolic_svd(conjugate_transpose(M))
        return U, S, V
    generic = rank(M)
    if generic == 1:
        return _rank_one_svd(M)
    if generic == 2 and M.cols == 2:
        try:
            return _two_column_svd(M)
        except NotImplementedError as error:
            # the cases which the formulas of two columns do not write: by the general method, where it applies
            try:
                return _general_svd(M, generic)
            except NotImplementedError:
                raise error
    return _general_svd(M, generic)


def _rank_one_svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """``M = x*y^*`` of generic rank 1 (its 2 by 2 minors vanish
    identically, so that the rank is at most 1 at all the values of the
    symbols): a row ``r`` of ``M`` which is not zero is a multiple of
    ``y^*``, so that ``V = r^*/|r|``, the singular value is the Frobenius
    norm of ``M`` and ``U = M*V/sigma``. Where the row vanishes the next
    row which is not zero identically takes its place, and where all of
    them do the matrix is zero: the singular value is 0 and ``U`` and
    ``V`` are any unit vectors (those of the last formula when they are
    constant)."""
    gram = _gram(M)
    sigma = sqrt(normal(add(*[gram[j, j] for j in range(gram.rows)])).factor())
    # from the generic formula on: (the condition under which the rows so far vanish, U, V)
    found: list[tuple[Boolean, ExprMatrix, ExprMatrix]] = []
    so_far: Boolean = true
    complete = False
    for i in range(M.rows):
        entries = [M[i, j] for j in range(M.cols)]
        if all(e == 0 for e in entries):
            continue
        row = ExprMatrix(1, M.cols, entries)
        star = conjugate_transpose(row)
        length = sqrt(normal((row*star)[0, 0]).factor())
        V = (star / length).applyfunc(normal)
        U = ((M*V) / sigma).applyfunc(lambda e: normal(e).together())
        found.append((so_far, U, V))
        vanishing = _vanishing(entries)
        if vanishing is None:
            complete = True
            break
        so_far = and_(so_far, vanishing)
    if not complete:
        # the zero matrix
        _, U, V = found[-1]
        if any(e.free_symbols for e in U.entries):
            U = _unit(M.rows, 0)
        if any(e.free_symbols for e in V.entries):
            V = _unit(M.cols, 0)
        found.append((so_far, U, V))
    # the isolated values first: the conditions of the later formulas imply those of the earlier ones
    found.reverse()
    return (_by_cases([(condition, U) for condition, U, _ in found]), ExprMatrix(1, 1, [sigma]),
            _by_cases([(condition, V) for condition, _, V in found]))


def _two_column_svd(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """Two columns, generic rank 2: the Gram matrix ``[[p, q],
    [conjugate(q), r]]`` has the eigenvalues ``(p + r +- sqrt((p - r)**2 +
    4*|q|**2))/2`` with the eigenvectors ``(q, lambda - p)``, which are
    not zero and orthogonal when ``q`` is not zero; for ``q = 0``
    identically they are the unit vectors, and the singular values (the
    norms of the columns) are in decreasing order when the order is
    decided for all the values of the symbols. ``q`` must be zero
    identically or known not to vanish.

    Where a singular value vanishes (a column of ``M`` for ``q = 0``, the
    determinant otherwise) the column ``M*v/sigma`` of ``U`` is not
    defined: for a square matrix it is the vector orthogonal to the other
    column there (the unit vectors where both vanish), a case of its
    entries; for more rows ``NotImplementedError``."""
    gram = _gram(M).applyfunc(normal)
    p, q, q_, r = gram[0, 0], gram[0, 1], gram[1, 0], gram[1, 1]
    zero: Expr = Integer(0)
    values: list[Expr]
    vectors: list[ExprMatrix]
    #: the conditions under which the singular values vanish (None: never)
    vanishing: list[Optional[Boolean]]
    if q == 0:
        values = [p, r]
        vectors = [_unit(2, 0), _unit(2, 1)]
        vanishing = [_vanishing([M[i, j] for i in range(M.rows)]) for j in range(2)]
        if (r - p).is_positive is True or (not _decided(ge(p, r)) and _decided(gt(r, p))):
            values.reverse()
            vectors.reverse()
            vanishing.reverse()
    else:
        if not _nonzero(q):
            raise NotImplementedError('the singular vectors change where %s vanishes, which is not known not to happen '
                                      '(declare the symbols positive or nonzero)' % (q,))
        determinant = normal(p*r - q*q_)
        vanishing = [None, None]
        if not (M.rows == 2 and _nonzero(det(M))) and not _nonzero(determinant.factor()):
            vanishing[1] = eq(det(M), 0) if M.rows == 2 else eq(determinant.factor(), 0)
        discriminant = sqrt(normal((p - r)**2 + 4*q*q_))
        values = [(p + r + discriminant)/2, (p + r - discriminant)/2]
        vectors = []
        for value in values:
            length = sqrt(q*q_ + (value - p)**2)
            vectors.append(ExprMatrix(2, 1, [q/length, (value - p)/length]))
    sigma = [sqrt(value) for value in values]
    left = [(M*vector) / s for vector, s in zip(vectors, sigma)]
    if any(condition is not None for condition in vanishing):
        if M.rows != 2:
            raise NotImplementedError('a singular value (%s) is not known not to vanish (declare the symbols positive or '
                                      'nonzero): where it does, the column of U is a case which is written for 2 by 2 '
                                      'matrices only' % (', '.join(str(s) for s, c in zip(sigma, vanishing) if c is not None),))
        generic = list(left)
        for j in range(2):
            mine, other = vanishing[j], vanishing[1 - j]
            if mine is None:
                continue
            cases: list[tuple[Boolean, ExprMatrix]] = []
            if other is not None:
                cases.append((and_(mine, other), _unit(2, j)))
            cases.append((mine, _perpendicular(generic[1 - j]) if j == 0 else -_perpendicular(generic[1 - j])))
            cases.append((true, generic[j]))
            left[j] = _by_cases(cases)
    U = ExprMatrix(M.rows, 2, [left[j][i, 0] for i in range(M.rows) for j in range(2)])
    V = ExprMatrix(2, 2, [vectors[j][i, 0] for i in range(2) for j in range(2)])
    S = ExprMatrix(2, 2, [sigma[0], zero, zero, sigma[1]])
    return U, S, V


# The general method for a matrix whose entries are polynomials in real symbols


class _Case:
    """A set of values of the symbols where a formula may fail, in which
    the matrix is decomposed again: ``symbol = value`` there, under
    ``condition`` (the equation, or a weaker one)."""

    def __init__(self, condition: Boolean, symbol: Symbol, value: Expr) -> None:
        self.condition: Boolean = condition
        self.symbol: Symbol = symbol
        self.value: Expr = value


class _Split:
    """Where a polynomial in the symbols may vanish at real values: the
    cases which cover its zeros, and the irreducible factors whose zeros
    are not covered."""

    def __init__(self, cases: Sequence[_Case], blocking: Sequence[Expr]) -> None:
        self.cases: list[_Case] = list(cases)
        self.blocking: list[Expr] = list(blocking)

    def cost(self) -> int:
        return 100*len(self.blocking) + len(self.cases)


class _Cache:
    """What is known in one decomposition: the zeros of the polynomials
    (``splits``) and the irreducible factors which were asked about, with
    whether they are known not to vanish (``nonzero``)."""

    def __init__(self) -> None:
        self.splits: dict[Expr, _Split] = {}
        self.nonzero: dict[Expr, bool] = {}


class _Generic:
    """A decomposition in the shape of the generic rank: the columns of
    ``U`` and ``V`` with the singular values, which hold at the real
    values of the symbols where none of the polynomials ``exceptional``
    vanishes."""

    def __init__(self, left: Sequence[ExprMatrix], sigma: Sequence[Expr], right: Sequence[ExprMatrix],
                 exceptional: Sequence[Expr]) -> None:
        self.left: list[ExprMatrix] = list(left)
        self.sigma: list[Expr] = list(sigma)
        self.right: list[ExprMatrix] = list(right)
        self.exceptional: list[Expr] = list(exceptional)


def _symbols_of(e: Expr) -> list[Symbol]:
    return sorted((s for s in e.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name)


def _polynomial_matrix(M: ExprMatrix) -> ExprMatrix:
    """The matrix with expanded entries, which must be polynomials in
    symbols with rational coefficients."""
    entries: list[Expr] = []
    for e in M.entries:
        expanded = expand(e)
        symbols = _symbols_of(expanded)
        coefficients: Optional[list[Expr]] = [expanded]
        if symbols:
            try:
                coefficients = Poly(expanded, *symbols).coeffs()
            except BasePolynomialError:
                coefficients = None
        if coefficients is None or not all(isinstance(c, Rational) for c in coefficients):
            raise NotImplementedError('the singular value decomposition of a matrix with symbols by cases is written for '
                                      'entries which are polynomials in the symbols with rational coefficients: %s' % (e,))
        entries.append(expanded)
    return ExprMatrix(M.rows, M.cols, entries)


class _SingularPair:
    """The singular vectors of a root ``l`` of a factor, as polynomials
    in ``l``: ``right/sqrt(squared)`` and ``left/sqrt(scaled)``."""

    def __init__(self, right: Sequence[Expr], squared: Expr, left: Sequence[Expr], scaled: Expr) -> None:
        self.right: list[Expr] = list(right)
        self.squared: Expr = squared
        self.left: list[Expr] = list(left)
        self.scaled: Expr = scaled


class _Columns:
    """Columns of the projector on an eigenspace which give its
    orthonormal basis, with the polynomial in the symbols where they
    fail (their Gram determinant vanishes at a root of the factor) and
    its zeros."""

    def __init__(self, columns: Sequence[int], failing: Expr, split: _Split) -> None:
        self.columns: list[int] = list(columns)
        self.failing: Expr = failing
        self.split: _Split = split

    def guard(self) -> Expr:
        """The product of the factors whose zeros no case covers."""
        return mul(*self.split.blocking)


def _chain(options: Sequence[_Columns], symbols: Sequence[Symbol]) -> list[_Columns]:
    """The columns to use, in their order: the first ones alone, unless
    zeros of their polynomial are covered by no case (an irrational value
    of the symbol). With one symbol, other columns are then taken where
    that happens, as long as they lower the degree of the greatest common
    divisor of the factors which are not covered: when it is 1, at every
    value of the symbol the first columns of the list whose factors do
    not vanish hold (the common zeros of polynomials in one symbol are
    those of their greatest common divisor), and the zeros which are
    covered are cases. Otherwise the first ones are returned alone, and
    refused by their polynomial."""
    first = options[0]
    if not first.split.blocking or len(symbols) != 1:
        return [first]
    x = symbols[0]
    members = [first]
    common = first.guard()
    rest = list(options[1:])
    while common.has(x) and rest:
        degrees = [Poly(gcd(common, option.guard(), x), x).degree() for option in rest]
        index = degrees.index(min(degrees))
        if degrees[index] >= Poly(common, x).degree():
            break
        member = rest.pop(index)
        members.append(member)
        common = gcd(common, member.guard(), x)
    return [first] if common.has(x) else members


def _sign_free(x: Symbol) -> bool:
    """Whether the assumptions of the symbol leave its sign open."""
    return x.is_nonzero is None and x.is_nonnegative is None and x.is_nonpositive is None


def _admitted(x: Symbol, root: Expr) -> bool:
    """Whether the assumptions on the sign of the symbol admit the real
    number ``root`` as its value."""
    if root == 0:
        return x.is_zero is not False
    if root.is_positive is True:
        return x.is_nonpositive is not True
    if root.is_negative is True:
        return x.is_nonnegative is not True
    return True


def _admits_a_root(x: Symbol, coefficients: Sequence[Fraction]) -> bool:
    """Whether the assumptions on the sign of the symbol admit a real
    root of the polynomial with these coefficients, irreducible over the
    rational numbers of degree above 1 (its roots are not zero): by the
    isolating intervals of the roots, refined until their signs show."""
    f = list(coefficients)
    for low, high in dup_isolate_real_roots_sqf(f):
        bits = 4
        while low < 0 < high:
            low, high = dup_refine_real_root(f, low, high, Fraction(1, 2**bits))
            bits *= 2
        if (x.is_nonpositive is not True) if low >= 0 else (x.is_nonnegative is not True):
            return True
    return False


def _linear_case(factor: Expr, symbols: Sequence[Symbol], terms: Sequence[tuple[tuple[int, ...], Expr]],
                 candidates: Sequence[Symbol]) -> Optional[_Case]:
    """The case ``x = value`` of the zeros of a factor (with its
    ``terms`` in ``symbols``) of degree 1 in one of the ``candidates``,
    with a constant leading coefficient."""
    zero: Expr = Integer(0)
    for x in candidates:
        index = symbols.index(x)
        if max(monomial[index] for monomial, _ in terms) != 1:
            continue
        leading = [(monomial, c) for monomial, c in terms if monomial[index] == 1]
        if len(leading) == 1 and sum(leading[0][0]) == 1 and isinstance(leading[0][1], Rational):
            return _Case(eq(factor, 0), x, expand(-factor.subs(x, zero)/leading[0][1]))
    return None


def _refused(M: ExprMatrix, blocking: Sequence[Expr]) -> NotImplementedError:
    return NotImplementedError('the singular vectors of %s may change where %s vanishes: the cases are written where a '
                               'symbol is a polynomial in the others there (declare the symbols positive or nonzero '
                               'when that excludes it)' % (M, ' or '.join(str(f) for f in blocking)))


#: the assumptions which leave a symbol free in an interval of the real line
_SIGN_ASSUMPTIONS = frozenset(['commutative', 'complex', 'extended_real', 'finite', 'real', 'positive', 'negative',
                               'nonnegative', 'nonpositive', 'nonzero', 'extended_positive', 'extended_negative',
                               'extended_nonnegative', 'extended_nonpositive', 'extended_nonzero'])
_POSITIVE_SAMPLES = (Fraction(1), Fraction(1, 3), Fraction(3), Fraction(7, 5), Fraction(1, 7))
_REAL_SAMPLES = (Fraction(1), Fraction(-1), Fraction(0), Fraction(1, 3), Fraction(-3), Fraction(7, 5), Fraction(-2, 7))


def _changes_sign(factor: Expr, symbols: Sequence[Symbol]) -> bool:
    """Whether the polynomial is seen to vanish at real values of its
    symbols within their assumptions: it is zero at a point with
    rational coordinates, or it has both signs at two such points of a
    convex set of admitted values (it vanishes between them, by
    continuity along the segment). ``False`` decides nothing. The
    symbols may be any real numbers, or of one sign: with other
    assumptions (an integer) nothing is seen."""
    samples: list[Sequence[Fraction]] = []
    for x in symbols:
        given = x.given_assumptions
        if not set(given) <= _SIGN_ASSUMPTIONS or x.is_real is False:
            return False
        if x.is_positive is True or x.is_nonnegative is True:
            samples.append(_POSITIVE_SAMPLES)
        elif x.is_negative is True or x.is_nonpositive is True:
            samples.append([-v for v in _POSITIVE_SAMPLES])
        elif x.is_nonzero is True or x.is_zero is False:
            # one of the two half lines: a convex set
            samples.append(_POSITIVE_SAMPLES)
        else:
            samples.append(_REAL_SAMPLES)
    terms: list[tuple[tuple[int, ...], Fraction]] = []
    for monomial, coefficient in Poly(factor, *symbols).terms():
        if not isinstance(coefficient, Rational):
            return False
        terms.append((monomial, coefficient.as_fraction()))
    positive = negative = False
    for tried, point in enumerate(product(*samples)):
        if tried >= 150:
            break
        value = Fraction(0)
        for monomial, number in terms:
            for v, k in zip(point, monomial):
                number = number*v**k
            value += number
        if value == 0:
            return True
        positive = positive or value > 0
        negative = negative or value < 0
        if positive and negative:
            return True
    return False


def _numbers_only(symbols: Sequence[Symbol], blocking: Sequence[Expr]) -> bool:
    """Whether the zeros of the blocking factors are numbers where the
    matrix is a matrix of numbers: one symbol, and no factor which is
    zero identically."""
    return len(symbols) == 1 and all(f != 0 for f in blocking)


def _split(polynomial: Expr, cache: _Cache) -> _Split:
    """The real zeros of a polynomial in the symbols, factor by factor:
    none (by the assumptions, by :func:`_nonzero`, or a polynomial in one
    symbol without real roots); a symbol which is a polynomial in the
    others (a factor of degree 1 in it with a constant leading
    coefficient); for a sum of even powers with positive coefficients,
    which vanishes only where all its terms do, ``x = 0`` for a symbol
    with a term ``c*x**(2*k)``. Any other factor is blocking. A factor in
    several symbols is asked about (:func:`_nonzero`, 2 seconds) once in
    a decomposition, and not at all when it is seen to vanish
    (:func:`_changes_sign`): the refusal of a matrix whose factors do
    vanish does not wait for proofs which cannot succeed."""
    polynomial = expand(polynomial)
    known = cache.splits.get(polynomial)
    if known is not None:
        return known
    cases: list[_Case] = []
    blocking: list[Expr] = []
    symbols = _symbols_of(polynomial)
    zero: Expr = Integer(0)
    if polynomial == 0:
        blocking.append(polynomial)
    for factor, _ in (factor_list(polynomial, *symbols)[1] if symbols else []):
        own = _symbols_of(factor)
        if not own or factor.is_zero is False:
            continue
        if len(own) == 1:
            # decided: the real roots which the assumptions of the symbol admit
            coefficients = [c.as_fraction() for c in Poly(factor, own[0]).all_coeffs() if isinstance(c, Rational)]
            if len(coefficients) != Poly(factor, own[0]).degree() + 1:
                blocking.append(factor)
            elif len(coefficients) == 2:
                root = number_from_fraction(-coefficients[1]/coefficients[0])
                if _admitted(own[0], root):
                    cases.append(_Case(eq(own[0], root), own[0], root))
            elif _admits_a_root(own[0], coefficients):
                blocking.append(factor)
            continue
        terms = Poly(factor, *own).terms()
        even = all(isinstance(c, Rational) and c.is_positive is True and all(k % 2 == 0 for k in monomial)
                   for monomial, c in terms)
        if even and any(sum(monomial) == 0 for monomial, _ in terms):
            continue
        # a symbol without assumptions on its sign takes the value where the factor vanishes: nothing to ask
        case = _linear_case(factor, own, terms, [x for x in own if _sign_free(x)])
        if case is None:
            # nothing to prove either for a factor which is seen to vanish, or which was asked about already
            if not _changes_sign(factor, own):
                answer = cache.nonzero.get(factor)
                if answer is None:
                    answer = _nonzero(factor, 2.0)
                    cache.nonzero[factor] = answer
                if answer:
                    continue
            case = _linear_case(factor, own, terms, own)
        if case is None and even:
            for index, x in enumerate(own):
                if any(monomial[index] > 0 and sum(monomial) == monomial[index] for monomial, _ in terms):
                    case = _Case(eq(x, 0), x, zero)
                    break
        if case is None:
            blocking.append(factor)
        else:
            cases.append(case)
    result = _Split(cases, blocking)
    cache.splits[polynomial] = result
    return result


def _blocks(M: ExprMatrix) -> list[tuple[list[int], list[int]]]:
    """The rows and columns of the blocks of ``M`` up to permutations:
    the connected components of the graph of its entries which are not
    zero (rows and columns of zeros are in no block)."""
    parent = list(range(M.rows + M.cols))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    used: set[int] = set()
    for i in range(M.rows):
        for j in range(M.cols):
            if M[i, j] != 0:
                parent[find(i)] = find(M.rows + j)
                used.update((i, M.rows + j))
    groups: dict[int, list[int]] = {}
    for k in sorted(used):
        groups.setdefault(find(k), []).append(k)
    return [([k for k in group if k < M.rows], [k - M.rows for k in group if k >= M.rows]) for group in groups.values()]


def _embedded(vector: ExprMatrix, indices: Sequence[int], size: int) -> ExprMatrix:
    entries: list[Expr] = [Integer(0)]*size
    for k, index in enumerate(indices):
        entries[index] = vector[k, 0]
    return ExprMatrix(size, 1, entries)


def _columns(M: ExprMatrix) -> list[ExprMatrix]:
    return [ExprMatrix(M.rows, 1, [M[i, j] for i in range(M.rows)]) for j in range(M.cols)]


def _from_columns(rows: int, columns: Sequence[ExprMatrix]) -> ExprMatrix:
    return ExprMatrix(rows, len(columns), [column[i, 0] for i in range(rows) for column in columns])


def _orthogonalised(vectors: Sequence[Sequence[Expr]], gram: Sequence[Sequence[Expr]], reduce: Callable[[Expr], Expr]
                    ) -> list[tuple[list[Expr], Expr]]:
    """Gram-Schmidt by determinants on vectors ``w_1, ..., w_c`` with the
    Gram matrix ``gram``: ``(A_j, B_j)`` with ``A_j = sum(C_ji*w_i)``,
    ``C_ji`` the cofactors of the last row of the leading minor
    ``Delta_j`` of ``gram``. The ``A_j`` are orthogonal and ``|A_j|**2 =
    B_j = Delta_j*Delta_(j - 1)``: they are not zero where ``Delta_c``
    is not (the Gram matrix is positive semidefinite). ``reduce`` is
    applied to the polynomials."""
    done: list[tuple[list[Expr], Expr]] = []
    one: Expr = Integer(1)
    previous = one
    for j in range(1, len(vectors) + 1):
        cofactors: list[Expr] = []
        for i in range(j):
            minor = ExprMatrix(j - 1, j - 1, [gram[r][c] for r in range(j - 1) for c in range(j) if c != i])
            value = det(minor) if j > 1 else one
            cofactors.append(reduce(value if (i + j - 1) % 2 == 0 else -value))
        combined = [reduce(add(*[cofactors[i]*vectors[i][k] for i in range(j)])) for k in range(len(vectors[0]))]
        leading = reduce(add(*[cofactors[i]*gram[j - 1][i] for i in range(j)]))
        done.append((combined, reduce(leading*previous)))
        previous = leading
    return done


def _roots_of_factor(factor: Expr, unknown: Symbol) -> list[Expr]:
    """The roots, in decreasing order, of a monic factor of the
    characteristic polynomial of a symmetric matrix with symbols, at the
    values of the symbols where they are real and distinct: by the
    formulas for the degrees up to 2, in the trigonometric form of Viete
    for a cubic (``p < 0`` there: three distinct real roots), and as the
    indexed real roots
    (:func:`~sympy_extras.polys.cad.indexedroot.indexed_root`) beyond."""
    coefficients = Poly(factor, unknown).all_coeffs()
    degree = len(coefficients) - 1
    if degree == 1:
        return [expand(-coefficients[1])]
    if degree == 2:
        b, c = coefficients[1], coefficients[2]
        root = sqrt(expand(b*b - 4*c).factor())
        return [(-b + root)/2, (-b - root)/2]
    if degree == 3:
        b, c, d = coefficients[1], coefficients[2], coefficients[3]
        p = expand(c - b*b/3)
        q = expand((2*b**3 - 9*b*c + 27*d)/27)
        radius = 2*sqrt(-p/3)
        angle = acos(3*q/(2*p)*sqrt(-3/p))/3
        return [-b/3 + radius*cos(angle - 2*pi*k/3) for k in range(3)]
    return [indexed_root(factor, unknown, k) for k in range(degree - 1, -1, -1)]


def _at(polynomial: Expr, unknown: Symbol, value: Expr) -> Expr:
    """The value of a polynomial in ``unknown`` at ``value``, by Horner's
    rule (the value, a root, is written as few times as possible)."""
    result: Expr = Integer(0)
    for coefficient in Poly(polynomial, unknown).all_coeffs():
        result = result*value + coefficient
    return result


def _generic_block(M: ExprMatrix, cache: _Cache) -> _Generic:
    """The decomposition of the generic rank ``r`` of a matrix which is
    one block, with at least as many rows as columns. With ``G = M^T M``
    and ``s`` the product of the distinct irreducible factors of its
    characteristic polynomial (``s(G) = 0``: a symmetric matrix is
    diagonalisable), the projector on the eigenspace of a root ``l`` of
    ``s`` is ``N(l)/s'(l)`` with ``N(l) = (s/(t - l))(G)``, a matrix of
    polynomials in ``l``, where the roots of ``s`` are distinct. For a
    factor ``f`` of multiplicity ``e`` the columns ``K`` of ``N``, ``e``
    of them, are made orthonormal with their Gram matrix ``N[K,
    K]/s'(l)``, where its determinant does not vanish at any root of
    ``f``. The formulas hold where none of these vanishes: the
    discriminants and the resultants of the factors, their trailing
    coefficients (a singular value which vanishes) and the resultants of
    the factors with the determinants ``N[K, K]``."""
    n = M.cols
    symbols = sorted({x for e in M.entries for x in _symbols_of(e)}, key=lambda x: x.name)
    gram = (M.transpose()*M).applyfunc(expand)
    unknown = _fresh_symbol(gram)
    zero: Expr = Integer(0)
    one: Expr = Integer(1)
    factors: list[tuple[Expr, int]] = []
    squarefree: Expr = one
    for factor, multiplicity in _characteristic_factors(gram, unknown)[1]:
        leading = Poly(factor, unknown).all_coeffs()[0]
        if not isinstance(leading, Rational):
            raise NotImplementedError('a factor of the characteristic polynomial which is not monic: %s' % (factor,))
        monic = expand(factor/leading)
        squarefree = expand(squarefree*monic)
        if monic != unknown:
            factors.append((monic, multiplicity))
    ascending = Poly(squarefree, unknown).all_coeffs()[::-1]
    degree = len(ascending) - 1
    # N = sum(b_j*G**j) with the quotient s/(t - l) = sum(b_j*t**j) by synthetic division
    quotient: list[Expr] = [zero]*degree
    quotient[degree - 1] = ascending[degree]
    for j in range(degree - 1, 0, -1):
        quotient[j - 1] = expand(ascending[j] + unknown*quotient[j])
    power = ExprMatrix.eye(n)
    total: list[list[Expr]] = [[zero]*n for _ in range(n)]
    for j in range(degree):
        for i in range(n):
            for k in range(n):
                total[i][k] = total[i][k] + quotient[j]*power[i, k]
        if j + 1 < degree:
            power = (power*gram).applyfunc(expand)
    derivative = add(*[k*ascending[k]*unknown**(k - 1) for k in range(1, degree + 1)])

    def needed(polynomial: Expr) -> Expr:
        # refused at once, before the next polynomial (a discriminant in two symbols takes seconds) and before
        # the choice of the columns, which splits many polynomials
        blocking = _split(polynomial, cache).blocking
        if blocking and not _numbers_only(symbols, blocking):
            raise _refused(M, blocking)
        return polynomial

    # the cheapest first: the trailing coefficients, the resultants, the discriminants
    trailing = [needed(expand(factor.subs(unknown, zero))) for factor, _ in factors]
    resultants = [[needed(resultant(factor, other, unknown)) for other, _ in factors[index + 1:]]
                  for index, (factor, _) in enumerate(factors)]
    discriminants = [[needed(discriminant(factor, unknown))] if Poly(factor, unknown).degree() > 1 else []
                     for factor, _ in factors]
    exceptional: list[Expr] = []
    for index in range(len(factors)):
        exceptional.append(trailing[index])
        exceptional.extend(discriminants[index])
        exceptional.extend(resultants[index])

    left: list[ExprMatrix] = []
    sigma: list[Expr] = []
    right: list[ExprMatrix] = []
    for factor, multiplicity in factors:
        modulus = Poly(factor, unknown)
        size = modulus.degree()

        def reduce(e: Expr, modulus: Poly = modulus) -> Expr:
            return Poly(expand(e), unknown).rem(modulus).as_expr()

        def norm(e: Expr, factor: Expr = factor, size: int = size) -> Expr:
            """The product of the values at the roots of the factor."""
            return resultant(factor, e, unknown) if e.has(unknown) else e**size

        N = [[reduce(e) for e in row] for row in total]
        scale = reduce(derivative)
        # the columns: those whose Gram determinant has the zeros which are the easiest to cover
        options: list[_Columns] = []
        for trial in combinations(range(n), multiplicity):
            minor = N[trial[0]][trial[0]] if multiplicity == 1 else reduce(det(
                ExprMatrix(multiplicity, multiplicity, [N[i][j] for i in trial for j in trial])))
            if minor == 0:
                continue
            failing = norm(minor)
            options.append(_Columns(trial, failing, _split(failing, cache)))
            if options[-1].split.cost() == 0:
                break
        if not options:
            raise NotImplementedError('the eigenspace of the factor %s' % (factor,))
        options.sort(key=lambda option: option.split.cost())
        chain = _chain(options, symbols)
        if len(chain) == 1:
            exceptional.append(chain[0].failing)
        else:
            exceptional.extend(case.symbol - case.value for member in chain for case in member.split.cases)
        conditions: list[Boolean] = [ne(member.guard(), 0) for member in chain[:-1]]
        conditions.append(true)
        # the orthogonal A_j have the squared norms B_j/s'(l)**(2*j - 1) as vectors of the projector N/s'(l): up
        # to its sign the unit vector is A_j/sqrt(B_j*s'(l)), and its image by M over the singular value sqrt(l) is
        # M*A_j/sqrt(B_j*s'(l)*l), all polynomials in l reduced by the factor
        prepared: list[list[_SingularPair]] = []
        for member in chain:
            vectors = [[N[i][k] for i in range(n)] for k in member.columns]
            selected = [[N[i][k] for k in member.columns] for i in member.columns]
            formulas: list[_SingularPair] = []
            for combined, squared in _orthogonalised(vectors, selected, reduce):
                images = [reduce(add(*[M[i, k]*combined[k] for k in range(n)])) for i in range(M.rows)]
                formulas.append(_SingularPair(combined, reduce(squared*scale), images, reduce(squared*scale*unknown)))
            prepared.append(formulas)
        for value in _roots_of_factor(factor, unknown):
            for j in range(multiplicity):
                found_right: list[tuple[Boolean, ExprMatrix]] = []
                found_left: list[tuple[Boolean, ExprMatrix]] = []
                for condition, formulas in zip(conditions, prepared):
                    pair = formulas[j]
                    if size == 1:
                        length = sqrt(pair.squared.factor())
                        vector = ExprMatrix(n, 1, [normal(e/length).together() for e in pair.right])
                        longer = sqrt(pair.scaled.factor())
                        image = ExprMatrix(M.rows, 1, [normal(e/longer).together() for e in pair.left])
                    else:
                        length = sqrt(_at(pair.squared, unknown, value))
                        vector = ExprMatrix(n, 1, [_at(e, unknown, value)/length for e in pair.right])
                        longer = sqrt(_at(pair.scaled, unknown, value))
                        image = ExprMatrix(M.rows, 1, [_at(e, unknown, value)/longer for e in pair.left])
                    found_right.append((condition, vector))
                    found_left.append((condition, image))
                left.append(_by_cases(found_left))
                sigma.append(sqrt(value.factor() if size == 1 else value))
                right.append(_by_cases(found_right))
    return _Generic(left, sigma, right, exceptional)


def _generic_svd(M: ExprMatrix, cache: _Cache) -> _Generic:
    """The decomposition of the generic rank of a matrix of polynomials:
    block by block (singular values of different blocks may meet without
    any change of the singular vectors), a block of numbers by
    :func:`_svd`."""
    if not any(e.free_symbols for e in M.entries):
        U, S, V = _svd(M, False)
        return _Generic(_columns(U), [S[i, i] for i in range(S.rows)], _columns(V), [])
    blocks = _blocks(M)
    if len(blocks) == 1 and len(blocks[0][0]) == M.rows and len(blocks[0][1]) == M.cols:
        if M.cols > M.rows:
            flipped = _generic_block(M.transpose(), cache)
            return _Generic(flipped.right, flipped.sigma, flipped.left, flipped.exceptional)
        return _generic_block(M, cache)
    result = _Generic([], [], [], [])
    for rows, cols in blocks:
        part = _generic_svd(ExprMatrix(len(rows), len(cols), [M[i, j] for i in rows for j in cols]), cache)
        result.left.extend(_embedded(u, rows, M.rows) for u in part.left)
        result.sigma.extend(part.sigma)
        result.right.extend(_embedded(v, cols, M.cols) for v in part.right)
        result.exceptional.extend(part.exceptional)
    return result


def _completion(M: ExprMatrix, count: int) -> tuple[list[ExprMatrix], Expr]:
    """``count`` orthonormal vectors of the null space of ``M``, with the
    polynomial where they may fail: the Gram determinant of the vectors
    of the basis which are used, without their denominators."""
    basis: list[list[Expr]] = []
    for vector in nullspace(M)[:count]:
        fractions = [normal(e).together().as_numer_denom() for e in vector.entries]
        common: Expr = Integer(1)
        for _, denominator in fractions:
            common = common*denominator
        basis.append([expand(normal(numerator*common/denominator)) for numerator, denominator in fractions])
    if len(basis) != count:
        raise NotImplementedError('the null space of %s has not %d dimensions' % (M, count))
    gram = [[expand(add(*[a*b for a, b in zip(u, v)])) for v in basis] for u in basis]
    orthogonal = _orthogonalised(basis, gram, expand)
    vectors = [ExprMatrix(M.cols, 1, [e/sqrt(squared.factor()) for e in combined]) for combined, squared in orthogonal]
    return vectors, expand(det(ExprMatrix(count, count, [e for row in gram for e in row])))


def _general_svd(M: ExprMatrix, size: int, cache: Optional[_Cache] = None
                 ) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """``(U, S, V)`` with ``size`` columns, at least the generic rank,
    which holds at all the real values of the symbols: the formulas of
    the generic rank (:func:`_generic_svd`), completed with orthonormal
    vectors of the null spaces of ``M`` and ``M^T`` for the singular
    values which are 0 identically, and, where a polynomial which the
    formulas need not to vanish does, the decomposition of the matrix
    with a symbol replaced by its value there, as cases: a polynomial in
    the other symbols, or, in a matrix with one symbol, each real root of
    an irreducible polynomial (the matrix of numbers is decomposed over
    the number field of the root,
    :func:`~sympy_extras.matrices.svd_numberfield.real_field_svd`).
    ``NotImplementedError`` when the zeros of such a polynomial are not
    covered by these cases."""
    if cache is None:
        cache = _Cache()
    M = _polynomial_matrix(M)
    generic = _generic_svd(M, cache)
    zero: Expr = Integer(0)
    missing = size - len(generic.sigma)
    exceptional = list(generic.exceptional)
    if missing > 0:
        right, first = _completion(M, missing)
        left, second = _completion(M.transpose(), missing)
        generic = _Generic(generic.left + left, generic.sigma + [zero]*missing, generic.right + right, [])
        exceptional.extend((first, second))
    cases: list[_Case] = []
    blocking: list[Expr] = []
    for polynomial in exceptional:
        split = _split(polynomial, cache)
        blocking.extend(f for f in split.blocking if f not in blocking)
        cases.extend(c for c in split.cases if not any(c.symbol == k.symbol and c.value == k.value for k in cases))
    symbols = sorted({x for e in M.entries for x in _symbols_of(e)}, key=lambda x: x.name)
    if blocking and not _numbers_only(symbols, blocking):
        raise _refused(M, blocking)
    found: list[tuple[Boolean, tuple[ExprMatrix, ExprMatrix, ExprMatrix]]] = []
    for case in cases:
        found.append((case.condition, _general_svd(M.subs(case.symbol, case.value), size, cache)))
    for factor in blocking:
        # the real roots of an irreducible polynomial in the one symbol: the matrix of numbers of their field
        x = symbols[0]
        field = real_embeddings(factor, x)
        admitted = [embedding for embedding in field.embeddings if _admitted(x, embedding.value)]
        try:
            decompositions = real_field_svd(M, RealField(x, field.polynomial, admitted), size)
        except NotImplementedError as error:
            raise _refused(M, [factor]) from error
        found.extend((eq(x, embedding.value), decomposition) for embedding, decomposition in zip(admitted, decompositions))
    S = ExprMatrix(size, size, [generic.sigma[i] if i == j else zero for i in range(size) for j in range(size)])
    found.append((true, (_from_columns(M.rows, generic.left), S, _from_columns(M.cols, generic.right))))
    return (_by_cases([(condition, U) for condition, (U, _, _) in found]),
            _by_cases([(condition, S) for condition, (_, S, _) in found]),
            _by_cases([(condition, V) for condition, (_, _, V) in found]))
