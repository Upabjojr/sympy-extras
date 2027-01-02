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
singular values of different blocks may meet. The matrix is decomposed
again on the real zeros, within the assumptions of the symbols, of each
irreducible factor of these polynomials, into the same shape (the
singular values which are 0 with orthonormal vectors of the null spaces
of ``M`` and ``M^T``), and that decomposition is a case of the
``Piecewise`` entries of ``U``, ``S`` and ``V``:

* a factor which gives a symbol as a polynomial in the others (``a =
  1``, ``a = b``): the matrix with one symbol less;
* with one symbol, a factor which vanishes at irrational numbers (``a**2
  = 2``): each of its real roots is a case (``Eq(a, sqrt(2))``, ``Eq(a,
  -sqrt(2))``, ``Eq(a, IndexedRoot(...))`` from the degree 3), where the
  matrix of numbers is decomposed exactly over the number field of the
  root (:mod:`sympy_extras.matrices.svd_numberfield`);
* any other factor $g$, a curve which is not a graph (``a**2 + b**2 =
  1``) or an irrational number in a matrix with another symbol: the
  matrix is decomposed over the field of the fractions of the
  polynomials modulo $g$ (:mod:`sympy_extras.matrices.svd_locus`), with
  the equation of the curve as the condition of the case
  (``Eq(a**2 + b**2, 1)``), and again at the points of the curve where
  that decomposition fails (the common zeros of two polynomials: the
  minimal primes of their ideal, which are points whose coordinates are
  written with the real roots of a polynomial in one symbol). A factor
  which does not change its sign (a discriminant of real roots, a product
  of eigenvalues which are not negative) vanishes at its singular points
  only, the common zeros of the factor and of its derivatives.

A matrix with ``I`` in its entries (polynomials in real symbols whose
coefficients are rational numbers and ``I``) is decomposed in the same
way with the Hermitian matrix $M^* M$, over the rational functions of
the symbols and ``I``. Entries which are polynomials in other expressions
too (``exp(x)``, ``sin(x)``, ``sqrt(2)``, ``pi``) are admitted when each
of these expressions is real at all the real values of the symbols: it
is replaced by a new real symbol with the sign which is known of it,
since a decomposition which holds at all the real values of its symbols
holds at the values which the expressions take (the relations between
them, as ``sin(x)**2 + cos(x)**2 = 1``, are not used: there may be cases
which do not happen). An exponential ``exp(u + I*v)`` is written
``exp(u)*(cos(v) + I*sin(v))``, and a matrix with denominators which have
symbols is decomposed as ``N = d*M``, ``d`` the least common multiple of
the denominators: ``M = (sign(d)*U) * (S/|d|) * V^*`` wherever ``M`` is
defined (the sign written ``d/sqrt(d**2)`` unless it is known).
``NotImplementedError`` is raised when a factor is beyond the degrees for
which this is done, when the common zeros have not the shape above, or
when an expression in the entries is not known to be real (``sqrt(x)``,
``log(x)``): no decomposition is returned which fails on a subset of the
values.

A matrix of algebraic numbers (radicals, nested ones too, roots of
polynomials with rational coefficients:
:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`,
:class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`) and ``I`` is
decomposed over one real number field
(:func:`~sympy_extras.matrices.svd_numberfield.number_field_matrix`):
the field of a primitive element of the real numbers and of the real
and imaginary parts of the others, which must be written in real
radicals (``(-2)**(1/3)``, ``sqrt(1 + I)``; a root of a polynomial which
is not real is refused, since its parts generate a field of twice the
degree in which the numbers are long), of a degree at most 16, within
the time limit of the settings. The numbers of the decomposition are
written as combinations of products of the numbers of the matrix.

A matrix of numbers some of which are not algebraic (``pi``, ``E``,
``log(2)``, ``cos(1)``) is decomposed with each of these numbers as a new
real symbol, as above; the cases are decided at the numbers (a
difference which is not zero by its certified sign, interval arithmetic;
a zero by the minimal polynomial of an algebraic number), the singular
values are put in decreasing order by certified comparisons and those
which are zero dropped: ``NotImplementedError`` when one of these is not
decided, or when the decomposition is not found within the time limit of
the settings (several such numbers in a large matrix are as many
symbols). A denominator ``p + I*q`` with ``p`` and ``q`` real numbers
(``1/(1 + I*pi)``) is made real first, ``(p - I*q)/(p**2 + q**2)``
(batch 40, task B40M).

With one symbol, ``svd(M, ordered=True)`` puts the singular values in
decreasing order at every real value of the symbol, as cases of the
intervals between the real zeros of a discriminant (opt-in; see
:func:`svd`).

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
from functools import cmp_to_key
from itertools import combinations, permutations, product
from typing import Callable, Optional, Sequence, TypeVar

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ImaginaryUnit, Integer, Rational, number_from_fraction, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.logic import And, Boolean, Or, and_, false, to_boolean, true
from sympy_extras.core.relational import Eq, Ne, eq, ge, gt, ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions import Exp, acos, cos, exp, sin
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.ideals import Ideal
from sympy_extras.polys.cad.indexedroot import indexed_root
from sympy_extras.polys.complexrootof import all_roots
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, discriminant, factor_list, gcd, lcm, resultant
from sympy_extras.polys.rootisolation import dup_isolate_real_roots_sqf, dup_refine_real_root
from sympy_extras._numeric import proved_zero
from sympy_extras._timeout import Deadline, TimeLimitExceeded, attempt, time_limit
from sympy_extras.settings import settings

from .dense import ExprMatrix
from .linalg import (_complex_lift, approximate, approximate_matrix, charpoly, conjugate_transpose, det, exact_matrix,
                     float_precision,
                     normal, nullspace, rank)
from .eigen import (_Field, _GaussianField, _RationalField, _characteristic_factors, _column, _extension, _field_nullspace, _fresh_symbol,
                    _shifted, eigenvalues)
from .svd_locus import LocusField
from .svd_numberfield import RealField, number_field_matrix, real_embeddings, real_field_svd

__all__ = ['singular_values', 'svd']

T = TypeVar('T')

#: ``(U, S, V)``
Decomposition = tuple[ExprMatrix, ExprMatrix, ExprMatrix]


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
    if any(e.free_symbols for e in M.entries):
        unknown_kernel = _not_real(M)
        if unknown_kernel is not None:
            # the conjugate of a symbol is itself: sqrt(y + 1) for [[sqrt(y), 1]] was wrong at y < -1
            raise NotImplementedError('the singular values of a matrix with symbols (taken to be real) whose entries '
                                      'have %s, which is not known to be real' % (unknown_kernel,))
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


def svd(M: ExprMatrix, ordered: bool = False) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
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
    The irrational values where they change are cases as well (``Eq(a,
    sqrt(2))``, ``Eq(a, IndexedRoot(a**3 - a - 1, a, 0))``), and so are
    the curves which are not the graph of a polynomial (``Eq(a**2 +
    b**2, 1)``), with the decomposition of the matrix there. The entries
    may have ``I`` (``M = U * S * V^*`` then), expressions which are
    real at all the real values of the symbols (``exp(x)``, ``sin(x)``,
    ``sqrt(2)``), which are treated as new real symbols, exponentials
    ``exp(I*x)`` (written ``cos(x) + I*sin(x)``) and denominators: the
    matrix ``d*M`` is decomposed, ``d`` the least common multiple of the
    denominators, and ``M = (sign(d)*U) * (S/|d|) * V^*`` wherever ``M``
    is defined. ``NotImplementedError`` where the cases are not written:
    the entries are not rational functions of the symbols and of such
    expressions with rational coefficients or ``I`` (above the rank 1
    and two rows or columns), or the singular vectors change on a set of
    too high a degree, or which is not a curve given by one equation or
    a point with coordinates in the field of one real algebraic number.

    >>> a, b = Symbol('a'), Symbol('b')
    >>> U, S, V = svd(ExprMatrix.from_rows([[a, b - 1], [b + 1, -a]]))
    >>> S[1, 1].args[1]
    (0, Eq(a**2 + b**2, 1))
    >>> p = Symbol('p', positive=True)
    >>> svd(ExprMatrix.from_rows([[1/p, 0], [0, 1/p]]))
    (ExprMatrix([[1, 0], [0, 1]]), ExprMatrix([[1/p, 0], [0, 1/p]]), ExprMatrix([[1, 0], [0, 1]]))

    A matrix of numbers may also have algebraic numbers in its entries:
    radicals (nested ones too), real roots of polynomials
    (:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`,
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`) and the
    numbers whose real and imaginary parts are written in real radicals
    (``(-2)**(1/3)``, ``sqrt(1 + I)``, but not a root of a polynomial
    which is not real). They are written over one real number field of
    a degree at most 16, and the decomposition over it is found within
    the time limit of the settings
    (:mod:`~sympy_extras.matrices.svd_numberfield`); its numbers are
    combinations of products of the numbers of the matrix:

    >>> from sympy_extras.core import I, Integer, pi, sqrt
    >>> svd(ExprMatrix.from_rows([[sqrt(Integer(2)), 2], [1, sqrt(Integer(2))]]))
    (ExprMatrix([[sqrt(6)/3], [sqrt(3)/3]]), ExprMatrix([[3]]), ExprMatrix([[sqrt(3)/3], [sqrt(6)/3]]))
    >>> svd(ExprMatrix.from_rows([[sqrt(Integer(2)), sqrt(Integer(3))*I]]))
    (ExprMatrix([[1]]), ExprMatrix([[sqrt(5)]]), ExprMatrix([[sqrt(10)/5], [-sqrt(15)*I/5]]))

    Numbers which are not algebraic (``pi``, ``E``, ``log(2)``) are new
    real symbols: the cases of that decomposition are decided at the
    numbers and the nonzero singular values put in decreasing order, by
    certified signs (``NotImplementedError`` when one is not decided):

    >>> svd(ExprMatrix.from_rows([[3, 0], [0, pi]]))
    (ExprMatrix([[0, 1], [1, 0]]), ExprMatrix([[pi, 0], [0, 3]]), ExprMatrix([[0, 1], [1, 0]]))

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

    With ``ordered=True`` the singular values of a matrix with one symbol
    are in decreasing order at every real value (opt-in: the cases
    multiply the size of the entries). The real line is cut at the real
    zeros of the discriminant of the squarefree part of the
    characteristic polynomial of ``M^* M``, where two singular values may
    cross (at most eight of them); the order on each interval is the one
    at a rational point inside it, and at each point of the cases of the
    decomposition the one there, both by certified signs; the columns of
    ``U`` and ``V`` are permuted with the singular values, in cases ``a
    <= r`` of ``Piecewise`` entries after those of the points.
    ``NotImplementedError`` with several symbols, with entries which are
    not rational functions of the symbol (with ``I``), beyond eight
    zeros, or when an order is not decided:

    >>> U, S, V = svd(ExprMatrix.from_rows([[a, 0], [0, 2]]), ordered=True)
    >>> S[0, 0]
    Piecewise((2, Eq(a, 0)), (sqrt(a**2), a <= -2), (2, a <= 2), (sqrt(a**2), True))
    """
    digits = float_precision([M])
    if digits is not None:
        U, S, V = _svd(exact_matrix(M), True)
        return approximate_matrix(U, digits), approximate_matrix(S, digits), approximate_matrix(V, digits)
    U, S, V = _svd(M, False)
    if ordered and any(e.free_symbols for e in M.entries):
        return _ordered(M, U, S, V)
    return U, S, V


#: the largest number of real zeros of the discriminant at which the order of the singular values is decided
_MAX_CROSSINGS = 8


def _piecewise_branch(e: Expr, choose: Callable[[Piecewise], Expr]) -> Expr:
    """``e`` with each ``Piecewise`` replaced by the branch ``choose``
    gives."""
    nodes = [node for node in preorder_traversal(e) if isinstance(node, Piecewise)]
    if not nodes:
        return e
    rule: dict[Basic, Basic] = {nodes[0]: choose(nodes[0])}
    replaced = e.xreplace(rule)
    if not isinstance(replaced, Expr):
        raise NotImplementedError('the branches of %s' % (e,))
    return _piecewise_branch(replaced, choose)


def _condition_atoms(condition: Basic, refusal: NotImplementedError) -> list[Basic]:
    """The equations and inequations of a condition made of them with
    ``And`` and ``Or``; ``refusal`` is raised for any other condition."""
    if condition == true or condition == false:
        return []
    if isinstance(condition, (Eq, Ne)):
        return [condition]
    if isinstance(condition, (And, Or)):
        return [atom for argument in condition.args for atom in _condition_atoms(argument, refusal)]
    raise refusal


def _generic_holds(condition: Basic, refusal: NotImplementedError) -> bool:
    """Whether a condition of :func:`_condition_atoms` holds off the
    zeros of its equations (each equation false, each inequation true)."""
    if condition == true or isinstance(condition, Ne):
        return True
    if condition == false or isinstance(condition, Eq):
        return False
    if isinstance(condition, And):
        return all(_generic_holds(argument, refusal) for argument in condition.args)
    if isinstance(condition, Or):
        return any(_generic_holds(argument, refusal) for argument in condition.args)
    raise refusal


def _ordered(M: ExprMatrix, U: ExprMatrix, S: ExprMatrix, V: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """The decomposition with the singular values in decreasing order at
    every real value of the symbol (see :func:`svd`, ``ordered``)."""
    from sympy_extras._special_values import special_points
    from sympy_extras.core.relational import le
    refusal = NotImplementedError('the order of the singular values of %s is not decided for all the values of its '
                                  'symbols' % (M,))
    symbols = sorted({v for e in M.entries for v in e.free_symbols if isinstance(v, Symbol)}, key=lambda v: v.name)
    if len(symbols) != 1:
        raise refusal
    [a] = symbols
    size = S.rows
    if size < 2:
        return U, S, V
    if not all(e.is_rational_function(a) is True for e in M.entries):
        raise refusal
    # the points of the cases of the entries (Eq(a, r), Eq(a**2, 2)), but those where M is not defined
    points: list[Expr] = []
    for X in (U, S, V):
        for e in X.entries:
            for node in preorder_traversal(e):
                if not isinstance(node, Piecewise):
                    continue
                for pair in node.args:
                    if not isinstance(pair, ExprCondPair):
                        raise refusal
                    for atom in _condition_atoms(pair.cond, refusal):
                        lhs, rhs = atom.args
                        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
                            raise refusal
                        if lhs == a and not rhs.free_symbols:
                            found_points = [rhs]
                        elif (lhs - rhs).is_polynomial(a):
                            found_points = [point[a] for point in special_points(1/(lhs - rhs), [a], complex_points=False)]
                        else:
                            raise refusal
                        points.extend(p for p in found_points if p not in points)
    denominators = [normal(e).as_numer_denom()[1] for e in M.entries]
    points = [p for p in points if all(_number_sign(d.subs(a, p)) != 0 for d in denominators)]

    def at(value: Optional[Expr]) -> Callable[[Piecewise], Expr]:
        # the branch at a = value, decided by certified signs; the generic one (after the equations) for None
        def choose(node: Piecewise) -> Expr:
            for pair in node.args:
                if not isinstance(pair, ExprCondPair):
                    raise refusal
                if pair.cond == true:
                    return pair.expr
                if value is None:
                    if _generic_holds(pair.cond, refusal):
                        return pair.expr
                    continue
                held = _holds(pair.cond.subs(a, value))
                if held is None:
                    raise refusal
                if held:
                    return pair.expr
            raise refusal
        return choose

    def resolved(X: ExprMatrix, value: Optional[Expr]) -> ExprMatrix:
        return X.applyfunc(lambda e: _piecewise_branch(e, at(value)))

    def permutation(values: Sequence[Expr]) -> list[int]:
        def order(j: int, k: int) -> int:
            sign = _number_sign(values[k] - values[j])
            if sign is None:
                raise refusal
            return sign
        return sorted(range(size), key=cmp_to_key(order))

    # the zeros of the discriminant, where two singular values may cross
    # (a symbol whose name is not that of the symbol of M: the polynomial rings identify generators by name)
    unknown = _fresh_symbol(M)
    polynomial = normal(charpoly(_gram(M), unknown)).as_numer_denom()[0]
    if polynomial.has(ImaginaryUnit):
        raise refusal
    squarefree: Expr = Integer(1)
    for factor_, _ in factor_list(polynomial, unknown, a)[1]:
        if factor_.has(unknown):
            squarefree = squarefree*factor_
    crossings: list[Expr] = []
    if Poly(squarefree, unknown).degree() > 1:
        # (real points only: the symbol is taken real, whatever settings.complex_special_values)
        found = special_points(1/discriminant(expand(squarefree), unknown), [a], complex_points=False)
        crossings = [point[a] for point in found]
    if len(crossings) > _MAX_CROSSINGS:
        raise refusal

    def compare(x: Expr, y: Expr) -> int:
        sign = _number_sign(x - y)
        if sign is None:
            raise refusal
        return sign

    crossings.sort(key=cmp_to_key(compare))
    # a rational sample in each interval, off the points of the cases
    samples: list[Expr] = []
    bounds = [(None if k == 0 else crossings[k - 1], None if k == len(crossings) else crossings[k])
              for k in range(len(crossings) + 1)]
    for low, high in bounds:
        low_value = None if low is None else Fraction(str(low.evalf(30).as_real_imag()[0]))
        high_value = None if high is None else Fraction(str(high.evalf(30).as_real_imag()[0]))
        if low_value is None and high_value is None:
            candidates = [Fraction(1, 3), Fraction(5, 7)]
        elif low_value is None and high_value is not None:
            candidates = [high_value - 1, high_value - Fraction(3, 2)]
        elif high_value is None and low_value is not None:
            candidates = [low_value + 1, low_value + Fraction(3, 2)]
        elif low_value is not None and high_value is not None:
            candidates = [low_value + (high_value - low_value)*Fraction(k, 7) for k in (3, 4, 2, 5)]
        else:
            candidates = []
        chosen: Optional[Expr] = None
        for c in candidates:
            sample = number_from_fraction(c)
            if sample in points:
                continue
            if (low is not None and compare(sample, low) <= 0) or (high is not None and compare(sample, high) >= 0):
                continue
            chosen = sample
            break
        if chosen is None:
            raise refusal
        samples.append(chosen)
    generic = [resolved(X, None) for X in (U, S, V)]
    orders = [permutation([generic[1][j, j].subs(a, sample) for j in range(size)]) for sample in samples]
    at_points = [[resolved(X, value) for X in (U, S, V)] for value in points]
    point_orders = [permutation([found[1][j, j].subs(a, value) for j in range(size)])
                    for value, found in zip(points, at_points)]
    identity = list(range(size))
    if all(order == identity for order in orders + point_orders):
        return U, S, V

    def permuted(matrices: Sequence[ExprMatrix], order: Sequence[int]) -> list[ExprMatrix]:
        X, D, Y = matrices
        zero: Expr = Integer(0)
        return [ExprMatrix(X.rows, size, [X[i, order[j]] for i in range(X.rows) for j in range(size)]),
                ExprMatrix(size, size, [D[order[i], order[i]] if i == j else zero for i in range(size) for j in range(size)]),
                ExprMatrix(Y.rows, size, [Y[i, order[j]] for i in range(Y.rows) for j in range(size)])]

    cases: list[tuple[Boolean, list[ExprMatrix]]] = [(eq(a, value), permuted(found, order))
                                                    for value, found, order in zip(points, at_points, point_orders)]
    # the intervals, those of the same order joined: a <= r for each crossing where the order changes
    for k, order in enumerate(orders):
        if k + 1 < len(orders) and orders[k + 1] == order:
            continue
        condition: Boolean = true if k == len(orders) - 1 else le(a, crossings[k])
        cases.append((condition, permuted(generic, order)))
    return (_by_cases([(c, m[0]) for c, m in cases]), _by_cases([(c, m[1]) for c, m in cases]),
            _by_cases([(c, m[2]) for c, m in cases]))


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
    """The compact decomposition of a matrix of algebraic numbers: built
    from rational numbers and ``I`` by sums, products, integer powers,
    principal radicals (nested ones too) and roots of polynomials
    (:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`,
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`). They are
    written over one real number field and ``I``
    (:func:`~sympy_extras.matrices.svd_numberfield.number_field_matrix`:
    the field of the real numbers and of the real and imaginary parts of
    the others, with a primitive element) and the matrix is decomposed
    there (:func:`~sympy_extras.matrices.svd_numberfield.real_field_svd`),
    its numbers written as combinations of products of the numbers which
    generate the field. Numbers which are not algebraic:
    :func:`_transcendental_svd`. Within the time limit of the settings."""
    refusal = NotImplementedError('the singular value decomposition of a matrix whose entries are not rational numbers, '
                                  'rational numbers and I, algebraic numbers (radicals, CRootOf, IndexedRoot), or '
                                  'expressions with symbols')
    try:
        found = number_field_matrix(M)
    except NotImplementedError as error:
        raise refusal from error
    deadline: Optional[Deadline] = None
    try:
        # within the time limit of the settings: the factorisations over a field of a high degree take long, and
        # so do the cases of a matrix of several numbers which are not algebraic
        with time_limit(settings.timeout, native=True) as deadline:
            if found is None:
                # numbers which are not algebraic (pi, E)
                return _transcendental_svd(M)
            matrix, field = found
            try:
                return real_field_svd(matrix, field)[0]
            except NotImplementedError as error:
                raise refusal from error
    except TimeLimitExceeded as expiry:
        if not expiry.expired(deadline):
            raise
    raise NotImplementedError('the singular value decomposition of %s was not found within the time limit of the '
                              'settings (%s seconds)' % (M, settings.timeout))


def _number_sign(e: Expr) -> Optional[int]:
    """The sign of a real number, proved: 0 for a number which is zero
    once expanded or proved zero (an algebraic number by its minimal
    polynomial), the certified sign of its value otherwise
    (:func:`~sympy_extras.assumptions.analysis.certified_sign`, interval
    arithmetic); ``None`` when neither decides."""
    from sympy_extras.assumptions.analysis import certified_sign
    expanded = expand(e)
    if expanded == 0 or proved_zero(expanded):
        return 0
    found = certified_sign(expanded)
    return None if found is None else int(found)


def _holds(condition: Basic) -> Optional[bool]:
    """Whether a condition between numbers holds (equations and
    inequations, with ``And`` and ``Or``), decided by :func:`_number_sign`;
    ``None`` when it is not decided."""
    if condition == true:
        return True
    if condition == false:
        return False
    if isinstance(condition, (Eq, Ne)):
        lhs, rhs = condition.args
        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
            return None
        sign = _number_sign(lhs - rhs)
        if sign is None:
            return None
        return (sign == 0) == isinstance(condition, Eq)
    if isinstance(condition, (And, Or)):
        values = [_holds(a) for a in condition.args]
        if isinstance(condition, And):
            return False if False in values else (None if None in values else True)
        return True if True in values else (None if None in values else False)
    return None


def _resolved(e: Expr) -> Optional[Expr]:
    """A number without its cases: the first one whose condition holds
    (:func:`_holds`); ``None`` when one is not decided."""
    while True:
        cases = [node for node in preorder_traversal(e) if isinstance(node, Piecewise)]
        if not cases:
            return e
        chosen: Optional[Expr] = None
        for pair in cases[0].args:
            if not isinstance(pair, ExprCondPair):
                return None
            holds = _holds(pair.cond)
            if holds is None:
                return None
            if holds:
                chosen = pair.expr
                break
        if chosen is None:
            return None
        rule: dict[Basic, Basic] = {cases[0]: chosen}
        replaced = e.xreplace(rule)
        if not isinstance(replaced, Expr):
            return None
        e = replaced


def _transcendental_svd(M: ExprMatrix) -> Decomposition:
    """The compact decomposition of a matrix of numbers which are not all
    algebraic (``pi``, ``E``, ``cos(1)``, ``log(2)``): each of them is a
    new real symbol (:func:`_kernel_svd`), the decomposition of that
    matrix holds at all the real values of its symbols, and so at those
    which the numbers are. Its cases are then decided at the numbers
    (:func:`_holds`: a difference which is not zero by a certified sign,
    a zero by the minimal polynomial of an algebraic number), the
    singular values are put in decreasing order (their differences
    decided the same way) and those which are zero dropped.
    ``NotImplementedError`` when one of these is not decided."""
    refusal = NotImplementedError('the singular value decomposition of %s: the cases of the decomposition with the '
                                  'numbers as symbols are not decided at the numbers' % (M,))
    split = _split_exponentials(M)
    if split != M:
        return _svd(split, False)
    cleared = _without_denominators(M, numbers=True)
    if cleared is not None:
        return cleared
    size = rank(M)
    U, S, V = _kernel_svd(M, size)
    matrices: list[ExprMatrix] = []
    for X in (U, S, V):
        entries: list[Expr] = []
        for e in X.entries:
            value = _resolved(e)
            if value is None:
                raise refusal
            entries.append(value)
        matrices.append(ExprMatrix(X.rows, X.cols, entries))
    U, S, V = matrices
    values = [S[i, i] for i in range(S.rows)]
    signs = [_number_sign(value) for value in values]
    if any(sign is None or sign < 0 for sign in signs):
        raise refusal
    # the rank with the numbers as symbols may be larger than that at the numbers: the zeros are dropped
    kept = [k for k, sign in enumerate(signs) if sign]
    size = len(kept)

    def order(j: int, k: int) -> int:
        difference = _number_sign(values[k] - values[j])
        if difference is None:
            raise refusal
        return difference

    kept.sort(key=cmp_to_key(order))
    zero: Expr = Integer(0)
    return (ExprMatrix(U.rows, size, [U[i, k] for i in range(U.rows) for k in kept]),
            ExprMatrix(size, size, [values[j] if i == j else zero for i in kept for j in kept]),
            ExprMatrix(V.rows, size, [V[i, k] for i in range(V.rows) for k in kept]))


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
    split = _split_exponentials(M)
    if split != M:
        return _symbolic_svd(split)
    unknown = _not_real(M)
    if unknown is not None:
        # the formulas below take the conjugate of a symbol to be itself: 1/sqrt(x) at x < 0 was wrong
        raise _NotPolynomial('the singular value decomposition of a matrix with symbols is written for entries which '
                             'are rational functions with rational coefficients and I of the symbols (taken to be real) '
                             'and of expressions which are real at all their real values: %s is not known to be real'
                             % (unknown,))
    cleared = _without_denominators(M)
    if cleared is not None:
        return cleared
    generic = rank(M)
    if generic == 1:
        return _rank_one_svd(M)
    if generic == 2 and M.cols == 2:
        try:
            return _two_column_svd(M)
        except NotImplementedError as error:
            # the cases which the formulas of two columns do not write: by the general method, where it applies
            try:
                return _kernel_svd(M, generic)
            except _NotPolynomial:
                raise error
    return _kernel_svd(M, generic)


def _split_exponentials(M: ExprMatrix) -> ExprMatrix:
    """The matrix with each ``exp(u + I*v)`` written ``exp(u)*(cos(v) +
    I*sin(v))`` (``u`` and ``v`` without ``I``): for real symbols
    ``cos(v)`` and ``sin(v)`` are real, and the entries are polynomials
    in real expressions and ``I`` (:func:`_kernel_svd`)."""
    rule: dict[Basic, Basic] = {}
    for e in M.entries:
        for node in preorder_traversal(e):
            if not isinstance(node, Exp) or node in rule or not node.args[0].has(ImaginaryUnit):
                continue
            argument = node.args[0]
            if not isinstance(argument, Expr):
                continue
            real: list[Expr] = []
            imaginary: list[Expr] = []
            for term in Add.make_args(expand(argument)):
                (imaginary if term.has(ImaginaryUnit) else real).append(term)
            v = expand(-ImaginaryUnit()*add(*imaginary))
            if v.has(ImaginaryUnit):
                continue
            rule[node] = exp(add(*real))*(cos(v) + ImaginaryUnit()*sin(v))
    if not rule:
        return M
    entries: list[Expr] = []
    for e in M.entries:
        replaced = e.xreplace(rule)
        if not isinstance(replaced, Expr):
            return M
        entries.append(expand(replaced))
    return ExprMatrix(M.rows, M.cols, entries)


def _not_real(M: ExprMatrix) -> Optional[Expr]:
    """An expression in the entries (a kernel of their numerators or
    denominators, :func:`_kernels`) which is not known to be real at all
    the real values of the symbols (``sqrt(x)``, ``log(x)``), or
    ``None``."""
    real: dict[Basic, Basic] = {s: Dummy(s.name, real=True) for e in M.entries for s in e.free_symbols
                                if isinstance(s, Symbol) and s.is_real is None}
    for e in M.entries:
        for part in normal(e).together().as_numer_denom():
            kernels: list[Expr] = []
            _kernels(expand(part), kernels)
            for kernel in kernels:
                seen = kernel.xreplace(real)
                if not isinstance(seen, Expr) or seen.is_real is not True:
                    return kernel
    return None


def _rational_polynomial(e: Basic) -> bool:
    """Whether ``e`` is a polynomial in symbols with rational
    coefficients."""
    if isinstance(e, (Rational, Symbol)):
        return True
    if isinstance(e, (Add, Mul)):
        return all(_rational_polynomial(a) for a in e.args)
    if isinstance(e, Pow):
        exponent = e.args[1]
        return isinstance(exponent, Integer) and exponent.p > 0 and _rational_polynomial(e.args[0])
    return False


def _without_denominators(M: ExprMatrix, numbers: bool = False) -> Optional[Decomposition]:
    """The decomposition of a matrix with denominators which have
    symbols, from that of ``N = d*M`` with ``d`` the least common
    multiple of the denominators of its entries: ``M = (sign(d)*U) *
    (S/|d|) * V^*`` wherever ``M`` is defined (``d`` is real, and the
    sign is written ``d/sqrt(d**2)`` unless it is known for all the
    values of the symbols). ``None`` when the denominators are numbers.
    With ``numbers``, for a matrix of numbers (:func:`_transcendental_svd`):
    the denominators which are not rational numbers are cleared, ``None``
    when there are none or the sign of ``d`` is not certified."""

    def cleared(denominator: Expr) -> bool:
        return not isinstance(denominator, Rational) if numbers else bool(denominator.free_symbols)

    parts = [normal(e).together().as_numer_denom() for e in M.entries]
    if numbers:
        # a denominator p + I*q of real numbers (1 + I*pi): the numerator times p - I*q over p**2 + q**2
        real_parts: list[tuple[Expr, Expr]] = []
        for numerator, denominator in parts:
            found = _real_denominator(numerator, denominator)
            if found is None:
                return None
            real_parts.append(found)
        parts = real_parts
    denominators = [denominator for _, denominator in parts if cleared(denominator)]
    if not denominators:
        return None
    d = denominators[0]
    for other in denominators[1:]:
        d = lcm(d, other)
    # d must be real: a polynomial with rational coefficients in the symbols (taken to be real), or a number of
    # certified sign (below); not 1/(a + I), 1/sqrt(x)
    if d.has(ImaginaryUnit) or (not numbers and not _rational_polynomial(d)):
        return None
    entries: list[Expr] = []
    for numerator, denominator in parts:
        entry = normal(numerator*d/denominator).together()
        if cleared(entry.as_numer_denom()[1]):
            return None
        entries.append(expand(entry))
    N = ExprMatrix(M.rows, M.cols, entries)
    if numbers:
        sign_of_d = _number_sign(d)
        if sign_of_d is None or sign_of_d == 0:
            return None
        U, S, V = _transcendental_svd(N)
        size: Expr = d if sign_of_d > 0 else -d
        sign: Expr = Integer(sign_of_d)
    else:
        U, S, V = _symbolic_svd(N)
        if _decided(gt(d, 0)):
            size, sign = d, Integer(1)
        elif _decided(gt(-d, 0)):
            size, sign = -d, Integer(-1)
        else:
            size = sqrt(expand(d**2))
            sign = d/size

    def scaled(e: Expr, factor: Expr) -> Expr:
        return e*factor if e.has(Piecewise) else normal(e*factor).together()

    return (U.applyfunc(lambda e: scaled(e, sign)) if sign != 1 else U, S.applyfunc(lambda e: scaled(e, 1/size)), V)


def _real_denominator(numerator: Expr, denominator: Expr) -> Optional[tuple[Expr, Expr]]:
    """``numerator/denominator`` with a real denominator: for a
    denominator ``p + I*q`` of numbers with ``p`` and ``q`` known to be
    real, ``numerator*(p - I*q)`` over ``p**2 + q**2``; unchanged without
    ``I``; ``None`` when the parts are not known to be real."""
    if not denominator.has(ImaginaryUnit):
        return numerator, denominator
    real: list[Expr] = []
    imaginary: list[Expr] = []
    for term in Add.make_args(expand(denominator)):
        (imaginary if term.has(ImaginaryUnit) else real).append(term)
    p, q = add(*real), expand(-ImaginaryUnit()*add(*imaginary))
    if p.free_symbols or q.free_symbols or q.has(ImaginaryUnit) or p.is_real is not True or q.is_real is not True:
        return None
    return expand(numerator*(p - ImaginaryUnit()*q)), expand(p*p + q*q)


def _kernels(e: Basic, found: list[Expr]) -> None:
    """Collects the largest subexpressions of an expanded entry which are
    not made of rational numbers, ``I`` and symbols by sums, products
    and powers with a positive integer as exponent."""
    if not isinstance(e, Expr) or isinstance(e, (Rational, Symbol, ImaginaryUnit)):
        return
    if isinstance(e, (Add, Mul)) or (isinstance(e, Pow) and isinstance(e.exp, Integer) and e.exp.p > 0):
        for arg in (e.args if isinstance(e, (Add, Mul)) else [e.base]):
            _kernels(arg, found)
    elif e not in found:
        found.append(e)


def _kernel_svd(M: ExprMatrix, size: int) -> Decomposition:
    """The general method (:func:`_general_svd`), also for entries which
    are polynomials in the symbols and in other expressions (``exp(x)``,
    ``sin(x)``, ``sqrt(2)``) which are real at all the real values of
    the symbols: each of them is replaced by a new real symbol, of the
    sign which is known of it, and the decomposition of that matrix
    holds at all the real values of its symbols, among which are those
    which the expressions take. The relations between them (``sin(x)**2
    + cos(x)**2 = 1``) are not used: nothing depends on them, but for
    cases which do not happen and for a shape which may be larger than
    the generic rank. ``_NotPolynomial`` for an expression which is not
    known to be real (``sqrt(x)``, ``exp(I*x)``, ``1/x``)."""
    try:
        return _general_svd(M, size)
    except _NotPolynomial as error:
        kernels: list[Expr] = []
        entries = [expand(e) for e in M.entries]
        for e in entries:
            _kernels(e, kernels)
        real: dict[Basic, Basic] = {s: Dummy(s.name, real=True) for e in entries for s in e.free_symbols
                                    if isinstance(s, Symbol) and s.is_real is None}
        rule: dict[Basic, Basic] = {}
        back: dict[Basic, Basic] = {}
        for index, kernel in enumerate(kernels):
            seen = kernel.xreplace(real)
            if not isinstance(seen, Expr) or seen.is_real is not True:
                raise error
            name = 'kernel%d' % index
            if seen.is_positive is True:
                stand = Dummy(name, positive=True)
            elif seen.is_negative is True:
                stand = Dummy(name, negative=True)
            elif seen.is_nonnegative is True:
                stand = Dummy(name, nonnegative=True)
            elif seen.is_nonpositive is True:
                stand = Dummy(name, nonpositive=True)
            elif seen.is_zero is False:
                stand = Dummy(name, real=True, nonzero=True)
            else:
                stand = Dummy(name, real=True)
            rule[kernel] = stand
            back[stand] = kernel
        if not rule:
            raise error
        replaced: list[Expr] = []
        for e in entries:
            written = e.xreplace(rule)
            if not isinstance(written, Expr):
                raise error
            replaced.append(written)
        standing = ExprMatrix(M.rows, M.cols, replaced)
        U, S, V = _general_svd(standing, max(size, rank(standing)))
        restored: list[ExprMatrix] = []
        for X in (U, S, V):
            values: list[Expr] = []
            for e in X.entries:
                value = e.xreplace(back)
                if not isinstance(value, Expr) or any(stand in value.free_symbols for stand in back):
                    raise error
                values.append(value)
            restored.append(ExprMatrix(X.rows, X.cols, values))
        return restored[0], restored[1], restored[2]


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
        #: the irreducible factors which are known not to change their sign at real values (:func:`_one_sign`)
        self.definite: set[Expr] = set()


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


class _NotPolynomial(NotImplementedError):
    """The refusal of a matrix whose entries are not polynomials."""


def _polynomial_matrix(M: ExprMatrix) -> ExprMatrix:
    """The matrix with expanded entries, which must be polynomials in
    symbols whose coefficients are rational numbers, or rational numbers
    and ``I``."""
    unit = Dummy('i')
    rule: dict[Basic, Basic] = {ImaginaryUnit(): unit}
    entries: list[Expr] = []
    for e in M.entries:
        expanded = expand(e)
        symbols = _symbols_of(expanded)
        written = expanded.xreplace(rule)
        coefficients: Optional[list[Expr]] = [expanded]
        if isinstance(written, Expr) and (symbols or written.has(unit)):
            try:
                coefficients = Poly(written, *symbols, unit).coeffs()
            except BasePolynomialError:
                coefficients = None
        if coefficients is None or not all(isinstance(c, Rational) for c in coefficients):
            raise _NotPolynomial('the singular value decomposition of a matrix with symbols by cases is written for '
                                 'entries which are polynomials in the symbols with rational coefficients (or rational '
                                 'numbers and I): %s' % (e,))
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


def _one_sign(polynomial: Expr, cache: _Cache) -> Expr:
    """Records the irreducible factors of an odd multiplicity of a
    polynomial which does not change its sign at the real values of its
    symbols (the discriminant of a polynomial whose roots are all real,
    the product of eigenvalues which are not negative): none of them
    changes its sign either (where one did, across a regular point of
    its zeros, the polynomial would), so that each of its real zeros is
    an extremum, where its derivatives vanish too. The real zeros of
    such a factor in several symbols are among its singular points: in
    the plane, finitely many points instead of a curve."""
    expanded = expand(polynomial)
    symbols = _symbols_of(expanded)
    if len(symbols) > 1:
        for factor, multiplicity in factor_list(expanded, *symbols)[1]:
            if isinstance(multiplicity, Integer) and multiplicity.p % 2 == 1 and len(_symbols_of(factor)) > 1:
                cache.definite.add(factor)
    return polynomial


def _refused(M: ExprMatrix, blocking: Sequence[Expr]) -> NotImplementedError:
    return NotImplementedError('the singular vectors of %s may change where %s vanishes: the cases are written on the '
                               'zeros of a polynomial of a degree up to %d in one of its symbols and %d in all, and at '
                               'the numbers of the field of one real root (declare the symbols positive or nonzero when '
                               'that excludes the zeros)' % (M, ' or '.join(str(f) for f in blocking), _MAIN_DEGREE,
                                                             _TOTAL_DEGREE))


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
        if any(f == 0 or _too_large(f, cache) for f in blocking):
            raise _refused(M, blocking)
        return polynomial

    # the cheapest first: the trailing coefficients, the resultants, the discriminants; a trailing coefficient
    # is, up to its sign, a product of eigenvalues of the Gram matrix, and a discriminant that of the squares of
    # the differences of real roots: they do not change their signs
    trailing = [needed(_one_sign(expand(factor.subs(unknown, zero)), cache)) for factor, _ in factors]
    resultants = [[needed(resultant(factor, other, unknown)) for other, _ in factors[index + 1:]]
                  for index, (factor, _) in enumerate(factors)]
    discriminants = [[needed(_one_sign(discriminant(factor, unknown), cache))] if Poly(factor, unknown).degree() > 1 else []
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


def _general_svd(M: ExprMatrix, size: int, cache: Optional[_Cache] = None, relation: Optional[Expr] = None
                 ) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    """``(U, S, V)`` with ``size`` columns, at least the generic rank,
    which holds at all the real values of the symbols (with ``relation``,
    an irreducible polynomial: at all those where it vanishes): the
    formulas of the generic rank (:func:`_generic_svd`; on the zeros of
    a relation and for a matrix with ``I``, :func:`_field_parts`),
    completed with orthonormal vectors of the null spaces of ``M`` and
    ``M^*`` for the singular values which are 0 identically, and, where
    a polynomial which the formulas need not to vanish does, the
    decomposition of the matrix there, as cases (:func:`_cases`).
    ``NotImplementedError`` when the zeros of such a polynomial are not
    covered by these cases."""
    if cache is None:
        cache = _Cache()
    M = _polynomial_matrix(M)
    zero: Expr = Integer(0)
    if relation is not None or M.has(ImaginaryUnit):
        generic = _field_parts(M, size, relation)
        exceptional = generic.exceptional
    else:
        generic = _generic_svd(M, cache)
        missing = size - len(generic.sigma)
        exceptional = list(generic.exceptional)
        if missing > 0:
            right, first = _completion(M, missing)
            left, second = _completion(M.transpose(), missing)
            generic = _Generic(generic.left + left, generic.sigma + [zero]*missing, generic.right + right, [])
            exceptional.extend((first, second))
    found = _cases(M, size, exceptional, relation, cache)
    S = ExprMatrix(size, size, [generic.sigma[i] if i == j else zero for i in range(size) for j in range(size)])
    found.append((true, (_from_columns(M.rows, generic.left), S, _from_columns(M.cols, generic.right))))
    return (_by_cases([(condition, U) for condition, (U, _, _) in found]),
            _by_cases([(condition, S) for condition, (_, S, _) in found]),
            _by_cases([(condition, V) for condition, (_, _, V) in found]))


def _cases(M: ExprMatrix, size: int, exceptional: Sequence[Expr], relation: Optional[Expr], cache: _Cache
           ) -> list[tuple[Boolean, Decomposition]]:
    """The decompositions of the matrix where one of the polynomials
    ``exceptional`` vanishes (on the zeros of ``relation``, when it is
    given), with their conditions: the most special ones are inside
    (each decomposition has its own cases)."""
    cases: list[_Case] = []
    blocking: list[Expr] = []
    for polynomial in exceptional:
        split = _split(polynomial, cache)
        blocking.extend(f for f in split.blocking if f not in blocking)
        cases.extend(c for c in split.cases if not any(c.symbol == k.symbol and c.value == k.value for k in cases))
    symbols = sorted({x for e in M.entries for x in _symbols_of(e)}, key=lambda x: x.name)
    if any(f == 0 or _too_large(f, cache) for f in blocking):
        raise _refused(M, blocking)
    found: list[tuple[Boolean, Decomposition]] = []
    if relation is not None:
        # the zeros of each factor on those of the relation: the irreducible components of their intersection
        seen: set[Boolean] = set()
        for factor in [expand(case.symbol - case.value) for case in cases] + blocking:
            for condition, decomposition in _prime_cases(M, size, [relation, factor], cache):
                if condition not in seen:
                    seen.add(condition)
                    found.append((condition, decomposition))
        return found
    if blocking and not (_numbers_only(symbols, blocking) and not M.has(ImaginaryUnit)):
        # the decompositions on curves and at their special points, within the time limit of the settings (the
        # minimal primes of the singular points of a discriminant of a high degree may take very long)
        deadline: Optional[Deadline] = None
        try:
            with time_limit(settings.timeout, native=True) as deadline:
                return _cases_within(M, size, cases, blocking, symbols, cache)
        except TimeLimitExceeded as expiry:
            if not expiry.expired(deadline):
                raise
        raise NotImplementedError('the singular vectors of %s may change where %s vanishes: the decomposition of the '
                                  'matrix there was not found within the time limit of the settings (%s seconds)'
                                  % (M, ' or '.join(str(f) for f in blocking), settings.timeout))
    return _cases_within(M, size, cases, blocking, symbols, cache)


def _cases_within(M: ExprMatrix, size: int, cases: Sequence[_Case], blocking: Sequence[Expr], symbols: Sequence[Symbol],
                  cache: _Cache) -> list[tuple[Boolean, Decomposition]]:
    """The cases of :func:`_cases` without a relation: the symbols which
    are polynomials in the others, the real roots of polynomials in the
    one symbol, the other zeros of the ``blocking`` factors."""
    found: list[tuple[Boolean, Decomposition]] = []
    for case in cases:
        found.append((case.condition, _general_svd(M.subs(case.symbol, case.value), size, cache)))
    if blocking and _numbers_only(symbols, blocking) and not M.has(ImaginaryUnit):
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
        return found
    for factor in blocking:
        if factor in cache.definite:
            # the real zeros of a factor which does not change its sign: its singular points
            found.extend(_prime_cases(M, size, [factor] + [expand(factor.diff(x)) for x in _symbols_of(factor)], cache))
        else:
            found.extend(_prime_cases(M, size, [factor], cache))
    return found


# The cases on the zeros of polynomials which give no symbol as a polynomial in the others

#: the largest degree, in its main symbol and in all of them, of a polynomial on whose zeros a matrix is decomposed
_MAIN_DEGREE = 4
_TOTAL_DEGREE = 8


def _too_large(factor: Expr, cache: Optional[_Cache] = None) -> bool:
    """Whether the polynomial is beyond the degrees on whose zeros a
    matrix is decomposed (the field of its zeros has the degree of the
    polynomial in its main symbol over the rational functions of the
    others, and each division there is a linear system of that size).
    A factor which does not change its sign is not: the matrix is
    decomposed at its singular points only."""
    symbols = _symbols_of(factor)
    if len(symbols) < 2 or (cache is not None and factor in cache.definite):
        return False
    polynomial = Poly(factor, *symbols)
    return polynomial.total_degree() > _TOTAL_DEGREE or min(polynomial.degree_list()) > _MAIN_DEGREE


def _solved(generator: Expr) -> Optional[tuple[Symbol, Expr]]:
    """``(x, value)`` when the polynomial is ``c*x - c*value`` with a
    number ``c`` and ``value`` a polynomial in the other symbols."""
    symbols = _symbols_of(generator)
    if not symbols:
        return None
    terms = Poly(generator, *symbols).terms()
    zero: Expr = Integer(0)
    for index, x in enumerate(symbols):
        mine = [(monomial, c) for monomial, c in terms if monomial[index] > 0]
        if len(mine) == 1 and sum(mine[0][0]) == 1 and isinstance(mine[0][1], Rational):
            return x, expand(-generator.subs(x, zero)/mine[0][1])
    return None


class _Reduced:
    """A prime ideal after the elimination of the symbols which are
    polynomials in the others: ``substitutions`` in their order, and the
    generators ``remaining`` (``empty``: no zeros at all)."""

    def __init__(self, substitutions: Sequence[tuple[Symbol, Expr]], remaining: Sequence[Expr], empty: bool = False) -> None:
        self.substitutions: list[tuple[Symbol, Expr]] = list(substitutions)
        self.remaining: list[Expr] = list(remaining)
        self.empty: bool = empty


def _eliminated(generators: Sequence[Expr], substitutions: Sequence[tuple[Symbol, Expr]] = ()) -> _Reduced:
    """The generators with each symbol which one of them gives as a
    polynomial in the others replaced by it."""
    done = list(substitutions)
    remaining = [expand(g) for g in generators]
    remaining = [g for g in remaining if g != 0]
    progress = True
    while progress:
        progress = False
        if any(not g.free_symbols for g in remaining):
            return _Reduced(done, remaining, True)
        for position, generator in enumerate(remaining):
            solved = _solved(generator)
            if solved is None:
                continue
            x, value = solved
            done.append((x, value))
            remaining = [expand(g.subs(x, value)) for k, g in enumerate(remaining) if k != position]
            remaining = [g for g in remaining if g != 0]
            progress = True
            break
    return _Reduced(done, remaining)


def _reduced_prime(generators: Sequence[Expr]) -> Optional[_Reduced]:
    """The prime ideal as substitutions and at most one generator:
    directly, or from a lexicographic Groebner basis for an order of the
    symbols in which it has this shape (a point whose coordinates are
    polynomials in one of them, the last symbol; a curve of the space
    which is a graph over a plane curve). ``None`` when no order gives
    it."""
    first = _eliminated(generators)
    if first.empty or len(first.remaining) <= 1:
        return first
    symbols = sorted({x for g in first.remaining for x in _symbols_of(g)}, key=lambda x: x.name)
    for tried, order in enumerate(permutations(symbols)):
        if tried >= 24:
            break
        ideal = Ideal(first.remaining, *order, domain=QQ, order='lex')
        basis = [ideal.to_expr(g) for g in ideal.groebner_basis()]
        candidate = _eliminated(basis, first.substitutions)
        if candidate.empty or len(candidate.remaining) <= 1:
            return candidate
    return None


def _never_vanishes(polynomial: Expr, cache: _Cache) -> bool:
    """Whether the polynomial is known to have no real zeros within the
    assumptions of its symbols (:func:`_split`)."""
    split = _split(polynomial, cache)
    return not split.cases and not split.blocking


def _curve_equation(polynomial: Expr) -> Boolean:
    """``polynomial = 0`` with the constant term on the right."""
    constant = polynomial.as_coeff_Add()[0]
    return eq(polynomial - constant, -constant)


def _prime_cases(M: ExprMatrix, size: int, generators: Sequence[Expr], cache: _Cache
                 ) -> list[tuple[Boolean, Decomposition]]:
    """The decompositions of the matrix on the real zeros of the
    polynomials ``generators``: one for each irreducible component (a
    minimal prime of their ideal over the rational numbers) which has
    real points, see :func:`_prime_case`."""
    if len(generators) == 1:
        primes = [list(generators)]
    else:
        symbols = sorted({x for g in generators for x in _symbols_of(g)}, key=lambda x: x.name)
        ideal = Ideal(generators, *symbols, domain=QQ, order='lex')
        if ideal.is_whole_ring():
            return []
        primes = [prime.exprs for prime in ideal.minimal_primes() if not prime.is_whole_ring()]
    found: list[tuple[Boolean, Decomposition]] = []
    for prime in primes:
        found.extend(_prime_case(M, size, prime, cache))
    return found


def _prime_case(M: ExprMatrix, size: int, generators: Sequence[Expr], cache: _Cache
                ) -> list[tuple[Boolean, Decomposition]]:
    """The decompositions of the matrix on the real zeros of a prime
    ideal. The symbols which the generators give as polynomials in the
    others are replaced by them; what is left is

    * nothing: the matrix with fewer symbols is decomposed;
    * an irreducible polynomial in one symbol: each of its real roots
      which the assumptions admit is a case, where a real matrix in this
      symbol alone is decomposed over the number field
      (:func:`~sympy_extras.matrices.svd_numberfield.real_field_svd`),
      and another matrix modulo the polynomial, the root being
      substituted in the result;
    * an irreducible polynomial in several symbols (a curve): the
      matrix is decomposed modulo the polynomial, and the case has the
      equation of the curve as its condition.

    ``NotImplementedError`` for the other ideals."""
    if any(_never_vanishes(g, cache) for g in generators):
        return []
    reduced = _reduced_prime(generators)
    if reduced is None:
        raise NotImplementedError('the singular vectors of %s may change where %s vanish together: the cases are written '
                                  'at the points whose coordinates are polynomials in one of them, and on the curves '
                                  'which are given by one equation after the symbols which are polynomials in the others '
                                  'are replaced' % (M, ' and '.join(str(g) for g in generators)))
    if reduced.empty:
        return []
    inner = M
    for x, value in reduced.substitutions:
        if not value.free_symbols and not _admitted(x, value):
            return []
        inner = inner.subs(x, value)
    if not reduced.remaining:
        return [(and_(*[eq(x, value) for x, value in reduced.substitutions]), _general_svd(inner, size, cache))]
    relation = reduced.remaining[0]
    if _never_vanishes(relation, cache):
        return []
    if _too_large(relation):
        raise _refused(M, [relation])
    own = _symbols_of(relation)
    inside = {x for e in inner.entries for x in _symbols_of(e)}
    if len(own) > 1:
        conditions = [eq(x, value) for x, value in reduced.substitutions] + [_curve_equation(relation)]
        return [(and_(*conditions), _general_svd(inner, size, cache, relation))]
    y = own[0]
    field = real_embeddings(relation, y)
    admitted = [embedding for embedding in field.embeddings if _admitted(y, embedding.value)]
    if not admitted:
        return []
    decompositions: list[Decomposition]
    if not inside:
        decompositions = [_general_svd(inner, size, cache)]*len(admitted)
    elif inside == {y} and not inner.has(ImaginaryUnit):
        try:
            decompositions = real_field_svd(inner, RealField(y, field.polynomial, admitted), size)
        except NotImplementedError as error:
            raise _refused(M, [relation]) from error
    else:
        U, S, V = _general_svd(inner, size, cache, relation)
        decompositions = [(U.subs(y, embedding.value), S.subs(y, embedding.value), V.subs(y, embedding.value))
                          for embedding in admitted]
    found: list[tuple[Boolean, Decomposition]] = []
    for embedding, decomposition in zip(admitted, decompositions):
        conditions = [eq(x, _expr(value.subs(y, embedding.value))) for x, value in reduced.substitutions]
        found.append((and_(*conditions, eq(y, embedding.value)), decomposition))
    return found


def _expr(value: Basic) -> Expr:
    if not isinstance(value, Expr):
        raise TypeError('not an expression: %s' % (value,))
    return value


# The decomposition on the zeros of an irreducible polynomial, and of a matrix with I


class _Spectrum:
    """What :func:`_field_block` finds for a block ``M`` with at least
    as many rows as columns, over a field: the singular vectors of the
    singular values which are not zero there, the polynomials
    ``exceptional`` where they fail, and the product ``cofactor`` of the
    monic factors of the characteristic polynomial of ``M^* M`` without
    its root 0, of the multiplicity ``nullity``."""

    def __init__(self, M: ExprMatrix, field: LocusField) -> None:
        self.M: ExprMatrix = M
        self.field: LocusField = field
        self.left: list[ExprMatrix] = []
        self.sigma: list[Expr] = []
        self.right: list[ExprMatrix] = []
        self.exceptional: list[Expr] = []
        self.cofactor: list[Expr] = [Integer(1)]
        self.nullity: int = 0

    def used(self, e: Expr) -> Expr:
        """Records the denominator of an element of the field which a
        formula is written with."""
        denominator = e.together().as_numer_denom()[1]
        if denominator.free_symbols and denominator not in self.exceptional:
            self.exceptional.append(denominator)
        return e

    def fails(self, e: Expr) -> None:
        """Records an element of the field, not zero, which a formula
        needs not to vanish."""
        numerator, denominator = e.together().as_numer_denom()
        if numerator == 0:
            raise ArithmeticError('an element which vanishes on the zeros of %s' % (self.field.relation,))
        for part in (numerator, denominator):
            if part.free_symbols and part not in self.exceptional:
                self.exceptional.append(part)

    def gram(self, right: bool) -> ExprMatrix:
        """``M^* M``, or ``M M^*``."""
        field, M = self.field, self.M
        if right:
            return ExprMatrix(M.cols, M.cols, [field.normal(add(*[field.conjugate(M[k, i])*M[k, j] for k in range(M.rows)]))
                                               for i in range(M.cols) for j in range(M.cols)])
        return ExprMatrix(M.rows, M.rows, [field.normal(add(*[M[i, k]*field.conjugate(M[j, k]) for k in range(M.cols)]))
                                           for i in range(M.rows) for j in range(M.rows)])

    def nulls(self, count: int, right: bool) -> list[ExprMatrix]:
        """``count`` orthonormal vectors of the null space of ``M``
        (``right``) or of ``M^*``: from columns of the projector
        ``q(H)/q(0)`` on the null space of ``H = M^* M`` (or ``M M^*``),
        ``q`` being the cofactor, which holds where the roots of ``q``
        are distinct and not zero; the Gram determinant of the columns
        is the other polynomial which must not vanish."""
        field = self.field
        H = self.gram(right)
        size = H.rows
        zero: Expr = Integer(0)
        projector = [[self.cofactor[0] if i == k else zero for k in range(size)] for i in range(size)]
        for coefficient in self.cofactor[1:]:
            projector = [[field.normal(add(*[projector[i][l]*H[l, k] for l in range(size)]) + (coefficient if i == k else zero))
                          for k in range(size)] for i in range(size)]
        scale = self.cofactor[-1]
        chosen: Optional[tuple[int, ...]] = None
        failing: Expr = zero
        weight = 0
        for trial in combinations(range(size), count):
            minor = field.normal(det(ExprMatrix(count, count, [projector[i][k] for i in trial for k in trial])))
            if minor == 0:
                continue
            measure = _weight(minor)
            if chosen is None or measure < weight:
                chosen, failing, weight = trial, minor, measure
            if measure == 0:
                break
        if chosen is None:
            raise NotImplementedError('the null space of %s has not %d dimensions' % (self.M, count))
        self.fails(failing)
        vectors = [[projector[i][k] for i in range(size)] for k in chosen]
        selected = [[projector[i][k] for k in chosen] for i in chosen]
        found: list[ExprMatrix] = []
        for combined, squared in _orthogonalised(vectors, selected, field.normal):
            length = sqrt(self.used(field.normal(squared*scale)).factor())
            found.append(ExprMatrix(size, 1, [normal(self.used(e)/length).together() if e != 0 else zero for e in combined]))
        return found


def _weight(e: Expr) -> int:
    """A measure of the zeros of an element of a field: 0 for a number,
    the degrees of its numerator and denominator otherwise."""
    total = 0
    for part in e.together().as_numer_denom():
        symbols = _symbols_of(part)
        if symbols:
            total += Poly(part, *symbols).total_degree()
    return total


def _cleared(polynomial: Sequence[Expr], unknown: Symbol) -> Expr:
    """The polynomial in ``unknown`` with these coefficients (the
    highest degree first) multiplied by their denominators."""
    top = len(polynomial) - 1
    return expand(normal(add(*[c*unknown**(top - k) for k, c in enumerate(polynomial)])).together().as_numer_denom()[0])


def _field_block(M: ExprMatrix, field: LocusField, unknown: Symbol) -> _Spectrum:
    """The singular vectors of a block ``M`` with at least as many rows
    as columns, over a field (:class:`~sympy_extras.matrices.svd_locus.LocusField`):
    as in :func:`_generic_block`, with the polynomials taken in the
    field. With a relation, the factors of the characteristic polynomial
    of ``G = M^* M`` are those of its square-free factorisation in the
    field (the roots of a factor have one multiplicity; nothing is
    factored over the field): where the denominators of their
    coefficients, their discriminants, their resultants and their
    trailing coefficients do not vanish, the characteristic polynomial
    at that point has these roots with these multiplicities, and the
    projectors hold. Without a relation they are the irreducible
    factors over the rational numbers."""
    n = M.cols
    zero: Expr = Integer(0)
    result = _Spectrum(M, field)
    for e in M.entries:
        result.used(e)
    G = result.gram(True)
    characteristic = field.coefficients(det(ExprMatrix(n, n, [(unknown if i == k else zero) - G[i, k]
                                                               for i in range(n) for k in range(n)])), unknown)
    classes: list[tuple[list[Expr], int]] = []
    if field.relation is None:
        symbols = sorted({x for c in characteristic for x in _symbols_of(c)}, key=lambda x: x.name)
        for factor, exponent in factor_list(field.value(characteristic, unknown), unknown, *symbols)[1]:
            if not factor.has(unknown):
                continue
            if not isinstance(exponent, Integer):
                raise TypeError('a multiplicity which is not an integer: %s' % (exponent,))
            coefficients = field.coefficients(factor, unknown)
            if not isinstance(coefficients[0], Rational):
                raise NotImplementedError('a factor of the characteristic polynomial which is not monic: %s' % (factor,))
            classes.append((field.monic_polynomial(coefficients), exponent.p))
    else:
        classes = field.classes(characteristic)
    factors: list[tuple[list[Expr], int]] = []
    for coefficients, multiplicity in classes:
        if coefficients[-1] == 0:
            result.nullity = multiplicity
            coefficients = coefficients[:-1]
        if len(coefficients) > 1:
            factors.append((coefficients, multiplicity))
            for c in coefficients:
                result.used(c)
    for coefficients, _ in factors:
        result.cofactor = field.multiply(result.cofactor, coefficients)
    squarefree = result.cofactor + ([zero] if result.nullity else [])
    ascending = squarefree[::-1]
    degree = len(ascending) - 1
    # the polynomials which must not vanish: the trailing coefficients, the resultants, the discriminants
    for index, (coefficients, _) in enumerate(factors):
        result.fails(coefficients[-1])
        if len(coefficients) > 2:
            result.fails(field.norm(field.derivative(coefficients), coefficients))
        for other, _ in factors[index + 1:]:
            result.fails(field.norm(other, coefficients))
    if not factors:
        return result
    # N = sum(b_j*G**j) with the quotient s/(t - l) = sum(b_j*t**j) by synthetic division
    quotient: list[Expr] = [zero]*degree
    quotient[degree - 1] = ascending[degree]
    for j in range(degree - 1, 0, -1):
        quotient[j - 1] = ascending[j] + unknown*quotient[j]
    power = ExprMatrix.eye(n)
    total: list[list[Expr]] = [[zero]*n for _ in range(n)]
    for j in range(degree):
        for i in range(n):
            for k in range(n):
                total[i][k] = total[i][k] + quotient[j]*power[i, k]
        if j + 1 < degree:
            power = (power*G).applyfunc(field.normal)
    derivative = add(*[k*ascending[k]*unknown**(k - 1) for k in range(1, degree + 1)])
    pending = list(factors)
    while pending:
        coefficients, multiplicity = pending.pop(0)
        size = len(coefficients) - 1

        def reduce(e: Expr, coefficients: list[Expr] = coefficients) -> Expr:
            return field.value(field.divide(field.coefficients(e, unknown), coefficients)[1], unknown)

        N = [[reduce(e) for e in row] for row in total]
        scale = reduce(derivative)
        chosen: Optional[tuple[int, ...]] = None
        weight = 0
        failing: Expr = zero
        divisor: list[Expr] = []
        for trial in combinations(range(n), multiplicity):
            minor = N[trial[0]][trial[0]] if multiplicity == 1 else reduce(det(
                ExprMatrix(multiplicity, multiplicity, [N[i][k] for i in trial for k in trial])))
            if minor == 0:
                continue
            value = field.norm(field.coefficients(minor, unknown), coefficients)
            if value == 0:
                # the minor vanishes at some of the roots only: the factor is not irreducible over the field
                divisor = field.gcd(coefficients, field.coefficients(minor, unknown))
                continue
            measure = _weight(value)
            if chosen is None or measure < weight:
                chosen, failing, weight = trial, value, measure
            if measure == 0:
                break
        if chosen is None:
            if not 1 < len(divisor) < len(coefficients):
                raise NotImplementedError('the eigenspace of the factor %s' % (field.value(coefficients, unknown),))
            # no columns hold at all the roots: the two factors of the factor one after the other
            other = field.divide(coefficients, divisor)[0]
            for part in (divisor, other):
                for c in part:
                    result.used(c)
                pending.append((part, multiplicity))
            continue
        result.fails(failing)
        vectors = [[N[i][k] for i in range(n)] for k in chosen]
        selected = [[N[i][k] for k in chosen] for i in chosen]
        formulas: list[_SingularPair] = []
        for combined, squared in _orthogonalised(vectors, selected, reduce):
            images = [reduce(add(*[M[i, k]*combined[k] for k in range(n)])) for i in range(M.rows)]
            pair = _SingularPair(combined, reduce(squared*scale), images, reduce(squared*scale*unknown))
            for e in pair.right + pair.left + [pair.squared, pair.scaled]:
                result.used(e)
            formulas.append(pair)
        factor = field.value(coefficients, unknown) if size < 4 else _cleared(coefficients, unknown)
        for value in _roots_of_factor(factor, unknown):
            for pair in formulas:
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
                result.left.append(image)
                result.sigma.append(sqrt(value.factor() if size == 1 else value))
                result.right.append(vector)
    return result


def _star(M: ExprMatrix, field: LocusField) -> ExprMatrix:
    """The conjugate transpose, in the field."""
    return ExprMatrix(M.cols, M.rows, [field.conjugate(M[i, j]) for j in range(M.cols) for i in range(M.rows)])


def _field_parts(M: ExprMatrix, size: int, relation: Optional[Expr]) -> _Generic:
    """The decomposition with ``size`` columns of a matrix of
    polynomials (with rational coefficients, or rational numbers and
    ``I``) at the generic point of the zeros of ``relation`` (of the
    space of the symbols, without a relation): block by block
    (:func:`_field_block`), with orthonormal vectors of the null spaces
    for the singular values which are zero there, and the polynomials
    where it fails."""
    zero: Expr = Integer(0)
    unit: Optional[Symbol] = None
    inner = M
    back: dict[Basic, Basic] = {}
    names = {s.name for e in M.entries for s in e.free_symbols if isinstance(s, Symbol)}
    if relation is not None:
        names |= {s.name for s in _symbols_of(relation)}
    if M.has(ImaginaryUnit):
        name, k = '_i', 0
        while name in names:
            name, k = '_i%d' % k, k + 1
        unit = Symbol(name)
        inner = M.xreplace({ImaginaryUnit(): unit})
        back[unit] = ImaginaryUnit()
    field = LocusField(relation, unit)
    inner = inner.applyfunc(field.normal)
    name, k = '_lambda', 0
    while name in names:
        name, k = '_lambda%d' % k, k + 1
    unknown = Symbol(name)
    result = _Generic([], [], [], [])
    spectra: list[tuple[_Spectrum, bool, list[int], list[int]]] = []
    in_rows: set[int] = set()
    in_cols: set[int] = set()
    for rows, cols in _blocks(inner):
        in_rows.update(rows)
        in_cols.update(cols)
        block = ExprMatrix(len(rows), len(cols), [inner[i, j] for i in rows for j in cols])
        flipped = block.cols > block.rows
        spectrum = _field_block(_star(block, field) if flipped else block, field, unknown)
        spectra.append((spectrum, flipped, rows, cols))
        left, right = (spectrum.right, spectrum.left) if flipped else (spectrum.left, spectrum.right)
        result.left.extend(_embedded(u, rows, M.rows) for u in left)
        result.sigma.extend(spectrum.sigma)
        result.right.extend(_embedded(v, cols, M.cols) for v in right)
    missing = size - len(result.sigma)
    if missing < 0:
        raise ArithmeticError('%d singular values which are not zero for %d columns' % (len(result.sigma), size))
    # the null spaces: the unit vectors of the rows and columns of zeros, then vectors of the blocks
    left_null = [_unit(M.rows, i) for i in range(M.rows) if i not in in_rows][:missing]
    right_null = [_unit(M.cols, j) for j in range(M.cols) if j not in in_cols][:missing]
    for spectrum, flipped, rows, cols in spectra:
        block = spectrum.M
        rank_here = block.cols - spectrum.nullity
        for of_block in (True, False):
            # of the block as it was decomposed: its null space, or that of its conjugate transpose
            target, indices, total = ((right_null, cols, M.cols) if of_block != flipped else (left_null, rows, M.rows))
            available = (block.cols if of_block else block.rows) - rank_here
            count = min(available, missing - len(target))
            if count > 0:
                target.extend(_embedded(v, indices, total) for v in spectrum.nulls(count, of_block))
    if len(left_null) < missing or len(right_null) < missing:
        raise ArithmeticError('null spaces of %s without %d dimensions' % (M, missing))
    result.left.extend(left_null)
    result.sigma.extend([zero]*missing)
    result.right.extend(right_null)
    for spectrum, _, _, _ in spectra:
        result.exceptional.extend(e for e in spectrum.exceptional if e not in result.exceptional)
    if back:
        result.left = [u.xreplace(back) for u in result.left]
        result.right = [v.xreplace(back) for v in result.right]
    return result
