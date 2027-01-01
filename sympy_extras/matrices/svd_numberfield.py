r"""The exact singular value decomposition over a real algebraic number
field.

The entries of the matrix $M$ are polynomials in a symbol $a$ which
stands for a real root $\alpha$ of an irreducible polynomial $p$ with
rational coefficients, and ``I``, so that they are elements of $K(i)$ with
$K = \mathbb{Q}[a]/(p)$ (pairs $x + i y$ of elements of $K$, a field
since $x^2 + y^2 \ne 0$ at every real root). All the algebra is done
there, once for all the real roots of $p$:

* the characteristic polynomial of the Hermitian matrix $G = M^* M$ has
  its coefficients in $K$; it is factored over $K$ (Trager's algorithm,
  :func:`sympy_extras.polys.factortools.dup_ext_factor`);
* for each irreducible factor $f \ne t$ the eigenvectors of $G$ are
  found by elimination over $K[t]/(f)$ and ``I`` and made orthogonal for
  the Hermitian product by the Gram-Schmidt process without square roots
  (the squared norm $\sum |v_k|^2$ of a vector which is not zero is not
  zero at any real root).

:func:`number_field_matrix` writes a matrix of algebraic numbers (several
radicals, nested ones, real roots of polynomials, numbers whose real and
imaginary parts are real radicals) in this form: $\alpha$ is a
primitive element, a combination with small integer coefficients of the
real numbers of the matrix, and the elements of $K$ are written in a
basis of products of powers of these numbers (:class:`Basis`), which
are shorter than the polynomials in $\alpha$.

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
from itertools import product
from typing import Generic, Optional, Sequence, TypeVar

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, ImaginaryUnit, Integer, Rational, number_from_fraction
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import im, re
from sympy_extras.polys.cad.indexedroot import IndexedRoot, algebraic_of, indexed_root
from sympy_extras.polys.complexrootof import ComplexRootOf
from sympy_extras.polys.densetools import dup_monic
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.factortools import dup_ext_norm
from sympy_extras.polys.numberfieldpolys import algebraic_value
from sympy_extras.polys.numberfields.qqbar import Algebraic, primitive_element
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rootisolation import dup_count_real_roots, dup_isolate_real_roots_sqf, dup_refine_real_root
from sympy_extras.polys.sqfreetools import dup_sqf_part

from .dense import ExprMatrix
from .domainmatrix import DomainMatrix

__all__ = ['Basis', 'Embedding', 'RealField', 'real_embeddings', 'real_field_svd', 'number_field_matrix']

T = TypeVar('T')

#: the isolating intervals are refined down to the width 2**-_BITS before a
#: comparison is given up (it was 1 << 14: the bisections of one root down
#: to that width took more than ten minutes, and each comparison refines
#: two of them; numbers of the degrees and sizes met here which differ are
#: apart by far more than 2**-4096)
_BITS = 1 << 12


class Basis:
    """A basis of a number field ``QQ(theta)`` over the rational numbers
    made of the ``expressions`` (products of powers of numbers which
    generate the field), with the matrix ``inverse`` which gives the
    coordinates of an element in it from those in the powers ``1,
    theta, theta**2, ...``: the elements are written as short
    combinations of these products rather than as polynomials in
    ``theta``."""

    def __init__(self, expressions: Sequence[Expr], inverse: Sequence[Sequence[Fraction]]) -> None:
        self.expressions: list[Expr] = list(expressions)
        self.inverse: list[list[Fraction]] = [list(row) for row in inverse]


class Embedding:
    """A real root of the polynomial of a :class:`RealField`: the
    isolating interval ``(low, high)`` (a point for ``low == high``) and
    the expression ``value`` of the root; with a ``basis``, the elements
    of the field are written in it."""

    def __init__(self, low: Fraction, high: Fraction, value: Expr, basis: Optional[Basis] = None) -> None:
        self.low: Fraction = low
        self.high: Fraction = high
        self.value: Expr = value
        self.basis: Optional[Basis] = basis


class _WrittenField(AlgebraicField):
    """The number field whose elements are written in a :class:`Basis`."""

    def __init__(self, minpoly: list[Fraction], alpha_expr: Expr, basis: Basis) -> None:
        super().__init__(minpoly, alpha_expr)
        self.basis: Basis = basis

    def to_expr(self, a: list[Fraction]) -> Expr:
        ascending = list(reversed(a)) + [Fraction(0)]*(self.degree - len(a))
        terms: list[Expr] = []
        for row, expression in zip(self.basis.inverse, self.basis.expressions):
            c = sum((r*x for r, x in zip(row, ascending) if r and x), Fraction(0))
            if c:
                terms.append(mul(number_from_fraction(c), expression))
        return add(*terms) if terms else Integer(0)


def _field_at(polynomial: list[Fraction], embedding: Embedding) -> AlgebraicField:
    """The field whose elements are written with the value of the
    embedding, or in its basis."""
    if embedding.basis is None:
        return AlgebraicField(polynomial, embedding.value)
    return _WrittenField(polynomial, embedding.value, embedding.basis)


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


class _Complex(Domain[tuple[T, T]], Generic[T]):
    """The field ``K(i)`` over a field ``K`` of real numbers (a field
    with a real embedding, where ``x**2 + y**2`` vanishes only for ``x =
    y = 0``, so that ``i`` is not in it): ``x + i*y`` is the pair ``(x,
    y)``, and its conjugate is ``(x, -y)``. The products skip the
    imaginary parts which are zero, so that a matrix of real numbers
    costs little more than over ``K``."""

    is_field = True

    def __init__(self, ground: Domain[T]) -> None:
        if not ground.is_field:
            raise ValueError('%s is not a field' % (ground.name,))
        self.ground: Domain[T] = ground
        self.name = '%s<I>' % (ground.name,)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Complex) and other.ground == self.ground

    def __hash__(self) -> int:
        return hash(('_Complex', self.ground))

    @property
    def zero(self) -> tuple[T, T]:
        return self.ground.zero, self.ground.zero

    @property
    def one(self) -> tuple[T, T]:
        return self.ground.one, self.ground.zero

    def is_zero(self, a: tuple[T, T]) -> bool:
        return self.ground.is_zero(a[0]) and self.ground.is_zero(a[1])

    def is_one(self, a: tuple[T, T]) -> bool:
        return self.ground.is_one(a[0]) and self.ground.is_zero(a[1])

    def is_real(self, a: tuple[T, T]) -> bool:
        return self.ground.is_zero(a[1])

    def from_ground(self, c: T) -> tuple[T, T]:
        return c, self.ground.zero

    def from_int(self, n: int) -> tuple[T, T]:
        return self.ground.from_int(n), self.ground.zero

    def add(self, a: tuple[T, T], b: tuple[T, T]) -> tuple[T, T]:
        return self.ground.add(a[0], b[0]), self.ground.add(a[1], b[1])

    def sub(self, a: tuple[T, T], b: tuple[T, T]) -> tuple[T, T]:
        return self.ground.sub(a[0], b[0]), self.ground.sub(a[1], b[1])

    def neg(self, a: tuple[T, T]) -> tuple[T, T]:
        return self.ground.neg(a[0]), self.ground.neg(a[1])

    def mul(self, a: tuple[T, T], b: tuple[T, T]) -> tuple[T, T]:
        K = self.ground
        x, y = a
        u, v = b
        if K.is_zero(y):
            return K.mul(x, u), (K.zero if K.is_zero(v) else K.mul(x, v))
        if K.is_zero(v):
            return K.mul(x, u), K.mul(y, u)
        return K.sub(K.mul(x, u), K.mul(y, v)), K.add(K.mul(x, v), K.mul(y, u))

    def conjugate(self, a: tuple[T, T]) -> tuple[T, T]:
        return a[0], self.ground.neg(a[1])

    def invert(self, a: tuple[T, T]) -> tuple[T, T]:
        K = self.ground
        x, y = a
        if K.is_zero(y):
            return K.invert(x), K.zero
        inverse = K.invert(K.add(K.mul(x, x), K.mul(y, y)))
        return K.mul(x, inverse), K.neg(K.mul(y, inverse))

    def exquo(self, a: tuple[T, T], b: tuple[T, T]) -> tuple[T, T]:
        if self.is_zero(b):
            raise ZeroDivisionError('division by zero in %s' % (self.name,))
        return self.mul(a, self.invert(b))

    def quo(self, a: tuple[T, T], b: tuple[T, T]) -> tuple[T, T]:
        return self.exquo(a, b)

    def rem(self, a: tuple[T, T], b: tuple[T, T]) -> tuple[T, T]:
        return self.zero

    def to_str(self, a: tuple[T, T]) -> str:
        return '(%s) + I*(%s)' % (self.ground.to_str(a[0]), self.ground.to_str(a[1]))


def _nullspace(D: Domain[T], rows: Sequence[Sequence[T]], ncols: int) -> list[list[T]]:
    """A basis of the null space over a field, one at each free
    coordinate, by Gauss-Jordan elimination (one inverse per pivot)."""
    reduced = [list(row) for row in rows]
    pivots: list[int] = []
    r = 0
    for column in range(ncols):
        if r == len(reduced):
            break
        chosen = next((i for i in range(r, len(reduced)) if not D.is_zero(reduced[i][column])), None)
        if chosen is None:
            continue
        reduced[r], reduced[chosen] = reduced[chosen], reduced[r]
        inverse = D.invert(reduced[r][column])
        pivot_row = [D.mul(inverse, a) if not D.is_zero(a) else a for a in reduced[r]]
        reduced[r] = pivot_row
        for i in range(len(reduced)):
            factor = reduced[i][column]
            if i != r and not D.is_zero(factor):
                reduced[i] = [a if D.is_zero(b) else D.sub(a, D.mul(factor, b)) for a, b in zip(reduced[i], pivot_row)]
        pivots.append(column)
        r += 1
    basis: list[list[T]] = []
    for free in range(ncols):
        if free in pivots:
            continue
        vector = [D.zero]*ncols
        vector[free] = D.one
        for i, column in enumerate(pivots):
            vector[column] = D.neg(reduced[i][free])
        basis.append(vector)
    return basis


def _orthogonal(C: _Complex[T], vectors: Sequence[Sequence[tuple[T, T]]]) -> list[tuple[list[tuple[T, T]], T]]:
    """Gram-Schmidt without normalisation for the Hermitian product
    ``sum(conjugate(u_k)*v_k)`` over ``K(i)``, ``K`` a field of real
    numbers (or of polynomials in a real eigenvalue): the orthogonal
    vectors with their squared norms, which are in ``K``."""
    def dot(u: Sequence[tuple[T, T]], v: Sequence[tuple[T, T]]) -> tuple[T, T]:
        total = C.zero
        for x, y in zip(u, v):
            if not C.is_zero(x) and not C.is_zero(y):
                total = C.add(total, C.mul(C.conjugate(x), y))
        return total

    done: list[tuple[list[tuple[T, T]], tuple[T, T]]] = []
    for vector in vectors:
        current = list(vector)
        for other, norm in done:
            factor = C.mul(dot(other, current), C.invert(norm))
            if not C.is_zero(factor):
                current = [C.sub(x, C.mul(factor, y)) for x, y in zip(current, other)]
        done.append((current, dot(current, current)))
    if not all(C.is_real(norm) for _, norm in done):
        raise ArithmeticError('a squared norm which is not real')
    return [(vector, norm[0]) for vector, norm in done]


#: an element of the number field ``K``, and of ``K[t]/(f)`` (polynomials
#: in ``t`` with coefficients in ``K``)
_Number = list[Fraction]
_Polynomial = list[list[Fraction]]


class _Vectors:
    """An orthogonal pair of singular vectors for all the roots of a
    factor: ``right`` over ``K(i)[t]/(f)`` with its squared norm (in
    ``K[t]/(f)``), and ``left = M*right`` (of the squared norm
    ``t*squared``)."""

    def __init__(self, right: Sequence[tuple[_Polynomial, _Polynomial]], squared: _Polynomial,
                 left: Sequence[tuple[_Polynomial, _Polynomial]]) -> None:
        self.right: list[tuple[_Polynomial, _Polynomial]] = list(right)
        self.squared: _Polynomial = squared
        self.left: list[tuple[_Polynomial, _Polynomial]] = list(left)


class _Eigenspaces:
    """The eigenspaces of ``M^* M`` for the roots of one irreducible
    factor ``f`` over the number field, with the square-free part
    ``norm`` of the norm of ``f``."""

    def __init__(self, factor: Sequence[_Number], norm: Sequence[Fraction], vectors: Sequence[_Vectors]) -> None:
        self.factor: list[_Number] = list(factor)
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


def _at(K: AlgebraicField, element: Sequence[_Number], value: Expr) -> Expr:
    """The element of ``K[t]/(f)`` at the root ``value`` of ``f``, by
    Horner's rule."""
    result: Expr = Integer(0)
    for c in element:
        result = result*value + K.to_expr(c)
    return result


def _complex_at(K: AlgebraicField, element: tuple[_Polynomial, _Polynomial], value: Expr) -> Expr:
    """The element ``x + i*y`` of ``K(i)[t]/(f)`` at the root ``value``."""
    real = _at(K, element[0], value)
    return real if not element[1] else real + I*_at(K, element[1], value)


def _complex_value(K: AlgebraicField, element: tuple[_Number, _Number]) -> Expr:
    """The element ``x + i*y`` of ``K(i)``."""
    real = K.to_expr(element[0])
    return real if not element[1] else real + I*K.to_expr(element[1])


def _root_values(K: AlgebraicField, factor: Sequence[_Number], found: Sequence[_RealRoot], unknown: Symbol) -> list[Expr]:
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


def _image(C: _Complex[_Number], F: QuotientField[_Number], rows: Sequence[Sequence[tuple[_Number, _Number]]],
           vector: Sequence[tuple[_Polynomial, _Polynomial]]) -> list[tuple[_Polynomial, _Polynomial]]:
    """``M*vector`` over ``K(i)[t]/(f)``, ``M`` over ``K(i)``."""
    CF = _Complex(F)
    image: list[tuple[_Polynomial, _Polynomial]] = []
    for row in rows:
        total = CF.zero
        for e, v in zip(row, vector):
            if not C.is_zero(e) and not CF.is_zero(v):
                total = CF.add(total, CF.mul((F.from_ground(e[0]), F.from_ground(e[1])), v))
        image.append(total)
    return image


def _eigenspaces(K: AlgebraicField, rows: Sequence[Sequence[tuple[_Number, _Number]]], cols: int) -> list[_Eigenspaces]:
    """The eigenspaces of ``M^* M`` for its eigenvalues which are not
    zero, ``M`` (``rows``) over ``K(i)``: its characteristic polynomial
    has real coefficients, in ``K``, and its irreducible factors over
    ``K`` have real roots at every real embedding."""
    C = _Complex(K)
    gram: list[list[tuple[_Number, _Number]]] = []
    for i in range(cols):
        line: list[tuple[_Number, _Number]] = []
        for j in range(cols):
            total = C.zero
            for row in rows:
                if not C.is_zero(row[i]) and not C.is_zero(row[j]):
                    total = C.add(total, C.mul(C.conjugate(row[i]), row[j]))
            line.append(total)
        gram.append(line)
    characteristic = DomainMatrix(gram, C, cols).charpoly()
    if not all(C.is_real(c) for c in characteristic):
        raise ArithmeticError('the characteristic polynomial of a Hermitian matrix with a coefficient which is not real')
    _, factors = K.factor_dense([c[0] for c in characteristic])
    spaces: list[_Eigenspaces] = []
    for factor, multiplicity in factors:
        if len(factor) == 2 and not factor[1]:
            continue
        F = QuotientField(K, factor)
        CF = _Complex(F)
        shifted = [[(F.sub(F.from_ground(e[0]), F.generator) if i == j else F.from_ground(e[0]), F.from_ground(e[1]))
                     for j, e in enumerate(line)] for i, line in enumerate(gram)]
        basis = _nullspace(CF, shifted, cols)
        if len(basis) != multiplicity:
            raise ArithmeticError('an eigenspace of the dimension %d for the multiplicity %d' % (len(basis), multiplicity))
        vectors = [_Vectors(vector, squared, _image(C, F, rows, vector)) for vector, squared in _orthogonal(CF, basis)]
        norm = dup_monic(dup_sqf_part(dup_ext_norm(factor, K), QQ), QQ)
        spaces.append(_Eigenspaces(factor, norm, vectors))
    return spaces


def _null_vectors(K: AlgebraicField, rows: Sequence[Sequence[tuple[_Number, _Number]]], cols: int, count: int
                  ) -> list[tuple[list[tuple[_Number, _Number]], _Number]]:
    """``count`` orthogonal vectors of the null space of the matrix over
    ``K(i)``, with their squared norms."""
    C = _Complex(K)
    basis = _nullspace(C, rows, cols)
    if len(basis) < count:
        raise ArithmeticError('a null space of the dimension %d where %d vectors are needed' % (len(basis), count))
    return _orthogonal(C, basis)[:count]


def _parts(K: AlgebraicField, e: Expr) -> tuple[_Number, _Number]:
    """The real and imaginary parts ``(x, y)`` of ``e = x + I*y``, ``x``
    and ``y`` polynomials in the generator of ``K`` with rational
    coefficients (``ValueError`` otherwise)."""
    expanded = expand(e)
    if not expanded.has(ImaginaryUnit):
        return K.from_expr(expanded), K.zero
    unit = Dummy('i')
    rule: dict[Basic, Basic] = {ImaginaryUnit(): unit}
    written = expanded.xreplace(rule)
    if not isinstance(written, Expr):
        raise ValueError('%s is not an expression' % (written,))
    real, imaginary = K.zero, K.zero
    for k, c in enumerate(reversed(Poly(written, unit).all_coeffs())):
        part = K.from_expr(expand(c))
        if k % 4 == 0:
            real = K.add(real, part)
        elif k % 4 == 1:
            imaginary = K.add(imaginary, part)
        elif k % 4 == 2:
            real = K.sub(real, part)
        else:
            imaginary = K.sub(imaginary, part)
    return real, imaginary


def real_field_svd(M: ExprMatrix, field: RealField, size: Optional[int] = None
                   ) -> list[tuple[ExprMatrix, ExprMatrix, ExprMatrix]]:
    """The singular value decompositions ``(U, S, V)`` of the matrix
    ``M``, whose entries are polynomials with rational coefficients in
    the generator of ``field`` (or ``x + I*y`` with two such polynomials),
    at each real root of the polynomial of the field (in the order of
    ``field.embeddings``): ``M = U*S*V^*`` there (``V^*`` the conjugate
    transpose, ``V.T`` for a real matrix), with orthonormal columns and
    the singular values in decreasing order. The decomposition is the
    compact one (the singular values which are not zero); with ``size``,
    at least the rank, it has ``size`` columns: zeros on the diagonal of
    ``S`` with orthonormal vectors of the null spaces of ``M`` and
    ``M^*``.

    >>> from sympy_extras.core import I, Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.svd_numberfield import real_embeddings, real_field_svd
    >>> a = Symbol('a')
    >>> U, S, V = real_field_svd(ExprMatrix.from_rows([[a, 2], [1, a]]), real_embeddings(a**2 - 2, a), 2)[1]
    >>> U, S, V
    (ExprMatrix([[sqrt(6)/3, -sqrt(3)/3], [sqrt(3)/3, sqrt(6)/3]]), ExprMatrix([[3, 0], [0, 0]]), ExprMatrix([[sqrt(3)/3, -sqrt(6)/3], [sqrt(6)/3, sqrt(3)/3]]))

    With ``I``:

    >>> real_field_svd(ExprMatrix.from_rows([[a, I]]), real_embeddings(a**2 - 2, a))[1]
    (ExprMatrix([[1]]), ExprMatrix([[sqrt(3)]]), ExprMatrix([[sqrt(6)/3], [-sqrt(3)*I/3]]))
    """
    a = field.generator
    K = AlgebraicField(field.polynomial, a)
    try:
        rows = [[_parts(K, M[i, j]) for j in range(M.cols)] for i in range(M.rows)]
    except (ValueError, BasePolynomialError):
        raise NotImplementedError('the entries of %s are not polynomials in %s with rational coefficients (and I)'
                                  % (M, a))
    C = _Complex(K)
    flipped = M.cols > M.rows
    if flipped:
        # M^* = V S U^*
        rows = [[C.conjugate(rows[i][j]) for i in range(M.rows)] for j in range(M.cols)]
    nrows, ncols = (M.cols, M.rows) if flipped else (M.rows, M.cols)
    unknown = Symbol('_lambda' if a.name != '_lambda' else '_lambda0')
    spaces = _eigenspaces(K, rows, ncols)
    rank = sum(len(space.factor) - 1 for space in spaces for _ in space.vectors)
    if size is None:
        size = rank
    if not rank <= size <= ncols:
        raise ValueError('%d columns for a matrix of the rank %d with %d columns' % (size, rank, ncols))
    missing = size - rank
    right_null = _null_vectors(K, rows, ncols, missing) if missing else []
    star = [[C.conjugate(rows[i][j]) for i in range(nrows)] for j in range(ncols)]
    left_null = _null_vectors(K, star, nrows, missing) if missing else []
    zero: Expr = Integer(0)
    results: list[tuple[ExprMatrix, ExprMatrix, ExprMatrix]] = []
    for embedding in field.embeddings:
        # the elements of the field are written with the root
        E = _field_at(field.polynomial, embedding)
        alpha = _RealRoot(field.polynomial, embedding.low, embedding.high, 0)
        columns: list[_Column] = []
        for space in spaces:
            found = _roots_at(space.factor, space.norm, alpha)
            for root, value in zip(found, _root_values(E, space.factor, found, unknown)):
                sigma = sqrt(value)
                for pair in space.vectors:
                    length = sqrt(_at(E, pair.squared, value))
                    columns.append(_Column(root, value, [_complex_at(E, e, value)/length for e in pair.right],
                                           [_complex_at(E, e, value)/(length*sigma) for e in pair.left]))
        columns.sort(key=cmp_to_key(lambda x, y: _compare(y.root, x.root)))
        sigmas = [sqrt(column.value) for column in columns] + [zero]*missing
        left = [column.left for column in columns] + [[_complex_value(E, e)/sqrt(E.to_expr(squared)) for e in vector]
                                                      for vector, squared in left_null]
        right = [column.right for column in columns] + [[_complex_value(E, e)/sqrt(E.to_expr(squared)) for e in vector]
                                                        for vector, squared in right_null]
        U = ExprMatrix(nrows, size, [left[j][i] for i in range(nrows) for j in range(size)])
        V = ExprMatrix(ncols, size, [right[j][i] for i in range(ncols) for j in range(size)])
        S = ExprMatrix(size, size, [sigmas[i] if i == j else zero for i in range(size) for j in range(size)])
        results.append((V, S, U) if flipped else (U, S, V))
    return results


# The matrices of algebraic numbers: one real field and I

#: the largest degree of the field generated by the numbers of a matrix (the
#: norms of the factors of the characteristic polynomial have the degree of
#: the field times theirs)
_MAX_DEGREE = 16


def _collect(e: Basic, atoms: list[Expr]) -> bool:
    """Collects the algebraic atoms of a number built from rational
    numbers and ``I`` by sums, products, integer powers and principal
    radicals (``b**(p/q)``: the atom ``b**(1/q)``, ``b`` a number of the
    same kind without roots of polynomials), and from roots of
    polynomials (:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`,
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`); ``False``
    for any other expression."""
    if isinstance(e, (Rational, ImaginaryUnit)):
        return True
    if isinstance(e, (ComplexRootOf, IndexedRoot)):
        if e.free_symbols:
            return False
        if e not in atoms:
            atoms.append(e)
        return True
    if isinstance(e, Pow) and isinstance(e.exp, Rational):
        if isinstance(e.exp, Integer):
            return _collect(e.base, atoms)
        inner: list[Expr] = []
        if not _collect(e.base, inner) or any(isinstance(atom, (ComplexRootOf, IndexedRoot)) for atom in inner):
            return False
        atom = Pow(e.base, Rational(1, e.exp.q))
        if atom not in atoms:
            atoms.append(atom)
        return True
    if isinstance(e, (Add, Mul)):
        return all(_collect(a, atoms) for a in e.args)
    return False


def _atom_value(atom: Expr) -> Algebraic:
    """The algebraic number of an atom (:func:`_collect`)."""
    if isinstance(atom, ComplexRootOf):
        return atom.algebraic()
    if isinstance(atom, IndexedRoot):
        value = algebraic_of(atom)
        if value is None:
            raise NotImplementedError('the real root %s of a polynomial whose coefficients are not rational numbers' % (atom,))
        return value
    try:
        return algebraic_value(atom)
    except ValueError as error:
        raise NotImplementedError('the algebraic number %s' % (atom,)) from error


def _horner(coefficients: Sequence[Fraction], point: _Number, K: AlgebraicField) -> _Number:
    """The polynomial with rational coefficients (highest degree first)
    at the element ``point`` of ``K``."""
    result = K.zero
    for c in coefficients:
        result = K.add(K.mul(result, point), K.from_rational(Fraction(c)))
    return result


def _monic(minpoly: Sequence[int]) -> list[Fraction]:
    return [Fraction(c, minpoly[0]) for c in minpoly]


class _Generated:
    """The field ``QQ(theta)`` generated by real algebraic numbers: the
    monic minimal polynomial of ``theta``, its value, its expression (a
    combination of the expressions of the numbers) and the coordinates
    of each number in the powers of ``theta``."""

    def __init__(self, polynomial: Sequence[Fraction], theta: Algebraic, expression: Expr,
                 coordinates: Sequence[_Number]) -> None:
        self.polynomial: list[Fraction] = list(polynomial)
        self.theta: Algebraic = theta
        self.expression: Expr = expression
        self.coordinates: list[_Number] = list(coordinates)


def _generated(generators: Sequence[tuple[Expr, Algebraic]]) -> _Generated:
    """The primitive element ``theta = g_1 + c_2 g_2 + ...`` of real
    irrational algebraic numbers, one after the other
    (:func:`~sympy_extras.polys.numberfields.qqbar.primitive_element`);
    ``NotImplementedError`` beyond the degree ``_MAX_DEGREE``."""
    expression, theta = generators[0]
    coordinates: list[_Number] = [[Fraction(1), Fraction(0)]]
    for atom, value in generators[1:]:
        new, p, q = primitive_element(theta, value)
        if new.degree > _MAX_DEGREE:
            raise NotImplementedError('the numbers of the matrix generate a field of a degree above %d' % (_MAX_DEGREE,))
        L = AlgebraicField(_monic(new.minpoly), Dummy('theta'))
        old = _horner(p, L.alpha, L)
        last = _horner(q, L.alpha, L)
        coordinates = [_horner(c, old, L) for c in coordinates] + [last]
        # new = theta + c*value: L.alpha - old = c*last, coefficient by coefficient
        difference = L.sub(L.alpha, old)
        c = Fraction(0)
        if difference:
            padded = [Fraction(0)]*(len(difference) - len(last)) + last
            c = next(d/s for d, s in zip(difference, padded) if s)
        if L.sub(difference, L.mul(L.from_rational(c), last)):
            raise ArithmeticError('a primitive element which is not a combination of the numbers')
        theta = new
        expression = expression + number_from_fraction(c)*atom
    return _Generated(_monic(theta.minpoly), theta, expression, coordinates)


def _element(C: _Complex[_Number], e: Expr, forms: dict[Expr, tuple[_Number, _Number]]) -> tuple[_Number, _Number]:
    """The number ``e`` in ``K(i)``, its atoms having the ``forms``
    (``ValueError`` for an expression which is not made of them)."""
    K = C.ground
    if isinstance(e, Rational):
        return C.from_ground(K.from_expr(e))
    if isinstance(e, ImaginaryUnit):
        return K.zero, K.one
    found = forms.get(e)
    if found is not None:
        return found
    if isinstance(e, Pow) and isinstance(e.exp, Rational):
        if isinstance(e.exp, Integer):
            base = _element(C, e.base, forms)
        else:
            known = forms.get(Pow(e.base, Rational(1, e.exp.q)))
            if known is None:
                raise ValueError('%s is not an element of the field' % (e,))
            base = known
        return C.pow(base, e.exp.p)
    if isinstance(e, Add):
        total = C.zero
        for a in e.args:
            total = C.add(total, _element(C, a, forms))
        return total
    if isinstance(e, Mul):
        product = C.one
        for a in e.args:
            product = C.mul(product, _element(C, a, forms))
        return product
    raise ValueError('%s is not an element of the field' % (e,))


def number_field_matrix(M: ExprMatrix) -> Optional[tuple[ExprMatrix, RealField]]:
    """A matrix of algebraic numbers written over one real number field
    and ``I``: ``(N, field)`` with the entries of ``N`` of the form ``x +
    I*y``, ``x`` and ``y`` polynomials with rational coefficients in the
    generator of ``field``, whose one embedding is the value which gives
    ``M`` (written as a combination of the numbers of ``M``, see
    :func:`real_field_svd`). The numbers are built from rational numbers
    and ``I`` by sums, products, integer powers, principal radicals
    (nested ones too) and roots of polynomials with rational coefficients
    (:class:`~sympy_extras.polys.complexrootof.ComplexRootOf`,
    :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`). The real
    field is generated by the real ones and by the real and imaginary
    parts of the others (written by
    :func:`~sympy_extras.functions.elementary.complexes.re` and
    :func:`~sympy_extras.functions.elementary.complexes.im`, in radicals
    when they can be, checked exactly), through a primitive element.
    ``None`` when an entry is not such a number, or all are rational
    numbers and ``I``; ``NotImplementedError`` for a field of a degree
    above 16.

    >>> from sympy_extras.core import I, Integer, sqrt
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.svd_numberfield import number_field_matrix
    >>> N, field = number_field_matrix(ExprMatrix.from_rows([[sqrt(Integer(2)), sqrt(Integer(3))*I]]))
    >>> field.polynomial, field.embeddings[0].value
    ([Fraction(1, 1), Fraction(0, 1), Fraction(-10, 1), Fraction(0, 1), Fraction(1, 1)], sqrt(2) + sqrt(3))
    >>> N
    ExprMatrix([[_a**3/2 - 9*_a/2, I*(-_a**3/2 + 11*_a/2)]])
    """
    atoms: list[Expr] = []
    if not all(_collect(e, atoms) for e in M.entries):
        return None
    # the real generators, and the real and imaginary parts of the atoms which are not real
    generators: list[tuple[Expr, Algebraic]] = []
    complex_atoms: list[tuple[Expr, Algebraic]] = []
    for atom in atoms:
        value = _atom_value(atom)
        if value.is_real:
            if not value.is_rational and all(atom != g for g, _ in generators):
                generators.append((atom, value))
        else:
            complex_atoms.append((atom, value))
    parts: list[list[tuple[Expr, Algebraic]]] = []
    for atom, value in complex_atoms:
        parts.append([(re(atom), value.real_part()), (im(atom), value.imaginary_part())])
        for part, part_value in parts[-1]:
            if part_value.is_rational:
                continue
            inner: list[Expr] = []
            if _collect(part, inner) and not part.has(ImaginaryUnit) and all(_atom_value(a).is_real for a in inner):
                # in real radicals: their atoms generate it (checked below)
                for a in inner:
                    if all(a != g for g, _ in generators) and not _atom_value(a).is_rational:
                        generators.append((a, _atom_value(a)))
            else:
                # re(CRootOf(x**3 - x - 1, 1)): a field of twice the degree, in which the numbers are long
                # polynomials in the parts of the root, and their values slow to compute
                raise NotImplementedError('the real and imaginary parts of %s are not written in real radicals' % (atom,))
    if not generators:
        return None
    field = _generated(generators)
    a = Dummy('a')
    K = AlgebraicField(field.polynomial, a)
    C = _Complex(K)
    forms: dict[Expr, tuple[_Number, _Number]] = {g: (c, K.zero) for (g, _), c in zip(generators, field.coordinates)}
    for (atom, _), ((real_part, real_value), (imaginary_part, imaginary_value)) in zip(complex_atoms, parts):
        x = _element(C, real_part, forms)
        y = _element(C, imaginary_part, forms)
        if y[1] or x[1]:
            raise ArithmeticError('a real part which is not real')
        # the parts in the field are those of the atom: checked exactly
        if field.theta.polynomial_value(x[0]) != real_value or field.theta.polynomial_value(y[0]) != imaginary_value:
            raise NotImplementedError('the real and imaginary parts of %s' % (atom,))
        forms[atom] = (x[0], y[0])
    try:
        entries = [_element(C, e, forms) for e in M.entries]
    except ValueError as error:
        raise ArithmeticError('an entry which is not in the field of its atoms') from error
    values: list[Expr] = []
    for real, imaginary in entries:
        values.append(K.to_expr(real) if not imaginary else K.to_expr(real) + I*K.to_expr(imaginary))
    low, _ = field.theta.real_interval()
    index = dup_count_real_roots(field.polynomial, None, low)
    embedding = real_embeddings(_polynomial_expr(field.polynomial, a), a).embeddings[index]
    basis = _basis(K, generators, field.coordinates) if len(generators) > 1 else None
    one = RealField(a, field.polynomial, [Embedding(embedding.low, embedding.high, field.expression, basis)])
    return ExprMatrix(M.rows, M.cols, values), one


def _basis(K: AlgebraicField, generators: Sequence[tuple[Expr, Algebraic]], coordinates: Sequence[_Number]) -> Basis:
    """A basis of the field made of products of powers of the
    generators (below their degrees), the smallest total degrees first."""
    n = K.degree
    expressions: list[Expr] = []
    columns: list[list[Fraction]] = []
    #: the rows of an echelon form of the vectors chosen so far, with their pivots
    echelon: list[tuple[int, list[Fraction]]] = []
    ranges = [range(value.degree) for _, value in generators]
    for exponents in sorted(product(*ranges), key=lambda e: (sum(e), e)):
        element = K.one
        for c, e in zip(coordinates, exponents):
            if e:
                element = K.mul(element, K.pow(c, e))
        vector = list(reversed(element)) + [Fraction(0)]*(n - len(element))
        reduced = list(vector)
        for pivot, row in echelon:
            if reduced[pivot]:
                factor = reduced[pivot]/row[pivot]
                reduced = [x - factor*y for x, y in zip(reduced, row)]
        position = next((k for k, x in enumerate(reduced) if x), None)
        if position is None:
            continue
        echelon.append((position, reduced))
        columns.append(vector)
        expressions.append(mul(*[pow(g, Integer(e)) for (g, _), e in zip(generators, exponents) if e]))
        if len(columns) == n:
            break
    if len(columns) != n:
        raise ArithmeticError('the products of the generators do not span the field')
    B = DomainMatrix([[columns[j][i] for j in range(n)] for i in range(n)], QQ, n)
    return Basis(expressions, B.inv().rows)


def _polynomial_expr(coefficients: Sequence[Fraction], x: Symbol) -> Expr:
    top = len(coefficients) - 1
    result: Expr = Integer(0)
    for k, c in enumerate(coefficients):
        if c:
            result = result + number_from_fraction(c)*x**(top - k)
    return result
