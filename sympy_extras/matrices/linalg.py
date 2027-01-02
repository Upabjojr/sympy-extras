r"""Linear algebra on matrices of expressions: determinant, inverse, rank,
row reduction, null space, linear systems, characteristic polynomial.

The entries are read as rational functions with integer coefficients in
their *kernels*: the symbols and every other subexpression which is not a
sum, a product or an integer power (``sin(t)``, ``sqrt(2)``, ``I``). The
matrix is scaled to one over the polynomial ring $\mathbb{Z}[k_1, \dots,
k_m]$ (over $\mathbb{Z}$ itself for a matrix of numbers), and the
fraction-free algorithms of :mod:`sympy_extras.matrices.domainmatrix`
run there: no rational function is ever added to another one, which is
what makes elimination on expressions slow, and the results come out as
quotients of expanded polynomials in lowest terms.

The determinant, the adjugate and the characteristic polynomial are
polynomial identities in the entries, so they hold whatever relations
there are between the kernels (``sin(t)**2 + cos(t)**2 = 1``). The rank,
the row echelon form, the null space, the inverse and the solutions of
systems depend on which quantities are zero. With symbols only a nonzero
polynomial is a nonzero quantity, and the answer is the generic one (for
the values of the symbols at which no pivot vanishes; see
:func:`sympy_extras.assumptions.resolve` for case distinctions). With
the imaginary unit and square roots of rational numbers as well the
arithmetic is that of the field $K(i, \sqrt{p_1}, \dots)$ over the
rational functions $K$, for the primes $p_j$ involved
(:mod:`sympy_extras.polys.domains.multiquadratic`), and is exact too; so
it is with the real roots $r^q$ of positive rationals of any index
(``2**(1/3)`` and ``2**(2/3)``, in $K(2^{1/3})$). With
other kernels each pivot of the elimination is submitted to the zero test
of :mod:`sympy_extras.simplify.structure`. When one is proved zero, by a
relation between the kernels which the ring does not know
(``sin(t)**2 + cos(t)**2 = 1``), the pivots are found again by Gaussian
elimination over the field of an elementary tower of that module, whose
generators are algebraically independent, so that an entry is zero there
exactly when it vanishes as a function; with the rows $S$ and the columns
$P$ of these pivots, the reduced row echelon form is
$M[S, P]^{-1} M[S, :]$ and the inverse $\operatorname{adj}(M)/\det M$,
written with adjugates and determinants, which are polynomial identities
in the entries and hold whatever the relations (sympy/sympy#32190 MS8,
MS12). The entries keep the kernels of the input, unsimplified by the
relations, except those which the structure theorem proves rational
numbers. ``NotImplementedError`` is raised when a pivot is neither proved
zero nor proved nonzero.

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import sin, cos
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.linalg import rank, rref
>>> t = Symbol('t')
>>> C = ExprMatrix.from_rows([[1, 2], [sin(t)**2 + cos(t)**2, 2]])
>>> rank(C), rref(C)
(1, (ExprMatrix([[1, 2], [0, 0]]), (0,)))

**Floating point entries.** A :class:`~sympy_extras.core.numbers.Float`
is a dyadic rational number, stored exactly. Every function of this
module (and of :mod:`~sympy_extras.matrices.eigen` and
:mod:`~sympy_extras.matrices.svd`) computes with these exact values, by
the exact algorithms, and converts the numbers of the result back to
floats of the largest precision found in the entries
(:func:`float_precision`, :func:`exact_matrix`, :func:`approximate`).
There is no tolerance and no rounding during the elimination: a pivot is
zero when it is exactly zero for the numbers which were given. The rank,
the pivot columns, the multiplicities of the eigenvalues and the
existence of solutions are therefore those of the matrix *as stored*:
``[[1.0, 2.0], [2.0, 4.0]]`` and ``[[0.1, 0.2], [0.3, 0.6]]`` have rank
1 (the float of 0.2 is twice that of 0.1), and ``[[0.1, 0.7], [0.3,
2.1]]`` has rank 2, because the floats nearest to these decimal numbers
are not proportional: its determinant is ``4.16333634234434e-17``
exactly rounded, where floating point arithmetic gives
``2.78e-17``. Nothing is decided by the size of a number; a matrix which
is singular only up to the rounding of its entries is inverted, and the
size of the entries of the inverse shows it. A zero which is exact in
the result (in an echelon form) stays the integer ``0``.

>>> from sympy_extras.core import Float
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.linalg import det, rank, rref
>>> N = ExprMatrix.from_rows([[Float(0.1), Float(0.2)], [Float(0.3), Float(0.6)]])
>>> rank(N), rref(N)
(1, (ExprMatrix([[1.00000000000000, 2.00000000000000], [0, 0]]), (0,)))
>>> det(ExprMatrix.from_rows([[Float(0.1), Float(0.7)], [Float(0.3), Float(2.1)]]))
4.16333634234434e-17

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import sin, cos
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.linalg import det, inverse, rank, nullspace, charpoly, linear_solve
>>> a, b, c, d, x, t = (Symbol(s) for s in 'abcdxt')
>>> M = ExprMatrix.from_rows([[a, b], [c, d]])
>>> det(M), inverse(M)
(a*d - b*c, ExprMatrix([[d/(a*d - b*c), -b/(a*d - b*c)], [-c/(a*d - b*c), a/(a*d - b*c)]]))
>>> charpoly(M, x)
a*d - b*c + x**2 + x*(-a - d)
>>> V = ExprMatrix.from_rows([[1, a, a**2], [1, b, b**2], [1, c, c**2]])
>>> det(V)
-a**2*b + a**2*c + a*b**2 - a*c**2 - b**2*c + b*c**2
>>> S = ExprMatrix.from_rows([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
>>> rank(S), nullspace(S)
(2, [ExprMatrix([[1], [-2], [1]])])
>>> R = ExprMatrix.from_rows([[cos(t), -sin(t)], [sin(t), cos(t)]])
>>> det(R)
sin(t)**2 + cos(t)**2
>>> linear_solve(ExprMatrix.from_rows([[a, 1], [1, a]]), ExprMatrix.column([1, 1])).particular
ExprMatrix([[1/(a + 1)], [1/(a + 1)]])

References
==========

.. [1] E. H. Bareiss, *Sylvester's identity and multistep
       integer-preserving Gaussian elimination*, Mathematics of
       Computation 22 (1968), 565-578.
.. [2] K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
       Algebra*, Kluwer, 1992, Chapter 9 (solving systems of equations).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd
from typing import Callable, Final, Generic, Optional, Sequence, TypeVar

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.basic import Basic
from sympy_extras.core.numbers import Float, I, ImaginaryUnit, Integer, Rational, number_from_fraction
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.domains import ZZ
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.ntheory import factorint
from sympy_extras.polys.domains.multiquadratic import MultiquadraticField
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import IntegerPolynomialRing
from sympy_extras.polys.rings import PolyElement

from .dense import ExprMatrix
from .domainmatrix import DomainMatrix

__all__ = ['normal', 'det', 'adjugate', 'inverse', 'rank', 'rref', 'nullspace', 'linear_solve', 'LinearSolution', 'charpoly',
           'elimination_pivots',
           'charpoly_coefficients', 'pseudoinverse', 'conjugate_transpose', 'float_precision', 'exact_matrix', 'approximate',
           'approximate_matrix']

T = TypeVar('T')


# ---------------------------------------------------------------------
# from expressions to a ring and back

def _is_kernel(e: Expr) -> bool:
    if isinstance(e, (Rational, Add, Mul)):
        return False
    return not (isinstance(e, Pow) and isinstance(e.exp, Integer))


def _collect_kernels(e: Expr, found: dict[Expr, int]) -> None:
    if isinstance(e, Rational):
        return
    if isinstance(e, (Add, Mul)):
        for a in e.args:
            if isinstance(a, Expr):
                _collect_kernels(a, found)
        return
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        _collect_kernels(e.base, found)
        return
    if e not in found:
        found[e] = len(found)


class _Lift(Generic[T]):
    """The entries as fractions over a ring ``domain``; ``exact`` when a
    nonzero element of the ring is a nonzero quantity."""

    def __init__(self, domain: Domain[T], exact: bool) -> None:
        self.domain: Final[Domain[T]] = domain
        self.exact: Final[bool] = exact

    def atom(self, e: Expr) -> T:
        raise NotImplementedError

    def expr(self, a: T) -> Expr:
        raise NotImplementedError

    def expr_unevaluated(self, a: T) -> Expr:
        """:meth:`expr` with sums and products which are not evaluated
        (for the error messages)."""
        return self.expr(a)

    def cancel(self, n: T, d: T) -> tuple[T, T]:
        raise NotImplementedError

    def fraction(self, e: Expr) -> tuple[T, T]:
        """``(n, d)`` with ``e = n/d`` (not in lowest terms)."""
        K = self.domain
        if isinstance(e, Rational):
            return K.from_int(e.p), K.from_int(e.q)
        if isinstance(e, Add):
            n, d = K.zero, K.one
            for a in e.args:
                if not isinstance(a, Expr):
                    raise TypeError('%s is not an expression' % (a,))
                p, q = self.fraction(a)
                if q == d:
                    n = K.add(n, p)
                elif K.is_one(q):
                    n = K.add(n, K.mul(p, d))
                elif K.is_one(d):
                    n, d = K.add(K.mul(n, q), p), q
                else:
                    # over the least common denominator: the sums of many terms (the components of a curvature
                    # tensor) have denominators which are powers of the same few polynomials
                    common = K.gcd(d, q)
                    if K.is_one(common):
                        n, d = K.add(K.mul(n, q), K.mul(p, d)), K.mul(d, q)
                    else:
                        cofactor = K.exquo(q, common)
                        n, d = K.add(K.mul(n, cofactor), K.mul(p, K.exquo(d, common))), K.mul(d, cofactor)
            return n, d
        if isinstance(e, Mul):
            n, d = K.one, K.one
            for a in e.args:
                if not isinstance(a, Expr):
                    raise TypeError('%s is not an expression' % (a,))
                p, q = self.fraction(a)
                n, d = K.mul(n, p), K.mul(d, q)
            return n, d
        if isinstance(e, Pow):
            exponent = e.exp
            if isinstance(exponent, Integer):
                p, q = self.fraction(e.base)
                k = exponent.p
                if k < 0:
                    if K.is_zero(p):
                        raise ZeroDivisionError('division by zero in %s' % (e,))
                    p, q, k = q, p, -k
                return K.pow(p, k), K.pow(q, k)
        return self.atom(e), K.one

    def ratio(self, n: T, d: T) -> Expr:
        """The expression ``n/d``, in lowest terms."""
        p, q = self.cancel(n, d)
        if self.domain.is_one(q):
            return self.expr(p)
        return self.expr(p) / self.expr(q)


class _IntegerLift(_Lift[int]):
    def __init__(self) -> None:
        super().__init__(ZZ, True)

    def atom(self, e: Expr) -> int:
        raise ValueError('%s is not a rational number' % (e,))

    def expr(self, a: int) -> Expr:
        return Integer(a)

    def cancel(self, n: int, d: int) -> tuple[int, int]:
        g = gcd(n, d)
        if d < 0:
            g = -g
        return n//g, d//g


class _PolynomialLift(_Lift[PolyElement[int]]):
    def __init__(self, kernels: Sequence[Expr]) -> None:
        ring = IntegerPolynomialRing(['_k%d' % i for i in range(len(kernels))])
        super().__init__(ring, all(isinstance(k, Symbol) for k in kernels))
        self.ring: Final[IntegerPolynomialRing] = ring
        self.kernels: Final[tuple[Expr, ...]] = tuple(kernels)
        self.index: Final[dict[Expr, PolyElement[int]]] = dict(zip(kernels, ring.ring.gens))
        # the same denominator is converted back for every entry of an inverse
        self._expressions: Final[dict[PolyElement[int], Expr]] = {}

    def atom(self, e: Expr) -> PolyElement[int]:
        return self.index[e]

    def expr(self, a: PolyElement[int]) -> Expr:
        known = self._expressions.get(a)
        if known is not None:
            return known
        parts: list[Expr] = []
        for monomial, coefficient in a.terms.items():
            factors: list[Expr] = [Integer(coefficient)]
            for kernel, exponent in zip(self.kernels, monomial):
                if exponent == 1:
                    factors.append(kernel)
                elif exponent:
                    factors.append(pow(kernel, Integer(exponent)))
            parts.append(mul(*factors))
        result = add(*parts) if parts else Integer(0)
        self._expressions[a] = result
        return result

    def expr_unevaluated(self, a: PolyElement[int]) -> Expr:
        parts: list[Expr] = []
        for monomial, coefficient in a.terms.items():
            factors: list[Expr] = [] if coefficient == 1 else [Integer(coefficient)]
            for kernel, exponent in zip(self.kernels, monomial):
                if exponent:
                    factors.append(kernel if exponent == 1 else Pow(kernel, Integer(exponent)))
            parts.append(factors[0] if len(factors) == 1 else Mul(*factors) if factors else Integer(1))
        return parts[0] if len(parts) == 1 else Add(*parts) if parts else Integer(0)

    def cancel(self, n: PolyElement[int], d: PolyElement[int]) -> tuple[PolyElement[int], PolyElement[int]]:
        return self.ring.cancel(n, d)


def _kernels(matrices: Sequence[ExprMatrix]) -> list[Expr]:
    found: dict[Expr, int] = {}
    for M in matrices:
        for e in M.entries:
            _collect_kernels(e, found)
    return list(found)


def _scaled(lift: _Lift[T], M: ExprMatrix, common: bool) -> tuple[DomainMatrix[T], list[T]]:
    """The matrix over the ring with row ``i`` multiplied by the returned
    ``dens[i]`` (the same element for every row with ``common``)."""
    K = lift.domain
    fractions = [[lift.cancel(*lift.fraction(e)) for e in M.row(i)] for i in range(M.rows)]
    dens: list[T] = []
    for line in fractions:
        d = K.one
        for _, q in line:
            if not K.is_one(q):
                d = K.lcm(d, q)
        dens.append(d)
    if common:
        total = K.one
        for d in dens:
            if not K.is_one(d):
                total = K.lcm(total, d)
        dens = [total] * M.rows
    rows = [[p if q == d else K.mul(p, K.exquo(d, q)) for p, q in line] for line, d in zip(fractions, dens)]
    return DomainMatrix(rows, K, M.cols), dens


def _pivot_message(pivot: Expr, value: Expr) -> str:
    """The error for a pivot which is not proved nonzero: its form in the
    kernels as well when it evaluates to 0 (a relation between the
    kernels which the elimination did not know; the message said "the
    pivot 0")."""
    if value == 0:
        return ('the pivot %s of the elimination is zero by a relation between the kernels of the entries: '
                'simplify the entries of the matrix first' % (pivot,))
    return 'the pivot %s is not proved nonzero: simplify the entries of the matrix first' % (value,)


class _ProvedZero(NotImplementedError):
    """A pivot of the elimination over the ring of the kernels is proved
    zero by the zero test: the kernels satisfy a relation which the ring
    does not know (:func:`_relation_echelon` finds the pivots then)."""


def _certify(lift: _Lift[T], pivots: Sequence[T]) -> None:
    """The pivots of an elimination are nonzero quantities, or
    ``NotImplementedError`` (:class:`_ProvedZero` for a pivot proved
    zero)."""
    if lift.exact:
        return
    from sympy_extras.simplify.structure import is_zero
    for value in pivots:
        e = lift.expr(value)
        if isinstance(e, Rational) and e.p != 0:
            continue
        verdict = is_zero(e)
        if verdict is True:
            raise _ProvedZero(_pivot_message(lift.expr_unevaluated(value), e))
        if verdict is not False:
            raise NotImplementedError(_pivot_message(lift.expr_unevaluated(value), e))


class _Echelon:
    """The pivots of a row echelon form of a matrix: pivot ``k`` is in
    column ``columns[k]`` and comes from row ``rows[k]`` of the matrix
    (so that the submatrix of these rows and columns is invertible)."""

    __slots__ = ('rows', 'columns')

    def __init__(self, rows: Sequence[int], columns: Sequence[int]) -> None:
        self.rows: Final[tuple[int, ...]] = tuple(rows)
        self.columns: Final[tuple[int, ...]] = tuple(columns)


def _relation_echelon(M: ExprMatrix) -> Optional[_Echelon]:
    """The pivots of ``M`` found by Gaussian elimination over the field of
    an elementary tower (:mod:`sympy_extras.simplify.structure`), whose
    generators are proved algebraically independent: there an entry is
    zero exactly when it vanishes as a function, so that the relations
    between the kernels (``sin(x)**2 + cos(x)**2 = 1``) are taken into
    account. ``None`` when an entry is not elementary, when a candidate
    pivot is neither proved zero nor proved nonzero, or after the time
    limit of the settings."""
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    from sympy_extras.simplify.structure import ElementaryTower

    def eliminate() -> Optional[_Echelon]:
        tower = ElementaryTower()
        rows = [[tower.element(e) for e in M.row(i)] for i in range(M.rows)]
        order = list(range(M.rows))
        columns: list[int] = []
        r = 0
        for column in range(M.cols):
            if r == M.rows:
                break
            chosen: Optional[int] = None
            for i in range(r, M.rows):
                if tower.vanishes(rows[i][column]):
                    continue
                if not tower.certifies(rows[i][column]):
                    return None
                chosen = i
                break
            if chosen is None:
                continue
            rows[r], rows[chosen] = rows[chosen], rows[r]
            order[r], order[chosen] = order[chosen], order[r]
            pivot_row = rows[r]
            for i in range(r + 1, M.rows):
                if tower.vanishes(rows[i][column]):
                    continue
                factor = rows[i][column] / pivot_row[column]
                rows[i] = [a - factor*b for a, b in zip(rows[i], pivot_row)]
            columns.append(column)
            r += 1
        return _Echelon(order[:r], columns)

    return attempt(eliminate, settings.timeout, native=True)


def _settled(e: Expr) -> Expr:
    """``e``, or its value when the structure theorem proves it a rational
    number (``2/(4 - 3*sin(x)**2 - 3*cos(x)**2)`` is 2)."""
    if isinstance(e, Rational):
        return e
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    from sympy_extras.simplify.structure import canonical_form
    value = attempt(lambda: canonical_form(e), settings.timeout, native=True)
    return value if isinstance(value, Rational) else e


def _echelon_or_raise(M: ExprMatrix, error: NotImplementedError) -> _Echelon:
    echelon = _relation_echelon(M)
    if echelon is None:
        raise error
    return echelon


def _reduced_rows(M: ExprMatrix, echelon: _Echelon) -> list[list[Expr]]:
    """The nonzero rows of the reduced row echelon form of ``M``, whose
    pivots are ``echelon``: ``B**-1 * M[S, :]`` for the rows ``S`` and the
    columns ``P`` of the pivots and ``B = M[S, P]``, written with the
    adjugate and the determinant of ``B``, which are polynomial identities
    in the entries and hold whatever the relations between their kernels.
    The entries which the form makes 0 (before and above the pivots) are
    written ``0``, the others in lowest terms (:func:`normal`)."""
    r = len(echelon.columns)
    if r == 0:
        return []
    B = ExprMatrix(r, r, [M[i, j] for i in echelon.rows for j in echelon.columns])
    selected = ExprMatrix(r, M.cols, [M[i, j] for i in echelon.rows for j in range(M.cols)])
    determinant = det(B)
    product = adjugate(B) * selected
    zero: Expr = Integer(0)
    reduced: list[list[Expr]] = []
    for k in range(r):
        line: list[Expr] = []
        for j in range(M.cols):
            if j in echelon.columns:
                line.append(Integer(1) if j == echelon.columns[k] else zero)
            elif j < echelon.columns[k]:
                line.append(zero)
            else:
                line.append(_settled(normal(product[k, j] / determinant)))
        reduced.append(line)
    return reduced


def _nullspace_of_reduced(reduced: Sequence[Sequence[Expr]], pivots: Sequence[int], ncols: int) -> list[ExprMatrix]:
    basis: list[ExprMatrix] = []
    for free in range(ncols):
        if free in pivots:
            continue
        vector: list[Expr] = [Integer(0)] * ncols
        vector[free] = Integer(1)
        for i, column in enumerate(pivots):
            vector[column] = -reduced[i][free]
        basis.append(ExprMatrix.column(vector))
    return basis


def _square(M: ExprMatrix) -> int:
    if M.rows != M.cols:
        raise ValueError('a %d x %d matrix is not square' % (M.rows, M.cols))
    return M.rows


# ---------------------------------------------------------------------
# the operations, over a lift

def _det(lift: _Lift[T], M: ExprMatrix) -> Expr:
    K = lift.domain
    scaled, dens = _scaled(lift, M, False)
    denominator = K.one
    for d in dens:
        denominator = K.mul(denominator, d)
    return lift.ratio(scaled.det(), denominator)


def _charpoly(lift: _Lift[T], M: ExprMatrix) -> list[Expr]:
    K = lift.domain
    scaled, dens = _scaled(lift, M, True)
    d = dens[0] if dens else K.one
    coefficients: list[Expr] = []
    power = K.one
    for c in scaled.charpoly():
        coefficients.append(lift.ratio(c, power))
        power = K.mul(power, d)
    return coefficients


def _adjugate(lift: _Lift[T], M: ExprMatrix) -> ExprMatrix:
    K = lift.domain
    n = M.rows
    scaled, dens = _scaled(lift, M, True)
    d = K.pow(dens[0], n - 1) if n else K.one
    return ExprMatrix(n, n, [lift.ratio(a, d) for row in scaled.adjugate().rows for a in row])


def _inverse(lift: _Lift[T], M: ExprMatrix) -> ExprMatrix:
    K = lift.domain
    n = M.rows
    scaled, dens = _scaled(lift, M, False)
    reduced, den, pivots, values = scaled.hstack(DomainMatrix.eye(n, K)).elimination()
    if pivots != list(range(n)):
        raise ValueError('the matrix is singular')
    _certify(lift, values)
    # A = D**-1 A' with D the diagonal of the row denominators: A**-1 = A'**-1 D
    return ExprMatrix(n, n, [lift.ratio(K.mul(a, dens[j]), den) for row in reduced.rows for j, a in enumerate(row[n:])])


def _rref(lift: _Lift[T], M: ExprMatrix) -> tuple[ExprMatrix, tuple[int, ...]]:
    scaled, _ = _scaled(lift, M, False)
    reduced, den, pivots, values = scaled.elimination()
    _certify(lift, values)
    return ExprMatrix(M.rows, M.cols, [lift.ratio(a, den) for row in reduced.rows for a in row]), tuple(pivots)


def _rank(lift: _Lift[T], M: ExprMatrix) -> int:
    scaled, _ = _scaled(lift, M, False)
    _, _, pivots, values = scaled.elimination()
    _certify(lift, values)
    return len(pivots)


def elimination_pivots(M: ExprMatrix) -> Optional[list[Expr]]:
    """The pivots of the fraction-free elimination of ``M`` (its rows
    cleared of denominators), minors of the matrix, as polynomials in
    its symbols: the rank, the row echelon form, the null space and the
    solutions of systems at values of the symbols at which none of them
    vanishes (and the entries are defined) are the generic ones
    substituted. ``None`` when an entry has kernels other than symbols.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import elimination_pivots
    >>> a = Symbol('a')
    >>> elimination_pivots(ExprMatrix.from_rows([[a, 1], [1, a]]))
    [a, a**2 - 1]
    """
    if float_precision([M]) is not None:
        return elimination_pivots(exact_matrix(M))
    kernels = _kernels([M])
    if not all(isinstance(k, Symbol) for k in kernels):
        return None
    if not kernels:
        return []
    lift = _PolynomialLift(kernels)
    scaled, _ = _scaled(lift, M, False)
    _, _, _, values = scaled.elimination()
    return [lift.expr(v) for v in values]


def _nullspace_vectors(lift: _Lift[T], reduced: DomainMatrix[T], den: T, pivots: Sequence[int], ncols: int) -> list[ExprMatrix]:
    basis: list[ExprMatrix] = []
    for free in range(ncols):
        if free in pivots:
            continue
        vector: list[Expr] = [Integer(0)] * ncols
        vector[free] = Integer(1)
        for i, column in enumerate(pivots):
            vector[column] = lift.ratio(lift.domain.neg(reduced.rows[i][free]), den)
        basis.append(ExprMatrix.column(vector))
    return basis


def _nullspace(lift: _Lift[T], M: ExprMatrix) -> list[ExprMatrix]:
    scaled, _ = _scaled(lift, M, False)
    reduced, den, pivots, values = scaled.elimination()
    _certify(lift, values)
    return _nullspace_vectors(lift, reduced, den, pivots, M.cols)


class LinearSolution:
    """The solutions of ``A X = B``: ``particular`` (the free unknowns
    zero) plus any combination of the vectors of ``nullspace``."""

    __slots__ = ('particular', 'nullspace')

    def __init__(self, particular: ExprMatrix, nullspace: Sequence[ExprMatrix]) -> None:
        self.particular: Final[ExprMatrix] = particular
        self.nullspace: Final[tuple[ExprMatrix, ...]] = tuple(nullspace)

    @property
    def is_unique(self) -> bool:
        return not self.nullspace

    def __repr__(self) -> str:
        return 'LinearSolution(%r, %r)' % (self.particular, list(self.nullspace))


def _linear_solve(lift: _Lift[T], A: ExprMatrix, B: ExprMatrix) -> Optional[LinearSolution]:
    augmented = A
    for j in range(B.cols):
        augmented = augmented.col_insert(augmented.cols, ExprMatrix.column([B[i, j] for i in range(B.rows)]))
    scaled, _ = _scaled(lift, augmented, False)
    reduced, den, pivots, values = scaled.elimination()
    _certify(lift, values)
    if any(column >= A.cols for column in pivots):
        return None
    zero: Expr = Integer(0)
    solution = [[zero] * B.cols for _ in range(A.cols)]
    for i, column in enumerate(pivots):
        solution[column] = [lift.ratio(a, den) for a in reduced.rows[i][A.cols:]]
    particular = ExprMatrix(A.cols, B.cols, [e for line in solution for e in line])
    return LinearSolution(particular, _nullspace_vectors(lift, reduced, den, pivots, A.cols))



# ---------------------------------------------------------------------
# entries with the imaginary unit and square roots of rational numbers:
# the field K(parameters)(i, sqrt(p1), ...) for the primes involved

_Fraction = SparseFracElement[int]
_Radical = dict[int, _Fraction]


def _radicand(e: Expr) -> Optional[Fraction]:
    """``r`` when ``e`` is ``sqrt(r)`` for a positive rational ``r``."""
    if isinstance(e, Pow) and isinstance(e.base, Rational) and e.exp == Rational(1, 2) and e.base.p > 0:
        return e.base.as_fraction()
    return None


def _is_radical(e: Expr) -> bool:
    return isinstance(e, ImaginaryUnit) or _radicand(e) is not None


def _root(e: Expr) -> Optional[tuple[Fraction, Fraction]]:
    """``(r, q)`` when ``e`` is ``r**q`` for a positive rational ``r`` and
    a rational ``q`` which is not an integer (the real positive root)."""
    if isinstance(e, Pow) and isinstance(e.base, Rational) and e.base.p > 0 and isinstance(e.exp, Rational) \
            and e.exp.q != 1:
        return e.base.as_fraction(), e.exp.as_fraction()
    return None


def _is_root(e: Expr) -> bool:
    return isinstance(e, ImaginaryUnit) or _root(e) is not None


def _prime_exponents(r: Fraction, q: Fraction) -> list[tuple[int, Fraction]]:
    """``r**q`` as the product of the ``p**e`` for the primes ``p``."""
    exponents: dict[int, Fraction] = {}
    for prime, k in factorint(r.numerator).items():
        exponents[prime] = exponents.get(prime, Fraction(0)) + k*q
    for prime, k in factorint(r.denominator).items():
        exponents[prime] = exponents.get(prime, Fraction(0)) - k*q
    return sorted(exponents.items())


def _squarefree(r: Fraction) -> tuple[Fraction, list[int]]:
    """``(c, primes)`` with ``sqrt(r) = c * sqrt(product of the
    primes)``."""
    # sqrt(p/q) = sqrt(p*q)/q
    outside = Fraction(1, r.denominator)
    primes: list[int] = []
    for prime, exponent in sorted(factorint(r.numerator*r.denominator).items()):
        outside *= prime**(exponent//2)
        if exponent % 2:
            primes.append(prime)
    return outside, primes


class _ComplexLift:
    """The entries as elements of ``K(i, sqrt(p1), ..., sqrt(pk))`` with
    ``K`` the field of rational functions in the symbols, or more
    generally of ``K(i, p1**(1/n1), ...)`` with real positive roots of
    primes: exact arithmetic, where a nonzero element is a nonzero
    quantity."""

    def __init__(self, parameters: Sequence[Expr], radicals: Sequence[Expr]) -> None:
        # a fraction field needs a variable: a spare one for matrices of numbers
        self.lift: Final[_PolynomialLift] = _PolynomialLift(list(parameters) if parameters else [Symbol('_spare')])
        self.ground: Final[SparseFractionField[int]] = SparseFractionField(self.lift.ring)
        # the index of the root of each prime: the lcm of the denominators of its exponents (2 for I)
        indices: dict[int, int] = {}
        for kernel in radicals:
            root = _root(kernel)
            if root is None:
                indices[-1] = 2
                continue
            for prime, exponent in _prime_exponents(*root):
                if exponent.denominator > 1:
                    known = indices.get(prime, 1)
                    indices[prime] = known*exponent.denominator//gcd(known, exponent.denominator)
        ordered = sorted(indices)
        #: the index of the root of each radicand
        self.indices: Final[dict[int, int]] = indices
        self.field: Final[MultiquadraticField[_Fraction]] = MultiquadraticField(self.ground, ordered,
                                                                                 [indices[d] for d in ordered])
        self.position: Final[dict[int, int]] = {d: i for i, d in enumerate(ordered)}

    def _rational(self, c: Fraction) -> _Radical:
        return self.field.from_ground(self.ground.new(self.lift.ring.from_int(c.numerator),
                                                      self.lift.ring.from_int(c.denominator)))

    def element(self, e: Expr) -> _Radical:
        F = self.field
        if isinstance(e, ImaginaryUnit):
            return F.generator(self.position[-1])
        root = _root(e)
        if root is not None and (not F.quadratic or _radicand(e) is None):
            # p**(m/n) = p**k * (p**(1/n))**j with m = k*n + j
            outside = Fraction(1)
            value = F.one
            for prime, exponent in _prime_exponents(*root):
                index = self.indices.get(prime, 1)
                k, j = divmod(exponent.numerator*(index//exponent.denominator), index)
                outside *= Fraction(prime)**k
                if j:
                    value = F.mul(value, F.pow(F.generator(self.position[prime]), j))
            return F.mul(self._rational(outside), value)
        r = _radicand(e)
        if r is not None:
            outside, primes = _squarefree(r)
            value = F.from_ground(self.ground.new(self.lift.ring.from_int(outside.numerator),
                                                  self.lift.ring.from_int(outside.denominator)))
            for prime in primes:
                value = F.mul(value, F.generator(self.position[prime]))
            return value
        if isinstance(e, Rational) or isinstance(e, Symbol):
            n, d = self.lift.fraction(e)
            return F.from_ground(self.ground.new(n, d))
        if isinstance(e, Add):
            total = F.zero
            for a in e.args:
                if not isinstance(a, Expr):
                    raise TypeError('%s is not an expression' % (a,))
                total = F.add(total, self.element(a))
            return total
        if isinstance(e, Mul):
            product = F.one
            for a in e.args:
                if not isinstance(a, Expr):
                    raise TypeError('%s is not an expression' % (a,))
                product = F.mul(product, self.element(a))
            return product
        if isinstance(e, Pow) and isinstance(e.exp, Integer):
            return F.pow(self.element(e.base), e.exp.p)
        raise ValueError('%s is not a rational function of symbols, I and roots of positive rationals' % (e,))

    def expr(self, a: _Radical) -> Expr:
        terms: list[Expr] = []
        F = self.field
        if not F.quadratic:
            for key in sorted(a):
                parts = [self.lift.ratio(a[key].numer, a[key].denom)]
                for d, e, n in zip(F.radicands, F.digits(key), F.indices):
                    if e and d == -1:
                        parts.append(I)
                    elif e:
                        parts.append(pow(Integer(d), Rational(e, n)))
                terms.append(mul(*parts))
            return add(*terms) if terms else Integer(0)
        for mask in sorted(a):
            coefficient = self.lift.ratio(a[mask].numer, a[mask].denom)
            factors: list[Expr] = [coefficient]
            product = 1
            for d, i in self.position.items():
                if mask >> i & 1:
                    if d == -1:
                        factors.append(I)
                    else:
                        product *= d
            if product != 1:
                factors.append(sqrt(Integer(product)))
            terms.append(mul(*factors))
        return add(*terms) if terms else Integer(0)

    def matrix(self, M: ExprMatrix) -> DomainMatrix[_Radical]:
        return DomainMatrix([[self.element(e) for e in M.row(i)] for i in range(M.rows)], self.field, M.cols)

    def expr_matrix(self, D: DomainMatrix[_Radical]) -> ExprMatrix:
        return ExprMatrix(D.nrows, D.ncols, [self.expr(a) for row in D.rows for a in row])

    def nullspace(self, D: DomainMatrix[_Radical], pivots: Sequence[int], ncols: int) -> list[ExprMatrix]:
        """From a reduced row echelon form."""
        F = self.field
        basis: list[ExprMatrix] = []
        for free in range(ncols):
            if free in pivots:
                continue
            vector: list[Expr] = [Integer(0)] * ncols
            vector[free] = Integer(1)
            for i, column in enumerate(pivots):
                vector[column] = self.expr(F.neg(D.rows[i][free]))
            basis.append(ExprMatrix.column(vector))
        return basis


def _complex_lift(kernels: Sequence[Expr]) -> Optional[_ComplexLift]:
    """The exact arithmetic with radicals when the kernels are symbols,
    ``I`` and square roots of positive rationals."""
    radicals = [k for k in kernels if _is_root(k)]
    if not radicals:
        return None
    parameters = [k for k in kernels if not _is_root(k)]
    if not all(isinstance(k, Symbol) for k in parameters):
        return None
    return _ComplexLift(parameters, radicals)


# ---------------------------------------------------------------------
# the public functions

def float_precision(matrices: Sequence[ExprMatrix]) -> Optional[int]:
    """The largest precision, in decimal digits, of the floats in the
    entries of the matrices, or ``None`` when there is none.

    >>> from sympy_extras.core import Float
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import float_precision
    >>> float_precision([ExprMatrix.from_rows([[1, Float(0.5)]])]), float_precision([ExprMatrix.eye(2)]) is None
    (15, True)
    """
    digits: Optional[int] = None
    for M in matrices:
        for e in M.entries:
            for atom in e.atoms(Float):
                if isinstance(atom, Float) and (digits is None or atom.dps > digits):
                    digits = atom.dps
    return digits


def exact_matrix(M: ExprMatrix) -> ExprMatrix:
    """The matrix with every float replaced by the rational number it
    stores.

    >>> from sympy_extras.core import Float
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import exact_matrix
    >>> exact_matrix(ExprMatrix.from_rows([[Float(0.5), Float(0.1)]]))
    ExprMatrix([[1/2, 3602879701896397/36028797018963968]])
    """
    rule: dict[Basic, Basic] = {}
    for e in M.entries:
        for atom in e.atoms(Float):
            if isinstance(atom, Float):
                rule[atom] = number_from_fraction(atom.as_fraction())
    return M.xreplace(rule) if rule else M


def approximate(e: Expr, digits: int) -> Expr:
    """The expression with its numbers as floats of ``digits`` decimal
    digits (an exact zero stays ``0``): the form of the results for a
    matrix with floats.

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.matrices.linalg import approximate
    >>> approximate(Rational(1, 3)*Symbol('x') + 2, 15)
    0.333333333333333*x + 2.0
    """
    return e.evalf(digits)


def approximate_matrix(M: ExprMatrix, digits: int) -> ExprMatrix:
    """:func:`approximate` on every entry."""
    return M.applyfunc(lambda e: approximate(e, digits))


def normal(e: Expr) -> Expr:
    """The expression as a quotient of two expanded polynomials in its
    kernels, in lowest terms (the form in which the functions of this
    module return their results). Relations between kernels which are
    not symbols are not used.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import cos
    >>> from sympy_extras.matrices.linalg import normal
    >>> x, t = Symbol('x'), Symbol('t')
    >>> normal(1/(x - 1) - 1/(x + 1)), normal((cos(t)**2 - 1)/(cos(t) + 1) + x/2)
    (2/(x**2 - 1), x/2 + cos(t) - 1)
    """
    found: dict[Expr, int] = {}
    _collect_kernels(e, found)
    if not found:
        integers = _IntegerLift()
        return integers.ratio(*integers.fraction(e))
    lift = _PolynomialLift(list(found))
    return lift.ratio(*lift.fraction(e))


def det(M: ExprMatrix) -> Expr:
    """The determinant, expanded and in lowest terms (Bareiss'
    fraction-free elimination).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import det
    >>> x, y = Symbol('x'), Symbol('y')
    >>> det(ExprMatrix.from_rows([[x, 1, 0], [1, x, 1], [0, 1, x]])), det(ExprMatrix.from_rows([[1/x, y], [1, x]]))
    (x**3 - 2*x, 1 - y)
    """
    digits = float_precision([M])
    if digits is not None:
        return approximate(det(exact_matrix(M)), digits)
    _square(M)
    kernels = _kernels([M])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        return gaussian.expr(gaussian.matrix(M).det())
    return _det(_PolynomialLift(kernels), M) if kernels else _det(_IntegerLift(), M)


def charpoly_coefficients(M: ExprMatrix) -> list[Expr]:
    r"""The coefficients of $\det(\lambda I - M)$, highest degree first
    (Berkowitz' division-free algorithm)."""
    digits = float_precision([M])
    if digits is not None:
        return [approximate(c, digits) for c in charpoly_coefficients(exact_matrix(M))]
    _square(M)
    kernels = _kernels([M])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        return [gaussian.expr(c) for c in gaussian.matrix(M).charpoly()]
    return _charpoly(_PolynomialLift(kernels), M) if kernels else _charpoly(_IntegerLift(), M)


def charpoly(M: ExprMatrix, x: Expr) -> Expr:
    r"""The characteristic polynomial $\det(x I - M)$.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import charpoly
    >>> x = Symbol('x')
    >>> charpoly(ExprMatrix.from_rows([[2, 1], [1, 2]]), x)
    x**2 - 4*x + 3
    """
    coefficients = charpoly_coefficients(M)
    n = len(coefficients) - 1
    return add(*[mul(c, pow(x, Integer(n - k))) for k, c in enumerate(coefficients)])


def adjugate(M: ExprMatrix) -> ExprMatrix:
    """The adjugate: ``M * adjugate(M) = det(M) * I`` (singular matrices
    included).

    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import adjugate
    >>> adjugate(ExprMatrix.from_rows([[1, 2], [2, 4]]))
    ExprMatrix([[4, -2], [-2, 1]])
    """
    digits = float_precision([M])
    if digits is not None:
        return approximate_matrix(adjugate(exact_matrix(M)), digits)
    _square(M)
    kernels = _kernels([M])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        return gaussian.expr_matrix(gaussian.matrix(M).adjugate())
    return _adjugate(_PolynomialLift(kernels), M) if kernels else _adjugate(_IntegerLift(), M)


def inverse(M: ExprMatrix) -> ExprMatrix:
    """The inverse; ``ValueError`` for a singular matrix.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import inverse
    >>> x = Symbol('x')
    >>> inverse(ExprMatrix.from_rows([[1, x], [0, 1]])), inverse(ExprMatrix.from_rows([[2, 1], [1, 1]]))
    (ExprMatrix([[1, -x], [0, 1]]), ExprMatrix([[1, -1], [-1, 2]]))
    """
    digits = float_precision([M])
    if digits is not None:
        return approximate_matrix(inverse(exact_matrix(M)), digits)
    _square(M)
    kernels = _kernels([M])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        return gaussian.expr_matrix(gaussian.matrix(M).inv())
    if not kernels:
        return _inverse(_IntegerLift(), M)
    try:
        return _inverse(_PolynomialLift(kernels), M)
    except _ProvedZero as error:
        # a pivot is zero by a relation between the kernels (sympy/sympy#32190 MS8): the rank over the field of
        # the structure theorem, then the adjugate over the determinant, which hold whatever the relations
        n = M.rows
        if len(_echelon_or_raise(M, error).columns) < n:
            raise ValueError('the matrix is singular') from None
        determinant = det(M)
        adjugated = adjugate(M)
        return ExprMatrix(n, n, [_settled(normal(e / determinant)) for e in adjugated.entries])


def rank(M: ExprMatrix) -> int:
    """The rank (for generic values of the symbols).

    :func:`~sympy_extras.matrices.parametric.parametric_cases` gives the
    cases of their other values.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import rank
    >>> x = Symbol('x')
    >>> rank(ExprMatrix.from_rows([[x, x**2], [1, x]])), rank(ExprMatrix.from_rows([[x, 1], [1, x]]))
    (1, 2)
    """
    if float_precision([M]) is not None:
        return rank(exact_matrix(M))
    kernels = _kernels([M])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        return gaussian.matrix(M).rank()
    if not kernels:
        return _rank(_IntegerLift(), M)
    try:
        return _rank(_PolynomialLift(kernels), M)
    except _ProvedZero as error:
        return len(_echelon_or_raise(M, error).columns)


def rref(M: ExprMatrix) -> tuple[ExprMatrix, tuple[int, ...]]:
    """The reduced row echelon form and the pivot columns.

    For generic values of the symbols;
    :func:`~sympy_extras.matrices.parametric.parametric_cases` gives the
    cases of the others.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import rref
    >>> x = Symbol('x')
    >>> rref(ExprMatrix.from_rows([[1, x, 2], [x, 1, 3]]))
    (ExprMatrix([[1, 0, (3*x - 2)/(x**2 - 1)], [0, 1, (2*x - 3)/(x**2 - 1)]]), (0, 1))
    """
    digits = float_precision([M])
    if digits is not None:
        exact, pivots = rref(exact_matrix(M))
        return approximate_matrix(exact, digits), pivots
    kernels = _kernels([M])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        echelon, columns = gaussian.matrix(M).rref()
        return gaussian.expr_matrix(echelon), tuple(columns)
    if not kernels:
        return _rref(_IntegerLift(), M)
    try:
        return _rref(_PolynomialLift(kernels), M)
    except _ProvedZero as error:
        found = _echelon_or_raise(M, error)
        reduced = _reduced_rows(M, found)
        rows = reduced + [[Integer(0)] * M.cols for _ in range(M.rows - len(reduced))]
        return ExprMatrix(M.rows, M.cols, [e for line in rows for e in line]), found.columns


def nullspace(M: ExprMatrix) -> list[ExprMatrix]:
    """A basis of the null space: one column vector for each column
    without pivot, with one at that coordinate.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import nullspace
    >>> x = Symbol('x')
    >>> nullspace(ExprMatrix.from_rows([[1, x, 0], [0, 1, x]]))
    [ExprMatrix([[x**2], [-x], [1]])]
    """
    digits = float_precision([M])
    if digits is not None:
        return [approximate_matrix(v, digits) for v in nullspace(exact_matrix(M))]
    kernels = _kernels([M])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        echelon, columns = gaussian.matrix(M).rref()
        return gaussian.nullspace(echelon, columns, M.cols)
    if not kernels:
        return _nullspace(_IntegerLift(), M)
    try:
        return _nullspace(_PolynomialLift(kernels), M)
    except _ProvedZero as error:
        pivots = _echelon_or_raise(M, error)
        return _nullspace_of_reduced(_reduced_rows(M, pivots), pivots.columns, M.cols)


def linear_solve(A: ExprMatrix, B: ExprMatrix) -> Optional[LinearSolution]:
    """The solutions of ``A X = B`` (any shape, one system per column of
    ``B``), or ``None`` when there is none.

    For generic values of the symbols;
    :func:`~sympy_extras.matrices.parametric.parametric_cases` gives the
    cases of the others.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import linear_solve
    >>> a = Symbol('a')
    >>> linear_solve(ExprMatrix.from_rows([[2, 1], [1, 3]]), ExprMatrix.column([3, 5]))
    LinearSolution(ExprMatrix([[4/5], [7/5]]), [])
    >>> linear_solve(ExprMatrix.from_rows([[1, 1, 1], [1, 2, a]]), ExprMatrix.column([1, 2]))
    LinearSolution(ExprMatrix([[0], [1], [0]]), [ExprMatrix([[a - 2], [1 - a], [1]])])
    >>> linear_solve(ExprMatrix.from_rows([[1, 1], [1, 1]]), ExprMatrix.column([1, 2])) is None
    True
    """
    digits = float_precision([A, B])
    if digits is not None:
        exact = linear_solve(exact_matrix(A), exact_matrix(B))
        if exact is None:
            return None
        return LinearSolution(approximate_matrix(exact.particular, digits),
                              [approximate_matrix(v, digits) for v in exact.nullspace])
    if A.rows != B.rows:
        raise ValueError('%d equations and %d right-hand sides' % (A.rows, B.rows))
    kernels = _kernels([A, B])
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        echelon, columns = gaussian.matrix(A).hstack(gaussian.matrix(B)).rref()
        if any(column >= A.cols for column in columns):
            return None
        zero: Expr = Integer(0)
        solution = [[zero] * B.cols for _ in range(A.cols)]
        for i, column in enumerate(columns):
            solution[column] = [gaussian.expr(a) for a in echelon.rows[i][A.cols:]]
        particular = ExprMatrix(A.cols, B.cols, [e for line in solution for e in line])
        return LinearSolution(particular, gaussian.nullspace(echelon, columns, A.cols))
    if not kernels:
        return _linear_solve(_IntegerLift(), A, B)
    try:
        return _linear_solve(_PolynomialLift(kernels), A, B)
    except _ProvedZero as error:
        # the augmented matrix over the field of the structure theorem (sympy/sympy#32190 MS8)
        augmented = ExprMatrix(A.rows, A.cols + B.cols, [e for i in range(A.rows) for e in A.row(i) + B.row(i)])
        pivots = _echelon_or_raise(augmented, error)
        if any(column >= A.cols for column in pivots.columns):
            return None
        reduced = _reduced_rows(augmented, pivots)
        rows: list[list[Expr]] = [[Integer(0)] * B.cols for _ in range(A.cols)]
        for i, column in enumerate(pivots.columns):
            rows[column] = reduced[i][A.cols:]
        particular = ExprMatrix(A.cols, B.cols, [e for line in rows for e in line])
        return LinearSolution(particular, _nullspace_of_reduced([line[:A.cols] for line in reduced], pivots.columns,
                                                                A.cols))


def conjugate_transpose(M: ExprMatrix) -> ExprMatrix:
    """The conjugate transpose, the symbols being real: the transpose,
    for a matrix without ``I``.

    >>> from sympy_extras.core import I
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import conjugate_transpose
    >>> conjugate_transpose(ExprMatrix.from_rows([[1, 2 + I], [3*I, 4]]))
    ExprMatrix([[1, -3*I], [2 - I, 4]])
    """
    transposed = M.transpose()
    if not transposed.has(ImaginaryUnit):
        return transposed
    return transposed.xreplace({I: -I}).applyfunc(normal)


def _parameters(M: ExprMatrix, others: Sequence[Expr]) -> list[Symbol]:
    """The symbols of the entries of ``M`` which are not in ``others``
    (the variable of the exponential, the exponent of the power)."""
    excluded: set[Symbol] = set()
    for e in others:
        excluded |= {s for s in e.free_symbols if isinstance(s, Symbol)}
    found: set[Symbol] = set()
    for e in M.entries:
        found |= {s for s in e.free_symbols if isinstance(s, Symbol) and s not in excluded}
    return sorted(found, key=lambda s: s.name)


def _with_parameter_cases(M: ExprMatrix, result: ExprMatrix, others: Sequence[Expr],
                          compute: Callable[[ExprMatrix], ExprMatrix], continuous: bool = True) -> ExprMatrix:
    """``result``, the generic value of a function of ``M``, with a case
    for each isolated value of the parameters of ``M`` at which one of its
    entries is undefined: the components of a function of a matrix divide
    by the differences of the eigenvalues, which vanish where two of them
    meet (``exp(t*M)`` for ``M = [[a, 1], [0, 0]]`` has the entry
    ``(exp(a*t) - 1)/a``, ``t`` at ``a = 0``). The value at such a point
    is ``compute`` of the matrix there, so that it gets the cases of the
    parameters left in turn
    (:func:`sympy_extras._special_values.with_special_values`).

    When the function is ``continuous`` in the parameters (the functions
    of a matrix), an entry which is defined at the point is the value
    there. Otherwise (the pseudoinverse, whose generic form assumes the
    generic rank) every entry gets the case of each point where one of
    them is undefined: an entry may be defined there and still not be the
    value."""
    parameters = _parameters(M, others)
    if not parameters:
        return result
    # (imported here: the special values import much of the package, the
    # integrals, the sums and the solvers, which the matrices must not load)
    from sympy_extras._special_values import Point, shared_zeros, undefined_at, with_special_values
    from sympy_extras.assumptions.ask import Assumptions
    computed: dict[tuple[tuple[Symbol, Expr], ...], ExprMatrix] = {}

    def at(point: Point) -> ExprMatrix:
        key = tuple(sorted(point.items(), key=lambda item: item[0].name))
        if key not in computed:
            rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
            computed[key] = compute(M.xreplace(rule))
        return computed[key]

    denominators = [e.as_numer_denom()[1] for e in result.entries]

    def degenerate(e: Expr) -> list[Expr]:
        return [d for d in denominators if d.free_symbols]

    entries: list[Expr] = []
    # (the entries have the same denominators: their zeros are found once)
    with shared_zeros():
        for index, e in enumerate(result.entries):
            def entry(point: Point, assumptions: Assumptions, index: int = index, generic: Expr = e) -> Optional[Expr]:
                value = at(point).entries[index]
                if not continuous and not undefined_at(generic, point):
                    rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
                    if normal(generic.xreplace(rule) - value) == 0:
                        # (no case: the generic entry is the value there)
                        return None
                return value
            # (the pseudoinverse takes the symbols to be real: no complex points for it)
            entries.append(with_special_values(e, parameters, None, entry, degenerate=None if continuous else degenerate,
                                               complex_points=None if continuous else False))
    return ExprMatrix(result.rows, result.cols, entries)


def pseudoinverse(M: ExprMatrix) -> ExprMatrix:
    r"""The Moore–Penrose pseudoinverse (symbols taken to be real), by a
    full rank factorisation [3]_: with $B$
    the pivot columns of $M$ and $C$ the nonzero rows of its reduced row
    echelon form, $M = B C$ and

    .. math:: M^+ = C^* (C C^*)^{-1} (B^* B)^{-1} B^*,

    the star being the conjugate transpose (the transpose, for a matrix
    without ``I``).

    ``pseudoinverse(M) * b`` is the least squares solution of ``M x = b``
    of least norm.

    With symbols the factorisation is that of the generic rank. The
    pseudoinverse is not continuous where the rank drops, and the generic
    form is undefined there: each isolated value of the symbols at which
    an entry is undefined gets a ``Piecewise`` case, the pseudoinverse of
    the matrix at that value (in every entry which it changes).

    >>> from sympy_extras.core import Symbol
    >>> a = Symbol('a')
    >>> pseudoinverse(ExprMatrix.from_rows([[1, 0], [0, a]]))
    ExprMatrix([[1, 0], [0, Piecewise((0, Eq(a, 0)), (1/a, True))]])

    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.linalg import pseudoinverse
    >>> pseudoinverse(ExprMatrix.from_rows([[1, 1], [1, 1]])), pseudoinverse(ExprMatrix.from_rows([[1, 0], [0, 1], [1, 1]]))
    (ExprMatrix([[1/4, 1/4], [1/4, 1/4]]), ExprMatrix([[2/3, -1/3, 1/3], [-1/3, 2/3, 1/3]]))
    >>> from sympy_extras.core import I
    >>> pseudoinverse(ExprMatrix.from_rows([[1], [2*I]]))
    ExprMatrix([[1/5, -2*I/5]])

    .. [3] A. Ben-Israel, T. N. E. Greville, *Generalized Inverses: Theory
           and Applications*, 2nd ed., Springer, 2003, Chapter 1, Section
           7 (full rank factorisation).
    """
    digits = float_precision([M])
    if digits is not None:
        return approximate_matrix(pseudoinverse(exact_matrix(M)), digits)
    reduced, pivots = rref(M)
    r = len(pivots)
    if r == 0:
        return ExprMatrix.zeros(M.cols, M.rows)
    B = ExprMatrix(M.rows, r, [M[i, j] for i in range(M.rows) for j in pivots])
    C = ExprMatrix(r, M.cols, [reduced[i, j] for i in range(r) for j in range(M.cols)])
    Bt, Ct = conjugate_transpose(B), conjugate_transpose(C)
    product = Ct * inverse(C * Ct) * inverse(Bt * B) * Bt
    # the generic rank: where it drops, the pseudoinverse of the matrix at that value
    return _with_parameter_cases(M, product.applyfunc(normal), [], pseudoinverse, continuous=False)
