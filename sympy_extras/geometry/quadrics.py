r"""Conics and quadric surfaces from their equations: the affine type,
the centre, the axes and the canonical equation.

A polynomial of degree two in $x_1, \dots, x_n$ ($n = 2$ or $3$) is
$\tilde x^T M \tilde x$ with $\tilde x = (x_1, \dots, x_n, 1)$ and a
symmetric matrix $M = \begin{pmatrix} A & b \\ b^T & c \end{pmatrix}$,
$A$ the matrix of the quadratic part. The ranks and the signatures of
$A$ and $M$ do not change under affine changes of coordinates and
determine the affine type of the zero set [1]_ [2]_: an ellipse has
$\operatorname{rank} M = 3$ and $A$ definite with $M$ indefinite, a
hyperbola $A$ indefinite, a parabola $\operatorname{rank} A = 1$; the
degenerate cases (pairs of lines, a point, the empty set) have
$\operatorname{rank} M < 3$ or $M$ definite. The table for surfaces
(ellipsoids, the two hyperboloids, the two paraboloids, cones, cylinders,
pairs of planes) is read in the same way.

The signatures are computed without eigenvalues, so that the type is
decided exactly for rational coefficients and for symbols whose signs
are declared: by Descartes' rule of signs on the coefficients of the
characteristic polynomial, exact for a real symmetric matrix, whose
eigenvalues are all real (the coefficients are sums of principal minors,
invariants under rotations, which keep simple signs where the pivots of
an elimination do not); for $M$ of a central conic or quadric from that
of $A$ and the sign of $\det M / \det A$ (the constant of the equation
centred); when the product of the nonzero eigenvalues has a known sign
over the connected set of values of the parameters, at a sample point
(no eigenvalue changes its sign there); and otherwise by Sylvester's law
of inertia (:func:`sympy_extras.matrices.decompositions.inertia`).
``ValueError`` when none decides, the type then depending on the values
of the parameters.

For a central conic ($\det A \ne 0$) the centre solves $A x_0 = -b$ and
in the coordinates of the principal axes the equation is $\lambda_1 X^2 +
\lambda_2 Y^2 + \det M / \det A = 0$ with $\lambda_i$ the eigenvalues of
$A$, from which the semi-axes and the eccentricity follow; a parabola
has the parameter $p = \sqrt{-\det M / (\operatorname{tr} A)^3}$
(canonical equation $Y^2 = 2 p X$) [2]_.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.geometry.quadrics import classify_conic, classify_quadric
>>> x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
>>> c = classify_conic(5*x**2 + 4*x*y + 8*y**2 - 36, x, y)
>>> c.kind, c.center, c.semi_axes, c.eccentricity
('ellipse', (0, 0), (3, 2), sqrt(5)/3)
>>> classify_conic(x*y - 1, x, y).kind, classify_conic(x**2 - 2*x*y + y**2 - x, x, y).kind
('hyperbola', 'parabola')
>>> classify_conic(x**2 - y**2, x, y).kind, classify_conic(x**2 + y**2 + 1, x, y).kind
('two intersecting lines', 'empty set')
>>> classify_quadric(x**2 + y**2 - z**2 - 1, x, y, z).kind, classify_quadric(x*y - z, x, y, z).kind
('hyperboloid of one sheet', 'hyperbolic paraboloid')

References
==========

.. [1] M. Berger, *Geometry II*, Springer, 1987, Chapters 14 and 15
       (affine classification of quadrics by rank and signature).
.. [2] G. A. Korn, T. M. Korn, *Mathematical Handbook for Scientists and
       Engineers*, 2nd ed., McGraw-Hill, 1968, Sections 2.4 (conics:
       invariants, canonical forms) and 3.5 (quadric surfaces).
"""
from __future__ import annotations

from itertools import product
from typing import Final, Optional, Sequence

from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.matrices.decompositions import inertia
from sympy_extras.matrices.linalg import charpoly_coefficients, det, linear_solve, normal

__all__ = ['Conic', 'Quadric', 'quadric_matrices', 'classify_conic', 'classify_quadric']


def quadric_matrices(equation: ExprLike, variables: Sequence[Symbol]) -> tuple[ExprMatrix, ExprMatrix]:
    """``(A, M)``: the symmetric matrices of the quadratic part and of
    the whole polynomial of degree at most two in ``variables``.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.geometry.quadrics import quadric_matrices
    >>> x, y = Symbol('x'), Symbol('y')
    >>> quadric_matrices(x**2 + 4*x*y + 6*y - 1, [x, y])
    (ExprMatrix([[1, 2], [2, 0]]), ExprMatrix([[1, 2, 0], [2, 0, 3], [0, 3, -1]]))
    """
    polynomial = expand(to_expr(equation))
    n = len(variables)
    half: Expr = Rational(1, 2)
    zero_point = {v: Integer(0) for v in variables}

    def at_origin(e: Expr) -> Expr:
        for v, value in zero_point.items():
            e = e.subs(v, value)
        return e

    first = [polynomial.diff(v) for v in variables]
    A = [[normal(first[i].diff(variables[j])*half) for j in range(n)] for i in range(n)]
    b = [normal(at_origin(first[i])*half) for i in range(n)]
    c = normal(at_origin(polynomial))
    if any(e.free_symbols & set(variables) for row in A for e in row):
        raise ValueError('%s is not a polynomial of degree at most two in %s' % (equation, list(variables)))
    rebuilt: Expr = c
    for i in range(n):
        rebuilt = rebuilt + 2*b[i]*variables[i]
        for j in range(n):
            rebuilt = rebuilt + A[i][j]*variables[i]*variables[j]
    if normal(rebuilt - polynomial) != 0:
        raise ValueError('%s is not a polynomial of degree at most two in %s' % (equation, list(variables)))
    rows = [A[i] + [b[i]] for i in range(n)] + [b + [c]]
    return ExprMatrix.from_rows(A), ExprMatrix.from_rows(rows)


def _sign(e: Expr) -> Optional[int]:
    """The sign of ``e`` (``-1``, ``0``, ``1``) when the core decides it,
    ``None`` otherwise."""
    value = normal(e)
    if value == 0:
        return 0
    if value.is_positive is True:
        return 1
    if value.is_negative is True:
        return -1
    return None


def _charpoly_inertia(M: ExprMatrix) -> Optional[tuple[int, int, int]]:
    """The inertia of the real symmetric matrix ``M`` (its parameters
    real) from the signs of the coefficients of its characteristic
    polynomial, ``None`` when they do not decide it.

    The roots of the characteristic polynomial of a real symmetric matrix
    are all real, and for such a polynomial Descartes' rule of signs is
    exact: the number of positive roots is the number of sign changes of
    its coefficients (zeros skipped), the number of negative ones that of
    ``p(-x)``, and the multiplicity of the root 0 the number of trailing
    zero coefficients. A coefficient whose sign is not known takes every
    sign (and 0): the inertia is the one which all the sign patterns of a
    polynomial with real roots give (``x**2 - (a - b)*x - a*b`` has one
    positive and one negative root whatever the sign of ``a - b``). The
    coefficients are the sums of the principal
    minors, invariants which simplify where the entries of a pivoted
    elimination (:func:`~sympy_extras.matrices.decompositions.inertia`)
    do not (a rotated conic with parameters).
    """
    if any(s.is_real is not True for e in M.entries for s in e.free_symbols):
        return None             # a complex parameter: the matrix need not have real eigenvalues
    try:
        coefficients = charpoly_coefficients(M)
    except (NotImplementedError, ValueError, TypeError):
        return None
    known = [_sign(c) for c in coefficients]
    unknown = [k for k, sign in enumerate(known) if sign is None]
    if len(unknown) > 4:
        return None
    n = len(known) - 1

    def changes(sequence: Sequence[int]) -> int:
        nonzero = [s for s in sequence if s]
        return sum(1 for u, v in zip(nonzero, nonzero[1:]) if u != v)

    found: Optional[tuple[int, int, int]] = None
    for choice in product((-1, 0, 1), repeat=len(unknown)):
        signs = [0 if sign is None else sign for sign in known]
        for k, sign in zip(unknown, choice):
            signs[k] = sign
        zero = 0
        while zero < n and signs[n - zero] == 0:
            zero += 1
        positive = changes(signs)
        negative = changes([s if (n - k) % 2 == 0 else -s for k, s in enumerate(signs)])
        if positive + negative + zero != n:
            continue            # not the signs of a polynomial whose roots are all real
        if found is not None and found != (positive, negative, zero):
            return None
        found = (positive, negative, zero)
    return found


def _sample_value(s: Symbol) -> Optional[Expr]:
    """A value of the real symbol ``s`` in the interval which its
    assumptions allow, ``None`` when they do not allow an interval (no
    real symbol, an integer, a rational, a nonzero real)."""
    if s.is_real is not True or s.is_integer is True or s.is_rational is True or s.is_irrational is True:
        return None
    if s.is_positive is True or s.is_nonnegative is True:
        return Integer(1)
    if s.is_negative is True or s.is_nonpositive is True:
        return Integer(-1)
    if s.is_nonzero is True or s.is_zero is True:
        return None
    return Integer(0)


def _sampled_inertia(M: ExprMatrix) -> Optional[tuple[int, int, int]]:
    """The inertia of ``M`` at a sample point of its parameters, when it
    is the same at every point: ``None`` otherwise.

    The parameters range over a connected set (each over the interval of
    its assumptions) where the entries are continuous (their denominators
    have a known sign). The trailing coefficients of the characteristic
    polynomial which are identically zero give the zero eigenvalues,
    present everywhere; the last nonzero coefficient is, up to its sign,
    the product of the other eigenvalues: when its sign is known it
    vanishes nowhere, so that no eigenvalue changes its sign over the
    connected set, and the inertia there is that of any point
    (``x**2 - (a + b - c)*x ...`` of a rotated hyperboloid: two positive
    and one negative eigenvalue for all positive ``a``, ``b``, ``c``).
    """
    values: dict[Symbol, Expr] = {}
    for e in M.entries:
        for s in e.free_symbols:
            if not isinstance(s, Symbol):
                return None
            if s not in values:
                value = _sample_value(s)
                if value is None:
                    return None
                values[s] = value
        if _sign(normal(e).as_numer_denom()[1]) in (None, 0):
            return None
    if not values:
        return None
    try:
        coefficients = [normal(c) for c in charpoly_coefficients(M)]
    except (NotImplementedError, ValueError, TypeError):
        return None
    n = len(coefficients) - 1
    zero = 0
    while zero < n and coefficients[n - zero] == 0:
        zero += 1
    if _sign(coefficients[n - zero]) in (None, 0):
        return None
    point = M
    for s, value in values.items():
        point = point.subs(s, value)
    try:
        found = inertia(point)
    except ValueError:
        return None
    return found if found[2] == zero else None


def _inertia(M: ExprMatrix) -> tuple[int, int, int]:
    """The inertia of ``M``: by the characteristic polynomial, at a
    sample point of the parameters, then by a congruence (``ValueError``
    when no sign is known)."""
    found = _charpoly_inertia(M)
    if found is None:
        found = _sampled_inertia(M)
    return found if found is not None else inertia(M)


def _inertias(A: ExprMatrix, M: ExprMatrix) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """The inertias of ``A`` and of ``M``. When ``det A`` is not zero,
    ``M`` is congruent to the block diagonal matrix of ``A`` and the
    Schur complement ``det M / det A`` (the constant of the equation in
    the coordinates of the centre), whose sign completes the inertia of
    ``A``."""
    of_a = _inertia(A)
    if of_a[2] == 0:
        sign = _sign(det(M)/det(A))
        if sign is not None:
            positive, negative, _ = of_a
            return of_a, (positive + int(sign > 0), negative + int(sign < 0), int(sign == 0))
    return of_a, _inertia(M)


def _check_real(equation: ExprLike, M: ExprMatrix) -> None:
    """``ValueError`` unless every coefficient of the equation (entry of
    ``M``) is known to be real: the signatures, and the kinds read from
    them, are those of the real zero set of a real equation; the
    shortcuts by the characteristic polynomial and by the Schur
    complement would otherwise classify complex equations
    (``x**2 + y**2 + 2*I*x - 2``, whose real points are ``(0, +-sqrt(2))``,
    as a circle)."""
    for e in M.entries:
        if normal(e).is_real is not True:
            raise ValueError('the coefficient %s of %s is not known to be real' % (e, equation))


def _signatures(A: ExprMatrix, M: ExprMatrix) -> tuple[tuple[int, int], tuple[int, int]]:
    """``(rank, |positive - negative|)`` of ``A`` and of ``M``."""
    of_a, of_m = _inertias(A, M)
    return (of_a[0] + of_a[1], abs(of_a[0] - of_a[1])), (of_m[0] + of_m[1], abs(of_m[0] - of_m[1]))


class Conic:
    """A classified conic: ``kind``, the ``center`` of a central conic
    (``None`` otherwise), the ``semi_axes`` of an ellipse (major first)
    or a hyperbola (transverse first), the ``eccentricity``, the
    ``parameter`` of a parabola, and the coefficients ``canonical`` of
    the equation in principal axes ``l1*X**2 + l2*Y**2 + k = 0`` of a
    central conic."""

    __slots__ = ('kind', 'center', 'semi_axes', 'eccentricity', 'parameter', 'canonical')

    def __init__(self, kind: str, center: Optional[tuple[Expr, ...]], semi_axes: Optional[tuple[Expr, Expr]],
                 eccentricity: Optional[Expr], parameter: Optional[Expr], canonical: Optional[tuple[Expr, Expr, Expr]]) -> None:
        self.kind: Final[str] = kind
        self.center: Final[Optional[tuple[Expr, ...]]] = center
        self.semi_axes: Final[Optional[tuple[Expr, Expr]]] = semi_axes
        self.eccentricity: Final[Optional[Expr]] = eccentricity
        self.parameter: Final[Optional[Expr]] = parameter
        self.canonical: Final[Optional[tuple[Expr, Expr, Expr]]] = canonical

    def __repr__(self) -> str:
        return 'Conic(%s)' % self.kind


class Quadric:
    """A classified quadric surface: ``kind`` and the ``center`` of a
    central one (``None`` otherwise)."""

    __slots__ = ('kind', 'center')

    def __init__(self, kind: str, center: Optional[tuple[Expr, ...]]) -> None:
        self.kind: Final[str] = kind
        self.center: Final[Optional[tuple[Expr, ...]]] = center

    def __repr__(self) -> str:
        return 'Quadric(%s)' % self.kind


def _center(A: ExprMatrix, M: ExprMatrix) -> Optional[tuple[Expr, ...]]:
    n = A.rows
    if det(A) == 0:
        return None
    solution = linear_solve(A, ExprMatrix.column([-M[i, n] for i in range(n)]))
    if solution is None:
        return None
    return tuple(solution.particular[i, 0] for i in range(n))


def _conic_kind(A: ExprMatrix, M: ExprMatrix) -> str:
    (rank_a, sign_a), (rank_m, sign_m) = _signatures(A, M)
    if rank_m == 3:
        if rank_a == 2:
            if sign_a == 0:
                return 'hyperbola'
            if sign_m == 3:
                return 'empty set'
            return 'circle' if A[0, 1] == 0 and normal(A[0, 0] - A[1, 1]) == 0 else 'ellipse'
        return 'parabola'
    if rank_m == 2:
        if rank_a == 2:
            return 'point' if sign_a == 2 else 'two intersecting lines'
        if rank_a == 1:
            return 'two parallel lines' if sign_m == 0 else 'empty set'
        return 'line'
    if rank_m == 1:
        return 'double line' if rank_a == 1 else 'empty set'
    return 'plane'


def classify_conic(equation: ExprLike, x: Symbol, y: Symbol) -> Conic:
    """The conic ``equation = 0`` (a polynomial of degree at most two in
    ``x`` and ``y``): see :class:`Conic`. The kinds are ``'ellipse'``,
    ``'circle'``, ``'hyperbola'``, ``'parabola'``, ``'two intersecting
    lines'``, ``'two parallel lines'``, ``'double line'``, ``'line'``,
    ``'point'``, ``'empty set'`` and ``'plane'``. ``ValueError`` when the
    signs needed are not known (parameters without assumptions) or a
    coefficient is not known to be real.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.geometry.quadrics import classify_conic
    >>> x, y = Symbol('x'), Symbol('y')
    >>> h = classify_conic(x**2 - 4*y**2 - 2*x - 3, x, y)
    >>> h.kind, h.center, h.semi_axes, h.eccentricity
    ('hyperbola', (1, 0), (2, 1), sqrt(5)/2)
    >>> p = classify_conic(y**2 - 4*x, x, y)
    >>> p.kind, p.parameter
    ('parabola', 2)
    >>> classify_conic((x - 1)**2 + (y + 2)**2 - 9, x, y).kind
    circle
    """
    A, M = quadric_matrices(equation, [x, y])
    _check_real(equation, M)
    kind = _conic_kind(A, M)
    center = _center(A, M)
    semi_axes: Optional[tuple[Expr, Expr]] = None
    eccentricity: Optional[Expr] = None
    parameter: Optional[Expr] = None
    canonical: Optional[tuple[Expr, Expr, Expr]] = None
    if kind in ('ellipse', 'circle', 'hyperbola'):
        delta, big = det(A), det(M)
        trace = normal(A[0, 0] + A[1, 1])
        # the eigenvalues of A: (trace -+ root)/2
        root = sqrt(normal(trace**2 - 4*delta))
        first, second = normal((trace - root)/2), normal((trace + root)/2)
        constant = normal(big/delta)
        canonical = (first, second, constant)
        squares = [normal(-constant/first), normal(-constant/second)]
        # which square is the transverse (or the major) one follows from the signs, known from the
        # inertia of A and M: 'first' is the smaller eigenvalue of A; the core cannot always tell
        # the sign of the squares themselves, which contain a square root
        (positive_a, _, _), (_, negative_m, _) = _inertias(A, M)
        if kind == 'hyperbola':
            # det A < 0: the constant det M/det A is positive exactly when det M < 0, and then the
            # square -constant/first (first < 0) is the positive one
            if negative_m % 2 == 1:
                transverse, conjugate = squares[0], squares[1]
            else:
                transverse, conjugate = squares[1], squares[0]
            semi_axes = (sqrt(transverse), sqrt(normal(-conjugate)))
            eccentricity = sqrt(normal(1 - conjugate/transverse))
        else:
            # A positive definite: -constant/first is the larger square; negative definite: the smaller
            if positive_a == 2:
                larger, smaller = squares[0], squares[1]
            else:
                larger, smaller = squares[1], squares[0]
            semi_axes = (sqrt(larger), sqrt(smaller))
            eccentricity = sqrt(normal(1 - smaller/larger))
    elif kind == 'parabola':
        trace = normal(A[0, 0] + A[1, 1])
        parameter = sqrt(normal(-det(M)/trace**3))
    return Conic(kind, center, semi_axes, eccentricity, parameter, canonical)


def _quadric_kind(A: ExprMatrix, M: ExprMatrix) -> str:
    (rank_a, sign_a), (rank_m, sign_m) = _signatures(A, M)
    if rank_m == 4:
        if rank_a == 3:
            if sign_a == 3:
                return 'ellipsoid' if sign_m == 2 else 'empty set'
            return 'hyperboloid of one sheet' if sign_m == 0 else 'hyperboloid of two sheets'
        return 'elliptic paraboloid' if sign_a == 2 else 'hyperbolic paraboloid'
    if rank_m == 3:
        if rank_a == 3:
            return 'point' if sign_a == 3 else 'cone'
        if rank_a == 2:
            if sign_a == 0:
                return 'hyperbolic cylinder'
            return 'elliptic cylinder' if sign_m == 1 else 'empty set'
        return 'parabolic cylinder'
    if rank_m == 2:
        if rank_a == 2:
            return 'line' if sign_a == 2 else 'two intersecting planes'
        if rank_a == 1:
            return 'two parallel planes' if sign_m == 0 else 'empty set'
        return 'plane'
    if rank_m == 1:
        return 'double plane' if rank_a == 1 else 'empty set'
    return 'space'


def classify_quadric(equation: ExprLike, x: Symbol, y: Symbol, z: Symbol) -> Quadric:
    """The quadric surface ``equation = 0`` (a polynomial of degree at
    most two in ``x``, ``y``, ``z``): its affine type and its centre.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.geometry.quadrics import classify_quadric
    >>> x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
    >>> q = classify_quadric(x**2 + 2*y**2 + 3*z**2 - 2*x - 5, x, y, z)
    >>> q.kind, q.center
    ('ellipsoid', (1, 0, 0))
    >>> [classify_quadric(e, x, y, z).kind for e in (x**2 + y**2 - z**2, x**2 + y**2 - z, x**2 - y**2 - 1, x**2 - 1)]
    ['cone', 'elliptic paraboloid', 'hyperbolic cylinder', 'two parallel planes']
    """
    A, M = quadric_matrices(equation, [x, y, z])
    _check_real(equation, M)
    return Quadric(_quadric_kind(A, M), _center(A, M))
