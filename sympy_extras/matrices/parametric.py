r"""Matrices with parameters: the cases of the parameters.

The functions of :mod:`~sympy_extras.matrices.linalg`,
:mod:`~sympy_extras.matrices.decompositions`,
:mod:`~sympy_extras.matrices.eigen` and
:mod:`~sympy_extras.matrices.normalforms` give the *generic* answer for a
matrix with symbols: the one which holds for all values of the symbols
but those of a proper algebraic subset. ``rank([[a, 1], [1, a]])`` is
``2``, although the rank is ``1`` at ``a = 1`` and ``a = -1``.
:func:`parametric_cases` gives all of them, as a list of pairs
``(condition, answer)``, in the manner of ``solve(..., cases=True)``
(:func:`sympy_extras.solvers.parametric.parametric_cases`): the
conditions are conjunctions of equations and inequations in the
parameters, the isolated values of the parameters at which the answer
changes have a case of their own, ``Eq(a, 1)``, and the generic case,
its condition the inequations of all the others, comes last.

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.parametric import parametric_cases
>>> a = Symbol('a')
>>> parametric_cases(ExprMatrix.from_rows([[a, 1], [1, a]]), 'rank')
[(Eq(a, -1), 1), (Eq(a, 1), 1), (Ne(a, -1) & Ne(a, 1), 2)]

The algorithm
=============

1. **The generic answer** is computed by the function of the operation.

2. **The candidates** are the real zeros, in the parameters, of
   polynomials at whose zeros the answer may change, found along the
   computation: the pivots of the fraction-free elimination of the matrix
   (minors: :func:`~sympy_extras.matrices.linalg.elimination_pivots`; the
   elimination at a point where none of them vanishes is the generic one
   substituted, so that the rank, the row echelon form, the null space
   and the solutions of a system are those of the generic answer), of the
   augmented matrix ``[A | B]`` for a system, the leading principal
   minors (``ldl``) and those of the Gram matrix ``M^* M`` (``qr``), the
   discriminant of the squarefree part of the characteristic polynomial
   (two eigenvalues which meet), the pivots of ``(M - c)^k`` for a
   repeated eigenvalue ``c`` rational in the parameters (the geometric
   multiplicity and the Jordan chains), and for any other repeated
   irreducible factor ``f`` the norms of the pivots of ``(M - t)^k`` over
   ``K[t]/(f)`` (``sqrt(2)`` twice, with one eigenvector but two at
   isolated values), the determinant of the transformation of the
   Jordan form or of the diagonalisation, and the points at which an entry of
   the generic answer is undefined
   (:func:`~sympy_extras._special_values.special_points`). Each is
   factored; a factor gives points ``{p: v}`` (a parameter solved for,
   ``a = b``, or a real root of a polynomial in one parameter written
   with radicals), as the cases of the closed forms in parameters do
   (:mod:`sympy_extras._special_values`). For the spectral operations
   (eigenvalues, eigenvectors, the Jordan form, the diagonalisation) a
   real root of one parameter which is not written in radicals
   (``CRootOf(a**3 - a - 1, 0)``) or is the cosine of a rational multiple
   of ``pi`` (``2*cos(2*pi/9)``, a root of ``a**3 - 3*a + 1``) is a point
   too: the matrix there is one over the number field ``QQ(alpha)``,
   whose factors and eigenvectors :mod:`~sympy_extras.matrices.eigen`
   computes (batch 40, task B40M; such points were left in the generic
   condition, ``Ne(a**3 - a - 1, 0)``, with no case).

   For entries with ``I`` or square roots of rational numbers
   (``[[I*a, 1], [0, 1]]``), the polynomials are the norms of the pivots,
   of the leading coefficients and of the denominators over the rational
   functions of the real parameters (the product of the conjugates,
   ``|e|**2`` for ``I`` alone): their real zeros are those of the
   complex polynomials; the factorisation of the characteristic
   polynomial is over ``QQ(I)`` and the degeneracies of the formulas of
   the roots (Cardano, Ferrari) are added (batch 40, task B40M).

3. **At each candidate point** the operation is applied to the matrix
   with the point substituted, and its own cases are found in turn for
   the parameters left (the recursion ends: a point fixes one parameter
   at least). A point is kept when the generic answer, substituted, is
   undefined there or is not an answer there: another rank, row echelon
   form, multiset of eigenvalues, minimal polynomial; vectors which are
   no longer a basis of the eigenspace, a transformation of the Jordan
   form which is singular. A point where the matrix itself is undefined
   gets no case.

4. **The generic case** has the condition ``Ne(p, v)`` for each point
   kept, and ``Ne(f, 0)`` for each factor ``f`` whose zeros are no
   finite set of points (``a**2 - b**3``) or are not written in radicals
   (the real roots of an irreducible quintic): on those the answer may
   change, and no case describes them.

The parameters are real (the conditions are those of real values, as
everywhere in the package): a factor without real zeros, ``a**2 + 1``,
gives no case. The cases are not disjoint where two points meet (``a =
b`` and ``b = 0``), and the answer of each holds on the whole of its
condition, so that they agree there.

The operations, and the type of their answers:

=========================  =========================================================  =============================
``operation``              the function                                               the answer
=========================  =========================================================  =============================
``'rank'``                 :func:`~sympy_extras.matrices.linalg.rank`                 ``int``
``'rref'``                 :func:`~sympy_extras.matrices.linalg.rref`                 ``(ExprMatrix, pivots)``
``'nullspace'``            :func:`~sympy_extras.matrices.linalg.nullspace`            ``list[ExprMatrix]``
``'linear_solve'``         ``linear_solve(M, B)``, ``B=`` given                       ``Optional[LinearSolution]``
``'lu'``                   :func:`~sympy_extras.matrices.decompositions.lu`           ``LUDecomposition``
``'ldl'``                  :func:`~sympy_extras.matrices.decompositions.ldl`          ``Optional[(L, D)]``
``'qr'``                   :func:`~sympy_extras.matrices.decompositions.qr`           ``(Q, R)``
``'eigenvalues'``          :func:`~sympy_extras.matrices.eigen.eigenvalues`           ``dict[Expr, int]``
``'eigenvectors'``         :func:`~sympy_extras.matrices.eigen.eigenvectors`          ``list[(value, m, vectors)]``
``'jordan_form'``          :func:`~sympy_extras.matrices.eigen.jordan_form`           ``(P, J)``
``'is_diagonalizable'``    :func:`~sympy_extras.matrices.eigen.is_diagonalizable`     ``bool``
``'diagonalize'``          :func:`~sympy_extras.matrices.eigen.diagonalize`           ``Optional[(P, D)]``
``'minimal_polynomial'``   ``matrix_minimal_polynomial(M, x)``, ``x=`` given          ``Expr``
``'invariant_factors'``    ``invariant_factors(M, x)``, ``x=`` given                  ``list[Expr]``
``'smith_normal_form'``    ``smith_normal_form(M, x)``, ``x=`` given                  ``SmithDecomposition``
``'hermite_normal_form'``  ``hermite_normal_form(M, x)``, ``x=`` given                ``(H, U)``
``'popov_form'``           ``popov_form(M, x)``, ``x=`` given                         ``(P, U)``
``'frobenius_form'``       :func:`~sympy_extras.matrices.normalforms.frobenius_form`  ``(P, F)``
=========================  =========================================================  =============================

``ldl`` has the answer ``None`` where a leading principal minor
vanishes (no such decomposition). The functions themselves keep their
generic answers: the cases are asked for here only.

The normal forms are canonical and their transformations are identities
in the parameters (``U M V = S``, ``U M = H``, ``A P = P F``): at a point
where the transformations stay defined and invertible, the generic form
substituted keeps its monic pivots (invariants) and their divisibility,
and is the form there. Their candidates are therefore the zeros of the
determinants of the transformations (numbers, not polynomials in ``x``)
and the points where an entry is undefined; ``x`` is no parameter.

Limitations: the entries must be rational functions of the parameters
with coefficients in the rational numbers, ``I`` and square roots of
rational numbers (``NotImplementedError`` otherwise); the points which
are not real are dropped (the parameters are real); a point
at which the operation raises ``NotImplementedError`` (eigenvalues
without radicals) gets no case, its inequation stays in the generic
condition.

The module works on objects of the core and imports no SymPy.
"""
from __future__ import annotations

from typing import Callable, Final, Generic, Literal, Optional, Sequence, TypeVar, Union, overload

from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, and_, or_, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Integer
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import eq, ne
from sympy_extras.core.symbol import Dummy, Symbol

from .decompositions import LUDecomposition, ldl, lu, qr
from .dense import ExprMatrix
from .eigen import diagonalize, eigenvalues, eigenvectors, is_diagonalizable, jordan_form
from .linalg import LinearSolution, _ComplexLift, _complex_lift, _kernels, charpoly, conjugate_transpose, det, \
    elimination_pivots, linear_solve, normal, nullspace, rank, rref
from .normalforms import (SmithDecomposition, frobenius_form, hermite_normal_form, invariant_factors,
                          matrix_minimal_polynomial, popov_form, smith_normal_form)

__all__ = ['parametric_cases']

R = TypeVar('R')

#: the values of some parameters, ``{a: 1}``, ``{a: b}``
_Point = dict[Symbol, Expr]

#: the largest number of candidate points looked at for one matrix
_MAX_POINTS: Final[int] = 24


class _Operation(Generic[R]):
    """An operation on matrices: ``compute`` (on the matrices, the first
    the one of the operation), ``parts`` (polynomials in the parameters at
    whose zeros the answer may change), ``expressions`` (those of the
    answer, whose undefined points are candidates too), ``substitute``
    (the answer at a point, ``None`` when undefined there) and ``holds``
    (whether the generic answer, substituted, is an answer for the
    matrices at the point, given the answer computed there)."""

    def __init__(self, compute: Callable[[Sequence[ExprMatrix]], R],
                 parts: Callable[[Sequence[ExprMatrix], R], list[Expr]],
                 expressions: Callable[[R], list[Expr]],
                 substitute: Callable[[R, _Point], Optional[R]],
                 holds: Callable[[R, R, Sequence[ExprMatrix]], bool],
                 algebraic: bool = False) -> None:
        self.compute: Final[Callable[[Sequence[ExprMatrix]], R]] = compute
        self.parts: Final[Callable[[Sequence[ExprMatrix], R], list[Expr]]] = parts
        self.expressions: Final[Callable[[R], list[Expr]]] = expressions
        self.substitute: Final[Callable[[R, _Point], Optional[R]]] = substitute
        self.holds: Final[Callable[[R, R, Sequence[ExprMatrix]], bool]] = holds
        #: the operation is computed over ``QQ(alpha)`` for a matrix of numbers whose only irrational one is a real
        #: ``CRootOf`` ``alpha`` (the spectral operations, :mod:`~sympy_extras.matrices.eigen`): the real roots of
        #: a polynomial in one parameter which are not written in radicals are points of their own
        self.algebraic: Final[bool] = algebraic


class _Maybe(Generic[R]):
    """An answer which may be absent (no solution, no decomposition): an
    operation whose answer is ``Optional`` computes a ``_Maybe``, so that
    its substitution (``None`` when undefined) tells an absent answer
    from an undefined one."""

    __slots__ = ('value',)

    def __init__(self, value: Optional[R]) -> None:
        self.value: Final[Optional[R]] = value


# ---------------------------------------------------------------------------
# substitution and comparison

def _at(e: Expr, point: _Point) -> Optional[Expr]:
    """``e`` at the point, ``None`` when it is undefined there."""
    from sympy_extras._special_values import replaced_at_point, undefined_at
    if undefined_at(e, point):
        return None
    return replaced_at_point(e, point)


def _matrix_at(M: ExprMatrix, point: _Point) -> Optional[ExprMatrix]:
    entries: list[Expr] = []
    for e in M.entries:
        v = _at(e, point)
        if v is None:
            return None
        entries.append(v)
    return ExprMatrix(M.rows, M.cols, entries)


def _matrices_at(matrices: Sequence[ExprMatrix], point: _Point) -> Optional[list[ExprMatrix]]:
    found: list[ExprMatrix] = []
    for M in matrices:
        at = _matrix_at(M, point)
        if at is None:
            return None
        found.append(at)
    return found


def _same(a: Expr, b: Expr) -> bool:
    """Whether ``a`` and ``b`` are proved equal."""
    if a == b:
        return True
    d = a - b
    try:
        if normal(d) == 0:
            return True
    except (ValueError, ZeroDivisionError):
        pass
    from sympy_extras.simplify.structure import is_zero
    return is_zero(d) is True


def _same_matrix(A: ExprMatrix, B: ExprMatrix) -> bool:
    return A.shape == B.shape and all(_same(a, b) for a, b in zip(A.entries, B.entries))


def _same_matrices(A: Sequence[ExprMatrix], B: Sequence[ExprMatrix]) -> bool:
    return len(A) == len(B) and all(_same_matrix(a, b) for a, b in zip(A, B))


def _entries(matrices: Sequence[ExprMatrix]) -> list[Expr]:
    return [e for M in matrices for e in M.entries]


def _numerator(e: Expr) -> Expr:
    return normal(e).as_numer_denom()[0]


# ---------------------------------------------------------------------------
# candidate polynomials

def _pivots(M: ExprMatrix) -> list[Expr]:
    found = elimination_pivots(M)
    if found is None:
        found = _complex_pivots(M)
    if found is None:
        raise NotImplementedError('the cases need entries rational in the parameters: %s' % (M,))
    return found


def _norm_parts(lift: _ComplexLift, e: Expr) -> list[Expr]:
    """Polynomials in the parameters, with rational coefficients, whose
    real zeros are those of ``e`` (an element of ``K(i, sqrt(p), ...)``,
    ``K`` the rational functions of the real parameters) and its poles:
    the numerator and the denominator of its norm down to ``K`` (the
    product of its conjugates over the numbers, ``|e|**2`` for ``I``
    alone, zero at a real point exactly when ``e`` is), and the
    denominators of its coordinates."""
    from .eigen import _GaussianField
    element = lift.element(e)
    parts = [lift.lift.expr(c.denom) for c in element.values()]
    if element:
        numerator, denominator = normal(_GaussianField(lift).rational_norm(element)).as_numer_denom()
        parts.extend([numerator, denominator])
    return [part for part in parts if part.free_symbols]


def _complex_pivots(M: ExprMatrix) -> Optional[list[Expr]]:
    """The pivots of the elimination of ``M`` over ``K(i, sqrt(p), ...)``
    when the entries are rational functions of the parameters with ``I``
    and roots of rationals, as the polynomials of :func:`_norm_parts`
    (the elimination at a real point where none of them vanishes is the
    generic one substituted); ``None`` for other entries."""
    lift = _complex_lift(_kernels([M]))
    if lift is None:
        return None
    _, _, _, values = lift.matrix(M).elimination()
    return [part for value in values for part in _norm_parts(lift, lift.expr(value))]


def _expression_parts(e: Expr) -> list[Expr]:
    """For an expression with ``I`` or roots of rationals, the
    polynomials of :func:`_norm_parts` of its denominator (its real poles:
    :func:`~sympy_extras._special_values.special_points` does not find
    ``a = b`` for ``1/(a - b + I*(a - b))``); none otherwise."""
    lift = _complex_lift(_kernels([ExprMatrix(1, 1, [e])]))
    if lift is None:
        return []
    return _norm_parts(lift, normal(e).as_numer_denom()[1])


def _sylvester_discriminant(f: Expr, x: Symbol) -> Expr:
    """The resultant of ``f`` and its derivative in ``x``, the
    determinant of their Sylvester matrix (the discriminant up to a
    factor): for coefficients with ``I``, which the polynomials of
    :mod:`~sympy_extras.polys.polytools` do not take."""
    from .eigen import _coefficients
    p = _coefficients(f, x)
    q = _coefficients(f.diff(x), x)
    n, m = len(p) - 1, len(q) - 1
    size = n + m
    zero: Expr = Integer(0)
    rows: list[list[Expr]] = []
    for i in range(m):
        rows.append([zero]*i + p + [zero]*(size - n - 1 - i))
    for i in range(n):
        rows.append([zero]*i + q + [zero]*(size - m - 1 - i))
    return det(ExprMatrix.from_rows(rows))


def _complex_spectral_parts(M: ExprMatrix) -> list[Expr]:
    """:func:`_spectral_parts` for entries with ``I`` (and roots of
    rationals): the characteristic polynomial factored over the field of
    the entries (:func:`~sympy_extras.matrices.eigen._characteristic_factors`),
    and the real zeros of the discriminant of its squarefree part, of the
    leading coefficients of the factors and of the pivots of ``(M -
    c)**k`` for a repeated eigenvalue ``c`` rational in the parameters, as
    the polynomials of :func:`_norm_parts`."""
    from .eigen import _characteristic_factors, _coefficients, _fresh_symbol, _repeated_eigenvalue_parts
    # (a symbol, not a Dummy: the factorisation over QQ_I goes through a ring of named generators)
    x = _fresh_symbol(M)
    kernels, factors = _characteristic_factors(M, x, True)
    lift = _complex_lift(kernels)
    if lift is None:
        raise NotImplementedError('the cases need entries rational in the parameters: %s' % (M,))
    parts: list[Expr] = []
    squarefree: Expr = Integer(1)
    for f, multiplicity in factors:
        squarefree = squarefree*f
        coefficients = _coefficients(f, x)
        parts.extend(_norm_parts(lift, coefficients[0]))
        if len(coefficients) in (4, 5):
            # the depressed coefficients at whose zeros the formulas of Cardano and Ferrari may be 0/0
            # (polyroots.formula_degeneracies, which takes no I)
            b, c, d = [normal(k/coefficients[0]) for k in coefficients[1:4]]
            degenerate = b*b - 3*c if len(coefficients) == 4 else d - b*c/2 + b**3/8
            parts.extend(_norm_parts(lift, normal(degenerate)))
        if multiplicity > 1 and len(coefficients) == 2:
            c = normal(-coefficients[1]/coefficients[0])
            shifted = M - c*ExprMatrix.eye(M.rows)
            power = shifted
            for _ in range(multiplicity):
                parts.extend(_pivots(power))
                power = power*shifted
    if len(_coefficients(squarefree, x)) > 2:
        parts.extend(_norm_parts(lift, _sylvester_discriminant(expand(squarefree), x)))
    parts.extend(_repeated_eigenvalue_parts(M))
    return parts


def _leading_minors(M: ExprMatrix) -> list[Expr]:
    return [_numerator(det(ExprMatrix(k, k, [M[i, j] for i in range(k) for j in range(k)])))
            for k in range(1, min(M.rows, M.cols) + 1)]


def _spectral_parts(M: ExprMatrix) -> list[Expr]:
    """The discriminant of the squarefree part of the characteristic
    polynomial, and the pivots of the powers ``(M - c)**k`` for each
    repeated eigenvalue ``c`` rational in the parameters, ``k`` up to its
    multiplicity."""
    from sympy_extras.polys.polyerrors import CoercionFailed
    from sympy_extras.polys.polytools import degree, discriminant, factor_list
    if M.rows != M.cols or M.rows == 0:
        return []
    if _complex_lift(_kernels([M])) is not None:
        # I or roots of rationals in the entries: the Gaussian rationals are not a domain of Poly
        return _complex_spectral_parts(M)
    x = Dummy('x')
    p = _numerator(charpoly(M, x))
    try:
        _, factors = factor_list(p)
    except CoercionFailed:
        raise NotImplementedError('the cases need entries rational in the parameters: %s' % (M,))
    parts: list[Expr] = []
    squarefree: Expr = Integer(1)
    for f, k in factors:
        if not f.has(x):
            continue
        squarefree = squarefree*f
        multiplicity = k.p if isinstance(k, Integer) else 1
        if multiplicity > 1 and degree(f, x) == 1:
            # the eigenvalue c of the linear factor u*x + v
            u = f.diff(x)
            c = normal(-(f - u*x)/u)
            shifted = M - c*ExprMatrix.eye(M.rows)
            power = shifted
            for _ in range(multiplicity):
                parts.extend(_pivots(power))
                power = power*shifted
    if degree(squarefree, x) > 1:
        parts.append(discriminant(squarefree, x))
    # a repeated eigenvalue which is not rational in the parameters (sqrt(2) twice in [[C, b*I], [0, C]], C the
    # companion matrix of x**2 - 2: two eigenvectors each at b = 0, with no case)
    from .eigen import _repeated_eigenvalue_parts
    parts.extend(_repeated_eigenvalue_parts(M))
    # the zeros of the coefficient of degree one of a depressed cubic or quartic factor, where the formulas of
    # Cardano and Ferrari may be 0/0 (the bug: the eigenvalues of the companion matrix of x**4 + 2*a*x - 3 were
    # nan at a = 0, with no case)
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polyroots import formula_degeneracies
    try:
        parts.extend(formula_degeneracies(p, x))
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        pass
    return parts


def _factor_points(parts: Sequence[Expr], parameters: list[Symbol], algebraic: bool = False
                   ) -> tuple[list[_Point], list[Expr]]:
    """The points of the irreducible factors of the ``parts``, and the
    factors whose zeros are not such points; with ``algebraic`` the real
    roots written as ``CRootOf`` are points too (otherwise their factor
    is kept whole, its inequation in the generic condition)."""
    from sympy_extras._special_values import algebraic_value, special_points
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import degree, factor
    wanted = set(parameters)
    points: list[_Point] = []
    unresolved: list[Expr] = []
    seen: set[Expr] = set()
    for part in parts:
        if not part.free_symbols & wanted:
            continue
        try:
            factored = factor(part)
        except (BasePolynomialError, NotImplementedError):
            factored = part
        for f in Mul.make_args(factored):
            g = f
            while isinstance(g, Pow) and g.exp.is_positive:
                g = g.base
            symbols = [s for s in parameters if s in g.free_symbols]
            if not symbols or g in seen:
                continue
            seen.add(g)
            # (real points only, the parameters being real here, whatever settings.complex_special_values)
            found = special_points(Integer(1)/g, symbols, complex_points=False)
            kept = [point for point in found
                    if (algebraic and len(point) == 1 and all(_root_value(v) for v in point.values()))
                    or not any(algebraic_value(v) for v in point.values())]
            for point in kept:
                if point not in points:
                    points.append(point)
            polynomial = g.is_polynomial(*symbols) is True
            if len(kept) < len(found) or (not kept and (len(symbols) > 1 or not polynomial
                                                        or degree(g, symbols[0]) > 4)):
                unresolved.append(g)
    return points, unresolved


def _root_value(v: Expr) -> bool:
    """Whether ``v`` is in a field ``QQ(alpha)`` over which the spectral
    operations are computed (:func:`~sympy_extras.matrices.eigen._number_field`:
    a real ``CRootOf``, the cosine of a rational multiple of ``pi``)."""
    from .eigen import _number_field
    return _number_field(ExprMatrix(1, 1, [v])) is not None


# ---------------------------------------------------------------------------
# the engine

def _parameters(matrices: Sequence[ExprMatrix], excluded: frozenset[Symbol]) -> list[Symbol]:
    found: set[Symbol] = set()
    for e in _entries(matrices):
        found |= {s for s in e.free_symbols if isinstance(s, Symbol) and s not in excluded}
    return sorted(found, key=lambda s: s.name)


def _point_inequation(point: _Point) -> Boolean:
    return or_(*[ne(p, v) for p, v in sorted(point.items(), key=lambda item: item[0].name)])


def _point_equation(point: _Point) -> Boolean:
    return and_(*[eq(p, v) for p, v in sorted(point.items(), key=lambda item: item[0].name)])


def _holds_at(operation: _Operation[R], generic: R, point: _Point, computed: R, matrices: Sequence[ExprMatrix]) -> bool:
    """Whether the generic answer, substituted, is the answer at the
    point; not when it is undefined there (a zero denominator which the
    substitution does not show is found by the arithmetic of the check)."""
    try:
        generic_at = operation.substitute(generic, point)
        return generic_at is not None and operation.holds(generic_at, computed, matrices)
    except (ZeroDivisionError, NotImplementedError, ValueError):
        return False


def _cases(operation: _Operation[R], matrices: Sequence[ExprMatrix], excluded: frozenset[Symbol]
           ) -> list[tuple[Boolean, R]]:
    from sympy_extras._special_values import special_points
    generic = operation.compute(matrices)
    parameters = _parameters(matrices, excluded)
    if not parameters:
        return [(true, generic)]
    parts = operation.parts(matrices, generic)
    expressions = [e for e in operation.expressions(generic) if e.free_symbols & set(parameters)]
    # (the real poles of the expressions with I, which special_points may miss)
    parts = list(parts) + [part for e in expressions for part in _expression_parts(e)]
    points, unresolved = _factor_points(parts, parameters, operation.algebraic)
    for e in expressions:
        for point in special_points(e, parameters, complex_points=False):
            if point not in points:
                points.append(point)
    # the parameters are real: no case at a value which is not (a = I)
    points = [point for point in points if not any(v.is_real is False for v in point.values())]
    points.sort(key=lambda point: str(sorted(point.items(), key=str)))
    cases: list[tuple[Boolean, R]] = []
    inequations: list[Boolean] = []
    for point in points[:_MAX_POINTS]:
        at = _matrices_at(matrices, point)
        if at is None:
            # the matrix itself is undefined there
            continue
        try:
            inner = _cases(operation, at, excluded)
        except NotImplementedError:
            inequations.append(_point_inequation(point))
            continue
        if len(inner) == 1 and inner[0][0] == true and _holds_at(operation, generic, point, inner[0][1], at):
            continue
        inequations.append(_point_inequation(point))
        condition = _point_equation(point)
        cases.extend((and_(condition, c), answer) for c, answer in inner)
    for point in points[_MAX_POINTS:]:
        inequations.append(_point_inequation(point))
    cases.append((and_(*inequations, *[ne(f, 0) for f in unresolved]), generic))
    return cases


# ---------------------------------------------------------------------------
# the operations

def _matrix_expressions(M: ExprMatrix) -> list[Expr]:
    return list(M.entries)


def _no_parts(matrices: Sequence[ExprMatrix], answer: R) -> list[Expr]:
    return []


def _rank_operation() -> _Operation[int]:
    def compute(matrices: Sequence[ExprMatrix]) -> int:
        return rank(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: int) -> list[Expr]:
        return _pivots(matrices[0])

    def expressions(answer: int) -> list[Expr]:
        return []

    def substitute(answer: int, point: _Point) -> Optional[int]:
        return answer

    def holds(generic: int, computed: int, matrices: Sequence[ExprMatrix]) -> bool:
        return generic == computed

    return _Operation(compute, parts, expressions, substitute, holds)


_Echelon = tuple[ExprMatrix, tuple[int, ...]]


def _rref_operation() -> _Operation[_Echelon]:
    def compute(matrices: Sequence[ExprMatrix]) -> _Echelon:
        return rref(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: _Echelon) -> list[Expr]:
        return _pivots(matrices[0])

    def expressions(answer: _Echelon) -> list[Expr]:
        return list(answer[0].entries)

    def substitute(answer: _Echelon, point: _Point) -> Optional[_Echelon]:
        M = _matrix_at(answer[0], point)
        return None if M is None else (M, answer[1])

    def holds(generic: _Echelon, computed: _Echelon, matrices: Sequence[ExprMatrix]) -> bool:
        return generic[1] == computed[1] and _same_matrix(generic[0], computed[0])

    return _Operation(compute, parts, expressions, substitute, holds)


def _vectors_at(vectors: Sequence[ExprMatrix], point: _Point) -> Optional[list[ExprMatrix]]:
    return _matrices_at(vectors, point)


def _nullspace_operation() -> _Operation[list[ExprMatrix]]:
    def compute(matrices: Sequence[ExprMatrix]) -> list[ExprMatrix]:
        return nullspace(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: list[ExprMatrix]) -> list[Expr]:
        return _pivots(matrices[0])

    def expressions(answer: list[ExprMatrix]) -> list[Expr]:
        return _entries(answer)

    def holds(generic: list[ExprMatrix], computed: list[ExprMatrix], matrices: Sequence[ExprMatrix]) -> bool:
        return _same_matrices(generic, computed)

    return _Operation(compute, parts, expressions, _vectors_at, holds)


_Solution = _Maybe[LinearSolution]


def _linear_solve_operation() -> _Operation[_Solution]:
    def compute(matrices: Sequence[ExprMatrix]) -> _Solution:
        return _Maybe(linear_solve(matrices[0], matrices[1]))

    def parts(matrices: Sequence[ExprMatrix], answer: _Solution) -> list[Expr]:
        A, B = matrices[0], matrices[1]
        augmented = A
        for j in range(B.cols):
            augmented = augmented.col_insert(augmented.cols, ExprMatrix.column([B[i, j] for i in range(B.rows)]))
        return _pivots(augmented)

    def expressions(answer: _Solution) -> list[Expr]:
        if answer.value is None:
            return []
        return list(answer.value.particular.entries) + _entries(answer.value.nullspace)

    def substitute(answer: _Solution, point: _Point) -> Optional[_Solution]:
        if answer.value is None:
            return answer
        particular = _matrix_at(answer.value.particular, point)
        vectors = _matrices_at(answer.value.nullspace, point)
        if particular is None or vectors is None:
            return None
        return _Maybe(LinearSolution(particular, vectors))

    def holds(generic: _Solution, computed: _Solution, matrices: Sequence[ExprMatrix]) -> bool:
        g, c = generic.value, computed.value
        if g is None or c is None:
            return g is None and c is None
        return _same_matrix(g.particular, c.particular) and _same_matrices(g.nullspace, c.nullspace)

    return _Operation(compute, parts, expressions, substitute, holds)


def _lu_operation() -> _Operation[LUDecomposition]:
    def compute(matrices: Sequence[ExprMatrix]) -> LUDecomposition:
        return lu(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: LUDecomposition) -> list[Expr]:
        return _pivots(matrices[0])

    def expressions(answer: LUDecomposition) -> list[Expr]:
        return list(answer.L.entries) + list(answer.U.entries)

    def substitute(answer: LUDecomposition, point: _Point) -> Optional[LUDecomposition]:
        L, U = _matrix_at(answer.L, point), _matrix_at(answer.U, point)
        if L is None or U is None:
            return None
        return LUDecomposition(L, U, answer.permutation, answer.rank)

    def holds(generic: LUDecomposition, computed: LUDecomposition, matrices: Sequence[ExprMatrix]) -> bool:
        return generic.permutation == computed.permutation and generic.rank == computed.rank \
            and _same_matrix(generic.L, computed.L) and _same_matrix(generic.U, computed.U)

    return _Operation(compute, parts, expressions, substitute, holds)


_Pair = tuple[ExprMatrix, ExprMatrix]


def _pair_expressions(answer: _Pair) -> list[Expr]:
    return list(answer[0].entries) + list(answer[1].entries)


def _pair_at(answer: _Pair, point: _Point) -> Optional[_Pair]:
    A, B = _matrix_at(answer[0], point), _matrix_at(answer[1], point)
    return None if A is None or B is None else (A, B)


def _same_pair(generic: _Pair, computed: _Pair, matrices: Sequence[ExprMatrix]) -> bool:
    return _same_matrix(generic[0], computed[0]) and _same_matrix(generic[1], computed[1])


def _ldl_operation() -> _Operation[_Maybe[_Pair]]:
    def compute(matrices: Sequence[ExprMatrix]) -> _Maybe[_Pair]:
        M = matrices[0]
        try:
            return _Maybe(ldl(M))
        except ValueError:
            if M.rows != M.cols or not all(_same(M[i, j], M[j, i]) for i in range(M.rows) for j in range(i)):
                raise
            # a leading principal minor is zero
            return _Maybe(None)

    def parts(matrices: Sequence[ExprMatrix], answer: _Maybe[_Pair]) -> list[Expr]:
        return _leading_minors(matrices[0])

    def expressions(answer: _Maybe[_Pair]) -> list[Expr]:
        return [] if answer.value is None else _pair_expressions(answer.value)

    def substitute(answer: _Maybe[_Pair], point: _Point) -> Optional[_Maybe[_Pair]]:
        if answer.value is None:
            return answer
        at = _pair_at(answer.value, point)
        return None if at is None else _Maybe(at)

    def holds(generic: _Maybe[_Pair], computed: _Maybe[_Pair], matrices: Sequence[ExprMatrix]) -> bool:
        g, c = generic.value, computed.value
        if g is None or c is None:
            return g is None and c is None
        return _same_pair(g, c, matrices)

    return _Operation(compute, parts, expressions, substitute, holds)


def _qr_operation() -> _Operation[_Pair]:
    def compute(matrices: Sequence[ExprMatrix]) -> _Pair:
        return qr(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: _Pair) -> list[Expr]:
        M = matrices[0]
        return _pivots(M) + _leading_minors(conjugate_transpose(M)*M)

    return _Operation(compute, parts, _pair_expressions, _pair_at, _same_pair)


def _matched(generic: Sequence[tuple[Expr, int]], computed: Sequence[tuple[Expr, int]]) -> Optional[list[int]]:
    """For each generic eigenvalue, the index of the computed one equal to
    it with the same multiplicity; ``None`` when the multisets differ."""
    if len(generic) != len(computed):
        return None
    used: list[int] = []
    for value, m in generic:
        index = next((i for i, (w, k) in enumerate(computed) if i not in used and k == m and _same(value, w)), None)
        if index is None:
            return None
        used.append(index)
    return used


def _eigenvalues_operation() -> _Operation[dict[Expr, int]]:
    def compute(matrices: Sequence[ExprMatrix]) -> dict[Expr, int]:
        return eigenvalues(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: dict[Expr, int]) -> list[Expr]:
        return _spectral_parts(matrices[0])

    def expressions(answer: dict[Expr, int]) -> list[Expr]:
        return list(answer)

    def substitute(answer: dict[Expr, int], point: _Point) -> Optional[dict[Expr, int]]:
        found: dict[Expr, int] = {}
        for value, m in answer.items():
            v = _at(value, point)
            if v is None or any(_same(v, w) for w in found):
                # undefined, or two eigenvalues which meet: another answer
                return None
            found[v] = m
        return found

    def holds(generic: dict[Expr, int], computed: dict[Expr, int], matrices: Sequence[ExprMatrix]) -> bool:
        return _matched(list(generic.items()), list(computed.items())) is not None

    return _Operation(compute, parts, expressions, substitute, holds, algebraic=True)


_Eigenvectors = list[tuple[Expr, int, list[ExprMatrix]]]


def _eigenvectors_operation() -> _Operation[_Eigenvectors]:
    def compute(matrices: Sequence[ExprMatrix]) -> _Eigenvectors:
        return eigenvectors(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: _Eigenvectors) -> list[Expr]:
        return _spectral_parts(matrices[0])

    def expressions(answer: _Eigenvectors) -> list[Expr]:
        return [e for value, _, vectors in answer for e in [value] + _entries(vectors)]

    def substitute(answer: _Eigenvectors, point: _Point) -> Optional[_Eigenvectors]:
        found: _Eigenvectors = []
        for value, m, vectors in answer:
            v = _at(value, point)
            at = _matrices_at(vectors, point)
            if v is None or at is None:
                return None
            found.append((v, m, at))
        return found

    def holds(generic: _Eigenvectors, computed: _Eigenvectors, matrices: Sequence[ExprMatrix]) -> bool:
        matched = _matched([(v, m) for v, m, _ in generic], [(v, m) for v, m, _ in computed])
        if matched is None:
            return False
        M = matrices[0]
        for (value, _, vectors), index in zip(generic, matched):
            if len(vectors) != len(computed[index][2]):
                return False
            if any(not all(_same(e, Integer(0)) for e in (M*v - value*v).entries) for v in vectors):
                return False
            if vectors and _independent(vectors) is not True:
                return False
        return True

    return _Operation(compute, parts, expressions, substitute, holds, algebraic=True)


def _independent(vectors: Sequence[ExprMatrix]) -> Optional[bool]:
    joined = vectors[0]
    for v in vectors[1:]:
        joined = joined.col_insert(joined.cols, v)
    try:
        return rank(joined) == len(vectors)
    except NotImplementedError:
        return None


def _jordan_operation() -> _Operation[_Pair]:
    def compute(matrices: Sequence[ExprMatrix]) -> _Pair:
        return jordan_form(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: _Pair) -> list[Expr]:
        return _spectral_parts(matrices[0]) + [_numerator(det(answer[0]))]

    def holds(generic: _Pair, computed: _Pair, matrices: Sequence[ExprMatrix]) -> bool:
        # (P, J) is a Jordan form of M when P is invertible and M P = P J:
        # J has the shape of a Jordan matrix, the generic one
        P, J = generic
        M = matrices[0]
        if _same(det(P), Integer(0)):
            return False
        return all(_same(e, Integer(0)) for e in (M*P - P*J).entries)

    return _Operation(compute, parts, _pair_expressions, _pair_at, holds, algebraic=True)


def _diagonalizable_operation() -> _Operation[bool]:
    def compute(matrices: Sequence[ExprMatrix]) -> bool:
        return is_diagonalizable(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: bool) -> list[Expr]:
        return _spectral_parts(matrices[0])

    def expressions(answer: bool) -> list[Expr]:
        return []

    def substitute(answer: bool, point: _Point) -> Optional[bool]:
        return answer

    def holds(generic: bool, computed: bool, matrices: Sequence[ExprMatrix]) -> bool:
        return generic == computed

    return _Operation(compute, parts, expressions, substitute, holds, algebraic=True)


def _diagonalize_operation() -> _Operation[_Maybe[_Pair]]:
    def compute(matrices: Sequence[ExprMatrix]) -> _Maybe[_Pair]:
        return _Maybe(diagonalize(matrices[0]))

    def parts(matrices: Sequence[ExprMatrix], answer: _Maybe[_Pair]) -> list[Expr]:
        found = _spectral_parts(matrices[0])
        return found if answer.value is None else found + [_numerator(det(answer.value[0]))]

    def expressions(answer: _Maybe[_Pair]) -> list[Expr]:
        return [] if answer.value is None else _pair_expressions(answer.value)

    def substitute(answer: _Maybe[_Pair], point: _Point) -> Optional[_Maybe[_Pair]]:
        if answer.value is None:
            return answer
        at = _pair_at(answer.value, point)
        return None if at is None else _Maybe(at)

    def holds(generic: _Maybe[_Pair], computed: _Maybe[_Pair], matrices: Sequence[ExprMatrix]) -> bool:
        # (P, D) diagonalises M when P is invertible and M P = P D, D diagonal as the generic one is
        if generic.value is None or computed.value is None:
            return generic.value is None and computed.value is None
        P, D = generic.value
        M = matrices[0]
        if _same(det(P), Integer(0)):
            return False
        return all(_same(e, Integer(0)) for e in (M*P - P*D).entries)

    return _Operation(compute, parts, expressions, substitute, holds, algebraic=True)


def _polynomial_parts(matrices: Sequence[ExprMatrix], answer: Expr) -> list[Expr]:
    return _spectral_parts(matrices[0])


def _minimal_polynomial_operation(x: Symbol) -> _Operation[Expr]:
    def compute(matrices: Sequence[ExprMatrix]) -> Expr:
        return matrix_minimal_polynomial(matrices[0], x)

    def expressions(answer: Expr) -> list[Expr]:
        return [answer]

    def holds(generic: Expr, computed: Expr, matrices: Sequence[ExprMatrix]) -> bool:
        return _same(generic, computed)

    return _Operation(compute, _polynomial_parts, expressions, _at, holds)


def _invariant_factors_operation(x: Symbol) -> _Operation[list[Expr]]:
    def compute(matrices: Sequence[ExprMatrix]) -> list[Expr]:
        return invariant_factors(matrices[0], x)

    def parts(matrices: Sequence[ExprMatrix], answer: list[Expr]) -> list[Expr]:
        return _spectral_parts(matrices[0])

    def expressions(answer: list[Expr]) -> list[Expr]:
        return list(answer)

    def substitute(answer: list[Expr], point: _Point) -> Optional[list[Expr]]:
        found: list[Expr] = []
        for f in answer:
            v = _at(f, point)
            if v is None:
                return None
            found.append(v)
        return found

    def holds(generic: list[Expr], computed: list[Expr], matrices: Sequence[ExprMatrix]) -> bool:
        return len(generic) == len(computed) and all(_same(f, g) for f, g in zip(generic, computed))

    return _Operation(compute, parts, expressions, substitute, holds)


def _determinant_parts(matrices: Sequence[ExprMatrix]) -> list[Expr]:
    """The numerators of the determinants of the transformations of a
    normal form (in the parameters only: they are invertible over the
    polynomials)."""
    return [_numerator(det(T)) for T in matrices]


def _invertible(T: ExprMatrix) -> bool:
    """Whether a transformation at a point is proved invertible."""
    try:
        return not _same(det(T), Integer(0))
    except (ZeroDivisionError, NotImplementedError, ValueError):
        return False


def _smith_operation(x: Symbol) -> _Operation[SmithDecomposition]:
    # U M V = S holds as an identity in the parameters: at a point where U, V and S are defined and U, V invertible, the
    # monic S with its divisibility (division by a monic polynomial) is the Smith form there, so that the candidates
    # are the zeros of the determinants of U and V and the undefined points of the entries
    def compute(matrices: Sequence[ExprMatrix]) -> SmithDecomposition:
        return smith_normal_form(matrices[0], x)

    def parts(matrices: Sequence[ExprMatrix], answer: SmithDecomposition) -> list[Expr]:
        return _determinant_parts([answer.U, answer.V])

    def expressions(answer: SmithDecomposition) -> list[Expr]:
        return list(answer.S.entries) + list(answer.U.entries) + list(answer.V.entries)

    def substitute(answer: SmithDecomposition, point: _Point) -> Optional[SmithDecomposition]:
        S, U, V = _matrix_at(answer.S, point), _matrix_at(answer.U, point), _matrix_at(answer.V, point)
        return None if S is None or U is None or V is None else SmithDecomposition(S, U, V)

    def holds(generic: SmithDecomposition, computed: SmithDecomposition, matrices: Sequence[ExprMatrix]) -> bool:
        return _same_matrix(generic.S, computed.S) and _invertible(generic.U) and _invertible(generic.V)

    return _Operation(compute, parts, expressions, substitute, holds)


def _row_form_operation(form: Callable[[ExprMatrix], _Pair]) -> _Operation[_Pair]:
    """The Hermite and Popov forms ``(H, U)``: canonical, so that the
    generic form is the form at a point where ``U`` stays defined and
    invertible (its monic pivots keep their degrees)."""
    def compute(matrices: Sequence[ExprMatrix]) -> _Pair:
        return form(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: _Pair) -> list[Expr]:
        return _determinant_parts([answer[1]])

    def holds(generic: _Pair, computed: _Pair, matrices: Sequence[ExprMatrix]) -> bool:
        return _same_matrix(generic[0], computed[0]) and _invertible(generic[1])

    return _Operation(compute, parts, _pair_expressions, _pair_at, holds)


def _frobenius_operation() -> _Operation[_Pair]:
    # A P = P F holds as an identity: where P and F are defined and P invertible, F (the companion matrices of monic
    # polynomials, each dividing the next) is the Frobenius form
    def compute(matrices: Sequence[ExprMatrix]) -> _Pair:
        return frobenius_form(matrices[0])

    def parts(matrices: Sequence[ExprMatrix], answer: _Pair) -> list[Expr]:
        return _determinant_parts([answer[0]])

    def holds(generic: _Pair, computed: _Pair, matrices: Sequence[ExprMatrix]) -> bool:
        return _same_matrix(generic[1], computed[1]) and _invertible(generic[0])

    return _Operation(compute, parts, _pair_expressions, _pair_at, holds)


# ---------------------------------------------------------------------------
# the entry point

#: the answer of any operation
_Answer = Union[int, _Echelon, list[ExprMatrix], Optional[LinearSolution], LUDecomposition, Optional[_Pair], dict[Expr, int],
                _Eigenvectors, Expr, list[Expr], bool, SmithDecomposition]

_Cases = Sequence[tuple[Boolean, _Answer]]


@overload
def parametric_cases(M: ExprMatrix, operation: Literal['rank']) -> list[tuple[Boolean, int]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['rref']) -> list[tuple[Boolean, _Echelon]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['nullspace']) -> list[tuple[Boolean, list[ExprMatrix]]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['linear_solve'], *,
                     B: ExprMatrix) -> list[tuple[Boolean, Optional[LinearSolution]]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['lu']) -> list[tuple[Boolean, LUDecomposition]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['ldl']) -> list[tuple[Boolean, Optional[_Pair]]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['qr', 'jordan_form', 'frobenius_form']) -> list[tuple[Boolean, _Pair]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['eigenvalues']) -> list[tuple[Boolean, dict[Expr, int]]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['eigenvectors']) -> list[tuple[Boolean, _Eigenvectors]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['is_diagonalizable']) -> list[tuple[Boolean, bool]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['diagonalize']) -> list[tuple[Boolean, Optional[_Pair]]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['minimal_polynomial'], *,
                     x: Symbol) -> list[tuple[Boolean, Expr]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['invariant_factors'], *,
                     x: Symbol) -> list[tuple[Boolean, list[Expr]]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['smith_normal_form'], *,
                     x: Symbol) -> list[tuple[Boolean, SmithDecomposition]]: ...
@overload
def parametric_cases(M: ExprMatrix, operation: Literal['hermite_normal_form', 'popov_form'], *,
                     x: Symbol) -> list[tuple[Boolean, _Pair]]: ...


def parametric_cases(M: ExprMatrix, operation: str, *, B: Optional[ExprMatrix] = None,
                     x: Optional[Symbol] = None) -> _Cases:
    """The answers of a matrix operation for all real values of the
    parameters of the matrix (its symbols; with ``B`` those of ``B`` too;
    not ``x``): a list of ``(condition, answer)``, the cases of the
    isolated values first, ``Eq(a, 0)``, the generic one last (see the
    module documentation for the operations and the method). The answer
    of each case holds for every value of the parameters which satisfies
    its condition.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.parametric import parametric_cases
    >>> a, x = Symbol('a'), Symbol('x')
    >>> M = ExprMatrix.from_rows([[a, 0], [0, 1]])
    >>> parametric_cases(M, 'eigenvalues')
    [(Eq(a, 1), {1: 2}), (Ne(a, 1), {1: 1, a: 1})]
    >>> parametric_cases(M, 'minimal_polynomial', x=x)
    [(Eq(a, 1), x - 1), (Ne(a, 1), a + x**2 + x*(-a - 1))]

    The generic minimal polynomial of ``[[a, 1], [0, 1]]``,
    ``(x - a)*(x - 1)``, is still the minimal polynomial at ``a = 1``
    (a Jordan block): no case. Its Jordan form changes there:

    >>> N = ExprMatrix.from_rows([[a, 1], [0, 1]])
    >>> parametric_cases(N, 'minimal_polynomial', x=x)
    [(True, a + x**2 + x*(-a - 1))]
    >>> parametric_cases(N, 'jordan_form')
    [(Eq(a, 1), (ExprMatrix([[1, 0], [0, 1]]), ExprMatrix([[1, 1], [0, 1]]))), (Ne(a, 1), (ExprMatrix([[-1/(a - 1), 1], [1, 0]]), ExprMatrix([[1, 0], [0, a]])))]

    A system which has solutions at one value of ``a`` only:

    >>> A = ExprMatrix.from_rows([[1, 1], [1, 1]])
    >>> parametric_cases(A, 'linear_solve', B=ExprMatrix.column([1, a]))
    [(Eq(a, 1), LinearSolution(ExprMatrix([[1], [0]]), [ExprMatrix([[-1], [1]])])), (Ne(a, 1), None)]
    """
    excluded: frozenset[Symbol] = frozenset() if x is None else frozenset([x])
    if operation == 'rank':
        return _cases(_rank_operation(), [M], excluded)
    if operation == 'rref':
        return _cases(_rref_operation(), [M], excluded)
    if operation == 'nullspace':
        return _cases(_nullspace_operation(), [M], excluded)
    if operation == 'linear_solve':
        if B is None:
            raise ValueError("'linear_solve' needs the right-hand side B")
        if M.rows != B.rows:
            raise ValueError('%d equations and %d right-hand sides' % (M.rows, B.rows))
        return [(c, answer.value) for c, answer in _cases(_linear_solve_operation(), [M, B], excluded)]
    if operation == 'lu':
        return _cases(_lu_operation(), [M], excluded)
    if operation == 'ldl':
        return [(c, answer.value) for c, answer in _cases(_ldl_operation(), [M], excluded)]
    if operation == 'qr':
        return _cases(_qr_operation(), [M], excluded)
    if operation == 'eigenvalues':
        return _cases(_eigenvalues_operation(), [M], excluded)
    if operation == 'eigenvectors':
        return _cases(_eigenvectors_operation(), [M], excluded)
    if operation == 'jordan_form':
        return _cases(_jordan_operation(), [M], excluded)
    if operation == 'is_diagonalizable':
        return _cases(_diagonalizable_operation(), [M], excluded)
    if operation == 'diagonalize':
        return [(c, answer.value) for c, answer in _cases(_diagonalize_operation(), [M], excluded)]
    if operation == 'frobenius_form':
        return _cases(_frobenius_operation(), [M], excluded)
    if operation in ('minimal_polynomial', 'invariant_factors', 'smith_normal_form', 'hermite_normal_form', 'popov_form'):
        if x is None:
            raise ValueError("%r needs the variable x" % (operation,))
        variable = x
        if operation == 'minimal_polynomial':
            return _cases(_minimal_polynomial_operation(x), [M], excluded)
        if operation == 'smith_normal_form':
            return _cases(_smith_operation(x), [M], excluded)
        if operation == 'hermite_normal_form':
            return _cases(_row_form_operation(lambda N: hermite_normal_form(N, variable)), [M], excluded)
        if operation == 'popov_form':
            return _cases(_row_form_operation(lambda N: popov_form(N, variable)), [M], excluded)
        return _cases(_invariant_factors_operation(x), [M], excluded)
    raise ValueError('unknown operation %r' % (operation,))
