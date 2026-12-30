r"""
Logarithmic derivatives of radicals with parameters: the complete
parametric logarithmic derivative problem of the Risch algorithm.

Let ``K = k(t)`` be the field of the current level of a tower of monomials
over ``C(x)`` (a :class:`~sympy_extras.integrals.risch.risch.DifferentialExtension`)
and ``LD_Q(K) = {Dv/(n*v) : v in K*, n in ZZ, n != 0}`` the
``QQ``-vector space of the logarithmic derivatives of ``K``-radicals.
Given ``f, w1, ..., wr`` in ``K``, :func:`log_derivative_space` computes
the set of the ``c`` in ``QQ**r`` such that::

    f - c1*w1 - ... - cr*wr  is in  LD_Q(K).

That set is an affine subspace of ``QQ**r`` (``LD_Q(K)`` is a vector space
over ``QQ``), returned as a :class:`QAffine`, or ``None`` when it is empty.
With ``r == 1`` and ``w1 == Dtheta/theta`` for a hyperexponential monomial
``theta`` over ``K``, this decides the *parametric logarithmic derivative
problem* of Section 7.3 of Bronstein's book: ``n*f == Dv/v + m*w1`` for
``n, m`` in ``ZZ``, ``n != 0``, ``v`` in ``K*`` (``m/n == c1``), for which
the book gives only a heuristic (``ParametricLogarithmicDerivative``) and
refers to the structure theorems when it fails;
:func:`parametric_log_deriv_complete` returns the solution ``(n, m, v)``
with the least ``n``.

The algorithm
=============

It is the in-field recognition of logarithmic derivatives of
``k(t)``-radicals of Section 5.12 of Bronstein's book run with the
constants ``c`` as unknowns, level by level. ``g = Dv/(n*v)`` for some
``v`` in ``K*`` exactly when

1. ``g`` has no pole at a special polynomial and at most simple poles at
   the normal ones (Section 3.5: ``Dv/v`` has these poles only);
2. the residues ``r_tau`` of ``g`` at the roots ``tau`` of its normal
   denominator ``d`` are rational numbers.  Then ``g == Sum(r_tau*D(t -
   tau)/(t - tau)) + P`` with ``P`` in ``k[t]``: the proper part of ``g``
   is determined by its residues, and the polynomial part of the sum is
   ``eta*Sum(r_tau)`` in the hyperexponential case ``Dt == eta*t``,
   ``eta*(t*Sum(r_tau) + Sum(r_tau*tau))`` in the hypertangent case ``Dt ==
   eta*(t**2 + 1)`` and ``0`` for a primitive ``t``.  These sums are traces
   of elements of ``k[t]/(d)``, linear in the coefficients of ``g``
   (Euler--Jacobi: ``Sum(h(tau)/d'(tau)) == coeff(h mod d, t**(deg d - 1))``
   for a monic square-free ``d``);
3. ``P`` is the logarithmic derivative of a radical of a product of
   special polynomials and of an element of ``k``: ``P`` in ``k`` and in
   ``LD_Q(k)`` for a primitive ``t``; ``P`` in ``k`` and in ``LD_Q(k) +
   QQ*eta`` for a hyperexponential ``t``; ``P == a + b*t`` with ``b/(2*eta)``
   in ``QQ`` and ``a`` in ``LD_Q(k)`` for a hypertangent ``t`` with
   ``sqrt(-1)`` not in ``k`` (the special polynomial ``t**2 + 1``), and
   ``b/eta`` in ``QQ`` and ``a`` in ``LD_Q(k) + QQ*sqrt(-1)*eta`` when
   ``sqrt(-1)`` is in ``k`` (the special polynomials ``t - sqrt(-1)`` and
   ``t + sqrt(-1)``); ``P == 0`` over ``C(x)``.

Conditions 1 and 3 are linear equations over ``k`` for the constants
``c`` (and the auxiliary rational unknowns ``b/(2*eta)``, ...), whose
constant solutions are given by ``ConstantSystem`` (Section 7.1) and
whose rational solutions by writing the constants in a basis over
``QQ`` (:func:`rational_constant_solutions`).  Condition 2 is linear
too: where no ``w_j`` has a pole, the residues are those of ``f`` and are
tested with the Rothstein--Trager resultant; at the other poles the
denominator is factored over ``k`` and the residue ``(rho_0 - Sum(c_j*rho_j))
mod p`` must be a rational constant ``q_p`` for each irreducible factor
``p`` (the residues at conjugate roots are conjugate, so one rational
value per factor).  Condition 3 recurses into ``k`` with the new
unknowns, down to ``C(x)``.

Behaviour decisions
===================

* The parameters of the integrand (symbols other than the variable and the
  generators of the tower) are generic: transcendental over ``QQ``, so
  that ``y*c == 1`` has no rational solution ``c``.  At special values of
  them (``y`` an integer) the answer may differ, as in the rest of the
  Risch algorithm (``ConstantSystem`` divides by expressions in them).
* Numerical constants are written in a basis over ``QQ`` only when that
  is a theorem (:mod:`~sympy_extras.integrals.risch.constants`): ``I``
  and the square roots of the integers exactly; the exponentials of
  algebraic numbers (Lindemann--Weierstrass); ``pi`` and the logarithms
  of rational numbers, in linear forms (Baker's theorem: ``log(2)``,
  ``log(3)`` and ``pi`` are linearly independent over the algebraic
  numbers, ``log(4) == 2*log(2)``); the powers of one transcendental
  number.  An equation which needs more (``pi`` and ``E``, whose linear
  independence over ``QQ`` is an open problem, Euler's constant, not
  known to be irrational) raises ``NotImplementedError``, unless
  ``settings.assume_schanuel`` is on (Schanuel's conjecture decides it).
* The hidden relations between the constants (``E == exp(1/2)**2``,
  ``log(4) == 2*log(2)``) are removed from ``f``, the ``w_j`` and the
  derivations of the tower together before anything is factored
  (:func:`normal_tower`), and the factorizations keep that normal form
  (the kernels of the constants are symbols while they go through
  expressions): the residues at the roots of ``t - exp(1/2)`` and of
  ``t**2 - E`` are then compared at the same places.

This module is original code (no part of it is ported from SymPy).

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Section 3.5 (normal and special
   polynomials), 4.4 (residues), 5.12 (recognizing logarithmic derivatives
   of ``k(t)``-radicals), 7.1 (``ConstantSystem``), 7.3 (the parametric
   logarithmic derivative problem), 9.3 (the structure theorems).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
>>> from sympy_extras.integrals.risch.logderivative import log_derivative_space
>>> x, t = symbols('x t')
>>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1/x, t)],
...     exts=['log'], extargs=[x])
>>> R = RationalFunction.from_expr

``1/(x + 1) - c*1`` is the logarithmic derivative of ``x + 1`` for ``c == 0``
only (over ``QQ(x, log(x))``; the heuristic of the book fails on it):

>>> log_derivative_space(R(1/(x + 1)), [RationalFunction.from_int(1)], DE)
QAffine(point=(0,), basis=())
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import I, ImaginaryUnit, Integer
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Symbol
from .polymatrix import FieldMatrix
from .risch import (DecrementLevel, DifferentialExtension, derivation, frac_in, splitfactor, unique_dummy)
from .constants import is_algebraic_generator, normalize_constants, rational_equations as _rational_equations
from .tower import RationalFunction, TowerPoly

__all__ = ['QAffine', 'rational_equations', 'rational_constant_solutions', 'field_constants', 'irreducible_factors',
           'field_factors', 'log_derivative_space', 'normal_tower', 'parametric_log_deriv_complete']

Fraction2 = tuple[TowerPoly, TowerPoly]
QVector = tuple[Fraction, ...]

_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)


# ---------------------------------------------------------------------
# affine subspaces of QQ**n

class QAffine:
    """A nonempty affine subspace ``point + span(basis)`` of ``QQ**dim``,
    the basis linearly independent.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.risch.logderivative import QAffine
    >>> S = QAffine(2, (Fraction(1), Fraction(0)), ((Fraction(0), Fraction(1)),))
    >>> S.project(1)
    QAffine(point=(1,), basis=())
    """

    __slots__ = ('dim', 'point', 'basis')

    def __init__(self, dim: int, point: QVector, basis: Sequence[QVector]) -> None:
        self.dim: Final[int] = dim
        self.point: Final[QVector] = point
        self.basis: Final[tuple[QVector, ...]] = tuple(basis)

    @staticmethod
    def full(dim: int) -> QAffine:
        """The whole of ``QQ**dim``."""
        zero = Fraction(0)
        one = Fraction(1)
        return QAffine(dim, tuple(zero for _ in range(dim)),
                       [tuple(one if i == j else zero for j in range(dim)) for i in range(dim)])

    def project(self, r: int) -> QAffine:
        """The projection on the first ``r`` coordinates."""
        return QAffine(r, self.point[:r], _independent([v[:r] for v in self.basis], r))

    def compose(self, inner: QAffine) -> QAffine:
        """The image of ``inner`` (a subspace of the coordinates of the
        basis) under ``lam -> point + Sum(lam_i*basis_i)``."""
        if inner.dim != len(self.basis):
            raise ValueError('the dimensions do not match')

        def image(lam: QVector, origin: bool) -> QVector:
            out = list(self.point) if origin else [Fraction(0)]*self.dim
            for li, b in zip(lam, self.basis):
                if li:
                    for k in range(self.dim):
                        out[k] += li*b[k]
            return tuple(out)
        return QAffine(self.dim, image(inner.point, True),
                       _independent([image(v, False) for v in inner.basis], self.dim))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, QAffine) and (self.dim, self.point, self.basis) == \
            (other.dim, other.point, other.basis)

    def __hash__(self) -> int:
        return hash((self.dim, self.point, self.basis))

    def __repr__(self) -> str:
        def vec(v: QVector) -> str:
            return '(' + ', '.join(str(q) for q in v) + (',)' if len(v) == 1 else ')')
        return 'QAffine(point=%s, basis=(%s))' % (vec(self.point),
            ', '.join(vec(b) for b in self.basis) + (',' if len(self.basis) == 1 else ''))


def _rref(rows: list[list[Fraction]], ncols: int) -> tuple[list[list[Fraction]], list[int]]:
    """The reduced row echelon form over ``QQ`` of the first ``ncols``
    columns (the other columns carried along) and the pivot columns."""
    rows = [list(r) for r in rows]
    pivots: list[int] = []
    k = 0
    for j in range(ncols):
        p = next((i for i in range(k, len(rows)) if rows[i][j]), None)
        if p is None:
            continue
        rows[k], rows[p] = rows[p], rows[k]
        inv = 1/rows[k][j]
        rows[k] = [e*inv for e in rows[k]]
        for i in range(len(rows)):
            if i != k and rows[i][j]:
                m = rows[i][j]
                rows[i] = [a - m*b for a, b in zip(rows[i], rows[k])]
        pivots.append(j)
        k += 1
        if k == len(rows):
            break
    return rows, pivots


def _independent(vectors: Sequence[QVector], dim: int) -> list[QVector]:
    """A basis of the span of ``vectors``."""
    if not vectors:
        return []
    rows, pivots = _rref([list(v) for v in vectors], dim)
    return [tuple(rows[i]) for i in range(len(pivots))]


def _q_solve(equations: Sequence[tuple[Sequence[Fraction], Fraction]], n: int) -> Optional[QAffine]:
    """The rational solutions of the linear equations ``Sum(a_j*c_j) == b``
    (each given as ``(a, b)``), ``None`` when they are inconsistent."""
    if not equations:
        return QAffine.full(n)
    rows, pivots = _rref([list(a) + [b] for a, b in equations], n)
    for row in rows[len(pivots):]:
        if row[n]:
            return None
    point = [Fraction(0)]*n
    for i, j in enumerate(pivots):
        point[j] = rows[i][n]
    basis: list[QVector] = []
    for free in range(n):
        if free in pivots:
            continue
        v = [Fraction(0)]*n
        v[free] = Fraction(1)
        for i, j in enumerate(pivots):
            v[j] = -rows[i][free]
        basis.append(tuple(v))
    return QAffine(n, tuple(point), basis)


# ---------------------------------------------------------------------
# rational solutions of linear systems over the constants

def _is_algebraic(g: Expr) -> bool:
    """``I`` or the square root of an integer: the algebraic generators of
    the field (see :mod:`~sympy_extras.integrals.risch.tower`)."""
    return is_algebraic_generator(g)


def rational_equations(row: Sequence[RationalFunction], rhs: RationalFunction
                       ) -> list[tuple[list[Fraction], Fraction]]:
    """The equations over ``QQ`` equivalent to ``Sum(row[j]*c_j) == rhs``
    for rational ``c_j``, the entries constants: the coefficients of the
    monomials of the constants once the denominators are cleared and the
    numerical constants written in the normal form of
    :mod:`~sympy_extras.integrals.risch.constants`.

    The monomials in the parameters, ``I`` and the square roots of the
    integers are independent over ``QQ`` (the parameters are generic); the
    numerical constants are split where a theorem proves the linear
    independence of their monomials (Lindemann--Weierstrass for the
    exponentials of algebraic numbers, Baker for ``pi`` and the logarithms
    of rational numbers); otherwise ``NotImplementedError`` is raised
    (see :func:`~sympy_extras.integrals.risch.constants.independence_obstacle`).

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.logderivative import rational_equations
    >>> y = symbols('y')
    >>> R = RationalFunction.from_expr
    >>> sorted(rational_equations([R(1 + y), R(sqrt(2))], R(3 + 2*y)))
    [([Fraction(0, 1), Fraction(1, 1)], Fraction(0, 1)), ([Fraction(1, 1), Fraction(0, 1)], Fraction(2, 1)), ([Fraction(1, 1), Fraction(0, 1)], Fraction(3, 1))]
    """
    return _rational_equations(row, rhs)


def rational_constant_solutions(rows: Sequence[Sequence[RationalFunction]], rhs: Sequence[RationalFunction],
                                n: int, DE: DifferentialExtension) -> Optional[QAffine]:
    """
    The rational solutions ``c`` in ``QQ**n`` of the linear system
    ``Sum(rows[i][j]*c_j) == rhs[i]`` over the field of the current level.

    ``ConstantSystem`` (Section 7.1 of Bronstein's book) gives an
    equivalent system over the constants, written in a basis over ``QQ`` by
    :func:`rational_equations`.  ``None`` when there is no solution.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
    >>> from sympy_extras.integrals.risch.logderivative import rational_constant_solutions
    >>> x, y = symbols('x y')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x)])
    >>> R = RationalFunction.from_expr

    ``x*c1 + y*c2 == x`` and ``y*c1 + c2 == 2``:

    >>> rational_constant_solutions([[R(x), R(y)]], [R(x)], 2, DE)
    QAffine(point=(1, 0), basis=())
    >>> one, two = RationalFunction.from_int(1), RationalFunction.from_int(2)
    >>> rational_constant_solutions([[R(y), one]], [two], 2, DE)
    QAffine(point=(0, 2), basis=())
    """
    if not rows:
        return QAffine.full(n)
    if n == 0:
        return QAffine.full(0) if all(v.is_zero for v in rhs) else None
    # the numerical constants in their normal form (log(4) is 2*log(2),
    # E is exp(1/2)**2 next to exp(1/2)), so that the elimination does not
    # divide by a hidden zero
    flat = normalize_constants([e for r in rows for e in r] + list(rhs), DE.T)
    normal_rows = [flat[i*n:(i + 1)*n] for i in range(len(rows))]
    A = FieldMatrix.from_rows(normal_rows, cols=n)
    u = FieldMatrix.column(flat[len(rows)*n:])
    from .prde import constant_system
    B, v = constant_system(A, u, DE)
    if any(e.has(*DE.T) for e in v):
        # Ax == u has no constant solution
        return None
    equations: list[tuple[list[Fraction], Fraction]] = []
    for i in range(B.rows):
        equations.extend(rational_equations([B[i, j] for j in range(n)], v[i, 0]))
    return _q_solve(equations, n)


# ---------------------------------------------------------------------
# polynomials of k[t]

def _top(DE: DifferentialExtension) -> int:
    """The index into DE.T of the current level."""
    return len(DE.T) + DE.level


def field_constants(DE: DifferentialExtension, elements: Sequence[RationalFunction]) -> tuple[Expr, ...]:
    """The algebraic generators (``I``, ``sqrt(2)``, ...) of the constant
    field of the current level extended by ``elements``."""
    found: set[Expr] = set()
    for e in elements:
        found.update(g for g in e.gens if _is_algebraic(g))
    for d in DE.D[:_top(DE) + 1]:
        for c in d.rep:
            found.update(g for g in c.gens if _is_algebraic(g))
    return tuple(sorted(found, key=str))


def irreducible_factors(p: TowerPoly, DE: DifferentialExtension, algebraic: Sequence[Expr]
                        ) -> list[tuple[TowerPoly, int]]:
    """
    The monic irreducible factors over ``k`` of ``p`` in ``k[t]``, ``k``
    the field of the lower levels with the algebraic constants
    ``algebraic``, with their multiplicities.

    The polynomial is factored over ``QQ(algebraic)`` as a polynomial in all
    its generators (an irreducible polynomial of positive degree in ``t`` is
    irreducible over the field of the others by Gauss's lemma).

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.logderivative import irreducible_factors
    >>> x = symbols('x')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x)])
    >>> irreducible_factors(TowerPoly.from_expr(x**3 + x, x), DE, ())
    [(TowerPoly(x, x), 1), (TowerPoly(x**2 + 1, x), 1)]
    >>> irreducible_factors(TowerPoly.from_expr(x**3 + x, x), DE, (I,))
    [(TowerPoly(x, x), 1), (TowerPoly(x - I, x), 1), (TowerPoly(x + I, x), 1)]
    """
    t = DE.t
    # the kernels of the constants (exp(1/2), log(2)) as symbols: the
    # factorization goes through expressions, where exp(1/2)**2 of the
    # normal form of the constants would become the kernel E again
    p, back = _protected(p)
    numer, _ = p.as_expr().as_numer_denom()
    factors: list[tuple[Expr, int]]
    if algebraic:
        from sympy_extras.polys.numberfieldpolys import ext_factor_list_expr
        from sympy_extras.polys.polyerrors import CoercionFailed
        from sympy_extras.core.function import expand
        try:
            _, factors = ext_factor_list_expr(expand(numer), (), list(algebraic))
        except CoercionFailed as e:
            # (the callers pass the algebraic numbers of the field, see
            # field_constants(): an algebraic number of p outside
            # QQ(algebraic), or one which is not I or a square root)
            raise NotImplementedError('the factorization of %s over QQ(%s) failed: %s' % (
                p, ', '.join(str(a) for a in algebraic), e))
    else:
        from sympy_extras.polys.polytools import factor_list
        _, found = factor_list(numer)
        factors = []
        for g, kk in found:
            if not isinstance(kk, Integer):
                # (factor_list() gives Integer multiplicities)
                raise TypeError('the multiplicity %s of the factor %s is not an integer' % (kk, g))
            factors.append((g, kk.p))
    out: list[tuple[TowerPoly, int]] = []
    for g, k in factors:
        if t not in g.free_symbols:
            continue
        q = TowerPoly.from_expr(g, t)
        if q.degree(t) <= 0:
            continue
        if back:
            q = q.new([c.xreplace(back) for c in q.rep])
        out.append((q.monic(), k))
    check = TowerPoly.one(t)
    for q, k in out:
        check = check*q**k
    if back:
        p = p.new([c.xreplace(back) for c in p.rep])
    if check != p.monic():
        # a consistency check: the factors over QQ(algebraic) of the
        # numerator, with the constants of the coefficients as variables,
        # multiply to the monic p
        raise NotImplementedError('the factorization of %s over the tower failed: the product of the factors %s '
                                  'is not the polynomial' % (p, [q.as_expr() for q, _ in out]))
    return out


def _protected(p: TowerPoly) -> tuple[TowerPoly, dict[Expr, RationalFunction]]:
    """``p`` with the generators of its coefficients which are neither
    symbols nor algebraic numbers replaced by dummies, and the rule which
    restores them."""
    kernels = sorted({g for c in p.rep for g in c.gens if not isinstance(g, Symbol) and not _is_algebraic(g)},
                     key=str)
    if not kernels:
        return p, {}
    dummies = [unique_dummy('kernel') for _ in kernels]
    forward = {g: RationalFunction.generator(d) for g, d in zip(kernels, dummies)}
    back: dict[Expr, RationalFunction] = {d: RationalFunction.generator(g) for g, d in zip(kernels, dummies)}
    return p.new([c.xreplace(forward) for c in p.rep]), back


def field_factors(e: Expr) -> tuple[Expr, list[tuple[Expr, Expr]]]:
    """The coefficient and the irreducible factors with their
    multiplicities of the polynomial expression ``e`` over the number field
    of its algebraic numbers (``I`` and square roots of integers):
    ``NotImplementedError`` when the factorization fails.

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.integrals.risch.logderivative import field_factors
    >>> x = symbols('x')
    >>> field_factors(x**2 + 2*I*x - 1)
    (1, [(x + I, 2)])
    >>> field_factors(2*x**2 - 2)
    (2, [(x - 1, 1), (x + 1, 1)])
    """
    from sympy_extras.core.function import expand
    from sympy_extras.polys.numberfieldpolys import ext_factor_list_expr
    from sympy_extras.polys.polyerrors import CoercionFailed
    atoms: set[Expr] = set()
    for a in e.atoms(ImaginaryUnit, Pow):
        if isinstance(a, Expr) and _is_algebraic(a):
            atoms.add(a)
    if not atoms:
        # over QQ (the number field layer refuses a field without an
        # algebraic number: "no algebraic coefficients")
        from sympy_extras.polys.polytools import factor_list
        c, found = factor_list(e)
        return c, list(found)
    try:
        c, factors = ext_factor_list_expr(expand(e), (), sorted(atoms, key=str))
    except CoercionFailed as error:
        raise NotImplementedError('the factorization of %s failed: %s' % (e, error))
    return c, [(g, Integer(k)) for g, k in factors]


def _trace(h: TowerPoly, d: TowerPoly) -> RationalFunction:
    """``Sum(h(tau))`` over the roots ``tau`` of the monic square-free
    ``d`` (Euler--Jacobi: ``Sum(g(tau)/d'(tau))`` is the coefficient of
    ``t**(deg(d) - 1)`` of ``g mod d``)."""
    n = d.degree()
    return (h*d.diff()).rem(d).nth(n - 1)


def _rational_residues(h: TowerPoly, d: TowerPoly) -> bool:
    """Whether ``h(tau)`` is a rational number at every root ``tau`` of the
    monic square-free ``d`` (``deg(h) < deg(d)``): the Rothstein--Trager
    resultant ``res_t(d, z - h)`` has rational coefficients and rational
    roots only."""
    from .rde import _rational_roots
    z = unique_dummy('z')
    zt = TowerPoly.ground(RationalFunction.generator(z), d.gen)
    R = d.resultant(zt - h)
    chi = TowerPoly.from_element(R, z)
    if chi is None or chi.degree() < 1:
        return False
    chi = chi.monic()
    if not all(c.is_rational for c in chi.all_coeffs()):
        return False
    return len(_rational_roots(chi)) == chi.degree()


def _fraction(e: RationalFunction, DE: DifferentialExtension) -> Fraction2:
    return frac_in(e, DE.t, cancel=True)


def _combine(parts: Sequence[RationalFunction], coefficients: Sequence[Fraction]) -> RationalFunction:
    total = _ZERO
    for p, c in zip(parts, coefficients):
        if c:
            total = total + p*RationalFunction.from_fraction(c)
    return total


def _substituted(f: RationalFunction, ws: Sequence[RationalFunction], S: QAffine
                 ) -> tuple[RationalFunction, list[RationalFunction]]:
    """``f - Sum(c_j*w_j)`` with ``c == point + Sum(lam_i*basis_i)``, as
    ``f' - Sum(lam_i*w'_i)``."""
    return f - _combine(ws, S.point), [_combine(ws, b) for b in S.basis]


def _substituted_polys(P0: TowerPoly, Ps: Sequence[TowerPoly], S: QAffine) -> tuple[TowerPoly, list[TowerPoly]]:
    def comb(v: QVector) -> TowerPoly:
        total = TowerPoly.zero(P0.gen)
        for p, c in zip(Ps, v):
            if c:
                total = total + p.mul_ground(RationalFunction.from_fraction(c))
        return total
    return P0 - comb(S.point), [comb(b) for b in S.basis]


# ---------------------------------------------------------------------
# the space of the parameters

def log_derivative_space(f: RationalFunction, ws: Sequence[RationalFunction], DE: DifferentialExtension,
                         algebraic: Optional[Sequence[Expr]] = None) -> Optional[QAffine]:
    r"""
    The rational ``c`` such that ``f - Sum(c_j*ws[j])`` is the logarithmic
    derivative of a ``K``-radical, ``K`` the field of the current level of
    ``DE``: an affine subspace of ``QQ**len(ws)``, or ``None`` when there is
    none (a proof, up to the generic values of the parameters: see the
    module docstring).

    ``algebraic`` are the algebraic generators of the constant field
    (``I``, ``sqrt(2)``, ...); by default those of the tower up to the
    current level, of ``f`` and of ``ws``.

    Raises ``NotImplementedError`` for monomials other than primitive,
    hyperexponential and hypertangent ones, and when a factorization or a
    ``QQ``-basis of the constants is not available.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
    >>> from sympy_extras.integrals.risch.logderivative import log_derivative_space
    >>> x, y, t = symbols('x y t')
    >>> R = RationalFunction.from_expr
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x)])

    ``3/(2*x) - c*(1/x)`` has a rational residue for every ``c``, and
    ``-y/x - c*1`` for none (``y`` is a generic parameter):

    >>> log_derivative_space(R(3/(2*x)), [R(1/x)], DE)
    QAffine(point=(3/2,), basis=((1,),))
    >>> log_derivative_space(R(-y/x), [RationalFunction.from_int(1)], DE) is None
    True

    Over ``QQ(x, log(x))``, ``1/x + 2*y/x`` is ``c1*(1/x) + c2*(y/x)`` up to a
    logarithmic derivative exactly when ``c2 == 2``:

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1/x, t)],
    ...     exts=['log'], extargs=[x])
    >>> log_derivative_space(R(1/x + 2*y/x), [R(1/x), R(y/x)], DE)
    QAffine(point=(1, 2), basis=((1, 0),))
    """
    f, nws, DE = normal_tower(f, ws, DE)
    if algebraic is None:
        algebraic = field_constants(DE, [f] + nws)
    return _space(f, nws, DE, tuple(algebraic))


def normal_tower(f: RationalFunction, ws: Sequence[RationalFunction], DE: DifferentialExtension
                 ) -> tuple[RationalFunction, list[RationalFunction], DifferentialExtension]:
    """
    ``f``, ``ws`` and the tower with their numerical constants in the joint
    normal form of :func:`~sympy_extras.integrals.risch.constants.normalize_constants`
    (``E == exp(1/2)**2`` next to ``exp(1/2)``, ``log(4) == 2*log(2)``): the
    in-field algorithms factor, divide and take residues in the field, where
    hidden relations between its generators would be missed.  The tower is
    ``DE`` itself when its derivations do not change, otherwise a copy at
    the same level.

    >>> from sympy_extras.core import symbols, E, Rational
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
    >>> from sympy_extras.integrals.risch.logderivative import normal_tower
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(E*t, t)])
    >>> f, ws, DE2 = normal_tower(RationalFunction.from_expr(exp(Rational(1, 2))), [], DE)

    ``Dt == E*t`` becomes ``Dt == exp(1/2)**2*t`` (printed ``E*t``):

    >>> DE.D[1].LC().gens, DE2.D[1].LC().gens
    ((E,), (exp(1/2),))
    """
    coefficients = [c for d in DE.D for c in d.rep]
    flat = normalize_constants([f] + list(ws) + coefficients, DE.T)
    nf, nws, normal = flat[0], flat[1:len(ws) + 1], flat[len(ws) + 1:]
    if all(a == b for a, b in zip(coefficients, normal)):
        return nf, nws, DE
    D: list[TowerPoly] = []
    k = 0
    for d in DE.D:
        D.append(d.new(normal[k:k + len(d.rep)]))
        k += len(d.rep)
    copy = DifferentialExtension.manual(D, exts=DE.exts, extargs=DE.extargs, Tfuncs=DE.Tfuncs,
                                        backsubs=DE.backsubs, x=DE.x, T=DE.T)
    while copy.level > DE.level:
        copy.decrement_level()
    return nf, nws, copy


def _space(f: RationalFunction, ws: list[RationalFunction], DE: DifferentialExtension,
           algebraic: tuple[Expr, ...]) -> Optional[QAffine]:
    case = DE.case
    if case not in ('base', 'primitive', 'exp', 'tan'):
        raise NotImplementedError("The logarithmic derivatives of radicals are not implemented for "
            "the %s case." % case)
    t = DE.t
    r = len(ws)
    outer = QAffine.full(r)

    # 1. No pole at the special polynomials, no multiple normal pole: the
    # numerator l*g of g == f - Sum(c_j*w_j) over the common denominator l
    # vanishes modulo Z == l/radical(normal part of l).
    fa, fd = _fraction(f, DE)
    fracs = [_fraction(w, DE) for w in ws]
    l = fd
    for _, wd in fracs:
        l = l.lcm(wd)
    l = l.monic()
    ln, ls = splitfactor(l, DE)
    Z = ls*ln.gcd(ln.diff())
    if Z.degree() > 0:
        R0 = (fa*l.quo(fd)).rem(Z)
        Rs = [(wa*l.quo(wd)).rem(Z) for wa, wd in fracs]
        rows = [[Rj.nth(i) for Rj in Rs] for i in range(Z.degree())]
        rhs = [R0.nth(i) for i in range(Z.degree())]
        S = rational_constant_solutions(rows, rhs, r, DE)
        if S is None:
            return None
        f, ws = _substituted(f, ws, S)
        outer = S
        fa, fd = _fraction(f, DE)
        fracs = [_fraction(w, DE) for w in ws]
    s = len(ws)

    # 2. the residues at the simple normal poles, and the polynomial parts
    d = fd
    for _, wd in fracs:
        d = d.lcm(wd)
    d = d.monic()
    Ps: list[TowerPoly] = []
    Us: list[TowerPoly] = []
    for a, den in [(fa, fd)] + fracs:
        P, U = (a*d.quo(den)).div(d)
        Ps.append(P)
        Us.append(U)
    rows = []
    rhs = []
    aux = 0          # the auxiliary unknowns, after the s parameters
    aux_rows: list[list[RationalFunction]] = []   # their coefficients, row by row
    if d.degree() > 0:
        Dd = derivation(d, DE)
        inv = Dd.invert(d)
        rho = [(U*inv).rem(d) for U in Us]
        df = d
        for rj in rho[1:]:
            df = df.gcd(rj)
        df = df.monic()
        dw = d.quo(df)
        if df.degree() > 0 and not _rational_residues(rho[0].rem(df), df):
            # the residues of f where no w_j has a pole are not all rational
            return None
        if dw.degree() > 0:
            for p, _ in irreducible_factors(dw, DE, algebraic):
                h = [rj.rem(p) for rj in rho]
                for e in range(1, p.degree()):
                    rows.append([hi.nth(e) for hi in h[1:]])
                    aux_rows.append([])
                    rhs.append(h[0].nth(e))
                rows.append([hi.nth(0) for hi in h[1:]])
                aux_rows.append([_ZERO]*aux + [_ONE])
                rhs.append(h[0].nth(0))
                aux += 1
        if case == 'exp':
            eta = DE.d.quo(TowerPoly.monomial(t, 1)).as_element()
            for j, rj in enumerate(rho):
                Ps[j] = Ps[j] - TowerPoly.ground(eta*_trace(rj, d), t)
        elif case == 'tan':
            eta = DE.d.quo(TowerPoly.from_list([1, 0, 1], t)).as_element()
            tt = TowerPoly.monomial(t, 1)
            for j, rj in enumerate(rho):
                corr = TowerPoly.from_list([eta*_trace(rj, d), eta*_trace((tt*rj).rem(d), d)], t)
                Ps[j] = Ps[j] - corr

    # 3. the polynomial part: the logarithmic derivative of a radical of
    # special polynomials and of an element of k
    has_i = I in algebraic
    degree = max([P.degree() for P in Ps] + [0])
    low = 1 if case in ('primitive', 'exp') else 2 if case == 'tan' else 0
    for e in range(low, degree + 1):
        rows.append([P.nth(e) for P in Ps[1:]])
        aux_rows.append([])
        rhs.append(Ps[0].nth(e))
    eta_tan = _ZERO
    if case == 'tan':
        eta_tan = DE.d.quo(TowerPoly.from_list([1, 0, 1], t)).as_element()
        # P[1] == b == (2*e)*eta (e == the exponent of t**2 + 1 over n), or
        # (e1 + e2)*eta with sqrt(-1) in k
        rows.append([P.nth(1) for P in Ps[1:]])
        aux_rows.append([_ZERO]*aux + [eta_tan if has_i else eta_tan*2])
        rhs.append(Ps[0].nth(1))
        aux += 1
    full_rows = [row + (arow + [_ZERO]*(aux - len(arow))) for row, arow in zip(rows, aux_rows)]
    S2 = rational_constant_solutions(full_rows, rhs, s + aux, DE)
    if S2 is None:
        return None
    S = S2.project(s)
    P0, Pl = _substituted_polys(Ps[0], Ps[1:], S)
    outer = outer.compose(S)
    if case == 'base':
        return outer

    # 4. recursion into k
    f1 = P0.nth(0)
    ws1 = [P.nth(0) for P in Pl]
    if case == 'exp':
        ws1.append(DE.d.quo(TowerPoly.monomial(t, 1)).as_element())
    elif case == 'tan' and has_i:
        ws1.append(eta_tan*RationalFunction.generator(I))
    with DecrementLevel(DE):
        f1 = _down(f1, DE)
        ws1 = [_down(w, DE) for w in ws1]
        S3 = _space(f1, ws1, DE, algebraic)
    if S3 is None:
        return None
    return outer.compose(S3.project(len(Pl)))


def _down(e: RationalFunction, DE: DifferentialExtension) -> RationalFunction:
    """An element of the field of the level below, checked."""
    if e.has(*DE.T[_top(DE) + 1:]):
        raise ValueError('%s is not in the field of the level below' % (e,))
    return e


# ---------------------------------------------------------------------
# the parametric logarithmic derivative problem

def parametric_log_deriv_complete(fa: TowerPoly, fd: TowerPoly, wa: TowerPoly, wd: TowerPoly,
                                  DE: DifferentialExtension) -> Optional[tuple[int, int, RationalFunction]]:
    """
    The parametric logarithmic derivative problem (Section 7.3 of
    Bronstein's book), decided: a solution ``(n, m, v)`` of ``n*f == Dv/v +
    m*w`` with ``n > 0`` the least, ``m`` in ``ZZ`` and ``v`` in ``K*``, or
    ``None`` when there is none.

    ``m/n`` is the point of :func:`log_derivative_space` (unique when ``w``
    is the logarithmic derivative ``Dtheta/theta`` of a monomial ``theta``
    over ``K``: otherwise ``w`` would be in ``LD_Q(K)`` and ``theta``
    algebraic over ``K``, Theorem 5.1.2); ``n`` and ``v`` are then those of
    :func:`~sympy_extras.integrals.risch.prde.is_log_deriv_k_t_radical_in_field`
    for ``N*f - M*w``, ``m/n == M/N`` in lowest terms (``n == lcm(N, n0)``
    for the least ``n0`` with ``n0*(f - (m/n)*w)`` in ``LD(K)``).  When
    ``w`` is itself in ``LD_Q(K)`` (no monomial over ``K``, which the
    callers never pass) ``m/n`` is not unique: the solution returned is one
    of them, its ``n`` the least for that ``m/n``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.logderivative import parametric_log_deriv_complete
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1/x, t)],
    ...     exts=['log'], extargs=[x])
    >>> P = lambda e: TowerPoly.from_expr(e, t)
    >>> parametric_log_deriv_complete(P(1), P(x + 1), P(1), P(1), DE)
    (1, 0, x + 1)
    """
    from .prde import is_log_deriv_k_t_radical_in_field
    f = fa.as_element()/fd.as_element()
    w = wa.as_element()/wd.as_element()
    # (the constants in their normal form, for the confirmation below too)
    f, (w,), DE = normal_tower(f, [w], DE)
    S = log_derivative_space(f, [w], DE)
    if S is None:
        return None
    c = S.point[0]
    M, N = c.numerator, c.denominator
    ga, gd = _fraction(f*N - w*M, DE)
    found = is_log_deriv_k_t_radical_in_field(ga, gd, DE)
    if found is None:
        raise NotImplementedError("parametric_log_deriv_complete(): the logarithmic derivative found for "
            "m/n == %s was not confirmed." % c)
    Q, v = found
    if Q <= 0 or v.is_zero:
        raise NotImplementedError("parametric_log_deriv_complete(): unexpected radical %s, %s." % (Q, v))
    return (Q*N, Q*M, v)

