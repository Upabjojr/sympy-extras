r"""Quadratic Diophantine equations in three or more unknowns, and local
obstructions.

A quadratic polynomial with integer coefficients is written ``F(x) =
x^t*A*x/2 + b.x + c`` with the Hessian ``A`` (an integer symmetric matrix
of even diagonal). :func:`solve_quadratic` finds every integer zero of
``F`` in the cases where they are a finite set or a finite union of
polynomial families, and proves that there is none where it can:

1. **Kernel.** Unimodular column operations give ``U`` (``det U = +-1``)
   with ``A*U = [H | 0]``: the last ``n - r`` columns of ``U`` span the
   integer kernel of ``A``, and in ``x = U*(y, w)`` the form depends on
   ``y`` (``r`` unknowns) only. If ``b`` is not orthogonal to the kernel,
   another unimodular change of ``w`` makes ``F = G(y) + g*w1`` with ``g``
   the gcd of the linear coefficients of ``w``: the solutions are ``w1 =
   -G(y)/g`` with the other ``w`` free and ``y`` in the classes modulo
   ``g`` where ``G(y) = 0`` modulo ``g``, ``y = y0 + g*s``: a polynomial
   family for each class (``x**2 + y**2 + z = 7`` is ``z = 7 - x**2 -
   y**2``). Otherwise the equation in ``y`` alone is solved (binary
   quadratics by :mod:`~sympy_extras.solvers.diophantine`, recursively for
   three unknowns and more) and ``w`` is free.
2. **Centre.** A nondegenerate ``A`` has the centre ``x0 = -A^-1*b`` and
   ``F(x) = Q(x - x0) - m`` with ``Q(v) = v^t*A*v/2``, ``m = -F(x0)``.

   * A definite form bounds the solutions: they are enumerated in the
     ellipsoid, the range of each coordinate from the projection of the
     ellipsoid of the remaining ones (``|z_0 - z*_0|**2 <= 2*R*(A^-1)_00``,
     Fincke and Pohst's enumeration), which is complete.
   * ``m = 0``: a cone with the vertex ``x0``. In three unknowns its
     integer points are ``x0 + u/D`` (``D`` the denominator of ``x0``) for
     the integer zeros ``u = k*F_i(p, q)`` of ``Q``
     (:func:`~sympy_extras.solvers.conics.cone_families`) with ``u = -D*x0``
     modulo ``D``: the classes of ``(k, p, q)`` modulo ``D`` where this
     holds are listed, each a polynomial family.

     In four unknowns (task DQ of the solvers round) a primitive zero
     ``P`` of ``Q`` (a small one, or one of a hyperplane section, a conic:
     :func:`~sympy_extras.solvers.conics.cone_point`) is the first vector
     of a unimodular basis on which ``Q = g*y1*y2 + c*y2**2 + y2*(m3*y3 +
     m4*y4) + R(y3, y4)``, so that ``Q = 0`` is ``u*W = S(y3, y4)`` with
     ``u = y2``, ``W = g*y1 + c*y2 + m3*y3 + m4*y4``, ``S = -R``. When the
     discriminant of ``S`` is a square, ``S = r0*L1*L2`` and the solutions
     are ``u = d1*p*r``, ``W = (r0/d1)*q*s``, ``L1 = p*s``, ``L2 = q*r``
     for the divisors ``d1`` of ``r0`` (every rank-one matrix of integers
     is a column times a row; ``d1 = gcd(u, r0)``). Otherwise, when the
     primitive part of ``S`` is the norm form of an order inside a
     maximal order ``O`` of class number 1 (Gaussian integers for
     ``x**2 + y**2 + z**2 = w**2``), they are ``u = d1*k*N(alpha)``, ``W =
     (r1/d1)*k*N(beta)``, ``y3 + y4*w = k*alpha*beta`` (``alpha = p +
     q*w0``, ``beta = r + s*w0`` in ``O``: in a principal ideal domain
     ``gcd(u, gamma)`` has the norm ``u`` when ``u``, ``W`` and ``gamma``
     have no common factor). The coordinates are then polynomials with
     rational coefficients in the parameters, integers on some classes of
     them modulo the common denominator only: the classes are listed (the
     factor ``k`` by linear congruences) and grouped into lattices, a
     family each. Another binary form ``S`` (class number above 1, or
     not a principal form) raises ``NotImplementedError``, as do the
     cones in five unknowns or more (SymPy's general Pythagorean family
     covers their solutions up to a rational factor only).
   * otherwise (``m != 0``, indefinite) the integer points are infinitely
     many when there is one, and no finite union of polynomial families
     of this kind describes them in general (``x*y + y*z + z*x = 1`` is
     ``(x + z)*(y + z) = z**2 + 1``: the divisors of ``z**2 + 1`` for every
     ``z``): ``NotImplementedError``, unless there is no solution because
     there is no rational one (``Q`` does not represent ``m`` over ``Q``:
     Hilbert symbols and the Hasse–Minkowski theorem,
     :func:`~sympy_extras.ntheory.quadratic_forms.represents_rationally`)
     or no ``p``-adic integral one (:func:`local_obstruction`).
     :func:`integer_points` lists the solutions in a box,
     :func:`quadratic_point` finds one, :func:`rational_parametrization`
     parametrises the rational ones.

3. **Local obstructions** (:func:`local_obstruction`, any polynomial
   equation): the solutions modulo ``p``, lifted to ``p**k``; a solution
   modulo ``p**(2*e + 1)`` with a partial derivative of valuation ``e``
   lifts to a ``p``-adic one (Hensel), which decides the prime; no
   solution modulo ``p**k`` proves that there is none in the integers
   (``x**2 + y**2 + z**2 = 7`` modulo 8, ``x**3 + y**3 + z**3 = 4`` modulo
   9).

Behaviour decisions (also in ``docs/conventions.md``):

* the families have the integer parameters ``t_0, t_1, ...`` (the free
  unknowns and the classes) and ``k, p, q`` (the cones), and a family
  holds for *every* value of its parameters; the families of different
  classes may overlap;
* an equation whose solutions cannot be given completely raises
  ``NotImplementedError`` (never a partial answer), with the reason; the
  empty set is returned only with a proof (an obstruction).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.diophantine import diophantine
>>> x, y, z = symbols('x y z', integer=True)
>>> solutions = diophantine(x**2 + y**2 + z**2 + x - 7)
>>> len(solutions), sorted(solutions)[:5]
(24, [(-3, -1, 0), (-3, 0, -1), (-3, 0, 1), (-3, 1, 0), (-2, -2, -1)])
>>> diophantine(x**2 + y**2 + z - 7)
{(t_0, t_1, -t_0**2 - t_1**2 + 7)}
>>> try:
...     diophantine(x**2 + y**2 + z**2 - 8*x*y + 7)
... except NotImplementedError as error:
...     print(str(error)[:75])
x**2 - 8*x*y + y**2 + z**2 + 7 = 0 has infinitely many integer solutions or
>>> from sympy_extras.solvers.diophantine_quadratic import local_obstruction
>>> local_obstruction(x**2 + y**2 + z**2 - 7), local_obstruction(x**3 + y**3 + z**3 - 4)
(8, 9)

References
==========

.. [1] U. Fincke, M. Pohst, *Improved methods for calculating vectors of
       short length in a lattice*, Math. Comp. 44 (1985), 463-471.
.. [2] J. W. S. Cassels, *Rational Quadratic Forms*, Academic Press, 1978,
       Chapters 3 (Hensel's lemma), 4 and 6 (the Hasse principle).
.. [3] J.-P. Serre, *A Course in Arithmetic*, Springer, 1973, Chapter IV.
.. [4] L. J. Mordell, *Diophantine Equations*, Academic Press, 1969,
       Chapter 7 (the integer points of quadrics).
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import gcd, isqrt, lcm
from typing import Final, Optional, Sequence, Union

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, number_from_fraction
from sympy_extras.core.power import pow as power
from sympy_extras.core.symbol import Symbol
from sympy_extras.ntheory.factor_ import divisors, factorint
from sympy_extras.ntheory.quadratic_forms import (BinaryQuadraticForm, Matrix2, class_number, form_anisotropic_place,
                                                  rational_diagonalization, represents_rationally)
from sympy_extras.solvers.conics import cone_families, cone_point
from sympy_extras.solvers.diophantine import (GENERAL_SUM_OF_SQUARES,
                                              HOMOGENEOUS_TERNARY_QUADRATIC, HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL,
                                              DiophantineEquation, Solution, _binary_quadratic,
                                              _solve_ternary_quadratic)
from sympy_extras.solvers.integers import hermite_normal_form_with_transform

__all__ = ['handles_quadratic', 'solve_quadratic', 'local_obstruction', 'integer_points', 'quadratic_point',
           'rational_parametrization']

#: the coefficient and the exponents of each term of a polynomial
Terms = list[tuple[int, tuple[int, ...]]]
_Matrix = list[list[int]]
_FMatrix = list[list[Fraction]]

#: the largest number of classes modulo g enumerated, and of families returned
_CLASSES: Final = 10**6
_FAMILIES: Final = 4096
#: the largest number of nodes of the enumeration of an ellipsoid
_NODES: Final = 2*10**6
#: the work allowed to the local search at one prime (evaluations of the polynomial)
_LOCAL_BUDGET: Final = 400000

ZERO: Final = Integer(0)


# ---------------------------------------------------------------------------
# helpers

class _Names:
    """Integer parameters ``t_0, t_1, ...`` (``param`` as the base),
    avoiding the names of the unknowns and the names given."""

    def __init__(self, base: str, unknowns: Sequence[Symbol]) -> None:
        self.base: Final[str] = base
        self.taken: Final[frozenset[str]] = frozenset(s.name for s in unknowns)

    def fresh(self, count: int, used: set[str]) -> list[Symbol]:
        result: list[Symbol] = []
        i = 0
        while len(result) < count:
            name = '%s_%d' % (self.base, i)
            while name in self.taken:
                name += '_'
            if name not in used:
                result.append(Symbol(name, integer=True))
                used.add(name)
            i += 1
        return result

    def named(self, name: str) -> Symbol:
        while name in self.taken:
            name += '_'
        return Symbol(name, integer=True)


def _names(values: Sequence[Expr]) -> set[str]:
    return {s.name for v in values for s in v.free_symbols}


def _fraction_expr(v: Fraction) -> Expr:
    return number_from_fraction(v)


def _column_echelon(rows: Sequence[Sequence[int]], n: int) -> tuple[_Matrix, int]:
    """A unimodular ``U`` (rows of an ``n x n`` matrix) with ``M*U`` in
    column echelon form, and the rank: the columns of ``U`` from the rank
    on span the integer kernel of ``M``."""
    M = [list(row) for row in rows]
    U = [[int(i == j) for j in range(n)] for i in range(n)]

    def column_op(target: int, source: int, factor: int) -> None:
        for row in M:
            row[target] -= factor*row[source]
        for row in U:
            row[target] -= factor*row[source]

    def swap(i: int, j: int) -> None:
        for row in M:
            row[i], row[j] = row[j], row[i]
        for row in U:
            row[i], row[j] = row[j], row[i]

    rank = 0
    for row in M:
        if rank == n:
            break
        while True:
            nonzero = [j for j in range(rank, n) if row[j]]
            if len(nonzero) <= 1:
                break
            pivot = min(nonzero, key=lambda j: abs(row[j]))
            for j in nonzero:
                if j != pivot:
                    column_op(j, pivot, row[j]//row[pivot])
        nonzero = [j for j in range(rank, n) if row[j]]
        if nonzero:
            if nonzero[0] != rank:
                swap(nonzero[0], rank)
            rank += 1
    return U, rank


def _congruence(U: _Matrix, A: _Matrix) -> _Matrix:
    n = len(U)
    AU = [[sum(A[i][k]*U[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    return [[sum(U[k][i]*AU[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def _inverse(A: Sequence[Sequence[int]]) -> Optional[_FMatrix]:
    """The inverse of a square integer matrix (Gauss–Jordan over Q), or
    ``None`` for a singular one."""
    n = len(A)
    M = [[Fraction(A[i][j]) for j in range(n)] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if M[r][col] != 0), None)
        if pivot is None:
            return None
        M[col], M[pivot] = M[pivot], M[col]
        lead = M[col][col]
        M[col] = [v/lead for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f*b for a, b in zip(M[r], M[col])]
    return [row[n:] for row in M]


def _combine(U: _Matrix, values: Sequence[Expr]) -> Solution:
    """``U*values``, expanded."""
    n = len(U)
    result: list[Expr] = []
    for i in range(n):
        terms = [mul(Integer(U[i][j]), values[j]) for j in range(n) if U[i][j]]
        result.append(expand(add(*terms)) if terms else ZERO)
    return tuple(result)


# ---------------------------------------------------------------------------
# the quadric

class _Quadric:
    """``F(x) = x^t*A*x/2 + b.x + c`` of a quadratic equation."""

    def __init__(self, eq: DiophantineEquation) -> None:
        n = eq.dimension
        A = [[0]*n for _ in range(n)]
        for i in range(n):
            A[i][i] = 2*eq.square(i)
            for j in range(i + 1, n):
                A[i][j] = A[j][i] = eq.product(i, j)
        self.A: Final[_Matrix] = A
        self.b: Final[list[int]] = [eq.linear(i) for i in range(n)]
        self.c: Final[int] = eq.constant


def handles_quadratic(eq: DiophantineEquation) -> bool:
    """Whether :func:`solve_quadratic` is the solver of the equation: a
    quadratic in three or more unknowns other than a sum of squares or
    SymPy's general Pythagorean equation."""
    return eq.total_degree == 2 and eq.dimension >= 3 and eq.kind != GENERAL_SUM_OF_SQUARES


def solve_quadratic(eq: DiophantineEquation, param: Symbol) -> set[Solution]:
    """Every integer solution of a quadratic equation in three or more
    unknowns, as a set of points and of polynomial families in integer
    parameters (see the module docstring); ``NotImplementedError`` when
    they cannot be given completely.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Symbol
    >>> from sympy_extras.solvers.diophantine import DiophantineEquation
    >>> from sympy_extras.solvers.diophantine_quadratic import solve_quadratic
    >>> x, y, z = symbols('x y z', integer=True)
    >>> solve_quadratic(DiophantineEquation(x**2 + 2*x*y + y**2 + 3*z - 5), Symbol('t'))
    set()
    >>> sorted(solve_quadratic(DiophantineEquation(x**2 + y**2 + 2*z - 7), Symbol('t')), key=str)
    [(2*t_0 + 1, 2*t_1, -2*t_0**2 - 2*t_0 - 2*t_1**2 + 3), (2*t_0, 2*t_1 + 1, -2*t_0**2 - 2*t_1**2 - 2*t_1 + 3)]
    """
    if eq.kind in (HOMOGENEOUS_TERNARY_QUADRATIC, HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL):
        try:
            return _solve_ternary_quadratic(eq, param)
        except NotImplementedError:
            # a cone too large for Holzer's search: only 0 when the form is anisotropic (Hasse–Minkowski)
            q = _Quadric(eq)
            gram = [[Fraction(v) for v in row] for row in q.A]
            if _inverse(q.A) is not None and form_anisotropic_place(gram) is not None:
                return {(ZERO, ZERO, ZERO)}
            raise
    q = _Quadric(eq)
    names = _Names(param.name, eq.symbols)
    families = _solve_quadric(q.A, q.b, q.c, names, eq)
    return set(families)


def _solve_quadric(A: _Matrix, b: list[int], c: int, names: _Names, eq: DiophantineEquation) -> list[Solution]:
    n = len(b)
    U, r = _column_echelon(A, n)
    if r == n:
        return _nondegenerate(A, b, c, names, eq)
    At = _congruence(U, A)
    bt = [sum(U[k][j]*b[k] for k in range(n)) for j in range(n)]
    A1 = [row[:r] for row in At[:r]]
    b1, b2 = bt[:r], bt[r:]
    if any(b2):
        V, _ = _column_echelon([b2], n - r)
        g = sum(b2[k]*V[k][0] for k in range(n - r))
        if g < 0:
            for row in V:
                row[0] = -row[0]
            g = -g
        W = [[sum(U[i][k]*(V[k - r][j - r] if k >= r and j >= r else int(k == j)) for k in range(n))
              for j in range(n)] for i in range(n)]
        return [_combine(W, family) for family in _linear_direction(A1, b1, c, g, n - r, names)]
    families: list[Solution] = []
    for family in _solve_reduced(A1, b1, c, names, eq):
        used = _names(family)
        free = names.fresh(n - r, used)
        families.append(_combine(U, list(family) + list(free)))
    return families


def _solve_reduced(A: _Matrix, b: list[int], c: int, names: _Names, eq: DiophantineEquation) -> list[Solution]:
    """The solutions of a quadric of nondegenerate ``A`` in ``r`` unknowns."""
    r = len(b)
    if r == 0:
        return [()] if c == 0 else []
    if r == 1:
        a, e = A[0][0]//2, b[0]
        disc = e*e - 4*a*c
        if disc < 0:
            return []
        s = isqrt(disc)
        if s*s != disc:
            return []
        return [(Integer(num//(2*a)),) for num in {-e + s, -e - s} if num % (2*a) == 0]
    if r == 2:
        t = names.named(names.base)
        pairs = _binary_quadratic(A[0][0]//2, A[0][1], A[1][1]//2, b[0], b[1], c, t)
        return [(u, v) for u, v in pairs]
    return _solve_quadric(A, b, c, names, eq)


def _linear_direction(A: _Matrix, b: list[int], c: int, g: int, k: int, names: _Names) -> list[Solution]:
    """The families of ``G(y) + g*w1 = 0``, ``G(y) = y^t*A*y/2 + b.y + c``,
    in the unknowns ``y`` (``r`` of them) and ``w`` (``k``): ``y = y0 +
    g*s`` for the classes ``y0`` modulo ``g`` with ``G(y0) = 0`` modulo
    ``g``, ``w1 = -G(y)/g``, the other ``w`` free."""
    r = len(b)

    def G(y: Sequence[int]) -> int:
        return (sum(A[i][i]//2*y[i]*y[i] for i in range(r)) + sum(A[i][j]*y[i]*y[j] for i in range(r)
                                                                   for j in range(i + 1, r))
                + sum(b[i]*y[i] for i in range(r)) + c)

    if g**r > _CLASSES:
        raise NotImplementedError('too many classes modulo %d to list' % g)
    classes = [y0 for y0 in product(range(g), repeat=r) if G(y0) % g == 0]
    if len(classes) > _FAMILIES:
        raise NotImplementedError('the solutions are %d families, too many to list' % len(classes))
    families: list[Solution] = []
    for y0 in classes:
        used: set[str] = set()
        s = names.fresh(r, used)
        free = names.fresh(k - 1, used)
        gradient = [sum(A[i][j]*y0[j] for j in range(r)) + b[i] for i in range(r)]
        # G(y0 + g*s)/g = G(y0)/g + gradient.s + g*(s^t*A*s/2)
        terms: list[Expr] = [Integer(G(y0)//g)]
        for i in range(r):
            terms.append(mul(Integer(gradient[i]), s[i]))
            terms.append(mul(Integer(g*(A[i][i]//2)), power(s[i], Integer(2))))
            for j in range(i + 1, r):
                terms.append(mul(Integer(g*A[i][j]), s[i], s[j]))
        w1 = expand(mul(Integer(-1), add(*terms)))
        y = [expand(add(Integer(y0[i]), mul(Integer(g), s[i]))) for i in range(r)]
        families.append(tuple(y) + (w1,) + tuple(free))
    return families


# ---------------------------------------------------------------------------
# nondegenerate forms

def _signature(A: _Matrix) -> tuple[int, int]:
    diagonal, _ = rational_diagonalization([[Fraction(v) for v in row] for row in A])
    return sum(1 for d in diagonal if d > 0), sum(1 for d in diagonal if d < 0)


def _nondegenerate(A: _Matrix, b: list[int], c: int, names: _Names, eq: DiophantineEquation) -> list[Solution]:
    n = len(b)
    inverse = _inverse(A)
    assert inverse is not None
    x0 = [-sum((inverse[i][j]*b[j] for j in range(n)), Fraction(0)) for i in range(n)]
    m = -(c + sum((b[i]*x0[i] for i in range(n)), Fraction(0))/2)
    integral = all(v.denominator == 1 for v in x0)
    vertex: list[Solution] = [tuple(Integer(v.numerator) for v in x0)] if integral else []
    positive, negative = _signature(A)
    if positive == 0 or negative == 0:
        sign = 1 if positive else -1
        if m == 0:
            return vertex
        if sign*m < 0:
            return []
        points = _ellipsoid_points([[sign*v for v in row] for row in A], [sign*v for v in b], sign*c)
        return [tuple(Integer(v) for v in p) for p in points]
    gram = [[Fraction(v) for v in row] for row in A]
    if m == 0:
        if form_anisotropic_place(gram) is not None:
            return vertex
        if n == 3:
            return _shifted_cone(A, x0, names)
        if n == 4:
            return _quaternary_cone(A, x0, names)
        raise NotImplementedError('%s = 0 is a cone in %d unknowns: no solver for its integer points'
                                  % (eq.equation, n))
    # Q(x - x0) = m with Q(v) = v^t*A*v/2: no rational solution, or no p-adic integral one
    if represents_rationally(gram, 2*m) is not None:
        return []
    if _quadric_obstruction(_quadric_terms(A, b, c), n, A, m) is not None:
        return []
    raise NotImplementedError('%s = 0 has infinitely many integer solutions or none, which are not a finite '
                              'union of polynomial families in general: see integer_points and quadratic_point'
                              % (eq.equation,))


def _quadric_terms(A: _Matrix, b: list[int], c: int) -> Terms:
    """The terms of ``x^t*A*x/2 + b.x + c``."""
    n = len(b)

    def unit(*indices: int) -> tuple[int, ...]:
        return tuple(sum(1 for i in indices if i == j) for j in range(n))

    terms: Terms = [(c, unit())] if c else []
    for i in range(n):
        if A[i][i]:
            terms.append((A[i][i]//2, unit(i, i)))
        if b[i]:
            terms.append((b[i], unit(i)))
        for j in range(i + 1, n):
            if A[i][j]:
                terms.append((A[i][j], unit(i, j)))
    return terms


def _quadric_obstruction(terms: Terms, n: int, A: _Matrix, m: Fraction) -> Optional[int]:
    """A modulus without solutions, at the primes where a nondegenerate
    quadric may have no ``p``-adic integral point: 2 and those dividing
    the determinant or ``m``."""
    inverse = _inverse(A)
    assert inverse is not None
    denominator = lcm(*[v.denominator for row in inverse for v in row])
    determinant_part = denominator*abs(m.numerator)*m.denominator
    primes = sorted({2, 3} | {p for p in factorint(determinant_part) if p > 1})
    return _obstruction(terms, n, [p for p in primes if p < 1000])


def _int_range(center: Fraction, radius2: Fraction) -> range:
    """The integers ``z`` with ``(z - center)**2 <= radius2``."""
    if radius2 < 0:
        return range(0)
    s = isqrt(radius2.numerator//radius2.denominator)
    base = center.numerator//center.denominator
    hi = base + s + 2
    while hi > center and (hi - center)**2 > radius2:
        hi -= 1
    lo = base - s - 2
    while lo < center and (lo - center)**2 > radius2:
        lo += 1
    return range(lo, hi + 1)


def _ellipsoid_points(A: _Matrix, b: list[int], c: int) -> list[tuple[int, ...]]:
    """The integer zeros of ``x^t*A*x/2 + b.x + c`` for a positive definite
    ``A``: the range of each coordinate from the projection of the
    ellipsoid of the remaining ones."""
    n = len(b)
    inverses: list[_FMatrix] = []
    for k in range(n):
        inverse = _inverse([row[k:] for row in A[k:]])
        assert inverse is not None
        inverses.append(inverse)
    found: list[tuple[int, ...]] = []
    nodes = 0

    def search(k: int, beta: list[int], gamma: int, prefix: tuple[int, ...]) -> None:
        nonlocal nodes
        nodes += 1
        if nodes > _NODES:
            raise NotImplementedError('the ellipsoid has too many integer points to list')
        a = A[k][k]//2
        if k == n - 1:
            disc = beta[0]*beta[0] - 4*a*gamma
            if disc < 0:
                return
            s = isqrt(disc)
            if s*s == disc:
                for num in sorted({-beta[0] + s, -beta[0] - s}):
                    if num % (2*a) == 0:
                        found.append(prefix + (num//(2*a),))
            return
        inverse = inverses[k]
        size = n - k
        center = [-sum((inverse[i][j]*beta[j] for j in range(size)), Fraction(0)) for i in range(size)]
        minimum = gamma + sum((beta[i]*center[i] for i in range(size)), Fraction(0))/2
        if minimum > 0:
            return
        for z in _int_range(center[0], -2*minimum*inverse[0][0]):
            search(k + 1, [beta[j] + A[k + j][k]*z for j in range(1, size)], gamma + beta[0]*z + a*z*z,
                   prefix + (z,))

    search(0, list(b), c, ())
    return found


def _shifted_cone(A: _Matrix, x0: list[Fraction], names: _Names) -> list[Solution]:
    """The integer points of the cone ``Q(x - x0) = 0`` in three unknowns
    (``Q`` isotropic): ``x = x0 + u/D`` for the zeros ``u = k*F(p, q)`` of
    ``Q`` with ``u = -D*x0`` modulo ``D``."""
    form = (A[0][0]//2, A[1][1]//2, A[2][2]//2, A[0][1], A[0][2], A[1][2])
    families = cone_families(form)
    if families is None:
        raise NotImplementedError('the cone with the form %s is too large for the search of a point' % (form,))
    D = lcm(*[v.denominator for v in x0])
    shift = [int(-v*D) % D for v in x0]
    k, p, q = (names.named(name) for name in ('k', 'p', 'q'))
    if len(families)*D*D > _FAMILIES:
        raise NotImplementedError('the cone has %d classes of points modulo %d, too many to list'
                                  % (len(families)*D*D, D))
    result: list[Solution] = []
    for family in families:
        for p0, q0 in product(range(D), repeat=2):
            values = [(g[0]*p0*p0 + g[1]*p0*q0 + g[2]*q0*q0) % D for g in family]
            k1 = next((kk for kk in range(D) if all((kk*v - w) % D == 0 for v, w in zip(values, shift))), None)
            if k1 is None:
                continue
            h = D//gcd(D, *values)
            kk = add(Integer(k1), mul(Integer(h), k)) if D > 1 else k
            pp = add(Integer(p0), mul(Integer(D), p)) if D > 1 else p
            qq = add(Integer(q0), mul(Integer(D), q)) if D > 1 else q
            point: list[Expr] = []
            for i, g in enumerate(family):
                value = add(mul(Integer(g[0]), power(pp, Integer(2))), mul(Integer(g[1]), pp, qq),
                            mul(Integer(g[2]), power(qq, Integer(2))))
                point.append(expand(add(_fraction_expr(x0[i]), mul(_fraction_expr(Fraction(1, D)), kk, value))))
            result.append(tuple(point))
            if D == 1:
                break
    return result


# ---------------------------------------------------------------------------
# cones in four unknowns

#: a polynomial with rational coefficients in the parameters of a family: the coefficient of each vector of
#: exponents
_Polynomial = dict[tuple[int, ...], Fraction]
#: classes of the parameters of a family: the residue and the modulus of each parameter
_Classes = tuple[tuple[int, ...], tuple[int, ...]]

#: the largest number of classes of the parameters which are enumerated
_PARAMETER_CLASSES: Final = 300000
#: the hyperplane sections tried in the search of a zero of a quaternary form
_SECTIONS: Final = 400


def _constant(c: Union[int, Fraction], n: int) -> _Polynomial:
    return {(0,)*n: Fraction(c)} if c else {}


def _variable(i: int, n: int) -> _Polynomial:
    return {tuple(int(j == i) for j in range(n)): Fraction(1)}


def _plus(*terms: _Polynomial) -> _Polynomial:
    result: _Polynomial = {}
    for p in terms:
        for m, c in p.items():
            v = result.get(m, Fraction(0)) + c
            if v:
                result[m] = v
            else:
                result.pop(m, None)
    return result


def _times(*factors: _Polynomial) -> _Polynomial:
    result: _Polynomial = {}
    if not factors:
        return result
    result = factors[0]
    for q in factors[1:]:
        product_: _Polynomial = {}
        for m1, c1 in result.items():
            for m2, c2 in q.items():
                m = tuple(a + b for a, b in zip(m1, m2))
                v = product_.get(m, Fraction(0)) + c1*c2
                if v:
                    product_[m] = v
                else:
                    product_.pop(m, None)
        result = product_
    return result


def _scaled(p: _Polynomial, c: Union[int, Fraction]) -> _Polynomial:
    return {m: v*c for m, v in p.items()} if c else {}


def _value_at(p: _Polynomial, point: Sequence[int]) -> Fraction:
    total = Fraction(0)
    for m, c in p.items():
        term = c
        for v, e in zip(point, m):
            if e:
                term *= v**e
        total += term
    return total


def _shifted(p: _Polynomial, residues: Sequence[int], moduli: Sequence[int]) -> _Polynomial:
    """``p`` at ``residues[i] + moduli[i]*t_i``."""
    n = len(residues)
    powers: dict[tuple[int, int], _Polynomial] = {}
    result: _Polynomial = {}
    for m, c in p.items():
        term = _constant(c, n)
        for i, e in enumerate(m):
            if e:
                if (i, e) not in powers:
                    base = _plus(_constant(residues[i], n), _scaled(_variable(i, n), moduli[i]))
                    powers[(i, e)] = _times(*[base]*e)
                term = _times(term, powers[(i, e)])
        result = _plus(result, term)
    return result


def _congruence_step(d0: int, h: int, a: int, b: int, m: int) -> Optional[tuple[int, int]]:
    """The ``d = d0 + h*t`` with ``a*d = b`` modulo ``m``, as ``d = d1 +
    h1*t``, or ``None`` when there is none."""
    g = gcd(a*h, m)
    rest = b - a*d0
    if rest % g:
        return None
    m1 = m//g
    t0 = (rest//g)*pow((a*h)//g, -1, m1) % m1 if m1 > 1 else 0
    h1 = h*m1
    return (d0 + h*t0) % h1, h1


def _integral_classes(coordinates: Sequence[_Polynomial], n: int, linear: Optional[int]) -> list[_Classes]:
    """The classes of the parameters on which every coordinate is an
    integer: those of the parameters other than ``linear`` modulo the
    common denominator ``L`` of the coefficients (on which the
    integrality depends only), and for each of them the values of the
    parameter ``linear``, in which the coordinates are affine, by
    linear congruences."""
    L = lcm(1, *[c.denominator for p in coordinates for c in p.values()])
    enumerated = [i for i in range(n) if i != linear]
    if L**len(enumerated) > _PARAMETER_CLASSES:
        raise NotImplementedError('the parameters have %d classes modulo %d, too many to list'
                                  % (L**len(enumerated), L))
    result: list[_Classes] = []
    for values in product(range(L), repeat=len(enumerated)):
        point = [0]*n
        for i, v in zip(enumerated, values):
            point[i] = v
        moduli = [L]*n
        if linear is None:
            if all(_value_at(p, point).denominator == 1 for p in coordinates):
                result.append((tuple(point), tuple(moduli)))
            continue
        d0, h = 0, 1
        possible = True
        for p in coordinates:
            alpha = _value_at(p, point)
            point[linear] = 1
            beta = _value_at(p, point) - alpha
            point[linear] = 0
            # beta*d + alpha is an integer: (beta*M)*d = -alpha*M modulo M
            M = lcm(beta.denominator, alpha.denominator)
            step = _congruence_step(d0, h, int(beta*M), int(-alpha*M), M)
            if step is None:
                possible = False
                break
            d0, h = step
        if possible:
            point[linear], moduli[linear] = d0, h
            result.append((tuple(point), tuple(moduli)))
    if linear is not None and all(residues[linear] == 0 for residues, _ in result):
        # k = 0 modulo its step h(c) on the class c: the union over the classes is the union, over the steps h,
        # of the k = 0 modulo h on the classes whose step divides h, whose classes merge better (all of them for
        # the largest step)
        steps = sorted({moduli[linear] for _, moduli in result})
        result = [(residues, moduli[:linear] + (h,) + moduli[linear + 1:]) for h in steps
                  for residues, moduli in result if h % moduli[linear] == 0]
    return result


def _integral_coefficients(coordinates: Sequence[_Polynomial], classes: _Classes) -> bool:
    residues, moduli = classes
    return all(c.denominator == 1 for p in coordinates for c in _shifted(p, residues, moduli).values())


def _merged_classes(classes: list[_Classes], coordinates: Sequence[_Polynomial], n: int) -> list[_Classes]:
    """Fewer classes with the same union: the classes which differ only
    in the residue of one parameter, the residues a coset of a subgroup,
    are merged into the coset (when the coefficients of the family stay
    integers), until no more are."""
    current = set(classes)
    changed = True
    while changed:
        changed = False
        for i in range(n):
            groups: dict[tuple[tuple[int, ...], tuple[int, ...]], list[_Classes]] = {}
            for residues, moduli in sorted(current):
                key = (residues[:i] + residues[i + 1:], moduli)
                groups.setdefault(key, []).append((residues, moduli))
            merged: set[_Classes] = set()
            for (_, moduli), members in groups.items():
                m = moduli[i]
                present = sorted({residues[i] for residues, _ in members})
                size = len(present)
                if size > 1 and m % size == 0:
                    step = m//size
                    if present == sorted((present[0] + step*j) % m for j in range(size)):
                        residues = members[0][0]
                        candidate: _Classes = (residues[:i] + (present[0] % step,) + residues[i + 1:],
                                               moduli[:i] + (step,) + moduli[i + 1:])
                        if _integral_coefficients(coordinates, candidate):
                            merged.add(candidate)
                            changed = True
                            continue
                merged.update(members)
            current = merged
    return sorted(current)


#: the largest set of classes whose stabiliser is computed
_STABILISED: Final = 1024


def _substituted(p: _Polynomial, constants: Sequence[int], matrix: Sequence[Sequence[int]]) -> _Polynomial:
    """``p`` at ``x_i = constants[i] + sum(matrix[i][j]*t_j)``."""
    n = len(constants)
    images = [_plus(_constant(constants[i], n), *[_scaled(_variable(j, n), matrix[i][j]) for j in range(n)])
              for i in range(n)]
    powers: dict[tuple[int, int], _Polynomial] = {}
    result: _Polynomial = {}
    for m, c in p.items():
        term = _constant(c, n)
        for i, e in enumerate(m):
            if e:
                if (i, e) not in powers:
                    powers[(i, e)] = _times(*[images[i]]*e)
                term = _times(term, powers[(i, e)])
        result = _plus(result, term)
    return result


def _cosets(classes: set[tuple[int, ...]], L: int) -> list[tuple[tuple[int, ...], list[list[int]]]]:
    """The set of classes modulo ``L`` as cosets ``c + H`` of its
    stabiliser ``H = {h: classes + h = classes}``: a representative and a
    basis (the columns) of the lattice of the integer vectors whose class
    is in ``H``."""
    m = len(next(iter(classes)))
    if len(classes) > _STABILISED:
        identity = [[L*int(i == j) for j in range(m)] for i in range(m)]
        return [(c, identity) for c in sorted(classes)]
    first = min(classes)
    differences = {tuple((a - b) % L for a, b in zip(c, first)) for c in classes}
    stabiliser = sorted(h for h in differences
                        if all(tuple((a + b) % L for a, b in zip(c, h)) in classes for c in classes))
    basis = _subgroup_basis(stabiliser, L, m)
    remaining = set(classes)
    result: list[tuple[tuple[int, ...], list[list[int]]]] = []
    while remaining:
        c = min(remaining)
        result.append((c, basis))
        remaining -= {tuple((a + b) % L for a, b in zip(c, h)) for h in stabiliser}
    return result


def _subgroup_basis(subgroup: Sequence[Sequence[int]], L: int, m: int) -> list[list[int]]:
    """A basis (the columns) of the lattice of the integer vectors whose
    class modulo ``L`` is in the subgroup."""
    generators = [[L*int(i == j) for j in range(m)] for i in range(m)] + [list(h) for h in subgroup if any(h)]
    H, _ = hermite_normal_form_with_transform([[g[i] for g in generators] for i in range(m)])
    basis = [[H[i][j] for j in range(m)] for i in range(m)]
    if m == 2:
        # Lagrange's reduction: the shortest basis, so that the families have small coefficients
        u, v = [basis[0][0], basis[1][0]], [basis[0][1], basis[1][1]]
        while True:
            if u[0]**2 + u[1]**2 > v[0]**2 + v[1]**2:
                u, v = v, u
            norm = u[0]**2 + u[1]**2
            k = round(Fraction(u[0]*v[0] + u[1]*v[1], norm))
            if k == 0:
                break
            v = [v[0] - k*u[0], v[1] - k*u[1]]
        basis = [[u[0], v[0]], [u[1], v[1]]]
    return basis


def _bilinear_families(coordinates: Sequence[_Polynomial]) -> list[list[_Polynomial]]:
    """The families of coordinates which are bilinear forms in ``(p, q)``
    and ``(r, s)``: for each class of ``(r, s)`` modulo the common
    denominator ``L``, the classes of ``(p, q)`` on which they are integers
    are a subgroup ``H``; for each such ``H``, the ``(r, s)`` whose
    subgroup contains ``H`` are a subgroup too, and the two lattices give
    one family (whose coefficients are integers: it is multilinear and
    takes integer values)."""
    L = lcm(1, *[c.denominator for p in coordinates for c in p.values()])
    if L**4 > _PARAMETER_CLASSES:
        raise NotImplementedError('the parameters have %d classes modulo %d, too many to list' % (L**4, L))
    pairs = list(product(range(L), repeat=2))
    valid: dict[tuple[int, ...], frozenset[tuple[int, ...]]] = {}
    for rs in pairs:
        valid[rs] = frozenset(pq for pq in pairs if all(_value_at(c, pq + rs).denominator == 1 for c in coordinates))
    subgroups = sorted(set(valid.values()), key=lambda H: (-len(H), sorted(H)))
    chosen: list[tuple[frozenset[tuple[int, ...]], list[tuple[int, ...]]]] = []
    for H in subgroups:
        R = [rs for rs in pairs if valid[rs] >= H]
        if any(H <= H1 and set(R) <= set(R1) for H1, R1 in chosen):
            continue
        chosen.append((H, R))
    result: list[list[_Polynomial]] = []
    for H, R in chosen:
        P = _subgroup_basis(sorted(H), L, 2)
        Q = _subgroup_basis(R, L, 2)
        matrix = [[P[0][0], P[0][1], 0, 0], [P[1][0], P[1][1], 0, 0], [0, 0, Q[0][0], Q[0][1]],
                  [0, 0, Q[1][0], Q[1][1]]]
        family = [_substituted(p, [0, 0, 0, 0], matrix) for p in coordinates]
        assert all(c.denominator == 1 for p in family for c in p.values())
        result.append(family)
    return result


def _full_class(c: Sequence[int], enumerated: Sequence[int], n: int, L: int, linear: Optional[int], k0: int,
                h: int) -> _Classes:
    """The class with the residues ``c`` modulo ``L`` of the enumerated
    parameters and ``k0`` modulo ``h`` of the parameter ``linear``."""
    residues = [0]*n
    moduli = [L]*n
    for a, i in enumerate(enumerated):
        residues[i] = c[a]
    if linear is not None:
        residues[linear], moduli[linear] = k0, h
    return tuple(residues), tuple(moduli)


def _lattice_families(classes: list[_Classes], coordinates: Sequence[_Polynomial], n: int, linear: Optional[int]
                      ) -> list[list[_Polynomial]]:
    """The families of the classes of the parameters: for each class of
    the parameter ``linear``, the classes of the others as cosets of a
    lattice (:func:`_cosets`), each one family (those whose coefficients
    are not integers class by class, merged by :func:`_merged_classes`)."""
    enumerated = [i for i in range(n) if i != linear]
    groups: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    L = 1
    for residues, moduli in classes:
        L = moduli[enumerated[0]]
        key = (residues[linear], moduli[linear]) if linear is not None else (0, 1)
        groups.setdefault(key, set()).add(tuple(residues[i] for i in enumerated))
    result: list[list[_Polynomial]] = []
    for (k0, h), members in sorted(groups.items()):
        lattices: list[list[_Polynomial]] = []
        rest: list[_Classes] = []
        for representative, basis in _cosets(members, L):
            constants = [0]*n
            matrix = [[0]*n for _ in range(n)]
            for a, i in enumerate(enumerated):
                constants[i] = representative[a]
                for b, j in enumerate(enumerated):
                    matrix[i][j] = basis[a][b]
            if linear is not None:
                constants[linear], matrix[linear][linear] = k0, h
            family = [_substituted(p, constants, matrix) for p in coordinates]
            if all(c.denominator == 1 for p in family for c in p.values()):
                lattices.append(family)
                continue
            # the classes of the coset, one by one
            coset = {representative}
            changed = True
            while changed:
                changed = False
                for c in list(coset):
                    for column in range(len(enumerated)):
                        image = tuple((c[a] + basis[a][column]) % L for a in range(len(enumerated)))
                        if image not in coset:
                            coset.add(image)
                            changed = True
            rest.extend(_full_class(c, enumerated, n, L, linear, k0, h) for c in sorted(coset))
        lattices.extend([_shifted(p, residues, moduli) for p in coordinates]
                        for residues, moduli in _merged_classes(rest, coordinates, n))
        # or the classes merged parameter by parameter, if fewer
        everything = [_full_class(c, enumerated, n, L, linear, k0, h) for c in sorted(members)]
        merged = _merged_classes(everything, coordinates, n)
        if len(merged) < len(lattices):
            lattices = [[_shifted(p, residues, moduli) for p in coordinates] for residues, moduli in merged]
        result.extend(lattices)
    return result


def _form_value(A: _Matrix, v: Sequence[int]) -> int:
    n = len(v)
    return sum(A[i][j]*v[i]*v[j] for i in range(n) for j in range(n))//2


def _primitive_vector(v: Sequence[Union[int, Fraction]]) -> tuple[int, ...]:
    scale = lcm(1, *[Fraction(c).denominator for c in v])
    w = [int(Fraction(c)*scale) for c in v]
    g = gcd(*w)
    w = [c//g for c in w]
    first = next(c for c in w if c)
    return tuple(-c for c in w) if first < 0 else tuple(w)


def _section_zero(A: _Matrix, normal: Sequence[int]) -> Optional[tuple[int, ...]]:
    """A primitive zero of the form on the hyperplane orthogonal to
    ``normal``, from the ternary form of a basis of its integer points
    (a zero of the conic, or the kernel of a degenerate one)."""
    n = len(normal)
    U, _ = _column_echelon([list(normal)], n)
    S = [[U[i][j] for j in range(1, n)] for i in range(n)]
    T = [[sum(S[k][i]*A[k][l]*S[l][j] for k in range(n) for l in range(n)) for j in range(n - 1)]
         for i in range(n - 1)]
    form = (T[0][0]//2, T[1][1]//2, T[2][2]//2, T[0][1], T[0][2], T[1][2])
    point: Optional[Sequence[int]]
    if _inverse(T) is None:
        V, rank = _column_echelon(T, n - 1)
        point = [V[i][rank] for i in range(n - 1)]
    else:
        _, point = cone_point(form)
    if point is None or not any(point):
        return None
    zero = [sum(S[i][j]*point[j] for j in range(n - 1)) for i in range(n)]
    assert _form_value(A, zero) == 0
    return _primitive_vector(zero)


def _quaternary_zeros(A: _Matrix) -> list[tuple[int, ...]]:
    """Primitive zeros of an isotropic nondegenerate form in four
    unknowns: those with coordinates up to 2 (one of each pair), else
    one found on a hyperplane section (the sections through a zero are
    isotropic; the normals are tried in increasing size)."""
    n = len(A)
    zeros = sorted({_primitive_vector(v) for v in product(range(-2, 3), repeat=n)
                    if any(v) and _form_value(A, v) == 0}, key=lambda v: (sum(map(abs, v)), v))
    if zeros:
        return zeros
    tried = 0
    for size in range(1, 4):
        for normal in product(range(-size, size + 1), repeat=n):
            if max(map(abs, normal)) != size or gcd(*normal) != 1 or _primitive_vector(normal) != normal:
                continue
            tried += 1
            if tried > _SECTIONS:
                return []
            zero = _section_zero(A, normal)
            if zero is not None:
                return [zero]
    return []


def _integer_inverse(U: _Matrix) -> _Matrix:
    inverse = _inverse(U)
    assert inverse is not None and all(v.denominator == 1 for row in inverse for v in row)
    return [[int(v) for v in row] for row in inverse]


def _hyperbolic_basis(A: _Matrix, P: Sequence[int]) -> tuple[_Matrix, _Matrix]:
    """A unimodular ``B`` with the first column ``P`` (a primitive zero)
    on which ``Q(B*y) = g*y1*y2 + c*y2**2 + y2*(m3*y3 + m4*y4) + R(y3,
    y4)``, ``g > 0``, and the Hessian ``B^t*A*B`` of that form."""
    n = len(P)
    U, _ = _column_echelon([list(P)], n)
    B = [list(row) for row in zip(*_integer_inverse(U))]
    if any(B[i][0] != P[i] for i in range(n)):
        for row in B:
            row[0] = -row[0]
    A1 = _congruence(B, A)
    C, _ = _column_echelon([A1[0][1:]], n - 1)
    E = [[int(i == j) for j in range(n)] for i in range(n)]
    for i in range(n - 1):
        for j in range(n - 1):
            E[i + 1][j + 1] = C[i][j]
    B2 = [[sum(B[i][k]*E[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    A2 = _congruence(B2, A)
    if A2[0][1] < 0:
        for row in B2:
            row[1] = -row[1]
        A2 = _congruence(B2, A)
    assert A2[0][0] == 0 and A2[0][1] > 0 and not any(A2[0][2:])
    return B2, A2


def _fundamental_discriminant(D: int) -> tuple[int, int]:
    """``(D0, f)`` with ``D = f**2*D0``, ``D0`` a fundamental discriminant."""
    square = 1
    core = D
    for p, e in factorint(abs(D)).items():
        square *= p**(e//2)
        core //= p**(2*(e//2))
    if core % 4 == 1:
        return core, square
    return 4*core, square//2


def _principal_equivalence(f: BinaryQuadraticForm) -> Optional[tuple[Matrix2, int]]:
    """``(T, e)`` with ``f(T*(a, b)) = e*N(a + b*w)``, ``e = +-1``, ``N``
    the principal form of the discriminant of the primitive form ``f``
    (an equivalence of determinant 1 or -1), or ``None``."""
    D = f.discriminant
    principal = BinaryQuadraticForm(1, D % 2, (D % 2 - D)//4)
    for sign in (1, -1):
        target = BinaryQuadraticForm(sign*principal.a, sign*principal.b, sign*principal.c)
        M = f.equivalence(target)
        if M is not None:
            return M, sign
        M = f.transform((1, 0, 0, -1)).equivalence(target)
        if M is not None:
            al, be, ga, de = M
            return (al, be, -ga, -de), sign
    return None


#: ``u``, ``W`` and the coordinates ``y3, y4`` of the solutions of ``u*W = S(y3, y4)`` in the parameters
_Parametrization = tuple[_Polynomial, _Polynomial, _Polynomial, _Polynomial]


def _split_parametrizations(S: BinaryQuadraticForm) -> Optional[list[_Parametrization]]:
    """The solutions of ``u*W = S(a, b)`` for a form ``S`` of square
    discriminant ``r**2 != 0``, ``S = r0*L1*L2`` (``L1, L2`` primitive
    linear forms), in the parameters ``p, q, r, s``: for each positive
    divisor ``d1`` of ``r0``, ``u = d1*p*r``, ``W = (r0/d1)*q*s``, ``L1 =
    p*s``, ``L2 = q*r``, ``(a, b)`` from ``(L1, L2)`` (rational: the
    classes of the parameters decide). With ``d1 = gcd(u, r0)``, ``u =
    d1*u'`` and ``W = (r0/d1)*W'`` with ``u'*W' = L1*L2``, which is ``u' =
    p*r``, ``W' = q*s``, ``L1 = p*s``, ``L2 = q*r`` for some integers (take
    ``p = gcd(u', L1)``). ``None`` for a nonsquare discriminant."""
    disc = S.discriminant
    r = isqrt(disc) if disc > 0 else -1
    if r*r != disc:
        return None
    if S.a:
        rho = [Fraction(-S.b + r, 2*S.a), Fraction(-S.b - r, 2*S.a)]
        L1 = (rho[0].denominator, -rho[0].numerator)
        L2 = (rho[1].denominator, -rho[1].numerator)
        r0 = Fraction(S.a, L1[0]*L2[0])
    else:
        h = gcd(S.b, S.c)
        L1, L2, r0 = (0, 1), (S.b//h, S.c//h), Fraction(h)
    assert r0.denominator == 1
    det = L1[0]*L2[1] - L1[1]*L2[0]
    p, q, r_, s = (_variable(i, 4) for i in range(4))
    first, second = _times(p, s), _times(q, r_)
    a = _scaled(_plus(_scaled(first, L2[1]), _scaled(second, -L1[1])), Fraction(1, det))
    b = _scaled(_plus(_scaled(first, -L2[0]), _scaled(second, L1[0])), Fraction(1, det))
    return [(_scaled(_times(p, r_), d1), _scaled(_times(q, s), int(r0)//d1), a, b) for d1 in divisors(abs(int(r0)))]


def _norm_parametrizations(S: BinaryQuadraticForm) -> list[_Parametrization]:
    """The solutions of ``u*W = S(a, b)`` for a form ``S`` of nonsquare
    discriminant, in the parameters ``k, p, q, r, s``, when the primitive
    part ``f`` of ``S = s*f`` has the discriminant ``f0**2*D0``, ``D0``
    fundamental with class number 1, and ``f(T*(a', b')) = e*N(a' +
    b'*w)`` for a ``T`` of determinant +-1 (``N`` the norm, ``w = (D mod 2
    + sqrt(D))/2``); the empty list otherwise.

    In the maximal order ``O`` of discriminant ``D0`` (a principal ideal
    domain) ``u*W = N(gamma)`` holds exactly when ``u = k*N(alpha)``, ``W =
    k*N(beta)``, ``gamma = k*alpha*beta`` for an integer ``k`` and
    ``alpha, beta`` in ``O``: with ``k`` the content of ``(u, W, gamma)``,
    ``alpha = gcd(u/k, gamma/k)`` has the norm ``+-u/k`` (compare the
    valuations at the primes of ``O`` above each prime: no prime divides
    ``u/k``, ``W/k`` and ``gamma/k`` together). For ``u*W = r1*N(gamma)``,
    ``r1 = s*e``, the divisor ``d1 = gcd(u, r1)`` gives ``u = d1*u'``, ``W =
    (r1/d1)*W'`` with ``u'*W' = N(gamma)``: a parametrisation for each
    positive divisor of ``r1``. ``gamma = a' + b'*w = (a' + k0*b') +
    f0*b'*w0`` lies in the order of ``f`` when its coordinate on ``w0`` is
    a multiple of ``f0`` (a class of the parameters)."""
    content = S.content
    f = BinaryQuadraticForm(S.a//content, S.b//content, S.c//content)
    Delta = f.discriminant
    D0, f0 = _fundamental_discriminant(Delta)
    if class_number(D0) != 1:
        return []
    equivalence = _principal_equivalence(f)
    if equivalence is None:
        return []
    T, sign = equivalence
    r1 = content*sign
    e0, eD = D0 % 2, Delta % 2
    k0 = (eD - f0*e0)//2
    k, p, q, r, s = (_variable(i, 5) for i in range(5))

    def norm(x: _Polynomial, y: _Polynomial) -> _Polynomial:
        return _plus(_times(x, x), _scaled(_times(x, y), e0), _scaled(_times(y, y), (e0 - D0)//4))

    # (p + q*w0)*(r + s*w0) with w0**2 = e0*w0 + (D0 - e0)/4
    A0 = _times(k, _plus(_times(p, r), _scaled(_times(q, s), (D0 - e0)//4)))
    B0 = _times(k, _plus(_times(p, s), _times(q, r), _scaled(_times(q, s), e0)))
    b1 = _scaled(B0, Fraction(1, f0))
    a1 = _plus(A0, _scaled(b1, -k0))
    al, be, ga, de = T
    a = _plus(_scaled(a1, al), _scaled(b1, be))
    b = _plus(_scaled(a1, ga), _scaled(b1, de))
    return [(_scaled(_times(k, norm(p, q)), d1), _scaled(_times(k, norm(r, s)), r1//d1), a, b)
            for d1 in divisors(abs(r1))]



class _ConeFamilies:
    """The integer zeros of ``Q(x - x0)`` (Hessian ``A``, four unknowns,
    isotropic, nondegenerate; the vertex ``x0`` with the denominator
    ``D``) from the zero ``P`` of ``Q``: the coordinates ``x = x0 + B*y/D``
    as polynomials in the parameters, which are integers on some classes
    of them only, for each choice of the parametrisation of ``u*W =
    S(y3, y4)`` (see :func:`_quaternary_cone`)."""

    def __init__(self, A: _Matrix, x0: Sequence[Fraction], P: Sequence[int]) -> None:
        B, A2 = _hyperbolic_basis(A, P)
        g, c, m3, m4 = A2[0][1], A2[1][1]//2, A2[1][2], A2[1][3]
        S = BinaryQuadraticForm(-(A2[2][2]//2), -A2[2][3], -(A2[3][3]//2))
        D = lcm(1, *[v.denominator for v in x0])
        split = _split_parametrizations(S)
        names: tuple[str, ...] = ('p', 'q', 'r', 's') if split is not None else ('k', 'p', 'q', 'r', 's')
        parametrizations = split if split is not None else _norm_parametrizations(S)
        self.names: Final[tuple[str, ...]] = names
        #: the parameter in which the coordinates are affine (``k``), or ``None``
        self.linear: Final[Optional[int]] = None if split is not None else 0
        #: a cone with the vertex 0 (the coordinates are forms in the parameters)
        self.homogeneous: Final[bool] = not any(x0)
        #: the coordinates of each parametrisation
        self.choices: Final[list[list[_Polynomial]]] = [
            self._coordinates(B, g, c, m3, m4, u, W, y3, y4, x0, D, len(names)) for u, W, y3, y4 in parametrizations]

    @staticmethod
    def _coordinates(B: _Matrix, g: int, c: int, m3: int, m4: int, u: _Polynomial, W: _Polynomial,
                     y3: _Polynomial, y4: _Polynomial, x0: Sequence[Fraction], D: int, n: int
                     ) -> list[_Polynomial]:
        # g*y1 = W - c*y2 - m3*y3 - m4*y4 with y2 = u
        y1 = _scaled(_plus(W, _scaled(u, -c), _scaled(y3, -m3), _scaled(y4, -m4)), Fraction(1, g))
        y = [y1, u, y3, y4]
        return [_plus(_constant(x0[i], n), *[_scaled(y[j], Fraction(B[i][j], D)) for j in range(4)])
                for i in range(4)]

    def cost(self) -> int:
        """The number of classes of the parameters which are enumerated."""
        total = 0
        for coordinates in self.choices:
            L = lcm(1, *[c.denominator for p in coordinates for c in p.values()])
            total += L**(len(self.names) - (self.linear is not None))
        return total

    def families(self) -> list[list[_Polynomial]]:
        result: list[list[_Polynomial]] = []
        n = len(self.names)
        for coordinates in self.choices:
            if self.linear is None and self.homogeneous:
                result.extend(_bilinear_families(coordinates))
            else:
                result.extend(_lattice_families(_integral_classes(coordinates, n, self.linear), coordinates, n,
                                                self.linear))
        return result


def _quaternary_cone(A: _Matrix, x0: Sequence[Fraction], names: _Names) -> list[Solution]:
    """The integer points of the cone ``Q(x - x0) = 0`` in four unknowns
    (``Q`` isotropic and nondegenerate, of Hessian ``A``) as polynomial
    families (see the module docstring)."""
    candidates: list[_ConeFamilies] = []
    for P in _quaternary_zeros(A)[:24]:
        families = _ConeFamilies(A, x0, P)
        if families.choices:
            candidates.append(families)
    if not candidates:
        raise NotImplementedError('the cone with the Hessian %s: no zero found, or one whose hyperbolic '
                                  'complement is a binary form of a class number other than 1' % (A,))
    best = min(candidates, key=lambda f: f.cost())
    symbols = [names.named(name) for name in best.names]
    result: list[Solution] = []
    for family in best.families():
        values: list[Expr] = []
        for p in family:
            terms: list[Expr] = []
            for m, coefficient in p.items():
                assert coefficient.denominator == 1
                terms.append(mul(Integer(int(coefficient)), *[power(s, Integer(e)) for s, e in zip(symbols, m) if e]))
            values.append(expand(add(*terms)) if terms else ZERO)
        result.append(tuple(values))
    if len(result) > _FAMILIES:
        raise NotImplementedError('the cone has %d families, too many to list' % len(result))
    return result


# ---------------------------------------------------------------------------
# local obstructions

def _terms_of(eq: DiophantineEquation) -> Terms:
    return [(coefficient, exponents) for exponents, coefficient in eq.coefficients.items()]


def _evaluate(terms: Terms, x: Sequence[int]) -> int:
    total = 0
    for coefficient, exponents in terms:
        value = coefficient
        for v, e in zip(x, exponents):
            if e:
                value *= v**e
        total += value
    return total


def _derivatives(terms: Terms, n: int) -> list[Terms]:
    result: list[Terms] = []
    for i in range(n):
        d: Terms = []
        for coefficient, exponents in terms:
            if exponents[i]:
                e = list(exponents)
                e[i] -= 1
                d.append((coefficient*exponents[i], tuple(e)))
        result.append(d)
    return result


def _valuation(v: int, p: int) -> Optional[int]:
    if v == 0:
        return None
    e = 0
    while v % p == 0:
        v //= p
        e += 1
    return e


def _local_status(terms: Terms, n: int, p: int, max_exponent: int) -> tuple[Optional[bool], int]:
    """``(False, k)``: no solution modulo ``p**k``; ``(True, k)``: a
    solution modulo ``p**k`` which Hensel's lemma lifts to ``Z_p``;
    ``(None, k)``: undecided within the budget."""
    if p**n > _LOCAL_BUDGET:
        return None, 0
    derivatives = _derivatives(terms, n)
    roots = [x for x in product(range(p), repeat=n) if _evaluate(terms, x) % p == 0]
    k = 1
    while True:
        if not roots:
            return False, k
        for x in roots:
            valuations = [_valuation(_evaluate(d, x), p) for d in derivatives]
            finite = [v for v in valuations if v is not None]
            if finite and min(finite) < k and 2*min(finite) + 1 <= k:
                return True, k
        if k >= max_exponent or len(roots)*p**n > _LOCAL_BUDGET:
            return None, k
        modulus = p**k
        lifted: list[tuple[int, ...]] = []
        for x in roots:
            for t in product(range(p), repeat=n):
                y = tuple(xi + modulus*ti for xi, ti in zip(x, t))
                if _evaluate(terms, y) % (modulus*p) == 0:
                    lifted.append(y)
        roots = lifted
        k += 1


def _obstruction(terms: Terms, n: int, primes: Sequence[int], max_exponent: int = 8) -> Optional[int]:
    for p in primes:
        status, k = _local_status(terms, n, p, max_exponent)
        if status is False:
            return p**k
    return None


def _equation(eq: Union[ExprLike, DiophantineEquation]) -> DiophantineEquation:
    return eq if isinstance(eq, DiophantineEquation) else DiophantineEquation(eq)


def local_obstruction(eq: Union[ExprLike, DiophantineEquation], primes: Optional[Sequence[int]] = None,
                      max_exponent: int = 8) -> Optional[int]:
    """A modulus ``p**k`` modulo which the polynomial equation ``eq = 0``
    (integer coefficients) has no solution, which proves that it has no
    integer solution; ``None`` when none is found at the primes tried
    (those up to 13 by default, the powers up to ``p**max_exponent``).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_quadratic import local_obstruction
    >>> x, y, z = symbols('x y z')
    >>> local_obstruction(x**2 + y**2 - 3), local_obstruction(x**2 - 2*y**2 - 5), local_obstruction(x**2 + y**2 - 5)
    (4, 8, None)
    >>> local_obstruction(x**4 + y**4 + z**4 - 7), local_obstruction(x**3 + y**3 + z**3 - 4)
    (8, 9)
    """
    equation = _equation(eq)
    if primes is None:
        primes = [2, 3, 5, 7, 11, 13]
    return _obstruction(_terms_of(equation), equation.dimension, primes, max_exponent)


# ---------------------------------------------------------------------------
# solutions in a box, one solution, the rational points

def integer_points(eq: Union[ExprLike, DiophantineEquation], bound: int) -> set[tuple[int, ...]]:
    """Every integer solution of the quadratic equation ``eq = 0`` with all
    the coordinates in ``[-bound, bound]``, by the exact roots in the last
    unknown of degree 2 (or 1) for every value of the others.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_quadratic import integer_points
    >>> x, y, z = symbols('x y z')
    >>> sorted(integer_points(x*y + y*z + z*x - 1, 2))
    [(-1, -1, 0), (-1, 0, -1), (0, -1, -1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    """
    equation = _equation(eq)
    if equation.total_degree > 2:
        raise ValueError('integer_points takes quadratic equations')
    n = equation.dimension
    # the unknown solved for: a square one if any
    last = max(range(n), key=lambda i: (equation.square(i) != 0, equation.linear(i) != 0))
    others = [i for i in range(n) if i != last]
    terms = _terms_of(equation)
    result: set[tuple[int, ...]] = set()
    for values in product(range(-bound, bound + 1), repeat=n - 1):
        point = [0]*n
        for i, v in zip(others, values):
            point[i] = v
        # F = a*z**2 + e*z + f in the last unknown
        a = equation.square(last)
        e = 0
        f = 0
        for coefficient, exponents in terms:
            power_of_last = exponents[last]
            value = coefficient
            for i in others:
                if exponents[i]:
                    value *= point[i]**exponents[i]
            if power_of_last == 1:
                e += value
            elif power_of_last == 0:
                f += value
        roots: list[int] = []
        if a == 0:
            if e == 0:
                if f == 0:
                    roots = list(range(-bound, bound + 1))
            elif f % e == 0:
                roots = [-f//e]
        else:
            disc = e*e - 4*a*f
            if disc >= 0:
                s = isqrt(disc)
                if s*s == disc:
                    roots = [num//(2*a) for num in {-e + s, -e - s} if num % (2*a) == 0]
        for z in roots:
            if -bound <= z <= bound:
                point[last] = z
                result.add(tuple(point))
    return result


def quadratic_point(eq: Union[ExprLike, DiophantineEquation], bound: int = 50) -> Optional[tuple[int, ...]]:
    """An integer solution of a quadratic equation in three or more
    unknowns, ``None`` when it is proved that there is none (by
    :func:`solve_quadratic` or an obstruction); ``NotImplementedError``
    when no solution with coordinates up to ``bound`` was found and none
    is proved impossible.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_quadratic import quadratic_point
    >>> x, y, z = symbols('x y z')
    >>> quadratic_point(2*x**2 - 3*y**2 + 5*z**2 + x*y - 7), quadratic_point(x**2 + y**2 + z**2 - 7)
    ((-1, 0, -1), None)
    """
    equation = _equation(eq)
    if equation.total_degree != 2 or equation.dimension < 3:
        raise ValueError('quadratic_point takes quadratic equations in three or more unknowns')
    if _obstruction(_terms_of(equation), equation.dimension, [2, 3, 5, 7]) is not None:
        return None
    try:
        families = solve_quadratic(equation, Symbol('t', integer=True)) if handles_quadratic(equation) else None
    except NotImplementedError:
        families = None
    if families is not None:
        for family in sorted(families, key=str):
            parameters = sorted(set().union(*[v.free_symbols for v in family]), key=str)
            values: dict[Symbol, Integer] = {s: Integer(0) for s in parameters}
            point = [to_expr(v.subs(values)) for v in family]
            if all(isinstance(v, Integer) for v in point):
                return tuple(v.p for v in point if isinstance(v, Integer))
        if not families:
            return None
    size = 1
    while size <= bound:
        points = integer_points(equation, size)
        if points:
            return min(points, key=lambda v: (max(map(abs, v)), v))
        size = min(2*size, bound) if size < bound else bound + 1
    raise NotImplementedError('no solution of %s = 0 with coordinates up to %d, and none proved impossible'
                              % (equation.equation, bound))


def rational_parametrization(eq: Union[ExprLike, DiophantineEquation], point: Sequence[Union[int, Fraction]],
                             parameters: Optional[Sequence[Symbol]] = None) -> Solution:
    """The rational points of the quadric ``eq = 0`` from one of them,
    ``P``: the second intersection ``P - (L(d)/Q(d))*d`` of the line in
    the direction ``d`` with the quadric, ``L(d) = grad F(P).d``, ``Q`` the
    quadratic part; ``d`` are the ``parameters`` (``d_0, d_1, ...``). Every
    rational point other than ``P`` is the value at a rational ``d`` with
    ``Q(d) != 0`` (``d`` its direction from ``P``), except the points of
    the lines through ``P`` in the quadric (``Q(d) = L(d) = 0``): of a
    pair of lines through ``P`` only the other line is parametrised.
    The default names ``d_i`` avoid those of the unknowns (``d_0_``
    when ``d_0`` is one). ``ValueError`` when ``P`` is not on the quadric
    and when it is a singular point (``grad F(P) = 0``: the vertex of a
    cone, a point of a double line), where every line through ``P`` lies
    in the quadric or meets it only at ``P``, so that the formula gives
    the constant ``P``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_quadratic import rational_parametrization
    >>> x, y, z = symbols('x y z')
    >>> X = rational_parametrization(x*y + y*z + z*x - 1, (1, 1, 0))
    >>> X[2]
    -d_2*(d_0 + d_1 + 2*d_2)/(d_0*d_1 + d_0*d_2 + d_1*d_2)
    >>> rational_parametrization(x**2 - y**2, (1, 1))         # the line x = -y
    (-d_0*(2*d_0 - 2*d_1)/(d_0**2 - d_1**2) + 1, -d_1*(2*d_0 - 2*d_1)/(d_0**2 - d_1**2) + 1)
    """
    equation = _equation(eq)
    if equation.total_degree != 2:
        raise ValueError('rational_parametrization takes quadratic equations')
    n = equation.dimension
    q = _Quadric(equation)
    P = [Fraction(v) for v in point]
    if len(P) != n:
        raise ValueError('the point needs %d coordinates' % n)
    value = sum((q.A[i][j]*P[i]*P[j] for i in range(n) for j in range(n)), Fraction(0))/2 + \
        sum((q.b[i]*P[i] for i in range(n)), Fraction(0)) + q.c
    if value != 0:
        raise ValueError('%s is not a point of the quadric' % (tuple(point),))
    gradient = [sum((q.A[i][j]*P[j] for j in range(n)), Fraction(0)) + q.b[i] for i in range(n)]
    if not any(gradient):
        # sympy/sympy#32050 VI14: the parametrisation was the constant P
        raise ValueError('%s is a singular point of the quadric: no line through it meets the quadric again'
                         % (tuple(point),))
    d: list[Symbol] = []
    if parameters is not None:
        d = list(parameters)
    else:
        # sympy/sympy#32050 VI3: an equation in d_0, d_1 had the parameters d_0, d_1
        taken = {s.name for s in equation.symbols}
        for i in range(n):
            name = 'd_%d' % i
            while name in taken:
                name += '_'
            d.append(Symbol(name))
    if len(d) != n:
        raise ValueError('%d parameters for %d unknowns' % (len(d), n))
    L = add(*[mul(_fraction_expr(gradient[i]), d[i]) for i in range(n)])
    Q = add(*[mul(Integer(q.A[i][i]//2), power(d[i], Integer(2))) for i in range(n)],
            *[mul(Integer(q.A[i][j]), d[i], d[j]) for i in range(n) for j in range(i + 1, n)])
    ratio = mul(L, power(Q, Integer(-1)))
    return tuple(add(_fraction_expr(P[i]), mul(Integer(-1), ratio, d[i])) for i in range(n))
