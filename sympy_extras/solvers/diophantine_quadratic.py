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
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.ntheory.quadratic_forms import (form_anisotropic_place, rational_diagonalization,
                                                  represents_rationally)
from sympy_extras.solvers.conics import cone_families
from sympy_extras.solvers.diophantine import (GENERAL_PYTHAGOREAN, GENERAL_SUM_OF_SQUARES,
                                              HOMOGENEOUS_TERNARY_QUADRATIC, HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL,
                                              DiophantineEquation, Solution, _binary_quadratic,
                                              _solve_ternary_quadratic)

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
    return eq.total_degree == 2 and eq.dimension >= 3 and eq.kind not in (GENERAL_SUM_OF_SQUARES, GENERAL_PYTHAGOREAN)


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
