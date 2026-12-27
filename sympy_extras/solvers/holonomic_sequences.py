r"""Holonomic (P-recursive) sequences: guessing, closure properties,
generating functions and asymptotics.

A sequence `a(0), a(1), \ldots` of rational numbers is *holonomic* (or
*P-recursive*) when it satisfies a linear recurrence with polynomial
coefficients,

.. math:: p_r(n)\, a(n + r) + \cdots + p_1(n)\, a(n + 1) + p_0(n)\, a(n) = 0.

A :class:`HolonomicSequence` is such a recurrence over `\mathbb{Q}[n]`
together with its *start* `s`, the first `n` from which it holds, and the
initial values `a(0), \ldots, a(m - 1)`: as many as are needed for the
recurrence to determine every later value, that is up to beyond the last
integer zero `n \ge s` of the leading coefficient `p_r`. The values before
`s` are free (the recurrence says nothing about them), so that a
recurrence which holds only from some index on, as the closure
properties and the conversions from differential equations produce them,
needs no artificial factor. The representation is exact: every later
term is computed by the recurrence over `\mathbb{Q}`.

The algorithms
==============

* **Guessing** (:func:`guess_holonomic_sequence`): the recurrence of
  least size is searched among the first terms only (Hermite–Padé
  linear algebra, :func:`sympy_extras.concrete.guess.guess_recurrence`,
  [Kauers2009]_) and accepted only when it also holds on the terms held
  back, which the search has not seen. :func:`find_linear_recurrence` does
  the same for constant coefficients with the Berlekamp–Massey algorithm.
  A guess is a conjecture; :meth:`HolonomicSequence.minimized` proves the
  guess of a smaller recurrence for a sequence which is already holonomic.
* **Closure properties** (:meth:`~HolonomicSequence.__add__`, the
  termwise product :meth:`~HolonomicSequence.__mul__`,
  :meth:`~HolonomicSequence.partial_sums`,
  :meth:`~HolonomicSequence.apply_operator`): for `n \ge b` (`b` past the
  start and the zeros of the leading coefficient) the recurrence writes
  every shift `a(n + k)` as a combination
  `\sum_{j < r} c_{k,j}(n)\, a(n + j)` with rational functions
  `c_{k,j} \in \mathbb{Q}(n)`; the shifts of a sum, a product or a partial
  sum are vectors in the space spanned by the products of these bases, and
  the first linear dependency among them over `\mathbb{Q}(n)` is a
  recurrence of the result which holds for `n \ge b` exactly (the
  identity of rational functions holds wherever they are defined)
  [SalvyZimmermann1994]_, [KauersPaule2011]_, Section 7. The Cauchy product
  (:meth:`~HolonomicSequence.cauchy_product`) is the product of the
  generating functions: the same linear algebra over `\mathbb{Q}(x)` on
  the derivatives `f^{(i)} g^{(j)}`, an identity of formal power series.
  The dependency is found by evaluating the vectors at a point (vectors
  independent there are independent), then computed exactly by Cramer's
  rule with minors interpolated from their values below a degree bound,
  and checked on every coordinate.
  :meth:`~HolonomicSequence.minimized` guesses a smaller recurrence from
  the terms and proves it: the guessed operator applied to the sequence is
  a holonomic sequence whose first terms, enough to determine it, vanish.
* **Generating functions**: with `\theta = x\, d/dx`, the recurrence
  holding for `n \ge s` gives
  `\sum_i x^{r-i} p_i(\theta - i)\, f(x) = g(x)` for
  `f = \sum a(n) x^n`, a polynomial `g` of degree below `s + r` computed
  from the first terms (:meth:`HolonomicSequence.differential_equation`,
  gfun's ``rectodiffeq`` [SalvyZimmermann1994]_); `g D - g'` applied to
  both sides makes the equation homogeneous. Conversely, the coefficient
  of `x^N` in `\sum_k Q_k(x) f^{(k)}(x) = g(x)` is a recurrence for the
  Taylor coefficients (:class:`HolonomicFunction`, ``diffeqtorec``) which
  holds from `N` past the degree of `g` on, the relations below being
  conditions on the initial values, checked.
* **Asymptotics**: the Newton polygon of the recurrence (the upper convex
  hull of the points `(i, \deg p_i)`) gives the leading terms of its
  formal solutions in the sense of Birkhoff and Trjitzinsky
  [Birkhoff1930]_, [WimpZeilberger1985]_: an edge of slope `-\mu` and a
  root `\rho` of its characteristic polynomial give the growth
  `n!^\mu \rho^n n^\alpha`, `\alpha` from the next order when `\rho` is
  simple and `\mu` an integer (:meth:`~HolonomicSequence.formal_solutions`).
  :meth:`~HolonomicSequence.asymptotic_estimate` proves the leading term of
  the sequence itself in two cases: a recurrence of order one, where the
  sequence is a product of gamma functions and the constant is exact; and
  a recurrence whose Newton polygon is a single edge of integer slope with
  distinct roots, one of them real and of largest modulus (or a recurrence
  of order two with two such edges, [WongLi1992]_), where the
  theorem of Birkhoff and Adams [Birkhoff1911]_, [Adams1928]_ gives a basis
  of solutions `y_j(n) \sim n!^\mu \rho_j^n n^{\alpha_j}` and an exact
  certificate shows that the sequence has a nonzero component on the
  dominant one: a cone of vectors `x` with `L x_i \le x_{i+1} \le U x_i`,
  `L` above the modulus of every other root, mapped into itself by the
  recurrence for every `n \ge N` (polynomial inequalities in `n`, decided
  by exact real root isolation), which contains the state of the sequence
  at some `n \ge N`. The constant is then known by its sign only.

Behaviour decisions (also in ``docs/conventions.md``):

* a recurrence holds from its start ``s`` on, the values before are free;
  the representation keeps the least number of initial values which
  determine the sequence, and the constructor checks the given values
  against the recurrence;
* the growth is written ``factorial(n)**mu*rho**n*n**alpha`` (not with
  ``gamma(n)``);
* the differential equation of the generating function is inhomogeneous
  unless ``homogeneous=True`` is asked;
* :meth:`~HolonomicSequence.asymptotic_estimate` returns ``None`` when the
  leading term cannot be proved, never a conjecture.

Examples
========

>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.solvers.holonomic_sequences import (HolonomicSequence, guess_holonomic_sequence,
...     find_linear_recurrence)
>>> n, x = Symbol('n'), Symbol('x')
>>> a, f = Function('a'), Function('f')
>>> catalan = HolonomicSequence([[-4, -2], [1, 2]], [1])
>>> print(*catalan.terms(8))
1 1 2 5 14 42 132 429
>>> catalan.differential_equation(f, x)
(2*x - 1)*f(x) + (4*x**2 - x)*Derivative(f(x), x) + 1
>>> catalan.asymptotic_estimate().as_expr(n)
4**n/(sqrt(pi)*n**(3/2))
>>> motzkin = guess_holonomic_sequence([1, 1, 2, 4, 9, 21, 51, 127, 323, 835, 2188, 5798, 15511, 41835, 113634])
>>> motzkin.recurrence(a, n)
(-3*n - 3)*a(n) + (-2*n - 5)*a(n + 1) + (n + 4)*a(n + 2)
>>> motzkin.asymptotic_estimate()
AsymptoticEstimate(3**n/n**(3/2), constant positive)
>>> find_linear_recurrence([0, 1, 1, 2, 3, 5, 8, 13, 21, 34]).recurrence(a, n)
-a(n) - a(n + 1) + a(n + 2)
>>> print(*(catalan*catalan).terms(5)), print(*catalan.partial_sums().terms(5))
1 1 4 25 196
1 2 4 9 23
(None, None)
>>> print(*catalan.cauchy_product(catalan).terms(5))
1 2 5 14 42

References
==========

.. [SalvyZimmermann1994] B. Salvy, P. Zimmermann, *GFUN: a Maple package
   for the manipulation of generating and holonomic functions in one
   variable*, ACM Transactions on Mathematical Software 20 (1994),
   163-177.
.. [Kauers2009] M. Kauers, *Guessing handbook*, RISC Report 09-07,
   Johannes Kepler Universität Linz, 2009.
.. [KauersPaule2011] M. Kauers, P. Paule, *The Concrete Tetrahedron*,
   Springer, 2011, Sections 7.1-7.3.
.. [Stanley1980] R. P. Stanley, *Differentiably finite power series*,
   European Journal of Combinatorics 1 (1980), 175-188.
.. [Birkhoff1911] G. D. Birkhoff, *General theory of linear difference
   equations*, Transactions of the AMS 12 (1911), 243-284.
.. [Adams1928] C. R. Adams, *On the irregular cases of the linear ordinary
   difference equation*, Transactions of the AMS 30 (1928), 507-541.
.. [Birkhoff1930] G. D. Birkhoff, *Formal theory of irregular linear
   difference equations*, Acta Mathematica 54 (1930), 205-246.
.. [WimpZeilberger1985] J. Wimp, D. Zeilberger, *Resurrecting the
   asymptotics of linear recurrences*, Journal of Mathematical Analysis
   and Applications 111 (1985), 162-176.
.. [CharGeddesGonnet1989] B. W. Char, K. O. Geddes, G. H. Gonnet, *GCDHEU:
   heuristic polynomial GCD algorithm based on integer GCD computation*,
   Journal of Symbolic Computation 7 (1989), 31-48.
.. [WongLi1992] R. Wong, H. Li, *Asymptotic expansions for second-order
   linear difference equations*, Journal of Computational and Applied
   Mathematics 41 (1992), 65-94.
.. [Elaydi2005] S. Elaydi, *An Introduction to Difference Equations*, 3rd
   ed., Springer, 2005, Chapter 8 (Poincaré, Perron, Birkhoff–Adams).
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product as cartesian_product
from math import gcd
from typing import Callable, Final, Optional, Sequence, Union

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, UndefinedFunction, diff, expand
from sympy_extras.core.numbers import Integer, Rational, number_from_fraction
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.densearith import dup_add, dup_mul, dup_mul_ground, dup_neg, dup_quo, dup_rem, dup_sub
from sympy_extras.polys.densetools import dup_clear_denoms, dup_diff, dup_eval, dup_monic, dup_shift
from sympy_extras.polys.domains import QQ, ZZ
from sympy_extras.polys.domains.fractionfield import FracElement, FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.euclidtools import dup_lcm, dup_qq_gcd
from sympy_extras.polys.factortools import dup_qq_factor
from sympy_extras.polys.heuristicgcd import heugcd
from sympy_extras.polys.polyerrors import HeuristicGCDFailed
from sympy_extras.polys.rings import PolyElement, PolyRing

__all__ = ['HolonomicSequence', 'HolonomicFunction', 'FormalSolution', 'AsymptoticEstimate',
           'holonomic_sequence', 'holonomic_function', 'guess_holonomic_sequence', 'find_linear_recurrence',
           'recurrence_to_differential_equation', 'differential_equation_to_recurrence']

#: a dense polynomial over ``QQ``, highest degree first
Polynomial = list[Fraction]

#: the coefficients ``p_0, ..., p_r`` of a recurrence, or ``Q_0, ..., Q_d`` of a differential equation
Operator = list[Polynomial]

#: a rational function of ``QQ(n)`` (or ``QQ(x)``)
RationalFunction = FracElement[Fraction]

#: a number accepted as a value or a coefficient
NumberLike = Union[int, Fraction, Expr]

_RING: Final[PolynomialRing[Fraction]] = PolynomialRing(QQ, 'n')
_FIELD: Final[FractionField[Fraction]] = FractionField(_RING)

#: the default share of the terms held back to check a guess
_HELD_BACK = 5

#: how far past the bound of the cone certificate the state of the sequence is searched for
_CERTIFICATE_SEARCH = 400

#: the largest order for which the cone certificate (``2**(r - 1)`` rays) is tried
_CERTIFICATE_ORDER = 8


# ---------------------------------------------------------------------------
# dense polynomials over QQ

def _fraction(value: NumberLike) -> Fraction:
    """A value as a fraction; ``ValueError`` for a value which is not a
    rational number."""
    if isinstance(value, bool):
        raise TypeError('a number is expected, not %r' % (value,))
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Rational):
        return Fraction(value.p, value.q)
    raise ValueError('%s is not a rational number' % (value,))


def _polynomial(coefficients: Sequence[NumberLike]) -> Polynomial:
    result = [_fraction(c) for c in coefficients]
    i = 0
    while i < len(result) and result[i] == 0:
        i += 1
    return result[i:]


def _value(p: Polynomial, at: int) -> Fraction:
    return dup_eval(p, Fraction(at), QQ)


def _shifted(p: Polynomial, h: int) -> Polynomial:
    """``p(n + h)``."""
    return dup_shift(p, Fraction(h), QQ)


def _coefficient(p: Polynomial, k: int) -> Fraction:
    """The coefficient of ``n**k``."""
    index = len(p) - 1 - k
    return p[index] if 0 <= index < len(p) else Fraction(0)


def _linear_product(roots: Sequence[int]) -> Polynomial:
    """``prod (n - root)``."""
    result: Polynomial = [Fraction(1)]
    for root in roots:
        result = dup_mul(result, [Fraction(1), Fraction(-root)], QQ)
    return result


def _integer_roots(p: Polynomial) -> list[int]:
    """The integer roots of ``p``, increasing (the real roots isolated in
    intervals narrower than one, the integers in them tested exactly)."""
    from math import ceil, floor
    from sympy_extras.polys.rootisolation import dup_isolate_real_roots
    if len(p) <= 1:
        return []
    roots: list[int] = []
    for (lo, hi), _ in dup_isolate_real_roots(p, Fraction(1, 2)):
        for candidate in range(ceil(lo), floor(hi) + 1):
            if _value(p, candidate) == 0:
                roots.append(candidate)
    return sorted(set(roots))


def _first_regular(operator: Operator, start: int) -> int:
    """The first ``n >= start`` from which the leading coefficient has no
    more integer zeros."""
    first = start
    for root in _integer_roots(operator[-1]):
        if root >= first:
            first = root + 1
    return first


def _primitive(operator: Operator) -> Operator:
    """The polynomials times one rational number: integer coefficients
    without common factor, the leading coefficient of the last nonzero
    polynomial positive."""
    common = 1
    content = 0
    for p in operator:
        for c in p:
            common = common*c.denominator//gcd(common, c.denominator)
    for p in operator:
        for c in p:
            content = gcd(content, int(c*common))
    if content == 0:
        return [list(p) for p in operator]
    factor = Fraction(common, content)
    last = [p for p in operator if p]
    if last and last[-1][0] < 0:
        factor = -factor
    return [[c*factor for c in p] for p in operator]


def _fast_gcd(f: Polynomial, g: Polynomial) -> Polynomial:
    """The monic gcd over ``QQ``: the heuristic gcd over ``ZZ`` (by
    evaluation at a large integer, [CharGeddesGonnet1989]_), the
    subresultants when it fails."""
    _, fz = dup_clear_denoms(f, QQ)
    _, gz = dup_clear_denoms(g, QQ)
    ring = PolyRing(ZZ, ['x'])

    def element(p: Polynomial) -> PolyElement[int]:
        degree = len(p) - 1
        return ring.from_dict({(degree - i,): c.numerator for i, c in enumerate(p) if c})

    try:
        h = heugcd(element(fz), element(gz))[0]
    except HeuristicGCDFailed:
        return dup_qq_gcd(f, g)
    dense = [Fraction(0)]*(h.degree() + 1)
    for monomial, c in h:
        dense[h.degree() - monomial[0]] = Fraction(c)
    return dup_monic(dense, QQ)


def _gcd_content(polynomials: Sequence[Polynomial]) -> Polynomial:
    """The monic gcd of the nonzero polynomials.

    With more than two, the gcd ``g`` of two linear combinations of them
    first: the gcd of all divides ``g``, and when ``g`` divides each of
    them it is the gcd (one gcd instead of one per polynomial)."""
    nonzero = [p for p in polynomials if p]
    if len(nonzero) > 2:
        first: Polynomial = []
        second: Polynomial = []
        for i, p in enumerate(nonzero):
            first = dup_add(first, dup_mul_ground(p, Fraction(i + 1), QQ), QQ)
            second = dup_add(second, dup_mul_ground(p, Fraction((i + 2)**2 + (-1)**i), QQ), QQ)
        if first and second:
            g = _fast_gcd(first, second)
            if all(not dup_rem(p, g, QQ) for p in nonzero):
                return g
    result: Polynomial = []
    for p in nonzero:
        result = list(p) if not result else _fast_gcd(result, p)
    return result if result else [Fraction(1)]


def _divided(polynomials: Sequence[Polynomial], g: Polynomial) -> Operator:
    if len(g) <= 1:
        return [list(p) for p in polynomials]
    return [dup_quo(p, g, QQ) if p else [] for p in polynomials]


def _rising(start: int, count: int) -> Polynomial:
    """``(n + start)(n + start + 1)...(n + start + count - 1)``."""
    return _linear_product([-(start + j) for j in range(count)])


def _falling_at(shift: int, count: int) -> Polynomial:
    """``(n + shift)(n + shift - 1)...(n + shift - count + 1)``."""
    return _linear_product([-(shift - j) for j in range(count)])


def _polynomial_expr(p: Polynomial, x: Expr) -> Expr:
    result: Expr = Integer(0)
    degree = len(p) - 1
    for k, c in enumerate(p):
        if c:
            result = result + number_from_fraction(c)*x**(degree - k)
    return result


def _format_number(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return 'Fraction(%d, %d)' % (value.numerator, value.denominator)


def _format_polynomials(operator: Operator) -> str:
    return '[%s]' % ', '.join('[%s]' % ', '.join(_format_number(c) for c in p) for p in operator)


# ---------------------------------------------------------------------------
# rational functions

def _rf(numer: Polynomial, denom: Polynomial) -> RationalFunction:
    return _FIELD.new(numer, denom)


def _rf_polynomial(p: Polynomial) -> RationalFunction:
    return FracElement(list(p), [Fraction(1)])


def _rf_shift(a: RationalFunction, h: int) -> RationalFunction:
    """``a(n + h)``: shifts keep the fraction reduced and the denominator
    monic."""
    if not a.numer:
        return a
    return FracElement(_shifted(a.numer, h), _shifted(a.denom, h))


def _rf_diff(a: RationalFunction) -> RationalFunction:
    if not a.numer:
        return a
    numer = dup_sub(dup_mul(dup_diff(a.numer, 1, QQ), a.denom, QQ), dup_mul(a.numer, dup_diff(a.denom, 1, QQ), QQ), QQ)
    return _rf(numer, dup_mul(a.denom, a.denom, QQ))


def _add_vectors(u: list[RationalFunction], v: list[RationalFunction]) -> list[RationalFunction]:
    return [_FIELD.add(a, b) for a, b in zip(u, v)]


def _scaled_vector(c: RationalFunction, v: list[RationalFunction]) -> list[RationalFunction]:
    return [_FIELD.mul(c, a) for a in v]


Column = tuple[list[Polynomial], Polynomial]
"""A vector of rational functions: polynomials over a common denominator."""


def _cleared(vector: list[RationalFunction]) -> Column:
    d: Polynomial = [Fraction(1)]
    for c in vector:
        if c.numer:
            d = dup_lcm(d, c.denom, QQ)
    return [dup_mul(c.numer, dup_quo(d, c.denom, QQ), QQ) if c.numer else [] for c in vector], d


def _column_value(column: Column, at: Fraction) -> list[Fraction]:
    d = dup_eval(column[1], at, QQ)
    return [dup_eval(p, at, QQ)/d for p in column[0]]


def _dependency(vectors: Callable[[int], Column], dimension: int) -> Operator:
    """The polynomials ``l_0, ..., l_K`` (``l_K`` nonzero, ``K`` least) of
    the first linear dependency ``sum l_k v_k = 0`` over ``QQ(n)`` of the
    vectors ``v_0, v_1, ...`` of length ``dimension``.

    The vectors are evaluated at a point which is no pole of theirs: while
    they are independent there they are independent over ``QQ(n)`` (a
    dependency over ``QQ(n)`` specialises). At the first dependency there,
    ``K`` rows on which ``v_0, ..., v_(K-1)`` are independent are chosen,
    and the kernel of these rows (one-dimensional) is computed by Cramer's
    rule, its minors interpolated from their values at as many points as
    their degree bound needs; the vector is then checked exactly on all
    the rows (a dependency at the point only is rejected: then the vectors
    are independent and the search goes on)."""
    columns: list[Column] = []
    point = Fraction(1009, 13)
    values: list[list[Fraction]] = []
    for K in range(dimension + 1):
        columns.append(vectors(K))
        moved = False
        while any(dup_eval(column[1], point, QQ) == 0 for column in columns):
            point += 1
            moved = True
        if moved:
            values = [_column_value(column, point) for column in columns[:-1]]
        values.append(_column_value(columns[-1], point))
        if not QQ.nullspace([[values[k][i] for k in range(K + 1)] for i in range(dimension)], K + 1):
            continue
        dependency = _cramer_dependency(columns, [[values[k][i] for k in range(K)] for i in range(dimension)])
        if dependency is not None:
            return dependency
        point += 1
        while any(dup_eval(column[1], point, QQ) == 0 for column in columns):
            point += 1
        values = [_column_value(column, point) for column in columns]
    raise RuntimeError('no linear dependency among %d vectors of length %d' % (dimension + 1, dimension))


def _independent_rows(matrix: list[list[Fraction]], count: int) -> list[int]:
    """Indices of ``count`` rows of the matrix of rank ``count``, linearly
    independent."""
    basis: list[tuple[int, list[Fraction]]] = []
    chosen: list[int] = []
    for index, row in enumerate(matrix):
        if len(chosen) == count:
            break
        r = list(row)
        for pivot, b in basis:
            if r[pivot]:
                factor = r[pivot]
                r = [x - factor*y for x, y in zip(r, b)]
        pivots = [j for j, x in enumerate(r) if x]
        if pivots:
            p = pivots[0]
            basis.append((p, [x/r[p] for x in r]))
            chosen.append(index)
    return chosen


def _solved(matrix: list[list[Fraction]], rhs: list[Fraction]) -> Optional[tuple[Fraction, list[Fraction]]]:
    """``det A`` and the solution of ``A x = b``, or ``None`` when ``A``
    is singular."""
    size = len(matrix)
    rows = [list(row) + [b] for row, b in zip(matrix, rhs)]
    det = Fraction(1)
    for j in range(size):
        pivot = next((i for i in range(j, size) if rows[i][j]), None)
        if pivot is None:
            return None
        if pivot != j:
            rows[j], rows[pivot] = rows[pivot], rows[j]
            det = -det
        p = rows[j][j]
        det *= p
        rows[j] = [x/p for x in rows[j]]
        for i in range(size):
            if i != j and rows[i][j]:
                factor = rows[i][j]
                rows[i] = [x - factor*y for x, y in zip(rows[i], rows[j])]
    return det, [rows[i][size] for i in range(size)]


def _interpolated(points: list[Fraction], values: list[Fraction]) -> Polynomial:
    """The polynomial of degree below ``len(points)`` with these values
    (Newton's divided differences)."""
    coefficients = list(values)
    count = len(points)
    for level in range(1, count):
        for i in range(count - 1, level - 1, -1):
            coefficients[i] = (coefficients[i] - coefficients[i - 1])/(points[i] - points[i - level])
    result: Polynomial = []
    for i in range(count - 1, -1, -1):
        result = dup_add(dup_mul(result, [Fraction(1), -points[i]], QQ), [coefficients[i]] if coefficients[i] else [], QQ)
    return result


def _cramer_dependency(columns: list[Column], sample: list[list[Fraction]]) -> Optional[Operator]:
    """The dependency of the last of these vectors on the others, ``K`` of
    them independent (``sample``: their values at a point), or ``None``
    when there is none."""
    K = len(columns) - 1
    dimension = len(columns[0][0])
    # each column times its denominator: polynomial entries
    denominators = [column[1] for column in columns]
    entries = [column[0] for column in columns]
    rows = _independent_rows(sample, K)
    degrees = [[len(entries[k][i]) - 1 for k in range(K + 1)] for i in rows]
    by_columns = sum(max(degrees[r][k] for r in range(K)) for k in range(K + 1)) - min(
        max(degrees[r][k] for r in range(K)) for k in range(K + 1)) if K else 0
    by_rows = sum(max(row) for row in degrees)
    bound = max(min(by_columns, by_rows), 0)
    points: list[Fraction] = []
    minors: list[list[Fraction]] = [[] for _ in range(K + 1)]
    t = Fraction(0)
    while len(points) <= bound:
        t += 1
        matrix = [[dup_eval(entries[k][i], t, QQ) for k in range(K)] for i in rows]
        rhs = [dup_eval(entries[K][i], t, QQ) for i in rows]
        solved = _solved(matrix, rhs)
        if solved is None:
            continue
        det, solution = solved
        points.append(t)
        for k in range(K):
            minors[k].append(-det*solution[k])
        minors[K].append(det)
    kernel = [_interpolated(points, m) for m in minors]
    # the check on every row: sum_k m_k(n) entries_k(n) = 0
    for i in range(dimension):
        total: Polynomial = []
        for k in range(K + 1):
            total = dup_add(total, dup_mul(kernel[k], entries[k][i], QQ), QQ)
        if total:
            return None
    # sum_k m_k entries_k = sum_k (m_k d_k) v_k
    return [dup_mul(m, d, QQ) if m else [] for m, d in zip(kernel, denominators)]


# ---------------------------------------------------------------------------
# holonomic sequences

def _normalized(operator: Operator, start: int) -> tuple[Operator, int]:
    """The operator without zero polynomials at either end (a zero
    ``p_0`` shifts the recurrence down and its start up) and primitive."""
    operator = [list(p) for p in operator]
    while operator and not operator[-1]:
        operator.pop()
    if not operator:
        raise ValueError('the recurrence is zero')
    while not operator[0]:
        # sum_{i >= 1} p_i(n) a(n + i) = 0 for n >= s is
        # sum_j p_{j+1}(m - 1) a(m + j) = 0 for m >= s + 1
        operator = [_shifted(p, -1) for p in operator[1:]]
        start += 1
    return _primitive(operator), start


def _relation(integers: list[list[int]], values: Sequence[Fraction], n: int) -> Fraction:
    """``sum_i p_i(n) a(n + i)``, the values below index 0 zero."""
    total = Fraction(0)
    for i, p in enumerate(integers):
        k = n + i
        if k < 0 or not p:
            continue
        value = values[k]
        if value:
            total += _integer_value(p, n)*value
    return total


def _integer_value(p: list[int], at: int) -> int:
    value = 0
    for c in p:
        value = value*at + c
    return value


class HolonomicSequence:
    """A sequence of rational numbers with a linear recurrence with
    polynomial coefficients.

    The recurrence ``sum_i p_i(n) a(n + i) = 0`` holds for ``n >= start``;
    ``coefficients`` are the polynomials ``p_0, ..., p_r`` (dense lists,
    highest degree first, integer coefficients without common factor),
    ``initial`` the values ``a(0), ..., a(m - 1)`` which determine the
    sequence: ``m - r`` is past ``start`` and past the integer zeros of
    the leading coefficient ``p_r``. More initial values may be given:
    they are checked against the recurrence (``ValueError`` when they do
    not satisfy it) and only the necessary ones are kept. A zero ``p_0``
    shifts the recurrence down and its start up.

    Parameters
    ==========

    coefficients : the polynomials ``p_0, ..., p_r`` as lists of numbers,
        highest degree first.
    initial : the first values.
    start : the first ``n`` at which the recurrence holds.

    Examples
    ========

    >>> from fractions import Fraction
    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
    >>> n, a = Symbol('n'), Function('a')
    >>> fibonacci = HolonomicSequence([[-1], [-1], [1]], [0, 1])
    >>> print(*fibonacci.terms(10))
    0 1 1 2 3 5 8 13 21 34

    The leading coefficient ``n - 3`` vanishes at ``n = 3``: the value
    ``a(4)`` is free, given with the initial values.

    >>> s = HolonomicSequence([[-1, 1], [1, -3]], [1, Fraction(1, 3), 0, 0, 7])
    >>> print(*s.terms(7))
    1 1/3 0 0 7 21 42
    >>> s.recurrence(a, n)
    (1 - n)*a(n) + (n - 3)*a(n + 1)
    >>> HolonomicSequence([[-1, 1], [1, -3]], [1, Fraction(1, 3)])
    Traceback (most recent call last):
    ...
    ValueError: 5 initial values are needed, a(0), ..., a(4)
    """

    def __init__(self, coefficients: Sequence[Sequence[NumberLike]], initial: Sequence[NumberLike],
                 start: int = 0) -> None:
        if start < 0:
            raise ValueError('the start of a recurrence must not be negative')
        operator, start = _normalized([_polynomial(p) for p in coefficients], start)
        values = [_fraction(v) for v in initial]
        r = len(operator) - 1
        first = _first_regular(operator, start)
        needed = first + r
        if len(values) < needed:
            raise ValueError('%d initial values are needed, a(0), ..., a(%d)' % (needed, needed - 1))
        integers = [[int(c) for c in p] for p in operator]
        for n in range(start, len(values) - r):
            if _relation(integers, values, n) != 0:
                raise ValueError('the values do not satisfy the recurrence at n = %d' % n)
        #: the polynomials ``p_0, ..., p_r``
        self.coefficients: Final[Operator] = operator
        #: the first ``n`` at which the recurrence holds
        self.start: Final[int] = start
        #: the values which determine the sequence
        self.initial: Final[list[Fraction]] = values[:needed]
        #: the first ``n`` from which the recurrence determines ``a(n + r)``
        self.base: Final[int] = first
        self._integers: Final[list[list[int]]] = integers
        # the terms computed so far (a cache)
        self._terms: list[Fraction] = values

    # -- the sequence

    @property
    def order(self) -> int:
        """The order ``r`` of the recurrence."""
        return len(self.coefficients) - 1

    @property
    def degree(self) -> int:
        """The largest degree of the coefficients."""
        return max(len(p) - 1 for p in self.coefficients)

    def terms(self, count: int) -> list[Fraction]:
        """The values ``a(0), ..., a(count - 1)``."""
        a = self._terms
        r = self.order
        integers = self._integers
        while len(a) < count:
            n = len(a) - r
            rest = Fraction(0)
            for i in range(r):
                value = a[n + i]
                if value and integers[i]:
                    rest += _integer_value(integers[i], n)*value
            a.append(-rest/_integer_value(integers[r], n))
        return a[:count]

    def term(self, k: int) -> Fraction:
        """The value ``a(k)``."""
        return self.terms(k + 1)[k]

    def recurrence(self, a: UndefinedFunction, n: Symbol) -> Expr:
        """The left-hand side ``sum_i p_i(n) a(n + i)`` of the recurrence."""
        result: Expr = Integer(0)
        for i, p in enumerate(self.coefficients):
            if p:
                result = result + _polynomial_expr(p, n)*a(n + i)
        return result

    def is_zero(self) -> bool:
        """Whether every term is zero."""
        return not any(self.initial)

    def zero_from(self) -> Optional[int]:
        """The least ``k`` with ``a(n) = 0`` for every ``n >= k``, or
        ``None`` when the sequence is not eventually zero.

        A window of ``r`` zeros at ``n >= base`` stays zero; going down,
        the recurrence determines ``a(n)`` from the window where ``p_0(n)``
        does not vanish, so that the last nonzero term of an eventually
        zero sequence is below the base or at an integer zero of ``p_0``.

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> print(*HolonomicSequence([[-1, 5], [1]], [1]).terms(8))          # a(n + 1) = (n - 5) a(n)
        1 -5 20 -60 120 -120 0 0
        >>> HolonomicSequence([[-1, 5], [1]], [1]).zero_from(), HolonomicSequence([[-1], [1]], [1]).zero_from()
        (6, None)
        """
        r = self.order
        top = self.base
        for root in _integer_roots(self.coefficients[0]):
            if root + 1 > top:
                top = root + 1
        values = self.terms(top + r)
        if any(values[top:top + r]):
            return None
        last = -1
        for k, value in enumerate(values):
            if value:
                last = k
        return last + 1

    def equals(self, other: HolonomicSequence) -> bool:
        """Whether the two sequences are equal (their difference is zero),
        decided exactly.

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> fibonacci = HolonomicSequence([[-1], [-1], [1]], [0, 1])
        >>> fibonacci.shifted(2).equals(fibonacci.shifted(1) + fibonacci)
        True
        """
        return (self - other).is_zero()

    def __repr__(self) -> str:
        text = 'HolonomicSequence(%s, [%s]' % (_format_polynomials(self.coefficients),
                                                ', '.join(_format_number(v) for v in self.initial))
        if self.start:
            text += ', start=%d' % self.start
        return text + ')'

    # -- constructors of the closure properties

    def _reduction(self) -> _Reduction:
        return _Reduction(self)

    def scaled(self, c: NumberLike) -> HolonomicSequence:
        """The sequence ``c*a(n)``."""
        factor = _fraction(c)
        if factor == 0:
            return _zero_sequence()
        return HolonomicSequence(self.coefficients, [v*factor for v in self.initial], self.start)

    def shifted(self, k: int) -> HolonomicSequence:
        """The sequence ``a(n + k)``, ``k >= 0``.

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> print(*HolonomicSequence([[-1], [-1], [1]], [0, 1]).shifted(5).terms(4))
        5 8 13 21
        """
        if k < 0:
            raise ValueError('a shift must not be negative')
        operator = [_shifted(p, k) for p in self.coefficients]
        start = max(self.start - k, 0)
        first = _first_regular(operator, start)
        count = first + self.order
        return HolonomicSequence(operator, self.terms(count + k)[k:], start)

    def __neg__(self) -> HolonomicSequence:
        return self.scaled(-1)

    def __add__(self, other: Union[HolonomicSequence, int, Fraction]) -> HolonomicSequence:
        """The termwise sum (a number is a constant sequence)."""
        if not isinstance(other, HolonomicSequence):
            other = _constant_sequence(_fraction(other))
        return _sum(self, other)

    def __radd__(self, other: Union[int, Fraction]) -> HolonomicSequence:
        return _sum(_constant_sequence(_fraction(other)), self)

    def __sub__(self, other: Union[HolonomicSequence, int, Fraction]) -> HolonomicSequence:
        if not isinstance(other, HolonomicSequence):
            other = _constant_sequence(_fraction(other))
        return _sum(self, other.scaled(-1))

    def __rsub__(self, other: Union[int, Fraction]) -> HolonomicSequence:
        return _sum(_constant_sequence(_fraction(other)), self.scaled(-1))

    def __mul__(self, other: Union[HolonomicSequence, int, Fraction]) -> HolonomicSequence:
        """The termwise (Hadamard) product; a number scales."""
        if not isinstance(other, HolonomicSequence):
            return self.scaled(_fraction(other))
        return _hadamard(self, other)

    def __rmul__(self, other: Union[int, Fraction]) -> HolonomicSequence:
        return self.scaled(_fraction(other))

    def partial_sums(self) -> HolonomicSequence:
        """The sequence ``s(n) = a(0) + ... + a(n)``.

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> inverses = HolonomicSequence([[1, 0], [-1, -1]], [0, 1], start=1)        # 0, 1, 1/2, 1/3, ...
        >>> harmonic = inverses.partial_sums()
        >>> print(*harmonic.terms(5))
        0 1 3/2 11/6 25/12
        >>> harmonic
        HolonomicSequence([[1, 1], [-2, -3], [1, 2]], [0, 1, Fraction(3, 2)], start=1)
        """
        return _partial_sums(self)

    def apply_operator(self, coefficients: Sequence[Sequence[NumberLike]]) -> HolonomicSequence:
        """The sequence ``d(n) = sum_i l_i(n) a(n + i)`` for the
        polynomials ``l_0, l_1, ...`` (lists, highest degree first).

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> fibonacci = HolonomicSequence([[-1], [-1], [1]], [0, 1])
        >>> print(*fibonacci.apply_operator([[1, 0], [1]]).terms(6))        # n F(n) + F(n + 1)
        1 2 4 9 17 33
        """
        return _applied(self, [_polynomial(p) for p in coefficients])

    def cauchy_product(self, other: HolonomicSequence) -> HolonomicSequence:
        """The convolution ``c(n) = sum_{k=0}^{n} a(k) b(n - k)``: the
        coefficients of the product of the generating functions.

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> ones = HolonomicSequence([[-1], [1]], [1])
        >>> print(*ones.cauchy_product(ones).terms(5))
        1 2 3 4 5
        >>> print(*ones.cauchy_product(ones).cauchy_product(ones).terms(5))
        1 3 6 10 15
        """
        return _cauchy(self, other)

    def minimized(self, terms: Optional[int] = None) -> HolonomicSequence:
        """The sequence with a recurrence of smaller order when one is
        found by guessing from ``terms`` terms (by default enough for
        the order and degree at hand) and proved: the guessed operator
        applied to the sequence vanishes (:meth:`apply_operator`,
        :meth:`zero_from`). The sequence itself otherwise.

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> fibonacci = HolonomicSequence([[-1], [-1], [1]], [0, 1])
        >>> cassini = fibonacci.shifted(1)*fibonacci.shifted(1) - fibonacci*fibonacci.shifted(2)
        >>> cassini.order, cassini.minimized()
        (3, HolonomicSequence([[1], [1]], [1]))
        """
        return _minimized(self, terms)

    # -- generating functions

    def differential_equation(self, f: UndefinedFunction, x: Symbol, homogeneous: bool = False) -> Expr:
        """The left-hand side of the linear differential equation of the
        generating function ``f(x) = sum a(n) x**n`` (inhomogeneous, its
        right-hand side moved to the left, unless ``homogeneous``).

        Examples
        ========

        >>> from sympy_extras.core import Function, Symbol
        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> f, x = Function('f'), Symbol('x')
        >>> HolonomicSequence([[-1], [1]], [1]).differential_equation(f, x)          # 1/(1 - x)
        (x - 1)*f(x) + 1
        >>> HolonomicSequence([[-1], [1]], [1]).differential_equation(f, x, homogeneous=True)
        (x - 1)*Derivative(f(x), x) + f(x)
        """
        return self.generating_function(homogeneous).as_expr(f, x)

    def generating_function(self, homogeneous: bool = False) -> HolonomicFunction:
        """The generating function ``sum a(n) x**n`` as the solution of a
        differential equation (:class:`HolonomicFunction`)."""
        coefficients, inhomogeneous = _sequence_ode(self)
        if homogeneous:
            coefficients = _homogenized(coefficients, inhomogeneous)
            inhomogeneous = []
        return HolonomicFunction(coefficients, self.initial, inhomogeneous)

    # -- asymptotics

    def formal_solutions(self) -> list[FormalSolution]:
        """The leading terms of the formal solutions of the recurrence
        (Birkhoff–Trjitzinsky): for each edge of the Newton polygon and
        each root of its characteristic polynomial,
        ``factorial(n)**mu*rho**n*n**alpha``, ``alpha`` when the root is
        simple and ``mu`` an integer (``None`` otherwise: such a solution
        may carry ``exp(c*n**(1/q))`` factors and logarithms).

        Examples
        ========

        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> derangements = HolonomicSequence([[-1, -1], [-1, -1], [1]], [1, 0])
        >>> derangements.formal_solutions()
        [FormalSolution((-1)**n/n), FormalSolution(factorial(n))]
        """
        return _formal_solutions(self.coefficients)

    def asymptotic_estimate(self) -> Optional[AsymptoticEstimate]:
        """The leading term of the sequence as ``n`` tends to infinity,
        when it can be proved from the recurrence, ``None`` otherwise
        (see the module docstring: a recurrence of order one, or a single
        edge of the Newton polygon with distinct roots and a certificate
        of dominance).

        Examples
        ========

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
        >>> n = Symbol('n')
        >>> HolonomicSequence([[-4, -2], [1, 2]], [1]).asymptotic_estimate().as_expr(n)      # Catalan
        4**n/(sqrt(pi)*n**(3/2))
        >>> apery = HolonomicSequence([[1, 3, 3, 1], [-34, -153, -231, -117], [1, 6, 12, 8]], [1, 5])
        >>> apery.asymptotic_estimate()
        AsymptoticEstimate((12*sqrt(2) + 17)**n/n**(3/2), constant positive)
        """
        return _asymptotic_estimate(self)


def _zero_sequence() -> HolonomicSequence:
    return HolonomicSequence([[1]], [])


def _constant_sequence(c: Fraction) -> HolonomicSequence:
    if c == 0:
        return _zero_sequence()
    return HolonomicSequence([[-1], [1]], [c])


class _Reduction:
    """The shifts ``a(n + k) = sum_{j < r} c_{k,j}(n) a(n + j)`` of a
    sequence, for ``n >= base``."""

    def __init__(self, sequence: HolonomicSequence) -> None:
        operator = sequence.coefficients
        self.order: Final[int] = sequence.order
        lead = operator[-1]
        self.tail: Final[list[RationalFunction]] = [_rf(dup_neg(p, QQ), lead) for p in operator[:-1]]
        self.rows: Final[list[list[RationalFunction]]] = [
            [_FIELD.one if i == k else _FIELD.zero for i in range(self.order)] for k in range(self.order)]

    def row(self, k: int) -> list[RationalFunction]:
        r = self.order
        if r == 0:
            return []
        while len(self.rows) <= k:
            last = [_rf_shift(c, 1) for c in self.rows[-1]]
            top = last[r - 1]
            new = [_FIELD.mul(top, self.tail[i]) for i in range(r)]
            for i in range(1, r):
                new[i] = _FIELD.add(new[i], last[i - 1])
            self.rows.append(new)
        return self.rows[k]


def _from_dependency(polynomials: Operator, base: int, values: Callable[[int], list[Fraction]]) -> HolonomicSequence:
    operator, start = _normalized(polynomials, base)
    count = _first_regular(operator, start) + len(operator) - 1
    return _without_content(HolonomicSequence(operator, values(count), start))


def _without_content(a: HolonomicSequence) -> HolonomicSequence:
    """The recurrence divided by the gcd ``c(n)`` of its coefficients.
    ``c(n) sum p_i(n) a(n + i) = 0`` gives ``sum p_i(n) a(n + i) = 0``
    where ``c(n)`` does not vanish; at the integer zeros of ``c`` from the
    start on the quotient is checked on the terms, and the start moves
    past those where it fails."""
    common = _gcd_content(a.coefficients)
    if len(common) <= 1:
        return a
    operator = _primitive(_divided(a.coefficients, common))
    r = a.order
    start = a.start
    for root in _integer_roots(common):
        if root >= start:
            values = a.terms(root + r + 1)
            total = sum((_value(p, root)*values[root + i] for i, p in enumerate(operator) if p), Fraction(0))
            if total != 0:
                start = root + 1
    normalized, normalized_start = _normalized(operator, start)
    count = _first_regular(normalized, normalized_start) + len(normalized) - 1
    return HolonomicSequence(operator, a.terms(count), start)


def _sum(a: HolonomicSequence, b: HolonomicSequence) -> HolonomicSequence:
    if a.is_zero():
        return b
    if b.is_zero():
        return a
    Ra, Rb = a._reduction(), b._reduction()

    def vectors(k: int) -> list[RationalFunction]:
        return Ra.row(k) + Rb.row(k)

    def values(count: int) -> list[Fraction]:
        return [x + y for x, y in zip(a.terms(count), b.terms(count))]

    return _from_dependency(_dependency(lambda k: _cleared(vectors(k)), a.order + b.order), max(a.base, b.base), values)


def _hadamard(a: HolonomicSequence, b: HolonomicSequence) -> HolonomicSequence:
    if a.is_zero() or b.is_zero():
        return _zero_sequence()
    Ra, Rb = a._reduction(), b._reduction()

    def vectors(k: int) -> list[RationalFunction]:
        return [_FIELD.mul(u, v) for u in Ra.row(k) for v in Rb.row(k)]

    def values(count: int) -> list[Fraction]:
        return [x*y for x, y in zip(a.terms(count), b.terms(count))]

    return _from_dependency(_dependency(lambda k: _cleared(vectors(k)), a.order*b.order), max(a.base, b.base), values)


def _partial_sums(a: HolonomicSequence) -> HolonomicSequence:
    Ra = a._reduction()
    sums: list[list[RationalFunction]] = [[_FIELD.zero]*a.order]

    def vectors(k: int) -> list[RationalFunction]:
        # s(n + k) = s(n) + a(n + 1) + ... + a(n + k)
        while len(sums) <= k:
            sums.append(_add_vectors(sums[-1], Ra.row(len(sums))))
        return [_FIELD.one] + sums[k]

    def values(count: int) -> list[Fraction]:
        result: list[Fraction] = []
        total = Fraction(0)
        for v in a.terms(count):
            total += v
            result.append(total)
        return result

    return _from_dependency(_dependency(lambda k: _cleared(vectors(k)), a.order + 1), a.base, values)


def _applied(a: HolonomicSequence, operator: Operator) -> HolonomicSequence:
    while operator and not operator[-1]:
        operator = operator[:-1]
    if not operator or a.is_zero():
        return _zero_sequence()
    Ra = a._reduction()

    def vectors(k: int) -> list[RationalFunction]:
        # d(n + k) = sum_i l_i(n + k) a(n + k + i)
        total = [_FIELD.zero]*a.order
        for i, p in enumerate(operator):
            if p:
                total = _add_vectors(total, _scaled_vector(_rf_polynomial(_shifted(p, k)), Ra.row(k + i)))
        return total

    def values(count: int) -> list[Fraction]:
        terms = a.terms(count + len(operator) - 1)
        return [sum((_value(p, n)*terms[n + i] for i, p in enumerate(operator) if p), Fraction(0))
                for n in range(count)]

    return _from_dependency(_dependency(lambda k: _cleared(vectors(k)), a.order), a.base, values)


def _minimized(a: HolonomicSequence, count: Optional[int]) -> HolonomicSequence:
    from sympy_extras.concrete.guess import guess_recurrence
    r = a.order
    if r <= 1:
        return a
    if count is None:
        count = max(40, 3*(r + 1)*(a.degree + 2) + a.base + 10)
    guessed = guess_recurrence(a.terms(count), max_order=r - 1)
    if guessed is None:
        return a
    candidate = [[Fraction(c) for c in p] for p in guessed.coefficients]
    while candidate and not candidate[-1]:
        candidate.pop()
    if len(candidate) < 2:
        return a
    # the proof: the candidate applied to the sequence is eventually zero
    start = _applied(a, candidate).zero_from()
    if start is None:
        return a
    operator, start = _normalized(candidate, start)
    needed = _first_regular(operator, start) + len(operator) - 1
    return HolonomicSequence(operator, a.terms(needed), start)


# ---------------------------------------------------------------------------
# generating functions

def _stirling2(top: int) -> list[list[int]]:
    """``S[j][k]``, the Stirling numbers of the second kind for ``j, k <=
    top`` (``theta**j = sum_k S[j][k] x**k D**k``)."""
    table = [[0]*(top + 1) for _ in range(top + 1)]
    table[0][0] = 1
    for j in range(1, top + 1):
        for k in range(1, j + 1):
            table[j][k] = k*table[j - 1][k] + table[j - 1][k - 1]
    return table


def _from_powers(powers: dict[int, Fraction]) -> Polynomial:
    if not powers:
        return []
    top = max(powers)
    return _polynomial([powers.get(top - j, Fraction(0)) for j in range(top + 1)])


def _ode_operator(operator: Operator) -> Operator:
    """``Q_0, ..., Q_d`` of ``sum_i x**(r - i) p_i(theta - i)``, ``theta = x
    D``, ``theta**j = sum_k S(j, k) x**k D**k``."""
    r = len(operator) - 1
    top = max(len(p) - 1 for p in operator)
    stirling = _stirling2(top)
    powers: list[dict[int, Fraction]] = [{} for _ in range(top + 1)]
    for i, p in enumerate(operator):
        ascending = _shifted(p, -i)[::-1]
        for k in range(len(ascending)):
            e = sum((ascending[j]*stirling[j][k] for j in range(k, len(ascending))), Fraction(0))
            if e:
                powers[k][k + r - i] = powers[k].get(k + r - i, Fraction(0)) + e
    return [_from_powers(d) for d in powers]


def _sequence_ode(a: HolonomicSequence) -> tuple[Operator, Polynomial]:
    """``(Q_0, ..., Q_d), g`` with ``sum_k Q_k(x) f^(k)(x) = g(x)`` for the
    generating function: ``sum_i x**(r - i) p_i(theta - i) f = g``, the
    coefficient of ``x**N`` of the left-hand side being ``sum_i p_i(N - r)
    a(N - r + i)``, zero for ``N >= start + r``."""
    operator = a.coefficients
    r = a.order
    coefficients = _ode_operator(operator)
    count = a.start + r
    values = a.terms(count)
    g_powers: dict[int, Fraction] = {}
    for N in range(count):
        total = Fraction(0)
        for i, p in enumerate(operator):
            k = N - r + i
            if k >= 0 and p:
                total += _value(p, N - r)*values[k]
        if total:
            g_powers[N] = total
    return _simplified_ode(coefficients, _from_powers(g_powers))


def _simplified_ode(coefficients: Operator, inhomogeneous: Polynomial) -> tuple[Operator, Polynomial]:
    """The equation divided by the gcd of its coefficients and right-hand
    side, primitive with integer coefficients."""
    while coefficients and not coefficients[-1]:
        coefficients = coefficients[:-1]
    common = _gcd_content(list(coefficients) + [inhomogeneous])
    reduced = _divided(list(coefficients) + [inhomogeneous], common)
    whole = _primitive(reduced[:-1] + [reduced[-1]])
    # the primitive normalisation makes the last nonzero polynomial
    # positive; the sign is chosen on the leading coefficient instead
    scale = Fraction(1)
    lead = [p for p in whole[:-1] if p]
    if lead and lead[-1][0] < 0:
        scale = Fraction(-1)
    return [[c*scale for c in p] for p in whole[:-1]], [c*scale for c in whole[-1]]


def _homogenized(coefficients: Operator, inhomogeneous: Polynomial) -> Operator:
    """``(g D - g') L`` for ``L f = g``."""
    if not inhomogeneous:
        return coefficients
    g = inhomogeneous
    g1 = dup_diff(g, 1, QQ)
    result: Operator = [[] for _ in range(len(coefficients) + 1)]
    for k, q in enumerate(coefficients):
        result[k] = dup_add(result[k], dup_sub(dup_mul(g, dup_diff(q, 1, QQ), QQ), dup_mul(g1, q, QQ), QQ), QQ)
        result[k + 1] = dup_add(result[k + 1], dup_mul(g, q, QQ), QQ)
    return _simplified_ode(result, [])[0]


class _OdeRecurrence:
    """The recurrence ``sum_i R_i(n) a(n + i) = g(n - lowest)`` of the
    Taylor coefficients of a solution of ``sum_k Q_k f^(k) = g`` (the
    coefficient of ``x**(n - lowest)``), which holds for every ``n`` with
    the values at negative indices zero; homogeneous from ``start`` on."""

    def __init__(self, coefficients: Operator, inhomogeneous: Polynomial) -> None:
        terms: list[tuple[int, int, Fraction]] = []
        for k, q in enumerate(coefficients):
            degree = len(q) - 1
            for position, c in enumerate(q):
                if c:
                    terms.append((k, degree - position, c))
        if not terms:
            raise ValueError('the differential equation is zero')
        lowest = min(k - j for k, j, _ in terms)
        highest = max(k - j for k, j, _ in terms)
        operator: Operator = [[] for _ in range(highest - lowest + 1)]
        for k, j, c in terms:
            i = k - j - lowest
            # the coefficient of x**N in x**j f^(k): (N + k - j)_k falling a(N + k - j), N = n - lowest
            operator[i] = dup_add(operator[i], dup_mul_ground(_falling_at(i, k), c, QQ), QQ)
        self.operator: Final[Operator] = operator
        self.lowest: Final[int] = lowest
        self.inhomogeneous: Final[Polynomial] = inhomogeneous
        degree_g = len(inhomogeneous) - 1
        self.start: Final[int] = max(0, lowest + degree_g + 1) if inhomogeneous else 0

    def needed(self) -> int:
        """The number of values which determine the sequence (``R_0`` and
        ``R_r`` are not zero: the terms of each have different degrees)."""
        return _first_regular(self.operator, self.start) + len(self.operator) - 1

    def rhs(self, n: int) -> Fraction:
        return _coefficient(self.inhomogeneous, n - self.lowest)

    def lhs(self, values: Sequence[Fraction], n: int) -> Fraction:
        total = Fraction(0)
        for i, p in enumerate(self.operator):
            k = n + i
            if k >= 0 and p and values[k]:
                total += _value(p, n)*values[k]
        return total

    def sequence(self, initial: Sequence[Fraction]) -> HolonomicSequence:
        """The sequence of the Taylor coefficients with these first
        values, the undetermined ones computed; ``ValueError`` when a
        needed value is missing or the values are no solution."""
        operator = self.operator
        r = len(operator) - 1
        values = list(initial)
        needed = self.needed()
        while len(values) < needed:
            M = len(values)
            n = M - r
            lead = _value(operator[r], n) if n >= self.lowest else Fraction(0)
            if lead == 0:
                raise ValueError('the coefficient of x**%d is not determined by the equation: %d initial values '
                                 'are needed' % (M, M + 1))
            values.append((self.rhs(n) - self.lhs(values + [Fraction(0)], n))/lead)
        for n in range(self.lowest, len(values) - r):
            if self.lhs(values, n) != self.rhs(n):
                raise ValueError('the initial values are not the coefficients of a solution (the coefficient of '
                                 'x**%d)' % (n - self.lowest))
        return HolonomicSequence(operator, values, self.start)


class HolonomicFunction:
    """A power series ``f = sum a(n) x**n`` which satisfies a linear
    differential equation with polynomial coefficients,
    ``sum_k Q_k(x) f^(k)(x) = g(x)``, given with its first Taylor
    coefficients.

    ``coefficients`` are ``Q_0, ..., Q_d`` (dense lists, highest degree
    first), ``inhomogeneous`` the polynomial ``g``; ``initial`` must give
    the Taylor coefficients which the equation leaves free (those of
    ``x**N`` with ``N`` below the order at an ordinary point; more at a
    singular point); the others are computed and every given value is
    checked against the equation (``ValueError``).

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import HolonomicFunction
    >>> n, a = Symbol('n'), Function('a')
    >>> exp = HolonomicFunction([[-1], [1]], [1])                      # f' = f, f(0) = 1
    >>> exp.sequence().recurrence(a, n)
    (n + 1)*a(n + 1) - a(n)
    >>> print(*exp.series(5))
    1 1 1/2 1/6 1/24
    >>> print(*HolonomicFunction([[2], [4, -1]], [1]).series(6))       # (4 x - 1) f' + 2 f = 0: 1/sqrt(1 - 4 x)
    1 2 6 20 70 252
    """

    def __init__(self, coefficients: Sequence[Sequence[NumberLike]], initial: Sequence[NumberLike],
                 inhomogeneous: Sequence[NumberLike] = ()) -> None:
        operator = [_polynomial(q) for q in coefficients]
        while operator and not operator[-1]:
            operator.pop()
        if not operator:
            raise ValueError('the differential equation is zero')
        g = _polynomial(inhomogeneous)
        whole = _primitive(operator + [g])
        operator, g = whole[:-1], whole[-1]
        if operator[-1][0] < 0:
            operator = [[-c for c in q] for q in operator]
            g = [-c for c in g]
        recurrence = _OdeRecurrence(operator, g)
        #: the polynomials ``Q_0, ..., Q_d``
        self.coefficients: Final[Operator] = operator
        #: the right-hand side ``g``
        self.inhomogeneous: Final[Polynomial] = g
        self._sequence: Final[HolonomicSequence] = recurrence.sequence([_fraction(v) for v in initial])
        #: the Taylor coefficients which determine the series
        self.initial: Final[list[Fraction]] = self._sequence.initial

    @property
    def order(self) -> int:
        return len(self.coefficients) - 1

    def sequence(self) -> HolonomicSequence:
        """The sequence of the Taylor coefficients at ``0``."""
        return self._sequence

    def series(self, count: int) -> list[Fraction]:
        """The first ``count`` Taylor coefficients."""
        return self._sequence.terms(count)

    def as_expr(self, f: UndefinedFunction, x: Symbol) -> Expr:
        """``sum_k Q_k(x) f^(k)(x) - g(x)``."""
        result: Expr = -_polynomial_expr(self.inhomogeneous, x)
        for k, q in enumerate(self.coefficients):
            if q:
                result = result + _polynomial_expr(q, x)*(diff(f(x), x, k) if k else f(x))
        return result

    def homogeneous(self) -> HolonomicFunction:
        """The same series with a homogeneous equation: ``(g D - g')``
        applied to both sides."""
        return HolonomicFunction(_homogenized(self.coefficients, self.inhomogeneous), self.initial)

    def __repr__(self) -> str:
        text = 'HolonomicFunction(%s, [%s]' % (_format_polynomials(self.coefficients),
                                                ', '.join(_format_number(v) for v in self.initial))
        if self.inhomogeneous:
            text += ', [%s]' % ', '.join(_format_number(c) for c in self.inhomogeneous)
        return text + ')'


def _factor_product(factors: list[Polynomial], exponents: list[int]) -> Polynomial:
    result: Polynomial = [Fraction(1)]
    for f, e in zip(factors, exponents):
        for _ in range(e):
            result = dup_mul(result, f, QQ)
    return result


def _gcd_numbers(values: list[Fraction]) -> Fraction:
    """The positive gcd of the numerators over the lcm of the
    denominators (one when all are zero)."""
    numerator, denominator = 0, 1
    for c in values:
        numerator = gcd(numerator, c.numerator)
        denominator = denominator*c.denominator//gcd(denominator, c.denominator)
    return Fraction(numerator, denominator) if numerator else Fraction(1)


def _cauchy(a: HolonomicSequence, b: HolonomicSequence) -> HolonomicSequence:
    if a.is_zero() or b.is_zero():
        return _zero_sequence()
    P = a.generating_function(homogeneous=True).coefficients
    Q = b.generating_function(homogeneous=True).coefficients
    rf, rg = len(P) - 1, len(Q) - 1
    # f^(k) g^(l) for k < rf, l < rg; the vector of the m-th derivative of
    # f g over the denominator L**m, L = P_rf Q_rg, divided by the
    # irreducible factors of L which divide all its entries (the reduced
    # form, without gcds)
    L = dup_mul(P[-1], Q[-1], QQ)
    unit, factorisation = dup_qq_factor(L, QQ)        # L = unit*prod f_i**m_i
    factors = [f for f, _ in factorisation]
    multiplicities = [m for _, m in factorisation]
    tail_f = [dup_neg(dup_mul(p, Q[-1], QQ), QQ) for p in P[:-1]]
    tail_g = [dup_neg(dup_mul(q, P[-1], QQ), QQ) for q in Q[:-1]]
    dimension = rf*rg

    def derivative(v: list[Polynomial], exponents: list[int], scale: Fraction) -> tuple[
            list[Polynomial], list[int], Fraction]:
        # the vector is scale*v/D
        # v/D, D = prod f_i**e_i: (v/D)' = (v' L - v D' L/D)/(D L), D' L/D
        # a polynomial since every f_i divides L; the tails over D L too
        D = _factor_product(factors, exponents)
        D1 = dup_diff(D, 1, QQ)
        quotient = dup_quo(dup_mul(D1, L, QQ), D, QQ)
        w = [dup_sub(dup_mul(dup_diff(c, 1, QQ), L, QQ), dup_mul(c, quotient, QQ), QQ) for c in v]
        for i in range(rf):
            for j in range(rg):
                c = v[i*rg + j]
                if not c:
                    continue
                if i + 1 < rf:
                    w[(i + 1)*rg + j] = dup_add(w[(i + 1)*rg + j], dup_mul(c, L, QQ), QQ)
                else:
                    for t in range(rf):
                        w[t*rg + j] = dup_add(w[t*rg + j], dup_mul(c, tail_f[t], QQ), QQ)
                if j + 1 < rg:
                    w[i*rg + j + 1] = dup_add(w[i*rg + j + 1], dup_mul(c, L, QQ), QQ)
                else:
                    for t in range(rg):
                        w[i*rg + t] = dup_add(w[i*rg + t], dup_mul(c, tail_g[t], QQ), QQ)
        result = [e + m for e, m in zip(exponents, multiplicities)]
        for index, f in enumerate(factors):
            while result[index] and all(not dup_rem(c, f, QQ) for c in w):
                w = [dup_quo(c, f, QQ) for c in w]
                result[index] -= 1
        content = _gcd_numbers([c for p in w for c in p])
        return [[c/content for c in p] for p in w], result, scale*content/unit

    derivatives: list[tuple[list[Polynomial], list[int], Fraction]] = [
        ([[Fraction(1)]] + [[] for _ in range(dimension - 1)], [0]*len(factors), Fraction(1))]

    def vectors(k: int) -> Column:
        while len(derivatives) <= k:
            derivatives.append(derivative(*derivatives[-1]))
        entries, exponents, scale = derivatives[k]
        return entries, dup_mul_ground(_factor_product(factors, exponents), 1/scale, QQ)

    ode = _simplified_ode(_dependency(vectors, dimension), [])[0]
    recurrence = _OdeRecurrence(ode, [])

    def values(count: int) -> list[Fraction]:
        u, v = a.terms(count), b.terms(count)
        return [sum((u[k]*v[m - k] for k in range(m + 1)), Fraction(0)) for m in range(count)]

    return _without_content(recurrence.sequence(values(recurrence.needed())))


# ---------------------------------------------------------------------------
# asymptotics

class FormalSolution:
    """The leading term ``factorial(n)**mu*rho**n*n**alpha`` of a formal
    solution of a recurrence; ``power`` (``alpha``) is ``None`` when it is
    not determined by the two leading orders (a multiple root or a
    fractional ``mu``); ``multiplicity`` is that of ``rho`` as a root of
    the characteristic polynomial of its edge."""

    def __init__(self, factorial_power: Fraction, base: Expr, multiplicity: int, power: Optional[Expr]) -> None:
        self.factorial_power: Final[Fraction] = factorial_power
        self.base: Final[Expr] = base
        self.multiplicity: Final[int] = multiplicity
        self.power: Final[Optional[Expr]] = power

    def as_expr(self, n: Symbol) -> Expr:
        """``factorial(n)**mu*rho**n*n**alpha`` (without ``n**alpha`` when
        ``alpha`` is not known)."""
        from sympy_extras.functions.combinatorial.factorials import factorial
        result: Expr = self.base**n
        if self.factorial_power:
            result = result*factorial(n)**number_from_fraction(self.factorial_power)
        if self.power is not None:
            result = result*n**self.power
        return result

    def __repr__(self) -> str:
        text = 'FormalSolution(%s' % (self.as_expr(Symbol('n')),)
        if self.power is None:
            text += ', power unknown'
        if self.multiplicity > 1:
            text += ', multiplicity %d' % self.multiplicity
        return text + ')'


class AsymptoticEstimate:
    """A proved leading term ``a(n) ~ C*factorial(n)**mu*rho**n*n**alpha``
    as ``n`` tends to infinity (the quotient tends to one).

    ``constant`` is ``C`` when it is known exactly (``None`` otherwise),
    ``sign`` its sign (``0`` for a sequence which is eventually zero, with
    no growth), ``method`` the proof: ``'zero'``, ``'product'`` (a
    recurrence of order one: an exact product of gamma functions) or
    ``'Birkhoff-Adams'`` (with a certificate of dominance).
    """

    def __init__(self, constant: Optional[Expr], sign: int, factorial_power: Fraction, base: Expr, power: Expr,
                 method: str) -> None:
        self.constant: Final[Optional[Expr]] = constant
        self.sign: Final[int] = sign
        self.factorial_power: Final[Fraction] = factorial_power
        self.base: Final[Expr] = base
        self.power: Final[Expr] = power
        self.method: Final[str] = method

    def growth(self, n: Symbol) -> Expr:
        """``factorial(n)**mu*rho**n*n**alpha`` (``0`` for an eventually
        zero sequence)."""
        from sympy_extras.functions.combinatorial.factorials import factorial
        if self.sign == 0:
            return Integer(0)
        result: Expr = self.base**n*n**self.power
        if self.factorial_power:
            result = result*factorial(n)**number_from_fraction(self.factorial_power)
        return result

    def as_expr(self, n: Symbol, constant: Optional[Expr] = None) -> Expr:
        """The leading term, with the constant ``C`` when it is known, the
        given one (by default the symbol ``C``) otherwise."""
        if self.sign == 0:
            return Integer(0)
        c = self.constant if self.constant is not None else (constant if constant is not None else Symbol('C'))
        return c*self.growth(n)

    def __repr__(self) -> str:
        n = Symbol('n')
        if self.sign == 0:
            return 'AsymptoticEstimate(0)'
        if self.constant is not None:
            return 'AsymptoticEstimate(%s)' % (self.as_expr(n),)
        return 'AsymptoticEstimate(%s, constant %s)' % (self.growth(n), 'positive' if self.sign > 0 else 'negative')


def _degree_of(p: Polynomial) -> int:
    return len(p) - 1


def _upper_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The vertices of the upper convex hull, from left to right."""
    hull: list[tuple[int, int]] = []
    for point in sorted(points):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            # remove the middle point when it is not strictly above the chord
            if (y2 - y1)*(point[0] - x1) <= (point[1] - y1)*(x2 - x1):
                hull.pop()
            else:
                break
        hull.append(point)
    return hull


class _Edge:
    """An edge of the Newton polygon: the growth ``factorial(n)**mu``, the
    points on it and the characteristic polynomial (dense, highest degree
    first, in ``z``: ``sum lc(p_i) z**(i - left)``)."""

    def __init__(self, operator: Operator, left: int, right: int, mu: Fraction) -> None:
        level = len(operator[left]) - 1 + mu*left
        on = [i for i in range(left, right + 1) if operator[i] and len(operator[i]) - 1 + mu*i == level]
        self.mu: Final[Fraction] = mu
        self.left: Final[int] = left
        self.level: Final[Fraction] = level
        self.on: Final[list[int]] = on
        powers = {i - left: operator[i][0] for i in on}
        self.characteristic: Final[Polynomial] = _from_powers(powers)


def _edges(operator: Operator) -> list[_Edge]:
    points = [(i, len(p) - 1) for i, p in enumerate(operator) if p]
    hull = _upper_hull(points)
    edges: list[_Edge] = []
    for (i0, d0), (i1, d1) in zip(hull, hull[1:]):
        edges.append(_Edge(operator, i0, i1, Fraction(d0 - d1, i1 - i0)))
    return edges


def _rising_power(mu: int, start: int, count: int) -> Polynomial:
    return _poly_power(_rising(start, count), mu)


def _poly_power(p: Polynomial, k: int) -> Polynomial:
    result: Polynomial = [Fraction(1)]
    for _ in range(k):
        result = dup_mul(result, p, QQ)
    return result


def _alpha_polynomials(operator: Operator, edge: _Edge) -> tuple[Polynomial, Polynomial]:
    """``(N, D)`` with ``alpha = -N(rho)/D(rho)`` for a simple root ``rho``
    of the characteristic polynomial of an edge of integer slope, in the
    convention ``a(n) ~ factorial(n)**mu*rho**n*n**alpha``:
    ``a(n + i)/a(n) = n**(mu*i)*rho**i*(1 + (mu*i*(i + 1)/2 + alpha*i)/n +
    O(1/n**2))`` in the recurrence, the terms of order ``n**(level - 1)``
    must cancel."""
    mu = edge.mu
    numerator: dict[int, Fraction] = {}
    denominator: dict[int, Fraction] = {}
    for i, p in enumerate(operator):
        if not p:
            continue
        height = len(p) - 1 + mu*i
        if height == edge.level:
            lc = p[0]
            sc = p[1] if len(p) > 1 else Fraction(0)
            numerator[i] = numerator.get(i, Fraction(0)) + sc + lc*mu*i*(i + 1)/2
            denominator[i] = denominator.get(i, Fraction(0)) + i*lc
        elif height == edge.level - 1:
            numerator[i] = numerator.get(i, Fraction(0)) + p[0]
    return _from_powers(numerator), _from_powers(denominator)


def _residue(p: Polynomial, f: Polynomial) -> Polynomial:
    return dup_rem(p, f, QQ) if p else []


def _in_number_field(numerator: Polynomial, denominator: Polynomial, f: Polynomial) -> Polynomial:
    """``-numerator/denominator`` modulo the irreducible ``f``."""
    from sympy_extras.polys.euclidtools import dup_invert
    inverse = dup_invert(_residue(denominator, f), f, QQ)
    return _residue(dup_neg(dup_mul(_residue(numerator, f), inverse, QQ), QQ), f)


def _element_expr(h: Polynomial, root: Expr) -> Expr:
    """``h(root)``, expanded."""
    return expand(_polynomial_expr(h, root)) if h else Integer(0)


def _formal_solutions(operator: Operator) -> list[FormalSolution]:
    from sympy_extras.polys.complexrootof import rootof
    z = Dummy('z')
    solutions: list[FormalSolution] = []
    for edge in _edges(operator):
        _, factors = dup_qq_factor(edge.characteristic, QQ)
        integral = edge.mu.denominator == 1
        alpha_parts = _alpha_polynomials(operator, edge) if integral else None
        for f, multiplicity in factors:
            if len(f) < 2:
                continue
            fexpr = _polynomial_expr(f, z)
            for index in range(len(f) - 1):
                root = rootof(fexpr, index, z)
                power: Optional[Expr] = None
                if alpha_parts is not None and multiplicity == 1:
                    h = _in_number_field(alpha_parts[0], alpha_parts[1], f)
                    power = _element_expr(h, root)
                solutions.append(FormalSolution(edge.mu, root, multiplicity, power))
    return solutions


def _asymptotic_estimate(a: HolonomicSequence) -> Optional[AsymptoticEstimate]:
    if a.zero_from() is not None:
        return AsymptoticEstimate(Integer(0), 0, Fraction(0), Integer(0), Integer(0), 'zero')
    if a.order == 1:
        return _product_estimate(a)
    return _poincare_estimate(a)


def _roots_with_multiplicity(p: Polynomial) -> list[Expr]:
    """The roots of ``p`` (each as often as its multiplicity), radicals
    for the quadratic factors."""
    from sympy_extras.polys.complexrootof import rootof
    z = Dummy('z')
    _, factors = dup_qq_factor(p, QQ)
    roots: list[Expr] = []
    for f, multiplicity in factors:
        if len(f) < 2:
            continue
        fexpr = _polynomial_expr(f, z)
        for index in range(len(f) - 1):
            roots.extend([rootof(fexpr, index, z)]*multiplicity)
    return roots


def _product_estimate(a: HolonomicSequence) -> AsymptoticEstimate:
    """``a(n) = a(b) prod_{k=b}^{n-1} rho (k - beta_1)...(k - gamma_1)^-1...``
    ``= a(b) rho**(n - b) prod gamma(n - beta)/gamma(b - beta) prod
    gamma(b - gamma)/gamma(n - gamma)`` for ``n >= b``, and ``gamma(n -
    beta)/gamma(n) ~ n**(-beta)``."""
    from sympy_extras.functions.special.gamma_functions import gamma
    p0, p1 = a.coefficients
    b = a.base
    value = a.term(b)
    rho = -p0[0]/p1[0]
    mu = len(p0) - len(p1)
    sum_beta = -p0[1]/p0[0] if len(p0) > 1 else Fraction(0)
    sum_gamma = -p1[1]/p1[0] if len(p1) > 1 else Fraction(0)
    alpha = sum_gamma - sum_beta - mu
    constant: Expr = number_from_fraction(value)*number_from_fraction(rho)**(-b)
    B = Integer(b)
    for root in _roots_with_multiplicity(p1):
        constant = constant*gamma(B - root)
    for root in _roots_with_multiplicity(p0):
        constant = constant/gamma(B - root)
    # past the real roots of p_0 p_1 the ratio a(n + 1)/a(n) has the sign of rho
    beyond = _largest_root_above(dup_mul(p0, p1, QQ) if p0[0]*p1[0] > 0 else dup_neg(dup_mul(p0, p1, QQ), QQ),
                                 Fraction(b))
    m = b if beyond is None else max(b, beyond)
    sign = (1 if a.term(m) > 0 else -1)*(1 if rho > 0 or m % 2 == 0 else -1)
    return AsymptoticEstimate(constant, sign, Fraction(mu), number_from_fraction(rho), number_from_fraction(alpha),
                              'product')


def _largest_root_above(p: Polynomial, threshold: Fraction) -> Optional[int]:
    """The least integer ``N`` above every real root of ``p`` and above
    ``threshold``, when ``p`` has a positive leading coefficient (``p(n) >
    0`` for ``n >= N``); ``None`` otherwise."""
    from sympy_extras.polys.rootisolation import dup_isolate_real_roots
    if not p:
        # the condition holds with equality
        return max(int(threshold) + 1, 0) if threshold >= 0 else 0
    if p[0] <= 0:
        return None
    top = threshold
    for (lo, hi), _ in dup_isolate_real_roots(p):
        if hi > top:
            top = hi
    return int(top) + 1 if top >= 0 else 0


def _normalized_by_factorial(operator: Operator, mu: int) -> Operator:
    """The recurrence of ``b(n) = a(n)/factorial(n)**mu``."""
    r = len(operator) - 1
    if mu >= 0:
        return [dup_mul(p, _rising_power(mu, 1, i), QQ) if p else [] for i, p in enumerate(operator)]
    return [dup_mul(p, _rising_power(-mu, i + 1, r - i), QQ) if p else [] for i, p in enumerate(operator)]


def _root_factor(chi: Polynomial, lo: Fraction, hi: Fraction) -> Polynomial:
    """The irreducible factor of ``chi`` with the root isolated in ``[lo,
    hi]`` (a rational root when ``lo == hi``)."""
    from sympy_extras.polys.rootisolation import dup_count_real_roots
    _, factors = dup_qq_factor(chi, QQ)
    for f, _ in factors:
        if len(f) < 2:
            continue
        if lo == hi:
            if dup_eval(f, lo, QQ) == 0:
                return f
        elif dup_count_real_roots(f, lo, hi) == 1:
            return f
    raise RuntimeError('no factor has the root')


def _poincare_estimate(a: HolonomicSequence) -> Optional[AsymptoticEstimate]:
    """A basis of solutions ``y(n) ~ factorial(n)**mu*rho**n*n**alpha``
    known to exist: a single edge of the Newton polygon, of integer
    slope, with distinct roots (Birkhoff 1911, Adams 1928), or a
    recurrence of order two with two edges (Wong and Li 1992); a real
    root of largest modulus on the edge of the largest ``mu``, alone with
    that modulus; and the cone certificate that the sequence has a
    component on its solution."""
    from sympy_extras.polys.complexroots import dup_count_roots_in_disc
    from sympy_extras.polys.complexrootof import rootof
    from sympy_extras.polys.rootisolation import dup_count_real_roots, dup_isolate_real_roots, dup_refine_real_root
    from sympy_extras.polys.sqfreetools import dup_sqf_p
    operator = a.coefficients
    r = a.order
    if r > _CERTIFICATE_ORDER:
        return None
    edges = _edges(operator)
    if len(edges) > 1 and r > 2:
        # the existence of the solutions rests on the general theorem of
        # Birkhoff and Trjitzinsky there
        return None
    for edge in edges:
        if edge.mu.denominator != 1 or not dup_sqf_p(edge.characteristic, QQ):
            return None
    top = edges[-1]
    mu = int(top.mu)
    q = _normalized_by_factorial(operator, mu)
    # the recurrence of b(n) = a(n)/factorial(n)**mu: its top edge is
    # horizontal, at the indices top.left, ..., r
    D = len(q[r]) - 1
    width = r - top.left
    base = a.base
    for sigma in (1, -1):
        qs = [[c*sigma**i for c in p] for i, p in enumerate(q)]
        if qs[r][0] < 0:
            qs = [[-c for c in p] for p in qs]
        chis = _from_powers({i - top.left: _coefficient(p, D) for i, p in enumerate(qs)
                             if i >= top.left and _coefficient(p, D)})
        intervals = dup_isolate_real_roots(chis)
        if not intervals:
            continue
        lo, hi = intervals[-1][0]
        while lo <= 0 < hi:
            # chi(0) is not zero: the root is away from 0
            lo, hi = dup_refine_real_root(chis, lo, hi, (hi - lo)/4)
        if hi <= 0:
            continue
        found: Optional[int] = None
        for eps in (Fraction(1, 4), Fraction(1, 8), Fraction(1, 16), Fraction(1, 64), Fraction(1, 256),
                    Fraction(1, 1024)):
            if lo < hi:
                lo, hi = dup_refine_real_root(chis, lo, hi, lo*eps/4)
            L, U = lo*(1 - eps), hi*(1 + eps)
            try:
                inside = dup_count_roots_in_disc(chis, radius=L)
            except ValueError:
                continue
            if inside != width - 1:
                continue
            N = _cone_bound(qs, L, U, base)
            if N is None:
                continue
            found = _state_in_cone(a, mu, sigma, L, U, N)
            if found is not None:
                break
        if found is None:
            continue
        # the root, and the exponent in QQ(rho)
        f = _root_factor(chis, lo, hi)
        z = Dummy('z')
        rho = rootof(_polynomial_expr(f, z), dup_count_real_roots(f) - 1, z)
        N_poly, D_poly = _alpha_polynomials(qs, _edges(qs)[-1])
        alpha = _element_expr(_in_number_field(N_poly, D_poly, f), rho)
        method = 'Birkhoff-Adams' if len(edges) == 1 else 'Wong-Li'
        return AsymptoticEstimate(None, found, Fraction(mu), expand(sigma*rho), alpha, method)
    return None


def _cone_bound(q: Operator, L: Fraction, U: Fraction, base: int) -> Optional[int]:
    """The least ``N >= base`` from which the recurrence maps the cone
    ``{x_0 >= 0, L x_i <= x_(i+1) <= U x_i}`` into itself, when the
    conditions hold for large ``n``; ``None`` otherwise. On the rays
    ``(1, t_1, t_1 t_2, ...)``, ``t_i`` in ``{L, U}``, the next value
    ``x_r = -sum q_i(n) x_i/q_r(n)`` must lie between ``L x_(r-1)`` and
    ``U x_(r-1)``: polynomial inequalities in ``n``."""
    r = len(q) - 1
    N = _largest_root_above(q[r], Fraction(base))
    if N is None:
        return None
    for choice in cartesian_product((L, U), repeat=r - 1):
        ray = [Fraction(1)]
        for t in choice:
            ray.append(ray[-1]*t)
        combination: Polynomial = []
        for i in range(r):
            if q[i]:
                combination = dup_add(combination, dup_mul_ground(q[i], ray[i], QQ), QQ)
        low = dup_sub(dup_neg(combination, QQ), dup_mul_ground(q[r], L*ray[r - 1], QQ), QQ)
        high = dup_add(dup_mul_ground(q[r], U*ray[r - 1], QQ), combination, QQ)
        for condition in (low, high):
            bound = _largest_root_above(condition, Fraction(N))
            if bound is None:
                return None
            N = max(N, bound)
    return N


def _state_in_cone(a: HolonomicSequence, mu: int, sigma: int, L: Fraction, U: Fraction, N: int) -> Optional[int]:
    """The sign ``s`` of ``b(m) = sigma**m a(m)/factorial(m)**mu`` at the
    first ``m`` in ``[N, N + _CERTIFICATE_SEARCH)`` at which ``s*(b(m),
    ..., b(m + r - 1))`` is in the cone, or ``None``."""
    from math import factorial
    r = a.order
    values = a.terms(N + _CERTIFICATE_SEARCH + r)

    def b(m: int) -> Fraction:
        factor = Fraction(factorial(m))**mu if mu >= 0 else Fraction(1, factorial(m)**(-mu))
        return values[m]*sigma**m/factor

    window = [b(m) for m in range(N, N + r)]
    for m in range(N, N + _CERTIFICATE_SEARCH):
        if m > N:
            window = window[1:] + [b(m + r - 1)]
        first = window[0]
        if first:
            ok = True
            for i in range(r - 1):
                ratio = window[i + 1]/window[i] if window[i] else None
                if ratio is None or not L <= ratio <= U:
                    ok = False
                    break
            if ok:
                return 1 if first > 0 else -1
    return None


# ---------------------------------------------------------------------------
# guessing

def guess_holonomic_sequence(terms: Sequence[NumberLike], max_order: Optional[int] = None,
                             max_degree: Optional[int] = None, check: Optional[int] = None
                             ) -> Optional[HolonomicSequence]:
    """A holonomic sequence with these first terms, or ``None``: the
    recurrence of least size (:func:`sympy_extras.concrete.guess.guess_recurrence`)
    is searched among the first terms and accepted only when it holds on
    the last ``check`` terms too (by default a fifth of them, at least
    two), which the search has not seen. The recurrence is a conjecture
    beyond the terms given.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import guess_holonomic_sequence
    >>> n, a = Symbol('n'), Function('a')
    >>> from math import comb
    >>> apery = [sum(comb(m, k)**2*comb(m + k, k)**2 for k in range(m + 1)) for m in range(25)]
    >>> guess_holonomic_sequence(apery)
    HolonomicSequence([[1, 3, 3, 1], [-34, -153, -231, -117], [1, 6, 12, 8]], [1, 5])
    >>> guess_holonomic_sequence([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]) is None
    True
    """
    from sympy_extras.concrete.guess import guess_recurrence
    values = [_fraction(t) for t in terms]
    held = check if check is not None else max(2, len(values)//_HELD_BACK)
    if held < 1 or held >= len(values):
        raise ValueError('the number of terms held back must be positive and below the number of terms')
    guessed = guess_recurrence(values[:len(values) - held], max_order, max_degree)
    if guessed is None:
        return None
    operator = [[Fraction(c) for c in p] for p in guessed.coefficients]
    try:
        return HolonomicSequence(operator, values)
    except ValueError:
        return None


def find_linear_recurrence(terms: Sequence[NumberLike], max_order: Optional[int] = None,
                           check: Optional[int] = None) -> Optional[HolonomicSequence]:
    """A linear recurrence with constant coefficients of least order for
    the terms (Berlekamp–Massey,
    :func:`sympy_extras.polys.berlekampmassey.berlekamp_massey`), found
    from all but the last ``check`` terms (by default a fifth, at least
    two), from at least twice the order of them, and checked on the
    others; ``None`` when there is none of order at most ``max_order``
    that the terms establish.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import find_linear_recurrence
    >>> n, a = Symbol('n'), Function('a')
    >>> find_linear_recurrence([1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121]).recurrence(a, n)
    -a(n) + 3*a(n + 1) - 3*a(n + 2) + a(n + 3)
    >>> find_linear_recurrence([1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880]) is None
    True
    """
    from sympy_extras.polys.berlekampmassey import berlekamp_massey
    values = [_fraction(t) for t in terms]
    held = check if check is not None else max(2, len(values)//_HELD_BACK)
    if held < 1 or held >= len(values):
        raise ValueError('the number of terms held back must be positive and below the number of terms')
    used = values[:len(values) - held]
    polynomial = berlekamp_massey(used, QQ)
    order = len(polynomial) - 1
    if 2*order > len(used) or (max_order is not None and order > max_order):
        return None
    # x**L + c_1 x**(L - 1) + ... + c_L: a(n + L) + c_1 a(n + L - 1) + ... + c_L a(n) = 0
    operator = [[c] if c else [] for c in polynomial[::-1]]
    try:
        return HolonomicSequence(operator, values)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# expressions

def _rational_polynomial(e: Expr, x: Symbol) -> Polynomial:
    """A polynomial in ``x`` with rational coefficients as a dense list."""
    from sympy_extras.polys.polytools import Poly
    if e == 0:
        return []
    if x not in e.free_symbols:
        return [_fraction(e)]
    p = Poly(e, x)
    try:
        return _polynomial([_fraction(c) for c in p.all_coeffs()])
    except ValueError:
        raise ValueError('%s is not a polynomial in %s with rational coefficients' % (e, x)) from None


def _linear_parts(expr: Expr, unknowns: list[Symbol], x: Symbol) -> tuple[Operator, Polynomial]:
    """The polynomial coefficients of the unknowns in ``expr`` and minus
    its part free of them (the right-hand side)."""
    from sympy_extras.polys.rationaltools import together
    numerator, denominator = together(expr).as_numer_denom()
    if any(u in denominator.free_symbols for u in unknowns):
        raise ValueError('the equation is not linear')
    parts: list[Expr] = [Integer(0)]*len(unknowns)
    rhs: Expr = Integer(0)
    for term in Add.make_args(expand(numerator)):
        coefficient, dependent = term.as_independent(*unknowns)
        if dependent == 1:
            rhs = rhs - coefficient
        elif isinstance(dependent, Symbol) and dependent in unknowns:
            i = unknowns.index(dependent)
            parts[i] = parts[i] + coefficient
        else:
            raise ValueError('the equation is not linear')
    return [_rational_polynomial(expand(c), x) for c in parts], _rational_polynomial(expand(rhs), x)


def _argument(f: AppliedUndef) -> Symbol:
    argument = f.args[0] if len(f.args) == 1 else None
    if not isinstance(argument, Symbol):
        raise ValueError('%s is not a function of one symbol' % (f,))
    return argument


def _expression(equation: Union[Expr, Eq]) -> Expr:
    if isinstance(equation, Eq):
        lhs, rhs = equation.lhs, equation.rhs
        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
            raise TypeError('an equation of expressions is expected')
        return lhs - rhs
    return equation


def _parsed_recurrence(equation: Union[Expr, Eq], y: AppliedUndef) -> tuple[Operator, Polynomial, int, Symbol]:
    """``(p_0, ..., p_r), rhs, start, n`` of a linear recurrence in the
    shifts ``y(n + i)``: it holds for ``n >= 0`` as it is written; a
    negative least shift moves the index up, a positive one leaves the
    first values free."""
    n = _argument(y)
    expr = _expression(equation)
    shifts: dict[int, AppliedUndef] = {}
    for t in expr.atoms(AppliedUndef):
        if isinstance(t, AppliedUndef) and t.function == y.function:
            point = t.args[0] if len(t.args) == 1 else None
            offset = point - n if isinstance(point, Expr) else None
            if not isinstance(offset, Integer):
                raise ValueError('%s is not a shift of %s by an integer' % (t, y))
            shifts[offset.p] = t
    if not shifts:
        raise ValueError('no %s in the equation' % (y,))
    least = min(shifts)
    unknowns: list[Symbol] = [Dummy('y%d' % k) for k in range(max(shifts) - least + 1)]
    rule: dict[Basic, Basic] = {t: unknowns[k - least] for k, t in shifts.items()}
    replaced = expr.xreplace(rule)
    if not isinstance(replaced, Expr):
        raise TypeError('an expression is expected')
    # the equation holds for n >= max(0, -least); with m = n + least it holds for m >= max(least, 0)
    shifted = replaced.subs(n, n - least) if least else replaced
    operator, rhs = _linear_parts(shifted, unknowns, n)
    return operator, rhs, max(least, 0), n


def holonomic_sequence(equation: Union[Expr, Eq], y: AppliedUndef, initial: Sequence[NumberLike]
                       ) -> HolonomicSequence:
    """The solution of a linear recurrence with polynomial coefficients
    in ``y(n + i)`` with these first values ``y(0), y(1), ...``.

    The recurrence holds for ``n >= 0`` as it is written (a negative
    least shift ``y(n - 1)`` moves the index up, a least shift above
    ``y(n)`` leaves the first values free, as :func:`~sympy_extras.solvers.recurr.rsolve_linear`
    reads it). A right-hand side polynomial in ``n`` of degree ``d`` is
    removed by applying ``(S - 1)**(d + 1)`` (``S`` the shift), the extra
    initial values computed by the given recurrence.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import holonomic_sequence
    >>> n, y, a = Symbol('n'), Function('y'), Function('a')
    >>> print(*holonomic_sequence(Eq((n + 2)*y(n + 1), (4*n + 2)*y(n)), y(n), [1]).terms(8))
    1 1 2 5 14 42 132 429
    >>> s = holonomic_sequence(y(n + 1) - y(n) - n, y(n), [0])          # the triangular numbers
    >>> print(*s.terms(6))
    0 0 1 3 6 10
    >>> s.recurrence(a, n)
    -a(n) + 3*a(n + 1) - 3*a(n + 2) + a(n + 3)
    """
    operator, rhs, start, _ = _parsed_recurrence(equation, y)
    if not rhs:
        return HolonomicSequence(operator, initial, start)
    # (S - 1)**(d + 1) L: sum_k binomial(d + 1, k) (-1)**(d + 1 - k) (L y)(n + k)
    from math import comb
    degree = len(rhs) - 1
    composed: Operator = [[] for _ in range(len(operator) + degree + 1)]
    for k in range(degree + 2):
        c = Fraction(comb(degree + 1, k)*(-1)**(degree + 1 - k))
        for i, p in enumerate(operator):
            if p:
                composed[i + k] = dup_add(composed[i + k], dup_mul_ground(_shifted(p, k), c, QQ), QQ)
    normalized, normalized_start = _normalized(composed, start)
    needed = _first_regular(normalized, normalized_start) + len(normalized) - 1
    values = _extend_inhomogeneous(operator, rhs, start, [_fraction(v) for v in initial], needed)
    return HolonomicSequence(composed, values, start)


def _extend_inhomogeneous(operator: Operator, rhs: Polynomial, start: int, values: list[Fraction],
                          needed: int) -> list[Fraction]:
    """The values continued by the inhomogeneous recurrence
    ``sum p_i(n) y(n + i) = rhs(n)`` (``n >= start``) up to ``needed``
    values, all checked; ``ValueError`` when one is not determined."""
    r = len(operator) - 1
    while len(values) < needed:
        n = len(values) - r
        lead = _value(operator[r], n) if n >= start else Fraction(0)
        if lead == 0:
            raise ValueError('%d initial values are needed' % (len(values) + 1))
        rest = sum((_value(p, n)*values[n + i] for i, p in enumerate(operator[:r]) if p), Fraction(0))
        values.append((_value(rhs, n) - rest)/lead)
    for n in range(start, len(values) - r):
        total = sum((_value(p, n)*values[n + i] for i, p in enumerate(operator) if p), Fraction(0))
        if total != _value(rhs, n):
            raise ValueError('the values do not satisfy the recurrence at n = %d' % n)
    return values


def _applies(e: Basic, function: UndefinedFunction) -> bool:
    """Whether the function appears in ``e``."""
    return any(isinstance(t, AppliedUndef) and t.function == function for t in e.atoms(AppliedUndef))


def _parsed_ode(equation: Union[Expr, Eq], f: AppliedUndef) -> tuple[Operator, Polynomial, Symbol]:
    x = _argument(f)
    expr = _expression(equation)
    orders: dict[int, Expr] = {0: f}
    for d in expr.atoms(Derivative):
        if not isinstance(d, Derivative):
            continue
        if d.expr == f:
            counts = d.variable_count
            if len(counts) != 1 or counts[0][0] != x:
                raise ValueError('%s is not a derivative in %s' % (d, x))
            orders[counts[0][1]] = d
        elif _applies(d, f.function):
            raise ValueError('%s is not a derivative of %s' % (d, f))
    top = max(orders)
    unknowns: list[Symbol] = [Dummy('f%d' % k) for k in range(top + 1)]
    rule: dict[Basic, Basic] = {}
    for k in sorted(orders, reverse=True):
        rule[orders[k]] = unknowns[k]
    replaced = expr.xreplace(rule)
    if not isinstance(replaced, Expr):
        raise TypeError('an expression is expected')
    if _applies(replaced, f.function):
        raise ValueError('%s appears other than in its derivatives' % (f.function,))
    operator, rhs = _linear_parts(replaced, unknowns, x)
    return operator, rhs, x


def holonomic_function(equation: Union[Expr, Eq], f: AppliedUndef, initial: Sequence[NumberLike]
                       ) -> HolonomicFunction:
    """The power series solution at ``0`` of a linear differential
    equation with polynomial (or rational) coefficients and a polynomial
    right-hand side, with these first Taylor coefficients.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import holonomic_function
    >>> x, f = Symbol('x'), Function('f')
    >>> print(*holonomic_function(Eq(f(x).diff(x, 2), -f(x)), f(x), [0, 1]).series(8))      # sin
    0 1 0 -1/6 0 1/120 0 -1/5040
    """
    operator, rhs, _ = _parsed_ode(equation, f)
    return HolonomicFunction(operator, initial, rhs)


def recurrence_to_differential_equation(equation: Union[Expr, Eq], y: AppliedUndef, f: AppliedUndef,
                                        initial: Optional[Sequence[NumberLike]] = None) -> Expr:
    """The linear differential equation (its left-hand side, the
    right-hand side moved over) of the generating function ``f(x) = sum
    y(n) x**n`` of the solutions of a homogeneous recurrence in ``y(n +
    i)``. The polynomial part depends on the first values: those given in
    ``initial`` (the equation then divided by the common factors of its
    coefficients, as :meth:`HolonomicSequence.differential_equation`
    does), the values ``y(0), y(1), ...`` themselves otherwise.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import recurrence_to_differential_equation
    >>> n, x, y, f = Symbol('n'), Symbol('x'), Function('y'), Function('f')
    >>> recurrence_to_differential_equation(y(n + 2) - y(n + 1) - y(n), y(n), f(x))
    -x*y(0) + x*y(1) + (x**2 + x - 1)*f(x) + y(0)
    >>> recurrence_to_differential_equation(y(n + 2) - y(n + 1) - y(n), y(n), f(x), [0, 1])
    x + (x**2 + x - 1)*f(x)
    """
    operator, rhs, start, _ = _parsed_recurrence(equation, y)
    if rhs:
        raise ValueError('the recurrence must be homogeneous')
    x = _argument(f)
    if initial is not None:
        return holonomic_sequence(equation, y, initial).differential_equation(f.function, x)
    operator, start = _normalized(operator, start)
    r = len(operator) - 1
    coefficients = _ode_operator(operator)
    sign = -1 if coefficients[-1][0] < 0 else 1
    lhs: Expr = Integer(0)
    for k, q in enumerate(coefficients):
        if q:
            lhs = lhs + sign*_polynomial_expr(q, x)*(diff(f, x, k) if k else f)
    g: Expr = Integer(0)
    for N in range(start + r):
        for i, p in enumerate(operator):
            k = N - r + i
            if k >= 0 and p:
                g = g + number_from_fraction(_value(p, N - r))*y.function(Integer(k))*x**N
    return lhs - sign*g


def differential_equation_to_recurrence(equation: Union[Expr, Eq], f: AppliedUndef, y: AppliedUndef
                                        ) -> tuple[Expr, int]:
    """The recurrence ``sum R_i(n) y(n + i)`` (its left-hand side) of the
    Taylor coefficients ``y(n)`` at ``0`` of the solutions of a linear
    differential equation with polynomial coefficients and a polynomial
    right-hand side, with the first ``n`` from which it holds (below it,
    the coefficients satisfy the relations with the right-hand side).

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.holonomic_sequences import differential_equation_to_recurrence
    >>> x, n, f, y = Symbol('x'), Symbol('n'), Function('f'), Function('y')
    >>> differential_equation_to_recurrence(Eq((1 - 4*x)*f(x).diff(x), 2*f(x)), f(x), y(n))
    ((-4*n - 2)*y(n) + (n + 1)*y(n + 1), 0)
    >>> differential_equation_to_recurrence(Eq(f(x).diff(x), f(x) + 1), f(x), y(n))
    ((n + 1)*y(n + 1) - y(n), 1)
    """
    operator, rhs, _ = _parsed_ode(equation, f)
    n = _argument(y)
    recurrence = _OdeRecurrence(operator, rhs)
    result: Expr = Integer(0)
    for i, p in enumerate(_primitive(recurrence.operator)):
        if p:
            result = result + _polynomial_expr(p, n)*y.function(n + i)
    return result, recurrence.start
