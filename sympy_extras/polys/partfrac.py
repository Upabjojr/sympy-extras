"""``apart``: the partial fraction decomposition of a rational function
in one variable (the coefficients may depend on other symbols).

Ported from SymPy's ``sympy.polys.partfrac`` (``apart`` and
``apart_undetermined_coeffs``): numerator and denominator cancelled
(``Poly.cancel``), the polynomial part split off by division, the
denominator factored over ``QQ`` (or ``ZZ[a]``), and for each factor
``f**k`` the numerators of ``1/f, ..., 1/f**k`` taken with undetermined
coefficients, found by Gauss-Jordan elimination over the rational
functions of the parameters (SymPy calls ``solve``); every term is then
factored.

>>> from sympy_extras.core import Symbol
>>> x, a = Symbol('x'), Symbol('a')
>>> apart(1/((x - 1)*(x + 2)), x), apart((x**3 + 1)/(x**2 - 1), x)
(-1/(3*(x + 2)) + 1/(3*(x - 1)), x + 1/(x - 1))
>>> apart(1/((x - a)*(x + 1)), x)
-1/((a + 1)*(x + 1)) + 1/((-a + x)*(a + 1))

Coefficients which are algebraic numbers (``I``, ``sqrt(2)``), and the
option ``extension`` (``True`` or the algebraic numbers to adjoin;
``gaussian=True`` adjoins ``I``), take the decomposition over the number
field they generate, the denominator split into its irreducible factors
over it (:func:`~sympy_extras.polys.numberfieldpolys.ext_apart`):

>>> from sympy_extras.core import I, sqrt
>>> apart(1/(x**2 + 1), x, extension=I), apart(1/(x**2 - 2), x, extension=sqrt(2))
(I/(2*(x + I)) - I/(2*(x - I)), -sqrt(2)/(4*(x + sqrt(2))) + sqrt(2)/(4*(x - sqrt(2))))

With ``full=True`` the denominator is not factored: Bronstein's full
partial fraction decomposition [1]_ (SymPy's ``apart_full_decomposition``)
writes the terms of each square-free factor ``d**n`` of the denominator as
sums over the roots of ``d`` (:class:`~sympy_extras.polys.rootoftools.RootSum`,
the sums over linear factors written with their roots; ``doit`` writes the
others with the roots when ``roots`` finds them all). The coefficient of
``1/(x - a)**(n - j)`` is the ``j``-th Taylor coefficient of
``(x - a)**n*f`` at the root ``a``, computed in ``K[x]/(d)`` (SymPy
substitutes the derivatives of an undefined function), ``K`` the field of
the coefficients: ``QQ``, the rational functions ``QQ(a, b, ...)`` of the
parameters (the decomposition is generic in them, as SymPy's), or the
number field of the algebraic coefficients:

>>> apart(1/(x**3 + x + 1), x, full=True)
RootSum(_a**3 + _a + 1, Lambda(_a, (6*_a**2/31 - 9*_a/31 + 4/31)/(-_a + x)))
>>> apart(1/((x - 1)*(x + 2)), x, full=True)
-1/(3*(x + 2)) + 1/(3*(x - 1))
>>> apart(1/(x**2 + a), x, full=True)
-RootSum(_a**2 + a, Lambda(_a, _a/(-_a + x)))/(2*a)

With parameters and algebraic numbers together ``K`` is ``QQ(a, b,
...)(theta)``, ``theta`` a primitive element of the algebraic numbers,
written as the quotient of the polynomials in ``theta`` over the rational
functions by its minimal polynomial over ``QQ`` (which stays irreducible
over them); its elements are fraction-free, polynomials in the parameters
over one common denominator, and its inverses, and the inverses modulo the
factors of the denominator, are found by Bareiss's fraction-free
elimination [2]_ (:class:`_TowerField`). The denominator is
first factored over the number field in ``x`` and the parameters
together, so that there is one sum for each irreducible factor and the
common factors of the fraction are cancelled by exact divisions (the gcds
of the Euclidean algorithm swell over the rational functions):

>>> from sympy_extras.core import I
>>> apart(1/((x**2 + a)**2*(x - I)), x, full=True)
RootSum(_a**2 + a, Lambda(_a, (_a/(4*a**2 - 4*a) + I/(4*a**2 - 4*a))/(-_a + x)**2)) + RootSum(_a**2 + a, Lambda(_a, (_a*(3*I*a - I)/(4*a**4 - 8*a**3 + 4*a**2) - 1/(2*a**2 - 4*a + 2))/(-_a + x))) + 1/((x - I)*(a**2 - 2*a + 1))

The decomposition without ``full`` over that field (when the linear
system of the undetermined numerators is not solved, or the algebraic
numbers are in the numerator only) takes the numerator of each power of an
irreducible factor by the extended Euclidean algorithm.

One transcendental number or function in the coefficients (``pi``, ``E``,
``log(2)``, ``exp(a)`` with its powers ``exp(2*a)``) is, with
``full=True``, a parameter of its own (it is transcendental over the
rational functions of the others):

>>> from sympy_extras.core import pi
>>> apart(1/(x**2 + pi), x, full=True)
-RootSum(_a**2 + pi, Lambda(_a, _a/(-_a + x)))/(2*pi)

So are several of them (batch 40, task B40M), when they are algebraically
independent by Schanuel's conjecture (``settings.assume_schanuel``, on by
default): ``pi``, ``E`` and one logarithm of a number, and one
exponential of the parameters (two logarithms of numbers are refused).
Radicals of a parameter (``sqrt(a)``, ``a**(1/3)``, ``a**(3/2)``) are
powers of a new parameter ``t`` with ``t**n = a``, ``n`` the least common
multiple of their indices, written back with the principal root
``a**(1/n)``: the decomposition is an identity in ``t``, so it holds at
every value of ``a`` where it is defined.

The decomposition is generic in the parameters; with ``cases=True`` the
isolated values where it is undefined get cases of their own (see
:func:`apart`).

Not ported yet: with ``full=True``, two logarithms of numbers, a radical
of a parameter inside another function (``exp(sqrt(a))``), the full
decomposition in several variables or in a variable which is no symbol;
noncommutative factors.

References
==========

.. [1] M. Bronstein, B. Salvy, Full partial fraction decomposition of
       rational functions, Proceedings ISSAC '93, ACM Press, 1993,
       pp. 157-160.
.. [2] E. H. Bareiss, Sylvester's identity and multistep integer-preserving
       Gaussian elimination, Mathematics of Computation 22 (1968),
       pp. 565-578.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/polys/partfrac.py (apart, apart_undetermined_coeffs,
# apart_full_decomposition, apart_list_full_decomposition, assemble_partfrac_list) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the linear system solved by Gauss-Jordan elimination
# with cancel instead of solve; algebraic coefficients through
# numberfieldpolys.ext_apart; the full decomposition by Taylor coefficients
# in K[x]/(d) over QQ, QQ(a, ...), a number field or QQ(a, ...)(theta), one sum for
# each irreducible factor over the last, transcendental numbers and functions
# and radicals of a parameter as new parameters; the extended Euclidean algorithm over QQ(a, ...)(theta) when
# the linear system is not solved; the cases of the isolated values of the
# parameters (cases=True, not in SymPy); the cases listed above not ported.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from math import factorial
from typing import Callable, Final, Optional, TypeVar

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Lambda, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, Integer, Number, Rational, number_from_fraction
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Dummy, Symbol

from .densearith import dup_add, dup_div, dup_mul, dup_pow, dup_quo, dup_rem, dup_sub
from .densebasic import dup_degree, dup_strip
from .densetools import dup_diff, dup_monic
from .domains.domain import Domain
from .domains.rationalfield import QQ
from .domains.sparsepolynomialring import IntegerPolynomialRing, RationalPolynomialRing
from .euclidtools import dup_gcd, dup_invert
from .sqfreetools import dup_sqf_list

from .polyerrors import CoercionFailed, PolynomialError
from .rings import PolyElement
from .polytools import Extension, Poly, _common_gens, _extension_option, cancel, factor

__all__ = ['apart']

T = TypeVar('T')
U = TypeVar('U')


def _solve_linear(matrix: list[list[Expr]], rhs: list[Expr]) -> list[Expr]:
    """The unique solution of a square linear system with entries rational
    functions (Gauss-Jordan elimination, every entry cancelled)."""
    n = len(rhs)
    rows = [[cancel(v) for v in row] + [cancel(r)] for row, r in zip(matrix, rhs)]
    for col in range(n):
        pivot = next((i for i in range(col, n) if not _is_zero(rows[i][col])), None)
        if pivot is None:
            raise ValueError('singular system in the partial fraction decomposition')
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inverse = pow(rows[col][col], Integer(-1))
        rows[col] = [cancel(mul(v, inverse)) for v in rows[col]]
        for i in range(n):
            if i != col and not _is_zero(rows[i][col]):
                factor_i = rows[i][col]
                rows[i] = [cancel(add(v, mul(Integer(-1), factor_i, w))) for v, w in zip(rows[i], rows[col])]
    return [row[n] for row in rows]


def _is_zero(e: Expr) -> bool:
    return isinstance(e, Number) and e == 0


# PORTED FROM SYMPY: sympy/polys/partfrac.py:apart_undetermined_coeffs
def _undetermined_coefficients(P: Poly, Q: Poly) -> Expr:
    x = Q.gen
    _, factors = Q.factor_list()
    blocks: list[tuple[int, Poly, Poly, int]] = []
    for f, k in factors:
        n, q = f.degree(), Q
        for i in range(1, k + 1):
            q = q.exquo(f)
            blocks.append((n, q, f, i))
    size = sum(n for n, _, _, _ in blocks)
    columns: list[list[Expr]] = []
    for n, q, _, _ in blocks:
        for j in range(n):
            shifted = q * Poly(pow(x, Integer(n - 1 - j)), x)
            columns.append([shifted.nth(k) for k in range(size)])
    matrix = [[columns[c][r] for c in range(len(columns))] for r in range(size)]
    rhs = [P.nth(k) for k in range(size)]
    solution = _solve_linear(matrix, rhs)
    result: Expr = Integer(0)
    position = 0
    for n, _, f, i in blocks:
        h = add(*[mul(solution[position + j], pow(x, Integer(n - 1 - j))) for j in range(n)])
        position += n
        result = add(result, mul(h, pow(pow(f.as_expr(), Integer(i)), Integer(-1))))
    return result


def _dense_qq(p: Poly) -> Optional[list[Fraction]]:
    """The coefficients of a univariate polynomial over ``QQ``, highest
    degree first; ``None`` for others."""
    found: list[Fraction] = []
    for c in p.all_coeffs():
        if not isinstance(c, Rational):
            return None
        found.append(c.as_fraction())
    return dup_strip(found, QQ)


def _expr_of(f: list[T], x: Expr, K: Domain[T], to_expr: Callable[[T], Expr]) -> Expr:
    n = len(f) - 1
    return add(*[mul(to_expr(c), pow(x, Integer(n - i))) for i, c in enumerate(f) if not K.is_zero(c)])


def _taylor(f: list[T], k: int, d: list[T], K: Domain[T]) -> list[T]:
    """The ``k``-th Taylor coefficient ``f**(k)(x)/k!`` modulo ``d``."""
    derivative = dup_diff(f, k, K) if k else f
    scale = K.from_int(factorial(k))
    return dup_rem([K.quo(c, scale) for c in derivative], d, K)


# PORTED FROM SYMPY: sympy/polys/partfrac.py:apart_list_full_decomposition, assemble_partfrac_list
def full_decomposition(P: list[T], Q: list[T], x: Expr, K: Domain[T], to_expr: Callable[[T], Expr],
                       summand: Optional[Callable[[Expr, Expr, int], Expr]] = None,
                       factors: Optional[list[tuple[list[T], int]]] = None, irreducible: bool = False,
                       invert: Optional[Callable[[list[T], list[T]], list[T]]] = None) -> Expr:
    """Bronstein's full partial fraction decomposition of ``P/Q`` (``deg P
    < deg Q``, over the field ``K``, whose elements ``to_expr`` writes as
    expressions); with ``summand``, the sum over the roots ``a`` of
    ``summand(c, a, k)`` for each term ``c/(x - a)**k`` instead of the
    terms (the integrals of the terms, for a definite integral): for each square-free factor ``d**n`` of ``Q``
    and ``j = 0, ..., n - 1`` the sum over the roots ``a`` of ``d`` of
    ``c_j(a)/(x - a)**(n - j)``, ``c_j`` the ``j``-th Taylor coefficient of
    ``P/(R*u**n)`` at ``a`` (``Q = R*d**n``, ``u = d/(x - a)``, whose
    Taylor coefficients are those of ``d`` shifted by one), computed in
    ``K[x]/(d)``: ``d`` is square-free and coprime to ``R``, so that
    ``R*u**n`` is invertible at every root. The terms whose coefficient
    vanishes at a root drop out (``d`` divided by its gcd with ``c_j``,
    as in SymPy). ``factors``, when given, are pairwise coprime monic
    square-free factors ``d`` of ``Q`` with their multiplicities ``n``,
    used instead of the square-free decomposition of ``Q``; with
    ``irreducible`` they are irreducible (one sum for each): no term
    drops out at some roots only, and the terms of a linear ``d`` are
    written with its root here (``RootSum`` writes them so over ``QQ`` and
    the number fields, but simplifies the roots of other fields).
    ``invert(f, d)``, when given, is the inverse of ``f`` modulo ``d``
    (instead of the extended Euclidean algorithm over ``K``)."""
    from sympy_extras.polys.rootoftools import root_sum
    if factors is None:
        _, factors = dup_sqf_list(dup_monic(Q, K), K)
    result: Expr = Integer(0)
    for d, n in factors:
        if dup_degree(d) < 1:
            continue
        R = dup_quo(Q, dup_pow(d, n, K), K)
        # the series of u = d/(x - a) and of the denominator R*u**n at a, to order n, modulo d
        u = [_taylor(d, k + 1, d, K) for k in range(n)]
        power: list[list[T]] = [[K.one]] + [[] for _ in range(n - 1)]
        for _ in range(n):
            power = _series_product(power, u, d, K)
        S = _series_product([_taylor(R, k, d, K) for k in range(n)], power, d, K)
        inverse = invert(S[0], d) if invert is not None else dup_invert(S[0], d, K)
        coefficients: list[list[T]] = []
        for j in range(n):
            c = _taylor(P, j, d, K)
            for i in range(1, j + 1):
                c = dup_sub(c, dup_mul(S[i], coefficients[j - i], K), K)
            coefficients.append(dup_rem(dup_mul(c, inverse, K), d, K))
        for j, c in enumerate(coefficients):
            if not c:
                continue
            D = d if irreducible else dup_monic(dup_quo(d, dup_gcd(c, d, K), K), K)
            if dup_degree(D) < 1:
                continue
            b = c if irreducible else dup_rem(c, D, K)
            if summand is None and irreducible and dup_degree(D) == 1:
                # the term of the single root, written with it
                root = to_expr(K.neg(D[1]))
                term = mul(to_expr(b[0]), pow(add(x, mul(Integer(-1), root)), Integer(-(n - j))))
                result = add(result, term)
                continue
            a = Dummy('a')
            coefficient = _expr_of(b, a, K, to_expr)
            fun = Lambda(a, summand(coefficient, a, n - j) if summand is not None else
                         mul(coefficient, pow(add(x, mul(Integer(-1), a)), Integer(-(n - j)))))
            result = add(result, root_sum(_expr_of(D, a, K, to_expr), fun, a, auto=False))
    return result


def _series_product(f: list[list[T]], g: list[list[T]], d: list[T], K: Domain[T]) -> list[list[T]]:
    """The product of two truncated series with coefficients in
    ``K[x]/(d)``, to the length of ``f``."""
    n = len(f)
    found: list[list[T]] = []
    for k in range(n):
        total: list[T] = []
        for i in range(k + 1):
            if i < len(f) and k - i < len(g):
                total = dup_add(total, dup_mul(f[i], g[k - i], K), K)
        found.append(dup_rem(total, d, K))
    return found


def _full_over(K: Domain[U], P: list[U], Q: list[U], x: Symbol, to_expr: Callable[[U], Expr],
               irreducible: Optional[list[list[U]]] = None,
               invert: Optional[Callable[[list[U], list[U]], list[U]]] = None) -> Expr:
    """The full decomposition of ``P/Q`` over the field ``K``
    (``QQ(a, b, ...)``, a number field or a number field with parameters), its elements written back by ``to_expr``
    (generic in the parameters, as SymPy): the fraction reduced, its polynomial part split
    off. ``irreducible``, when given, are the irreducible factors of ``Q`` over ``K``: one sum for each
    (the terms of the linear ones written with their roots), instead of one for each square-free factor.
    ``invert``: the inverses modulo the factors (:func:`full_decomposition`)."""
    if not Q:
        raise ZeroDivisionError('division by zero')
    factors: Optional[list[tuple[list[U], int]]] = None
    if irreducible is not None:
        # the common factors cancelled by exact divisions by the monic factors (the gcd of the Euclidean
        # algorithm has coefficients which swell over a field of rational functions)
        factors = _multiplicities(Q, irreducible, K)
    if factors is not None:
        P, Q, factors = _cancelled(P, Q, factors, K)
    else:
        h = dup_gcd(P, Q, K)
        P, Q = dup_quo(P, h, K), dup_quo(Q, h, K)
    polynomial, P = dup_div(P, Q, K)
    lead = Q[0]
    P = [K.quo(c, lead) for c in P]
    Q = dup_monic(Q, K)
    whole = _expr_of(polynomial, x, K, to_expr)
    if not P:
        return whole
    if dup_degree(Q) <= 1:
        return add(whole, mul(_expr_of(P, x, K, to_expr), pow(_expr_of(Q, x, K, to_expr), Integer(-1))))
    return add(whole, full_decomposition(P, Q, x, K, to_expr, factors=factors, irreducible=factors is not None,
                                         invert=invert))


def _multiplicities(Q: list[U], irreducible: list[list[U]], K: Domain[U]) -> Optional[list[tuple[list[U], int]]]:
    """The monic ``irreducible`` factors which divide ``Q``, with
    their multiplicities; ``None`` when their product is not ``Q`` up to
    a constant (the square-free decomposition is taken then)."""
    found: list[tuple[list[U], int]] = []
    rest = Q
    for g in irreducible:
        if dup_degree(g) < 1:
            continue
        d = dup_monic(g, K)
        n = 0
        while dup_degree(rest) >= dup_degree(d):
            q, r = dup_div(rest, d, K)
            if r:
                break
            rest, n = q, n + 1
        if n:
            found.append((d, n))
    return found if dup_degree(rest) == 0 else None


class _TowerElement:
    """An element ``(n_0 + n_1*theta + ... + n_(k-1)*theta**(k-1))/d`` of
    :class:`_TowerField`: the numerators ``n_i`` (highest power first) and
    the denominator ``d`` polynomials in the parameters with integer
    coefficients, with no common factor and ``d`` of positive leading
    coefficient; zero has no numerators."""

    __slots__ = ('numer', 'denom')

    def __init__(self, numer: tuple[PolyElement[int], ...], denom: PolyElement[int]) -> None:
        self.numer: Final[tuple[PolyElement[int], ...]] = numer
        self.denom: Final[PolyElement[int]] = denom

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _TowerElement) and other.numer == self.numer and other.denom == self.denom

    def __hash__(self) -> int:
        return hash((self.numer, self.denom))

    def __repr__(self) -> str:
        return '_TowerElement(%s, %s)' % (list(self.numer), self.denom)


class _TowerField(Domain[_TowerElement]):
    """The field ``QQ(a, b, ...)(theta)`` of the coefficients with
    parameters and algebraic numbers together, as ``QQ(a, b, ...)[t]/(m(t))``
    for the minimal polynomial ``m`` over ``QQ`` of a primitive element
    ``theta`` of the algebraic numbers, an algebraic integer (``m`` stays
    irreducible over the rational functions, ``QQ`` being algebraically
    closed in them). The elements are fraction-free: a polynomial in
    ``theta`` with coefficients in ``ZZ[a, b, ...]`` over one common
    denominator (:class:`_TowerElement`), so that a product costs one
    cancellation and not one for each coefficient; an inverse is the
    solution of the linear system of the multiplication by the element, by
    Bareiss's fraction-free elimination [2]_ (the Euclidean algorithm over
    the rational functions, and the rational functions over the number
    field, whose gcds are computed over the number field, took minutes on
    small inputs)."""

    is_field = True

    def __init__(self, ring: IntegerPolynomialRing, modulus: list[int]) -> None:
        self.ring: Final[IntegerPolynomialRing] = ring
        #: ``m``, monic with integer coefficients, highest degree first
        self.modulus: Final[list[int]] = modulus
        self.degree: Final[int] = len(modulus) - 1
        self.name = '%s[t]/(m)' % ring.name
        #: the inverses computed (the Euclidean algorithm inverts a leading coefficient twice: to divide, and to
        #: make the remainder monic)
        self._inverses: dict[_TowerElement, _TowerElement] = {}

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _TowerField) and other.ring == self.ring and other.modulus == self.modulus

    def __hash__(self) -> int:
        return hash(('_TowerField', self.ring, tuple(self.modulus)))

    @property
    def zero(self) -> _TowerElement:
        return _TowerElement((), self.ring.one)

    @property
    def one(self) -> _TowerElement:
        return _TowerElement((self.ring.one,), self.ring.one)

    def is_zero(self, a: _TowerElement) -> bool:
        return not a.numer

    def is_one(self, a: _TowerElement) -> bool:
        return len(a.numer) == 1 and self.ring.is_one(a.numer[0]) and self.ring.is_one(a.denom)

    def is_negative(self, a: _TowerElement) -> bool:
        return False

    def new(self, numer: list[PolyElement[int]], denom: PolyElement[int]) -> _TowerElement:
        """The element ``numer/denom`` (``numer`` of any degree in ``theta``,
        highest first), reduced modulo ``m``, the common factors cancelled."""
        R = self.ring
        numer = self._reduce(numer)
        if not numer:
            return self.zero
        if not denom.terms:
            raise ZeroDivisionError('division by zero in %s' % self.name)
        g = denom
        for c in numer:
            if R.is_one(g):
                break
            g = R.gcd(g, c)
        if not R.is_one(g):
            denom = R.exquo(denom, g)
            numer = [R.exquo(c, g) for c in numer]
        if denom.LC < 0:
            denom = R.neg(denom)
            numer = [R.neg(c) for c in numer]
        return _TowerElement(tuple(numer), denom)

    def _reduce(self, numer: list[PolyElement[int]]) -> list[PolyElement[int]]:
        """The remainder modulo the monic ``m`` (highest degree first, the
        leading zeros dropped)."""
        R = self.ring
        rows = list(numer)
        n = self.degree
        while len(rows) > n:
            c = rows[0]
            if c.terms:
                for i in range(1, n + 1):
                    if self.modulus[i]:
                        rows[i] = R.sub(rows[i], c.mul_ground(self.modulus[i]))
            rows = rows[1:]
        while rows and not rows[0].terms:
            rows = rows[1:]
        return rows

    def from_ring(self, c: PolyElement[int]) -> _TowerElement:
        return self.new([c], self.ring.one)

    def from_int(self, n: int) -> _TowerElement:
        return self.from_ring(self.ring.from_int(n))

    def add(self, a: _TowerElement, b: _TowerElement) -> _TowerElement:
        if not a.numer:
            return b
        if not b.numer:
            return a
        R = self.ring
        if a.denom == b.denom:
            return self.new(dup_add(list(a.numer), list(b.numer), R), a.denom)
        g = R.gcd(a.denom, b.denom)
        ca, cb = R.exquo(b.denom, g), R.exquo(a.denom, g)
        numer = dup_add([R.mul(c, ca) for c in a.numer], [R.mul(c, cb) for c in b.numer], R)
        return self.new(numer, R.mul(a.denom, ca))

    def neg(self, a: _TowerElement) -> _TowerElement:
        return _TowerElement(tuple(self.ring.neg(c) for c in a.numer), a.denom)

    def sub(self, a: _TowerElement, b: _TowerElement) -> _TowerElement:
        return self.add(a, self.neg(b))

    def mul(self, a: _TowerElement, b: _TowerElement) -> _TowerElement:
        if not a.numer or not b.numer:
            return self.zero
        R = self.ring
        return self.new(dup_mul(list(a.numer), list(b.numer), R), R.mul(a.denom, b.denom))

    def invert(self, a: _TowerElement) -> _TowerElement:
        """``d/(n_0 + ... )``: the coefficients ``u`` of the inverse of the
        numerator solve ``M u = e_0`` for the matrix ``M`` of the
        multiplication by it (the powers ``theta**j`` of the basis in its
        columns), ``u = y/det M`` with ``y`` found by Bareiss's elimination
        and the fraction-free back substitution (Cramer's rule: ``y`` is a
        polynomial)."""
        if not a.numer:
            raise ZeroDivisionError('division by zero in %s' % self.name)
        if len(a.numer) == 1:
            return self.new([a.denom], a.numer[0])
        found = self._inverses.get(a)
        if found is None:
            found = self._invert(a)
            self._inverses[a] = found
        return found

    def _invert(self, a: _TowerElement) -> _TowerElement:
        R = self.ring
        n = self.degree
        # the content of the numerator apart (its n-th power would be a factor of every minor)
        content = a.numer[0]
        for c in a.numer[1:]:
            if R.is_one(content):
                break
            content = R.gcd(content, c)
        if not R.is_one(content):
            inverse = self.invert(_TowerElement(tuple(R.exquo(c, content) for c in a.numer), R.one))
            return self.mul(inverse, self.new([a.denom], content))
        # the columns: theta**j times the numerator, lowest degree first
        column = list(a.numer)
        columns: list[list[PolyElement[int]]] = []
        for j in range(n):
            if j:
                column = self._reduce(column + [R.zero])
            padded = [R.zero] * (n - len(column)) + column
            columns.append(padded[::-1])
        rows = [[columns[j][i] for j in range(n)] + [R.one if i == 0 else R.zero] for i in range(n)]
        solved = _bareiss(rows, R)
        if solved is None:
            raise ZeroDivisionError('%s is not invertible' % (a,))
        y, det = solved
        return self.new([R.mul(c, a.denom) for c in reversed(y)], det)

    def invert_mod(self, f: list[_TowerElement], d: list[_TowerElement]) -> list[_TowerElement]:
        """The inverse of ``f`` modulo the monic ``d`` (coprime to it): the
        solution ``v`` of ``M v = e_0`` for the matrix ``M`` of the
        multiplication by ``f`` in ``K[x]/(d)``, its rows cleared of their
        denominators and its entries lifted to polynomials in the
        parameters and ``t`` (not reduced modulo ``m``), by Bareiss's
        elimination there: ``v = y/det`` holds at ``t = theta``, where
        ``det`` is the norm of ``f``, not zero. One inversion in the field
        (of ``det``) instead of the Euclidean algorithm over it, whose
        coefficients swell."""
        R = self.ring
        n = dup_degree(d)
        if n < 1:
            return []
        # the columns: x**j*f modulo d, lowest degree first
        column = dup_rem(f, d, self)
        columns: list[list[_TowerElement]] = []
        for j in range(n):
            if j:
                column = dup_rem(column + [self.zero], d, self)
            padded = [self.zero] * (n - len(column)) + column
            columns.append(padded[::-1])
        names = list(R.names)
        name = '_t'
        while name in names:
            name += '_'
        lift = IntegerPolynomialRing(names + [name])
        rows: list[list[PolyElement[int]]] = []
        for i in range(n):
            row = [columns[j][i] for j in range(n)]
            scale = R.one
            for c in row:
                if c.numer:
                    scale = R.mul(scale, R.exquo(c.denom, R.gcd(scale, c.denom)))
            rows.append([self._lifted(c, scale, lift) for c in row] + [self._lifted(self.one, scale, lift) if i == 0
                                                                       else lift.zero])
        solved = _bareiss(rows, lift)
        if solved is None:
            raise ZeroDivisionError('%s is not invertible modulo %s' % (f, d))
        y, det = solved
        inverse = self.invert(self._lowered(det))
        return dup_strip([self.mul(self._lowered(c), inverse) for c in reversed(y)], self)

    def _lifted(self, v: _TowerElement, scale: PolyElement[int], lift: IntegerPolynomialRing) -> PolyElement[int]:
        """``v*scale`` (``scale`` a multiple of the denominator of ``v``) as
        a polynomial in the parameters and ``t``."""
        R = self.ring
        if not v.numer:
            return lift.zero
        q = R.exquo(scale, v.denom)
        k = len(v.numer) - 1
        terms: dict[tuple[int, ...], int] = {}
        for i, c in enumerate(v.numer):
            for monomial, coefficient in R.mul(c, q).terms.items():
                terms[monomial + (k - i,)] = coefficient
        return lift.ring.from_dict(terms)

    def _lowered(self, p: PolyElement[int]) -> _TowerElement:
        """A polynomial in the parameters and ``t`` at ``t = theta``."""
        R = self.ring
        parts: dict[int, dict[tuple[int, ...], int]] = {}
        for monomial, c in p.terms.items():
            parts.setdefault(monomial[-1], {})[monomial[:-1]] = c
        degree = max(parts, default=0)
        return self.new([R.ring.from_dict(parts.get(k, {})) for k in range(degree, -1, -1)], R.one)

    def exquo(self, a: _TowerElement, b: _TowerElement) -> _TowerElement:
        return self.mul(a, self.invert(b))

    def quo(self, a: _TowerElement, b: _TowerElement) -> _TowerElement:
        return self.exquo(a, b)

    def rem(self, a: _TowerElement, b: _TowerElement) -> _TowerElement:
        if not b.numer:
            raise ZeroDivisionError('division by zero in %s' % self.name)
        return self.zero

    def gcd(self, a: _TowerElement, b: _TowerElement) -> _TowerElement:
        return self.zero if not a.numer and not b.numer else self.one

    def size(self, a: _TowerElement) -> int:
        return sum(self.ring.size(c) for c in a.numer) + self.ring.size(a.denom)


def _bareiss(rows: list[list[PolyElement[int]]], R: IntegerPolynomialRing
             ) -> Optional[tuple[list[PolyElement[int]], PolyElement[int]]]:
    """The solution ``y/det`` of the square linear system of the augmented
    ``rows`` over the polynomials ``R`` by Bareiss's fraction-free
    elimination [2]_ and the fraction-free back substitution (``y`` is a
    polynomial by Cramer's rule, ``det`` the determinant up to its sign);
    ``None`` when the matrix is singular. ``rows`` are changed."""
    n = len(rows)
    previous = R.one
    for k in range(n):
        pivot = next((i for i in range(k, n) if rows[i][k].terms), None)
        if pivot is None:
            return None
        rows[k], rows[pivot] = rows[pivot], rows[k]
        for i in range(k + 1, n):
            for j in range(k + 1, n + 1):
                rows[i][j] = R.exquo(R.sub(R.mul(rows[i][j], rows[k][k]), R.mul(rows[i][k], rows[k][j])), previous)
            rows[i][k] = R.zero
        previous = rows[k][k]
    det = rows[n - 1][n - 1]
    y: list[PolyElement[int]] = [R.zero] * n
    for i in range(n - 1, -1, -1):
        total = R.mul(rows[i][n], det)
        for j in range(i + 1, n):
            total = R.sub(total, R.mul(rows[i][j], y[j]))
        y[i] = R.exquo(total, rows[i][i])
    return y, det


class _Tower:
    """The field of the coefficients with parameters and algebraic numbers
    together (:class:`_TowerField`) with the conversions of expressions:
    the algebraic numbers through their forms in a primitive element
    ``theta`` (:class:`~sympy_extras.integrals.trager._NumberField`),
    scaled by an integer ``c`` so that ``c*theta`` is an algebraic integer,
    the generator of the field. ``NotImplementedError`` when two parameters
    have one name."""

    def __init__(self, parameters: list[Symbol], numbers: list[Expr]) -> None:
        from sympy_extras.integrals.trager import _NumberField
        F = _NumberField(numbers)
        #: the algebraic numbers as polynomials in ``theta``
        self.forms: Final[dict[Basic, Basic]] = F.forms
        names = [p.name for p in parameters]
        if len(set(names)) != len(names) or F.theta.name in names:
            raise NotImplementedError('parameters with one name: %s' % (names,))
        self.ring: Final[IntegerPolynomialRing] = IntegerPolynomialRing(names)
        self.with_theta: Final[RationalPolynomialRing] = RationalPolynomialRing(names + [F.theta.name])
        minpoly = list(F.field.minpoly)
        n = len(minpoly) - 1
        #: ``c``: the minimal polynomial of ``c*theta`` has integer coefficients
        self.scale: Final[int] = _lcm_of([c.denominator for c in minpoly])
        modulus = [int(c * self.scale**i) for i, c in enumerate(minpoly)]
        self.domain: Final[_TowerField] = _TowerField(self.ring, modulus)
        self.restore: Final[dict[Basic, Basic]] = {Symbol(p.name): p for p in parameters if Symbol(p.name) != p}
        #: the powers ``(c*theta)**k`` (``k`` below the degree) as combinations of the products of the algebraic
        #: numbers: ``(monomial, [its coefficient in (c*theta)**0, (c*theta)**1, ...])``
        self.basis: Final[list[tuple[Expr, list[Fraction]]]] = _power_basis(mul(Integer(self.scale), F.theta_expr), n)

    def _split(self, p: PolyElement[Fraction]) -> _TowerElement:
        """A polynomial in the parameters and ``theta`` as an element:
        ``theta**k`` is ``(c*theta)**k/c**k``."""
        n = self.ring.ring.ngens
        parts: dict[int, dict[tuple[int, ...], Fraction]] = {}
        for monomial, c in p.terms.items():
            parts.setdefault(monomial[n], {})[monomial[:n]] = c
        degree = max(parts, default=0)
        common = _lcm_of([c.denominator for c in p.terms.values()]) * self.scale**degree
        vector = [self.ring.ring.from_dict({m: int(c * common / self.scale**k) for m, c in parts.get(k, {}).items()})
                  for k in range(degree, -1, -1)]
        return self.domain.new(vector, self.ring.from_int(common))

    def element(self, e: Expr) -> _TowerElement:
        """A coefficient (a rational function of the parameters and the
        algebraic numbers) as an element; ``ValueError`` when it is none."""
        from sympy_extras.integrals.trager import _replaced
        numer, denom = _replaced(e, self.forms).as_numer_denom()
        top = self._split(self.with_theta.from_expr(expand(numer)))
        bottom = self._split(self.with_theta.from_expr(expand(denom)))
        return self.domain.mul(top, self.domain.invert(bottom))

    def to_expr(self, v: _TowerElement) -> Expr:
        """An element as an expression: a polynomial in the algebraic
        numbers and the parameters over a denominator, a polynomial in the
        parameters, both with integer coefficients."""
        if not v.numer:
            return Integer(0)
        R = self.ring
        rationals = RationalPolynomialRing(R.names)
        numerators: list[PolyElement[Fraction]] = []
        d = len(v.numer) - 1
        for monomial, coordinates in self.basis:
            p = rationals.zero
            for i, c in enumerate(v.numer):
                if coordinates[d - i]:
                    p = rationals.add(p, rationals.ring.from_dict({m: k*coordinates[d - i] for m, k in c.terms.items()}))
            numerators.append(p)
        # integer coefficients: the denominators of the rational numbers cleared, their common content divided out
        numbers = [c for p in numerators for c in p.terms.values()] + [Fraction(c) for c in v.denom.terms.values()]
        scale = Fraction(_lcm_of([c.denominator for c in numbers]), _gcd_of([c.numerator for c in numbers]))
        top = [mul(rationals.to_expr(p.mul_ground(scale)), monomial)
               for p, (monomial, _) in zip(numerators, self.basis) if p.terms]
        bottom = rationals.ring.from_dict({m: Fraction(c) * scale for m, c in v.denom.terms.items()})
        e = mul(expand(add(*top)), pow(rationals.to_expr(bottom), Integer(-1)))
        return as_expr(e.xreplace(self.restore)) if self.restore else e

    def dense(self, e: Expr, x: Symbol) -> list[_TowerElement]:
        """A polynomial in ``x`` over the field."""
        from sympy_extras.integrals.trager import _powers_of
        coefficients = _powers_of(e, x)
        degree = max(coefficients, default=0)
        zero: Expr = Integer(0)
        return dup_strip([self.element(coefficients.get(k, zero)) for k in range(degree, -1, -1)], self.domain)


def _power_basis(theta: Expr, n: int) -> list[tuple[Expr, list[Fraction]]]:
    """The powers ``theta**k`` for ``k < n`` expanded, as combinations of
    the products of the algebraic numbers they are made of."""
    rows: dict[Expr, list[Fraction]] = {}
    for k in range(n):
        for term in Add.make_args(expand(pow(theta, Integer(k)))):
            coefficient, monomial = term.as_coeff_Mul()
            if not isinstance(coefficient, Rational):
                raise ValueError('%s is not a rational multiple of a product of algebraic numbers' % (term,))
            row = rows.setdefault(monomial, [Fraction(0)] * n)
            row[k] += coefficient.as_fraction()
    return list(rows.items())


def _lcm_of(values: list[int]) -> int:
    from math import lcm
    return lcm(*values) if values else 1


def _gcd_of(values: list[int]) -> int:
    from math import gcd
    return gcd(*values) if values else 1


def _tower_factors(tower: _Tower, denom: Expr, x: Symbol, parameters: list[Symbol], numbers: list[Expr]
                   ) -> Optional[list[tuple[list[_TowerElement], Expr]]]:
    """The irreducible factors of ``denom`` in ``x`` over the number field
    of ``numbers`` with the ``parameters`` (factored in ``x`` and the
    parameters together, each factor of the product ``denom`` apart: the
    expanded product took minutes), over the tower and as expressions;
    ``None`` when the factorisation fails."""
    from sympy_extras.core.power import Pow
    from .numberfieldpolys import ext_factor_list_expr
    found: list[tuple[list[_TowerElement], Expr]] = []
    bases = {as_expr(g.base) if isinstance(g, Pow) and isinstance(g.exp, Integer) else g for g in Mul.make_args(denom)}
    try:
        for base in sorted(bases, key=str):
            if not base.has(x):
                continue
            _, factors = ext_factor_list_expr(expand(base), [x] + parameters, numbers)
            for g, _ in factors:
                if g.has(x):
                    d = tower.dense(g, x)
                    if all(d != h for h, _ in found):
                        found.append((d, g))
    except (CoercionFailed, PolynomialError, NotImplementedError, ValueError):
        return None
    return found


def _full_tower(numer: Expr, denom: Expr, x: Symbol, parameters: list[Symbol], numbers: list[Expr]) -> Expr:
    """The full decomposition of ``numer/denom`` whose coefficients have
    parameters and algebraic numbers together, over ``QQ(a, ...)(theta)``
    (:class:`_Tower`): Bronstein and Salvy's over that field, one sum for
    each irreducible factor of the denominator over the number field
    (:func:`_tower_factors`; the square-free factors when that fails),
    generic in the parameters."""
    tower = _Tower(parameters, numbers)
    found = _tower_factors(tower, denom, x, parameters, numbers)
    irreducible = None if found is None else [d for d, _ in found]
    return _full_over(tower.domain, tower.dense(numer, x), tower.dense(denom, x), x, tower.to_expr, irreducible,
                      tower.domain.invert_mod)


def _cancelled(P: list[U], Q: list[U], factors: list[tuple[list[U], int]], K: Domain[U]
               ) -> tuple[list[U], list[U], list[tuple[list[U], int]]]:
    """``P/Q`` with the common factors cancelled by exact divisions by the
    monic ``factors`` of ``Q`` (with their multiplicities), and the
    factors left (the gcd of the Euclidean algorithm has coefficients
    which swell over a field of rational functions)."""
    kept: list[tuple[list[U], int]] = []
    for d, n in factors:
        k = 0
        while k < n:
            q, r = dup_div(P, d, K)
            if r:
                break
            P, k = q, k + 1
        Q = dup_quo(Q, dup_pow(d, k, K), K)
        if k < n:
            kept.append((d, n - k))
    return P, Q, kept


def _tower_apart(e: Expr, x: Symbol) -> Optional[Expr]:
    """The decomposition (not full) of ``e`` whose coefficients have
    parameters and algebraic numbers together, over ``QQ(a, ...)(theta)``
    (:class:`_Tower`): for each power ``g**n`` of an irreducible factor of
    the denominator (:func:`_tower_factors`), the numerator ``A`` of
    ``A/g**n`` by the inverse of the rest modulo ``g**n``
    (:meth:`_TowerField.invert_mod`) and its expansion in
    powers of ``g``, terms ``c/g**k`` with ``c`` of lower degree than
    ``g``; generic in the parameters. ``None`` when it does not apply
    (no parameter or no algebraic number, or the denominator is not
    factored)."""
    from sympy_extras.integrals.trager import _algebraic_atoms, _powers_of
    numer, denom = e.as_numer_denom()
    try:
        coefficients = [c for p in (numer, denom) for c in _powers_of(p, x).values()]
    except ValueError:
        return None
    parameters = sorted({s for c in coefficients for s in c.free_symbols if isinstance(s, Symbol)}, key=str)
    numbers = _algebraic_atoms(coefficients)
    if not parameters or not numbers or \
            not all(c.is_rational_function(*parameters) for c in coefficients if not _algebraic_atoms([c])):
        return None
    try:
        tower = _Tower(parameters, numbers)
        K = tower.domain
        found = _tower_factors(tower, denom, x, parameters, numbers)
        if found is None:
            return None
        P, Q = tower.dense(numer, x), tower.dense(denom, x)
        factors = _multiplicities(Q, [d for d, _ in found], K)
        if factors is None:
            return None
        P, Q, factors = _cancelled(P, Q, factors, K)
        polynomial, P = dup_div(P, Q, K)
        lead = Q[0]
        P = [K.quo(c, lead) for c in P]
        Q = dup_monic(Q, K)
        # the factors as the expressions given (``d = g/c``: ``1/d**k = c**k/g**k``)
        named = {tuple(dup_monic(d, K)): (g, d[0]) for d, g in found}
        result = _expr_of(polynomial, x, K, tower.to_expr)
        for d, n in factors:
            g, c = named[tuple(d)]
            power = dup_pow(d, n, K)
            others = dup_quo(Q, power, K)
            A = dup_rem(dup_mul(P, K.invert_mod(others, power), K), power, K) if dup_degree(others) > 0 else P
            for k in range(n, 0, -1):
                A, r = dup_div(A, d, K)
                if r:
                    scale = K.one
                    for _ in range(k):
                        scale = K.mul(scale, c)
                    numerator = _expr_of([K.mul(v, scale) for v in r], x, K, tower.to_expr)
                    result = add(result, mul(numerator, pow(g, Integer(-k))))
        return result
    except (ArithmeticError, ValueError, CoercionFailed, PolynomialError, NotImplementedError):
        return None


def _full_apart(numer: Expr, denom: Expr, x: Symbol, transcendental: bool = True) -> Expr:
    """The full decomposition of ``numer/denom`` whose coefficients have parameters or algebraic numbers: over
    ``QQ(a, b, ...)``, the number field of the algebraic numbers, or both together. One transcendental
    number or function of the parameters (:func:`_transcendental`: ``pi``, ``exp(a)``) is a parameter of its
    own (not with ``transcendental`` false, for the decomposition with the new parameter). ``NotImplementedError``
    when a coefficient is none of these (``sqrt(a)``, ``pi`` and ``E`` together)."""
    from sympy_extras.integrals.trager import _algebraic, _algebraic_atoms, _NumberField, _parametric, _powers_of
    powers: list[dict[int, Expr]] = []
    for e in (numer, denom):
        try:
            powers.append(_powers_of(e, x))
        except ValueError:
            raise NotImplementedError('%s is not a polynomial in %s' % (e, x)) from None
    coefficients = [c for p in powers for c in p.values()]
    parameters = sorted({s for c in coefficients for s in c.free_symbols if isinstance(s, Symbol)}, key=str)
    substituted = _new_parameters(coefficients) if transcendental else None
    if substituted is not None:
        # new parameters in place of the transcendental numbers and functions and of the radicals of parameters (in
        # the expanded coefficients, in which they were found)
        pairs, rule, symbols_rule = substituted

        def replaced(c: Expr) -> Expr:
            c = as_expr(c._xreplace_evaluated(rule))
            return as_expr(c._xreplace_evaluated(symbols_rule)) if symbols_rule else c

        top, bottom = [add(*[mul(replaced(c), pow(x, Integer(k))) for k, c in p.items()]) for p in powers]
        return _restored(_full_apart(top, bottom, x, False), pairs)
    if not all(c.is_rational_function(*parameters) for c in coefficients if not _algebraic_atoms([c])):
        raise NotImplementedError('the coefficients of %s are not rational functions of the parameters' % (denom,))
    numbers = _algebraic_atoms(coefficients)
    try:
        if not numbers:
            L = _parametric(parameters)
            return _full_over(L.domain, L.from_expr(numer, x).rep, L.from_expr(denom, x).rep, x, L.expr)
        if parameters:
            return _full_tower(numer, denom, x, parameters, numbers)
        A = _algebraic(_NumberField(numbers))
        return _full_over(A.domain, A.from_expr(numer, x).rep, A.from_expr(denom, x).rep, x, A.expr)
    except (ArithmeticError, ValueError, CoercionFailed, PolynomialError) as error:
        raise NotImplementedError('the full partial fraction decomposition over the coefficients of %s: %s'
                                  % (denom, error)) from None


def _transcendental_parameter(coefficients: list[Expr]) -> Optional[tuple[Dummy, Expr, dict[Basic, Basic]]]:
    """A new parameter ``t`` for the subexpressions of the coefficients
    which are not rational functions of the parameters with algebraic
    coefficients, when they are powers of one transcendental number or
    function ``g`` (:func:`_transcendental`: ``pi``; ``exp(a)`` and
    ``exp(2*a)``, ``t`` and ``t**2``): ``(t, g, rule)``, the rule replacing
    them by the powers of ``t``; ``None`` otherwise. ``g`` is
    transcendental over the rational functions of the other parameters,
    so that the decomposition over them and ``t`` holds at ``t = g``
    (generically in the parameters, as for the others: no polynomial
    relation of theirs vanishes there)."""
    from sympy_extras.integrals.trager import _algebraic_number
    from sympy_extras.core.numbers import Exp1
    from sympy_extras.functions.elementary.exponential import Exp, exp
    parts = {part for c in coefficients for part in _foreign_parts(c)}
    others = sorted((p for p in parts if p.free_symbols or _algebraic_number(p) is None), key=str)
    if not others:
        return None
    t = Dummy('_partfrac_t')
    if len(others) == 1 and _transcendental(others[0]):
        return t, others[0], {others[0]: t}
    if not all(isinstance(p, (Exp, Exp1)) for p in others):
        return None
    # exp(q_i*u) is g**(q_i/s) for g = exp(s*u), s the gcd of the rational numbers q_i
    pairs = [as_expr(p.args[0]).as_coeff_Mul() if isinstance(p, Exp) else (Integer(1), Integer(1)) for p in others]
    base = pairs[0][1]
    quotients: list[Rational] = []
    for q, m in pairs:
        if m != base or not isinstance(q, Rational):
            return None
        quotients.append(q)
    step = Rational(_gcd_of([q.p for q in quotients]), _lcm_of([q.q for q in quotients]))
    g = exp(mul(step, base))
    if not _transcendental(g):
        return None
    rule: dict[Basic, Basic] = {}
    for p, q in zip(others, quotients):
        k = q/step
        if not isinstance(k, Integer):
            return None
        rule[p] = pow(t, k)
    return t, g, rule


def _new_parameters(coefficients: list[Expr]
                    ) -> Optional[tuple[list[tuple[Dummy, Expr]], dict[Basic, Basic], dict[Basic, Basic]]]:
    """New parameters for the subexpressions of the coefficients which are
    not rational functions of the parameters with algebraic coefficients:
    ``(pairs, rule, symbols_rule)``, each pair ``(t, g)`` a new parameter
    ``t`` and what it stands for, ``rule`` replacing the subexpressions
    by powers of the ``t`` and ``symbols_rule`` (applied after it) the
    parameters whose radicals are replaced; ``None`` when they are not
    such. They are:

    * the transcendental numbers and functions of
      :func:`_transcendental_parameter`, several together under
      Schanuel's conjecture (``settings.assume_schanuel``): ``pi``, the
      powers of one exponential of a rational number (``E``,
      ``exp(1/2)``), one logarithm of a rational number, and at most one
      function of the parameters (the powers of one exponential, or one
      logarithm), which is transcendental over the rational functions of
      the parameters with complex coefficients; ``pi`` and ``E`` are then
      algebraically independent over the rational functions of the
      parameters, so that the decomposition over them holds at their
      values, as for the single ones;
    * the radicals ``a**(p/q)`` of a parameter ``a`` found in no other
      such subexpression: ``t = a**(1/n)``, ``n`` the least common multiple
      of the ``q``, and ``a = t**n`` everywhere, the principal roots: the
      decomposition over ``QQ(t)`` is an identity of rational functions
      which holds at ``t = a**(1/n)``, whose ``n``-th power is ``a`` for
      every complex ``a``."""
    from sympy_extras.core.numbers import Exp1, Pi
    from sympy_extras.core.power import Pow
    from sympy_extras.functions.elementary.exponential import Exp, Log, exp
    from sympy_extras.integrals.trager import _algebraic_number
    from sympy_extras.settings import settings
    single = _transcendental_parameter(coefficients)
    if single is not None:
        return [(single[0], single[1])], single[2], {}
    parts = {part for c in coefficients for part in _foreign_parts(c)}
    others = sorted((p for p in parts if p.free_symbols or _algebraic_number(p) is None), key=str)
    if not others:
        return None
    radicals: dict[Symbol, list[Pow]] = {}
    exponentials: dict[Expr, list[tuple[Expr, Rational]]] = {}
    logarithms: list[Expr] = []
    pis: list[Expr] = []
    for p in others:
        if isinstance(p, Pow) and isinstance(p.base, Symbol) and isinstance(p.exp, Rational) and p.exp.q > 1:
            radicals.setdefault(p.base, []).append(p)
        elif isinstance(p, (Exp, Exp1)):
            q, base = as_expr(p.args[0]).as_coeff_Mul() if isinstance(p, Exp) else (Integer(1), Integer(1))
            if not isinstance(q, Rational):
                return None
            exponentials.setdefault(base, []).append((p, q))
        elif isinstance(p, Log) and _transcendental(p):
            logarithms.append(p)
        elif isinstance(p, Pi):
            pis.append(p)
        else:
            return None
    functions = [base for base in exponentials if base.free_symbols] + [g for g in logarithms if g.free_symbols]
    constants = len(pis) + len([base for base in exponentials if not base.free_symbols]) \
        + len([g for g in logarithms if not g.free_symbols])
    if len(functions) > 1 or len(logarithms) > 1 or (constants > 1 and not settings.assume_schanuel):
        return None
    # the radicals of a parameter found in no other subexpression (exp(a) beside sqrt(a) is refused)
    inside = {s for p in others if not (isinstance(p, Pow) and isinstance(p.base, Symbol)) for s in p.free_symbols}
    if any(s in inside for s in radicals):
        return None
    pairs: list[tuple[Dummy, Expr]] = []
    rule: dict[Basic, Basic] = {}
    symbols_rule: dict[Basic, Basic] = {}

    def fresh() -> Dummy:
        # (names of their own: the rings of the decomposition know their generators by name, and two Dummy('t')
        # were one generator, pi and E the same number)
        return Dummy('_partfrac_t%d' % len(pairs))

    for symbol, powers in sorted(radicals.items(), key=lambda item: item[0].name):
        index = _lcm_of([p.exp.q for p in powers if isinstance(p.exp, Rational)])
        t = fresh()
        for power in powers:
            if isinstance(power.exp, Rational):
                rule[power] = pow(t, Integer(power.exp.p*index//power.exp.q))
        symbols_rule[symbol] = pow(t, Integer(index))
        pairs.append((t, pow(symbol, Rational(1, index))))
    for base, members in sorted(exponentials.items(), key=lambda item: str(item[0])):
        step = Rational(_gcd_of([q.p for _, q in members]), _lcm_of([q.q for _, q in members]))
        g = exp(mul(step, base))
        if not _transcendental(g):
            return None
        t = fresh()
        for p, q in members:
            k = q/step
            if not isinstance(k, Integer):
                return None
            rule[p] = pow(t, k)
        pairs.append((t, g))
    for g in pis + logarithms:
        t = fresh()
        rule[g] = t
        pairs.append((t, g))
    return pairs, rule, symbols_rule


def _restored(e: Expr, pairs: list[tuple[Dummy, Expr]]) -> Expr:
    """``e`` with each ``g`` back in place of its parameter ``t`` (the
    ``RootSum`` nodes rebuilt, not evaluated: their sums over the roots
    of rational functions would be summed)."""
    from .rootoftools import RootSum
    back: dict[Basic, Basic] = {t: g for t, g in pairs}
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(RootSum):
        if isinstance(node, RootSum):
            body = as_expr(node.fun.expr._xreplace_evaluated(back))
            rule[node] = RootSum(as_expr(node.expr._xreplace_evaluated(back)), Lambda(node.fun.variables[0], body),
                                 node.variable)
    rule.update(back)
    return as_expr(e._xreplace_evaluated(rule))


def _foreign_parts(e: Expr) -> list[Expr]:
    """The largest subexpressions of the coefficient ``e`` which are not
    built from symbols, rational numbers and algebraic numbers by sums,
    products and integer powers (``pi``, ``exp(a)``, ``sqrt(a)``)."""
    from sympy_extras.core.numbers import ImaginaryUnit
    from sympy_extras.core.power import Pow
    if isinstance(e, (Symbol, Rational, ImaginaryUnit)):
        return []
    if isinstance(e, (Add, Mul)):
        return [part for arg in e.args for part in _foreign_parts(as_expr(arg))]
    if isinstance(e, Pow):
        exponent = e.exp
        if isinstance(exponent, Integer) or (isinstance(exponent, Rational) and not e.base.free_symbols):
            inner = _foreign_parts(e.base)
            return [e] if inner and not isinstance(exponent, Integer) else inner
    return [e]


def _transcendental(e: Expr) -> bool:
    """Whether ``e`` is a number or a function of the parameters known to
    be transcendental over the rational functions of the parameters with
    algebraic coefficients: ``pi``, ``E``, ``exp(r)`` and ``log(r)`` of a
    rational number ``r`` (not 0, not 1 for ``log``; Lindemann and
    Weierstrass), ``exp(u)`` and ``log(u)`` of a rational function ``u``
    of the parameters which is not constant."""
    from sympy_extras.core.numbers import Exp1, Pi
    from sympy_extras.functions.elementary.exponential import Exp, Log
    if isinstance(e, (Pi, Exp1)):
        return True
    if not isinstance(e, (Exp, Log)):
        return False
    u = as_expr(e.args[0])
    if isinstance(u, Rational):
        return u.p != 0 and (isinstance(e, Exp) or u.p > 0 and u != 1)
    return bool(u.free_symbols) and not _foreign_parts(u) and u.is_rational_function() is True


def _parametric_ext_apart(e: Expr, x: Symbol) -> Optional[Expr]:
    """The decomposition of ``e`` whose coefficients have parameters and
    algebraic numbers together (``1/((x**2 + a)*(x - I))``, sympy-extras
    issue 77): the denominator factored over the number field in all the
    symbols, and the numerators from a linear system; generic in the
    parameters. ``None`` when it does not apply."""
    from sympy_extras.integrals.trager import _powers_of
    from sympy_extras.matrices import ExprMatrix
    from sympy_extras.matrices.linalg import linear_solve
    from .numberfieldpolys import ext_factor_list_expr
    parameters = sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    if not parameters:
        return None
    numer, denom = e.as_numer_denom()
    try:
        lead, factors = ext_factor_list_expr(expand(denom), [x] + parameters, [])
        top = _powers_of(expand(numer), x)
        parts = [(g, k, max(_powers_of(g, x))) for g, k in factors if g.has(x)]
        for g, k in factors:
            if not g.has(x):
                lead = mul(lead, pow(g, Integer(k)))
        size = sum(k*d for _, k, d in parts)
        if size == 0:
            return None
        whole = mul(*[pow(g, Integer(k)) for g, k, _ in parts])
        # the unknowns: the quotient, and for each power of a factor a numerator of lower degree
        extra = max(max(top, default=0) - size + 1, 0)
        columns: list[Expr] = [mul(pow(x, Integer(i)), whole) for i in range(extra)]
        places: list[tuple[int, int, int]] = []
        for index, (g, k, d) in enumerate(parts):
            others = mul(*[pow(h, Integer(m)) for j, (h, m, _) in enumerate(parts) if j != index])
            for power in range(1, k + 1):
                for i in range(d):
                    columns.append(mul(pow(x, Integer(i)), others, pow(g, Integer(k - power))))
                    places.append((index, power, i))
        rows = size + extra
        zero: Expr = Integer(0)
        entries = [_powers_of(expand(c), x) for c in columns]
        A = ExprMatrix.from_rows([[c.get(i, zero) for c in entries] for i in range(rows)])
        solved = linear_solve(A, ExprMatrix.column([top.get(i, zero) for i in range(rows)]))
    except (CoercionFailed, PolynomialError, NotImplementedError, ValueError):
        return None
    if solved is None or not solved.is_unique:
        return None
    values = [solved.particular[i, 0] for i in range(len(columns))]
    result = add(*[mul(values[i], pow(x, Integer(i))) for i in range(extra)])
    numerators: dict[tuple[int, int], Expr] = {}
    for value, (index, power, i) in zip(values[extra:], places):
        numerators[index, power] = add(numerators.get((index, power), zero), mul(value, pow(x, Integer(i))))
    for (index, power), numerator in numerators.items():
        if numerator == zero:
            continue
        g, _, _ = parts[index]
        result = add(result, mul(numerator, pow(g, Integer(-power))))
    return mul(pow(lead, Integer(-1)), result) if lead == Integer(1) or not isinstance(result, Add) else \
        add(*[mul(pow(lead, Integer(-1)), to_expr(t)) for t in result.args])


def _ext_apart(e: Expr, x: Optional[ExprLike], atoms: list[Expr]) -> Optional[Expr]:
    """The decomposition over the number field of ``atoms`` and of the
    algebraic coefficients
    (:func:`~sympy_extras.polys.numberfieldpolys.ext_apart`); ``None`` when
    there is no algebraic number, a coefficient is not one, or ``x`` is
    not given and ``e`` has several symbols."""
    from .numberfieldpolys import ext_apart
    if x is not None:
        variable = to_expr(x)
    else:
        symbols = sorted(e.free_symbols, key=str)
        if len(symbols) != 1:
            return None
        variable = symbols[0]
    try:
        return ext_apart(e, variable, atoms)
    except (CoercionFailed, PolynomialError):
        return None


def _with_cases(e: Expr, generic: Expr, x: Optional[ExprLike], full: bool, extension: Extension,
                gaussian: bool) -> Expr:
    """The generic decomposition ``generic`` of ``e`` with a case for each
    isolated value of the parameters where it is undefined, or where the
    polynomial of one of its ``RootSum`` loses its degree (the sum over
    its roots is defined there and misses the roots gone to infinity:
    ``1/(a*x**2 + I)`` is ``I*RootSum(_a**2*a + I, ...)/2``, whose sum over
    the roots of the constant ``I`` at ``a = 0`` is 0 and not ``-I``);
    the decomposition at a value with the cases of the parameters left.
    Elsewhere the generic form is the decomposition: it is an identity of
    rational functions in the parameters, whose value at a point where its
    denominators do not vanish is the value of ``e`` there."""
    from sympy_extras._special_values import Point, replaced_at_point, with_special_values
    from sympy_extras.assumptions.ask import Assumptions
    from sympy_extras.core.numbers import nan, oo, zoo
    from .rootoftools import RootSum, polynomial_coefficients
    variable = to_expr(x) if x is not None else None
    parameters = sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s != variable),
                        key=lambda s: s.name)
    if variable is None or not parameters:
        return generic

    def at(point: Point) -> Optional[Expr]:
        g = replaced_at_point(e, point)
        if g.has(nan, zoo, oo):
            return None
        return g

    def compute(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        g = at(point)
        if g is None:
            return None
        try:
            return apart(g, x, full, extension, gaussian, cases=True)
        except (ArithmeticError, ValueError, CoercionFailed, PolynomialError, NotImplementedError):
            return None

    def degenerate(branch: Expr) -> list[Expr]:
        found: list[Expr] = []
        for node in branch.atoms(RootSum):
            if isinstance(node, RootSum):
                numerator, _ = cancel(node.expr).as_numer_denom()
                coefficients = polynomial_coefficients(numerator, node.variable)
                if coefficients and coefficients[0].free_symbols:
                    found.extend(_radical_zeros(coefficients[0]) if _radicals_of_parameters(coefficients[0]) else
                                 [coefficients[0]])
        # the zeros of the denominators with radicals of the parameter, those at which a**(1/n) is not real as well
        # (sqrt(a) - I vanishes at a = -1, which special_points does not find)
        for term in Add.make_args(branch):
            for factor_ in Mul.make_args(as_expr(term).as_numer_denom()[1]):
                if _radicals_of_parameters(factor_):
                    found.extend(zero for zero in _radical_zeros(factor_) if zero not in found)
        return found

    if len(parameters) > 1 and _radicals_of_parameters(generic):
        # (the zeros of sqrt(a) - b, or of sqrt(a) - I*b at a = -b**2 for b >= 0 only, are not found: the generic
        # form of 1/((x - sqrt(a))*(x - b)) had no case at b = sqrt(a))
        raise NotImplementedError('the cases of the decomposition %s with radicals of parameters beside other '
                                  'parameters' % (generic,))

    return with_special_values(generic, parameters, None, compute, lambda point: at(point) is not None,
                               degenerate=degenerate)


def _radicals_of_parameters(e: Expr) -> list[Expr]:
    """The radicals ``b**(p/q)`` in ``e`` whose base ``b`` has symbols
    (``sqrt(a)``, ``(a + 1)**(1/3)``)."""
    from sympy_extras.core.power import Pow
    return sorted((p for p in e.atoms(Pow) if isinstance(p, Pow) and isinstance(p.exp, Rational) and p.exp.q > 1
                   and p.base.free_symbols), key=str)


def _radical_zeros(e: Expr) -> list[Expr]:
    """For ``e`` with radicals of its only parameter ``a``
    (:func:`_radicals_of_parameters`), the polynomials ``a - v`` of the
    real values ``v`` at which ``e`` vanishes, the roots being principal:
    with ``t_i`` for the root of index ``n_i`` of each base ``b_i``, the
    real roots of the numerator of ``e`` in the ``t_i`` with the ``t_i``
    eliminated by the resultants with ``t_i**n_i - b_i`` (the product of
    its values at all the roots), those at which ``e`` itself vanishes;
    ``sqrt(a) - I`` vanishes at ``a = -1``, which
    :func:`~sympy_extras._special_values.special_points` does not find."""
    from sympy_extras._special_values import special_points, undefined_at
    from sympy_extras.core.power import Pow
    from .polytools import resultant
    symbols = [s for s in e.free_symbols if isinstance(s, Symbol)]
    radicals = _radicals_of_parameters(e)
    if len(symbols) != 1 or not radicals:
        return []
    [symbol] = symbols
    indices: dict[Expr, int] = {}
    for p in radicals:
        if isinstance(p, Pow) and isinstance(p.exp, Rational):
            indices[p.base] = _lcm_of([indices.get(p.base, 1), p.exp.q])
    roots = {base: Dummy('_partfrac_root%d_of_%s' % (k, symbol.name)) for k, base in enumerate(sorted(indices, key=str))}
    rule: dict[Basic, Basic] = {}
    for p in radicals:
        if isinstance(p, Pow) and isinstance(p.exp, Rational):
            n = indices[p.base]
            rule[p] = pow(roots[p.base], Integer(p.exp.p*n//p.exp.q))
    numerator = cancel(as_expr(e._xreplace_evaluated(rule))).as_numer_denom()[0]
    if _radicals_of_parameters(numerator) or not numerator.is_polynomial(symbol, *roots.values()):
        return []
    norm = numerator
    for base, t in roots.items():
        norm = resultant(norm, pow(t, Integer(indices[base])) - base, t)
    zeros: list[Expr] = []
    for point in special_points(1/norm, [symbol]):
        value = point[symbol]
        if undefined_at(1/e, {symbol: value}):
            zeros.append(symbol - value)
    return zeros


# PORTED FROM SYMPY: sympy/polys/partfrac.py:apart
def _monic_denominators(term: Expr, x: Symbol) -> Expr:
    """``term`` with the bases of its denominator, polynomials in ``x``,
    made monic and their leading coefficients moved to the numerator: the
    rational numbers of floats have large denominators, which were left in
    the floats of the result (``-6.9e15*(x - 1)/(1.8e16*x**2 + 5.4e15)``)."""
    from sympy_extras.core.power import Pow
    numerator, denominator = term.as_numer_denom()
    if not denominator.has(x):
        return term
    scale: Expr = Integer(1)
    bases: list[Expr] = []
    for factor_ in Mul.make_args(denominator):
        base, exponent = (factor_.base, factor_.exp) if isinstance(factor_, Pow) else (factor_, Integer(1))
        if not base.has(x) or not isinstance(exponent, Integer) or not base.is_polynomial(x):
            scale = scale*factor_
            continue
        lc = Poly(base, x).LC()
        scale = scale*pow(lc, exponent)
        bases.append(pow(expand(base/lc), exponent))
    return mul(numerator/scale, *[pow(b, Integer(-1)) for b in bases])


@evaluating
def apart(f: ExprLike, x: Optional[ExprLike] = None, full: bool = False, extension: Extension = None,
          gaussian: bool = False, cases: bool = False) -> Expr:
    """The partial fraction decomposition of ``f`` in ``x`` (the only
    generator when ``x`` is not given); over the number field of
    ``extension`` and of the algebraic coefficients when there are some.

    The decomposition is the generic one for the values of the parameters
    (the other symbols) in general position, as SymPy's and Mathematica's:
    ``apart(1/((x - a)*(x - 1)), x)`` divides by ``a - 1``, and
    ``apart(1/(x**2 + a), x, full=True)`` by ``a``, where two roots of
    the denominator meet. With ``cases=True`` the isolated values of
    the parameters where the generic form is undefined, or where the
    denominator of a ``RootSum`` loses its degree (the leading
    coefficient of the denominator vanishes), get cases of their own
    before it, each the decomposition of ``f`` at the value (with the
    cases of the parameters left):

    >>> from sympy_extras.core import Symbol
    >>> x, a = Symbol('x'), Symbol('a')
    >>> apart(1/((x - a)*(x - 1)), x, cases=True)
    Piecewise(((x - 1)**(-2), Eq(a, 1)), (-1/((a - 1)*(x - 1)) + 1/((-a + x)*(a - 1)), True))
    >>> apart(1/(x**2 + a), x, full=True, cases=True)
    Piecewise((x**(-2), Eq(a, 0)), (-RootSum(_a**2 + a, Lambda(_a, _a/(-_a + x)))/(2*a), True))

    The values are those of
    :func:`~sympy_extras._special_values.with_special_values`: real,
    and for a parameter not known to be real the exact complex roots of
    linear and quadratic factors (``a = -I`` and ``a = I`` for ``1/((x -
    I*a)*(x + 1))``; docs/conventions.md, "Complex isolated values of the
    parameters"), within its budget (docs/conventions.md, "Cases of
    apart"). With radicals of one parameter (``full=True``) the
    real values where a denominator vanishes are found through the norm
    over the radicals, so that those where the principal root is not
    real count too (``sqrt(a) = I`` at ``a = -1``); with radicals of a
    parameter beside other parameters ``cases=True`` raises
    ``NotImplementedError`` (the case ``b = sqrt(a)`` of
    ``1/((x - sqrt(a))*(x - b))`` is not a point of the parameters which
    the special values find):

    >>> from sympy_extras.core import I, sqrt
    >>> apart(1/((x - sqrt(a))*(x - I)), x, full=True, cases=True).args[0]
    ((x - I)**(-2), Eq(a, -1))

    A float is the rational number it stores (as the matrices and
    ``solve`` take it): the decomposition is the exact one of these
    rational numbers, its numbers written back as floats of the largest
    precision of the input. ``(0.5*x + 1)/(x**2 + 3.0*x + 2.0)`` is
    ``0.5/(x + 1.0)`` (sympy/sympy#11795, where SymPy raised or worked
    over a field of floats); a denominator which is irreducible over the
    rationals, as the one of floats rounded from real roots usually is,
    stays whole (the numerical factorisation over the reals is not done:
    docs/conventions.md, "Floats in apart").
    """
    e = to_expr(f)
    if not e.args:
        return e
    if cases:
        return _with_cases(e, apart(e, x, full, extension, gaussian), x, full, extension, gaussian)
    floats = [atom for atom in e.atoms(Float) if isinstance(atom, Float)]
    if floats:
        digits = max(atom.dps for atom in floats)
        rule: dict[Basic, Basic] = {atom: number_from_fraction(atom.as_fraction()) for atom in floats}
        exact = apart(e.xreplace(rule), x, full, extension, gaussian)
        variable = to_expr(x) if x is not None else None
        if isinstance(variable, Symbol):
            exact = add(*[_monic_denominators(term, variable) for term in Add.make_args(exact)])
        return exact.evalf(digits)
    if e.is_commutative is False:
        raise NotImplementedError('apart of noncommutative expressions is not ported yet')
    atoms = _extension_option(extension, gaussian)
    if atoms is not None and not full:
        found = _ext_apart(e, x, atoms)
        if found is not None:
            return found
    numer, denom = e.as_numer_denom()
    gens = (to_expr(x),) if x is not None else _common_gens(numer, denom)
    if full:
        variable = to_expr(x) if x is not None else None
        if variable is None:
            symbols = [s for s in e.free_symbols if isinstance(s, Symbol)]
            if len(symbols) != 1:
                raise NotImplementedError('the full partial fraction decomposition in several variables')
            variable = symbols[0]
        if not isinstance(variable, Symbol):
            raise NotImplementedError('the full partial fraction decomposition in %s' % (variable,))
        try:
            top, bottom = Poly(numer, variable), Poly(denom, variable)
            if top.is_ex or bottom.is_ex:
                # (before the cancellation over EX, which took minutes)
                raise CoercionFailed('algebraic coefficients: over their number field')
            common, P, Q = top.cancel(bottom)
            if Q.is_ex:
                raise CoercionFailed('algebraic coefficients: over their number field')
        except (CoercionFailed, PolynomialError):
            return _full_apart(numer, denom, variable)
        polynomial, P = P.div(Q)
        dense_P, dense_Q = _dense_qq(P), _dense_qq(Q)
        if dense_P is None or dense_Q is None:
            return _full_apart(numer, denom, variable)
        if dup_degree(dense_Q) <= 1:
            return mul(common, add(polynomial.as_expr(), mul(P.as_expr(), pow(Q.as_expr(), Integer(-1)))))
        return mul(common, add(polynomial.as_expr(), full_decomposition(dense_P, dense_Q, variable, QQ, QQ.to_expr)))
    if x is None and any(g.is_number for g in gens):
        found = _ext_apart(e, x, [])
        if found is None:
            raise CoercionFailed('algebraic coefficients with parameters are not ported yet')
        return found
    if len(gens) > 1:
        cancelled = cancel(e)
        if cancelled != e:
            return apart(cancelled, x, full)
        raise NotImplementedError('multivariate partial fraction decomposition')
    try:
        top, bottom = Poly(numer, *gens), Poly(denom, *gens)
        if top.is_ex or bottom.is_ex:
            # (before the cancellation over EX, which took minutes)
            raise CoercionFailed('the coefficients of %s are in EX' % (bottom,))
        common, P, Q = top.cancel(bottom)
        if Q.is_ex:
            # algebraic coefficients (sqrt(2)): over their number field
            raise CoercionFailed('the coefficients of %s are in EX' % (Q,))
    except CoercionFailed:
        found = _ext_apart(e, x, [])
        if found is None and isinstance(gens[0], Symbol):
            found = _parametric_ext_apart(e, gens[0])
            if found is None:
                # (the algebraic numbers in the numerator only; the linear system not solved)
                found = _tower_apart(e, gens[0])
        if found is None:
            raise
        return found
    polynomial, P = P.div(Q)
    if Q.degree() <= 1:
        partial = mul(P.as_expr(), pow(Q.as_expr(), Integer(-1)))
    else:
        partial = _undetermined_coefficients(P, Q)
    terms = add(*[factor(t) for t in (partial.args if isinstance(partial, Add) else (partial,))])
    return mul(common, add(polynomial.as_expr(), terms))
