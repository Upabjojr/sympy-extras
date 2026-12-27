r"""Linear recurrences with polynomial coefficients: polynomial,
hypergeometric and d'Alembertian solutions.

A linear recurrence of order `d`,

.. math:: p_d(n)\, y(n + d) + \cdots + p_1(n)\, y(n + 1) + p_0(n)\, y(n) = f(n),

with polynomial coefficients `p_i` is written here as the list of its
coefficients ``[p_0, ..., p_d]``. SymPy's ``rsolve`` finds the polynomial,
rational and hypergeometric solutions (Petkovšek's ``Hyper``) but no other:
for `y(n + 1) = (n + 1)\, y(n) + 1` it returns nothing, and for
`(n + 2)\, y(n + 2) = (2n + 3)\, y(n + 1) - (n + 1)\, y(n)` it returns the
constants and misses the harmonic numbers. This module adds the
*d'Alembertian* solutions of Abramov and Petkovšek [1]_: the nested
indefinite sums of hypergeometric terms,

.. math:: y(n) = h_1(n) \sum_{k_1 < n} h_2(k_1) \sum_{k_2 < k_1} h_3(k_2) \cdots,

which are exactly the solutions of the operators that factor into first
order factors over the rational functions. They include `n!`, the
harmonic numbers, the derangement numbers `n! \sum (-1)^k / k!` and the
solutions of every recurrence with constant coefficients.

The algorithms
==============

* :func:`rsolve_polynomial`: the degree of a polynomial solution is
  bounded by the nonnegative integer roots of the first nonzero of the
  polynomials `b_k(e)` in the expansion
  `L[n^e] = \sum_k b_k(e)\, n^{D + e - k}` (`D` the largest degree of the
  coefficients); the coefficients of the solution are then found by
  linear algebra.
* :func:`rsolve_hypergeometric`, Petkovšek's algorithm [2]_: a
  hypergeometric solution has `y(n + 1)/y(n) = z\, a(n)\, c(n + 1) /
  (b(n)\, c(n))` with `a, b, c` monic, `\gcd(a(n), b(n + h)) = 1` for every
  nonnegative integer `h` (the Gosper–Petkovšek form, :func:`gosper_form`),
  and then `a` divides `p_0(n)`, `b` divides `p_d(n - d + 1)`, `z` is a
  root of the polynomial made of the leading coefficients of
  `P_i = p_i(n) \prod_{j < i} a(n + j) \prod_{i \le j < d} b(n + j)`, and
  `c` is a polynomial solution of `\sum_i z^i P_i(n)\, c(n + i) = 0`. The
  terms found are grouped into similarity classes (two hypergeometric
  terms are similar when their quotient is a rational function: the
  quotient of their ratios is `q(n + 1)/q(n)` for a polynomial `q`, a
  polynomial solution of a first order recurrence) so that the result is
  a basis.
* :func:`rsolve_dalembertian`, [1]_: a hypergeometric solution `h` with
  ratio `r` gives `L = \tilde L \circ (N - r)`, and with `y = h \sum z`
  the equation becomes `\tilde L' z = 0` of order `d - 1`, whose
  d'Alembertian solutions are found recursively; the solutions of `L` are
  `h` and the `h \sum_{k < n} z(k)`. Every d'Alembertian solution is
  found, whichever `h` is chosen.
* :func:`rsolve_linear`: the equation written with `y(n + i)`, the
  d'Alembertian solutions as a general solution with constants
  `C_0, C_1, \ldots`, a particular solution when the right-hand side is a
  sum of hypergeometric terms (each term `f_j` has an annihilator
  `N - f_j(n + 1)/f_j(n)`, the operator `(N - \rho_j) \circ L` has a
  d'Alembertian solution `u` with `L u = \kappa f_j`, `\kappa` a constant
  found by evaluating at one point), and initial values. With parameters,
  the isolated values at which the solution is undefined or no longer
  general get ``Piecewise`` cases, the recurrence solved again there.

  The equation holds for every ``n >= 0`` as it is written. When the
  least shift of ``y`` in it is above ``y(n)`` (``y(n + 1) = 1``,
  ``(n + 3)\, y(n + 1) = 0``) it says nothing about the first values
  ``y(0), ..., y(m - 1)``: they are free, a constant each or their initial
  value, cases ``Eq(n, k)`` of their own; the equation is not shifted down
  to ``y(n)``, which would make it hold at ``n = -m, ..., -1`` as well.
  ``y(n + 1) = 1`` with ``y(0) = 5`` is ``Piecewise((5, Eq(n, 0)), (1,
  True))``. A negative least shift (``y(n - 1)``) moves the index up: the
  equation holds from its first instance with no negative argument.

The solutions are exact expressions in ``RisingFactorial``, ``factorial``,
``Product`` (for the irreducible factors of degree two and more),
``Sum`` and powers `z^n`; they satisfy the recurrence for every `n \ge
0` unless a factor of the products vanishes at a nonnegative integer, in
which case the products and sums start after it, and the solutions of
:func:`rsolve_hypergeometric` and :func:`rsolve_dalembertian` satisfy it
from there on only: a value before that index, even a finite one (``0``
from a factor ``1/factorial(n - 1)`` at ``n = 0``), is no value of the
solution (:func:`rsolve_linear` gives the first values by the recurrence).
Every solution is checked by substitution at several integers before it
is returned.

The implementation
==================

The module is written on the core (:mod:`sympy_extras.core`, the native
functions, sums and products) and on the typed polynomial layer, and does
not import SymPy. The coefficients are dense polynomials in `n` over a
field: ``QQ``, the rational functions ``QQ(a, b, ...)`` of the parameters
of the recurrence (:class:`~sympy_extras.polys.domains.sparsefractionfield.
SparseFractionField`) or a number field ``QQ(alpha)`` when they contain a
radical. A root `z` outside that field (``(1 + sqrt(5))/2`` for the
Fibonacci numbers, ``sqrt(a)`` for `y(n + 2) = a\, y(n)`) is adjoined: an
:class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField` over
``QQ``, a simple algebraic extension of the field otherwise. The
d'Alembertian reduction needs factorisations over the field of the
hypergeometric solution it reduces with: over ``QQ``, ``QQ(a, ...)`` and
the number fields over ``QQ``, not over an extension of an extension (a
solution which needs that is not found). The roots of the irreducible
factors of degree two are written with a square root, those of higher
degree as SymPy's ``roots`` (ported) writes them; the roots it does not
find (``CRootOf`` in SymPy) are left out. The closed forms of the sums in
the solutions come from the ported summation (``Sum.doit``) within the
time limit of the settings (``settings.timeout``). A sum which stays has
the factors multiplying it inside when its terms have a denominator
depending on a parameter, the quotients of rising factorials cancelled
(``RisingFactorial(a, n)*Sum(f(k)/RisingFactorial(a + 1, k), ...)`` is
``Sum(a*f(k)*RisingFactorial(a + k + 1, n - k - 1), ...)``): the solution
is then right at the values of the parameters at which a term of the sum
would vanish, the negative integers ``a`` here, an infinite family which
cases cannot list.

References
==========

.. [1] S. A. Abramov, M. Petkovšek, D'Alembertian solutions of linear
   differential and difference equations, ISSAC '94, 169–174.
.. [2] M. Petkovšek, Hypergeometric solutions of linear recurrences with
   polynomial coefficients, Journal of Symbolic Computation 14 (1992)
   243–264.
.. [3] M. Petkovšek, H. S. Wilf, D. Zeilberger, A = B, A K Peters (1996),
   chapters 5 and 8.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from fractions import Fraction
from typing import Callable, Final, Generic, Optional, Sequence, TypeVar, Union

import mpmath

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, diff, expand
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, I, Integer, NaN, Rational
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Factorial, RisingFactorial, factorial, rf
from sympy_extras.functions.elementary.piecewise import PairLike, Piecewise
from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, UpperGamma
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.functions.special.zeta_functions import LerchPhi, PolyLog, Zeta
from sympy_extras.polys import densearith, densebasic, densetools, euclidtools
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings
from sympy_extras.simplify.gammasimp import gammasimp
from sympy_extras.simplify.radsimp import denom, numer
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.solvers._names import Aside
from sympy_extras.solvers.qrecurr import QForm

__all__ = ['rsolve_polynomial', 'rsolve_hypergeometric', 'rsolve_dalembertian', 'rsolve_linear',
           'gosper_form', 'is_recurrence_solution']

T = TypeVar('T')
U = TypeVar('U')

#: the names of the summation indices, by depth of the nested sums
_INDEX_NAMES = ('k', 'j', 'i', 'l', 'm')
#: a solution with the first index from which it is defined
_Solution = tuple[Expr, int]
#: the coefficients of a recurrence as given
Coefficients = Sequence[Union[Expr, int]]

ZERO = Integer(0)
ONE = Integer(1)
#: the most isolated values of the parameters given cases of their own in
#: the solution of one recurrence (each characteristic root may meet each
#: other and the ratios of the right-hand side)
_MAX_POINTS = 12
#: the indices past the initial values at which the recurrence is run at a
#: point of its parameters, to find initial values which contradict it there
_QUICK_RUN = 8
#: the variable of the polynomials handed to the native factorisation and roots
_X = Symbol('_rx')
#: the largest shift of the variable of a product looked for when the
#: quotients of products in the terms of a sum are cancelled
_MAX_SHIFT = 4


# ---------------------------------------------------------------------------
# dense polynomials in n over a field

def _coeff(f: list[T], j: int, K: Domain[T]) -> T:
    """The coefficient of ``n**j``."""
    i = len(f) - 1 - j
    return f[i] if 0 <= i < len(f) else K.zero


def _shift(f: list[T], h: int, K: Domain[T]) -> list[T]:
    """``f(n + h)``."""
    return f if h == 0 or not f else densetools.dup_shift(f, K.from_int(h), K)


def _products(p: list[T], lo: int, hi: int, K: Domain[T]) -> list[T]:
    """``prod_{j = lo}^{hi - 1} p(n + j)``."""
    result = densebasic.dup_one(K)
    for j in range(lo, hi):
        result = densearith.dup_mul(result, _shift(p, j, K), K)
    return result


def _cancelled(num: list[T], den: list[T], K: Domain[T]) -> tuple[list[T], list[T]]:
    """The rational function ``num/den`` in lowest terms, ``den`` monic."""
    if not num:
        return [], densebasic.dup_one(K)
    g = euclidtools.dup_gcd(num, den, K)
    num, den = densearith.dup_quo(num, g, K), densearith.dup_quo(den, g, K)
    lead = densebasic.dup_LC(den, K)
    return densearith.dup_quo_ground(num, lead, K), densetools.dup_monic(den, K)


def _binomial_polynomial(j: int, K: Domain[T]) -> list[T]:
    """``binomial(e, j)`` as a polynomial in ``e``."""
    result = densebasic.dup_one(K)
    for i in range(j):
        factor = [K.one, K.neg(K.from_int(i))] if i else [K.one, K.zero]
        result = densearith.dup_quo_ground(densearith.dup_mul(result, factor, K), K.from_int(i + 1), K)
    return result


# ---------------------------------------------------------------------------
# the fields of coefficients

class _ExtensionDomain(Domain[list[T]], Generic[T]):
    """The field ``K[t]/(m(t))`` for a monic irreducible ``m`` over the
    field ``K``: elements are dense polynomials in ``t`` over ``K`` of
    degree below that of ``m``; ``alpha_expr`` is the expression of the
    root ``t`` stands for."""

    is_field = True
    characteristic = 0

    def __init__(self, base: Domain[T], minpoly: list[T], alpha_expr: Expr) -> None:
        self.base: Final[Domain[T]] = base
        self.minpoly: Final[list[T]] = densetools.dup_monic(minpoly, base)
        self.degree: Final[int] = densebasic.dup_degree(minpoly)
        self.alpha_expr: Final[Expr] = alpha_expr
        self.name = '%s<%s>' % (base.name, alpha_expr)

    @property
    def zero(self) -> list[T]:
        return []

    @property
    def one(self) -> list[T]:
        return [self.base.one]

    @property
    def alpha(self) -> list[T]:
        return self._reduce([self.base.one, self.base.zero])

    def lift(self, c: T) -> list[T]:
        """An element of the base field as an element of the extension."""
        return [] if self.base.is_zero(c) else [c]

    def _reduce(self, a: list[T]) -> list[T]:
        a = densebasic.dup_strip(a, self.base)
        if densebasic.dup_degree(a) < self.degree:
            return a
        return densearith.dup_rem(a, self.minpoly, self.base)

    def is_zero(self, a: list[T]) -> bool:
        return not a

    def is_one(self, a: list[T]) -> bool:
        return len(a) == 1 and self.base.is_one(a[0])

    def add(self, a: list[T], b: list[T]) -> list[T]:
        return densearith.dup_add(a, b, self.base)

    def sub(self, a: list[T], b: list[T]) -> list[T]:
        return densearith.dup_sub(a, b, self.base)

    def neg(self, a: list[T]) -> list[T]:
        return densearith.dup_neg(a, self.base)

    def mul(self, a: list[T], b: list[T]) -> list[T]:
        return self._reduce(densearith.dup_mul(a, b, self.base))

    def invert(self, a: list[T]) -> list[T]:
        if not a:
            raise ZeroDivisionError('0 has no inverse')
        return euclidtools.dup_invert(a, self.minpoly, self.base)

    def exquo(self, a: list[T], b: list[T]) -> list[T]:
        return self.mul(a, self.invert(b))

    def quo(self, a: list[T], b: list[T]) -> list[T]:
        return self.exquo(a, b)

    def rem(self, a: list[T], b: list[T]) -> list[T]:
        if not b:
            raise ZeroDivisionError('division by zero in %s' % self.name)
        return []

    def gcd(self, a: list[T], b: list[T]) -> list[T]:
        return [] if not a and not b else self.one

    def lcm(self, a: list[T], b: list[T]) -> list[T]:
        return [] if not a or not b else self.one

    def gcdex(self, a: list[T], b: list[T]) -> tuple[list[T], list[T], list[T]]:
        if a:
            return self.invert(a), [], self.one
        if b:
            return [], self.invert(b), self.one
        return [], [], []

    def canonical_unit(self, a: list[T]) -> list[T]:
        return self.one if not a else self.invert(a)

    def from_int(self, n: int) -> list[T]:
        return self.lift(self.base.from_int(n))

    def convert(self, a: U, K: Domain[U]) -> list[T]:
        return self.from_expr(K.to_expr(a))

    def to_expr(self, a: list[T]) -> Expr:
        top = len(a) - 1
        return add(*[mul(self.base.to_expr(c), pow(self.alpha_expr, Integer(top - i)))
                     for i, c in enumerate(a) if not self.base.is_zero(c)])

    def from_expr(self, e: Expr) -> list[T]:
        """An expression made of ``alpha_expr`` and elements of the base
        field by sums, products and integer powers."""
        if e == self.alpha_expr:
            return self.alpha
        if isinstance(e, Add):
            total = self.zero
            for a in e.args:
                total = self.add(total, self.from_expr(a))
            return total
        if e.has(self.alpha_expr):
            if isinstance(e, Pow) and isinstance(e.exp, Integer):
                base = self.from_expr(e.base)
                k = e.exp.p
                return self.pow(base, k) if k >= 0 else self.pow(self.invert(base), -k)
            product = self.one
            for factor in Mul.make_args(e):
                if factor == e:
                    raise ValueError('%s is not an element of %s' % (e, self.name))
                product = self.mul(product, self.from_expr(factor))
            return product
        return self.lift(self.base.from_expr(e))

    def to_str(self, a: list[T]) -> str:
        return str(self.to_expr(a))

    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)


class _Field(ABC, Generic[T]):
    """A field of coefficients ``K`` with the operations the solvers need
    beyond the arithmetic: the rational polynomials whose common integer
    roots are those of a polynomial, the factorisation into monic
    irreducible factors, and the adjunction of a root. ``restore`` maps
    the names given to the parameters inside the field back to the
    symbols of the problem."""

    def __init__(self, K: Domain[T], restore: dict[Expr, Expr]) -> None:
        self.K: Final[Domain[T]] = K
        self.restore: Final[dict[Expr, Expr]] = restore

    def to_expr(self, a: T) -> Expr:
        return self.K.to_expr(a)

    def from_expr(self, e: Expr) -> T:
        return self.K.from_expr(e)

    def embed(self, c: T) -> list[T]:
        """An element as an element of the extensions of the field."""
        return [] if self.K.is_zero(c) else [c]

    @abstractmethod
    def components(self, f: list[T]) -> list[list[Fraction]]:
        """Rational polynomials whose common integer roots are the integer
        roots of ``f``."""

    def factor_dense(self, f: list[T]) -> list[tuple[list[T], int]]:
        """The irreducible factors of ``f`` (of positive degree), with their
        multiplicities; ``NotImplementedError`` where there is no
        factorisation."""
        _, factors = self.K.factor_dense(f)
        return factors

    def factor(self, f: list[T]) -> list[tuple[list[T], int]]:
        """The monic irreducible factors of ``f`` with their multiplicities."""
        if densebasic.dup_degree(f) <= 0:
            return []
        return [(densetools.dup_monic(g, self.K), m) for g, m in self.factor_dense(f)
                if densebasic.dup_degree(g) > 0]

    def extend(self, f: list[T], root: Expr) -> _Field[list[T]]:
        """The field with ``root``, a root of the monic irreducible ``f``,
        adjoined."""
        return _ExtensionField(self, f, root)

    def expression(self, f: list[T], x: Expr) -> Expr:
        """The polynomial as an expression in ``x``."""
        top = len(f) - 1
        return add(*[mul(self.to_expr(c), pow(x, Integer(top - i))) for i, c in enumerate(f) if not self.K.is_zero(c)])

    def dense(self, e: Expr, x: Symbol) -> list[T]:
        """A polynomial expression in ``x`` as a dense polynomial;
        ``ValueError`` when it is not one over the field."""
        K = self.K
        terms: dict[int, T] = {}
        for term in Add.make_args(expand(e)):
            if term == ZERO:
                continue
            coefficient, dependent = term.as_independent(x)
            if dependent == ONE:
                j = 0
            elif dependent == x:
                j = 1
            elif isinstance(dependent, Pow) and dependent.base == x and isinstance(dependent.exp, Integer) \
                    and dependent.exp.p > 0:
                j = dependent.exp.p
            else:
                raise ValueError('%s is not a polynomial in %s' % (e, x))
            terms[j] = K.add(terms.get(j, K.zero), self.from_expr(coefficient))
        return densebasic.dup_from_dict({j: c for j, c in terms.items() if not K.is_zero(c)}, K)

    def rational(self, e: Expr, x: Symbol) -> tuple[list[T], list[T]]:
        """A rational function of ``x`` as a numerator and a monic
        denominator in lowest terms."""
        numerator, denominator = together(e).as_numer_denom()
        num, den = self.dense(numerator, x), self.dense(denominator, x)
        if not den:
            raise ValueError('%s has a zero denominator' % (e,))
        return _cancelled(num, den, self.K)


class _RationalField(_Field[Fraction]):
    def __init__(self) -> None:
        super().__init__(QQ, {})

    def components(self, f: list[Fraction]) -> list[list[Fraction]]:
        return [f]

    def factor_dense(self, f: list[Fraction]) -> list[tuple[list[Fraction], int]]:
        # through Poly: SymPy's order of the factors
        return _native_factors(self, f)

    def extend(self, f: list[Fraction], root: Expr) -> _Field[list[Fraction]]:
        return _NumberField(AlgebraicField(densetools.dup_monic(f, QQ), root))


class _NumberField(_Field[list[Fraction]]):
    def __init__(self, K: AlgebraicField) -> None:
        super().__init__(K, {})
        self.algebraic: Final[AlgebraicField] = K

    def components(self, f: list[list[Fraction]]) -> list[list[Fraction]]:
        m = self.algebraic.degree
        columns: list[list[Fraction]] = [[] for _ in range(m)]
        for c in f:
            padded = [Fraction(0)]*(m - len(c)) + list(c)
            for j in range(m):
                columns[j].append(padded[j])
        return [densebasic.dup_strip(column, QQ) for column in columns]


class _ParametricField(_Field[SparseFracElement[Fraction]]):
    """``QQ(a, b, ...)``: the parameters renamed (the ring maps symbols by
    name)."""

    def __init__(self, names: list[str], restore: dict[Expr, Expr]) -> None:
        field = SparseFractionField(RationalPolynomialRing(names))
        super().__init__(field, restore)
        self.field: Final[SparseFractionField[Fraction]] = field

    def components(self, f: list[SparseFracElement[Fraction]]) -> list[list[Fraction]]:
        ring = self.field.ring
        common = ring.one
        for c in f:
            common = ring.lcm(common, c.denom)
        top = len(f) - 1
        groups: dict[tuple[int, ...], dict[int, Fraction]] = {}
        for i, c in enumerate(f):
            if self.field.is_zero(c):
                continue
            numerator = ring.mul(c.numer, ring.exquo(common, c.denom))
            for monomial, value in numerator:
                groups.setdefault(monomial, {})[top - i] = value
        return [densebasic.dup_from_dict(g, QQ) for g in groups.values()]

    def factor_dense(self, f: list[SparseFracElement[Fraction]]) -> list[tuple[list[SparseFracElement[Fraction]], int]]:
        return _native_factors(self, f)


class _ExtensionField(_Field[list[T]], Generic[T]):
    """A simple algebraic extension of a field which is not ``QQ`` (no
    factorisation)."""

    def __init__(self, base: _Field[T], minpoly: list[T], root: Expr) -> None:
        domain = _ExtensionDomain(base.K, minpoly, root)
        super().__init__(domain, base.restore)
        self.base: Final[_Field[T]] = base
        self.domain: Final[_ExtensionDomain[T]] = domain

    def embed(self, c: list[T]) -> list[list[T]]:
        return [] if not c else [c]

    def components(self, f: list[list[T]]) -> list[list[Fraction]]:
        m = self.domain.degree
        columns: list[list[T]] = [[] for _ in range(m)]
        zero = self.base.K.zero
        for c in f:
            padded = [zero]*(m - len(c)) + list(c)
            for j in range(m):
                columns[j].append(padded[j])
        result: list[list[Fraction]] = []
        for column in columns:
            stripped = densebasic.dup_strip(column, self.base.K)
            if stripped:
                result.extend(self.base.components(stripped))
        return result

    def factor_dense(self, f: list[list[T]]) -> list[tuple[list[list[T]], int]]:
        raise NotImplementedError('no factorisation over %s' % self.domain.name)


def _native_factors(F: _Field[T], f: list[T]) -> list[tuple[list[T], int]]:
    """The factorisation by :class:`~sympy_extras.polys.polytools.Poly`
    (over ``QQ`` and ``QQ[a, ...]``, the denominators cleared first)."""
    numerator, _ = together(F.expression(f, _X)).as_numer_denom()
    try:
        polynomial = Poly(numerator, _X)
    except BasePolynomialError as error:
        raise NotImplementedError(str(error))
    if polynomial.is_ex:
        # (no irreducible factors over EX)
        raise NotImplementedError('no factorisation over EX')
    _, factors = polynomial.factor_list()
    return [(F.dense(g.as_expr(), _X), int(m)) for g, m in factors if g.degree() > 0]


def _integer_roots(F: _Field[T], f: list[T]) -> list[int]:
    """The nonnegative integer roots of the nonzero polynomial ``f``."""
    g: list[Fraction] = []
    for component in F.components(f):
        if component:
            g = euclidtools.dup_gcd(g, component, QQ) if g else component
    if densebasic.dup_degree(g) <= 0:
        return []
    found: set[int] = set()
    for h, _ in QQ.factor_dense(g)[1]:
        if densebasic.dup_degree(h) == 1:
            r = -h[1]/h[0]
            if r.denominator == 1 and r >= 0:
                found.add(int(r))
    return sorted(found)


def _context(exprs: Sequence[Expr], n: Symbol) -> _Context:
    """The field of the coefficients of ``exprs`` (rational functions of
    ``n``): ``QQ``, ``QQ(parameters)`` or ``QQ(alpha)`` for one radical
    ``alpha`` (or ``I``)."""
    symbols = sorted({s for e in exprs for s in e.free_symbols if s != n}, key=lambda s: s.sort_key())
    radicals: set[tuple[Rational, int]] = set()
    imaginary = False
    for e in exprs:
        for atom in e.atoms(Pow):
            if isinstance(atom, Pow) and isinstance(atom.base, Rational) and isinstance(atom.exp, Rational) \
                    and not isinstance(atom.exp, Integer):
                radicals.add((atom.base, atom.exp.q))
        if e.has(I):
            imaginary = True
    if radicals or imaginary:
        if symbols:
            raise NotImplementedError('coefficients with parameters and algebraic numbers are not supported')
        bases = {b for b, _ in radicals}
        if imaginary and radicals or len(bases) > 1:
            raise NotImplementedError('coefficients with several algebraic numbers are not supported')
        if imaginary:
            alpha: Expr = I
        else:
            q = 1
            for _, d in radicals:
                q = q*d//_gcd(q, d)
            alpha = pow(next(iter(bases)), Rational(1, q))
        minpoly = [Fraction(c) for c in minimal_polynomial_coeffs(alpha)]
        return _FieldContext(_NumberField(AlgebraicField(densetools.dup_monic(minpoly, QQ), alpha)))
    if not symbols:
        return _FieldContext(_RationalField())
    names = ['_rr%d' % i for i in range(len(symbols))]
    return _FieldContext(_ParametricField(names, {Symbol(name): s for s, name in zip(symbols, names)}))


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


# ---------------------------------------------------------------------------
# the operator: the interface of the solvers on a field

class _Context(ABC):
    """A field of coefficients whose element type is hidden: the public
    functions work through it."""

    @abstractmethod
    def rename(self, e: Expr) -> Expr:
        """``e`` with the parameters named as inside the field."""

    @abstractmethod
    def restored(self, e: Expr) -> Expr:
        """``e`` with the parameters named as in the problem."""

    @abstractmethod
    def operator(self, coefficients: Sequence[Expr], n: Symbol, normalize: bool = True) -> _Operator:
        """The recurrence with these coefficients (renamed)."""

    @abstractmethod
    def gosper(self, r: Expr, n: Symbol) -> tuple[Expr, Poly, Poly, Poly]:
        """:func:`gosper_form` of ``r`` (renamed)."""


class _Operator(ABC):
    """A recurrence over a field (the element type hidden)."""

    @property
    @abstractmethod
    def order(self) -> int:
        """The order (``-1`` for the zero operator)."""

    @abstractmethod
    def polynomial_solutions(self) -> list[Expr]: ...

    @abstractmethod
    def hypergeometric_solutions(self, avoid: set[Symbol]) -> list[_Solution]: ...

    @abstractmethod
    def dalembertian_solutions(self, avoid: set[Symbol]) -> list[_Solution]: ...

    @abstractmethod
    def checked(self, solution: Expr, rhs: Expr, start: int, count: int = 6) -> bool: ...

    @abstractmethod
    def particular(self, f: Expr, rho: Expr, avoid: set[Symbol]) -> Optional[_Solution]: ...


class _FieldContext(_Context, Generic[T]):
    def __init__(self, F: _Field[T]) -> None:
        self.F: Final[_Field[T]] = F
        self.renaming: Final[dict[Expr, Expr]] = {v: k for k, v in F.restore.items()}

    def rename(self, e: Expr) -> Expr:
        return e.subs(self.renaming) if self.renaming else e

    def restored(self, e: Expr) -> Expr:
        return e.subs(self.F.restore) if self.F.restore else e

    def operator(self, coefficients: Sequence[Expr], n: Symbol, normalize: bool = True) -> _Operator:
        polys = _coefficient_polys(self.F, [self.rename(c) for c in coefficients], n)
        return _OperatorOver(self.F, _normalized(self.F, polys) if normalize else polys, n)

    def gosper(self, r: Expr, n: Symbol) -> tuple[Expr, Poly, Poly, Poly]:
        F = self.F
        P, Q = F.rational(self.rename(r), n)
        if not P:
            raise ValueError("the ratio is zero")
        z, a, b, c = _gosper(F, P, Q)
        return (self.restored(F.to_expr(z)), _monic_poly(self.restored(F.expression(a, n)), n),
                _monic_poly(self.restored(F.expression(b, n)), n), _monic_poly(self.restored(F.expression(c, n)), n))


class _OperatorOver(_Operator, Generic[T]):
    def __init__(self, F: _Field[T], polys: list[list[T]], n: Symbol) -> None:
        self.F: Final[_Field[T]] = F
        self.polys: Final[list[list[T]]] = polys
        self.n: Final[Symbol] = n

    @property
    def order(self) -> int:
        return len(self.polys) - 1

    def polynomial_solutions(self) -> list[Expr]:
        return [self.F.expression(c, self.n) for c in _polynomial_solutions(self.F, self.polys)]

    def hypergeometric_solutions(self, avoid: set[Symbol]) -> list[_Solution]:
        # (an independent subset: two similar terms whose quotient is no
        # polynomial in either direction fall into two classes)
        return _independent(self.F, [(h.expr, h.start) for h in _hypergeometric_records(self.F, self.polys, self.n,
                                                                                          0, avoid)],
                            self.polys, self.n)

    def dalembertian_solutions(self, avoid: set[Symbol]) -> list[_Solution]:
        return _dalembertian_records(self.F, self.polys, self.n, 0, avoid)

    def checked(self, solution: Expr, rhs: Expr, start: int, count: int = 6) -> bool:
        return _checked([self.F.expression(p, self.n) for p in self.polys], self.n, solution, rhs, start, count)

    def particular(self, f: Expr, rho: Expr, avoid: set[Symbol]) -> Optional[_Solution]:
        F, n, K = self.F, self.n, self.F.K
        try:
            num, den = F.rational(rho, n)
        except ValueError:
            return None
        d = len(self.polys) - 1
        extended: list[list[T]] = []
        for i in range(d + 2):
            previous = densearith.dup_mul(den, _shift(self.polys[i - 1], 1, K), K) if 1 <= i <= d + 1 else []
            current = densearith.dup_mul(num, self.polys[i], K) if i <= d else []
            extended.append(densearith.dup_sub(previous, current, K))
        while extended and not extended[-1]:
            extended.pop()
        operator = _normalized(F, extended)
        coefficients = [F.expression(p, n) for p in self.polys]
        for u, start in _dalembertian_records(F, operator, n, 0, avoid):
            for at in range(start, start + 4):
                value = add(*[_value(c, n, at)*_value(u, n, at + i) for i, c in enumerate(coefficients)])
                f_value = _value(f, n, at)
                if f_value == ZERO or value.is_finite is False or f_value.is_finite is False:
                    continue
                kappa = _normal(value/f_value)
                if _is_zero(kappa):
                    break
                candidate = u/kappa
                # the check under the time limit (the bug: the residuals of
                # the particular solution of a recurrence of order two with
                # a parameter, expanded, ran for more than 300 s)
                verified = attempt(lambda: _checked(coefficients, n, candidate, f, start), settings.timeout,
                                   native=True)
                if verified is True:
                    return candidate, start
                break
        return None


def _monic_poly(e: Expr, n: Symbol) -> Poly:
    """The monic polynomial ``e`` as a ``Poly`` over the field, as SymPy's
    ``monic`` gives it (the native ``monic`` keeps ``ZZ`` when the leading
    coefficient is already one: scaled first)."""
    return Poly(2*e, n).monic()


def _coefficient_polys(F: _Field[T], exprs: Sequence[Expr], n: Symbol) -> list[list[T]]:
    """The coefficients as polynomials in ``n`` over the field, the zero
    leading ones dropped; rational functions of ``n`` are brought to a
    common denominator first."""
    K = F.K
    try:
        fractions = [F.rational(e, n) for e in exprs]
    except ValueError:
        raise ValueError("the coefficients must be rational functions of %s: %s" % (n, list(exprs)))
    common = densebasic.dup_one(K)
    for _, den in fractions:
        common = euclidtools.dup_lcm(common, den, K)
    polys = [densearith.dup_mul(num, densearith.dup_quo(common, den, K), K) for num, den in fractions]
    while polys and not polys[-1]:
        polys.pop()
    return polys


def _normalized(F: _Field[T], polys: Sequence[list[T]]) -> list[list[T]]:
    """The recurrence with its trailing coefficient nonzero: when
    ``p_0 = ... = p_{s-1} = 0`` the equation is one in ``y(n + s), ...``,
    the same recurrence at the index ``n + s``."""
    result = list(polys)
    s = 0
    while result and not result[0]:
        result.pop(0)
        s += 1
    return [_shift(p, -s, F.K) for p in result] if s else result


# ---------------------------------------------------------------------------
# polynomial solutions

def _degree_bound(F: _Field[T], polys: Sequence[list[T]]) -> Optional[int]:
    """The largest possible degree of a polynomial solution of the
    recurrence, or ``None`` when there is none. ``L[n**e]`` has,
    generically, the degree ``D + e - k`` where ``k`` is the index of the
    first of the polynomials ``b_k(e) = sum_j (sum_i a_{i, D-k+j} i**j)
    binomial(e, j)`` which is not identically zero (``a_{ij}`` the
    coefficient of ``n**j`` in ``p_i``); the degree is lower exactly at the
    roots of ``b_k``."""
    K = F.K
    D = max(densebasic.dup_degree(p) for p in polys)
    order = len(polys) - 1
    for k in range(D + order + 2):
        total: list[T] = []
        for j in range(k + 1):
            m = D - k + j
            if m < 0:
                continue
            s = K.zero
            for i, p in enumerate(polys):
                s = K.add(s, K.mul(_coeff(p, m, K), K.from_int(i**j)))
            if not K.is_zero(s):
                total = densearith.dup_add(total, densearith.dup_mul_ground(_binomial_polynomial(j, K), s, K), K)
        if total:
            candidates = _integer_roots(F, total)
            return max(candidates) if candidates else None
    return None  # the zero operator


def _image_of_power(F: _Field[T], polys: Sequence[list[T]], j: int) -> list[T]:
    """``L[n**j] = sum p_i(n) (n + i)**j``."""
    K = F.K
    result: list[T] = []
    for i, p in enumerate(polys):
        power = densearith.dup_pow([K.one, K.from_int(i)] if i else [K.one, K.zero], j, K)
        result = densearith.dup_add(result, densearith.dup_mul(p, power, K), K)
    return result


def _polynomial_solutions(F: _Field[T], polys: Sequence[list[T]]) -> list[list[T]]:
    """A basis of the polynomial solutions of ``L y = 0``."""
    K = F.K
    bound = _degree_bound(F, polys)
    if bound is None:
        return []
    # the images L[n**j] as polynomials: the columns of the linear system
    images = [_image_of_power(F, polys, j) for j in range(bound + 1)]
    height = max([densebasic.dup_degree(p) for p in images if p] + [0]) + 1
    rows = [[_coeff(image, e, K) for image in images] for e in range(height)]
    return [densebasic.dup_strip(list(reversed(v)), K) for v in K.nullspace(rows, bound + 1)]


def rsolve_polynomial(coefficients: Coefficients, n: Symbol) -> list[Expr]:
    """A basis of the polynomial solutions of
    ``sum coefficients[i] * y(n + i) = 0``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.recurr import rsolve_polynomial
    >>> n = Symbol('n')
    >>> rsolve_polynomial([1, -2, 1], n)
    [1, n]
    >>> rsolve_polynomial([n + 1, -n], n)
    [n]
    >>> rsolve_polynomial([(n + 1)**2, -n**2 - 1], n)
    []
    """
    exprs = [to_expr(c) for c in coefficients]
    context = _context(exprs, n)
    operator = context.operator(exprs, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    return [context.restored(e) for e in operator.polynomial_solutions()]


# ---------------------------------------------------------------------------
# the Gosper–Petkovšek form

def gosper_form(r: ExprLike, n: Symbol) -> tuple[Expr, Poly, Poly, Poly]:
    """The Gosper–Petkovšek form ``(z, a, b, c)`` of a rational function:
    ``r = z * a(n)/b(n) * c(n + 1)/c(n)`` with ``a``, ``b``, ``c`` monic
    polynomials and ``gcd(a(n), b(n + h)) = 1`` for every nonnegative
    integer ``h``. ``r`` is the quotient ``q(n + 1)/q(n)`` of a rational
    function if and only if ``z = 1`` and ``a = b = 1``. The polynomials
    are given as ``Poly`` over ``QQ`` or ``QQ[a, ...]``
    (``CoercionFailed`` for the other fields, not ported to ``Poly``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.recurr import gosper_form
    >>> n = Symbol('n')
    >>> gosper_form((n + 2)/n, n)
    (1, Poly(1, n, domain='QQ'), Poly(1, n, domain='QQ'), Poly(n**2 + n, n, domain='QQ'))
    >>> gosper_form(2*(n + 1)/(n + 3), n)
    (2, Poly(n + 1, n, domain='QQ'), Poly(n + 3, n, domain='QQ'), Poly(1, n, domain='QQ'))

    References
    ==========

    .. [1] M. Petkovšek, Hypergeometric solutions of linear recurrences
       with polynomial coefficients, J. Symbolic Computation 14 (1992),
       Lemma 3.1 and Algorithm 3.1.
    """
    e = to_expr(r)
    return _context([e], n).gosper(e, n)


def _gosper(F: _Field[T], P: list[T], Q: list[T]) -> tuple[T, list[T], list[T], list[T]]:
    K = F.K
    z = K.quo(densebasic.dup_LC(P, K), densebasic.dup_LC(Q, K))
    a = densetools.dup_monic(P, K)
    b = densetools.dup_monic(Q, K)
    c = densebasic.dup_one(K)
    for root in _shift_coincidences(F, a, b):
        g = euclidtools.dup_gcd(a, _shift(b, root, K), K)
        if densebasic.dup_degree(g) <= 0:
            continue
        a = densetools.dup_monic(densearith.dup_quo(a, g, K), K)
        b = densetools.dup_monic(densearith.dup_quo(b, _shift(g, -root, K), K), K)
        for i in range(1, root + 1):
            c = densearith.dup_mul(c, _shift(g, -i, K), K)
    return z, a, b, densetools.dup_monic(c, K)


def _shift_quotient(F: _Field[T], num: list[T], den: list[T]) -> Optional[list[T]]:
    """The monic polynomial ``q`` with ``num/den = q(n + 1)/q(n)``, or
    ``None`` when the rational function is not such a quotient: ``q`` is a
    polynomial solution of ``den(n) q(n + 1) - num(n) q(n) = 0``."""
    K = F.K
    solutions = _polynomial_solutions(F, _normalized(F, [densearith.dup_neg(num, K), den]))
    if len(solutions) != 1:
        return None
    return densetools.dup_monic(solutions[0], K)


# ---------------------------------------------------------------------------
# hypergeometric solutions

def _shift_coincidences(F: _Field[T], a: list[T], b: list[T]) -> list[int]:
    """The nonnegative integers ``h`` with ``gcd(a(n), b(n + h)) != 1``:
    an irreducible factor ``f`` of ``a`` and one ``g`` of ``b`` have a
    common root when ``g(n + h) = f(n)``, and ``h`` is then read off the
    second coefficients (the resultant in ``n`` of ``a(n)`` and ``b(n + h)``
    is a polynomial in ``h`` with these roots, but far more expensive)."""
    if densebasic.dup_degree(a) <= 0 or densebasic.dup_degree(b) <= 0:
        return []
    K = F.K
    found: set[int] = set()
    factors_b = [g for g, _ in F.factor(b)]
    for f, _ in F.factor(a):
        m = densebasic.dup_degree(f)
        for g in factors_b:
            if densebasic.dup_degree(g) != m:
                continue
            h = F.to_expr(K.quo(K.sub(_coeff(f, m - 1, K), _coeff(g, m - 1, K)), K.from_int(m)))
            if isinstance(h, Integer) and h.p >= 0 and _shift(g, h.p, K) == f:
                found.add(h.p)
    return sorted(found)


def _index(depth: int, avoid: set[Symbol]) -> Symbol:
    """A summation index for the given depth which is none of the
    symbols of the problem."""
    names = list(_INDEX_NAMES) + ['%s%d' % (c, i) for i in range(1, 100) for c in _INDEX_NAMES]
    taken = {s.name for s in avoid}
    free = [name for name in names if name not in taken]
    return Symbol(free[depth], integer=True)


def _start_of(F: _Field[T], a: list[T], b: list[T]) -> int:
    """The first index from which ``prod a(k)/b(k)`` has no vanishing
    factor: one more than the largest nonnegative integer root of ``a b``."""
    product = densearith.dup_mul(a, b, F.K)
    roots_ = _integer_roots(F, product) if densebasic.dup_degree(product) > 0 else []
    return roots_[-1] + 1 if roots_ else 0


def _product_expression(F: _Field[T], p: list[T], n: Symbol, start: int, k: Symbol) -> Expr:
    """``prod_{k = start}^{n - 1} p(k)`` with the linear factors written as
    rising factorials (the factors primitive over ``ZZ`` when they are
    rational, as SymPy's ``factor_list`` gives them)."""
    K = F.K
    content = F.to_expr(densebasic.dup_LC(p, K)) if p else ZERO
    pieces: list[Expr] = []
    for f, multiplicity in F.factor(p):
        coefficients = [F.to_expr(c) for c in f]
        lead: Expr = ONE
        if all(isinstance(c, Rational) for c in coefficients):
            scale = 1
            for c in coefficients:
                if isinstance(c, Rational):
                    scale = scale*c.q//_gcd(scale, c.q)
            lead = Integer(scale)
        content = content/lead**multiplicity
        if densebasic.dup_degree(f) == 1:
            root = -coefficients[1]
            piece: Expr = lead**(n - start)*rf(start - root, n - start)
        else:
            piece = Product((lead*F.expression(f, n)).subs(n, k), (k, start, n - 1))
        pieces.append(pow(piece, Integer(multiplicity)))
    return mul(pow(content, n - start), *pieces)


def _simplified(expr: Expr) -> Expr:
    """The quotients of rising factorials cancelled (``gammasimp``), when
    that keeps the expression free of gamma functions."""
    candidate = gammasimp(expr, generic=True)
    if candidate.has(Gamma, Piecewise):
        candidate = expr
    replaced = candidate.replace(lambda e: isinstance(e, RisingFactorial), _factorial_form)
    if not isinstance(replaced, Expr):
        raise TypeError('%s is not an expression' % (replaced,))
    return replaced


def _factorial_form(e: Basic) -> Basic:
    """``RisingFactorial(a, m)`` as ``(a + m - 1)!/(a - 1)!`` for a positive
    integer ``a``."""
    if isinstance(e, RisingFactorial):
        a, m = e.args
        if isinstance(a, Integer) and a.p >= 1 and isinstance(m, Expr):
            return factorial(a + m - 1)/factorial(a - 1)
    return e


def _closed_form(expr: Expr) -> Expr:
    """The sums evaluated by the summation when that gives an expression
    without sums, products or special functions."""
    if not expr.has(Sum):
        return expr
    if any(isinstance(s, Sum) and s.function.has(Sum) for s in expr.atoms(Sum)):
        return _merged_sums(expr)  # the symbolic summation of nested sums took minutes
    from_one = expr.replace(lambda e: isinstance(e, Sum), _from_one)
    forms = [expr] + ([from_one] if isinstance(from_one, Expr) else [])
    # the summation has no time limit of its own (the bug: the closed form
    # of the particular solution of y(n + 1) = (n + a + 1)*y(n) + (-1)**n
    # ran for 699 s, in mpmath's lower incomplete gamma function)
    found = attempt(lambda: _first_closed_form(forms), settings.timeout, native=True)
    return found if found is not None else _merged_sums(expr)


def _first_closed_form(forms: Sequence[Expr]) -> Optional[Expr]:
    """The first of the ``forms`` whose sums the summation evaluates to
    an expression without sums, products or special functions."""
    for form in forms:
        try:
            candidate = form.doit()
        except (ValueError, TypeError, NotImplementedError, BasePolynomialError, ArithmeticError):
            continue
        if not candidate.has(Sum, Product, Gamma, UpperGamma, LowerGamma, Hyper, PolyLog, LerchPhi, Piecewise, Zeta):
            return candidate
    return None


def _from_one(s: Basic) -> Basic:
    """``Sum(f(k), (k, 0, m))`` as ``Sum(f(k - 1), (k, 1, m + 1))``, the form
    in which the summation recognises the harmonic numbers."""
    if isinstance(s, Sum) and len(s.limits) == 1 and s.limits[0][1] == ZERO:
        k, _, hi = s.limits[0]
        return Sum(s.function.subs(k, k - 1), (k, ONE, hi + 1))
    return s


def _merged_sums(expr: Expr) -> Expr:
    """``expr`` with each term ``c*Sum(f(k), (k, lo, hi))`` whose summand
    has a denominator depending on a parameter written
    ``Sum(c*f(k), (k, lo, hi))``, the quotients of rising factorials and
    of products in the summand cancelled (:func:`_cancelled_quotients`).

    Outside, the factor ``c`` multiplied the sum as a whole: where it
    vanished (``RisingFactorial(a, n)`` at ``a = -1, -2, ...`` and ``n``
    large) the product was ``0``, whatever the sum, which is infinite
    there (its terms ``2**k*factorial(k)/RisingFactorial(a + 1, k)``), so
    that the solution of ``(n + 1)*y(n + 1) = (n + a)*y(n) + 2**n`` was
    ``0`` at every negative integer ``a`` from some ``n`` on, a wrong
    value. Inside, ``RisingFactorial(a, n)/RisingFactorial(a + 1, k)`` is
    ``a*RisingFactorial(a + k + 1, n - k - 1)``, a polynomial in ``a``:
    the sum is right at every ``a``; a quotient which does not cancel
    makes its term undefined, not zero."""
    if not expr.has(Sum):
        return expr
    return add(*[_merged_term(term) for term in Add.make_args(expr)])


def _merged_term(term: Expr) -> Expr:
    factors = list(Mul.make_args(term))
    sums = [f for f in factors if isinstance(f, Sum)]
    if len(sums) != 1 or len(sums[0].limits) != 1:
        return term
    s = sums[0]
    k, lo, hi = s.limits[0]
    if not _vanishing_denominator(s.function, {k}):
        return term
    inside = [f for f in factors if f is not s and f.free_symbols]
    outside = [f for f in factors if f is not s and not f.free_symbols]
    if any(f.has(k) for f in inside):
        # a product outside with the index of the sum as its variable:
        # renamed, so that it stays bound inside the sum
        taken = {v.name for f in factors for v in f.atoms(Symbol) if isinstance(v, Symbol)}
        fresh = Symbol(next('%s%d' % (k.name, i) for i in range(1, len(taken) + 2)
                            if '%s%d' % (k.name, i) not in taken), integer=True)
        inside = [_renamed_bound(f, k, fresh) for f in inside]
    summand = _cancelled_quotients(mul(*inside, s.function), k, lo, hi)
    return mul(*outside, Sum(_merged_sums(summand), (k, lo, hi)))


def _hidden_zeros(expr: Expr) -> bool:
    """Whether a term of ``expr`` (or of the summand of a sum in it) has
    a denominator vanishing for a family of values of the parameters (one
    depending on a summation index, ``a + k``, ``RisingFactorial(a + 1,
    k)``: undefined at ``a = -k``) next to a factor which may vanish for
    such a family (``RisingFactorial(a, n)``, ``a + n``): substituting
    ``n`` first makes the term ``0`` before ``k`` makes it undefined, a
    value which is not that of the solution there (the limit). Such a
    solution is not returned."""
    sums = [s for s in expr.atoms(Sum) if isinstance(s, Sum)]
    variables: set[Symbol] = set()
    for s in sums:
        for index, lo, hi in s.limits:
            variables |= {index} | lo.free_symbols | hi.free_symbols
    parameters = expr.free_symbols - variables

    def vanishing_denominator(factor: Expr, indices: set[Symbol]) -> bool:
        if isinstance(factor, Pow) and isinstance(factor.exp, Integer) and factor.exp.p < 0:
            symbols = factor.base.free_symbols
            return bool(symbols & indices and symbols & parameters)
        if isinstance(factor, Sum) and len(factor.limits) == 1:
            return any(vanishing_denominator(f, indices | {factor.limits[0][0]})
                       for term in Add.make_args(factor.function) for f in Mul.make_args(term))
        return False

    def vanishing_factor(factor: Expr) -> bool:
        base = factor.base if isinstance(factor, Pow) and isinstance(factor.exp, Integer) and factor.exp.p > 0 \
            else factor
        if not isinstance(base, (RisingFactorial, Product, Add)):
            return False
        symbols = base.free_symbols
        return bool(symbols & variables and symbols & parameters)

    def check(e: Expr, indices: set[Symbol]) -> bool:
        for term in Add.make_args(e):
            factors = Mul.make_args(term)
            for f in factors:
                if isinstance(f, Sum) and len(f.limits) == 1 and check(f.function, indices | {f.limits[0][0]}):
                    return True
            if any(vanishing_denominator(f, indices) for f in factors) and any(vanishing_factor(f) for f in factors):
                return True
        return False

    return check(expr, set())


def _renamed_bound(e: Expr, old: Symbol, new: Symbol) -> Expr:
    """``e`` with the sums and products whose variable is ``old`` written
    with the variable ``new``."""
    def rename(node: Basic) -> Basic:
        if isinstance(node, (Sum, Product)) and len(node.limits) == 1 and node.limits[0][0] == old:
            _, lo, hi = node.limits[0]
            return type(node)(node.function.subs(old, new), (new, lo, hi))
        return node
    renamed = e.replace(lambda node: isinstance(node, (Sum, Product)), rename)
    if not isinstance(renamed, Expr):
        raise TypeError('%s is not an expression' % (renamed,))
    return renamed


def _vanishing_denominator(f: Expr, indices: set[Symbol]) -> bool:
    """Whether ``f`` (or the summand of a sum in it) has a denominator
    depending on a summation index and on another symbol, which vanishes
    for some values of that symbol (``RisingFactorial(a + 1, k)`` at the
    negative integers ``a``)."""
    for node in f.atoms(Pow, Sum):
        if isinstance(node, Sum) and len(node.limits) == 1:
            if _vanishing_denominator(node.function, indices | {node.limits[0][0]}):
                return True
        elif isinstance(node, Pow) and node.exp.is_negative:
            symbols = node.base.free_symbols
            if symbols & indices and symbols - indices:
                return True
    return False


def _cancelled_quotients(summand: Expr, k: Symbol, lo: Expr, hi: Expr) -> Expr:
    """The summand of ``Sum(summand, (k, lo, hi))`` with each quotient
    ``RisingFactorial(x, A)/RisingFactorial(x + s, B)`` (``A`` free of
    ``k``, the factors of the denominator among those of the numerator for
    ``lo <= k <= hi``: ``s`` an integer, ``B = k + c``, ``0 <= s + B <= A``,
    or ``s = k + c``, ``B`` a constant, ``0 <= s``, ``s + B <= A``) written
    ``RisingFactorial(x, s)*RisingFactorial(x + s + B, A - s - B)``
    (``RisingFactorial(x, s) = 1/RisingFactorial(x + s, -s)`` for a
    negative ``s``), a linear denominator ``x + k + c`` being
    ``RisingFactorial(x + k + c, 1)``, and each quotient of products of the
    same factor ``Product(g(i), (i, L, U))/Product(g(i + c), (i, M, V))``
    written ``Product(g(i), (i, V + c + 1, U))`` (times the factors between
    ``L`` and ``M + c``). The pairs are a maximum matching of the factors
    of the numerator and of the denominator (one at a time, each power
    counted): ``RisingFactorial(a, n)*RisingFactorial(a - 1, n)`` over
    ``RisingFactorial(a + 1, k)*RisingFactorial(a, k)`` cancels in full
    only with ``RisingFactorial(a, n)`` over ``RisingFactorial(a + 1,
    k)``."""
    numerators: list[Expr] = []
    denominators: list[tuple[Expr, Expr]] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(summand):
        base, e = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, ONE)
        if not isinstance(e, Integer) or e.p == 0:
            rest.append(factor)
        elif isinstance(base, (RisingFactorial, Product)) and e.p > 0:
            numerators.extend([base]*e.p)
        elif isinstance(base, (RisingFactorial, Product)):
            denominators.extend([(base, base)]*(-e.p))
        elif e.p < 0 and base.free_symbols - {k} and _normal(diff(base, k)) == ONE:
            denominators.extend([(RisingFactorial(base, ONE), base)]*(-e.p))
        else:
            rest.append(factor)
    pieces: dict[tuple[int, int], Expr] = {}
    for j, num in enumerate(numerators):
        for i, (den, _) in enumerate(denominators):
            piece = _cancelled_pair(num, den, k, lo, hi)
            if piece is not None:
                pieces[(j, i)] = piece
    # Kuhn's augmenting paths: the denominator matched to each numerator
    matched: dict[int, int] = {}

    def augment(j: int, seen: set[int]) -> bool:
        for i in range(len(denominators)):
            if (j, i) in pieces and i not in seen:
                seen.add(i)
                if i not in matched or augment(matched[i], seen):
                    matched[i] = j
                    return True
        return False

    for j in range(len(numerators)):
        augment(j, set())
    paired = set(matched.values())
    rest.extend(pieces[(j, i)] for i, j in matched.items())
    rest.extend(num for j, num in enumerate(numerators) if j not in paired)
    rest.extend(1/original for i, (_, original) in enumerate(denominators) if i not in matched)
    return mul(*rest)


def _cancelled_pair(num: Expr, den: Expr, k: Symbol, lo: Expr, hi: Expr) -> Optional[Expr]:
    """``num/den`` written without a denominator vanishing for a family of
    values of the parameters (see :func:`_cancelled_quotients`), ``None``
    when the pair is not of that form."""
    def nonnegative_integer(e: Expr) -> bool:
        value = _normal(e)
        return isinstance(value, Integer) and value.p >= 0

    if isinstance(num, RisingFactorial) and isinstance(den, RisingFactorial):
        x, A = num.args
        y, B = den.args
        if not (isinstance(x, Expr) and isinstance(A, Expr) and isinstance(y, Expr) and isinstance(B, Expr)):
            return None
        s = _normal(y - x)
        if A.has(k):
            return None
        length = _normal(A - s - B)
        if isinstance(s, Integer):
            # the denominator from x + s on, of length k + c
            if _normal(diff(B, k)) != ONE or not (nonnegative_integer(length.subs(k, hi))
                                                  and nonnegative_integer((s + B).subs(k, lo))
                                                  and nonnegative_integer(B.subs(k, lo))):
                return None
        elif _normal(diff(s, k)) == ONE and isinstance(_normal(s - k), Integer):
            # the denominator from x + k + c on, of a constant length
            if not (isinstance(B, Integer) and B.p >= 0 and nonnegative_integer(s.subs(k, lo))
                    and nonnegative_integer(length.subs(k, hi))):
                return None
        else:
            return None
        return rf(x, s)*rf(x + s + B, length)
    if isinstance(num, Product) and isinstance(den, Product) and len(num.limits) == 1 and len(den.limits) == 1:
        i, L, U = num.limits[0]
        j, M, V = den.limits[0]
        g = num.function
        if g.has(k) or U.has(k) or L.has(k) or den.function.has(k) or _normal(diff(V, k)) != ONE:
            return None
        # the factor of the denominator a shift of that of the numerator:
        # Product(g(j + c), (j, M, V)) = Product(g(i), (i, M + c, V + c))
        t = Dummy('t')
        shift = next((c for c in range(-_MAX_SHIFT, _MAX_SHIFT + 1)
                      if _normal(g.subs(i, t + c) - den.function.subs(j, t)) == ZERO), None)
        if shift is None:
            return None
        first, last = _normal(M + shift), _normal(V + shift)
        below = _normal(first - L)
        if not (isinstance(below, Integer) and nonnegative_integer((U - last).subs(k, hi))
                and nonnegative_integer((last - first + 1).subs(k, lo))
                and nonnegative_integer((last - L + 1).subs(k, lo))):
            return None
        rest = Product(g, (i, last + 1, U))
        if below.p >= 0:
            # the factors of the numerator below those of the denominator
            return mul(rest, *[g.subs(i, L + m) for m in range(below.p)])
        return rest/mul(*[g.subs(i, first + m) for m in range(-below.p)])
    return None


class _Hyper(ABC):
    """A hypergeometric solution with the first index from which it is
    defined, and the d'Alembertian reduction by it."""

    def __init__(self, expr: Expr, start: int) -> None:
        self.expr: Final[Expr] = expr
        self.start: Final[int] = start

    @abstractmethod
    def reduced_solutions(self, n: Symbol, depth: int, avoid: set[Symbol]) -> list[_Solution]:
        """The d'Alembertian solutions of the reduced operator;
        ``NotImplementedError`` when it lives over a field without a
        factorisation."""


class _HyperOver(_Hyper, Generic[T]):
    """A hypergeometric solution of the operator ``polys`` over ``F``,
    with its ratio ``num/den``."""

    def __init__(self, F: _Field[T], polys: list[list[T]], num: list[T], den: list[T], expr: Expr, start: int
                 ) -> None:
        super().__init__(expr, start)
        self.F: Final[_Field[T]] = F
        self.polys: Final[list[list[T]]] = polys
        self.num: Final[list[T]] = num
        self.den: Final[list[T]] = den

    def reduced_solutions(self, n: Symbol, depth: int, avoid: set[Symbol]) -> list[_Solution]:
        reduced = _reduced_operator(self.F, self.polys, self.num, self.den)
        return _dalembertian_records(self.F, reduced, n, depth, avoid)


class _SingularClass(Generic[T]):
    """The monic irreducible factors of the trailing coefficient ``p_0``
    and of the shifted leading coefficient ``p_d(n - d + 1)`` which are
    integer shifts of one ``factor``: their roots lie in the same classes
    modulo the integers. ``trailing`` and ``leading`` map a shift ``s`` to
    the multiplicity of ``factor(n + s)`` in each."""

    def __init__(self, factor: list[T]) -> None:
        self.factor: Final[list[T]] = factor
        self.degree: Final[int] = densebasic.dup_degree(factor)
        self.trailing: Final[dict[int, int]] = {}
        self.leading: Final[dict[int, int]] = {}

    @property
    def above(self) -> int:
        """The most factors of the class a hypergeometric solution's ``a``
        may have (Petkovšek: ``a`` divides ``p_0``)."""
        return sum(self.trailing.values())

    @property
    def below(self) -> int:
        """The most factors of the class its ``b`` may have (``b`` divides
        ``p_d(n - d + 1)``)."""
        return sum(self.leading.values())


#: a product of shifted factors of the singular classes: ``(class, shift)``
#: to the multiplicity of ``factor(n + shift)``
_Factored = dict[tuple[int, int], int]


def _shift_between(F: _Field[T], f: list[T], g: list[T]) -> Optional[int]:
    """The integer ``h`` with ``f(n) = g(n + h)``, for monic ``f`` and
    ``g``; ``None`` when there is none (``h`` is read off the second
    coefficients)."""
    m = densebasic.dup_degree(f)
    if m != densebasic.dup_degree(g) or m <= 0:
        return None
    K = F.K
    h = F.to_expr(K.quo(K.sub(_coeff(f, m - 1, K), _coeff(g, m - 1, K)), K.from_int(m)))
    if isinstance(h, Integer) and _shift(g, h.p, K) == f:
        return h.p
    return None


def _singular_classes(F: _Field[T], p0: list[T], pd1: list[T]) -> list[_SingularClass[T]]:
    """The factors of ``p0`` and ``pd1`` grouped into classes of integer
    shifts, in the order in which they are met (``p0`` first)."""
    classes: list[_SingularClass[T]] = []
    for which, f in ((0, p0), (1, pd1)):
        for g, multiplicity in F.factor(f):
            for cls in classes:
                h = _shift_between(F, g, cls.factor)
                if h is not None:
                    break
            else:
                cls, h = _SingularClass(g), 0
                classes.append(cls)
            table = cls.trailing if which == 0 else cls.leading
            table[h] = table.get(h, 0) + multiplicity
    return classes


def _shifted(factored: _Factored, h: int) -> _Factored:
    """The product at ``n + h``."""
    return {(q, s + h): m for (q, s), m in factored.items()}


def _times(*parts: _Factored) -> _Factored:
    result: _Factored = {}
    for part in parts:
        for key, m in part.items():
            result[key] = result.get(key, 0) + m
    return result


def _dense_product(F: _Field[T], classes: Sequence[_SingularClass[T]], factored: _Factored) -> list[T]:
    K = F.K
    result = densebasic.dup_one(K)
    for (q, s), m in sorted(factored.items()):
        if m:
            result = densearith.dup_mul(result, densearith.dup_pow(_shift(classes[q].factor, s, K), m, K), K)
    return result


def _universal_denominator(trailing: _Factored, leading: _Factored) -> _Factored:
    """Abramov's universal denominator of the rational solutions of a
    recurrence whose trailing coefficient is ``trailing`` and whose leading
    coefficient, at ``n - d``, is ``leading``, both products of shifted
    factors of the singular classes. The poles of a rational solution in a
    class modulo the integers run from a root ``beta`` of the leading
    coefficient at ``n - d`` (the recurrence at ``n = beta - d`` has the
    pole in its last term only) to a root ``beta + h`` of the trailing one
    (at ``n = beta + h``, in the first term only); for ``h`` from the
    dispersion of the two down to ``0`` the common factors ``P`` of
    ``leading(n)`` and ``trailing(n + h)`` contribute ``P(n) P(n - 1) ...
    P(n - h)``, and are removed from both. (S. A. Abramov, Rational
    solutions of linear difference and q-difference equations with
    polynomial coefficients, Programming and Computer Software 21 (1995)
    273–278.)"""
    A, B = dict(leading), dict(trailing)
    dispersion = -1
    for (q, s) in A:
        for (r, t) in B:
            if q == r:
                dispersion = max(dispersion, s - t)
    U: _Factored = {}
    for h in range(dispersion, -1, -1):
        for (q, s) in sorted(A):
            if A[(q, s)] == 0 or B.get((q, s - h), 0) == 0:
                continue
            m = min(A[(q, s)], B[(q, s - h)])
            A[(q, s)] -= m
            B[(q, s - h)] -= m
            for j in range(h + 1):
                U[(q, s - j)] = U.get((q, s - j), 0) + m
    return U


def _vectors(classes: Sequence[_SingularClass[T]], total: int) -> list[tuple[int, ...]]:
    """The vectors ``(g_q)`` with ``-below <= g_q <= above`` for every
    class and ``sum g_q deg(q) = total``."""
    found: list[tuple[int, ...]] = []

    def extend(prefix: tuple[int, ...], rest: int) -> None:
        i = len(prefix)
        if i == len(classes):
            if rest == 0:
                found.append(prefix)
            return
        later = classes[i + 1:]
        high = sum(c.above*c.degree for c in later)
        low = -sum(c.below*c.degree for c in later)
        cls = classes[i]
        # (the zero first, then the factors of the trailing coefficient,
        # then those of the leading one)
        for g in list(range(0, cls.above + 1)) + list(range(-1, -cls.below - 1, -1)):
            remaining = rest - g*cls.degree
            if low <= remaining <= high:
                extend(prefix + (g,), remaining)

    extend((), total)
    return found


def _chosen(cls: _SingularClass[T], q: int, g: int) -> _Factored:
    """``g`` factors of the class, from the trailing coefficient when ``g``
    is positive (the least shifts first), from the shifted leading one
    when it is negative."""
    table = cls.trailing if g > 0 else cls.leading
    count = abs(g)
    chosen: _Factored = {}
    for s in sorted(table):
        if count == 0:
            break
        m = min(table[s], count)
        chosen[(q, s)] = m
        count -= m
    return chosen


def _hypergeometric_records(F: _Field[T], polys: list[list[T]], n: Symbol, depth: int, avoid: set[Symbol]
                            ) -> list[_Hyper]:
    """The hypergeometric solutions, a basis of each similarity class.

    Petkovšek's theorem bounds the ratio ``z a(n) c(n + 1)/(b(n) c(n))``
    of a hypergeometric solution in Gosper–Petkovšek form: ``a`` divides
    ``p_0``, ``b`` divides ``p_d(n - d + 1)``. Two hypergeometric terms are
    similar (their quotient a rational function) exactly when they have
    the same ``z`` and, for each class of roots modulo the integers, the
    same number ``g_q`` of roots of ``a`` less the number of roots of
    ``b`` in it (a rational function whose zeros and poles cancel in each
    class is ``s(n + 1)/s(n)``, ``s`` rational). So instead of the pairs of
    divisors of Petkovšek's algorithm, exponentially many, the search runs
    over the vectors ``(g_q)`` of the classes of the singularities with
    ``-deg_q b <= g_q <= deg_q a`` (in factors of the class), as in the
    algorithm of van Hoeij [4]_ without its local types, and keeps the
    total degree ``sum g_q deg q`` at which the leading coefficients of the
    equation for ``c`` have a nonzero root ``z``; for each vector one
    representative ``z**n prod a_g/prod b_g`` is multiplied by the rational
    solutions ``c`` of that equation, Abramov's universal denominator
    times its polynomial solutions, which are all the solutions of the
    class. The irreducible factors of degree two and more over the field
    are classes of their own, their roots taken together: the solutions
    which separate the conjugate roots are not found over ``QQ(a, ...)``
    and the number fields (over ``QQ`` the field is split first, see
    :func:`_split_context`)."""
    K = F.K
    d = len(polys) - 1
    if d == 0:
        return []
    k = _index(depth, avoid)
    classes = _singular_classes(F, polys[0], _shift(polys[d], 1 - d, K))
    lowest = -sum(c.below*c.degree for c in classes)
    highest = sum(c.above*c.degree for c in classes)
    degrees = [densebasic.dup_degree(p) if p else -1 for p in polys]
    p0_factored: _Factored = {(q, s): m for q, c in enumerate(classes) for s, m in c.trailing.items()}
    # p_d(n) = (p_d(n - d + 1)) at n + d - 1
    pd_factored: _Factored = _shifted({(q, s): m for q, c in enumerate(classes) for s, m in c.leading.items()}, d - 1)
    found: list[tuple[tuple[int, ...], _Hyper]] = []
    for total in range(lowest, highest + 1):
        # the leading coefficients of the equation for c: those of the
        # p_i whose degree plus i*total is the largest
        top = max(e + i*total for i, e in enumerate(degrees) if e >= 0)
        indices = [i for i, e in enumerate(degrees) if e >= 0 and e + i*total == top]
        if len(indices) < 2:
            continue
        leading = densebasic.dup_from_dict({i: densebasic.dup_LC(polys[i], K) for i in indices}, K)
        roots_ = _nonzero_roots(F, leading)
        if not roots_:
            continue
        fields: list[tuple[Expr, _Root[T]]] = []
        for expr, value, factor in roots_:
            if value is not None:
                fields.append((expr, _RootIn(F, F, _identity, value)))
            else:
                G = F.extend(factor, expr)
                fields.append((expr, _RootIn(F, G, F.embed, G.from_expr(expr))))
        for vector in _vectors(classes, total):
            a_factored = _times(*[_chosen(c, q, g) for q, (c, g) in enumerate(zip(classes, vector)) if g > 0])
            b_factored = _shifted(_times(*[_chosen(c, q, g) for q, (c, g) in enumerate(zip(classes, vector))
                                           if g < 0]), 1 - d)
            a = _dense_product(F, classes, a_factored)
            b = _dense_product(F, classes, b_factored)
            # the equation for c: sum z**i P_i(n) c(n + i) = 0 with
            # P_i = p_i(n) prod_{j < i} a(n + j) prod_{i <= j < d} b(n + j)
            P = [densearith.dup_mul(densearith.dup_mul(polys[i], _products(a, 0, i, K), K), _products(b, i, d, K), K)
                 for i in range(d + 1)]
            trailing = _times(p0_factored, *[_shifted(b_factored, j) for j in range(d)])
            leading_at = _times(_shifted(pd_factored, -d), *[_shifted(a_factored, j - d) for j in range(d)])
            U_factored = _universal_denominator(trailing, leading_at)
            # the common multiple of the U(n + i): the most of each factor
            V_factored: _Factored = {}
            for i in range(d + 1):
                for key, m in _shifted(U_factored, i).items():
                    V_factored[key] = max(V_factored.get(key, 0), m)
            cofactors = [_dense_product(F, classes, {key: m - _shifted(U_factored, i).get(key, 0)
                                                     for key, m in V_factored.items()}) for i in range(d + 1)]
            Q = [densearith.dup_mul(P[i], cofactors[i], K) for i in range(d + 1)]
            denominator = _dense_product(F, classes, U_factored)
            for root_index, (expr, root) in enumerate(fields):
                for member_index, record in enumerate(root.records(Q, a, b, denominator, polys, n, k, expr)):
                    found.append((vector + (root_index, member_index), record))
    # the classes in the order of the vectors (no factor first), the roots
    # in SymPy's order
    found.sort(key=lambda item: (sum(max(g, 0) for g in item[0][:-2]), sum(max(-g, 0) for g in item[0][:-2]),
                                 tuple(-g for g in item[0][:-2]), item[0][-2:]))
    return [record for _, record in found]


def _identity(c: T) -> T:
    return c


class _Root(ABC, Generic[T]):
    """A root ``z`` of the leading coefficients, in the field of the
    recurrence or adjoined to it (the type of the extension hidden)."""

    @abstractmethod
    def records(self, Q: list[list[T]], a: list[T], b: list[T], denominator: list[T], polys: list[list[T]],
                n: Symbol, k: Symbol, expr: Expr) -> list[_Hyper]:
        """The hypergeometric solutions ``z**n prod a/prod b c(n)`` for
        the rational solutions ``c = f/denominator`` of ``sum z**i Q_i(n)
        f(n + i) = 0``, a basis of their span."""


class _RootIn(_Root[T], Generic[T, U]):
    def __init__(self, F: _Field[T], G: _Field[U], embed: Callable[[T], U], z: U) -> None:
        self.F: Final[_Field[T]] = F
        self.G: Final[_Field[U]] = G
        self.embed: Final[Callable[[T], U]] = embed
        self.z: Final[U] = z

    def mapped(self, p: list[T]) -> list[U]:
        return densebasic.dup_strip([self.embed(c) for c in p], self.G.K)

    def records(self, Q: list[list[T]], a: list[T], b: list[T], denominator: list[T], polys: list[list[T]],
                n: Symbol, k: Symbol, expr: Expr) -> list[_Hyper]:
        F, G, z = self.F, self.G, self.z
        L = G.K
        aux = [densearith.dup_mul_ground(self.mapped(q), L.pow(z, i), L) for i, q in enumerate(Q)]
        numerators = _polynomial_solutions(G, aux)
        if not numerators:
            return []
        # the common core: the Gosper-Petkovšek form over F of the ratio
        # a(n) U(n)/(b(n) U(n + 1)) of prod a/prod b/U, U the denominator
        _, core_a, core_b, core_c = _gosper(F, densearith.dup_mul(a, denominator, F.K),
                                            densearith.dup_mul(b, _shift(denominator, 1, F.K), F.K))
        c = self.mapped(core_c)
        members = _polynomial_basis(G, [densearith.dup_mul(f, c, L) for f in numerators])
        start = _start_of(F, core_a, core_b)
        products = _product_expression(F, core_a, n, start, k)/_product_expression(F, core_b, n, start, k)
        operator = [self.mapped(p) for p in polys]
        core_num, core_den = _cancelled(densearith.dup_mul_ground(self.mapped(core_a), z, L), self.mapped(core_b), L)
        records: list[_Hyper] = []
        for member in members:
            member = densetools.dup_monic(member, L)
            num, den = _cancelled(densearith.dup_mul(core_num, _shift(member, 1, L), L),
                                  densearith.dup_mul(core_den, member, L), L)
            try:
                # each solution written in its own Gosper-Petkovšek form,
                # c(n) z**n prod a/prod b with a polynomial c (the core
                # has the factors of the universal denominator: its member
                # is of a high degree), where the field has a factorisation
                _, own_a, own_b, own_c = _gosper(G, num, den)
                own_start = _start_of(G, own_a, own_b)
                own = _product_expression(G, own_a, n, own_start, k)/_product_expression(G, own_b, n, own_start, k)
                records.append(_HyperOver(G, operator, num, den,
                                          _simplified(G.expression(own_c, n)*pow(expr, n)*own), own_start))
            except NotImplementedError:
                value = _simplified(G.expression(member, n)*pow(expr, n)*products)
                records.append(_HyperOver(G, operator, num, den, value, start))
        return records


def _polynomial_basis(G: _Field[U], polynomials: Sequence[list[U]]) -> list[list[U]]:
    """A basis of the span of the polynomials (the rows of the reduced
    echelon form of their coefficients)."""
    L = G.K
    if not polynomials:
        return []
    degree = max(densebasic.dup_degree(p) for p in polynomials)
    rows = [{j: _coeff(p, j, L) for j in range(degree + 1) if not L.is_zero(_coeff(p, j, L))} for p in polynomials]
    return [densebasic.dup_from_dict(row, L) for row in L.sparse_echelon([r for r in rows if r])]


def _nonzero_roots(F: _Field[T], leading: list[T]) -> list[tuple[Expr, Optional[T], list[T]]]:
    """The nonzero roots of a polynomial in ``z``: the expression of each,
    with its value when it is in the field, or the irreducible factor of
    which it is a root otherwise; in the order of SymPy's ``roots`` when it
    finds them all."""
    K = F.K
    entries: list[tuple[Expr, Optional[T], list[T]]] = []
    for f, _ in F.factor(leading):
        if densebasic.dup_degree(f) == 1:
            value = K.neg(f[1])
            if not K.is_zero(value):
                entries.append((F.to_expr(value), value, f))
        else:
            for root in _irreducible_roots(F, f):
                entries.append((root, None, f))
    try:
        found = roots(F.expression(leading, _X), _X)
        order = list(found) if isinstance(found, dict) else list(found)
    except (BasePolynomialError, NotImplementedError, ValueError):
        order = []
    position = {e: i for i, e in enumerate(order)}
    return sorted(entries, key=lambda entry: position.get(entry[0], len(order)))


def _irreducible_roots(F: _Field[T], f: list[T]) -> list[Expr]:
    """The roots of the monic irreducible ``f`` of degree two or more, as
    expressions: SymPy's ``roots`` (ported) over ``QQ`` and ``QQ[a, ...]``,
    the formula of the quadratic otherwise."""
    K = F.K
    try:
        found = roots(F.expression(f, _X), _X)
        values = list(found) if isinstance(found, dict) else list(found)
    except (BasePolynomialError, NotImplementedError, ValueError):
        values = []
    if values or densebasic.dup_degree(f) != 2:
        return values
    p, q = f[1], f[2]
    discriminant = F.to_expr(K.sub(K.mul(p, p), K.mul(K.from_int(4), q)))
    half = -F.to_expr(p)/2
    r = sqrt(discriminant)/2
    return [half - r, half + r]


def rsolve_hypergeometric(coefficients: Coefficients, n: Symbol) -> list[Expr]:
    """A basis of the hypergeometric solutions of
    ``sum coefficients[i] * y(n + i) = 0``, the solutions ``y`` whose ratio
    ``y(n + 1)/y(n)`` is a rational function of ``n``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.recurr import rsolve_hypergeometric
    >>> n = Symbol('n')
    >>> rsolve_hypergeometric([-(n + 1), 1], n)
    [factorial(n)]
    >>> rsolve_hypergeometric([-1, -1, 1], n)
    [(1/2 - sqrt(5)/2)**n, (1/2 + sqrt(5)/2)**n]
    >>> rsolve_hypergeometric([n**2 + 1, -(n + 1)], n)
    [Product(k**2 + 1, (k, 0, n - 1))/factorial(n)]
    >>> rsolve_hypergeometric([n + 1, -(n + 3), 1], n)
    [factorial(n)]

    References
    ==========

    .. [1] M. Petkovšek, Hypergeometric solutions of linear recurrences
       with polynomial coefficients, J. Symbolic Computation 14 (1992).
    """
    exprs = [to_expr(c) for c in coefficients]
    context = _context(exprs, n)
    operator = context.operator(exprs, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    avoid = _avoided(exprs, n)
    return [context.restored(expr) for expr, start in operator.hypergeometric_solutions(avoid)
            if operator.checked(expr, ZERO, start)]


def _avoided(exprs: Sequence[Expr], n: Symbol) -> set[Symbol]:
    """The symbols the summation indices must not be."""
    return {n} | {s for e in exprs for s in e.free_symbols}


# ---------------------------------------------------------------------------
# d'Alembertian solutions

def _add_fractions(a: tuple[list[T], list[T]], b: tuple[list[T], list[T]], K: Domain[T]) -> tuple[list[T], list[T]]:
    return _cancelled(densearith.dup_add(densearith.dup_mul(a[0], b[1], K), densearith.dup_mul(b[0], a[1], K), K),
                      densearith.dup_mul(a[1], b[1], K), K)


def _reduced_operator(F: _Field[T], polys: Sequence[list[T]], num: list[T], den: list[T]) -> list[list[T]]:
    """The operator ``L'`` of order ``d - 1`` with ``L[h sum z] =
    h L'[z]`` for the hypergeometric solution ``h`` of ratio
    ``r = num/den``: ``L' z = sum_j (sum_{i > j} p_i(n) rho_i(n)) z(n + j)``
    with ``rho_i = prod_{m < i} r(n + m)``, cleared of denominators."""
    K = F.K
    d = len(polys) - 1
    one = densebasic.dup_one(K)
    rho: list[tuple[list[T], list[T]]] = [(one, one)]
    for i in range(1, d + 1):
        previous = rho[-1]
        rho.append(_cancelled(densearith.dup_mul(previous[0], _shift(num, i - 1, K), K),
                              densearith.dup_mul(previous[1], _shift(den, i - 1, K), K), K))
    fractions: list[tuple[list[T], list[T]]] = []
    for j in range(d):
        total: tuple[list[T], list[T]] = ([], one)
        for i in range(j + 1, d + 1):
            total = _add_fractions(total, (densearith.dup_mul(polys[i], rho[i][0], K), rho[i][1]), K)
        fractions.append(total)
    common = one
    for _, q in fractions:
        common = euclidtools.dup_lcm(common, q, K)
    reduced = [densearith.dup_mul(p, densearith.dup_quo(common, q, K), K) for p, q in fractions]
    while reduced and not reduced[-1]:
        reduced.pop()
    return _normalized(F, reduced)


def _dalembertian_records(F: _Field[T], polys: list[list[T]], n: Symbol, depth: int, avoid: set[Symbol]
                          ) -> list[_Solution]:
    hyper = _hypergeometric_records(F, polys, n, depth, avoid)
    if not hyper:
        return []
    records: list[_Solution] = [(h.expr, h.start) for h in hyper]
    order = len(polys) - 1
    if order <= 1 or len(hyper) >= order:
        # (the bug: three hypergeometric solutions of an equation of order
        # two, (1 - n/3)*(n + 1)! and 5/4 of it from n = 3 on: similar
        # terms whose quotient q(n + 1)/q(n) of ratios has a q which is no
        # polynomial, in two similarity classes)
        return _independent(F, records, polys, n)
    # the hypergeometric solutions come first; the sums h sum z add the
    # directions the hypergeometric ones do not span (by the first solution
    # whose reduced operator is over a field with a factorisation)
    k = _index(depth, avoid)
    for h in hyper:
        try:
            reduced = h.reduced_solutions(n, depth + 1, avoid)
        except NotImplementedError:
            continue
        for z, z_start in reduced:
            lower = max(h.start, z_start)
            records.append((h.expr*Sum(z.subs(n, k), (k, Integer(lower), n - 1)), lower))
        break
    return _independent(F, records, polys, n)


def _independent(F: _Field[T], records: list[_Solution], polys: Sequence[list[T]], n: Symbol) -> list[_Solution]:
    """A maximal independent subset of the solutions, the earlier ones
    preferred: solutions of a recurrence of order ``d`` are independent
    when their values at ``d`` consecutive points, past the roots of the
    leading coefficient, are."""
    d = len(polys) - 1
    leading = polys[d]
    roots_ = _integer_roots(F, leading) if densebasic.dup_degree(leading) > 0 else []
    start = max([r[1] for r in records] + roots_ + [-1]) + 1
    chosen: list[_Solution] = []
    rows: list[list[Expr]] = []
    for record in records:
        if len(chosen) >= d:
            break
        values = [_value(record[0], n, at) for at in range(start, start + d)]
        if any(v.is_finite is False for v in values):
            continue
        if _rank(rows + [values]) > len(rows):
            rows.append(values)
            chosen.append(record)
    return chosen


def rsolve_dalembertian(coefficients: Coefficients, n: Symbol) -> list[Expr]:
    """A basis of the d'Alembertian solutions of
    ``sum coefficients[i] * y(n + i) = 0``: the nested indefinite sums of
    hypergeometric terms (Abramov and Petkovšek). When their number is the
    order of the recurrence, they are all the solutions.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.recurr import rsolve_dalembertian
    >>> n = Symbol('n')
    >>> rsolve_dalembertian([n + 1, -(2*n + 3), n + 2], n)
    [1, harmonic(n)]
    >>> rsolve_dalembertian([n + 1, -(n + 3), 1], n)
    [factorial(n), factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))]
    >>> rsolve_dalembertian([1, -2, 1], n)
    [1, n]
    >>> rsolve_dalembertian([1, -(n + 1), 1], n)
    []

    References
    ==========

    .. [1] S. A. Abramov, M. Petkovšek, D'Alembertian solutions of linear
       differential and difference equations, ISSAC '94.
    """
    exprs = [to_expr(c) for c in coefficients]
    context = _context(exprs, n)
    operator = context.operator(exprs, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    avoid = _avoided(exprs, n)
    closed = [_closed_form(expr) for expr, start in operator.dalembertian_solutions(avoid)
              if operator.checked(expr, ZERO, start)]
    return [context.restored(expr) for expr in closed if not _hidden_zeros(expr)]


# ---------------------------------------------------------------------------
# verification and linear algebra on expressions

def _value(expr: Expr, n: Symbol, at: int) -> Expr:
    """``expr`` at ``n = at``, the sums and products with integer limits
    written out (the summation looks for closed forms first, which is
    slow and may fail)."""
    return _evaluated(expr.subs(n, Integer(at)))


def _evaluated(expr: Expr) -> Expr:
    if not expr.has(Sum, Product):
        return expr.doit() if expr.has(RisingFactorial, Factorial) else expr
    if isinstance(expr, (Sum, Product)):
        function = expr.function
        for index, lo, hi in expr.limits:
            if not (isinstance(lo, Integer) and isinstance(hi, Integer)):
                return expr.doit()
            values = [_evaluated(function.subs(index, Integer(i))) for i in range(lo.p, hi.p + 1)]
            function = add(*values) if isinstance(expr, Sum) else mul(*values)
        return function
    if not expr.args:
        return expr
    rebuilt = expr.func(*[_evaluated(a) if isinstance(a, Expr) else a for a in expr.args])
    if not isinstance(rebuilt, Expr):
        raise TypeError('%s is not an expression' % (rebuilt,))
    return rebuilt.doit()


def _normal(e: Expr) -> Expr:
    """``e`` expanded and cancelled (a normal form for the rational
    functions of the symbols and the radicals in it)."""
    expanded = expand(e)
    try:
        return cancel(expanded)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return expanded


def _is_zero(value: Expr) -> bool:
    """Whether ``value`` is zero: exactly for the rational functions and
    the algebraic numbers (by their minimal polynomial), numerically at 30
    digits for the other numbers."""
    if value == ZERO:
        return True
    normal = _normal(value)
    if normal == ZERO:
        return True
    if normal.free_symbols:
        from sympy_extras.simplify.simplify import simplify
        try:
            return simplify(normal) == ZERO
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return False
    if isinstance(normal, Rational):
        return False
    # a number which is not small at 120 digits is not zero: the minimal
    # polynomial (resultants, hopeless on Cardano's formulas) is only
    # asked to prove the zeros
    approximation = numeric_value(normal, 120)
    if approximation is not None and bool(abs(approximation) > mpmath.mpf(10)**-20):
        return False
    try:
        return minimal_polynomial_coeffs(normal) == [1, 0]
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        pass
    return approximation is not None


def _row_reduce(rows: list[list[Expr]], pivot_values: Optional[list[Expr]] = None
                ) -> tuple[list[list[Expr]], list[int]]:
    """The reduced row echelon form of a matrix of expressions and its
    pivot columns (the pivots decided by :func:`_is_zero`); the pivots
    divided by are appended to ``pivot_values`` when it is given."""
    matrix = [[_normal(e) for e in row] for row in rows]
    pivots: list[int] = []
    columns = len(matrix[0]) if matrix else 0
    r = 0
    for c in range(columns):
        if r == len(matrix):
            break
        p = next((i for i in range(r, len(matrix)) if not _is_zero(matrix[i][c])), None)
        if p is None:
            continue
        matrix[r], matrix[p] = matrix[p], matrix[r]
        pivot = matrix[r][c]
        if pivot_values is not None:
            pivot_values.append(pivot)
        matrix[r] = [ONE if j == c else _normal(e/pivot) for j, e in enumerate(matrix[r])]
        for i in range(len(matrix)):
            if i != r and not _is_zero(matrix[i][c]):
                factor = matrix[i][c]
                matrix[i] = [ZERO if j == c else _normal(e - factor*matrix[r][j]) for j, e in enumerate(matrix[i])]
        pivots.append(c)
        r += 1
    return matrix, pivots


def _rank(rows: list[list[Expr]]) -> int:
    return len(_row_reduce(rows)[1])


def _solve_linear(rows: list[list[Expr]], rhs: list[Expr], columns: int) -> Optional[list[Expr]]:
    """A solution of ``rows * x = rhs`` (the free unknowns zero), ``None``
    when there is none."""
    if not rows:
        return [ZERO]*columns
    reduced, pivots = _row_reduce([row + [v] for row, v in zip(rows, rhs)])
    if columns in pivots:
        return None
    solution: list[Expr] = [ZERO]*columns
    for row, column in enumerate(pivots):
        solution[column] = reduced[row][columns]
    return solution


def is_recurrence_solution(coefficients: Coefficients, n: Symbol, solution: ExprLike, rhs: ExprLike = 0,
                           start: int = 0, count: int = 6) -> bool:
    """Whether ``solution`` satisfies ``sum coefficients[i] y(n + i) =
    rhs`` at ``n = start, ..., start + count - 1``, exactly.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import factorial, harmonic
    >>> from sympy_extras.solvers.recurr import is_recurrence_solution
    >>> n = Symbol('n')
    >>> is_recurrence_solution([-(n + 1), 1], n, factorial(n))
    True
    >>> is_recurrence_solution([n + 1, -(2*n + 3), n + 2], n, harmonic(n))
    True
    >>> is_recurrence_solution([-2, 1], n, 3**n)
    False
    """
    exprs = [to_expr(c) for c in coefficients]
    context = _context(exprs, n)
    operator = context.operator(exprs, n, normalize=False)
    return operator.checked(context.rename(to_expr(solution)), context.rename(to_expr(rhs)), start, count)


def _checked(coefficients: Sequence[Expr], n: Symbol, solution: Expr, rhs: Expr, start: int, count: int = 6) -> bool:
    for at in range(start, start + count):
        value = add(*[_value(c, n, at)*_value(solution, n, at + i) for i, c in enumerate(coefficients)]) \
            - _value(rhs, n, at)
        if value.is_finite is False or not _is_zero(value):
            return False
    return True


# ---------------------------------------------------------------------------
# equations

def _parse(equation: Union[Expr, Eq], y: AppliedUndef) -> tuple[list[Expr], Expr, Symbol]:
    """``(coefficients, rhs, n)`` of a linear recurrence written with
    ``y(n + i)``: ``sum coefficients[i] y(n + i) = rhs``. The equation
    holds for ``n >= 0`` as it is written when its least shift is not
    negative: the coefficients of the shifts below the least one are zero
    (``y(n + 1) = 1`` says nothing about ``y(0)``, which stays free). A
    negative least shift ``-s`` (``y(n - 1)``) moves the index up by ``s``,
    so that the equation holds from its first defined instance on."""
    argument = y.args[0] if len(y.args) == 1 else None
    if not isinstance(argument, Symbol):
        raise ValueError("%s is not a function of one symbol" % (y,))
    n = argument
    expr = equation.lhs - equation.rhs if isinstance(equation, Eq) else equation

    def applications(e: Expr) -> list[AppliedUndef]:
        return [t for t in e.atoms(AppliedUndef) if isinstance(t, AppliedUndef) and t.func == y.func]

    terms = applications(expr)
    if not terms:
        raise ValueError("no %s in the equation" % (y,))
    shifts: list[int] = []
    for t in terms:
        point = t.args[0] if len(t.args) == 1 else None
        offset = point - n if isinstance(point, Expr) else None
        if not isinstance(offset, Integer):
            raise ValueError("%s is not a shift of %s by an integer" % (t, y))
        shifts.append(offset.p)
    least = min(min(shifts), 0)
    shifted = expr.subs(n, n - least) if least else expr
    order = max(shifts) - least
    coefficients, rhs = _linear_parts(together(shifted).as_numer_denom()[0], y, n, order)
    if any(c.is_rational_function(n) is not True for c in coefficients):
        # the denominator of the right-hand side is no polynomial in n
        # (factorials): the equation is multiplied by the common denominator
        # of the coefficients only, both sides of it (the bug: the operator
        # cleared the denominators of the coefficients alone, so that
        # y(n + 1) = y(n)/(n + 1) + 2**(-n) was solved as (n + 1)*y(n + 1)
        # = y(n) + 2**(-n))
        coefficients, rhs = _linear_parts(shifted, y, n, order)
        common = denom(together(add(*[c*Dummy('y%d' % i) for i, c in enumerate(coefficients)])))
        if common.has(n):
            coefficients = [cancel(c*common) for c in coefficients]
            rhs = expand(rhs*common)
    return coefficients, rhs, n


def _linear_parts(expr: Expr, y: AppliedUndef, n: Symbol, order: int) -> tuple[list[Expr], Expr]:
    """``(coefficients, rhs)`` of ``expr = sum coefficients[i] y(n + i) -
    rhs``."""
    unknowns: list[Expr] = [Dummy('y%d' % i) for i in range(order + 1)]
    expr = expand(expr.subs({y.func(n + i): u for i, u in enumerate(unknowns)}))
    if any(isinstance(t, AppliedUndef) and t.func == y.func for t in expr.atoms(AppliedUndef)):
        raise ValueError("the equation is not linear in %s" % (y,))
    coefficients: list[Expr] = [ZERO]*(order + 1)
    rhs: Expr = ZERO
    for term in Add.make_args(expr):
        coefficient, dependent = term.as_independent(*unknowns)
        if dependent == ONE:
            rhs = rhs - coefficient
        elif dependent in unknowns:
            i = unknowns.index(dependent)
            coefficients[i] = coefficients[i] + coefficient
        else:
            raise ValueError("the equation is not linear in %s" % (y,))
    return coefficients, rhs


def _hypergeometric_ratio(f: Expr, n: Symbol) -> Optional[Expr]:
    """``f(n + 1)/f(n)`` when it is a rational function of ``n``."""
    from sympy_extras.concrete.gosper import hypersimp
    if f == ZERO:
        return None
    ratio = hypersimp(f, n)
    if ratio is None:
        return None
    ratio = cancel(ratio)
    if ratio.is_rational_function(n) and not ratio.has(Sum, Product):
        return ratio
    return None


def rsolve_linear(equation: Union[Expr, Eq], y: AppliedUndef,
                  init: Optional[dict[AppliedUndef, Union[Expr, int]]] = None) -> Optional[Expr]:
    """The general solution of a linear recurrence with polynomial (or
    rational) coefficients, written with ``y(n + i)``, as a d'Alembertian
    expression with the constants ``C0, C1, ...``; ``None`` when the
    d'Alembertian solutions do not span the solutions (fewer than the
    order), or when the right-hand side is not a sum of hypergeometric
    terms with a d'Alembertian particular solution. With ``init``, the
    values ``{y(0): ..., y(1): ...}`` determine the constants; they must
    not depend on the index (``ValueError``); the constants which they
    leave free stay. The equation holds for every ``n >= 0``: when the
    least shift is ``y(n + m)``, ``m > 0``, the values ``y(0), ...,
    y(m - 1)`` are free (their initial values, or constants).

    With parameters, the isolated values at which the solution is
    undefined, or is no longer general (two characteristic roots which
    meet, the Casoratian of its solutions zero there), get cases of their
    own, ``Eq(a, 1)`` first, solved again at the point: the poles of the
    particular solution (a right-hand side which solves the homogeneous
    equation there), of the constants fitted to the initial values and of
    the terms of its sums, and the coefficients which vanish there (the
    order drops, or the first values of the sequence are free). The real
    values described by one equation each are listed, at most
    ``_MAX_POINTS`` of them within the time given to the cases (see
    :mod:`sympy_extras._special_values`); the values which are not
    isolated (the poles of ``1/RisingFactorial(a + 1, k)`` in a sum, at
    every negative integer) are not: there the factors multiplying such a
    sum are inside it, the quotients of rising factorials and of products
    cancelled, so that the solution is right at them (the solution of
    ``(n + 1)*y(n + 1) = (n + a)*y(n) + 2**n`` below), or undefined (a
    term of the sum undefined), never another value.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.recurr import rsolve_linear
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve_linear(y(n + 1) - (n + 1)*y(n) - 1, y(n))
    C0*factorial(n) + factorial(n)*Sum(1/factorial(k + 1), (k, 0, n - 1))
    >>> rsolve_linear(Eq((n + 2)*y(n + 2), (2*n + 3)*y(n + 1) - (n + 1)*y(n)), y(n), {y(0): 0, y(1): 1})
    harmonic(n)
    >>> rsolve_linear(y(n + 2) - y(n + 1) - y(n), y(n), {y(0): 0, y(1): 1})
    -sqrt(5)*(1/2 - sqrt(5)/2)**n/5 + sqrt(5)*(1/2 + sqrt(5)/2)**n/5
    >>> rsolve_linear(y(n + 1) - 2*y(n) - n, y(n))
    2**n*C0 - n - 1
    >>> rsolve_linear(y(n + 2) - (n + 1)*y(n + 1) + y(n), y(n)) is None
    True
    >>> rsolve_linear(y(n + 1) - 1, y(n), {y(0): 5})
    Piecewise((5, Eq(n, 0)), (1, True))

    A parameter: the characteristic roots ``1`` and ``a`` meet at ``a = 1``:

    >>> a = Symbol('a')
    >>> rsolve_linear(y(n + 2) - (a + 1)*y(n + 1) + a*y(n), y(n), {y(0): 1, y(1): 2})
    Piecewise((n + 1, Eq(a, 1)), (a**n/(a - 1) + (a - 2)/(a - 1), True))
    >>> rsolve_linear(y(n + 1) - a*y(n) - 1, y(n))
    Piecewise((C0 + n, Eq(a, 1)), (C0*a**n + 1/(1 - a), True))

    A rising factorial of the parameter, ``RisingFactorial(a + k + 1, n -
    k - 1)``, which is ``0`` at ``a = -1, -2, ...`` when ``k < -a <= n -
    1``, inside the sum rather than ``RisingFactorial(a, n)`` outside and
    its inverse inside, infinite there:

    >>> rsolve_linear(Eq((n + 1)*y(n + 1), (n + a)*y(n) + 2**n), y(n), {y(0): 1})
    RisingFactorial(a, n)/factorial(n) + Sum(2**k*RisingFactorial(a + k + 1, -k + n - 1)*factorial(k)/factorial(n), (k, 0, n - 1))

    Coefficients rational in ``c**n`` (a ``q``-difference equation,
    :mod:`sympy_extras.solvers.qrecurr`): the solutions polynomial in ``n``
    and rational in ``c**n``, a general solution when they span the
    solutions; other coefficients which are not rational in ``n`` give
    ``None``. ``y(1)`` is determined by the equation at ``n = 0``, ``y(0)``
    is free:

    >>> c = Symbol('c')
    >>> rsolve_linear((c**(n + 1) - 1)*y(n + 1) - (c**n - 1)*y(n) - 1, y(n))
    Piecewise((C0, Eq(n, 0)), (n/(c**n - 1), True))

    The derangement numbers, ``y(n + 1) = n (y(n) + y(n - 1))``:

    >>> d = rsolve_linear(y(n + 1) - n*(y(n) + y(n - 1)), y(n), {y(0): 1, y(1): 0})
    >>> d
    -factorial(n)*Sum((-1)**k/factorial(k + 1), (k, 0, n - 1)) + factorial(n)
    >>> [d.subs(n, i).doit() for i in range(7)]
    [1, 0, 1, 2, 9, 44, 265]
    """
    # (the bug: y(n + 1) = C0*y(n) gave C0*C0**n, and with y(0) = 5 the
    # parameter was solved for, 5*5**n)
    if len(y.args) > 1:
        return _rsolve_functional(equation, y, init)
    values = None if init is None else {k: to_expr(v) for k, v in init.items()}
    aside = Aside([equation, y] + list((values or {}).values()), start=0)
    if not aside.clashing:
        return _rsolve_linear(equation, y, init)
    return aside.solve(lambda: _rsolve_linear(
        aside.out(equation), aside.out(y), None if values is None else {k: aside.out(v) for k, v in values.items()}))


def _rsolve_functional(equation: Union[Expr, Eq], y: AppliedUndef,
                       init: Optional[dict[AppliedUndef, Union[Expr, int]]]) -> Optional[Expr]:
    """The solution of ``F(n + 1, x) = a(n)*F(n, phi(x))``, ``x`` the
    other symbols of ``y = F(n, x)`` and ``phi`` a map of them free of
    ``n``: ``F(n, x) = a(n - 1)*...*a(0)*F(0, phi^n(x))``, the iterate
    ``phi^n(x)`` the solution ``s(n)`` of ``s(n + 1) = phi(s(n))``, ``s(0)
    = x``, found component by component, each linear of the first order
    in its own variable with the components found before in its
    coefficients (``t -> 2*t`` gives ``2**n*t``, ``(y, t) -> (y + 1,
    y*t)`` gives ``(y + n, t*RisingFactorial(y, n))``). ``F(0, x)`` is
    given by ``init``, or stays. ``F(n + 1, t) = F(n, 2*t)`` with ``F(0,
    t) = t`` is ``2**n*t`` (sympy/sympy#11063; SymPy answers ``t``).
    ``ValueError`` for an equation of another form, ``None`` when an
    iterate is not found."""
    from sympy_extras.concrete.products import product
    n = y.args[0]
    variables = list(y.args[1:])
    if not isinstance(n, Symbol) or not all(isinstance(v, Symbol) for v in variables) \
            or len(set(variables)) != len(variables) or n in variables:
        raise ValueError("%s is not a function of distinct symbols" % (y,))
    symbols = [v for v in variables if isinstance(v, Symbol)]
    expr = equation.lhs - equation.rhs if isinstance(equation, Eq) else equation
    applications = [t for t in expr.atoms(AppliedUndef) if isinstance(t, AppliedUndef) and t.func == y.func]
    ahead = y.func(n + 1, *symbols)
    behind = [t for t in applications if t != ahead]
    if ahead not in applications or len(behind) != 1 or behind[0].args[0] != n:
        raise ValueError("the equation is not F(n + 1, x) = a(n)*F(n, phi(x)) in %s" % (y,))
    back = behind[0]
    phi = [to_expr(v) for v in back.args[1:]]
    if any(p.has(n) for p in phi):
        raise ValueError("the map of the arguments depends on %s" % (n,))
    u, w = Dummy('u'), Dummy('w')
    linear = expand(expr.xreplace({ahead: u, back: w}))
    c1, c0 = linear.coeff(u), linear.coeff(w)
    if expand(linear - c1*u - c0*w) != Integer(0) or c1.has(u, w) or c0.has(u, w) or c1 == Integer(0):
        raise ValueError("the equation is not linear and homogeneous in %s" % (y,))
    a = cancel(-c0/c1)
    if any(v in a.free_symbols for v in symbols):
        return None  # a coefficient depending on the arguments is not handled
    # the iterates, component by component
    orbit: dict[Symbol, Expr] = {}
    while len(orbit) < len(symbols):
        progress = False
        for v, p in zip(symbols, phi):
            if v in orbit:
                continue
            others = p.free_symbols - {v}
            if not all(o in orbit for o in others if isinstance(o, Symbol)):
                continue
            slope, rest = p.coeff(v), expand(p - p.coeff(v)*v)
            if rest.has(v) or slope.has(v):
                return None
            known = {o: orbit[o] for o in others if isinstance(o, Symbol)}
            from sympy_extras.core.function import Function
            seq = Function('s')
            found = rsolve_linear(seq(n + 1) - slope.xreplace(known)*seq(n) - rest.xreplace(known), seq(n),
                                  {seq(0): v})
            if found is None or any(t.func == seq for t in found.atoms(AppliedUndef) if isinstance(t, AppliedUndef)):
                return None
            orbit[v] = found
            progress = True
        if not progress:
            return None
    start: Expr
    if init is not None:
        given = [(point, to_expr(value)) for point, value in init.items()]
        if len(given) != 1 or given[0][0].args[0] != Integer(0) or len(given[0][0].args) != len(y.args):
            raise ValueError("the initial value is F(0, x): %s" % (init,))
        point, value = given[0]
        rule = {p: orbit[v] for p, v in zip(point.args[1:], symbols) if isinstance(p, Symbol)}
        if len(rule) != len(symbols):
            raise ValueError("the initial value is F(0, x) at distinct symbols: %s" % (point,))
        replaced = value.xreplace(rule)
        assert isinstance(replaced, Expr)
        start = replaced
    else:
        unknown = y.func(Integer(0), *[orbit[v] for v in symbols])
        assert isinstance(unknown, Expr)
        start = unknown
    if a == Integer(1):
        return start
    k = Dummy('k')
    factor = product(a.subs(n, k), (k, Integer(0), n - 1))
    return to_expr(factor*start)


def _rsolve_linear(equation: Union[Expr, Eq], y: AppliedUndef,
                   init: Optional[dict[AppliedUndef, Union[Expr, int]]]) -> Optional[Expr]:
    """:func:`rsolve_linear` for an equation without symbols named as the
    constants of the solution."""
    coefficients, rhs, n = _parse(equation, y)
    points: Optional[dict[int, Expr]] = None
    if init is not None:
        points = {}
        for point, value in init.items():
            at = point.args[0] if len(point.args) == 1 else None
            if not isinstance(at, Integer):
                raise ValueError("the initial values must be given at integers: %s" % (point,))
            if to_expr(value).has(n):
                # a value depending on the index is not a constant of the
                # solution: substituting it gives a sequence which does not
                # satisfy the recurrence
                raise ValueError("the initial value of %s depends on %s: %s" % (point, n, value))
            points[at.p] = to_expr(value)
    problem = equation.lhs - equation.rhs if isinstance(equation, Eq) else equation
    if coefficients[0] == ZERO:
        # the least shift is above y(n): the first values are free
        return _free_head(coefficients, rhs, n, points, problem)
    return _solution(coefficients, rhs, n, points, problem)


def _solution(coefficients: list[Expr], rhs: Expr, n: Symbol, points: Optional[dict[int, Expr]],
              problem: Expr) -> Optional[Expr]:
    """The solution of :func:`rsolve_linear` with a case for each isolated
    value of the parameters at which the generic one is undefined or no
    longer general (the Casoratian of its fundamental system zero there:
    two characteristic roots which coincide, ``C0 + C1*a**n`` at ``a =
    1``), solved again at the point (:func:`_solution_at`)."""
    found = _generic_solution(coefficients, rhs, n, points)
    if found is None:
        return None
    value, valid, constants, divisors = found
    exprs = coefficients + [rhs] + ([] if points is None else list(points.values()))
    parameters = sorted({s for e in exprs for s in e.free_symbols
                         if isinstance(s, Symbol) and not isinstance(s, Dummy) and s != n}, key=lambda s: s.name)
    if not parameters:
        return value
    from sympy_extras._special_values import Point, points_of_inner_sums, undefined_at, with_special_values
    from sympy_extras.assumptions.ask import Assumptions
    given = points
    # the sums and products are closed forms here, not unevaluated
    # fallbacks: they are masked, so that the poles outside them are found,
    # and the points at which their terms are undefined are candidates
    inner = sorted([s for s in value.atoms(Sum, Product) if isinstance(s, (Sum, Product))], key=str)
    masks: dict[Basic, Basic] = {s: Dummy('s%d' % i) for i, s in enumerate(inner)}
    unmasks: dict[Basic, Basic] = {v: k for k, v in masks.items()}
    masked = to_expr(value.xreplace(masks)) if masks else value
    # the cases of the first values, Eq(n, m), are not branches in the
    # parameters: the special values are those of the last branch and of
    # the values of the cases (the point is degenerate whichever n)
    heads: list[tuple[Expr, Boolean]] = []
    tail = masked
    if isinstance(masked, Piecewise) and masked.args[-1].cond == true \
            and all(pair.cond.free_symbols <= {n} for pair in masked.args[:-1]):
        heads = [(pair.expr, pair.cond) for pair in masked.args[:-1]]
        tail = masked.args[-1].expr

    def unmasked(e: Expr) -> Expr:
        return to_expr(e.xreplace(unmasks)) if unmasks else e

    def compute(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return _solution_at(coefficients, rhs, n, given, problem, point)

    def defined(point: Point) -> bool:
        # the equation itself, and the initial values, defined at the point
        return not undefined_at(problem, point) and not any(undefined_at(v, point) for v in (given or {}).values())

    def degenerate(branch: Expr) -> list[Expr]:
        e = unmasked(branch)
        parts = _casoratian(e, n, [c for c in constants if e.has(c)], valid)
        parts.extend(_vanishing_factors(e, n, [c for c in constants if e.has(c)]))
        # the pivots of the equations of the first values: where one
        # vanishes, a value is free or the constants are not determined
        parts.extend(d for d in divisors if set(parameters) & d.free_symbols)
        for point in points_of_inner_sums(e, parameters):
            if len(point) == 1:
                [(p, v)] = point.items()
                parts.append(p - v)
        # the first values: a rising factorial of a parameter whose length
        # is a negative integer there has poles, RisingFactorial(a + 1, -1)
        # = 1/a at n = 0, which a factor 1/factorial(-1) = 0 next to it
        # hides from the value at generic points (the bug: the solution of
        # (n + 1)*y(n + 2) - (2*n + a + 1)*y(n + 1) + (n + a)*y(n) = 0 with
        # y(0) = 2, y(1) = 0, 2 - 2*RisingFactorial(a + 1, n - 1)/(n - 1)!,
        # had no case a = 0, where it is 0 at n = 0)
        first = set(range(valid + len(coefficients) - 1)) | set((given or {}).keys())
        for m in sorted(first):
            for r in e.xreplace({n: Integer(m)}).atoms(RisingFactorial):
                if isinstance(r, RisingFactorial) and set(parameters) & r.free_symbols:
                    pole = denom(r.doit())
                    if set(parameters) & pole.free_symbols:
                        parts.append(pole)
        powers = branch.atoms(Pow).union(*[h.atoms(Pow) for h, _ in heads])
        for node in sorted(powers, key=str):
            if isinstance(node, Pow) and node.exp.is_negative and set(parameters) & node.base.free_symbols:
                # a denominator: its zeros are candidates whether or not the
                # substitution shows the 0 (at a = b + 1, the denominator
                # a**2 - a*b - 2*a + b + 1 is not expanded to 0)
                parts.append(node.base)
                # a rising factorial (x)_n in it vanishes at x = 0 (and at
                # the negative integers, which are not isolated: not listed)
                for r in node.base.atoms(RisingFactorial):
                    if isinstance(r, RisingFactorial) and isinstance(r.args[0], Expr) \
                            and set(parameters) & r.args[0].free_symbols:
                        parts.append(r.args[0])
        return parts

    if not heads:
        return unmasked(with_special_values(masked, parameters, None, compute, defined, degenerate=degenerate,
                                            max_points=_MAX_POINTS))
    # (a marker, so that no case equal to the last branch merges with it:
    # the cases of the first values go between them)
    marker = Dummy('generic')
    marked = add(tail, marker)
    found_cases = with_special_values(marked, parameters, None, compute, defined, degenerate=degenerate,
                                      max_points=_MAX_POINTS)
    if found_cases == marked:
        return unmasked(masked)
    if not (isinstance(found_cases, Piecewise) and found_cases.args[-1].cond == true
            and found_cases.args[-1].expr == marked and not any(pair.has(marker) for pair in found_cases.args[:-1])):
        return None
    return unmasked(Piecewise(*found_cases.args[:-1], *heads, (tail, true)))


def _casoratian(general: Expr, n: Symbol, constants: list[Symbol], start: int) -> list[Expr]:
    """The Casoratian of the solutions multiplying the ``constants`` in
    ``general``, at ``n = start``, whose zeros are the values of the
    parameters at which they are no longer independent (an empty list
    without constants)."""
    from sympy_extras.solvers._special_values import determinant
    if not constants:
        return []
    rows: list[list[Expr]] = []
    for i in range(len(constants)):
        at = _value(general, n, start + i)
        rows.append([_normal(diff(at, c)) for c in constants])
    return [_normal(determinant(rows))]


def _solution_at(coefficients: list[Expr], rhs: Expr, n: Symbol, points: Optional[dict[int, Expr]],
                 problem: Expr, point: dict[Symbol, Expr]) -> Optional[Expr]:
    """The solution of the recurrence at a point of its parameters,
    ``None`` when there is none in closed form or the initial values
    contradict it there. The coefficients which vanish there are dropped:
    the leading ones lower the order, and when the trailing ones
    ``p_0, ..., p_{k - 1}`` vanish the values ``y(0), ..., y(k - 1)`` are
    free (or given) and ``y(n + k)`` satisfies a recurrence of a lower
    order."""
    at = [_normal(c.subs(point)) for c in coefficients]
    rhs_at = expand(rhs.subs(point))
    points_at = None if points is None else {m: _normal(v.subs(point)) for m, v in points.items()}
    problem_at = problem.subs(point)
    while at and at[-1] == ZERO:
        at.pop()
    if not at:
        return None
    k = 0
    while at[k] == ZERO:
        k += 1
    if points_at and k == 0 and len(at) > 1:
        # the initial values which contradict the recurrence at its first
        # indices, found by running it before solving (the bug: at a = 2
        # and a = -2, where y(0) = 1 contradicts -2**n + a*(a + n)*y(n) +
        # (n - a + 2)*(n + a + 2)*y(n + 1) = 0, the solution took seconds to
        # fail, the budget of the cases ran out, and a = -1, where the
        # generic solution is 0*Sum(... k/(a + 1) ...), got no case)
        try:
            _iterated(at, rhs_at, n, points_at, max(points_at) + 2*len(at) + _QUICK_RUN)
        except ValueError:
            return None
    try:
        if at[0] != ZERO and len(at) > 1:
            return _solution(at, rhs_at, n, points_at, problem_at)
        return _free_head(at, rhs_at, n, points_at, problem_at)
    except ValueError:
        # the initial values contradict the recurrence at the point
        return None


def _free_head(at: list[Expr], rhs_at: Expr, n: Symbol, points_at: Optional[dict[int, Expr]],
               problem_at: Expr) -> Optional[Expr]:
    """The solution of ``sum at[i] y(n + i) = rhs_at`` for ``n >= 0`` when
    the trailing coefficients ``at[0], ..., at[k - 1]`` are zero (or the
    order is zero): the values ``y(0), ..., y(k - 1)`` appear in no
    equation and are free (a constant, or their initial value), ``y(n +
    k)`` satisfies the recurrence of the other coefficients. ``ValueError``
    when the initial values contradict it."""
    k = 0
    while at[k] == ZERO:
        k += 1
    shifted = None if points_at is None else {m - k: v for m, v in points_at.items() if m >= k}
    inner: Optional[Expr]
    if len(at) == k + 1:
        inner = _order_zero(at[k], rhs_at, n, shifted)
    else:
        inner = _solution(at[k:], rhs_at, n, shifted if shifted else None, problem_at)
    if inner is None:
        return None
    if k == 0:
        return inner
    # the free values y(0), ..., y(k - 1) get the constants after those of
    # the solution from y(k) on
    used = {s.name for s in inner.free_symbols if isinstance(s, Symbol)}
    cases: list[PairLike] = []
    index = len(at) - 1 - k
    for m in range(k):
        if points_at is not None and m in points_at:
            cases.append((points_at[m], Eq(n, Integer(m))))
            continue
        while 'C%d' % index in used:
            index += 1
        cases.append((Symbol('C%d' % index), Eq(n, Integer(m))))
        index += 1
    moved = inner.subs(n, n - k)
    if isinstance(moved, Piecewise):
        # (the cases of the free values of an equation of order zero)
        cases.extend(moved.args)
    else:
        cases.append((moved, true))
    return Piecewise(*cases)


def _order_zero(p: Expr, rhs: Expr, n: Symbol, points: Optional[dict[int, Expr]]) -> Optional[Expr]:
    """The solution ``rhs/p`` of ``p(n) y(n) = rhs(n)``: at a nonnegative
    integer zero ``m`` of ``p`` where ``rhs`` vanishes, ``y(m)`` is free (a
    constant, or its initial value), a case of its own; ``None`` when
    ``rhs`` does not vanish there (no solution) or the zeros are not
    found; ``ValueError`` when an initial value differs from it. (The
    bug: ``None`` at any such zero, so that ``a*y(n + 1) = n*(n + 2)*y(n)
    + n`` had no case at ``a = 0``, where ``y(0)`` is free and ``y(n) =
    -1/(n + 2)`` after.)"""
    value = _normal(rhs/p)
    free: list[int] = []
    if p.has(n):
        try:
            zeros = roots(Poly(p, n))
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        free = sorted(r.p for r in zeros if isinstance(r, Integer) and r.p >= 0)
        if any(not _is_zero(_value(rhs, n, m)) for m in free):
            return None
    cases: list[PairLike] = []
    index = 0
    for m in free:
        if points is not None and m in points:
            cases.append((points[m], Eq(n, Integer(m))))
        else:
            cases.append((Symbol('C%d' % index), Eq(n, Integer(m))))
            index += 1
    for m, v in (points or {}).items():
        if m not in free and not _is_zero(_value(value, n, m) - v):
            raise ValueError("the initial values are inconsistent with the recurrence")
    if not cases:
        return value
    cases.append((value, true))
    return Piecewise(*cases)


def _generic_solution(coefficients: list[Expr], rhs: Expr, n: Symbol, points: Optional[dict[int, Expr]]
                      ) -> Optional[tuple[Expr, int, list[Symbol], list[Expr]]]:
    """The solution of :func:`rsolve_linear` for generic values of the
    parameters, the index from which it satisfies the recurrence, the
    constants of the general solution, and the pivots of the equations of
    its first values (:func:`_head_solved`), whose zeros are special
    values of the parameters."""
    from .qrecurr import q_form
    if any(not c.is_rational_function(n) for c in coefficients):
        # coefficients rational in c**n (V309 of the SymPy test dump): the
        # q-difference solver; other coefficients (a mixture of n and c**n,
        # factorials) have no solver here (the bug: ValueError "the
        # coefficients must be rational functions of n")
        form = q_form(coefficients, rhs, n)
        return None if form is None else _q_generic_solution(form, coefficients, rhs, n, points)
    terms = [] if rhs == ZERO else list(Add.make_args(expand(rhs)))
    # the terms with a power 0**(n - m) (a parameter base taken at zero:
    # a**n at a = 0) are nonzero at n = m only: the closed form is that
    # of the other terms, from m + 1 on
    impulses: list[int] = []
    smooth: list[Expr] = []
    for term in terms:
        support = _impulse(term, n)
        if support is None:
            smooth.append(term)
        elif support == -2:
            return None
        elif support >= 0:
            impulses.append(support)
    terms = smooth
    ratios = [_hypergeometric_ratio(term, n) for term in terms]
    context = _context(coefficients + [r for r in ratios if r is not None], n)
    operator = context.operator(coefficients, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    order = operator.order
    avoid = _avoided(coefficients + [rhs], n)
    homogeneous: list[Expr] = []
    # the index from which each solution satisfies the recurrence
    starts: list[int] = [0] + [m + 1 for m in impulses]
    for expr, start in operator.dalembertian_solutions(avoid):
        if operator.checked(expr, ZERO, start):
            closed = _closed_form(expr)
            if _hidden_zeros(closed):
                # wrong values at a family of values of the parameters
                continue
            homogeneous.append(closed)
            starts.append(start)
    if len(homogeneous) < order:
        return None
    particular: Expr = ZERO
    for term, ratio in zip(terms, ratios):
        if ratio is None:
            return None
        found = operator.particular(context.rename(term), context.rename(ratio), avoid)
        if found is None:
            return None
        closed = _closed_form(found[0])
        if _hidden_zeros(closed):
            return None
        particular = particular + closed
        starts.append(found[1])
    constants = [Symbol('C%d' % i) for i in range(order)]
    general = context.restored(particular + add(*[c*h for c, h in zip(constants, homogeneous)]))
    return _general_from(coefficients, rhs, n, points, general, constants, max(starts), order)


def _q_generic_solution(form: QForm, coefficients: list[Expr], rhs: Expr, n: Symbol,
                        points: Optional[dict[int, Expr]]) -> Optional[tuple[Expr, int, list[Symbol], list[Expr]]]:
    """:func:`_generic_solution` for coefficients rational in ``c**n``
    (:mod:`sympy_extras.solvers.qrecurr`): the solutions polynomial in
    ``n`` and rational in ``c**n``, a general solution when they span the
    solutions of the homogeneous equation; ``None`` otherwise."""
    from .qrecurr import q_integer_zeros, q_normalized, q_polynomial_solutions
    order = len(coefficients) - 1
    found = q_polynomial_solutions(form, n)
    if found is None:
        return None
    particular, homogeneous = found
    if len(homogeneous) != order:
        return None
    valid = 0
    for solution in [particular] + homogeneous:
        zeros = q_integer_zeros(denom(together(solution)), n, _MAX_HEAD)
        if zeros is None:
            return None
        valid = max([valid] + [m + 1 for m in zeros])
    if not all(_checked(coefficients, n, h, ZERO, valid) for h in homogeneous) \
            or not _checked(coefficients, n, particular, rhs, valid):
        return None
    constants = [Symbol('C%d' % i) for i in range(order)]
    general = particular + add(*[c*h for c, h in zip(constants, homogeneous)])
    result = _general_from(coefficients, rhs, n, points, general, constants, valid, order)
    if result is None:
        return None
    value = result[0]
    if isinstance(value, Piecewise):
        value = Piecewise(*[(q_normalized(pair.expr, n), pair.cond) for pair in value.args])
    else:
        value = q_normalized(value, n)
    return value, result[1], result[2], result[3]


def _general_from(coefficients: list[Expr], rhs: Expr, n: Symbol, points: Optional[dict[int, Expr]], general: Expr,
                  constants: list[Symbol], valid: int, order: int
                  ) -> Optional[tuple[Expr, int, list[Symbol], list[Expr]]]:
    """The end of :func:`_generic_solution`: the general solution, which
    satisfies the recurrence from ``valid`` on, with its first values and
    fitted to the initial values ``points``."""
    # the closed form is general from ``head_end`` on, where the leading
    # coefficient no longer vanishes (before, the values after a zero of it
    # are free); the values before ``head_end`` come from the recurrence
    head_end = _determined_from(coefficients, n, valid)
    if head_end is None:
        return None
    if points is None:
        if head_end == 0:
            return general, valid, constants, []
        # (the bug: the closed form was returned as it is, its sums from
        # k = 2 on, so that it did not satisfy the recurrence at n = 0, 1)
        head = _head_solved(coefficients, rhs, n, general, constants, head_end)
        return None if head is None else (head[0], head_end, head[2], head[3])
    if not points or head_end == 0:
        return (_fitted(general, n, constants, points), valid, [],
                _vanishing_factors(general, n, constants) + _poles_at(general, n, constants, points))
    # the closed form satisfies the recurrence from ``valid`` on only: the
    # sequence of the initial values is run up to there, the constants
    # fitted on its values from ``valid`` on, and the points before it at
    # which the closed form differs get cases of their own
    sequence = None
    if head_end == valid and min(points) < valid:
        sequence = _iterated(coefficients, rhs, n, points, valid + order - 1)
    if sequence is None:
        # the initial values do not determine the values up to
        # ``head_end``, or come after it: the general solution with its
        # first values, fitted to them (y(n + 1) = n*y(n) + 1 with y(3) =
        # 5 was (n - 1)!*(1 + Sum(1/k!, (k, 1, n - 1))), undefined at n =
        # 0, where y(0) is free)
        headed = _head_solved(coefficients, rhs, n, general, constants, head_end)
        if headed is None:
            return None
        return (_fitted(headed[0], n, headed[1], points), head_end, [],
                headed[3] + _vanishing_factors(general, n, constants) + _poles_at(headed[0], n, headed[1], points))
    later = {m: v for m, v in sequence.items() if m >= valid}
    closed = _fitted(general, n, constants, later)
    cases: list[PairLike] = []
    for m in range(min(points), valid):
        at_m = _value(closed, n, m)
        if at_m.is_finite is False or not _is_zero(at_m - sequence[m]):
            cases.append((sequence[m], Eq(n, Integer(m))))
    poles = _vanishing_factors(general, n, constants) + _poles_at(general, n, constants, later)
    if not cases:
        return closed, valid, [], poles
    cases.append((closed, true))
    return Piecewise(*cases), valid, [], poles


def _vanishing_factors(general: Expr, n: Symbol, constants: list[Symbol]) -> list[Expr]:
    """The factors free of ``n`` of the solutions multiplying the
    ``constants`` in the general solution (linear in them): where the
    parameters make one vanish, that solution is zero wherever it is
    defined, and the general solution is no longer general. (The bug:
    ``1/3 - C0*a*(a + 1)*(a + 2)/((n - a)*(n - a - 1)*(n - a - 2))``,
    the general solution of ``(n - a + 1)*y(n + 1) + (a - n + 2)*y(n) =
    1`` normalised to ``1/3 - C0`` at ``n = 0`` so that its Casoratian
    there is ``1``, had no case at ``a = 0, -1, -2``, where it is ``1/3``
    and ``y(0)`` (``y(0), y(1), y(2)`` at ``a = 0``) are free.)"""
    parts: list[Expr] = []
    for c in constants:
        coefficient = diff(general, c)
        free, _ = coefficient.as_independent(n, as_Add=False)
        top = numer(free)
        if top.free_symbols - set(constants) and top not in parts:
            parts.append(top)
    return parts


def _poles_at(general: Expr, n: Symbol, constants: list[Symbol], points: dict[int, Expr]) -> list[Expr]:
    """The denominators of the values of the general solution at the
    initial ``points`` which depend on more than its constants: where the
    parameters make one vanish, the constants fitted to the values are not
    those of the problem. (The bug: the solution of ``(n - a + 1)*y(n + 1)
    + (a - n + 2)*y(n) = 1`` with ``y(0) = -3/2``, ``1/3 + 11*a*(a + 1)*(a
    + 2)/(6*(n - a)*(n - a - 1)*(n - a - 2))``, the constant over the
    value ``1/(a*(a + 1)*(a + 2))`` of the homogeneous solution at ``n =
    0``, was ``1/3`` at ``a = 0, -1, -2``, where the homogeneous solutions
    are others.)"""
    parts: list[Expr] = []
    for m in sorted(points):
        d = denom(_normal(_value(general, n, m)))
        if d.free_symbols - set(constants) - {n} and d not in parts:
            parts.append(d)
    return parts


def _impulse(term: Expr, n: Symbol) -> Optional[int]:
    """For a term with a factor ``0**e`` whose exponent depends on ``n``:
    ``0`` when the term is nonzero at ``n = 0`` only (``0**n``, the
    exponent zero there and positive after), ``-1`` when it is zero for
    every ``n >= 0`` (``0**(n + 1)``, ``n*0**n``), ``-2`` when it is
    undefined at some (``0**(n - 1)`` at ``n = 0``) or its exponent is
    not of the form ``s*n + t`` with rational ``s > 0`` and ``t``;
    ``None`` without such a factor."""
    zeros = [f for f in Mul.make_args(term) if isinstance(f, Pow) and f.base == ZERO and f.exp.has(n)]
    if not zeros:
        return None
    vanishing = False
    for f in zeros:
        exponent = expand(f.exp)
        slope = _normal(diff(exponent, n))
        offset = _normal(exponent.subs(n, ZERO))
        if exponent.is_polynomial(n) is not True or not isinstance(slope, Rational) or not slope.is_positive \
                or not isinstance(offset, Rational):
            return -2
        if offset.is_negative:
            # a negative exponent at n = 0
            return -2
        if offset.is_positive:
            vanishing = True
    if vanishing:
        return -1
    return -1 if _is_zero(_value(term, n, 0)) else 0


def _determined_from(coefficients: Sequence[Expr], n: Symbol, valid: int) -> Optional[int]:
    """The least index ``start >= valid`` after every nonnegative integer
    zero ``m`` of the leading coefficient (``m + 1`` at least, so that
    from ``start`` on the values ``y(start), ..., y(start + order - 1)``
    determine the sequence); ``None`` when the zeros are not found or
    lie beyond ``_MAX_HEAD``."""
    leading = together(coefficients[-1]).as_numer_denom()[0]
    start = valid
    if leading.has(n):
        from .qrecurr import q_integer_zeros
        in_powers = q_integer_zeros(leading, n, _MAX_HEAD)
        if in_powers is not None:
            # a polynomial in c**n: its zeros at the integers for every c
            return max([start] + [m + 1 for m in in_powers if m >= start])
        try:
            zeros = roots(Poly(leading, n))
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        for r in zeros:
            if isinstance(r, Integer) and r.p >= start:
                start = r.p + 1
    return start if start <= _MAX_HEAD else None


#: the most values before the index from which the closed form of a
#: general solution holds which are computed from the recurrence
_MAX_HEAD: Final[int] = 40


def _head_solved(coefficients: Sequence[Expr], rhs: Expr, n: Symbol, general: Expr, constants: list[Symbol],
                 start: int) -> Optional[tuple[Expr, list[Symbol], list[Symbol], list[Expr]]]:
    """The general solution for every ``n >= 0`` from ``general``, the
    general solution from ``start`` on: the values ``y(0), ...,
    y(start - 1)`` and the constants solve the equations of the recurrence
    at ``n = 0, ..., start - 1`` (with the values of ``general`` from
    ``start`` on), the free unknowns are the constants of the result (a
    value ``y(m)`` which no equation determines, its trailing coefficient
    zero, gets a new constant), and the indices before ``start`` at which
    ``general`` differs get cases of their own. Returns the solution, the
    constants, those of its last branch and the pivots of the equations
    (their zeros are the values of the parameters at which the first
    values are no longer determined so); ``None`` when the equations have
    no solution."""
    order = len(coefficients) - 1
    heads: list[Symbol] = [Dummy('y%d' % m) for m in range(start)]
    unknowns: list[Symbol] = heads + constants
    tail: dict[int, Expr] = {m: _value(general, n, m) for m in range(start, start + order)}
    zeros: dict[Expr, Expr] = {u: ZERO for u in unknowns}
    rows: list[list[Expr]] = []
    for m in range(start):
        left = add(*[_value(c, n, m)*(heads[m + i] if m + i < start else tail[m + i])
                     for i, c in enumerate(coefficients)])
        left = expand(left)
        rows.append([diff(left, u) for u in unknowns] + [_value(rhs, n, m) - left.subs(zeros)])
    divisors: list[Expr] = []
    reduced, pivots = _row_reduce(rows, divisors)
    columns = len(unknowns)
    if columns in pivots:
        return None
    free = [f for f in range(columns) if f not in pivots]
    # the free values get the names of the constants of ``general`` which
    # the equations determine, then those after them
    determined_columns = {unknowns[c] for c in pivots}
    used = {s.name for s in general.free_symbols if isinstance(s, Symbol) and s not in determined_columns}
    names: dict[Symbol, Symbol] = {}
    index = 0
    for f in free:
        if f < start:
            while 'C%d' % index in used:
                index += 1
            names[unknowns[f]] = Symbol('C%d' % index)
            used.add('C%d' % index)
    renaming: dict[Basic, Basic] = {k: v for k, v in names.items()}
    solution: dict[Symbol, Expr] = {}
    for row, column in enumerate(pivots):
        value = reduced[row][columns] - add(*[reduced[row][f]*unknowns[f] for f in free])
        solution[unknowns[column]] = to_expr(_normal(value).xreplace(renaming))
    determined = {c: v for c, v in solution.items() if c in constants}
    closed = to_expr(general.subs(determined)) if determined else general
    cases: list[PairLike] = []
    for m in range(start):
        value_m = solution[heads[m]] if heads[m] in solution else names[heads[m]]
        at_m = _value(closed, n, m)
        if at_m.is_finite is False or at_m.has(ComplexInfinity, NaN) or not _is_zero(at_m - value_m):
            cases.append((value_m, Eq(n, Integer(m))))
    every = [unknowns[f] for f in free if f >= start] + list(names.values())
    every.sort(key=lambda s: s.name)
    left_free = [s for s in every if closed.has(s)]
    if not cases:
        return closed, every, left_free, divisors
    cases.append((closed, true))
    return Piecewise(*cases), every, left_free, divisors


def _fitted(general: Expr, n: Symbol, constants: list[Symbol], points: dict[int, Expr]) -> Expr:
    """The general solution with the constants which give it the values
    ``points`` (``ValueError`` when no constants do); the constants which
    the values leave free stay (the bug: they were set to zero, so that
    ``n*y(n + 1) = (n + 1)*y(n)`` with ``y(0) = 0`` gave ``0`` and lost the
    solutions ``C0*n``)."""
    rows: list[list[Expr]] = []
    zeros: dict[Expr, Expr] = {c: ZERO for c in constants}
    columns = len(constants)
    for at, value in points.items():
        evaluated = _value(general, n, at)
        rows.append([diff(evaluated, c) for c in constants] + [value - evaluated.subs(zeros)])
    if not rows or not constants:
        if any(not _is_zero(row[-1]) for row in rows):
            raise ValueError("the initial values are inconsistent with the recurrence")
        return general
    reduced, pivots = _row_reduce(rows)
    if columns in pivots:
        raise ValueError("the initial values are inconsistent with the recurrence")
    free = [f for f in range(columns) if f not in pivots]
    solution: dict[Expr, Expr] = {}
    for row, column in enumerate(pivots):
        solution[constants[column]] = reduced[row][columns] - add(*[reduced[row][f]*constants[f] for f in free])
    return general.subs(solution)


def _iterated(coefficients: Sequence[Expr], rhs: Expr, n: Symbol, points: dict[int, Expr], last: int
              ) -> Optional[dict[int, Expr]]:
    """The values of the sequence from the least initial point to
    ``last`` (at least), computed by the recurrence ``sum coefficients[i]
    y(n + i) = rhs`` from the initial values; ``None`` when they do not
    determine it (a missing value which the recurrence does not give, its
    leading coefficient zero there). ``ValueError`` when an initial value
    contradicts the recurrence."""
    order = len(coefficients) - 1
    lo = min(points)
    sequence: dict[int, Expr] = {}
    for m in range(lo, lo + order):
        if m not in points:
            return None
        sequence[m] = points[m]
    for m in range(lo, max([last] + list(points)) - order + 1):
        leading = _normal(_value(coefficients[order], n, m))
        rest = add(*[_value(c, n, m)*sequence[m + i] for i, c in enumerate(coefficients[:order])])
        if _is_zero(leading):
            if not _is_zero(_value(rhs, n, m) - rest):
                raise ValueError("the initial values are inconsistent with the recurrence")
            if m + order not in points:
                return None
            sequence[m + order] = points[m + order]
            continue
        value = _normal((_value(rhs, n, m) - rest)/leading)
        if m + order in points and not _is_zero(points[m + order] - value):
            raise ValueError("the initial values are inconsistent with the recurrence")
        sequence[m + order] = value
    return sequence
