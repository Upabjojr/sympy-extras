r"""Linear recurrences with polynomial coefficients: polynomial,
hypergeometric, d'Alembertian and Liouvillian solutions.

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
* :func:`rsolve_hypergeometric`, Petkovšek's algorithm [2]_ with van
  Hoeij's reduction to classes of singularities [4]_: a hypergeometric
  solution has `y(n + 1)/y(n) = z\, a(n)\, c(n + 1) / (b(n)\, c(n))` with
  `a, b, c` monic, `\gcd(a(n), b(n + h)) = 1` for every nonnegative integer
  `h` (the Gosper–Petkovšek form, :func:`gosper_form`); `a` divides
  `p_0(n)`, `b` divides `p_d(n - d + 1)`. Petkovšek tries every pair of
  divisors, exponentially many; up to a rational factor (which `c` and the
  rational solutions of the next step absorb) only the number `g_q` of
  roots of `a` minus that of `b` in each class `q + \mathbb{Z}` of the roots
  of `p_0 p_d` matters, between minus the multiplicity in `p_d` and that in
  `p_0`, with `\sum_q g_q \deg q = D` for a total degree `D` at which two of
  the `\deg p_i + i D` reach their maximum. For each such vector, `a/b`
  a representative of the class and `z` a root of the polynomial made of
  the leading coefficients, the rational solutions of
  `\sum_i z^i P_i(n)\, y(n + i) = 0` (`P_i = p_i(n) \prod_{j < i} a(n + j)
  \prod_{i \le j < d} b(n + j)`) are the polynomial solutions over
  Abramov's universal denominator [5]_. The terms found are grouped into
  similarity classes (two hypergeometric terms are similar when their
  quotient is a rational function) so that the result is a basis. Over
  ``QQ`` the search is made again over ``QQ(sqrt(D))`` when the first or
  the last coefficient has irreducible quadratic factors of discriminant
  `D` (`y(n + 2) - (2n + 1)\, y(n + 1) + (n^2 + 1)\, y(n) = 0` has the
  solutions `(\pm i)^{\overline{n}}`); an extension by several square
  roots or by roots of higher degree is not tried.
* :func:`rsolve_dalembertian`, [1]_: a hypergeometric solution `h` with
  ratio `r` gives `L = \tilde L \circ (N - r)`, and with `y = h \sum z`
  the equation becomes `\tilde L' z = 0` of order `d - 1`, whose
  d'Alembertian solutions are found recursively; the solutions of `L` are
  `h` and the `h \sum_{k < n} z(k)`. Every d'Alembertian solution is
  found, whichever `h` is chosen.
* :func:`rsolve_liouvillian`, Hendriks and Singer [6]_: an irreducible
  operator with a Liouvillian solution is gauge equivalent to `N^m - r(n)`
  [7]_, so it right divides an operator in `N^m`, its left multiple `M`
  with coefficients in `F(n)` at the powers of `N^m` (the first linear
  dependency among the remainders of `N^{mi}` modulo `L`). The sections
  `w(t) = u(mt + j)` of a solution of `M` solve the operator of `M` in `t
  = n/m`, whose hypergeometric solutions are found as above; the solutions
  of `L` among the sums `\sum_{s, j} A_{s, j} [n \equiv j] w_s(n/m)` are
  found by linear algebra on their values, exact products of the ratios
  at rational points. Such a `y` solves `M = B L`, so `L y` solves `B`:
  zero at `\operatorname{ord} B` consecutive indices past the
  singularities of `B` it is zero from there on, which the equations
  cover. The interlacings are tried for `m = 2, \ldots, d` after the
  d'Alembertian solutions, when these are fewer than `d`.
* :func:`rsolve_linear`: the equation written with `y(n + i)`, the
  d'Alembertian solutions as a general solution with constants
  `C_0, C_1, \ldots`, a particular solution when the right-hand side is a
  sum of hypergeometric terms (each term `f_j` has an annihilator
  `N - f_j(n + 1)/f_j(n)`, the operator `(N - \rho_j) \circ L` has a
  d'Alembertian solution `u` with `L u = \kappa f_j`, `\kappa` a constant
  found by evaluating at one point) or a d'Alembertian term (harmonic
  numbers, indefinite sums of hypergeometric terms, nested: the annihilator
  `A` composed of first order factors, the solution of `L y = f` among
  those of `A L`, fitted on values past the singularities of `A`), and
  initial values. With parameters,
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
``Sum`` and powers `z^n` (the interlacings with the indicators of the
classes modulo `m`, ``((-1)**n + 1)/2`` and cosines, and rising
factorials of length `(n - n_j)/m`); they satisfy the recurrence for every `n \ge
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
radical. With parameters and algebraic numbers, or with several algebraic
numbers, :func:`rsolve_linear` writes the roots ``p**(1/q)`` of the primes
of the radicals (``sqrt(6)`` as ``sqrt(2)*sqrt(3)``) and ``I`` as new
parameters, solves over their rational functions and puts them back: a
case ``Eq(a, sqrt(2))`` comes from the case of the parameters made equal,
and the result is checked by the recurrence again. A root `z` outside that field (``(1 + sqrt(5))/2`` for the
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
.. [4] M. van Hoeij, Finite singularities and hypergeometric solutions of
   linear recurrence equations, Journal of Pure and Applied Algebra 139
   (1999) 109–131.
.. [5] S. A. Abramov, Rational solutions of linear difference and
   q-difference equations with polynomial coefficients, Programming and
   Computer Software 21 (1995) 273–278.
.. [6] P. A. Hendriks, M. F. Singer, Solving difference equations in
   finite terms, Journal of Symbolic Computation 27 (1999) 239–259.
.. [7] Y. Cha, M. van Hoeij, Liouvillian solutions of irreducible linear
   difference equations, ISSAC '09, 87–94.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from fractions import Fraction
from typing import Callable, Final, Generic, Optional, Sequence, TypeVar, Union

import mpmath

from sympy_extras._timeout import attempt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, diff, expand
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Float, I, Integer, NaN, Rational, number_from_fraction, pi
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Factorial, RisingFactorial, factorial, rf
from sympy_extras.functions.combinatorial.numbers import Harmonic
from sympy_extras.functions.elementary.piecewise import PairLike, Piecewise
from sympy_extras.functions.elementary.trigonometric import cos
from sympy_extras.functions.special.gamma_functions import Gamma, LowerGamma, UpperGamma
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.functions.special.zeta_functions import LerchPhi, PolyLog, Zeta
from sympy_extras.polys import densearith, densebasic, densetools, euclidtools
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, lcm
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings
from sympy_extras.simplify.gammasimp import gammasimp
from sympy_extras.simplify.radsimp import denom, numer
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.solvers._names import Aside

__all__ = ['rsolve_polynomial', 'rsolve_hypergeometric', 'rsolve_dalembertian', 'rsolve_liouvillian', 'rsolve_linear',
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

    @property
    @abstractmethod
    def rational(self) -> bool:
        """Whether the field is ``QQ``."""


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
    def dalembertian_solutions(self, avoid: set[Symbol], liouvillian: bool = False) -> list[_Solution]: ...

    @abstractmethod
    def checked(self, solution: Expr, rhs: Expr, start: int, count: int = 6) -> bool: ...

    @abstractmethod
    def particular(self, f: Expr, rho: Expr, avoid: set[Symbol]) -> Optional[_Solution]: ...

    @abstractmethod
    def polynomial_particular(self, f: Expr) -> Optional[Expr]:
        """A polynomial solution of ``L y = f`` for a polynomial ``f``
        (renamed), ``None`` when there is none."""

    @abstractmethod
    def particular_annihilated(self, f: Expr, annihilator: Sequence[Expr], first: int, avoid: set[Symbol]
                               ) -> Optional[_Solution]: ...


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

    @property
    def rational(self) -> bool:
        return isinstance(self.F, _RationalField)

    def gosper(self, r: Expr, n: Symbol) -> tuple[Expr, Poly, Poly, Poly]:
        F = self.F
        P, Q = F.rational(self.rename(r), n)
        if not P:
            raise ValueError("the ratio is zero")
        z, a, b, c = _gosper(F, P, Q)
        return (self.restored(F.to_expr(z)), _monic_poly(self.restored(F.expression(a, n)), n),
                _monic_poly(self.restored(F.expression(b, n)), n), _monic_poly(self.restored(F.expression(c, n)), n))


def _geometric_degree(e: Expr, n: Symbol) -> Optional[int]:
    """The degree of ``p`` when ``e`` is ``p(n)*z**n`` (a product of
    factors free of ``n``, of powers of numbers free of ``n`` to exponents
    linear in ``n``, and of a polynomial ``p`` in ``n``), ``None`` for the
    other expressions."""
    degree = 0
    try:
        for factor in Mul.make_args(e):
            if not factor.has(n):
                continue
            if isinstance(factor, Pow) and not factor.base.has(n) and factor.exp.is_polynomial(n) \
                    and Poly(factor.exp, n).degree() == 1:
                continue
            if not factor.is_polynomial(n):
                return None
            degree += Poly(factor, n).degree()
    except (BasePolynomialError, NotImplementedError, ValueError):
        return None
    return degree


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

    def dalembertian_solutions(self, avoid: set[Symbol], liouvillian: bool = False) -> list[_Solution]:
        return _dalembertian_records(self.F, self.polys, self.n, 0, avoid, liouvillian)

    def checked(self, solution: Expr, rhs: Expr, start: int, count: int = 6) -> bool:
        if rhs == ZERO and all(densebasic.dup_degree(p) <= 0 for p in self.polys):
            # constant coefficients: the residual of p(n)*z**n is q(n)*z**n,
            # q a polynomial of the degree of p at most, zero when it is
            # zero at that many points plus one (sympy/sympy#32025 RH6: the
            # zero tests of the residuals of the powers of Cardano's roots
            # at six indices took a minute)
            degree = _geometric_degree(solution, self.n)
            if degree is not None:
                count = min(count, degree + 1)
        return _checked([self.F.expression(p, self.n) for p in self.polys], self.n, solution, rhs, start, count)

    def polynomial_particular(self, f: Expr) -> Optional[Expr]:
        try:
            target = self.F.dense(f, self.n)
        except (ValueError, BasePolynomialError):
            return None
        found = _polynomial_particular(self.F, self.polys, target)
        return None if found is None else self.F.expression(found, self.n)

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
        for u, start in _dalembertian_records(F, operator, n, 0, avoid, True):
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

    def particular_annihilated(self, f: Expr, annihilator: Sequence[Expr], first: int, avoid: set[Symbol]
                               ) -> Optional[_Solution]:
        """A solution ``u`` of ``L u = f`` among the d'Alembertian (and
        Liouvillian) solutions of ``A L``, ``A`` the ``annihilator`` of
        ``f`` (``A f = 0`` from the index ``first`` on): ``L`` maps them to
        solutions of ``A``, and when they are all the solutions of ``A L``
        it maps them onto those of ``A`` (of the dimension ``s``, the order
        of ``A``), among which ``f``. The combination is fitted on ``s``
        values (and a few more) past the zeros of the leading coefficient
        of ``A``: ``L u - f`` solves ``A``, so that it is zero from there
        on, and it is checked at the indices before."""
        F, n, K = self.F, self.n, self.F.K
        try:
            A = _coefficient_polys(F, list(annihilator), n)
        except ValueError:
            return None
        if len(A) < 2:
            return None
        composed: list[list[T]] = [[] for _ in range(len(A) + len(self.polys) - 1)]
        for i, a in enumerate(A):
            for j, p in enumerate(self.polys):
                composed[i + j] = densearith.dup_add(composed[i + j], densearith.dup_mul(a, _shift(p, i, K), K), K)
        operator = _normalized(F, composed)
        if len(operator) != len(composed):
            return None
        solutions = _dalembertian_records(F, operator, n, 0, avoid, True)
        if len(solutions) < len(operator) - 1:
            return None
        coefficients = [F.expression(p, n) for p in self.polys]
        s = len(A) - 1
        start = max([first] + [u_start for _, u_start in solutions])
        last = _last_integer_root(F.expression(A[-1], n), n)
        fitted_from = max(start, 0 if last is None else last + 1)
        rows: list[list[Expr]] = []
        values: list[Expr] = []
        for at in range(fitted_from, fitted_from + s + 2):
            rows.append([_normal(add(*[_value(c, n, at)*_value(u, n, at + i) for i, c in enumerate(coefficients)]))
                         for u, _ in solutions])
            values.append(_normal(_value(f, n, at)))
        weights = _solve_linear(rows, values, len(solutions))
        if weights is None:
            return None
        candidate = add(*[w*u for w, (u, _) in zip(weights, solutions) if w != ZERO])
        checked = attempt(lambda: _checked(coefficients, n, candidate, f, start, fitted_from - start + s + 4),
                          settings.timeout, native=True)
        return (candidate, start) if checked is True else None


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
# floats

def _float_rule(exprs: Sequence[Expr]) -> tuple[dict[Basic, Basic], int]:
    """The floats of the expressions, each mapped to the rational number it
    stores, and their largest precision in decimal digits (``0`` without
    floats). A recurrence with floats is solved as the recurrence of these
    rational numbers, and the numbers of its solution are written back as
    floats of that precision (docs/conventions.md, "Floats in
    recurrences"), as ``apart`` and the matrices do (sympy/sympy#32025 PR4,
    PR5: the floats were no rational functions of ``n`` to the field of the
    coefficients, ``ValueError`` or ``None``)."""
    rule: dict[Basic, Basic] = {}
    digits = 0
    for e in exprs:
        for atom in e.atoms(Float):
            if isinstance(atom, Float):
                rule[atom] = number_from_fraction(atom.as_fraction())
                digits = max(digits, atom.dps)
    return rule, digits


def _exact_coefficients(coefficients: Coefficients) -> tuple[list[Expr], int]:
    """The coefficients with their floats made exact (:func:`_float_rule`)
    and the precision to write the solutions back with (``0`` without
    floats)."""
    exprs = [to_expr(c) for c in coefficients]
    rule, digits = _float_rule(exprs)
    return ([e.subs(rule) for e in exprs], digits) if rule else (exprs, 0)


def _with_floats(e: Expr, digits: int) -> Expr:
    """``e`` with its numbers written as floats of ``digits`` digits, for a
    problem given with floats (``digits > 0``)."""
    return e.evalf(digits) if digits else e


# ---------------------------------------------------------------------------
# polynomial solutions

def _degree_bound(F: _Field[T], polys: Sequence[list[T]], rhs_degree: int = -1) -> Optional[int]:
    """The largest possible degree of a polynomial solution of the
    recurrence, or ``None`` when there is none. ``L[n**e]`` has,
    generically, the degree ``D + e - k`` where ``k`` is the index of the
    first of the polynomials ``b_k(e) = sum_j (sum_i a_{i, D-k+j} i**j)
    binomial(e, j)`` which is not identically zero (``a_{ij}`` the
    coefficient of ``n**j`` in ``p_i``); the degree is lower exactly at the
    roots of ``b_k``. With a polynomial right-hand side of the degree
    ``rhs_degree`` (``-1``: none), a solution of a degree ``e`` which is no
    root has ``D + e - k = rhs_degree``."""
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
            if rhs_degree >= 0 and rhs_degree - D + k >= 0:
                candidates.append(rhs_degree - D + k)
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


def _polynomial_particular(F: _Field[T], polys: Sequence[list[T]], target: list[T]) -> Optional[list[T]]:
    """A polynomial solution of ``L y = target`` (a polynomial), ``None``
    when there is none: the coefficients of ``y`` up to the degree bound
    by linear algebra, the column of the right-hand side appended."""
    K = F.K
    bound = _degree_bound(F, polys, densebasic.dup_degree(target))
    if bound is None:
        return None
    images = [_image_of_power(F, polys, j) for j in range(bound + 1)]
    height = max([densebasic.dup_degree(p) for p in images + [target] if p] + [0]) + 1
    rows = [[_coeff(image, e, K) for image in images] + [_coeff(target, e, K)] for e in range(height)]
    for v in K.nullspace(rows, bound + 2):
        last = v[-1]
        if not K.is_zero(last):
            # sum v_j L[n**j] + last*target = 0
            return densebasic.dup_strip([K.neg(K.quo(c, last)) for c in reversed(v[:-1])], K)
    return None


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
    exprs, digits = _exact_coefficients(coefficients)
    context = _context(exprs, n)
    operator = context.operator(exprs, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    return [_with_floats(context.restored(e), digits) for e in operator.polynomial_solutions()]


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
        if not _bound_symbols_only(expr):
            return _merged_sums(expr)  # the symbolic summation of nested sums took minutes
        # without parameters: the innermost sums one at a time (the
        # harmonic numbers of the particular solutions for a right-hand
        # side in harmonic(n)), then the whole if they are all gone
        inner = expr.replace(lambda e: isinstance(e, Sum) and not e.function.has(Sum), _inner_closed_form)
        if not isinstance(inner, Expr):
            return _merged_sums(expr)
        if any(isinstance(s, Sum) and s.function.has(Sum) for s in inner.atoms(Sum)):
            return _merged_sums(inner)
        expr = inner
        if not expr.has(Sum):
            return expr
    from_one = expr.replace(lambda e: isinstance(e, Sum), _from_one)
    forms = [expr] + ([from_one] if isinstance(from_one, Expr) else [])
    # the summation has no time limit of its own (the bug: the closed form
    # of the particular solution of y(n + 1) = (n + a + 1)*y(n) + (-1)**n
    # ran for 699 s, in mpmath's lower incomplete gamma function)
    found = attempt(lambda: _first_closed_form(forms), settings.timeout, native=True)
    return found if found is not None else _merged_sums(expr)


def _bound_symbols_only(expr: Expr) -> bool:
    """Whether the only free symbol of ``expr`` is the index of the
    recurrence (at most one free symbol, the summation indices bound)."""
    return len(expr.free_symbols) <= 1


def _inner_closed_form(s: Basic) -> Basic:
    """The closed form of the sum ``s`` (without sums inside) within the
    time limit, ``s`` itself when there is none."""
    if not isinstance(s, Sum):
        return s
    forms: list[Expr] = [s]
    shifted = _from_one(s)
    if isinstance(shifted, Expr) and shifted != s:
        forms.append(shifted)
    found = attempt(lambda: _first_closed_form(forms), settings.timeout, native=True)
    return found if found is not None else s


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


#: a hypergeometric term ``c(n) z**n prod a(k)/prod b(k)`` as the
#: expressions ``(c, z, a, b)`` (polynomials in ``n`` and ``z``)
_Core = tuple[Expr, Expr, Expr, Expr]


class _Hyper(ABC):
    """A hypergeometric solution with the first index from which it is
    defined, its ``core`` (the polynomials of its Gosper-Petkovšek form,
    from which its form with gamma functions is built, defined at every
    complex ``n``), and the d'Alembertian reduction by it."""

    def __init__(self, expr: Expr, start: int, core: _Core) -> None:
        self.expr: Final[Expr] = expr
        self.start: Final[int] = start
        self.core: Final[_Core] = core

    @abstractmethod
    def reduced_solutions(self, n: Symbol, depth: int, avoid: set[Symbol], liouvillian: bool) -> list[_Solution]:
        """The d'Alembertian solutions of the reduced operator;
        ``NotImplementedError`` when it lives over a field without a
        factorisation."""


class _HyperOver(_Hyper, Generic[T]):
    """A hypergeometric solution of the operator ``polys`` over ``F``,
    with its ratio ``num/den``."""

    def __init__(self, F: _Field[T], polys: list[list[T]], num: list[T], den: list[T], expr: Expr, start: int,
                 core: _Core) -> None:
        super().__init__(expr, start, core)
        self.F: Final[_Field[T]] = F
        self.polys: Final[list[list[T]]] = polys
        self.num: Final[list[T]] = num
        self.den: Final[list[T]] = den

    def reduced_solutions(self, n: Symbol, depth: int, avoid: set[Symbol], liouvillian: bool) -> list[_Solution]:
        reduced = _reduced_operator(self.F, self.polys, self.num, self.den)
        return _dalembertian_records(self.F, reduced, n, depth, avoid, liouvillian)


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
                                          _simplified(G.expression(own_c, n)*pow(expr, n)*own), own_start,
                                          (G.expression(own_c, n), expr, G.expression(own_a, n),
                                           G.expression(own_b, n))))
            except NotImplementedError:
                value = _simplified(G.expression(member, n)*pow(expr, n)*products)
                records.append(_HyperOver(G, operator, num, den, value, start,
                                          (G.expression(member, n), expr, F.expression(core_a, n),
                                           F.expression(core_b, n))))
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
    exprs, digits = _exact_coefficients(coefficients)
    context = _context(exprs, n)
    operator = context.operator(exprs, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    return [_with_floats(expr, digits)
            for expr, _ in _solution_records(context, exprs, n, _avoided(exprs, n), 'hypergeometric')]


def _split_context(exprs: Sequence[Expr], n: Symbol) -> Optional[_Context]:
    """For rational coefficients, the quadratic field ``QQ(sqrt(D))`` in
    which the irreducible factors of the trailing and leading coefficients
    split, when they are all of degree two with discriminants ``D`` times
    squares: the hypergeometric solutions whose ratio has a factor ``n -
    alpha`` for one root ``alpha`` of such a factor and not for its
    conjugate (``RisingFactorial(-I, n)`` and ``RisingFactorial(I, n)``,
    solutions of ``y(n + 2) - (2 n + 1) y(n + 1) + (n**2 + 1) y(n) = 0``)
    are found over it only. ``None`` when there are no such factors, or
    factors of a higher degree, or several quadratic fields (not
    searched)."""
    nonzero = [e for e in exprs if e != ZERO]
    if len(nonzero) < 2:
        return None
    squarefree: Optional[int] = None
    for e in (nonzero[0], nonzero[-1]):
        numerator = together(e).as_numer_denom()[0]
        try:
            _, factors = Poly(numerator, n).factor_list()
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        for g, _ in factors:
            degree = g.degree()
            if degree <= 1:
                continue
            if degree > 2:
                return None
            a, b, c = [QQ.from_expr(v) for v in g.all_coeffs()]
            discriminant = b*b - 4*a*c
            scaled = discriminant.numerator*discriminant.denominator
            part = -1 if scaled < 0 else 1
            for p, multiplicity in factorint(abs(scaled)).items():
                if multiplicity % 2:
                    part *= p
            if squarefree is not None and squarefree != part:
                return None
            squarefree = part
    if squarefree is None or squarefree == 1:
        return None
    alpha = I if squarefree == -1 else sqrt(Integer(squarefree))
    return _FieldContext(_NumberField(AlgebraicField([Fraction(1), Fraction(0), Fraction(-squarefree)], alpha)))


def _merged_records(found: list[_Solution], extra: list[_Solution], coefficients: Sequence[Expr], n: Symbol
                    ) -> list[_Solution]:
    """``found`` and the solutions of ``extra`` independent of them and of
    one another (their values at ``d`` consecutive indices from the last
    start, past the integer zeros of the leading coefficient)."""
    d = len(coefficients) - 1
    records = found + extra
    if not extra or not records:
        return found
    last = _last_integer_root(coefficients[d], n)
    start = max([r[1] for r in records] + [-1 if last is None else last]) + 1
    chosen: list[_Solution] = []
    rows: list[list[Expr]] = []
    for record in records:
        if len(chosen) >= d:
            break
        values = [_value(record[0], n, at) for at in range(start, start + d)]
        if any(v.is_finite is False for v in values):
            continue
        if _numerically_independent(rows + [values]) or _rank(rows + [values]) > len(rows):
            rows.append(values)
            chosen.append(record)
    return chosen


def _solution_records(context: _Context, exprs: Sequence[Expr], n: Symbol, avoid: set[Symbol], kind: str
                      ) -> list[_Solution]:
    """The solutions of the recurrence of the coefficients ``exprs`` of
    the ``kind`` ``'hypergeometric'``, ``'dalembertian'`` or
    ``'liouvillian'``, checked by substitution, as expressions in the
    symbols of the problem; over ``QQ``, those over the quadratic field of
    :func:`_split_context` too when the ones over ``QQ`` are fewer than the
    order."""
    def search(c: _Context) -> list[_Solution]:
        operator = c.operator(exprs, n)
        if kind == 'hypergeometric':
            records = operator.hypergeometric_solutions(avoid)
        else:
            records = operator.dalembertian_solutions(avoid, kind == 'liouvillian')
        return [(c.restored(expr), start) for expr, start in records if operator.checked(expr, ZERO, start)]

    found = search(context)
    order = context.operator(exprs, n).order
    if len(found) < order and context.rational:
        split = _split_context(exprs, n)
        if split is not None:
            found = _merged_records(found, search(split), exprs, n)
    return found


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


def _dalembertian_records(F: _Field[T], polys: list[list[T]], n: Symbol, depth: int, avoid: set[Symbol],
                          liouvillian: bool = False) -> list[_Solution]:
    """The d'Alembertian solutions (a basis of them, see
    :func:`rsolve_dalembertian`); with ``liouvillian``, the interlacings of
    hypergeometric terms as well (:func:`_liouvillian_records`), and the
    sums over them which the reductions by hypergeometric solutions
    give."""
    hyper = _hypergeometric_records(F, polys, n, depth, avoid)
    records: list[_Solution] = [(h.expr, h.start) for h in hyper]
    order = len(polys) - 1
    if hyper and 1 < order and len(hyper) < order:
        # the hypergeometric solutions come first; the sums h sum z add the
        # directions the hypergeometric ones do not span (by the first
        # solution whose reduced operator is over a field with a
        # factorisation)
        k = _index(depth, avoid)
        for h in hyper:
            try:
                reduced = h.reduced_solutions(n, depth + 1, avoid, liouvillian)
            except NotImplementedError:
                continue
            for z, z_start in reduced:
                lower = max(h.start, z_start)
                records.append((h.expr*Sum(z.subs(n, k), (k, Integer(lower), n - 1)), lower))
            break
    # (the bug: three hypergeometric solutions of an equation of order
    # two, (1 - n/3)*(n + 1)! and 5/4 of it from n = 3 on: similar terms
    # whose quotient q(n + 1)/q(n) of ratios has a q which is no
    # polynomial, in two similarity classes)
    chosen = _independent(F, records, polys, n)
    if liouvillian and 1 < order and len(chosen) < order:
        chosen = _independent(F, chosen + _liouvillian_records(F, polys, n, depth, avoid), polys, n)
    return chosen


# ---------------------------------------------------------------------------
# Liouvillian solutions: interlacings of hypergeometric terms

def _times_shift(remainder: list[Expr], coefficients: Sequence[Expr], n: Symbol) -> list[Expr]:
    """The remainder of the right division by ``L`` (the ``coefficients``)
    of ``N`` times the operator of order below ``d`` whose coefficients are
    ``remainder``: ``N**d`` is replaced by ``N**d - L/p_d``."""
    d = len(coefficients) - 1
    shifted = [_normal(c.subs(n, n + 1)) for c in remainder]
    top = shifted[-1]
    result = [ZERO, *shifted[:-1]]
    if top != ZERO:
        result = [_normal(r - top*coefficients[i]/coefficients[d]) for i, r in enumerate(result)]
    return result


def _first_dependency(columns: Sequence[list[Expr]]) -> Optional[list[Expr]]:
    """The polynomial coefficients ``c_0, ..., c_e`` (``e`` the last column)
    of a dependency of the columns when the first ``e`` are independent and
    the last one depends on them; ``None`` when the columns are
    independent."""
    e = len(columns) - 1
    height = len(columns[0])
    reduced, pivots = _row_reduce([[columns[i][j] for i in range(e + 1)] for j in range(height)])
    if len(pivots) == e + 1:
        return None
    vector: list[Expr] = [ONE if i == e else ZERO for i in range(e + 1)]
    for row, column in enumerate(pivots):
        vector[column] = _normal(-reduced[row][e])
    common: Expr = ONE
    for v in vector:
        common = lcm(common, denom(together(v)))
    return [_normal(v*common) for v in vector]


def _left_multiple(coefficients: Sequence[Expr], n: Symbol, m: int) -> Optional[list[Expr]]:
    """The coefficients ``[c_0, ..., c_e]``, polynomials in ``n``, of the
    left multiple ``sum c_i(n) N**(m i)`` of ``L = sum p_i(n) N**i`` of the
    least order ``e`` in ``N**m``: the remainders of the right divisions of
    ``1, N**m, N**(2 m), ...`` by ``L`` (of order below ``d``, so that
    ``d + 1`` of them are dependent: ``e <= d``) until they are dependent
    over the rational functions. Every solution of ``L`` is one of it."""
    d = len(coefficients) - 1
    remainder: list[Expr] = [ONE if j == 0 else ZERO for j in range(d)]
    powers: list[list[Expr]] = [remainder]
    for step in range(1, m*d + 1):
        remainder = _times_shift(remainder, coefficients, n)
        if step % m:
            continue
        powers.append(remainder)
        found = _first_dependency(powers)
        if found is not None:
            return found
    return None


def _lclm(A: Sequence[Expr], B: Sequence[Expr], n: Symbol) -> Optional[list[Expr]]:
    """The least common left multiple of the operators ``A`` and ``B``
    (their coefficients), with polynomial coefficients: the first
    dependency of the pairs of remainders of ``N**k`` by ``A`` and by
    ``B``, which vanishes on the solutions of both."""
    a, b = len(A) - 1, len(B) - 1
    left: list[Expr] = [ONE if j == 0 else ZERO for j in range(a)]
    right: list[Expr] = [ONE if j == 0 else ZERO for j in range(b)]
    columns: list[list[Expr]] = [left + right]
    for _ in range(a + b):
        left = _times_shift(left, A, n)
        right = _times_shift(right, B, n)
        columns.append(left + right)
        found = _first_dependency(columns)
        if found is not None:
            return found
    return None


def _composed(A: Sequence[Expr], B: Sequence[Expr], n: Symbol) -> list[Expr]:
    """The coefficients of ``A B`` (``sum a_i(n) b_j(n + i) N**(i + j)``),
    cleared of denominators."""
    out: list[Expr] = [ZERO]*(len(A) + len(B) - 1)
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            out[i + j] = out[i + j] + a*b.subs(n, n + i)
    out = [_normal(c) for c in out]
    common: Expr = ONE
    for c in out:
        common = lcm(common, denom(together(c)))
    return [_normal(c*common) for c in out]


def _annihilator(f: Expr, n: Symbol, depth: int = 0) -> Optional[tuple[list[Expr], int]]:
    """An operator ``A`` (its coefficients, polynomials in ``n``) with ``A f
    = 0`` for ``n`` from the index returned on, for a d'Alembertian ``f``:
    a hypergeometric term ``h`` gives ``N - h(n + 1)/h(n)``; ``h(n) S(n)``
    with ``S`` an indefinite sum ``Sum(g(k), (k, lo, n + c))`` (``lo`` and
    the integer ``c`` free of ``n``, ``g`` free of ``n``) or a harmonic
    number ``harmonic(n + c, r)`` gives ``A' (d(n) N - u(n))``, ``u/d``
    the ratio ``h(n + 1)/h(n)`` and ``A'`` the annihilator of ``(d(n) N -
    u(n)) h S = d(n) h(n + 1) g(n + c + 1)``; a sum of such terms the
    least common left multiple of theirs.
    ``None`` for the other expressions (products of sums, sums whose
    summand depends on ``n``). The telescoping ``S(n + 1) - S(n) = g(n + c
    + 1)`` holds once ``n + c + 1 >= lo``: the index returned is the
    first."""
    if depth > _MAX_NESTING:
        return None
    terms = Add.make_args(expand(f))
    if len(terms) > 1:
        result: Optional[list[Expr]] = None
        first = 0
        for term in terms:
            found = _annihilator(term, n, depth + 1)
            if found is None:
                return None
            first = max(first, found[1])
            result = found[0] if result is None else _lclm(result, found[0], n)
            if result is None:
                return None
        return None if result is None else (result, first)
    term = terms[0]
    if not term.has(n):
        return ([-ONE, ONE], 0) if term != ZERO else None
    factors = list(Mul.make_args(term))
    sums = [g for g in factors if g.has(Sum, Harmonic) and g.has(n)]
    if not sums:
        ratio = _hypergeometric_ratio(term, n)
        if ratio is None:
            return None
        numerator, denominator = together(ratio).as_numer_denom()
        return [-numerator, denominator], 0
    if len(sums) != 1:
        return None
    S = sums[0]
    h = mul(*[g for g in factors if g is not S])
    ratio_h: Optional[Expr] = ONE if not h.has(n) else _hypergeometric_ratio(h, n)
    if ratio_h is None or h.has(Sum, Harmonic):
        return None
    if isinstance(S, Sum) and len(S.limits) == 1:
        k, lo, hi = S.limits[0]
        c = _normal(hi - n)
        if lo.has(n) or not isinstance(c, Integer) or S.function.has(n):
            return None
        step = S.function.subs(k, n + c + 1)
        first = int(lo.p) - c.p - 1 if isinstance(lo, Integer) else 0
    elif isinstance(S, Harmonic):
        c = _normal(S.args[0] - n)
        r = S.args[1] if len(S.args) > 1 else ONE
        if not isinstance(c, Integer) or r.has(n):
            return None
        step = pow(n + c + 1, -r)
        first = -c.p
    else:
        return None
    # (d(n) N - u(n)) (h S) = d(n) h(n + 1) g(n + c + 1), the ratio of h
    # u/d in lowest terms (the bug: the factor d(n) was left out, so that
    # the annihilator of n*harmonic(n) was (n + 1)*(N - 1)**2)
    numerator, denominator = together(ratio_h).as_numer_denom()
    inner = _annihilator(denominator*h.subs(n, n + 1)*step, n, depth + 1)
    if inner is None:
        return None
    return _composed(inner[0], [-numerator, denominator], n), max(0, first, inner[1])


#: the most levels of nested sums in a right-hand side whose annihilator
#: is built
_MAX_NESTING: Final[int] = 6


def _indicator(n: Symbol, j: int, m: int) -> Expr:
    """``1`` when ``n = j mod m``, ``0`` otherwise, for integer ``n``: the
    mean of the ``m``-th roots of unity to the power ``n - j``, written
    with ``(-1)**(n - j)`` and cosines (``(1 + 2*cos(2*pi*(n - 1)/3))/3``
    for ``m = 3``, ``j = 1``)."""
    r = n - j
    terms: list[Expr] = [ONE]
    for l in range(1, (m - 1)//2 + 1):
        terms.append(2*cos(2*pi*l*r/m))
    if m % 2 == 0:
        terms.append(pow(-ONE, r))
    return add(*terms)/m


class _Interlaced:
    """A hypergeometric solution ``w(t) = c(t) z**t prod Gamma(t -
    alpha)**e_alpha`` of the operator of the sections in ``t = n/m``
    (``alpha`` the roots of ``a``, ``e_alpha`` their multiplicities, of
    ``b`` negated), its ratio ``w(t + 1)/w(t)``, and the least index from
    which ``w(n/m)`` and the ratios at ``t = n/m`` are defined and nonzero
    (the rational roots ``alpha`` and those of ``c(t)``, ``c(t + 1)`` give
    the poles and zeros)."""

    def __init__(self, c: Expr, z: Expr, roots_: list[tuple[Expr, int]], ratio: Expr, start: int) -> None:
        self.c: Final[Expr] = c
        self.z: Final[Expr] = z
        self.roots: Final[list[tuple[Expr, int]]] = roots_
        self.ratio: Final[Expr] = ratio
        self.start: Final[int] = start

    def section(self, n: Symbol, t: Symbol, m: int, first: int) -> Expr:
        """``w(n/m)/w(first/m)``, written with rising factorials of length
        ``(n - first)/m``: exact at the indices of the class of ``first``
        (``RisingFactorial(1/2, k)``, no ``gamma(1/2)``)."""
        length = (n - first)/m
        base = Rational(first, m)
        value: Expr = cancel(self.c.subs(t, n/m)/self.c.subs(t, base))*pow(self.z, length)
        for alpha, e in self.roots:
            value = value*pow(rf(base - alpha, length), Integer(e))
        return value


def _interlaced_term(core: _Core, t: Symbol, m: int) -> Optional[_Interlaced]:
    """:class:`_Interlaced` of the hypergeometric term of ``core`` in the
    variable ``t``; ``None`` when the roots of ``a`` or ``b`` are not all
    found."""
    c, z, a, b = core
    ratio: Expr = z*c.subs(t, t + 1)/c
    rational: list[Rational] = []
    found_roots: list[tuple[Expr, int]] = []
    for polynomial, sign in ((a, 1), (b, -1)):
        if not polynomial.has(t):
            continue
        try:
            found = roots(Poly(polynomial, t))
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        if not isinstance(found, dict) or sum(found.values()) != Poly(polynomial, t).degree():
            return None
        for root, multiplicity in found.items():
            found_roots.append((root, sign*multiplicity))
            ratio = ratio*pow(t - root, Integer(sign*multiplicity))
            if isinstance(root, Rational):
                rational.append(root)
    for polynomial in (c, c.subs(t, t + 1)):
        if polynomial.has(t):
            try:
                found = roots(Poly(polynomial, t))
            except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
                return None
            rational.extend(r for r in found if isinstance(r, Rational))
    start = 0
    for r in rational:
        # a pole or a zero of the ratio at t = r: n = m*r, and every n
        # below it in the class
        start = max(start, (m*r.p)//r.q + 1)
    return _Interlaced(c, z, found_roots, cancel(ratio), start)


def _liouvillian_records(F: _Field[T], polys: list[list[T]], n: Symbol, depth: int, avoid: set[Symbol]
                         ) -> list[_Solution]:
    """The solutions of the recurrence which are interlacings of
    hypergeometric terms (Hendriks and Singer [5]_): for ``m = 2, ...,
    d``, every solution is one of the left multiple ``M`` of the
    recurrence in ``N**m`` (:func:`_left_multiple`), whose solutions are
    the sequences whose ``m`` sections ``y(m k + j)`` solve recurrences in
    ``k``; the hypergeometric solutions of the sections are the
    ``w(k + j/m)`` for the hypergeometric solutions ``w(t)`` of ``M`` in
    ``t = n/m`` (a solution ``v(k)`` of the section ``j`` gives the
    solution ``v(t - j/m)``, of a rational ratio). The solutions of the
    recurrence in their span are found by linear algebra on the values of
    the sections (:func:`_interlacings`). An irreducible operator of order
    ``m`` with a Liouvillian solution is gauge equivalent to ``N**m + r``
    (Hendriks and Singer; Cha and van Hoeij [6]_), so that its solutions
    are combinations of shifts of interlacings, whose sections are sums of
    hypergeometric terms which solve the sections of ``M`` one by one: the
    Liouvillian solutions of the irreducible right factors of the
    recurrence are all found (over the field of its coefficients, with the
    roots ``z`` adjoined)."""
    d = len(polys) - 1
    coefficients = [F.expression(p, n) for p in polys]
    found: list[_Solution] = []
    for m in range(2, d + 1):
        multiple = _left_multiple(coefficients, n, m)
        if multiple is None:
            continue
        sections = _coefficient_polys(F, [c.subs(n, m*n) for c in multiple], n)
        sections = _normalized(F, sections)
        if len(sections) < 2:
            continue
        terms: list[_Interlaced] = []
        for h in _hypergeometric_records(F, sections, n, depth, avoid):
            interlaced = _interlaced_term(h.core, n, m)
            if interlaced is not None:
                terms.append(interlaced)
        if terms:
            found.extend(_interlacings(coefficients, n, m, terms, multiple))
    return found


def _interlacings(coefficients: Sequence[Expr], n: Symbol, m: int, terms: Sequence[_Interlaced],
                  multiple: Sequence[Expr]) -> list[_Solution]:
    """The solutions ``y(n) = sum A_{s, j} [n = j mod m] w_s(n/m)/w_s(n_j/m)``
    of the recurrence, ``n_j`` the first index of the class ``j`` modulo
    ``m`` from the start on, the indicator ``[n = j mod m]`` written ``sum
    omega**(l (n - j))/m``, ``omega = exp(2 pi I/m)``, and the quotient of
    the values of ``w_s`` with rising factorials of length ``(n -
    n_j)/m`` (exact at the indices of the class: the unknowns ``A`` are
    values of the solution, no ``gamma(1/3)`` comes in). A basis of the
    solutions in reduced echelon form in the ``A``. The unknowns solve the
    recurrence at the indices from the start on: its values there are
    those of the sections, products of the ratios at rational points
    (exact). Such a ``y`` solves ``M = B L``, so that ``L y`` solves ``B``
    (of order ``m e - d``): zero at ``m e - d`` consecutive indices past the
    poles of the coefficients of ``B`` and the zeros of its leading one, it
    is zero from there on; the equations run past those indices, and the
    solutions satisfy the recurrence at every index from the start on."""
    d = len(coefficients) - 1
    e = len(multiple) - 1
    quotient = _right_quotient(multiple, m, coefficients, n)
    if quotient is None:
        return []
    start = max(t.start for t in terms)
    for c in (coefficients[d], multiple[e]):
        last = _last_integer_root(c, n)
        if last is not None:
            start = max(start, last + 1)
    # the index past which the recurrence B propagates the zeros
    propagated = start
    for q in quotient:
        numerator, denominator = together(q).as_numer_denom()
        for p in ([denominator, numerator] if q is quotient[-1] else [denominator]):
            last = _last_integer_root(p, n)
            if last is not None:
                propagated = max(propagated, last + 1)
    count = len(terms)*m
    last_row = max(propagated + m*e - d, start + count + 2) + m
    # the values of each section, normalised at its first point from the start
    values: list[dict[int, Expr]] = []
    first: list[dict[int, int]] = []
    for term in terms:
        table: dict[int, Expr] = {}
        firsts: dict[int, int] = {}
        for at in range(start, last_row + d + 1):
            j = at % m
            if j not in firsts:
                firsts[j] = at
                table[at] = ONE
            else:
                table[at] = _normal(table[at - m]*term.ratio.subs(n, Rational(at - m, m)))
        values.append(table)
        first.append(firsts)
    rows: list[list[Expr]] = []
    for at in range(start, last_row + 1):
        row: list[Expr] = [ZERO]*count
        for i, c in enumerate(coefficients):
            point = at + i
            p = _value(c, n, at)
            for s in range(len(terms)):
                column = s*m + point % m
                row[column] = row[column] + p*values[s][point]
        rows.append([_normal(v) for v in row])
    reduced, pivots = _row_reduce(rows)
    free = [f for f in range(count) if f not in pivots]
    if not free:
        return []
    indicators = [_indicator(n, j, m) for j in range(m)]
    # (the cores of the terms are written in n for t)
    sections = [[indicators[j]*term.section(n, n, m, first[s][j]) for j in range(m)]
                for s, term in enumerate(terms)]
    solutions: list[_Solution] = []
    for f in free:
        A: list[Expr] = [ZERO]*count
        A[f] = ONE
        for index, column in enumerate(pivots):
            A[column] = -reduced[index][f]
        total = add(*[A[s*m + j]*sections[s][j] for s in range(len(terms)) for j in range(m) if A[s*m + j] != ZERO])
        solutions.append((total, start))
    return solutions


def _right_quotient(multiple: Sequence[Expr], m: int, coefficients: Sequence[Expr], n: Symbol
                    ) -> Optional[list[Expr]]:
    """The coefficients of ``B`` with ``sum multiple[i] N**(m i) = B L``,
    ``L`` the recurrence of the ``coefficients`` (the right division,
    exact; ``None`` when it is not, which the construction of the left
    multiple excludes)."""
    d = len(coefficients) - 1
    top = m*(len(multiple) - 1)
    remainder: dict[int, Expr] = {m*i: c for i, c in enumerate(multiple)}
    quotient: dict[int, Expr] = {}
    for k in range(top, d - 1, -1):
        current = remainder.get(k, ZERO)
        if current == ZERO:
            quotient[k - d] = ZERO
            continue
        q = _normal(current/coefficients[d].subs(n, n + k - d))
        quotient[k - d] = q
        for i, p in enumerate(coefficients):
            remainder[k - d + i] = _normal(remainder.get(k - d + i, ZERO) - q*p.subs(n, n + k - d))
    if any(not _is_zero(remainder.get(j, ZERO)) for j in range(d)):
        return None
    return [quotient[j] for j in range(top - d + 1)]


def _last_integer_root(p: Expr, n: Symbol) -> Optional[int]:
    """The largest nonnegative integer root of the polynomial ``p`` in
    ``n``, ``None`` when there is none."""
    if not p.has(n):
        return None
    numerator = together(p).as_numer_denom()[0]
    try:
        found = roots(Poly(numerator, n))
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    integers = [r.p for r in found if isinstance(r, Integer) and r.p >= 0]
    return max(integers) if integers else None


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
        if _numerically_independent(rows + [values]) or _rank(rows + [values]) > len(rows):
            rows.append(values)
            chosen.append(record)
    return chosen


def _numerically_independent(rows: list[list[Expr]]) -> bool:
    """Whether rows of numbers are linearly independent, by an elimination
    at 120 bits whose pivots are not small against the largest entry: a
    number which is not small at that precision is not zero, as
    :func:`_is_zero` decides. ``False`` when it is not decided so (a
    symbol, a value which does not evaluate, a small pivot), and the exact
    rank decides. (sympy/sympy#32025 RH6: the exact rank of the values of
    the powers of the three Cardano roots of ``z**3 - z - 1`` took six
    minutes.)"""
    matrix: list[list[mpmath.mpc]] = []
    for row in rows:
        numbers: list[mpmath.mpc] = []
        for e in row:
            v = None if e.free_symbols else numeric_value(e, 120)
            if v is None:
                return False
            numbers.append(v)
        matrix.append(numbers)
    with working_precision(120):
        scale = max([abs(v) for row in matrix for v in row] + [mpmath.mpf(0)])
        if not scale:
            return False
        for r in range(len(matrix)):
            c = max(range(len(matrix[r])), key=lambda j: abs(matrix[r][j]))
            pivot = matrix[r][c]
            if abs(pivot) <= scale*mpmath.mpf(10)**-20:
                return False
            for i in range(r + 1, len(matrix)):
                factor = matrix[i][c]/pivot
                matrix[i] = [a - factor*b for a, b in zip(matrix[i], matrix[r])]
    return True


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
    return _closed_solutions(coefficients, n, 'dalembertian')


def rsolve_liouvillian(coefficients: Coefficients, n: Symbol) -> list[Expr]:
    """A basis of the Liouvillian solutions found of ``sum coefficients[i]
    * y(n + i) = 0``: the d'Alembertian solutions
    (:func:`rsolve_dalembertian`), the interlacings of hypergeometric terms
    of Hendriks and Singer, and the nested sums which the reductions by
    hypergeometric solutions give over them. An interlacing of ``m``
    sections is written as a sum over the classes ``j`` modulo ``m`` of the
    indicator of the class (``((-1)**n + 1)/2``, ``(2*cos(2*pi*n/3) +
    1)/3``) times ``w(n/m)/w(n_j/m)``, ``w`` a hypergeometric term in ``t =
    n/m`` (``w(t + 1)/w(t)`` rational) and ``n_j`` the first index of the
    class: the quotient is a product of rising factorials of length ``(n -
    n_j)/m``, so that the values are exact, without ``gamma(1/3)`` or
    ``sqrt(pi)``. These are all the solutions of the irreducible right
    factors with Liouvillian solutions (Hendriks and Singer: each is gauge
    equivalent to ``N**m - r(n)``; the factor is found through its left
    multiple in ``N**m``). Not found: the solutions of a left factor
    brought up through a right factor whose solutions are Liouvillian but
    not hypergeometric (a sum over an interlacing as the inner level of a
    reduction is found, as the outer one it is not), and the interlacings
    over an extension of the field of the coefficients other than the
    roots of unity and the roots of the polynomials of the sections.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.recurr import rsolve_liouvillian
    >>> n = Symbol('n')
    >>> rsolve_liouvillian([-(n + 1), 0, 1], n)
    [2**(n/2)*((-1)**n/2 + 1/2)*RisingFactorial(1/2, n/2), 2**(n/2 - 1/2)*((-1)**(n - 1)/2 + 1/2)*factorial(n/2 - 1/2)]
    >>> rsolve_liouvillian([-1, 0, 0, 1], n)
    [1, (-1/2 - sqrt(3)*I/2)**n, (-1/2 + sqrt(3)*I/2)**n]

    The first solution is the double factorial ``(n - 1)!!`` at even ``n``
    and ``0`` at odd ``n``, the second ``(n - 1)!!`` at odd ``n``.

    References
    ==========

    .. [1] P. A. Hendriks, M. F. Singer, Solving difference equations in
       finite terms, J. Symbolic Computation 27 (1999) 239–259.
    .. [2] Y. Cha, M. van Hoeij, Liouvillian solutions of irreducible
       linear difference equations, ISSAC '09, 87–94.
    """
    return _closed_solutions(coefficients, n, 'liouvillian')


def _closed_solutions(coefficients: Coefficients, n: Symbol, kind: str) -> list[Expr]:
    """The solutions of :func:`rsolve_dalembertian` and
    :func:`rsolve_liouvillian`, their sums in closed form where the
    summation finds one."""
    exprs, digits = _exact_coefficients(coefficients)
    context = _context(exprs, n)
    operator = context.operator(exprs, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    closed = [_closed_form(expr) for expr, _ in _solution_records(context, exprs, n, _avoided(exprs, n), kind)]
    return [_with_floats(expr, digits) for expr in closed if not _hidden_zeros(expr)]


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
    if all(c == ZERO for c in coefficients):
        # (sympy/sympy#32025 RH12: (n + 1)*y(n) - n*y(n) - y(n) raised "the
        # equation is not linear")
        raise ValueError("no %s left in the equation: its terms in %s cancel" % (y, y.func))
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
        if term == ZERO:
            # (0.as_independent gives (0, 0): the terms in y which cancel
            # were taken for a nonlinear term)
            continue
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
        # a denominator multiplied out by the expansion of the equation,
        # n*factorial(n) + factorial(n), is no product hypersimp knows; its
        # common factors taken out it is (sympy/sympy#32025 RH10: the
        # right-hand side n/((n + 1)*factorial(n)) gave None)
        factored = factor_terms(f)
        ratio = hypersimp(factored, n) if factored != f else None
    if ratio is None:
        return None
    ratio = cancel(ratio)
    if ratio.is_rational_function(n) and not ratio.has(Sum, Product):
        return ratio
    return None


def rsolve_linear(equation: Union[Expr, Eq], y: AppliedUndef,
                  init: Optional[dict[AppliedUndef, Union[Expr, int]]] = None) -> Optional[Expr]:
    """The general solution of a linear recurrence with polynomial (or
    rational) coefficients, written with ``y(n + i)``, as a Liouvillian
    expression (:func:`rsolve_liouvillian`: d'Alembertian solutions and
    interlacings) with the constants ``C0, C1, ...``; ``None`` when the
    solutions found do not span the solutions (fewer than the order), or
    when the right-hand side is not a sum of hypergeometric and
    d'Alembertian terms (harmonic numbers, indefinite sums of
    hypergeometric terms, nested) with a particular solution among the
    Liouvillian solutions of the recurrence composed with the annihilator
    of the right-hand side. With ``init``, the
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
    order drops, or the first values of the sequence are free; the leading
    coefficient at the indices ``0, ..., d``, ``d`` the order). The real
    values described by one equation each are listed, at most
    ``_MAX_POINTS`` of them within the time given to the cases (see
    :mod:`sympy_extras._special_values`); when that time runs out before
    the values are all found and solved, the solution is not found
    (``None``): the generic one may be wrong at a value not reached (known
    bugs, batch 31: the solution of ``a*(a + n)*y(n) + (n - a + 2)*(n + a +
    2)*y(n + 1) = 2**n``, ``y(0) = 1``, was ``0*zoo`` at ``a = -1``, the time
    spent on ``a = 2`` and ``a = -2``). The values which are not
    isolated (the poles of ``1/RisingFactorial(a + 1, k)`` in a sum, at
    every negative integer) are not: there the factors multiplying such a
    sum are inside it, the quotients of rising factorials and of products
    cancelled, so that the solution is right at them (the solution of
    ``(n + 1)*y(n + 1) = (n + a)*y(n) + 2**n`` below), or undefined (a
    term of the sum undefined), never another value. Nor are the zeros of
    the leading coefficient at the later indices (``n + m`` at ``n = k >
    d``, ``m = -k``, infinitely many): there the generic solution
    satisfies the recurrence but is no longer general, a value after the
    zero being free.

    The polynomial part of the right-hand side gets a polynomial particular
    solution at once when there is one. A float is the rational number it
    stores: the recurrence of these numbers is solved and the numbers of
    its solution are written back as floats of the largest precision of the
    input (``y(n + 1) - y(n) - 0.5`` gives ``C0 + 0.5*n``; as ``apart``
    does, docs/conventions.md, "Floats in recurrences").

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.functions import harmonic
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
    >>> rsolve_linear(y(n + 1) - y(n) - harmonic(n), y(n), {y(0): 0})
    n*(harmonic(n) - 1)
    >>> rsolve_linear(y(n + 2) - (n + 1)*y(n), y(n), {y(0): 1, y(1): 1})
    2**(n/2)*((-1)**n/2 + 1/2)*RisingFactorial(1/2, n/2) + 2**(n/2 - 1/2)*((-1)**(n - 1)/2 + 1/2)*factorial(n/2 - 1/2)
    >>> rsolve_linear(y(n + 1) - 1, y(n), {y(0): 5})
    Piecewise((5, Eq(n, 0)), (1, True))

    A parameter: the characteristic roots ``1`` and ``a`` meet at ``a = 1``:

    >>> a = Symbol('a')
    >>> rsolve_linear(y(n + 2) - (a + 1)*y(n + 1) + a*y(n), y(n), {y(0): 1, y(1): 2})
    Piecewise((n + 1, Eq(a, 1)), (a**n/(a - 1) + (a - 2)/(a - 1), True))
    >>> rsolve_linear(y(n + 1) - a*y(n) - 1, y(n))
    Piecewise((C0 + n, Eq(a, 1)), (C0*a**n - 1/(a - 1), True))

    A rising factorial of the parameter, ``RisingFactorial(a + k + 1, n -
    k - 1)``, which is ``0`` at ``a = -1, -2, ...`` when ``k < -a <= n -
    1``, inside the sum rather than ``RisingFactorial(a, n)`` outside and
    its inverse inside, infinite there:

    >>> rsolve_linear(Eq((n + 1)*y(n + 1), (n + a)*y(n) + 2**n), y(n), {y(0): 1})
    RisingFactorial(a, n)/factorial(n) + Sum(2**k*RisingFactorial(a + k + 1, -k + n - 1)*factorial(k)/factorial(n), (k, 0, n - 1))

    Coefficients rational in ``n`` and ``c**n`` (a ``q``-difference
    equation, or a mixed one: :mod:`sympy_extras.solvers.qrecurr`): the
    solutions rational in ``n`` and ``c**n``, the q-hypergeometric and the
    d'Alembertian ones, a general solution when they span the solutions;
    other coefficients which are not rational in ``n`` give ``None``.
    ``y(1)`` is determined by the equation at ``n = 0``, ``y(0)`` is
    free:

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
    sides = [equation.lhs, equation.rhs] if isinstance(equation, Eq) else [equation]
    rule, digits = _float_rule(sides + list((values or {}).values()))
    if rule:
        # the recurrence of the rational numbers the floats store, its
        # solution written back with floats (sympy/sympy#32025 PR4, PR5)
        exact_equation: Union[Expr, Eq] = Eq(equation.lhs.subs(rule), equation.rhs.subs(rule)) \
            if isinstance(equation, Eq) else equation.subs(rule)
        exact_init: Optional[dict[AppliedUndef, Union[Expr, int]]] = \
            None if values is None else {k: v.subs(rule) for k, v in values.items()}
        exact = rsolve_linear(exact_equation, y, exact_init)
        return None if exact is None else _with_floats(exact, digits)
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
            # (sympy/sympy#32025 RH11: a key 1.9 raised AttributeError, a
            # value z(1) of another function was read as y(1))
            at = point.args[0] if isinstance(point, AppliedUndef) and point.func == y.func \
                and len(point.args) == 1 else None
            if not isinstance(at, Integer):
                raise ValueError("the initial values must be values of %s at integers: %s" % (y, point))
            if to_expr(value).has(n):
                # a value depending on the index is not a constant of the
                # solution: substituting it gives a sequence which does not
                # satisfy the recurrence
                raise ValueError("the initial value of %s depends on %s: %s" % (point, n, value))
            points[at.p] = to_expr(value)
    problem = equation.lhs - equation.rhs if isinstance(equation, Eq) else equation
    algebraic = _algebraic_generators(coefficients + [rhs] + list((points or {}).values()), n)
    if algebraic:
        # (task RA) the field of the coefficients has no native form
        return _algebraic_as_parameters(coefficients, rhs, n, points, problem, algebraic)
    if coefficients[0] == ZERO:
        # the least shift is above y(n): the first values are free
        return _free_head(coefficients, rhs, n, points, problem)
    return _solution(coefficients, rhs, n, points, problem)


def _algebraic_generators(exprs: Sequence[Expr], n: Symbol) -> list[Expr]:
    """The algebraic numbers (radicals ``b**(p/q)`` of rationals, ``I``) of
    ``exprs`` when :func:`_context` has no field for them: with
    parameters, or more than one (two radicals of different bases, or a
    radical and ``I``); empty otherwise."""
    found: set[Expr] = set()
    bases: set[Rational] = set()
    imaginary = False
    for e in exprs:
        for atom in e.atoms(Pow):
            if isinstance(atom, Pow) and isinstance(atom.base, Rational) and isinstance(atom.exp, Rational) \
                    and not isinstance(atom.exp, Integer):
                found.add(atom)
                bases.add(atom.base)
        if e.has(I):
            imaginary = True
    if not found and not imaginary:
        return []
    symbols = {s for e in exprs for s in e.free_symbols if s != n}
    if not symbols and len(bases) + int(imaginary) <= 1:
        return []
    return sorted(found, key=str) + ([I] if imaginary else [])


def _algebraic_as_parameters(coefficients: list[Expr], rhs: Expr, n: Symbol, points: Optional[dict[int, Expr]],
                             problem: Expr, algebraic: list[Expr]) -> Optional[Expr]:
    """The solution with each algebraic number of ``algebraic`` written as
    a new parameter, solved over the rational functions of the parameters,
    and the numbers put back. A solution for indeterminate parameters is
    one at every value at which it is defined, the algebraic numbers among
    them; the values at which it is not, or is no longer general (the
    Casoratian of its solutions zero there: ``r = sqrt(2)`` for the roots
    ``r`` and ``sqrt(2)`` of a characteristic polynomial written with
    ``r`` for ``sqrt(2)``), are the cases of :func:`_solution`, solved at
    the point: put back, a case ``Eq(r, sqrt(2))`` holds and the others
    which fix ``r`` do not. The result is checked again, by the recurrence
    at sample values of the other parameters."""
    names = {s.name for e in coefficients + [rhs] for s in e.free_symbols}
    # the radicals as products of powers of the roots p**(1/Q) of the
    # primes p of their bases (and of -1), so that sqrt(6) is sqrt(2)*sqrt(3)
    index: dict[int, int] = {}
    parts: dict[Expr, list[tuple[int, int]]] = {}
    for number in algebraic:
        if not (isinstance(number, Pow) and isinstance(number.base, Rational) and isinstance(number.exp, Rational)):
            continue
        base, exponent = number.base, number.exp
        primes: list[tuple[int, int]] = [(-1, 1)] if base.p < 0 else []
        primes.extend(factorint(abs(base.p)).items())
        primes.extend((p, -e) for p, e in factorint(base.q).items())
        parts[number] = primes
        for p, _ in primes:
            q = index.get(p, 1)
            index[p] = q*exponent.q//_gcd(q, exponent.q)
    generators: dict[int, Symbol] = {}
    back: dict[Basic, Basic] = {}
    for i, p in enumerate(sorted(index)):
        name = '_algebraic%d' % i
        while name in names:
            name = '_' + name
        generators[p] = Symbol(name)
        back[generators[p]] = pow(Integer(p), Rational(1, index[p]))
    replacements: dict[Basic, Basic] = {}
    for number, primes in parts.items():
        assert isinstance(number, Pow) and isinstance(number.exp, Rational)
        exponent = number.exp
        replacements[number] = mul(*[pow(generators[p], Integer(e*exponent.p*index[p]//exponent.q))
                                     for p, e in primes])
    if I in algebraic:
        imaginary = '_imaginary'
        while imaginary in names:
            imaginary = '_' + imaginary
        replacements[I] = Symbol(imaginary)
        back[replacements[I]] = I

    def out(e: Expr) -> Expr:
        return to_expr(e.xreplace(replacements))

    replaced = [out(c) for c in coefficients]
    # (the least shift above y(n): the first values are free)
    solve = _free_head if replaced[0] == ZERO else _solution
    found = solve(replaced, out(rhs), n, None if points is None else {k: out(v) for k, v in points.items()},
                  out(problem))
    if found is None:
        return None
    value = to_expr(found.subs(back))
    if value.free_symbols & set(back) or not _spot_checked(value, coefficients, rhs, n, points):
        return None
    return value


def _spot_checked(value: Expr, coefficients: list[Expr], rhs: Expr, n: Symbol,
                  points: Optional[dict[int, Expr]]) -> bool:
    """Whether ``value`` satisfies the recurrence at ``n = 0, ..., d + 5``
    and takes the initial values, exactly, at two sample points of the
    parameters (other than the constants ``C0, C1, ...``, set to small
    integers)."""
    symbols = sorted({s for e in coefficients + [rhs, value] + list((points or {}).values())
                      for s in e.free_symbols if isinstance(s, Symbol) and s != n}, key=lambda s: s.name)
    d = len(coefficients) - 1
    for sample in range(2):
        point: dict[Basic, Basic] = {}
        for i, s in enumerate(symbols):
            point[s] = Integer(i + 2 + sample) if _CONSTANT.match(s.name) else Rational(7 + 3*i + sample, 3 + sample)
        at = to_expr(value.xreplace(point))
        values: dict[int, Expr] = {}
        for m in range(d + 6 + d):
            v = _normal(_value(at, n, m))
            if v.has(NaN, ComplexInfinity) or v.is_finite is False:
                return False
            values[m] = v
        for m in range(d + 6):
            residual = add(*[to_expr(c.xreplace(point)).subs(n, Integer(m))*values[m + i]
                             for i, c in enumerate(coefficients)]) - to_expr(rhs.xreplace(point)).subs(n, Integer(m))
            if not _is_zero(_normal(_evaluated(residual))):
                return False
        for k, v in (points or {}).items():
            given = values[k] if k in values else _normal(_value(at, n, k))
            if not _is_zero(_normal(given - to_expr(v.xreplace(point)))):
                return False
    return True


_CONSTANT: Final[re.Pattern[str]] = re.compile(r'C[0-9]+$')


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
    from sympy_extras._special_values import (CasesIncomplete, Point, points_of_inner_sums, undefined_at,
                                              with_special_values)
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
            at = e.xreplace({n: Integer(m)})
            for r in at.atoms(RisingFactorial):
                if isinstance(r, RisingFactorial) and set(parameters) & r.free_symbols:
                    pole = denom(r.doit())
                    if set(parameters) & pole.free_symbols:
                        parts.append(pole)
            # a power of a parameter whose exponent is negative there,
            # (2*a)**(n/2 - 1/2) at n = 0 in the section of an interlacing
            # which the indicator of its class multiplies by 0 (the bug:
            # the solution of y(n + 2) = a*(n + 1)*y(n) had no case a = 0,
            # where it is 0*zoo at n = 0)
            for node in at.atoms(Pow):
                if isinstance(node, Pow) and node.exp.is_negative and set(parameters) & node.base.free_symbols:
                    parts.append(node.base)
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

    # (complete: when the time of the cases runs out before every special value is decided, no solution rather
    # than the generic one, which may be wrong at a value not reached; known bugs, batch 31: 0*zoo at a = -1 for
    # a*(a + n)*y(n) + (n - a + 2)*(n + a + 2)*y(n + 1) = 2**n, y(0) = 1, when the time went to a = 2 and -2)
    if not heads:
        try:
            return unmasked(with_special_values(masked, parameters, None, compute, defined, degenerate=degenerate,
                                                max_points=_MAX_POINTS, complete=True))
        except CasesIncomplete:
            return None
    # (a marker, so that no case equal to the last branch merges with it:
    # the cases of the first values go between them)
    marker = Dummy('generic')
    marked = add(tail, marker)
    try:
        found_cases = with_special_values(marked, parameters, None, compute, defined, degenerate=degenerate,
                                          max_points=_MAX_POINTS, complete=True)
    except CasesIncomplete:
        return None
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
    if any(not c.is_rational_function(n) for c in coefficients):
        # coefficients rational in c**n (V309 of the SymPy test dump), or in
        # n and c**n together: the q-difference and mixed solver of task RE,
        # solvers/qrecurr.py; other coefficients (factorials) have no solver
        # here (the bug: ValueError "the coefficients must be rational
        # functions of n")
        from .qrecurr import q_generic_solution
        return q_generic_solution(coefficients, rhs, n, points)
    coefficients, rhs = _without_content(coefficients, rhs, n)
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
    terms = [piece for term in smooth for piece in _split_sum(term)]
    # the polynomial part of the right-hand side at once, by a polynomial
    # solution (sympy/sympy#32025 PR1, RH7: term by term each monomial got a
    # d'Alembertian particular solution, harmonic numbers which cancel, in
    # minutes with a parameter)
    polynomial_part = _polynomial_particular_solution(coefficients, [t for t in terms if t.is_polynomial(n)], n)
    if polynomial_part is not None:
        terms = [t for t in terms if not t.is_polynomial(n)]
    ratios = [_hypergeometric_ratio(term, n) for term in terms]
    # the terms which are not hypergeometric: d'Alembertian ones, with an
    # annihilator built from first order factors
    annihilators: list[Optional[tuple[list[Expr], int]]] = []
    for term, ratio in zip(terms, ratios):
        if ratio is not None:
            annihilators.append(None)
            continue
        found_annihilator = _annihilator(term, n)
        if found_annihilator is None:
            return None
        annihilators.append(found_annihilator)
    context = _context(coefficients + [r for r in ratios if r is not None]
                       + [c for a in annihilators if a is not None for c in a[0]], n)
    operator = context.operator(coefficients, n)
    if operator.order < 0:
        raise ValueError("the recurrence is trivial")
    order = operator.order
    avoid = _avoided(coefficients + [rhs], n)
    homogeneous: list[Expr] = []
    # the index from which each solution satisfies the recurrence
    starts: list[int] = [0] + [m + 1 for m in impulses]
    for expr, start in _solution_records(context, coefficients, n, avoid, 'liouvillian'):
        closed = _closed_form(context.rename(expr))
        if _hidden_zeros(closed):
            # wrong values at a family of values of the parameters
            continue
        homogeneous.append(closed)
        starts.append(start)
    if len(homogeneous) < order:
        return None
    particular: Expr = ZERO if polynomial_part is None else context.rename(polynomial_part)
    for term, ratio, annihilator in zip(terms, ratios, annihilators):
        if ratio is not None:
            found = operator.particular(context.rename(term), context.rename(ratio), avoid)
        elif annihilator is not None:
            found = operator.particular_annihilated(context.rename(term), [context.rename(c) for c in annihilator[0]],
                                                    annihilator[1], avoid)
        else:
            return None
        if found is None:
            return None
        closed = _closed_form(found[0])
        if _hidden_zeros(closed):
            return None
        particular = particular + closed
        starts.append(found[1])
    constants = [Symbol('C%d' % i) for i in range(order)]
    general = context.restored(particular + add(*[c*h for c, h in zip(constants, homogeneous)]))
    result = _general_from(coefficients, rhs, n, points, general, constants, max(starts), order)
    if result is None:
        return None
    # the leading coefficient at the indices 0, ..., d: where a parameter
    # makes it vanish, a first value is free (as qrecurr does; the zeros at
    # the later indices form an infinite family, n + m at m = -2, -3, ...,
    # which no case lists). (The bug: with the polynomial particular solution
    # of -3*(n + 3)*(n + m)*y(n) + 3*(n + 2)*(n + m)*y(n + 1) = f the case
    # m = 0, where y(0) is free, was no longer found: it had come from the
    # poles at m = 0 of the sums of the particular solution.)
    parameters = {s for c in coefficients for s in c.free_symbols} - {n}
    leading = [_normal(_value(coefficients[-1], n, m)) for m in range(order + 1)]
    extra = [e for e in leading if e.free_symbols & parameters and e not in result[3]]
    return result[0], result[1], result[2], list(result[3]) + extra


def _without_content(coefficients: list[Expr], rhs: Expr, n: Symbol) -> tuple[list[Expr], Expr]:
    """The equation divided by the factors of the content of its
    coefficients (polynomials in ``n`` over ``QQ``) which vanish at no
    nonnegative integer: the same equation at every ``n >= 0``; when the
    right-hand side is zero or a polynomial which they divide. (The bug,
    sympy/sympy#32025 RH6: ``(n + 2)*(y(n + 3) - y(n + 1) - y(n))`` was
    solved as a recurrence with polynomial coefficients, the solutions
    checked at six indices each, slowly; the factors with a parameter
    stay, their zeros give cases.)"""
    if any(c.free_symbols - {n} or not c.is_polynomial(n) for c in coefficients):
        return coefficients, rhs
    F = _RationalField()
    try:
        polys = [F.dense(c, n) for c in coefficients]
        target = None if rhs == ZERO else F.dense(rhs, n)
    except (ValueError, TypeError, NotImplementedError, BasePolynomialError):
        return coefficients, rhs
    content: list[Fraction] = []
    for p in polys:
        if p:
            content = euclidtools.dup_gcd(content, p, QQ) if content else p
    if densebasic.dup_degree(content) <= 0:
        return coefficients, rhs
    removed: list[Fraction] = [QQ.one]
    for factor, multiplicity in F.factor(content):
        if not _integer_roots(F, factor):
            removed = densearith.dup_mul(removed, densearith.dup_pow(factor, multiplicity, QQ), QQ)
    if densebasic.dup_degree(removed) <= 0:
        return coefficients, rhs
    if target is not None:
        quotient, remainder = densearith.dup_div(target, removed, QQ)
        if remainder:
            return coefficients, rhs
        rhs = F.expression(quotient, n)
    return [F.expression(densearith.dup_quo(p, removed, QQ), n) for p in polys], rhs


def _polynomial_particular_solution(coefficients: Sequence[Expr], terms: Sequence[Expr], n: Symbol
                                    ) -> Optional[Expr]:
    """A polynomial solution of ``L y = sum(terms)``, the terms polynomials
    in ``n``; ``None`` when there is none (or the field of the coefficients
    and the terms is not one of the solver's)."""
    if not terms or not all(c.is_polynomial(n) for c in coefficients):
        return None
    part = add(*terms)
    try:
        context = _context(list(coefficients) + [part], n)
        found = context.operator(coefficients, n, normalize=False).polynomial_particular(context.rename(part))
    except (ValueError, NotImplementedError, BasePolynomialError):
        return None
    return None if found is None else context.restored(found)


def _split_sum(term: Expr) -> list[Expr]:
    """``h*Sum(g_1 + g_2 + ..., limits)`` as the terms ``h*Sum(g_i,
    limits)``, each with a particular solution of its own; the other terms
    as they are."""
    factors = list(Mul.make_args(term))
    sums = [f for f in factors if isinstance(f, Sum)]
    if len(sums) != 1 or len(sums[0].limits) != 1:
        return [term]
    s = sums[0]
    pieces = Add.make_args(expand(s.function))
    if len(pieces) == 1:
        return [term]
    rest = mul(*[f for f in factors if f is not s])
    return [rest*Sum(piece, s.limits[0]) for piece in pieces]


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
