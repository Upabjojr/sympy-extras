r"""Sums of C-finite sequences: Fibonacci and Lucas numbers, tribonacci
numbers, Fibonacci and tribonacci polynomials, Chebyshev polynomials of
the index, their products and powers, times polynomials and geometric
terms of the index (not in SymPy).

A sequence is *C-finite* when it satisfies a linear recurrence with
constant coefficients. The functions ``fibonacci(m)``, ``lucas(m)``,
``tribonacci(m)``, ``fibonacci(m, x)``, ``tribonacci(m, x)``,
``chebyshevt(m, x)`` and ``chebyshevu(m, x)`` are C-finite in ``m``, so
the terms

.. math:: f(k) = \sum_t p_t(k)\, c_t^k \prod_i A_i(\alpha_i k + \beta_i)^{e_i}

(polynomials ``p_t``, constants ``c_t``, integers ``alpha_i != 0`` and
``beta_i``) are C-finite in ``k`` and so are their partial sums [1]_.

Method
======

For a function ``A`` of order ``d`` (``A(m + d)`` a combination of ``A(m),
..., A(m + d - 1)``) and a step ``alpha``, the functions ``A(alpha*n +
beta)`` of every offset ``beta`` lie in the space ``V`` spanned by
``A(alpha*n + lo + j)``, ``j < d``, which the shift ``n -> n + 1`` maps
into itself. A term of the sum lies in ``c**n`` times the products of
degree ``e_i`` of these spaces (their symmetric powers), times a
polynomial of degree ``m`` in ``n``; the shift is invertible on that
space ``W``, and ``Delta = E - 1`` too when it has no eigenvalue 1. An
antidifference ``G`` (``G(n) - G(n - 1) = f(n)``) is therefore a
combination of ``n**i*c**n*mu(n)`` for the monomials ``mu`` of the
symmetric powers and ``i <= m`` (``i <= m + 1`` when ``W`` has the
eigenvalue 1, tried second): its coefficients solve a linear system over
the rational functions of the parameters, written at two more integers
than there are unknowns. The space ``U`` of the ansatz is invariant under
the shift and contains ``f``, so ``G(n) - G(n - 1) - f(n)`` satisfies a
linear recurrence of order at most ``dim U`` with an invertible trailing
coefficient: it vanishes everywhere once it vanishes at ``dim U``
consecutive integers, which the solution of the system makes it do. The
sum from ``a`` to ``b`` is ``G(b) - G(a - 1)`` (Karr's convention for the
reversed ranges follows).

An infinite sum is ``-G(a - 1)`` where every root of the recurrence of
the terms has a modulus below 1: the roots are ``c`` times the products
of the roots of the functions, the largest ones ``GoldenRatio`` for the
Fibonacci and Lucas numbers and ``TribonacciConstant`` for the
tribonacci numbers, so that the condition is ``|c| < 1/rho`` with ``rho``
the product of their powers (a geometric term of a parameter gets the
condition, a numeric one is decided; for a term whose largest root
cancels the condition is stronger than needed, the sum then staying
unevaluated outside it).

The result is written with the functions themselves: in a form of degree
2 in a function of order 2 the multiple of Cassini's form ``A(m + 1)**2 -
A(m)*A(m + 2) = D*(-r_0)**m`` which leaves the fewest products is taken
out (``-(-1)**n/2 + fibonacci(n + 1)**2 - 1/2`` for the sum of
``fibonacci(k)*fibonacci(k + 1)``), the polynomial in the functions is
factored and each linear factor which is a multiple of one function,
``A(alpha*n + s)`` or its sibling (Lucas numbers for Fibonacci numbers and
conversely), is written so: ``fibonacci(n)*fibonacci(n + 1)`` for the sum
of the squares, ``n*fibonacci(n + 2) - fibonacci(n + 3) + 2`` for the sum
of ``k*fibonacci(k)``.

Constants which are no rational functions of the parameters are taken
exactly in a quadratic field when the sum has no parameter and they are
all in ``QQ(sqrt(D))`` (the sum of ``fibonacci(k)*(sqrt(5)/2 - 1/2)**k``,
whose ratio is a root of the recurrence: its terms do not tend to 0);
otherwise they are generic symbols in the linear algebra (``sqrt(2)`` as
a factor, as the ratio of a geometric term or as the argument of a
Chebyshev polynomial), and the value is kept only when no denominator of
its coefficients vanishes at their values. The isolated values of the
parameters at which the closed form is undefined get their cases
afterwards in :func:`~sympy_extras.concrete.summations.eval_sum`.

Examples
========

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import fibonacci, lucas
>>> from sympy_extras.concrete.cfinite import cfinite_sum
>>> k, n = Symbol('k', integer=True), Symbol('n', integer=True)
>>> cfinite_sum(fibonacci(k), k, 0, n)
fibonacci(n + 2) - 1
>>> cfinite_sum(fibonacci(k)**2, k, 0, n)
fibonacci(n)*fibonacci(n + 1)
>>> cfinite_sum(fibonacci(k)/2**k, k, 0, oo)
2

References
==========

.. [1] M. Kauers, P. Paule, *The Concrete Tetrahedron*, Springer, 2011,
   chapter 4 (C-finite sequences, their closure properties and sums).
.. [2] R. L. Graham, D. E. Knuth, O. Patashnik, *Concrete Mathematics*,
   2nd ed., Addison-Wesley, 1994, sections 6.6 and 7.3.
.. [3] R. P. Stanley, *Enumerative Combinatorics*, vol. 1, 2nd ed.,
   Cambridge University Press, 2012, theorem 4.1.1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement, product as cartesian
from typing import Callable, Final, Generic, Optional, TypeVar

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (ComplexInfinity, GoldenRatio, ImaginaryUnit, Infinity, Integer, NaN, Rational,
                                       TribonacciConstant)
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.domains.domain import Domain

__all__ = ['cfinite_sum']

T = TypeVar('T')

ZERO = Integer(0)
ONE = Integer(1)

#: the order of the recurrence of each family, in its index
_ORDERS: Final[dict[str, int]] = {'fibonacci': 2, 'lucas': 2, 'fibonacci_polynomial': 2, 'tribonacci': 3,
                                  'tribonacci_polynomial': 3, 'chebyshevt': 2, 'chebyshevu': 2}
#: the least index at which the function is defined (the others: every integer)
_LOWEST: Final[dict[str, int]] = {'fibonacci_polynomial': 1, 'tribonacci': 0, 'tribonacci_polynomial': 0}
#: the exponents of GoldenRatio and TribonacciConstant in the largest modulus of the roots of the recurrence
_DOMINANT: Final[dict[str, tuple[int, int]]] = {'fibonacci': (1, 0), 'lucas': (1, 0), 'tribonacci': (0, 1)}
#: the sibling family whose functions are combinations of the shifts of these
_SIBLINGS: Final[dict[str, str]] = {'fibonacci': 'lucas', 'lucas': 'fibonacci'}

#: the shifts tried below the window of the basis (and twice as many above it) when a combination is written as
#: one function
_SHIFTS: Final = 4
#: the most unknowns of the linear system
_MAX_UNKNOWNS: Final = 60
_FACTOR_SECONDS: Final = 5.0
#: the logarithms of GoldenRatio and TribonacciConstant, to compare the moduli of the roots
_LOG_GOLDEN: Final = math.log((1 + math.sqrt(5))/2)
_LOG_TRIBONACCI: Final = math.log(1.8392867552141612)


def _e(b: Basic) -> Expr:
    assert isinstance(b, Expr)
    return b


@dataclass(frozen=True)
class _Key:
    """The functions ``family(step*k + offset, *extra)`` of every offset."""
    family: str
    extra: tuple[Expr, ...]
    step: int

    def sort_key(self) -> tuple[str, str, int]:
        return (self.family, str(self.extra), self.step)


@dataclass(frozen=True)
class _Term:
    """``coefficient*polynomial*base**k*prod(atom**exponent)``, the
    polynomial in ``k``, the coefficient and the base free of it."""
    coefficient: Expr
    polynomial: Expr
    base: Expr
    atoms: tuple[tuple[_Key, int, int], ...]

    def kind(self) -> _Type:
        totals: dict[_Key, int] = {}
        for key, _, exponent in self.atoms:
            totals[key] = totals.get(key, 0) + exponent
        return _Type(self.base, tuple(sorted(totals.items(), key=lambda pair: pair[0].sort_key())))


@dataclass(frozen=True)
class _Type:
    """The terms ``base**k`` times a product of functions with these
    degrees in each key (the keys sorted)."""
    base: Expr
    degrees: tuple[tuple[_Key, int], ...]


#: a monomial of a symmetric power: the (index of the key, shift) of each factor
_Monomial = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class _Unknown:
    """The coefficient of ``n**level*base**n*monomial`` in the
    antidifference."""
    type_index: int
    level: int
    monomial: _Monomial


def _atom(family: str, m: Expr, extra: tuple[Expr, ...]) -> Expr:
    """``family(m, *extra)``, evaluated."""
    from sympy_extras.functions.combinatorial.numbers import fibonacci, lucas, tribonacci
    from sympy_extras.functions.special.polynomials import chebyshevt, chebyshevu
    if family == 'fibonacci':
        return fibonacci(m)
    if family == 'lucas':
        return lucas(m)
    if family == 'tribonacci':
        return tribonacci(m)
    if family == 'fibonacci_polynomial':
        return fibonacci(m, extra[0])
    if family == 'tribonacci_polynomial':
        return tribonacci(m, extra[0])
    if family == 'chebyshevt':
        return chebyshevt(m, extra[0])
    assert family == 'chebyshevu'
    return chebyshevu(m, extra[0])


def _recurrence(family: str, extra: tuple[Expr, ...]) -> list[Expr]:
    """``r_0, ..., r_{d-1}`` with ``A(m + d) = r_0*A(m) + ... +
    r_{d-1}*A(m + d - 1)``."""
    if family in ('fibonacci', 'lucas'):
        return [ONE, ONE]
    if family == 'tribonacci':
        return [ONE, ONE, ONE]
    x = extra[0]
    if family == 'fibonacci_polynomial':
        return [ONE, x]
    if family == 'tribonacci_polynomial':
        return [ONE, x, x**2]
    return [-ONE, 2*x]


def _family_of(node: Expr) -> Optional[str]:
    from sympy_extras.functions.combinatorial.numbers import Fibonacci, Lucas, Tribonacci
    from sympy_extras.functions.special.polynomials import ChebyshevT, ChebyshevU
    if isinstance(node, Fibonacci):
        return 'fibonacci' if len(node.args) == 1 else 'fibonacci_polynomial'
    if isinstance(node, Lucas):
        return 'lucas'
    if isinstance(node, Tribonacci):
        return 'tribonacci' if len(node.args) == 1 else 'tribonacci_polynomial'
    if isinstance(node, ChebyshevT):
        return 'chebyshevt'
    if isinstance(node, ChebyshevU):
        return 'chebyshevu'
    return None


def _has_atoms(f: Expr) -> bool:
    from sympy_extras.functions.combinatorial.numbers import Fibonacci, Lucas, Tribonacci
    from sympy_extras.functions.special.polynomials import ChebyshevT, ChebyshevU
    return f.has(Fibonacci, Lucas, Tribonacci, ChebyshevT, ChebyshevU)


def _linear(e: Expr, k: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(slope, rest)`` with ``e = slope*k + rest``, both free of ``k``."""
    from sympy_extras.core.function import diff, expand
    slope = diff(e, k)
    if slope.has(k):
        return None
    rest = expand(e - slope*k)
    if rest.has(k):
        return None
    return slope, rest


def _atom_of(node: Expr, k: Symbol) -> Optional[tuple[_Key, int]]:
    """The key and the offset of a C-finite function of ``k``."""
    family = _family_of(node)
    if family is None:
        return None
    args = [_e(a) for a in node.args]
    extra = tuple(args[1:])
    if any(e.has(k) for e in extra):
        return None
    linear = _linear(args[0], k)
    if linear is None:
        return None
    step, offset = linear
    if not isinstance(step, Integer) or step == ZERO or not isinstance(offset, Integer):
        return None
    return _Key(family, extra, step.p), offset.p


def _parse(term: Expr, k: Symbol) -> Optional[_Term]:
    """The term as a :class:`_Term`, ``None`` when it is not of that
    form."""
    from sympy_extras.functions.elementary.exponential import Exp, exp
    coefficient: list[Expr] = []
    polynomial: list[Expr] = []
    bases: list[Expr] = []
    atoms: list[tuple[_Key, int, int]] = []
    for factor in Mul.make_args(term):
        if not factor.has(k):
            coefficient.append(factor)
            continue
        if factor.is_polynomial(k):
            polynomial.append(factor)
            continue
        base, exponent = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, ONE)
        atom = _atom_of(base, k)
        if atom is not None:
            if not isinstance(exponent, Integer) or exponent.p <= 0:
                return None
            atoms.append((atom[0], atom[1], exponent.p))
            continue
        if isinstance(factor, Pow) and not base.has(k):
            linear = _linear(exponent, k)
            if linear is None:
                return None
            bases.append(base**linear[0])
            coefficient.append(base**linear[1])
            continue
        if isinstance(factor, Exp):
            linear = _linear(_e(factor.args[0]), k)
            if linear is None:
                return None
            bases.append(exp(linear[0]))
            coefficient.append(exp(linear[1]))
            continue
        return None
    return _Term(mul(*coefficient), mul(*polynomial), mul(*bases), tuple(atoms))


def _rational(e: Expr) -> bool:
    """Whether ``e`` is a rational function of its symbols with rational
    coefficients."""
    if isinstance(e, (Rational, Symbol)):
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(a, Expr) and _rational(a) for a in e.args)
    if isinstance(e, Pow):
        return isinstance(e.exp, Integer) and _rational(e.base)
    return False


def _degree(polynomial: Expr, k: Symbol) -> int:
    from .gosper import _UPoly
    return _UPoly.of(polynomial, k).degree()


class _Problem:
    """The parsed terms: their keys with the lowest offset of each (the
    window of the basis), their types with the degree of the polynomials
    of each."""

    def __init__(self, terms: list[_Term], k: Symbol) -> None:
        self.k: Final[Symbol] = k
        keys: dict[_Key, int] = {}
        for term in terms:
            for key, offset, _ in term.atoms:
                keys[key] = min(offset, keys.get(key, offset))
        self.keys: Final[list[_Key]] = sorted(keys, key=lambda key: key.sort_key())
        self.lows: Final[list[int]] = [keys[key] for key in self.keys]
        types: dict[_Type, int] = {}
        for term in terms:
            t = term.kind()
            types[t] = max(types.get(t, 0), _degree(term.polynomial, k))
        self.types: Final[list[_Type]] = list(types)
        self.levels: Final[list[int]] = [types[t] for t in self.types]
        self.terms: Final[list[_Term]] = terms

    def monomials(self, t: _Type) -> list[_Monomial]:
        """The monomials of the products of the symmetric powers of the
        spaces of the keys of ``t``."""
        per_key: list[list[_Monomial]] = []
        for key, degree in t.degrees:
            index = self.keys.index(key)
            shifts = [(index, j) for j in range(_ORDERS[key.family])]
            per_key.append([tuple(choice) for choice in combinations_with_replacement(shifts, degree)])
        found: list[_Monomial] = []
        for choice in cartesian(*per_key):
            monomial: list[tuple[int, int]] = []
            for part in choice:
                monomial.extend(part)
            found.append(tuple(monomial))
        return found


class _Values(Generic[T]):
    """The values of the functions, of the basis and of the terms at
    integers, in a field ``K`` (``convert`` takes the expressions there)."""

    def __init__(self, problem: _Problem, K: Domain[T], convert: Callable[[Expr], T]) -> None:
        self.K: Final[Domain[T]] = K
        self.convert: Final[Callable[[Expr], T]] = convert
        self.problem: Final[_Problem] = problem
        self.atoms: Final[list[dict[int, T]]] = [{} for _ in problem.keys]
        self.recurrences: Final[list[list[T]]] = [
            [convert(r) for r in _recurrence(key.family, key.extra)] for key in problem.keys]
        self.bases: Final[list[T]] = [convert(t.base) for t in problem.types]
        self.powers: Final[dict[tuple[int, int], T]] = {}

    def atom(self, index: int, m: int) -> T:
        """``A(m)`` for the function of the key ``index``: from the
        function at ``m`` and the ``d - 1`` indices after it, then by the
        recurrence."""
        table = self.atoms[index]
        if m in table:
            return table[m]
        key = self.problem.keys[index]
        d = _ORDERS[key.family]
        K = self.K
        if not table:
            for j in range(d):
                table[m + j] = self.convert(_atom(key.family, Integer(m + j), key.extra))
            return table[m]
        r = self.recurrences[index]
        low, high = min(table), max(table)
        while m > high:
            high += 1
            total = K.zero
            for i in range(d):
                total = K.add(total, K.mul(r[i], table[high - d + i]))
            table[high] = total
        while m < low:
            low -= 1
            # A(low) = (A(low + d) - sum r_i A(low + i), i >= 1)/r_0
            total = table[low + d]
            for i in range(1, d):
                total = K.sub(total, K.mul(r[i], table[low + i]))
            table[low] = K.quo(total, r[0])
        return table[m]

    def power(self, type_index: int, n: int) -> T:
        if (type_index, n) not in self.powers:
            K = self.K
            base = self.bases[type_index]
            self.powers[(type_index, n)] = K.pow(base, n) if n >= 0 else K.pow(K.invert(base), -n)
        return self.powers[(type_index, n)]

    def basis(self, unknown: _Unknown, n: int) -> T:
        """``n**level*base**n*monomial(n)``."""
        K = self.K
        value = K.mul(K.pow(K.from_int(n), unknown.level), self.power(unknown.type_index, n))
        for index, j in unknown.monomial:
            key = self.problem.keys[index]
            value = K.mul(value, self.atom(index, key.step*n + self.problem.lows[index] + j))
        return value

    def term(self, n: int) -> T:
        """The sum of the terms at ``k = n``."""
        K = self.K
        total = K.zero
        for term in self.problem.terms:
            value = K.mul(self.convert(term.coefficient),
                          self.convert(_e(term.polynomial.subs(self.problem.k, Integer(n)))))
            value = K.mul(value, self.power(self.problem.types.index(term.kind()), n))
            for key, offset, exponent in term.atoms:
                index = self.problem.keys.index(key)
                value = K.mul(value, K.pow(self.atom(index, key.step*n + offset), exponent))
            total = K.add(total, value)
        return total

    def solve(self, unknowns: list[_Unknown], start: int) -> Optional[list[T]]:
        """The coefficients of an antidifference: ``G(n) - G(n - 1) =
        f(n)`` at ``len(unknowns) + 2`` consecutive integers after
        ``start`` (the free unknowns zero), ``None`` when there is none."""
        K = self.K
        rows: list[list[T]] = []
        for n in range(start + 1, start + len(unknowns) + 3):
            row = [K.sub(self.basis(u, n), self.basis(u, n - 1)) for u in unknowns]
            row.append(K.neg(self.term(n)))
            rows.append(row)
        for vector in K.nullspace(rows, len(unknowns) + 1):
            if not K.is_zero(vector[-1]):
                scale = K.invert(vector[-1])
                return [K.mul(v, scale) for v in vector[:-1]]
        return None

    def antidifference(self, start: int) -> Optional[tuple[list[_Unknown], list[T]]]:
        """The unknowns and the coefficients of an antidifference, the
        level ``m + 1`` tried when ``m`` has none."""
        problem = self.problem
        for extra_level in (0, 1):
            unknowns: list[_Unknown] = []
            for index, t in enumerate(problem.types):
                for level in range(problem.levels[index] + extra_level + 1):
                    for monomial in problem.monomials(t):
                        unknowns.append(_Unknown(index, level, monomial))
            if len(unknowns) > _MAX_UNKNOWNS:
                return None
            solution = self.solve(unknowns, start)
            if solution is not None:
                return unknowns, solution
        return None

    def at(self, unknowns: list[_Unknown], solution: list[T], n: int) -> T:
        """The antidifference at ``n``."""
        K = self.K
        total = K.zero
        for unknown, u in zip(unknowns, solution):
            total = K.add(total, K.mul(u, self.basis(unknown, n)))
        return total


def _coordinates(r: list[Expr], s: int) -> list[Expr]:
    """The coefficients of ``A(m + s)`` in ``A(m), ..., A(m + d - 1)``
    by the recurrence ``r``."""
    from sympy_extras.polys.polytools import cancel
    d = len(r)
    if 0 <= s < d:
        return [ONE if j == s else ZERO for j in range(d)]
    if s >= d:
        shifted = [_coordinates(r, s - d + i) for i in range(d)]
        return [cancel(add(*[r[i]*shifted[i][j] for i in range(d)])) for j in range(d)]
    # A(m + s) = (A(m + s + d) - sum r_i A(m + s + i), i >= 1)/r_0
    above = [_coordinates(r, s + i) for i in range(1, d + 1)]
    return [cancel((above[d - 1][j] - add(*[r[i]*above[i - 1][j] for i in range(1, d)]))/r[0]) for j in range(d)]


def _sibling_coordinates(sibling: str, r: list[Expr], s: int) -> list[Expr]:
    """The coefficients of the sibling ``B(m + s)`` in ``A(m), ..., A(m +
    d - 1)``: ``L(m) = F(m - 1) + F(m + 1)``, ``F(m) = (L(m - 1) + L(m +
    1))/5``."""
    below, above = _coordinates(r, s - 1), _coordinates(r, s + 1)
    scale = ONE if sibling == 'lucas' else Rational(1, 5)
    return [scale*(u + v) for u, v in zip(below, above)]


def _proportional(w: list[Expr], v: list[Expr]) -> Optional[Expr]:
    """``lambda`` with ``w = lambda*v``, ``None`` when there is none."""
    from sympy_extras.polys.polytools import cancel
    j = next((j for j, c in enumerate(v) if c != ZERO), None)
    if j is None:
        return None
    ratio = cancel(w[j]/v[j])
    if ratio == ZERO:
        return None
    if all(cancel(w[i] - ratio*v[i]) == ZERO for i in range(len(v))):
        return ratio
    return None


def _one_function(key: _Key, low: int, least: Optional[int], w: list[Expr], n: Expr) -> Optional[Expr]:
    """``sum(w_j*A(step*n + low + j))`` as ``lambda*A(step*n + s)`` or as a
    multiple of the sibling, ``None`` when it is no multiple of one
    function (``least``: the least offset allowed)."""
    d = _ORDERS[key.family]
    r = _recurrence(key.family, key.extra)
    sibling = _SIBLINGS.get(key.family)
    for s in range(-_SHIFTS, d + 2*_SHIFTS):
        if least is not None and low + s < least:
            continue
        ratio = _proportional(w, _coordinates(r, s))
        if ratio is not None:
            return ratio*_atom(key.family, key.step*n + low + s, key.extra)
    if sibling is not None:
        for s in range(-_SHIFTS, d + 2*_SHIFTS):
            ratio = _proportional(w, _sibling_coordinates(sibling, r, s))
            if ratio is not None:
                return ratio*_atom(sibling, key.step*n + low + s, key.extra)
    return None


def _cassini(problem: _Problem, terms: list[tuple[_Monomial, Expr]], n: Expr
             ) -> tuple[list[tuple[_Monomial, Expr]], Expr]:
    """A form of degree 2 in one function ``A`` of order 2 (``A(m + 2) =
    r_1*A(m + 1) + r_0*A(m)``, ``m = step*n + low``) less the multiple
    ``lambda`` of Cassini's form ``A(m + 1)**2 - r_1*A(m)*A(m + 1) -
    r_0*A(m)**2``, which is ``D*(-r_0)**(m - m_0)``, that leaves the fewest
    products (none taken out on a tie): the new form and ``lambda*D*(-r_0)**(m
    - m_0)``."""
    from sympy_extras.polys.polytools import cancel
    indices = {index for monomial, _ in terms for index, _ in monomial}
    if len(indices) != 1 or any(len(monomial) != 2 for monomial, _ in terms):
        return terms, ZERO
    index = indices.pop()
    key = problem.keys[index]
    if _ORDERS[key.family] != 2:
        return terms, ZERO
    r0, r1 = _recurrence(key.family, key.extra)
    q = {monomial: c for monomial, c in terms}
    squares: list[_Monomial] = [((index, 0), (index, 0)), ((index, 0), (index, 1)), ((index, 1), (index, 1))]
    given = [q.get(monomial, ZERO) for monomial in squares]
    form = [-r0, -r1, ONE]
    best = given
    best_lambda: Expr = ZERO
    for j in range(3):
        if form[j] == ZERO:
            continue
        ratio = cancel(given[j]/form[j])
        candidate = [cancel(g - ratio*c) for g, c in zip(given, form)]
        if sum(1 for c in candidate if c != ZERO) < sum(1 for c in best if c != ZERO):
            best, best_lambda = candidate, ratio
    if best_lambda == ZERO:
        return terms, ZERO
    m0 = _LOWEST.get(key.family, 0)
    first = [_atom(key.family, Integer(m0 + j), key.extra) for j in range(3)]
    D = cancel(first[1]**2 - first[0]*first[2])
    reduced = [(monomial, c) for monomial, c in zip(squares, best) if c != ZERO]
    return reduced, cancel(best_lambda*D)*(-r0)**(key.step*n + problem.lows[index] - m0)


def _form(problem: _Problem, terms: list[tuple[_Monomial, Expr]], n: Expr, least: list[Optional[int]]) -> Expr:
    """``sum(c*monomial(n))``, Cassini's form taken out, factored, its
    linear factors in one key written as one function where they are
    multiples of one."""
    from sympy_extras._timeout import attempt
    from sympy_extras.core.function import diff, expand
    from sympy_extras.polys.polytools import factor
    terms, taken = _cassini(problem, terms, n)
    variables: dict[tuple[int, int], Dummy] = {}
    for monomial, _ in terms:
        for pair in monomial:
            if pair not in variables:
                variables[pair] = Dummy('X')
    polynomial = add(*[c*mul(*[variables[pair] for pair in monomial]) for monomial, c in terms])
    factored = attempt(lambda: factor(polynomial), _FACTOR_SECONDS, native=True)
    if factored is None:
        factored = polynomial

    def functions(e: Expr) -> Expr:
        return _e(e._xreplace_evaluated({X: _atom(problem.keys[index].family, problem.keys[index].step*n
                                       + problem.lows[index] + j, problem.keys[index].extra)
                              for (index, j), X in variables.items()}))
    pieces: list[Expr] = []
    for piece in Mul.make_args(factored):
        base, exponent = (piece.base, piece.exp) if isinstance(piece, Pow) else (piece, ONE)
        indices = {index for (index, _), X in variables.items() if base.has(X)}
        written: Optional[Expr] = None
        if len(indices) == 1:
            index = indices.pop()
            key = problem.keys[index]
            d = _ORDERS[key.family]
            w = [diff(base, variables[(index, j)]) if (index, j) in variables else ZERO for j in range(d)]
            if not any(c.free_symbols & set(variables.values()) for c in w) \
                    and expand(base - add(*[w[j]*variables[(index, j)] for j in range(d)
                                            if (index, j) in variables])) == ZERO:
                written = _one_function(key, problem.lows[index], least[index], w, n)
        pieces.append((written if written is not None else functions(base))**exponent)
    return mul(*pieces) + taken


def _nonzero(e: Expr) -> bool:
    """Whether ``e`` is known not to be identically zero: it does not
    expand to 0 and its numerical value at a point of its symbols is a
    reliable number away from 0 (``evalf`` gives noise like ``1e-88`` for
    a hidden zero)."""
    from sympy_extras._numeric import reliable_value
    from sympy_extras.core.function import expand
    from sympy_extras.functions.elementary.complexes import abs_
    if expand(e) == ZERO:
        return False
    symbols = sorted((s for s in e.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name)
    point: dict[Symbol, Expr] = {s: Rational(2*i + 3, 7 + i) for i, s in enumerate(symbols)}
    value = reliable_value(abs_(e), 30, point)
    return value is not None and value.is_comparable and bool(value > Rational(1, 10**15))


def _inverse_dominant(p: int, q: int) -> Expr:
    """``1/(GoldenRatio**p*TribonacciConstant**q)``, the powers of the
    golden ratio as ``(-1)**p*(lucas(p) - sqrt(5)*fibonacci(p))/2``."""
    from sympy_extras.functions.combinatorial.numbers import fibonacci, lucas
    golden = (-1)**p*(lucas(p) - sqrt(5)*fibonacci(p))/2 if p else ONE
    return golden*TribonacciConstant**(-q)


def _convergence(problem: _Problem) -> Optional[Boolean]:
    """The condition on the ratios of the geometric terms under which the
    infinite sum converges (``true`` when it is decided), ``None`` when it
    diverges or is not decided."""
    from sympy_extras._numeric import reliable_value
    from sympy_extras.core.relational import lt
    from sympy_extras.functions.elementary.complexes import abs_
    largest: dict[Expr, tuple[int, int]] = {}
    for t in problem.types:
        p = q = 0
        for key, degree in t.degrees:
            if key.family not in _DOMINANT or key.step < 0:
                return None
            golden, tribonacci = _DOMINANT[key.family]
            p += key.step*degree*golden
            q += key.step*degree*tribonacci
        if t.base in largest:
            p0, q0 = largest[t.base]
            if p*_LOG_GOLDEN + q*_LOG_TRIBONACCI < p0*_LOG_GOLDEN + q0*_LOG_TRIBONACCI:
                p, q = p0, q0
        largest[t.base] = (p, q)
    conditions: list[Boolean] = []
    for base, (p, q) in largest.items():
        bound = _inverse_dominant(p, q)
        if not base.free_symbols:
            value = reliable_value(abs_(base) - bound, 30)
            if value is None or not value.is_comparable or not bool(value < -Rational(1, 10**15)):
                return None
            continue
        conditions.append(lt(abs_(base), bound))
    return and_(*conditions) if conditions else true


def _quadratic_field(constants: list[Expr]) -> Optional[Expr]:
    """``sqrt(D)`` or ``I`` when the constants (free of symbols) are
    rational functions of it and of rational numbers, ``None`` otherwise
    (no radical, or several)."""
    from sympy_extras.core.basic import preorder_traversal
    found: set[Expr] = set()
    for c in constants:
        if c.free_symbols:
            return None
        for node in preorder_traversal(c):
            if isinstance(node, ImaginaryUnit):
                found.add(node)
            elif isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer):
                if node.exp.q != 2 or not isinstance(node.base, Integer) or node.base.p <= 1:
                    return None
                found.add(sqrt(node.base))
            elif not isinstance(node, (Rational, Add, Mul, Pow)):
                return None
    return found.pop() if len(found) == 1 else None


def _golden_as_radicals(e: Expr) -> Expr:
    return _e(e._xreplace_evaluated({GoldenRatio: (1 + sqrt(5))/2})) if e.has(GoldenRatio) else e


def _sum(f: Expr, k: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    from sympy_extras.core.function import expand
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.polys.domains.algebraicfield import AlgebraicField
    from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
    from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
    from sympy_extras.simplify.powsimp import powsimp
    from .expr_with_limits import sum_
    if isinstance(a, (Infinity, NaN, ComplexInfinity)) or a.is_infinite is True:
        return None
    infinite = isinstance(b, Infinity)
    if not infinite and (isinstance(b, (NaN, ComplexInfinity)) or b.is_infinite is True):
        return None
    parsed: list[_Term] = []
    for summand in Add.make_args(expand(f)):
        found = _parse(summand, k)
        if found is None:
            return None
        parsed.append(_Term(_golden_as_radicals(found.coefficient), found.polynomial,
                            _golden_as_radicals(found.base), found.atoms))
    if not any(term.atoms for term in parsed):
        return None
    numeric = isinstance(a, Integer)
    for term in parsed:
        for key, offset, _ in term.atoms:
            if key.family in _LOWEST and (not isinstance(a, Integer) or key.step < 0):
                return None
            if key.family in _LOWEST and isinstance(a, Integer) and key.step*a.p + offset < _LOWEST[key.family]:
                # (a term undefined in the range)
                return None
    constants = [c for term in parsed for c in (term.coefficient, term.base, *[x for key, _, _ in term.atoms
                                                                               for x in key.extra])]
    parameters = any((part.free_symbols - {k}) for term in parsed for part in (*constants, term.polynomial))
    # (a quadratic field only without parameters: the polynomial ring over it is not implemented here)
    alpha = _quadratic_field([c for c in constants if not _rational(c)]) \
        if not parameters and any(not _rational(c) for c in constants) else None
    # without a quadratic field, the constants which are no rational functions: generic symbols (those of the
    # factors enter no denominator)
    opaque: dict[Expr, Dummy] = {}
    checked = False

    def generic(e: Expr, entering: bool) -> Expr:
        nonlocal checked
        if alpha is not None or _rational(e):
            return e
        if e not in opaque:
            opaque[e] = Dummy('c')
        checked = checked or entering
        return opaque[e]
    terms: list[_Term] = []
    for term in parsed:
        atoms = tuple((_Key(key.family, tuple(generic(x, True) for x in key.extra), key.step), offset, exponent)
                      for key, offset, exponent in term.atoms)
        terms.append(_Term(generic(term.coefficient, False), term.polynomial, generic(term.base, True), atoms))
    problem = _Problem(terms, k)
    least: list[Optional[int]] = []
    for index, key in enumerate(problem.keys):
        if key.family in _LOWEST and isinstance(a, Integer):
            # (the basis defined at n = a - 1, the empty sum)
            least.append(_LOWEST[key.family] - key.step*(a.p - 1))
            problem.lows[index] = max(problem.lows[index], _LOWEST[key.family] - key.step*(a.p - 1))
        else:
            least.append(None)
    start = a.p - 1 if isinstance(a, Integer) else 0
    back: dict[Basic, Basic] = {d: e for e, d in opaque.items()}
    coefficients: list[Expr]
    unknowns: list[_Unknown]
    at_start: Optional[Expr] = None
    if alpha is not None:
        square = alpha**2
        assert isinstance(square, Integer)
        minimal = [Fraction(1), Fraction(0), Fraction(-square.p)]
        number_field = AlgebraicField(minimal, alpha)
        algebraic: _Values[list[Fraction]] = _Values(problem, number_field, number_field.from_expr)
        found_algebraic = algebraic.antidifference(start)
        if found_algebraic is None:
            return None
        unknowns, solution_algebraic = found_algebraic
        coefficients = [number_field.to_expr(u) for u in solution_algebraic]
        if numeric:
            at_start = number_field.to_expr(algebraic.at(unknowns, solution_algebraic, start))
    else:
        symbols: set[Basic] = set()
        for term in terms:
            for part in (term.coefficient, term.polynomial, term.base,
                         *[x for key, _, _ in term.atoms for x in key.extra]):
                symbols |= part.free_symbols
        symbols.discard(k)
        ordered = sorted(symbols, key=lambda s: str(s))
        renamed: dict[Basic, Basic] = {s: Symbol('_cf%d' % i) for i, s in enumerate(ordered)}
        restored: dict[Basic, Basic] = {v: s for s, v in renamed.items()}
        names = ['_cf%d' % i for i in range(len(ordered))] or ['_cf']
        field = SparseFractionField(RationalPolynomialRing(names))
        rational: _Values[SparseFracElement[Fraction]] = _Values(
            problem, field, lambda e: field.from_expr(_e(e._xreplace_evaluated(renamed))))
        found_rational = rational.antidifference(start)
        if found_rational is None:
            return None
        unknowns, solution_rational = found_rational

        def restore(e: Expr) -> Expr:
            return _e(_e(e._xreplace_evaluated(restored))._xreplace_evaluated(back))
        if checked and not all(_nonzero(restore(field.ring.to_expr(u.denom))) for u in solution_rational):
            return None
        coefficients = [_e(field.to_expr(u)._xreplace_evaluated(restored)) for u in solution_rational]
        if numeric:
            at_start = restore(field.to_expr(rational.at(unknowns, solution_rational, start)))
    n = Dummy('n', integer=True)
    groups: dict[tuple[int, int], list[tuple[_Monomial, Expr]]] = {}
    for unknown, c in zip(unknowns, coefficients):
        if c != ZERO:
            groups.setdefault((unknown.type_index, unknown.level), []).append((unknown.monomial, c))
    pieces: list[Expr] = []
    for (type_index, level), group in groups.items():
        pieces.append(n**level*problem.types[type_index].base**n*_form(problem, group, n, least))
    G = _e(add(*pieces)._xreplace_evaluated(back))
    if at_start is None:
        at_start = _e(G.subs(n, a - 1))
    if infinite:
        condition = _convergence(_Problem([_Term(t.coefficient, t.polynomial, _e(t.base._xreplace_evaluated(back)), t.atoms)
                                           for t in terms], k))
        if condition is None:
            return None
        value = -at_start
        if condition is true:
            return value
        return piecewise((value, condition), (sum_(f, (k, a, b)), true))
    value = powsimp(_e(G.subs(n, b)) - at_start)
    if checked and value.has(NaN, ComplexInfinity):
        return None
    return value


def cfinite_sum(f: ExprLike, k: Symbol, a: ExprLike, b: ExprLike) -> Optional[Expr]:
    """The sum of ``f``, a C-finite term of ``k``, from ``a`` to ``b``
    (``b`` may be ``oo``), ``None`` when ``f`` is not of the form of
    :mod:`~sympy_extras.concrete.cfinite` or no closed form is found.

    The terms are sums of products of polynomials of ``k``, geometric
    terms ``c**k`` and powers of ``fibonacci``, ``lucas``, ``tribonacci``
    (numbers and polynomials) and ``chebyshevt``, ``chebyshevu`` of
    ``alpha*k + beta`` (integers ``alpha != 0`` and ``beta``). The value
    of an infinite sum carries its condition of convergence on the ratios
    of the geometric terms (``Piecewise`` with the sum itself otherwise);
    a sum which diverges is ``None``. The value holds for every integer
    upper limit, below the lower one by Karr's convention; the isolated
    values of the parameters at which it is undefined are not cases here
    (:func:`~sympy_extras.concrete.summations.eval_sum` adds them). The
    functions defined from an index on (``tribonacci`` from 0, ``fibonacci(m,
    x)`` from 1) need an integer lower limit, and the result is written
    with them at indices where they are defined for the empty sum.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.functions import fibonacci, lucas, tribonacci
    >>> from sympy_extras.concrete.cfinite import cfinite_sum
    >>> k, n, x = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('x')
    >>> cfinite_sum(k*fibonacci(k), k, 0, n)
    n*fibonacci(n + 2) - fibonacci(n + 3) + 2
    >>> cfinite_sum(fibonacci(2*k), k, 0, n)
    fibonacci(2*n + 1) - 1
    >>> cfinite_sum(fibonacci(k)*fibonacci(k + 1), k, 0, n)
    -(-1)**n/2 + fibonacci(n + 1)**2 - 1/2
    >>> cfinite_sum(fibonacci(k)*x**k, k, 0, oo)
    Piecewise((-x/(x**2 + x - 1), Abs(x) < -1/2 + sqrt(5)/2), (Sum(x**k*fibonacci(k), (k, 0, oo)), True))
    >>> cfinite_sum(tribonacci(k), k, 0, n)
    -tribonacci(n + 1)/2 + tribonacci(n + 3)/2 - 1/2
    """
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    term, low, high = to_expr(f), to_expr(a), to_expr(b)
    if not _has_atoms(term):
        return None
    return attempt(lambda: _sum(term, k, low, high), settings.timeout, native=True)


def cfinite_sum_method(f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """The method of :mod:`~sympy_extras.concrete._sum_methods`: the sums
    of C-finite terms (a cheap test first: the term has one of the
    functions). The functions defined from an index on (``tribonacci``,
    ``fibonacci(m, x)``) are taken in infinite sums only: the cases of
    :func:`~sympy_extras.concrete.summations.eval_sum` evaluate a finite
    sum below its range (Karr's convention), where they raise
    ``ValueError``; :func:`cfinite_sum` sums them."""
    if not _has_atoms(f):
        return None
    if not isinstance(b, Infinity) and any(_family_of(_e(node)) in _LOWEST for node in f.atoms(DefinedFunction)):
        return None
    return cfinite_sum(f, i, a, b)
