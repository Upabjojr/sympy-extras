r"""Antiderivatives in classical polylogarithms of any weight: logarithms,
``polylog(k, g)`` for ``k >= 2`` and rational functions ``g``.

The class
=========

The integrand ``f`` is a polynomial in logarithms, inverse tangents and
inverse hyperbolic tangents of rational functions of ``x`` and in
polylogarithms ``polylog(k, h)`` of rational functions ``h``, with rational
functions of ``x`` as coefficients (``log(x)*log(1 - x)/x``,
``atan(x)*log(x)/x``, ``polylog(2, x)/(1 - x)``).  Its antiderivative,
when one is found, is a polynomial in logarithms and polylogarithms of
rational functions, with rational coefficients on its elementary part
and constant coefficients on the rest.

The algorithm
=============

1. **Hermite reduction by weight.**  Give the logarithms and the inverse
   tangents the weight 1 and ``polylog(k, h)`` the weight ``k``; the
   derivative of a monomial of weight ``s`` is a rational function times
   monomials of weight ``s - 1`` (``polylog(k, h)' == polylog(k - 1,
   h)*h'/h``, ``polylog(2, h)' == -log(1 - h)*h'/h``) plus the derivative of
   its coefficient.  From the highest weight down, the coefficient ``h_m``
   of each monomial ``T**m`` is split by Hermite's reduction ([Bronstein]_
   Section 2.2) into ``R' + B``, ``B`` proper with a square-free
   denominator; ``R*T**m`` goes into the elementary part ``w`` and its
   derivative is taken off the lower weights.  What remains, ``f - w'``,
   is ``Sum(T**m*B_m)`` with every ``B_m`` a combination of
   ``1/(x - beta)`` with constant coefficients: a *pure* integrand, whose
   antiderivative has the weight of ``T**m`` plus one.

2. **The pure part in a free differential ring.**  Over the splitting
   field of the denominators and of the arguments, the roots ``beta``
   (the *letters*) and the point at infinity give the candidate arguments
   of the polylogarithms: the cross-ratios

   .. math::

       g = \frac{(x - a)(b - c)}{(x - c)(b - a)},

   for distinct points ``a, b, c`` (``g`` is 0 at ``a``, 1 at ``b`` and
   infinite at ``c``; one of them may be the point at infinity), so that
   ``g`` and ``1 - g`` are products of powers of the letters.  The
   generators of the ring are the logarithms of the integrand (the inverse
   tangents written as logarithms: ``atan(z) == I*(log(1 - I*z) - log(1 +
   I*z))/2``, an identity of the principal branches), one logarithm for
   each letter, the logarithms ``log(1 - g)``, *as these very nodes*, and
   ``polylog(k, g)``; each has a derivative which is a generator of weight
   one less times a combination ``Sum(n_beta/(x - beta))`` with integer
   multiplicities.  An antiderivative of the pure part is sought as a
   combination with constant coefficients of the monomials of the ring
   (``polylog(k, g)`` times logarithms, products of logarithms, products of
   two polylogarithms when the integrand has one), equal to the integrand
   in the ring: a linear system whose matrix has integer entries and whose
   right-hand side holds the residues, solved over the rationals for each
   coordinate of the residues (weight by weight: the derivation lowers the
   weight by exactly one, so the systems of the weights are independent).

The identity holds in the ring, whose generators are treated as
independent, and the ring maps to functions by values that satisfy every
rule of its derivation: ``log(A)' == A'/A`` for any branch, and the
polylogarithms satisfy theirs with the *principal* ``log(1 - g)``, the
very node of the ring.  No identity between the values of different
logarithms (``log(x/(x + 1)) == log(x) - log(x + 1)``, true on part of
the plane only) is used, so an antiderivative found is one at every point
where its functions are analytic: no branch is chosen.  Each answer is
checked numerically besides (its derivative at complex points of both half
planes and at the real points where the integrand is real), and refused
when the check fails.

What is not decided
===================

For weight 2 (elementary functions and dilogarithms) Baddoura's theorem
makes :func:`~.polylogarithms.dilog_integrate` a decision procedure.  For
the weights 3 and more no Liouville theorem is known over towers of
logarithms: Hebisch [Hebisch]_ proves one for the dilogarithm and, for
polylogarithms of higher order, only the descent through exponential
extensions (his Theorem 3.1), and Goncharov's criteria on the symbol
decide the expressibility of a *pure* function by classical
polylogarithms modulo products, not that of an integral by elementary
functions and polylogarithms.  So this module only finds antiderivatives:
``None`` means that none was found among its candidates (a function which
needs a multiple polylogarithm, an argument which is not a cross-ratio of
the letters, an identity between polylogarithms which the free ring does
not see), never that none exists.

This module is original code (no part of it is ported from SymPy).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import log, polylog
>>> from sympy_extras.integrals.risch.higher_polylogarithms import higher_polylog_antiderivative
>>> x = symbols('x')
>>> higher_polylog_antiderivative(log(x)*log(1 - x)/x, x)
-log(x)*polylog(2, x) + polylog(3, x)
>>> higher_polylog_antiderivative(polylog(2, x)/x, x)
polylog(3, x)

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Section 2.2 (Hermite
   reduction), Chapter 5 (primitive monomials).
.. [Lewin] L. Lewin, *Polylogarithms and associated functions*,
   North-Holland, 1981: chapters 1, 6 and 7 (the derivatives and the
   functional equations of the polylogarithms).
.. [Hebisch] W. Hebisch, "Integration in terms of polylogarithm",
   arXiv:1810.05865 (2019): Theorems 3.1 to 3.3.
.. [DGR] C. Duhr, H. Gangl, J. R. Rhodes, "From polygons and symbols to
   polylogarithmic functions", JHEP 10 (2012) 075: the cross-ratios of the
   letters as the arguments of the classical polylogarithms of a fit.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import count_ops, diff, expand
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Float, I, Integer, Rational
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.functions.elementary.hyperbolic import Acoth, Atanh
from sympy_extras.functions.elementary.trigonometric import Acot, Atan, atan
from sympy_extras.functions.special.zeta_functions import PolyLog, polylog
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.simplify.radsimp import fraction
from .polylogarithms import _hermite, _linear_factors, _logarithms, _number, _polynomial_roots

__all__ = ['HigherPolylogResult', 'higher_polylog_integrate', 'higher_polylog_antiderivative']

#: an exponent vector of the generators, as sorted pairs (index, exponent)
Monomial = tuple[tuple[int, int], ...]

#: the functions of the integrand which are logarithms of rational functions
_LOGARITHMIC: Final[tuple[type[Basic], ...]] = (Log, Atan, Acot, Atanh, Acoth)

#: the most unknowns of one linear system (beyond it the integrand is refused)
_MAX_COLUMNS: Final[int] = 6000

#: the most letters (roots of the denominators and of the arguments)
_MAX_LETTERS: Final[int] = 7

#: an answer with more terms than this is shortened by dropping unknowns,
#: in at most this many trials
_SHORT: Final[int] = 4
_MAX_TRIALS: Final[int] = 60

#: the highest weight of an antiderivative sought
_MAX_WEIGHT: Final[int] = 6

#: the ranks of the chains: below the first, the polylogarithms of the
#: integrand, of its arguments and of the real polynomials ``(x - a)/(b -
#: a)``; below the second, those of real cross-ratios
_REAL_POLYNOMIAL: Final[int] = 1000
_REAL: Final[int] = 4000

#: the bits of the numerical check, and its tolerance relative to the integrand
_PRECISION: Final[int] = 120
_TOLERANCE: Final[float] = 1e-25

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)


@dataclass(frozen=True)
class HigherPolylogResult:
    """The result of :func:`higher_polylog_integrate`: ``antiderivative``
    (``None`` when none was found), its ``weight`` (the highest weight of
    its terms) and the ``reason`` (what failed, or ``'found'``)."""
    antiderivative: Optional[Expr]
    weight: Optional[int]
    reason: str


class _OutOfScope(Exception):
    """The integrand is not in the class of the module, or a root is not
    found (the message says why)."""


# ---------------------------------------------------------------------
# the integrand as a polynomial in its functions

@dataclass(frozen=True)
class _Function:
    """A function of the integrand: ``node``, its ``weight``, the dummy
    standing for it, and its derivative as pairs (monomial of the
    functions, rational function)."""
    node: Expr
    weight: int
    symbol: Symbol
    derivative: tuple[tuple[Monomial, Expr], ...]


def _argument(node: Basic) -> Expr:
    argument = node.args[-1]
    if not isinstance(argument, Expr):
        raise _OutOfScope('the argument of %s is not an expression' % node)
    return argument


def _rational_argument(a: Expr, x: Symbol) -> bool:
    return a.is_rational_function(x) and not a.has(*_LOGARITHMIC, PolyLog)


#: the points at which two rational functions are compared before an
#: exact comparison
_PROBES: Final[tuple[Expr, ...]] = (Rational(7, 13) + Rational(3, 11) * I, Rational(-17, 19) + Rational(5, 23) * I)


def _same(a: Expr, b: Expr) -> bool:
    """Whether the rational functions ``a`` and ``b`` are equal: different
    when their values differ at a probe point, else compared exactly."""
    if a == b:
        return True
    symbols = (a - b).free_symbols
    for point in _PROBES:
        rule: dict[Basic, Basic] = {s: point for s in symbols}
        try:
            u, v = numeric_value(a.xreplace(rule), 80), numeric_value(b.xreplace(rule), 80)
        except (ValueError, TypeError, ZeroDivisionError, ArithmeticError):
            break
        if u is None or v is None:
            break
        if abs(u - v) > 1e-15 * (1 + abs(u) + abs(v)):
            return False
    try:
        return _number(cancel(expand(a - b))) == 0
    except (BasePolynomialError, ValueError, TypeError, ZeroDivisionError):
        return False


def _without_order_one(f: Expr) -> Expr:
    """``polylog(1, h)`` written ``-log(1 - h)``."""
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(f):
        if isinstance(node, PolyLog) and node.args[0] == 1:
            rule[node] = -log(cancel(1 - _argument(node)))
    return f.xreplace(rule) if rule else f


def _order(node: PolyLog) -> int:
    k = node.args[0]
    if not isinstance(k, Integer) or int(k) < 2:
        raise _OutOfScope('the order of %s is not an integer at least 2' % node)
    return int(k)


def _functions(f: Expr, x: Symbol) -> list[_Function]:
    """The logarithms, inverse tangents and polylogarithms of ``f``, with
    the lower polylogarithms and the logarithms ``log(1 - h)`` their
    derivatives need."""
    nodes: list[Expr] = []

    def add(node: Expr) -> int:
        for i, other in enumerate(nodes):
            if other == node:
                return i
        nodes.append(node)
        return len(nodes) - 1

    for node in preorder_traversal(f):
        if not isinstance(node, Expr) or not node.has(x):
            continue
        if isinstance(node, _LOGARITHMIC):
            if not _rational_argument(_argument(node), x):
                raise _OutOfScope('%s is not a function of a rational function of %s' % (node, x))
            add(node)
        elif isinstance(node, PolyLog):
            _order(node)
            if not _rational_argument(_argument(node), x):
                raise _OutOfScope('%s is not a polylogarithm of a rational function of %s' % (node, x))
            add(node)
    # the closure: polylog(k, h) needs polylog(k - 1, h), ..., log(1 - h)
    i = 0
    while i < len(nodes):
        node = nodes[i]
        if isinstance(node, PolyLog):
            k, h = _order(node), _argument(node)
            if k > 2:
                add(polylog(k - 1, h))
            else:
                one = cancel(1 - h)
                if not any(isinstance(n, Log) and _same(_argument(n), one) for n in nodes):
                    add(log(one))
        i += 1
    symbols = [Dummy('polylog_weight_%d' % i) for i in range(len(nodes))]

    def index_of(e: Expr) -> int:
        for j, n in enumerate(nodes):
            if n == e:
                return j
        raise _OutOfScope('the function %s is missing' % e)

    functions: list[_Function] = []
    for node, symbol in zip(nodes, symbols):
        if isinstance(node, PolyLog):
            k, h = _order(node), _argument(node)
            rate = cancel(diff(h, x) / h)
            if k > 2:
                lower = index_of(polylog(k - 1, h))
                derivative: tuple[tuple[Monomial, Expr], ...] = ((((lower, 1),), rate),)
            else:
                one = cancel(1 - h)
                lower = next(j for j, n in enumerate(nodes) if isinstance(n, Log) and _same(_argument(n), one))
                derivative = ((((lower, 1),), -rate),)
            functions.append(_Function(node, k, symbol, derivative))
        else:
            eta = cancel(diff(node, x))
            if not eta.is_rational_function(x):
                raise _OutOfScope('the derivative of %s is not rational' % node)
            functions.append(_Function(node, 1, symbol, (((), eta),)))
    return functions


def _polynomial(f: Expr, x: Symbol, functions: Sequence[_Function]) -> dict[Monomial, Expr]:
    """``f`` as a polynomial in the functions with rational coefficients."""
    rule: dict[Basic, Basic] = {g.node: g.symbol for g in functions}
    replaced = f.xreplace(rule)
    symbols = [g.symbol for g in functions]
    if replaced.has(*_LOGARITHMIC, PolyLog) or not replaced.is_polynomial(*symbols):
        raise _OutOfScope('the integrand is not a polynomial in its functions')
    try:
        p = Poly(expand(replaced), *symbols)
    except (BasePolynomialError, ValueError, TypeError) as error:
        raise _OutOfScope('the integrand is not a polynomial in its functions (%s)' % error)
    found: dict[Monomial, Expr] = {}
    for exponents, coefficient in p.terms():
        c = cancel(coefficient)
        if not c.is_rational_function(x):
            raise _OutOfScope('the coefficient %s is not a rational function of %s' % (c, x))
        if c != 0:
            found[tuple((i, e) for i, e in enumerate(exponents) if e)] = c
    return found


# ---------------------------------------------------------------------
# monomials

def _weight(m: Monomial, weights: Sequence[int]) -> int:
    return sum(weights[i] * e for i, e in m)


def _times(m: Monomial, i: int, e: int = 1) -> Monomial:
    exponents = dict(m)
    exponents[i] = exponents.get(i, 0) + e
    return tuple(sorted((j, k) for j, k in exponents.items() if k))


def _monomial_expr(m: Monomial, nodes: Sequence[Expr]) -> Expr:
    total: Expr = _ONE
    for i, e in m:
        total = total * nodes[i]**e
    return total


# ---------------------------------------------------------------------
# 1. Hermite reduction by weight

def _reduce(f: dict[Monomial, Expr], functions: Sequence[_Function], x: Symbol
            ) -> tuple[dict[Monomial, Expr], dict[Monomial, Expr]]:
    """``f == w' + Sum(T**m*B_m)``: the coefficients of ``w`` and the
    ``B_m`` (proper, square-free denominators), monomial by monomial from
    the highest weight down (module docstring)."""
    weights = [g.weight for g in functions]
    remaining = dict(f)
    w: dict[Monomial, Expr] = {}
    pure: dict[Monomial, Expr] = {}
    while remaining:
        top = max(_weight(m, weights) for m in remaining)
        level = [m for m in remaining if _weight(m, weights) == top]
        for m in level:
            h = remaining.pop(m)
            R, B = _hermite(h, x)
            if B != 0:
                pure[m] = B
            if R == 0:
                continue
            w[m] = cancel(w.get(m, _ZERO) + R)
            # take R*D(T**m) off the lower weights
            for i, e in m:
                rest = _times(m, i, -1)
                for lower, rate in functions[i].derivative:
                    target = rest
                    for j, k in lower:
                        target = _times(target, j, k)
                    value = cancel(remaining.get(target, _ZERO) - e * R * rate)
                    if value == 0:
                        remaining.pop(target, None)
                    else:
                        remaining[target] = value
    return w, pure


# ---------------------------------------------------------------------
# 2. the free differential ring of the pure part

@dataclass(frozen=True)
class _Generator:
    """A generator of the ring: its ``node``, ``weight``, the derivative
    ``sign*lower*Sum(n_beta/(x - beta))`` (``lower`` the index of a
    generator, ``None`` for a logarithm) and whether it is a logarithm of
    the integrand or of a letter (``core``)."""
    node: Expr
    weight: int
    lower: Optional[int]
    sign: int
    vector: tuple[tuple[int, int], ...]
    core: bool


class _Alphabet:
    """The letters (roots) found so far, identified exactly."""

    def __init__(self) -> None:
        self.roots: list[Expr] = []

    def letter(self, beta: Expr) -> int:
        for i, r in enumerate(self.roots):
            if r == beta or _same(r, beta):
                return i
        if len(self.roots) >= _MAX_LETTERS:
            raise _OutOfScope('more than %d letters' % _MAX_LETTERS)
        self.roots.append(beta)
        return len(self.roots) - 1

    def vector(self, A: Expr, x: Symbol) -> tuple[tuple[int, int], ...]:
        """The multiplicities of the letters in the rational function ``A``
        (negative for its poles)."""
        factors = _linear_factors(A, x)
        if factors is None:
            raise _OutOfScope('the roots of %s are not found in radicals' % A)
        found: dict[int, int] = {}
        for alpha, e in factors:
            i = self.letter(alpha)
            found[i] = found.get(i, 0) + e
        return tuple(sorted((i, e) for i, e in found.items() if e))

    def vector_within(self, A: Expr, x: Symbol) -> Optional[tuple[tuple[int, int], ...]]:
        """The multiplicities of the letters in ``A``, ``None`` when ``A`` has
        a root or a pole which is not a letter."""
        factors = _linear_factors(A, x)
        if factors is None:
            return None
        found: dict[int, int] = {}
        for alpha, e in factors:
            i = next((j for j, r in enumerate(self.roots) if r == alpha or _same(r, alpha)), None)
            if i is None:
                return None
            found[i] = found.get(i, 0) + e
        return tuple(sorted((i, e) for i, e in found.items() if e))

    def residues(self, B: Expr, x: Symbol) -> dict[int, Expr]:
        """The residues of ``B`` (proper, square-free denominator) at its
        poles, by letter."""
        numerator, denominator = fraction(cancel(B))
        poles = _polynomial_roots(denominator, x)
        if poles is None:
            raise _OutOfScope('the roots of %s are not found in radicals' % denominator)
        derivative = diff(denominator, x)
        found: dict[int, Expr] = {}
        for beta, _ in poles:
            residue = _number(numerator.xreplace({x: beta}) / derivative.xreplace({x: beta}))
            if residue != 0:
                i = self.letter(beta)
                found[i] = _number(found.get(i, _ZERO) + residue)
        return found


class _Ring:
    """The generators of the free ring, with the indices of the logarithms
    and of the polylogarithm chains by argument."""

    def __init__(self, x: Symbol, alphabet: _Alphabet) -> None:
        self.x = x
        self.alphabet = alphabet
        self.generators: list[_Generator] = []
        #: the polylogarithm chains: argument, indices of polylog(k, g) by k
        #: (``log(1 - g)`` at 1), multiplicities of the letters in ``g``
        self.chains: list[tuple[Expr, dict[int, int], tuple[tuple[int, int], ...]]] = []
        #: the rank of simplicity of each chain (lower first)
        self.ranks: list[int] = []

    def logarithm(self, A: Expr, core: bool, node: Optional[Expr] = None,
                  vector: Optional[tuple[tuple[int, int], ...]] = None) -> int:
        """The index of the generator ``log(A)`` (``node`` when given; the
        multiplicities of the letters in ``A`` when known), added when it is
        new."""
        for i, g in enumerate(self.generators):
            if g.lower is None and isinstance(g.node, Log) and (vector is None or vector == g.vector) \
                    and _same(_argument(g.node), A):
                if core and not g.core:
                    self.generators[i] = _Generator(g.node, 1, None, 1, g.vector, True)
                return i
        if vector is None:
            vector = self.alphabet.vector(A, self.x)
        if not vector:
            raise _OutOfScope('log(%s) is a constant' % A)
        self.generators.append(_Generator(log(A) if node is None else node, 1, None, 1, vector, core))
        return len(self.generators) - 1

    def chain(self, g: Expr, top: int, nodes: dict[int, Expr], vector: Optional[tuple[tuple[int, int], ...]] = None,
              one: Optional[tuple[Expr, tuple[tuple[int, int], ...]]] = None, rank: int = 0) -> int:
        """The index of the chain of ``polylog(k, g)``, ``2 <= k <= top``
        (with ``nodes`` for those of the integrand), extended to ``top``;
        ``vector`` the multiplicities of the letters in ``g`` and ``one``
        the form of ``1 - g`` with its multiplicities, when known; ``rank``
        its rank of simplicity (the lower kept for a chain met again)."""
        for index, (argument, _, known) in enumerate(self.chains):
            if (vector is None or vector == known) and _same(argument, g):
                self._extend(index, top, nodes)
                self.ranks[index] = min(self.ranks[index], rank)
                return index
        if one is None:
            log_one = self.logarithm(cancel(1 - g), False)
        else:
            log_one = self.logarithm(one[0], False, vector=one[1])
        if vector is None:
            vector = self.alphabet.vector(g, self.x)
        if not vector:
            raise _OutOfScope('%s is a constant' % g)
        self.chains.append((g, {1: log_one}, vector))
        self.ranks.append(rank)
        self._extend(len(self.chains) - 1, top, nodes)
        return len(self.chains) - 1

    def _extend(self, index: int, top: int, nodes: dict[int, Expr]) -> None:
        g, members, vector = self.chains[index]
        for k in range(2, top + 1):
            if k in members:
                continue
            node = nodes.get(k, polylog(k, g))
            self.generators.append(_Generator(node, k, members[k - 1], -1 if k == 2 else 1, vector, False))
            members[k] = len(self.generators) - 1

    def derivative(self, m: Monomial) -> list[tuple[Monomial, int, int]]:
        """The derivative of a monomial: (monomial, letter, integer
        coefficient) triples."""
        found: list[tuple[Monomial, int, int]] = []
        for i, e in m:
            g = self.generators[i]
            rest = _times(m, i, -1)
            if g.lower is not None:
                rest = _times(rest, g.lower)
            for letter, n in g.vector:
                found.append((rest, letter, e * g.sign * n))
        return found


#: a candidate argument: ``g``, ``1 - g``, the multiplicities of the letters
#: in both, and a rank of simplicity (lower first)
CrossRatio = tuple[Expr, Expr, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...], int]


def _vector(pairs: Sequence[tuple[Optional[int], int]]) -> tuple[tuple[int, int], ...]:
    """The multiplicities of the finite letters among ``pairs``."""
    found: dict[int, int] = {}
    for letter, n in pairs:
        if letter is not None:
            found[letter] = found.get(letter, 0) + n
    return tuple(sorted((i, e) for i, e in found.items() if e))


def _cross_ratios(roots: Sequence[Expr], x: Symbol) -> list[CrossRatio]:
    """The cross-ratios ``g`` of ``x`` and three distinct points among the
    letters and the point at infinity (``None``): ``g`` is 0 at ``a``, 1 at
    ``b``, infinite at ``c``, ``dlog(g) == e_a - e_c``, ``dlog(1 - g) == e_b
    - e_c``; the polynomials ``(x - a)/(b - a)`` first."""
    points: list[Optional[int]] = list(range(len(roots))) + [None]
    found: list[CrossRatio] = []
    for ia, ib, ic in itertools.permutations(points, 3):
        a = None if ia is None else roots[ia]
        b = None if ib is None else roots[ib]
        c = None if ic is None else roots[ic]
        if c is None and a is not None and b is not None:
            g = (x - a) * _number(1 / (b - a))
            one = (b - x) * _number(1 / (b - a))
            rank = 0
        elif a is None and b is not None and c is not None:
            g = _number(b - c) / (x - c)
            one = (x - b) / (x - c)
            rank = 1
        elif b is None and a is not None and c is not None:
            g = (x - a) / (x - c)
            one = _number(a - c) / (x - c)
            rank = 2
        elif a is not None and b is not None and c is not None:
            g = (x - a) * _number((b - c) / (b - a)) / (x - c)
            one = (x - b) * _number((a - c) / (a - b)) / (x - c)
            rank = 3
        else:
            continue
        g, one = cancel(g), cancel(one)
        size = count_ops(g)
        found.append((g, one, _vector([(ia, 1), (ic, -1)]), _vector([(ib, 1), (ic, -1)]),
                      (_REAL if g.has(I) else 0) + 1000 * rank + (int(size) if isinstance(size, Integer) else 999)))
    found.sort(key=lambda item: item[4])
    return found


# ---------------------------------------------------------------------
# the linear algebra over the rationals

#: a coordinate of a right-hand side: the rational coefficient of an
#: irrational number (``1``, ``I``, ``sqrt(2)``, ...)
Coordinates = dict[Expr, Fraction]


def _coordinates(e: Expr) -> Optional[Coordinates]:
    """``e`` as rational coefficients of irrational numbers, ``None`` when a
    coefficient is not rational."""
    found: Coordinates = {}
    for term in Add.make_args(expand(e)):
        if term == 0:
            continue
        if not isinstance(term, Expr):
            return None
        c, rest = term.as_coeff_Mul()
        if not isinstance(c, Rational):
            return None
        value = Fraction(int(c.p), int(c.q))
        found[rest] = found.get(rest, Fraction(0)) + value
    return {k: v for k, v in found.items() if v}


def _solve(rows: list[dict[int, Fraction]], rhs: list[Coordinates], columns: int, excluded: set[int]
           ) -> Optional[dict[int, Coordinates]]:
    """A solution of the sparse system (the free unknowns zero, the pivots
    taken in the order of the columns, so that the solution uses the first
    columns it can; the unknowns ``excluded`` zero), ``None`` when there is
    none."""
    rows = [dict(r) for r in rows]
    rhs = [dict(b) for b in rhs]
    where: dict[int, set[int]] = {}
    for i, row in enumerate(rows):
        for j in row:
            where.setdefault(j, set()).add(i)
    pivot_of: dict[int, int] = {}
    used: set[int] = set()
    for column in range(columns):
        if column in excluded:
            continue
        candidates = [i for i in where.get(column, set()) if i not in used]
        if not candidates:
            continue
        p = min(candidates, key=lambda i: (len(rows[i]), i))
        used.add(p)
        pivot_of[column] = p
        lead = rows[p][column]
        rows[p] = {j: v / lead for j, v in rows[p].items()}
        rhs[p] = {k: v / lead for k, v in rhs[p].items()}
        for i in list(where.get(column, set())):
            if i == p:
                continue
            factor = rows[i][column]
            for j, v in rows[p].items():
                value = rows[i].get(j, Fraction(0)) - factor * v
                if value:
                    if j not in rows[i]:
                        where.setdefault(j, set()).add(i)
                    rows[i][j] = value
                elif j in rows[i]:
                    del rows[i][j]
                    where[j].discard(i)
            for k, v in rhs[p].items():
                value = rhs[i].get(k, Fraction(0)) - factor * v
                if value:
                    rhs[i][k] = value
                else:
                    rhs[i].pop(k, None)
    for i in range(len(rows)):
        if i not in used and rhs[i]:
            return None
    return {column: rhs[p] for column, p in pivot_of.items() if rhs[p]}


# ---------------------------------------------------------------------
# the ansatz

def _combinations(indices: Sequence[int], degree: int) -> list[Monomial]:
    found: list[Monomial] = []
    for combo in itertools.combinations_with_replacement(indices, degree):
        m: Monomial = ()
        for i in combo:
            m = _times(m, i)
        found.append(m)
    return found


def _columns(ring: _Ring, weight: int, chains: Sequence[int], integrand_chains: Sequence[int],
             extras: Sequence[int]) -> list[Monomial]:
    """The monomials of the ansatz of one weight, in the order of
    preference: polylogarithms of the highest order first, the arguments
    in the order of the chains, then products of logarithms (those of the
    integrand and of the letters first, then those with one of the
    logarithms ``extras``)."""
    core = [i for i, g in enumerate(ring.generators) if g.lower is None and g.core]
    found: list[Monomial] = []
    seen: set[Monomial] = set()

    def put(m: Monomial) -> None:
        if m not in seen:
            seen.add(m)
            found.append(m)

    for k in range(weight, 1, -1):
        for c in chains:
            members = ring.chains[c][1]
            if k not in members:
                continue
            for M in _combinations(core, weight - k):
                put(_times(M, members[k]))
    if weight >= 4:
        for h in integrand_chains:
            for c in chains:
                for k in range(2, weight - 1):
                    for j in range(2, weight - k + 1):
                        first, second = ring.chains[h][1].get(k), ring.chains[c][1].get(j)
                        if first is None or second is None:
                            continue
                        for M in _combinations(core, weight - k - j):
                            put(_times(_times(M, first), second))
    for M in _combinations(core, weight):
        put(M)
    for e in extras:
        for M in _combinations(core, weight - 1):
            put(_times(M, e))
    return found


#: the stages of the ansatz: the chains up to a rank, with or without the
#: logarithms ``log(1 - g)`` which are not logarithms of the integrand or
#: of the letters (the smaller ansatz first, for a shorter answer)
Stage = tuple[list[int], list[int]]


def _stages(ring: _Ring) -> list[Stage]:
    order = sorted(range(len(ring.chains)), key=lambda c: (ring.ranks[c], c))
    stages: list[Stage] = []
    for bound in (_REAL_POLYNOMIAL, _REAL, None):
        chains = [c for c in order if bound is None or ring.ranks[c] < bound]
        extras: list[int] = []
        for c in chains:
            i = ring.chains[c][1][1]
            if not ring.generators[i].core and i not in extras:
                extras.append(i)
        for stage in ((chains, []), (chains, extras)):
            if stage not in stages and (stage[1] or not any(s[0] == chains for s in stages)):
                stages.append(stage)
    return stages


def _solve_weight(ring: _Ring, weight: int, target: dict[tuple[Monomial, int], Expr], stages: Sequence[Stage],
                  integrand_chains: Sequence[int]) -> Optional[Expr]:
    """A combination of the monomials of ``weight`` whose derivative is
    ``Sum(target[m, beta]*m/(x - beta))`` (``m`` of weight ``weight - 1``),
    ``None`` when there is none in the ansatz: the stages in turn."""
    for chains, extras in stages:
        found = _solve_stage(ring, weight, target, chains, integrand_chains, extras)
        if found is not None:
            return found
    return None


def _solve_stage(ring: _Ring, weight: int, target: dict[tuple[Monomial, int], Expr], chains: Sequence[int],
                 integrand_chains: Sequence[int], extras: Sequence[int]) -> Optional[Expr]:
    """:func:`_solve_weight` with the chains ``chains`` and the logarithms
    ``extras``."""
    columns = _columns(ring, weight, chains, integrand_chains, extras)
    if len(columns) > _MAX_COLUMNS:
        raise _OutOfScope('%d unknowns at the weight %d' % (len(columns), weight))
    index: dict[tuple[Monomial, int], int] = {}
    rows: list[dict[int, Fraction]] = []
    for j, b in enumerate(columns):
        for m, letter, n in ring.derivative(b):
            key = (m, letter)
            if key not in index:
                index[key] = len(rows)
                rows.append({})
            row = rows[index[key]]
            value = row.get(j, Fraction(0)) + n
            if value:
                row[j] = value
            else:
                row.pop(j, None)
    rhs: list[Coordinates] = [{} for _ in rows]
    for key, residue in target.items():
        coordinates = _coordinates(residue)
        if coordinates is None:
            raise _OutOfScope('the residue %s has a coefficient which is not a number' % residue)
        if not coordinates:
            continue
        if key not in index:
            return None
        rhs[index[key]] = coordinates
    solution = _solve(rows, rhs, len(columns), set())
    if solution is None:
        return None
    # a shorter answer: the columns used dropped one at a time, the last
    # first, while a solution without them is no longer
    excluded: set[int] = set()
    trials = 0
    for j in sorted(solution, reverse=True):
        if len(solution) <= _SHORT or trials >= _MAX_TRIALS:
            break
        if j not in solution:
            continue
        trials += 1
        shorter = _solve(rows, rhs, len(columns), excluded | {j})
        if shorter is not None and len(shorter) <= len(solution):
            excluded.add(j)
            solution = shorter
    total: Expr = _ZERO
    nodes = [g.node for g in ring.generators]
    for j, coordinates in solution.items():
        coefficient: Expr = _ZERO
        for number, q in coordinates.items():
            coefficient = coefficient + Rational(q.numerator, q.denominator) * number
        total = total + coefficient * _monomial_expr(columns[j], nodes)
    return total


# ---------------------------------------------------------------------
# real forms and the numerical check

def _split_i(e: Expr) -> Optional[tuple[Expr, Expr]]:
    """``e == r + I*s`` with ``r, s`` free of ``I``."""
    rule: dict[Basic, Basic] = {I: _ZERO}
    r = e.xreplace(rule)
    s = cancel(expand((e - r) / I))
    if r.has(I) or s.has(I):
        return None
    return cancel(r), s


def _imaginary_argument(z: Basic) -> Optional[tuple[Expr, int]]:
    """``(X, sign)`` for ``z == sign*I*X`` with ``X`` free of ``I``."""
    if not isinstance(z, Expr):
        return None
    parts = _split_i(z)
    if parts is None or parts[0] != 0 or parts[1] == 0:
        return None
    X = parts[1]
    if X.could_extract_minus_sign():
        return cancel(-X), -1
    return X, 1


def real_forms(F: Expr) -> Expr:
    """The pairs ``c1*R*polylog(n, I*X) + c2*R*polylog(n, -I*X)`` of ``F``
    as ``(c1 + c2)*2**(-n)*R*polylog(n, -X**2) + (c1 - c2)/2*R*(polylog(n,
    I*X) - polylog(n, -I*X))`` (``polylog(n, z) + polylog(n, -z) ==
    2**(1 - n)*polylog(n, z**2)``, an identity on the plane cut along the
    real half lines beyond 1 and -1, which ``I*X`` does not reach), and
    ``c1*R*log(1 - I*X) + c2*R*log(1 + I*X)`` as ``(c1 + c2)/2*R*log(1 +
    X**2) - I*(c1 - c2)*R*atan(X)`` for a real ``X`` (the identities of
    :func:`~.polylogarithms._real_forms`)."""
    pairs: dict[tuple[str, int, Expr, Expr], list[Expr]] = {}
    rest: list[Expr] = []
    for term in Add.make_args(expand(F)):
        if not isinstance(term, Expr):
            continue
        coefficient: Expr = _ONE
        others: Expr = _ONE
        key: Optional[tuple[str, int, Expr, int]] = None
        for factor in Mul.make_args(term):
            if not isinstance(factor, Expr):
                continue
            if not factor.has(Symbol):
                coefficient = coefficient * factor
                continue
            if key is None and isinstance(factor, PolyLog) and isinstance(factor.args[0], Integer):
                found = _imaginary_argument(factor.args[1])
                if found is not None:
                    key = ('polylog', int(factor.args[0]), found[0], found[1])
                    continue
            if key is None and isinstance(factor, Log):
                parts = _split_i(_argument(factor))
                if parts is not None and parts[0] == 1 and parts[1] != 0:
                    X = cancel(-parts[1])
                    sign = 1
                    if X.could_extract_minus_sign():
                        X, sign = cancel(-X), -1
                    key = ('log', 1, X, sign)
                    continue
            others = others * factor
        if key is None:
            rest.append(term)
            continue
        pair = pairs.setdefault((key[0], key[1], key[2], others), [_ZERO, _ZERO])
        pair[0 if key[3] == 1 else 1] += coefficient
    total: Expr = Add(*rest) if rest else _ZERO
    for (kind, n, X, R), (c1, c2) in pairs.items():
        if kind == 'polylog':
            k = _number((c1 - c2) / 2)
            total = total + _number((c1 + c2) / 2**n) * R * polylog(n, -X**2) \
                + k * R * polylog(n, I * X) - k * R * polylog(n, -I * X)
        else:
            # c1 multiplies log(1 - I*X), c2 log(1 + I*X)
            total = total + _number((c1 + c2) / 2) * R * log(1 + X**2) - _number(I * (c1 - c2)) * R * atan(X)
    return total


#: the points of the check: complex ones of both half planes, then real ones
_COMPLEX_POINTS: Final[tuple[Expr, ...]] = (Rational(3, 7) + Rational(5, 9) * I, Rational(-5, 6) - Rational(2, 7) * I,
                                            Rational(4, 3) - Rational(3, 5) * I, Rational(-2, 5) + Rational(7, 4) * I)
_REAL_POINTS: Final[tuple[Expr, ...]] = (Rational(-13, 4), Rational(-5, 7), Rational(-1, 3), Rational(3, 11),
                                         Rational(7, 12), Rational(7, 5), Rational(29, 6))


def _without_polylog_one(e: Expr) -> Expr:
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if isinstance(node, PolyLog) and node.args[0] == 1:
            rule[node] = -log(1 - _argument(node))
    return e.xreplace(rule) if rule else e


def _value(e: Expr, values: dict[Basic, Basic]) -> Optional[complex]:
    try:
        value = numeric_value(e.xreplace(values), _PRECISION)
    except (ValueError, TypeError, ZeroDivisionError, ArithmeticError):
        return None
    if value is None:
        return None
    return complex(value)


def _parameter_values(e: Expr, x: Symbol, choice: int) -> dict[Basic, Basic]:
    """Values of the parameters of ``e`` for the check, of the sign their
    assumptions give (both signs over the two choices otherwise)."""
    values: dict[Basic, Basic] = {}
    parameters = sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    for index, symbol in enumerate(parameters):
        magnitude = Rational(5 + 2 * index + choice, 7 + 3 * index)
        if symbol.is_negative is True:
            values[symbol] = -magnitude
        elif symbol.is_positive is True or symbol.is_nonnegative is True or choice == 0:
            values[symbol] = magnitude
        else:
            values[symbol] = -magnitude
    return values


def _checked(F: Expr, f: Expr, x: Symbol) -> bool:
    """Whether ``F' - f`` vanishes at two complex points at least and at
    every real point where ``f`` is real (the derivative by the core,
    ``polylog(1, u)`` written ``-log(1 - u)``), for two choices of the
    values of the parameters when there are some."""
    difference = _without_polylog_one(diff(F, x)) - f
    parameters = any(isinstance(s, Symbol) and s != x for s in (F + f).free_symbols)
    for choice in ((0, 1) if parameters else (0,)):
        values = _parameter_values(F + f, x, choice)
        complex_ = 0
        for point in _COMPLEX_POINTS:
            at = dict(values)
            at[x] = point
            value, scale = _value(difference, at), _value(f, at)
            if value is None or scale is None:
                continue
            if abs(value) > _TOLERANCE * (1 + abs(scale)):
                return False
            complex_ += 1
        if complex_ < 2:
            return False
        for point in _REAL_POINTS:
            at = dict(values)
            at[x] = point
            scale = _value(f, at)
            if scale is None or abs(scale.imag) > _TOLERANCE * (1 + abs(scale)):
                continue
            value = _value(difference, at)
            if value is None or abs(value) > _TOLERANCE * (1 + abs(scale)):
                return False
    return True


# ---------------------------------------------------------------------
# the algorithm

def _integrate(f: Expr, x: Symbol) -> HigherPolylogResult:
    if f.has(I) or f.has(Float):
        return HigherPolylogResult(None, None, 'complex or floating-point coefficients are not handled')
    f = _without_order_one(f)
    try:
        functions = _functions(f, x)
    except _OutOfScope as error:
        return HigherPolylogResult(None, None, str(error))
    if not functions:
        return HigherPolylogResult(None, None, 'no logarithm or polylogarithm of %s' % x)
    try:
        coefficients = _polynomial(f, x, functions)
    except _OutOfScope as error:
        return HigherPolylogResult(None, None, str(error))
    w, pure = _reduce(coefficients, functions, x)
    nodes = [g.node for g in functions]
    elementary: Expr = _ZERO
    for m, R in w.items():
        elementary = elementary + R * _monomial_expr(m, nodes)
    weights = [g.weight for g in functions]
    top = max((_weight(m, weights) for m in pure), default=0) + 1
    if top > _MAX_WEIGHT:
        return HigherPolylogResult(None, None, 'the weight %d is beyond %d' % (top, _MAX_WEIGHT))
    try:
        pure_part = _pure_antiderivative(pure, functions, x, top)
    except _OutOfScope as error:
        return HigherPolylogResult(None, None, str(error))
    if pure_part is None:
        return HigherPolylogResult(None, None, 'no combination of the candidate polylogarithms')
    F = elementary + pure_part
    if F.has(I):
        real = real_forms(F)
        if _checked(real, f, x):
            return HigherPolylogResult(real, top, 'found')
    if not _checked(F, f, x):
        return HigherPolylogResult(None, None, 'the antiderivative found did not pass the numerical check')
    return HigherPolylogResult(F, top, 'found')


def _pure_antiderivative(pure: dict[Monomial, Expr], functions: Sequence[_Function], x: Symbol, top: int
                         ) -> Optional[Expr]:
    """An antiderivative of ``Sum(T**m*B_m)`` in the free ring (module
    docstring), ``None`` when the ansatz has none."""
    if not pure:
        return _ZERO
    alphabet = _Alphabet()
    ring = _Ring(x, alphabet)
    # the functions of the integrand as polynomials in the generators
    images: list[dict[Monomial, Expr]] = []
    core_logs: list[int] = []
    integrand_chains: list[int] = []
    for g in functions:
        if isinstance(g.node, PolyLog):
            continue
        image: dict[Monomial, Expr] = {}
        for sigma, A in _logarithms(g.node, _argument(g.node)):
            i = ring.logarithm(A, True, g.node if isinstance(g.node, Log) else None)
            if i not in core_logs:
                core_logs.append(i)
            key: Monomial = ((i, 1),)
            image[key] = _number(image.get(key, _ZERO) + sigma)
        images.append(image)
    chain_of: dict[int, int] = {}
    for position, g in enumerate(functions):
        if isinstance(g.node, PolyLog):
            h = _argument(g.node)
            same = [n for n in functions if isinstance(n.node, PolyLog) and _same(_argument(n.node), h)]
            nodes: dict[int, Expr] = {_order(n.node): n.node for n in same if isinstance(n.node, PolyLog)}
            c = ring.chain(h, top, nodes, rank=-2)
            chain_of[position] = c
            if c not in integrand_chains:
                integrand_chains.append(c)
    # images of the polylogarithms of the integrand
    full_images: list[dict[Monomial, Expr]] = []
    log_images = iter(images)
    for position, g in enumerate(functions):
        if isinstance(g.node, PolyLog):
            members = ring.chains[chain_of[position]][1]
            full_images.append({((members[_order(g.node)], 1),): _ONE})
        else:
            full_images.append(next(log_images))
    # the residues of the pure part, which add their letters
    residues = {m: alphabet.residues(B, x) for m, B in pure.items()}
    # a logarithm for each letter (log(x) at 0, log(1 - x/beta) elsewhere)
    for i in range(len(alphabet.roots)):
        if any(g.lower is None and g.vector == ((i, 1),) for g in ring.generators):
            continue
        beta = alphabet.roots[i]
        ring.logarithm(x if beta == 0 else cancel(1 - x * _number(1 / beta)), True)
    # the candidate arguments: the arguments A of the logarithms of the
    # integrand, 1 - A and 1/A when they and 1 - g are products of letters
    # (polylog(3, 1 + x**2) for log(1 + x**2)**2/x), then the cross-ratios
    for i in list(core_logs):
        A = _argument(ring.generators[i].node)
        for g_ in (A, cancel(1 - A), cancel(1 / A)):
            if not g_.has(x):
                continue
            one = cancel(1 - g_)
            vector, one_vector = alphabet.vector_within(g_, x), alphabet.vector_within(one, x)
            if vector and one_vector:
                ring.chain(g_, top, {}, vector, (one, one_vector), rank=-1)
    for g_, one, vector, one_vector, rank in _cross_ratios(alphabet.roots, x):
        ring.chain(g_, top, {}, vector, (one, one_vector), rank=rank)
    if len(alphabet.roots) > _MAX_LETTERS:
        raise _OutOfScope('more than %d letters' % _MAX_LETTERS)
    stages = _stages(ring)
    # the right-hand sides by weight
    targets: dict[int, dict[tuple[Monomial, int], Expr]] = {}
    for m, by_letter in residues.items():
        expanded: dict[Monomial, Expr] = {(): _ONE}
        for i, e in m:
            for _ in range(e):
                product: dict[Monomial, Expr] = {}
                for a, ca in expanded.items():
                    for b, cb in full_images[i].items():
                        key = a
                        for j, k in b:
                            key = _times(key, j, k)
                        product[key] = product.get(key, _ZERO) + ca * cb
                expanded = product
        for monomial, factor in expanded.items():
            weight = sum(ring.generators[j].weight * k for j, k in monomial) + 1
            target = targets.setdefault(weight, {})
            for letter, residue in by_letter.items():
                key2 = (monomial, letter)
                target[key2] = _number(target.get(key2, _ZERO) + factor * residue)
    total: Expr = _ZERO
    for weight in sorted(targets):
        target = {k: v for k, v in targets[weight].items() if v != 0}
        if not target:
            continue
        found = _solve_weight(ring, weight, target, stages, integrand_chains)
        if found is None:
            return None
        total = total + found
    return total


def higher_polylog_integrate(f: Expr, x: Symbol) -> HigherPolylogResult:
    """An antiderivative of ``f`` in logarithms and classical
    polylogarithms of rational functions (module docstring), with its
    weight; ``antiderivative`` is ``None`` when none is found among the
    candidates, which proves nothing.

    Parameters
    ==========

    f : Expr
        A polynomial in logarithms, inverse tangents, inverse hyperbolic
        tangents and polylogarithms of rational functions of ``x``, with
        rational functions of ``x`` (rational coefficients) as coefficients.
    x : Symbol
        The variable of integration.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log, polylog
    >>> from sympy_extras.integrals.risch.higher_polylogarithms import higher_polylog_integrate
    >>> x = symbols('x')
    >>> found = higher_polylog_integrate(log(x)**2*log(1 - x)/x, x)
    >>> found.weight, found.antiderivative
    (4, -log(x)**2*polylog(2, x) + 2*log(x)*polylog(3, x) - 2*polylog(4, x))
    """
    return _integrate(f, x)


def higher_polylog_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """The antiderivative of :func:`higher_polylog_integrate`, ``None``
    when none is found.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.risch.higher_polylogarithms import higher_polylog_antiderivative
    >>> x = symbols('x')
    >>> higher_polylog_antiderivative(log(x)*log(1 + x)/x, x)
    -log(x)*polylog(2, -x) + polylog(3, -x)
    """
    return _integrate(f, x).antiderivative
