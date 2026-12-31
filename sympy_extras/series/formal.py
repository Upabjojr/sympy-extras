"""Formal power series on the typed core (SymPy's ``sympy.series.formal``):
:func:`fps` computes the series of a function as an explicit formula for
its coefficients, :class:`FormalPowerSeries` represents it (truncation,
sums, products by constants, derivatives and integrals), and the classes
:class:`FormalPowerSeriesProduct`, :class:`FormalPowerSeriesCompose` and
:class:`FormalPowerSeriesInverse` give the first terms of products,
compositions and inverses.

The algorithm is Gruntz and Koepf's [GK]_ [Koepf]_ as SymPy implements
it. The *rational algorithm* applies when ``f`` or one of its first
derivatives is a rational function: its partial fractions ``c/(x - a)**j``
have the coefficients ``(-1)**j c binomial(j + k - 1, k)/a**(j + k)``,
integrated back as many times as ``f`` was differentiated. The
*hypergeometric algorithm* looks for a simple differential equation
``f**(k) + sum A_j f**(j) = 0`` with rational coefficients ``A_j`` (linear
algebra on the rationally independent terms), turns it into a recurrence
for the coefficients (``x**l f**(j) -> rf(k + 1 - l, j) a(k + j - l)``)
and solves a recurrence of two terms as a hypergeometric term, from the
first coefficients (the limits of the derivatives at 0), after the
transformations which keep the type (``x**n f(x)``, ``f(x**n)``,
``f'(x)``); a differential equation with constant coefficients becomes a
recurrence solved by :func:`~sympy_extras.solvers.recurr.rsolve_linear`.
Expansions at ``x0 != 0``, from the left and at infinity are expansions
at 0 of ``f(x + x0)``, ``f(x0 - x)`` and ``f(1/x)``.

This module is a typed port of SymPy's ``sympy/series/formal.py``. The
partial fractions are those of :func:`~sympy_extras.polys.partfrac.apart`;
with ``full=True`` the denominators are split over their roots
(:func:`~sympy_extras.polys.polyroots.roots`) and the numerators are the
Taylor coefficients of the cofactor at each root (in place of the
``RootSum`` of SymPy's ``apart(full=True)``: the terms are needed one
by one). The
integrals are those of
:func:`~sympy_extras.integrals.indefinite.indefinite_integral` and
:func:`~sympy_extras.integrals.definite.definite_integral`, the linear
systems are solved by fraction-free elimination, the recurrences by
:func:`~sympy_extras.solvers.recurr.rsolve_linear`. Differences: a
partial fraction whose denominator is not a power of a linear polynomial
(an irreducible quadratic, kept by ``apart`` without ``full``) makes the
rational algorithm decline, where SymPy's formula treats it as linear and
is wrong (``fps(1/(x**2 + x + 1))`` gave the series of ``1/(1 + x)``);
``truncate(None)`` gives the iterator, the other methods take no ``n=None``.

Additions to SymPy's algorithm. The functions whose coefficients are no
hypergeometric terms but known in closed form are read off tables, before
the two algorithms: ``tan``, ``cot``, ``sec``, ``csc``, their hyperbolic
counterparts, the squares of ``sec`` and ``csc`` and ``1/(exp(u) -+ 1)`` by
the Bernoulli and Euler numbers (Laurent series included), ``log(cos(u))``
and ``log(cosh(u))``, ``besselj`` and ``besseli`` of any order, ``hyper``,
``lowergamma`` and ``uppergamma``, ``loggamma``, ``digamma`` and
``polygamma`` at ``1 + u`` [DLMF]_, ``exp(a*exp(u))`` by the Bell
polynomials, for ``u = c*x**m``; ``erf``, ``erfc``, ``erfi`` of ``a + c*x``
by the Hermite polynomials; a function ``H(LambertW(u))`` by the
Lagrange-Bürmann formula
``[z**n] H(W(z)) = [w**(n - 1)] H'(w)*exp(-n*w)/n`` ([Comtet]_ 3.8),
whose right-hand side is again a formal power series. When no simple
differential equation is found, the *holonomic route* takes the
differential equation of least order of the closure of the D-finite
functions (:func:`~sympy_extras.integrals.dfinite.annihilators`, after
[Chyzak]_) and solves its recurrence the same way. A function with an
essential singularity at the point (``exp(-x)`` at ``oo``,
``exp(-1/x)`` at 0) has no formal power series and is refused (SymPy
returned the series with the exponentially small part dropped: the zero
series of ``exp(-x)`` at ``oo``). ``fps`` returns within
``settings.timeout``.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import exp, log, sin
>>> from sympy_extras.series.formal import fps
>>> x = Symbol('x')
>>> fps(log(1 + x)).truncate()
x - x**2/2 + x**3/3 - x**4/4 + x**5/5 + O(x**6)
>>> f = fps(sin(x))
>>> f.truncate(8), f.diff(x).truncate(4)
(x - x**3/6 + x**5/120 - x**7/5040 + O(x**8), 1 - x**2/2 + O(x**4))
>>> fps(exp(x)).compose(f).truncate(5)
1 + x + x**2/2 - x**4/8 + O(x**5)

References
==========

.. [GK] D. Gruntz, W. Koepf, Maple package on formal power series,
   Maple Technical Newsletter 2 (1995) 22-28.
.. [Koepf] W. Koepf, Power series in computer algebra, Journal of
   Symbolic Computation 13 (1992) 581-603.
.. [Comtet] L. Comtet, Advanced combinatorics, Reidel, 1974 (the
   compositions by Bell polynomials, the Lagrange-Bürmann formula).
.. [DLMF] NIST Digital Library of Mathematical Functions, 4.19, 4.33,
   5.7.3, 5.15.1, 8.7.1, 10.2.2, 10.25.2, 16.2.1, 24.2.
.. [Chyzak] F. Chyzak, An extension of Zeilberger's fast algorithm to
   general holonomic functions, Discrete Mathematics 217 (2000) 115-134.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/formal.py, sympy/functions/combinatorial/numbers.py
# (bell._bell_incomplete_poly) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing; Coeff split into a node and coeff_of; the full partial fractions
# by Taylor coefficients at the roots; non-linear denominators declined; no n=None but truncate's.
# ---------------------------------------------------------------------
from __future__ import annotations

from collections.abc import Iterator
from itertools import count
from math import lcm
from typing import Final, Optional, Sequence, Union, overload

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, IntegrationSpec, as_expr, factors_of, terms_of, to_expr
from sympy_extras.core.function import AppliedUndef, Derivative, DefinedFunction, UndefinedFunction, expand, expand_mul, expand_power_base
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Number, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import eq
from sympy_extras.core.symbol import Dummy, Symbol, Wild
from sympy_extras.functions.combinatorial.factorials import factorial, rf
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.integers import ceiling, floor, frac
from sympy_extras.functions.elementary.miscellaneous import max_, min_
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise, piecewise
from sympy_extras.series.sequences import EmptySequence, SeqBase, SeqFormula, sequence
from sympy_extras.series.series_class import SeriesBase

__all__ = ['fps', 'compute_fps', 'FormalPowerSeries', 'FiniteFormalPowerSeries', 'FormalPowerSeriesProduct',
           'FormalPowerSeriesCompose', 'FormalPowerSeriesInverse', 'Coeff', 'coeff_of', 'rational_algorithm',
           'rational_independent', 'simpleDE', 'exp_re', 'hyper_re', 'rsolve_hypergeometric', 'solve_de',
           'hyper_algorithm']

#: a formula of the coefficients: ``(formula, independent terms, first index)``
Formula = tuple[Expr, Expr, Expr]
#: the coefficients, the powers and the independent terms of a series
SeriesTerms = tuple[SeqFormula, SeqFormula, Expr]
#: hypergeometric solutions: pairs ``(term, exponent)``
Solutions = list[tuple[Expr, Expr]]

_ZERO: Final[Integer] = Integer(0)
_ONE: Final[Integer] = Integer(1)


# ----------------------------------------------------------------------
# helpers


def _lt(a: Expr, b: ExprLike) -> bool:
    """``a < b`` decided (SymPy raises ``TypeError`` when it cannot)."""
    d = to_expr(b) - a
    if d.is_extended_positive is True:
        return True
    if d.is_extended_nonpositive is True:
        return False
    raise TypeError("cannot determine truth value of %s < %s" % (a, b))


def _is_zero(e: Expr) -> bool:
    return isinstance(e, Number) and e == 0


def _coeff_add(e: Expr, deps: Sequence[Basic]) -> tuple[Expr, tuple[Expr, ...]]:
    """SymPy's ``e.as_coeff_add(*deps)``: the terms free of ``deps`` added,
    and the tuple of the others."""
    independent: list[Expr] = []
    dependent: list[Expr] = []
    for t in terms_of(e):
        (dependent if t.has(*deps) else independent).append(t)
    return add(*independent), tuple(dependent)


def _dependent_factor(e: Expr, pattern: Union[Basic, type[Basic]]) -> Expr:
    """The first factor of ``e`` which has ``pattern`` (SymPy's
    ``e.as_coeff_mul(pattern)[1][0]``)."""
    for f in factors_of(e):
        if f.has(pattern):
            return f
    raise ValueError("no factor of %s has %s" % (e, pattern))


def _derivative(gx: Expr, x: Symbol, i: int) -> Expr:
    """``Derivative(g(x), x, i)``: ``g(x)`` itself for ``i = 0``."""
    return gx if i == 0 else Derivative(gx, (x, i))


def _limit0(e: Expr, x: Symbol) -> Expr:
    from sympy_extras.core.limits import limit
    return limit(e, x, 0)


def _limit_right(e: Expr, w: Symbol) -> Optional[Expr]:
    """The finite limit of ``e`` at 0 from the right, or ``None``."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import Limit, limit
    try:
        found = limit(e, w, 0, '+')
    except (NotImplementedError, ValueError, PoleError):
        return None
    return None if found.has(Limit, w) or found.is_finite is not True and found.is_number else found


def _integrate(e: Expr, x: Symbol) -> Expr:
    """SymPy's ``integrate(e, x)``: an antiderivative, the unevaluated
    integral when there is none."""
    if not e.has(x):
        return e * x
    from sympy_extras.integrals.indefinite import indefinite_integral
    return indefinite_integral(e, x)


def _roots(p: Expr, k: Symbol) -> dict[Expr, int]:
    """The roots of the polynomial ``p`` in ``k`` (none for a constant)."""
    from sympy_extras.polys.polyerrors import GeneratorsNeeded, PolynomialError
    from sympy_extras.polys.polyroots import roots
    if not p.has(k):
        return {}
    try:
        found = roots(p, k)
    except (GeneratorsNeeded, PolynomialError):
        return {}
    return found if isinstance(found, dict) else {}


def _numerator(e: Expr) -> Expr:
    return e.as_numer_denom()[0]


def _linsolve(equations: Sequence[Expr], unknowns: Sequence[Symbol]) -> dict[Symbol, Expr]:
    """SymPy's ``linsolve`` as ``fps`` reads it: the unknowns mapped to
    their values, the free unknowns to themselves; empty when there is no
    solution. The equations are linear in the unknowns with coefficients
    in any expressions (Gauss-Jordan elimination, ``cancel`` deciding the
    zeros)."""
    from sympy_extras.polys.polytools import cancel
    zeros: dict[Expr, Expr] = {u: _ZERO for u in unknowns}
    rows: list[list[Expr]] = []
    for e in equations:
        row = [cancel(e.diff(u)) for u in unknowns]
        if any(c.has(*unknowns) for c in row):
            return {}
        row.append(cancel(e.subs(zeros)))
        rows.append(row)
    n = len(unknowns)
    pivots: list[int] = []
    r = 0
    for c in range(n):
        p = next((i for i in range(r, len(rows)) if cancel(rows[i][c]) != 0), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        lead = rows[r][c]
        rows[r] = [cancel(v / lead) for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                factor = rows[i][c]
                rows[i] = [cancel(a - factor * b) for a, b in zip(rows[i], rows[r])]
        pivots.append(c)
        r += 1
    for row in rows[r:]:
        if cancel(row[n]) != 0:
            return {}
    solution: dict[Symbol, Expr] = {u: u for u in unknowns}
    for i, c in enumerate(pivots):
        value: Expr = -rows[i][n]
        for j in range(n):
            if j != c and j not in pivots[:i] and rows[i][j] != 0:
                value = value - rows[i][j] * unknowns[j]
        solution[unknowns[c]] = cancel(value)
    return solution


def _rsolve(equation: Expr, y: AppliedUndef, init: dict[AppliedUndef, Union[Expr, int]]) -> Optional[Expr]:
    """SymPy's ``rsolve`` with initial values: ``None`` when no closed form
    is found."""
    from sympy_extras.solvers.recurr import rsolve_linear
    try:
        return rsolve_linear(equation, y, init)
    except (ValueError, NotImplementedError, TypeError, ZeroDivisionError):
        return None


def _taylor_shift_division(d: list[Expr], a: Expr) -> list[Expr]:
    """The quotient of the polynomial of coefficients ``d`` (highest first)
    by ``x - a``, ``a`` a root (synthetic division)."""
    quotient: list[Expr] = []
    carry: Expr = _ZERO
    for c in d[:-1]:
        carry = expand(c + a * carry)
        quotient.append(carry)
    return quotient


def _apart_full(f: Expr, x: Symbol) -> Optional[Expr]:
    """The full partial fraction decomposition of the rational function
    ``f`` with numerical coefficients: the polynomial part and the terms
    ``c/(x - a)**j`` for every root ``a`` of the denominator; ``None``
    when a root is not found or a coefficient is symbolic."""
    from sympy_extras.polys.polytools import Poly, cancel
    from sympy_extras.simplify.radsimp import radsimp
    num, den = cancel(f).as_numer_denom()
    if (num.free_symbols | den.free_symbols) - {x}:
        return None
    P, Q = Poly(num, x), Poly(den, x)
    polynomial, remainder = P.div(Q)
    terms: list[Expr] = [polynomial.as_expr()]
    _, factors = Q.sqf_list()
    whole = remainder.as_expr() / Q.as_expr()
    for d, n in factors:
        if d.degree() <= 0:
            continue
        found = _roots(d.as_expr(), x)
        if sum(found.values()) != d.degree():
            return None
        cofactor = cancel(whole * d.as_expr()**n)
        coefficients = d.all_coeffs()
        for a in found:
            w = add(*[c * x**(len(coefficients) - 2 - i) for i, c in enumerate(_taylor_shift_division(coefficients, a))])
            g = cofactor / w**n
            derivative = g
            for j in range(n):
                if j:
                    derivative = derivative.diff(x) / j
                c = radsimp(expand(derivative.subs(x, a)))
                terms.append(c / (x - a)**(n - j))
    return add(*terms)


def _apart(f: Expr, x: Symbol, full: bool) -> Optional[Expr]:
    from sympy_extras.polys.partfrac import apart
    if full:
        found = _apart_full(f, x)
        if found is not None:
            return found
    try:
        return apart(f, x)
    except (NotImplementedError, ValueError, TypeError, ArithmeticError):
        return None


# ----------------------------------------------------------------------
# the rational algorithm


# PORTED FROM SYMPY: sympy/series/formal.py:rational_algorithm
def rational_algorithm(f: Expr, x: Symbol, k: Symbol, order: int = 4, full: bool = False) -> Optional[Formula]:
    """The formula of the coefficients of the power series of ``f`` at 0 by
    the rational algorithm, when ``f`` or one of its first ``order``
    derivatives is a rational function: ``(formula, independent terms,
    first index)``, ``None`` otherwise.

    The partial fractions are those of ``apart``; with ``full=True`` the
    denominators are split over their roots (more functions, slower).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.series.formal import rational_algorithm
    >>> x, k = symbols('x k')
    >>> rational_algorithm(1/(1 - x), x, k)
    (1, 0, 0)
    >>> rational_algorithm(log(1 + x), x, k)
    (-1/((-1)**k*k), 0, 1)
    """
    derivative = f
    ds: list[Expr] = []
    for i in range(order + 1):
        if i:
            derivative = derivative.diff(x)
        if derivative.is_rational_function(x):
            coeff: Expr = _ZERO
            sep: Expr = _ZERO
            terms = _apart(derivative, x, full)
            if terms is None:
                return None
            for t in terms_of(terms):
                num, den = t.as_numer_denom()
                if not den.has(x):
                    sep = sep + t
                    continue
                if isinstance(den, Mul):
                    independent, den = den.as_independent(x, as_Add=False)
                    num = num / independent
                base, exponent = den.as_base_exp()
                if not isinstance(exponent, Integer):
                    return None
                j = int(exponent)
                a, xterms = _coeff_add(base, [x])
                if _is_zero(a):
                    sep = sep + t
                    continue
                # SymPy reads every denominator as a power of a linear
                # polynomial: an irreducible quadratic (kept by apart without
                # full) gave a wrong formula, here the algorithm declines
                if len(xterms) != 1:
                    return None
                xc, rest = xterms[0].as_independent(x, as_Add=False)
                if rest != x:
                    return None
                a = -a / xc
                num = num / xc**j
                # binomial(j + k - 1, k) rewritten with factorials
                binom = factorial(j + k - 1) / (factorial(k) * factorial(j - 1))
                coeff = coeff + (-1)**j * num * binom / a**(j + k)
            if coeff.is_zero:
                return None
            if coeff.has(x) or coeff.has(zoo) or coeff.has(oo) or coeff.has(nan):
                return None
            for j in range(i):
                coeff = coeff / (k + j + 1)
                sep = _integrate(sep, x)
                sep = sep + _limit0(ds.pop() - sep, x)  # the constant of integration
            return (coeff.subs(k, k - i), sep, Integer(i))
        ds.append(derivative)
    return None


# PORTED FROM SYMPY: sympy/series/formal.py:rational_independent
def rational_independent(terms: Sequence[Expr], x: Symbol) -> list[Expr]:
    """The terms grouped into sums whose quotients are not rational
    functions of ``x`` (the rationally independent terms).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import sin, cos
    >>> from sympy_extras.series.formal import rational_independent
    >>> x = Symbol('x')
    >>> rational_independent([cos(x), sin(x)], x)
    [cos(x), sin(x)]
    >>> rational_independent([x**2, sin(x), x*sin(x), x**3], x)
    [x**3 + x**2, x*sin(x) + sin(x)]
    """
    from sympy_extras.polys.polytools import cancel
    if not terms:
        return []
    ind = list(terms[0:1])
    for t in terms[1:]:
        n = t.as_independent(x)[1]
        for i, term in enumerate(ind):
            d = term.as_independent(x)[1]
            q = cancel(n / d)
            if q.is_rational_function(x):
                ind[i] = ind[i] + t
                break
        else:
            ind.append(t)
    return ind


# PORTED FROM SYMPY: sympy/series/formal.py:simpleDE
def simpleDE(f: Expr, x: Symbol, g: UndefinedFunction, order: int = 4) -> Iterator[tuple[Expr, int]]:
    """The simple differential equations ``g**(k) + sum A_j g**(j) = 0``
    with rational coefficients ``A_j`` which ``f`` satisfies, for ``k`` up
    to ``order``, as pairs ``(DE, k)`` (the equations may keep free
    parameters ``a0, a1, ...``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Function
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.series.formal import simpleDE
    >>> x, f = Symbol('x'), Function('f')
    >>> next(simpleDE(exp(x), x, f))
    (-f(x) + Derivative(f(x), x), 1)
    """
    from sympy_extras.simplify.radsimp import collect
    a = [Symbol('a%d' % i) for i in range(order)]
    gx = g(x)

    def make(k: int) -> tuple[Expr, Expr]:
        eq_ = f.diff((x, k)) + add(*[a[i] * f.diff((x, i)) if i else a[i] * f for i in range(k)])
        DE = _derivative(gx, x, k) + add(*[a[i] * _derivative(gx, x, i) for i in range(k)])
        return eq_, DE

    found = False
    for k in range(1, order + 1):
        eq_, DE = make(k)
        terms = expand(eq_).as_ordered_terms()
        ind = rational_independent(terms, x)
        if found or len(ind) == k:
            sol = _linsolve(ind, list(a[:k]))
            if sol:
                found = True
                DE = DE.subs(dict(sol))
            DE = _numerator(DE)
            DE = _dependent_factor(DE.factor(), Derivative)
            yield collect(DE, Derivative(gx, x)), k


# PORTED FROM SYMPY: sympy/series/formal.py:exp_re
def exp_re(DE: Expr, r: UndefinedFunction, k: Symbol) -> Expr:
    """The recurrence of a differential equation with constant
    coefficients: ``f**(j) -> r(k + j)``, the lowest term ``r(k)``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Function, Derivative
    >>> from sympy_extras.series.formal import exp_re
    >>> x, k = symbols('x k')
    >>> f, r = Function('f'), Function('r')
    >>> exp_re(-f(x) + Derivative(f(x), x), r, k)
    -r(k) + r(k + 1)
    """
    RE: Expr = _ZERO
    g = _applied(DE)
    mini: Optional[int] = None
    for t in terms_of(DE):
        coeff, d = t.as_independent(g, as_Add=False)
        j = _order_of(d)
        if mini is None or j < mini:
            mini = j
        RE = RE + coeff * r(k + j)
    if mini:
        RE = RE.subs(k, k - mini)
    return RE


def _applied(DE: Expr) -> AppliedUndef:
    found = sorted([a for a in DE.atoms(AppliedUndef) if isinstance(a, AppliedUndef)], key=lambda e: e.sort_key())
    if not found:
        raise ValueError("no unknown function in %s" % (DE,))
    return found[0]


def _order_of(d: Expr) -> int:
    if isinstance(d, Derivative):
        return sum(n for _, n in d.variable_count)
    return 0


# PORTED FROM SYMPY: sympy/series/formal.py:hyper_re
def hyper_re(DE: Expr, r: UndefinedFunction, k: Symbol) -> Expr:
    """The recurrence of a differential equation with polynomial
    coefficients: ``x**l f**(j) -> rf(k + 1 - l, j) r(k + j - l)``, the
    lowest term ``r(k)``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Function, Derivative
    >>> from sympy_extras.series.formal import hyper_re
    >>> x, k = symbols('x k')
    >>> f, r = Function('f'), Function('r')
    >>> hyper_re(-f(x) + Derivative(f(x), x), r, k)
    (k + 1)*r(k + 1) - r(k)
    >>> hyper_re(-x*f(x) + Derivative(f(x), (x, 2)), r, k)
    (k + 2)*(k + 3)*r(k + 3) - r(k)
    """
    from sympy_extras.simplify.radsimp import collect
    RE: Expr = _ZERO
    g = _applied(DE)
    xs = sorted([s for s in g.atoms(Symbol) if isinstance(s, Symbol)], key=lambda s: s.sort_key())
    x = xs[0]
    mini: Optional[Expr] = None
    for t in terms_of(expand(DE)):
        coeff, d = t.as_independent(g, as_Add=False)
        c, v = coeff.as_independent(x, as_Add=False)
        l = v.as_coeff_exponent(x)[1]
        j = _order_of(d)
        RE = RE + c * rf(k + 1 - l, j) * r(k + j - l)
        if mini is None or _lt(j - l, mini):
            mini = j - l
    if mini is not None:
        RE = RE.subs(k, k - mini)
    m = Wild('m')
    return collect(RE, r(k + m))


# ----------------------------------------------------------------------
# the hypergeometric algorithm


class _State:
    """The function and the recurrence ``Q(k) a(k + m) = P(k) a(k)`` under
    the transformations of :func:`rsolve_hypergeometric`."""

    __slots__ = ('f', 'P', 'Q', 'm')

    def __init__(self, f: Expr, P: Expr, Q: Expr, m: Expr) -> None:
        self.f: Final[Expr] = f
        self.P: Final[Expr] = P
        self.Q: Final[Expr] = Q
        self.m: Final[Expr] = m


# PORTED FROM SYMPY: sympy/series/formal.py:_transformation_a
def _transformation_a(s: _State, x: Symbol, k: Symbol, shift: Expr) -> _State:
    return _State(s.f * x**(-shift), s.P.subs(k, k + shift), s.Q.subs(k, k + shift), s.m)


# PORTED FROM SYMPY: sympy/series/formal.py:_transformation_c
def _transformation_c(s: _State, x: Symbol, k: Symbol, scale: Expr) -> _State:
    return _State(s.f.subs(x, x**scale), s.P.subs(k, k / scale), s.Q.subs(k, k / scale), s.m * scale)


# PORTED FROM SYMPY: sympy/series/formal.py:_transformation_e
def _transformation_e(s: _State, x: Symbol, k: Symbol) -> _State:
    return _State(s.f.diff(x), s.P.subs(k, k + 1) * (k + s.m + 1), s.Q.subs(k, k + 1) * (k + 1), s.m)


def _apply_shift(sol: Solutions, shift: Expr) -> Solutions:
    return [(res, cond + shift) for res, cond in sol]


def _apply_scale(sol: Solutions, scale: Expr) -> Solutions:
    return [(res, cond / scale) for res, cond in sol]


def _apply_integrate(sol: Solutions, x: Symbol, k: Symbol) -> Solutions:
    # the term res*x**cond integrated is res*x**(cond + 1)/(cond + 1). SymPy divides by the
    # coefficient of k in cond as well, which halves every coefficient of a series in x**2 after
    # its singular terms: fps(asech(x)) has -3*x**4/64 for -3*x**4/32 (sympy/sympy#31275, V209)
    return [(res / (cond + 1), cond + 1) for res, cond in sol]


def _as_int(e: Expr) -> Optional[int]:
    return int(e) if isinstance(e, Integer) else None


# PORTED FROM SYMPY: sympy/series/formal.py:_compute_formula
def _compute_formula(s: _State, x: Symbol, k: Symbol, k_max: int) -> Optional[Solutions]:
    """The formulas for f."""
    m = _as_int(s.m)
    if m is None:
        return None
    sol: Solutions = []
    for i in range(k_max + 1, k_max + m + 1):
        if i < 0:
            continue
        r = _limit0(s.f.diff((x, i)) if i else s.f, x) / factorial(i)
        if r.is_zero:
            continue
        kterm = m * k + i
        res = r
        p = s.P.subs(k, kterm)
        q = s.Q.subs(k, kterm)
        c1 = p.subs(k, 1 / k).leadterm(k)[0]
        c2 = q.subs(k, 1 / k).leadterm(k)[0]
        res = res * (-c1 / c2)**k
        res = res * mul(*[rf(-root, k)**n for root, n in _roots(p, k).items()])
        res = res / mul(*[rf(-root, k)**n for root, n in _roots(q, k).items()])
        sol.append((res, kterm))
    return sol


# PORTED FROM SYMPY: sympy/series/formal.py:_rsolve_hypergeometric
def _rsolve_hypergeometric(f: Expr, x: Symbol, P: Expr, Q: Expr, k: Symbol, m: Expr) -> Optional[tuple[Solutions, Expr, Expr]]:
    """The recursive part of :func:`rsolve_hypergeometric`: ``(formulas,
    independent terms, highest power of x among them)`` or ``None``."""
    s = _State(f, P, Q, m)
    # transformation c
    all_roots = dict(_roots(P, k))
    all_roots.update(_roots(Q, k))
    denominators = [int(r.as_numer_denom()[1]) for r in all_roots if isinstance(r, Rational)]
    scale = Integer(lcm(*denominators)) if denominators else _ONE
    s = _transformation_c(s, x, k, scale)
    # transformation a
    qroots = _roots(s.Q, k)
    k_min = min_(*qroots.keys()) if qroots else _ZERO
    shift = k_min + s.m
    s = _transformation_a(s, x, k, shift)
    from sympy_extras.core.limits import Limit
    l_ = _limit0(x * s.f, x)
    if not isinstance(l_, Limit) and l_ != 0:
        return None
    qroots = _roots(s.Q, k)
    k_max_e = max_(*qroots.keys()) if qroots else _ZERO
    k_max = _as_int(k_max_e)
    m_int = _as_int(s.m)
    if k_max is None or m_int is None:
        return None
    ind: Expr = _ZERO
    mp: Expr = -oo
    for i in range(k_max + m_int + 1):
        r = _limit0(s.f.diff((x, i)) if i else s.f, x) / factorial(i)
        if r.is_finite is False:
            old_f = s.f
            s = _transformation_a(s, x, k, Integer(i))
            s = _transformation_e(s, x, k)
            found = _rsolve_hypergeometric(s.f, x, s.P, s.Q, k, s.m)
            if found is None:
                return None
            sol, ind, mp = found
            sol = _apply_integrate(sol, x, k)
            sol = _apply_shift(sol, Integer(i))
            ind = _integrate(ind, x)
            constant = _limit0(old_f / x**i - ind, x)  # the constant of integration
            if constant.is_finite is not True:
                return None
            ind = expand((ind + constant) * x**i)
            mp = mp + 1 + i
            # the series so far is that of old_f, the function after the transformations c and a of
            # this call: they are undone as below for the regular case. SymPy returns here without
            # undoing them, so that fps(x*asech(x)) and fps(asech(sqrt(x))) are the series of
            # asech(x) (found with sympy/sympy#31275, V209)
            sol = _apply_scale(_apply_shift(sol, shift), scale)
            ind = expand(ind * x**shift).subs(x, x**(1 / scale))
            mp = (mp + shift) / scale
            return sol, ind, mp
        if not _is_zero(r):
            ind = ind + r * x**(i + shift)
            pow_x = (i + shift) / scale
            if _lt(mp, pow_x):
                mp = pow_x  # the highest power of x
    ind = ind.subs(x, x**(1 / scale))
    formulas = _compute_formula(s, x, k, k_max)
    if formulas is None:
        return None
    formulas = _apply_shift(formulas, shift)
    formulas = _apply_scale(formulas, scale)
    return formulas, ind, mp


# PORTED FROM SYMPY: sympy/series/formal.py:rsolve_hypergeometric
def rsolve_hypergeometric(f: Expr, x: Symbol, P: Expr, Q: Expr, k: Symbol, m: ExprLike) -> Optional[Formula]:
    """The coefficients of the series of ``f`` from the recurrence
    ``Q(k) a(k + m) = P(k) a(k)`` of hypergeometric type: ``(formula,
    independent terms, first index)`` or ``None``.

    The transformations which keep the type are those of Koepf: ``x**n
    f(x)``, ``f(A x)``, ``f(x**n)``, ``f(x**(1/m))`` and ``f'(x)``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, S
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.series.formal import rsolve_hypergeometric
    >>> x, k = symbols('x k')
    >>> rsolve_hypergeometric(exp(x), x, -S.One, (k + 1), k, 1)
    (Piecewise((1/factorial(k), Eq(Mod(k, 1), 0)), (0, True)), 1, 1)
    """
    result = _rsolve_hypergeometric(f, x, P, Q, k, to_expr(m))
    if result is None:
        return None
    sol_list, ind, mp = result
    sol_dict: dict[Boolean, Expr] = {}
    from sympy_extras.core.mod import mod
    for res, cond in sol_list:
        j, mk = cond.as_coeff_Add()
        c = mk.coeff(k)
        jj: Expr = j
        if j.is_integer is False:
            res = res * x**frac(j)
            jj = floor(j)
        res = res.subs(k, (k - jj) / c)
        condition = eq(mod(k, c), mod(jj, c))
        sol_dict[condition] = sol_dict.get(condition, _ZERO) + res
    pairs: list[tuple[Expr, Boolean]] = [(res, cond) for cond, res in sol_dict.items()]
    pairs.append((_ZERO, true))
    sol = piecewise(*pairs)
    s: Expr
    if isinstance(mp, NegativeInfinity):
        s = _ZERO
    elif mp.is_integer is False:
        s = ceiling(mp)
    else:
        s = mp + 1
    if _lt(s, 0):
        ind = ind + add(*list(sequence(sol * x**k, (k, s, -1))))
        s = _ZERO
    return (sol, ind, s)


def _function_terms(RE: Expr, g: UndefinedFunction) -> list[AppliedUndef]:
    return sorted([a for a in RE.atoms(AppliedUndef) if isinstance(a, AppliedUndef) and a.function == g],
                  key=lambda e: e.sort_key())


# PORTED FROM SYMPY: sympy/series/formal.py:_solve_hyper_RE
def _solve_hyper_RE(f: Expr, x: Symbol, RE: Expr, g: UndefinedFunction, k: Symbol) -> Optional[Formula]:
    """See :func:`rsolve_hypergeometric`."""
    terms = terms_of(RE)
    if len(terms) == 2:
        gs = _function_terms(RE, g)
        if len(gs) != 2:
            return None
        P, Q = RE.coeff(gs[0]), RE.coeff(gs[1])
        m = gs[1].args[0] - gs[0].args[0]
        if not isinstance(m, Integer):
            return None
        if m.is_negative:
            P, Q = Q, P
            m = -m
        return rsolve_hypergeometric(f, x, P, Q, k, m)
    return None


# PORTED FROM SYMPY: sympy/series/formal.py:_solve_explike_DE
def _solve_explike_DE(f: Expr, x: Symbol, DE: Expr, g: UndefinedFunction, k: Symbol) -> Optional[Formula]:
    """Solves a differential equation with constant coefficients."""
    gx = _applied(DE)
    for t in terms_of(DE):
        coeff, d = t.as_independent(gx, as_Add=False)
        if coeff.free_symbols - f.free_symbols or coeff.has(x):
            return None
    RE = exp_re(DE, g, k)
    init: dict[AppliedUndef, Union[Expr, int]] = {}
    f0 = f
    for i in range(_initial_count(RE, g, k)):
        if i:
            f = f.diff(x)
        init[g(Integer(i))] = _limit0(f, x)
    sol = _rsolve(RE, g(k), init)
    if sol is not None and sol != 0 and _determined(sol, f0, k):
        return (sol / factorial(k), _ZERO, _ZERO)
    return None


# PORTED FROM SYMPY: sympy/series/formal.py:_solve_simple
def _solve_simple(f: Expr, x: Symbol, DE: Expr, g: UndefinedFunction, k: Symbol) -> Optional[Formula]:
    """Turns the differential equation into a recurrence solved by ``rsolve``."""
    RE = hyper_re(DE, g, k)
    init: dict[AppliedUndef, Union[Expr, int]] = {}
    f0 = f
    for i in range(_initial_count(RE, g, k)):
        if i:
            f = f.diff(x)
        init[g(Integer(i))] = _limit0(f, x) / factorial(i)
    sol = _rsolve(RE, g(k), init)
    if sol is not None and sol != 0 and _determined(sol, f0, k):
        return (sol, _ZERO, _ZERO)
    return None


def _initial_count(RE: Expr, g: UndefinedFunction, k: Symbol) -> int:
    """The number of initial values of the recurrence: its order (the
    spread of the shifts of ``g``), not only its number of terms (SymPy's,
    two for ``g(k + 4) + g(k)``; not SymPy's: the constants left free
    stayed in the formula, and the coefficient of ``x**3`` in the series of
    ``1/(1 + x**2 + x**4)`` had a ``C3``)."""
    shifts: list[int] = []
    for a in _function_terms(RE, g):
        shift = a.args[0] - k
        if isinstance(shift, Integer):
            shifts.append(shift.p)
    spread = max(shifts) - min(shifts) if shifts else 0
    return max(len(terms_of(RE)), spread)


def _determined(sol: Expr, f: Expr, k: Symbol) -> bool:
    """Whether the solution of the recurrence has no constant left free by
    the initial values (no symbol which is not of ``f`` or ``k``)."""
    return sol.free_symbols <= f.free_symbols | {k}


def _sorted_symbols(syms: set[Symbol]) -> list[Symbol]:
    return sorted(syms, key=lambda s: s.sort_key())


# PORTED FROM SYMPY: sympy/series/formal.py:_transform_explike_DE
def _transform_explike_DE(DE: Expr, g: UndefinedFunction, x: Symbol, order: int, syms: set[Symbol]) -> Expr:
    """Turns a differential equation with free parameters into one with
    constant coefficients."""
    from sympy_extras.simplify.radsimp import collect
    gx = g(x)
    eqs: list[Expr] = []
    highest_coeff = DE.coeff(_derivative(gx, x, order))
    for i in range(order):
        coeff = DE.coeff(_derivative(gx, x, i))
        coeff = collect(expand(coeff / highest_coeff), x)
        eqs.extend(terms_of(coeff))
    temp: list[Expr] = []
    for e in eqs:
        if e.has(x):
            break
        if e.has(Symbol):
            temp.append(e)
    else:
        eqs = temp
    if eqs:
        sol = _linsolve(eqs, _sorted_symbols(syms))
        if sol:
            DE = DE.subs(dict(sol))
            DE = _dependent_factor(DE.factor(), Derivative)
            DE = collect(DE, Derivative(gx, x))
    return DE


# PORTED FROM SYMPY: sympy/series/formal.py:_transform_DE_RE
def _transform_DE_RE(DE: Expr, g: UndefinedFunction, k: Symbol, order: int, syms: set[Symbol]) -> Expr:
    """Turns a differential equation with free parameters into a
    recurrence of hypergeometric type."""
    from sympy_extras.simplify.radsimp import collect
    RE = hyper_re(DE, g, k)
    eqs = [RE.coeff(g(k + i)) for i in range(1, order)]
    sol = _linsolve(eqs, _sorted_symbols(syms))
    if sol:
        m = Wild('m')
        RE = RE.subs(dict(sol))
        RE = collect(_numerator(RE.factor()), g(k + m))
        RE = _dependent_factor(RE, AppliedUndef)
        for i in range(order):
            if i and RE.coeff(g(k + i)) != 0:
                RE = RE.subs(k, k - i)
                break
    return RE


# PORTED FROM SYMPY: sympy/series/formal.py:solve_de
def solve_de(f: Expr, x: Symbol, DE: Expr, order: int, g: UndefinedFunction, k: Symbol) -> Optional[Formula]:
    """The coefficients of the series of ``f`` from its differential
    equation ``DE``: by a recurrence of two terms, or as an equation with
    constant coefficients; ``(formula, independent terms, first index)`` or
    ``None``.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Function, Derivative
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.series.formal import solve_de
    >>> x, k = symbols('x k')
    >>> f = Function('f')
    >>> solve_de(exp(x), x, Derivative(f(x), x) - f(x), 1, f, k)
    (Piecewise((1/factorial(k), Eq(Mod(k, 1), 0)), (0, True)), 1, 1)
    """
    sol: Optional[Formula] = None
    # (the parameters of f are no unknowns: SymPy solves for them, and exp(b*x)*sin(x) had the formula of b = 0)
    given = f.free_symbols - {x}
    syms = DE.free_symbols - {x} - given
    if syms:
        RE = _transform_DE_RE(DE, g, k, order, syms)
    else:
        RE = hyper_re(DE, g, k)
    if not RE.free_symbols - {k} - given:
        sol = _solve_hyper_RE(f, x, RE, g, k)
    if sol is not None:
        return sol
    if syms:
        DE = _transform_explike_DE(DE, g, x, order, syms)
    if not DE.free_symbols - {x} - given:
        sol = _solve_explike_DE(f, x, DE, g, k)
    return sol


# PORTED FROM SYMPY: sympy/series/formal.py:hyper_algorithm
def hyper_algorithm(f: Expr, x: Symbol, k: Symbol, order: int = 4) -> Optional[Formula]:
    """The coefficients of the series of ``f`` by the hypergeometric
    algorithm: a differential equation, its recurrence, the solution of
    the recurrence; ``None`` when none is found.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.series.formal import hyper_algorithm
    >>> x, k = symbols('x k')
    >>> hyper_algorithm(exp(x), x, k)
    (Piecewise((1/factorial(k), Eq(Mod(k, 1), 0)), (0, True)), 1, 1)
    """
    from sympy_extras._timeout import attempt
    from sympy_extras.core.function import Function
    g = Function('g')
    des: list[Expr] = []
    steps = simpleDE(f, x, g, order)
    while True:
        # (each step under a time limit: the equations of order 4 of atan(x)**2 took 24 s)
        step = attempt(lambda: next(steps, None), _step_time(), native=True)
        if step is None:
            break
        DE, i = step
        sol = attempt(lambda: solve_de(f, x, DE, i, g, k), _step_time(), native=True)
        if sol is not None:
            return sol
        if not DE.free_symbols - {x} - f.free_symbols:
            des.append(DE)
    # the holonomic route: the equation of least order in the closure of the terms, which simpleDE does not
    # find for the Bessel functions and their products (the derivatives are not rationally independent)
    holonomic = attempt(lambda: _holonomic_DE(f, x, g), _step_time(), native=True)
    if holonomic is not None:
        DE, i = holonomic
        sol = attempt(lambda: solve_de(f, x, DE, i, g, k), _step_time(), native=True)
        if sol is not None:
            return sol
        if not DE.free_symbols - {x} - f.free_symbols:
            des.insert(0, DE)
    # nothing works: plain rsolve
    for DE in des:
        sol = attempt(lambda: _solve_simple(f, x, DE, g, k), _step_time(), native=True)
        if sol is not None:
            return sol
    return None


def _step_time() -> Optional[float]:
    """The seconds given to one step of the hypergeometric algorithm (an
    equation, a recurrence solved): a third of ``settings.timeout``."""
    from sympy_extras.settings import settings
    return None if settings.timeout is None else settings.timeout / 3


def _holonomic_DE(f: Expr, x: Symbol, g: UndefinedFunction) -> Optional[tuple[Expr, int]]:
    """The linear differential equation of least order with polynomial
    coefficients which ``f`` satisfies in the closure of its terms
    (:func:`~sympy_extras.integrals.dfinite.annihilators`: sums and products
    of the exponential, trigonometric, hyperbolic, error, Bessel and Airy
    functions and the logarithm of polynomial arguments, algebraic powers
    of rational functions and the integrals of these), written in
    ``g(x)``, with its order; ``None`` when ``f`` is not of this kind."""
    from sympy_extras.integrals.dfinite import annihilators
    found = annihilators(f, x, Dummy('t'))
    if found is None:
        return None
    L = found[0]
    gx = g(x)
    return add(*[c * _derivative(gx, x, i) for i, c in enumerate(L.coefficients)]), L.order


# ----------------------------------------------------------------------
# the series of named functions (DLMF) and Lagrange inversion


class _Family:
    """The series ``constant + sum_{j >= first} term(j) x**(step*j +
    offset)`` of a named function of ``c*x**m`` (``x > 0``), the
    coefficients from the literature."""

    __slots__ = ('term', 'j', 'first', 'step', 'offset', 'constant')

    def __init__(self, term: Expr, j: Symbol, first: int, step: Expr, offset: Expr, constant: Expr) -> None:
        self.term: Final[Expr] = term
        self.j: Final[Symbol] = j
        self.first: Final[int] = first
        self.step: Final[Expr] = step
        self.offset: Final[Expr] = offset
        self.constant: Final[Expr] = constant

    def scaled(self, factor: Expr, x: Symbol, power: Expr) -> _Family:
        """The series times ``factor*x**power``."""
        return _Family(self.term * factor, self.j, self.first, self.step, self.offset + power,
                       self.constant * factor * x**power)


def _monomial(u: Expr, x: Symbol) -> Optional[tuple[Expr, Rational]]:
    """``(c, m)`` with ``u = c*x**m``, ``c`` free of ``x`` and ``m`` a
    positive rational number; ``None`` for another argument."""
    if not u.has(x):
        return None
    c, m = u.as_coeff_exponent(x)
    if c.has(x) or not isinstance(m, Rational) or not m.is_positive or c == 0:
        return None
    if expand(c * x**m - u) != 0:
        return None
    return c, m


def _nonpositive_integer(e: Expr) -> bool:
    return isinstance(e, Integer) and int(e) <= 0


def _trigonometric_family(F: Expr, kind: str, x: Symbol, j: Symbol) -> Optional[_Family]:
    """The Laurent series of ``tan``, ``cot``, ``sec``, ``csc`` and their
    hyperbolic counterparts of ``c*x**m`` with the Bernoulli and Euler
    numbers (DLMF 4.19.3-4.19.6, 4.33.3-4.33.5): odd ones in the powers
    ``(c*x**m)**(2*j - 1)``, ``sec`` and ``sech`` in ``(c*x**m)**(2*j)``;
    the squares of ``sec``, ``csc``, ``sech`` and ``csch`` as derivatives
    of ``tan``, ``-cot``, ``tanh`` and ``-coth``."""
    from sympy_extras.functions.combinatorial.numbers import bernoulli, euler
    found = _monomial(as_expr(F.args[0]), x)
    if found is None:
        return None
    c, m = found
    B = bernoulli(2 * j)
    odd = c**(2 * j - 1) / factorial(2 * j)
    terms: dict[str, tuple[Expr, int]] = {
        'tan': ((-1)**(j - 1) * 4**j * (4**j - 1) * B * odd, 1),
        'tanh': (4**j * (4**j - 1) * B * odd, 1),
        'cot': ((-1)**j * 4**j * B * odd, 0),
        'coth': (4**j * B * odd, 0),
        'csc': ((-1)**(j + 1) * (4**j - 2) * B * odd, 0),
        'csch': (-(4**j - 2) * B * odd, 0),
    }
    if kind in terms:
        term, first = terms[kind]
        return _Family(term, j, first, 2 * m, -m, _ZERO)
    # the squares of sec, csc, sech, csch: the derivatives of tan, -cot, tanh, -coth in u = c*x**m
    derivatives = {'sec2': 'tan', 'csc2': 'cot', 'sech2': 'tanh', 'csch2': 'coth'}
    if kind in derivatives:
        term, first = terms[derivatives[kind]]
        sign = -1 if kind in ('csc2', 'csch2') else 1
        return _Family(sign * term * (2 * j - 1) / c, j, first, 2 * m, -2 * m, _ZERO)
    E = euler(2 * j) * c**(2 * j) / factorial(2 * j)
    if kind == 'sec':
        return _Family((-1)**j * E, j, 0, 2 * m, _ZERO, _ZERO)
    if kind == 'sech':
        return _Family(E, j, 0, 2 * m, _ZERO, _ZERO)
    return None


def _trigonometric_kind(F: Expr) -> Optional[str]:
    """The name of the function of :func:`_trigonometric_family` which
    ``F`` is, written as itself or as the reciprocal of its reciprocal."""
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Coth, Csch, Sech, Sinh, Tanh
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    direct: list[tuple[type[Basic], str]] = [(Tan, 'tan'), (Cot, 'cot'), (Sec, 'sec'), (Csc, 'csc'), (Tanh, 'tanh'),
                                             (Coth, 'coth'), (Sech, 'sech'), (Csch, 'csch')]
    reciprocal: list[tuple[type[Basic], str]] = [(Sin, 'csc'), (Cos, 'sec'), (Tan, 'cot'), (Cot, 'tan'), (Sinh, 'csch'),
                                                 (Cosh, 'sech'), (Tanh, 'coth'), (Coth, 'tanh')]
    if isinstance(F, Pow) and F.exp == -1:
        for cls, name in reciprocal:
            if isinstance(F.base, cls):
                return name
        return None
    if isinstance(F, Pow) and F.exp in (2, -2):
        squares: list[tuple[type[Basic], str]] = [(Sec, 'sec2'), (Csc, 'csc2'), (Sech, 'sech2'), (Csch, 'csch2')] \
            if F.exp == 2 else [(Cos, 'sec2'), (Sin, 'csc2'), (Cosh, 'sech2'), (Sinh, 'csch2')]
        for cls, name in squares:
            if isinstance(F.base, cls):
                return name
        return None
    for cls, name in direct:
        if isinstance(F, cls):
            return name
    return None


def _reciprocal_exponential_family(F: Expr, x: Symbol, j: Symbol) -> Optional[_Family]:
    """``1/(exp(c*x**m) - 1)`` (the Bernoulli numbers, DLMF 24.2.1) and
    ``1/(exp(c*x**m) + 1)`` (``1/(e**t - 1) - 2/(e**(2*t) - 1)``)."""
    from sympy_extras.functions.combinatorial.numbers import bernoulli
    from sympy_extras.functions.elementary.exponential import Exp
    if not (isinstance(F, Pow) and F.exp == -1 and isinstance(F.base, Add)):
        return None
    constant, rest = _coeff_add(F.base, [x])
    if len(rest) != 1 or constant not in (1, -1) or not isinstance(rest[0], Exp):
        return None
    found = _monomial(as_expr(rest[0].args[0]), x)
    if found is None:
        return None
    c, m = found
    odd = bernoulli(2 * j) * c**(2 * j - 1) / factorial(2 * j)
    if constant == -1:
        return _Family(odd, j, 0, 2 * m, -m, Rational(-1, 2))
    return _Family((1 - 4**j) * odd, j, 1, 2 * m, -m, Rational(1, 2))


def _error_function_family(F: Expr, x: Symbol, j: Symbol) -> Optional[_Family]:
    """The Taylor series of ``erf``, ``erfc`` and ``erfi`` of ``a + c*x``
    with ``a != 0`` by the Hermite polynomials (the derivatives of
    ``exp(-z**2)``, DLMF 7.10.1 and 18.5.5): the coefficients satisfy a
    recurrence of three terms, which the hypergeometric algorithm does
    not solve. At ``a = 0`` (``c*x**m``) that algorithm gives a nicer
    formula and ``None`` is returned."""
    from sympy_extras.core.numbers import I, pi
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.special.error_functions import Erf, Erfc, Erfi, erf, erfc, erfi
    from sympy_extras.functions.special.polynomials import hermite
    if not isinstance(F, (Erf, Erfc, Erfi)) or len(F.args) != 1:
        return None
    u = as_expr(F.args[0])
    c = u.diff(x)
    a = u.subs(x, _ZERO)
    if c.has(x) or c == 0 or a == 0 or a.has(x) or expand(u - c * x - a) != 0:
        return None
    # d**n/dz**n exp(-z**2) = (-1)**n*H_n(z)*exp(-z**2), d**n/dz**n exp(z**2) = (-I)**n*H_n(I*z)*exp(z**2)
    n = j - 1
    if isinstance(F, Erfi):
        derivative = (-I)**n * hermite(n, I * a) * exp(a**2)
    else:
        derivative = (-1)**n * hermite(n, a) * exp(-a**2)
    sign = -1 if isinstance(F, Erfc) else 1
    term = sign * 2 / sqrt(pi) * derivative * c**j / factorial(j)
    value = erf(a) if isinstance(F, Erf) else erfc(a) if isinstance(F, Erfc) else erfi(a)
    return _Family(term, j, 1, _ONE, _ZERO, value)


def _touchard_family(F: Expr, x: Symbol, j: Symbol) -> Optional[_Family]:
    """The series of ``exp(a*exp(u))``, ``u = c*x**m``, by the Bell
    (Touchard) polynomials: ``exp(a*(exp(u) - 1)) = sum B_j(a) u**j/j!``
    (Comtet 3.3); ``exp(exp(x) - 1)`` has the coefficients
    ``bell(k)/k!``. A recurrence with a sum over all the earlier terms,
    out of reach of the hypergeometric algorithm."""
    from sympy_extras.functions.combinatorial.numbers import bell
    from sympy_extras.functions.elementary.exponential import Exp, exp
    if not isinstance(F, Exp):
        return None
    inner = [t for t in factors_of(as_expr(F.args[0])) if isinstance(t, Exp)]
    if len(inner) != 1:
        return None
    a = as_expr(F.args[0]) / inner[0]
    found = _monomial(as_expr(inner[0].args[0]), x)
    if found is None or a.has(x) or a == 0:
        return None
    c, m = found
    return _Family(exp(a) * bell(j, a) * c**j / factorial(j), j, 0, m, _ZERO, _ZERO)


def _family(F: Expr, x: Symbol) -> Optional[_Family]:
    """The series of the named function ``F`` of ``c*x**m`` (``x > 0``):
    the Bernoulli and Euler families, the Bessel functions ``J`` and
    ``I`` of any order (DLMF 10.2.2, 10.25.2), ``hyper`` (16.2.1), the
    incomplete gamma functions (8.7.1, 8.4.15 generic ``a``), ``log`` of
    ``cos`` and ``cosh`` (4.19.4 integrated), ``loggamma``, ``digamma``
    and ``polygamma`` at ``1 + c*x**m`` (5.7.3, 5.15.1), ``erf``, ``erfc``
    and ``erfi`` of ``a + c*x`` (Hermite polynomials), ``exp(a*exp(u))``
    (Bell polynomials); ``None`` for another function."""
    from sympy_extras.core.numbers import EulerGamma
    from sympy_extras.functions.combinatorial.numbers import bernoulli
    from sympy_extras.functions.elementary.hyperbolic import Cosh
    from sympy_extras.functions.elementary.trigonometric import Cos
    from sympy_extras.functions.special.bessel import BesselI, BesselJ
    from sympy_extras.functions.special.gamma_functions import LogGamma, LowerGamma, PolyGamma, UpperGamma, gamma
    from sympy_extras.functions.special.hyper import Hyper
    from sympy_extras.functions.special.zeta_functions import zeta
    j = Dummy('j', integer=True, nonnegative=True)
    kind = _trigonometric_kind(F)
    if kind is not None:
        return _trigonometric_family(F.base if isinstance(F, Pow) else F, kind, x, j)
    family = _reciprocal_exponential_family(F, x, j)
    if family is not None:
        return family
    if isinstance(F, (BesselJ, BesselI)):
        nu, u = as_expr(F.args[0]), as_expr(F.args[1])
        found = _monomial(u, x)
        if found is None or nu.has(x) or _nonpositive_integer(nu) and nu != 0:
            return None
        c, m = found
        sign: Expr = (-1)**j if isinstance(F, BesselJ) else _ONE
        return _Family(sign * (c / 2)**(2 * j + nu) / (factorial(j) * gamma(j + nu + 1)), j, 0, 2 * m, m * nu, _ZERO)
    family = _error_function_family(F, x, j)
    if family is not None:
        return family
    family = _touchard_family(F, x, j)
    if family is not None:
        return family
    if isinstance(F, Hyper):
        found = _monomial(F.argument, x)
        if found is None or any(p.has(x) for p in F.ap + F.bq) or any(_nonpositive_integer(b) for b in F.bq):
            return None
        c, m = found
        term = c**j / factorial(j) * mul(*[rf(a, j) for a in F.ap]) / mul(*[rf(b, j) for b in F.bq])
        return _Family(term, j, 0, m, _ZERO, _ZERO)
    if isinstance(F, (LowerGamma, UpperGamma)):
        a, u = as_expr(F.args[0]), as_expr(F.args[1])
        found = _monomial(u, x)
        if found is None or a.has(x) or _nonpositive_integer(a) or a.is_integer is True and a.is_nonpositive is True:
            return None
        c, m = found
        lower = _Family((-1)**j * c**(a + j) / (factorial(j) * (a + j)), j, 0, m, m * a, _ZERO)
        if isinstance(F, LowerGamma):
            return lower
        return _Family(-lower.term, j, 0, m, m * a, gamma(a))
    if isinstance(F, Log) and len(F.args) == 1 and isinstance(F.args[0], (Cos, Cosh)):
        found = _monomial(as_expr(F.args[0].args[0]), x)
        if found is None:
            return None
        c, m = found
        sign = (-1)**j if isinstance(F.args[0], Cos) else _ONE
        term = sign * 2**(2 * j - 1) * (4**j - 1) * bernoulli(2 * j) * c**(2 * j) / (j * factorial(2 * j))
        return _Family(term, j, 1, 2 * m, _ZERO, _ZERO)
    if isinstance(F, (LogGamma, PolyGamma)):
        found = _monomial(as_expr(F.args[-1]) - 1, x)
        if found is None:
            return None
        c, m = found
        if isinstance(F, LogGamma):
            return _Family((-1)**j * zeta(j) * c**j / j, j, 2, m, _ZERO, -EulerGamma * c * x**m)
        n = as_expr(F.args[0])
        if not isinstance(n, Integer) or int(n) < 0:
            return None
        if int(n) == 0:
            return _Family((-1)**(j + 1) * zeta(j + 1) * c**j, j, 1, m, _ZERO, -EulerGamma)
        return _Family((-1)**(n + j + 1) * factorial(n + j) * zeta(n + j + 1) * c**j / factorial(j), j, 0, m, _ZERO, _ZERO)
    return None


def _lagrange_family(f: Expr, x: Symbol) -> Optional[_Family]:
    """The series of ``f = H(W(c*x**m))``, ``W`` the principal branch of
    the Lambert function, by the Lagrange-Bürmann formula: ``W`` is the
    inverse of ``w*exp(w)``, so that ``[z**n] H(W(z)) = [w**(n - 1)]
    H'(w)*exp(-n*w)/n`` for ``n >= 1`` [Comtet]_ (Theorem 3.8A), the
    coefficient by the formal power series of ``H'(w)*exp(-n*w)`` with a
    symbolic ``n``; ``None`` when that has no formula valid from ``n = 1``
    on."""
    from sympy_extras.functions.elementary.exponential import LambertW, exp
    nodes = [a for a in f.atoms(LambertW) if isinstance(a, LambertW)]
    if len(nodes) != 1 or len(nodes[0].args) != 1:
        return None
    W = nodes[0]
    found = _monomial(as_expr(W.args[0]), x)
    if found is None:
        return None
    c, m = found
    w = Dummy('w')
    rule: dict[Basic, Basic] = {W: w}
    H = as_expr(f.xreplace(rule))
    if H.has(x):
        return None
    n = Dummy('n', integer=True, positive=True)
    inner = compute_fps(H.diff(w) * exp(-n * w), w)
    if inner is None:
        return None
    ak, xk, ind = inner
    if xk.formula.subs(xk.variables[0], ak.variables[0]) != w**ak.variables[0]:
        return None
    start = _as_int(ak.start)
    if start is None:
        return None
    kk = ak.variables[0]
    from sympy_extras.polys.polytools import cancel
    # the coefficients below the start of the formula are in ind: the formula must give them too
    for i in range(start):
        if cancel(expand(ind).coeff(w, i) - ak.formula.subs(kk, i)) != 0:
            return None
    if cancel(expand(ind) - add(*[expand(ind).coeff(w, i) * w**i for i in range(start)])) != 0:
        return None
    j = Dummy('j', integer=True, positive=True)
    term = c**j * ak.formula.subs(kk, j - 1).subs(n, j) / j
    return _Family(term, j, 1, m, _ZERO, H.subs(w, 0))


def _named_series(f: Expr, x: Symbol, k: Symbol) -> Optional[tuple[Formula, Expr]]:
    """The formula of the coefficients of ``f = C*x**p*F(c*x**m)``, ``F``
    a named function of :func:`_family` (or ``H(W(...))``,
    :func:`_lagrange_family`): ``((formula, independent terms, first
    index), power)``, the coefficient of ``x**(k + power)`` (the
    independent terms divided by ``x**power``)."""
    from sympy_extras.core.mod import mod
    from sympy_extras.functions.elementary.exponential import LambertW
    family: Optional[_Family] = None
    if f.has(LambertW):
        family = _lagrange_family(f, x)
    else:
        constant: list[Expr] = []
        power: Expr = _ZERO
        named: list[Expr] = []
        for p in factors_of(f):
            if not p.has(x):
                constant.append(p)
            elif p == x:
                power = power + 1
            elif isinstance(p, Pow) and p.base == x and not p.exp.has(x):
                power = power + p.exp
            else:
                named.append(p)
        if len(named) == 1:
            found = _family(named[0], x)
            if found is not None:
                family = found.scaled(mul(*constant), x, power)
    if family is None or not isinstance(family.step, Integer):
        return None
    M = int(family.step)
    offset = expand(family.offset + M * family.first)
    rest: Expr
    if isinstance(offset, Integer):
        shift, rest = int(offset), _ZERO
    elif isinstance(offset, Rational):
        shift = int(floor(offset))
        rest = offset - shift
    else:
        numeric, _ = _coeff_add(offset, list(offset.free_symbols))
        shift = int(numeric) if isinstance(numeric, Integer) else 0
        rest = offset - shift
    # the coefficient of x**(k + rest): term(j) at k = M*(j - first) + shift
    j = family.j
    at_k = family.term.subs(j, (k - shift) / M + family.first)
    formula: Expr = at_k if M == 1 else piecewise((at_k, eq(mod(k, M), mod(Integer(shift), M))), (_ZERO, true))
    ind = expand(family.constant / x**rest) if not _is_zero(family.constant) else _ZERO
    start = shift
    if shift < 0:
        ind = ind + add(*[formula.subs(k, Integer(i)) * x**i for i in range(shift, 0)])
        start = 0
    return (formula, ind, Integer(start)), rest


# ----------------------------------------------------------------------
# the driver


def _as_formula_seq(s: Basic) -> SeqFormula:
    if not isinstance(s, SeqFormula):
        raise TypeError("a sequence of a formula is expected, got %s" % (s,))
    return s


def _moved_seq(s: SeqFormula, x: Symbol, value: Expr) -> SeqFormula:
    """The sequence with ``value`` for ``x``: the powers, and the
    coefficients too, which have a factor ``x**r`` for a fractional series
    (SymPy leaves it: ``fps(sqrt(x - 1)*exp(x), x, 1)`` had the terms
    ``E*sqrt(x)*(x - 1)``)."""
    return _as_formula_seq(s.subs(x, value)) if s.formula.has(x) else s


def _moved_coefficients(s: SeqFormula, x: Symbol, value: Expr) -> SeqFormula:
    """As :func:`_moved_seq`; the ``x`` of the ``k``-th coefficient of a
    polynomial in ``x`` stays."""
    hidden: dict[Basic, Basic] = {node: Dummy('c') for node in s.formula.atoms(Coeff)}
    formula = as_expr(s.formula.xreplace(hidden)).subs(x, value).xreplace({v: node for node, v in hidden.items()})
    return SeqFormula(as_expr(formula), Tuple(s.variables[0], s.start, s.stop))


def _is_singular_term(t: Expr, x: Symbol) -> bool:
    """Whether ``t`` is ``c*x**r*log(x)**j``, a term which a formal series
    has besides its powers."""
    for f in factors_of(t):
        base, exponent = f.as_base_exp()
        if exponent.has(x):
            return False
        if isinstance(base, Log):
            inner = as_expr(base.args[0])
            if not inner.has(x) or _is_singular_term(inner, x) and not inner.has(Log):
                continue
            return False
        if base.has(x) and base != x:
            return False
    return True


def _tame_at_infinity(e: Basic) -> bool:
    """Whether the function ``e`` has an algebraic-logarithmic expansion
    where its argument tends to infinity (the logarithm and the inverse
    trigonometric and hyperbolic functions); any other function of an
    unbounded argument has an essential singularity there (``exp``,
    ``sin``, ``erfc``, the Bessel functions, ``gamma``, ...)."""
    from sympy_extras.functions.elementary.hyperbolic import Acosh, Acoth, Acsch, Asech, Asinh, Atanh
    from sympy_extras.functions.elementary.trigonometric import Acos, Acot, Acsc, Asec, Asin, Atan
    return isinstance(e, (Log, Atan, Acot, Asin, Acos, Asec, Acsc, Asinh, Acosh, Atanh, Acoth, Asech, Acsch))


def _bounded_at_zero(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` has a finite limit as ``x`` tends to 0 from the right
    (a polynomial at once; ``False`` when the limit is not found)."""
    if not e.has(x) or e.is_polynomial(x):
        return True
    if e.is_rational_function(x):
        from sympy_extras.polys.polytools import cancel
        numerator, denominator = cancel(e).as_numer_denom()
        if denominator.subs(x, 0) != 0:
            return True
    return _limit_right(e, x) is not None


def _essential_singularity(f: Expr, x: Symbol) -> bool:
    """Whether ``f`` may have an essential singularity at ``x = 0`` from the
    right: a function, or a power with an exponent in ``x``, whose argument
    is not bounded there, outside the functions of
    :func:`_tame_at_infinity`. Its exponentially small part is no power
    series: the limits of the derivatives of ``exp(-1/x)`` from the right
    are all 0, and its "series" would be zero (a series is refused then)."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.core.function import Application
    from sympy_extras.functions.elementary.exponential import log
    for node in preorder_traversal(f):
        if isinstance(node, Pow):
            if node.exp.has(x) and not _bounded_at_zero(node.exp * log(node.base), x):
                return True
        elif isinstance(node, Application) and not isinstance(node, AppliedUndef) and not _tame_at_infinity(node):
            for a in node.args:
                if isinstance(a, Expr) and a.has(x) and not _bounded_at_zero(a, x):
                    return True
    return False


def _power_factor(f: Expr, x: Symbol) -> bool:
    """Whether the factor ``f`` is free of ``x``, or a power of ``x`` with
    a symbolic exponent: what goes out of the function into the powers."""
    if not f.has(x):
        return True
    return isinstance(f, Pow) and f.base == x and not f.exp.has(x)


def _shifted(ak: SeqFormula, shift: int) -> SeqFormula:
    """The coefficients ``ak`` moved ``shift`` places up: ``a(k - shift)``
    from ``start + shift`` on."""
    if shift == 0:
        return ak
    k = ak.variables[0]
    return SeqFormula(ak.formula.subs(k, k - shift), (k, ak.start + shift, ak.stop))


def _power_shift(xk: SeqFormula, common: SeqFormula, x: Symbol) -> Optional[int]:
    """The integer ``j`` with ``xk(k) == common(k + j)`` for the powers
    ``x**(k + c)`` of two series, ``None`` when they do not differ by an
    integer power of ``x``."""
    if xk == common:
        return 0
    from sympy_extras.simplify.powsimp import powsimp
    k = Dummy('k')
    ratio = powsimp(xk.coeff(k) / common.coeff(k))
    if ratio == 1:
        return 0
    base, exponent = ratio.as_base_exp()
    return _as_int(exponent) if base == x else None


def _split_denominators(f: Expr, x: Symbol, k: Symbol, order: int) -> Optional[Formula]:
    """The formula of a function with a rational derivative whose
    denominators do not split into linear factors over the rationals: by a
    recurrence of two terms, that of ``atan(x)``, or over the roots (the
    recurrences of more terms took 10 s for ``1/(x**2 + x + 1)``, and no
    end for ``atan(x/(1 + x))``)."""
    from sympy_extras.core.function import Function
    derivative = f
    for i in range(order + 1):
        derivative = derivative.diff(x) if i else f
        if derivative.is_rational_function(x):
            break
    else:
        return None
    g = Function('g')
    for DE, i in simpleDE(f, x, g, 2):
        found = solve_de(f, x, DE, i, g, k)
        if found is not None:
            return found
    return rational_algorithm(f, x, k, order, True)


# PORTED FROM SYMPY: sympy/series/formal.py:_compute_fps
def _compute_fps(f: Expr, x: Symbol, x0: Expr, dir: Expr, hyper: bool, order: int, rational: bool,
                 full: bool) -> Optional[SeriesTerms]:
    """See :func:`compute_fps`."""
    if isinstance(x0, (Infinity, NegativeInfinity)):
        d = _ONE if isinstance(x0, Infinity) else Integer(-1)
        temp = f.subs(x, 1 / x)
        result = _compute_fps(temp, x, _ZERO, d, hyper, order, rational, full)
        if result is None:
            return None
        return (_moved_coefficients(result[0], x, 1 / x), _moved_seq(result[1], x, 1 / x), result[2].subs(x, 1 / x))
    if x0 != 0 or dir == -1:
        if dir == -1:
            rep = -x + x0
            rep2: Expr = -x
            rep2b = x0
        else:
            rep = x + x0
            rep2 = x
            rep2b = -x0
        temp = f.subs(x, rep)
        result = _compute_fps(temp, x, _ZERO, _ONE, hyper, order, rational, full)
        if result is None:
            return None
        back = rep2 + rep2b
        return (_moved_coefficients(result[0], x, back), _moved_seq(result[1], x, back), result[2].subs(x, back))

    if f.is_polynomial(x):
        k = Dummy('k')
        ak = SeqFormula(Coeff(f, x, k), (k, 1, oo))
        xk = SeqFormula(x**k, (k, 0, oo))
        ind = _constant_term(f, x)
        return ak, xk, ind

    # the terms of a sum separately: the different algorithms on different
    # terms widen the range of the functions
    if isinstance(f, Add):
        found = False
        ak_seq: SeqBase = SeqFormula(_ZERO, (0, oo))
        xk_found: Optional[SeqFormula] = None
        sum_ind: Expr = _ZERO
        for t in terms_of(f):
            if t.has(Log) and _is_singular_term(t, x):
                sum_ind = sum_ind + t
                continue
            res = _compute_fps(t, x, _ZERO, _ONE, hyper, order, rational, full)
            if res is not None:
                if not found:
                    found = True
                    xk_found = res[1]
                assert xk_found is not None
                # the coefficients of two terms are added on the same powers of x only: with a
                # symbolic factor x**n of one term and x**(n - 2) of another the coefficients of
                # one are moved first (SymPy adds them as they are and gets a wrong series:
                # sympy/sympy#31275, V210)
                new_ak = res[0]
                shift = _power_shift(res[1], xk_found, x)
                if shift is None:
                    return None
                if shift < 0:
                    ak_seq = _shifted(_as_formula_seq(ak_seq), -shift)
                    xk_found = res[1]
                else:
                    new_ak = _shifted(new_ak, shift)
                if _lt(ak_seq.start, new_ak.start):
                    seq: SeqBase = ak_seq
                    s, e = ak_seq.start, new_ak.start
                else:
                    seq = new_ak
                    s, e = new_ak.start, ak_seq.start
                si, ei = _as_int(s), _as_int(e)
                if si is None or ei is None:
                    return None
                save = add(*[a * b for a, b in zip(seq[0:ei - si], xk_found[si:ei])])
                ak_seq = ak_seq + new_ak
                sum_ind = sum_ind + res[2] + save
            elif _is_singular_term(t, x):
                sum_ind = sum_ind + t
            else:
                # (SymPy keeps any term it cannot expand: the series of exp(x) + tan(x) had tan(x) in it)
                return None
        if found and xk_found is not None:
            return _as_formula_seq(ak_seq), xk_found, sum_ind
        return None

    if _essential_singularity(f, x):
        return None

    # the symbolic factor, if any, comes out of the function
    syms = f.free_symbols - {x}
    # (only the powers of x and what is free of x: SymPy takes exp(b*x) out too, and the "series" of
    # exp(b*x)*sin(x) was x*exp(b*x) - x**3*exp(b*x)/6 + ...)
    expanded = expand(f)
    if syms:
        parts = factors_of(expanded)
        outer = [p for p in parts if p.has(*syms) and _power_factor(p, x)]
        f, symb = mul(*[p for p in parts if p not in outer]), mul(*outer)
    else:
        f, symb = expanded, _ONE

    formula: Optional[Formula] = None
    # from here on x0 = 0 and dir = 1
    k = Dummy('k')
    named = _named_series(f, x, k)
    if named is not None:
        formula, power = named
        symb = symb * x**power
    if formula is None and rational:
        formula = rational_algorithm(f, x, k, order, full)
        if formula is None and not full and hyper and not f.has(*syms):
            formula = _split_denominators(f, x, k, order)
    if formula is None and hyper:
        formula = hyper_algorithm(f, x, k, order)
    if formula is None or formula[0].has(oo, -oo, zoo, nan) or formula[1].has(oo, -oo, zoo, nan):
        # (SymPy keeps an infinite coefficient: that of log(x) was -oo)
        return None

    from sympy_extras.simplify.powsimp import powsimp
    if symb.is_zero:
        symb = _ONE
    else:
        symb = powsimp(symb)
    first = sequence(formula[0], (k, formula[2], oo))
    if isinstance(first, EmptySequence):
        return None
    ak = _as_formula_seq(first)
    # (a factor free of x goes with the coefficients: the powers of two terms of a sum are the same then)
    constant, moving = symb.as_independent(x, as_Add=False)
    if constant != 1:
        ak = ak.coeff_mul(constant)
    xk_formula = powsimp(x**k * moving)
    xk = SeqFormula(xk_formula, (k, 0, oo))
    ind = powsimp(formula[1] * symb)
    return ak, xk, ind


def _direction(dir: Union[int, str, Expr]) -> Expr:
    if dir == '+':
        return _ONE
    if dir == '-':
        return Integer(-1)
    if isinstance(dir, str) or dir not in (1, -1):
        raise ValueError("Dir must be '+' or '-'")
    return to_expr(dir)


# PORTED FROM SYMPY: sympy/series/formal.py:compute_fps
def compute_fps(f: ExprLike, x: Symbol, x0: ExprLike = 0, dir: Union[int, str, Expr] = 1, hyper: bool = True,
                order: int = 4, rational: bool = True, full: bool = False) -> Optional[SeriesTerms]:
    """The coefficients ``ak``, the powers ``xk`` (sequences) and the
    independent terms of the formal power series of ``f`` at ``x0`` (from
    the right for ``dir = 1`` or ``'+'``, from the left for ``-1`` or
    ``'-'``), by the rational algorithm, then the hypergeometric one;
    ``None`` when neither applies.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.series.formal import compute_fps
    >>> x = Symbol('x')
    >>> ak, xk, ind = compute_fps(exp(x), x)
    >>> ak[:3], xk[:3], ind
    ([1, 1/2, 1/6], [1, x, x**2], 1)
    """
    fe = to_expr(f)
    if not fe.has(x):
        return None
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    point, side = to_expr(x0), _direction(dir)
    # (within the time limit: besselk(0, x), which has no formal power series, took a minute to be refused)
    return attempt(lambda: _compute_fps(fe, x, point, side, hyper, order, rational, full), settings.timeout,
                   native=True)


# PORTED FROM SYMPY: sympy/series/formal.py:Coeff
class Coeff(DefinedFunction):
    """``Coeff(p, x, n)``: the ``n``-th coefficient of the polynomial ``p``
    in ``x``, unevaluated (:func:`coeff_of` evaluates, at an integer ``n``)."""

    function_name = 'Coeff'
    nargs = frozenset({3})
    call_nargs = frozenset({3})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        p, x, n = args
        if isinstance(n, Integer) and isinstance(x, Symbol) and p.is_polynomial(x):
            if int(n) < 0:
                return _ZERO
            if int(n) == 0:
                return _constant_term(p, x)
            # (of the expanded polynomial: the coefficients of (x + 1/3)*(x + 1) were 0, and its formal power
            # series 1/3 + O(x**6); SymPy has the same, with 0 for the constant term too)
            return expand(p).coeff(x, int(n))
        return None


def _constant_term(p: Expr, x: Expr) -> Expr:
    return add(*[t for t in terms_of(expand(p)) if not t.has(x)])


def coeff_of(p: ExprLike, x: ExprLike, n: ExprLike) -> Expr:
    """``Coeff(p, x, n)``, evaluated.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.series.formal import coeff_of
    >>> x, k = Symbol('x'), Symbol('k')
    >>> coeff_of(x**2 + 3*x + 1, x, 1), coeff_of(x**2 + 3*x + 1, x, k)
    (3, Coeff(x**2 + 3*x + 1, x, k))
    """
    return Coeff.apply(to_expr(p), to_expr(x), to_expr(n))


# ----------------------------------------------------------------------
# the series


def _bell_incomplete_poly(n: int, k: int, values: Sequence[Expr], memo: dict[tuple[int, int], Expr]) -> Expr:
    # PORTED FROM SYMPY: sympy/functions/combinatorial/numbers.py:bell._bell_incomplete_poly
    if n == 0 and k == 0:
        return _ONE
    if n == 0 or k == 0:
        return _ZERO
    if (n, k) in memo:
        return memo[(n, k)]
    s: Expr = _ZERO
    a: Expr = _ONE
    for m in range(1, n - k + 2):
        s = s + a * _bell_incomplete_poly(n - m, k - 1, values, memo) * values[m - 1]
        a = a * Rational(n - m, m)
    result = expand_mul(s)
    memo[(n, k)] = result
    return result


def _simplified_coefficient(c: Expr) -> Expr:
    """The coefficient simplified, except a product of rational functions of
    the parameters, which is kept as it is: simplify multiplied out the
    rising factorials of ``hyper([a, b], [c], x)``, and its terms up to
    ``x**12`` took 46 s."""
    if c.free_symbols and isinstance(c, Mul) and c.is_rational_function():
        return c
    return c.simplify()


#: the most terms of a finite sum added one by one
_UNROLL_LIMIT: Final[int] = 200


def _unrolled(e: Expr) -> Expr:
    """``e`` with its sums of an integer number of terms written out, the
    inner ones first: the coefficient of a d'Alembertian solution at an
    index is a number, where the summation of the nested sums gave
    ``lerchphi(-1, 1, 2)/2 + log(2)/2 + 1/2`` for the 1 of ``atan(x)**2``."""
    from sympy_extras.concrete.expr_with_limits import Sum
    if not e.has(Sum):
        return e
    if isinstance(e, Sum) and len(e.limits) == 1:
        i, lo, hi = e.limits[0]
        if isinstance(lo, Integer) and isinstance(hi, Integer) and int(hi) - int(lo) < _UNROLL_LIMIT:
            return add(*[_unrolled(e.function.subs(i, Integer(v))) for v in range(int(lo), int(hi) + 1)])
        return Sum(_unrolled(e.function), (i, lo, hi))
    if not e.args:
        return e
    rebuilt = e._rebuild(tuple(_unrolled(a) if isinstance(a, Expr) else a for a in e.args))
    return as_expr(rebuilt)


def bell_incomplete(n: int, k: int, values: Sequence[Expr]) -> Expr:
    """The incomplete (partial) Bell polynomial ``B_{n,k}(x_1, x_2, ...)``
    at ``values`` (SymPy's ``bell(n, k, values)``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.series.formal import bell_incomplete
    >>> x1, x2, x3 = symbols('x1 x2 x3')
    >>> bell_incomplete(4, 2, [x1, x2, x3])
    4*x1*x3 + 3*x2**2
    """
    return _bell_incomplete_poly(n, k, values, {})


def _check_compatible(a: FormalPowerSeries, b: Expr) -> FormalPowerSeries:
    if not isinstance(b, FormalPowerSeries):
        raise ValueError("Both series should be an instance of FormalPowerSeries class.")
    if a.direction != b.direction:
        raise ValueError("Both series should be calculated from the same direction.")
    if a.x0 != b.x0:
        raise ValueError("Both series should be calculated about the same point.")
    if a.x != b.x:
        raise ValueError("Both series should have the same symbol.")
    return b


# PORTED FROM SYMPY: sympy/series/formal.py:FormalPowerSeries
class FormalPowerSeries(SeriesBase):
    """The formal power series of a function: its formula of coefficients
    ``ak``, the powers ``xk`` and the independent terms ``ind``. No
    computation is done: :func:`fps` computes the series.

    The arguments are ``(function, x, x0, dir, (ak, xk, ind))``.
    """

    __slots__ = ('_function', '_x', '_x0', '_dir', '_ak', '_xk', '_ind')
    #: above that of the expressions (SymPy's SeriesBase), so that ``a*s`` and ``a - s`` are series too: they were
    #: products and sums of a symbol and a series, ``a*fps(exp(x)) - fps(cos(x))`` no series
    _op_priority: float = 11.0

    def __init__(self, function: ExprLike, x: Symbol, x0: ExprLike, dir: ExprLike,
                 terms: Union[SeriesTerms, Tuple]) -> None:
        self._function: Final[Expr] = to_expr(function)
        if not isinstance(x, Symbol):
            raise TypeError("the variable of a series is a symbol")
        self._x: Final[Symbol] = x
        self._x0: Final[Expr] = to_expr(x0)
        self._dir: Final[Expr] = to_expr(dir)
        parts: tuple[Basic, ...] = terms.args if isinstance(terms, Tuple) else terms
        if len(parts) != 3:
            raise TypeError("the terms of a series are (ak, xk, ind)")
        self._ak: Final[SeqFormula] = _as_formula_seq(parts[0])
        self._xk: Final[SeqFormula] = _as_formula_seq(parts[1])
        self._ind: Final[Expr] = as_expr(parts[2])
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._function, self._x, self._x0, self._dir, Tuple(self._ak, self._xk, self._ind))

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        function, x, x0, dir, terms = args
        if not (isinstance(x, Symbol) and isinstance(terms, Tuple)):
            raise TypeError("invalid arguments of a FormalPowerSeries: %s" % (args,))
        return FormalPowerSeries(as_expr(function), x, as_expr(x0), as_expr(dir), terms)

    @property
    def function(self) -> Expr:
        return self._function

    @property
    def x(self) -> Symbol:
        return self._x

    @property
    def x0(self) -> Expr:
        return self._x0

    @property
    def direction(self) -> Expr:
        """SymPy's ``dir`` of the series: ``1`` from the right, ``-1`` from
        the left (``dir`` is the method of the expressions)."""
        return self._dir

    @property
    def ak(self) -> SeqFormula:
        """The sequence of the coefficients."""
        return self._ak

    @property
    def xk(self) -> SeqFormula:
        """The sequence of the powers of ``x``."""
        return self._xk

    @property
    def ind(self) -> Expr:
        """The independent terms."""
        return self._ind

    @property
    def start(self) -> Expr:
        return _ZERO

    @property
    def stop(self) -> Expr:
        return oo

    @property
    def length(self) -> Expr:
        return oo

    @property
    def ak_seq(self) -> SeqFormula:
        k = self._ak.variables[0]
        return SeqFormula(self._ak.formula, (k, 1, oo))

    @property
    def fact_seq(self) -> SeqFormula:
        k = self._ak.variables[0]
        return SeqFormula(factorial(k), (k, 1, oo))

    @property
    def bell_coeff_seq(self) -> SeqBase:
        return self.ak_seq * self.fact_seq

    @property
    def sign_seq(self) -> SeqBase:
        k = self._ak.variables[0]
        return sequence((-1, 1), (k, 1, oo))

    @property
    def infinite(self) -> Expr:
        """The infinite representation of the series (a ``Sum``)."""
        from sympy_extras.concrete.expr_with_limits import Sum
        k = self._ak.variables[0]
        return self._ind + Sum(self._ak.formula * self._xk.formula, (k, self._ak.start, self._ak.stop))

    @staticmethod
    def _get_pow_x(term: Expr, x: Symbol) -> Expr:
        """The power of ``x`` in a term."""
        total: Expr = _ZERO
        for f in factors_of(term):
            base, exponent = f.as_base_exp()
            if base == x:
                total = total + exponent
            elif f.has(x):
                raise NotImplementedError("%s is no power of %s" % (f, x))
        return total

    @evaluating
    def polynomial(self, n: int = 6) -> Expr:
        """The series truncated before ``x**n``, without the order term.

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import cos
        >>> from sympy_extras.series.formal import fps
        >>> x = Symbol('x')
        >>> fps(cos(x)).polynomial(5)
        x**4/24 - x**2/2 + 1
        """
        offset = self._degree(self._xk.formula.subs(self._xk.variables[0], 0))
        terms: list[Expr] = []
        for i in count():
            if i > 0 and not _lt(offset + i, n):
                break
            term = self._eval_term(Integer(i))
            if _lt(offset + i + 1, n + 1) and i > 0:
                terms.append(term)
                continue
            # (the term of index 0 has the independent terms of negative degrees; term by term, SymPy takes the
            # sum for one of degree 1, and truncate(1) of exp(x)/x**3 was O(x))
            parts = self._terms(term)
            kept = [t for t in parts if _lt(self._degree(t), n)]
            terms.append(term if len(kept) == len(parts) else add(*kept))
        return add(*[t for t in terms if not _is_zero(t)])

    def _local_variable(self) -> Expr:
        """The variable which goes to 0 from the right at the point:
        ``x - x0``, ``x0 - x``, ``1/x`` or ``-1/x``."""
        if isinstance(self._x0, Infinity):
            return 1 / self._x
        if isinstance(self._x0, NegativeInfinity):
            return -1 / self._x
        return self._x - self._x0 if self._dir == 1 else self._x0 - self._x

    def _orientation(self) -> int:
        """The sign of the derivative of the local variable: 1 for
        ``x - x0`` and ``-1/x``, -1 for ``x0 - x`` and ``1/x``."""
        if self._x0.is_infinite is True:
            return -1 if isinstance(self._x0, Infinity) else 1
        return 1 if self._dir == 1 else -1

    def _in_local_variable(self, e: Expr, w: Symbol) -> Expr:
        """``e`` in the local variable, called ``w``."""
        way: Expr
        if isinstance(self._x0, Infinity):
            way = 1 / w
        elif isinstance(self._x0, NegativeInfinity):
            way = -1 / w
        else:
            way = self._x0 + w if self._dir == 1 else self._x0 - w
        return as_expr(e.subs(self._x, way))

    def _terms(self, e: Expr) -> list[Expr]:
        """The terms of ``e``, each of one power of the local variable:
        multiplied out where a factor is a sum (``x**n*(pi/2 - 1/x)``)."""
        w = Dummy('w', positive=True)
        found: list[Expr] = []
        for t in terms_of(e):
            moved = self._in_local_variable(t, w)
            if any(isinstance(f, Add) and f.has(w) for f in factors_of(moved)):
                way = self._local_variable()
                found.extend(as_expr(p.subs(w, way)) for p in terms_of(expand_mul(moved)))
            else:
                found.append(t)
        return found

    def _degree(self, t: Expr) -> Expr:
        """The exponent of the local variable in the term ``t``, without
        its symbolic part (``x**(n + 2)`` has the degree 2); a logarithm
        has the degree 0."""
        w = Dummy('w', positive=True)
        total: Expr = _ZERO
        for f in factors_of(self._in_local_variable(t, w)):
            if not f.has(w):
                continue
            for g in factors_of(expand_power_base(f)):
                base, exponent = g.as_base_exp()
                if base == w:
                    total = total + exponent
                elif base.has(w) and not isinstance(base, Log):
                    raise NotImplementedError("the degree of %s at %s" % (t, self._x0))
        total = expand(total)
        symbols = list(total.free_symbols)
        return _coeff_add(total, symbols)[0] if symbols else total

    @overload
    def truncate(self, n: None) -> Iterator[Expr]: ...

    @overload
    def truncate(self, n: int = 6) -> Expr: ...

    @evaluating
    def truncate(self, n: Optional[int] = 6) -> Union[Expr, Iterator[Expr]]:
        """The series truncated at ``O(x**n)`` (an iterator over the terms
        for ``n=None``).

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import cos
        >>> from sympy_extras.series.formal import fps
        >>> x = Symbol('x')
        >>> fps(cos(x)).truncate()
        1 - x**2/2 + x**4/24 + O(x**6)
        """
        if n is None:
            return iter(self)
        from sympy_extras.core.order import order
        x0 = self._x0
        pt_xk = self._xk.formula.subs(self._xk.variables[0], n)
        if isinstance(x0, NegativeInfinity):
            x0 = oo
        o = order(pt_xk, (self._x, x0))
        for t in self._terms(self._ind):
            if t.has(Log):
                degree = self._degree(t)
                if not _lt(degree, n) and _lt(degree, n + 1):
                    o = o + order(t, (self._x, x0))  # (x*log(x) is not of the order of x)
        return self.polynomial(n) + o

    def zero_coeff(self) -> Expr:
        return self._eval_term(_ZERO)

    def _eval_term(self, pt: Expr) -> Expr:
        from sympy_extras.simplify.radsimp import collect
        try:
            pt_xk = self._xk.coeff(pt)
            pt_ak = _simplified_coefficient(_unrolled(self._ak.coeff(pt)))
        except IndexError:
            term: Expr = _ZERO
        else:
            term = pt_ak * pt_xk
        if not _is_zero(self._ind):
            ind: Expr = _ZERO
            for t in self._terms(self._ind):
                pow_x = self._degree(t)
                if pt == 0 and _lt(pow_x, 1):
                    ind = ind + t
                elif not _lt(pow_x, pt) and _lt(pow_x, pt + 1):
                    ind = ind + t
            term = term + ind
        return collect(term, self._x)

    def _subs(self, old: Basic, new: Basic) -> Basic:
        if self == old:
            return new
        if old.has(self._x):
            return self
        return SeriesBase._subs(self, old, new)

    def _eval_as_leading_term(self, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Expr:
        for t in self:
            if not _is_zero(t):
                return t.as_leading_term(x, logx=logx, cdir=cdir) if isinstance(t, Add) else t
        return _ZERO

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        return self._eval_derivative(s)

    @staticmethod
    def _ak_formula_pieces(ak: SeqFormula) -> list[tuple[Expr, Boolean]]:
        formula = ak.formula
        if isinstance(formula, Piecewise):
            pieces: list[tuple[Expr, Boolean]] = []
            for pair in formula.args:
                if isinstance(pair, ExprCondPair):
                    pieces.append((pair.expr, pair.cond))
            return pieces
        return [(formula, true)]

    def _local(self) -> tuple[Symbol, SeqFormula, SeqFormula, Expr]:
        """``(w, ak, xk, ind)``: the series in the local variable ``w``."""
        w = Dummy('w')

        def moved(s: SeqFormula) -> SeqFormula:
            return SeqFormula(self._in_local_variable(s.formula, w), Tuple(s.variables[0], s.start, s.stop))

        return w, moved(self._ak), moved(self._xk), self._in_local_variable(self._ind, w)

    def _from_local(self, function: Expr, w: Symbol, ak: SeqBase, xk: SeqFormula, ind: Expr) -> Expr:
        """The series of ``function`` from its terms in ``w``."""
        way = self._local_variable()
        return FormalPowerSeries(function, self._x, self._x0, self._dir,
                                 (_moved_seq(_as_formula_seq(ak), w, way), _moved_seq(xk, w, way), ind.subs(w, way)))

    def _with_exponents(self, ak: SeqFormula, xk: SeqFormula, w: Symbol, integral: bool) -> Expr:
        """The coefficients times the exponents of their powers of ``w``,
        or divided by the exponents plus 1."""
        k = ak.variables[0]
        power = xk.formula.subs(xk.variables[0], k)
        pairs: list[tuple[Expr, Boolean]] = []
        for e, c in self._ak_formula_pieces(ak):
            total: Expr = _ZERO
            for t in terms_of(e):
                exponent = self._get_pow_x(t, w) + self._get_pow_x(power, w)
                total = total + (t / (exponent + 1) if integral else t * exponent)
            pairs.append((total, c))
        return piecewise(*pairs)

    def _eval_derivative(self, x: Symbol) -> Expr:
        f = self._function.diff(x)
        if x != self._x:
            return self._parameter_derivative(f, x)
        # in the local variable w, with the factor dw/dx: 1, -1, -w**2 (w = 1/x) or w**2 (w = -1/x). SymPy
        # differentiates the powers of w as powers of x, and 1/(1 + x) at oo had the derivative 1 - 2/x + ...
        w, ak, xk, ind = self._local()
        k = ak.variables[0]
        infinite = self._x0.is_infinite is True
        sign = self._orientation()
        new = SeqFormula(sign*self._with_exponents(ak, xk, w, False).subs(k, k + 1), (k, ak.start - 1, ak.stop))
        slope = sign*ind.diff(w)
        if infinite:
            return self._from_local(f, w, _shifted(new, 2), xk, expand(slope * w**2))
        return self._from_local(f, w, new, xk, slope)

    def _parameter_derivative(self, f: Expr, s: Symbol) -> Expr:
        """The derivative in a parameter ``s`` of the coefficients (SymPy
        multiplies them by the exponents of ``x`` whatever the variable)."""
        if s not in self.free_symbols:
            return _ZERO
        if self._xk.formula.has(s) or self._x0.has(s):
            return f
        ak = self._ak
        formula = piecewise(*[(e.diff(s), c) for e, c in self._ak_formula_pieces(ak)])
        return FormalPowerSeries(f, self._x, self._x0, self._dir,
                                 (SeqFormula(formula, (ak.variables[0], ak.start, ak.stop)), self._xk,
                                  self._ind.diff(s)))

    def integrate(self, *args: IntegrationSpec) -> Expr:
        """The integral of the series: in ``x`` (the default) a series, over
        ``(x, a, b)`` the definite integral of the function.

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import sin
        >>> from sympy_extras.series.formal import fps
        >>> x = Symbol('x')
        >>> f = fps(sin(x))
        >>> f.integrate(x).truncate()
        -1 + x**2/2 - x**4/24 + O(x**6)
        >>> f.integrate((x, 0, 1))
        1 - cos(1)
        """
        if len(args) > 1:
            raise NotImplementedError("one variable of integration")
        spec = args[0] if args else self._x
        if isinstance(spec, tuple):
            from sympy_extras.integrals.definite import definite_integral
            return definite_integral(self._function, (spec[0], to_expr(spec[1]), to_expr(spec[2])))
        f = _integrate(self._function, spec)
        if spec != self._x:
            return f  # (the integral in a parameter: no operation on the powers of x)
        # in the local variable w, with the factor dx/dw: 1, -1, -1/w**2 (x = 1/w) or 1/w**2 (x = -1/w); SymPy
        # integrates the powers of w as powers of x, with the constant of the point 0
        w, ak, xk, ind = self._local()
        k = ak.variables[0]
        infinite = self._x0.is_infinite is True
        sign = self._orientation()
        if infinite:
            # the terms of the degrees below 2 give the powers of x and its logarithm: apart
            start = _as_int(ak.start)
            if start is None:
                return f
            first = add(*[ak.coeff(j)*xk.coeff(j) for j in range(start, 2)])
            ind = expand((ind + first) / w**2)
            ak = _shifted(SeqFormula(ak.formula, (k, max(start, 2), ak.stop)), -2)
        ind = expand(_integrate(expand(sign*ind), w))
        constant = _limit_right(self._in_local_variable(f, w) - ind, w)
        if constant is None:
            return f
        new = SeqFormula(sign*self._with_exponents(ak, xk, w, True).subs(k, k - 1), (k, ak.start + 1, ak.stop))
        return self._from_local(f, w, new, xk, ind + constant)

    def product(self, other: Expr, x: Optional[Symbol] = None, n: int = 6) -> FormalPowerSeriesProduct:
        """The product with another series (terms by discrete convolution).

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import sin, exp
        >>> from sympy_extras.series.formal import fps
        >>> x = Symbol('x')
        >>> fps(sin(x)).product(fps(exp(x)), x).truncate(4)
        x + x**2 + x**3/3 + O(x**4)
        """
        return FormalPowerSeriesProduct(self, _check_compatible(self, other))

    def _coefficients(self, n: int) -> list[Expr]:
        """The coefficients of the powers ``0, ..., n - 1`` of the local
        variable, with the independent terms; ``ValueError`` when the
        series has other terms (negative and fractional powers,
        logarithms)."""
        w = Dummy('w')
        found: list[Expr] = []
        for j in range(n):
            c = self._in_local_variable(self._eval_term(Integer(j)), w) / w**j
            if c.has(w):
                c = expand(c)
            if c.has(w):
                raise ValueError("%s is not a power series at %s" % (self._function, self._x0))
            found.append(c)
        return found

    def coeff_bell(self, n: int) -> SeqBase:
        """The sequence of the incomplete Bell polynomials
        ``B_{n,j}(b_1, b_2, ...)``, ``j = 1, ..., n``, of the coefficients
        times the factorials."""
        # (from the terms: the formula of ak holds from its start on, and below it was nan)
        values = [c * factorial(j) for j, c in enumerate(self._coefficients(n + 1))][1:]
        inner = [bell_incomplete(n, j, values[:n - j + 1]) for j in range(1, n + 1)]
        k = Dummy('k')
        return sequence(tuple(inner), (k, 1, oo))

    def compose(self, other: Expr, x: Optional[Symbol] = None, n: int = 6) -> FormalPowerSeriesCompose:
        """The composition ``f(g(x))`` with the series of ``g``, which has no
        constant term (terms by Bell polynomials [Comtet]_).

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import sin, exp
        >>> from sympy_extras.series.formal import fps
        >>> x = Symbol('x')
        >>> fps(exp(x)).compose(fps(sin(x)), x).truncate()
        1 + x + x**2/2 - x**4/8 - x**5/15 + O(x**6)
        """
        g = _check_compatible(self, other)
        constant = g._coefficients(1)[0]
        if constant != self._x0:
            # (the coefficients are those at x0, which g has to tend to)
            raise ValueError("The formal power series of the inner function should not have any "
                             "constant coefficient term.")
        return FormalPowerSeriesCompose(self, g)

    def inverse(self, x: Optional[Symbol] = None, n: int = 6) -> FormalPowerSeriesInverse:
        """The series of ``1/f`` (terms by Bell polynomials [Comtet]_).

        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.functions import cos
        >>> from sympy_extras.series.formal import fps
        >>> x = Symbol('x')
        >>> fps(cos(x)).inverse(x).truncate(8)
        1 + x**2/2 + 5*x**4/24 + 61*x**6/720 + O(x**8)
        """
        if self._eval_term(_ZERO).is_zero:
            raise ValueError("Constant coefficient should exist for an inverse of a formal power series to exist.")
        return FormalPowerSeriesInverse(self)

    def __add__(self, other: ExprLike) -> Expr:
        o = to_expr(other)
        if isinstance(o, FormalPowerSeries):
            if self._dir != o.direction:
                raise ValueError("Both series should be calculated from the same direction.")
            if self._x0 != o.x0:
                raise ValueError("Both series should be calculated about the same point.")
            x, y = self._x, o.x
            f = self._function + o.function.subs(y, x)
            if self._x not in f.free_symbols:
                return f
            # on the same powers of x only (see _compute_fps)
            shift = _power_shift(_as_formula_seq(o.xk.subs(y, x)), self._xk, x)
            if shift is None or shift < 0:
                if shift is not None and y == x:
                    return o.__add__(self)
                return add(self, o)
            other_ak = _shifted(o.ak, shift)
            ak = self._ak + other_ak
            if _lt(other_ak.start, self._ak.start):
                seq: SeqFormula = other_ak
                s, e = other_ak.start, self._ak.start
            else:
                seq = self._ak
                s, e = self._ak.start, other_ak.start
            si, ei = _as_int(s), _as_int(e)
            if si is None or ei is None:
                raise ValueError("the series start at points which are not integers")
            save = add(*[a * b for a, b in zip(seq[0:ei - si], self._xk[si:ei])])
            ind = self._ind + o.ind + save
            return FormalPowerSeries(f, x, self._x0, self._dir, (_as_formula_seq(ak), self._xk, ind))
        if not o.has(self._x):
            f = self._function + o
            ind = self._ind + o
            return FormalPowerSeries(f, self._x, self._x0, self._dir, (self._ak, self._xk, ind))
        return add(self, o)

    def __radd__(self, other: ExprLike) -> Expr:
        return self.__add__(other)

    def __neg__(self) -> Expr:
        return FormalPowerSeries(-self._function, self._x, self._x0, self._dir,
                                 (_as_formula_seq(-self._ak), self._xk, -self._ind))

    def __sub__(self, other: ExprLike) -> Expr:
        return self.__add__(-to_expr(other))

    def __rsub__(self, other: ExprLike) -> Expr:
        negated = -self
        if isinstance(negated, FormalPowerSeries):
            return negated.__add__(other)
        return negated + other

    def __mul__(self, other: ExprLike) -> Expr:
        o = to_expr(other)
        if o.has(self._x):
            return mul(self, o)
        f = self._function * o
        ak = self._ak.coeff_mul(o)
        ind = self._ind * o
        return FormalPowerSeries(f, self._x, self._x0, self._dir, (ak, self._xk, ind))

    def __rmul__(self, other: ExprLike) -> Expr:
        return self.__mul__(other)


# PORTED FROM SYMPY: sympy/series/formal.py:FiniteFormalPowerSeries
class FiniteFormalPowerSeries(SeriesBase):
    """The base class of the products, compositions and inverses of
    formal power series: their terms up to an order, no formula."""

    __slots__ = ('_ffps',)

    def __init__(self, ffps: FormalPowerSeries) -> None:
        self._ffps: Final[FormalPowerSeries] = ffps

    @property
    def ffps(self) -> FormalPowerSeries:
        return self._ffps

    @property
    def gfps(self) -> FormalPowerSeries:
        raise NotImplementedError

    @property
    def f(self) -> Expr:
        return self._ffps.function

    @property
    def g(self) -> Expr:
        return self.gfps.function

    @property
    def function(self) -> Expr:
        raise NotImplementedError

    @property
    def x(self) -> Symbol:
        return self._ffps.x

    @property
    def start(self) -> Expr:
        return _ZERO

    @property
    def stop(self) -> Expr:
        return oo

    @property
    def length(self) -> Expr:
        return oo

    @property
    def infinite(self) -> Expr:
        raise NotImplementedError("No infinite version for an object of FiniteFormalPowerSeries class.")

    def _eval_terms(self, n: int) -> Expr:
        raise NotImplementedError("(%s)._eval_terms()" % self)

    def _eval_term(self, pt: Expr) -> Expr:
        raise NotImplementedError("By the current logic, one can get terms upto a certain order, instead of "
                                  "getting term by term.")

    @evaluating
    def polynomial(self, n: int = 6) -> Expr:
        return self._eval_terms(n)

    @evaluating
    def truncate(self, n: int = 6) -> Expr:
        from sympy_extras.core.order import order
        ffps = self._ffps
        pt_xk = ffps.xk.coeff(n)
        return self.polynomial(n) + order(pt_xk, (ffps.x, ffps.x0))

    def _eval_derivative(self, x: Symbol) -> Expr:
        raise NotImplementedError

    def integrate(self, *args: IntegrationSpec) -> Expr:
        raise NotImplementedError

    def _subs(self, old: Basic, new: Basic) -> Basic:
        if self == old:
            return new
        if old.has(self.x):
            return self
        return SeriesBase._subs(self, old, new)

    def _bell_terms(self, first: Expr, aux: Sequence[Expr], inner: Sequence[Expr]) -> Expr:
        """``first + sum_i w**i/i! sum_j aux[j] B_{i,j}(1! inner[1], 2! inner[2], ...)``."""
        w = self._ffps._local_variable()
        terms: list[Expr] = [first]
        values = [c * factorial(j) for j, c in enumerate(inner)][1:]
        for i in range(1, len(aux)):
            memo: dict[tuple[int, int], Expr] = {}
            total = add(*[aux[j] * _bell_incomplete_poly(i, j, values[:i - j + 1], memo) for j in range(1, i + 1)])
            terms.append(total / factorial(i) * w**i)
        return add(*terms)


# PORTED FROM SYMPY: sympy/series/formal.py:FormalPowerSeriesProduct
class FormalPowerSeriesProduct(FiniteFormalPowerSeries):
    """The product of two formal power series: the terms up to an order
    by discrete convolution of the coefficients."""

    __slots__ = ('_gfps',)

    def __init__(self, ffps: FormalPowerSeries, gfps: FormalPowerSeries) -> None:
        FiniteFormalPowerSeries.__init__(self, ffps)
        self._gfps: Final[FormalPowerSeries] = gfps
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._ffps, self._gfps)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        f, g = args
        if not (isinstance(f, FormalPowerSeries) and isinstance(g, FormalPowerSeries)):
            raise TypeError("invalid arguments of a FormalPowerSeriesProduct: %s" % (args,))
        return FormalPowerSeriesProduct(f, g)

    @property
    def gfps(self) -> FormalPowerSeries:
        return self._gfps

    @property
    def function(self) -> Expr:
        """The function of the product of the two series."""
        return self.f * self.g

    @property
    def coeff1(self) -> SeqFormula:
        k = self._ffps.ak.variables[0]
        return SeqFormula(self._ffps.ak.formula, (k, 0, oo))

    @property
    def coeff2(self) -> SeqFormula:
        k = self._gfps.ak.variables[0]
        return SeqFormula(self._gfps.ak.formula, (k, 0, oo))

    def _eval_terms(self, n: int) -> Expr:
        """The first ``n`` terms of the product (the discrete convolution
        of the coefficients)."""
        # the coefficient of x**j from the j-th term, which has the independent
        # terms and is zero before the start of ak: SymPy reads ak.formula from
        # 0 (coeff1, coeff2), and fps(cos(x)).product(fps(log(1 + x))) was nan
        from sympy_extras.polys.polytools import cancel
        w = Dummy('w', positive=True)

        def local(s: FormalPowerSeries, m: int) -> list[Expr]:
            return [cancel(s._in_local_variable(s._eval_term(Integer(j)), w) / w**j) for j in range(m)]

        def lowest(s: FormalPowerSeries) -> int:
            """How far the degrees go below 0."""
            degrees = [ceiling(-s._degree(t)) for t in s._terms(s.ind) if t.has(s.x)]
            return max([0] + [int(d) for d in degrees if isinstance(d, Integer)])

        below_f, below_g = lowest(self._ffps), lowest(self._gfps)
        if below_f or below_g:
            # (the terms of negative degrees of one with those from n on of the other)
            product = self._ffps.polynomial(n + below_g) * self._gfps.polynomial(n + below_f)
            return add(*[t for t in self._ffps._terms(product) if _lt(self._ffps._degree(t), n)])
        a, b = local(self._ffps, n), local(self._gfps, n)
        terms: list[Expr] = []
        for i in range(n):
            c = add(*[a[j] * b[i - j] for j in range(i + 1)])
            terms.append(c.subs(w, self._ffps._local_variable()) * self._ffps._local_variable()**i)
        return add(*terms)


# PORTED FROM SYMPY: sympy/series/formal.py:FormalPowerSeriesCompose
class FormalPowerSeriesCompose(FiniteFormalPowerSeries):
    """The composition of two formal power series: the terms up to an
    order by the Bell polynomials of the inner coefficients."""

    __slots__ = ('_gfps',)

    def __init__(self, ffps: FormalPowerSeries, gfps: FormalPowerSeries) -> None:
        FiniteFormalPowerSeries.__init__(self, ffps)
        self._gfps: Final[FormalPowerSeries] = gfps
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._ffps, self._gfps)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        f, g = args
        if not (isinstance(f, FormalPowerSeries) and isinstance(g, FormalPowerSeries)):
            raise TypeError("invalid arguments of a FormalPowerSeriesCompose: %s" % (args,))
        return FormalPowerSeriesCompose(f, g)

    @property
    def gfps(self) -> FormalPowerSeries:
        return self._gfps

    @property
    def function(self) -> Expr:
        """The composed function."""
        return self.f.subs(self._ffps.x, self.g)

    def _eval_terms(self, n: int) -> Expr:
        """The first ``n`` terms of the composed series."""
        ffps = self._ffps
        outer = ffps._coefficients(n)
        # (at another point than 0 and from the left the local variable of f is +-(g - x0))
        side = -1 if ffps.direction == -1 and ffps.x0.is_finite is True else 1
        inner = [side * c for c in self._gfps._coefficients(n)]
        return self._bell_terms(outer[0] if n > 0 else _ZERO, [c * factorial(j) for j, c in enumerate(outer)], inner)


# PORTED FROM SYMPY: sympy/series/formal.py:FormalPowerSeriesInverse
class FormalPowerSeriesInverse(FiniteFormalPowerSeries):
    """The inverse ``1/f`` of a formal power series: the terms up to an
    order by the Bell polynomials of the coefficients."""

    __slots__ = ()

    def __init__(self, ffps: FormalPowerSeries) -> None:
        FiniteFormalPowerSeries.__init__(self, ffps)
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._ffps,)

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        (f,) = args
        if not isinstance(f, FormalPowerSeries):
            raise TypeError("invalid arguments of a FormalPowerSeriesInverse: %s" % (args,))
        return FormalPowerSeriesInverse(f)

    @property
    def aux_seq(self) -> SeqBase:
        ffps = self._ffps
        k = ffps.xk.variables[0]
        inv = ffps.zero_coeff()
        inv_seq = SeqFormula(inv**(-(k + 1)), (k, 1, oo))
        return ffps.sign_seq * ffps.fact_seq * inv_seq

    @property
    def function(self) -> Expr:
        """The function of the inverse."""
        return 1 / self.f

    @property
    def g(self) -> Expr:
        raise ValueError("Only one function is considered while performing inverse of a formal power series.")

    @property
    def gfps(self) -> FormalPowerSeries:
        raise ValueError("Only one function is considered while performing inverse of a formal power series.")

    def _eval_terms(self, n: int) -> Expr:
        """The first ``n`` terms of the inverse."""
        found = self._ffps._coefficients(n)
        if not found:
            return _ZERO
        first = found[0]
        aux = [(-1)**j * factorial(j) * first**(-(j + 1)) for j in range(n)]
        return self._bell_terms(1 / first, aux, found)


# PORTED FROM SYMPY: sympy/series/formal.py:fps
@evaluating
def fps(f: ExprLike, x: Optional[Symbol] = None, x0: ExprLike = 0, dir: Union[int, str, Expr] = 1,
        hyper: bool = True, order: int = 4, rational: bool = True, full: bool = False) -> Expr:
    """The formal power series of ``f`` in ``x`` about ``x0``: a
    :class:`FormalPowerSeries` with an explicit formula of the
    coefficients (see :func:`compute_fps`), ``f`` itself when none is
    found.

    Parameters
    ==========

    x : Symbol, optional
        The only free symbol of ``f`` when not given.
    x0 : number, optional
        The point of the expansion (``oo`` and ``-oo`` allowed).
    dir : {1, -1, '+', '-'}, optional
        From the right (the default) or from the left.
    hyper : bool
        Whether the hypergeometric algorithm is tried.
    order : int
        The highest order of the derivatives tried.
    rational : bool
        Whether the rational algorithm is tried.
    full : bool
        Whether the rational algorithm splits the denominators over their
        roots.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.functions import atan, log, sin
    >>> from sympy_extras.series.formal import fps
    >>> x, n = Symbol('x'), Symbol('n')
    >>> fps(log(1 + x)).truncate()
    x - x**2/2 + x**3/3 - x**4/4 + x**5/5 + O(x**6)
    >>> fps(atan(x), full=True).truncate()
    x - x**3/3 + x**5/5 + O(x**6)
    >>> fps(x**n*sin(x**2), x).truncate(8)
    -x**(n + 6)/6 + x**(n + 2) + O(x**(n + 8), x)

    Coefficients by Bernoulli numbers, by the Lagrange-Bürmann formula, and
    a refusal at an essential singularity (the series would only be that of
    an asymptotic expansion along the real axis, see docs/conventions.md):

    >>> from sympy_extras.functions import exp, lambertw, tan
    >>> s = fps(tan(x))
    >>> s.truncate(8)
    x + x**3/3 + 2*x**5/15 + 17*x**7/315 + O(x**8)
    >>> fps(lambertw(x)).truncate(5)
    x - x**2 + 3*x**3/2 - 8*x**4/3 + O(x**5)
    >>> fps(exp(-x), x, oo)
    exp(-x)
    """
    fe = to_expr(f)
    if x is None:
        free = fe.free_symbols
        if len(free) == 1:
            x = next(iter(free))
        elif not free:
            return fe
        else:
            raise NotImplementedError("multivariate formal power series")
    result = compute_fps(fe, x, x0, dir, hyper, order, rational, full)
    if result is None:
        return fe
    return FormalPowerSeries(fe, x, x0, _direction(dir), result)
