r"""Sums of q-hypergeometric terms in closed form: the method of
:func:`~sympy_extras.concrete.summations.eval_sum` for them (not in SymPy,
which has no q-series).

A term `t(k)` is *q-hypergeometric* when `t(k+1)/t(k)` is a rational
function of `q^k` (:mod:`~sympy_extras.concrete.qhyper`). The method
:func:`q_sum`, tried by ``Sum.doit`` when SymPy's methods find nothing,
reads the base `q` off the shape of the term (a cheap test: a q-Pochhammer
symbol whose arguments have the index, a power `q^{e(k)}` with `e` of degree
two or more, or a power `q^{ck + d}` inside a sum, `1 - q^k`) and then:

* for a finite sum, the q-Gosper algorithm
  (:func:`~sympy_extras.concrete.qhyper.qgosper_sum`), which proves its
  antidifference; otherwise, when the upper limit is `sn + c` with `n` a
  symbol of the term, the q-Zeilberger algorithm
  (:func:`~sympy_extras.concrete.qhyper.qzeilberger`) for a recurrence of
  order one in `n`: the boundary terms of the telescoping are computed and
  must cancel, and the solution is the product of the ratio, written with
  q-Pochhammer symbols (:func:`q_product`) [Koornwinder]_ and then with
  fewer of them (``(q; q)_{2n}`` for ``(q; q^2)_n (q^2; q^2)_n``, the
  q-binomial coefficient ``(q; q)_{m + n}/((q; q)_N (q; q)_{m + n - N})``
  for a symbol ``(q^{-m - n}; q)_N``). This gives the finite q-binomial
  theorem, the q-Chu–Vandermonde and q-Pfaff–Saalschütz sums and the sums
  of the q-binomial coefficients which have a closed form. When no
  recurrence is found and the term at the reflected index ``lo + hi - k``
  is the term times a rational function of `q^k`, the half sum of the two
  (a q-hypergeometric term with the same sum) is tried: Paule's creative
  symmetrizing [Paule]_, which gives the q-Dixon sum (no recurrence of
  order 1 or 2 for its term, one of order 1 for the symmetrized term).
  A lower limit `-n` (`lo` an integer minus a multiple of `n`) is moved to
  0 first;
* for a sum from an integer to infinity, the term is written as a basic
  hypergeometric series `{}_r\phi_s` (its ratio factored into
  `(1 - \alpha q^k)` factors and a power of `q^k`) and the classical
  summation theorems are applied [GasperRahman]_, each with its condition
  of convergence: the q-binomial theorem `{}_1\phi_0(a; -; q, z) = (az;
  q)_\infty/(z; q)_\infty` for `|q| < 1, |z| < 1` (Euler's first identity
  at `a = 0`), Euler's second identity `\sum q^{k(k-1)/2} z^k/(q; q)_k =
  (-z; q)_\infty` for `|q| < 1`, the q-Gauss sum (Heine), the
  q-Kummer sum (Bailey–Daum), the sum of `{}_1\phi_1(a; c; q, c/a)` and the
  Rogers–Ramanujan identities. The value is ``Piecewise((closed form,
  condition), (Sum(...), True))``.

Every closed form is checked before it is returned: a finite one against
the sums of its terms at six values of the upper limit (exactly, at two
rational points of `q` and the other parameters), an infinite one against
the partial sums at a sample point of the parameters inside the region of
convergence. The cases of
the isolated values of the parameters (`q = 1`, where a q-form such as
`(1 - q^{n+1})/(1 - q)` is undefined and the sum is not) are added by
:func:`~sympy_extras.concrete.summations.eval_sum` afterwards, as for the
other methods.

The module is written on the core and imports no SymPy.

References
==========

.. [GasperRahman] G. Gasper, M. Rahman, Basic Hypergeometric Series,
   second edition, Cambridge University Press (2004): the q-binomial
   theorem (1.3.2), Euler's identities (1.3.15), (1.3.16), the
   q-Chu–Vandermonde sums (1.5.2), (1.5.3), the q-Gauss sum (1.5.1), the
   q-Pfaff–Saalschütz sum (1.7.2), the q-Kummer (Bailey–Daum) sum (1.8.1),
   the sum `{}_1\phi_1(a; c; q, c/a) = (c/a; q)_\infty/(c; q)_\infty` of
   Appendix II (II.5), the Rogers–Ramanujan identities (section 2.7).
.. [Koornwinder] T. H. Koornwinder, On Zeilberger's algorithm and its
   q-analogue, Journal of Computational and Applied Mathematics 48 (1993).
.. [Paule] P. Paule, Short and easy computer proofs of the Rogers-Ramanujan
   identities and of identities of similar type, Electronic Journal of
   Combinatorics 1 (1994), R10.
"""
from __future__ import annotations

from typing import Callable, Final, Optional, Sequence

import mpmath

from sympy_extras._timeout import attempt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import diff, expand
from sympy_extras.core.logic import Boolean, BooleanTrue, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, oo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import lt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Abs
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel, factor_list
from sympy_extras.simplify.powsimp import powsimp

from .expr_with_limits import Sum
from .gosper import _UPoly
from .qhyper import (QPochhammer, _arguments, _evaluated, _expanded_powers, _expr, _k_ratio, _Powers, _q_exponent,
                     _ratio_in_Q, _shifted_symbol, _symbols, qgosper_sum, qpochhammer, qzeilberger)

__all__ = ['q_sum', 'q_bases', 'q_product', 'q_normal', 'qzeilberger_sum', 'q_infinite_sum']

ZERO: Final[Integer] = Integer(0)
ONE: Final[Integer] = Integer(1)

#: the seconds of the q-Gosper and q-Zeilberger algorithms in :func:`q_sum`
_SECONDS: Final[float] = 20.0
#: the values of the upper limit at which a finite closed form is checked
_CHECKS: Final[int] = 6

#: the errors of the native algebra on input it does not handle
_Failures = (ValueError, TypeError, NotImplementedError, ZeroDivisionError, BasePolynomialError)


# ---------------------------------------------------------------------
# the shape of the term


def q_bases(f: ExprLike, k: Symbol) -> list[Symbol]:
    """The symbols ``q`` in which the term ``f`` may be q-hypergeometric in
    ``k``, read off its shape (cheaply): the base of a q-Pochhammer symbol
    whose arguments have ``k`` (``q`` for ``(a; q**2)_k`` too), of a power
    ``q**e`` whose exponent has ``k`` with degree two or more, and of a
    power ``q**(c*k + d)`` inside a sum (``1 - q**k``); a term which is a
    product of powers ``x**k`` and polynomials has none (SymPy's methods
    sum it).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import qbinomial
    >>> from sympy_extras.concrete.qsums import q_bases
    >>> q, k, n, x = symbols('q k n x')
    >>> q_bases(qbinomial(n, k, q)*x**k, k), q_bases(q**k/(1 - q**k), k), q_bases(k*x**k, k)
    ([q], [q], [])
    """
    e = to_expr(f)
    found: list[Symbol] = []

    def add_base(b: Basic) -> None:
        if isinstance(b, Pow) and isinstance(b.exp, Integer):
            b = b.base
        if isinstance(b, Symbol) and b != k and b not in found:
            found.append(b)

    for symbol in sorted(e.atoms(QPochhammer), key=lambda s: s.sort_key()):
        if isinstance(symbol, QPochhammer) and symbol.has(k):
            add_base(symbol.args[1])
    powers = sorted((p for p in e.atoms(Pow) if isinstance(p, Pow) and isinstance(p.base, Symbol) and p.exp.has(k)),
                    key=lambda p: p.sort_key())
    for p in powers:
        if diff(p.exp, k).has(k):
            add_base(p.base)
    if powers:
        sums = [s for s in e.atoms(Add) if isinstance(s, Add)]
        for p in powers:
            if any(s.has(p) for s in sums):
                add_base(p.base)
    return found


# ---------------------------------------------------------------------
# normal forms and products


def q_normal(e: ExprLike, q: Symbol, integers: Sequence[Symbol] = ()) -> Expr:
    """``e`` with the q-Pochhammer symbols of each family written through
    one of them (``(a q**j; q)_{m + s}`` through ``(a; q)_m``, ``j`` and
    ``s`` integers) and the powers combined (those whose exponents are
    integers at the integer values of the symbols ``integers`` split over
    the factors of their bases): a cancelled rational function of those
    symbols, the powers and the parameters, which is zero when ``e`` is.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import QPochhammer
    >>> from sympy_extras.concrete.qsums import q_normal
    >>> q, n, a = symbols('q n a')
    >>> q_normal(QPochhammer(a, q, n + 1) - (1 - a*q**n)*QPochhammer(a, q, n), q)
    0
    >>> q_normal(QPochhammer(q, q, n + 1)/QPochhammer(q, q, n), q)
    -q*q**n + 1
    """
    expression = _expanded_powers(to_expr(e), list(integers))
    representatives: list[QPochhammer] = []
    rule: dict[Basic, Basic] = {}
    for symbol in _symbols(expression):
        a, base, m = _arguments(symbol)
        for r in representatives:
            a2, base2, m2 = _arguments(r)
            step = expand(m - m2)
            if base2 != base or not isinstance(step, Integer):
                continue
            j = 0 if a == a2 else _q_exponent(a/a2, base)
            if j is None:
                continue
            rule[symbol] = _shifted_symbol(r, j, step.p)
            break
        else:
            representatives.append(symbol)
    rewritten = _evaluated(expression, rule)
    opaque: dict[Basic, Basic] = {r: Dummy('P') for r in representatives}
    powers = _Powers(q, [], normal=True)
    value = cancel(powers.rational(_evaluated(rewritten, opaque)))
    back: dict[Basic, Basic] = {d: r for r, d in opaque.items()}
    return powers.back(_evaluated(value, back))


def _is_zero(e: Expr, q: Symbol, integers: Sequence[Symbol] = ()) -> bool:
    if e == ZERO:
        return True
    if e.has(NaN, ComplexInfinity):
        return False
    try:
        return q_normal(e, q, integers) == ZERO
    except _Failures:
        return False


def _terms(f: Expr, N: Dummy) -> Optional[tuple[list[tuple[int, Expr]], Expr]]:
    """The nonzero terms ``(i, c_i)`` of the polynomial ``f`` in ``N``."""
    try:
        poly = _UPoly.of(f, N)
    except ValueError:
        return None
    return [(i, c) for i, c in enumerate(poly.c) if c != ZERO], poly.lc()


def _geometric(terms: list[tuple[int, Expr]]) -> Optional[tuple[Expr, Expr, int, int]]:
    """``(c0, r, d, m)`` with the polynomial of the ``terms`` ``(i, c_i)``
    equal to ``c0*(1 + r*N**d + ... + (r*N**d)**(m - 1))``, ``m >= 3``, or
    ``None``."""
    (first, c0), (d, c1) = terms[0], terms[1]
    if first != 0 or len(terms) < 3:
        return None
    r = cancel(c1/c0)
    for j, (i, c) in enumerate(terms):
        if i != j*d or cancel(c - c0*r**j) != ZERO:
            return None
    return c0, r, d, len(terms)


def q_product(ratio: ExprLike, n: Symbol, q: Symbol, start: int = 0) -> Optional[Expr]:
    """``prod_{j=start}^{n-1} ratio(j)`` for ``ratio`` a rational function
    of ``q**n`` whose irreducible factors are binomials ``c0 + c1*q**(d*n)``,
    geometric sums ``c0*(1 + r*q**(d*n) + ... + (r*q**(d*n))**(m - 1))``
    (the quotients of two binomials) or powers of ``q**n``: a constant to the power ``n - start``, a power
    ``q**(s*(n - start)*(n + start - 1)/2)`` and q-Pochhammer symbols
    ``(alpha*q**(d*start); q**d)_{n - start}``; ``None`` for another
    ratio.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qsums import q_product
    >>> q, n, x, a, c = symbols('q n x a c')
    >>> q_product(1 + x*q**n, n, q)
    QPochhammer(-x, q, n)
    >>> q_product((1 - a*q**n)/(1 - c*q**n), n, q, 1)
    QPochhammer(a*q, q, n - 1)/QPochhammer(c*q, q, n - 1)
    >>> q_product(2*q**n, n, q)
    2**n*q**(n*(n - 1)/2)
    >>> q_product(1 + q**(n + 1) + q**(2*n + 2), n, q)
    QPochhammer(q**3, q**3, n)/QPochhammer(q, q, n)
    """
    N = Dummy('N')
    powers = _Powers(q, [(n, N)])
    r = cancel(powers.rational(to_expr(ratio)))
    if r.has(n) or r.is_rational_function(N) is not True:
        return None
    numerator, denominator = r.as_numer_denom()
    constant: Expr = ONE
    power = 0
    symbols: list[tuple[Expr, int, int]] = []
    for part, sign in ((numerator, 1), (denominator, -1)):
        c, items = factor_list(part)
        constant = constant*c**sign
        for f, multiplicity in items:
            if not isinstance(multiplicity, Integer):
                return None
            e = sign*multiplicity.p
            if not f.has(N):
                constant = constant*f**e
                continue
            found = _terms(f, N)
            if found is None:
                return None
            terms, _ = found
            if len(terms) == 1:
                i, ci = terms[0]
                power += e*i
                constant = constant*ci**e
            elif len(terms) == 2 and terms[0][0] == 0:
                (_, c0), (d, cd) = terms
                constant = constant*c0**e
                symbols.append((cancel(-cd/c0), d, e))
            else:
                geometric = _geometric(terms)
                if geometric is None:
                    return None
                # c0*(1 - (r*N**d)**m)/(1 - r*N**d) (known bugs, batch 30: the q-Dixon sum has the factor
                # 1 + q*q**n + q**2*q**(2*n))
                c0, r, d, m = geometric
                constant = constant*c0**e
                symbols.append((cancel(r**m), d*m, e))
                symbols.append((r, d, -e))
    length = n - start
    factors: list[Expr] = []
    constant = cancel(constant)
    if constant != ONE:
        factors.append(constant**length)
    if power:
        factors.append(q**(power*length*(n + start - 1)/2))
    for alpha, d, e in symbols:
        factors.append(qpochhammer(alpha*q**(d*start), q**d, length)**e)
    return powers.back(mul(*factors))


# ---------------------------------------------------------------------
# finite sums


def _sum_of_terms(f: Expr, k: Symbol, lo: Expr, hi: Expr) -> Optional[Expr]:
    """The sum of ``f`` from ``lo`` to ``hi`` term by term (a number of
    terms from 0 to 40), ``None`` where a term is undefined."""
    count = expand(hi - lo + 1)
    if not isinstance(count, Integer) or not 0 <= count.p <= 40:
        return None
    terms = [_expr(f.subs(k, lo + j)) for j in range(count.p)]
    if any(t.has(NaN, ComplexInfinity) for t in terms):
        return None
    return add(*terms)


def _linear_limit(hi: Expr, n: Symbol) -> Optional[tuple[int, int]]:
    """``(s, c)`` with ``hi == s*n + c``, ``s >= 1`` and ``c`` integers."""
    s = diff(hi, n)
    if not isinstance(s, Integer) or s.p < 1:
        return None
    c = expand(hi - s*n)
    if not isinstance(c, Integer):
        return None
    return s.p, c.p


#: the values of the parameters at the points where a finite closed form is checked: rationals (the first for
#: ``q``), and integers for the symbols in an exponent or in the index of a q-Pochhammer symbol
_RATIONALS: Final[list[list[Rational]]] = [
    [Rational(2, 7), Rational(5, 11), Rational(-7, 13), Rational(11, 17), Rational(13, 3), Rational(-17, 5)],
    [Rational(-3, 11), Rational(-3, 19), Rational(23, 9), Rational(-29, 11), Rational(7, 31), Rational(37, 13)],
    [Rational(5, 13), Rational(43, 7), Rational(-5, 47), Rational(53, 11), Rational(-59, 13), Rational(3, 61)]]
_INTEGERS: Final[list[list[int]]] = [[3, 5, 2, 4, 6, 7], [4, 2, 6, 3, 5, 8], [5, 7, 3, 6, 2, 9]]


def _sample_points(f: Expr, q: Symbol, symbols: list[Symbol]) -> list[dict[Basic, Basic]]:
    """Points of ``q`` and the ``symbols``: rationals, integers for the
    symbols in an exponent or in the index of a q-Pochhammer symbol of
    ``f``."""
    discrete: set[Symbol] = set()
    for p in f.atoms(Pow):
        if isinstance(p, Pow):
            discrete |= {s for s in p.exp.free_symbols if isinstance(s, Symbol)}
    for symbol in f.atoms(QPochhammer):
        if isinstance(symbol, QPochhammer):
            discrete |= {s for s in symbol.args[2].free_symbols if isinstance(s, Symbol)}
    points: list[dict[Basic, Basic]] = []
    for rationals, integers in zip(_RATIONALS, _INTEGERS):
        point: dict[Basic, Basic] = {q: rationals[0]}
        for i, s in enumerate(symbols):
            point[s] = Integer(integers[i % len(integers)]) if s in discrete else rationals[1 + i % (len(rationals) - 1)]
        points.append(point)
    return points


def _checked(f: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, q: Symbol, value: Expr, first: int) -> bool:
    """Whether ``value`` is the sum of ``f`` from ``lo`` to ``hi`` at the
    first :data:`_CHECKS` values of ``n`` from ``first``, exactly at two
    sample points of ``q`` and the other parameters where both sides are
    defined (:func:`_sample_points`; the cancellation of the rational
    functions of the parameters took minutes for the q-Chu-Vandermonde
    sum)."""
    parameters = sorted((s for s in (f.free_symbols | value.free_symbols) - {k, n, q} if isinstance(s, Symbol)),
                        key=lambda s: s.name)
    compared = 0
    for point in _sample_points(f, q, parameters):
        f_at, value_at = _evaluated(f, point), _evaluated(value, point)
        defined = True
        for v in range(first, first + _CHECKS):
            at: dict[Basic, Basic] = {n: Integer(v)}
            direct = _sum_of_terms(_evaluated(f_at, at), k, _evaluated(lo, at), _evaluated(hi, at))
            closed = _evaluated(value_at, at)
            if direct is None or closed.has(NaN, ComplexInfinity):
                # (a pole at the point: another one)
                defined = False
                break
            if not _is_zero(closed - direct, q):
                return False
        if defined:
            compared += 1
            if compared == 2:
                return True
    return False


def _first_value(lo: Expr, hi: Expr, n: Symbol) -> Optional[int]:
    """The least integer ``n`` at which the range ``lo <= k <= hi`` has
    one term or more, ``lo`` free of ``n``."""
    if not isinstance(lo, Integer):
        return None
    shape = _linear_limit(hi, n)
    if shape is None:
        return None
    s, c = shape
    # s*n + c >= lo
    return -((c - lo.p)//s)


def _limit_variable(lo: Expr, hi: Expr) -> Optional[Symbol]:
    """The symbol ``n`` of the upper limit ``s*n + c``, the lower one an
    integer."""
    if not isinstance(lo, Integer):
        return None
    candidates = [s for s in hi.free_symbols if isinstance(s, Symbol)]
    if len(candidates) != 1:
        return None
    n = candidates[0]
    return n if _linear_limit(hi, n) is not None else None


def _recurrence_variable(f: Expr, lo: Expr, hi: Expr) -> Optional[Symbol]:
    """The symbol ``n`` of the upper limit ``s*n + c`` (the lower one an
    integer) when the term has it, for the q-Zeilberger algorithm."""
    n = _limit_variable(lo, hi)
    return n if n is not None and n in f.free_symbols else None


def _gosper(f: Expr, k: Symbol, lo: Expr, hi: Expr, q: Symbol) -> Optional[Expr]:
    """The sum by the q-Gosper algorithm, checked at a few values of the
    upper limit when it has a symbol."""
    try:
        value = qgosper_sum(f, (k, lo, hi), q, special_values=False)
    except ValueError:
        return None
    if value is None:
        return None
    n = _limit_variable(lo, hi)
    first = None if n is None else _first_value(lo, hi, n)
    if n is None or first is None:
        return value
    return _verified(f, k, lo, hi, n, q, value, first, first)


def _verified(f: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, q: Symbol, value: Expr, first: int, start: int
              ) -> Optional[Expr]:
    """``value``, a closed form of the sum of ``f`` from ``lo`` to
    ``hi(n)`` for ``n >= start`` (``first`` the first ``n`` of a range not
    empty), written with fewer factors (:func:`_tidy`, after
    :func:`q_normal` too: the q-Gosper sum of ``q**k*qbinomial(k + 3, k,
    q)`` is a sum of q-Pochhammer symbols), the shortest form checked
    (:func:`_checked`) from ``start`` or one of the next two values of
    ``n`` (a certificate with a pole there: the sum of ``(-1)**k*
    qbinomial(n, k, q)*q**(k*(k - 1)/2)`` is 0 from ``n = 1``), with cases
    for the values of ``n`` before; ``None`` when no check passes."""
    candidates: list[Expr] = []
    for form in (_tidy(value, q), _tidy(_normal(value, q, n), q), value):
        if form not in candidates:
            candidates.append(form)
    # the shortest first
    candidates.sort(key=lambda e: len(str(e)))
    for candidate in candidates:
        for begin in range(start, start + 3):
            if _checked(f, k, lo, hi, n, q, candidate, begin):
                return _with_first_values(candidate, f, k, lo, hi, n, q, first, begin)
    return None


def _normal(value: Expr, q: Symbol, n: Symbol) -> Expr:
    """:func:`q_normal` of ``value``, ``value`` when it fails."""
    try:
        return q_normal(value, q, [n])
    except _Failures:
        return value


def _value_at(e: Expr, k: Symbol, point: Expr) -> Optional[Expr]:
    value = _evaluated(e, {k: point})
    return None if value.has(NaN, ComplexInfinity) else value


def _boundary_terms(F: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, coefficients: list[Expr], G: Expr
                    ) -> Optional[Expr]:
    """``sum_j a_j S(n + j)`` for ``S(n)`` the sum of ``F(n, k)`` from
    ``lo`` to ``hi(n)``, from the telescoping identity ``sum_j a_j F(n +
    j, k) = G(n, k + 1) - G(n, k)`` at ``lo <= k < hi(n)``: ``G(n, hi(n)) -
    G(n, lo) + sum_j a_j sum_{k=hi(n)}^{hi(n+j)} F(n + j, k)``, every term
    taken at a point where it is defined (``None`` otherwise)."""
    at_top = _value_at(G, k, hi)
    at_bottom = _value_at(G, k, lo)
    if at_top is None or at_bottom is None:
        return None
    total = at_top - at_bottom
    for j, a in enumerate(coefficients):
        shifted = _evaluated(F, {n: n + j})
        count = expand(_evaluated(hi, {n: n + j}) - hi)
        if not isinstance(count, Integer) or count.p < 0:
            return None
        for i in range(count.p + 1):
            term = _value_at(shifted, k, hi + i)
            if term is None:
                return None
            total = total + a*term
    return total


def _integer_zeros(e: Expr, n: Symbol, q: Symbol, lowest: int, highest: int) -> list[int]:
    """The integers ``lowest <= m <= highest`` at which the rational
    function ``e`` of ``q**n`` vanishes for every value of the
    parameters."""
    found: list[int] = []
    for m in range(lowest, highest + 1):
        value = _evaluated(e, {n: Integer(m)})
        if value.has(NaN, ComplexInfinity) or _is_zero(value, q):
            found.append(m)
    return found


# ---------------------------------------------------------------------
# the closed forms written with fewer symbols

#: a q-Pochhammer symbol ``(a; b)_L`` by its arguments
_Key = tuple[Expr, Expr, Expr]
#: a factor of a closed form with its multiplicity, in the numerator (``True``) or the denominator
_Factor = tuple[Expr, int, bool]


def _negative_power(a: Expr, q: Symbol) -> Optional[Expr]:
    """``M`` with ``a == q**(-M)``, ``M`` a positive integer or a sum of
    symbols with positive integer coefficients and an integer
    (``q**(-5)``, ``q**(-n)``, ``q**(-m - n)``)."""
    a = powsimp(a)
    if not isinstance(a, Pow) or a.base != q:
        return None
    M = expand(-a.exp)
    if isinstance(M, Integer):
        return M if M.p > 0 else None
    symbols = [s for s in M.free_symbols if isinstance(s, Symbol)]
    if not symbols or len(symbols) != len(M.free_symbols):
        return None
    if not all(isinstance(diff(M, s), Integer) and diff(M, s).is_positive is True for s in symbols):
        return None
    return M if isinstance(expand(M - add(*[diff(M, s)*s for s in symbols])), Integer) else None


def _reflected(symbols: dict[_Key, int], rest: list[Expr], q: Symbol) -> None:
    """``(q**(-M); q)_L`` as ``(-1)**L q**(L*(L - 1)/2 - M*L) (q; q)_M/(q;
    q)_{M - L}`` (the q-Chu-Vandermonde sum in the q-binomial coefficients
    is ``[m + n, N]``)."""
    for (a, b, L), e in list(symbols.items()):
        M = _negative_power(a, q) if b == q and e and L.free_symbols else None
        if M is None:
            continue
        del symbols[a, b, L]
        symbols[q, q, M] = symbols.get((q, q, M), 0) + e
        symbols[q, q, M - L] = symbols.get((q, q, M - L), 0) - e
        rest.append(((-1)**L*q**(L*(L - 1)/2 - M*L))**e)


def _duplicated(symbols: dict[_Key, int], q: Symbol) -> None:
    """``(-a; q)_L/(a; q)_L`` as ``(a**2; q**2)_L/(a; q)_L**2`` where it
    completes a pair ``(c; q**2)_L (c q; q**2)_L``, which is ``(c;
    q)_{2L}`` (``[2n, n]``, the sum of the squares of the q-binomial
    coefficients times ``q**(k**2)``), and the triples ``(c; q**3)_L (c q;
    q**3)_L (c q**2; q**3)_L`` as ``(c; q)_{3L}``."""
    square = q**2
    for (beta, b, L), e in list(symbols.items()):
        if b != q or e <= 0:
            continue
        alpha = cancel(-beta)
        if symbols.get((alpha, q, L), 0) >= 0:
            continue
        c = cancel(alpha**2)
        if not any(symbols.get((cancel(c*q**j), square, L), 0) > 0 for j in (1, -1)):
            continue
        symbols[beta, q, L] -= 1
        symbols[alpha, q, L] -= 1
        symbols[c, square, L] = symbols.get((c, square, L), 0) + 1
    # (c; q**m)_L (c q; q**m)_L ... (c q**(m - 1); q**m)_L is (c; q)_{m L} (m = 3: the q-Dixon sum, known bugs,
    # batch 30)
    for m in (2, 3):
        base = q**m
        for (c, b, L), e in list(symbols.items()):
            if b != base or e <= 0:
                continue
            members: list[_Key] = [(cancel(c*q**j), base, L) for j in range(m)]
            count = min(symbols.get(member, 0) for member in members)
            if count > 0:
                for member in members:
                    symbols[member] -= count
                symbols[c, q, m*L] = symbols.get((c, q, m*L), 0) + count


def _absorbed(symbols: dict[_Key, int], factors: list[_Factor], powers: _Powers) -> bool:
    """One factor ``1 - a b**L`` (or ``1 - a b**(L - 1)``) of ``factors``
    taken into a symbol ``(a; b)_L`` next to it: ``(a; b)_L (1 - a b**L) =
    (a; b)_{L + 1}``; whether one was."""
    for (a, b, L), e in list(symbols.items()):
        if not e:
            continue
        for j, grows in ((0, True), (-1, False)):
            candidate = cancel(powers.rational(1 - a*b**(L + j)))
            for position, (f, multiplicity, upper) in enumerate(factors):
                if multiplicity <= 0:
                    continue
                ratio = cancel(f/candidate)
                if not ratio.is_number or ratio == ZERO:
                    continue
                # in the numerator with a symbol in the numerator it lengthens it, in the denominator shortens it
                if (upper == (e > 0)) != grows:
                    continue
                step = 1 if grows else -1
                sign = 1 if e > 0 else -1
                symbols[a, b, L] -= sign
                symbols[a, b, L + step] = symbols.get((a, b, L + step), 0) + sign
                factors[position] = (f, multiplicity - 1, upper)
                factors.append((ratio, 1, upper))
                return True
    return False


def _tidy(value: Expr, q: Symbol) -> Expr:
    """``value``, a product of q-Pochhammer symbols and a rational
    function of the powers, written with fewer factors: the symbols with
    a first argument ``q**(-M)`` reflected, pairs of base ``q**2`` joined,
    the factors ``1 - a q**L`` taken into the symbols ``(a; q)_L`` next to
    them (``(1 - q**(n + 1))/(q; q)_{n + 1}`` is ``1/(q; q)_n``); ``value``
    when it is no such product. The caller checks the result."""
    try:
        return _tidied(value, q)
    except _Failures:
        return value


def _tidied(value: Expr, q: Symbol) -> Expr:
    symbols: dict[_Key, int] = {}
    rest: list[Expr] = []
    for f in Mul.make_args(value):
        base, e = (f.base, f.exp) if isinstance(f, Pow) else (f, ONE)
        if isinstance(base, QPochhammer) and isinstance(e, Integer):
            key = _arguments(base)
            symbols[key] = symbols.get(key, 0) + e.p
        else:
            rest.append(f)
    _reflected(symbols, rest, q)
    _duplicated(symbols, q)
    # (the lengths of the symbols are integers: (-q**m*q**n)**N*(-1)**N*q**(-N*(m + n)) is 1)
    integers = sorted({s for (_, _, L) in symbols for s in L.free_symbols if isinstance(s, Symbol)},
                      key=lambda s: s.name)
    powers = _Powers(q, [], normal=True)
    combined = powsimp(_expanded_powers(mul(*rest), integers))
    numerator, denominator = cancel(powers.rational(combined)).as_numer_denom()
    factors: list[_Factor] = []
    constant: Expr = ONE
    for part, upper in ((numerator, True), (denominator, False)):
        c, items = factor_list(part)
        constant = constant*(c if upper else 1/c)
        for f, multiplicity in items:
            if isinstance(multiplicity, Integer):
                factors.append((f, multiplicity.p, upper))
            else:
                constant = constant*(f**multiplicity if upper else f**(-multiplicity))
    for _ in range(40):
        if not _absorbed(symbols, factors, powers):
            break
    parts: list[Expr] = [constant]
    for g, count, above in factors:
        parts.append(g**(count if above else -count))
    for (a, b, L), exponent in symbols.items():
        if exponent:
            parts.append(qpochhammer(a, b, L)**exponent)
    return powers.back(mul(*parts))


def qzeilberger_sum(term: ExprLike, limits: Sequence[ExprLike], q: Symbol, n: Optional[Symbol] = None
                    ) -> Optional[Expr]:
    """A closed form of the definite sum ``sum_{k=lo}^{hi} term`` with
    ``lo`` an integer and ``hi = s*n + c`` (``s >= 1``, ``c`` an integer),
    from a recurrence of order one in ``n`` found by the q-Zeilberger
    algorithm, or ``None``. The boundary terms of the telescoping must
    cancel, the solution is the product of the ratio of the recurrence
    (:func:`q_product`) from the first ``n`` after the integer zeros of its
    leading coefficient, with the sum computed there; the closed form is
    checked against the sums of the terms at six values of ``n``, from the
    first at which the range is not empty (values of ``n`` below the start
    of the recurrence get cases ``Eq(n, m)`` of their own). Without cases
    for the parameters (``Sum.doit`` adds them).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.qhyper import qbinomial, qpochhammer
    >>> from sympy_extras.concrete.qsums import qzeilberger_sum
    >>> q, x, b, c = symbols('q x b c')
    >>> k, n = symbols('k n', integer=True)
    >>> qzeilberger_sum(qbinomial(n, k, q)*q**(k*(k - 1)/2)*x**k, (k, 0, n), q)   # the q-binomial theorem
    QPochhammer(-x, q, n)
    >>> qzeilberger_sum(qbinomial(n, k, q)**2*q**(k**2), (k, 0, n), q)
    QPochhammer(q, q, 2*n)/QPochhammer(q, q, n)**2
    >>> t = qpochhammer(q**(-n), q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*q**k
    >>> qzeilberger_sum(t, (k, 0, n), q)   # q-Chu-Vandermonde
    b**n*QPochhammer(c/b, q, n)/QPochhammer(c, q, n)
    """
    if len(limits) != 3:
        raise ValueError("the limits of a sum are (k, lo, hi), not %s" % (limits,))
    k, lo_, hi_ = limits
    if not isinstance(k, Symbol):
        raise ValueError("the index of a sum is a symbol, not %s" % (k,))
    lo, hi, F = to_expr(lo_), to_expr(hi_), to_expr(term)
    if n is None:
        n = _recurrence_variable(F, lo, hi)
        if n is None:
            return None
    first = _first_value(lo, hi, n)
    if first is None:
        return None
    try:
        Z = qzeilberger(F, n, k, q, max_order=1)
    except ValueError:
        return None
    if Z is None:
        return None
    coefficients = list(Z.coefficients)
    while len(coefficients) > 1 and coefficients[-1] == ZERO:
        coefficients.pop()
    rhs = _boundary_terms(F, k, lo, hi, n, coefficients, Z.certificate*F)
    if rhs is None:
        return None
    value: Optional[Expr] = None
    start = first
    if len(coefficients) == 1:
        # an antidifference: a_0 S(n) = G(n, hi + 1) - G(n, lo)
        value = q_normal(rhs/coefficients[0], q, [n])
    else:
        if not _is_zero(rhs, q, [n]):
            return None
        a0, a1 = coefficients
        zeros = _integer_zeros(a1, n, q, first, first + 30)
        start = zeros[-1] + 1 if zeros else first
        at: dict[Basic, Basic] = {n: Integer(start)}
        initial = _sum_of_terms(_evaluated(F, at), k, lo, _evaluated(hi, at))
        product = q_product(-a0/a1, n, q, start)
        if initial is None or product is None:
            return None
        value = initial*product if initial != ONE else product
    return _verified(F, k, lo, hi, n, q, value, first, start)


def _with_first_values(value: Expr, F: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, q: Symbol, first: int,
                       start: int) -> Expr:
    """``value``, the sum for ``n >= start``, with a case ``Eq(n, m)`` for
    each ``first <= m < start`` at which it is not the sum."""
    if start <= first:
        return value
    from sympy_extras.core.relational import eq
    from sympy_extras.functions.elementary.piecewise import piecewise
    cases: list[tuple[Expr, Boolean]] = []
    for m in range(first, start):
        at: dict[Basic, Basic] = {n: Integer(m)}
        direct = _sum_of_terms(_evaluated(F, at), k, lo, _evaluated(hi, at))
        if direct is None:
            continue
        closed = _evaluated(value, at)
        if closed.has(NaN, ComplexInfinity) or not _is_zero(closed - direct, q):
            cases.append((direct, eq(n, Integer(m))))
    return piecewise(*cases, (value, true)) if cases else value


# ---------------------------------------------------------------------
# infinite sums


class _BasicSeries:
    """A series ``t0 * sum_{k>=0} prod (alpha; q)_k/prod (beta; q)_k
    ((q; q)_k)^(-1) C**k q**(s*k*(k-1)/2)``: the numerator parameters
    ``tops``, the denominator ones ``bottoms`` (``q`` of ``(q; q)_k`` left
    out)."""

    def __init__(self, constant: Expr, power: int, tops: list[Expr], bottoms: list[Expr], q: Symbol) -> None:
        self.constant: Final[Expr] = constant
        self.power: Final[int] = power
        self.tops: Final[list[Expr]] = tops
        self.bottoms: Final[list[Expr]] = bottoms
        self.q: Final[Symbol] = q


def _basic_series(ratio: Expr, Q: Dummy, q: Symbol) -> Optional[_BasicSeries]:
    """The series of the ratio ``t(k+1)/t(k)``, a rational function of
    ``Q = q**k`` whose factors are linear in ``Q`` or powers of it."""
    numerator, denominator = cancel(ratio).as_numer_denom()
    constant: Expr = ONE
    power = 0
    tops: list[Expr] = []
    bottoms: list[Expr] = []
    for part, sign in ((numerator, 1), (denominator, -1)):
        c, items = factor_list(part)
        constant = constant*c**sign
        for f, multiplicity in items:
            if not isinstance(multiplicity, Integer):
                return None
            e = multiplicity.p
            if not f.has(Q):
                constant = constant*f**(sign*e)
                continue
            found = _terms(f, Q)
            if found is None:
                return None
            terms, _ = found
            if len(terms) == 1 and terms[0][0] == 1:
                power += sign*e
                constant = constant*terms[0][1]**(sign*e)
            elif len(terms) == 2 and terms[0][0] == 0 and terms[1][0] == 1:
                (_, c0), (_, c1) = terms
                constant = constant*c0**(sign*e)
                (tops if sign > 0 else bottoms).extend([cancel(-c1/c0)]*e)
            else:
                return None
    if q in bottoms:
        bottoms.remove(q)
    else:
        tops.append(q)
    return _BasicSeries(cancel(constant), power, tops, bottoms, q)


def _abs_lt_one(e: Expr) -> Boolean:
    return lt(Abs(e), ONE)


def _qp(a: Expr, q: Expr) -> Expr:
    return qpochhammer(a, q, oo)


#: a summation theorem: the series to its value and the condition of convergence
_Theorem = Callable[[_BasicSeries], Optional[tuple[Expr, Boolean]]]


def _q_binomial_theorem(s: _BasicSeries) -> Optional[tuple[Expr, Boolean]]:
    """``1phi0(a; -; q, z) = (a z; q)_oo/(z; q)_oo`` for ``|q| < 1, |z| <
    1`` (Euler's first identity at ``a = 0``)."""
    if s.power != 0 or s.bottoms or len(s.tops) > 1:
        return None
    a = s.tops[0] if s.tops else ZERO
    z, q = s.constant, s.q
    return _qp(a*z, q)/_qp(z, q), and_(_abs_lt_one(q), _abs_lt_one(z))


def _euler_second(s: _BasicSeries) -> Optional[tuple[Expr, Boolean]]:
    """``sum q**(k*(k-1)/2) z**k/(q; q)_k = (-z; q)_oo`` for ``|q| < 1``."""
    if s.power != 1 or s.bottoms or s.tops:
        return None
    return _qp(-s.constant, s.q), _abs_lt_one(s.q)


def _q_gauss(s: _BasicSeries) -> Optional[tuple[Expr, Boolean]]:
    """``2phi1(a, b; c; q, c/(a b)) = (c/a, c/b; q)_oo/(c, c/(a b);
    q)_oo`` for ``|q| < 1, |c/(a b)| < 1`` (Heine)."""
    if s.power != 0 or len(s.tops) != 2 or len(s.bottoms) != 1:
        return None
    (a, b), (c,), z, q = s.tops, s.bottoms, s.constant, s.q
    if a == ZERO or b == ZERO or cancel(z - c/(a*b)) != ZERO:
        return None
    return _qp(c/a, q)*_qp(c/b, q)/(_qp(c, q)*_qp(z, q)), and_(_abs_lt_one(q), _abs_lt_one(z))


def _q_kummer(s: _BasicSeries) -> Optional[tuple[Expr, Boolean]]:
    """``2phi1(a, b; a q/b; q, -q/b) = (-q; q)_oo (a q, a q**2/b**2;
    q**2)_oo/(a q/b, -q/b; q)_oo`` for ``|q| < 1, |q/b| < 1``
    (Bailey–Daum)."""
    if s.power != 0 or len(s.tops) != 2 or len(s.bottoms) != 1:
        return None
    (c,), z, q = s.bottoms, s.constant, s.q
    for a, b in (tuple(s.tops), tuple(reversed(s.tops))):
        if b == ZERO or cancel(c - a*q/b) != ZERO or cancel(z + q/b) != ZERO:
            continue
        value = _qp(-q, q)*_qp(a*q, q**2)*_qp(a*q**2/b**2, q**2)/(_qp(a*q/b, q)*_qp(-q/b, q))
        return value, and_(_abs_lt_one(q), _abs_lt_one(q/b))
    return None


def _one_phi_one(s: _BasicSeries) -> Optional[tuple[Expr, Boolean]]:
    """``1phi1(a; c; q, c/a) = (c/a; q)_oo/(c; q)_oo`` for ``|q| < 1``:
    ``sum (a; q)_k/((q; q)_k (c; q)_k) (-1)**k q**(k*(k-1)/2) (c/a)**k``."""
    if s.power != 1 or len(s.tops) != 1 or len(s.bottoms) != 1:
        return None
    (a,), (c,), q = s.tops, s.bottoms, s.q
    if a == ZERO or cancel(s.constant + c/a) != ZERO:
        return None
    return _qp(c/a, q)/_qp(c, q), _abs_lt_one(q)


def _rogers_ramanujan(s: _BasicSeries) -> Optional[tuple[Expr, Boolean]]:
    """``sum q**(k**2)/(q; q)_k = 1/((q; q**5)_oo (q**4; q**5)_oo)`` and
    ``sum q**(k**2 + k)/(q; q)_k = 1/((q**2; q**5)_oo (q**3; q**5)_oo)``
    for ``|q| < 1``."""
    if s.power != 2 or s.tops or s.bottoms:
        return None
    q = s.q
    for z, (u, v) in ((q, (1, 4)), (q**2, (2, 3))):
        if cancel(s.constant - z) == ZERO:
            return 1/(_qp(q**u, q**5)*_qp(q**v, q**5)), _abs_lt_one(q)
    return None


#: the summation theorems tried, in this order
_THEOREMS: Final[list[_Theorem]] = [_q_binomial_theorem, _euler_second, _q_gauss, _q_kummer, _one_phi_one,
                                    _rogers_ramanujan]


def _closed_infinite(t: Expr, k: Symbol, lo: Integer, q: Symbol) -> Optional[tuple[Expr, Boolean, Expr]]:
    """The sum of ``t`` from ``lo`` to ``oo`` by the summation theorems,
    with its condition (unchecked) and the limit of the ratio of the
    terms as ``k`` grows (for ``|q| < 1``)."""
    Q = Dummy('Q')
    powers = _Powers(q, [(k, Q)])
    ratio = _k_ratio(t, k, powers)
    if ratio is None:
        return None
    first = _value_at(t, k, lo)
    if first is None or first == ZERO:
        return None
    # the ratio of t(k + lo)
    series = _basic_series(_evaluated(ratio, {Q: Q*q**lo.p}), Q, q)
    if series is None:
        return None
    rate = powers.back(series.constant) if series.power == 0 else ZERO
    for theorem in _THEOREMS:
        found = theorem(series)
        if found is not None:
            value, condition = found
            return powers.back(first*value), _evaluated_condition(condition, powers), rate
    return None


def _evaluated_condition(condition: Boolean, powers: _Powers) -> Boolean:
    rule: dict[Basic, Basic] = {V: powers.q**s for s, V in powers.symbols.items()}
    found = condition._xreplace_evaluated(rule)
    assert isinstance(found, Boolean)
    return found


#: the values of ``q`` and of the other parameters at which an infinite sum is checked: each parameter takes them
#: in turn, the next parameter five places further on (``|c/(a*b)| < 1`` of the q-Gauss sum holds at some of the
#: points, ``|z| < 1`` at others)
_Q_SAMPLE: Final[Rational] = Rational(3, 10)
_SAMPLES: Final[list[Rational]] = [Rational(1, 3), Rational(-2, 7), Rational(5, 2), Rational(3, 11), Rational(-7, 3),
                                   Rational(2, 9), Rational(4), Rational(-1, 5), Rational(11, 5), Rational(4, 13),
                                   Rational(-13, 4), Rational(5, 19)]


def _numerically_checked(t: Expr, k: Symbol, lo: Integer, q: Symbol, value: Expr, condition: Boolean, rate: Expr
                         ) -> bool:
    """Whether ``value`` agrees with the partial sums of ``t`` at a sample
    point of the parameters where ``condition`` holds and the terms
    decrease fast (the limit ``rate`` of their ratio at most ``1/2`` in
    absolute value): the first such point of :data:`_SAMPLES`, ``q`` at
    ``3/10``; false when there is none or the sums disagree there."""
    parameters = sorted((s for s in t.free_symbols if isinstance(s, Symbol) and s not in (k, q)),
                        key=lambda s: s.name)
    for trial in range(len(_SAMPLES)):
        point: dict[Basic, Basic] = {q: _Q_SAMPLE}
        for index, s in enumerate(parameters):
            point[s] = _SAMPLES[(trial + 5*index) % len(_SAMPLES)]
        if not isinstance(condition._xreplace_evaluated(point), BooleanTrue):
            continue
        speed = numeric_value(_evaluated(rate, point), 60)
        expected = numeric_value(_evaluated(value, point), 120)
        if speed is None or abs(speed) > mpmath.mpf(1)/2 or expected is None:
            continue
        term_at = _evaluated(t, point)
        numbers: list[mpmath.mpc] = []
        small = 0
        for j in range(lo.p, lo.p + 400):
            number = numeric_value(_evaluated(term_at, {k: Integer(j)}), 120)
            if number is None:
                break
            numbers.append(number)
            small = small + 1 if abs(number) < mpmath.mpf(10)**-40 else 0
            if small >= 3:
                break
        if small < 3:
            # (a pole among the terms, or a slow convergence: another point)
            continue
        with working_precision(120):
            total = mpmath.fsum(numbers)
            return bool(abs(total - expected) <= mpmath.mpf(10)**-25*max(1, abs(expected)))
    return False


def q_infinite_sum(term: ExprLike, limits: Sequence[ExprLike], q: Symbol) -> Optional[Expr]:
    """The sum ``sum_{k=lo}^{oo} term`` (``lo`` an integer) of a
    q-hypergeometric term by the summation theorems of basic
    hypergeometric series (see the module), as ``Piecewise((value,
    condition), (Sum(...), True))``, the condition that of the convergence
    of the series which the theorem needs; ``None`` when no theorem
    applies. The value is checked against the partial sums at a sample
    point where the condition holds.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.concrete.qhyper import qpochhammer
    >>> from sympy_extras.concrete.qsums import q_infinite_sum
    >>> q, a, z = symbols('q a z')
    >>> k = symbols('k', integer=True)
    >>> q_infinite_sum(qpochhammer(a, q, k)/qpochhammer(q, q, k)*z**k, (k, 0, oo), q)
    Piecewise((QPochhammer(a*z, q, oo)/QPochhammer(z, q, oo), (Abs(q) < 1) & (Abs(z) < 1)), (Sum(z**k*QPochhammer(a, q, k)/QPochhammer(q, q, k), (k, 0, oo)), True))
    >>> q_infinite_sum(q**(k*(k - 1)/2)*z**k/qpochhammer(q, q, k), (k, 0, oo), q)
    Piecewise((QPochhammer(-z, q, oo), Abs(q) < 1), (Sum(q**(k*(k - 1)/2)*z**k/QPochhammer(q, q, k), (k, 0, oo)), True))
    """
    from sympy_extras.functions.elementary.piecewise import piecewise
    if len(limits) != 3:
        raise ValueError("the limits of a sum are (k, lo, hi), not %s" % (limits,))
    k, lo_, hi_ = limits
    if not isinstance(k, Symbol):
        raise ValueError("the index of a sum is a symbol, not %s" % (k,))
    lo, hi, t = to_expr(lo_), to_expr(hi_), to_expr(term)
    if not isinstance(lo, Integer) or not isinstance(hi, Infinity):
        return None
    found = _closed_infinite(t, k, lo, q)
    if found is None and lo.p > 0:
        # from 0, less the first terms
        below = _sum_of_terms(t, k, ZERO, Integer(lo.p - 1))
        whole = _closed_infinite(t, k, ZERO, q) if below is not None else None
        if whole is not None and below is not None:
            found = whole[0] - below, whole[1], whole[2]
    if found is None:
        return None
    value, condition, rate = found
    if not _numerically_checked(t, k, lo, q, value, condition, rate):
        return None
    return piecewise((value, condition), (Sum(t, (k, lo, hi)), true))


# ---------------------------------------------------------------------
# the method of eval_sum


def _q_sum(f: Expr, k: Symbol, a: Expr, b: Expr, q: Symbol) -> Optional[Expr]:
    if isinstance(b, Infinity):
        return q_infinite_sum(f, (k, a, b), q) if isinstance(a, Integer) else None
    if a.has(Infinity, NegativeInfinity) or b.has(Infinity, NegativeInfinity):
        return None
    value = _gosper(f, k, a, b, q)
    if value is not None:
        return value
    if not isinstance(a, Integer):
        # (the sum from -n to n from 0 to 2*n)
        f, a, b = _evaluated(f, {k: k + a}), ZERO, expand(b - a)
    n = _recurrence_variable(f, a, b)
    if n is None:
        return None
    value = qzeilberger_sum(f, (k, a, b), q, n)
    if value is not None:
        return value
    return _symmetrized_sum(f, k, a, b, q, n)


def _symmetrized_sum(f: Expr, k: Symbol, lo: Expr, hi: Expr, q: Symbol, n: Symbol) -> Optional[Expr]:
    """The sum of ``f`` from ``lo`` to ``hi`` as that of ``F = (f(k) +
    f(lo + hi - k))/2`` (Paule's creative symmetrizing), a q-hypergeometric
    term when ``f(lo + hi - k)/f(k)`` is a rational function of ``q**k``,
    by :func:`qzeilberger_sum`; the closed form is checked against the
    sums of ``f`` itself. ``None`` when ``f`` is symmetric already, the
    ratio is no rational function or no closed form is found (known bugs,
    batch 30: the q-Dixon sum ``sum_k (-1)**k*q**(k*(3*k + 1)/2)*[2n, n +
    k]**3`` had none; its symmetrized term has a recurrence of order 1)."""
    Q, N = Dummy('Q'), Dummy('N')
    powers = _Powers(q, [(k, Q), (n, N)])
    try:
        ratio = _ratio_in_Q(_evaluated(f, {k: lo + hi - k}), f, k, powers)
    except _Failures:
        return None
    if ratio is None or ratio == ONE:
        return None
    F = f*(ONE + powers.back(ratio))/2
    value = qzeilberger_sum(F, (k, lo, hi), q, n)
    first = _first_value(lo, hi, n)
    if value is None or first is None or not _checked(f, k, lo, hi, n, q, value, first):
        return None
    return value


def q_sum(f: Expr, k: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """The sum of ``f`` from ``a`` to ``b`` when ``f`` is q-hypergeometric
    in ``k`` (the method of :mod:`~sympy_extras.concrete._sum_methods`):
    see the module; ``None`` when the term has no base ``q``
    (:func:`q_bases`), is not q-hypergeometric, or no closed form is
    found (within :data:`_SECONDS` for each base).

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> from sympy_extras.concrete.qhyper import qbinomial, qpochhammer
    >>> q, x, z = symbols('q x z')
    >>> k = symbols('k', integer=True)
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> Sum(q**(k*(k - 1)/2)*qbinomial(n, k, q)*x**k, (k, 0, n)).doit()
    QPochhammer(-x, q, n)
    >>> Sum(qbinomial(n, k, q)**2*q**(k**2), (k, 0, n)).doit()
    QPochhammer(q, q, 2*n)/QPochhammer(q, q, n)**2
    >>> Sum(z**k/qpochhammer(q, q, k), (k, 0, oo)).doit()
    Piecewise((1/QPochhammer(z, q, oo), (Abs(q) < 1) & (Abs(z) < 1)), (Sum(z**k/QPochhammer(q, q, k), (k, 0, oo)), True))
    """
    # (a base in the limits is no constant base: Sum(q**(k**2), (k, 0, q)))
    bases = [q for q in q_bases(f, k) if not (a.has(q) or b.has(q))]
    for q in bases:
        def method(q: Symbol = q) -> Optional[Expr]:
            return _q_sum(f, k, a, b, q)
        value = attempt(method, _SECONDS, native=True)
        if value is not None:
            return value
    return None
