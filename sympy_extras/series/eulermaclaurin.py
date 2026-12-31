r"""Asymptotic expansions of sums and products by the Euler–Maclaurin
formula, with the constant: :func:`sum_expansion`, :func:`product_expansion`.

For `f(k) = k^{-s}\log^m k` the Euler–Maclaurin formula gives, for every
complex `s \ne 1` [DLMF]_ 25.11.43, 2.10.1, [deBruijn]_ 3.6,

.. math::

    \sum_{k=1}^{N} k^{-s} = \zeta(s) + \frac{N^{1-s}}{1-s} + \frac{N^{-s}}{2}
        + \sum_{j=1}^{p} \frac{B_{2j}}{(2j)!}\,(-s)(-s-1)\cdots(-s-2j+2)\,N^{-s-2j+1}
        + O(N^{-s-2p-1}),

uniformly in `s` on compact sets, so that the `m`-th derivative in `s` is
the expansion of `\sum k^{-s}\log^m k` (times `(-1)^m`), with the constant
`(-1)^m\zeta^{(m)}(s)`. At `s = 1` the pole of `\zeta` cancels that of
`N^{1-s}/(1-s)`: `\zeta(s) = 1/(s-1) + \sum_m (-1)^m\gamma_m (s-1)^m/m!`
(the Stieltjes constants, [DLMF]_ 25.2.4) gives `\log^{m+1}N/(m+1)` and
the constant `\gamma_m` (`\sum 1/k = \log N + \gamma + \dots`).

A summand `f` free of `N` is expanded at `k = \infty` (the series of the
core) into monomials `c\,k^{-s}\log^m k` and a remainder `O(k^{-\sigma})`,
`\sigma > 1`. With `D` the monomials of `\operatorname{Re} s \le 1` (the
divergent part) and `g = f - D`, summable,

.. math::

    \sum_{k=a}^{N} f(k) = \sum_{k=a}^{\infty} g(k)
        + \sum_{D} c\Big(K_{s,m} - \sum_{k=1}^{a-1} k^{-s}\log^m k\Big)
        + \sum_{\text{all}} c\,N_{s,m}(N) + O(N^{1-\sigma}),

`K_{s,m}` the constant and `N_{s,m}(N)` the terms in `N` of the formula
above: the tail `\sum_{k>N} k^{-s}\log^m k` of a convergent monomial is
`-N_{s,m}(N)`. The infinite sum of `g` is given in closed form when the
summation finds one, else unevaluated. The constants of the derivatives
of `\zeta` are written in closed form at `0` and at the negative even
integers (`\zeta'(0) = -\log(2\pi)/2`, `\zeta'(-2j) = (-1)^j (2j)!
\zeta(2j+1)/(2(2\pi)^{2j})`, [DLMF]_ 25.6.11, 25.6.15), else as
``Subs(Derivative(zeta(s), s), s, -1)`` (`-\zeta'(-1) + 1/12` is the
logarithm of Glaisher's constant).

A product of positive factors is the exponential of the sum of their
logarithms: ``Product(k**k, (k, 1, N))`` is `A\,N^{N^2/2 + N/2 + 1/12}
e^{-N^2/4}(1 + 1/(720N^2) + \dots)`.

Examples
========

>>> from sympy_extras.core import Symbol, sqrt
>>> from sympy_extras.functions import log
>>> from sympy_extras.series.eulermaclaurin import sum_expansion
>>> k, N = Symbol('k', integer=True, positive=True), Symbol('N')
>>> sum_expansion(1/k, k, 1, N, 4).as_expr()
-1/(12*N**2) + 1/(2*N) + EulerGamma + log(N) + O(N**(-4), (N, oo))
>>> sum_expansion(log(k), k, 1, N, 2).as_expr()
1/(12*N) + log(2*pi)/2 + log(N)/2 - N + N*log(N) + O(N**(-2), (N, oo))
>>> sum_expansion(1/sqrt(k), k, 1, N, 1).as_expr()
1/(2*sqrt(N)) + zeta(1/2) + 2*sqrt(N) + O(1/N, (N, oo))

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 2.10 (sums and
   sequences), 25.2, 25.6, 25.11 (the Riemann and Hurwitz zeta functions).
.. [deBruijn] N. G. de Bruijn, Asymptotic Methods in Analysis, North-Holland,
   1958, chapter 3 (the Euler–Maclaurin sum formula).
.. [FS] P. Flajolet, R. Sedgewick, Analytic Combinatorics, Cambridge
   University Press, 2009, appendix B.
"""
from __future__ import annotations

from math import comb, factorial as int_factorial
from typing import Final, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.cache import register_clearable
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import EulerGamma, Infinity, Integer, Rational, number_from_fraction, oo, pi
from sympy_extras.core.order import Order, order
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log, exp, log
from sympy_extras.functions.special.zeta_functions import bernoulli_number, stieltjes, zeta
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

__all__ = ['Monomial', 'SumExpansion', 'ProductExpansion', 'sum_expansion', 'product_expansion',
           'expansion_at_infinity', 'infinite_sum']

ZERO: Final[Expr] = Integer(0)
ONE: Final[Expr] = Integer(1)

#: the series of the summand is asked to this many more orders when its remainder is too large
_MAX_EXTRA_ORDERS: Final[int] = 6


def _series(e: Expr, x: Symbol, x0: Expr, count: int) -> Optional[Expr]:
    """``e.series(x, x0, count)`` within the time limit, ``None`` when it
    is not found (a time out, or an expansion the core refuses: ``sin(k)``
    at ``k = oo``)."""
    from sympy_extras.core.coreerrors import PoleError
    try:
        return attempt(lambda: e.series(x, x0, count), settings.timeout, native=True)
    except (PoleError, NotImplementedError, ValueError, ZeroDivisionError):
        return None


def _budget() -> Optional[float]:
    """A third of the time limit of the settings (for the summations of the
    constant)."""
    return None if settings.timeout is None else settings.timeout/3


class Monomial:
    """``coefficient*N**exponent*log(N)**logs``."""

    def __init__(self, coefficient: Expr, exponent: Expr, logs: int) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.exponent: Final[Expr] = exponent
        self.logs: Final[int] = logs

    def as_expr(self, N: Expr) -> Expr:
        return self.coefficient*N**self.exponent*log(N)**self.logs

    def __repr__(self) -> str:
        return 'Monomial(%s, %s, %d)' % (self.coefficient, self.exponent, self.logs)


def _scale(exponent: Expr, logs: int) -> tuple[Expr, int]:
    return (exponent, logs)


def _larger_scale(a: tuple[Expr, int], b: tuple[Expr, int]) -> bool:
    """Whether ``N**a[0]*log(N)**a[1]`` grows faster than the other."""
    difference = a[0] - b[0]
    if difference.is_zero is True:
        return a[1] > b[1]
    return difference.is_extended_positive is True


class SumExpansion:
    """``constant + sum(terms) + O(N**error_exponent*log(N)**error_logs)`` at
    ``N = oo``; ``terms`` the monomials in ``N`` (decreasing), ``exact``
    whether there is no remainder (a polynomial summand), ``convergent``
    whether the series converges (its sum is then the constant)."""

    def __init__(self, N: Expr, constant: Expr, terms: list[Monomial], error_exponent: Expr, error_logs: int,
                 exact: bool = False, convergent: bool = False) -> None:
        self.N: Final[Expr] = N
        self.constant: Final[Expr] = constant
        self.terms: Final[list[Monomial]] = terms
        self.error_exponent: Final[Expr] = error_exponent
        self.error_logs: Final[int] = error_logs
        self.exact: Final[bool] = exact
        self.convergent: Final[bool] = convergent

    def truncated(self) -> Expr:
        """The expansion without its remainder."""
        return add(self.constant, *[t.as_expr(self.N) for t in self.terms])

    def bound(self) -> Expr:
        """``N**error_exponent*log(N)**error_logs``: the remainder is a
        bounded multiple of it."""
        return self.N**self.error_exponent*log(self.N)**self.error_logs

    def as_expr(self) -> Expr:
        """The expansion with its order term (none when it is exact)."""
        main = self.truncated()
        if self.exact:
            return main
        point = self.N
        if isinstance(point, Symbol):
            return add(main, order(self.bound(), (point, oo)))
        return add(main, Order(self.bound()))

    def __repr__(self) -> str:
        return 'SumExpansion(%s)' % (self.as_expr(),)


class _Expansion:
    """The monomials ``c*k**e*log(k)**m`` of a function at ``k = oo`` and
    the order of its remainder ``O(k**(-sigma)*log(k)**mu)`` (``sigma``
    ``None`` when the expansion is exact)."""

    def __init__(self, monomials: dict[tuple[Expr, int], Expr], sigma: Optional[Expr], mu: int) -> None:
        self.monomials: Final[dict[tuple[Expr, int], Expr]] = monomials
        self.sigma: Final[Optional[Expr]] = sigma
        self.mu: Final[int] = mu


def _monomial(term: Expr, k: Symbol) -> Optional[tuple[Expr, Expr, int]]:
    """``(c, e, m)`` with ``term = c*k**e*log(k)**m``, ``None`` when the
    term is not of this form."""
    coefficient: list[Expr] = []
    exponent: Expr = ZERO
    logs = 0
    for factor in Mul.make_args(term):
        if not factor.has(k):
            coefficient.append(factor)
        elif factor == k:
            exponent = exponent + 1
        elif isinstance(factor, Pow) and factor.base == k and not factor.exp.has(k):
            exponent = exponent + factor.exp
        elif isinstance(factor, Log) and factor.args[0] == k:
            logs += 1
        elif isinstance(factor, Pow) and isinstance(factor.base, Log) and factor.base.args[0] == k \
                and isinstance(factor.exp, Integer) and factor.exp.p > 0:
            logs += factor.exp.p
        else:
            return None
    if exponent.is_comparable is not True:
        return None
    return (mul(*coefficient), exponent, logs)


def _logs_of_reciprocals(e: Expr, k: Symbol) -> Expr:
    """``e`` with ``log(1/k)`` written ``-log(k)`` (the series of the core
    at infinity writes them so)."""
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Log):
        if isinstance(node, Log) and node.args[0] == 1/k:
            rules[node] = -log(k)
    return as_expr(e.subs(rules)) if rules else e


def expansion_at_infinity(f: Expr, k: Symbol, sigma: int) -> Optional[_Expansion]:
    """The monomials of ``f`` at ``k = oo`` with a remainder of order at
    most ``k**(-sigma)`` (times a power of ``log(k)``), ``None`` when the
    series of the core is not found or has terms of another form
    (exponentials, ``log(log(k))``, a negative power of ``log(k)``)."""
    for extra in range(_MAX_EXTRA_ORDERS):
        count = sigma + 1 + extra
        found = _series(f, k, oo, count)
        if found is None:
            return None
        s = _logs_of_reciprocals(found, k)
        orders = [term for term in Add.make_args(s) if isinstance(term, Order)]
        main = add(*[term for term in Add.make_args(s) if not isinstance(term, Order)])
        monomials: dict[tuple[Expr, int], Expr] = {}
        for term in Add.make_args(main.expand()):
            if not term.has(k):
                key: tuple[Expr, int] = (ZERO, 0)
                monomials[key] = monomials.get(key, ZERO) + term
                continue
            parts = _monomial(term, k)
            if parts is None:
                return None
            c, e, m = parts
            monomials[(e, m)] = monomials.get((e, m), ZERO) + c
        monomials = {key: c for key, c in monomials.items() if c != 0}
        if not orders:
            return _Expansion(monomials, None, 0)
        if len(orders) != 1:
            return None
        o = orders[0]
        if not isinstance(o, Order):
            return None
        bound = _monomial(_logs_of_reciprocals(o.expr, k), k)
        if bound is None:
            return None
        _, e_o, m_o = bound
        if (-e_o - sigma).is_extended_nonnegative is True:
            return _Expansion(monomials, -e_o, m_o)
    return None


def _zeta_derivative_constant(s: Expr, m: int) -> Expr:
    """``(-1)**m`` times the ``m``-th derivative of ``zeta`` at ``s``
    (``s != 1``), in closed form at ``0`` and the negative even integers
    for ``m = 1``."""
    if m == 0:
        return zeta(s)
    if m == 1 and isinstance(s, Integer) and s.p <= 0 and s.p % 2 == 0:
        if s.p == 0:
            return log(2*pi)/2
        j = -s.p//2
        # zeta'(-2j) = (-1)**j*(2j)!*zeta(2j + 1)/(2*(2*pi)**(2j)) [DLMF 25.6.11]
        return -Integer((-1)**j*int_factorial(2*j))*zeta(2*j + 1)/(2*(2*pi)**(2*j))
    z = Symbol('s')
    return Integer((-1)**m)*as_expr(zeta(z).diff(z, m).subs(z, s))


def _regularized_constant(s: Expr, m: int) -> Expr:
    """The constant ``K`` of ``sum(k**(-s)*log(k)**m, (k, 1, N))``."""
    if s == 1:
        return EulerGamma if m == 0 else stieltjes(m)
    return _zeta_derivative_constant(s, m)


def _falling(z: Expr, count: int) -> Expr:
    """``(-z)*(-z - 1)*...*(-z - count + 1)``."""
    return mul(*[(-z - t) for t in range(count)])


def _monomial_terms(s: Expr, m: int, below: Expr) -> tuple[list[Monomial], tuple[Expr, int]]:
    """The terms ``N_{s,m}(N)`` of ``sum(k**(-s)*log(k)**m, (k, 1, N))`` with
    an exponent above ``below``, and the scale of the first one left out
    (its remainder)."""
    terms: list[Monomial] = []
    sign = Integer((-1)**m)
    if s == 1:
        terms.append(Monomial(Rational(1, m + 1), ZERO, m + 1))
    else:
        for i in range(m + 1):
            # the i-th derivative of 1/(1 - z) and the (m - i)-th of N**(1 - z)
            c = sign*comb(m, i)*int_factorial(i)/(1 - s)**(i + 1)*Integer((-1)**(m - i))
            terms.append(Monomial(c, 1 - s, m - i))
    terms.append(Monomial(Rational(1, 2), -s, m))
    z = Dummy('z')
    j = 1
    while True:
        exponent = -s - 2*j + 1
        if not (exponent - below).is_extended_positive is True:
            return (terms, (exponent, m))
        p = _falling(z, 2*j - 1)
        b = number_from_fraction(bernoulli_number(2*j))/int_factorial(2*j)
        for i in range(m + 1):
            derivative = as_expr(p.diff(z, i).subs(z, s)) if i else as_expr(p.subs(z, s))
            c = (sign*b*comb(m, i)*derivative*Integer((-1)**(m - i))).expand()
            if c != 0:
                terms.append(Monomial(c, exponent, m - i))
        j += 1


def _collected(terms: list[Monomial]) -> list[Monomial]:
    """The monomials with equal scales added, in decreasing order."""
    by_scale: dict[tuple[Expr, int], Expr] = {}
    for t in terms:
        key = (t.exponent, t.logs)
        by_scale[key] = by_scale.get(key, ZERO) + t.coefficient
    keys = [key for key, c in by_scale.items() if c.expand() != 0]
    ordered: list[tuple[Expr, int]] = []
    for key in keys:
        position = 0
        while position < len(ordered) and not _larger_scale(key, ordered[position]):
            position += 1
        ordered.insert(position, key)
    return [Monomial(by_scale[key].expand(), key[0], key[1]) for key in ordered]


class _ClosedForms:
    """The closed forms of the infinite sums found (only those: a sum whose
    closed form was not found in the time given is tried again), emptied
    by ``clear_cache``."""

    def __init__(self) -> None:
        self.found: Final[dict[Expr, Expr]] = {}

    def clear(self) -> None:
        self.found.clear()


_closed_forms: Final[_ClosedForms] = _ClosedForms()
_INDEX: Final[Dummy] = Dummy('k')
register_clearable(_closed_forms)


def infinite_sum(g: Expr, k: Symbol, a: Expr) -> Expr:
    """``Sum(g, (k, a, oo))`` in closed form when the summation finds one,
    else unevaluated."""
    from sympy_extras.core.limits import Limit
    whole = Sum(g, (k, a, Infinity()))
    # (keyed with one index: the summands of the expansions have their own dummy indices)
    rename: dict[Basic, Basic] = {k: _INDEX}
    key = Sum(as_expr(g.xreplace(rename)), (_INDEX, a, Infinity()))
    known = _closed_forms.found.get(key)
    if known is not None:
        return known
    closed = attempt(lambda: whole.doit(), _budget(), native=True)
    if closed is not None and not closed.has(Sum) and not closed.has(Limit) and closed.is_finite is True:
        _closed_forms.found[key] = closed
        return closed
    return whole


def _constant_of_closed_form(f: Expr, k: Symbol, a: Integer, N: Expr, terms: list[Monomial]) -> Optional[Expr]:
    """The constant of ``Sum(f, (k, a, N))`` as the limit of its closed form
    less the terms in ``N``, when the summation finds the closed form
    (``Sum(1/k - log(1 + 1/k), (k, 1, N))`` is ``harmonic(N) - log(N + 1)``,
    whose constant is ``EulerGamma``; the infinite sum has no closed
    form)."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core.limits import Limit
    M = Dummy('N', integer=True, positive=True)
    partial = attempt(lambda: Sum(f, (k, a, M)).doit(), _budget(), native=True)
    if partial is None or partial.has(Sum):
        return None
    difference = partial - add(*[t.as_expr(M) for t in terms])
    found = attempt(lambda: Limit(difference, M, Infinity()).doit(deep=False), _budget(), native=True)
    if found is None or found.has(Limit) or found.free_symbols or found.is_finite is not True:
        return None
    return found


def sum_expansion(f: ExprLike, k: Symbol, a: ExprLike, N: ExprLike, order: int = 3,
                  constant: Optional[Expr] = None) -> Optional[SumExpansion]:
    """The asymptotic expansion of ``Sum(f, (k, a, N))`` as ``N`` tends to
    infinity, with the constant, to ``O(N**(-order))`` (times a power of
    ``log(N)`` when the terms have one), ``None`` when ``f`` has no
    expansion at infinity in powers of ``k`` and ``log(k)`` or the lower
    limit is not an integer.

    The constant is exact: zeta values, Stieltjes constants, derivatives of
    zeta, the infinite sum of the summand less its divergent part (in closed
    form when the summation finds one, else an unevaluated ``Sum``). A
    given ``constant`` (a symbol, say) is put in its place, and the sums
    which give it are not computed: a limit which does not depend on it is
    found without them.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.series.eulermaclaurin import sum_expansion
    >>> k, N = Symbol('k', integer=True, positive=True), Symbol('N')
    >>> sum_expansion(1/k**2, k, 1, N, 4).as_expr()
    -1/(6*N**3) + 1/(2*N**2) - 1/N + pi**2/6 + O(N**(-4), (N, oo))
    >>> sum_expansion(log(k)/k, k, 1, N, 1).as_expr()
    log(N)/(2*N) + stieltjes(1) + log(N)**2/2 + O(1/N, (N, oo))
    >>> sum_expansion(k**2, k, 0, N, 2).as_expr()
    N**3/3 + N**2/2 + N/6
    """
    lower = to_expr(a)
    point = to_expr(N)
    if not isinstance(lower, Integer) or to_expr(f).has(point) and isinstance(point, Symbol):
        return None
    # (an index positive from 1 on: the series at infinity knows the signs)
    index = Dummy('k', integer=True, positive=True)
    function = as_expr(to_expr(f).subs(k, index))
    original, k = k, index
    expansion = expansion_at_infinity(function, k, order + 1)
    if expansion is None:
        return None
    placeholder = constant
    # the terms below 1 first: the monomials are not defined at k = 0
    constant = ZERO
    start = lower.p
    while start < 1:
        value = as_expr(function.subs(k, Integer(start)))
        if value.is_finite is not True:
            return None
        constant = constant + value
        start += 1
    divergent: Expr = ZERO
    terms: list[Monomial] = []
    error: tuple[Expr, int] = (-Integer(order), 0)
    below = -Integer(order)
    for (e, m), c in expansion.monomials.items():
        s = -e
        if s.is_extended_real is not True:
            return None
        found, left_out = _monomial_terms(s, m, below)
        terms.extend(Monomial(c*t.coefficient, t.exponent, t.logs) for t in found)
        if _larger_scale(left_out, error):
            error = left_out
        if (s - 1).is_extended_positive is not True:
            # the divergent part: its constant and its first terms
            monomial = k**e*log(k)**m
            divergent = divergent + c*monomial
            finite = add(*[as_expr(monomial.subs(k, Integer(j))) for j in range(1, start)])
            constant = constant + c*(_regularized_constant(s, m) - finite)
    polynomial = expansion.sigma is None and all(isinstance(e, Integer) and e.p >= 0 and m == 0
                                                 for (e, m) in expansion.monomials)
    if expansion.sigma is not None:
        remainder = (1 - expansion.sigma, expansion.mu)
        if _larger_scale(remainder, error):
            error = remainder
    g = function - divergent
    collected: list[Monomial] = []
    for t in _collected(terms):
        if t.exponent == 0 and t.logs == 0:
            constant = constant + t.coefficient
        else:
            collected.append(t)
    convergent = divergent == 0 and not polynomial
    if placeholder is not None and not polynomial:
        return SumExpansion(point, placeholder, collected, error[0], error[1], False, convergent)
    if not polynomial and g.expand() != 0:
        rest = infinite_sum(g, k, Integer(start))
        if rest.has(Sum):
            # the partial sums in closed form: the constant is the limit of their difference with the terms
            closed = _constant_of_closed_form(function, k, lower, point, collected)
            if closed is not None:
                # (the whole constant: the limit of the closed form of the sum from the lower limit)
                return SumExpansion(point, closed, collected, error[0], error[1], False, convergent)
        constant = constant + rest
    # (a polynomial: the terms of the Euler-Maclaurin formula end above the remainder, which is 0)
    rename: dict[Basic, Basic] = {k: original}
    return SumExpansion(point, as_expr(constant.xreplace(rename)), collected, error[0], error[1], polynomial,
                        convergent)


class ProductExpansion:
    """``constant*N**power*exp(growth)*(1 + corrections + O(N**error_exponent*log(N)**error_logs))``."""

    def __init__(self, N: Expr, constant: Expr, power: Expr, growth: Expr, corrections: Expr,
                 error_exponent: Expr, error_logs: int) -> None:
        self.N: Final[Expr] = N
        self.constant: Final[Expr] = constant
        self.power: Final[Expr] = power
        self.growth: Final[Expr] = growth
        self.corrections: Final[Expr] = corrections
        self.error_exponent: Final[Expr] = error_exponent
        self.error_logs: Final[int] = error_logs

    def prefactor(self) -> Expr:
        return self.constant*self.N**self.power*exp(self.growth)

    def as_expr(self) -> Expr:
        bound = self.N**self.error_exponent*log(self.N)**self.error_logs
        if isinstance(self.N, Symbol):
            rest = add(ONE, self.corrections, order(bound, (self.N, oo)))
        else:
            rest = add(ONE, self.corrections, Order(bound))
        return self.prefactor()*rest

    def __repr__(self) -> str:
        return 'ProductExpansion(%s)' % (self.as_expr(),)


def product_expansion(f: ExprLike, k: Symbol, a: ExprLike, N: Symbol, order: int = 3) -> Optional[ProductExpansion]:
    """The asymptotic expansion of ``Product(f, (k, a, N))`` as ``N`` tends
    to infinity for factors ``f(k)`` positive from ``k = a`` on: the
    exponential of the expansion of the sum of their logarithms
    (:func:`sum_expansion`), ``None`` when it is not found.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.series.eulermaclaurin import product_expansion
    >>> k, N = Symbol('k', integer=True, positive=True), Symbol('N', positive=True)
    >>> product_expansion(k**k, k, 1, N, 2).as_expr()
    N**(N**2/2 + N/2 + 1/12)*(1 + O(log(1/N)/N**2, (N, oo)))*exp(-N**2/4)*exp(1/12 - Subs(Derivative(zeta(s), s), s, -1))
    """
    function = to_expr(f)
    lower = to_expr(a)
    if not isinstance(lower, Integer):
        return None
    from sympy_extras.core.function import expand_log
    j = Dummy('j', integer=True, nonnegative=True)
    if as_expr(function.subs(k, lower + j)).is_positive is not True:
        return None
    index = Dummy('k', integer=True, positive=True) if lower.p >= 1 else k
    logarithm = expand_log(log(as_expr(function.subs(k, index))))
    found = sum_expansion(logarithm, index, lower, N, order)
    if found is None:
        return None
    power: Expr = ZERO
    growth: Expr = ZERO
    decaying: Expr = ZERO
    for t in found.terms:
        if t.logs == 1 and t.exponent.is_extended_nonnegative is True:
            # c*N**e*log(N): a factor N**(c*N**e)
            power = power + t.coefficient*N**t.exponent
        elif t.exponent.is_extended_positive is True or (t.exponent == 0 and t.logs > 1):
            growth = growth + t.as_expr(N)
        elif t.exponent.is_extended_negative is True:
            decaying = decaying + t.as_expr(N)
        else:
            return None
    corrections: Expr = ZERO
    if decaying != 0:
        # exp(d) = 1 + d + d**2/2 + ... while the powers of d are above the remainder: d is O(N**(-lam))
        lam = min((-t.exponent for t in found.terms if t.exponent.is_extended_negative is True),
                  key=lambda e: float(e))
        total: Expr = ZERO
        power_term: Expr = ONE
        degree = 0
        while True:
            degree += 1
            power_term = (power_term*decaying).expand()
            total = total + power_term/int_factorial(degree)
            if (-(degree + 1)*lam - found.error_exponent).is_extended_positive is not True:
                break
        kept: list[Expr] = []
        for term in Add.make_args(total.expand()):
            parts = _monomial(term, N)
            if parts is None:
                return None
            if _larger_scale((parts[1], parts[2]), (found.error_exponent, found.error_logs)):
                kept.append(term)
        corrections = add(*kept)
    constant = as_expr(exp(found.constant).xreplace({index: k}))
    from sympy_extras.concrete.expr_with_limits import Product
    from sympy_extras.core.limits import Limit
    if power == 0 and growth == 0:
        # a convergent product: the constant is the infinite product, in closed form when it has one
        whole = Product(function, (k, lower, Infinity()))
        closed = attempt(lambda: whole.doit(), _budget(), native=True)
        if closed is not None and not closed.has(Product) and not closed.has(Limit) and closed.is_finite is True:
            constant = closed
        elif found.constant.has(Sum):
            constant = whole
    elif found.constant.has(Sum):
        # the partial products in closed form: the constant is the limit of their quotient by the growth
        M = Dummy('N', integer=True, positive=True)
        partial = attempt(lambda: Product(function, (k, lower, M)).doit(), _budget(), native=True)
        if partial is not None and not partial.has(Product):
            quotient = partial/(M**power.xreplace({N: M})*exp(growth.xreplace({N: M})))
            value = attempt(lambda: Limit(quotient, M, Infinity()).doit(deep=False), _budget(), native=True)
            if value is not None and not value.has(Limit) and not value.free_symbols and value.is_finite is True \
                    and value.is_zero is False:
                constant = value
    return ProductExpansion(N, constant, power, growth, corrections, found.error_exponent, found.error_logs)
