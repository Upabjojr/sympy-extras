"""Definite integrals whose value is a convergent series.

Euler's method (:mod:`.series`) expands a factor of the integrand,
integrates the terms and sums the series in closed form. Some integrals
have no closed form in the standard functions, but the series of the
integrated terms converges, absolutely and fast: Johann Bernoulli's
*sophomore's dream* ([Bernoulli]_, [Dunham]_, [BBG]_)

.. math::

    \\int_0^1 x^x\\, dx = \\sum_{n \\ge 1} (-1)^{n+1} n^{-n},
    \\qquad
    \\int_0^1 x^{-x}\\, dx = \\sum_{n \\ge 1} n^{-n},

is the classical example. This module answers such integrals with the
series as an unevaluated :class:`~sympy_extras.concrete.expr_with_limits.Sum`,
the summand in closed form, when the interchange of the sum and the
integral is proved and the series converges; a series which a summation
algorithm closes is summed (the closed form is preferred).

Two families are recognised.

1. **Exponentials of logarithmic monomials over** ``(0, 1)``: the
   integrand is ``C*x**beta*log(x)**p*exp(c*x**alpha*log(x)**m)`` (the
   powers ``x**(c*x**alpha)`` written so), ``alpha > 0``, ``m, p``
   nonnegative integers. The exponential is expanded,
   ``exp(u) = Sum(u**k/k!)``, and the moments are Euler's integrals
   ``Integral(x**s*log(x)**n, (x, 0, 1)) = (-1)**n*n!/(s + 1)**(n + 1)``
   (``Re(s) > -1``; the substitution ``x = exp(-t)`` and [DLMF]_ 5.2.1),
   so that

   .. math::

       \\int_0^1 x^\\beta \\log^p x\\, e^{c x^\\alpha \\log^m x}\\, dx
       = \\sum_{k \\ge 0} \\frac{c^k (-1)^{mk+p} (mk+p)!}{k!\\,
         (\\alpha k + \\beta + 1)^{mk+p+1}}.

   *Justification.* On ``(0, 1]`` the function ``x**alpha*|log(x)|**m``
   is bounded by ``(m/(alpha*e))**m`` (its maximum, at ``x =
   exp(-m/alpha)``), so that ``sum_k |u|**k/k! = exp(|u|)`` is bounded
   by ``exp(|c|*(m/(alpha*e))**m)`` and the series of the integrals of
   the absolute values of the terms is at most that bound times
   ``Integral(|x**beta*log(x)**p|, (x, 0, 1))``, finite when
   ``Re(beta) > -1``. The theorem on series of integrable functions
   ([Rudin]_ 1.38, a consequence of the monotone convergence theorem)
   then gives the interchange, and the absolute convergence of the series
   of values. The condition ``Re(beta) > -1`` is exactly where the
   integral converges, the exponential being bounded and bounded away
   from zero on ``(0, 1]``. A symbolic ``alpha`` which may be ``0`` gets
   the case ``Eq(alpha, 0)`` (the integrand ``x**(beta + c)`` when ``m =
   1``), and a negative ``alpha`` is refused (the moments of the large
   ``k`` diverge there).

2. **Exponentials of polynomials over the half line and the line**: the
   integrand is ``C*x**beta*exp(Q(x))``, ``Q`` a polynomial of degree
   ``d >= 2`` whose leading coefficient has a negative real part. The
   kernel ``exp(c_d*x**d)`` is kept, whose moments are gamma values
   ([DLMF]_ 5.9.1), and the exponential of the lower terms is expanded:
   one term ``p*x**i`` by the exponential series, two terms ``p*x**i +
   q*x**(2*i)`` by the generating function of the Hermite polynomials,
   ``exp(2*y*t - t**2) = Sum(H_n(y)*t**n/n!)`` ([DLMF]_ 18.12.15) at ``t =
   sqrt(-q)*x**i``. Over the real line the polynomial is first
   depressed (``x -> x - c_(d-1)/(d*c_d)``, the term of degree ``d - 1``
   removed). Maxima's test ``exp(-x**4 - (1 - x)**2)`` over the line is

   .. math::

       e^{-1} \\sum_{j \\ge 0} \\frac{H_{2j}(1)\\, \\Gamma(j/2 + 1/4)}{2\\,(2j)!}.

   *Justification.* The coefficients of the expanded exponential are
   bounded in absolute value by those of ``exp(|p|*|x|**i +
   |q|*|x|**(2*i))`` (the Hermite polynomials are sums of the products of
   the two exponential series), and ``exp(|p|*|x|**i + |q|*|x|**(2*i) +
   Re(c_d)*|x|**d)`` is integrable since ``2*i < d``: [Rudin]_ 1.38
   again. The condition ``Re(beta) > -1`` of the half line is exactly
   where it converges.

The series which a summation algorithm closes (a single lower term,
whose terms split into hypergeometric series by the residue of the index
modulo ``d/gcd(i, d)``; the exponent ``m = 0`` of the first family) are
summed by :func:`~sympy_extras.integrals.series.sum_series`; the others
are returned as the unevaluated ``Sum``.

Decision (see ``docs/conventions.md``): a value given as a convergent
infinite ``Sum`` with a closed-form summand is an answer: it is exact,
and it evaluates numerically (SymPy's ``evalf`` sums these series; the
native ``Sum.evalf`` does not yet sum terms which are not hypergeometric
and leaves the ``Sum`` unevaluated). The function of this module is
called by ``definite_integral`` only when no method finds a closed form.

The module works on the objects of :mod:`sympy_extras.core` and imports
no SymPy.

Examples
========

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.core.power import sqrt
>>> from sympy_extras.functions import exp
>>> from sympy_extras.integrals.series_values import series_value
>>> x = Symbol('x')
>>> series_value(x**x, x, 0, 1)
ConditionalValue(Sum((-1)**(n + 1)/n**n, (n, 1, oo)))
>>> series_value(x**(-x), x, 0, 1)
ConditionalValue(Sum(n**(-n), (n, 1, oo)))
>>> series_value(x**sqrt(x), x, 0, 1)
ConditionalValue(Sum((-1)**n*(n/2 + 1)**(-n - 1), (n, 0, oo)))
>>> series_value(exp(-x**4 - (1 - x)**2), x, -oo, oo)
ConditionalValue(exp(-1)*Sum(gamma(n/2 + 1/4)*hermite(2*n, 1)/(2*factorial(2*n)), (n, 0, oo)))

References
==========

.. [Bernoulli] J. Bernoulli, *Opera Omnia*, vol. 3, Lausanne and Geneva,
   1742, p. 376 (the series of ``x**x``, 1697).
.. [Dunham] W. Dunham, *The Calculus Gallery*, Princeton University
   Press, 2005, chapter 3 (the sophomore's dream).
.. [BBG] J. M. Borwein, D. H. Bailey, R. Girgensohn, *Experimentation in
   Mathematics*, A K Peters, 2004, section 1.1.
.. [DLMF] NIST Digital Library of Mathematical Functions, 5.2.1 and 5.9.1
   (Euler's integral and the moments of ``exp(-mu*t**nu)``), 18.12.15
   (the generating function of the Hermite polynomials).
.. [Rudin] W. Rudin, *Real and Complex Analysis*, 3rd ed., McGraw-Hill,
   1987, Theorem 1.38 (``sum_n Integral(|f_n|) < oo`` implies
   ``Integral(sum_n f_n) = sum_n Integral(f_n)``).
"""
from __future__ import annotations

from math import gcd
from typing import Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.gosper import consecutive_ratio
from sympy_extras.core.add import Add
from sympy_extras.core.basic import NonRealComparison
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand, expand_mul
from sympy_extras.core.logic import BooleanFalse, and_, or_, true
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import Integer, oo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import eq, ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.elementary.complexes import re
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.functions.special.polynomials import hermite
from sympy_extras.settings import settings

from .conditions import ConditionalValue

__all__ = ['exponential_log_series', 'exponential_polynomial_series', 'series_value']

#: the names tried for the index of a series, the first one not among the
#: names of the symbols of the integrand taken
_INDEX_NAMES: Final = ('n', 'k', 'j', 'm', 'l', 'i')
#: the largest residue modulus by which a series is split into
#: hypergeometric series to be summed
_MOST_RESIDUES: Final = 12


def _index(*expressions: Expr) -> Symbol:
    """A nonnegative integer index whose name is not that of a symbol of
    ``expressions`` (the printed series must not read as a sum over a
    parameter)."""
    taken: set[str] = set()
    for e in expressions:
        taken |= {s.name for s in e.free_symbols if isinstance(s, Symbol)}
    names = list(_INDEX_NAMES) + ['n%d' % i for i in range(1, len(taken) + 2)]
    name = next(n for n in names if n not in taken)
    return Symbol(name, integer=True, nonnegative=True)


class _ExponentialForm:
    """``f = constant * prefactor * exp(exponent)``: the factors of ``f``
    free of ``x``, the other factors, and the exponents of its
    exponentials and of its powers with an exponent depending on ``x``
    (``x**g`` read as ``exp(g*log(x))``)."""

    __slots__ = ('constant', 'prefactor', 'exponent')

    def __init__(self, constant: Expr, prefactor: Expr, exponent: Expr) -> None:
        self.constant: Final[Expr] = constant
        self.prefactor: Final[Expr] = prefactor
        self.exponent: Final[Expr] = exponent


def _factors(e: Expr) -> tuple[Expr, ...]:
    if isinstance(e, Mul):
        return tuple(to_expr(g) for g in e.args)
    return (e,)


def _terms(e: Expr) -> tuple[Expr, ...]:
    if isinstance(e, Add):
        return tuple(to_expr(t) for t in e.args)
    return (e,)


def _positive(c: Expr, assumptions: Assumptions) -> bool:
    """Whether ``c > 0`` follows from the assumptions (``False`` for a
    number which is not real)."""
    if c.is_extended_real is False:
        return False
    try:
        return ask(c > 0, assumptions) is True
    except NonRealComparison:
        return False


def _exponential_form(f: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_ExponentialForm]:
    """The form ``constant * prefactor * exp(exponent)`` of ``f``, ``None``
    for a power with an exponent depending on ``x`` whose base is neither
    ``x`` nor a positive constant (its logarithm would need a branch)."""
    constant: Expr = S.One
    prefactor: Expr = S.One
    exponent: Expr = S.Zero
    for g in _factors(f):
        if not g.has(x):
            constant = constant * g
        elif isinstance(g, Exp):
            exponent = exponent + to_expr(g.args[0])
        elif isinstance(g, Pow) and g.exp.has(x):
            if g.base == x:
                exponent = exponent + g.exp * log(x)
            elif not g.base.has(x) and _positive(g.base, assumptions):
                exponent = exponent + g.exp * log(g.base)
            else:
                return None
        else:
            prefactor = prefactor * g
    return _ExponentialForm(constant, prefactor, exponent)


class _LogMonomial:
    """``coefficient * x**power * log(x)**logarithms``."""

    __slots__ = ('coefficient', 'power', 'logarithms')

    def __init__(self, coefficient: Expr, power: Expr, logarithms: int) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.power: Final[Expr] = power
        self.logarithms: Final[int] = logarithms


def _log_monomial(e: Expr, x: Symbol) -> Optional[_LogMonomial]:
    """``e`` as ``c * x**alpha * log(x)**m`` with ``c`` and ``alpha`` free
    of ``x`` and ``m`` a nonnegative integer; ``None`` otherwise."""
    coefficient, rest = e.as_independent(x)
    power: Expr = S.Zero
    logarithms = 0
    for g in _factors(rest):
        if g == S.One:
            continue
        if g == x:
            power = power + 1
        elif isinstance(g, Pow) and g.base == x and not g.exp.has(x):
            power = power + g.exp
        elif isinstance(g, Log) and g.args[0] == x:
            logarithms += 1
        elif isinstance(g, Pow) and isinstance(g.base, Log) and g.base.args[0] == x \
                and isinstance(g.exp, Integer) and int(g.exp) > 0:
            logarithms += int(g.exp)
        else:
            return None
    return _LogMonomial(coefficient, power, logarithms)


def _closed(term: Expr, k: Symbol, start: int, modulus: int, assumptions: Assumptions) -> Optional[Expr]:
    """``Sum(term, (k, start, oo))`` in closed form when, split by the
    residue of ``k - start`` modulo ``modulus``, every part is a
    hypergeometric series which :func:`~sympy_extras.integrals.series.sum_series`
    sums; ``None`` otherwise (a summand which is not hypergeometric is not
    given to the summation algorithms, which would spend their time
    limits on it)."""
    from .series import _fresh, sum_series
    if modulus > _MOST_RESIDUES:
        return None
    t = _fresh('t', integer=True, nonnegative=True)
    parts: list[Expr] = []
    for r in range(modulus):
        part = term.subs(k, modulus * t + start + r)
        if not isinstance(part, Expr) or consecutive_ratio(part, t) is None:
            return None
        parts.append(part)

    def summed() -> Optional[Expr]:
        total: Expr = S.Zero
        for part in parts:
            found = sum_series(part, t, 0, assumptions)
            if found is None or found.has(t):
                return None
            total = total + found
        return total

    # (the parts share half of the time limit: sum_series tries several
    # algorithms, each within the whole limit)
    return attempt(summed, None if settings.timeout is None else settings.timeout / 2, native=True)


def _series(term: Expr, k: Symbol, start: int, modulus: Optional[int], assumptions: Assumptions) -> Expr:
    """The closed form of ``Sum(term, (k, start, oo))`` when one is found
    (:func:`_closed`, the parts of the residues modulo ``modulus``; not
    tried when ``modulus`` is ``None``, for a summand which no residue
    class makes hypergeometric), the unevaluated sum otherwise."""
    closed = None if modulus is None else _closed(term, k, start, modulus, assumptions)
    if closed is not None:
        return closed
    return Sum(term, (k, Integer(start), oo))


def _log_term(k: Symbol, c: Expr, alpha: Expr, beta: Expr, m: int, p: int) -> tuple[Expr, int]:
    """The term of the series of ``x**beta*log(x)**p*exp(c*x**alpha*log(x)**m)``
    over ``(0, 1)`` and the first value of its index ``k``: ``c**k/k!``
    times the moment ``(-1)**n*n!/(s + 1)**(n + 1)`` of
    ``x**s*log(x)**n`` at ``s = alpha*j + beta``, ``n = m*j + p``, with
    ``j = k - start``.

    When ``alpha`` and ``(beta + 1)/alpha`` are positive integers and
    ``m >= 1``, the index starts at ``start = (beta + 1)/alpha``, so that
    the base of the power is ``alpha*k`` (Bernoulli's form,
    ``Sum((-1)**(k + 1)*k**(-k), (k, 1, oo))`` for ``x**x``); a factor of
    ``(m*j + p)!/j!`` equal to that base is cancelled against it, and a
    sign ``(-1)**(j + e)`` is written with ``e`` in ``{0, 1}``."""
    shift = (beta + 1) / alpha
    start = 0
    if m >= 1 and isinstance(alpha, Integer) and int(alpha) > 0 and isinstance(shift, Integer) and int(shift) > 0:
        start = int(shift)
    j = k - start
    base = alpha * j + beta + 1
    exponent = -(m * j + p + 1)
    # (m*j + p)!/j!
    if m == 0:
        ratio: Expr = factorial(p) / factorial(j)
    elif m == 1:
        ratio = S.One
        for i in range(1, p + 1):
            if alpha == 1 and beta + 1 == i:
                # the factor j + i is the base
                exponent = exponent + 1
            else:
                ratio = ratio * (j + i)
    else:
        ratio = factorial(m * j + p) / factorial(j)
    sigma = (-1)**m * c
    if sigma == -1:
        sign: Expr = (-1)**(k + (p - start) % 2)
    elif sigma == 1:
        sign = (-1)**p
    else:
        sign = (-1)**p * sigma**j
    return (sign * ratio * base**exponent, start)


def exponential_log_series(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                           assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, 0, 1))`` for ``f = C*x**beta*log(x)**p *
    exp(c*x**alpha*log(x)**m)`` (powers ``x**(c*x**alpha)`` included) as
    the series of the module documentation, with the condition
    ``Re(beta) > -1``, exactly where the integral converges; ``None`` for
    another integrand or range, a negative ``alpha``, or several terms of
    the exponent to expand.

    The index is shifted so that the base of the power is ``alpha*n``
    when ``(beta + 1)/alpha`` is a positive integer (Bernoulli's form of
    the series). A symbolic ``alpha`` not known to be positive gets the
    case ``Eq(alpha, 0)`` when ``m <= 1`` (where the integrand is
    ``x**(beta + c)*log(x)**p``, or ``exp(c)*x**beta*log(x)**p``), and the
    condition ``alpha > 0`` otherwise.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.series_values import exponential_log_series
    >>> x = Symbol('x')
    >>> exponential_log_series(x**x, x, 0, 1)
    ConditionalValue(Sum((-1)**(n + 1)/n**n, (n, 1, oo)))
    >>> exponential_log_series(x**(x**2), x, 0, 1)
    ConditionalValue(Sum((-1)**n*(2*n + 1)**(-n - 1), (n, 0, oo)))
    >>> exponential_log_series(x**x*log(x), x, 0, 1)
    ConditionalValue(Sum((-1)**n/n**n, (n, 1, oo)))
    >>> a, c = symbols('a c')
    >>> exponential_log_series(x**(c*x**a), x, 0, 1, a >= 0)
    ConditionalValue(Piecewise((1/(c + 1), Eq(a, 0)), (Sum((-c)**n*(a*n + 1)**(-n - 1), (n, 0, oo)), True)), (a > 0) | (Eq(a, 0) & (re(c) > -1)))
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if a_ != 0 or b_ != 1:
        return None
    form = _exponential_form(f_, x, assumptions)
    if form is None or form.exponent == 0:
        return None
    pre = _log_monomial(expand_mul(form.prefactor), x)
    if pre is None:
        return None
    constant = form.constant * pre.coefficient
    beta, p = pre.power, pre.logarithms
    # the terms of the exponent, grouped by (alpha, m)
    groups: list[tuple[Expr, int, Expr]] = []
    for t in _terms(expand_mul(form.exponent)):
        monomial = _log_monomial(t, x)
        if monomial is None:
            return None
        for i, (alpha_, m_, c_) in enumerate(groups):
            if alpha_ == monomial.power and m_ == monomial.logarithms:
                groups[i] = (alpha_, m_, c_ + monomial.coefficient)
                break
        else:
            groups.append((monomial.power, monomial.logarithms, monomial.coefficient))
    expanded: list[tuple[Expr, int, Expr]] = []
    for alpha_, m_, c_ in groups:
        if c_ == 0:
            continue
        if alpha_ == 0 and m_ == 0:
            constant = constant * exp(c_)
        elif alpha_ == 0 and m_ == 1:
            beta = beta + c_
        elif alpha_ == 0:
            # exp(c*log(x)**2) is not bounded on (0, 1): no dominating function
            return None
        else:
            expanded.append((alpha_, m_, c_))
    if len(expanded) != 1:
        return None
    alpha, m, c = expanded[0]
    if alpha.is_extended_real is False or alpha.has(x) or ask(alpha < 0, assumptions) is True:
        # (x**alpha*log(x)**m is bounded on (0, 1] for alpha > 0 only)
        return None
    convergent = re(beta) > -1
    if isinstance(convergent, BooleanFalse) or ask(convergent, assumptions) is False:
        return None
    k = _index(f_)
    term, start = _log_term(k, c, alpha, beta, m, p)
    # (the series with m >= 1 are not hypergeometric: k is in the base and the exponent)
    modulus: Optional[int] = 1 if m == 0 else None
    value = constant * _series(term, k, start, modulus, assumptions)
    if ask(alpha > 0, assumptions) is True:
        return ConditionalValue(value, convergent)
    if m > 1:
        return ConditionalValue(value, and_(convergent, alpha > 0))
    # alpha = 0: the integrand x**(beta + c)*log(x)**p (m = 1) or
    # exp(c)*x**beta*log(x)**p (m = 0), Euler's integral; the case is a
    # branch of the value, the condition the disjunction of the two (a
    # value in the cases form of ConditionalValue.cases, with the branch
    # Eq(alpha, 0) & (re(beta + c) > -1), is refused by the numerical
    # check, which finds no sample in that region)
    at_zero = beta + c if m == 1 else beta
    zero_value = constant * (exp(c) if m == 0 else S.One) * (-1)**p * factorial(p) / (at_zero + 1)**(p + 1)
    return ConditionalValue(piecewise((zero_value, eq(alpha, 0)), (value, true)),
                            or_(and_(convergent, alpha > 0), and_(eq(alpha, 0), re(at_zero) > -1)))


def _negative_real_part(c: Expr, assumptions: Assumptions) -> bool:
    """Whether ``re(c) < 0`` follows from the assumptions (``ask`` decides
    ``-a < 0`` from ``a > 0`` but not ``re(-a) < 0``)."""
    if ask(re(c) < 0, assumptions) is True:
        return True
    if c.is_extended_real is False:
        return False
    try:
        return ask(c < 0, assumptions) is True
    except NonRealComparison:
        return False


def _coefficients(e: Expr, x: Symbol) -> Optional[list[Expr]]:
    """The coefficients ``[c_0, ..., c_d]`` of an expanded polynomial in
    ``x`` with coefficients free of ``x`` (any numbers: the typed ``Poly``
    has no domain for the Gaussian integers yet), ``None`` for anything
    else."""
    found: dict[int, Expr] = {}
    for t in _terms(e):
        monomial = _log_monomial(t, x)
        if monomial is None or monomial.logarithms != 0 or not isinstance(monomial.power, Integer) \
                or int(monomial.power) < 0:
            return None
        n = int(monomial.power)
        found[n] = found.get(n, S.Zero) + monomial.coefficient
    degree = max((n for n, c in found.items() if c != 0), default=0)
    return [found.get(n, S.Zero) for n in range(degree + 1)]


def _hermite_coefficient(p: Expr, q: Expr, n: Expr) -> Expr:
    """The coefficient of ``t**n`` in ``exp(p*t + q*t**2)``:
    ``sqrt(-q)**n*H_n(p/(2*sqrt(-q)))/n!`` ([DLMF]_ 18.12.15; the parity of
    ``H_n`` makes it independent of the branch of the root)."""
    rho = sqrt(-q)
    return rho**n * hermite(n, p / (2 * rho)) / factorial(n)


def exponential_polynomial_series(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                                  assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` over ``(0, oo)``, ``(-oo, 0)`` or
    ``(-oo, oo)`` for ``f = C*x**beta*exp(Q(x))``, ``Q`` a polynomial of
    degree ``d >= 2`` with a leading coefficient of negative real part,
    as the series of the module documentation: the kernel ``exp(c_d*x**d)``
    kept, the exponential of the other terms expanded when they are a
    single term ``p*x**i`` or a pair ``p*x**i + q*x**(2*i)`` (Hermite's
    generating function). Over the line ``beta`` is a nonnegative integer
    and ``Q`` is depressed first; over a half line the condition is
    ``Re(beta) > -1``, exactly where the integral converges. ``None`` for
    other integrands (three or more lower terms, a leading coefficient
    whose real part is not known to be negative).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.series_values import exponential_polynomial_series
    >>> x = Symbol('x')
    >>> exponential_polynomial_series(exp(-x**4 - (1 - x)**2), x, -oo, oo)
    ConditionalValue(exp(-1)*Sum(gamma(n/2 + 1/4)*hermite(2*n, 1)/(2*factorial(2*n)), (n, 0, oo)))
    >>> exponential_polynomial_series(exp(-x**6 + x**2 + x**4), x, 0, oo)
    ConditionalValue(Sum((-1)**n*I**n*gamma(n/3 + 1/6)*hermite(n, I/2)/(6*factorial(n)), (n, 0, oo)))
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    if (a_, b_) == (-oo, S.Zero):
        flipped = f_.subs(x, -x)
        if not isinstance(flipped, Expr):
            return None
        return exponential_polynomial_series(flipped, x, S.Zero, oo, assumptions)
    if (a_, b_) not in ((S.Zero, oo), (-oo, oo)):
        return None
    line = a_ == -oo
    form = _exponential_form(f_, x, assumptions)
    if form is None:
        return None
    pre = _log_monomial(expand_mul(form.prefactor), x)
    if pre is None or pre.logarithms != 0:
        return None
    constant = form.constant * pre.coefficient
    beta = pre.power
    exponent = expand(form.exponent)
    found = _coefficients(exponent, x)
    if found is None:
        return None
    coefficients = found
    d = len(coefficients) - 1
    if d < 2:
        return None
    leading = coefficients[d]
    if not _negative_real_part(leading, assumptions):
        return None
    if line:
        if not (isinstance(beta, Integer) and int(beta) >= 0) or (d % 2 == 1):
            return None
        if coefficients[d - 1] != 0 and d >= 3 and beta == 0:
            # depressed: x -> x - c_(d-1)/(d*c_d)
            shifted = exponent.subs(x, x - coefficients[d - 1] / (d * leading))
            if not isinstance(shifted, Expr):
                return None
            found = _coefficients(expand(shifted), x)
            if found is None or len(found) != d + 1:
                return None
            coefficients = found
    lower = [(i, coefficients[i]) for i in range(1, d) if coefficients[i] != 0]
    constant = constant * exp(coefficients[0])
    lam = -leading
    k = _index(f_)
    b0 = int(beta) if isinstance(beta, Integer) else 0

    def moment(s: Expr) -> Expr:
        # Integral(x**(s + beta)*exp(-lam*x**d), (x, 0, oo)), DLMF 5.9.1
        return gamma((s + beta + 1) / d) / (d * lam**((s + beta + 1) / d))

    def coefficient(n: Expr) -> Optional[Expr]:
        # the coefficient of x**(i*n) in the expanded exponential
        if len(lower) == 1:
            return lower[0][1]**n / factorial(n)
        (i1, p), (i2, q) = lower
        if i2 != 2 * i1 or ask(ne(q, 0), assumptions) is not True:
            # (sqrt(-q) divides: a q which may vanish is refused)
            return None
        return _hermite_coefficient(p, q, n)

    if not lower:
        value: Expr = moment(S.Zero) * (2 if line and b0 % 2 == 0 else 1)
        if line and b0 % 2 == 1:
            value = S.Zero
        return ConditionalValue(constant * value, true if line else re(beta) > -1)
    if len(lower) > 2:
        return None
    i = lower[0][0]
    # a single lower term: hypergeometric series by the residues of the index
    # modulo d/gcd(i, d); Hermite's coefficients are not hypergeometric
    modulus: Optional[int] = d // gcd(i, d) if len(lower) == 1 else None
    if not line:
        c0 = coefficient(k)
        if c0 is None:
            return None
        term = c0 * moment(i * k)
        convergent = re(beta) > -1
        if isinstance(convergent, BooleanFalse) or ask(convergent, assumptions) is False:
            return None
        return ConditionalValue(constant * _series(term, k, 0, modulus, assumptions), convergent)
    # the line: only the even powers x**(i*n + beta) count, twice
    if i % 2 == 0:
        if b0 % 2 == 1:
            return ConditionalValue(S.Zero)
        c0 = coefficient(k)
        if c0 is None:
            return None
        term = 2 * c0 * moment(i * k)
    else:
        r = b0 % 2
        c0 = coefficient(2 * k + r)
        if c0 is None:
            return None
        term = 2 * c0 * moment(i * (2 * k + r))
        modulus = None if modulus is None else max(modulus // 2, 1)
    return ConditionalValue(constant * _series(term, k, 0, modulus, assumptions))


def series_value(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                 assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` as a convergent series, summed in closed
    form when a summation algorithm closes it and an unevaluated ``Sum``
    otherwise: :func:`exponential_log_series` over ``(0, 1)``,
    :func:`exponential_polynomial_series` over the half lines and the
    line; ``None`` when neither applies. See the module documentation
    for the justification of the termwise integration.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals.series_values import series_value
    >>> x = Symbol('x')
    >>> series_value(x**(-x), x, 0, 1)
    ConditionalValue(Sum(n**(-n), (n, 1, oo)))
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    found = exponential_log_series(f_, x, a_, b_, assumptions)
    if found is not None:
        return found
    return exponential_polynomial_series(f_, x, a_, b_, assumptions)

