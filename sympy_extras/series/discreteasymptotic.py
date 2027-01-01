r"""Asymptotic expansions of sequences as ``n`` tends to infinity:
:func:`discrete_asymptotic`.

One entry for the expansions of the sequences given by

* an indefinite sum ``Sum(f(k), (k, a, u(n)))`` with a summand free of
  ``n``: the Euler–Maclaurin formula with its constant
  (:func:`~sympy_extras.series.eulermaclaurin.sum_expansion`); for a
  hypergeometric summand growing geometrically or faster, the expansion
  of the last terms, which dominate (``Sum(2**k/k, (k, 1, n))`` is
  ``2**n/n*(2 + 2/n + 6/n**2 + ...)``);
* a product ``Product(f(k), (k, a, u(n)))`` of positive factors: the
  expansion of the sum of their logarithms
  (:func:`~sympy_extras.series.eulermaclaurin.product_expansion`);
* a product of gamma functions, factorials, binomials and powers (a
  hypergeometric term): Stirling's series
  (:func:`~sympy_extras.series.stirling.stirling_series`);
* a recurrence with constant coefficients
  (:class:`~sympy_extras.solvers.holonomic_sequences.HolonomicSequence`):
  the rational generating function ``P(x)/Q(x)``, whose coefficients are
  given exactly by its poles
  (:func:`~sympy_extras.series.singularityanalysis.coefficient_asymptotic`);
  a recurrence whose generating function satisfies a differential equation
  of order one, regular at 0, with rational residues: the generating
  function is a product of rational powers of polynomials, analysed in the
  same way (the central Delannoy numbers, ``1/sqrt(1 - 6*x + x**2)``).
  Other recurrences are not taken: their leading behaviour, without the
  constant, is :meth:`HolonomicSequence.asymptotic_estimate
  <sympy_extras.solvers.holonomic_sequences.HolonomicSequence.asymptotic_estimate>`.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.concrete.expr_with_limits import Sum
>>> from sympy_extras.functions import binomial, log
>>> from sympy_extras.series.discreteasymptotic import discrete_asymptotic
>>> n, k = Symbol('n', integer=True, positive=True), Symbol('k', integer=True, positive=True)
>>> discrete_asymptotic(Sum(log(k), (k, 1, n)), n, 2)
1/(12*n) + log(2*pi)/2 + log(n)/2 - n + n*log(n) + O(n**(-2), (n, oo))
>>> from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
>>> discrete_asymptotic(HolonomicSequence([[-1], [-1], [1]], [0, 1]), n)    # Fibonacci
sqrt(5)*((1 + sqrt(5))/2)**n/5 + O((1/2 + sqrt(5)/2)**(-n), (n, oo))
"""
from __future__ import annotations

from fractions import Fraction
from typing import Optional, Union

from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import Integer, Rational, number_from_fraction
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.solvers.holonomic_sequences import HolonomicSequence

__all__ = ['discrete_asymptotic']


def discrete_asymptotic(sequence: Union[ExprLike, HolonomicSequence], n: Symbol, order: int = 3) -> Optional[Expr]:
    """The asymptotic expansion of the sequence as ``n`` tends to infinity
    (see the module for the forms handled), to a remainder ``O(n**(-order))``
    (relative to the growth for a product), the contributions of the
    poles exactly for a recurrence with constant coefficients; ``None``
    for another form.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> from sympy_extras.series.discreteasymptotic import discrete_asymptotic
    >>> n, k = Symbol('n', integer=True, positive=True), Symbol('k', integer=True, positive=True)
    >>> discrete_asymptotic(Sum(1/k, (k, 1, n)), n, 4)
    -1/(12*n**2) + 1/(2*n) + EulerGamma + log(n) + O(n**(-4), (n, oo))
    """
    if isinstance(sequence, HolonomicSequence):
        if all(len(p) <= 1 for p in sequence.coefficients):
            return _constant_coefficients(sequence, n)
        return _first_order_generating_function(sequence, n, order)
    e = to_expr(sequence)
    if isinstance(e, (Sum, Product)) and len(e.limits) == 1:
        from sympy_extras.series.eulermaclaurin import product_expansion, sum_expansion
        k, lower, upper = e.limits[0]
        if e.function.has(n) or lower.has(n) or not isinstance(lower, Integer) or not upper.has(n):
            return None
        if isinstance(e, Sum):
            found = sum_expansion(e.function, k, lower, upper, order)
            if found is not None:
                return found.as_expr()
            return _last_terms(e.function, k, upper, order)
        if not isinstance(upper, Symbol):
            return None
        expansion = product_expansion(e.function, k, lower, upper, order)
        return None if expansion is None else expansion.as_expr()
    from sympy_extras.series.stirling import has_gamma_functions, stirling_series
    if has_gamma_functions(e):
        from sympy_extras.functions.special.gamma_functions import Gamma
        return stirling_series(e.rewrite(Gamma), n, order)
    return None


def _polynomial_coefficients(e: Expr, x: Symbol) -> Optional[list[Fraction]]:
    """The rational coefficients of a polynomial in ``x``, the constant
    first; ``None`` for another expression."""
    from sympy_extras.polys.polytools import Poly
    if not e.is_polynomial(x) or e.free_symbols - {x}:
        return None
    found: list[Fraction] = []
    for c in reversed(Poly(e, x).all_coeffs()):
        if not isinstance(c, Rational):
            return None
        found.append(c.as_fraction())
    return found


def _stirling2(p: int) -> list[int]:
    """The Stirling numbers of the second kind ``S(p, m)``, ``m = 0..p``."""
    row = [1]
    for q in range(1, p + 1):
        row = [0] + [m*(row[m] if m < len(row) else 0) + row[m - 1] for m in range(1, q + 1)]
    return row


def _power_sum(p: int, x: Fraction) -> Fraction:
    """``sum(j**p*x**j, j >= 0)`` for ``|x| < 1``: ``sum(S(p, m)*m!*x**m/(1 -
    x)**(m + 1))``."""
    from math import factorial
    return sum((Fraction(s*factorial(m))*x**m/(1 - x)**(m + 1) for m, s in enumerate(_stirling2(p))), Fraction(0))


def _last_terms(t: Expr, k: Symbol, upper: Expr, order: int) -> Optional[Expr]:
    """``Sum(t(k), (k, a, N))`` for a hypergeometric term whose ratio
    ``r(k) = t(k)/t(k - 1)`` (a rational function) tends to ``rho``,
    ``|rho| > 1``, or grows like ``k**d``: the last terms dominate, ``S =
    t(N)*sum(t(N - j)/t(N), j >= 0)``, and ``t(N - j)/t(N) = prod(1/r(N - i),
    i < j)``. With ``rho``, ``log(rho/r(N - i))`` is a series in ``1/N``
    whose coefficients are polynomials in ``i``; summed over ``i < j``
    (Faulhaber) and exponentiated, ``t(N - j)/t(N) = rho**(-j)*sum(R_m(j)/N**m)``
    with polynomials ``R_m``, and ``sum(j**p*rho**(-j))`` is a rational
    number (Stirling numbers of the second kind); the terms with ``j``
    comparable to ``N`` are exponentially smaller ([FS]_ appendix B, [deBruijn]_
    chapter 3). With a growing ratio only the first ``order/d`` terms
    count. ``None`` for another summand.

    References
    ==========

    .. [FS] P. Flajolet, R. Sedgewick, Analytic Combinatorics, Cambridge
       University Press, 2009.
    .. [deBruijn] N. G. de Bruijn, Asymptotic Methods in Analysis,
       North-Holland, 1958.
    """
    from math import ceil
    from sympy_extras.concrete.gosper import hypersimp
    from sympy_extras.core.order import Order
    from sympy_extras.core.numbers import oo
    from sympy_extras.functions.elementary.exponential import exp, log
    from sympy_extras.functions.special.zeta_functions import bernoulli_polynomial
    if not isinstance(upper, Symbol):
        return None
    ratio = hypersimp(t, k)
    if ratio is None:
        return None
    numerator, denominator = ratio.subs(k, k - 1).as_numer_denom()
    p, q = _polynomial_coefficients(numerator, k), _polynomial_coefficients(denominator, k)
    if p is None or q is None or not p or not q:
        return None
    d = (len(p) - 1) - (len(q) - 1)
    w, i, j = Dummy('w', positive=True), Dummy('i'), Dummy('j')
    point = 1/w - i
    inverse = add(*[number_from_fraction(c)*point**m for m, c in enumerate(q)]) \
        / add(*[number_from_fraction(c)*point**m for m, c in enumerate(p)])
    corrections: list[Expr] = []
    if d == 0:
        rho = p[-1]/q[-1]
        if abs(rho) <= 1:
            return None
        logarithm = (log(number_from_fraction(rho)*inverse)).series(w, 0, order).removeO()
        summed: list[Expr] = []
        for m in range(1, order):
            c = _polynomial_coefficients(logarithm.coeff(w, m), i)
            if c is None:
                return None
            # sum(i**e, 0 <= i < j) = (B_{e+1}(j) - B_{e+1}(0))/(e + 1)
            summed.append(w**m*add(*[number_from_fraction(a)*(bernoulli_polynomial(e + 1, j)
                                                              - bernoulli_polynomial(e + 1, Integer(0)))/(e + 1)
                                     for e, a in enumerate(c)]))
        exponential = exp(add(*summed)).series(w, 0, order).removeO() if summed else Integer(1)
        x = 1/rho
        for m in range(order):
            c = _polynomial_coefficients(exponential.coeff(w, m), j) if m else [Fraction(1)]
            if c is None:
                return None
            corrections.append(number_from_fraction(sum((a*_power_sum(e, x) for e, a in enumerate(c)), Fraction(0)))
                               / upper**m)
    elif d > 0:
        total: list[Expr] = []
        for count in range(ceil(order/d) + 1):
            product: Expr = Integer(1)
            for shift in range(count):
                product = product*inverse.subs(i, Integer(shift))
            total.append(product)
        series = add(*total).series(w, 0, order).removeO()
        for m in range(order):
            corrections.append(series.coeff(w, m).subs(w, 1/upper)/upper**m)
    else:
        return None
    return t.subs(k, upper)*add(*corrections, Order(upper**(-order), (upper, oo)))


def _first_order_generating_function(sequence: HolonomicSequence, n: Symbol, order: int) -> Optional[Expr]:
    """A sequence whose generating function satisfies ``q1*f' + q0*f = 0``
    with ``q1(0) != 0`` (then the series solution is unique) and ``-q0/q1``
    the logarithmic derivative ``sum(c*p'/p)`` of a product of powers of
    the irreducible factors ``p`` of ``q1`` with rational ``c`` (the
    residues, constant on each factor, of a fraction with simple poles):
    ``f = a(0)*prod((p(x)/p(0))**c)``, whose coefficients are given by
    singularity analysis (``1/sqrt(1 - 6*x + x**2)`` for the central
    Delannoy numbers)."""
    from sympy_extras.polys.densearith import dup_mul, dup_rem
    from sympy_extras.polys.densetools import dup_diff
    from sympy_extras.polys.domains import QQ
    from sympy_extras.polys.euclidtools import dup_invert
    from sympy_extras.polys.factortools import dup_qq_factor
    from sympy_extras.series.singularityanalysis import coefficient_asymptotic
    equation = sequence.generating_function(True)
    if equation.order != 1:
        return None
    q0, q1 = equation.coefficients[0], equation.coefficients[1]
    if not q1 or q1[-1] == 0 or len(q0) >= len(q1):
        return None
    factors = dup_qq_factor(q1, QQ)[1]
    if any(multiplicity != 1 for _, multiplicity in factors):
        return None
    numerator = [-a for a in q0]
    derivative = dup_diff(q1, 1, QQ)
    x = Dummy('x')
    result: Expr = number_from_fraction(sequence.terms(1)[0])
    for p, _ in factors:
        if len(p) < 2:
            continue
        # the residue at the roots of p: numerator/q1' modulo p, which must be a rational constant
        residue = dup_rem(dup_mul(dup_rem(numerator, p, QQ), dup_invert(dup_rem(derivative, p, QQ), p, QQ), QQ), p, QQ)
        if len(residue) > 1:
            return None
        c = residue[0] if residue else Fraction(0)
        base = add(*[number_from_fraction(a)*x**(len(p) - 1 - i) for i, a in enumerate(p)])
        result = result*(base/number_from_fraction(p[-1]))**number_from_fraction(c)
    return coefficient_asymptotic(result, x, n, order)


def _constant_coefficients(sequence: HolonomicSequence, n: Symbol) -> Optional[Expr]:
    """``sum(c_i*a(n + i)) = 0`` (``n >= start``): the generating function is
    ``P(x)/Q(x)``, ``Q = sum(c_i*x**(r - i))`` and ``P`` the terms of
    ``A(x)*Q(x)`` of degree below ``r + start``."""
    from sympy_extras.series.singularityanalysis import coefficient_asymptotic
    if any(len(p) > 1 for p in sequence.coefficients):
        return None
    c = [Fraction(p[0]) if p else Fraction(0) for p in sequence.coefficients]
    r = len(c) - 1
    size = r + sequence.start
    terms = sequence.terms(size)
    x = Dummy('x')
    q = [c[r - j] for j in range(r + 1)]     # q[j]: the coefficient of x**j
    p = [sum((terms[m]*q[j - m] for m in range(j + 1) if j - m <= r), Fraction(0)) for j in range(size)]
    numerator = add(*[number_from_fraction(a)*x**j for j, a in enumerate(p)])
    denominator = add(*[number_from_fraction(a)*x**j for j, a in enumerate(q)])
    return coefficient_asymptotic(numerator/denominator, x, n)
