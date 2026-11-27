r"""Asymptotic expansions at infinity of products of gamma functions:
Stirling's series.

For `z \to +\infty` [1]_

.. math::

    \log\Gamma(z) = (z - \tfrac12)\log z - z + \tfrac12\log(2\pi)
        + \sum_{k=1}^{K} \frac{B_{2k}}{2k(2k - 1)z^{2k-1}} + O(z^{-2K-1}).

A product of powers `\Gamma(a_i x + b_i)^{k_i}` (`a_i > 0`), of
exponentials `c_j^{s_j x + t_j}` and of powers of `x` therefore has the
logarithm `(\alpha x + \gamma)\log x + \beta x + \delta + \sum_m \nu_m
x^{-m}` with

.. math::

    \alpha = \sum k_i a_i, \quad \gamma = \sum k_i(b_i - \tfrac12), \quad
    \beta = \sum k_i(a_i\log a_i - a_i) + \sum s_j\log c_j,

so that the product is

.. math::

    x^{\alpha x + \gamma} e^{\beta x} C\,(1 + p_1/x + p_2/x^2 + \dots),
    \qquad C = \prod (\sqrt{2\pi}\,a_i^{b_i - 1/2})^{k_i} \prod c_j^{t_j},

the `p_m` being the coefficients of the exponential of the series of the
`\nu_m`. The logarithms are added *before* the exponential is taken: the
factors `x^{\alpha x}` and `e^{\beta x}` of the single gamma functions,
which have no power series, cancel in the central binomial coefficient
`\binom{2n}{n}/4^n = (\pi n)^{-1/2}(1 - 1/(8n) + \dots)` (`\alpha = \beta
= 0`). Binomial coefficients, factorials, rising and falling factorials
and beta functions are written with gamma functions first.

Examples
========

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import binomial, gamma
>>> from sympy_extras.series.stirling import stirling_series
>>> n = Symbol('n')
>>> stirling_series(binomial(2*n, n)/4**n, n, 2)
-1/(8*sqrt(pi)*n**(3/2)) + 1/(sqrt(pi)*sqrt(n)) + O(n**(-2), (n, oo))
>>> stirling_series(gamma(n), n, 2)
sqrt(2)*sqrt(pi)*n**(n - 1/2)*(1/(12*n) + 1 + O(n**(-2), (n, oo)))*exp(-n)

References
==========

.. [1] NIST Digital Library of Mathematical Functions, 5.11(i)
       (Poincaré-type expansions of the gamma function),
       https://dlmf.nist.gov/5.11
"""
from __future__ import annotations

from typing import Final, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.containers import Tuple
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Rational, number_from_fraction, oo, pi
from sympy_extras.core.order import order
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
from sympy_extras.functions.elementary.exponential import Exp, exp, log
from sympy_extras.functions.special.beta_functions import Beta
from sympy_extras.functions.special.gamma_functions import Gamma
from sympy_extras.functions.special.zeta_functions import bernoulli_number
from sympy_extras.ntheory.factor_ import factorint

__all__ = ['StirlingExpansion', 'has_gamma_functions', 'stirling_expansion', 'stirling_limit', 'stirling_series']

ZERO: Final[Expr] = Integer(0)
ONE: Final[Expr] = Integer(1)


class StirlingExpansion:
    """``x**(alpha*x + gamma)*exp(beta*x)*constant*rest*(sum(coefficients[m]/x**m)
    + O(x**(-len(coefficients))))`` at ``x = +oo``, ``rest`` being the
    factors without gamma functions which are not powers of ``x`` or
    exponentials of linear functions of it."""

    def __init__(self, alpha: Expr, beta: Expr, gamma: Expr, constant: Expr, rest: Expr, coefficients: list[Expr]) -> None:
        self.alpha: Final[Expr] = alpha
        self.beta: Final[Expr] = beta
        self.gamma: Final[Expr] = gamma
        self.constant: Final[Expr] = constant
        self.rest: Final[Expr] = rest
        self.coefficients: Final[list[Expr]] = coefficients

    @property
    def is_power_like(self) -> bool:
        """Whether there is no factor ``x**(alpha*x)`` or ``exp(beta*x)``."""
        return self.alpha == 0 and self.beta == 0

    def prefactor(self, x: Symbol) -> Expr:
        return x**(self.alpha*x + self.gamma)*exp(self.beta*x)*self.constant


def has_gamma_functions(e: Expr) -> bool:
    """Whether ``e`` has a gamma function or a function written with them
    (binomial coefficients, factorials, rising and falling factorials,
    beta functions)."""
    return e.has(Gamma, Factorial, Binomial, RisingFactorial, FallingFactorial, Beta)


def _linear(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(a, b)`` when ``e = a*x + b`` with ``a`` and ``b`` free of ``x``."""
    a = e.diff(x)
    if x in a.free_symbols:
        return None
    b = as_expr(e.subs(x, ZERO))
    if x in b.free_symbols or (e - a*x - b).expand() != 0:
        return None
    return a, b


def _log(c: Expr) -> Expr:
    """``log(c)``, that of a positive rational number by its prime
    factors: ``2*log(2) - log(4)`` must be seen to vanish."""
    if not isinstance(c, Rational) or c.p <= 0:
        return log(c)
    terms: list[Expr] = []
    for value, sign in ((c.p, 1), (c.q, -1)):
        for prime, multiplicity in factorint(value).items():
            terms.append(sign*multiplicity*log(Integer(prime)))
    return add(*terms)


def stirling_expansion(e: Expr, x: Symbol, n: int) -> Optional[StirlingExpansion]:
    """The expansion of the product ``e`` with ``n`` coefficients, ``None``
    when ``e`` is not a product of powers (with exponents free of ``x``)
    of gamma functions of ``a*x + b``, ``a`` a positive number, of which
    there is one at least, and of factors without gamma functions.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import gamma
    >>> from sympy_extras.series.stirling import stirling_expansion
    >>> x = Symbol('x')
    >>> found = stirling_expansion(gamma(x + 1)/gamma(x), x, 3)
    >>> found.alpha, found.beta, found.gamma, found.constant, found.coefficients
    (0, 0, 1, 1, [1, 0, 0])
    """
    if n < 1 or not has_gamma_functions(e):
        return None
    e = as_expr(e.rewrite(Gamma))
    if e.has(Factorial, Binomial, RisingFactorial, FallingFactorial, Beta):
        return None
    t = Dummy('t', positive=True)
    alpha: Expr = ZERO
    beta: Expr = ZERO
    gamma: Expr = ZERO
    constants: list[Expr] = []
    rest: list[Expr] = []
    #: the part of the logarithm which is analytic at t = 1/x = 0 and vanishes there
    analytic: list[Expr] = []
    found = False
    for factor in Mul.make_args(e):
        if x not in factor.free_symbols:
            constants.append(factor)
            continue
        base, exponent = factor.as_base_exp()
        if isinstance(factor, Exp):
            base, exponent = exp(ONE), as_expr(factor.args[0])
        if isinstance(base, Gamma) and x not in exponent.free_symbols:
            line = _linear(as_expr(base.args[0]), x)
            if line is None:
                return None
            a, b = line
            if a.free_symbols or a.is_positive is not True:
                return None
            found = True
            alpha = alpha + exponent*a
            beta = beta + exponent*(a*_log(a) - a)
            gamma = gamma + exponent*(b - Rational(1, 2))
            constants.append((sqrt(2*pi)*a**(b - Rational(1, 2)))**exponent)
            # (z - 1/2)*log(1 + b/(a*x)) - b, and Bernoulli's terms, with z = a/t + b
            series = (a/t + b - Rational(1, 2))*log(1 + b*t/a) - b
            for k in range(1, n//2 + 2):
                coefficient = number_from_fraction(bernoulli_number(2*k)/(2*k*(2*k - 1)))
                series = series + coefficient*t**(2*k - 1)/(a + b*t)**(2*k - 1)
            analytic.append(exponent*series)
            continue
        if factor.has(Gamma):
            return None
        line = _linear(exponent, x)
        if base == x and line is not None:
            alpha = alpha + line[0]
            gamma = gamma + line[1]
            continue
        if x not in base.free_symbols and base.is_positive is True and line is not None:
            beta = beta + line[0]*_log(base)
            constants.append(base**line[1])
            continue
        scale, variable = base.as_independent(x, as_Add=False)
        if variable == x and scale.is_positive is True and line is not None:
            # (c*x)**(s*x + t)
            alpha = alpha + line[0]
            gamma = gamma + line[1]
            beta = beta + line[0]*_log(scale)
            constants.append(scale**line[1])
            continue
        rest.append(factor)
    if not found:
        return None
    coefficients: list[Expr] = [ONE]
    if n > 1:
        try:
            expanded = add(*analytic).series(t, 0, n).removeO()
        except (NotImplementedError, ValueError, PoleError):
            return None
        nu: list[Expr] = [as_expr(expanded.coeff(t, m)) for m in range(n)]
        if nu[0] != 0 or add(*[nu[m]*t**m for m in range(n)]) != expanded:
            return None
        # the exponential of the series: m*p_m = sum(j*nu_j*p_(m-j), 1 <= j <= m)
        for m in range(1, n):
            coefficients.append((add(*[j*nu[j]*coefficients[m - j] for j in range(1, m + 1)])/m).expand())
    return StirlingExpansion(alpha.expand(), beta.expand(), gamma.expand(), mul(*constants), mul(*rest), coefficients)


def _is_product(e: Expr) -> bool:
    return not isinstance(e, Add)


def stirling_series(e: Expr, x: Symbol, n: int) -> Optional[Expr]:
    """The asymptotic series of a product with gamma functions at ``x =
    +oo`` up to ``O(x**(-n))``, relative to the factors ``x**(alpha*x +
    gamma)*exp(beta*x)`` when there are such; ``None`` when ``e`` is not
    such a product (:func:`stirling_expansion`) or the order of its other
    factors is not found.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import factorial, gamma
    >>> from sympy_extras.series.stirling import stirling_series
    >>> x = Symbol('x')
    >>> stirling_series(gamma(x + 1)/(x*gamma(x - 1)), x, 3)
    -1 + x + O(x**(-3), (x, oo))
    >>> stirling_series(factorial(x), x, 1)
    sqrt(2)*sqrt(pi)*x**(x + 1/2)*(1 + O(1/x, (x, oo)))*exp(-x)
    """
    if n < 1 or not _is_product(e) or not has_gamma_functions(e):
        return None
    remainder = order(1/x**n, Tuple(x, oo))
    first = stirling_expansion(e, x, 1)
    if first is None:
        return None
    if not first.is_power_like:
        found = stirling_expansion(e, x, n)
        if found is None:
            return None
        inner = add(*[c/x**m for m, c in enumerate(found.coefficients)]) + remainder
        return found.prefactor(x)*found.rest*inner
    # an ordinary expansion in powers of x: the terms down to x**(-n)
    lead: Expr = first.gamma
    if first.rest != 1:
        t = Dummy('t', positive=True)
        try:
            _, exponent = as_expr(first.rest.subs(x, 1/t)).leadterm(t)
        except (NotImplementedError, ValueError, PoleError):
            return None
        lead = lead - exponent
    if not isinstance(lead, Rational):
        found = stirling_expansion(e, x, n)
        if found is None:
            return None
        inner = add(*[c/x**m for m, c in enumerate(found.coefficients)]) + remainder
        return found.prefactor(x)*found.rest*inner
    count = max(1, -((-(n*lead.q + lead.p))//lead.q))
    if count > 40:
        return None
    found = stirling_expansion(e, x, count)
    if found is None:
        return None
    positive = Dummy(x.name, positive=True)
    truncated = found.constant*positive**found.gamma*as_expr(found.rest.subs(x, positive))*add(
        *[c/positive**m for m, c in enumerate(found.coefficients)])
    try:
        series = truncated.series(positive, oo, n)
    except (NotImplementedError, ValueError, PoleError):
        return None
    return as_expr(series.removeO().subs(positive, x)) + remainder


def stirling_limit(e: Expr, x: Symbol) -> Optional[Expr]:
    """The limit at ``x = +oo`` of a product with gamma functions from the
    first term of its expansion, ``None`` when it is not found: without
    the factors ``x**(alpha*x)`` and ``exp(beta*x)`` the limit of
    ``constant*x**gamma*rest``; with them and nothing else, 0 or an
    infinity by the signs of ``alpha``, then ``beta``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions import binomial, gamma
    >>> from sympy_extras.series.stirling import stirling_limit
    >>> n = Symbol('n')
    >>> stirling_limit(sqrt(n)*binomial(2*n, n)/4**n, n), stirling_limit(gamma(n)/3**n, n)
    (1/sqrt(pi), oo)
    """
    from sympy_extras.core.limits import Limit
    if not _is_product(e) or not has_gamma_functions(e):
        return None
    found = stirling_expansion(e, x, 1)
    if found is None:
        return None
    if found.is_power_like:
        equivalent = found.constant*x**found.gamma*found.rest
        if has_gamma_functions(equivalent):
            return None
        try:
            value = Limit(equivalent, x, oo).doit(deep=False)
        except (NotImplementedError, ValueError, PoleError):
            return None
        return None if value.has(Limit) else value
    if found.rest != 1 or found.constant.free_symbols or found.gamma.is_real is not True:
        return None
    constant = found.constant
    sign = 1 if constant.is_positive is True else -1 if constant.is_negative is True else 0
    if sign == 0:
        return None
    for rate in (found.alpha, found.beta):
        if rate == 0:
            continue
        if rate.is_positive is True:
            return Infinity() if sign > 0 else NegativeInfinity()
        if rate.is_negative is True:
            return ZERO
        return None
    return None
