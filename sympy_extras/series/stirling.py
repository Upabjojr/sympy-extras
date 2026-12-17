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
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.coreerrors import PoleError, UnknownSignError
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Rational, number_from_fraction, oo, pi
from sympy_extras.core.order import order
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
from sympy_extras.functions.elementary.complexes import sign
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.special.beta_functions import Beta
from sympy_extras.functions.special.gamma_functions import Gamma, LogGamma, gamma as gamma_function
from sympy_extras.functions.special.zeta_functions import bernoulli_number
from sympy_extras.ntheory.factor_ import factorint

__all__ = ['StirlingExpansion', 'has_gamma_functions', 'has_symbolic_powers', 'stirling_expansion', 'stirling_limit',
           'stirling_series', 'stirling_sum_limit']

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
    for value, side in ((c.p, 1), (c.q, -1)):
        for prime, multiplicity in factorint(value).items():
            terms.append(side*multiplicity*log(Integer(prime)))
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
    expansion = _product_expansion(e, x, n)
    return expansion[1] if expansion is not None and expansion[0] else None


def _product_expansion(e: Expr, x: Symbol, n: int) -> Optional[tuple[bool, StirlingExpansion]]:
    """Whether the product ``e`` has a gamma function of ``x``, and its
    expansion (:func:`stirling_expansion`), of the powers and the
    exponentials alone when it has none."""
    e = as_expr(e.rewrite(Gamma)) if has_gamma_functions(e) else e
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
            if a.is_positive is not True:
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
    coefficients: list[Expr] = [ONE] + [ZERO]*(n - 1)
    if n > 1 and found:
        del coefficients[1:]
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
    return found, StirlingExpansion(alpha.expand(), beta.expand(), gamma.expand(), mul(*constants), mul(*rest), coefficients)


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
    if e.has(LogGamma):
        e = _as_gammas(e, x)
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
    if found.rest != 1 or found.gamma.is_real is not True:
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
        if rate.free_symbols and rate.is_real is True:
            # (gamma(a*x)/gamma(x)**a, a > 0, is (a**a)**x: Gruntz's algorithm did not end)
            _sign_of(rate)
        return None
    return None


#: the most terms of Stirling's series written for the limit of a sum
_MOST_TERMS: Final = 13

#: the largest power of a logarithm in a term of a sum
_MOST_LOGARITHMS: Final = 6

#: a truncated expansion: the coefficients of ``x**p*log(x)**j`` by ``(p, j)``
_Expansion = dict[tuple[int, int], Expr]


class _Undetermined(Exception):
    """The engine does not decide the limit."""


class _Scale:
    """``x**(alpha*x)*exp(beta*x)*x**gamma*(sum of expansion[p, j]*x**p*log(x)**j
    + o(x**known))``, the last up to powers of ``log(x)``."""

    def __init__(self, alpha: Expr, beta: Expr, gamma: Expr, expansion: _Expansion, known: int) -> None:
        self.alpha: Final[Expr] = alpha
        self.beta: Final[Expr] = beta
        self.gamma: Final[Expr] = gamma
        self.expansion: Final[_Expansion] = expansion
        #: the terms below ``x**known`` are not all there, the others are
        self.known: Final[int] = known


def _product(first: _Expansion, second: _Expansion, depth: int) -> _Expansion:
    """The product of two expansions, of which the first ``depth`` powers
    of ``x`` are known."""
    if not first or not second:
        return {}
    top = max(p for p, _ in first) + max(p for p, _ in second)
    found: _Expansion = {}
    for (p, j), c in first.items():
        for (q, k), d in second.items():
            if p + q > top - depth:
                found[p + q, j + k] = found.get((p + q, j + k), ZERO) + c*d
    return found


def _taylor(e: Expr, t: Dummy, n: int) -> list[Expr]:
    """The first ``n`` Taylor coefficients at ``t = 0``."""
    try:
        expanded = as_expr(e.series(t, 0, n).removeO()).expand()
    except (NotImplementedError, ValueError, PoleError):
        raise _Undetermined
    found = [as_expr(expanded.coeff(t, m)) for m in range(n)]
    if any(t in c.free_symbols for c in found) or (add(*[c*t**m for m, c in enumerate(found)]) - expanded).expand() != 0:
        raise _Undetermined
    return found


def _positive_line(e: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(a, b)`` when ``e = a*x + b`` with ``a > 0``."""
    line = _linear(e, x)
    return line if line is not None and line[0].is_positive is True else None


def _positive_polynomial(e: Expr, x: Symbol) -> Optional[tuple[Expr, int, Expr]]:
    """``(a, d, r)`` when ``e`` is the polynomial ``a*x**d*(1 + r(1/x))``
    with ``a > 0``, ``d > 0`` and a polynomial ``r``, ``r(0) = 0``,
    written in the variable ``x`` itself."""
    line = _positive_line(e, x)
    if line is not None:
        return line[0], 1, line[1]/line[0]*x
    if not e.is_polynomial(x):
        return None
    from sympy_extras.polys.polytools import Poly
    coefficients = Poly(e, x).all_coeffs()
    degree = len(coefficients) - 1
    if not 0 < degree <= _MOST_TERMS or coefficients[0].is_positive is not True:
        return None
    return coefficients[0], degree, add(*[c/coefficients[0]*x**m for m, c in enumerate(coefficients) if m])


def has_symbolic_powers(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is a sum, or a product with a sum, with a power of a
    function of ``x`` whose exponent is an expression in the parameters or
    an irrational number: the order of its terms depends on it."""
    return any(isinstance(node, Pow) and node.base.has(x) and not node.exp.has(x) and not isinstance(node.exp, Rational)
               for part in Mul.make_args(e) if isinstance(part, Add) for node in part.atoms(Pow))


def _logarithm_expansion(node: Expr, x: Symbol, n: int) -> Optional[_Expansion]:
    """``log(a*x + b)`` and ``loggamma(a*x + b)``, ``a > 0``, to ``n``
    powers of ``x``; ``None`` for another function."""
    if not isinstance(node, (Log, LogGamma)):
        return None
    line = _positive_line(as_expr(node.args[0]), x)
    if line is None:
        return None
    a, b = line
    t = Dummy('t', positive=True)
    found: _Expansion
    if isinstance(node, Log):
        found = {(0, 1): ONE, (0, 0): _log(a)}
        for m, c in enumerate(_taylor(log(1 + b*t/a), t, n)):
            if m and c != 0:
                found[-m, 0] = c
        return found
    half = Rational(1, 2)
    found = {(1, 1): a, (0, 1): b - half, (1, 0): a*_log(a) - a, (0, 0): (b - half)*_log(a) + log(2*pi)/2}
    series = (a/t + b - half)*log(1 + b*t/a) - b
    for k in range(1, n//2 + 2):
        coefficient = number_from_fraction(bernoulli_number(2*k)/(2*k*(2*k - 1)))
        series = series + coefficient*t**(2*k - 1)/(a + b*t)**(2*k - 1)
    for m, c in enumerate(_taylor(series, t, max(n - 1, 1))):
        if c != 0:
            found[-m, 0] = found.get((-m, 0), ZERO) + c
    return found


def _scale(term: Expr, x: Symbol, n: int) -> _Scale:
    """The expansion of a product of gamma functions and their
    logarithms, of logarithms and powers of linear functions and of
    exponentials, to ``n`` powers of ``x``."""
    leading = _product_expansion(term, x, n)
    if leading is None:
        raise _Undetermined
    _, first = leading
    if not first.alpha.is_number or not first.beta.is_number or first.alpha.is_real is not True \
            or first.beta.is_real is not True:
        raise _Undetermined
    gamma = first.gamma
    expansion: _Expansion = {(-m, 0): first.constant*c for m, c in enumerate(first.coefficients)}
    for factor in Mul.make_args(first.rest):
        if factor == 1:
            continue
        base, exponent = factor.as_base_exp()
        logarithm = _logarithm_expansion(base, x, n)
        if logarithm is not None:
            if not isinstance(exponent, Integer) or not 0 < exponent.p <= _MOST_LOGARITHMS:
                raise _Undetermined
            for _ in range(exponent.p):
                expansion = _product(expansion, logarithm, n)
            continue
        form = _positive_polynomial(base, x)
        if form is None or x in exponent.free_symbols:
            raise _Undetermined
        t = Dummy('t', positive=True)
        a, degree, rest = form
        powers = _taylor(exp(exponent*log(1 + as_expr(rest.subs(x, t)))), t, n)
        expansion = _product(expansion, {(-m, 0): a**exponent*c for m, c in enumerate(powers)}, n)
        gamma = gamma + degree*exponent
    top = max((p for p, _ in expansion), default=0)
    return _Scale(first.alpha, first.beta, gamma.expand(), expansion, top - n + 1)


def _sign_of(e: Expr) -> int:
    """The sign of a real number, or of an expression in the parameters:
    ``NotImplementedError`` names the one which is not known."""
    if e.is_positive is True:
        return 1
    if e.is_negative is True:
        return -1
    from sympy_extras.core.limits import hidden_zero
    if e.is_zero is True or hidden_zero(e):
        return 0
    if not e.free_symbols:
        raise _Undetermined
    raise UnknownSignError('Result depends on the sign of %s' % (_without_positive_factors(e),))


def _without_positive_factors(e: Expr) -> Expr:
    """An expression of the sign of ``e``, without its factors which are
    known to be positive."""
    from sympy_extras.polys.polytools import factor
    return mul(*[part for part in Mul.make_args(factor(e)) if part.is_positive is not True])


def _vanishes(e: Expr) -> bool:
    """Whether a coefficient is zero."""
    from sympy_extras.core.limits import hidden_zero
    from sympy_extras.simplify.simplify import simplify
    total = e.expand()
    if total == 0 or hidden_zero(total):
        return True
    if not total.free_symbols or total.is_polynomial() or total.is_zero is False:
        return False
    return simplify(total) == 0


def _as_gammas(e: Expr, x: Symbol) -> Expr:
    """``e`` with ``exp(k*loggamma(a*x + b) + r)``, ``a > 0``, written
    ``gamma(a*x + b)**k*exp(r)``."""
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Exp):
        if not node.has(LogGamma):
            continue
        rest: list[Expr] = []
        factors: list[Expr] = []
        for term in Add.make_args(as_expr(node.args[0]).expand()):
            constant, function = term.as_independent(x, as_Add=False)
            if isinstance(function, LogGamma) and _positive_line(as_expr(function.args[0]), x) is not None:
                factors.append(gamma_function(as_expr(function.args[0]))**constant)
            else:
                rest.append(term)
        if factors:
            rules[node] = mul(*factors)*exp(add(*rest))
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def stirling_sum_limit(e: Expr, x: Symbol) -> Optional[Expr]:
    """The limit at ``x = +oo`` of a sum of products with gamma functions
    and their logarithms, of logarithms and powers of linear functions of
    ``x``, and of exponentials, from the expansions of the terms with the
    largest factor ``x**(alpha*x)*exp(beta*x)``: that of the first term
    ``c*x**r*log(x)**j`` whose coefficient does not vanish. ``None`` when
    it is not found; ``NotImplementedError`` when it depends on a sign
    which the assumptions of the parameters do not decide. Gruntz's
    algorithm took 7 s for ``gamma(x + 1/2)/gamma(x) - sqrt(x)``, did not
    end for ``gamma(x + pi)/gamma(x) - x**pi`` and had the limit 0 for
    ``gamma(x + c)/gamma(x) - x**c`` with every ``c > 0``. The sums of
    powers alone are taken when an exponent is not a rational number
    (:func:`has_symbolic_powers`): ``(x + 1)**p - x**p``, of which
    Gruntz's algorithm does not order the terms, has the first term
    ``p*x**(p - 1)``.

    Examples
    ========

    >>> from sympy_extras.core import Rational, Symbol, pi
    >>> from sympy_extras.functions import gamma, log, loggamma
    >>> from sympy_extras.series.stirling import stirling_sum_limit
    >>> x, b = Symbol('x'), Symbol('b', positive=True)
    >>> stirling_sum_limit(gamma(x + 2)/gamma(x) - x**2 - x, x)
    0
    >>> stirling_sum_limit(x**Rational(2, 3)*(gamma(x + Rational(1, 3))/gamma(x) - x**Rational(1, 3)), x)
    -1/9
    >>> stirling_sum_limit(gamma(x + pi)/gamma(x) - x**pi, x)
    oo
    >>> stirling_sum_limit(x*(loggamma(x + b) - loggamma(x) - b*log(x)), x)
    b**2/2 - b/2
    >>> stirling_sum_limit((x + b)**(1 + b) - x**(1 + b), x)
    oo
    """
    expanded = _as_gammas(e, x).expand()
    if not isinstance(expanded, Add) or not (has_gamma_functions(expanded) or expanded.has(LogGamma)
                                             or has_symbolic_powers(expanded, x)):
        return None
    if any(x in as_expr(node.args[0]).free_symbols and _positive_line(as_expr(node.args[0]), x) is None
           for node in expanded.atoms(LogGamma)):
        return None
    terms: list[Expr] = []
    others: list[Expr] = []
    for term in expanded.args:
        part = as_expr(term)
        try:
            _scale(part, x, 1)
        except _Undetermined:
            if has_gamma_functions(part) or part.has(LogGamma):
                return None
            others.append(part)
        else:
            terms.append(part)
    value = _limit_of_terms(terms, x)
    if value is None or not others:
        return value
    from sympy_extras.core.limits import Limit, limit
    try:
        rest = limit(add(*others), x, oo)
    except (NotImplementedError, ValueError, PoleError):
        return None
    if rest.has(Limit) or rest.is_finite is not True or rest.has(x):
        return None
    return value + rest


def _limit_of_terms(terms: list[Expr], x: Symbol) -> Optional[Expr]:
    """:func:`stirling_sum_limit` of a sum all of whose ``terms`` have an
    expansion."""
    expanded = add(*terms)
    if not terms:
        return None
    n = 2
    try:
        while n <= _MOST_TERMS:
            found = _sum_limit([_scale(term, x, n) for term in terms])
            if found is not None:
                return found
            n = min(2*n, _MOST_TERMS) if n < _MOST_TERMS else n + 1
    except _Undetermined:
        return None
    if expanded.has(LogGamma):
        return None
    from sympy_extras.simplify.gammasimp import gammasimp
    return ZERO if gammasimp(expanded).expand() == 0 else None


def _sum_limit(scales: list[_Scale]) -> Optional[Expr]:
    """The limit of the sum of the expansions, ``None`` when the terms
    which are known do not decide it."""
    alpha, beta = scales[0].alpha, scales[0].beta
    for scale in scales[1:]:
        rate = _sign_of(scale.alpha - alpha) or _sign_of(scale.beta - beta)
        if rate > 0:
            alpha, beta = scale.alpha, scale.beta
    growth = _sign_of(alpha) or _sign_of(beta)
    if growth < 0:
        return ZERO
    leading = [scale for scale in scales if _sign_of(scale.alpha - alpha) == 0 and _sign_of(scale.beta - beta) == 0]
    coefficients: dict[tuple[Expr, int], Expr] = {}
    for scale in leading:
        for (p, j), c in scale.expansion.items():
            key = ((scale.gamma + p).expand(), j)
            coefficients[key] = coefficients.get(key, ZERO) + c
    nonzero = {key: c for key, c in coefficients.items() if not _vanishes(c)}
    bounds = _distinct([(scale.gamma + scale.known).expand() for scale in leading])
    if not nonzero:
        # (a term below x**known is at most x**(known - 1) times powers of the logarithm)
        return ZERO if growth == 0 and all(_sign_of(bound - 1) < 0 for bound in bounds) else None
    top = _largest(_distinct([exponent for exponent, _ in nonzero]))
    if growth == 0 and top.is_negative is True:
        return ZERO if all(_sign_of(bound - 1) < 0 for bound in bounds) else None
    if any(_sign_of(top - bound) < 0 for bound in bounds):
        return None
    power = max(j for exponent, j in nonzero if _sign_of(exponent - top) == 0)
    total = add(*[c for (exponent, j), c in nonzero.items() if j == power and _sign_of(exponent - top) == 0])
    total = total.expand()
    if growth == 0:
        order_ = _sign_of(top)
        if order_ < 0:
            return ZERO
        if order_ == 0 and power == 0:
            return total
    if total.is_positive is True:
        return Infinity()
    if total.is_negative is True:
        return NegativeInfinity()
    if not total.free_symbols:
        raise _Undetermined
    return Infinity()*sign(_without_positive_factors(total))


def _distinct(values: list[Expr]) -> list[Expr]:
    found: list[Expr] = []
    for value in values:
        if value not in found:
            found.append(value)
    return found


def _largest(values: list[Expr]) -> Expr:
    """The largest of the exponents."""
    largest = values[0]
    for value in values[1:]:
        if _sign_of((value - largest).expand()) > 0:
            largest = value
    return largest
