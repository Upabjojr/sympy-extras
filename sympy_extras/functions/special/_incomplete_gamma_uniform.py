"""Expansions of the incomplete gamma functions as both arguments go to
``+oo`` together (``uppergamma(x + 1, x)``, ``lowergamma(x, 2*x)`` at
``x = oo``), for the series and the leading terms of
:class:`~sympy_extras.functions.special.gamma_functions.UpperGamma` and
:class:`~sympy_extras.functions.special.gamma_functions.LowerGamma`.

The regime is read from ``tau``, the limit of ``(z - a)/sqrt(2*a)``:

- ``tau = +oo`` or ``-oo`` (the argument ``z`` leaves the parameter ``a``
  by more than ``sqrt(a)``, in particular ``z/a`` tends to a number other
  than 1): the expansions in powers of ``a/(z - a)**2`` ([DLMF]_ 8.11.6,
  8.11.7)::

      uppergamma(a, z) = z**a*exp(-z)/(z - a)*sum((-a)**k*b_k(lambda)/(z - a)**(2*k))    (z > a)
      lowergamma(a, z) = -z**a*exp(-z)/(z - a)*sum(...)                                 (z < a)

  whose terms decrease as the powers of ``(a + z)/(z - a)**2`` (as those of
  ``a/(z - a)**2`` for a bounded ``lambda``, of ``1/z`` as ``lambda``
  grows: ``b_k`` is ``k!*lambda**k`` plus lower powers)

  with ``lambda = z/a``, ``b_0 = 1``, ``b_k = lambda*(1 - lambda)*b_(k-1)' +
  (2*k - 1)*lambda*b_(k-1)`` (8.11.9); the other function is ``gamma(a)``
  (Stirling's series) minus it (8.2.3). The derivation (Watson's lemma on
  ``int_0^oo exp(-(z - a)*u - a*(u**2/2 - u**3/3 + ...))``) holds as long
  as ``a/(z - a)**2`` tends to 0, which is what ``tau = +-oo`` says.
- ``tau`` finite (the transition region): Temme's normal variable
  ``eta``, ``eta**2/2 = lambda - 1 - log(lambda)`` with the sign of
  ``lambda - 1`` ([DLMF]_ 8.12.1), turns the integral into ``a**a*exp(-a)*
  int_eta^oo exp(-a*u**2/2)*f(u) du`` with ``f(u) = u/s(u)``, ``s`` the
  inverse of ``u**2/2 = s - log(1 + s)`` (Temme's representation behind
  8.12.3-8.12.8). Integrating the power series of ``f`` term by term
  gives, with ``w = eta*sqrt(a/2)`` (tending to ``tau``)::

      uppergamma(a, z) = a**(a - 1/2)*exp(-a)*sum(f_j*a**(-j/2)*I_j(sqrt(2)*w))
      lowergamma(a, z) = a**(a - 1/2)*exp(-a)*sum(f_j*a**(-j/2)*(-1)**j*I_j(-sqrt(2)*w))

  where ``I_j(t) = int_t^oo exp(-v**2/2)*v**j dv``: ``I_0(t) =
  sqrt(pi/2)*erfc(t/sqrt(2))``, ``I_1(t) = exp(-t**2/2)``, ``I_j(t) =
  t**(j - 1)*exp(-t**2/2) + (j - 1)*I_(j-2)(t)``. ``f = 1 - u/3 + u**2/12 -
  2*u**3/135 + ...``, and the first terms at ``w = 0`` are those of
  ``uppergamma(a, a) = a**(a - 1)*exp(-a)*(sqrt(pi/2)*sqrt(a) - 1/3 +
  sqrt(2*pi)/(24*sqrt(a)) + ...)`` (8.11.12). The expansion is uniform in
  ``w`` on bounded sets; both functions are written as their own sums,
  so that neither is a difference of two large numbers.

The coefficients ``f_j`` and those of ``eta`` as a series in ``lambda -
1`` are computed exactly (reversion of power series over the rationals).
``None`` is returned (the caller refuses) when an argument is not real for
a real variable, does not tend to ``+oo``, or when ``tau`` or the leading
powers are not found.

References
==========

.. [DLMF] F. W. J. Olver et al. (eds.), *NIST Digital Library of
   Mathematical Functions*, https://dlmf.nist.gov, 8.11, 8.12.
.. [Temme] N. M. Temme, The asymptotic expansion of the incomplete gamma
   functions, SIAM J. Math. Anal. 10 (1979), 757-766.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from typing import Optional

from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Rational, number_from_fraction, pi
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.symbol import Symbol

__all__ = ['normal_form_coefficients', 'tail_polynomials', 'tail_body', 'transition_body', 'both_at_infinity',
           'both_at_infinity_leading']

ZERO = Integer(0)
ONE = Integer(1)
HALF = Rational(1, 2)
MINUS_ONE = Integer(-1)


def _product(p: list[Fraction], q: list[Fraction], count: int) -> list[Fraction]:
    result = [Fraction(0)] * count
    for i, c in enumerate(p[:count]):
        if c == 0:
            continue
        for k, d in enumerate(q[:count - i]):
            result[i + k] += c * d
    return result


@lru_cache(maxsize=None)
def normal_form_coefficients(count: int) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]:
    """The coefficients of ``eta = sum(e_i*mu**i)`` (``mu = lambda - 1``,
    ``eta**2/2 = mu - log(1 + mu)``) and of ``f(u) = u/s(u) =
    sum(f_j*u**j)``, ``count`` of each.

    >>> from sympy_extras.functions.special._incomplete_gamma_uniform import normal_form_coefficients
    >>> eta, f = normal_form_coefficients(5)
    >>> [str(c) for c in eta], [str(c) for c in f]
    (['0', '1', '-1/3', '7/36', '-73/540'], ['1', '-1/3', '1/12', '-2/135', '1/864'])
    """
    size = count + 2
    # 2*(mu - log(1 + mu))/mu**2 = sum(2*(-1)**k*mu**(k - 2)/k, k >= 2), and eta = mu*sqrt(that)
    inner = [Fraction(2 * (-1)**k, k) for k in range(2, size + 2)]
    root = [Fraction(0)] * size
    root[0] = Fraction(1)
    for k in range(1, size):
        root[k] = (inner[k] - sum((root[i] * root[k - i] for i in range(1, k)), Fraction(0))) / 2
    eta = [Fraction(0)] + root[:size - 1]
    # s(u), the inverse series of eta(mu): the coefficient of u**k fixed so that eta(s(u)) = u
    s = [Fraction(0), Fraction(1)] + [Fraction(0)] * (size - 2)
    for k in range(2, size):
        composed = [Fraction(0)] * size
        power = [Fraction(1)] + [Fraction(0)] * (size - 1)
        for i in range(1, k + 1):
            power = _product(power, s, size)
            if eta[i] != 0:
                for m in range(size):
                    composed[m] += eta[i] * power[m]
        s[k] = -composed[k]
    # f(u) = u/s(u) = 1/(s(u)/u)
    quotient = s[1:] + [Fraction(0)]
    f = [Fraction(0)] * size
    f[0] = Fraction(1)
    for k in range(1, size):
        f[k] = -sum((quotient[i] * f[k - i] for i in range(1, k + 1)), Fraction(0))
    return tuple(eta[:count]), tuple(f[:count])


@lru_cache(maxsize=None)
def tail_polynomials(count: int) -> tuple[tuple[Fraction, ...], ...]:
    """The coefficients of ``b_0(lambda), ..., b_(count - 1)(lambda)``
    ([DLMF]_ 8.11.9: ``b_0 = 1``, ``b_k = lambda*(1 - lambda)*b_(k-1)' +
    (2*k - 1)*lambda*b_(k-1)``), lowest degree first.

    >>> from sympy_extras.functions.special._incomplete_gamma_uniform import tail_polynomials
    >>> [[str(c) for c in p] for p in tail_polynomials(4)]
    [['1'], ['0', '1'], ['0', '1', '2'], ['0', '1', '8', '6']]
    """
    polynomials: list[tuple[Fraction, ...]] = [(Fraction(1),)]
    for k in range(1, count):
        previous = polynomials[-1]
        derivative = [i * previous[i] for i in range(1, len(previous))]
        new = [Fraction(0)] * (len(previous) + 2)
        for i, c in enumerate(derivative):
            new[i + 1] += c
            new[i + 2] -= c
        for i, c in enumerate(previous):
            new[i + 1] += (2 * k - 1) * c
        while len(new) > 1 and new[-1] == 0:
            new.pop()
        polynomials.append(tuple(new))
    return tuple(polynomials[:count])


def _polynomial(coefficients: tuple[Fraction, ...], t: Expr) -> Expr:
    return add(*[mul(number_from_fraction(c), pow(t, Integer(i))) for i, c in enumerate(coefficients) if c != 0])


def _real_for_real_x(e: Expr, x: Symbol) -> bool:
    from sympy_extras.core.symbol import Dummy
    t = Dummy('t', positive=True)
    moved = e.subs(x, t)
    return isinstance(moved, Expr) and moved.is_extended_real is True


def _exponent(e: Expr, x: Symbol, logx: Optional[Expr]) -> Optional[Rational]:
    """The exponent of the leading term ``c*x**e`` of ``e``, a rational
    number, with a coefficient free of ``x``; ``None`` otherwise."""
    from sympy_extras.core.coreerrors import PoleError
    try:
        c, ex = e.leadterm(x, logx=logx)
    except (ValueError, NotImplementedError, PoleError):
        return None
    if c.has(x) or not isinstance(ex, Rational):
        return None
    return ex


def _regime(a: Expr, z: Expr, x: Symbol) -> Optional[Expr]:
    """``tau``, the limit of ``(z - a)/sqrt(2*a)`` as ``x`` goes to ``0+``,
    when ``a`` and ``z`` are real there and tend to ``+oo``: ``oo``,
    ``-oo`` or a real number; ``None`` otherwise."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import Limit, limit
    if not a.has(x) or not z.has(x) or not _real_for_real_x(a, x) or not _real_for_real_x(z, x):
        return None
    try:
        if not isinstance(limit(a, x, ZERO, '+'), Infinity) or not isinstance(limit(z, x, ZERO, '+'), Infinity):
            return None
        tau = limit(div(sub(z, a), sqrt(mul(Integer(2), a))), x, ZERO, '+')
    except (NotImplementedError, PoleError, ValueError, TypeError):
        return None
    if isinstance(tau, (Infinity, NegativeInfinity)):
        return tau
    if isinstance(tau, Limit) or tau.has(x) or tau.is_extended_real is not True or tau.is_finite is not True:
        return None
    return tau


def _expanded(body: Expr, big: Expr, count: int, x: Symbol, logx: Optional[Expr]) -> Optional[Expr]:
    """``body + O(big**(-count))`` with ``body`` expanded in ``x`` so far
    (``big`` going to infinity as a power of ``x``); ``None`` when the
    expansion does not reach that order. The order of the series is read
    from the expansion itself: the series of ``exp`` of an argument in
    half-integer powers stops before the order asked (``sqrt(x)*exp(-w**2)``
    to ``O(x**2)`` came back as ``O(x)``), and a bound added after
    ``removeO`` would have claimed terms which were not there."""
    from sympy_extras.core.order import order
    e = _exponent(big, x, logx)
    if e is None or e >= 0:
        return None
    target = Fraction(count) * Fraction(-e.p, e.q)
    bound = order(pow(big, Integer(-count)), x)
    first = max(1, -((-target.numerator) // target.denominator))
    for attempt in range(1, 5):
        found = body._eval_nseries(x, first * attempt + attempt - 1, logx, ZERO)
        got = found.getn()
        if got is None:
            return add(found, bound)
        if isinstance(got, Rational) and Fraction(got.p, got.q) >= target:
            return add(found.removeO(), bound)
    return None


def _stirling_leading(a: Expr) -> Expr:
    from sympy_extras.functions.elementary.exponential import exp
    return mul(sqrt(mul(Integer(2), pi)), pow(a, sub(a, HALF)), exp(mul(MINUS_ONE, a)))


def tail_body(a: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """``sum((-a)**k*b_k(z/a)/(z - a)**(2*k)) + O(...)`` to the relative
    order ``x**n``: ``uppergamma(a, z)`` (``z`` above ``a``) or
    ``-lowergamma(a, z)`` (``z`` below) divided by ``z**a*exp(-z)/(z - a)``
    ([DLMF]_ 8.11.6, 8.11.7); ``None`` when the powers are not found."""
    d = sub(z, a)
    # (the terms decrease as powers of (a + z)/(z - a)**2: as a/(z - a)**2 for a bounded z/a, as 1/z where z/a
    # grows, b_k(lambda) being k!*lambda**k + ...)
    ratio = div(pow(d, Integer(2)), add(a, z))
    e = _exponent(ratio, x, None)
    if e is None or e >= 0:
        return None
    count = max(1, -((-n * e.q) // (-e.p)))  # ceil(n/(-e))
    lam = div(z, a)
    terms = [div(mul(pow(mul(MINUS_ONE, a), Integer(k)), _polynomial(b, lam)), pow(d, Integer(2 * k)))
             for k, b in enumerate(tail_polynomials(count))]
    return _expanded(add(*terms), ratio, count, x, logx)


#: a truncated power series in ``x``: the coefficients of the powers, fractions below the order
Terms = dict[Fraction, Expr]


def _terms_of(e: Expr, x: Symbol, target: Fraction, logx: Optional[Expr]) -> Optional[Terms]:
    """The series of ``e`` in ``x`` below ``x**target`` as a dictionary of
    the powers, with coefficients free of ``x``; ``None`` when it does not
    reach that order or has other terms (logarithms)."""
    from sympy_extras.core.expr import terms_of
    found = e._eval_nseries(x, -((-target.numerator) // target.denominator) + 1, logx, ZERO)
    got = found.getn()
    if got is not None and (not isinstance(got, Rational) or Fraction(got.p, got.q) < target):
        return None
    result: Terms = {}
    for term in terms_of(found.removeO()):
        c, p = term.as_coeff_exponent(x)
        if c.has(x) or not isinstance(p, Rational):
            return None
        power = Fraction(p.p, p.q)
        if power < target:
            result[power] = add(result.get(power, ZERO), c)
    return result


def _times(f: Terms, g: Terms, target: Fraction) -> Terms:
    result: Terms = {}
    for p, c in f.items():
        for q, d in g.items():
            if p + q < target:
                result[p + q] = add(result.get(p + q, ZERO), mul(c, d))
    return result


def _plus(f: Terms, g: Terms, factor: Expr = ONE) -> Terms:
    result = dict(f)
    for p, c in g.items():
        result[p] = add(result.get(p, ZERO), mul(factor, c))
    return result


def _scaled(f: Terms, factor: Expr) -> Terms:
    return {p: mul(factor, c) for p, c in f.items()}


def _taylor(coefficients: list[Expr], small: Terms, target: Fraction) -> Terms:
    """``sum(coefficients[k]*small**k)`` truncated, ``small`` of positive
    powers only."""
    result: Terms = {ZERO_POWER: coefficients[0]}
    power: Terms = {ZERO_POWER: ONE}
    for c in coefficients[1:]:
        power = _times(power, small, target)
        if not power:
            break
        result = _plus(result, power, c)
    return result


ZERO_POWER = Fraction(0)


def _bracket_terms(lower: bool, a: Expr, w: Expr, scale: Expr, count: int, f_c: tuple[Fraction, ...],
                   x: Symbol, target: Fraction, logx: Optional[Expr]) -> Optional[Expr]:
    """``scale*sum(f_j*a**(-j/2)*I_j(+-sqrt(2)*w)) + O(x**target)`` by
    truncated power series: ``w = w0 + d`` with ``d`` small, ``erfc(w0 +
    d)`` by its Taylor series (the derivatives ``-2/sqrt(pi)*(-1)**(k -
    1)*H_(k-1)(w0)*exp(-w0**2)``, Hermite polynomials), ``exp(-w**2) =
    exp(-w0**2)*exp(-2*w0*d - d**2)``: the expansion of ``erfc`` and
    ``exp`` of the whole series by the core took minutes (the powers of a
    sum expanded in full before the truncation). ``None`` when a series
    has other terms than powers of ``x``."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.elementary.exponential import exp
    from .error_functions import erfc
    series_w = _terms_of(w, x, target, logx)
    root = _terms_of(pow(a, Rational(-1, 2)), x, target, logx)
    unit: Terms = {ZERO_POWER: ONE}
    factor = _terms_of(scale, x, target, logx) if scale != ONE else unit
    if series_w is None or root is None or factor is None or any(p < 0 for p in series_w) \
            or any(p < 0 for p in root) or any(p < 0 for p in factor):
        return None
    if lower:
        series_w = _scaled(series_w, MINUS_ONE)
    w0 = series_w.get(ZERO_POWER, ZERO)
    small = {p: c for p, c in series_w.items() if p != ZERO_POWER}
    # the number of powers of d which reach below x**target
    smallest = min(small) if small else target
    degree = int(target / smallest) + 1 if smallest > 0 else 0
    # exp(-w**2) = exp(-w0**2)*exp(-(2*w0*d + d**2))
    exponent = _plus(_scaled(small, mul(Integer(-2), w0)), _times(small, small, target), MINUS_ONE)
    decay = _scaled(_taylor([div(ONE, factorial(Integer(k))) for k in range(degree + 1)], exponent, target),
                    exp(mul(MINUS_ONE, pow(w0, Integer(2)))))
    # erfc(w0 + d): the Hermite polynomials at w0
    hermite: list[Expr] = [ONE, mul(Integer(2), w0)]
    while len(hermite) < degree + 1:
        k = len(hermite) - 1
        hermite.append(sub(mul(Integer(2), w0, hermite[k]), mul(Integer(2 * k), hermite[k - 1])))
    front = mul(Integer(-2), pow(sqrt(pi), MINUS_ONE), exp(mul(MINUS_ONE, pow(w0, Integer(2)))))
    taylor: list[Expr] = [erfc(w0)] + [div(mul(front, Integer((-1)**(k - 1)), hermite[k - 1]), factorial(Integer(k)))
                                       for k in range(1, degree + 1)]
    integrals: list[Terms] = [_scaled(_taylor(taylor, small, target), sqrt(div(pi, Integer(2)))), decay]
    t = _scaled(series_w, sqrt(Integer(2)))
    power_t: Terms = {ZERO_POWER: ONE}
    for j in range(2, count):
        power_t = _times(power_t, t, target)
        integrals.append(_plus(_times(power_t, decay, target), integrals[j - 2], Integer(j - 1)))
    bracket: Terms = {}
    power_root: Terms = {ZERO_POWER: ONE}
    for j in range(count):
        if j:
            power_root = _times(power_root, root, target)
        if f_c[j] != 0:
            c = number_from_fraction(f_c[j] * (-1)**j if lower else f_c[j])
            bracket = _plus(bracket, _times(power_root, integrals[j], target), c)
    bracket = _times(factor, bracket, target)
    return add(*[mul(c, pow(x, number_from_fraction(p))) for p, c in sorted(bracket.items())],
               order(pow(x, number_from_fraction(target)), x))


def transition_body(lower: bool, a: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr],
                    scale: Expr = ONE) -> Optional[Expr]:
    """``scale*sum(f_j*a**(-j/2)*I_j(+-sqrt(2)*w)) + O(...)`` (module
    docstring) to the relative order ``x**n``: ``scale`` times
    ``uppergamma(a, z)`` (``lowergamma`` with ``lower``) divided by ``a**(a
    - 1/2)*exp(-a)``, for ``z`` within ``O(sqrt(a))`` of ``a`` and a
    ``scale`` tending to a constant other than zero; ``None`` when the
    powers are not found."""
    from sympy_extras.functions.elementary.exponential import exp
    from .error_functions import erfc
    e_a = _exponent(a, x, None)
    if e_a is None or e_a >= 0:
        return None
    mu = div(sub(z, a), a)
    terms_eta = 0
    if mu.is_zero is not True:
        e_mu = _exponent(mu, x, None)
        if e_mu is None or e_mu <= 0:
            return None
        # sqrt(a)*mu**(P + 1) is at most x**n: (P + 1)*e_mu + e_a/2 >= n
        needed = (Fraction(n) - Fraction(e_a.p, 2 * e_a.q)) / Fraction(e_mu.p, e_mu.q)
        terms_eta = max(1, -((-needed.numerator) // needed.denominator))
    # a**(-M/2) at most x**n: M >= 2*n/(-e_a)
    count = max(1, -((-2 * n * e_a.q) // (-e_a.p)))
    eta_c, f_c = normal_form_coefficients(max(count, terms_eta + 1) + 1)
    eta = add(*[mul(number_from_fraction(eta_c[i]), pow(mu, Integer(i))) for i in range(1, terms_eta + 1)])
    w = mul(sqrt(div(a, Integer(2))), eta)
    # (the terms of w beyond the order of the body do not reach it: the functions of w have bounded derivatives
    # where w tends to tau/sqrt(2))
    target = Fraction(count) * Fraction(-e_a.p, 2 * e_a.q)
    fast = _bracket_terms(lower, a, w, scale, count, f_c, x, target, logx)
    if fast is not None:
        return fast
    if lower:
        w = mul(MINUS_ONE, w)
    t = mul(sqrt(Integer(2)), w)
    decay = exp(mul(MINUS_ONE, pow(w, Integer(2))))
    integrals: list[Expr] = [mul(sqrt(div(pi, Integer(2))), erfc(w)), decay]
    for j in range(2, count):
        integrals.append(add(mul(pow(t, Integer(j - 1)), decay), mul(Integer(j - 1), integrals[j - 2])))
    bracket = add(*[mul(number_from_fraction(f_c[j] * (-1)**j if lower else f_c[j]), pow(a, Rational(-j, 2)),
                        integrals[j]) for j in range(count) if f_c[j] != 0])
    return _expanded(mul(scale, bracket), sqrt(a), count, x, logx)


def both_at_infinity(lower: bool, a: Expr, z: Expr, x: Symbol, n: int, logx: Optional[Expr]) -> Optional[Expr]:
    """The expansion of ``lowergamma(a, z)`` (``lower``) or ``uppergamma(a,
    z)`` as ``x`` goes to ``0+`` and ``a``, ``z`` go to ``+oo`` (module
    docstring), each sum to the relative order ``x**n``; ``None`` where it
    does not apply.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions.special._incomplete_gamma_uniform import both_at_infinity
    >>> x = Symbol('x', positive=True)
    >>> both_at_infinity(False, 1/x, 1/x, x, 1, None)
    x**(1/2 - 1/x)*(sqrt(2)*sqrt(pi)/2 - sqrt(x)/3 + O(x))*exp(-1/x)
    >>> both_at_infinity(False, 1/x, 2/x, x, 2, None)
    x*(2/x)**(1/x)*(1 - 2*x + O(x**2))*exp(-2/x)
    >>> both_at_infinity(True, 1/x, 2/x, x, 1, None)
    -x*(2/x)**(1/x)*(1 + O(x))*exp(-2/x) + sqrt(2)*sqrt(pi)*x**(1/2 - 1/x)*(1 + O(x))*exp(-1/x)
    """
    from sympy_extras.functions.elementary.exponential import exp
    tau = _regime(a, z, x)
    if tau is None:
        return None
    if not isinstance(tau, (Infinity, NegativeInfinity)):
        body = transition_body(lower, a, z, x, n, logx)
        return None if body is None else mul(pow(a, sub(a, HALF)), exp(mul(MINUS_ONE, a)), body)
    body = tail_body(a, z, x, n, logx)
    if body is None:
        return None
    tail = mul(pow(z, a), exp(mul(MINUS_ONE, z)), pow(sub(z, a), MINUS_ONE), body)
    above = isinstance(tau, Infinity)
    if lower != above:
        # uppergamma with z above a, lowergamma with z below: the tail itself (8.11.7, 8.11.6)
        return tail if not lower else mul(MINUS_ONE, tail)
    from sympy_extras.core.numbers import oo
    from sympy_extras.functions._asymptotic_rules import gamma_at_infinity
    complete = gamma_at_infinity(a, oo, n, x, logx)
    if complete is None:
        return None
    # gamma(a) - lowergamma(a, z) for z below a, gamma(a) - uppergamma(a, z) for z above (8.2.3)
    return add(complete, tail) if not lower else sub(complete, tail)


def both_at_infinity_leading(lower: bool, a: Expr, z: Expr, x: Symbol) -> Optional[Expr]:
    """The leading term of :func:`both_at_infinity`: ``z**a*exp(-z)/(z -
    a)`` for ``uppergamma`` with ``tau = oo`` (and ``-`` that for
    ``lowergamma`` with ``tau = -oo``), Stirling's ``sqrt(2*pi)*a**(a -
    1/2)*exp(-a)`` for the other function, ``sqrt(pi/2)*erfc(+-tau)*a**(a -
    1/2)*exp(-a)`` for a finite ``tau``; ``None`` where it does not apply.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions.special._incomplete_gamma_uniform import both_at_infinity_leading
    >>> x = Symbol('x', positive=True)
    >>> both_at_infinity_leading(False, 1/x + 1, 1/x, x)
    sqrt(2)*sqrt(pi)*(1 + 1/x)**(1/2 + 1/x)*exp(-1 - 1/x)/2
    """
    from sympy_extras.functions.elementary.exponential import exp
    from .error_functions import erfc
    tau = _regime(a, z, x)
    if tau is None:
        return None
    if not isinstance(tau, (Infinity, NegativeInfinity)):
        share = erfc(mul(MINUS_ONE, tau) if lower else tau)
        return mul(sqrt(div(pi, Integer(2))), share, pow(a, sub(a, HALF)), exp(mul(MINUS_ONE, a)))
    above = isinstance(tau, Infinity)
    if lower == above:
        return _stirling_leading(a)
    return div(mul(pow(z, a), exp(mul(MINUS_ONE, z))), sub(a, z) if lower else sub(z, a))
