"""Antiderivatives of a logarithm of a polynomial times a rational function.

``log(P(x))*R(x)`` with a polynomial ``P`` and a rational function ``R``
whose antiderivative ``S`` is rational (``R`` has no residues: ``1/(x +
1)**2``, ``x**2``, ``1/x**3 + 1``) is integrated by parts:

.. math::

    \\int \\log(P)\\,R\\,dx = S \\log(P) - \\int \\frac{S\\,P'}{P}\\,dx,

and the last integrand is rational. The parameters in the coefficients
of ``P`` are kept: the partial fractions are taken over the field of the
coefficients, a quadratic denominator ``A*x**2 + B*x + C`` is integrated
by the formula with ``atan((2*A*x + B)/sqrt(4*A*C - B**2))`` (with the
real logarithm instead when ``4*A*C - B**2`` is known to be negative),
which is one analytic function of the parameters, and a binomial
``A*x**n + C`` by the logarithms at its roots. The value of a definite
integral is the difference of the limits of the result, case by case
on the parameters (:mod:`.definite` checks each against the
quadrature): the module gives the antiderivative only, in a second where
the general rational integrator takes five on ``2*t/((t**2 + a)*(t +
1))`` and answers in forms whose limits are not found.

The module is native: it works on the core and the typed polynomials,
and SymPy is not imported.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import log
>>> from sympy_extras.integrals.logarithmic import logarithm_times_rational
>>> x = symbols('x')
>>> s = symbols('s', positive=True)
>>> logarithm_times_rational(log(x**2 + s)/(x + 1)**2, x)
2*sqrt(s)*atan(x/sqrt(s))/(s + 1) - log(s + x**2)/(x + 1) + log(s + x**2)/(s + 1) - 2*log(x + 1)/(s + 1)

References
==========

.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th ed., 2.103 (the quadratic denominators), 2.728 (the
   logarithm by parts).
.. [Bronstein] M. Bronstein, *Symbolic Integration I*, 2nd ed.,
   Springer, 2005, chapter 2 (partial fractions, the logarithmic part).
"""
from __future__ import annotations

from typing import Mapping, Optional

import mpmath

from sympy_extras.core._precision import working_digits

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import DefinedFunction, diff, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Abs, abs_
from sympy_extras.functions.elementary.exponential import Log, exp, log
from sympy_extras.functions.elementary.trigonometric import Atan, atan, cos, sin
from sympy_extras.functions.special.zeta_functions import PolyLog, polylog
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, factor_list

__all__ = ['logarithm_times_rational', 'logarithm_power_times_rational', 'rational_antiderivative',
           'limit_at_infinity', 'limit_at_point', 'partial_fraction_terms', 'polynomial_in', 'sign_at']

#: the degree of a binomial denominator beyond which its roots are not written
_MAX_BINOMIAL: int = 6

#: the terms of an expansion at infinity of an algebraic function, and
#: the largest power of a sum in one
_SERIES = 6
_MAX_SERIES_POWER = 6

#: values of the parameters at which the signs the forms depend on are read
Sample = Optional[Mapping[Symbol, Expr]]


def sign_at(e: Expr, sample: Sample) -> Optional[int]:
    """The sign of the real number ``e``: known from its assumptions, or
    read at the ``sample`` of the parameters (the caller's cell of the
    space of the parameters, in which the sign is constant); ``None``
    when it is neither, or ``e`` is not real there."""
    if e.is_positive is True:
        return 1
    if e.is_negative is True:
        return -1
    if sample is None:
        return None
    at = e.xreplace(dict(sample))
    if not isinstance(at, Expr) or at.free_symbols:
        return None
    with working_digits(30):
        number = numeric_value(at, mpmath.mp.prec)
        if number is None or abs(mpmath.im(number)) > mpmath.mpf(10)**(-20) * (1 + abs(number)):
            return None
        real = mpmath.re(number)
        if abs(real) < mpmath.mpf(10)**(-20):
            return None
        return 1 if real > 0 else -1


def polynomial_in(e: Expr, x: Symbol) -> Optional[Poly]:
    if not e.is_polynomial(x):
        return None
    try:
        return Poly(e, x)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None


def _split(term: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, int]]:
    """A term of a partial fraction decomposition as ``(N, D, k)`` for
    ``N/D**k`` with ``D`` a polynomial in ``x`` which is not a power
    (``D = 1`` and ``k = 0`` for a polynomial term)."""
    numerator, denominator = term.as_numer_denom()
    if not denominator.has(x):
        return term, S.One, 0
    constant: Expr = S.One
    base: Optional[Expr] = None
    power = 0
    for factor in Mul.make_args(denominator):
        if not factor.has(x):
            constant = constant * factor
            continue
        if base is not None:
            return None
        if isinstance(factor, Pow) and isinstance(factor.exp, Integer) and factor.exp.p > 0:
            base, power = factor.base, int(factor.exp.p)
        else:
            base, power = factor, 1
    if base is None or not base.is_polynomial(x) or not numerator.is_polynomial(x):
        return None
    return numerator / constant, base, power


def partial_fraction_terms(f: Expr, x: Symbol) -> Optional[list[tuple[Expr, Expr, int]]]:
    """The partial fractions of the rational function ``f`` in ``x``."""
    try:
        decomposed = apart(f, x)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return None
    found: list[tuple[Expr, Expr, int]] = []
    for term in Add.make_args(decomposed):
        split = _split(term, x)
        if split is None:
            return None
        found.append(split)
    return found


def _polynomial_primitive(numerator: Expr, x: Symbol) -> Optional[Expr]:
    p = polynomial_in(numerator, x)
    if p is None:
        return None
    total: Expr = S.Zero
    for (n,), c in p.terms():
        total = total + c * x**(n + 1) / (n + 1)
    return total


def _quadratic(B: Expr, C: Expr, a: Expr, b: Expr, c: Expr, x: Symbol, sample: Sample) -> Expr:
    """``Integral((B*x + C)/(a*x**2 + b*x + c), x)``."""
    D = a * x**2 + b * x + c
    rest = cancel(C - B * b / (2 * a))
    total = B / (2 * a) * log(D)
    if rest == 0:
        return total
    delta = cancel(4 * a * c - b**2)
    if sign_at(delta, sample) == -1:
        # two real roots: the logarithms at them
        r = sqrt(-delta)
        return total + rest / r * (log(x + (b - r) / (2 * a)) - log(x + (b + r) / (2 * a)))
    r = sqrt(delta)
    return total + 2 * rest / r * atan((2 * a * x + b) / r)


def _quadratic_power(numerator: Expr, D: Expr, k: int, x: Symbol, logarithms: bool,
                     sample: Sample) -> Optional[Expr]:
    """``Integral((B*x + C)/D**k, x)`` for a quadratic ``D`` and ``k >=
    2`` by the reduction of [GR]_ 2.171: with ``D = a*x**2 + b*x + c``
    and ``delta = 4*a*c - b**2``

    .. math::

        \\int \\frac{dx}{D^k} = \\frac{2ax + b}{(k - 1)\\,\\delta\\,D^{k-1}}
            + \\frac{2a(2k - 3)}{(k - 1)\\,\\delta} \\int \\frac{dx}{D^{k-1}}.

    ``None`` when the antiderivative is not rational and ``logarithms``
    is ``False``. (The bug: the wall ``a = b`` of ``1/((x**2 - a*x +
    1)*(x**2 - b*x + 1))`` over the line had its value or not with the
    time which was left.)"""
    d, p = polynomial_in(D, x), polynomial_in(numerator, x)
    if d is None or p is None or p.degree() > 1:
        return None
    a, b, c = d.nth(2), d.nth(1), d.nth(0)
    B, C = p.nth(1), p.nth(0)
    total = -B / (2 * a * (k - 1)) * D**(1 - k)
    factor = cancel(C - B * b / (2 * a))
    if factor == 0:
        return total
    delta = cancel(4 * a * c - b**2)
    if not logarithms or delta == 0:
        return None
    for j in range(k, 1, -1):
        total = total + factor * (2 * a * x + b) / ((j - 1) * delta * D**(j - 1))
        factor = factor * 2 * a * (2 * j - 3) / ((j - 1) * delta)
    return total + _quadratic(S.Zero, factor, a, b, c, x, sample)


def _binomial_roots(n: int, a: Expr, c: Expr, sample: Sample) -> list[Expr]:
    """The roots of ``a*x**n + c``: ``(-c/a)**(1/n)`` times the roots of
    unity, the positive root first when ``-c/a`` is positive, and on the
    rays of the odd multiples of ``pi/n`` when it is negative."""
    q = cancel(-c / a)
    if sign_at(q, sample) == -1:
        rho = (-q)**Rational(1, n)
        return [rho * exp(I * pi * Rational(2 * j + 1, n)) for j in range(n)]
    rho = q**Rational(1, n)
    return [rho * exp(2 * I * pi * Rational(j, n)) for j in range(n)]


def _real_binomial(p: Poly, n: int, a: Expr, c: Expr, x: Symbol, sign: int) -> Expr:
    """``Integral(p/(a*x**n + c), x)`` for a polynomial ``p`` of a lower
    degree, in real logarithms and arctangents, ``sign`` being that of
    ``-c/a``: the residue at a root ``r`` is ``-r*p(r)/(n*c)``, and a
    pair ``rho*exp(+-I*theta)`` with the residues ``u +- I*v`` gives
    ``u*log(x**2 - 2*rho*cos(theta)*x + rho**2) - 2*v*atan((x -
    rho*cos(theta))/(rho*sin(theta)))`` ([GR]_ 2.14)."""
    q = cancel(-c / a)
    rho = (q if sign > 0 else -q)**Rational(1, n)
    total: Expr = S.Zero
    for j in range(n + 1):
        turn = Rational(2 * j if sign > 0 else 2 * j + 1, n)
        if turn > 1:
            break
        real: Expr = S.Zero
        imaginary: Expr = S.Zero
        for (k,), coefficient in p.terms():
            angle = pi * turn * (int(k) + 1)
            real = real - coefficient * rho**(int(k) + 1) * cos(angle) / (n * c)
            imaginary = imaginary - coefficient * rho**(int(k) + 1) * sin(angle) / (n * c)
        if turn == 0 or turn == 1:
            total = total + real * log(x - rho if turn == 0 else x + rho)
            continue
        across, up = rho * cos(pi * turn), rho * sin(pi * turn)
        total = total + real * log(x**2 - 2 * across * x + rho**2) - 2 * imaginary * atan((x - across) / up)
    return total


def _logarithmic(numerator: Expr, D: Expr, x: Symbol, sample: Sample) -> Optional[Expr]:
    """``Integral(N/D, x)`` for a polynomial ``D`` of degree at least
    one which is not a power and ``N`` of a lower degree."""
    d = polynomial_in(D, x)
    p = polynomial_in(numerator, x)
    if d is None or p is None:
        return None
    coefficients = d.all_coeffs()
    n = d.degree()
    if n == 1:
        a, b = coefficients
        return numerator / a * log(D if a.is_number else x + b / a)
    if n == 2:
        B, C = p.nth(1), p.nth(0)
        a, b, c = coefficients
        return _quadratic(B, C, a, b, c, x, sample)
    if n <= _MAX_BINOMIAL and all(c == 0 for c in coefficients[1:-1]):
        sign = None if sample is None else sign_at(cancel(-coefficients[-1] / coefficients[0]), sample)
        if sign is not None:
            # (the bug: 1/(t**3 - a) and 1/(t**4 + a) over a range had
            # logarithms at complex numbers where the integral is real)
            return _real_binomial(p, n, coefficients[0], coefficients[-1], x, sign)
        derivative = diff(D, x)
        total: Expr = S.Zero
        for r in _binomial_roots(n, coefficients[0], coefficients[-1], sample):
            residue = numerator.subs(x, r) / derivative.subs(x, r)
            total = total + residue * log(x - r)
        return total
    return None


def rational_antiderivative(f: Expr, x: Symbol, logarithms: bool = True, sample: Sample = None) -> Optional[Expr]:
    """An antiderivative of the rational function ``f`` of ``x`` whose
    denominator has, over the field of its coefficients, factors which
    are linear, quadratic (with any multiplicity) or binomials ``A*x**n + C``, the parameters in
    the coefficients kept; ``None`` for another denominator, or when
    ``logarithms`` is ``False`` and the antiderivative is not rational.
    The form of a quadratic factor (an arctangent, or two logarithms
    when its discriminant is positive) and the rays of the roots of a
    binomial follow the signs known from the assumptions of the symbols,
    or read at the ``sample`` of the parameters when one is given: the
    result is then written for the cell of the sample.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.logarithmic import rational_antiderivative
    >>> x, a = symbols('x a')
    >>> rational_antiderivative(1/(x**2 + a), x)
    atan(x/sqrt(a))/sqrt(a)
    >>> rational_antiderivative(1/(x + a)**2 + x, x, logarithms=False)
    x**2/2 - 1/(a + x)
    >>> rational_antiderivative(1/(x + a), x, logarithms=False) is None
    True
    """
    if not f.is_rational_function(x):
        return None
    terms = partial_fraction_terms(f, x)
    if terms is None:
        return None
    total: Expr = S.Zero
    for numerator, D, k in terms:
        if k == 0:
            piece = _polynomial_primitive(numerator, x)
        elif k == 1:
            piece = _logarithmic(numerator, D, x, sample) if logarithms else None
        else:
            d = polynomial_in(D, x)
            if d is not None and d.degree() == 2:
                piece = _quadratic_power(numerator, D, k, x, logarithms, sample)
            elif d is None or d.degree() != 1 or numerator.has(x):
                return None
            else:
                piece = numerator * D**(1 - k) / ((1 - k) * d.nth(1))
        if piece is None:
            return None
        total = total + piece
    return total


def _squarefree_parts(P: Expr, x: Symbol) -> Optional[list[tuple[Expr, int]]]:
    """The factors of the polynomial ``P`` which contain ``x``, each
    with its multiplicity."""
    try:
        _, factors = factor_list(P, x)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    return [(factor, int(m)) for factor, m in factors if factor.has(x)]


def logarithm_times_rational(f: Expr, x: Symbol, sample: Sample = None) -> Optional[Expr]:
    """An antiderivative of ``f = c*log(P(x))*R(x)`` by parts, for a
    polynomial ``P`` and a rational function ``R`` with a rational
    antiderivative; ``None`` for another shape, or when the rational
    integral left has a denominator :func:`rational_antiderivative`
    does not handle (the ``sample`` of the parameters is passed to it).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.logarithmic import logarithm_times_rational
    >>> x = symbols('x')
    >>> logarithm_times_rational(log(x**2 + 1)/x**2, x)
    2*atan(x) - log(x**2 + 1)/x
    >>> logarithm_times_rational(log(x)/(x + 1), x) is None
    True
    """
    logarithms = [factor for factor in Mul.make_args(f) if isinstance(factor, Log) and factor.has(x)]
    if len(logarithms) != 1:
        return None
    node = logarithms[0]
    P = node.args[0]
    if not isinstance(P, Expr) or not P.is_polynomial(x):
        return None
    R = cancel(f / node)
    if R.has(Log) or not R.is_rational_function(x) or not R.has(x):
        return None
    primitive = rational_antiderivative(R, x, logarithms=False)
    if primitive is None:
        return None
    parts = _squarefree_parts(expand(P), x)
    if not parts:
        return None
    total: Expr = primitive * node
    for factor, m in parts:
        quotient = cancel(m * primitive * diff(factor, x) / factor)
        piece = rational_antiderivative(quotient, x, sample=sample)
        if piece is None:
            return None
        total = total - piece
    return total


def _logarithm_power(f: Expr, x: Symbol) -> Optional[tuple[Log, int, Expr]]:
    """``f`` as ``(log(L), n, R)`` for ``f = log(L)**n*R`` with one
    logarithm of ``x`` at a positive integer power and no ``x`` outside
    it but in the rational function ``R``."""
    found: Optional[tuple[Log, int]] = None
    rest: Expr = S.One
    for factor in Mul.make_args(f):
        node: Optional[Log] = None
        power = 1
        if isinstance(factor, Log):
            node = factor
        elif isinstance(factor, Pow) and isinstance(factor.base, Log) and isinstance(factor.exp, Integer) \
                and factor.exp.p > 0:
            node, power = factor.base, int(factor.exp.p)
        if node is not None and node.has(x):
            if found is not None:
                return None
            found = (node, power)
        else:
            rest = rest * factor
    if found is None or rest.has(Log) or not rest.is_rational_function(x):
        return None
    return found[0], found[1], rest


def _polylogarithms(R: Expr, n: int, node: Log, alpha: Expr, beta: Expr, x: Symbol) -> Optional[Expr]:
    """``Integral(log(L)**n*R, x)`` for ``L = alpha*x + beta`` (``node``
    is ``log(L)``) and a rational function ``R`` whose denominator has
    linear factors only, over the field of its coefficients."""
    if n == 0:
        return rational_antiderivative(R, x)
    terms = partial_fraction_terms(R, x)
    if terms is None:
        return None
    L = alpha * x + beta
    primitive: Expr = S.Zero
    total: Expr = S.Zero
    for numerator, D, k in terms:
        if k == 0:
            piece = _polynomial_primitive(numerator, x)
            if piece is None:
                return None
            primitive = primitive + piece
            continue
        d = polynomial_in(D, x)
        if d is None or d.degree() != 1 or numerator.has(x):
            return None
        if k > 1:
            primitive = primitive + numerator * D**(1 - k) / ((1 - k) * d.nth(1))
            continue
        # a simple pole at r with the residue A, and c = L(r)
        A = numerator / d.nth(1)
        r = cancel(-d.nth(0) / d.nth(1))
        c = cancel(alpha * r + beta)
        if c == 0:
            total = total + A * node**(n + 1) / (n + 1)
        elif n == 1 and c.is_positive is True:
            # (log(L/c) is log(L) - log(c) for a positive c: the form
            # which is real for a positive L)
            total = total + A * (log(c) * log(x - r) - polylog(2, cancel(1 - L / c)))
        else:
            u = cancel(L / c)
            piece = node**n * log(1 - u)
            coefficient = 1
            for j in range(1, n + 1):
                coefficient = coefficient * (n - j + 1)
                piece = piece + (-1)**(j - 1) * coefficient * node**(n - j) * polylog(j + 1, u)
            total = total + A * piece
    if primitive != 0:
        # by parts: Integral(log(L)**n*S', x) = S*log(L)**n - n*Integral(log(L)**(n - 1)*S*alpha/L, x)
        rest = _polylogarithms(cancel(primitive * alpha / L), n - 1, node, alpha, beta, x)
        if rest is None:
            return None
        total = total + primitive * node**n - n * rest
    return total


def logarithm_power_times_rational(f: Expr, x: Symbol) -> Optional[Expr]:
    """An antiderivative of ``f = c*log(alpha*x + beta)**n*R(x)`` for a
    positive integer ``n`` and a rational function ``R`` whose
    denominator has linear factors only, over the field of its
    coefficients, in polylogarithms; ``None`` for another shape.

    The partial fractions of ``R`` leave polynomials and higher poles,
    which are integrated by parts and lower ``n``, and simple poles
    ``A/(x - r)``: with ``L = alpha*x + beta``, ``c = L(r)`` and ``u =
    L/c``, so that ``1 - u = -alpha*(x - r)/c``,

    .. math::

        \\int \\frac{\\log^n L}{x - r}\\,dx = \\log^n(L)\\log(1 - u)
        + \\sum_{j=1}^{n} (-1)^{j-1} \\frac{n!}{(n - j)!}
        \\log^{n-j}(L)\\,\\mathrm{Li}_{j+1}(u),

    as the derivative shows (``Li_{j+1}(u)' = Li_j(u)*u'/u`` and
    ``Li_1(u) = -log(1 - u)``); for ``c = 0`` it is ``log(L)**(n +
    1)/(n + 1)``, and for ``n = 1`` and a positive ``c`` the form
    ``log(c)*log(x - r) - Li_2(1 - u)``, which is real for ``L > 0``, is
    written instead. The identity is one of analytic functions off the
    cuts of the logarithms: no branch is chosen.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.logarithmic import logarithm_power_times_rational
    >>> x, a = symbols('x a')
    >>> logarithm_power_times_rational(log(x)/(x + 1), x)
    log(x)*log(x + 1) + polylog(2, -x)
    >>> logarithm_power_times_rational(log(1 - a*x)/x, x)
    -polylog(2, a*x)
    >>> logarithm_power_times_rational(log(x)**2/(x - 1), x)
    log(x)**2*log(1 - x) + 2*log(x)*polylog(2, x) - 2*polylog(3, x)
    >>> logarithm_power_times_rational(log(x**2 + 1)/(x + 1), x) is None
    True
    """
    parts = _logarithm_power(f, x)
    if parts is None:
        return None
    node, n, R = parts
    argument = node.args[0]
    if not isinstance(argument, Expr):
        return None
    linear = polynomial_in(argument, x)
    if linear is None or linear.degree() != 1:
        return None
    constant: Expr = S.One
    rational: Expr = S.One
    for factor in Mul.make_args(R):
        if factor.has(x):
            rational = rational * factor
        else:
            constant = constant * factor
    found = _polylogarithms(cancel(rational), n, node, linear.nth(1), linear.nth(0), x)
    return None if found is None else constant * found


def _distributed(term: Expr, x: Symbol) -> list[Expr]:
    """The term as a list of products without a sum of logarithms,
    arctangents or polylogarithms of ``x`` among their factors."""
    factors = Mul.make_args(term)
    for i, factor in enumerate(factors):
        if isinstance(factor, Add) and factor.has(x) and factor.has(Log, Atan, PolyLog):
            rest = mul(*(factors[:i] + factors[i + 1:]))
            found: list[Expr] = []
            for part in factor.args:
                if isinstance(part, Expr):
                    found.extend(_distributed(rest * part, x))
            return found
    return [term]


def _coefficients(e: Expr, x: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of the polynomial ``e`` in ``x`` by their
    degrees, any expressions free of ``x`` (the square roots of the
    parameters among them, which the typed polynomials do not take);
    ``None`` when ``e`` is not a polynomial in ``x``."""
    if not e.is_polynomial(x):
        return None
    coefficients: dict[int, Expr] = {}
    for term in Add.make_args(expand(e)):
        c, power = term.as_independent(x, as_Add=False)
        if power == 1:
            n = 0
        elif power == x:
            n = 1
        elif isinstance(power, Pow) and power.base == x and isinstance(power.exp, Integer) and power.exp.p > 0:
            n = int(power.exp.p)
        else:
            return None
        coefficients[n] = coefficients.get(n, S.Zero) + c
    return coefficients


def _leading(e: Expr, x: Symbol) -> Optional[tuple[Expr, int]]:
    """The leading coefficient and the degree of the polynomial ``e`` in
    ``x``; ``None`` when ``e`` is not a polynomial in ``x``, or is zero."""
    coefficients = _coefficients(e, x)
    if coefficients is None:
        return None
    for n in sorted(coefficients, reverse=True):
        if coefficients[n] != 0:
            return coefficients[n], n
    return None


def _vanishes(e: Expr, sample: Sample) -> Optional[bool]:
    """Whether ``e`` is zero: at the ``sample`` of the parameters, to
    twenty digits, when one is given; as an expression otherwise."""
    if e == 0:
        return True
    if sample is None:
        return cancel(e) == 0
    at = e.xreplace(dict(sample))
    if not isinstance(at, Expr) or at.free_symbols or at.has(nan, zoo, oo, -oo):
        return None
    with working_digits(30):
        number = numeric_value(at, mpmath.mp.prec)
        if number is None:
            return None
        return bool(abs(number) < mpmath.mpf(10)**(-20))


def _zero_argument(node: Log, x: Symbol, point: Expr, sample: Sample) -> bool:
    """Whether the argument of the logarithm, a polynomial in ``x`` or
    its absolute value, is zero at ``x = point``."""
    argument = node.args[0]
    inner = argument.args[0] if isinstance(argument, Abs) else argument
    return isinstance(inner, Expr) and inner.is_polynomial(x) is True \
        and _vanishes(inner.subs(x, point), sample) is True


def _vanishes_with_derivative(R: Expr, x: Symbol, point: Expr, sample: Sample) -> bool:
    """Whether ``R``, built from rational functions, logarithms and
    polylogarithms, is zero at ``x = point`` and has a finite derivative
    there, both written without a singularity: ``R = O(x - point)``."""
    if R.atoms(DefinedFunction) - R.atoms(Log, PolyLog):
        return False
    try:
        value = R.subs(x, point)
        slope = diff(R, x).subs(x, point)
    except (ZeroDivisionError, ValueError, TypeError):
        return False
    if value.has(nan, zoo, oo, -oo) or slope.has(nan, zoo, oo, -oo):
        return False
    return _vanishes(value, sample) is True


def _deflated(D: Expr, x: Symbol, point: Expr) -> Optional[Expr]:
    """``D/(x - point)`` at ``x = point`` for a polynomial ``D`` in ``x``
    which vanishes there: the value of the quotient of Horner's scheme,
    which is the derivative of ``D`` at the point."""
    coefficients = _coefficients(D, x)
    if coefficients is None:
        return None
    total: Expr = S.Zero
    for n, c in coefficients.items():
        if n >= 1:
            total = total + n * c * point**(n - 1)
    return total


def _growth(R: Expr, x: Symbol) -> Optional[tuple[Expr, int]]:
    """``(c, n)`` for a rational function ``R ~ c*x**n`` at infinity."""
    numerator, denominator = R.as_numer_denom()
    p, q = _leading(numerator, x), _leading(denominator, x)
    if p is None or q is None:
        return None
    return p[0] / q[0], p[1] - q[1]


def _half_power(e: Expr, x: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of the polynomial ``P`` in ``x``, of an even
    degree, for ``e = P**(n/2)`` with an odd ``n``."""
    if not isinstance(e, Pow) or not isinstance(e.exp, Rational) or e.exp.q != 2:
        return None
    coefficients = _coefficients(e.base, x)
    if coefficients is None:
        return None
    coefficients = {n: c for n, c in coefficients.items() if c != 0}
    if not coefficients or max(coefficients) % 2 != 0:
        return None
    return coefficients


def _is_algebraic(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is built from ``x`` by sums, products, integer
    powers and half-integer powers of polynomials of even degrees."""
    if not e.has(x) or e == x:
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(arg, Expr) and _is_algebraic(arg, x) for arg in e.args)
    if isinstance(e, Pow):
        if isinstance(e.exp, Integer):
            return _is_algebraic(e.base, x)
        return _half_power(e, x) is not None
    return False


def _series_at_infinity(e: Expr, x: Symbol) -> Optional[tuple[int, list[Expr]]]:
    """``(n, [c0, c1, ...])`` for ``e = c0*x**n + c1*x**(n - 1) + ...``
    at ``oo``, to ``_SERIES`` terms (``c0`` may be zero): polynomials,
    their positive half-integer powers, and sums, products and positive
    integer powers of these; ``None`` for another expression."""
    polynomial = _coefficients(e, x)
    if polynomial is not None:
        n = max(polynomial)
        return n, [polynomial.get(n - k, S.Zero) for k in range(_SERIES)]
    if isinstance(e, Add):
        parts = [_series_at_infinity(arg, x) if isinstance(arg, Expr) else None for arg in e.args]
        known = [part for part in parts if part is not None]
        if len(known) != len(parts):
            return None
        n = max(m for m, _ in known)
        total: list[Expr] = [S.Zero] * _SERIES
        for m, terms in known:
            for k in range(_SERIES - (n - m)):
                total[k + n - m] = total[k + n - m] + terms[k]
        return n, [expand(c) for c in total]
    factors: list[Expr] = []
    under = _half_power(e, x)
    if under is not None and isinstance(e, Pow) and isinstance(e.exp, Rational) and e.exp.p > 0:
        # P = c*x**d*(1 + u): the powers of 1 + u by the recurrence of
        # the binomial series
        d = max(under)
        c = under[d]
        u: list[Expr] = [under.get(d - k, S.Zero) / c for k in range(_SERIES)]
        powers: list[Expr] = [S.One]
        for k in range(1, _SERIES):
            term: Expr = S.Zero
            for j in range(1, k + 1):
                term = term + (e.exp * j - (k - j)) * u[j] * powers[k - j]
            powers.append(expand(term / k))
        return d // 2 * e.exp.p, [c**e.exp * power for power in powers]
    if isinstance(e, Mul):
        factors = [arg for arg in e.args if isinstance(arg, Expr)]
    elif isinstance(e, Pow) and isinstance(e.exp, Integer) and 0 < e.exp.p <= _MAX_SERIES_POWER:
        factors = [e.base] * e.exp.p
    if not factors:
        return None
    degree = 0
    product: list[Expr] = [S.One]
    product.extend([S.Zero] * (_SERIES - 1))
    for factor in factors:
        series = _series_at_infinity(factor, x)
        if series is None:
            return None
        degree += series[0]
        product = [expand(add(*(product[j] * series[1][k - j] for j in range(k + 1)))) for k in range(_SERIES)]
    return degree, product


def _algebraic_growth(e: Expr, x: Symbol, sample: Sample) -> Optional[tuple[Expr, int]]:
    """``(c, n)`` for an expression ``e ~ c*x**n`` at ``oo`` with square
    roots of polynomials of even degrees (:func:`_is_algebraic`), the
    root of ``c*x**(2*m) + ...`` being ``sqrt(c)*x**m*(1 + ...)``: the
    products and the powers of the leading terms, and the expansions of
    the terms of a sum whose leading terms cancel (``x - sqrt(x**2 +
    a*x)``)."""
    if not e.has(x):
        return None if e == 0 else (e, 0)
    if e == x:
        return S.One, 1
    c: Expr
    if isinstance(e, Mul):
        c, n = S.One, 0
        for arg in e.args:
            part = _algebraic_growth(arg, x, sample) if isinstance(arg, Expr) else None
            if part is None:
                return None
            c, n = c * part[0], n + part[1]
        return c, n
    if isinstance(e, Pow):
        if isinstance(e.exp, Integer):
            base = _algebraic_growth(e.base, x, sample)
            return None if base is None else (base[0]**e.exp, base[1] * e.exp.p)
        under = _half_power(e, x)
        if under is None or not isinstance(e.exp, Rational):
            return None
        d = max(under)
        return under[d]**e.exp, d // 2 * e.exp.p
    if not isinstance(e, Add):
        return None
    parts = [_algebraic_growth(arg, x, sample) for arg in e.args if isinstance(arg, Expr)]
    known = [part for part in parts if part is not None]
    if len(known) == len(e.args):
        n = max(m for _, m in known)
        c = add(*(b for b, m in known if m == n))
        if _vanishes(c, sample) is False:
            return c, n
    series = _series_at_infinity(e, x)
    if series is None:
        return None
    for k, c in enumerate(series[1]):
        zero = _vanishes(c, sample)
        if zero is None:
            return None
        if not zero:
            return c, series[0] - k
    return None


def _generic_sign(z: Expr, sample: Sample) -> Optional[int]:
    """The sign of ``z`` when it is known, or is once its square roots
    are taken positive (their generic values); ``None`` otherwise."""
    known = sign_at(z, sample)
    if known is not None or sample is not None:
        return known
    radicals = [node for node in z.atoms(Pow) if isinstance(node, Pow) and node.exp == Rational(1, 2)]
    if not radicals:
        return None
    rule: dict[Basic, Basic] = {}
    for r in radicals:
        rule[r] = Dummy('r', positive=True)
    positive = z.xreplace(rule)
    if not isinstance(positive, Expr):
        return None
    if positive.is_positive is True:
        return 1
    if positive.is_negative is True:
        return -1
    return None


#: the expansion of a factor at infinity: the coefficients of the powers
#: of ``log(x)``, up to terms which vanish there
_LogPolynomial = dict[int, Expr]


def _log_product(p: _LogPolynomial, q: _LogPolynomial) -> _LogPolynomial:
    product: _LogPolynomial = {}
    for i, c in p.items():
        for j, d in q.items():
            product[i + j] = product.get(i + j, S.Zero) + c * d
    return product


def _log_power(p: _LogPolynomial, n: int) -> _LogPolynomial:
    power: _LogPolynomial = {0: S.One}
    for _ in range(n):
        power = _log_product(power, p)
    return power


def _turn_at_the_cut(u: Expr, leading: Expr, x: Symbol, sample: Sample) -> Optional[Expr]:
    """What ``log(leading)`` lacks to be the constant of ``log(u)`` at
    ``oo``: ``-2*I*pi`` when the leading coefficient of the polynomial
    ``u`` is negative and ``u`` comes to the cut from below, by the sign
    of the imaginary part of its next coefficient which is not real
    (``log(-x - I)``), and zero otherwise; ``None`` when that is not
    decided. (The bug: the antiderivative of ``1/(x**2 - b*x + 1)**2``
    with the logarithms at its complex roots had the same limits at
    ``-oo`` and ``oo``, and the integral over the line no value.)"""
    if sign_at(leading, sample) != -1:
        return S.Zero
    coefficients = _coefficients(u, x)
    if coefficients is None:
        return None
    for n in sorted(coefficients, reverse=True):
        c = coefficients[n]
        if c == leading or c.is_real is True:
            continue
        at = c if sample is None else c.xreplace(dict(sample))
        if not isinstance(at, Expr) or at.free_symbols:
            return None
        with working_digits(30):
            number = numeric_value(at, mpmath.mp.prec)
            if number is None:
                return None
            imaginary = mpmath.im(number)
            if abs(imaginary) > mpmath.mpf(10)**(-20) * (1 + abs(number)):
                return S.Zero if imaginary > 0 else -2 * I * pi
    return S.Zero


def _expansion_at_infinity(factor: Expr, x: Symbol, sample: Sample) -> Optional[_LogPolynomial]:
    """The expansion at ``oo`` of a logarithm of a polynomial (or of its
    absolute value), of a dilogarithm or a trilogarithm of a polynomial,
    of an arctangent of a polynomial of degree one, or of a positive
    integer power of one of them, in powers of ``log(x)`` up to terms
    which vanish; ``None`` for another factor."""
    if isinstance(factor, Pow) and isinstance(factor.exp, Integer) and factor.exp.p > 0:
        base = _expansion_at_infinity(factor.base, x, sample)
        return None if base is None else _log_power(base, int(factor.exp.p))
    if isinstance(factor, Log):
        argument = factor.args[0]
        absolute = isinstance(argument, Abs)
        inner = argument.args[0] if absolute else argument
        top = _leading(inner, x) if isinstance(inner, Expr) else None
        if top is None and isinstance(inner, Expr) and _is_algebraic(inner, x):
            top = _algebraic_growth(inner, x, sample)
            if top is not None and top[1] < 1:
                return {1: Integer(top[1]), 0: log(abs_(top[0]) if absolute else top[0])}
        if top is None or top[1] < 1 or not isinstance(inner, Expr):
            return None
        if absolute:
            return {1: Integer(top[1]), 0: log(abs_(top[0]))}
        turn = _turn_at_the_cut(inner, top[0], x, sample)
        return None if turn is None else {1: Integer(top[1]), 0: log(top[0]) + turn}
    if isinstance(factor, PolyLog):
        order, argument = factor.args[0], factor.args[1]
        top = _leading(argument, x) if isinstance(argument, Expr) else None
        if top is None or top[1] < 1 or order not in (Integer(2), Integer(3)):
            return None
        # the inversion formulas, Li_s(1/u) vanishing at infinity: with
        # w = log(-u), the principal value, which is log(-c) + n*log(x)
        # for u ~ c*x**n and a positive x, whatever the argument of c,
        #     Li_2(u) = -pi**2/6 - w**2/2 - Li_2(1/u),
        #     Li_3(u) = -pi**2*w/6 - w**3/6 + Li_3(1/u)
        # off the segment [0, 1] (on u > 1 the values of the principal
        # branches, continuous from below, on both sides)
        w: _LogPolynomial = {1: Integer(top[1]), 0: log(-top[0])}
        if order == 2:
            square = _log_power(w, 2)
            inverted: _LogPolynomial = {k: -c / 2 for k, c in square.items()}
            inverted[0] = inverted.get(0, S.Zero) - pi**2 / 6
            return inverted
        cube = _log_power(w, 3)
        inverted = {k: -c / 6 for k, c in cube.items()}
        for k, c in w.items():
            inverted[k] = inverted.get(k, S.Zero) - pi**2 * c / 6
        return inverted
    if isinstance(factor, Atan):
        argument = factor.args[0]
        top = _leading(argument, x) if isinstance(argument, Expr) else None
        if top is None and isinstance(argument, Expr) and _is_algebraic(argument, x):
            top = _algebraic_growth(argument, x, sample)
            if top is not None and top[1] < 1:
                return {0: atan(top[0]) if top[1] == 0 else S.Zero}
        if top is None or top[1] != 1:
            return None
        z = top[0]
        sign = _generic_sign(z, sample)
        return {0: pi / 2 * (z / sqrt(z**2) if sign is None else sign)}
    return None


def limit_at_infinity(F: Expr, x: Symbol, sample: Sample = None) -> Optional[Expr]:
    """The limit at ``oo`` of a sum of rational functions of ``x`` times
    logarithms of polynomials (or of their absolute values), dilogarithms
    and trilogarithms of polynomials and arctangents of polynomials of
    degree one, the rational functions and the arguments of the
    logarithms and arctangents also with square roots of polynomials of
    even degrees, such as the antiderivatives of this module, with
    parameters in the coefficients: ``log(D) = n*log(x) + log(A) + o(1)``
    for ``D`` of degree ``n`` and leading coefficient ``A``, the
    polylogarithms by their inversion formulas (``polylog(2, u) =
    -pi**2/6 - log(-u)**2/2 - polylog(2, 1/u)``), the coefficients of the
    powers of ``log(x)`` must cancel and the constants are summed.
    ``None`` when the limit is not finite or ``F`` is of another shape.
    The limit of ``atan(z*x + w)`` is ``pi/2`` times the sign of ``z``:
    read at the ``sample`` of the parameters when one is given, and
    otherwise with the square roots taken positive, the generic value:
    the result is a candidate for the callers, which check it against
    the quadrature.

    >>> from sympy_extras.core import sqrt, symbols
    >>> from sympy_extras.functions import log, atan, polylog
    >>> from sympy_extras.integrals.logarithmic import limit_at_infinity
    >>> x = symbols('x')
    >>> s = symbols('s', positive=True)
    >>> limit_at_infinity(log(s*x**2 + 1)/2 - log(x + 1) + atan(x/s) - log(x)/x, x)
    log(s)/2 + pi/2
    >>> limit_at_infinity(log(x + 1), x) is None
    True
    >>> limit_at_infinity(log(x)*log(x + 1) + polylog(2, -x) - log(x)*log(1 + x/s) - polylog(2, -x/s), x)
    log(1/s)**2/2
    >>> a = symbols('a')
    >>> limit_at_infinity(x - sqrt(x**2 + a*x), x)
    -a/2
    """
    total: _LogPolynomial = {}
    algebraic: Expr = S.Zero
    others: list[Expr] = []
    for outer in Add.make_args(F):
        if outer.has(x) and not outer.is_rational_function(x) and _is_algebraic(outer, x):
            algebraic = algebraic + outer
        else:
            others.append(outer)
    if algebraic != 0:
        # (one sum with the rational terms: t - sqrt(t**2 + a))
        algebraic = algebraic + add(*(term for term in others if term.is_rational_function(x)))
        others = [term for term in others if not term.is_rational_function(x)]
        whole = _algebraic_growth(algebraic, x, sample)
        if whole is not None:
            if whole[1] > 0:
                return None
            if whole[1] == 0:
                total[0] = whole[0]
        else:
            # (bounded terms whose constants cancel)
            for term in Add.make_args(algebraic):
                part = _algebraic_growth(term, x, sample)
                if part is None or part[1] > 0:
                    return None
                if part[1] == 0:
                    total[0] = total.get(0, S.Zero) + part[0]
    for outer in others:
        for term in _distributed(outer, x):
            if not term.has(x):
                total[0] = total.get(0, S.Zero) + term
                continue
            R: Expr = S.One
            expansion: _LogPolynomial = {0: S.One}
            for factor in Mul.make_args(term):
                if not factor.has(x) or factor.is_rational_function(x) or _is_algebraic(factor, x):
                    R = R * factor
                    continue
                expanded = _expansion_at_infinity(factor, x, sample)
                if expanded is None:
                    return None
                expansion = _log_product(expansion, expanded)
            growth = _growth(R, x) if R.is_rational_function(x) else _algebraic_growth(R, x, sample)
            if growth is None:
                return None
            c, n = growth
            if n > 0:
                return None
            if n == 0:
                for k, coefficient in expansion.items():
                    total[k] = total.get(k, S.Zero) + c * coefficient
    for k, coefficient in total.items():
        if k > 0 and _vanishes(coefficient, sample) is not True:
            return None
    return total.get(0, S.Zero)


def limit_at_point(F: Expr, x: Symbol, point: Expr, direction: str, sample: Sample = None) -> Optional[Expr]:
    """The limit at the finite ``point`` from above (``direction``
    ``'+'``) or below (``'-'``) of a sum of rational functions of ``x``
    times at most one logarithm of a polynomial (or of its absolute
    value) or one arctangent, such as the antiderivatives of this
    module, where logarithms of polynomials with a simple zero at the
    point cancel: on the side of the limit ``log(D) = log(h) +
    log(+-D'(point)) + o(1)`` with ``h = |x - point|``, the positive
    factor taken out of the logarithm, the coefficients of ``log(h)``
    must cancel and the constants are summed. The zeros are recognised
    at the ``sample`` of the parameters when one is given (the point is
    then an expression in them, ``sqrt(a)`` for ``log(x**2 - a)``).
    ``None`` when the limit is not finite or ``F`` is of another shape.

    >>> from sympy_extras.core import symbols, sqrt, Rational
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.logarithmic import limit_at_point
    >>> x, a = symbols('x a')
    >>> F = x*log(x**2 - a) - sqrt(a)*log(x - sqrt(a))
    >>> limit_at_point(F, x, sqrt(a), '+', {a: Rational(1, 2)})
    sqrt(a)*log(2*sqrt(a))
    >>> limit_at_point(F, x, sqrt(a), '-', {a: Rational(1, 2)})
    sqrt(a)*log(-2*sqrt(a)) - I*pi*sqrt(a)
    """
    if direction not in ('+', '-'):
        raise ValueError("the direction is '+' or '-'")
    constant: Expr = S.Zero
    logarithmic: Expr = S.Zero
    for outer in Add.make_args(F):
        for term in _distributed(outer, x):
            if not term.has(x):
                constant = constant + term
                continue
            special = [factor for factor in Mul.make_args(term) if isinstance(factor, Log) and factor.has(x)]
            if len(special) > 1:
                # (the logarithms at a zero of their arguments)
                special = [node for node in special if _zero_argument(node, x, point, sample)]
            if len(special) == 1:
                node = special[0]
                argument = node.args[0]
                absolute = isinstance(argument, Abs)
                inner = argument.args[0] if absolute else argument
                if isinstance(inner, Expr) and inner.is_polynomial(x) and _vanishes(inner.subs(x, point), sample):
                    R = term / node
                    if not R.is_rational_function(x) and _vanishes_with_derivative(R, x, point, sample):
                        # a factor which is zero at the point and has a
                        # derivative there is O(h), and h*log(h) tends to 0
                        # (log(L)*log(1 - L/c) beside polylog(2, L/c), the
                        # antiderivative of log(L)/(x - r), at a zero of L)
                        continue
                    slope = _deflated(inner, x, point)
                    if slope is None or not R.is_rational_function(x) or _vanishes(slope, sample) is not False:
                        return None
                    try:
                        r = R.subs(x, point)
                    except (ZeroDivisionError, ValueError, TypeError):
                        return None
                    if r.has(nan, zoo, oo, -oo):
                        return None
                    side = slope if direction == '+' else -slope
                    logarithmic = logarithmic + r
                    constant = constant + r * log(abs_(side) if absolute else side)
                    continue
            try:
                value = term.subs(x, point)
            except (ZeroDivisionError, ValueError, TypeError):
                return None
            if value.has(nan, zoo, oo, -oo):
                return None
            constant = constant + value
    if _vanishes(logarithmic, sample) is not True:
        return None
    return constant
