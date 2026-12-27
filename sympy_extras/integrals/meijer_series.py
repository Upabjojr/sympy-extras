"""Integrals over `(0, \\infty)` of integrands which are not finite sums of
products of G-functions: series of exponentials integrated term by term.

The Meijer G-function method (:mod:`.meijerint`) integrates finite sums of
products of at most two G-functions. Factors such as `1/\\cosh x`,
`1/(e^x \\pm 1)`, `x/\\sinh x`, `\\tanh x - 1` or `\\log(1 - e^{-x})` are not
G-functions, but on `(0, \\infty)` they are convergent series of
exponentials, which are:

.. math::

    \\frac{1}{e^{cx} - 1} = \\sum_{k \\ge 1} e^{-kcx}, \\qquad
    \\frac{1}{\\cosh cx} = 2 \\sum_{k \\ge 0} (-1)^k e^{-(2k+1)cx}, \\qquad
    \\log(1 - e^{-cx}) = -\\sum_{k \\ge 1} \\frac{e^{-kcx}}{k}.

The integral of the product of such a factor with the rest `h` of the
integrand is then the series of the Laplace transforms of `h` at the rates
of the exponentials, summed in closed form ([GR]_ 3.411, 3.523, 3.551,
4.231; [DLMF]_ 25.5.1, 25.5.2, 25.11.25, 25.14.5):

.. math::

    \\int_0^\\infty \\frac{x^{s-1}}{e^x - 1}\\, dx = \\Gamma(s) \\zeta(s), \\quad
    \\int_0^\\infty \\frac{x^{s-1}}{e^x + 1}\\, dx = \\Gamma(s) \\eta(s), \\quad
    \\int_0^\\infty \\frac{x^{s-1}}{\\cosh x}\\, dx = 2 \\Gamma(s) \\beta(s).

The steps of :func:`meijerint_series`:

1. **The variable of the series.** The hyperbolic functions are written as
   exponentials. The exponentials `e^{cx + d}` whose rates `c` are rational
   multiples of one another form a class; for a class, `c_0 > 0` is the
   greatest common divisor of the rates (`c = n c_0`, `n` an integer), and
   `y = e^{-c_0 x}`, which runs over `(0, 1)`. The integrand must be `h(x)
   R(y)`, the rest `h` free of the exponentials of the class, with `R` one
   of

   * a rational function `y^v N(y)/D(y^d)` whose denominator has its roots
     `p` (in `Y = y^d`) in closed form and outside the open unit disc,
     `|p| \\ge 1`. It is expanded by partial fractions: for each residue
     class `r` of the exponents of `N` modulo `d`, a polynomial part (finitely
     many exponentials) and `\\sum_k C_p(k) p^{-k} y^{v + r + dk}` for each
     root, with `C_p` a polynomial in `k` (from the binomial series of
     `(1 - Y/p)^{-i}`);
   * a monomial times `\\log(\\kappa y^a (1 - w Y))` (`\\kappa > 0`,
     `|w| \\le 1`): `\\log \\kappa - a c_0 x - \\sum_{k \\ge 1} w^k Y^k / k`;
   * a monomial times `\\mathrm{Li}_n(w Y)` (`|w| \\le 1`):
     `\\sum_{k \\ge 1} w^k Y^k / k^n`.

2. **The terms.** The rest is written as `h = \\sum_i e^{\\beta_i x}
   h_i(x)` (real `\\beta_i`; the exponentials of other rates), and the
   Laplace transform `M_i(\\mu) = \\int_0^\\infty e^{-\\mu x} h_i(x)\\, dx` is
   computed once, for a symbolic `\\mu > 0`, by
   :func:`~sympy_extras.integrals.meijerint.meijerint_definite`, with the
   condition under which it holds. The term of index `k` of the series
   with the exponential `y^{e(k)}` is `C(k) w^k \\sum_i M_i(c_0 e(k) -
   \\beta_i)`. The exponentials with `e(k) \\le 0` (finitely many) are
   integrated one by one.

3. **The sum** (:func:`series_sum`). A term which is a rational function of
   `k` is decomposed into partial fractions over the roots of its
   denominator: the multiple poles give Hurwitz zeta values, the simple
   poles digamma values (their coefficients must add up to zero when
   `w = 1`), and with a factor `w^k \\ne 1` both give Lerch's transcendent.
   A term `P(k) (k + a)^{-\\sigma}` with a symbolic or non-integral exponent
   gives `\\sum_j c_j \\Phi(w, \\sigma - j, a)` (:func:`lerch_sum`). Lerch's
   transcendent is written with the named functions where it is one:
   `\\zeta(\\sigma)`, `\\zeta(\\sigma, a)`, the Dirichlet eta function, the
   Dirichlet beta function `\\beta(\\sigma) = 4^{-\\sigma} (\\zeta(\\sigma,
   1/4) - \\zeta(\\sigma, 3/4))` (`\\pi/4`, Catalan's constant and the Euler
   numbers at the integers), digamma values (reflected in pairs into
   cotangents), polylogarithms and the Hurwitz zeta values of the roots of
   unity [DLMF]_ 25.14. For a symbolic exponent, a difference of Hurwitz
   zeta values whose poles at `\\sigma = 1` cancel is left as Lerch's
   transcendent, which is entire in `\\sigma` (the closed form would be
   undefined at that isolated value): `\\beta(s) = 2^{-s} \\Phi(-1, s,
   1/2)`.

4. **The interchange of the sum and the integral** is proved, not checked:

   * the pieces of `R` with a pole at `Y = 1` (of order at most `m`) have
     coefficients of one sign from some index on, and Fubini's theorem
     applies when `\\int_0^\\infty x^{-m} e^{-a x} |h(x)|\\, dx < \\infty`,
     `a = c_0 e_{\\min}` the smallest rate of the series, that is when the
     integral converges absolutely: near 0 this is `\\Re \\rho > m - 1` for
     the leading term `x^\\rho` of `h` there (a condition of the result),
     near infinity it is the condition of the first term;
   * the other pieces (poles `|p| > 1`, or `|p| = 1` and `p \\ne 1`, and the
     logarithm and polylogarithm with `w \\ne 1`) are bounded on `0 \\le Y <
     1`: for `0 < r < 1` the series of `R(rY)` converges absolutely and
     uniformly and the interchange holds; as `r \\to 1^-` the integrals
     converge to that of `R(Y)` by dominated convergence (the bound times
     `e^{-ax} |h|`), and the closed forms, analytic in `w` off `[1, \\infty)`,
     converge to their values at `w`: the sum is Abel's sum of the series,
     which is its sum when the series converges (alternating series such
     as that of `1/\\cosh^2 x` against `1` diverge, and Abel's sum is the
     integral).

   Absolute convergence is read off the conditions of
   :func:`~sympy_extras.integrals.meijerint.meijerint_definite` for the
   first term, which is why the rest must be *regular*: its functions have
   polynomial arguments with real coefficients (no `\\sin(1/x)`, whose
   integral converges without converging absolutely), its exponentials
   real rates. The conditions are sufficient, not necessary: for the
   pieces with a pole at `Y = 1` and a symbolic exponent `\\sigma` of the
   Lerch terms, `\\Re(\\sigma) > 1 + j` is required of each power `(k +
   a)^{j - \\sigma}` separately (so that `s = 1`, where two Hurwitz zeta
   functions have poles which cancel, is not claimed), and integrals which
   converge only conditionally are not claimed.

The module works on the objects of :mod:`sympy_extras.core` and imports no
SymPy.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import exp, cosh, sinh, log
>>> from sympy_extras.integrals.meijer_series import meijerint_series
>>> x = Symbol('x', positive=True)
>>> s = Symbol('s', positive=True)
>>> meijerint_series(1/cosh(x), x)
(pi/2, True)
>>> meijerint_series(x/sinh(x), x)
(pi**2/4, True)
>>> meijerint_series(x**(s - 1)/(exp(x) - 1), x)
(gamma(s)*zeta(s), s > 1)
>>> meijerint_series(x/(exp(x) + 1), x)
(pi**2/12, True)
>>> meijerint_series(log(1 - exp(-x)), x)
(-pi**2/6, True)

References
==========

.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th ed., Academic Press, 2007.
.. [DLMF] *NIST Digital Library of Mathematical Functions*,
   https://dlmf.nist.gov, chapter 25 (zeta and related functions).
.. [Hardy] G. H. Hardy, *Divergent Series*, Oxford, 1949, section 1.3
   (Abel's sums) and Theorem 7 (Abel's theorem).
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from math import gcd, lcm
from typing import Final, Optional

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import ask
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import diff, expand, expand_complex, expand_mul
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, and_, false, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Catalan, I, Integer, Rational, nan, oo, pi, zoo
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import ge, gt
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import factorial
from sympy_extras.functions.combinatorial.numbers import bernoulli, euler
from sympy_extras.functions.elementary.complexes import Im, Re, abs_, re
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Coth, Csch, Sech, Sinh, Tanh, atanh, coth, sinh
from sympy_extras.functions.elementary.trigonometric import Cot, Tan, atan, cot, sin
from sympy_extras.functions.special.delta_functions import Heaviside, heaviside
from sympy_extras.functions.special.gamma_functions import PolyGamma, polygamma
from sympy_extras.functions.special.zeta_functions import PolyLog, Zeta, dirichlet_eta, lerchphi, polylog, zeta
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.settings import settings
from sympy_extras.simplify.powsimp import powsimp
from sympy_extras.simplify.radsimp import radsimp

__all__ = ['SeriesPiece', 'ExponentialSeries', 'exponential_series', 'lerch_sum', 'dirichlet_beta_value',
           'series_sum', 'meijerint_series', 'zeta_mellin_transform']

#: a value and the condition under which it holds
ConditionalExpr = tuple[Expr, Boolean]

_HYPERBOLIC: Final = (Sinh, Cosh, Tanh, Coth, Sech, Csch)
_COUNTER: Final = itertools.count()
#: the orders of the roots of unity whose Lerch values are written with Hurwitz zeta values
_ROOT_OF_UNITY_ORDERS: Final = range(3, 13)


def _fresh(name: str, **assumptions: bool) -> Dummy:
    """A dummy with a name of its own (the typed polynomials map their
    symbols by name)."""
    return Dummy('%s%d' % (name, next(_COUNTER)), **assumptions)


def _evaluated(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e.xreplace(rule)`` with the rebuilt nodes evaluated."""
    return as_expr(e._xreplace_evaluated(rule))


def _is_true(query: Boolean) -> bool:
    if isinstance(query, BooleanTrue):
        return True
    if isinstance(query, BooleanFalse):
        return False
    return ask(query) is True


def _integer(e: Expr) -> Optional[int]:
    return int(e) if isinstance(e, Integer) else None


def _fraction(e: Expr) -> Optional[Fraction]:
    if isinstance(e, Rational):
        p, q = e.as_numer_denom()
        if isinstance(p, Integer) and isinstance(q, Integer):
            return Fraction(int(p), int(q))
    return None


# ---------------------------------------------------------------------
# Lerch's transcendent and its named special cases
# ---------------------------------------------------------------------

def _euler_number(n: int) -> Expr:
    return euler(Integer(n))


def dirichlet_beta_value(s: ExprLike) -> Expr:
    """Dirichlet's beta function `\\beta(s) = \\sum_{k \\ge 0} (-1)^k
    (2k + 1)^{-s}` (its analytic continuation, Abel's sum for `\\Re s \\le
    0`): `\\pi/4` at 1, Catalan's constant at 2, `(-1)^m E_{2m}
    \\pi^{2m+1}/(4^{m+1} (2m)!)` at the odd integers `2m + 1` and `E_n/2` at
    `-n` ([DLMF]_ 25.11.35 with the Euler numbers of 24.2.6, 24.7),
    `4^{-s} (\\zeta(s, 1/4) - \\zeta(s, 3/4))` at the other numbers and
    `2^{-s} \\Phi(-1, s, 1/2)` for a symbolic `s` (the package has no
    function node for it; Lerch's transcendent is entire in `s` where the
    Hurwitz zeta values have poles at `s = 1`, which cancel).

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.integrals.meijer_series import dirichlet_beta_value
    >>> dirichlet_beta_value(Integer(1)), dirichlet_beta_value(Integer(2)), dirichlet_beta_value(Integer(3))
    (pi/4, Catalan, pi**3/32)
    >>> dirichlet_beta_value(Symbol('s'))
    lerchphi(-1, s, 1/2)/2**s
    """
    sigma = to_expr(s)
    n = _integer(sigma)
    if n is not None:
        if n == 1:
            return pi / 4
        if n == 2:
            return Catalan
        if n > 0 and n % 2 == 1:
            m = (n - 1) // 2
            return Integer(-1)**m * _euler_number(2 * m) * pi**n / (Integer(4)**(m + 1) * factorial(Integer(2 * m)))
        if n <= 0:
            return _euler_number(-n) / 2
    if not sigma.is_number:
        return lerchphi(-1, sigma, Rational(1, 2)) / Integer(2)**sigma
    return (zeta(sigma, Rational(1, 4)) - zeta(sigma, Rational(3, 4))) / Integer(4)**sigma


def _hurwitz(sigma: Expr, a: Expr) -> Expr:
    """`\\zeta(\\sigma, a) = \\sum_{k \\ge 0} (k + a)^{-\\sigma}` (``sigma != 1``)
    with the Riemann zeta function for the integers and half-integers
    ``a`` and the Bernoulli polynomials at the non-positive integers
    ``sigma`` ([DLMF]_ 25.11.11, 25.11.13)."""
    n = _integer(sigma)
    if n is not None and n <= 0:
        return -bernoulli(Integer(1 - n), a) / Integer(1 - n)
    q = _fraction(a)
    if q is not None and q > 1 and q.denominator > 2:
        # zeta(sigma, a) = zeta(sigma, a - n) - sum((a - n + j)**(-sigma), j < n)
        n_ = int(q - 1) if q.denominator == 1 else int(q)
        low = a - n_
        return zeta(sigma, low) - add(*[(low + j)**(-sigma) for j in range(n_)])
    if q is not None and q > 0 and q.denominator in (1, 2):
        if q.denominator == 1:
            head: Expr = zeta(sigma)
            start = Fraction(1)
        else:
            head = (Integer(2)**sigma - 1) * zeta(sigma)
            start = Fraction(1, 2)
        missing = [Rational(start.numerator, start.denominator) + j for j in range(int(q - start))]
        return head - add(*[m**(-sigma) for m in missing])
    return zeta(sigma, a)


def _eta(sigma: Expr) -> Expr:
    """Dirichlet's eta function, with ``zeta`` at the odd integers."""
    n = _integer(sigma)
    if n == 1:
        return log(Integer(2))
    if n is not None:
        return (1 - Integer(2)**(1 - n)) * zeta(sigma)
    return dirichlet_eta(sigma)


def _root_of_unity_order(w: Expr) -> Optional[int]:
    for order in _ROOT_OF_UNITY_ORDERS:
        if expand(w**order) == 1:
            return order
    return None


def _power_sum(w: Expr, n: int, a: Expr) -> Expr:
    """``Sum(w**k*(k + a)**n, (k, 0, oo))`` for an integer ``n >= 0`` and
    ``w != 1``: a rational function of ``w`` (Abel's sum on the unit
    circle), from ``(W d/dW)**j 1/(1 - W)``."""
    W = _fresh('W')
    total: Expr = S.Zero
    g: Expr = 1 / (1 - W)
    for j in range(n + 1):
        if j:
            g = cancel(W * diff(g, W))
        total += Integer(_binomial(n, j)) * a**(n - j) * g
    return cancel(total.subs(W, w))


def _binomial(n: int, j: int) -> int:
    value = 1
    for i in range(j):
        value = value * (n - i) // (i + 1)
    return value


def lerch_sum(w: ExprLike, sigma: ExprLike, a: ExprLike) -> Optional[Expr]:
    """`\\Phi(w, \\sigma, a) = \\sum_{k \\ge 0} w^k (k + a)^{-\\sigma}` with the
    named functions where it is one, for `|w| \\le 1` and `a` not a
    non-positive integer; ``None`` for `w = 1`, `\\sigma = 1` (divergent).

    For `w = 1` the value is that of the convergent series only when `\\Re
    \\sigma > 1` (the analytic continuation otherwise); for `|w| = 1 \\ne w`
    it is Abel's sum, which is the sum whenever the series converges, and
    the value at `w` of the analytic continuation for every `\\sigma`
    ([DLMF]_ 25.14.1, 25.14.2, 25.11.1).

    * `w = 1`: `\\zeta(\\sigma, a)`, `\\zeta(\\sigma)` and `(2^\\sigma - 1)
      \\zeta(\\sigma)` at the integers and half-integers;
    * `w = -1`: `\\eta(\\sigma)` at `a = 1`, `2^\\sigma \\beta(\\sigma)` at `a =
      1/2` (:func:`dirichlet_beta_value`), `2^{-\\sigma} (\\zeta(\\sigma, a/2) -
      \\zeta(\\sigma, (a + 1)/2))` otherwise for a number `\\sigma`, digamma
      values for `\\sigma = 1`, ``lerchphi`` for a symbolic `\\sigma`;
    * a root of unity `w` of order `N \\le 12`: `N^{-\\sigma} \\sum_r w^r
      \\zeta(\\sigma, (a + r)/N)` for a number `\\sigma`;
    * otherwise `\\mathrm{Li}_\\sigma(w)/w` at `a = 1`, ``lerchphi``.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Rational, Symbol
    >>> from sympy_extras.integrals.meijer_series import lerch_sum
    >>> s = Symbol('s')
    >>> lerch_sum(1, s, 1), lerch_sum(-1, s, 1), lerch_sum(-1, 2, Rational(1, 2))
    (zeta(s), dirichlet_eta(s), 4*Catalan)
    >>> lerch_sum(-1, 1, 1), lerch_sum(Rational(1, 2), 2, 1)
    (log(2), -log(2)**2 + pi**2/6)
    """
    w_, sigma_, a_ = to_expr(w), to_expr(sigma), to_expr(a)
    n = _integer(sigma_)
    if w_ == 1:
        if n == 1:
            return None
        return _hurwitz(sigma_, a_)
    if n is not None and n <= 0:
        return _power_sum(w_, -n, a_)
    if w_ == -1:
        return _alternating(sigma_, a_)
    order = _root_of_unity_order(w_)
    if order is not None:
        if n == 1:
            return -add(*[w_**r * polygamma(0, (a_ + r) / order) for r in range(order)]) / order
        if not sigma_.is_number:
            return lerchphi(w_, sigma_, a_)
        return add(*[w_**r * _hurwitz(sigma_, (a_ + r) / order) for r in range(order)]) / Integer(order)**sigma_
    if n == 1 and a_ == Rational(1, 2):
        # sum(w**k/(k + 1/2)) = 2*atanh(sqrt(w))/sqrt(w)
        if _is_true(gt(0, w_)):
            return 2 * atan(sqrt(-w_)) / sqrt(-w_)
        if _is_true(gt(w_, 0)):
            return 2 * atanh(sqrt(w_)) / sqrt(w_)
    shift = _integer(a_)
    if shift is not None and shift >= 1:
        head = -log(1 - w_) if n == 1 else polylog(sigma_, w_)
        return (head - add(*[w_**j / Integer(j)**sigma_ for j in range(1, shift)])) / w_**shift
    return lerchphi(w_, sigma_, a_)


def _alternating(sigma: Expr, a: Expr) -> Expr:
    """``Sum((-1)**k*(k + a)**(-sigma), (k, 0, oo))``."""
    n = _integer(sigma)
    q = _fraction(a)
    if q is not None and q > 0 and q.denominator == 1:
        shift = int(q)
        head = _eta(sigma)
        return Integer(-1)**(shift - 1) * (head - add(*[Integer(-1)**(j - 1) / Integer(j)**sigma
                                                       for j in range(1, shift)]))
    if q is not None and q > 0 and q.denominator == 2:
        shift = int(q - Fraction(1, 2))
        head = dirichlet_beta_value(sigma)
        rest = add(*[Integer(-1)**j / Integer(2 * j + 1)**sigma for j in range(shift)])
        return Integer(2)**sigma * Integer(-1)**shift * (head - rest)
    if n == 1:
        return (polygamma(0, (a + 1) / 2) - polygamma(0, a / 2)) / 2
    if not sigma.is_number:
        # entire in sigma (the Hurwitz zeta values of the difference have
        # poles at sigma = 1)
        return lerchphi(-1, sigma, a)
    return (_hurwitz(sigma, a / 2) - _hurwitz(sigma, (a + 1) / 2)) / Integer(2)**sigma


# ---------------------------------------------------------------------
# Sums of the termwise integrals
# ---------------------------------------------------------------------

def _all_roots(p: Poly) -> Optional[dict[Expr, int]]:
    found = attempt(lambda: roots(p), settings.timeout, native=True)
    if not isinstance(found, dict) or sum(found.values()) != p.degree():
        return None
    return found


def _partial_fractions(term: Expr, k: Dummy) -> Optional[tuple[Expr, list[tuple[Expr, Expr, int]]]]:
    """The polynomial part and the partial fractions ``(c, r, m)``, the
    terms ``c/(k - r)**m``, of a rational function of ``k`` over the roots
    of its denominator in closed form."""
    constant, variable = term.as_independent(k, as_Add=False)
    numerator, denominator = cancel(variable).as_numer_denom()
    p_num = _poly(numerator, k)
    p_den = _poly(denominator, k)
    if p_num is None or p_den is None:
        return None
    try:
        quotient, remainder = p_num.div(p_den)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    if p_den.degree() == 0:
        return constant * quotient.as_expr(), []
    found = _all_roots(p_den)
    if found is None:
        return None
    leading = p_den.LC()
    rest = constant * remainder.as_expr()
    terms: list[tuple[Expr, Expr, int]] = []
    for r, m in found.items():
        others = mul(leading, *[(k - q)**n for q, n in found.items() if q != r])
        g = rest / others
        for i in range(m, 0, -1):
            order = m - i
            derivative = diff(g, k, order) if order else g
            c = cancel(derivative.subs(k, r) / factorial(Integer(order)))
            if c != 0:
                terms.append((c, r, i))
    return constant * quotient.as_expr(), terms


def _poly(e: Expr, k: Symbol) -> Optional[Poly]:
    """``Poly(e, k)``, over ``EX`` when the coefficients are in a domain
    which the typed polynomials do not have (``QQ<sqrt(3)*I>``)."""
    for domain in (None, 'EX'):
        try:
            return Poly(e, k, domain=domain)
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            continue
    return None


def _rational_series(term: Expr, w: Expr, k: Dummy, start: int) -> Optional[Expr]:
    """``Sum(w**k*term, (k, start, oo))`` for a rational function ``term``
    of ``k``: partial fractions, Hurwitz zeta and digamma values for ``w =
    1`` (``None`` when the series diverges), Lerch values otherwise."""
    found = _partial_fractions(term, k)
    if found is None:
        return None
    polynomial, fractions_ = found
    total: Expr = S.Zero
    simple: Expr = S.Zero
    for c, r, m in fractions_:
        a = expand(start - r)
        if isinstance(a, Integer) and a <= 0:
            return None
        if w == 1:
            if m == 1:
                simple += c
                total -= c * polygamma(0, a)
            else:
                total += c * _hurwitz(Integer(m), a)
            continue
        value = lerch_sum(w, Integer(m), a)
        if value is None:
            return None
        total += c * w**start * value
    if polynomial != 0:
        if w == 1:
            return None
        p = _poly(polynomial, k)
        if p is None:
            return None
        for (degree,), c in p.terms():
            total += c * w**start * _power_sum(w, degree, Integer(start))
    if w == 1 and cancel(simple) != 0:
        return None
    return total


def _linear(base: Expr, k: Dummy) -> Optional[tuple[Expr, Expr]]:
    """``(p, q)`` with ``base = p*k + q``, ``None`` when it is not linear."""
    if not base.has(k):
        return None
    p = diff(base, k)
    if p.has(k):
        return None
    return p, expand(base - p * k)


def _lerch_form(piece: Expr, k: Dummy) -> Optional[list[tuple[Expr, Expr, Expr]]]:
    """``piece`` as ``sum(c*(k + a)**(-sigma))``, ``(c, sigma, a)``, when it
    is a polynomial in ``k`` times one power of a linear function of ``k``
    with a non-integral exponent (``(p*k + q)**e = p**e*(k + q/p)**e`` for
    ``p > 0``); ``None`` otherwise."""
    constant: Expr = S.One
    polynomial: Expr = S.One
    exponents: dict[Expr, Expr] = {}
    for factor_ in Mul.make_args(piece):
        if not factor_.has(k):
            constant *= factor_
            continue
        if isinstance(factor_, Pow):
            base, e = factor_.base, factor_.exp
        else:
            base, e = factor_, S.One
        if e.has(k):
            return None
        line = _linear(base, k)
        if line is None:
            n = _integer(e)
            if n is None or n < 0 or not base.is_polynomial(k):
                return None
            polynomial *= factor_
            continue
        p, q = line
        if _integer(e) is None and not _is_true(gt(p, 0)):
            return None
        a = cancel(q / p)
        constant *= p**e
        exponents[a] = exponents.get(a, S.Zero) + e
    lerch = [a for a, e in exponents.items() if _integer(expand(e)) is None]
    if len(lerch) != 1:
        return None
    a_ = lerch[0]
    for a, e in exponents.items():
        if a != a_:
            n = _integer(expand(e))
            if n is None or n < 0:
                return None
            polynomial *= (k + a)**n
    sigma = expand(-exponents[a_])
    u = _fresh('u')
    p_u = _poly(expand(polynomial.subs(k, u - a_)), u)
    if p_u is None:
        return None
    return [(constant * c, sigma - degree, a_) for (degree,), c in p_u.terms()]


def series_sum(term: ExprLike, w: ExprLike, k: Dummy, start: int = 0) -> Optional[ConditionalExpr]:
    """``Sum(w**k*term, (k, start, oo))`` in closed form with the condition of
    its convergence for ``w = 1`` (``|w| <= 1``; for ``|w| = 1 != w`` the
    value is Abel's sum, see the module docstring): a rational function of
    ``k`` by partial fractions, a polynomial times a power of a linear
    function with a symbolic exponent by Lerch's transcendent
    (:func:`lerch_sum`); other terms by the summation of :mod:`.series` when
    the series is proved to converge. ``None`` when no closed form is found.

    For ``w = 1`` a term ``(k + a)**(j - sigma)`` requires ``re(sigma) > 1 +
    j`` (a sufficient condition when two such terms cancel).

    Examples
    ========

    >>> from sympy_extras.core import Dummy, Symbol
    >>> from sympy_extras.integrals.meijer_series import series_sum
    >>> k = Dummy('k', integer=True, nonnegative=True)
    >>> s = Symbol('s')
    >>> series_sum(1/(2*k + 1)**2, -1, k)
    (Catalan, True)
    >>> series_sum((k + 1)**(-s), 1, k)
    (zeta(s), re(s) > 1)
    >>> series_sum(1/((k + 1)*(k + 2)), 1, k)
    (1, True)
    """
    term_, w_ = to_expr(term), to_expr(w)
    if term_ == 0:
        return S.Zero, true
    if term_.is_rational_function(k):
        value = _rational_series(term_, w_, k, start)
        return None if value is None else (value, true)
    # the factors exp(alpha*k), c**k of the terms join the ratio
    groups: dict[Expr, list[Expr]] = {}
    found = _geometric_pieces(term_, k)
    if found is None:
        return _fallback_sum(term_, w_, k, start)
    for q, rest in found:
        ratio = expand(w_ * q)
        groups.setdefault(ratio, []).extend(Add.make_args(expand_mul(rest)))
    total: Expr = S.Zero
    conditions: list[Boolean] = []
    for ratio, pieces in groups.items():
        if ratio != w_ and not _is_true(ge(1, abs_(ratio))):
            return None
        rational: list[Expr] = []
        powers: list[tuple[Expr, Expr, Expr]] = []
        for piece in pieces:
            if piece.is_rational_function(k):
                rational.append(piece)
                continue
            form = _lerch_form(piece, k)
            if form is None:
                return _fallback_sum(term_, w_, k, start)
            powers.extend(form)
        if rational:
            value = _rational_series(add(*rational), ratio, k, start)
            if value is None:
                return _fallback_sum(term_, w_, k, start)
            total += value
        for c, sigma, a in powers:
            shift = expand(a + start)
            if isinstance(shift, Integer) and shift <= 0:
                return None
            value_ = lerch_sum(ratio, sigma, shift)
            if value_ is None:
                return None
            total += c * ratio**start * value_
            if ratio == 1:
                conditions.append(gt(re(sigma), 1))
    return total, and_(*conditions)


def _geometric_pieces(term: Expr, k: Dummy) -> Optional[list[tuple[Expr, Expr]]]:
    """The additive pieces ``q**k*rest`` of ``term`` as ``(q, rest)``, the
    factors ``exp(alpha*k + beta)``, ``exp(alpha*k + beta)**n`` and
    ``c**(alpha*k + beta)`` of the numerators and denominators gathered in
    ``q`` (the numerators expanded, the denominators kept as products)."""
    pieces: list[tuple[Expr, Expr]] = []
    for summand in Add.make_args(term):
        numerator, denominator = summand.as_numer_denom()
        below = [(f, -1) for f in Mul.make_args(denominator)]
        for part in Add.make_args(expand_mul(numerator)):
            q: Expr = S.One
            rest: list[Expr] = []
            for factor_, sign in [(f, 1) for f in Mul.make_args(part)] + below:
                base: Expr = factor_
                power: Expr = S.One
                if isinstance(factor_, Pow) and not factor_.exp.has(k):
                    base, power = factor_.base, factor_.exp
                n = _integer(power)
                if isinstance(base, Exp) and base.has(k) and n is not None:
                    line = _linear(base.args[0], k)
                    if line is None:
                        return None
                    q *= exp(sign * n * line[0])
                    rest.append(exp(sign * n * line[1]))
                elif isinstance(factor_, Pow) and factor_.exp.has(k) and not factor_.base.has(k):
                    line = _linear(factor_.exp, k)
                    if line is None:
                        return None
                    q *= factor_.base**(sign * line[0])
                    rest.append(factor_.base**(sign * line[1]))
                else:
                    rest.append(factor_**sign)
            pieces.append((q, mul(*rest)))
    return pieces


def _hypergeometric(term: Expr, k: Dummy) -> bool:
    """Whether ``term(k + 1)/term(k)`` is a rational function of ``k``."""
    ratio = attempt(lambda: cancel(term.subs(k, k + 1) / term), settings.timeout, native=True)
    return ratio is not None and ratio.is_rational_function(k)


def _fallback_sum(term: Expr, w: Expr, k: Dummy, start: int) -> Optional[ConditionalExpr]:
    """The summation of :mod:`.series` for a hypergeometric term, for a
    series proved convergent (a convergent series has its sum as Abel's
    sum)."""
    summand = w**k * term
    if not _hypergeometric(summand, k):
        return None
    from sympy_extras.concrete.convergence import sum_convergence
    from .series import sum_series
    verdict = attempt(lambda: sum_convergence(summand, k, None, max(start, 1)), settings.timeout, native=True)
    if not isinstance(verdict, BooleanTrue):
        return None
    value = sum_series(summand, k, start)
    if value is None or value.has(nan, zoo, oo):
        return None
    return value, true


# ---------------------------------------------------------------------
# The expansion
# ---------------------------------------------------------------------

class SeriesPiece:
    """The series ``Sum(coefficient(k)*ratio**k*y**(exponent + step*k), (k,
    start, oo))`` of a factor written in ``y = exp(-c0*x)``.

    Attributes
    ==========

    coefficient : Expr
        A rational function of the index (a polynomial for the poles,
        ``-1/k`` for a logarithm).
    ratio : Expr
        The ratio ``w`` of the geometric part, ``|w| <= 1``.
    exponent : int
        The exponent of ``y`` at ``k = 0``.
    step : int
        The step of the exponents.
    start : int
        The first index.
    pole : bool
        Whether the piece comes from a pole at ``Y = 1`` (Fubini's theorem
        justifies it rather than Abel's).
    """

    __slots__ = ('coefficient', 'ratio', 'exponent', 'step', 'start', 'pole')

    def __init__(self, coefficient: Expr, ratio: Expr, exponent: int, step: int, start: int, pole: bool) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.ratio: Final[Expr] = ratio
        self.exponent: Final[int] = exponent
        self.step: Final[int] = step
        self.start: Final[int] = start
        self.pole: Final[bool] = pole

    def __repr__(self) -> str:
        return 'SeriesPiece(%s, %s, %d + %d*k, start=%d)' % (self.coefficient, self.ratio, self.exponent, self.step,
                                                           self.start)


class ExponentialSeries:
    """An integrand ``rest(x)*R(y)``, ``y = exp(-rate*x)``, with ``R(y)``
    expanded as ``sum(c*y**e for c, e in finite) + sum(pieces)``.

    Attributes
    ==========

    rest : Expr
        The factor free of the exponentials of the series.
    rate : Expr
        The rate ``c0 > 0`` of ``y = exp(-c0*x)``.
    index : Dummy
        The index ``k`` of the coefficients of the pieces.
    finite : list of (Expr, int)
        The finitely many exponentials ``c*y**e`` (``c`` may contain ``x``,
        from the logarithm of a power of ``y``).
    pieces : list of SeriesPiece
        The series.
    pole : int
        The order of the pole of ``R`` at ``y = 1`` (``x = 0``).
    """

    __slots__ = ('rest', 'rate', 'index', 'finite', 'pieces', 'pole')

    def __init__(self, rest: Expr, rate: Expr, index: Dummy, finite: list[tuple[Expr, int]],
                 pieces: list[SeriesPiece], pole: int) -> None:
        self.rest: Final[Expr] = rest
        self.rate: Final[Expr] = rate
        self.index: Final[Dummy] = index
        self.finite: Final[list[tuple[Expr, int]]] = finite
        self.pieces: Final[list[SeriesPiece]] = pieces
        self.pole: Final[int] = pole

    def __repr__(self) -> str:
        return 'ExponentialSeries(%s, rate=%s, finite=%s, pieces=%s)' % (self.rest, self.rate, self.finite,
                                                                         self.pieces)


def _exponential_form(f: Expr, x: Symbol) -> Expr:
    """``f`` with the hyperbolic functions of ``x`` and the powers ``b**(c*x)``
    written with ``exp``."""
    rule: dict[Basic, Basic] = {}
    for node in f.atoms(*_HYPERBOLIC):
        if node.has(x):
            rule[node] = node.rewrite(Exp)
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and node.exp.has(x) and not node.base.has(x):
            rule[node] = exp(node.exp * log(node.base))
    return _evaluated(f, rule) if rule else f


def _linear_rate(e: Exp, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(c, d)`` with the argument ``c*x + d`` of an exponential."""
    argument = e.args[0]
    c = diff(argument, x)
    if c.has(x) or c == 0:
        return None
    d = expand(argument - c * x)
    if d.has(x):
        return None
    return c, d


def _classes(exponentials: list[tuple[Exp, Expr, Expr]]) -> list[list[tuple[Exp, Expr, Expr, Fraction]]]:
    """The exponentials grouped by rates which are rational multiples of
    one another, with the ratio to the first of the class."""
    classes: list[list[tuple[Exp, Expr, Expr, Fraction]]] = []
    for node, c, d in exponentials:
        for members in classes:
            ratio = _fraction(cancel(c / members[0][1]))
            if ratio is not None:
                members.append((node, c, d, ratio))
                break
        else:
            classes.append([(node, c, d, Fraction(1))])
    return classes


def _rational_expansion(R: Expr, y: Dummy, k: Dummy) -> Optional[tuple[list[tuple[Expr, int]], list[SeriesPiece], int]]:
    """``R(y)`` (rational) as finitely many powers of ``y`` and series."""
    numerator, denominator = cancel(R).as_numer_denom()
    p_num = _poly(numerator, y)
    p_den = _poly(denominator, y)
    if p_num is None or p_den is None or p_num.is_zero:
        return None
    num_terms = [(degree, c) for (degree,), c in p_num.terms()]
    den_terms = [(degree, c) for (degree,), c in p_den.terms()]
    low_num = min(degree for degree, _ in num_terms)
    low_den = min(degree for degree, _ in den_terms)
    step = 0
    for degree, _ in den_terms:
        step = gcd(step, degree - low_den)
    if step == 0:
        return None
    v = low_num - low_den
    Y = _fresh('Y')
    D = add(*[c * Y**((degree - low_den) // step) for degree, c in den_terms])
    p_D = _poly(D, Y)
    if p_D is None:
        return None
    found = _all_roots(p_D)
    if found is None:
        return None
    for p in found:
        if p == 0 or not _is_true(ge(abs_(p), 1)):
            return None
    pole = found.get(S.One, 0)
    classes: dict[int, Expr] = {}
    for degree, c in num_terms:
        shifted = degree - low_num
        r = shifted % step
        classes[r] = classes.get(r, S.Zero) + c * Y**(shifted // step)
    finite: list[tuple[Expr, int]] = []
    pieces: list[SeriesPiece] = []
    leading = p_D.LC()
    for r, N in sorted(classes.items()):
        p_N = _poly(N, Y)
        if p_N is None:
            return None
        try:
            quotient, remainder = p_N.div(p_D)
        except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
            return None
        for (degree,), c in quotient.terms():
            finite.append((c, v + r + step * degree))
        rest = remainder.as_expr()
        if rest == 0:
            continue
        for p, m in found.items():
            others = mul(leading, *[(Y - q)**n for q, n in found.items() if q != p])
            g = rest / others
            coefficient: Expr = S.Zero
            for i in range(1, m + 1):
                order = m - i
                derivative = diff(g, Y, order) if order else g
                A = cancel(derivative.subs(Y, p) / factorial(Integer(order)))
                if A == 0:
                    continue
                # A/(Y - p)**i = A*(-p)**(-i)*(1 - Y/p)**(-i)
                binomial_ = mul(*[k + j for j in range(1, i)]) / factorial(Integer(i - 1))
                coefficient += A * (-p)**(-i) * binomial_
            coefficient = expand(radsimp(coefficient))
            if coefficient != 0:
                pieces.append(SeriesPiece(coefficient, expand(radsimp(1 / p)), v + r, step, 0, p == 1))
    return finite, pieces, pole


def _monomial(e: Expr, y: Dummy) -> Optional[tuple[Expr, int]]:
    """``(c, n)`` with ``e = c*y**n``."""
    c, n = cancel(e).as_coeff_exponent(y)
    m = _integer(n)
    if m is None or c.has(y):
        return None
    return c, m


def _logarithmic_expansion(R: Expr, y: Dummy, rate: Expr, x: Symbol,
                           k: Dummy) -> Optional[tuple[list[tuple[Expr, int]], list[SeriesPiece], int]]:
    """``c*y**e*log(kappa*y**a*(1 - w*y**n))`` and ``c*y**e*polylog(m, w*y**n)``
    as series (``|w| <= 1``, ``kappa > 0``)."""
    special = [f for f in Mul.make_args(R) if f.has(y) and isinstance(f, (Log, PolyLog))]
    if len(special) != 1:
        return None
    node = special[0]
    outer = _monomial(R / node, y)
    if outer is None:
        return None
    c, e = outer
    if isinstance(node, PolyLog):
        order = _integer(node.args[0])
        inner = _monomial(node.args[1], y)
        if order is None or order < 1 or inner is None or inner[1] <= 0:
            return None
        w, n = inner
        if not _is_true(ge(1, abs_(w))):
            return None
        piece = SeriesPiece(c * k**(-order), w, e, n, 1, False)
        return [], [piece], 0
    numerator, denominator = cancel(node.args[0]).as_numer_denom()
    below = _monomial(denominator, y)
    if below is None:
        return None
    p_log = _poly(numerator, y)
    if p_log is None:
        return None
    terms = p_log.terms()
    if len(terms) != 2:
        return None
    (high,), beta = terms[0]
    (low,), alpha = terms[1]
    kappa = cancel(alpha / below[0])
    w = cancel(-beta / alpha)
    a = low - below[1]
    if not _is_true(gt(kappa, 0)) or not _is_true(ge(1, abs_(w))):
        return None
    finite: list[tuple[Expr, int]] = []
    if kappa != 1:
        finite.append((c * log(kappa), e))
    if a != 0:
        # log(y**a) = -a*rate*x on the positive axis
        finite.append((-c * a * rate * x, e))
    piece = SeriesPiece(-c / k, w, e, high - low, 1, False)
    return finite, [piece], 0


def _separated(f: Expr, y: Dummy, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(h, R)`` with ``f = h(x)*R(y)``."""
    h_factors: list[Expr] = []
    r_factors: list[Expr] = []
    for factor_ in Mul.make_args(f):
        if not factor_.has(y):
            h_factors.append(factor_)
        elif not factor_.has(x):
            r_factors.append(factor_)
        else:
            return None
    return mul(*h_factors), mul(*r_factors)


def exponential_series(f: ExprLike, x: Symbol) -> Optional[ExponentialSeries]:
    """The factor of ``f`` which is a function of the exponentials of one
    class of commensurable rates, expanded as a series of exponentials on
    ``(0, oo)`` (see the module docstring); ``None`` when there is none or
    it has no convergent expansion there.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import cosh, exp
    >>> from sympy_extras.integrals.meijer_series import exponential_series
    >>> x = Symbol('x', positive=True)
    >>> exponential_series(x/cosh(x), x)
    ExponentialSeries(x, rate=1, finite=[], pieces=[SeriesPiece(2, -1, 1 + 2*k, start=0)])
    >>> exponential_series(1/(exp(x) - 1), x)
    ExponentialSeries(1, rate=1, finite=[], pieces=[SeriesPiece(1, 1, 1 + 1*k, start=0)])
    """
    e = _exponential_form(to_expr(f), x)
    exponentials: list[tuple[Exp, Expr, Expr]] = []
    for node in e.atoms(Exp):
        if isinstance(node, Exp) and node.has(x):
            found = _linear_rate(node, x)
            if found is not None:
                exponentials.append((node, found[0], found[1]))
    exponentials.sort(key=lambda t: str(t[0]))
    for members in _classes(exponentials):
        expansion = _class_expansion(e, x, members)
        if expansion is not None:
            return expansion
    return None


def _class_expansion(e: Expr, x: Symbol, members: list[tuple[Exp, Expr, Expr, Fraction]]) -> Optional[ExponentialSeries]:
    reference = members[0][1]
    if reference.is_real is not True:
        return None
    if _is_true(gt(reference, 0)):
        sign = 1
    elif _is_true(gt(0, reference)):
        sign = -1
    else:
        return None
    numerators = 0
    denominators = 1
    for _, _, _, ratio in members:
        numerators = gcd(numerators, ratio.numerator)
        denominators = lcm(denominators, ratio.denominator)
    unit = Fraction(numerators, denominators)
    rate = cancel(sign * reference * Rational(unit.numerator, unit.denominator))
    y = _fresh('y', positive=True)
    rule: dict[Basic, Basic] = {}
    for node, _, d, ratio in members:
        n = ratio / unit * sign
        rule[node] = exp(d) * y**(-int(n))
    separated = _separated(_evaluated(e, rule), y, x)
    if separated is None:
        return None
    h, R = separated
    k = _fresh('k', integer=True, nonnegative=True)
    if R.is_rational_function(y):
        expansion = _rational_expansion(R, y, k)
    else:
        expansion = _logarithmic_expansion(R, y, rate, x, k)
    if expansion is None:
        return None
    finite, pieces, pole = expansion
    if not pieces:
        return None
    return ExponentialSeries(h, rate, k, finite, pieces, pole)


# ---------------------------------------------------------------------
# The rest of the integrand and the termwise integrals
# ---------------------------------------------------------------------

def _real_polynomial(e: Expr, x: Symbol) -> bool:
    if not e.is_polynomial(x):
        return False
    p = _poly(e, x)
    if p is None:
        return False
    return all(c.is_real is True for c in p.coeffs())


def _regular(h: Expr, x: Symbol) -> bool:
    """Whether the functions of ``h`` have polynomial arguments with real
    coefficients and its powers positive polynomial bases: ``h`` behaves
    as a power of ``x`` (times logarithms) at 0, and its integrals against
    ``exp(-mu*x)``, ``mu > 0``, converge absolutely where they converge."""
    for node in preorder_traversal(h):
        if not isinstance(node, Expr) or not node.has(x) or node == x or isinstance(node, (Add, Mul)):
            continue
        if isinstance(node, Pow):
            if node.exp.has(x):
                return False
            if node.base == x:
                continue
            if not _real_polynomial(node.base, x) or not _is_true(gt(node.base.subs(x, _fresh('t', positive=True)), 0)):
                return False
            continue
        for argument in node.args:
            if isinstance(argument, Expr) and argument.has(x) and not _real_polynomial(argument, x):
                return False
    return True


def _rest_pieces(h: Expr, x: Symbol) -> Optional[list[tuple[Expr, Expr]]]:
    """``h`` as ``sum(exp(beta*x)*h_i)``, ``(beta, h_i)``, with real rates
    ``beta`` and regular ``h_i`` free of exponentials linear in ``x``."""
    linear = [node for node in h.atoms(Exp) if isinstance(node, Exp) and _linear_rate(node, x) is not None]
    terms = Add.make_args(expand_mul(h)) if linear else (h,)
    pieces: dict[Expr, Expr] = {}
    for term in terms:
        beta: Expr = S.Zero
        rest: list[Expr] = []
        for factor_ in Mul.make_args(term):
            found = _linear_rate(factor_, x) if isinstance(factor_, Exp) else None
            if found is not None:
                beta += found[0]
                rest.append(exp(found[1]))
            else:
                rest.append(factor_)
        h_i = mul(*rest)
        beta = expand(beta)
        if beta.is_real is not True or any(isinstance(node, Exp) and _linear_rate(node, x) is not None
                                           for node in h_i.atoms(Exp)):
            return None
        pieces[beta] = pieces.get(beta, S.Zero) + h_i
    found_pieces = [(beta, h_i) for beta, h_i in pieces.items() if h_i != 0]
    if not all(_regular(h_i, x) for _, h_i in found_pieces):
        return None
    return found_pieces


def _laplace(h: Expr, x: Symbol, mu: Dummy) -> Optional[ConditionalExpr]:
    """``Integral(exp(-mu*x)*h, (x, 0, oo))`` by the G-function method."""
    from .meijerint import meijerint_definite
    return meijerint_definite(exp(-mu * x) * h, x, S.Zero, oo)


def _for_all_rates(condition: Boolean, mu: Dummy, lowest: Expr, assumptions: list[Boolean]) -> Optional[Boolean]:
    """The condition ``condition(mu)`` for every ``mu >= lowest``: itself
    when it does not depend on ``mu``, true when ``ask`` proves it,
    ``None`` otherwise."""
    if not condition.has(mu):
        return condition
    t = _fresh('t', nonnegative=True)
    shifted = to_boolean(condition.subs(mu, lowest + t))
    if isinstance(shifted, BooleanTrue) or ask(shifted, assumptions) is True:
        return true
    return None


def _leading_exponent(h: Expr, x: Symbol) -> Optional[Expr]:
    """The exponent of the leading term ``c*x**rho`` of ``h`` at 0 (the
    logarithms in ``c`` aside); the step functions ``Heaviside(g(x))`` with
    ``g(0) != 0`` are constant near 0, ``oo`` when one is 0 there."""
    rule: dict[Basic, Basic] = {}
    for node in h.atoms(Heaviside):
        if isinstance(node, Heaviside):
            near = heaviside(node.args[0].subs(x, 0))
            if near not in (S.Zero, S.One):
                return None
            rule[node] = near
    near_zero = _evaluated(h, rule) if rule else h
    if near_zero == 0:
        return oo
    found = attempt(lambda: near_zero.leadterm(x), settings.timeout, native=True)
    if found is None or found[1].has(x):
        return None
    return found[1]


def _integrate_series(expansion: ExponentialSeries, x: Symbol) -> Optional[ConditionalExpr]:
    h, c0, k = expansion.rest, expansion.rate, expansion.index
    rests = _rest_pieces(h, x)
    if rests is None:
        return None
    betas = [beta for beta, _ in rests]

    def decaying(exponent: int) -> bool:
        return all(_is_true(gt(c0 * exponent - beta, 0)) for beta in betas)
    # the exponentials of non-positive exponents (rates of the Laplace
    # transforms not known to be positive) are integrated one by one
    finite = list(expansion.finite)
    pieces: list[SeriesPiece] = []
    for piece in expansion.pieces:
        start = piece.start
        while piece.exponent + piece.step * start <= 0 and not decaying(piece.exponent + piece.step * start):
            finite.append((cancel(piece.coefficient.subs(k, Integer(start)) * piece.ratio**start),
                           piece.exponent + piece.step * start))
            start += 1
        pieces.append(SeriesPiece(piece.coefficient, piece.ratio, piece.exponent, piece.step, start, piece.pole))
    conditions: list[Boolean] = []
    total: Expr = S.Zero
    from .meijerint import meijerint_definite
    for coefficient, exponent in finite:
        if coefficient == 0:
            continue
        integrand = coefficient * exp(-exponent * c0 * x) * h
        found = meijerint_definite(integrand, x, S.Zero, oo)
        if found is None:
            return None
        total += found[0]
        conditions.append(found[1])
    lowest = min(piece.exponent + piece.step * piece.start for piece in pieces)
    mu = _fresh('mu', positive=True)
    transforms: list[tuple[Expr, Expr]] = []
    assumptions: list[Boolean] = []
    for beta, h_i in rests:
        found = _laplace(h_i, x, mu)
        if found is None:
            return None
        value, condition = found
        smallest = expand(c0 * lowest - beta)
        positive = gt(smallest, 0)
        if not _is_true(positive):
            conditions.append(positive)
            assumptions.append(positive)
        every = _for_all_rates(condition, mu, smallest, assumptions + [positive])
        if every is None:
            return None
        conditions.append(every)
        transforms.append((beta, value))
    if expansion.pole:
        rho = _leading_exponent(h, x)
        if rho is None:
            return None
        conditions.append(gt(re(rho), expansion.pole - 1))
    for piece in pieces:
        rate = c0 * (piece.exponent + piece.step * k)
        term = piece.coefficient * add(*[value.subs(mu, expand(rate - beta)) for beta, value in transforms])
        found_sum = series_sum(term, piece.ratio, k, piece.start)
        if found_sum is None:
            return None
        total += found_sum[0]
        conditions.append(found_sum[1])
    condition = _simplified(conditions)
    if isinstance(condition, BooleanFalse):
        return None
    return _tidy(total), condition


def _simplified(conditions: list[Boolean]) -> Boolean:
    """The conjunction of ``conditions`` without the duplicates and the
    conditions which the others imply."""
    parts: list[Boolean] = []
    for condition in conditions:
        for part in (condition.args if isinstance(condition, And) else (condition,)):
            if isinstance(part, Boolean) and not isinstance(part, BooleanTrue) and part not in parts:
                parts.append(part)
    if any(isinstance(part, BooleanFalse) for part in parts):
        return false
    kept: list[Boolean] = []
    for i, part in enumerate(parts):
        others = kept + parts[i + 1:]
        if others and attempt(lambda: ask(part, others), settings.timeout, native=True) is True:
            continue
        kept.append(part)
    return and_(*kept)


# ---------------------------------------------------------------------
# Simplification of the values
# ---------------------------------------------------------------------

def _shifted(m: int, z: Expr, shift: int) -> tuple[Expr, Expr]:
    """``(F(z), c)`` with ``F(z + shift) = F(z) + c`` for ``F`` the digamma
    function (``m = 1``) or ``zeta(m, .)`` ([DLMF]_ 5.5.2, 25.11.3)."""
    if m == 1:
        if shift >= 0:
            return polygamma(0, z), add(*[1 / (z + j) for j in range(shift)])
        return polygamma(0, z), -add(*[1 / (z - j) for j in range(1, -shift + 1)])
    if shift >= 0:
        return zeta(Integer(m), z), -add(*[(z + j)**(-m) for j in range(shift)])
    return zeta(Integer(m), z), add(*[(z - j)**(-m) for j in range(1, -shift + 1)])


def _reflection_pairs(value: Expr) -> Expr:
    """Pairs ``c*polygamma(0, z) - c*polygamma(0, 1 - z + n)`` written with
    ``-c*pi*cot(pi*z)`` and ``c*zeta(m, z) + (-1)**m*c*zeta(m, 1 - z + n)``
    with ``(-1)**(m - 1)*c*pi/(m - 1)!*d**(m-1)/dz**(m-1) cot(pi*z)``, the
    integer shifts ``n`` by the recurrences ([DLMF]_ 5.5.2, 5.5.4, 25.11.3,
    25.11.12 with the derivatives of 5.15.6)."""
    terms = list(Add.make_args(expand(value)))
    found: list[tuple[int, Expr, int, Expr]] = []  # (index, coefficient, order m, argument)
    for i, term in enumerate(terms):
        nodes = [f for f in Mul.make_args(term) if isinstance(f, (PolyGamma, Zeta))]
        if len(nodes) != 1:
            continue
        node = nodes[0]
        if isinstance(node, PolyGamma):
            if _integer(node.args[0]) != 0:
                continue
            m, z = 1, node.args[1]
        else:
            if len(node.args) != 2:
                continue
            order = _integer(node.args[0])
            if order is None or order < 2:
                continue
            m, z = order, node.args[1]
        found.append((i, cancel(term / node), m, z))
    used: set[int] = set()
    extra: list[Expr] = []
    zv = _fresh('z')
    for (i, c1, m1, z1), (j, c2, m2, z2) in itertools.combinations(found, 2):
        if i in used or j in used or m1 != m2:
            continue
        total = _integer(expand(z1 + z2))
        if total is None or abs(total - 1) > 8:
            continue
        sign = 1 if m1 == 1 else (-1)**m1
        if cancel(c2 + c1 if m1 == 1 else c2 - sign * c1) != 0:
            continue
        # F(z2) = F(1 - z1) + correction
        _, correction = _shifted(m1, expand(1 - z1), total - 1)
        if m1 == 1:
            extra.append(-c1 * pi * cot(pi * z1) + c2 * correction)
        else:
            derivative = diff(cot(pi * zv), zv, m1 - 1).subs(zv, z1)
            extra.append(Integer(-1)**(m1 - 1) * c1 * pi / factorial(Integer(m1 - 1)) * derivative + c2 * correction)
        used.update((i, j))
    if not used:
        return value
    return add(*[t for i, t in enumerate(terms) if i not in used], *extra)


_COFUNCTIONS: Final = ((Tan, Cot, sin, cot, True), (Tanh, Coth, sinh, coth, False))


def _cofunction_pairs(value: Expr) -> Expr:
    """``c*tan(A) + c*cot(A)`` as ``2*c/sin(2*A)`` and ``c*cot(A) - c*tan(A)``
    as ``2*c*cot(2*A)``; ``c*coth(A) - c*tanh(A)`` as ``2*c/sinh(2*A)`` and
    ``c*tanh(A) + c*coth(A)`` as ``2*c*coth(2*A)`` (the reflected digamma
    pairs of two conjugate arguments)."""
    terms = list(Add.make_args(value))
    for first, second, reciprocal, double, trigonometric in _COFUNCTIONS:
        found: list[tuple[int, Expr, bool, Expr]] = []
        for i, term in enumerate(terms):
            nodes = [f for f in Mul.make_args(term) if isinstance(f, (first, second))]
            if len(nodes) == 1:
                node = nodes[0]
                found.append((i, cancel(term / node), isinstance(node, first), node.args[0]))
        used: set[int] = set()
        extra: list[Expr] = []
        for (i, c1, t1, a1), (j, c2, t2, a2) in itertools.combinations(found, 2):
            if i in used or j in used or t1 == t2 or expand(a1 - a2) != 0:
                continue
            # c_t*tan + c_c*cot (tanh, coth)
            c_t, c_c = (c1, c2) if t1 else (c2, c1)
            if cancel(c_t - c_c) == 0:
                # tan + cot = 2/sin(2A), tanh + coth = 2*coth(2A)
                extra.append(2 * c_c / reciprocal(2 * a1) if trigonometric else 2 * c_c * double(2 * a1))
            elif cancel(c_t + c_c) == 0:
                # cot - tan = 2*cot(2A), coth - tanh = 2/sinh(2A)
                extra.append(2 * c_c * double(2 * a1) if trigonometric else 2 * c_c / reciprocal(2 * a1))
            else:
                continue
            used.update((i, j))
        if used:
            terms = [t for i, t in enumerate(terms) if i not in used] + list(Add.make_args(add(*extra)))
    return add(*terms)


def _tidy(value: Expr) -> Expr:
    """The reflected pairs of digamma and Hurwitz zeta values; the
    imaginary unit of the trigonometric functions of complex arguments
    which they give expanded away when the parameters are real."""
    tidied = powsimp(expand(_reflection_pairs(expand(value))))
    if tidied.has(I) and all(symbol.is_real is True for symbol in tidied.free_symbols):
        real = attempt(lambda: expand_complex(tidied), settings.timeout, native=True)
        if real is not None and not real.has(I, Re, Im):
            tidied = real
    return _cofunction_pairs(tidied)


# ---------------------------------------------------------------------
# The integrals
# ---------------------------------------------------------------------

def meijerint_series(f: ExprLike, x: Symbol) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(0, oo)`` by the expansion of a factor as
    a series of exponentials and the termwise integration by the G-function
    method (see the module docstring), with the condition under which it
    holds; ``None`` when ``f`` has no such factor or a step fails.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp, cosh, cos, tanh
    >>> from sympy_extras.integrals.meijer_series import meijerint_series
    >>> x = Symbol('x', positive=True)
    >>> s = Symbol('s', positive=True)
    >>> meijerint_series(x**(s - 1)/(exp(x) + 1), x)
    (dirichlet_eta(s)*gamma(s), True)
    >>> meijerint_series(1 - tanh(x), x)
    (log(2), True)
    >>> meijerint_series(x**2/cosh(x)**2, x)
    (pi**2/12, True)
    """
    e = to_expr(f)
    t = _fresh('x', positive=True)
    e = e.subs(x, t)
    expansion = attempt(lambda: exponential_series(e, t), settings.timeout, native=True)
    if expansion is not None:
        return _integrate_series(expansion, t)
    if isinstance(e, Add):
        return _by_linearity(e, t)
    return None


def _by_linearity(e: Add, x: Symbol) -> Optional[ConditionalExpr]:
    from .meijerint import meijerint_definite
    values: list[Expr] = []
    conditions: list[Boolean] = []
    expanded = False
    for term in e.args:
        expansion = exponential_series(term, x)
        if expansion is not None:
            expanded = True
            found = _integrate_series(expansion, x)
        else:
            found = meijerint_definite(term, x, S.Zero, oo)
        if found is None:
            return None
        values.append(found[0])
        conditions.append(found[1])
    if not expanded:
        return None
    return _tidy(add(*values)), _simplified(conditions)


def zeta_mellin_transform(f: ExprLike, x: Symbol, s: Symbol) -> Optional[ConditionalExpr]:
    """The Mellin transform ``Integral(x**(s - 1)*f, (x, 0, oo))`` of a
    factor which is a series of exponentials (:func:`meijerint_series`),
    with the condition on ``s`` (and the parameters) under which it holds:
    the transforms with zeta factors of [DLMF]_ 25.5.1, 25.5.2 and 25.11.25.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import exp, sinh, log
    >>> from sympy_extras.integrals.meijer_series import zeta_mellin_transform
    >>> x, s = Symbol('x', positive=True), Symbol('s')
    >>> zeta_mellin_transform(1/(exp(x) - 1), x, s)
    (gamma(s)*zeta(s), re(s) > 1)
    >>> zeta_mellin_transform(log(1 + exp(-x)), x, s)
    (dirichlet_eta(s + 1)*gamma(s), re(s) > 0)
    """
    return meijerint_series(x**(s - 1) * to_expr(f), x)
