"""Series involving polygamma functions and harmonic numbers (Euler
sums), summed in closed form through zeta values.

The polygamma functions at integers are harmonic numbers,

.. math::

    \\psi(n + 1) = H_n - \\gamma, \\qquad
    \\psi^{(m)}(n + 1) = (-1)^{m+1} m! \\left(\\zeta(m + 1) - H_n^{(m+1)}\\right),

with `H_n^{(p)} = \\sum_{k \\le n} k^{-p}`, so that a series
`\\sum_n \\psi^{(m)}(n + a)\\, n^{-q}` is a combination of zeta values and
of the **Euler sums** `S(p, q) = \\sum_{n \\ge 1} H_n^{(p)} n^{-q}`
(convergent for `q \\ge 2`). The Euler sums are evaluated by

* Euler's formula for `p = 1`:
  `S(1, q) = (1 + q/2)\\,\\zeta(q + 1) - \\tfrac12 \\sum_{k=1}^{q-2} \\zeta(k + 1)\\zeta(q - k)`;
* the symmetry `S(p, q) + S(q, p) = \\zeta(p)\\zeta(q) + \\zeta(p + q)`, which
  gives `S(p, p)`;
* the formula of Borwein, Borwein and Girgensohn (in the form of
  Flajolet and Salvy) for an odd weight `p + q`;
* the known evaluations of weight six, `S(2, 4) = \\zeta(3)^2 - \\zeta(6)/3`.

Sums of even weight at least eight with `p \\ne q`, `p, q \\ge 2`, are not
all expressible through zeta values and are left alone (``None``).

The **integral representation** `\\psi(n) = -\\gamma + \\int_0^1 (1 - t^{n-1})/(1 - t)\\, dt`
turns `\\sum_n \\psi(n) n^{-s}` for a symbolic `s` into
`-\\gamma \\zeta(s) + \\int_0^1 (\\zeta(s) - \\mathrm{Li}_s(t)/t)/(1 - t)\\, dt`
(the way Mathematica's notes describe these series); this form is
returned by :func:`polygamma_integral_representation`.

**Series with rational weights** (:func:`harmonic_series`, the method of
``Sum.doit``). A summand which is a polynomial of degree at most two in
harmonic numbers and polygamma functions of ``k + a`` (integer ``a``),
times a rational function of ``k`` whose poles are integers, times a
weight `1`, `(-1)^k`, `w^k` or `w^k/k!`, is written as
`\\sum_X X_k R_X(k)` over the monomials `X_k = 1, H_k^{(p)}, H_k^2` (the
shifts `H_{k+a} = H_k + \\sum_{j=1}^{a} (k + j)^{-p}` go into the rational
parts). Each `R_X` is split into partial fractions `c/(k + a)^m`, and
the substitution `n = k + a` gives

.. math::

    \\sum_{k \\ge L} \\frac{H_k^{(p)}}{(k + a)^m}
    = \\sum_{n \\ge L + a} \\frac{H_n^{(p)} - \\delta_a(n)}{n^m}, \\qquad
    \\delta_a(n) = H_n^{(p)} - H_{n-a}^{(p)},

a known series less finitely many terms, less a sum of a rational
function. With the weight `1`:

* `X = H_k` needs `R = O(k^{-2})`; its simple poles have residues adding
  up to 0, and their terms are summed together (`\\sum_n H_n/n` cancels);
  the poles of higher order give Euler's `S(1, m)`;
* for `p \\ge 2` the harmonic number is written through its tail
  `T_k^{(p)} = \\zeta(p) - H_k^{(p)} = \\sum_{j > k} j^{-p}`, whose series
  `\\sum_n T_n^{(p)} n^{-m} = S(m, p) - \\zeta(m + p)` converge for every
  `m \\ge 1`, and whose polynomial weights are summed by exchanging the
  sums (Faulhaber's formula): `\\sum_k \\psi''(k) = -\\pi^2/3`;
* `X = H_k^2` gives the quadratic sums
  `\\sum_n H_n^2 n^{-q} = 2\\zeta(q, 1, 1) + 2 S(1, q + 1) - 2\\zeta(q + 2) + S(2, q)`
  (expanding the square of `H_n` into multiple zeta values), with
  `\\zeta(q, 1, 1)` from the generating function of the multiple zeta values
  `\\zeta(m + 2, \\{1\\}^n)` (Drinfeld's formula, [BBB]_) and `S(2, q)` as
  above: `\\sum_n H_n^2/n^2 = 17\\pi^4/360`.

The alternating sums use the values `A(p, q) = \\sum_n (-1)^{n+1} H_n^{(p)} n^{-q}`
known in closed form: `A(1, 1) = \\pi^2/12 - \\log^2 2/2`,
Sitaramachandrarao's formula for `A(1, q)` with `q` even [Sita]_, and
`A(1, 3)`, `A(2, 1)` of [BBG]_. The geometric weights use the generating
functions `\\sum_k H_k^{(p)} w^k = \\mathrm{Li}_p(w)/(1 - w)`,
`\\sum_k H_k^2 w^k = (\\log^2(1 - w) + \\mathrm{Li}_2(w))/(1 - w)` (and
their derivatives `(w\\, d/dw)^r` for the polynomial weights) and
`\\sum_k H_k w^k/k = \\mathrm{Li}_2(w) + \\log^2(1 - w)/2`, on `|w| < 1`
(``Piecewise`` with the condition for a symbolic `w`, nothing for a
number `|w| \\ge 1`); the exponential weight
`\\sum_k H_k w^k/k! = e^w (\\gamma + \\log w + E_1(w))` follows from
`H_k = \\sum_{j=1}^{k} (-1)^{j+1} \\binom{k}{j}/j` (with a case at `w = 0`,
where the sum is 0 and the closed form undefined). The parts without
harmonic numbers whose poles are not all integers, and those with the
weight `w^k/k!`, are summed by the summation of the core. A summand
outside these forms, a part which diverges on its own, or a value missing
from the tables gives ``None``.

References
==========

.. [Flajolet] P. Flajolet, B. Salvy, Euler sums and contour integral
   representations, Experimental Mathematics 7 (1998), Theorems 2.2 and
   3.1.
.. [Borwein] D. Borwein, J. M. Borwein, R. Girgensohn, Explicit
   evaluation of Euler sums, Proceedings of the Edinburgh Mathematical
   Society 38 (1995).
.. [BBB] J. M. Borwein, D. M. Bradley, D. J. Broadhurst, Evaluations of
   k-fold Euler/Zagier sums: a compendium of results for arbitrary k,
   Electronic Journal of Combinatorics 4(2) (1997), equation (10).
.. [Sita] R. Sitaramachandrarao, A formula of S. Ramanujan, Journal of
   Number Theory 25 (1987).
.. [BBG] D. H. Bailey, J. M. Borwein, R. Girgensohn, Experimental
   evaluation of Euler sums, Experimental Mathematics 3 (1994).
"""
from __future__ import annotations

from fractions import Fraction
from math import comb, factorial as _int_factorial
from typing import Callable, Final, Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.logic import Boolean, and_, false, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (ComplexInfinity, EulerGamma, Infinity, Integer, NaN, NegativeInfinity, Rational,
                                       number_from_fraction, oo, pi)
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import eq, lt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Factorial, binomial, factorial
from sympy_extras.functions.combinatorial.numbers import Harmonic, harmonic
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.functions.elementary.exponential import exp, log
from sympy_extras.functions.special.error_functions import Ei, expint
from sympy_extras.functions.special.gamma_functions import PolyGamma
from sympy_extras.functions.special.zeta_functions import PolyLog, Zeta, bernoulli_number, polylog, zeta
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, factor_list

__all__ = ['euler_sum', 'alternating_euler_sum', 'quadratic_euler_sum', 'zeta_ones', 'polygamma_series',
           'polygamma_integral_representation', 'harmonic_series', 'euler_series_method']

ZERO, ONE = Integer(0), Integer(1)


def _zeta(k: int) -> Expr:
    return zeta(Integer(k))


def euler_sum(p: int, q: int) -> Optional[Expr]:
    """The Euler sum ``S(p, q) = Sum(harmonic(n, p)/n**q, (n, 1, oo))`` in
    zeta values, or ``None`` when no evaluation is known.

    Examples
    ========

    >>> from sympy_extras.concrete.eulersums import euler_sum
    >>> euler_sum(1, 2)
    2*zeta(3)
    >>> euler_sum(1, 3)
    pi**4/72
    >>> euler_sum(2, 4)
    -pi**6/2835 + zeta(3)**2
    >>> euler_sum(2, 3)
    -9*zeta(5)/2 + pi**2*zeta(3)/2
    >>> euler_sum(2, 6) is None
    True
    """
    if p < 1 or q < 2:
        return None
    if p == 1:
        total = (1 + Rational(q, 2)) * _zeta(q + 1)
        total = total - Rational(1, 2) * add(*[_zeta(k + 1) * _zeta(q - k) for k in range(1, q - 1)])
        return total.expand()
    if p == q:
        return ((_zeta(p)**2 + _zeta(2 * p)) / 2).expand()
    w = p + q
    if w % 2 == 1:
        return _odd_weight(p, q)
    if q == 1:
        return None
    if (p, q) == (2, 4):
        return (_zeta(3)**2 - _zeta(6) / 3).expand()
    if (p, q) == (4, 2):
        # from the symmetry with S(2, 4)
        return (_zeta(2) * _zeta(4) + _zeta(6) - (_zeta(3)**2 - _zeta(6) / 3)).expand()
    return None


def _odd_weight(p: int, q: int) -> Expr:
    """Flajolet–Salvy, Theorem 3.1: for an odd weight ``w = p + q``,
    ``S(p, q)`` is a rational combination of ``zeta(w)`` and of the
    products ``zeta(2k)*zeta(w - 2k)`` (and ``zeta(p)*zeta(q)`` for an odd
    ``p``)."""
    w = p + q
    sign = (-1)**p
    total: Expr = _zeta(w) * (Rational(1, 2) - Rational(sign, 2) * binomial(Integer(w - 1), Integer(p))
                              - Rational(sign, 2) * binomial(Integer(w - 1), Integer(q)))
    if p % 2 == 1 and p > 1:
        total = total + _zeta(p) * _zeta(q)
    for k in range(1, q // 2 + 1):
        total = total + sign * binomial(Integer(w - 2 * k - 1), Integer(p - 1)) * _zeta(2 * k) * _zeta(w - 2 * k)
    for k in range(1, p // 2 + 1):
        total = total + sign * binomial(Integer(w - 2 * k - 1), Integer(q - 1)) * _zeta(2 * k) * _zeta(w - 2 * k)
    return total.expand()


def _integer(e: Expr) -> Optional[int]:
    return int(e) if isinstance(e, Integer) else None


def _arg(f: Expr, i: int) -> Expr:
    a = f.args[i]
    assert isinstance(a, Expr)
    return a


def _split(term: Expr, n: Symbol) -> Optional[tuple[Expr, Expr, int]]:
    """``(c, f, q)`` with ``term == c * f * n**(-q)``, ``c`` free of ``n``
    and ``f`` a single harmonic number or polygamma factor."""
    factors = [a for a in term.args if isinstance(a, Expr)] if isinstance(term, Mul) else [term]
    constant: list[Expr] = []
    special: list[Expr] = []
    q = 0
    for f in factors:
        if not f.has(n):
            constant.append(f)
        elif isinstance(f, Pow) and f.base == n and isinstance(f.exp, Integer):
            q -= int(f.exp)
        elif f == n:
            q -= 1
        else:
            special.append(f)
    if len(special) != 1:
        return None
    return mul(*constant), special[0], q


def _harmonic_data(f: Expr, n: Symbol) -> Optional[tuple[int, int, Expr]]:
    """``(p, shift, extra)`` with ``f == harmonic(n + shift, p) + extra``
    for a harmonic number, and ``polygamma(m, n + a)`` written as
    ``(-1)**(m+1) m! (zeta(m+1) - harmonic(n + a - 1, m + 1))``."""
    if isinstance(f, Harmonic):
        argument = _arg(f, 0)
        p = _integer(_arg(f, 1)) if len(f.args) > 1 else 1
        shift = _integer(argument - n)
        if p is None or shift is None:
            return None
        return p, shift, ZERO
    if isinstance(f, PolyGamma):
        m = _integer(_arg(f, 0))
        shift = _integer(_arg(f, 1) - n)
        if m is None or shift is None or m < 0:
            return None
        return m + 1, shift - 1, ZERO
    return None


def _to_harmonic(f: Expr, n: Symbol) -> Optional[tuple[Expr, int, int, Expr]]:
    """``f`` as ``scale * harmonic(n + shift, p) + constant``."""
    data = _harmonic_data(f, n)
    if data is None:
        return None
    p, shift, _ = data
    if isinstance(f, PolyGamma):
        m = p - 1
        if m == 0:
            # psi(n + a) = H_{n + a - 1} - gamma
            return ONE, shift, 1, -EulerGamma
        scale = Integer(-1)**m * factorial(Integer(m))
        return scale, shift, p, -scale * zeta(Integer(p))
    return ONE, shift, p, ZERO


def _rational_tail(expr: Expr, k: Symbol, lower: int) -> Optional[Expr]:
    """``Sum(expr, (k, lower, oo))`` for a rational function whose poles
    are at integers, through partial fractions: ``Sum(1/(k + a)**m)`` is
    ``zeta(m) - harmonic(lower + a - 1, m)`` and the simple poles, whose
    coefficients add up to zero, give ``-Sum(c_a harmonic(lower + a - 1))``
    (SymPy's ``summation`` gets some of these sums wrong)."""
    decomposed = apart(expr, k)
    terms = [a for a in decomposed.args if isinstance(a, Expr)] if isinstance(decomposed, Add) else [decomposed]
    total: Expr = ZERO
    simple: Expr = ZERO
    for term in terms:
        c, rest = term.as_independent(k)
        if not rest.has(k):
            return None
        if isinstance(rest, Pow) and isinstance(rest.exp, Integer) and int(rest.exp) < 0:
            base, m = rest.base, -int(rest.exp)
        else:
            base, m = rest, 1
            inverse = 1 / rest
            if inverse.is_polynomial(k) is True:
                base = inverse
            else:
                return None
        a = _integer(base - k)
        if a is None or lower + a < 1:
            return None
        if m == 1:
            simple = simple + c
            total = total - c * harmonic(Integer(lower + a - 1))
        else:
            total = total + c * (zeta(Integer(m)) - harmonic(Integer(lower + a - 1), Integer(m)))
    if not (simple.is_Number and simple == 0):
        return None
    return total.expand()


def polygamma_series(term: ExprLike, n: Symbol, lower: ExprLike = 1) -> Optional[Expr]:
    """``Sum(term, (n, lower, oo))`` for a summand ``c * f(n) / n**q`` with
    ``f`` a harmonic number ``harmonic(n + a, p)`` or a polygamma function
    ``polygamma(m, n + a)`` (integer ``a``), in zeta values; ``None`` when
    the summand is not of this form or the Euler sum is not known.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import harmonic, polygamma
    >>> from sympy_extras.concrete.eulersums import polygamma_series
    >>> n = Symbol('n')
    >>> polygamma_series(harmonic(n)/n**2, n)
    2*zeta(3)
    >>> polygamma_series(polygamma(0, n)/n**2, n)
    -EulerGamma*pi**2/6 + zeta(3)
    >>> polygamma_series(polygamma(1, n)/n**2, n)
    7*pi**4/360
    >>> polygamma_series(harmonic(n, 2)/n**2, n)
    7*pi**4/360
    >>> polygamma_series(harmonic(n)/n**2, n, 2)
    -1 + 2*zeta(3)
    """
    term_ = to_expr(term)
    lower_ = to_expr(lower)
    if not isinstance(lower_, Integer) or int(lower_) < 1:
        return None
    L = int(lower_)
    split = _split(term_, n)
    if split is None:
        return None
    c, f, q = split
    converted = _to_harmonic(f, n)
    if converted is None or q < 2:
        return None
    scale, shift, p, constant = converted
    if L + shift < 0:
        # a harmonic number with a negative index (a pole of polygamma)
        return None
    base = euler_sum(p, q)
    if base is None:
        return None
    k = Dummy('k')
    # sum_{n >= L} H_n^{(p)} / n**q
    total: Expr = base - add(*[harmonic(Integer(j), Integer(p)) / Integer(j)**q for j in range(1, L)])
    # H_{n + shift} = H_n + sum_{j=1}^{shift} 1/(n + j)**p, or
    # H_n - sum_{j=0}^{-shift-1} 1/(n - j)**p
    for j in (range(1, shift + 1) if shift > 0 else range(0, -shift)):
        offset = j if shift > 0 else -j
        extra = _rational_tail(1 / ((k + offset)**p * k**q), k, L)
        if extra is None:
            return None
        total = total + extra if shift > 0 else total - extra
    total = scale * total + constant * (zeta(Integer(q)) - add(*[Integer(j)**(-q) for j in range(1, L)]))
    return (c * total).expand()


def polygamma_integral_representation(term: ExprLike, n: Symbol) -> Optional[Expr]:
    """``Sum(polygamma(0, n)/n**s, (n, 1, oo))`` as an integral through
    ``psi(n) = -EulerGamma + Integral((1 - t**(n - 1))/(1 - t), (t, 0, 1))``,
    for a symbolic exponent ``s`` (the integral is the core's unevaluated
    :class:`~sympy_extras.integrals.integral.Integral`).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import polygamma
    >>> from sympy_extras.concrete.eulersums import polygamma_integral_representation
    >>> n, s = Symbol('n'), Symbol('s')
    >>> polygamma_integral_representation(polygamma(0, n)/n**s, n)
    -EulerGamma*zeta(s) + Integral((zeta(s) - polylog(s, t)/t)/(1 - t), (t, 0, 1))
    """
    from sympy_extras.integrals.integral import Integral
    term_ = to_expr(term)
    factors = [a for a in term_.args if isinstance(a, Expr)] if isinstance(term_, Mul) else [term_]
    exponent: Optional[Expr] = None
    found = False
    constant: list[Expr] = []
    for f in factors:
        if isinstance(f, PolyGamma) and _arg(f, 0) == 0 and _arg(f, 1) == n:
            found = True
        elif isinstance(f, Pow) and f.base == n and not f.exp.has(n):
            exponent = -f.exp
        elif not f.has(n):
            constant.append(f)
        else:
            return None
    if not found or exponent is None:
        return None
    t = Symbol('t')
    s = exponent
    integrand = (zeta(s) - polylog(s, t) / t) / (1 - t)
    integral = Integral(integrand, t, Integer(0), Integer(1))
    return mul(*constant) * (-EulerGamma * zeta(s) + integral)


# ---------------------------------------------------------------------
# the values of the series of the monomials


def zeta_ones(q: int, r: int) -> Expr:
    """The multiple zeta value ``zeta(q, 1, ..., 1)`` with ``r`` ones
    (`\\sum_{n_0 > n_1 > \\dots > n_r \\ge 1} n_0^{-q} (n_1 \\cdots n_r)^{-1}`,
    ``q >= 2``) in zeta values, by the generating function
    `\\sum_{m, n \\ge 0} \\zeta(m + 2, \\{1\\}^n) x^{m+1} y^{n+1} = 1 - \\exp\\big(\\sum_{k \\ge 2} \\zeta(k)(x^k + y^k - (x + y)^k)/k\\big)`
    (Drinfeld's formula, [BBB]_).

    Examples
    ========

    >>> from sympy_extras.concrete.eulersums import zeta_ones
    >>> zeta_ones(2, 1), zeta_ones(3, 1), zeta_ones(2, 2)
    (zeta(3), pi**4/360, pi**4/90)
    >>> zeta_ones(4, 1), zeta_ones(4, 2)
    (-pi**2*zeta(3)/6 + 2*zeta(5), -zeta(3)**2 + 23*pi**6/15120)
    """
    if q < 2 or r < 0:
        raise ValueError('zeta_ones needs q >= 2 and r >= 0')
    if r == 0:
        return _zeta(q)
    xs, ys = q - 1, r + 1
    # the exponent: the monomials x**i*y**(k - i) with 0 < i < k (x**k and y**k cancel)
    exponent: dict[tuple[int, int], Expr] = {}
    for k in range(2, xs + ys + 1):
        for i in range(max(1, k - ys), min(k - 1, xs) + 1):
            exponent[(i, k - i)] = -Rational(comb(k, i), k) * _zeta(k)
    total: dict[tuple[int, int], Expr] = {}
    power: dict[tuple[int, int], Expr] = {(0, 0): ONE}
    for j in range(1, min(xs, ys) + 1):
        product: dict[tuple[int, int], Expr] = {}
        for (a, b), c in power.items():
            for (e, g), d in exponent.items():
                if a + e <= xs and b + g <= ys:
                    product[(a + e, b + g)] = product.get((a + e, b + g), ZERO) + c * d / j
        power = product
        for key, value in power.items():
            total[key] = total.get(key, ZERO) + value
    return (-total.get((xs, ys), ZERO)).expand()


def quadratic_euler_sum(q: int) -> Optional[Expr]:
    """``Sum(harmonic(n)**2/n**q, (n, 1, oo))`` in zeta values, or ``None``
    when no evaluation is known: writing `H_n^2` as a sum over pairs,
    `2\\zeta(q, 1, 1) + 2S(1, q + 1) - 2\\zeta(q + 2) + S(2, q)` with
    :func:`zeta_ones` and :func:`euler_sum` (known for ``q = 2, 4`` and every
    odd ``q``).

    Examples
    ========

    >>> from sympy_extras.concrete.eulersums import quadratic_euler_sum
    >>> quadratic_euler_sum(2)
    17*pi**4/360
    >>> quadratic_euler_sum(3)
    -pi**2*zeta(3)/6 + 7*zeta(5)/2
    >>> quadratic_euler_sum(6) is None
    True
    """
    if q < 2:
        return None
    square = euler_sum(2, q)
    linear = euler_sum(1, q + 1)
    if square is None or linear is None:
        return None
    return (2 * zeta_ones(q, 2) + 2 * linear - 2 * _zeta(q + 2) + square).expand()


def _eta(s: int) -> Expr:
    """Dirichlet's `\\eta(s) = \\sum_n (-1)^{n+1} n^{-s}` at a positive integer."""
    if s == 1:
        return log(Integer(2))
    return ((1 - Rational(1, 2**(s - 1))) * _zeta(s)).expand()


def alternating_euler_sum(p: int, q: int) -> Optional[Expr]:
    """``Sum((-1)**(n + 1)*harmonic(n, p)/n**q, (n, 1, oo))`` in closed
    form, or ``None`` when it is not in the table: `A(1, 1)`, `A(1, q)` for an
    even ``q`` (Sitaramachandrarao, [Sita]_:
    `2A(1, q) = (q + 1)\\eta(q + 1) - \\zeta(q + 1) - 2\\sum_{j=1}^{q/2-1} \\eta(2j)\\zeta(q + 1 - 2j)`),
    `A(1, 3)` and `A(2, 1)` ([BBG]_).

    Examples
    ========

    >>> from sympy_extras.concrete.eulersums import alternating_euler_sum
    >>> alternating_euler_sum(1, 1)
    -log(2)**2/2 + pi**2/12
    >>> alternating_euler_sum(1, 2)
    5*zeta(3)/8
    >>> alternating_euler_sum(2, 1)
    -pi**2*log(2)/12 + zeta(3)
    >>> alternating_euler_sum(2, 2) is None
    True
    """
    two = Integer(2)
    if (p, q) == (1, 1):
        return pi**2 / 12 - log(two)**2 / 2
    if p == 1 and q >= 2 and q % 2 == 0:
        total = Rational(q + 1, 2) * _eta(q + 1) - _zeta(q + 1) / 2
        total = total - add(*[_eta(2 * j) * _zeta(q + 1 - 2 * j) for j in range(1, q // 2)])
        return total.expand()
    if (p, q) == (1, 3):
        l2 = log(two)
        return (11 * pi**4 / 360 + (pi**2 * l2**2 - l2**4) / 12 - 2 * polylog(4, Rational(1, 2))
                - Rational(7, 4) * _zeta(3) * l2).expand()
    if (p, q) == (2, 1):
        return _zeta(3) - pi**2 * log(two) / 12
    return None


def _tail_euler_sum(p: int, m: int) -> Optional[Expr]:
    """`\\sum_{n \\ge 1} (\\zeta(p) - H_n^{(p)}) n^{-m} = S(m, p) - \\zeta(m + p)` for
    ``p >= 2``, ``m >= 1`` (exchanging the sums)."""
    value = euler_sum(m, p)
    return None if value is None else (value - _zeta(m + p)).expand()


# ---------------------------------------------------------------------
# rational functions whose poles are integers


def _poly_mul(a: list[Expr], b: list[Expr]) -> list[Expr]:
    """The product of two polynomials given by their coefficients (lowest first)."""
    if not a or not b:
        return []
    out: list[Expr] = [ZERO] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == ZERO:
            continue
        for j, y in enumerate(b):
            out[i + j] = out[i + j] + x * y
    return out


def _linear_power(a: int, m: int) -> list[Expr]:
    """The coefficients of ``(k + a)**m``, lowest first."""
    return [Integer(comb(m, i) * a**(m - i)) for i in range(m + 1)]


def _fraction(c: Fraction) -> Expr:
    return number_from_fraction(c)


class _IntegerRational:
    """``numerator(k)/prod((k + a)**m for a, m in poles.items())``: a
    rational function of the index whose poles are integers (the
    coefficients of the numerator, lowest first, free of the index)."""

    __slots__ = ('numerator', 'poles')

    def __init__(self, numerator: list[Expr], poles: dict[int, int]) -> None:
        self.numerator: Final[list[Expr]] = numerator
        self.poles: Final[dict[int, int]] = {a: m for a, m in poles.items() if m}

    def times(self, other: _IntegerRational) -> _IntegerRational:
        poles = dict(self.poles)
        for a, m in other.poles.items():
            poles[a] = poles.get(a, 0) + m
        return _IntegerRational(_poly_mul(self.numerator, other.numerator), poles)

    def scaled(self, c: Expr) -> _IntegerRational:
        return _IntegerRational([c * x for x in self.numerator], self.poles)

    def _raised(self, poles: dict[int, int]) -> list[Expr]:
        """The numerator over the denominator of ``poles`` (a multiple of ours)."""
        numerator = list(self.numerator)
        for a, m in poles.items():
            extra = m - self.poles.get(a, 0)
            if extra:
                numerator = _poly_mul(numerator, _linear_power(a, extra))
        return numerator

    def plus(self, other: _IntegerRational) -> _IntegerRational:
        poles = dict(self.poles)
        for a, m in other.poles.items():
            poles[a] = max(poles.get(a, 0), m)
        mine, theirs = self._raised(poles), other._raised(poles)
        size = max(len(mine), len(theirs))
        mine = mine + [ZERO] * (size - len(mine))
        theirs = theirs + [ZERO] * (size - len(theirs))
        return _IntegerRational([x + y for x, y in zip(mine, theirs)], poles)

    def as_expr(self, k: Expr) -> Expr:
        numerator = add(*[c * k**i for i, c in enumerate(self.numerator)])
        return numerator / mul(*[(k + a)**m for a, m in self.poles.items()])

    def fractions(self) -> _Fractions:
        """The partial fractions: the polynomial part by long division, the
        coefficient of ``1/(k + a)**(M - j)`` as the ``j``-th Taylor
        coefficient at ``k = -a`` of the numerator over the other factors
        of the denominator (whose series has rational coefficients)."""
        denominator: list[Fraction] = [Fraction(1)]
        for a, m in self.poles.items():
            for _ in range(m):
                denominator = [(denominator[i - 1] if i > 0 else Fraction(0))
                               + (a * denominator[i] if i < len(denominator) else Fraction(0))
                               for i in range(len(denominator) + 1)]
        size = len(denominator) - 1
        remainder = list(self.numerator)
        quotient: list[Expr] = [ZERO] * max(len(remainder) - size, 0)
        for i in range(len(remainder) - 1, size - 1, -1):
            c = remainder[i]
            quotient[i - size] = c
            if c == ZERO:
                continue
            for j in range(size + 1):
                remainder[i - size + j] = remainder[i - size + j] - c * _fraction(denominator[j])
        remainder = remainder[:size]
        terms: dict[tuple[int, int], Expr] = {}
        for a, multiplicity in self.poles.items():
            # the numerator at k = -a + t, up to t**(multiplicity - 1)
            shifted: list[Expr] = [add(*[remainder[i] * Integer(comb(i, u) * (-a)**(i - u))
                                         for i in range(u, len(remainder))]) for u in range(multiplicity)]
            others: list[Fraction] = [Fraction(1)]
            for b, m in self.poles.items():
                if b != a:
                    for _ in range(m):
                        others = [(others[i - 1] if i > 0 else Fraction(0))
                                  + ((b - a) * others[i] if i < len(others) else Fraction(0))
                                  for i in range(len(others) + 1)]
            inverse: list[Fraction] = [1 / others[0]]
            for j in range(1, multiplicity):
                inverse.append(-sum((others[i] * inverse[j - i] for i in range(1, min(j, len(others) - 1) + 1)),
                                    Fraction(0)) / others[0])
            for j in range(multiplicity):
                c = add(*[shifted[u] * _fraction(inverse[j - u]) for u in range(j + 1)]).expand()
                if c != ZERO:
                    terms[(a, multiplicity - j)] = c
        polynomial = [c.expand() for c in quotient]
        while polynomial and polynomial[-1] == ZERO:
            polynomial.pop()
        return _Fractions(polynomial, terms)


class _Fractions:
    """The partial fractions of an :class:`_IntegerRational`: a polynomial
    (coefficients lowest first) and the terms ``c/(k + a)**m`` by ``(a, m)``."""

    __slots__ = ('polynomial', 'terms')

    def __init__(self, polynomial: list[Expr], terms: dict[tuple[int, int], Expr]) -> None:
        self.polynomial: Final[list[Expr]] = polynomial
        self.terms: Final[dict[tuple[int, int], Expr]] = terms

    def degree(self) -> int:
        """The degree of the polynomial part (``-1`` for none)."""
        return len(self.polynomial) - 1

    def residues(self) -> Expr:
        """The sum of the coefficients of the simple poles (0 for a function
        which is ``O(k**-2)`` with no polynomial part)."""
        return add(*[c for (_, m), c in self.terms.items() if m == 1]).expand()

    def is_zero(self) -> bool:
        return not self.polynomial and not self.terms


def _constant(c: Expr) -> _IntegerRational:
    return _IntegerRational([c], {})


def _pole(a: int, m: int) -> _IntegerRational:
    """``1/(k + a)**m``."""
    return _IntegerRational([ONE], {a: m})


def _shift(s: int, p: int) -> _IntegerRational:
    """`H_{k+s}^{(p)} - H_k^{(p)}`: `\\sum_{j=1}^{s} (k + j)^{-p}` or
    `-\\sum_{j=0}^{-s-1} (k - j)^{-p}`."""
    total = _constant(ZERO)
    if s > 0:
        for j in range(1, s + 1):
            total = total.plus(_pole(j, p))
    else:
        for j in range(0, -s):
            total = total.plus(_pole(-j, p).scaled(-ONE))
    return total


def _delta(a: int, p: int) -> _IntegerRational:
    """`\\delta_a(n) = H_n^{(p)} - H_{n-a}^{(p)}`, the correction of the
    substitution ``n = k + a``."""
    return _shift(-a, p).scaled(-ONE)


# ---------------------------------------------------------------------
# finite sums with exact rationals


def _harmonic_numbers(last: int, p: int) -> list[Fraction]:
    """`H_0^{(p)}, ..., H_{last}^{(p)}`."""
    values = [Fraction(0)]
    for n in range(1, last + 1):
        values.append(values[-1] + Fraction(1, n**p))
    return values


def _finite(first: int, last: int, term: Callable[[int], Fraction]) -> Expr:
    return _fraction(sum((term(n) for n in range(first, last + 1)), Fraction(0)))


def _faulhaber(r: int) -> list[Fraction]:
    """The coefficients (lowest first) of `F_r(j) = \\sum_{k=0}^{j-1} k^r`
    (with `0^0 = 1`)."""
    coefficients = [Fraction(0)] * (r + 2)
    for i in range(r + 1):
        b = Fraction(-1, 2) if i == 1 else bernoulli_number(i)
        coefficients[r + 1 - i] += Fraction(comb(r + 1, i)) * b / (r + 1)
    return coefficients


#: the largest lower limit of the series summed here (its first terms are added exactly)
_LARGEST_START = 500


# ---------------------------------------------------------------------
# the weight 1


def _tail(fr: _Fractions, start: int) -> Optional[Expr]:
    """`\\sum_{n \\ge start}` of a rational function: ``O(n**-2)``, its poles
    below ``start``."""
    if fr.degree() >= 0 or fr.residues() != ZERO:
        return None
    total: Expr = ZERO
    for (a, m), c in fr.terms.items():
        first = start + a
        if first < 1:
            return None
        if m == 1:
            total = total - c * harmonic(Integer(first - 1))
        else:
            total = total + c * (_zeta(m) - harmonic(Integer(first - 1), Integer(m)))
    return total


def _harmonic_tail(fr: _Fractions, start: int) -> Optional[Expr]:
    """`\\sum_{k \\ge start} H_k R(k)` for ``R = O(k**-2)``: each pole
    ``c/(k + a)**m`` gives `S(1, m) - \\sum_{n < N} H_n n^{-m} - \\sum_{n \\ge N} \\delta_a(n) n^{-m}`,
    ``N = start + a``, where `S(1, 1)` is taken as 0 (the residues add up
    to 0 and the partial sums `\\sum_{n \\le K + a} H_n/n` have the same
    limit for every ``a``)."""
    if fr.degree() >= 0 or fr.residues() != ZERO:
        return None
    total: Expr = ZERO
    for (a, m), c in fr.terms.items():
        first = start + a
        if first < 1:
            return None
        base = euler_sum(1, m) if m >= 2 else ZERO
        if base is None:
            return None
        h = _harmonic_numbers(first, 1)
        finite = _finite(1, first - 1, lambda n: h[n] / n**m)
        correction = _tail(_delta(a, 1).times(_pole(0, m)).fractions(), first)
        if correction is None:
            return None
        total = total + c * (base - finite - correction)
    return total


def _zeta_tail_tail(fr: _Fractions, start: int, p: int) -> Optional[Expr]:
    """`\\sum_{k \\ge start} T_k^{(p)} R(k)`, `T_k^{(p)} = \\zeta(p) - H_k^{(p)}`, ``p >= 2``,
    for ``R = O(k**(p - 3))``: the polynomial part by exchanging the sums,
    `\\sum_{k \\ge L} k^r T_k^{(p)} = \\sum_{j > L} j^{-p} (F_r(j) - F_r(L))`, each
    pole by the substitution ``n = k + a`` and
    `\\sum_n T_n^{(p)} n^{-m} = S(m, p) - \\zeta(m + p)`."""
    if fr.degree() > p - 3 or start < 0:
        return None
    total: Expr = ZERO
    for r, coefficient in enumerate(fr.polynomial):
        if coefficient == ZERO:
            continue
        faulhaber = _faulhaber(r)
        value: Expr = -_fraction(sum((f * start**i for i, f in enumerate(faulhaber)), Fraction(0))) \
            * (_zeta(p) - harmonic(Integer(start), Integer(p)))
        for i, f in enumerate(faulhaber):
            if f:
                value = value + _fraction(f) * (_zeta(p - i) - harmonic(Integer(start), Integer(p - i)))
        total = total + coefficient * value
    for (a, m), c in fr.terms.items():
        first = start + a
        if first < 1:
            return None
        base = _tail_euler_sum(p, m)
        if base is None:
            return None
        h = _harmonic_numbers(first, p)
        finite = _zeta(p) * _finite(1, first - 1, lambda n: Fraction(1, n**m)) \
            - _finite(1, first - 1, lambda n: h[n] / n**m)
        correction = _tail(_delta(a, p).times(_pole(0, m)).fractions(), first)
        if correction is None:
            return None
        total = total + c * (base - finite + correction)
    return total


def _square_tail(fr: _Fractions, start: int) -> Optional[Expr]:
    """`\\sum_{k \\ge start} H_k^2 R(k)` for ``R = O(k**-2)``, as
    :func:`_harmonic_tail` with `H_{n-a}^2 = H_n^2 - 2\\delta_a(n) H_n + \\delta_a(n)^2`
    and :func:`quadratic_euler_sum`."""
    if fr.degree() >= 0 or fr.residues() != ZERO:
        return None
    total: Expr = ZERO
    for (a, m), c in fr.terms.items():
        first = start + a
        if first < 1:
            return None
        base = quadratic_euler_sum(m) if m >= 2 else ZERO
        if base is None:
            return None
        h = _harmonic_numbers(first, 1)
        finite = _finite(1, first - 1, lambda n: h[n]**2 / n**m)
        delta = _delta(a, 1)
        linear = _harmonic_tail(delta.times(_pole(0, m)).scaled(Integer(-2)).fractions(), first)
        square = _tail(delta.times(delta).times(_pole(0, m)).fractions(), first)
        if linear is None or square is None:
            return None
        total = total + c * (base - finite + linear + square)
    return total


# ---------------------------------------------------------------------
# the weight (-1)**k


def _alternating_tail(fr: _Fractions, start: int) -> Optional[Expr]:
    """`\\sum_{n \\ge start} (-1)^n R(n)` for ``R = O(1/n)``, through
    `\\eta(m)`."""
    if fr.degree() >= 0:
        return None
    total: Expr = ZERO
    for (a, m), c in fr.terms.items():
        first = start + a
        if first < 1:
            return None
        finite = _finite(1, first - 1, lambda u: Fraction((-1)**u, u**m))
        total = total + c * Integer((-1)**(a % 2)) * (-_eta(m) - finite)
    return total


def _alternating_harmonic_tail(fr: _Fractions, start: int, p: int) -> Optional[Expr]:
    """`\\sum_{k \\ge start} (-1)^k H_k^{(p)} R(k)` for ``R = O(1/k)``: each pole
    ``c/(k + a)**m`` gives `(-1)^a(-A(p, m) - \\sum_{n < N} (-1)^n H_n^{(p)} n^{-m} - \\sum_{n \\ge N} (-1)^n \\delta_a(n) n^{-m})`."""
    if fr.degree() >= 0:
        return None
    total: Expr = ZERO
    for (a, m), c in fr.terms.items():
        first = start + a
        if first < 1:
            return None
        base = alternating_euler_sum(p, m)
        if base is None:
            return None
        h = _harmonic_numbers(first, p)
        finite = _finite(1, first - 1, lambda n: (-1)**n * h[n] / n**m)
        correction = _alternating_tail(_delta(a, p).times(_pole(0, m)).fractions(), first)
        if correction is None:
            return None
        total = total + c * Integer((-1)**(a % 2)) * (-base - finite - correction)
    return total


# ---------------------------------------------------------------------
# the weights w**k and w**k/k!


def _li(p: int, w: Expr) -> Expr:
    """`\\mathrm{Li}_p(w)` with `\\mathrm{Li}_1(w) = -\\log(1 - w)`, `\\mathrm{Li}_0(w) = w/(1 - w)`."""
    if p == 0:
        return w / (1 - w)
    if p == 1:
        return -log(1 - w)
    return polylog(Integer(p), w)


def _without_li1(e: Expr) -> Expr:
    """``polylog(1, u)`` as ``-log(1 - u)`` (the derivatives of ``polylog(2, u)``)."""
    found = [node for node in e.atoms(PolyLog) if isinstance(node, PolyLog) and _arg(node, 0) == ONE]
    return _xreplaced(e, {node: -log(1 - _arg(node, 1)) for node in found}) if found else e


def _xreplaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with ``rule`` substituted and evaluated."""
    value = e._xreplace_evaluated(rule)
    assert isinstance(value, Expr)
    return value


def _theta(base: Callable[[Expr], Expr], r: int, w: Expr) -> Expr:
    """`(z\\, d/dz)^r` of ``base(z)`` at ``z = w``."""
    z = Dummy('z')
    e = base(z)
    for _ in range(r):
        e = _without_li1((z * e.diff(z)).expand())
    return _xreplaced(e, {z: w})


def _geometric_tail(fr: _Fractions, start: int, w: Expr) -> Optional[Expr]:
    """`\\sum_{n \\ge start} w^n R(n)` (``|w| < 1``): the polynomial part by
    `(w\\, d/dw)^r (1/(1 - w))`, a pole ``c/(n + a)**m`` by
    `w^{-a}(\\mathrm{Li}_m(w) - \\sum_{u < N} w^u u^{-m})`."""
    if start < 0:
        return None
    total: Expr = ZERO
    for r, coefficient in enumerate(fr.polynomial):
        if coefficient != ZERO:
            finite = add(*[Integer(n**r) * w**n for n in range(start)])
            total = total + coefficient * (_theta(lambda z: 1 / (1 - z), r, w) - finite)
    for (a, m), c in fr.terms.items():
        first = start + a
        if first < 1:
            return None
        finite = add(*[w**u / Integer(u**m) for u in range(1, first)])
        total = total + c * w**(-a) * (_li(m, w) - finite)
    return total


def _geometric_harmonic_tail(fr: _Fractions, start: int, w: Expr, p: int) -> Optional[Expr]:
    """`\\sum_{k \\ge start} w^k H_k^{(p)} R(k)` (``|w| < 1``) from
    `\\sum_k H_k^{(p)} w^k = \\mathrm{Li}_p(w)/(1 - w)` for the polynomial part
    and, for ``p = 1``, `\\sum_k H_k w^k/k = \\mathrm{Li}_2(w) + \\log^2(1 - w)/2`
    for the simple poles; ``None`` for the other poles."""
    if start < 0:
        return None
    total: Expr = ZERO
    h = _harmonic_numbers(max(start, 1), p)
    for r, coefficient in enumerate(fr.polynomial):
        if coefficient != ZERO:
            finite = add(*[_fraction(h[n]) * Integer(n**r) * w**n for n in range(start)])
            total = total + coefficient * (_theta(lambda z: _li(p, z) / (1 - z), r, w) - finite)
    for (a, m), c in fr.terms.items():
        first = start + a
        if p != 1 or m != 1 or first < 1:
            return None
        hs = _harmonic_numbers(first, 1)
        finite = add(*[_fraction(hs[n] / n) * w**n for n in range(1, first)])
        correction = _geometric_tail(_delta(a, 1).times(_pole(0, 1)).fractions(), first, w)
        if correction is None:
            return None
        generating = polylog(Integer(2), w) + log(1 - w)**2 / 2
        total = total + c * w**(-a) * (generating - finite - correction)
    return total


def _geometric_square_tail(fr: _Fractions, start: int, w: Expr) -> Optional[Expr]:
    """`\\sum_{k \\ge start} w^k H_k^2 P(k)` for a polynomial ``P`` from
    `\\sum_k H_k^2 w^k = (\\log^2(1 - w) + \\mathrm{Li}_2(w))/(1 - w)`."""
    if fr.terms or start < 0:
        return None
    total: Expr = ZERO
    h = _harmonic_numbers(max(start, 1), 1)
    for r, coefficient in enumerate(fr.polynomial):
        if coefficient != ZERO:
            finite = add(*[_fraction(h[n]**2) * Integer(n**r) * w**n for n in range(start)])
            value = _theta(lambda z: (log(1 - z)**2 + polylog(Integer(2), z)) / (1 - z), r, w)
            total = total + coefficient * (value - finite)
    return total


def _exponential_harmonic_tail(fr: _Fractions, start: int, w: Expr) -> Optional[Expr]:
    """`\\sum_{k \\ge start} H_k P(k) w^k/k!` for a polynomial ``P``, from
    `\\sum_k H_k w^k/k! = e^w (\\gamma + \\log w + E_1(w))` (which is
    `e^w \\sum_{j \\ge 1} (-1)^{j+1} w^j/(j\\, j!)` by
    `H_k = \\sum_{j=1}^{k} (-1)^{j+1} \\binom{k}{j}/j`); for a real ``w`` the
    bracket is `\\gamma + \\log|w| - \\mathrm{Ei}(-w)` (the principal branches of
    `\\log` and `E_1` cancel their imaginary parts on ``w < 0``)."""
    if fr.terms or start < 0:
        return None

    def generating(z: Expr) -> Expr:
        if w.is_positive is True:
            return exp(z) * (EulerGamma + log(z) - Ei(-z))
        if w.is_negative is True:
            return exp(z) * (EulerGamma + log(-z) - Ei(-z))
        return exp(z) * (EulerGamma + log(z) + expint(ONE, z))
    total: Expr = ZERO
    h = _harmonic_numbers(max(start, 1), 1)
    for r, coefficient in enumerate(fr.polynomial):
        if coefficient != ZERO:
            finite = add(*[_fraction(h[n] / _int_factorial(n)) * Integer(n**r) * w**n for n in range(start)])
            total = total + coefficient * (_theta(generating, r, w) - finite)
    return total


# ---------------------------------------------------------------------
# the summand split by weight and monomial

#: a weight: ``('one', 1)``, ``('alternating', -1)``, ``('geometric', w)``
#: for ``w**k``, ``('exponential', w)`` for ``w**k/k!``
_Weight = tuple[str, Expr]
#: a monomial of harmonic numbers: ``('1', 0)``, ``('H', p)`` for
#: ``harmonic(k, p)``, ``('T', p)`` for ``zeta(p) - harmonic(k, p)``,
#: ``('HH', 1)`` for ``harmonic(k)**2``
_Monomial = tuple[str, int]


class _Factor:
    """``alpha*harmonic(k, p) + beta(k)``, defined for ``k >= least``."""

    __slots__ = ('alpha', 'p', 'beta', 'least')

    def __init__(self, alpha: Expr, p: int, beta: _IntegerRational, least: int) -> None:
        self.alpha: Final[Expr] = alpha
        self.p: Final[int] = p
        self.beta: Final[_IntegerRational] = beta
        self.least: Final[int] = least


def _integer_shift(e: Expr, k: Symbol) -> Optional[int]:
    """``s`` when ``e == k + s`` for an integer ``s``."""
    s = (e - k).expand()
    return int(s) if isinstance(s, Integer) else None


def _harmonic_factor(g: Expr, k: Symbol) -> Optional[_Factor]:
    """A harmonic number ``harmonic(k + s, p)`` or a polygamma function
    ``polygamma(m, k + s)`` as an :class:`_Factor`."""
    if isinstance(g, Harmonic):
        s = _integer_shift(_arg(g, 0), k)
        p = _integer(_arg(g, 1)) if len(g.args) > 1 else 1
        if s is None or p is None or p < 1:
            return None
        return _Factor(ONE, p, _shift(s, p), -s)
    if isinstance(g, PolyGamma):
        m = _integer(_arg(g, 0))
        s = _integer_shift(_arg(g, 1), k)
        if m is None or s is None or m < 0:
            return None
        # polygamma(m, k + s) = (-1)**(m + 1)*m!*(zeta(m + 1) - harmonic(k + s - 1, m + 1)), psi(k + s) = H_{k+s-1} - gamma
        shift = _shift(s - 1, m + 1)
        if m == 0:
            return _Factor(ONE, 1, shift.plus(_constant(-EulerGamma)), 1 - s)
        alpha = Integer((-1)**m * _int_factorial(m))
        return _Factor(alpha, m + 1, _constant(-alpha * _zeta(m + 1)).plus(shift.scaled(alpha)), 1 - s)
    return None


def _polynomial_coefficients(e: Expr, k: Symbol) -> list[Expr]:
    coefficients = Poly(e, k).all_coeffs()
    return list(reversed(coefficients))


def _integer_poles(base: Expr, k: Symbol) -> Optional[tuple[Expr, dict[int, int]]]:
    """``(c, poles)`` with ``base == c*prod((k + a)**m)``, when the
    polynomial ``base`` has integer roots only."""
    try:
        constant, factors = factor_list(base, k)
    except (BasePolynomialError, ValueError, NotImplementedError):
        return None
    poles: dict[int, int] = {}
    for factor_, m in factors:
        if not factor_.has(k):
            constant = constant * factor_**m
            continue
        coefficients = _polynomial_coefficients(factor_, k)
        if len(coefficients) != 2 or not all(isinstance(c, Rational) for c in coefficients):
            return None
        root = coefficients[0] / coefficients[1]
        multiplicity = _integer(m)
        if not isinstance(root, Integer) or multiplicity is None:
            return None
        poles[int(root)] = poles.get(int(root), 0) + multiplicity
        constant = constant * coefficients[1]**m
    return constant, poles


class _Term:
    """One term of the summand: its weight, its parts by monomial (with
    integer poles), or the term itself when its poles are not all integers
    (no harmonic number then), and the least index where it is defined."""

    __slots__ = ('weight', 'parts', 'plain', 'least')

    def __init__(self, weight: _Weight, parts: list[tuple[_Monomial, _IntegerRational]], plain: Optional[Expr],
                 least: int) -> None:
        self.weight: Final[_Weight] = weight
        self.parts: Final[list[tuple[_Monomial, _IntegerRational]]] = parts
        self.plain: Final[Optional[Expr]] = plain
        self.least: Final[int] = least


#: no harmonic number restricts the range of a term
_ANY_INDEX = -(10**9)


#: the most terms into which :func:`_products` multiplies a summand out
_MOST_PRODUCTS = 200


def _products(e: Expr, k: Symbol) -> Optional[list[list[Expr]]]:
    """``e`` multiplied out into a sum of products (the lists of their
    factors) over its sums which are not rational functions of ``k``,
    leaving the rational functions whole (``expand`` would multiply the
    denominators out, ``2**k*(k + 2)`` into ``2**k*k + 2*2**k``); ``None``
    beyond :data:`_MOST_PRODUCTS` products."""
    if isinstance(e, Add):
        terms: list[list[Expr]] = []
        for a in e.args:
            if not isinstance(a, Expr):
                return None
            found = _products(a, k)
            if found is None:
                return None
            terms.extend(found)
        return terms if len(terms) <= _MOST_PRODUCTS else None
    if isinstance(e, Pow) and isinstance(e.base, Add) and isinstance(e.exp, Integer) and 1 < int(e.exp) <= 4 \
            and not e.base.is_rational_function(k):
        return _power_products(e.base, int(e.exp), k)
    if isinstance(e, Mul):
        products: list[list[Expr]] = [[]]
        for g in e.args:
            if not isinstance(g, Expr):
                return None
            if g.has(k) and not g.is_rational_function(k) and (isinstance(g, Add) or (
                    isinstance(g, Pow) and isinstance(g.base, Add) and isinstance(g.exp, Integer) and int(g.exp) > 1)):
                found = _products(g, k)
                if found is None:
                    return None
                products = [p + q for p in products for q in found]
                if len(products) > _MOST_PRODUCTS:
                    return None
            else:
                products = [p + [g] for p in products]
        return products
    return [[e]]


def _power_products(base: Add, power: int, k: Symbol) -> Optional[list[list[Expr]]]:
    """``base**power`` multiplied out (see :func:`_products`)."""
    terms = _products(base, k)
    if terms is None:
        return None
    products: list[list[Expr]] = [[]]
    for _ in range(power):
        products = [p + q for p in products for q in terms]
        if len(products) > _MOST_PRODUCTS:
            return None
    return products


def _parse_term(term: list[Expr], k: Symbol) -> Optional[_Term]:
    """A product of factors of the summand as a :class:`_Term`, or ``None``
    when it is not a product of harmonic numbers, polygamma functions, a
    rational function, ``w**(a*k + b)`` and ``1/k!``."""
    constant: Expr = ONE
    rational = _constant(ONE)
    plain = False
    factors: list[_Factor] = []
    base: Expr = ONE
    exponential = False
    for g in term:
        if not g.has(k):
            constant = constant * g
            continue
        if isinstance(g, (Harmonic, PolyGamma)):
            found = _harmonic_factor(g, k)
            if found is None:
                return None
            factors.append(found)
        elif isinstance(g, Pow) and isinstance(g.base, (Harmonic, PolyGamma)):
            power = _integer(g.exp)
            found = _harmonic_factor(g.base, k)
            if found is None or power is None or power < 1:
                return None
            factors.extend([found] * power)
        elif isinstance(g, Pow) and not g.base.has(k):
            slope = g.exp.diff(k)
            offset = (g.exp - slope * k).expand()
            if not isinstance(slope, Integer) or slope == ZERO or offset.has(k):
                return None
            base = base * g.base**slope
            constant = constant * g.base**offset
        elif isinstance(g, Pow) and isinstance(g.base, Factorial) and g.exp == -ONE and _arg(g.base, 0) == k \
                and not exponential:
            exponential = True
        elif g.is_polynomial(k):
            rational = rational.times(_IntegerRational(_polynomial_coefficients(g, k), {}))
        elif g.is_rational_function(k):
            numerator, denominator = g.as_numer_denom()
            poles = _integer_poles(denominator, k) if numerator.is_polynomial(k) else None
            if poles is None:
                plain = True
                continue
            c, roots = poles
            constant = constant / c
            rational = rational.times(_IntegerRational(_polynomial_coefficients(numerator, k), roots))
        else:
            return None
    if exponential:
        weight: _Weight = ('exponential', base)
    elif base == ONE:
        weight = ('one', ONE)
    elif base == -ONE:
        weight = ('alternating', -ONE)
    else:
        weight = ('geometric', base)
    if plain:
        return None if factors else _Term(weight, [], mul(*term), _ANY_INDEX)
    # the product of the factors alpha*H + beta, by monomial
    products: list[tuple[tuple[int, ...], _IntegerRational]] = [((), rational.scaled(constant))]
    for factor_ in factors:
        products = [(mono + (factor_.p,), r.scaled(factor_.alpha)) for mono, r in products] \
            + [(mono, r.times(factor_.beta)) for mono, r in products]
    parts: list[tuple[_Monomial, _IntegerRational]] = []
    for mono, r in products:
        ordered = tuple(sorted(mono))
        if ordered == ():
            parts.append((('1', 0), r))
        elif len(ordered) == 1:
            parts.append((('H', ordered[0]), r))
        elif ordered == (1, 1):
            parts.append((('HH', 1), r))
        else:
            return None
    least = max([factor_.least for factor_ in factors], default=_ANY_INDEX)
    return _Term(weight, parts, None, least)


def _weight_factor(weight: _Weight, k: Symbol) -> Expr:
    """The factor of the summand which ``weight`` stands for."""
    kind, w = weight
    if kind == 'one':
        return ONE
    if kind == 'exponential':
        return w**k / factorial(k)
    return w**k


def _sub_sum(f: Expr, k: Symbol, start: Expr) -> Optional[Expr]:
    """``Sum(f, (k, start, oo))`` by the summation of the core
    (:func:`~sympy_extras.concrete.summations.eval_sum`, no cases of the
    parameters) within a fifth of the time limit of the settings: a part of
    a series summed here (the summation of a rational function with
    repeated complex poles can take minutes)."""
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    from .summations import eval_sum
    budget = None if settings.timeout is None else settings.timeout / 5
    return attempt(lambda: eval_sum(f, (k, start, oo), special_values=False), budget, native=True)


def _sum_of_rational(f: Expr, k: Symbol, start: int) -> Optional[Expr]:
    """The sum of a summand without harmonic numbers by the summation of
    the core; ``None`` unless it is a single finite value."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from .expr_with_limits import Sum
    value = _sub_sum(f, k, Integer(start))
    if value is None or value.has(Sum, Piecewise) or value.has(Infinity, NegativeInfinity, ComplexInfinity, NaN):
        return None
    return value


def _evaluate(weight: _Weight, monomial: _Monomial, fr: _Fractions, start: int) -> Optional[Expr]:
    kind, w = weight
    name, p = monomial
    if kind == 'one':
        if name == '1':
            return _tail(fr, start)
        if name == 'H':
            return _harmonic_tail(fr, start)
        if name == 'T':
            return _zeta_tail_tail(fr, start, p)
        return _square_tail(fr, start)
    if kind == 'alternating':
        if name == '1':
            return _alternating_tail(fr, start)
        if name == 'H':
            return _alternating_harmonic_tail(fr, start, p)
        return None
    if kind == 'geometric':
        if name == '1':
            return _geometric_tail(fr, start, w)
        if name == 'H':
            return _geometric_harmonic_tail(fr, start, w, p)
        return _geometric_square_tail(fr, start, w)
    if name == 'H' and p == 1:
        return _exponential_harmonic_tail(fr, start, w)
    return None


def harmonic_series(term: ExprLike, k: Symbol, lower: ExprLike = 1) -> Optional[Expr]:
    """``Sum(term, (k, lower, oo))`` for a summand of degree at most two in
    harmonic numbers ``harmonic(k + a, p)`` and polygamma functions
    ``polygamma(m, k + a)`` (integer ``a``), with rational coefficients in
    ``k`` whose poles are integers, and a weight ``1``, ``(-1)**k``,
    ``w**k`` or ``w**k/k!`` (see the module docstring); ``None`` when the
    summand is not of this form, a part of it diverges or a value is not in
    the tables. A symbolic ``w`` gives the value on ``Abs(w) < 1`` and the
    sum otherwise; a number ``w`` with ``|w| >= 1`` gives ``None``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.functions import harmonic, polygamma, factorial
    >>> from sympy_extras.concrete.eulersums import harmonic_series
    >>> k, x = Symbol('k', integer=True), Symbol('x')
    >>> harmonic_series(harmonic(k)/(k*(k + 1)), k)
    pi**2/6
    >>> harmonic_series((-1)**(k + 1)*harmonic(k)/k, k)
    -log(2)**2/2 + pi**2/12
    >>> harmonic_series(harmonic(k)**2/k**2, k)
    17*pi**4/360
    >>> harmonic_series(harmonic(k, 2)/k**3, k)
    -9*zeta(5)/2 + pi**2*zeta(3)/2
    >>> harmonic_series(polygamma(2, k), k)
    -pi**2/3
    >>> harmonic_series(harmonic(k)*x**k, k)
    Piecewise((-log(1 - x)/(1 - x), Abs(x) < 1), (Sum(x**k*harmonic(k), (k, 1, oo)), True))
    >>> harmonic_series(harmonic(k)/factorial(k), k)
    -E*Ei(-1) + EulerGamma*E
    >>> harmonic_series(harmonic(k)*x**k/factorial(k), k)
    Piecewise((0, Eq(x, 0)), (exp(x)*log(x) + exp(x)*expint(1, x) + EulerGamma*exp(x), True))
    """
    f = to_expr(term)
    low = to_expr(lower)
    if not isinstance(low, Integer) or not f.has(Harmonic, PolyGamma) or abs(int(low)) > _LARGEST_START:
        return None
    start = int(low)
    groups: dict[tuple[_Weight, _Monomial], _IntegerRational] = {}
    plain: dict[_Weight, Expr] = {}
    least = _ANY_INDEX
    products = _products(f, k)
    if products is None:
        return None
    for t in products:
        parsed = _parse_term(t, k)
        if parsed is None:
            return None
        least = max(least, parsed.least)
        if parsed.plain is not None:
            plain[parsed.weight] = plain.get(parsed.weight, ZERO) + parsed.plain
        for monomial, r in parsed.parts:
            key = (parsed.weight, monomial)
            groups[key] = groups[key].plus(r) if key in groups else r
    if start < least:
        # a harmonic number at a negative integer, or a pole of polygamma, in the range
        return None
    # with the weight 1, harmonic(k, p) = zeta(p) - T_k for p >= 2 (the tail converges with more weights)
    for key in [key for key in groups if key[0][0] == 'one' and key[1][0] == 'H' and key[1][1] >= 2]:
        weight, (_, p) = key
        r = groups.pop(key)
        tail_key: tuple[_Weight, _Monomial] = (weight, ('T', p))
        groups[tail_key] = groups[tail_key].plus(r.scaled(-ONE)) if tail_key in groups else r.scaled(-ONE)
        plain_key: tuple[_Weight, _Monomial] = (weight, ('1', 0))
        moved = r.scaled(_zeta(p))
        groups[plain_key] = groups[plain_key].plus(moved) if plain_key in groups else moved
    total: Expr = ZERO
    conditions: list[Boolean] = []
    # the weights w**k/k!: their values, and the values at w = 0 (the k = 0 term), where the closed forms with log(w)
    # are undefined
    exponential: dict[Expr, Expr] = {}
    at_zero: dict[Expr, Expr] = {}
    for (weight, monomial), r in groups.items():
        if monomial[0] == '1' and (weight in plain or weight[0] == 'exponential'):
            # summed by the summation of the core (with the terms whose poles are not integers)
            plain[weight] = plain.get(weight, ZERO) + r.as_expr(k) * _weight_factor(weight, k)
            continue
        fr = r.fractions()
        if fr.is_zero():
            continue
        value = _evaluate(weight, monomial, fr, start)
        if value is None:
            return None
        if weight[0] == 'geometric':
            condition = lt(abs_(weight[1]), ONE)
            if condition is false:
                return None
            if condition is not true:
                conditions.append(condition)
        if weight[0] == 'exponential':
            # (a harmonic number vanishes at k = 0)
            exponential[weight[1]] = exponential.get(weight[1], ZERO) + value
            continue
        total = total + value
    for weight, e in plain.items():
        value = _sum_of_rational(e, k, start)
        if value is None:
            return None
        if weight[0] == 'exponential':
            exponential[weight[1]] = exponential.get(weight[1], ZERO) + value
            if start == 0:
                at_zero[weight[1]] = _xreplaced(e, {k: ZERO})
            continue
        total = total + value
    cases: list[tuple[Expr, Boolean]] = []
    symbolic = [w for w in exponential if w.free_symbols and w.is_zero is not False]
    if len(symbolic) > 1:
        return None
    for w in symbolic:
        others = add(*[value for v, value in exponential.items() if v != w])
        cases.append(((total + others + at_zero.get(w, ZERO)).expand(), eq(w, ZERO)))
    total = (total + add(*exponential.values())).expand()
    if not conditions and not cases:
        return total
    from sympy_extras.functions.elementary.piecewise import piecewise
    from .expr_with_limits import sum_
    if conditions:
        return piecewise(*cases, (total, and_(*conditions)), (sum_(f, (k, low, oo)), true))
    return piecewise(*cases, (total, true))


def euler_series_method(f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """The method of :mod:`~sympy_extras.concrete._sum_methods` for the
    series of this module: :func:`harmonic_series`, then the series of zeta
    values of :func:`~sympy_extras.concrete.zetasums.zeta_value_series`
    (``None`` at once for a finite range or a summand with neither)."""
    if not isinstance(b, Infinity) or not isinstance(a, Integer):
        return None
    if f.has(Harmonic, PolyGamma):
        return harmonic_series(f, i, a)
    if f.has(Zeta):
        from .zetasums import zeta_value_series
        return zeta_value_series(f, i, a)
    return None
