"""Integrals over ``(0, oo)`` through Fox H-functions: the Mellin transform
of an H-function and the integral of the product of two.

A function ``H(eta*x**sigma)`` of the Fox H-function ``H``
(:mod:`sympy_extras.functions.special.foxh`; a G-function is one with unit
scales) has the Mellin transform ([KS]_ chapter 2; [MSH]_ chapter 2)

.. math::

    \\int_0^\\infty x^{\\rho - 1} H(\\eta x^\\sigma) \\,dx
    = \\frac{1}{\\sigma} \\eta^{-\\rho/\\sigma} \\Theta(\\rho/\\sigma),

``Theta`` the integrand of its Mellin–Barnes integral, and the integral of
the product of two of them is an H-function of
``eta1*eta2**(-sigma1/sigma2)`` ([MSH]_ theorem 2.9):

.. math::

    \\int_0^\\infty x^{\\rho - 1} H_1(\\eta_1 x^{\\sigma_1}) H_2(\\eta_2 x^{\\sigma_2}) \\,dx
    = \\frac{1}{\\sigma_2} \\eta_2^{-\\rho/\\sigma_2}
    \\frac{1}{2\\pi i} \\int \\Theta_1(s) \\Theta_2\\Bigl(\\frac{\\rho - \\sigma_1 s}{\\sigma_2}\\Bigr)
    \\bigl(\\eta_1 \\eta_2^{-\\sigma_1/\\sigma_2}\\bigr)^{-s} \\,ds,

the gamma functions of ``Theta_2`` at ``(rho - sigma1*s)/sigma2`` being
those of an H-function in ``s`` with the scales of ``H_2`` times
``sigma1/sigma2`` and the parameters ``1 - b - B*rho/sigma2``, the roles
of its ``a`` and ``b`` lists exchanged. Unlike the theorems on two
G-functions, the exponents need not be commensurable: the integral of
``exp(-x)*besselj(0, x**sqrt(2))`` is an H-function with the scale
``1/(2*sqrt(2))``, which no G-function is.

The conditions are sufficient, not necessary; they are those of the
proof by Fubini's theorem (the theorem of [MSH]_ is stated under similar
ones): the Mellin–Barnes integral of ``H_1`` converges absolutely on a
vertical line ``Re(s) = gamma`` (``a1* > 0`` and ``|arg eta1| < a1* pi/2``,
[KS]_ chapter 1) and ``x**(rho - sigma1*gamma - 1)*H_2(eta2*x**sigma2)``
is absolutely integrable, by the orders of ``H_2`` at 0 and at infinity
([KS]_ chapter 1, Braaksma's for ``n = 0``; for ``a2* = 0``,
only with unit scales, the oscillating order ``(Re(mu) + 1/2)/Delta`` of
[L]_ chapter 5). The line exists when every lower bound of
``gamma`` is below every upper bound; the roles of the two functions are
then exchanged, and the integral holds where either set of conditions
does. The integrand is written as such a product by the table of
:func:`.meijerint.rewrite_single` (the exponents of ``x`` in the arguments
may be irrational: the exponentials of a sum are split first), or by the
Wright, Mittag-Leffler and Fox H-functions themselves.

Examples
========

>>> from sympy_extras.core import Symbol, sqrt
>>> from sympy_extras.functions import exp, besselj
>>> from sympy_extras.integrals.foxh import foxh_integrate
>>> x = Symbol('x', positive=True)
>>> value, cond = foxh_integrate(exp(-x)*besselj(0, x**sqrt(2)), x)
>>> cond, value.evalf(15)
(True, 0.675148978650376)
>>> foxh_integrate(exp(-x)*besselj(0, x), x)
(sqrt(2)/2, True)

References
==========

.. [MSH] A. M. Mathai, R. K. Saxena, H. J. Haubold, *The H-Function:
   Theory and Applications*, Springer, 2010.
.. [KS] A. A. Kilbas, M. Saigo, *H-Transforms: Theory and Applications*,
   Chapman & Hall/CRC, 2004.
.. [L] Y. L. Luke, *The special functions and their approximations*,
   volume 1, Academic Press, 1969.
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras.core.add import add, sub
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, and_, false, or_, true
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import Integer, Rational, pi
from sympy_extras.core.power import pow
from sympy_extras.core.relational import gt, lt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.complexes import abs_, re, unbranched_argument
from sympy_extras.functions.special.foxh import FoxH, HPair, MittagLeffler, WrightPhi, foxh
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.functions.special.hyper import MeijerG

__all__ = ['ScaledH', 'foxh_integrate', 'mellin_transform_foxh', 'integrate_product', 'integrate_single']

ZERO = Integer(0)
ONE = Integer(1)
HALF = Rational(1, 2)

#: a value and the condition under which it holds
ConditionalExpr = tuple[Expr, Boolean]


class ScaledH:
    """An H-function of ``eta*x**sigma``: its four lists of pairs
    ``(parameter, scale)``, ``eta`` and ``sigma`` (a number)."""

    __slots__ = ('an', 'aother', 'bm', 'bother', 'eta', 'sigma')

    def __init__(self, an: Sequence[HPair], aother: Sequence[HPair], bm: Sequence[HPair], bother: Sequence[HPair],
                 eta: Expr, sigma: Expr) -> None:
        self.an: Final[tuple[HPair, ...]] = tuple(an)
        self.aother: Final[tuple[HPair, ...]] = tuple(aother)
        self.bm: Final[tuple[HPair, ...]] = tuple(bm)
        self.bother: Final[tuple[HPair, ...]] = tuple(bother)
        self.eta: Final[Expr] = eta
        self.sigma: Final[Expr] = sigma

    def __repr__(self) -> str:
        return 'ScaledH(%s, %s, %s, %s, %s, %s)' % (self.an, self.aother, self.bm, self.bother, self.eta, self.sigma)

    @staticmethod
    def from_node(node: Expr, x: Symbol) -> Optional[ScaledH]:
        """The H-function of a ``FoxH`` or ``MeijerG`` node (or a Wright or
        Mittag-Leffler function) of an argument ``eta*x**sigma``, with
        ``sigma`` a nonzero real number; ``None`` otherwise."""
        from sympy_extras.integrals.meijerint import _CoeffExpValueError, _get_coeff_exp
        if isinstance(node, (WrightPhi, MittagLeffler)):
            h = node.as_foxh()
            if not isinstance(h, FoxH):
                return None
            node = h
        if isinstance(node, MeijerG):
            lists: tuple[tuple[HPair, ...], ...] = tuple(tuple((p, ONE) for p in params)
                                                         for params in (node.an, node.aother, node.bm, node.bother))
        elif isinstance(node, FoxH):
            lists = (node.an, node.aother, node.bm, node.bother)
        else:
            return None
        if any(x in p.free_symbols or x in A.free_symbols for pairs in lists for p, A in pairs):
            return None
        try:
            eta, sigma = _get_coeff_exp(node.argument, x)
        except _CoeffExpValueError:
            return None
        if not sigma.is_number or sigma.is_extended_real is not True or sigma.is_zero is not False:
            return None
        if eta.is_zero is not False:
            return None
        return ScaledH(lists[0], lists[1], lists[2], lists[3], eta, sigma)

    def flipped(self) -> ScaledH:
        """The same function as an H-function of ``x**(-sigma)``:
        ``H^{m,n}_{p,q}[z | (a, A); (b, B)] = H^{n,m}_{q,p}[1/z | (1 - b, B);
        (1 - a, A)]`` ([KS]_ chapter 1)."""
        def tr(pairs: Sequence[HPair]) -> list[HPair]:
            return [(sub(ONE, p), A) for p, A in pairs]
        return ScaledH(tr(self.bm), tr(self.bother), tr(self.an), tr(self.aother), div(ONE, self.eta),
                       mul(Integer(-1), self.sigma))

    def unit_scales(self) -> bool:
        return all(A == 1 for _, A in self.an + self.aother + self.bm + self.bother)

    def a_star(self) -> Expr:
        total: Expr = ZERO
        for _, A in self.an:
            total = add(total, A)
        for _, A in self.aother:
            total = sub(total, A)
        for _, B in self.bm:
            total = add(total, B)
        for _, B in self.bother:
            total = sub(total, B)
        return total

    def delta(self) -> Expr:
        total: Expr = ZERO
        for _, B in self.bm + self.bother:
            total = add(total, B)
        for _, A in self.an + self.aother:
            total = sub(total, A)
        return total

    def mu(self) -> Expr:
        total: Expr = Rational(len(self.an) + len(self.aother) - len(self.bm) - len(self.bother), 2)
        for b, _ in self.bm + self.bother:
            total = add(total, b)
        for a, _ in self.an + self.aother:
            total = sub(total, a)
        return total

    def theta(self, s: Expr) -> Expr:
        """The integrand of the Mellin–Barnes integral at ``s``, without
        ``z**(-s)``."""
        result: Expr = ONE
        for b, B in self.bm:
            result = mul(result, gamma(add(b, mul(B, s))))
        for a, A in self.an:
            result = mul(result, gamma(sub(sub(ONE, a), mul(A, s))))
        for b, B in self.bother:
            result = div(result, gamma(sub(sub(ONE, b), mul(B, s))))
        for a, A in self.aother:
            result = div(result, gamma(add(a, mul(A, s))))
        return result

    def node(self, z: Expr) -> Expr:
        return foxh(self.an, self.aother, self.bm, self.bother, z)


def _positive_sigma(h: ScaledH) -> Optional[ScaledH]:
    if h.sigma.is_positive is True:
        return h
    if h.sigma.is_negative is True:
        return h.flipped()
    return None


def _all_less(lower: Sequence[Expr], upper: Sequence[Expr]) -> Boolean:
    """Whether every ``lower`` is below every ``upper`` (a number between)."""
    return and_(*[lt(l_, u) for l_ in lower for u in upper])


def _sector(h: ScaledH) -> Optional[Boolean]:
    """The condition on ``eta`` under which the orders of ``h`` at 0 and at
    infinity hold on the positive axis: ``|arg eta| < a* pi/2`` for ``a* >
    0``; for ``a* = 0`` (unit scales and ``Delta > 0`` only) ``eta > 0``;
    ``None`` for the other functions. The argument is that of ``eta`` on
    the Riemann surface of the logarithm (the table writes ``exp(x)`` with
    ``eta = exp_polar(I*pi)``, of argument ``pi``: an ``arg`` which did not
    evaluate let ``exp(-x)*exp(x**sqrt(2))`` have a value)."""
    astar = h.a_star()
    if astar.is_positive is True:
        return lt(abs_(unbranched_argument(h.eta)), mul(astar, pi, HALF))
    if astar.is_zero is True and h.unit_scales() and h.delta().is_positive is True:
        return gt(h.eta, ZERO)
    return None


def _growth(h: ScaledH) -> list[Expr]:
    """The exponents ``d`` with ``|h(y)| = O(y**d)`` (up to logarithms) as
    ``y -> oo`` on the positive axis, under :func:`_sector`: those of the
    right poles, ``-(1 - Re(a))/A``, and for ``a* = 0`` the oscillating one
    ``(Re(mu) + 1/2)/Delta`` ([L]_ chapter 5); none for ``n =
    0`` and ``a* > 0`` (exponential decay)."""
    found = [div(sub(re(a), ONE), A) for a, A in h.an]
    if h.a_star().is_zero is True:
        found.append(div(add(re(h.mu()), HALF), h.delta()))
    return found


def _order_at_zero(h: ScaledH) -> list[Expr]:
    """The exponents ``c`` with ``h(y) = O(y**c)`` as ``y -> 0`` (up to
    logarithms; ``|h(y)|`` is at most the smallest power): ``Re(b)/B`` of
    the left poles."""
    return [div(re(b), B) for b, B in h.bm]


def integrate_single(rho: ExprLike, h: ScaledH) -> Optional[ConditionalExpr]:
    """The integral of ``x**(rho - 1)*h(x)`` over ``(0, oo)``, the Mellin
    transform of ``h`` at ``rho``: ``(1/sigma)*eta**(-rho/sigma)*Theta(rho/sigma)``
    with the condition of its absolute convergence (sufficient); ``None``
    when the function is not of the kinds handled (:func:`_sector`).

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.integrals.foxh import ScaledH, integrate_single
    >>> x = Symbol('x', positive=True)
    >>> integrate_single(1, ScaledH([], [], [(0, 1)], [], 1, sqrt(2)))
    (gamma(sqrt(2)/2 + 1), True)
    """
    rho_ = to_expr(rho)
    positive = _positive_sigma(h)
    if positive is None:
        return None
    h = positive
    sector = _sector(h)
    if sector is None:
        return None
    u = div(re(rho_), h.sigma)
    lower = [mul(Integer(-1), c) for c in _order_at_zero(h)]
    upper = [mul(Integer(-1), d) for d in _growth(h)]
    cond = and_(sector, _all_less(lower, [u]), _all_less([u], upper))
    if cond == false:
        return None
    s = div(rho_, h.sigma)
    value = mul(div(ONE, h.sigma), pow(h.eta, mul(Integer(-1), s)), h.theta(s))
    return _tidy(value), cond


def _mode(rho: Expr, e: ScaledH, o: ScaledH) -> Optional[Boolean]:
    """The condition under which the integral of ``x**(rho - 1)*e*o`` is
    the H-function of :func:`_product_h`, by the Mellin–Barnes integral of
    ``e`` on a vertical line ``Re(s) = gamma`` and the absolute
    integrability of ``x**(rho - sigma_e*gamma - 1)*o``; ``None`` when
    the functions are not of the kinds handled."""
    if e.a_star().is_positive is not True:
        return None
    sector_e = _sector(e)
    sector_o = _sector(o)
    if sector_e is None or sector_o is None:
        return None
    se, so = e.sigma, o.sigma
    lower: list[Expr] = [div(mul(Integer(-1), re(b)), B) for b, B in e.bm]
    lower += [div(add(re(rho), mul(so, d)), se) for d in _growth(o)]
    upper: list[Expr] = [div(sub(ONE, re(a)), A) for a, A in e.an]
    upper += [div(add(re(rho), mul(so, c)), se) for c in _order_at_zero(o)]
    # the argument of the result on the principal sheet
    branch = lt(abs_(sub(unbranched_argument(e.eta), mul(div(se, so), unbranched_argument(o.eta)))), pi)
    return and_(sector_e, sector_o, branch, _all_less(lower, upper))


def _inverse_power(eta: Expr, c: Expr) -> Expr:
    """``eta**(-c)`` on the principal branch, written ``(1/eta)**c`` for a
    positive ``eta`` (``4**(sqrt(2)/4)`` rather than ``(1/4)**(-sqrt(2)/4)``)."""
    if eta.is_positive is True:
        return pow(div(ONE, eta), c)
    return pow(eta, mul(Integer(-1), c))


def _product_h(rho: Expr, e: ScaledH, o: ScaledH) -> Expr:
    """``(1/sigma_o)*eta_o**(-rho/sigma_o)*H_A(eta_e*eta_o**(-sigma_e/sigma_o))``,
    ``H_A`` with the integrand ``Theta_e(s)*Theta_o((rho - sigma_e*s)/sigma_o)``."""
    se, so = e.sigma, o.sigma
    ratio = div(se, so)
    shift = div(rho, so)

    def tr(pairs: Sequence[HPair]) -> list[HPair]:
        return [(sub(sub(ONE, p), mul(A, shift)), mul(A, ratio)) for p, A in pairs]
    an = list(e.an) + tr(o.bm)
    aother = list(e.aother) + tr(o.bother)
    bm = list(e.bm) + tr(o.an)
    bother = list(e.bother) + tr(o.aother)
    z = mul(e.eta, _inverse_power(o.eta, ratio))
    prefactor = mul(div(ONE, so), _inverse_power(o.eta, shift))
    return mul(prefactor, foxh(an, aother, bm, bother, z))


def integrate_product(rho: ExprLike, h1: ScaledH, h2: ScaledH) -> Optional[ConditionalExpr]:
    """The integral of ``x**(rho - 1)*h1(x)*h2(x)`` over ``(0, oo)``
    ([MSH]_ theorem 2.9) with sufficient conditions (see the module);
    ``None`` when the conditions fail or the functions are not of the
    kinds handled.

    >>> from sympy_extras.core import Symbol, Integer, sqrt
    >>> from sympy_extras.integrals.foxh import ScaledH, integrate_product
    >>> e = ScaledH([], [], [(0, 1)], [], Integer(1), Integer(1))           # exp(-x)
    >>> f = ScaledH([], [], [(0, 1)], [], Integer(1), sqrt(2))              # exp(-x**sqrt(2))
    >>> value, cond = integrate_product(1, e, f)
    >>> cond, value.evalf(15)
    (True, 0.523293830804900)
    """
    rho_ = to_expr(rho)
    p1, p2 = _positive_sigma(h1), _positive_sigma(h2)
    if p1 is None or p2 is None:
        return None
    first = _mode(rho_, p1, p2)
    second = _mode(rho_, p2, p1)
    if first is None and second is None:
        return None
    conds = [c for c in (first, second) if c is not None]
    cond = or_(*conds)
    if cond == false:
        return None
    value = _product_h(rho_, p1, p2) if first is not None else _product_h(rho_, p2, p1)
    return _tidy(value), cond


def _tidy(value: Expr) -> Expr:
    """The H-functions of ``value`` as G-functions when their scales are
    commensurable, expanded (``hyperexpand``), or as Wright or
    Mittag-Leffler functions; the gamma functions simplified."""
    from sympy_extras.simplify.gammasimp import gammasimp
    from sympy_extras.simplify.hyperexpand import hyperexpand
    rule: dict[Basic, Basic] = {}
    for node in value.atoms(FoxH):
        if isinstance(node, FoxH):
            g = node.as_meijerg()
            if g is not None:
                rule[node] = g
                continue
            w = node.as_wright()
            if w is not None:
                rule[node] = w
    replaced = value.xreplace(rule) if rule else value
    if not isinstance(replaced, Expr):
        return value
    if replaced.has(MeijerG):
        replaced = hyperexpand(replaced)
    return gammasimp(replaced)


def _split_exponentials(f: Expr, x: Symbol) -> Expr:
    """``f`` with the exponentials of sums written as products
    (``exp(-x**sqrt(2) - x)`` is ``exp(-x**sqrt(2))*exp(-x)``)."""
    return expand(f, deep=True, mul=False, multinomial=False, power_base=False, power_exp=True, log=False)


#: the terms ``C*x**s*H`` of a factor, and the condition under which they hold
HTerms = tuple[list[tuple[Expr, Expr, ScaledH]], Boolean]


def _as_h_terms(f: Expr, x: Symbol) -> Optional[HTerms]:
    """``f`` as a sum of terms ``C*x**s*H(eta*x**sigma)``: an H-function
    itself, else by the table of :func:`.meijerint.rewrite_single`."""
    from sympy_extras.integrals.meijerint import _split_mul, rewrite_single
    fac, po, rest = _split_mul(f, x)
    from sympy_extras.integrals.meijerint import _CoeffExpValueError, _get_coeff_exp
    try:
        _, s = _get_coeff_exp(po, x)
    except _CoeffExpValueError:
        return None
    direct = ScaledH.from_node(rest, x)
    if direct is not None:
        return [(fac, s, direct)], true
    found = rewrite_single(rest, x, False)
    if found is None:
        found = rewrite_single(rest, x, True)
    if found is None:
        return None
    terms: list[tuple[Expr, Expr, ScaledH]] = []
    for C, t, g in found[0]:
        h = ScaledH.from_node(g, x)
        if h is None:
            return None
        terms.append((mul(fac, C), add(s, t), h))
    return terms, found[1]


def foxh_integrate(f: ExprLike, x: Symbol) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(0, oo)`` by the Mellin transform of one
    H-function or the theorem on the product of two (exponents of ``x``
    which need not be commensurable): ``(value, condition)``, the
    condition sufficient; ``None`` when ``f`` is not such a product or the
    conditions fail. A value which is a G-function is expanded; an
    H-function whose scales are incommensurable is the answer.

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.functions.special.foxh import mittag_leffler
    >>> from sympy_extras.integrals.foxh import foxh_integrate
    >>> x = Symbol('x', positive=True)
    >>> value, cond = foxh_integrate(exp(-x)*mittag_leffler(sqrt(2), -x), x)
    >>> value, cond
    (foxh((((0, 1),), ((1 - sqrt(2), sqrt(2)),)), (((0, 1), (0, 1)), ()), 1), True)
    >>> value.evalf(15)
    0.488843401125442
    """
    from sympy_extras.integrals.meijerint import _mul_args, _mul_as_two_parts, _split_mul
    e = _split_exponentials(to_expr(f), x)
    fac, po, g = _split_mul(e, x)
    from sympy_extras.integrals.meijerint import _CoeffExpValueError, _get_coeff_exp
    try:
        _, s0 = _get_coeff_exp(po, x)
    except _CoeffExpValueError:
        return None
    if g == 1:
        return None
    factors = _mul_args(g)
    if len(factors) == 1:
        single = _as_h_terms(g, x)
        if single is None:
            return None
        terms, cond = single
        total: Expr = ZERO
        for C, s, h in terms:
            r = integrate_single(add(add(s0, s), ONE), h)
            if r is None:
                return None
            total = add(total, mul(C, r[0]))
            cond = and_(cond, r[1])
        if cond == false:
            return None
        return mul(fac, total), cond
    parts = _mul_as_two_parts(g)
    if not parts:
        return None
    for p1, p2 in parts:
        first = _as_h_terms(p1, x)
        second = _as_h_terms(p2, x)
        if first is None or second is None:
            continue
        cond = and_(first[1], second[1])
        total = ZERO
        failed = False
        for C1, s1, h1 in first[0]:
            for C2, s2, h2 in second[0]:
                r = integrate_product(add(add(add(s0, s1), s2), ONE), h1, h2)
                if r is None:
                    failed = True
                    break
                total = add(total, mul(C1, C2, r[0]))
                cond = and_(cond, r[1])
            if failed:
                break
        if failed or cond == false:
            continue
        return mul(fac, total), cond
    return None


def mellin_transform_foxh(f: ExprLike, x: Symbol, s: Symbol) -> Optional[ConditionalExpr]:
    """The Mellin transform ``integral(x**(s - 1)*f(x), (x, 0, oo))`` of a
    sum of terms ``C*x**c*H(eta*x**sigma)``, with the condition (on
    ``Re(s)``) of its absolute convergence.

    >>> from sympy_extras.core import Symbol, Rational
    >>> from sympy_extras.functions.special.foxh import wright_phi
    >>> from sympy_extras.integrals.foxh import mellin_transform_foxh
    >>> x, s = Symbol('x', positive=True), Symbol('s')
    >>> mellin_transform_foxh(wright_phi(Rational(1, 2), 1, -x), x, s)
    (gamma(s)/gamma(1 - s/2), 0 < re(s))
    """
    found = _as_h_terms(to_expr(f), x)
    if found is None:
        return None
    terms, cond = found
    total: Expr = ZERO
    for C, c, h in terms:
        r = integrate_single(add(s, c), h)
        if r is None:
            return None
        total = add(total, mul(C, r[0]))
        cond = and_(cond, r[1])
    if cond == false:
        return None
    return total, cond

