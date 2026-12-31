"""Expansions of the Meijer G-function at 0 and at infinity, and of the
generalised hypergeometric function at infinity: the series of
:meth:`MeijerG._eval_nseries` and :meth:`Hyper._eval_nseries` where the
argument tends to 0 or to an infinity, and their leading terms.

The G-function is the Mellin–Barnes integral ([DLMF]_ 16.17.1)

``G(z) = 1/(2*pi*I)*Integral(Phi(s)*z**s, (s, L))``, ``Phi(s) =
prod(gamma(b_j - s), j <= m)*prod(gamma(1 - a_j + s), j <= n)/(prod(gamma(1
- b_j + s), j > m)*prod(gamma(a_j - s), j > n))``,

and its expansions are sums of residues: at 0 those of the poles ``s0 =
b_j + k`` (``j <= m``) on the right of the contour, ``G(z) = -sum(Res(Phi(s)*
z**s, s0))``, at infinity those of the poles ``s0 = a_j - 1 - k`` (``j <=
n``) on its left, ``G(z) = sum(Res(Phi(s)*z**s, s0))`` ([Luke]_ 5.2, 5.7,
[DLMF]_ 16.17.2, 16.17.3). A pole of the order ``r`` gives ``z**s0`` times
a polynomial of the degree ``r - 1`` in ``log(z)``: the Laurent expansion of
every gamma factor at ``s0`` is ``C*eps**e*exp(sum(l_j*eps**j))`` with the
values of the polygamma functions ([DLMF]_ 5.7.4, 5.15.1; at a pole
``gamma(-k + u) = (-1)**k/(k!*u)*(pi*u/sin(pi*u))/gamma(k + 1 - u)*k!``, by
the reflection formula 5.5.3), and ``z**(s0 + eps) = z**s0*exp(eps*log(z))``,
so that the residue is a coefficient of the exponential of a power
series. Parameters differing by integers (poles of higher orders,
logarithms) are exact; the zeros of the denominators cancel poles.

The sums converge where the series of the G-function do: at 0 for ``p
<= q`` (and ``|z| < 1`` for ``p = q``), at infinity for ``p >= q``. For ``p
> q`` at 0 and ``p < q`` at infinity they are asymptotic, and complete (the
rest is smaller than every power) when ``delta = m + n - (p + q)/2 > 0``
and ``|arg(z)| < delta*pi``: the integral along a vertical line beyond
the poles taken is then absolutely convergent and of the order of
``|z|**c``. Without residues the function is smaller than every power
there; for ``G^{q,0}_{p,q}`` it is ([Luke]_ 5.7, Theorem 5 and (13))

``(2*pi)**((sigma - 1)/2)/sqrt(sigma)*exp(-sigma*z**(1/sigma))*z**theta*sum(M_k*z**(-k/sigma))``,

``sigma = q - p``, ``theta = ((1 - sigma)/2 + sum(b) - sum(a))/sigma``,
``M_0 = 1``, the other ``M_k`` being the coefficients of the formal solution
of the differential equation of the function ([DLMF]_ 16.21.1), found here
by substitution.

The hypergeometric function is a G-function ([DLMF]_ 16.18.1),
``hyper(a, b, z) = prod(gamma(b))/prod(gamma(a))*G^{1,p}_{p,q+1}(-z | 1 -
a; 0, 1 - b)``: at infinity its algebraic expansion is the left one of
this function (convergent for ``p = q + 1``, [DLMF]_ 16.8.8; with the
principal powers of ``-z`` the value on the cut beyond 1 is the limit from
below, as mpmath's), complete for ``p = q`` at ``-oo``; for ``p = q - 1`` at
``-oo`` it is followed by the waves of the order ``t**(nu/2)`` ([DLMF]_
16.11.8, 16.11.9). At ``+oo`` and ``p <= q`` the exponential expansion
``E(z)`` of [DLMF]_ 16.11.1-16.11.4 leads, ``prod(gamma(b))/prod(gamma(a))*
(2*pi)**((p - q)/2)/sqrt(kappa)*exp(kappa*z**(1/kappa))*z**(nu/kappa)*sum(e_k*
kappa**(-k)*z**(-k/kappa))``, ``kappa = q - p + 1``, ``nu = sum(a) - sum(b) +
(q - p)/2``, the coefficients again from the differential equation.

Every expansion is made for constant parameters; the leading terms of the
symbolic ones are generic (a parameter difference which is not known to be
an integer is taken for none, as Slater's theorem does).

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, 5.5, 5.7, 5.15,
   16.8, 16.11, 16.17, 16.18, 16.21.
.. [Luke] Y. L. Luke, The Special Functions and Their Approximations,
   vol. 1, Academic Press, 1969, 5.2, 5.7, 5.10.
"""

from __future__ import annotations

from typing import Final, Optional, Sequence

import mpmath

from sympy_extras.core.add import add, sub
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import div, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.symbol import Symbol

ONE: Final[Integer] = Integer(1)
ZERO: Final[Integer] = Integer(0)

#: the most poles of one class looked at before the order of the poles is constant
_MOST_SHIFTS: Final[int] = 64
#: the most terms of an expansion
_MOST_TERMS: Final[int] = 48


class GammaData:
    """The four parameter lists of a G-function (``an``, ``aother``,
    ``bm``, ``bother``)."""

    def __init__(self, an: Sequence[Expr], aother: Sequence[Expr], bm: Sequence[Expr], bother: Sequence[Expr]) -> None:
        self.an: Final[tuple[Expr, ...]] = tuple(an)
        self.aother: Final[tuple[Expr, ...]] = tuple(aother)
        self.bm: Final[tuple[Expr, ...]] = tuple(bm)
        self.bother: Final[tuple[Expr, ...]] = tuple(bother)

    @property
    def p(self) -> int:
        return len(self.an) + len(self.aother)

    @property
    def q(self) -> int:
        return len(self.bm) + len(self.bother)

    @property
    def delta(self) -> Rational:
        return Rational(2*(len(self.bm) + len(self.an)) - self.p - self.q, 2)

    def inverted(self) -> GammaData:
        """The parameters of ``G(1/z)``: ``G^{m,n}_{p,q}(z | a; b) =
        G^{n,m}_{q,p}(1/z | 1 - b; 1 - a)``."""
        return GammaData([sub(ONE, b) for b in self.bm], [sub(ONE, b) for b in self.bother],
                         [sub(ONE, a) for a in self.an], [sub(ONE, a) for a in self.aother])


def _nonpositive_integer(c: Expr) -> Optional[int]:
    """``k`` when ``c`` is the integer ``-k <= 0``; ``None`` for others."""
    if isinstance(c, Integer) and c.p <= 0:
        return -c.p
    return None


def _maybe_pole(c: Expr) -> bool:
    """Whether ``c`` may be a nonpositive integer without being known as
    one (a symbolic integer of unknown sign)."""
    return c.is_integer is True and not isinstance(c, Integer) and c.is_positive is not True


def _gamma_laurent(c: Expr, sigma: int, reciprocal: bool, length: int) -> Optional[tuple[int, Expr, list[Expr]]]:
    """``(e, C, [l_1, ..., l_length])`` with ``gamma(c + sigma*eps)**(+-1) =
    C*eps**e*exp(sum(l_j*eps**j)) + ...`` (``sigma`` is 1 or -1, the power
    -1 for ``reciprocal``); ``None`` when it is not known whether ``c`` is
    a pole.

    At a pole ``c = -k``, with ``u = sigma*eps``: ``gamma(-k + u) =
    (-1)**k/(k!*u)*exp(sum(zeta(2*i)*u**(2*i)/i) - sum(polygamma(j - 1, k +
    1)*(-u)**j/j!))`` (reflection, [DLMF]_ 5.5.3, and 4.22.? for ``log(pi*u/
    sin(pi*u))``); elsewhere ``gamma(c)*exp(sum(polygamma(j - 1, c)*u**j/
    j!))`` (Taylor's series of ``loggamma``)."""
    from sympy_extras.functions.combinatorial.factorials import factorial
    from sympy_extras.functions.special.gamma_functions import gamma, polygamma
    from sympy_extras.functions.special.zeta_functions import zeta
    if _maybe_pole(c):
        return None
    k = _nonpositive_integer(c)
    logs: list[Expr] = []
    if k is not None:
        for j in range(1, length + 1):
            term = mul(Integer((-1)**(j + 1)), polygamma(Integer(j - 1), Integer(k + 1)), div(ONE, factorial(Integer(j))))
            if j % 2 == 0:
                term = add(term, div(mul(Integer(2), zeta(Integer(j))), Integer(j)))
            logs.append(mul(Integer(sigma**j), term))
        constant: Expr = div(Integer((-1)**k*sigma), factorial(Integer(k)))
        if reciprocal:
            return 1, div(ONE, constant), [mul(Integer(-1), l) for l in logs]
        return -1, constant, logs
    for j in range(1, length + 1):
        logs.append(mul(Integer(sigma**j), polygamma(Integer(j - 1), c), div(ONE, factorial(Integer(j)))))
    if reciprocal:
        return 0, div(ONE, gamma(c)), [mul(Integer(-1), l) for l in logs]
    return 0, gamma(c), logs


def _exp_coefficients(m: Sequence[Expr], length: int) -> list[Expr]:
    """The coefficients of ``eps**0, ..., eps**(length - 1)`` of
    ``exp(sum(m[j - 1]*eps**j))`` (``E' = M'*E``)."""
    coefficients: list[Expr] = [ONE]
    for k in range(1, length):
        total = add(*[mul(Integer(j), m[j - 1], coefficients[k - j]) for j in range(1, k + 1) if j <= len(m)])
        coefficients.append(div(total, Integer(k)).expand())
    return coefficients


def _factors(g: GammaData, s0: Expr) -> list[tuple[Expr, int, bool, bool]]:
    """The gamma factors of ``Phi(s0 + eps)``: ``(c, sigma, reciprocal,
    right)`` for ``gamma(c + sigma*eps)**(+-1)``, ``right`` for the factors
    whose poles are on the right of the contour."""
    factors: list[tuple[Expr, int, bool, bool]] = []
    for b in g.bm:
        factors.append((sub(b, s0), -1, False, True))
    for a in g.an:
        factors.append((add(sub(ONE, a), s0), 1, False, False))
    for b in g.bother:
        factors.append((add(sub(ONE, b), s0), 1, True, False))
    for a in g.aother:
        factors.append((sub(a, s0), -1, True, False))
    return factors


def residue_term(g: GammaData, s0: Expr, z: Expr, right: bool, base: Optional[Expr] = None) -> Optional[tuple[int, Expr]]:
    """``(r, T)``: the order ``r`` of the pole ``s0`` of ``Phi`` and its term
    ``T`` of the expansion of ``G(z)`` (``-Res(Phi(s)*z**s, s0)`` for a pole on
    the right, ``Res`` for one on the left; ``T = 0`` and ``r <= 0`` when
    there is no pole); ``None`` when a factor is not known to be regular or
    singular, or when poles of both sides meet (the function is not
    defined). With ``base``, the term divided by ``z**base``."""
    from sympy_extras.functions.elementary.exponential import log
    factors = _factors(g, s0)
    order = 0
    for c, _, reciprocal, side in factors:
        if _maybe_pole(c):
            return None
        if _nonpositive_integer(c) is not None:
            if not reciprocal and side != right:
                # a pole of the other side
                return None
            order += -1 if reciprocal else 1
    if order <= 0:
        return order, ZERO
    constant: Expr = ONE
    logs: list[Expr] = [ZERO]*(order - 1)
    for c, sigma, reciprocal, _ in factors:
        expansion = _gamma_laurent(c, sigma, reciprocal, order - 1)
        if expansion is None:
            return None
        constant = mul(constant, expansion[1])
        logs = [add(l, m) for l, m in zip(logs, expansion[2])]
    if order > 1:
        logs[0] = add(logs[0], log(z))
    coefficient = _exp_coefficients(logs, order)[order - 1]
    term = mul(constant, z**(s0 if base is None else sub(s0, base)), coefficient)
    return order, (mul(Integer(-1), term) if right else term)


class PoleClass:
    """The poles of one side whose points differ by integers: ``s0 = base +
    sign*d`` for ``d = 0, 1, ...``; from ``d = end`` on they have the order
    ``limit_order``; ``size`` is the number of gamma factors of the side in
    the class (the highest order a pole can have)."""

    def __init__(self, base: Expr, sign: int, end: int, limit_order: int, size: int) -> None:
        self.base: Final[Expr] = base
        self.sign: Final[int] = sign
        self.end: Final[int] = end
        self.limit_order: Final[int] = limit_order
        self.size: Final[int] = size

    def point(self, d: int) -> Expr:
        return add(self.base, Integer(self.sign*d))


def _integer_offset(e: Expr, base: Expr) -> Optional[int]:
    d = sub(e, base)
    return d.p if isinstance(d, Integer) else None


def pole_classes(g: GammaData, right: bool) -> Optional[list[PoleClass]]:
    """The classes of the poles on the right of the contour (``s0 = b_j +
    k``, ``j <= m``), or on its left (``s0 = a_j - 1 - k``, ``j <= n``);
    ``None`` when the order of two parameters differing by an integer is
    not known."""
    sign = 1 if right else -1
    starts = list(g.bm) if right else [sub(a, ONE) for a in g.an]
    groups: list[list[Expr]] = []
    for start in starts:
        for group in groups:
            if _integer_offset(start, group[0]) is not None:
                group.append(start)
                break
        else:
            groups.append([start])
    classes: list[PoleClass] = []
    for group in groups:
        base = group[0]
        for start in group[1:]:
            offset = _integer_offset(start, base)
            assert offset is not None
            if sign*offset < 0:
                base = start
        # the points where the order of the poles changes: the starts of the poles of the side, the zeros
        # of the denominators, the poles of the other side (where the function is not defined)
        marks = [sign*(_integer_offset(start, base) or 0) for start in group]
        if right:
            cancelling = [a for a in g.aother]
            finite = [sub(b, ONE) for b in g.bother] + [sub(a, ONE) for a in g.an]
        else:
            cancelling = [sub(b, ONE) for b in g.bother]
            finite = list(g.aother) + list(g.bm)
        count = 0
        for e in cancelling:
            offset = _integer_offset(e, base)
            if offset is not None:
                marks.append(sign*offset)
                count += 1
        for e in finite:
            offset = _integer_offset(e, base)
            if offset is not None:
                marks.append(sign*offset)
        end = max([0] + [mark + 1 for mark in marks])
        if end > _MOST_SHIFTS:
            return None
        classes.append(PoleClass(base, sign, end, len(group) - count, len(group)))
    return classes


def _real_part(e: Expr) -> Optional[float]:
    """The real part of a number ``e`` as a float, ``None`` for a symbolic
    one."""
    from sympy_extras.core.evalf import numeric_value
    if e.free_symbols:
        return None
    if isinstance(e, Rational):
        return float(e.p)/float(e.q)
    value = numeric_value(e, 53)
    if value is None:
        return None
    return float(mpmath.re(value))


def _exact_level_difference(u: Expr, v: Expr) -> Optional[int]:
    """The sign of ``re(u - v)`` when it is decided, ``None`` otherwise."""
    from sympy_extras.functions.elementary.complexes import re
    d = re(sub(u, v))
    if d.is_zero is True:
        return 0
    if d.is_positive is True:
        return 1
    if d.is_negative is True:
        return -1
    return None


def first_poles(g: GammaData, right: bool, z: Expr) -> Optional[list[tuple[Expr, int, Expr]]]:
    """The leading terms of the expansion (at 0 on the right, at infinity
    on the left): ``(s0, r, T)`` for the poles of the least level ``sign*re(s0)``
    whose residue is not zero, all of them when several have that level;
    ``[]`` when there is no pole; ``None`` when the levels cannot be
    compared."""
    classes = pole_classes(g, right)
    if classes is None:
        return None
    firsts: list[tuple[Expr, int, Expr]] = []
    for c in classes:
        for d in range(c.end + 1):
            if d == c.end and c.limit_order <= 0:
                break
            point = c.point(d)
            found = residue_term(g, point, z, right)
            if found is None:
                return None
            if found[0] > 0:
                firsts.append((point, found[0], found[1]))
                break
    if not firsts:
        return []
    sign = 1 if right else -1
    least = [firsts[0]]
    for candidate in firsts[1:]:
        comparison = _exact_level_difference(mul(Integer(sign), candidate[0]), mul(Integer(sign), least[0][0]))
        if comparison is None:
            return None
        if comparison < 0:
            least = [candidate]
        elif comparison == 0:
            least.append(candidate)
    return least


class Expansion:
    """The terms of an expansion and the bounds of its rest: ``terms`` the
    sum of the terms of the classes of poles with a number for the real
    part of their points, ``rest`` the powers ``z**s`` (times
    ``log(z)**j``) of the order of the first terms left out; ``relative``
    the classes with a symbolic point ``s0``, each as ``(z**s0, T, R)``
    with its terms ``z**s0*T`` and its rest ``z**s0*R`` (the symbolic power
    a factor of the order term: ``O(x**(a + 3))`` cannot be compared with
    the order asked for)."""

    def __init__(self, terms: Expr, rest: list[Expr], relative: Optional[list[tuple[Expr, Expr, Expr]]] = None) -> None:
        self.terms: Final[Expr] = terms
        self.rest: Final[list[Expr]] = rest
        self.relative: Final[list[tuple[Expr, Expr, Expr]]] = list(relative or [])

    def is_empty(self) -> bool:
        """Whether there is no term."""
        return self.terms == 0 and not self.relative

    def series(self, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Expr:
        """The terms in ``x`` with their rests: the numerical classes
        expanded to ``O(x**n)``, the symbolic ones as their power times
        their terms and rest."""
        from sympy_extras.core.order import order
        parts: list[Expr] = []
        if self.terms != 0:
            parts.append(self.terms._eval_nseries(x, n, logx, cdir))
        parts.extend(order(r, x) for r in self.rest)
        for power, terms, rest in self.relative:
            parts.append(mul(power, terms if rest == 0 else add(terms, order(rest, x))))
        return add(*parts)


def residue_expansion(g: GammaData, right: bool, z: Expr, bound: Rational) -> Optional[Expansion]:
    """The terms of the poles of the level ``sign*re(s0) < bound`` (for a
    class with a symbolic point, of ``d < bound`` from its first point), and
    the rest; ``None`` when a pole is not known or there are too many
    terms."""
    from sympy_extras.functions.elementary.complexes import re
    from sympy_extras.functions.elementary.exponential import log
    classes = pole_classes(g, right)
    if classes is None:
        return None
    terms: list[Expr] = []
    rest: list[Expr] = []
    relative: list[tuple[Expr, Expr, Expr]] = []
    sign = 1 if right else -1
    absolute_logs = 0
    absolute = False
    limit = float(bound.p)/float(bound.q)
    for c in classes:
        exact = re(mul(Integer(sign), c.base))
        level = _real_part(exact)
        count: int
        if isinstance(exact, Rational):
            # the d with level + d < bound
            gap = sub(bound, exact)
            assert isinstance(gap, Rational)
            count = max(0, -((-gap.p)//gap.q))
        elif level is None:
            # in d, from the first point of the class
            count = -((-bound.p)//bound.q)
        else:
            count = max(0, int(mpmath.ceil(limit - level)))
        if count > _MOST_TERMS:
            return None
        own: list[Expr] = []
        for d in range(count):
            if d >= c.end and c.limit_order <= 0:
                break
            found = residue_term(g, c.point(d), z, right, c.base if level is None else None)
            if found is None:
                return None
            if found[0] > 0:
                own.append(found[1])
        ended = count >= c.end and c.limit_order <= 0
        logs = c.size - 1
        if level is None:
            power = z**c.base
            if own or not ended:
                relative.append((power, add(*own),
                                 ZERO if ended else mul(z**Integer(sign*count), log(z)**logs)))
            continue
        terms.extend(own)
        if ended:
            continue
        absolute = True
        absolute_logs = max(absolute_logs, logs)
    if absolute:
        rest.append(mul(z**(mul(Integer(sign), bound)), log(z)**absolute_logs))
    return Expansion(add(*terms), rest, relative)


# --- the formal exponential solutions of the differential equations ---------------------------------------------

def _apply_factor(series: dict[int, Expr], mu: Expr, shift: Expr, sigma: int, scale: Expr) -> dict[int, Expr]:
    """``(D - shift)`` on ``sum(c_j*t**(mu - j))`` (``j`` the keys) with ``D =
    t/sigma*d/dt + scale*t`` (the operator ``z*d/dz`` on ``exp(lam*t)*f(t)``,
    ``t = z**(1/sigma)``, ``scale = lam/sigma``)."""
    result: dict[int, Expr] = {}
    for j, c in series.items():
        own = sub(div(sub(mu, Integer(j)), Integer(sigma)), shift)
        result[j] = add(result.get(j, ZERO), mul(own, c))
        result[j - 1] = add(result.get(j - 1, ZERO), mul(scale, c))
    return result


def exponential_coefficients(alphas: Sequence[Expr], betas: Sequence[Expr], zeta: int, lam: Expr,
                             count: int) -> Optional[tuple[Expr, list[Expr]]]:
    """``(mu, [M_0 = 1, M_1, ...])`` of the formal solution ``exp(lam*t)*t**mu*
    sum(M_k*t**(-k))``, ``t = z**(1/sigma)``, of ``zeta*z*prod(theta - alpha)*w =
    prod(theta - beta)*w`` (``theta = z*d/dz``, ``sigma = len(betas) -
    len(alphas) > 0``, ``(lam/sigma)**sigma = zeta``); ``None`` when these do
    not hold. ``mu = sum(beta) - sum(alpha) - (q + p - 1)/2`` and ``M_k``
    from the equation of the power ``t**(mu + q - k - 1)``, whose coefficient
    of ``M_k`` is ``(lam/sigma)**(q - 1)*k``."""
    p, q = len(alphas), len(betas)
    sigma = q - p
    if sigma <= 0:
        return None
    scale = div(lam, Integer(sigma))
    if sub(scale**sigma, Integer(zeta)).expand().is_zero is not True:
        return None
    mu = sub(add(*betas), add(*alphas)) - Rational(q + p - 1, 2)

    def image(k: int) -> dict[int, Expr]:
        """``L(t**(mu - k))`` as the coefficients of ``t**(mu + q - j)``."""
        upper: dict[int, Expr] = {k: ONE}
        for alpha in alphas:
            upper = _apply_factor(upper, mu, alpha, sigma, scale)
        lower: dict[int, Expr] = {k: ONE}
        for beta in betas:
            lower = _apply_factor(lower, mu, beta, sigma, scale)
        total: dict[int, Expr] = {}
        # (t**sigma*t**(mu - j) is t**(mu + q - (j + p)))
        for j, c in upper.items():
            total[j + p] = add(total.get(j + p, ZERO), mul(Integer(zeta), c))
        for j, c in lower.items():
            total[j + q] = sub(total.get(j + q, ZERO), c)
        return total

    images: list[dict[int, Expr]] = []
    coefficients: list[Expr] = [ONE]
    images.append(image(0))
    # (the equations of the powers t**(mu + q) and t**(mu + q - 1) hold by the choice of lam and mu)
    if any(images[0].get(j, ZERO).expand().is_zero is not True for j in (0, 1)):
        return None
    for k in range(1, count):
        images.append(image(k))
        own = images[k].get(k + 1, ZERO).expand()
        if own.is_zero is not False:
            return None
        known = add(*[mul(coefficients[i], images[i].get(k + 1, ZERO)) for i in range(k)])
        coefficients.append(div(mul(Integer(-1), known), own).expand())
    return mu, coefficients


# --- the variable ---------------------------------------------------------------------------------------------------

class Approach:
    """How the argument ``z`` of a function tends to 0 or to an infinity
    as ``x`` tends to 0: ``z ~ c*x**rho`` and the argument ``theta`` of
    ``z`` there (``None`` when not known)."""

    def __init__(self, coefficient: Expr, rho: Rational, theta: Optional[float]) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.rho: Final[Rational] = rho
        self.theta: Final[Optional[float]] = theta


def approach(z: Expr, x: Symbol, logx: Optional[Expr], cdir: Expr) -> Optional[Approach]:
    """The :class:`Approach` of ``z``; ``None`` when the leading term is not
    a power of ``x`` with a nonzero rational exponent."""
    from sympy_extras.functions.elementary.complexes import polar_sheet
    from sympy_extras.core.evalf import numeric_value
    try:
        c, rho = z.leadterm(x, logx=logx, cdir=cdir)
    except (ValueError, NotImplementedError, ZeroDivisionError):
        return None
    if not isinstance(rho, Rational) or rho == 0 or x in c.free_symbols:
        return None
    direction = cdir if cdir.is_zero is False else ONE
    theta: Optional[float] = None
    if not c.free_symbols and not direction.free_symbols:
        number = mul(c, direction**rho)
        sheet = polar_sheet(number, 53)
        if sheet is not None:
            w, n = sheet
            theta = float(mpmath.arg(w)) + 2*float(mpmath.pi)*n
        else:
            value = numeric_value(number, 53)
            if value is not None and value != 0:
                theta = float(mpmath.arg(value))
    return Approach(c, rho, theta)


def _inside_sector(theta: Optional[float], width: Rational) -> bool:
    """Whether ``|theta| < width*pi`` with a margin for the rounding."""
    if theta is None:
        return False
    return abs(theta) < float(width.p)/float(width.q)*float(mpmath.pi) - 1e-9


# --- the G-function -------------------------------------------------------------------------------------------------

def _exponentially_small_g(g: GammaData, z: Expr, count: int) -> Optional[tuple[Expr, Expr, Expr, Expr]]:
    """``(E, P, S, t)`` with ``G^{q,0}_{p,q}(z) ~ E*P*S``, ``E`` the
    exponential, ``P`` the power and ``S = sum(M_k*t**(-k))`` to ``count``
    terms (``t = z**(1/sigma)``) at infinity; ``None`` for another
    function."""
    from sympy_extras.core.numbers import pi
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.exponential import exp
    if g.an or g.bother or g.p >= g.q:
        return None
    sigma = g.q - g.p
    alphas = [sub(a, ONE) for a in g.aother]
    # (DLMF 16.21.1: (-1)**(p - m - n)*z*prod(theta - a + 1)*w = prod(theta - b)*w, here m = q, n = 0)
    found = exponential_coefficients(alphas, list(g.bm), 1 if (g.p - g.q) % 2 == 0 else -1, Integer(-sigma), count)
    if found is None:
        return None
    mu, coefficients = found
    t = z**Rational(1, sigma)
    power = mul((2*pi)**Rational(sigma - 1, 2), div(ONE, sqrt(Integer(sigma))), z**div(mu, Integer(sigma)))
    terms = add(*[mul(c, t**(-k)) for k, c in enumerate(coefficients)])
    return exp(mul(Integer(-sigma), t)), power, terms, t


def g_expansion(an: Sequence[Expr], aother: Sequence[Expr], bm: Sequence[Expr], bother: Sequence[Expr], z: Expr,
                x: Symbol, n: int, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series to ``O(x**n)`` of ``meijerg(an, aother, bm, bother, z)`` when
    ``z`` tends to 0 or to an infinity as ``x`` tends to 0 from the side
    ``cdir``, the parameters being free of ``x``; ``None`` where it is not
    known."""
    g = GammaData(an, aother, bm, bother)
    way = approach(z, x, logx, cdir)
    if way is None:
        return None
    right = way.rho.p > 0
    if not _expansion_holds(g, right, way.theta):
        if not (g.bm if right else g.an):
            # no residue on the side: the exponential expansion alone, on the lines |arg(z)| = delta*pi too
            return _small_g_expansion(g, right, z, x, n, logx, cdir, way)
        return None
    bound = Rational(n*way.rho.q, abs(way.rho.p))
    expansion = residue_expansion(g, right, z, bound)
    if expansion is None:
        return None
    if expansion.is_empty() and not _convergent(g, right):
        # smaller than every power: the exponential expansion
        return _small_g_expansion(g, right, z, x, n, logx, cdir, way)
    try:
        return expansion.series(x, n, logx, cdir)
    except (ValueError, NotImplementedError, TypeError):
        # (TypeError: the core's orders of the powers with complex exponents)
        return None


def _convergent(g: GammaData, right: bool) -> bool:
    """Whether the expansion of the side is the convergent series of the
    function (``p <= q`` at 0, ``p >= q`` at infinity)."""
    return g.p <= g.q if right else g.p >= g.q


def _expansion_holds(g: GammaData, right: bool, theta: Optional[float]) -> bool:
    """Whether the expansion by the residues of the side holds where ``z``
    goes (see the module)."""
    if _convergent(g, right):
        return True
    return g.delta.p > 0 and _inside_sector(theta, g.delta)


def _small_g_parts(g: GammaData, right: bool, z: Expr, way: Approach, count: int) -> Optional[tuple[Expr, Expr, Expr, Expr]]:
    """``(E, P, S, t)``: ``G ~ E*P*S`` with the exponential ``E``, the power
    ``P`` and the sum ``S`` of the exponential expansion of
    ``G^{q,0}_{p,q}`` at infinity (or of ``G^{0,p}_{p,q}`` at 0, by ``z ->
    1/z``) in its sector, to ``count`` terms in ``1/t``; ``None`` for
    another function or outside the sector."""
    h = g if not right else g.inverted()
    w = z if not right else div(ONE, z)
    if h.an or h.bother or h.p >= h.q:
        return None
    # (Luke's sector is |arg(z)| < (sigma + 1)*pi; the principal powers of the formula hold on (-pi, pi))
    if not _inside_sector(way.theta, ONE):
        return None
    return _exponentially_small_g(h, w, count)


def _small_g_expansion(g: GammaData, right: bool, z: Expr, x: Symbol, n: int, logx: Optional[Expr], cdir: Expr,
                       way: Approach) -> Optional[Expr]:
    """The exponential expansion of :func:`_small_g_parts` to ``O(x**n)``
    relative to its first term."""
    from sympy_extras.core.order import order
    h = g if not right else g.inverted()
    sigma = h.q - h.p
    if sigma <= 0:
        return None
    count = min(_MOST_TERMS, max(1, -((-n*sigma*way.rho.q)//abs(way.rho.p))))
    found = _small_g_parts(g, right, z, way, count)
    if found is None:
        return None
    exponential, power, terms, t = found
    return mul(exponential, power, add(terms, order(t**(-count), x)))


def g_leading_term(an: Sequence[Expr], aother: Sequence[Expr], bm: Sequence[Expr], bother: Sequence[Expr], z: Expr,
                   x: Symbol, logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The leading term in ``x`` of ``meijerg(an, aother, bm, bother, z)``
    when ``z`` tends to 0 or to an infinity; ``None`` where it is not known
    (``0`` where the function vanishes near the point)."""
    g = GammaData(an, aother, bm, bother)
    way = approach(z, x, logx, cdir)
    if way is None:
        return None
    right = way.rho.p > 0
    if not _expansion_holds(g, right, way.theta):
        if not (g.bm if right else g.an):
            small = _small_g_parts(g, right, z, way, 1)
            return None if small is None else mul(small[0], small[1].as_leading_term(x, logx=logx, cdir=cdir))
        return None
    poles = first_poles(g, right, z)
    if poles is None:
        return None
    if not poles:
        if _convergent(g, right):
            # the series of the function has no term: it is 0 there
            return ZERO
        small = _small_g_parts(g, right, z, way, 1)
        if small is None:
            return None
        # (the exponential stays as it is: its leading term is not the exponential of the leading term of its
        # argument)
        return mul(small[0], small[1].as_leading_term(x, logx=logx, cdir=cdir))
    # (each term on its own: of the same order, z**(1/7) and z**(1/7 + I), the core's leading term of the sum
    # keeps one of them)
    return add(*[term.as_leading_term(x, logx=logx, cdir=cdir) for _, _, term in poles])


# --- the hypergeometric function at infinity ------------------------------------------------------------------------

def _as_g(ap: Sequence[Expr], bq: Sequence[Expr]) -> tuple[Expr, GammaData]:
    """``(K, g)`` with ``hyper(ap, bq, z) = K*G_g(-z)`` ([DLMF]_ 16.18.1)."""
    from sympy_extras.functions.special.gamma_functions import gamma
    constant = div(mul(*[gamma(b) for b in bq]), mul(*[gamma(a) for a in ap]))
    return constant, GammaData([sub(ONE, a) for a in ap], [], [ZERO], [sub(ONE, b) for b in bq])


def _no_pole_parameters(ap: Sequence[Expr], bq: Sequence[Expr]) -> bool:
    """Whether no parameter is or may be a nonpositive integer (the
    function would be a polynomial, or not defined)."""
    return not any(_nonpositive_integer(c) is not None or _maybe_pole(c) for c in list(ap) + list(bq))


def hyper_expansion_at_infinity(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr, x: Symbol, n: int,
                                logx: Optional[Expr], cdir: Expr) -> Optional[Expr]:
    """The series to ``O(x**n)`` of ``hyper(ap, bq, z)`` where ``z`` tends to
    an infinity as ``x`` tends to 0, for constant parameters; ``None``
    where it is not known (see the module)."""
    if not _no_pole_parameters(ap, bq):
        return None
    p, q = len(ap), len(bq)
    w = mul(Integer(-1), z)
    way = approach(w, x, logx, cdir)
    if way is None or way.rho.p >= 0:
        return None
    constant, g = _as_g(ap, bq)
    if p == q + 1 or (p == q and _inside_sector(way.theta, Rational(1, 2))):
        series = g_expansion(g.an, g.aother, g.bm, g.bother, w, x, n, logx, cdir)
        return None if series is None else _times(constant, series)
    if p > q + 1:
        return None
    theta_z = _argument_of_z(way)
    if theta_z is None:
        return None
    kappa = q - p + 1
    half = float(mpmath.pi)/2
    if kappa == 1:
        # (pi/2 < |arg(z)| <= pi: the algebraic expansion above)
        if abs(theta_z) < half - _ON_LINE:
            return _hyper_exponential(ap, bq, z, x, n, logx, cdir, way)
        if abs(abs(theta_z) - half) < _ON_LINE:
            return _waves_and_algebraic(ap, bq, z, x, n, logx, cdir, way, [0], True)
        return None
    if abs(abs(theta_z) - 2*half) >= _ON_LINE:
        return _hyper_exponential(ap, bq, z, x, n, logx, cdir, way)
    from ._bessel_asymptotics import ray
    located = ray(z, x, logx)
    if located is None or located.side is None:
        return None
    # (DLMF 16.11.8, 16.11.9 on the negative axis, from the side of z: E(z) + E(z*exp(-2*pi*I*side)), and
    # H(z*exp(-pi*I*side)) = H(-z) for kappa = 2; for kappa >= 3 the waves grow and H is negligible)
    return _waves_and_algebraic(ap, bq, z, x, n, logx, cdir, way, [0, -located.side], kappa == 2)


#: the distance of an argument to a line of the plane below which it is on the line
_ON_LINE: Final[float] = 1e-9


def _argument_of_z(way: Approach) -> Optional[float]:
    """The argument in ``(-pi, pi]`` of ``z`` from the approach of ``-z``."""
    theta = way.theta
    if theta is None:
        return None
    full = float(mpmath.pi)
    if abs(theta) < _ON_LINE:
        return full
    return theta - full if theta > 0 else theta + full


def _waves_and_algebraic(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr, x: Symbol, n: int, logx: Optional[Expr],
                         cdir: Expr, way: Approach, turns: Sequence[int], algebraic: bool) -> Optional[Expr]:
    """``sum(E(z*exp(2*pi*I*turn)))`` (each to the relative order ``x**n``)
    plus, for ``algebraic``, ``H(-z)`` to the order of their rests: the
    expansion of ``hyper(ap, bq, z)`` on the lines where several of them
    have the same size ([DLMF]_ 16.11.7-16.11.9)."""
    from sympy_extras.core.order import order
    from sympy_extras.functions.elementary.complexes import re
    kappa = len(bq) - len(ap) + 1
    count = min(_MOST_TERMS, max(1, -((-n*kappa*way.rho.q)//abs(way.rho.p))))
    pieces: list[Expr] = []
    mu: Expr = ZERO
    for turn in turns:
        found = _hyper_exponential_parts(ap, bq, z, count, turn)
        if found is None:
            return None
        exponential, power, terms, t = found[:4]
        mu = found[4]
        pieces.append(mul(exponential, power, add(terms, order(t**(-count), x))))
    if algebraic:
        level = re(div(sub(Integer(count), mu), Integer(kappa)))
        if not isinstance(level, Rational):
            return None
        w = mul(Integer(-1), z)
        constant, g = _as_g(ap, bq)
        expansion = residue_expansion(g, False, w, level)
        if expansion is None:
            return None
        if not expansion.is_empty():
            # (the order in x of the last level, so that no term of the expansion is cut)
            reach = max(n, -((-level.p*abs(way.rho.p))//(level.q*way.rho.q)) + 1)
            try:
                series = expansion.series(x, reach, logx, cdir)
            except (ValueError, NotImplementedError, TypeError):
                return None
            pieces.append(_times(constant, series))
    return add(*pieces)


def _algebraic_above_envelope(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr, x: Symbol, logx: Optional[Expr],
                              cdir: Expr, way: Approach) -> Optional[Expr]:
    """The first algebraic term of ``hyper(ap, bq, z)``, ``p = q - 1``, at
    ``-oo`` when it is larger than the waves of the order ``t**(nu/2)``;
    ``None`` otherwise."""
    from sympy_extras.functions.elementary.complexes import re
    nu = add(add(*ap), mul(Integer(-1), add(*bq)), Rational(1, 2))
    envelope = re(div(nu, Integer(2)))
    if not isinstance(envelope, Rational):
        return None
    w = mul(Integer(-1), z)
    constant, g = _as_g(ap, bq)
    poles = first_poles(g, False, w)
    if not poles:
        return None
    # (the terms z**s0 larger than the waves: -re(s0) below -envelope)
    level = Rational(-envelope.p, envelope.q)
    for s0, _, _ in poles:
        if _exact_level_difference(mul(Integer(-1), s0), level) != -1:
            return None
    return mul(constant, add(*[term for _, _, term in poles])).as_leading_term(x, logx=logx, cdir=cdir)


def _times(constant: Expr, series: Expr) -> Expr:
    """``constant*series`` with the constant in the terms (the order
    terms absorb it)."""
    from sympy_extras.core.add import Add
    from sympy_extras.core.order import Order
    terms = [t for t in Add.make_args(series) if not isinstance(t, Order)]
    orders = [t for t in Add.make_args(series) if isinstance(t, Order)]
    return add(*[mul(constant, t) for t in terms], *orders)


def _hyper_exponential_parts(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr, count: int, turn: int = 0
                             ) -> Optional[tuple[Expr, Expr, Expr, Expr, Expr]]:
    """``(E, P, S, t, nu)`` with ``hyper(ap, bq, z) ~ E*P*S`` for ``p <= q``
    as ``z`` tends to ``+oo``: the expansion ``E(z)`` of [DLMF]_ 16.11.4,
    ``E`` its exponential, ``P`` its power and ``S`` its sum to ``count``
    terms in ``1/t``, ``t = z**(1/kappa)``, and ``nu`` the exponent of ``t``
    in ``P``. With ``turn``, those of ``E(z*exp(2*pi*I*turn))``: ``t`` and
    ``P`` turned with the principal powers of ``z``."""
    from sympy_extras.core.numbers import I, pi
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.gamma_functions import gamma
    p, q = len(ap), len(bq)
    kappa = q - p + 1
    alphas = [mul(Integer(-1), a) for a in ap]
    betas = [ZERO] + [sub(ONE, b) for b in bq]
    found = exponential_coefficients(alphas, betas, 1, Integer(kappa), count)
    if found is None:
        return None
    nu, coefficients = found
    t = z**Rational(1, kappa)
    constant = div(mul(*[gamma(b) for b in bq]), mul(*[gamma(a) for a in ap]))
    power = mul(constant, (2*pi)**Rational(p - q, 2), div(ONE, sqrt(Integer(kappa))), z**div(nu, Integer(kappa)))
    if turn != 0:
        t = mul(t, exp(mul(Rational(2*turn, kappa), pi, I)))
        power = mul(power, exp(mul(Rational(2*turn, kappa), pi, I, nu)))
    terms = add(*[mul(c, t**(-k)) for k, c in enumerate(coefficients)])
    return exp(mul(Integer(kappa), t)), power, terms, t, nu


def _hyper_exponential(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr, x: Symbol, n: int, logx: Optional[Expr],
                       cdir: Expr, way: Approach) -> Optional[Expr]:
    """:func:`_hyper_exponential_parts` to ``O(x**n)`` relative to the
    first term."""
    from sympy_extras.core.order import order
    kappa = len(bq) - len(ap) + 1
    count = min(_MOST_TERMS, max(1, -((-n*kappa*way.rho.q)//abs(way.rho.p))))
    found = _hyper_exponential_parts(ap, bq, z, count)
    if found is None:
        return None
    exponential, power, terms, t = found[:4]
    return mul(exponential, power, add(terms, order(t**(-count), x)))


def hyper_leading_term_at_infinity(ap: Sequence[Expr], bq: Sequence[Expr], z: Expr, x: Symbol, logx: Optional[Expr],
                                   cdir: Expr) -> Optional[Expr]:
    """The leading term in ``x`` of ``hyper(ap, bq, z)`` where ``z`` tends
    to an infinity, for constant parameters; ``None`` where it is not
    known."""
    if not _no_pole_parameters(ap, bq):
        return None
    p, q = len(ap), len(bq)
    w = mul(Integer(-1), z)
    way = approach(w, x, logx, cdir)
    if way is None or way.rho.p >= 0:
        return None
    constant, g = _as_g(ap, bq)
    if p == q + 1 or (p == q and _inside_sector(way.theta, Rational(1, 2))):
        lead = g_leading_term(g.an, g.aother, g.bm, g.bother, w, x, logx, cdir)
        if lead is None or lead == 0:
            return None
        return mul(constant, lead).as_leading_term(x, logx=logx, cdir=cdir)
    theta_z = _argument_of_z(way)
    if theta_z is None or p > q:
        return None
    width = float(mpmath.pi)*(1.0 if p < q else 0.5)
    if abs(theta_z) < width - _ON_LINE:
        # one exponential leads (the exponential stays as it is)
        parts = _hyper_exponential_parts(ap, bq, z, 1)
        if parts is None:
            return None
        return mul(parts[0], parts[1].as_leading_term(x, logx=logx, cdir=cdir))
    if p == q - 1 and abs(abs(theta_z) - float(mpmath.pi)) < _ON_LINE:
        return _algebraic_above_envelope(ap, bq, z, x, logx, cdir, way)
    return None
