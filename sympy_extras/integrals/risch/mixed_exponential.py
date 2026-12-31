r"""
Algebraic functions over a transcendental tower whose radicals mix `x`
with the top monomial `t` (an exponential, a logarithm or a tangent) in
more than one way: **several radicands** (`\sqrt{e^x + x}\sqrt{e^x -
x}`, `\sqrt{e^x + x} + (e^x - x)^{1/3}`, `\sqrt{x}\,\sqrt{x + e^x}`),
which no change of variable of :mod:`.algebraic` removes and which
:mod:`.radical_tower` (one radicand) does not take.

**The field.** `K = k(t)` is the transcendental tower of
:class:`~.risch.DifferentialExtension` (constant field `C`) and `L =
K(y_1, \ldots, y_r)` with `y_i^{N_i} = B_i \in K` the principal radicals
of the integrand (`y_i = B_i^{1/N_i}`; a power `B_i^{p/q}` is
`y_i^{pN_i/q}`). Over `\bar C K`, which contains the roots of unity, `L` is
a Kummer extension: for an exponent vector `a` (`0 \le a_i < N_i`) let
`z_a = \prod_i y_i^{a_i}`, `N'_a` the order of `a` in `G = \prod_i
\mathbb Z/N_i` and `R_a = z_a^{N'_a} = \prod_i B_i^{a_i N'_a/N_i} \in K`.
When no `z_a`, `a \ne 0`, lies in `\bar C K` (**the radicals are
independent**: `R_a` is no `N'_a`-th power in `\bar C K`, which the
multiplicities of its square-free factors in `t` and of its content in
the generators below `t` show), `[\bar C L : \bar C K] = |G|` and the
Galois group of `\bar C L/\bar C K` is the dual of `G` (Kummer theory):
`\sigma_\chi(y_i) = \chi_i y_i` for the `N_i`-th roots of unity `\chi_i`.
These automorphisms commute with `D` (`Dy_i = \frac{DB_i}{N_i B_i}y_i`),
and `L = \bigoplus_a K z_a`.

**Components.** The integrand is `f = \sum_a g_a z_a` with `g_a \in K`
(computed by reducing modulo `y_i^{N_i} - B_i` one radical at a time, the
others as indeterminates). The projections `\pi_a = |G|^{-1}
\sum_\sigma \chi_a(\sigma)^{-1}\sigma` commute with `D` and send a
logarithmic derivative `c\,Dv/v` to a sum of logarithmic derivatives with
constant coefficients, so (Liouville's theorem; [Risch]_, [Bronstein90]_)
**`f` has an elementary integral over `\bar C L` if and only if every
`g_a z_a` has one**; and `g_a z_a` has one over `\bar C L` if and only if
it has one over `\bar C K(z_a)`: the trace from `L` to `K(z_a)` (a
subextension of an abelian, hence Galois, extension) maps `g_a z_a` to
`[L : K(z_a)]\,g_a z_a`, an elementary integral `v_0 + \sum c\log v` to
`\operatorname{Tr} v_0 + \sum c \log \operatorname{N} v`. So every component
is an integral over the field of **one** radical `z_a`, with `z_a^{N'_a}
= R_a` and `Dz_a = \frac{DR_a}{N'_a R_a} z_a`:

* `a = 0`: `g_0 \in K`, the transcendental Risch algorithm;
* `R_a` involving `t`, its multiplicities in `t` prime to `N'_a`: the
  algorithm of :mod:`.radical_tower` for the curve `z^{N'_a} = R_a` over
  `K` (Risch differential equation, residues at the normal places, units
  of the places above the special polynomials and infinity), the answer
  written with `z_a = \prod_i y_i^{a_i}` itself (it is rational in `z_a`
  with logarithms of such functions, and `z_a` satisfies the algebraic
  and differential relations the answer was computed with, so that
  ``D`` of the answer is the integrand wherever the radicals are
  analytic);
* `R_a` free of `t` and of every `B_i` with `a_i \ne 0` involving `t`
  (`\sqrt x` next to `\sqrt{x + e^x}`): the radicals of the field below `t`,
  :func:`~.risch.risch_integrate_separate` on `g_a z_a` (the changes of
  variable of :mod:`.algebraic`, or :mod:`.algebraic_exponential`).

A component proved nonelementary proves the whole integral nonelementary
(the projection above); the answer is then the elementary components and
a :class:`~.risch.NonElementaryIntegral` of the others, as
:func:`~.risch.risch_integrate_separate` returns it. When the radicals
are not independent, or a component is not decided (refused by the
algorithms above, or `R_a` involves `t` with a common multiplicity), the
integral is refused (``None``).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.core.function import diff
>>> from sympy_extras.functions import exp, log, sqrt
>>> from sympy_extras.integrals.risch.mixed_exponential import integrate_mixed_radicals
>>> x = symbols('x')
>>> integrate_mixed_radicals(sqrt(exp(x) + x)*sqrt(exp(x) - x), x)
(0, Integral(sqrt(-x + exp(x))*sqrt(x + exp(x)), x))
>>> F = sqrt(exp(x) + x)*sqrt(exp(x) - x)*exp(-x)
>>> integrate_mixed_radicals(diff(F, x), x)
(sqrt(-x + exp(x))*sqrt(x + exp(x))*exp(-x), 0)

References
==========

.. [Risch] R. H. Risch, *The solution of the problem of integration in
   finite terms*, Bull. AMS 76 (1970), 605-608 (the decomposition of the
   integrand by the Galois action on the radicals).
.. [Bronstein90] M. Bronstein, *Integration of elementary functions*, J.
   Symbolic Computation 9 (1990), 117-173.
.. [Stichtenoth] H. Stichtenoth, *Algebraic Function Fields and Codes*,
   2nd edition, Springer, 2009, Proposition 3.7.3 and section 3.7 (Kummer
   extensions).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Final, Iterator, Optional

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import log
from .algebraic import parameter_cases
from .radical_tower import (_Tower, _answer_expr, _back, _common_multiplicity, _component, _leading, _nth_root,
                            _rational_in)
from .risch import (DifferentialExtension, NonElementaryIntegral, frac_in, risch_integrate_separate,
                    unique_dummy)
from .tower import RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['integrate_mixed_radicals', 'mixed_exponential_antiderivative']

_ZERO: Final[Expr] = Integer(0)

#: an exponent vector of the radicals
Exponents = tuple[int, ...]


def _xrep(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    return as_expr(e._xreplace_evaluated(rule))


def _rf(n: int) -> RationalFunction:
    return RationalFunction.from_int(n)


# ---------------------------------------------------------------------
# the components of the integrand


@dataclass(frozen=True)
class _Radicals:
    """The integrand ``sum_a components[a]*prod_i bases[i]**(a[i]/orders[i])``."""
    bases: list[Expr]
    orders: list[int]
    components: dict[Exponents, Expr]


def _radical_nodes(f: Expr, x: Symbol) -> list[Pow]:
    return [p for p in f.atoms(Pow) if isinstance(p, Pow) and isinstance(p.exp, Rational)
            and not isinstance(p.exp, Integer) and p.base.has(x)]


def _split(f: Expr, x: Symbol) -> Optional[_Radicals]:
    """The components of ``f`` in the products of powers of its radicals
    (two radicands at least), ``None`` when a radical is inside a function
    or inside a radicand, or the reduction fails."""
    nodes = _radical_nodes(f, x)
    bases: list[Expr] = []
    for p in nodes:
        if p.base not in bases:
            bases.append(p.base)
    if len(bases) < 2 or any(_radical_nodes(b, x) for b in bases):
        return None
    bases.sort(key=default_sort_key)
    orders: list[int] = []
    for b in bases:
        N = 1
        for p in nodes:
            exponent = p.exp
            if p.base == b and isinstance(exponent, Rational):
                N = N*exponent.q//gcd(N, exponent.q)
        orders.append(N)
    Ys: list[Dummy] = [unique_dummy('y') for _ in bases]
    rule: dict[Basic, Basic] = {}
    for p in nodes:
        exponent = p.exp
        if isinstance(exponent, Rational):
            i = bases.index(p.base)
            rule[p] = pow(Ys[i], Integer(exponent.p*orders[i]//exponent.q))
    h = _xrep(f, rule)
    if not all(_rational_in(h, Y) for Y in Ys) or _radical_nodes(h, x):
        return None
    try:
        R = RationalFunction.from_expr(h)
        Bs = [RationalFunction.from_expr(b) for b in bases]
    except (UnsupportedConstant, ZeroDivisionError):
        return None
    if any(B.has(*Ys) for B in Bs):
        return None
    # one radical at a time, the later ones as indeterminates: the
    # denominator is inverted modulo Y_i**N_i - B_i (its coefficients have
    # denominators in the later radicals only)
    for Y, N, B in zip(Ys, orders, Bs):
        P = TowerPoly.from_element(R.numerator(), Y)
        Q = TowerPoly.from_element(R.denominator(), Y)
        if P is None or Q is None:
            return None
        M = TowerPoly.monomial(Y, N) - TowerPoly.ground(B, Y)
        try:
            inverse = Q.invert(M)
        except (ValueError, ZeroDivisionError):
            return None
        R = (P*inverse).rem(M).as_element()
    parts: dict[Exponents, RationalFunction] = {(): R}
    for Y, N in zip(Ys, orders):
        expanded: dict[Exponents, RationalFunction] = {}
        for key, c in parts.items():
            poly = TowerPoly.from_element(c, Y)
            if poly is None or poly.degree() >= N:
                return None
            for k in range(N):
                coefficient = poly.nth(k)
                if not coefficient.is_zero:
                    expanded[key + (k,)] = coefficient
        parts = expanded
    return _Radicals(bases, orders, {a: c.as_expr() for a, c in parts.items()})


# ---------------------------------------------------------------------
# the tower


@dataclass(frozen=True)
class _Field:
    """The radicands ``B`` and the components ``G`` of the integrand in a
    tower ``DE`` whose top generator one radicand at least involves."""
    DE: DifferentialExtension
    B: list[RationalFunction]
    G: dict[Exponents, RationalFunction]


def _fields(radicals: _Radicals, x: Symbol, handle_first: str, rewrite_complex: Optional[bool]) -> Iterator[_Field]:
    """The towers of the components and the radicands, in the orders of
    ``handle_first`` (as :func:`.radical_tower._fields`)."""
    keys = list(radicals.components)
    Z = [unique_dummy('z') for _ in keys]
    W = [unique_dummy('w') for _ in radicals.bases]
    E = add(*[mul(radicals.components[a], z) for a, z in zip(keys, Z)],
            *[mul(b, w) for b, w in zip(radicals.bases, W)])
    orders = [handle_first] + [h for h in ('log', 'exp') if h != handle_first]
    for order in orders:
        try:
            DE = DifferentialExtension(E, x, handle_first=order, dummy=True, rewrite_complex=rewrite_complex)
        except NotImplementedError:
            continue
        if DE.case not in ('exp', 'primitive', 'tan'):
            continue
        t = DE.t
        element = DE.fa.as_element()/DE.fd.as_element()
        Bs = [element.diff(w) for w in W]
        G = {a: element.diff(z) for a, z in zip(keys, Z)}
        if any(B.has(*Z, *W) for B in Bs) or any(g.has(*Z, *W) for g in G.values()):
            continue
        if not any(B.has(t) for B in Bs):
            continue
        yield _Field(DE, Bs, G)


def _order(a: Exponents, orders: list[int]) -> int:
    """The order of ``a`` in the product of the groups ``Z/N_i``."""
    n = 1
    for ai, N in zip(a, orders):
        m = N//gcd(ai, N)
        n = n*m//gcd(n, m)
    return n


def _radicand(a: Exponents, orders: list[int], Bs: list[RationalFunction]) -> RationalFunction:
    """``z_a**N'`` for ``z_a = prod_i y_i**a_i``, ``N'`` the order of ``a``."""
    n = _order(a, orders)
    R = _rf(1)
    for ai, N, B in zip(a, orders, Bs):
        if ai:
            R = R*B**(ai*n//N)
    return R


def _is_power(R: RationalFunction, n: int, DE: DifferentialExtension) -> bool:
    """Whether ``R`` (nonzero, in the tower) may be an ``n``-th power in
    ``Cbar*K``: ``False`` when the multiplicity of a square-free factor of
    ``R`` in ``t`` is not divisible by ``n``, or its content is no
    ``n``-th power in the field below ``t`` (a square-free factor in one of
    its generators with such a multiplicity)."""
    t = DE.t
    bn, bd = frac_in(R, t)
    for part in (bn, bd):
        _, factors = part.sqf_list()
        for p, m in factors:
            if p.degree() > 0 and m % n:
                return False
    content = bn.LC()/bd.LC()
    is_power, _ = _nth_root(content, n, [v for v in DE.T if v != t])
    return is_power


def _independent(field: _Field, orders: list[int]) -> bool:
    """Whether no product ``z_a`` (``a != 0``) of the radicals lies in
    ``Cbar*K``: ``R_a`` is no ``N'_a``-th power (Kummer theory)."""
    total = 1
    for N in orders:
        total *= N
    for index in range(1, total):
        a: list[int] = []
        rest = index
        for N in orders:
            a.append(rest % N)
            rest //= N
        exponents = tuple(a)
        if _is_power(_radicand(exponents, orders, field.B), _order(exponents, orders), field.DE):
            return False
    return True


def _product(a: Exponents, radicals: _Radicals) -> Expr:
    """``z_a`` written with the principal radicals of the integrand."""
    factors: list[Expr] = []
    for ai, b, N in zip(a, radicals.bases, radicals.orders):
        if ai:
            factors.append(pow(b, Rational(ai, N)))
    return mul(*factors)


def _substituted_root(e: Expr, S: Dummy, n: int, z: Expr) -> Optional[Expr]:
    """``e`` with the powers ``S**(k/n)`` replaced by ``z**k`` (``None``
    when ``S`` stays)."""
    rule: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if isinstance(node, Pow) and node.base == S and isinstance(node.exp, Rational):
            k = node.exp*n
            if not isinstance(k, Integer):
                return None
            rule[node] = pow(z, k)
    found = _xrep(e, rule)
    return None if found.has(S) else found


@dataclass(frozen=True)
class _Part:
    """The integral of one component: ``elementary`` and, when the
    component is proved nonelementary, ``rest`` (its integrand)."""
    elementary: Expr
    rest: Optional[Expr]


def _radical_component(field: _Field, a: Exponents, radicals: _Radicals, g: Expr, handle_first: str,
                       rewrite_complex: Optional[bool], conds: str) -> Optional[_Part]:
    """The integral of the component ``G[a]*z_a`` (``a != 0``)."""
    DE = field.DE
    t = DE.t
    orders = radicals.orders
    n = _order(a, orders)
    R = _radicand(a, orders, field.B)
    z = _product(a, radicals)
    if not R.has(t):
        if any(ai and B.has(t) for ai, B in zip(a, field.B)):
            return None
        # radicals of the field below t: the changes of variable of
        # algebraic.py (no radicand of this integrand involves t)
        A, i = risch_integrate_separate(mul(g, z), DE.x, None, handle_first, rewrite_complex, conds)
        if isinstance(i, NonElementaryIntegral):
            return _Part(A, i.function)
        return _Part(A, None)
    if _common_multiplicity(R, t, n) != 1:
        return None
    bn, bd = frac_in(R, t)
    ft = bn*bd**(n - 1)
    G = [_rf(0) for _ in range(n)]
    G[1] = field.G[a]/bd.as_element()
    tower = _Tower(DE, n, ft, bd, G)
    answer = _component(tower, 1)
    if answer is None:
        return None
    if answer.nonelementary:
        return _Part(_ZERO, mul(g, z))
    S = unique_dummy('S')
    merged: dict[Expr, RationalFunction] = {}
    written = _answer_expr(answer, tower, 1, S, merged)
    terms = [written] + [mul(_back(weight, DE), log(argument)) for argument, weight in merged.items()
                         if not weight.is_zero]
    found = _substituted_root(add(*terms), S, n, z)
    if found is None:
        return None
    return _Part(found, None)


def _parts_of_parameters(field: _Field, radicals: _Radicals) -> list[Expr]:
    """The leading (and, for an exponential, trailing) coefficients in
    ``t`` of the radicands, whose zeros change the structure of the
    radicals (:func:`.algebraic.parameter_cases`)."""
    DE = field.DE
    parts: list[Expr] = []
    for B in field.B:
        if not B.has(DE.t):
            continue
        for p in frac_in(B, DE.t):
            parts.append(_back(p.LC(), DE))
            if DE.case == 'exp':
                parts.append(_back(_leading(p, False)[1], DE))
    return parts


def integrate_mixed_radicals(f: Expr, x: Symbol, handle_first: str = 'log', rewrite_complex: Optional[bool] = None,
                             conds: str = 'piecewise') -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, rational in ``x``, the transcendental
    functions of the Risch algorithm and the radicals of two or more
    radicands, one of which at least involves the top generator of the
    tower, as :func:`~.risch.risch_integrate_separate` returns it: ``(ans,
    i)`` with ``ans`` elementary and ``i`` a
    :class:`~.risch.NonElementaryIntegral` (proved: the components of the
    integrand in the products of the radicals without an elementary
    integral) or ``0``; ``None`` when the integrand is not of this kind,
    the radicals are not independent or a component is not decided (see
    the module docstring).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.risch.mixed_exponential import integrate_mixed_radicals
    >>> x = symbols('x')
    >>> integrate_mixed_radicals(sqrt(exp(x) + x) + sqrt(exp(x) - x), x)
    (0, Integral(sqrt(-x + exp(x)) + sqrt(x + exp(x)), x))
    """
    if f.is_algebraic_expr(x):
        return None
    radicals = _split(f, x)
    if radicals is None:
        return None
    try:
        return _integrate(f, x, radicals, handle_first, rewrite_complex, conds)
    except (NotImplementedError, ValueError, ZeroDivisionError):
        return None


def _integrate(f: Expr, x: Symbol, radicals: _Radicals, handle_first: str, rewrite_complex: Optional[bool],
               conds: str) -> Optional[tuple[Expr, Expr]]:
    for field in _fields(radicals, x, handle_first, rewrite_complex):
        if not _independent(field, radicals.orders):
            # the decomposition into components is not unique: no verdict
            return None
        elementary: list[Expr] = []
        rest: list[Expr] = []
        for a, g in radicals.components.items():
            if field.G[a].is_zero:
                continue
            if not any(a):
                A, i = risch_integrate_separate(g, x, None, handle_first, rewrite_complex, conds)
                elementary.append(A)
                if isinstance(i, NonElementaryIntegral):
                    rest.append(i.function)
                continue
            part = _radical_component(field, a, radicals, g, handle_first, rewrite_complex, conds)
            if part is None:
                return None
            elementary.append(part.elementary)
            if part.rest is not None:
                rest.append(part.rest)
        result = add(*elementary)
        if not rest:
            return parameter_cases(f, x, result, _parts_of_parameters(field, radicals), handle_first,
                                   rewrite_complex, conds), _ZERO
        if result == _ZERO:
            return _ZERO, NonElementaryIntegral(f, x)
        return result, NonElementaryIntegral(add(*rest), x)
    return None


def mixed_exponential_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """An elementary antiderivative of ``f`` by
    :func:`integrate_mixed_radicals`, ``None`` when there is none or it is
    not decided (the method of
    :func:`~sympy_extras.integrals.indefinite.indefinite_integral`).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.core.function import diff
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.risch.mixed_exponential import mixed_exponential_antiderivative
    >>> x = symbols('x')
    >>> mixed_exponential_antiderivative(diff(x*sqrt(exp(x) + x)*sqrt(exp(x) - x), x), x)
    x*sqrt(-x + exp(x))*sqrt(x + exp(x))
    """
    found = integrate_mixed_radicals(f, x)
    if found is None or found[1] != _ZERO:
        return None
    return found[0]
