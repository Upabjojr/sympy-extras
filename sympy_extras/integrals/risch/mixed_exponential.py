r"""
Algebraic functions over a transcendental tower whose radicals mix `x`
with the top monomial `t` (an exponential, a logarithm or a tangent) in
more than one way: **several radicands** (`\sqrt{e^x + x}\sqrt{e^x -
x}`, `\sqrt{e^x + x} + (e^x - x)^{1/3}`, `\sqrt{x}\,\sqrt{x + e^x}`),
which no change of variable of :mod:`.algebraic` removes and which
:mod:`.radical_tower` (one radicand) does not take; and **exponentials of a
radical** whose radicand mixes `x` with an exponential `t`
(`e^{\sqrt{x + e^x}}`, :func:`integrate_exponential_of_radical`, at the
end).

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

**Exponentials of a radical.** Let `K = C(x)(t)`, `t = e^u` (`u \in
C(x)`), `L = K(y)`, `y^N = B` irreducible over `\bar C K` (the
multiplicities of `B` in `t` prime to `N`) and `\theta = e^v`, `v = r y^s`
(`r \in K`, `0 < s < N`). `v` has a pole at some place of `L` (otherwise
`y^s` would be algebraic over `C(x)`); at a normal place `Dv` then has a
pole of order at least `2`, above `t = 0` or `\infty` a pole while a
logarithmic derivative has none, so `m\,Dv` is no logarithmic derivative
of `\bar C L` and `\theta` is a monomial over `L` without new constants.
By Liouville's theorem in the form of [Risch69]_ (the exponential case,
valid over any differential field of characteristic `0`; Bronstein's
*IntegrateHyperexponentialPolynomial*, [Bronstein]_ section 5.9) the
integral of `\sum_m a_m \theta^m` (`a_m \in L`) is elementary if and
only if each `Db + m\,Dv\,b = a_m`, `m \ne 0`, has a solution `b \in L`
and `\int a_0` is elementary over `L`; the solutions give
`\sum_m b_m\theta^m`.

The **Risch differential equation in `L`** is solved in the components
`b = \sum_i b_i y^i`, `b_i \in K`: `Db_i + \frac{i}{N}\frac{DB}{B} b_i +
\varphi\,B^{[j + s \ge N]} b_j = a_i` (`j = i - s \bmod N`, `m\,Dv =
\varphi y^s`). **Other radicals** `y_k = B_k^{1/N_k}` of the integrand,
outside the exponent (`\sqrt{x}\,e^{\sqrt{x + e^x}}`, batch 40, task
B40I), independent of `y` and of each other over `\bar C K`, make `L' =
L(y_2, \ldots)` a Kummer extension of `L`: its automorphisms over `L`
commute with `D` and with the product by `Dv`, so the coefficient of
`\theta^m z_j` (`z_j = \prod_k y_k^{j_k}`) has its own equation `D(b z_j)
+ m\,Dv\,b z_j = a z_j`, that is the equation above with the twist
`Dz_j/z_j = \sum_k j_k DB_k/(N_k B_k) \in K` added to the diagonal; the
bounds below are those of `b z_j` (`\nu(z_j) = \sum_k j_k\nu(B_k)/N_k`
shifts `\nu(a)` and the orders of the `b_i`, and the ramification index
of `K(y, z_j)` is the least common multiple of those of `y` and `z_j`).
**Parameters** in `r`, `B`, `B_k` and the coefficients are constants of
`C`; the verdict is that of their generic values (as for `e^{a x^2}`), and
an elementary answer gets the cases of the zeros of the leading and
trailing coefficients in `t` of `B`, `r` and the `B_k`
(:func:`~.algebraic.parameter_cases`: `a = 0` in `e^{a\sqrt{x + e^x}}/a`).
An exponential of a radical in a denominator (`\theta` not a Laurent
monomial), radicals of two radicands in the exponents and dependent
radicals are refused (``None``). At a place `p` of `K` the automorphisms `y \mapsto \zeta y`
permute the places above it, so a lower bound `\beta` of `\nu_P(b)` (in
the units of `p`) the same at all of them holds exactly when
`\nu_p(b_i) \ge \lceil \beta - i\,\nu_p(B)/N \rceil` for every `i`
(each `b_i y^i` is a projection of `b`). The bounds, with `\nu(a) =
\min_i(\nu_p(a_i) + i\nu_p(B)/N)` and `f = m\,Dv`:

* normal `p` (`D` lowers the order of a pole by one): `\beta = \min(0,
  \nu(a) - \nu(f))` where `v` has a pole (then `f b` dominates), else
  `\min(0, \nu(a) + 1)` (then `Db` does); only the factors of the
  denominators of the data and of `B` can give `\beta < 0`;
* `t = 0` and `\infty` (`D` keeps the order of a pole): `\beta = \nu(a) -
  \nu(f)` where `v` has a pole; else `\min(0, \nu(a), -\mu/e)`, where
  `\mu > 0` is the one order at which the leading terms of `Db` and `f b`
  may cancel: `Dc/c = \pm\mu u'/e - m\,D\bar v` (`\bar v` the value of
  `v` there, `e` the ramification index) needs `e^{\pm\mu u/e - m\bar v}`
  algebraic over `C(x)`, so `\pm\mu u/e - m\bar v` constant, `\bar v =
  \zeta g` with `\bar v^{N'} = \lambda g^{N'}`, `g \in C(x)` and
  `\mu^{N'} = (\pm e m\,Dg/Du)^{N'}\lambda` a positive integer power.

The `b_i` are then `t^{e_i}\tilde N_i/Q_i` with `\tilde N_i \in C(x)[t]` of
bounded degree, and their coefficients `c \in C(x)^n` solve the linear
system `\Phi c' + \Psi c = A` of the coefficients of the powers of `t`. A
row echelon form of `[\Phi | \Psi | A]` gives the linear equations
`\Psi_2 c = A_2` (their solutions `c = c_0 + Kz` substituted into the
other rows, with fewer unknowns) or, when one unknown and one equation are
left, a Risch differential equation over `C(x)`
(:func:`~.ratsols.rational_solutions`). An inconsistent row or no rational
solution proves that there is no `b`; two or more coupled differential
equations, or a space too large for the elimination, are not decided
(``None``). Every solution is checked exactly.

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
.. [Risch69] R. H. Risch, *The problem of integration in finite terms*,
   Trans. AMS 139 (1969), 167-189 (the exponential case of the main
   theorem).
.. [Bronstein] M. Bronstein, *Symbolic Integration I*, 2nd edition,
   Springer, 2005, sections 5.9 and 6 (the hyperexponential case, the
   Risch differential equation).
.. [Stichtenoth] H. Stichtenoth, *Algebraic Function Fields and Codes*,
   2nd edition, Springer, 2009, Proposition 3.7.3 and section 3.7 (Kummer
   extensions).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from typing import Final, Iterator, Literal, Optional

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, exp
from .algebraic import parameter_cases
from .polymatrix import FieldMatrix
from .radical_tower import (_Logarithms, _Tower, _answer_expr, _back, _common_multiplicity, _component, _leading,
                            _nth_root, _power_part, _rational_in)
from .ratsols import rational_solutions
from .risch import (DifferentialExtension, NonElementaryIntegral, derivation_element, frac_in,
                    risch_integrate_separate, unique_dummy)
from .tower import RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['integrate_mixed_radicals', 'integrate_exponential_of_radical', 'mixed_exponential_antiderivative']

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
    logarithms = _Logarithms()
    written = _answer_expr(answer, tower, 1, S, logarithms)
    terms = [written] + logarithms.terms(DE)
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
    :func:`integrate_mixed_radicals` or
    :func:`integrate_exponential_of_radical`, ``None`` when there is none or
    it is not decided (a method for
    :func:`~sympy_extras.integrals.indefinite.indefinite_integral`).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.core.function import diff
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.risch.mixed_exponential import mixed_exponential_antiderivative
    >>> x = symbols('x')
    >>> mixed_exponential_antiderivative(diff(x*sqrt(exp(x) + x)*sqrt(exp(x) - x), x), x)
    x*sqrt(-x + exp(x))*sqrt(x + exp(x))
    >>> mixed_exponential_antiderivative(diff(x*exp(sqrt(x + exp(x))), x), x)
    x*exp(sqrt(x + exp(x)))
    """
    found = integrate_mixed_radicals(f, x)
    if found is None:
        found = integrate_exponential_of_radical(f, x)
    if found is None or found[1] != _ZERO:
        return None
    return found[0]


# ---------------------------------------------------------------------
# exponentials of a radical: the Risch differential equation in L = K(y)


@dataclass(frozen=True)
class _ExponentialSplit:
    """The integrand ``sum terms[(m, i, j)]*theta**m*y**i*z_j`` with ``y =
    base**(1/N)``, ``theta = exp(r*y**s)`` and ``z_j = prod_k
    others[k]**(j[k]/orders[k])``, the radicals of the integrand which are
    not in the exponent (none: ``j == ()``)."""
    base: Expr
    N: int
    s: int
    r: Expr
    others: list[Expr]
    orders: list[int]
    terms: dict[tuple[int, int, Exponents], Expr]


def _components(R: RationalFunction, Y: Dummy, N: int, B: RationalFunction) -> Optional[list[RationalFunction]]:
    """The components of ``R`` (rational in ``Y``) in the powers ``Y**i``,
    ``i < N``, modulo ``Y**N - B``."""
    P = TowerPoly.from_element(R.numerator(), Y)
    Q = TowerPoly.from_element(R.denominator(), Y)
    if P is None or Q is None:
        return None
    M = TowerPoly.monomial(Y, N) - TowerPoly.ground(B, Y)
    try:
        inverse = Q.invert(M)
    except (ValueError, ZeroDivisionError):
        return None
    reduced = (P*inverse).rem(M)
    return [reduced.nth(i) for i in range(N)]


def _order_of(base: Expr, nodes: list[Pow]) -> int:
    """The common denominator of the exponents of the powers of ``base``."""
    N = 1
    for p in nodes:
        exponent = p.exp
        if p.base == base and isinstance(exponent, Rational):
            N = N*exponent.q//gcd(N, exponent.q)
    return N


def _exponential_split(f: Expr, x: Symbol) -> Optional[_ExponentialSplit]:
    """``f`` as a Laurent polynomial in one exponential ``theta = exp(r*y**s)``
    of a radical ``y`` with coefficients in ``K(y, y_2, ..., y_k)``, the
    other radicals ``y_k`` of the integrand outside the exponent; ``None``
    when the exponentials have radicals of several radicands, no
    exponential of a radical is there, the exponentials of the radical are
    not rational multiples of one ``r*y**s`` (up to terms without the
    radical), or ``theta`` is in a denominator."""
    nodes = _radical_nodes(f, x)
    exponentials = sorted((e for e in f.atoms(Exp) if isinstance(e, Exp) and _radical_nodes(as_expr(e.args[0]), x)),
                          key=default_sort_key)
    if not exponentials:
        return None
    inner = {p.base for e in exponentials for p in _radical_nodes(as_expr(e.args[0]), x)}
    if len(inner) != 1:
        return None
    base = inner.pop()
    others = sorted({p.base for p in nodes} - {base}, key=default_sort_key)
    if _radical_nodes(base, x) or any(_radical_nodes(b, x) for b in others):
        return None
    N = _order_of(base, nodes)
    orders = [_order_of(b, nodes) for b in others]
    Y = unique_dummy('y')
    Ws = [unique_dummy('w') for _ in others]
    rule: dict[Basic, Basic] = {}
    for p in nodes:
        exponent = p.exp
        if not isinstance(exponent, Rational):
            continue
        if p.base == base:
            rule[p] = pow(Y, Integer(exponent.p*N//exponent.q))
        else:
            k = others.index(p.base)
            rule[p] = pow(Ws[k], Integer(exponent.p*orders[k]//exponent.q))
    try:
        B = RationalFunction.from_expr(base)
        Bs = [RationalFunction.from_expr(b) for b in others]
        s = 0
        reference = _rf(0)
        parts: list[tuple[Exp, RationalFunction, Fraction]] = []
        for e in exponentials:
            w = _xrep(as_expr(e.args[0]), rule)
            if not _rational_in(w, Y) or w.has(*Ws):
                return None
            found = _components(RationalFunction.from_expr(w), Y, N, B)
            if found is None:
                return None
            nonzero = [i for i in range(1, N) if not found[i].is_zero]
            if len(nonzero) != 1:
                return None
            if s == 0:
                s, reference = nonzero[0], found[nonzero[0]]
            elif nonzero[0] != s:
                return None
            ratio = (found[s]/reference).as_fraction()
            if ratio is None:
                return None
            parts.append((e, found[0], ratio))
        denominator = 1
        for _, _, ratio in parts:
            denominator = denominator*ratio.denominator//gcd(denominator, ratio.denominator)
        Theta = unique_dummy('theta')
        for e, w0, ratio in parts:
            rule[e] = mul(exp(w0.as_expr()), pow(Theta, Integer(int(ratio*denominator))))
        h = _xrep(f, rule)
        if not _rational_in(h, Y) or not _rational_in(h, Theta) or not all(_rational_in(h, W) for W in Ws) \
                or _radical_nodes(h, x):
            return None
        R = RationalFunction.from_expr(h)
        if any(b.has(Y, Theta, *Ws) for b in [B] + Bs):
            return None
        # the other radicals first, one at a time (as _split): the
        # denominator is then free of them, a monomial in theta when the
        # integrand is a Laurent polynomial in theta
        for W, Nk, Bk in zip(Ws, orders, Bs):
            P = TowerPoly.from_element(R.numerator(), W)
            Q = TowerPoly.from_element(R.denominator(), W)
            if P is None or Q is None:
                return None
            M = TowerPoly.monomial(W, Nk) - TowerPoly.ground(Bk, W)
            try:
                inverse = Q.invert(M)
            except (ValueError, ZeroDivisionError):
                return None
            R = (P*inverse).rem(M).as_element()
        # the powers of theta first (the denominator is a monomial in it),
        # then the components of each coefficient, with one inverse of the
        # common denominator modulo Y**N - B: Euclid's algorithm with theta
        # in the coefficients took most of the time
        num = TowerPoly.from_element(R.numerator(), Theta)
        den = TowerPoly.from_element(R.denominator(), Theta)
        if num is None or den is None or not den.is_monomial:
            return None
        d = den.degree()
        Q = TowerPoly.from_element(den.LC(), Y)
        if Q is None:
            return None
        M = TowerPoly.monomial(Y, N) - TowerPoly.ground(B, Y)
        try:
            inverse = Q.invert(M)
        except ValueError:
            return None
        terms: dict[tuple[int, int, Exponents], Expr] = {}
        for k, coefficient in num.terms():
            P = TowerPoly.from_element(coefficient, Y)
            if P is None:
                return None
            reduced = (P*inverse).rem(M)
            for i in range(N):
                c = reduced.nth(i)
                if c.is_zero:
                    continue
                pieces: dict[Exponents, RationalFunction] = {(): c}
                for W, Nk in zip(Ws, orders):
                    expanded: dict[Exponents, RationalFunction] = {}
                    for key, piece in pieces.items():
                        poly = TowerPoly.from_element(piece, W)
                        if poly is None or poly.degree() >= Nk:
                            return None
                        for power in range(Nk):
                            part = poly.nth(power)
                            if not part.is_zero:
                                expanded[key + (power,)] = part
                    pieces = expanded
                for key, piece in pieces.items():
                    terms[(k - d, i, key)] = piece.as_expr()
    except (UnsupportedConstant, ZeroDivisionError):
        return None
    r = reference/_rf(denominator)
    return _ExponentialSplit(base, N, s, r.as_expr(), others, orders, terms)


@dataclass(frozen=True)
class _KummerField:
    """``L = K(y)``, ``y**N = B``, ``K = C(x)(t)`` with ``t`` an exponential,
    the exponent ``v = r*y**s``, the radicands ``Bs`` (of orders
    ``orders``) of the other radicals and the components ``a[(m, j)]`` of
    the coefficient of ``theta**m*z_j``."""
    DE: DifferentialExtension
    N: int
    s: int
    B: RationalFunction
    r: RationalFunction
    Bs: list[RationalFunction]
    orders: list[int]
    a: dict[tuple[int, Exponents], list[RationalFunction]]


def _kummer_field(split: _ExponentialSplit, x: Symbol) -> Optional[_KummerField]:
    """The tower ``C(x)(t)`` of the integrand (``None`` unless it is one
    exponential over the rational functions, the radicand of the exponent
    involves it, ``Y**N - B`` is irreducible over ``Cbar*K`` and the
    radicals are independent over it)."""
    keys = list(split.terms)
    Z = [unique_dummy('z') for _ in keys]
    W = unique_dummy('w')
    V = unique_dummy('v')
    Ws = [unique_dummy('w') for _ in split.others]
    E = add(*[mul(split.terms[k], z) for k, z in zip(keys, Z)], mul(split.base, W), mul(split.r, V),
            *[mul(b, w) for b, w in zip(split.others, Ws)])
    try:
        DE = DifferentialExtension(E, x, handle_first='exp', dummy=True)
    except NotImplementedError:
        return None
    if DE.case != 'exp' or len(DE.T) != 2:
        return None
    t = DE.t
    element = DE.fa.as_element()/DE.fd.as_element()
    B = element.diff(W)
    r = element.diff(V)
    Bs = [element.diff(w) for w in Ws]
    G = {k: element.diff(z) for k, z in zip(keys, Z)}
    if any(e.has(*Z, W, V, *Ws) for e in [B, r] + Bs + list(G.values())):
        return None
    if not B.has(t) or _common_multiplicity(B, t, split.N) != 1:
        return None
    if Bs and not _independent(_Field(DE, [B] + Bs, {}), [split.N] + split.orders):
        # a product of the radicals in K: the components in the other
        # radicals are not unique
        return None
    a: dict[tuple[int, Exponents], list[RationalFunction]] = {}
    for (m, i, j), g in G.items():
        a.setdefault((m, j), [_rf(0) for _ in range(split.N)])[i] = g
    return _KummerField(DE, split.N, split.s, B, r, Bs, split.orders, a)


@dataclass(frozen=True)
class _Place:
    """A place of ``K``: a normal square-free ``q`` (a polynomial in ``x``
    and ``t``, primitive in ``t``) of a coprime basis (all its irreducible
    factors have the same orders in the elements of the problem), ``t =
    0`` or infinity."""
    kind: Literal['normal', 'zero', 'infinity']
    q: Optional[RationalFunction] = None


# The polynomials of the places are kept as elements of ZZ[x, t] (the
# numerators and denominators of RationalFunction, whose canonical form
# cancels by the multivariate gcd over ZZ): Euclid's algorithm over QQ(x)
# (TowerPoly.gcd, sqf_list) swells the coefficients and took minutes on
# norms of degree 18 in t


def _gcd(a: RationalFunction, b: RationalFunction) -> RationalFunction:
    """A gcd of the polynomials ``a`` and ``b`` (up to a constant)."""
    return a/(a/b).numerator()


def _lcm(a: RationalFunction, b: RationalFunction) -> RationalFunction:
    """A least common multiple of the polynomials ``a`` and ``b``."""
    return a*(a/b).denominator()


def _divides(q: RationalFunction, p: RationalFunction) -> Optional[RationalFunction]:
    """``p/q`` when it is a polynomial (``q`` primitive in ``t``), else
    ``None``."""
    quotient = p/q
    if quotient.denominator().free_gens():
        return None
    return quotient


def _t_order(p: RationalFunction, t: Expr) -> int:
    """The order of the polynomial ``p`` (nonzero) at ``t = 0``."""
    if t not in p.gens:
        return 0
    i = p.gens.index(t)
    return min(m[i] for m in p.numer.terms)


def _square_free_parts(p: RationalFunction, t: Expr) -> list[RationalFunction]:
    """The square-free parts of positive degree in ``t`` of the polynomial
    ``p`` prime to ``t`` (Yun's algorithm in ``t``; the factors free of
    ``t`` are dropped)."""
    parts: list[RationalFunction] = []
    dp = p.diff(t)
    if dp.is_zero:
        return parts
    c = _gcd(p, dp)
    w = p/c
    y = dp/c
    z = y - w.diff(t)
    while w.has(t):
        if z.is_zero:
            parts.append(w)
            break
        g = _gcd(w, z)
        if g.has(t):
            parts.append(g)
        w = w/g
        y = z/g
        z = y - w.diff(t)
    return parts


def _coprime_basis(support: list[RationalFunction], others: list[RationalFunction], t: Expr
                   ) -> list[RationalFunction]:
    """Pairwise coprime square-free polynomials of positive degree in ``t``,
    prime to ``t``, primitive in ``t``, whose powers give each polynomial of
    ``support`` up to a power of ``t`` and a factor free of ``t``, and each
    of whose irreducible factors has the same multiplicity in every
    polynomial of ``others`` (which add no place of their own)."""
    work: list[RationalFunction] = []
    for p in support:
        if p.has(t):
            p = p/RationalFunction.generator(t)**_t_order(p, t)
            work.extend(_square_free_parts(p, t))
    basis: list[RationalFunction] = []
    while work:
        q = work.pop()
        if not q.has(t):
            continue
        for index, b in enumerate(basis):
            g = _gcd(q, b)
            if g.has(t):
                del basis[index]
                work.extend([g, b/g, q/g])
                break
        else:
            basis.append(q)
    # primitive first: then q divides n over QQ(x) exactly when n/q is a
    # polynomial (Gauss's lemma), and the parts of q stay primitive
    basis = [_primitive(q, t) for q in basis]
    for n in others:
        if n.has(t):
            basis = [part for q in basis for part in _refined(q, n, t)]
    return basis


def _refined(q: RationalFunction, n: RationalFunction, t: Expr) -> list[RationalFunction]:
    """The square-free ``q`` (primitive in ``t``) split into factors each of
    whose irreducible factors has the same multiplicity in the polynomial
    ``n``."""
    g = _gcd(q, n)
    if not g.has(t):
        return [q]
    if g.degree(t) < q.degree(t):
        return _refined(g, n, t) + _refined(q/g, n, t)
    # q divides n
    return _refined(q, n/q, t)


def _primitive(q: RationalFunction, t: Expr) -> RationalFunction:
    """The polynomial ``q`` without its content in ``t`` (the gcd of its
    coefficients, polynomials in ``x``), so that by Gauss's lemma ``q``
    divides a polynomial over ``QQ(x)`` exactly when it divides it over
    ``ZZ``."""
    poly = TowerPoly.from_element(q, t)
    if poly is None:
        raise ValueError('%s is not a polynomial in %s' % (q, t))
    content = _rf(0)
    for c in poly.all_coeffs():
        if not c.is_zero:
            content = c if content.is_zero else _gcd(content, c)
    return q/content


def _multiplicity(p: RationalFunction, q: RationalFunction) -> int:
    k = 0
    while True:
        quotient = _divides(q, p)
        if quotient is None:
            return k
        p, k = quotient, k + 1


def _nu(F: RationalFunction, place: _Place, t: Expr) -> int:
    """The order of ``F`` (nonzero) at ``place`` (at a normal ``q``, the
    order at each of its roots)."""
    num, den = F.numerator(), F.denominator()
    if place.kind == 'zero':
        return _t_order(num, t) - _t_order(den, t)
    if place.kind == 'infinity':
        return den.degree(t) - num.degree(t)
    q = place.q
    if q is None:
        raise ValueError('a normal place needs its polynomial')
    return _multiplicity(num, q) - _multiplicity(den, q)


def _value(F: RationalFunction, place: _Place, t: Expr) -> RationalFunction:
    """The value at ``t = 0`` or infinity of ``F`` of order zero there."""
    num, den = frac_in(F, t)
    if place.kind == 'zero':
        return _leading(num, False)[1]/_leading(den, False)[1]
    return num.LC()/den.LC()


def _ceil(q: Fraction) -> int:
    return -((-q.numerator)//q.denominator)


def _integer_root(q: Fraction, n: int) -> Optional[int]:
    """The positive integer ``mu`` with ``mu**n == q``, if any."""
    if q <= 0 or q.denominator != 1:
        return None
    guess = round(float(q.numerator)**(1/n))
    for mu in (guess - 1, guess, guess + 1):
        if mu > 0 and mu**n == q.numerator:
            return mu
    return None


def _cancellation_order(V0: RationalFunction, nprime: int, e: int, m: int, sign: int,
                        DE: DifferentialExtension) -> int:
    r"""The order ``mu > 0`` of a pole of ``b`` (in the units of a place
    above ``t = 0``, ``sign = 1``, or infinity, ``sign = -1``, ramified
    with index ``e``) at which the leading terms of ``Db`` and ``m*Dv*b``
    may cancel, ``0`` when there is none; ``V0`` is the value of
    ``v**nprime`` there (nonzero, in ``k = C(x)``).

    The leading coefficients cancel when ``Dc/c = mu*kappa - m*D(vbar)``
    has a solution in the residue field (``kappa = (Dpi/pi)(P)``), that is
    when ``exp(sign*mu*u/e - m*vbar)`` is algebraic over ``C(x)``: then
    ``sign*mu*u/e - m*vbar`` is a constant (the exponential of a
    nonconstant algebraic function is transcendental), ``vbar`` is in
    ``Cbar(x)`` and ``mu = sign*e*m*D(vbar)/D(u)``. With ``vbar = zeta*g``,
    ``V0 = lam*g**nprime`` (``lam`` constant) and ``kappa0 = Dg/Du`` a
    constant, ``mu**nprime = (sign*e*m*kappa0)**nprime*lam`` (any of the
    ``nprime``-th roots of ``lam`` may be the one of the place)."""
    x = DE.T[0]
    g = _power_part(V0, nprime, [x])
    if g is None:
        # vbar is not in Cbar(x): no cancellation
        return 0
    lam = V0/g**nprime
    eta = DE.d.nth(1)
    kappa0 = g.diff(x)/eta
    if not kappa0.diff(x).is_zero:
        return 0
    q = ((kappa0*_rf(sign*e*m))**nprime*lam).as_fraction()
    if q is None:
        return 0
    mu = _integer_root(q, nprime)
    return 0 if mu is None else mu


@dataclass(frozen=True)
class _Outcome:
    """The answer of a Risch differential equation: ``decided`` (else not
    decided) and its ``solution`` (``None``: proved to have none)."""
    decided: bool
    solution: Optional[list[RationalFunction]] = None


_UNDECIDED: Final[_Outcome] = _Outcome(False)
_NO_SOLUTION: Final[_Outcome] = _Outcome(True)

#: the most unknowns (coefficients in ``C(x)``) of the bounded space, and
#: the most unknowns times one more than the degree in ``x`` and the
#: parameters (the sum of the degrees in each) of the entries of the
#: linear system: the elimination over ``QQ(x)`` fills in (25
#: unknowns of degree 10 took minutes, 13 of degree 6 a fifth of a second)
_MAX_UNKNOWNS: Final[int] = 20
_MAX_WEIGHT: Final[int] = 140


def _twist_order(field: _KummerField, j: Exponents, place: _Place, t: Expr) -> Fraction:
    """The order at ``place`` (in the units of ``K``) of ``z_j = prod_k
    y_k**j[k]``, the product of the other radicals."""
    total = Fraction(0)
    for jk, Bk, Nk in zip(j, field.Bs, field.orders):
        if jk:
            total += Fraction(jk*_nu(Bk, place, t), Nk)
    return total


def _bounds(field: _KummerField, a: list[RationalFunction], phi: RationalFunction, m: int, j: Exponents
            ) -> Optional[tuple[list[_Place], dict[int, Fraction]]]:
    """The places where a solution may have poles and a lower bound
    ``beta`` of the order of ``b*z_j`` there (in the units of ``K``: at
    every place ``P`` above, ``nu_P(b*z_j)/e_P >= beta``), by the module
    docstring; ``None`` when ``theta`` is not a monomial over ``L`` (``v``
    has no pole)."""
    DE, N, s, B, r = field.DE, field.N, field.s, field.B, field.r
    t = DE.t
    # a pole of b (beta < 0) needs nu(a) < 0 or a pole of v, f: the
    # denominators of the data and the radicands; their numerators only
    # split the places
    nonzero = [ai for ai in a if not ai.is_zero]
    support = [ai.denominator() for ai in nonzero] + [phi.denominator(), r.denominator(), B.numerator(),
                                                       B.denominator()]
    for jk, Bk in zip(j, field.Bs):
        if jk:
            support.extend([Bk.numerator(), Bk.denominator()])
    others = [ai.numerator() for ai in nonzero] + [phi.numerator(), r.numerator()]
    places = [_Place('normal', q) for q in _coprime_basis(support, others, t)] + [_Place('zero'), _Place('infinity')]
    betas: dict[int, Fraction] = {}
    pole = False
    nprime = N//gcd(N, s)
    V = r**nprime*B**(s*nprime//N)
    for index, place in enumerate(places):
        mB = _nu(B, place, t)
        nu_z = _twist_order(field, j, place, t)
        nu_a = min(Fraction(_nu(ai, place, t)) + Fraction(i*mB, N) for i, ai in enumerate(a) if not ai.is_zero) \
            + nu_z
        nu_v = Fraction(_nu(r, place, t)) + Fraction(s*mB, N)
        nu_f = Fraction(_nu(phi, place, t)) + Fraction(s*mB, N)
        pole = pole or nu_v < 0
        if place.kind == 'normal':
            # D lowers the order of a pole by one exactly (in the units
            # of K); Dv has a pole of order one less than one where v is
            # regular, of one more than v where v has one
            if nu_v < 0:
                if nu_f != nu_v - 1:
                    return None
                betas[index] = min(Fraction(0), nu_a - nu_f)
            else:
                betas[index] = min(Fraction(0), nu_a + 1)
            continue
        # above t = 0 and infinity D keeps the order of a pole; Dv has
        # the order of v where v has a pole
        if nu_v < 0:
            if nu_f != nu_v:
                return None
            betas[index] = nu_a - nu_f
            continue
        # the ramification index of the places of K(y, z_j) above
        e = N//gcd(N, mB)
        e = e*nu_z.denominator//gcd(e, nu_z.denominator)
        mu = 0
        if nu_v == 0:
            mu = _cancellation_order(_value(V, place, t), nprime, e, m, 1 if place.kind == 'zero' else -1, DE)
        betas[index] = min(Fraction(0), nu_a, Fraction(-mu, e))
    if not pole:
        return None
    return places, betas


def _solve_system(Phi: list[list[RationalFunction]], Psi: list[list[RationalFunction]], A: list[RationalFunction],
                  x: Symbol) -> _Outcome:
    r"""The solution ``c`` in ``C(x)**n`` of ``Phi*c' + Psi*c = A`` (``n``
    the number of columns), by elimination: the rows of a row echelon form
    of ``[Phi | Psi | A]`` without a pivot in ``Phi`` are linear equations
    ``Psi_2*c = A_2``, whose solutions ``c = c0 + K*z`` turn the other rows
    into a system for ``z`` with fewer unknowns; one unknown left with one
    differential equation is a Risch differential equation over ``C(x)``
    (:func:`~.ratsols.rational_solutions`). Not decided when two unknowns
    or more remain with as many differential equations."""
    n = len(Phi[0]) if Phi else 0
    c0 = [_rf(0) for _ in range(n)]
    K = [[_rf(1) if i == j else _rf(0) for j in range(n)] for i in range(n)]
    for _ in range(2*n + 2):
        nz = len(K[0]) if K else 0
        if nz == 0 or not Phi:
            consistent = all(a.is_zero for a in A)
            return _Outcome(True, c0) if consistent else _NO_SOLUTION
        rows = [p + q + [a] for p, q, a in zip(Phi, Psi, A)]
        reduced, pivots = FieldMatrix.from_rows(rows, 2*nz + 1).rref()
        if 2*nz in pivots:
            return _NO_SOLUTION
        differential = [k for k, c in enumerate(pivots) if c < nz]
        algebraic = [k for k, c in enumerate(pivots) if c >= nz]
        Phi_d = [[reduced[k, j] for j in range(nz)] for k in differential]
        Psi_d = [[reduced[k, nz + j] for j in range(nz)] for k in differential]
        A_d = [reduced[k, 2*nz] for k in differential]
        if not algebraic:
            if not differential:
                # every row is zero: z = 0
                return _Outcome(True, c0)
            if len(differential) == 1 and nz == 1:
                p, q, rhs = Phi_d[0][0], Psi_d[0][0], A_d[0]
                for c, y in rational_solutions([([q/p, _rf(1)], [rhs/p])], 1, x):
                    if not c[0].is_zero:
                        z = y/c[0]
                        return _Outcome(True, [c0[i] + K[i][0]*z for i in range(n)])
                return _NO_SOLUTION
            return _UNDECIDED
        # the linear equations: z = z0 + K2*w
        Psi_a = [[reduced[k, nz + j] for j in range(nz)] for k in algebraic]
        A_a = [reduced[k, 2*nz] for k in algebraic]
        z0 = [_rf(0) for _ in range(nz)]
        for k, row in enumerate(Psi_a):
            pivot = pivots[algebraic[k]] - nz
            z0[pivot] = A_a[k]/row[pivot]
        kernel = FieldMatrix.from_rows(Psi_a, nz).nullspace()
        K2 = [[v[i, 0] for v in kernel] for i in range(nz)]
        nw = len(kernel)
        dz0 = [z.diff(x) for z in z0]
        dK2 = [[e.diff(x) for e in row] for row in K2]
        Phi_new = [[sum((Phi_d[k][i]*K2[i][j] for i in range(nz)), _rf(0)) for j in range(nw)]
                   for k in range(len(differential))]
        Psi_new = [[sum((Phi_d[k][i]*dK2[i][j] + Psi_d[k][i]*K2[i][j] for i in range(nz)), _rf(0))
                    for j in range(nw)] for k in range(len(differential))]
        A_new = [A_d[k] - sum((Phi_d[k][i]*dz0[i] + Psi_d[k][i]*z0[i] for i in range(nz)), _rf(0))
                 for k in range(len(differential))]
        c0 = [c0[i] + sum((K[i][j]*z0[j] for j in range(nz)), _rf(0)) for i in range(n)]
        K = [[sum((K[i][l]*K2[l][j] for l in range(nz)), _rf(0)) for j in range(nw)] for i in range(n)]
        Phi, Psi, A = Phi_new, Psi_new, A_new
        if nw == 0:
            consistent = all(a.is_zero for a in A)
            return _Outcome(True, c0) if consistent else _NO_SOLUTION
    return _UNDECIDED


def _rde_in_kummer(field: _KummerField, m: int, j: Exponents) -> _Outcome:
    r"""The solution ``b`` in ``L`` (its components) of ``D(b*z_j) +
    m*Dv*b*z_j = a*z_j``, that is ``Db + (Dz_j/z_j)*b + m*Dv*b = a`` (``a``
    the coefficient of ``theta**m*z_j``; ``Dz_j/z_j = sum_k
    j_k*DB_k/(N_k*B_k)``), by the bounds of :func:`_bounds` on ``b*z_j``
    and :func:`_solve_system`; every solution is checked."""
    DE, N, s, B, r = field.DE, field.N, field.s, field.B, field.r
    t, x = DE.t, DE.T[0]
    a = field.a[(m, j)]
    DB = derivation_element(B, DE)
    twist = _rf(0)
    for jk, Bk, Nk in zip(j, field.Bs, field.orders):
        if jk:
            twist = twist + _rf(jk)*derivation_element(Bk, DE)/(Bk*_rf(Nk))
    phi = _rf(m)*(derivation_element(r, DE) + _rf(s)*DB*r/(B*_rf(N)))
    if phi.is_zero:
        return _UNDECIDED
    found = _bounds(field, a, phi, m, j)
    if found is None:
        return _UNDECIDED
    places, betas = found
    mB = {index: _nu(B, place, t) for index, place in enumerate(places)}
    nu_z = {index: _twist_order(field, j, place, t) for index, place in enumerate(places)}
    unknowns: list[tuple[int, RationalFunction]] = []
    for i in range(N):
        orders = {index: _ceil(beta - Fraction(i*mB[index], N) - nu_z[index]) for index, beta in betas.items()}
        denominator = _rf(1)
        low = 0
        top = 0
        for index, place in enumerate(places):
            if place.kind == 'normal' and place.q is not None and orders[index] < 0:
                denominator = denominator*place.q**(-orders[index])
            elif place.kind == 'zero':
                low = orders[index]
            elif place.kind == 'infinity':
                top = orders[index]
        delta = max(denominator.degree(t), 0) - low - top
        for k in range(delta + 1):
            unknowns.append((i, RationalFunction.generator(t)**(low + k)/denominator))
    if len(unknowns) > _MAX_UNKNOWNS:
        return _UNDECIDED
    U = len(unknowns)
    P = [[_rf(0) for _ in range(U)] for _ in range(N)]
    Q = [[_rf(0) for _ in range(U)] for _ in range(N)]
    for u, (i, element) in enumerate(unknowns):
        P[i][u] = element
        Q[i][u] = Q[i][u] + derivation_element(element, DE) + (_rf(i)*DB/(B*_rf(N)) + twist)*element
        target = (i + s) % N
        Q[target][u] = Q[target][u] + phi*element*(B if i + s >= N else _rf(1))
    Phi: list[list[RationalFunction]] = []
    Psi: list[list[RationalFunction]] = []
    A: list[RationalFunction] = []
    for i in range(N):
        entries = P[i] + Q[i] + [a[i]]
        common = _rf(1)
        for e in entries:
            if not e.is_zero:
                common = _lcm(common, e.denominator())
        polys: list[TowerPoly] = []
        for e in entries:
            if e.is_zero:
                polys.append(TowerPoly.zero(t))
                continue
            cleared = TowerPoly.from_element(e*common, t)
            if cleared is None:
                raise ValueError('the common denominator does not clear %s' % e)
            polys.append(cleared)
        top = max((p.degree() for p in polys if not p.is_zero), default=-1)
        for k in range(top + 1):
            Phi.append([p.nth(k) for p in polys[:U]])
            Psi.append([p.nth(k) for p in polys[U:2*U]])
            A.append(polys[2*U].nth(k))
    if U == 0:
        return _NO_SOLUTION
    # the degrees in the parameters count as those in x: the gcds of the
    # elimination over QQ(x, a) are multivariate (a cube root with a**2 in
    # its radicand took minutes)
    degree = max((sum(max(e.degree(g), e.denominator().degree(g)) for g in e.free_gens())
                  for row in Phi + Psi for e in row if not e.is_zero), default=0)
    if U*(degree + 1) > _MAX_WEIGHT:
        return _UNDECIDED
    outcome = _solve_system(Phi, Psi, A, x)
    if not outcome.decided or outcome.solution is None:
        return outcome
    b = [_rf(0) for _ in range(N)]
    for c, (i, element) in zip(outcome.solution, unknowns):
        b[i] = b[i] + c*element
    for i in range(N):
        previous = (i - s) % N
        residual = derivation_element(b[i], DE) + (_rf(i)*DB/(B*_rf(N)) + twist)*b[i] \
            + phi*b[previous]*(B if previous + s >= N else _rf(1)) - a[i]
        if not residual.is_zero:
            raise NotImplementedError('the Risch differential equation over the radical returned a wrong solution')
    return _Outcome(True, b)


def integrate_exponential_of_radical(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, a Laurent polynomial in one exponential
    ``theta = exp(v)`` of a radical ``v = r*y**s`` (``y**N = B``, ``r``
    and ``B`` rational in ``x`` and one exponential ``t = exp(u)``, ``B``
    involving ``t``), with coefficients rational in ``x``, ``t`` and
    ``y`` (``exp(sqrt(x + exp(x)))``), as
    :func:`~.risch.risch_integrate_separate` returns it: ``(ans, i)`` with
    ``i`` a :class:`~.risch.NonElementaryIntegral` (proved) or ``0``;
    ``None`` when ``f`` is not of this kind or the integral is not decided
    (see the module docstring).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.core.function import diff
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.risch.mixed_exponential import integrate_exponential_of_radical
    >>> x = symbols('x')
    >>> integrate_exponential_of_radical(exp(sqrt(x + exp(x))), x)
    (0, Integral(exp(sqrt(x + exp(x))), x))
    """
    split = _exponential_split(f, x)
    if split is None:
        return None
    try:
        return _integrate_exponential(f, x, split)
    except (NotImplementedError, ValueError, ZeroDivisionError):
        return None


def _other_product(j: Exponents, split: _ExponentialSplit) -> Expr:
    """``z_j`` written with the principal radicals of the integrand."""
    return mul(*[pow(b, Rational(jk, Nk)) for jk, b, Nk in zip(j, split.others, split.orders) if jk])


def _exponential_parts(field: _KummerField) -> list[Expr]:
    """The leading and trailing coefficients in ``t`` of the radicands and
    of ``r``, whose zeros in the parameters change the structure of the
    field or of the exponent (:func:`.algebraic.parameter_cases`)."""
    DE = field.DE
    parts: list[Expr] = []
    for element in [field.B, field.r] + field.Bs:
        for p in frac_in(element, DE.t):
            parts.append(_back(p.LC(), DE))
            parts.append(_back(_leading(p, False)[1], DE))
    return parts


def _integrate_exponential(f: Expr, x: Symbol, split: _ExponentialSplit) -> Optional[tuple[Expr, Expr]]:
    field = _kummer_field(split, x)
    if field is None:
        return None
    DE, N = field.DE, field.N
    y = pow(split.base, Rational(1, N))
    v = mul(split.r, pow(split.base, Rational(split.s, N)))

    def written(m: int, j: Exponents) -> Expr:
        return mul(add(*[mul(split.terms[(m, i, j)], pow(y, Integer(i))) for i in range(N) if (m, i, j) in split.terms]),
                   _other_product(j, split))

    elementary: list[Expr] = []
    rest: list[Expr] = []
    for m, j in sorted(field.a):
        if m == 0:
            continue
        outcome = _rde_in_kummer(field, m, j)
        if not outcome.decided:
            return None
        if outcome.solution is None:
            # Liouville's theorem for the hyperexponential monomial theta
            # over L (Bronstein, section 5.9, the theorem behind
            # IntegrateHyperexponentialPolynomial): the coefficient of
            # theta**m needs a solution of the Risch equation in L, whose
            # components in the other radicals z_j (the automorphisms of L
            # over K(y) commute with D and with the product by Dv) are the
            # solutions of the equations of each z_j
            rest.append(mul(written(m, j), exp(mul(Integer(m), v))))
            continue
        b = add(*[mul(_back(bi, DE), pow(y, Integer(i))) for i, bi in enumerate(outcome.solution) if not bi.is_zero])
        elementary.append(mul(b, _other_product(j, split), exp(mul(Integer(m), v))))
    constant_terms = [j for m, j in field.a if m == 0]
    if constant_terms:
        g = add(*[written(0, j) for j in constant_terms])
        A, i = risch_integrate_separate(g, x)
        elementary.append(A)
        if isinstance(i, NonElementaryIntegral):
            rest.append(i.function)
    result = add(*elementary)
    if not rest:
        return parameter_cases(f, x, result, _exponential_parts(field)), _ZERO
    if result == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return result, NonElementaryIntegral(add(*rest), x)
