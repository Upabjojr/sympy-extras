r"""
Radicals over a transcendental tower: the integrands rational in `x`, in the
exponentials, logarithms, tangents and arc-tangents of the Risch algorithm
and in one radical `y = B^{1/N}` whose radicand `B` depends on the top
generator `t` of the tower (`\sqrt{x + e^x}`, `(x + e^x)^{1/3}`,
`\sqrt{x + \log x}`, `\sqrt{x e^x}`), which no change of variable of
:mod:`.algebraic` makes transcendental.

**The setting.** `K = k(t)` is the transcendental tower of
:class:`~.risch.DifferentialExtension` (constant field `C`), `t` a
primitive, hyperexponential or hypertangent monomial over `k`, and `L =
K(y)`. With `B = b_n/b_d` (`b_n, b_d \in k[t]`) the element `\tilde y = y
b_d` satisfies `\tilde y^N = f := b_n b_d^{N-1} \in k[t]`; the multiplicities
of the square-free factors of `f` in `k[t]` (the special ones included) must
have no common divisor with `N`. Then `Y^N - f` is irreducible over `\bar
C K` and the constant field of `\bar C L` is `\bar C` (an intermediate field
`\bar C k''(t)` would be `K(\tilde y^d)` with `\tilde y^d \in \bar k''(t)`,
and `N/d` would divide every multiplicity). The automorphism `\sigma:
\tilde y \mapsto \zeta \tilde y` (`\zeta` a primitive `N`-th root of unity)
commutes with `D`.

**Components.** The integrand is `g = \sum_{j<N} g_j \tilde y^j` with `g_j
\in K` (reduction modulo `Y^N - B`). The projections `\pi_j = \frac1N
\sum_k \zeta^{-jk} \sigma^k` commute with `D` and send a logarithmic
derivative `c\,Dv/v` to a sum of logarithmic derivatives with constant
coefficients, so **`g` has an elementary integral if and only if every
component `g_j \tilde y^j` has one** [Risch]_, [Bronstein90]_. The component
`j = 0` lies in `K` and goes to the transcendental Risch algorithm (an
integral elementary over `L` is elementary over `K`: take traces). For `j >
0` write `d = \gcd(j, N)`, `N' = N/d`, `w = \tilde y^d` (`w^{N'} = f`, `L_j =
K(w)` the field of the component, by Liouville's theorem over `L_j` the only
field which matters) and `\tilde y^j = w^{j'}`, `j' = j/d`.

**The part without logarithms** is `h w^{j'}` with `D(h w^{j'}) = (Dh +
\frac{j}{N}\frac{Df}{f} h) w^{j'}`: the Risch differential equation `Dh +
\frac{j}{N}\frac{Df}{f} h = g_j` in `K`, solved by :func:`.rde.rischDE`.
Every solution is checked exactly in the tower.

**Proving that there is no elementary integral** when the equation has no
solution in `K`. Let `g_j w^{j'} = D v_0 + \sum_i c_i Dv_i/v_i` (Liouville's
theorem, `v_i \in \bar C L_j`, the `c_i` linearly independent over `\mathbb
Q`).

1. *Residues at the normal places.* At a place `P` of `L_j` above a normal
   irreducible `p \in k[t]` with ramification index `e`, there is a
   `\bar C`-linear residue map with `\operatorname{res}_P(Dv) = 0` and
   `\operatorname{res}_P(Dv/v) = \nu_P(v)/e` (`D` is transversal at a normal
   place: `\nu_P(Dv) = \nu_P(v) - e` when `\nu_P(v) \neq 0`; Bronstein,
   *Symbolic Integration I*, section 4.4 for `e = 1`, [Bronstein90]_ in
   general). At a ramified place `\sigma` fixes `P` and multiplies the
   component by `\zeta^{j}`, a root of unity other than 1, so its residue
   there is zero. At the unramified places the residues are those of the
   reduced form: a twisted Hermite reduction for the operator `h \mapsto Dh +
   (Dz/z) h` (`z = w^{j'}/b` integral, `b \in k[t]`) leaves `A/V`, `V`
   square-free and normal, and the residue at a place above a root `\theta`
   of `V` is `(A/DV)(\theta)\,z(P)` with `z(P)^{N'} = (z^{N'})(\theta)`.
   Residues of an elementary integral are constants (Liouville's theorem):
   **a residue which is not a constant proves the integral nonelementary**.
   Nonzero constant residues need functions with these divisors: the
   residues above a root `\theta` of `V` are `\zeta^i r` at the `N'` places
   (`z(P) = \zeta^i \beta(\theta)`), so they are a multiple of the
   `\zeta`-eigencomponent of the places above `\theta`. For each rational
   value `\rho` of `r^{N'}`, with `V_\rho = \gcd(V, R - \rho)`, `r` an
   `N'`-th root of `\rho` in the field (a rational, or a Gaussian square
   root `\sqrt{a + bi}` when `|a + bi|` is rational) and `\beta = r DV/A
   \bmod V_\rho`, a polynomial `p \equiv \zeta^k \beta \bmod V_\rho` (the
   same `k` at every root) with `p^{N'} - z^{N'} = V_\rho^m Q`, `m > 0`, `Q`
   prime to `V_\rho` and a unit at the normal places, gives `u_\rho = z - p`
   (for `j' = 1`; `w - p` with the value `(b\beta)^a f^{-e}` of `w`, `a j' -
   e N' = 1`, otherwise), which vanishes at one place above each root of
   `V_\rho` only (among the normal ones): its divisor there spans the
   eigencomponent. The `p` are searched among `\beta`, its Hensel lifts
   (`p^{N'} \equiv z^{N'} \bmod V_\rho^i`) and the truncations of the
   expansions of `z` at infinity and at `t = 0` (a search for a principal
   divisor `m D_\rho` plus places of `S`); when none is found, or a value
   `\rho` is irrational, the integral is refused. After the logarithms of
   the `u_\rho`, the residues are zero: every remaining `v_i` has order zero
   at every normal place, an `S`-unit, `S` the places above the special
   polynomials and above infinity.
2. *The logarithmic part.* The group `U` of `S`-units modulo `\bar C^*`
   embeds `\sigma`-equivariantly into the divisors supported on `S`, and the
   component of the logarithmic part lies in the image of the
   `\zeta^{j'}`-eigenspace of `U \otimes \bar C`. On an orbit of `s` places
   of `S` the permutation action of `\sigma` has the `s`-th roots of unity
   as eigenvalues, so the primitive `N'`-th roots only occur on free orbits:
   `N'` places permuted cyclically, that is a place of `S` that splits
   completely in `L_j` (unramified, `f/p^\mu` an `N'`-th power at it).
   **If no place of `S` splits completely, the logarithmic part of the
   component is zero**, and the Risch differential equation without
   solution proves the integral nonelementary. Each free orbit adds one
   dimension to the eigenspace. **`\pi_{j'}(Du/u)` depends only on the
   `\zeta^{j'}`-eigencomponent of the divisor of the `S`-unit `u`** (for
   any `N'`: write `u = \prod_i u_i^{q_i}` over a `\mathbb Q`-basis of the
   constants in the exponents of a basis of the `S`-units; the components
   `\pi_{j'}` of `Du_i/u_i` for the `u_i` with zero eigencomponent are the
   logarithmic derivatives of products of `\sigma`-conjugates which are
   constants). The places of `S` are those above infinity, above `t = 0`
   for an exponential and above `t = \pm i` for a tangent; at a place of a
   free orbit `w` has an expansion `\gamma s^e + \dots` (`s` a local
   parameter), the truncations `p` of the `N'` expansions which make `f -
   p^{N'}` a unit outside `S` give `S`-units `u = w - p`, and the
   eigencomponent of `u` on an orbit is `(v - N' e)\zeta^{-j' k_0}` when
   `p` begins with `\zeta^{k_0} \gamma s^e` (`v` the order of the norm `p^{N'}
   - f`) and zero otherwise. When the matrix of these components has the
   rank of the number of free orbits (exact elimination over the
   constants), a basis of the units spans the eigenspace, the logarithmic
   part is `\sum c_u \pi_{j'}(Du/u)` over them and the `u_\rho`, and the
   parametric Risch differential equation `Dh + \frac{j}{N}\frac{Df}{f} h +
   \sum c_u q_u = g_j` (`q_u w^{j'} = \pi_{j'}(Du/u)`,
   :func:`.prde.param_rischDE`) decides the component: no solution, a
   nonelementary integral; a solution, the antiderivative `h w^{j'} +
   \sum_u \frac{c_u}{N'} \sum_k \zeta^{-j' k} \log(\zeta^k w - p_u)`, for
   `N' = 2` written `\frac{c_u}{2}\log\frac{w - p_u}{w + p_u}`, with `I c_u
   \operatorname{atan}(w/r)` for `p_u = I r`. The roots of unity `\zeta`
   of order `N' = 2, 3, 4, 6` are in `\mathbb Q(i, \sqrt 3)`; the others
   are refused when logarithms are needed. When the rank is smaller (or
   the roots at an orbit are not in the field), the units found are still
   tried: a solution of the parametric equation gives an antiderivative
   (checked exactly), no solution decides nothing and is refused.

**Reducible radicands.** When the multiplicities of the square-free factors
of `f` have a common divisor `g > 1` (`\sqrt{\log(x)^2}`), `B = c Q^g` with
`Q \in K` and `s = B^{1/N}/Q^{g/N}` satisfies `s^N = c` wherever
`B^{1/N}` is analytic: `s` is a locally constant function (constant on
every region of the plane where the principal branch is analytic). The
integrand is `\sum_j s^j G_j Q^{jg/N}` with radicals of the index `N/g`,
each part is integrated by this module (or by the transcendental algorithm
when `g = N`) and the answer is `\sum_j s^j A_j`. On each region it is an
antiderivative; **a part proved nonelementary proves the whole integral
nonelementary on at least one branch** (the values of `s` run over all the
`N`-th roots of `c` on the branches `y^{N/g} = \zeta^{k} Q`, and the
Vandermonde matrix of the `\zeta^{kj}` is invertible), which is the
meaning of the verdict for such an integrand. When `g = N` and the content
`R \in k` is no `N`-th power (`\sqrt{x \log(x)^2}`), `s = B^{1/N}/(Q
R^{1/N})` and the parts carry the radical `R^{1/N}` of the field below
`t`, removed by :mod:`.algebraic`.

Everything else is refused (``None``): radicands not involving the top
generator of the tower (an algebraic base below a transcendental monomial),
several radicands, radicals inside exponentials and logarithms, monomials
other than primitive, hyperexponential and hypertangent ones, logarithms
when `N' \notin \{2, 3, 4, 6\}`, irrational `N'`-th powers of residues,
residue units or free orbits whose units are not found (a divisor of
infinite order on a curve of positive genus over `K`: the place at
infinity of `y^2 = t^4 + \dots` splits, but no `w - p` has a nonzero
eigencomponent there), roots of leading coefficients outside the field of
the tower (`\sqrt[3]{2}` at `t = 0` of `(e^x - 2)^{1/3}`).

**Isolated values of the parameters.** With parameters in the radicand
the answer holds for their generic values; when ``conds='piecewise'``, the
zeros of the leading (and, for an exponential, the trailing) coefficient
of `f` in `t` where the generic answer is undefined get their own case
(:func:`.algebraic.parameter_cases`): ``Piecewise((sqrt(b)*x, Eq(a, 0)),
(..., True))`` for `\sqrt{a e^x + b}`.

The answers are written with the radicals of the integrand: `\tilde y^j =
b_d^j B^{j/N}` with the principal power `B^{j/N} = (B^{1/N})^j`, so that
`D` of the answer is the integrand wherever `B^{1/N}` is analytic.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, log, sqrt
>>> from sympy_extras.integrals.risch.radical_tower import integrate_radical_tower
>>> x = symbols('x')
>>> integrate_radical_tower((1 + exp(x))/sqrt(x + exp(x)), x)
(2*sqrt(x + exp(x)), 0)
>>> integrate_radical_tower(sqrt(x + exp(x)), x)
(0, Integral(sqrt(x + exp(x)), x))

References
==========

.. [Risch] R. H. Risch, *The solution of the problem of integration in
   finite terms*, Bull. AMS 76 (1970), 605-608 (the decomposition of the
   integrand by the Galois action on a radical).
.. [Bronstein90] M. Bronstein, *Integration of elementary functions*, J.
   Symbolic Computation 9 (1990), 117-173 (residues at the normal places of
   an algebraic extension of a monomial extension).
.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005, sections 3.5 (special and
   normal polynomials), 4.4 (residues), 5.1 (Liouville's theorem), 6 and 7
   (the Risch differential equation and its parametric form).
.. [Stichtenoth] H. Stichtenoth, *Algebraic Function Fields and Codes*,
   2nd edition, Springer, 2009, Proposition 3.7.3 (the places of a Kummer
   extension: ramification and splitting).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, isqrt
from typing import Final, Iterator, Literal, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions.elementary.trigonometric import atan
from .algebraic import parameter_cases
from .prde import param_rischDE
from .rde import _rational_roots, rischDE
from .risch import (DifferentialExtension, NonElementaryIntegral, NonElementaryIntegralException, derivation,
                    derivation_element, frac_in, risch_integrate_separate, splitfactor, unique_dummy)
from .tower import RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['integrate_radical_tower']

_ZERO: Final[Expr] = Integer(0)
#: the most steps of the twisted Hermite reduction (each lowers a multiplicity)
_MAX_STEPS: Final[int] = 64

Residues = Literal['zero', 'constant', 'nonconstant']


def _xrep(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    return as_expr(e._xreplace_evaluated(rule))


def _subs(e: Expr, pairs: Sequence[tuple[Expr, Expr]]) -> Expr:
    if not pairs:
        return e
    return e.subs([(a, b) for a, b in pairs])


def _rf(n: int) -> RationalFunction:
    return RationalFunction.from_int(n)


# ---------------------------------------------------------------------
# the components of the integrand


@dataclass(frozen=True)
class _Split:
    """The integrand ``sum_j components[j]*base**(j/N)``."""
    base: Expr
    N: int
    components: list[Expr]


def _rational_in(e: Expr, Y: Symbol) -> bool:
    """Whether ``e`` is built from ``Y`` by sums, products and integer
    powers only (``Y`` not inside a function)."""
    if not e.has(Y) or e == Y:
        return True
    if isinstance(e, (Add, Mul)):
        return all(_rational_in(as_expr(a), Y) for a in e.args)
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        return _rational_in(e.base, Y)
    return False


def _split(f: Expr, x: Symbol) -> Optional[_Split]:
    """The components of ``f`` in the powers of its only radical, ``None``
    when ``f`` has no radical or several radicands, a radical inside a
    function or inside the radicand, or the reduction fails."""
    nodes: list[Pow] = []
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer) \
                and node.base.has(x):
            nodes.append(node)
    bases = {p.base for p in nodes}
    if len(bases) != 1:
        return None
    base = bases.pop()
    if any(isinstance(p, Pow) and isinstance(p.exp, Rational) and not isinstance(p.exp, Integer)
           for p in base.atoms(Pow)):
        return None
    N = 1
    for p in nodes:
        exponent = p.exp
        if isinstance(exponent, Rational):
            N = N*exponent.q//gcd(N, exponent.q)
    Y = unique_dummy('y')
    rule: dict[Basic, Basic] = {}
    for p in nodes:
        exponent = p.exp
        if isinstance(exponent, Rational):
            rule[p] = pow(Y, Integer(exponent.p*N//exponent.q))
    h = _xrep(f, rule)
    if not _rational_in(h, Y) or any(isinstance(p, Pow) and isinstance(p.exp, Rational)
                                     and not isinstance(p.exp, Integer) and p.base.has(x) for p in h.atoms(Pow)):
        return None
    try:
        R = RationalFunction.from_expr(h)
        B = RationalFunction.from_expr(base)
    except (UnsupportedConstant, ZeroDivisionError):
        return None
    P = TowerPoly.from_element(R.numerator(), Y)
    Q = TowerPoly.from_element(R.denominator(), Y)
    if P is None or Q is None or B.has(Y):
        return None
    M = TowerPoly.monomial(Y, N) - TowerPoly.ground(B, Y)
    try:
        inverse = Q.invert(M)
    except (ValueError, ZeroDivisionError):
        return None
    reduced = (P*inverse).rem(M)
    return _Split(base, N, [reduced.nth(j).as_expr() for j in range(N)])


# ---------------------------------------------------------------------
# the tower


@dataclass(frozen=True)
class _Tower:
    """The tower of the integrand: ``ft = ytilde**N`` in ``k[t]`` with
    ``ytilde = y*bd`` and the components ``G[j]`` of ``ytilde**j``."""
    DE: DifferentialExtension
    N: int
    ft: TowerPoly
    bd: TowerPoly
    G: list[RationalFunction]


@dataclass(frozen=True)
class _Field:
    """The radicand ``B`` and the components ``G`` of the integrand in a
    tower ``DE`` whose top generator ``B`` involves."""
    DE: DifferentialExtension
    B: RationalFunction
    G: list[RationalFunction]


def _fields(split: _Split, x: Symbol, handle_first: str, rewrite_complex: Optional[bool]) -> Iterator[_Field]:
    """The towers of the components and the radicand, in the orders of
    ``handle_first`` (none when the radicand does not involve the top
    generator, or that is not a primitive, hyperexponential or
    hypertangent monomial)."""
    N = split.N
    Z = [unique_dummy('z') for _ in range(N)]
    W = unique_dummy('w')
    E = add(*[mul(g, z) for g, z in zip(split.components, Z)], mul(split.base, W))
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
        B = element.diff(W)
        if not B.has(t) or B.has(*Z) or B.has(W):
            continue
        G = [element.diff(z) for z in Z]
        if any(g.has(*Z) or g.has(W) for g in G):
            continue
        yield _Field(DE, B, G)


def _common_multiplicity(B: RationalFunction, t: Expr, N: int) -> int:
    """The gcd of ``N`` and the multiplicities of the factors of the
    numerator and the denominator of ``B`` in ``t`` (those of ``b_n
    b_d^{N-1}``, since ``N - 1`` is prime to ``N``)."""
    common = N
    for part in frac_in(B, t):
        _, factors = part.sqf_list()
        for p, m in factors:
            if p.degree() > 0:
                common = gcd(common, m)
    return common


def _tower(split: _Split, x: Symbol, handle_first: str, rewrite_complex: Optional[bool]) -> Optional[_Tower]:
    """The tower of the components and the radicand (``None`` when the
    radicand does not involve its top generator, or the top generator is
    not a primitive, hyperexponential or hypertangent monomial, or the
    multiplicities of the radicand share a factor with ``N``)."""
    N = split.N
    for field in _fields(split, x, handle_first, rewrite_complex):
        DE, B, G = field.DE, field.B, field.G
        if _common_multiplicity(B, DE.t, N) != 1:
            continue
        bn, bd = frac_in(B, DE.t)
        ft = bn*bd**(N - 1)
        bd_element = bd.as_element()
        return _Tower(DE, N, ft, bd, [g/bd_element**j for j, g in enumerate(G)])
    return None


def _back(e: RationalFunction, DE: DifferentialExtension) -> Expr:
    """An element of the tower as a function of ``x``."""
    expr = _subs(_subs(e.as_expr(), DE.backsubstitutions()), DE.backsubs)
    return DE.restore_hyperbolic(DE.restore_sincos(expr))


# ---------------------------------------------------------------------
# polynomials of k[t]


def _without(p: TowerPoly, primes: TowerPoly) -> TowerPoly:
    """``p`` without the irreducible factors of ``primes``."""
    g = p.gcd(primes)
    while g.degree() > 0:
        p = p.exquo(g)
        g = p.gcd(g)
    return p


def _polar_part(num: TowerPoly, den: TowerPoly, primes: TowerPoly) -> tuple[TowerPoly, TowerPoly]:
    """``(P, E)``: ``P/E`` (in lowest terms, ``deg P < deg E``) is the part
    of ``num/den`` with poles at the roots of ``primes``."""
    t = den.gen
    rest = _without(den, primes)
    E = den.exquo(rest)
    if E.degree() <= 0:
        return TowerPoly.zero(t), TowerPoly.one(t)
    P = (num*rest.invert(E)).rem(E)
    if P.is_zero:
        return P, TowerPoly.one(t)
    return P.cancel(E, include=True)


@dataclass(frozen=True)
class _Residues:
    """The residues of ``H*z`` at the unramified normal places: ``kind``,
    and for the constant ones the reduced polar part ``P/V`` (``V``
    square-free), ``rho`` (``rho(theta)`` the ``Np``-th power of the
    residues above a root ``theta`` of ``V``) and the monic polynomial
    ``R`` of the values of ``rho`` (constant coefficients)."""
    kind: Residues
    P: Optional[TowerPoly] = None
    V: Optional[TowerPoly] = None
    rho: Optional[TowerPoly] = None
    R: Optional[TowerPoly] = None


def _normal_residues(H: RationalFunction, a: RationalFunction, ramified: TowerPoly, Fz: TowerPoly, Np: int,
                     DE: DifferentialExtension) -> Optional[_Residues]:
    """The residues of ``H*z`` (``Dz/z = a``, ``z**Np = Fz``) at the places
    of ``K(z)`` above the normal primes which do not divide ``ramified``
    (unramified there), after the twisted Hermite reduction of ``H`` for the
    operator ``h -> Dh + a*h``: all zero, all constant (one at least
    nonzero) or one of them not a constant. ``None`` when the reduction does
    not end."""
    t = DE.t
    Ha, Hd = frac_in(H, t)
    normal, _ = splitfactor(Hd, DE)
    E0 = _without(normal, ramified)
    if E0.degree() <= 0:
        return _Residues('zero')
    aa, ad = frac_in(a, t)
    P, E = _polar_part(Ha, Hd, E0)
    for _ in range(_MAX_STEPS):
        if P.is_zero:
            return _Residues('zero')
        _, factors = E.sqf_list()
        m = max(k for _, k in factors)
        if m <= 1:
            break
        V = [p for p, k in factors if k == m][0]
        U = E.exquo(V**m)
        DV = derivation(V, DE)
        # Hermite's step for the twisted operator: L(B/V**(m - 1)) has the
        # polar term -(m - 1)*B*DV/V**m (a is regular at V), which cancels
        # P/E at V**m for B = -P/((m - 1)*U*DV) modulo V
        B = (-P*((U*DV).mul_ground(m - 1)).invert(V)).rem(V)
        DB = derivation(B, DE)
        numL = ad*(DB*V - (B*DV).mul_ground(m - 1)) + aa*B*V
        denL = ad*V**m
        P, E = _polar_part(P*denL - numL*E, E*denL, E0)
    else:
        return None
    if P.is_zero:
        return _Residues('zero')
    # the residue at a place above a root theta of E is (P/DE)(theta)*z(P)
    # with z(P)**Np = Fz(theta): its Np-th power is rho(theta)
    DE_ = derivation(E, DE)
    rho = (P**Np*Fz*(DE_**Np).invert(E)).rem(E)
    z = unique_dummy('z')
    R = TowerPoly.from_element_strict(E.resultant(rho - TowerPoly.ground(RationalFunction.generator(z), t)),
                                      z).monic()
    if derivation(R, DE).is_zero:
        return _Residues('constant', P, E, rho, R)
    return _Residues('nonconstant')


def _residue_units(residues: _Residues, Fz: TowerPoly, Np: int, jp: int, b: TowerPoly, ft: TowerPoly,
                   ramified: TowerPoly, DE: DifferentialExtension) -> Optional[list[RationalFunction]]:
    """The polynomials ``p`` of the units ``u = z - p`` for the constant
    residues, one for each value ``r**Np`` of the ``Np``-th powers of the
    residues: ``u`` vanishes at the places above the roots ``theta`` of
    ``Vr`` where the residue is ``r`` (``z(P) = beta(theta)`` there; at the
    other places above ``theta`` it is ``(1 - zeta**k)*beta(theta)``, not
    zero) and nowhere else among the unramified normal places, so that a
    multiple of the component of ``Du/u`` has the residues of the integrand
    at these places (``u`` may vanish to a higher order ``m`` there, the
    same at all of them: ``p**Np - Fz`` is ``Vr**m`` times a unit); ``None``
    when a value is not rational, ``r`` is not in the field of the tower or
    no such ``p`` is found (:func:`_residue_unit`). For ``jp != 1`` the
    units are ``w - p`` instead (``w**Np = ft``, ``z = w**jp/b``): ``z -
    p`` would vanish at the places where ``w`` is any of the ``jp``-th
    roots of ``b*beta``, ``w - p`` at the one where ``w = (b*beta)**a/
    ft**e`` (``a*jp - e*Np = 1``)."""
    P, V, rho, R = residues.P, residues.V, residues.rho, residues.R
    if P is None or V is None or rho is None or R is None:
        return None
    zeta = _zeta(Np)
    if zeta is None:
        return None
    t = DE.t
    values = _rational_roots(R)
    if len(values) != R.degree():
        return None
    DV = derivation(V, DE)
    units: list[RationalFunction] = []
    for value in dict.fromkeys(values):
        Vr = V.gcd(rho - TowerPoly.ground(value, t))
        if Vr.degree() <= 0:
            continue
        r = _constant_root(value, Np)
        if r is None:
            return None
        # the residue (P/DV)(theta)*z(P) is r where z(P) = r*DV(theta)/P(theta)
        beta = (DV.mul_ground(r)*P.invert(Vr)).rem(Vr)
        if jp == 1:
            p = _residue_unit(beta, Vr, Fz, Np, zeta, ramified, DE)
        else:
            a = next(k for k in range(1, Np) if (k*jp) % Np == 1)
            e = (a*jp - 1)//Np
            try:
                target = ((b*beta)**a*(ft**e).invert(Vr)).rem(Vr)
            except (ValueError, ZeroDivisionError):
                return None
            p = _residue_unit(target, Vr, ft, Np, zeta, ramified, DE)
        if p is None:
            return None
        units.append(p.as_element())
    return units


def _vanishing_order(Q: TowerPoly, V: TowerPoly) -> tuple[TowerPoly, int]:
    """``(Q/V**m, m)`` with ``m`` the largest power of ``V`` dividing ``Q``."""
    m = 0
    while True:
        quotient, remainder = Q.div(V)
        if not remainder.is_zero:
            return Q, m
        Q, m = quotient, m + 1


def _residue_unit(beta: TowerPoly, Vr: TowerPoly, Fz: TowerPoly, Np: int, zeta: RationalFunction,
                  ramified: TowerPoly, DE: DifferentialExtension) -> Optional[TowerPoly]:
    """A polynomial ``p`` with ``p = zeta**k*beta`` modulo ``Vr`` (the same
    ``k`` at every root) and ``p**Np - Fz = Vr**m*Q``, ``m > 0`` and ``Q``
    prime to ``Vr`` and a unit at the unramified normal places: ``z - p``
    vanishes to the order ``m`` at the places above the roots of ``Vr``
    where ``z = zeta**k*beta``, and nowhere else among the unramified normal
    places (at the other places above a root it is ``(zeta**i -
    zeta**k)*beta(theta)``, not zero). ``None`` when none of the candidates
    is one.

    The candidates (a search for a principal divisor ``m*D_r`` plus places
    of ``S``, of the form ``z - p``): ``beta`` itself; its Hensel lifts
    ``beta_i`` with ``beta_i**Np = Fz`` modulo ``Vr**i`` (``p`` is
    ``beta_i`` when ``deg p < i*deg Vr`` and ``Vr**i`` divides ``p**Np -
    Fz``); the truncations of the expansions of ``z`` at infinity and, for
    an exponential, at ``t = 0`` (``p**Np - Fz`` of a lower degree than
    ``Fz``: completing the square for ``Np = 2``)."""
    t = DE.t
    gens = [v for v in DE.T if v != t]
    candidates: list[TowerPoly] = [beta]
    # Hensel's lifting: beta_(i+1) = beta_i - (beta_i**Np - Fz)/(Np*beta_i**(Np - 1))
    # modulo Vr**(i + 1)
    steps = min(Fz.degree()//max(Vr.degree(), 1) + 2, 12)
    lifted, modulus = beta, Vr
    for _ in range(steps):
        modulus = modulus*Vr
        try:
            inverse = (lifted**(Np - 1)).mul_ground(Np).invert(modulus)
        except (ValueError, ZeroDivisionError):
            break
        lifted = (lifted - (lifted**Np - Fz)*inverse).rem(modulus)
        if lifted not in candidates:
            candidates.append(lifted)
    places: list[tuple[RationalFunction, int, bool]] = []
    delta = Fz.degree()
    if delta % Np == 0:
        places.append((Fz.LC(), delta//Np, True))
    if DE.case == 'exp':
        low, c = _leading(Fz, False)
        if low % Np == 0:
            places.append((c, low//Np, False))
    for c, order, at_infinity in places:
        is_power, gamma = _nth_root(c, Np, gens)
        if not is_power or gamma is None:
            continue
        for k in range(Np):
            for p in _truncated_roots(Fz, Np, gamma*zeta**k, order, at_infinity, Fz.degree()):
                if p not in candidates:
                    candidates.append(p)
    for p in candidates:
        if not any((p - beta.mul_ground(zeta**k)).rem(Vr).is_zero for k in range(Np)):
            continue
        Q, m = _vanishing_order(p**Np - Fz, Vr)
        if m > 0 and Q.gcd(Vr).degree() <= 0 and _is_S_unit(Q, DE, ramified):
            return p
    return None


# ---------------------------------------------------------------------
# the places above the special polynomials and infinity


def _constant_root(c: RationalFunction, n: int) -> Optional[RationalFunction]:
    """An ``n``-th root of the rational number ``c`` in the field of the
    tower (``I`` and the square roots of integers)."""
    q = c.as_fraction()
    if q is None and n == 2:
        return _gaussian_square_root(c)
    if q is None or q == 0:
        return None
    if n == 2:
        a, b = q.numerator, q.denominator
        # sqrt(a/b) = sqrt(a*b)/b, sqrt of a negative number through I
        try:
            return RationalFunction.from_expr(sqrt(Integer(a*b))/Integer(b))
        except UnsupportedConstant:
            return None
    if q < 0 and n % 2 == 0:
        return None
    sign = -1 if q < 0 else 1
    a, b = abs(q.numerator), q.denominator
    ra, rb = round(a**(1/n)), round(b**(1/n))
    for ca in (ra - 1, ra, ra + 1):
        for cb in (rb - 1, rb, rb + 1):
            if ca > 0 and cb > 0 and ca**n == a and cb**n == b:
                return RationalFunction.from_fraction(sign*Fraction(ca, cb))
    return None


def _gaussian_square_root(c: RationalFunction) -> Optional[RationalFunction]:
    """A square root of ``c = a + b*I`` (``a``, ``b`` rational, ``b != 0``)
    in the field of the tower: ``sqrt((m + a)/2) + I*sign(b)*sqrt((m -
    a)/2)`` with ``m = |c|`` when ``m`` is rational (its square is ``a +
    I*|b|*sign(b)``); ``None`` otherwise."""
    i = RationalFunction.from_expr(I)
    conjugate = c.conjugate_i()
    a = ((c + conjugate)/_rf(2)).as_fraction()
    b = ((c - conjugate)/(i*_rf(2))).as_fraction()
    if a is None or b is None or b == 0:
        return None
    m2 = a*a + b*b
    m = Fraction(isqrt(m2.numerator), isqrt(m2.denominator))
    if m*m != m2:
        return None
    parts: list[RationalFunction] = []
    for v in ((m + a)/2, (m - a)/2):
        root = _constant_root(RationalFunction.from_fraction(v), 2) if v else _rf(0)
        if root is None:
            return None
        parts.append(root)
    sign = 1 if b > 0 else -1
    root = parts[0] + i*parts[1]*_rf(sign)
    return root if root**2 == c else None


def _nth_root(beta: RationalFunction, n: int, gens: Sequence[Symbol]) -> tuple[bool, Optional[RationalFunction]]:
    """``(False, None)`` when ``beta`` (an element of ``k``, a rational
    function of ``gens`` over the constants) is not an ``n``-th power in
    ``k`` over the algebraic closure of the constants (a square-free factor
    in one of ``gens`` has a multiplicity which ``n`` does not divide);
    ``(True, gamma)`` with ``gamma**n == beta`` otherwise (``gamma`` is
    ``None`` when the root of the constant factor is not in the field of
    the tower)."""
    root = _rf(1)
    for v in gens:
        rest = beta/root**n
        if not rest.has(v):
            continue
        for part, sign in ((rest.numerator(), 1), (rest.denominator(), -1)):
            p = TowerPoly.from_element_strict(part, v)
            _, factors = p.sqf_list()
            for factor, m in factors:
                if factor.degree() <= 0:
                    continue
                if m % n:
                    return False, None
                root = root*factor.as_element()**(sign*(m//n))
    rest = beta/root**n
    if rest.has(*gens):
        # not reached: the factors in every generator were taken out
        return True, None
    c = _constant_root(rest, n)
    if c is None:
        return True, None
    return True, root*c


def _is_S_unit(p: TowerPoly, DE: DifferentialExtension, allowed: Optional[TowerPoly] = None) -> bool:
    """Whether ``p`` is a nonzero element of ``k`` times special
    polynomials (a unit at the normal places), and times powers of the
    factors of ``allowed``: for ``u = w - gs`` with norm ``p``, the places
    above a ramified prime are fixed by ``sigma``, so that ``u/sigma(u)``
    is a unit there and ``pi_1(Du/u) = D log(u/sigma(u))/2`` has no residue
    there."""
    if p.is_zero:
        return False
    if allowed is not None:
        while True:
            common = p.gcd(allowed)
            if common.degree() <= 0:
                break
            p = p.exquo(common)
    normal, _ = splitfactor(p, DE)
    return normal.degree() <= 0


def _truncated_roots(ft: TowerPoly, Np: int, gamma: RationalFunction, order: int, at_infinity: bool,
                     steps: int) -> list[TowerPoly]:
    """The truncations ``p`` of the expansion of one branch ``w`` of
    ``ft**(1/Np)`` at infinity (``gamma*t**order`` and the next lower
    powers) or at ``t = 0`` (``gamma*t**order`` and the next higher
    powers): each step makes ``ft - p**Np`` vanish to one more order
    there, as completing the square does for ``Np = 2``."""
    t = ft.gen
    p = TowerPoly.monomial(t, order, gamma)
    found = [p]
    scale = (gamma**(Np - 1)*_rf(Np)).invert()
    top = Np*order
    for i in range(1, steps + 1):
        if at_infinity and order - i < 0:
            break
        r = ft - p**Np
        if at_infinity:
            c = r.nth(top - i)
            p = p + TowerPoly.monomial(t, order - i, c*scale)
        else:
            c = r.nth(top + i)
            p = p + TowerPoly.monomial(t, order + i, c*scale)
        found.append(p)
    return found


@dataclass(frozen=True)
class _Orbit:
    """A place of ``K`` in ``S`` which splits completely in ``K(w)``: above
    the root ``root`` of a special polynomial (``t = 0`` of an exponential,
    ``t = +-I`` of a tangent) or above infinity (``root`` is ``None``).
    At its ``Np`` places ``w`` is ``zeta**k*gamma*s**order + ...`` (``s =
    t - root``, or ``1/t`` at infinity, where ``order`` is minus the degree
    of ``ft`` over ``Np``)."""
    root: Optional[RationalFunction]
    order: int
    gamma: RationalFunction


def _shift(p: TowerPoly, rho: RationalFunction) -> TowerPoly:
    """``p(t + rho)``."""
    t = p.gen
    linear = TowerPoly.from_list([_rf(1), rho], t)
    found = TowerPoly.zero(t)
    for c in p.all_coeffs():
        found = found*linear + TowerPoly.ground(c, t)
    return found


def _valuation(p: TowerPoly, root: Optional[RationalFunction]) -> tuple[int, RationalFunction]:
    """The order of ``p`` (nonzero) at ``t = root`` (at infinity for
    ``None``: minus the degree) and the coefficient of its leading term
    there."""
    if root is None:
        return -p.degree(), p.LC()
    order, c = _leading(_shift(p, root), False)
    return order, c


def _zeta(n: int) -> Optional[RationalFunction]:
    """A primitive ``n``-th root of unity in the field of the tower (``n =
    2, 3, 4, 6``; ``None`` for the others)."""
    roots: dict[int, Expr] = {2: Integer(-1), 3: (Integer(-1) + I*sqrt(Integer(3)))/2, 4: I,
                              6: (Integer(1) + I*sqrt(Integer(3)))/2}
    found = roots.get(n)
    if found is None:
        return None
    return RationalFunction.from_expr(found)


def _free_orbits(ft: TowerPoly, Np: int, DE: DifferentialExtension) -> Optional[list[_Orbit]]:
    """The places above the special polynomials and above infinity which
    split completely in ``K(w)``, ``w**Np == ft`` (Kummer theory: an
    unramified place splits completely when the leading coefficient of
    ``ft`` there is an ``Np``-th power in the residue field); ``None`` when
    one of these roots is not in the field of the tower."""
    t = DE.t
    gens = [v for v in DE.T if v != t]
    places: list[tuple[Optional[RationalFunction], int, RationalFunction]] = []
    if DE.case == 'exp':
        mu, c = _valuation(ft, _rf(0))
        places.append((_rf(0), mu, c))
    elif DE.case == 'tan':
        i = RationalFunction.from_expr(I)
        for pole in (i, -i):
            mu, c = _valuation(ft, pole)
            places.append((pole, mu, c))
    mu, c = _valuation(ft, None)
    places.append((None, mu, c))
    orbits: list[_Orbit] = []
    for root, mu, c in places:
        if mu % Np:
            continue
        is_power, root_c = _nth_root(c, Np, gens)
        if not is_power:
            continue
        if root_c is None:
            return None
        orbits.append(_Orbit(root, mu//Np, root_c))
    return orbits


def _orbit_candidates(ft: TowerPoly, Np: int, orbit: _Orbit, ramified: TowerPoly,
                      DE: DifferentialExtension) -> list[TowerPoly]:
    """The truncations ``p`` of the expansion of ``w`` at the places of
    ``orbit`` whose ``w - p`` is an ``S``-unit (``ft - p**Np`` a unit at
    the unramified normal places)."""
    found: list[TowerPoly] = []
    if orbit.root is None:
        truncations = _truncated_roots(ft, Np, orbit.gamma, -orbit.order, True, ft.degree())
    else:
        shifted = _truncated_roots(_shift(ft, orbit.root), Np, orbit.gamma, orbit.order, False, ft.degree())
        truncations = [_shift(p, -orbit.root) for p in shifted]
    for p in truncations:
        if p not in found and _is_S_unit(ft - p**Np, DE, ramified):
            found.append(p)
    return found


def _eigencomponent(p: TowerPoly, ft: TowerPoly, Np: int, jp: int, orbit: _Orbit,
                    zeta: RationalFunction) -> RationalFunction:
    """The ``zeta**jp``-component of the divisor of ``u = w - p`` on the
    places ``P_k`` of ``orbit`` (``w = zeta**k*gamma*s**order + ...`` at
    ``P_k``), ``sum_k zeta**(-jp*k)*ord_(P_k)(u)``. When the leading term of
    ``p`` there is ``zeta**k0*gamma*s**order``, ``u`` has the order ``e =
    order`` at the places ``P_k``, ``k != k0``, and ``v - (Np - 1)*e`` at
    ``P_k0`` (``v`` the order of the norm ``p**Np - ft``): the component is
    ``(v - Np*e)*zeta**(-jp*k0)``; otherwise the orders are all equal and
    the component is zero."""
    if p.is_zero:
        return _rf(0)
    order, c = _valuation(p, orbit.root)
    if order != orbit.order:
        return _rf(0)
    norm = p**Np - ft
    if norm.is_zero:
        return _rf(0)
    v, _ = _valuation(norm, orbit.root)
    for k in range(Np):
        if c == zeta**k*orbit.gamma:
            return _rf(v - Np*orbit.order)*zeta**((-jp*k) % Np)
    return _rf(0)


def _rank_basis(rows: list[list[RationalFunction]]) -> list[int]:
    """The indices of rows which form a basis of the span of ``rows``
    (exact Gaussian elimination over the constants)."""
    basis: list[list[RationalFunction]] = []
    pivots: list[int] = []
    chosen: list[int] = []
    for index, row in enumerate(rows):
        r = list(row)
        for b, col in zip(basis, pivots):
            if not r[col].is_zero:
                factor = r[col]/b[col]
                r = [u - factor*v for u, v in zip(r, b)]
        nonzero = [k for k, u in enumerate(r) if not u.is_zero]
        if nonzero:
            basis.append(r)
            pivots.append(nonzero[0])
            chosen.append(index)
    return chosen


def _orbit_units(ft: TowerPoly, Np: int, jp: int, ramified: TowerPoly,
                 DE: DifferentialExtension) -> tuple[list[TowerPoly], bool]:
    """``S``-units ``w - p`` whose divisors have independent
    ``zeta**jp``-components on the free orbits of ``S`` (each free orbit
    adds one dimension to the ``zeta**jp``-eigenspace of the divisors, the
    other places of ``S`` none): the units found on every orbit, their
    components on every orbit computed by :func:`_eigencomponent`, and a
    basis of rows; with ``True`` when they span the eigenspace (the rank is
    the number of free orbits), ``False`` when they may not (the units of a
    higher degree in ``w``, or a divisor of infinite order on a curve of
    positive genus, are not searched; a root of unity or of a leading
    coefficient is not in the field)."""
    orbits = _free_orbits(ft, Np, DE)
    if orbits is None:
        return [], False
    if not orbits:
        return [], True
    zeta = _zeta(Np)
    if zeta is None:
        return [], False
    candidates: list[TowerPoly] = []
    for orbit in orbits:
        for p in _orbit_candidates(ft, Np, orbit, ramified, DE):
            if p not in candidates:
                candidates.append(p)
    rows = [[_eigencomponent(p, ft, Np, jp, orbit, zeta) for orbit in orbits] for p in candidates]
    chosen = _rank_basis(rows)
    return [candidates[i] for i in chosen], len(chosen) == len(orbits)


def _leading(p: TowerPoly, at_infinity: bool) -> tuple[int, RationalFunction]:
    """The order and the coefficient of the leading term of ``p`` at
    infinity (the degree) or at ``t = 0`` (the lowest power)."""
    if at_infinity:
        return p.degree(), p.LC()
    k = 0
    while p.nth(k).is_zero:
        k += 1
    return k, p.nth(k)


# ---------------------------------------------------------------------
# one component


@dataclass(frozen=True)
class _Answer:
    """The integral of a component: ``X*ytilde**j`` plus, for each ``(c,
    gs)`` of ``logs``, ``c`` times the integral of the component of
    ``Du/u``, ``u = z - gs``, ``z = ytilde**j/b`` (the generator of the
    field of the component with ``z**Np`` in ``k[t]``); ``nonelementary``
    when it is proved not to be elementary."""
    nonelementary: bool
    X: RationalFunction
    logs: tuple[tuple[RationalFunction, RationalFunction], ...] = ()
    b: RationalFunction = RationalFunction.from_int(1)


_NONELEMENTARY: Final[_Answer] = _Answer(True, RationalFunction.from_int(0))


def _fraction(e: RationalFunction, DE: DifferentialExtension) -> tuple[TowerPoly, TowerPoly]:
    return frac_in(e, DE.t)


def _solve_rde(a: RationalFunction, g: RationalFunction, DE: DifferentialExtension) -> Optional[RationalFunction]:
    """The solution ``h`` in ``K`` of ``Dh + a*h == g``, ``None`` when there
    is none (``NotImplementedError`` when it is not decided); the solution
    is checked exactly."""
    aa, ad = _fraction(a, DE)
    ga, gd = _fraction(g, DE)
    try:
        ya, yd = rischDE(aa, ad, ga, gd, DE)
    except NonElementaryIntegralException:
        return None
    h = ya.as_element()/yd.as_element()
    if not (derivation_element(h, DE) + a*h - g).is_zero:
        raise NotImplementedError('the Risch differential equation of a radical component returned a wrong solution')
    return h


def _logarithmic_part(a: RationalFunction, g: RationalFunction, F: TowerPoly, Np: int, jp: int,
                      units: list[RationalFunction], b: RationalFunction,
                      DE: DifferentialExtension) -> Optional[_Answer]:
    """Decide ``g == Dh + a*h + sum_i c_i*q_i`` (``q_i*W**jp`` the
    component of ``D(u_i)/u_i``, ``u_i = W - gs_i`` for ``gs_i`` in
    ``units``, ``W**Np = F``, ``D(W**jp)/W**jp = a``) by the parametric Risch
    differential equation; the answer ``h*W**jp = (h/b)*ytilde**j``
    (``W`` is ``z = ytilde**j/b`` for ``jp = 1``, ``w = ytilde**d`` and ``b
    = 1`` otherwise)."""
    t = DE.t
    f = F.as_element()
    df = derivation(F, DE).as_element()
    qs: list[RationalFunction] = []
    for gs in units:
        # 1/u = sum_i gs**(Np - 1 - i)*W**i/(f - gs**Np) and
        # Du = (Df/(Np*f))*W - D(gs): the coefficient of W**jp of Du/u
        qs.append((df/(f*_rf(Np))*gs**(Np - jp) - derivation_element(gs, DE)*gs**(Np - 1 - jp))/(f - gs**Np))
    aa, ad = frac_in(a, t)
    hs, A = param_rischDE(aa, ad, [_fraction(g, DE)] + [_fraction(q, DE) for q in qs], DE)
    vectors = [v for v in A.nullspace() if v.element(0)]
    if not vectors:
        # Theorem (module docstring): the logarithmic part of an elementary
        # integral is a combination of the pi(Du_i/u_i); there is none
        return _NONELEMENTARY
    v = vectors[0]
    v = v/v.element(0)
    cs = [-v.element(1 + i) for i in range(len(qs))]
    X = _rf(0)
    for i, (ha, hd) in enumerate(hs):
        X = X + v.element(1 + len(qs) + i)*(ha.as_element()/hd.as_element())
    check = derivation_element(X, DE) + a*X - g
    for c, q in zip(cs, qs):
        check = check + c*q
    if not check.is_zero:
        raise NotImplementedError('the parametric Risch differential equation returned a wrong solution')
    logs = tuple((c, gs) for c, gs in zip(cs, units) if not c.is_zero)
    if logs and _zeta(Np) is None:
        # the logarithms need the roots of unity of order Np
        return None
    return _Answer(False, X/b, logs, b)


def _component(tower: _Tower, j: int) -> Optional[_Answer]:
    """The integral of the component ``G[j]*ytilde**j`` (``j > 0``)."""
    DE, N, ft = tower.DE, tower.N, tower.ft
    g = tower.G[j]
    d = gcd(j, N)
    Np, jp = N//d, j//d
    f = ft.as_element()
    df = derivation(ft, DE).as_element()
    a = _rf(j)*df/(f*_rf(N))
    h = _solve_rde(a, g, DE)
    if h is not None:
        return _Answer(False, h)
    # no part without logarithms: the component is (g*b)*z with z =
    # w**jp/b integral over k[t], z**Np = Fz, a generator of K(w) (jp is
    # prime to Np) on which sigma**jp' (jp*jp' = 1 modulo Np) acts as
    # z -> zeta*z: residues at the normal places, units of the form z - p
    _, factors = ft.sqf_list()
    b = TowerPoly.one(DE.t)
    ramified = TowerPoly.one(DE.t)
    for p, m in factors:
        b = b*p**((jp*m)//Np)
        if (jp*m) % Np:
            ramified = ramified*p
    Fz = (ft**jp).exquo(b**Np)
    belement = b.as_element()
    az = a - derivation_element(belement, DE)/belement
    gz = g*belement
    residues = _normal_residues(gz, az, ramified, Fz, Np, DE)
    if residues is None:
        return None
    if residues.kind == 'nonconstant':
        # Liouville's theorem: the residues of an elementary integral at
        # the normal places are constants
        return _NONELEMENTARY
    units: list[RationalFunction] = []
    if residues.kind == 'constant':
        found = _residue_units(residues, Fz, Np, jp, b, ft, ramified, DE)
        if found is None:
            return None
        units.extend(found)
    # the units z - p for jp = 1, w - p otherwise (z - p would vanish at
    # several places of an orbit)
    found_units, complete = _orbit_units(Fz, Np, 1, ramified, DE) if jp == 1 \
        else _orbit_units(ft, Np, jp, ramified, DE)
    units.extend(p.as_element() for p in found_units if p.as_element() not in units)
    if not units:
        if not complete:
            return None
        # Theorem (module docstring): no residue at a normal place and no
        # completely split place of S, so the logarithmic part of the
        # component is zero, and the Risch differential equation has no
        # solution in K
        return _NONELEMENTARY
    if jp == 1:
        answer = _logarithmic_part(az, gz, Fz, Np, 1, units, belement, DE)
    else:
        answer = _logarithmic_part(a, g, ft, Np, jp, units, _rf(1), DE)
    if answer is not None and answer.nonelementary and not complete:
        # the units found may not span the logarithmic part: an answer
        # with them is right (checked), no answer proves nothing
        return None
    return answer


def _answer_expr(answer: _Answer, tower: _Tower, j: int, base: Expr, merged: dict[Expr, RationalFunction]) -> Expr:
    """The integral of a component as a function of ``x``; the logarithms
    of the conjugates ``zeta**k*w - gs`` for ``Np > 2`` are added to
    ``merged`` (their argument and coefficient), where those of the
    components of the same unit are collected."""
    DE, N = tower.DE, tower.N
    bd = tower.bd.as_element()
    result = _back(answer.X*bd**j, DE)*pow(base, Rational(j, N))
    i = RationalFunction.from_expr(I)
    d = gcd(j, N)
    Np, jp = N//d, j//d
    for c, gz in answer.logs:
        # u = z - gz with z = ytilde**j/b for jp = 1, written b*u = w - b*gz
        # with w = ytilde**d, the radical of the integrand; u = w - gz for
        # jp != 1
        gs = gz*answer.b if jp == 1 else gz
        w = _back(bd**d, DE)*pow(base, Rational(d, N))
        if Np != 2:
            # c*pi_jp(Du/u) = (c/Np)*sum_k zeta**(-jp*k)*D log(zeta**k*w - gs)
            zeta = _zeta(Np)
            if zeta is None:
                raise NotImplementedError('the roots of unity of order %d' % Np)
            g = _back(gs, DE)
            for k in range(Np):
                argument = _back(zeta**k, DE)*w - g
                merged[argument] = merged.get(argument, _rf(0)) + c*zeta**((-jp*k) % Np)/_rf(Np)
            continue
        # c*pi_1(Du/u) = (c/2)*D log(u/sigma(u)), u = w - gs, sigma(u) = -w - gs
        r = gs/i
        ci = c*i
        if gs.has(I) and not r.has(I) and not ci.has(I):
            # gs = I*r: D log((w - I*r)/(w + I*r)) = 2*I*D atan(w/r), so the
            # term is I*c*atan(w/r) up to a constant, real for real w, r
            result = add(result, mul(_back(ci, DE), atan(w/_back(r, DE))))
        else:
            g = _back(gs, DE)
            result = add(result, _back(c, DE)/2*log((w - g)/(w + g)))
    return result


def integrate_radical_tower(f: Expr, x: Symbol, handle_first: str = 'log', rewrite_complex: Optional[bool] = None,
                            conds: str = 'piecewise') -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f``, rational in ``x``, the transcendental
    functions of the Risch algorithm and one radical ``B**(1/N)`` whose
    radicand involves the top generator of the tower, as
    :func:`~.risch.risch_integrate_separate` returns it: ``(ans, i)`` with
    ``ans`` elementary and ``i`` a :class:`~.risch.NonElementaryIntegral`
    (proved: the components of the integrand in the powers of the radical
    without an elementary integral) or ``0``; ``None`` when the integrand
    is not of this kind or the integral is not decided (see the module
    docstring).

    Examples
    ========

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.functions import exp, log, sqrt
    >>> from sympy_extras.integrals.risch.radical_tower import integrate_radical_tower
    >>> x = symbols('x')
    >>> integrate_radical_tower((1 + 1/x)/(2*sqrt(x + log(x))), x)
    (sqrt(x + log(x)), 0)
    >>> integrate_radical_tower(sqrt(x + log(x)), x)
    (0, Integral(sqrt(x + log(x)), x))
    """
    if f.is_algebraic_expr(x):
        return None
    split = _split(f, x)
    if split is None:
        return None
    try:
        return _integrate(f, x, split, handle_first, rewrite_complex, conds)
    except (NotImplementedError, ValueError, ZeroDivisionError):
        return None


def _integrate(f: Expr, x: Symbol, split: _Split, handle_first: str, rewrite_complex: Optional[bool],
               conds: str) -> Optional[tuple[Expr, Expr]]:
    tower = _tower(split, x, handle_first, rewrite_complex)
    if tower is None:
        return _reducible(f, x, split, handle_first, rewrite_complex, conds)
    elementary: list[Expr] = []
    rest: list[Expr] = []
    if not tower.G[0].is_zero:
        A, i = risch_integrate_separate(split.components[0], x, None, handle_first, rewrite_complex, conds)
        elementary.append(A)
        if isinstance(i, NonElementaryIntegral):
            rest.append(i.function)
    merged: dict[Expr, RationalFunction] = {}
    for j in range(1, split.N):
        if tower.G[j].is_zero:
            continue
        answer = _component(tower, j)
        if answer is None:
            return None
        if answer.nonelementary:
            rest.append(mul(split.components[j], pow(split.base, Rational(j, split.N))))
        else:
            elementary.append(_answer_expr(answer, tower, j, split.base, merged))
    for argument, weight in merged.items():
        if not weight.is_zero:
            elementary.append(mul(_back(weight, tower.DE), log(argument)))
    result = add(*elementary)
    if not rest:
        # the isolated values of the parameters where the radicand loses
        # its degree in t (or its order at t = 0 of an exponential)
        parts = [_back(tower.ft.LC(), tower.DE)]
        if tower.DE.case == 'exp':
            parts.append(_back(_leading(tower.ft, False)[1], tower.DE))
        return parameter_cases(f, x, result, parts, handle_first, rewrite_complex, conds), _ZERO
    if result == _ZERO:
        return _ZERO, NonElementaryIntegral(f, x)
    return result, NonElementaryIntegral(add(*rest), x)


# ---------------------------------------------------------------------
# a reducible radicand


def _power_part(beta: RationalFunction, n: int, gens: Sequence[Symbol]) -> Optional[RationalFunction]:
    """``h`` with ``beta/h**n`` free of ``gens`` (a constant), ``None``
    when ``beta`` (an element of ``k``, rational in ``gens`` over the
    constants) is not an ``n``-th power up to a constant (a square-free
    factor in one of ``gens`` has a multiplicity which ``n`` does not
    divide)."""
    root = _rf(1)
    for v in gens:
        rest = beta/root**n
        if not rest.has(v):
            continue
        for part, sign in ((rest.numerator(), 1), (rest.denominator(), -1)):
            p = TowerPoly.from_element_strict(part, v)
            _, factors = p.sqf_list()
            for factor, m in factors:
                if factor.degree() <= 0:
                    continue
                if m % n:
                    return None
                root = root*factor.as_element()**(sign*(m//n))
    if (beta/root**n).has(*gens):
        return None
    return root


def _reducible(f: Expr, x: Symbol, split: _Split, handle_first: str, rewrite_complex: Optional[bool],
               conds: str) -> Optional[tuple[Expr, Expr]]:
    r"""The integral of ``f`` when ``Y**N - B`` is reducible over the tower
    (``sqrt(log(x)**2)``): the multiplicities of the factors of ``B`` in
    ``t`` have a common divisor ``g > 1`` with ``N``, and ``B = c*Q**g``
    with ``c`` a constant and ``Q`` in the tower (the factors of ``B`` in
    ``t`` to the powers ``e/g``, times ``h`` with ``h**g`` its content up to
    the constant). With ``N' = N/g``, ``Z = Q**(1/N')`` (principal; ``Q``
    itself when ``N' = 1``) and ``y = B**(1/N)``, the function ``s =
    y/Z`` has ``s**N = B/Q**g = c``: it is locally constant (``Ds = 0``
    wherever it is analytic). The integrand ``sum_j G_j y**j`` is ``sum_j
    s**j phi_j`` with ``phi_j = G_j Z**j``, a radical of index ``N'`` whose
    multiplicities are prime to it (or no radical), and ``sum_j s**j
    int(phi_j)`` is an antiderivative wherever ``s`` and the parts are
    analytic.

    The ring ``K[Y]/(Y**N - B)`` is the product of the fields
    ``K[Y]/(Y**N' - v Q)`` over the ``g``-th roots ``v`` of ``c`` (``v =
    s**N'``, the value of ``y**N'/Q`` on a branch): when every ``phi_j``
    has an elementary integral, the integrand has one on every branch;
    when ``phi_j`` has none, the integrand has none on one branch at least
    (the parts with the same ``j mod N'`` are the coefficients of the
    powers ``v**q`` of one component of ``K(Z)``, which the values at the
    ``g`` distinct ``v`` give back by a Vandermonde system, and the
    components of ``K(Z)`` are independent [Bronstein90]_), and the
    remainder ``sum s**j rest_j`` over these parts is proved not
    elementary in that sense. When ``g == N`` and the content ``R`` (in
    the field below ``t``) is not a constant times an ``N``-th power
    (``sqrt(x*log(x)**2)``), ``Z = Q*R**(1/N)`` and the parts ``phi_j =
    G_j*Q**j*R**(j/N)`` have a radical of the field below ``t``, which
    :mod:`.algebraic` removes (the same argument over ``K(R**(1/N))``).
    ``None`` when the content is not a constant times a ``g``-th power for
    ``g < N``, or a part is not decided."""
    N = split.N
    for field in _fields(split, x, handle_first, rewrite_complex):
        DE = field.DE
        t = DE.t
        g = _common_multiplicity(field.B, t, N)
        if g == 1:
            return None
        bn, bd = frac_in(field.B, t)
        content = bn.LC()/bd.LC()
        h = _power_part(content, g, [v for v in DE.T if v != t])
        Np = N//g
        # the content left under its own radical: R**(1/N), a radical of
        # the field below t, when it is not a g-th power and g == N
        R: Optional[Expr] = None
        if h is None:
            if Np != 1:
                return None
            R = _back(content, DE)
            h = _rf(1)
        Q = h
        for part, sign in ((bn, 1), (bd, -1)):
            _, factors = part.sqf_list()
            for p, m in factors:
                if p.degree() > 0:
                    Q = Q*p.as_element()**(sign*(m//g))
        Qx = _back(Q, DE)
        Z = Qx if Np == 1 else pow(Qx, Rational(1, Np))
        if R is not None:
            Z = mul(Z, pow(R, Rational(1, N)))
        s = pow(split.base, Rational(1, N))/Z
        elementary: list[Expr] = []
        rest: list[Expr] = []
        for j, G in enumerate(split.components):
            if G == _ZERO:
                continue
            phi = mul(G, pow(Qx, Rational(j, Np)))
            if R is not None:
                phi = mul(phi, pow(R, Rational(j, N)))
            A, i = risch_integrate_separate(phi, x, None, handle_first, rewrite_complex, conds)
            sj = pow(s, Integer(j))
            if A != _ZERO:
                elementary.append(mul(sj, A))
            if isinstance(i, NonElementaryIntegral):
                if A == _ZERO:
                    rest.append(mul(G, pow(split.base, Rational(j, N))))
                else:
                    rest.append(mul(sj, i.function))
        result = add(*elementary)
        if not rest:
            return result, _ZERO
        if result == _ZERO:
            return _ZERO, NonElementaryIntegral(f, x)
        return result, NonElementaryIntegral(add(*rest), x)
    return None
