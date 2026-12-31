r"""
Integration in finite terms with logarithmic integrals: antiderivatives
``elementary + Sum(c_i*Ei(u_i))``, or a proof that there is none (Cherry's
decision procedure, with the parametric integration of
:mod:`~.parametric`).

The theorem
===========

Let ``F = C(x, t_1, ..., t_n)`` be a transcendental elementary extension of
``C(x)`` (each ``t_i`` a logarithm ``Dt_i == Da_i/a_i`` or an exponential
``Dt_i == Da_i*t_i`` over the field below it) with no new constant, and
``f`` in ``F``.  By the theorem of Singer, Saunders and Caviness [SSC]_
(the logarithmic integrals) and Cherry [Cherry86]_, ``f`` has an
antiderivative in an extension of ``F`` by elementary functions and
logarithmic integrals ``li(w) == Ei(log(w))`` if and only if::

    f == Dv + Sum(c_i*Du_i/u_i) + Sum(d_i*Dw_i/z_i),   Dz_i == Dw_i/w_i,

with ``v``, ``u_i``, ``w_i``, ``z_i`` in ``F`` (the constants extended by
algebraic numbers) and constants ``c_i``, ``d_i``: the last terms are the
derivatives of ``d_i*exp(-b_i)*Ei(z_i)`` when ``w_i == exp(z_i - b_i)``.
By the structure theorem of Risch (Bronstein, Theorem 9.3.1), ``z_i ==
b_i + Sum(r_k*g_k)`` with rational ``r_k``, a constant ``b_i`` and ``g_k``
the logarithms ``t_k`` and the arguments ``a_k`` of the exponentials of
the tower.  Once the finitely many possible ``z_i`` are known, the
``d_i`` are the unknowns of a parametric elementary integration problem,
which :func:`~.parametric.elementary_space` decides; the ``z_i`` are found
level by level, along the steps of the integration algorithm
(:func:`_li_space` follows :func:`~.parametric.elementary_space` step by
step and adds the candidates of each level to the family of integrands):

- **A logarithm** ``t`` over ``k`` (``Dt == Da/a``).  A term whose ``z``
  involves ``t``, ``z == R*(t - alpha)``, is a simple fraction in ``t``
  with the residue ``d*W`` at its root, ``W == exp(z)`` up to a constant,
  an element of ``k``; the simple part of the integrand (after Hermite
  reduction) has the residues ``rho(alpha) == c(alpha) + Sum(d_R*W**R)``
  at the roots of its denominator.  The roots of an irreducible factor
  ``p`` (degree ``m``) of that denominator are then ``alpha == sigma/m +
  gamma`` with ``p(t + sigma/m)`` of constant coefficients (its roots
  ``gamma``) and ``sigma/m`` in the span of the ``g_k`` of ``k`` and the
  constants (the structure theorem, ``_structure_solve``); the ``R`` with
  ``exp(R*(t - sigma/m))`` in ``k`` are the multiples of a least rational
  ``r0`` (from the factorizations of the arguments of the logarithms:
  ``exp(log(x**2)/2) == x``), and the multiples which can occur are
  bounded by the degrees of the residues in a generator on which
  ``W1 == exp(r0*(t - sigma/m))`` depends (the valuations of
  ``c + Sum(d_r*W1**r)`` at the zeros and the poles of ``W1``).  The
  terms over the conjugate roots ``gamma`` are summed by traces, as in
  the Rothstein--Trager resultant: ``Sum(gamma**j/(s - gamma)) ==
  (s**j*P'(s) rem P(s))/P(s)``.  This step is complete over any ``k``.
- **An exponential** ``t == exp(a)`` over ``k``.  A term whose ``W``
  involves ``t``, ``W == t**j*prod(t_k**q_k)``, ``z == u + b`` with ``u ==
  j*a + Sum(q_k*a_k)``, lies in ``k*t**j`` and enters the Risch
  differential equation of the coefficient of ``t**j``.  When ``a`` and
  the arguments of all the exponentials below are rational functions of
  ``x`` and the field below has no logarithm, ``u`` is a rational function
  and the equation splits along the monomials ``prod(t_k**q_k)`` (the
  derivation keeps the normal parts and the Laurent coefficients apart):
  over ``C(x)``, ``Dy + Du*y == c - Sum(d_b*Du/(u + b))`` has no solution
  when ``u + b`` vanishes where ``c`` has no pole (a simple pole which
  ``Dy + Du*y`` cannot make), so the ``b`` are the roots of the resultants
  ``res_x(P, numer(u) + b*denom(u))`` over the irreducible factors ``P``
  of the denominator of ``c``, and ``-u(oo)`` when ``u + b`` has no finite
  zero (``Ei(1/x)``): complete.  The residues at the normal poles are those
  of the elementary integrals (the terms of the logarithmic integrals are
  in the Laurent part), a proof over any ``k``.  In the other towers (an
  exponential over a logarithm or over an exponential of an exponential,
  ``exp(exp(x))``) the same resultants, those of the whole coefficients
  and the term ``b == 0`` (a zero of ``u`` on a special polynomial, as
  ``Ei(exp(x))`` has) are tried, and a failure in the Laurent part is no
  proof.
- **The base field** ``C(x)``: every rational function has an elementary
  integral.

Every antiderivative returned is checked by differentiation
(:func:`~sympy_extras.integrals.indefinite.is_antiderivative`); the
verdict "none" is given only when every level visited is one of the
complete cases above.  The pairs ``Ei(I*u)``, ``Ei(-I*u)`` are written as
``Si(u)`` and ``Ci(u)``, the pairs ``Ei(u)``, ``Ei(-u)`` as ``Shi(u)`` and
``Chi(u)``, and ``Ei(log(w))`` as ``li(w)`` (the same derivatives).

Behaviour decisions
===================

- Integrands with real coefficients whose antiderivative needs ``Ei`` of
  complex arguments, such as ``exp(x)/(x**2 + 1)``, get that answer (a
  sum of complex conjugates, real on the real line):
  ``I*exp(-I)*Ei(x + I)/2 - I*exp(I)*Ei(x - I)/2``.  ``Ei`` of complex
  arguments is a special function of the class; refusing it would make
  the class depend on the field of the constants.
- ``Ei(z)`` is used rather than ``li(exp(z))``: ``Ei(2*log(x))`` is an
  antiderivative of ``x/log(x)`` for every complex ``x``, where
  ``li(x**2)`` is one only where ``log(x**2) == 2*log(x)``.  ``Ei(log(w))`` is written
  ``li(w)`` (``D(li(w)) == Dw/log(w)`` exactly).
- Integrands with parameters are integrated for generic values (the
  parameters are transcendental constants of the field), and the isolated
  values where the answer is undefined while the integrand is not get
  ``Piecewise`` cases, the integrand integrated again there
  (:func:`~sympy_extras._special_values.with_special_values`): ``exp(a*x)/x``
  gives ``Piecewise((Ei(a*x), Ne(a, 0)), (log(x), True))``.  The verdict
  ``'none'`` is given only without parameters: ``exp(a*x)/log(x)`` has no
  antiderivative for ``a != 0`` and ``li(x)`` at ``a == 0``, and the values
  where one appears are not looked for (``'undecided'``).
- Trigonometric integrands are rewritten through complex exponentials
  (the tower of ``exp(I*x)``), the hyperbolic ones through real ones;
  tangents and arc-tangents as monomials, algebraic functions and
  monomials which are not labeled are refused (``'undecided'``).

This module is original code (no part of it is ported from SymPy).

References
==========

.. [SSC] M. F. Singer, B. D. Saunders, B. F. Caviness, "An extension of
   Liouville's theorem on integration in finite terms", SIAM J. Comput.
   14 (1985) 966--990.
.. [Cherry86] G. W. Cherry, "Integration in finite terms with special
   functions: the logarithmic integral", SIAM J. Comput. 15 (1986) 1--21.
.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Chapter 5, Section 7.1 and
   Section 9.3 (the structure theorems).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, log, sin
>>> from sympy_extras.integrals.risch.logarithmic_integrals import li_antiderivative, li_integrate
>>> x = symbols('x')
>>> li_antiderivative(exp(x)/x**2, x)
Ei(x) - exp(x)/x
>>> li_antiderivative(1/log(x)**2, x)
-x/log(x) + li(x)
>>> li_antiderivative(sin(x)/x, x)
Si(x)
>>> li_integrate(exp(x)/log(x), x).verdict
none
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Literal, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Lambda, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import Log, exp
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
from sympy_extras.functions.special.error_functions import Chi, Ci, Ei, EiNode, Shi, Si, li
from sympy_extras.polys.rootoftools import root_sum
from sympy_extras.settings import settings
from .logderivative import _trace, field_constants, field_factors, irreducible_factors
from .parametric import (CAffine, _constant_solutions, _current_index, _direction, _Family, _laurent_combination,
                         _limited_space, _nullspace_slice, elementary_space)
from .prde import _log_generators, _structure_solve, _structure_tower, param_rischDE
from .risch import (DecrementLevel, DifferentialExtension, LaurentPolynomial, NonElementaryIntegral, _subs,
                    as_poly_1t, derivation, derivation_element, frac_in, hermite_reduce, unique_dummy)
from .tower import RationalFunction, TowerPoly

__all__ = ['LiIntegral', 'li_integrate', 'li_antiderivative']

_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)

#: the verdicts of :func:`li_integrate`
Verdict = Literal['found', 'none', 'undecided']


@dataclass(frozen=True)
class LiIntegral:
    """The result of :func:`li_integrate`: ``antiderivative`` (elementary
    functions and ``Ei``, ``li``, ``Si``, ``Ci``, ``Shi``, ``Chi``) when the
    verdict is ``'found'``; ``'none'`` when it is proved that there is no
    such antiderivative (``reason`` names the theorem); ``'undecided'``
    otherwise."""
    antiderivative: Optional[Expr]
    verdict: Verdict
    reason: str


class _Candidate:
    """A sum ``Sum(gamma**power*Dw_gamma/z_gamma)`` of terms of the theorem
    over the roots ``gamma`` of the polynomial ``polynomial`` in
    ``variable`` (constant coefficients) as an element of the tower, with
    ``body`` the integral of ``Dw_gamma/z_gamma`` (in the symbols of the
    tower); the candidates of one ``family`` share the polynomial and the
    body (the integral of a combination is one sum over the roots)."""

    __slots__ = ('element', 'polynomial', 'variable', 'body', 'power', 'family')

    def __init__(self, element: RationalFunction, polynomial: Expr, variable: Symbol, body: Expr, power: int,
                 family: int) -> None:
        self.element = element
        self.polynomial = polynomial
        self.variable = variable
        self.body = body
        self.power = power
        self.family = family


class _Collector:
    """The candidates found along the recursion, and whether every level
    visited is one where they are proved to be all (the verdict 'none'
    needs it)."""

    __slots__ = ('candidates', 'complete', 'notes', 'families')

    def __init__(self) -> None:
        self.candidates: list[_Candidate] = []
        self.complete = True
        self.notes: list[str] = []
        self.families = 0

    def family(self) -> int:
        """A new family number."""
        self.families += 1
        return self.families

    def incomplete(self, why: str) -> None:
        self.complete = False
        if why not in self.notes:
            self.notes.append(why)


# ---------------------------------------------------------------------
# the tower

def _extarg(DE: DifferentialExtension, i: int) -> RationalFunction:
    """The argument ``a_i`` of the monomial ``DE.T[i]`` (``exp(a_i)`` or
    ``log(a_i)``) as an element."""
    arg = DE.extargs[i - 1] if 0 < i <= len(DE.extargs) else None
    if arg is None:
        raise NotImplementedError('the monomial %s has no argument in the tower' % DE.T[i])
    return RationalFunction.from_expr(arg)


def _kind(DE: DifferentialExtension, i: int) -> Optional[str]:
    """``'exp'`` or ``'log'`` for a labeled exponential or logarithm with
    its argument, ``None`` for the other monomials."""
    if not 0 < i <= len(DE.exts) or i > len(DE.extargs) or DE.extargs[i - 1] is None:
        return None
    ext = DE.exts[i - 1]
    if ext == 'exp' and DE.cases[i] == 'exp':
        return 'exp'
    if ext == 'log' and DE.cases[i] == 'primitive':
        return 'log'
    return None


def _exponential_level_complete(DE: DifferentialExtension, index: int) -> bool:
    """Whether the candidates of the exponential ``DE.T[index]`` are proved
    to be all: its argument and those of all the monomials below, all
    exponentials, are rational functions of ``x`` (module docstring)."""
    rational = DE.T[1:]
    for i in range(1, index + 1):
        if _kind(DE, i) != 'exp' or _extarg(DE, i).has(*rational):
            return False
    return True


# ---------------------------------------------------------------------
# the recursion: elementary_space with the candidates of each level

def _li_space(F: _Family, DE: DifferentialExtension, out: _Collector, extend: bool = True) -> Optional[CAffine]:
    """The constants ``u`` for which ``F.e0 + Sum(u_k*F.es[k])`` has an
    integral elementary over the field of the current level with the
    candidates of :class:`_Collector` (those of this level and below are
    added along the way and projected out); ``None`` when there is none.
    The steps are those of :func:`~.parametric.elementary_space`."""
    n = len(F.es)
    case = DE.case
    if case == 'base':
        return CAffine.full(n)
    index = _current_index(DE)
    kind = _kind(DE, index)
    if kind is None:
        raise NotImplementedError('the monomial %s (D%s == %s) is neither a labeled exponential nor a labeled '
                                  'logarithm' % (DE.t, DE.t, DE.d.as_expr()))
    t = DE.t
    elements = [F.e0] + list(F.es)
    if not any(e.has(t) for e in elements):
        return _li_down(F, DE, out)

    # 1. Hermite reduction
    reduced = [hermite_reduce(*frac_in(e, t, cancel=True), DE) for e in elements]
    simple = [h for _, h, _ in reduced]
    rest = [r[0].as_element()/r[1].as_element() for _, _, r in reduced]

    # 2. the residues at the normal poles, with the terms of the
    # logarithmic integrals of this level when t is a logarithm
    d = TowerPoly.one(t)
    for _, hd in simple:
        d = d.lcm(hd)
    d = d.monic()
    outer = CAffine.full(n)
    if d.degree() > 0:
        Dd = derivation(d, DE)
        inv = Dd.invert(d)
        rho = [((ha*d.quo(hd))*inv).rem(d) for ha, hd in simple]
        if extend and kind == 'log':
            new = _log_candidates(rho, d, DE, out)
            if new:
                found = _li_space(_Family(F.e0, list(F.es) + [-g for g in new]), DE, out, extend=False)
                return None if found is None else found.project(n)
        kd = derivation(d, DE, coefficientD=True)
        dpinv = d.diff().invert(d)
        deltas = [(derivation(r, DE, coefficientD=True) - r.diff()*kd*dpinv).rem(d) for r in rho]
        rows = [[delta.nth(i) for delta in deltas[1:]] for i in range(d.degree())]
        rhs = [-deltas[0].nth(i) for i in range(d.degree())]
        S = _constant_solutions(rows, rhs, n, DE)
        if S is None:
            # a residue which is not a constant plus the residues of the
            # candidates (Bronstein, Theorem 5.6.1; the module docstring)
            return None
        if case == 'exp':
            eta = DE.d.quo(TowerPoly.monomial(t, 1)).as_element()
            rest = [r - eta*_trace(rh, d) for r, rh in zip(rest, rho)]
        outer = S
        F = _Family(rest[0], rest[1:]).substitute(S)
    else:
        F = _Family(rest[0], rest[1:])

    # 3. the polynomial part
    if case == 'primitive':
        found = _li_primitive_polynomial(F, DE, out)
    else:
        found = _li_hyperexponential_polynomial(F, DE, out)
    if found is None:
        return None
    return outer.compose(found)


def _li_down(F: _Family, DE: DifferentialExtension, out: _Collector) -> Optional[CAffine]:
    """The family in ``k`` (no ``t``), recursively over ``k``."""
    direction = _direction(DE)
    es = list(F.es) + ([direction] if direction is not None else [])
    with DecrementLevel(DE):
        found = _li_space(_Family(F.e0, es), DE, out)
    if found is None:
        return None
    return found.project(len(F.es))


def _li_primitive_polynomial(F: _Family, DE: DifferentialExtension, out: _Collector) -> Optional[CAffine]:
    """The polynomial part over a logarithm (Section 5.8): ``a_m == Dv +
    e*Dt`` from the top degree down by parametric limited integration
    (the terms of the logarithmic integrals do not enter it: those of this
    level are proper fractions, those below are in ``k``), then ``t**0``."""
    t = DE.t
    n = len(F.es)
    P0 = TowerPoly.from_element_strict(F.e0, t)
    Ps = [TowerPoly.from_element_strict(e, t) for e in F.es]
    outer = CAffine.full(n)
    Dt = DE.d.as_element()
    tt = RationalFunction.generator(t)
    while True:
        m = max([P0.degree()] + [P.degree() for P in Ps])
        if m <= 0:
            break
        a0 = P0.nth(m)
        a = [P.nth(m) for P in Ps]
        with DecrementLevel(DE):
            found = _limited_space(a0, [Dt] + [-ak for ak in a], DE)
        if found is None:
            return None
        point_c, basis_c, point_v, basis_v = found
        step = CAffine(len(Ps), point_c[1:], [b[1:] for b in basis_c])
        outer = outer.compose(step)
        P0, Ps = (_reduced_polynomial(P0, Ps, True, point_c, point_v, m, tt, DE),
                  [_reduced_polynomial(P0, Ps, False, bc, bv, m, tt, DE) for bc, bv in zip(basis_c, basis_v)])
        if P0.degree() >= m or any(P.degree() >= m for P in Ps):
            raise RuntimeError('the parametric integration of a primitive polynomial did not lower its degree')
    inner = _li_down(_Family(P0.nth(0), [P.nth(0) for P in Ps]), DE, out)
    if inner is None:
        return None
    return outer.compose(inner)


def _reduced_polynomial(P0: TowerPoly, Ps: Sequence[TowerPoly], origin: bool, c: Sequence[RationalFunction],
                        v: RationalFunction, m: int, tt: RationalFunction, DE: DifferentialExtension) -> TowerPoly:
    """``P0 + Sum(c_k*Ps[k])`` (without ``P0`` if not ``origin``) minus
    ``D(c_0*t**(m + 1)/(m + 1) + v*t**m)``."""
    t = DE.t
    total = P0 if origin else TowerPoly.zero(t)
    for ck, P in zip(c[1:], Ps):
        if ck:
            total = total + P.mul_ground(ck)
    q = c[0]*tt**(m + 1)/RationalFunction.from_int(m + 1) + v*tt**m
    return total - TowerPoly.from_element_strict(derivation_element(q, DE), t)


def _li_hyperexponential_polynomial(F: _Family, DE: DifferentialExtension, out: _Collector) -> Optional[CAffine]:
    """The Laurent polynomial part over an exponential (Section 5.9):
    ``a_j == Dv + j*eta*v`` for ``j != 0`` by the parametric Risch
    differential equation, with the terms of the logarithmic integrals of
    this level of degree ``j`` as more unknowns, then ``t**0``."""
    t = DE.t
    n = len(F.es)
    eta = DE.d.quo(TowerPoly.monomial(t, 1)).as_element()
    L0 = as_poly_1t(F.e0, t)
    Ls = [as_poly_1t(e, t) for e in F.es]
    degrees = sorted({j for L in [L0] + Ls for j in L.coefficients if j})
    index = _current_index(DE)
    if degrees and not _exponential_level_complete(DE, index):
        # (the residues at the normal poles were decided: the terms of the
        # logarithmic integrals are in the Laurent part)
        out.incomplete('the exponential %s is not over C(x) through exponentials of rational functions only'
                       % DE.Tfuncs[index - 1](DE.x))
    for j in degrees:
        for g in _exponential_candidates([L.nth(j) for L in [L0] + Ls], j, DE, out):
            Ls.append(LaurentPolynomial({j: -g}, t))
    outer = CAffine.full(len(Ls))
    for j in degrees:
        with DecrementLevel(DE):
            ja, jd = frac_in(eta*j, DE.t, cancel=True)
            G = [frac_in(L.nth(j), DE.t, cancel=True) for L in [L0] + Ls]
            _, C = param_rischDE(ja, jd, G, DE)
            found = _nullspace_slice(C.nullspace(), len(Ls))
        if found is None:
            return None
        point_c, basis_c, _, _ = found
        step = CAffine(len(Ls), point_c, basis_c)
        outer = outer.compose(step)
        L0, Ls = (_laurent_combination(L0, Ls, point_c, True, j),
                  [_laurent_combination(L0, Ls, bc, False, j) for bc in basis_c])
    inner = _li_down(_Family(L0.nth(0), [L.nth(0) for L in Ls]), DE, out)
    if inner is None:
        return None
    return outer.compose(inner).project(n)


# ---------------------------------------------------------------------
# the candidates over a logarithm

def _log_candidates(rho: Sequence[TowerPoly], d: TowerPoly, DE: DifferentialExtension, out: _Collector
                    ) -> list[RationalFunction]:
    """The terms ``W*Z*(s**j*P'(s) rem P(s))/P(s)`` of the logarithm ``t``
    of the current level (module docstring), for the residues ``rho`` (one
    for each member of the family, modulo the squarefree ``d``): recorded
    in ``out`` and returned."""
    t = DE.t
    index = _current_index(DE)
    an = _extarg(DE, index)
    below = DE.T[:index]
    algebraic = field_constants(DE, [c for r in rho for c in r.rep] + list(d.rep))
    try:
        factors = irreducible_factors(d, DE, algebraic)
    except NotImplementedError as error:
        out.incomplete(str(error))
        return []
    Dt = DE.d.as_element()
    tt = RationalFunction.generator(t)
    found: list[RationalFunction] = []
    for p, _ in factors:
        m = p.degree()
        pieces = [r.rem(p) for r in rho]
        if not any(c.has(*below) for piece in pieces for c in piece.rep):
            # constant residues: no logarithmic integral has its pole there
            continue
        shift = p.nth(m - 1)/RationalFunction.from_int(-m)
        shifted = p.compose_shift(shift)
        if any(c.has(*DE.T) for c in shifted.rep):
            # the roots do not differ by constants
            continue
        radical = _radical(an, Dt, shift, DE, out)
        if radical is None:
            continue
        r0, W1, Z, powers = radical
        y = next(g for g in reversed(below) if W1.has(g))
        bound = 0
        for piece in pieces:
            for c in piece.compose_shift(shift).rep:
                if c:
                    bound = max(bound, c.degree(y), c.denominator().degree(y))
        s = tt - shift
        s_expr = s.as_expr()
        gamma = unique_dummy('gamma')
        P_expr = TowerPoly(shifted.rep, gamma).as_expr()
        sp = TowerPoly.from_element_strict(s, t)
        for r in range(-bound, bound + 1):
            if r == 0:
                continue
            R = r0*r
            R_expr = Rational(R.numerator, R.denominator)
            W = W1**r
            # the constant W*exp(-R*s), the exponentials of the tower in one
            # exp (exp(x)*exp(-x - 1) == exp(-1))
            radicals = [pow(base.as_expr(), Integer(k*r)) for base, k, arg in powers if arg is None]
            exponent = add(*[mul(Integer(k*r), arg.as_expr()) for base, k, arg in powers if arg is not None])
            kappa = mul(*radicals, exp(add(exponent, mul(Integer(-1), R_expr, s_expr))))
            body = mul(kappa, exp(mul(R_expr, gamma)), Ei(mul(R_expr, add(s_expr, mul(Integer(-1), gamma)))))
            family = out.family()
            for j in range(m):
                N = (sp**j*p.diff()).rem(p)
                element = W*Z*N.as_element()/p.as_element()
                out.candidates.append(_Candidate(element, P_expr, gamma, body, j, family))
                found.append(element)
    return found


_Powers = list[tuple[RationalFunction, int, Optional[RationalFunction]]]


def _radical(an: RationalFunction, Dt: RationalFunction, shift: RationalFunction, DE: DifferentialExtension,
             out: _Collector) -> Optional[tuple[Fraction, RationalFunction, RationalFunction, _Powers]]:
    """``(r0, W1, Z, powers)`` for the logarithm ``t == log(an)`` of the
    current level and the shift ``sigma/m`` of the roots of a factor: ``Z
    == D(t - shift)``, ``r0`` the least positive rational with ``exp(r0*(t
    - shift))`` in ``k`` up to a constant and ``W1`` that element, the
    product of the ``base**k`` of ``powers`` (``(base, k, a)``, with ``a``
    the argument of ``base == exp(a)`` for the exponentials of the tower);
    ``None`` when there is none (``shift`` is not in the span of the
    logarithms and of the arguments of the exponentials of ``k`` and the
    constants, by the structure theorem)."""
    with DecrementLevel(DE):
        dshift = derivation_element(shift, DE)
        E, L, T, A, has_i = _structure_tower(DE, unlabeled=True)
        if T or A:
            raise NotImplementedError('tangents and arc-tangents in the tower')
        generators = _log_generators(DE, E, L, T, A, has_i)
        us = _structure_solve([g.part(DE) for g in generators], dshift, DE)
        if us is None:
            return None
        # exp(R*(t - shift)) == an**R*prod(m_i**(-R*u_i)) up to a constant,
        # m_i the multiplicative terms (arguments of the logarithms,
        # exponentials themselves)
        bases: list[tuple[RationalFunction, Fraction, Optional[RationalFunction]]] = []
        _add_factors(bases, an, Fraction(1), DE)
        for g, ui in zip(generators, us):
            if ui == 0:
                continue
            if g.kind == 'exp':
                _add_base(bases, RationalFunction.generator(DE.T[g.index]), -ui, g.additive_element(DE), DE)
            elif g.kind == 'log':
                _add_factors(bases, g.multiplicative_element(DE), -ui, DE)
            else:
                raise NotImplementedError('the generator %s of the structure theorem' % g.kind)
        exponents = [e for _, e, _ in bases if e != 0]
        if not exponents:
            out.incomplete('a logarithm of the tower differs from %s by a constant' % shift.as_expr())
            return None
        r0 = Fraction(lcm(*[e.denominator for e in exponents]), gcd(*[e.numerator for e in exponents]))
        W1 = _ONE
        powers: _Powers = []
        for base, e, arg in bases:
            k = r0*e
            if k.denominator != 1:
                raise RuntimeError('the exponent %s is not an integer' % k)
            if k.numerator:
                W1 = W1*base**k.numerator
                powers.append((base, k.numerator, arg))
        Z = Dt - dshift
        if not (derivation_element(W1, DE) - W1*Z*RationalFunction.from_fraction(r0)).is_zero:
            # (D(an)/an != Dt: a logarithm of the tower which is not
            # log(an) itself)
            raise NotImplementedError('the logarithm %s of the tower is not log(%s)'
                                      % (DE.T[_current_index(DE) + 1], an.as_expr()))
    return r0, W1, Z, powers


def _add_base(bases: list[tuple[RationalFunction, Fraction, Optional[RationalFunction]]], base: RationalFunction,
              e: Fraction, arg: Optional[RationalFunction], DE: DifferentialExtension) -> None:
    """``base**e`` into the product ``bases`` (a base equal to one there up
    to a constant factor adds its exponent to it); ``arg`` the argument of
    ``base == exp(arg)`` for an exponential of the tower."""
    for i, (b, f, a) in enumerate(bases):
        if not (base/b).has(*DE.T):
            bases[i] = (b, f + e, a)
            return
    bases.append((base, e, arg))


def _add_factors(bases: list[tuple[RationalFunction, Fraction, Optional[RationalFunction]]], a: RationalFunction,
                 e: Fraction, DE: DifferentialExtension) -> None:
    """``a**e`` into the product ``bases``, through the irreducible
    factors of ``a`` (constants left out)."""
    for part, sign in ((a.numerator(), 1), (a.denominator(), -1)):
        if not part.has(*DE.T):
            continue
        _, factors = field_factors(part.as_expr())
        for factor, k in factors:
            P = RationalFunction.from_expr(factor)
            if P.has(*DE.T):
                if not isinstance(k, Integer):
                    raise RuntimeError('the multiplicity %s of a factor is not an integer' % k)
                _add_base(bases, P, e*sign*k.p, None, DE)


# ---------------------------------------------------------------------
# the candidates over an exponential

def _exponential_candidates(coefficients: Sequence[RationalFunction], j: int, DE: DifferentialExtension,
                            out: _Collector) -> list[RationalFunction]:
    """The coefficients ``g`` in ``k`` of the terms ``g*t**j`` of the
    logarithmic integrals ``exp(-b)*Ei(u + b)`` of degree ``j`` in the
    exponential ``t`` of the current level, for the coefficients of
    ``t**j`` of the members of the family (module docstring): recorded in
    ``out`` (as ``g*t**j``) and returned."""
    t = DE.t
    index = _current_index(DE)
    complete = _exponential_level_complete(DE, index)
    a = _extarg(DE, index)
    exponentials = [i for i in range(1, index) if _kind(DE, i) == 'exp']
    gens = [DE.T[i] for i in exponentials]
    args = [_extarg(DE, i) for i in exponentials]
    parts: dict[tuple[int, ...], list[RationalFunction]] = {}
    for c in coefficients:
        if c.is_zero:
            continue
        for q, cq in _laurent_parts(c, gens).items():
            if not cq.is_zero:
                parts.setdefault(q, []).append(cq)
        if not complete:
            # u not in C(x): the poles of the whole coefficient
            # (exp(exp(x))*exp(x)/(exp(x) + 1), Ei(exp(x) + 1))
            parts.setdefault(tuple(0 for _ in gens), []).append(c)
    b = unique_dummy('b')
    tj = RationalFunction.generator(t)**j
    found: list[RationalFunction] = []
    for q in sorted(parts):
        u = a*j
        monomial = _ONE
        for qi, gen, ai in zip(q, gens, args):
            if qi:
                u = u + ai*qi
                monomial = monomial*RationalFunction.generator(gen)**qi
        if not u.has(*DE.T):
            continue
        du = derivation_element(u, DE)
        families: list[TowerPoly] = []
        for P in _denominator_factors(parts[q], DE):
            for zeros in _zero_families(P, u, b, DE):
                if zeros not in families:
                    families.append(zeros)
        infinity = _value_at_infinity(u, DE)
        if infinity is not None:
            # u + b vanishing at x == oo, where the equation can have its
            # simple poles (Ei(1/x) for exp(1/x))
            zero = TowerPoly.from_list([1, infinity], b)
            if zero not in families:
                families.append(zero)
        if not complete:
            # a zero of u on a special polynomial (Ei(exp(x)))
            zero = TowerPoly.monomial(b, 1)
            if zero not in families:
                families.append(zero)
        u_expr = u.as_expr()
        for R in families:
            minus_u = -u
            value = R.eval(minus_u)
            if value.is_zero:
                continue
            k = R.degree()
            body = mul(exp(mul(Integer(-1), b)), Ei(add(u_expr, b)))
            number = out.family()
            for jj in range(k):
                N = (TowerPoly.monomial(b, jj)*R.diff()).rem(R)
                g = -(monomial*du*N.eval(minus_u))/value
                out.candidates.append(_Candidate(g*tj, R.as_expr(), b, body, jj, number))
                found.append(g)
    return found


def _value_at_infinity(u: RationalFunction, DE: DifferentialExtension) -> Optional[RationalFunction]:
    """The value of the rational function ``u`` of ``x`` at ``x == oo``,
    ``None`` when ``u`` has a pole there or is not a rational function of
    ``x`` alone."""
    if u.has(*DE.T[1:]):
        return None
    x = DE.x
    numerator, denominator = u.numerator(), u.denominator()
    n, m = numerator.degree(x), denominator.degree(x)
    if n > m:
        return None
    if n < m:
        return _ZERO
    top = TowerPoly.from_element_strict(numerator, x).LC()/TowerPoly.from_element_strict(denominator, x).LC()
    return top


def _laurent_parts(e: RationalFunction, gens: Sequence[Symbol]) -> dict[tuple[int, ...], RationalFunction]:
    """The Laurent polynomial part of ``e`` in all the generators ``gens``
    (exponential monomials), as its coefficients by multidegree; the
    normal parts are left out."""
    if not gens:
        return {(): e}
    y, others = gens[0], gens[1:]
    result: dict[tuple[int, ...], RationalFunction] = {}
    split = _laurent_split(e, y) if e.has(y) else {0: e}
    for m, c in split.items():
        for q, cq in _laurent_parts(c, others).items():
            result[(m,) + q] = cq
    return result


def _laurent_split(e: RationalFunction, y: Symbol) -> dict[int, RationalFunction]:
    """The coefficients of the Laurent polynomial part of ``e`` in ``y``:
    ``A/(y**m*B) == A*U/B + A*V/y**m`` for ``U*y**m + V*B == 1``."""
    A, B = frac_in(e, y)
    m = 0
    while B.nth(m).is_zero:
        m += 1
    B0 = B.quo(TowerPoly.monomial(y, m))
    result: dict[int, RationalFunction] = {}

    def put(i: int, c: RationalFunction) -> None:
        total = result.get(i, _ZERO) + c
        if total.is_zero:
            result.pop(i, None)
        else:
            result[i] = total
    if B0.degree() == 0:
        inverse = B0.LC().invert()
        for i, c in A.terms():
            put(i - m, c*inverse)
        return result
    s, v, h = TowerPoly.monomial(y, m).gcdex(B0)
    if h.degree() != 0:
        raise RuntimeError('the special and the normal parts of %s are not coprime' % e.as_expr())
    hinverse = h.LC().invert()
    for i, c in (A*v).terms():
        put(i - m, c*hinverse)
    for i, c in (A*s).mul_ground(hinverse).quo(B0).terms():
        put(i, c)
    return result


def _denominator_factors(cs: Sequence[RationalFunction], DE: DifferentialExtension) -> list[RationalFunction]:
    """The irreducible factors (over the constants of the tower) of the
    denominators of ``cs`` which are not constants, each once."""
    factors: list[RationalFunction] = []
    for c in cs:
        den = c.denominator()
        if not den.has(*DE.T):
            continue
        _, found = field_factors(den.as_expr())
        for factor, _ in found:
            P = RationalFunction.from_expr(factor)
            if P.has(*DE.T) and all((P/Q).has(*DE.T) for Q in factors):
                factors.append(P)
    return factors


def _zero_families(P: RationalFunction, u: RationalFunction, b: Symbol, DE: DifferentialExtension
                   ) -> list[TowerPoly]:
    """The monic irreducible polynomials (constant coefficients) of the
    constants ``b`` for which ``u + b`` vanishes on the irreducible ``P``:
    the factors of ``res_y(P, numer(u) + b*denom(u))``, ``y`` the highest
    generator of ``P``; none when that resultant does not have constant
    coefficients."""
    y = next(g for g in reversed(DE.T) if P.has(g))
    Pp = TowerPoly.from_element_strict(P, y)
    un, ud = frac_in(u, y)
    U = un + ud.mul_ground(RationalFunction.generator(b))
    resultant = Pp.resultant(U)
    R = TowerPoly.from_element(resultant, b)
    if R is None or R.degree() < 1:
        return []
    R = R.monic()
    if any(c.has(*DE.T) for c in R.rep):
        return []
    families: list[TowerPoly] = []
    _, factors = field_factors(R.as_expr())
    for factor, _ in factors:
        F = TowerPoly.from_expr(factor, b)
        if F.degree() >= 1:
            F = F.monic()
            if F not in families:
                families.append(F)
    return families


# ---------------------------------------------------------------------
# the answer

def _ei_term(term: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(c, v)`` for a term ``c*Ei(v)`` with ``c`` free of ``x``."""
    factors = Mul.make_args(term)
    eis = [f for f in factors if isinstance(f, EiNode)]
    if len(eis) != 1:
        return None
    rest = mul(*[as_expr(f) for f in factors if not isinstance(f, EiNode)])
    if rest.has(x):
        return None
    return rest, as_expr(eis[0].args[0])


def _special_forms(e: Expr, x: Symbol) -> Expr:
    """The terms ``c1*Ei(I*u) + c2*Ei(-I*u)`` of ``e`` as ``(c1 + c2)*Ci(u)
    + I*(c1 - c2)*Si(u)``, ``c1*Ei(u) + c2*Ei(-u)`` as ``(c1 + c2)*Chi(u) +
    (c1 - c2)*Shi(u)`` and ``c*Ei(log(w))`` as ``c*li(w)``: the same
    derivatives (``D(Ci(u)) == cos(u)*Du/u``, ...)."""
    coefficients: dict[Expr, Expr] = {}
    order: list[Expr] = []
    terms: list[Expr] = []
    for term in Add.make_args(e):
        found = _ei_term(as_expr(term), x)
        if found is None:
            terms.append(as_expr(term))
            continue
        c, v = found
        v = expand(v)
        if v in coefficients:
            coefficients[v] = add(coefficients[v], c)
        else:
            coefficients[v] = c
            order.append(v)
    done: set[Expr] = set()
    for v in order:
        if v in done:
            continue
        done.add(v)
        c1 = coefficients[v]
        w = expand(mul(Integer(-1), v))
        if w in coefficients and w not in done:
            done.add(w)
            c2 = coefficients[w]
            iu = expand(mul(Integer(-1), I, v))
            if v.has(I) and not iu.has(I):
                u, p, m = (iu, c1, c2) if not iu.could_extract_minus_sign() else (expand(mul(Integer(-1), iu)), c2, c1)
                terms += [mul(_trigonometric(add(p, m)), Ci(u)),
                          mul(_trigonometric(mul(I, add(p, mul(Integer(-1), m)))), Si(u))]
                continue
            if not v.has(I):
                u, p, m = (v, c1, c2) if not v.could_extract_minus_sign() else (w, c2, c1)
                terms += [mul(expand(add(p, m)), Chi(u)), mul(expand(add(p, mul(Integer(-1), m))), Shi(u))]
                continue
            terms += [mul(c1, Ei(v)), mul(c2, Ei(w))]
            continue
        if isinstance(v, Log) and len(v.args) == 1:
            terms.append(mul(c1, li(as_expr(v.args[0]))))
        else:
            terms.append(mul(c1, Ei(v)))
    return add(*terms)


_TRIGONOMETRIC = (Sin, Cos, Tan, Cot, Sec, Csc)


def _trigonometric(c: Expr) -> Expr:
    """The coefficient ``c`` expanded, its exponentials of imaginary
    arguments as cosines and sines when that takes ``I`` away
    (``I*exp(I*a*b)/2 - I*exp(-I*a*b)/2`` is ``-sin(a*b)``)."""
    c = expand(c)
    if not c.has(I):
        return c
    real = expand(c.rewrite(Cos))
    return c if real.has(I) else real


def _undecided(reason: str) -> LiIntegral:
    return LiIntegral(None, 'undecided', reason)


def _li_integrate(f: Expr, x: Symbol) -> LiIntegral:
    """:func:`li_integrate` for generic values of the parameters (treated as
    transcendental constants of the field): an antiderivative right where
    it is defined, the verdict 'none' only without parameters."""
    parameters = any(s != x for s in f.free_symbols)
    trigonometric = any(f.has(c) for c in _TRIGONOMETRIC)
    try:
        DE = DifferentialExtension(f, x, handle_first='exp', dummy=True,
                                   rewrite_complex=True if trigonometric else None)
    except NotImplementedError as error:
        return _undecided('no transcendental elementary tower: %s' % error)
    for i in range(1, len(DE.T)):
        if _kind(DE, i) is None:
            return _undecided('the monomial %s is neither a labeled exponential nor a labeled logarithm'
                              % DE.Tfuncs[i - 1](x))
    fe = DE.fa.as_element()/DE.fd.as_element()
    out = _Collector()
    try:
        space = _li_space(_Family(fe, []), DE, out)
    except NotImplementedError as error:
        return _undecided(str(error))
    if space is None:
        if out.complete and parameters:
            # (exp(a*x)/log(x) has none for a != 0, li(x) at a = 0: the
            # values of the parameters where it has one are not looked for)
            return _undecided('no antiderivative in elementary functions and logarithmic integrals for generic '
                              'values of the parameters (the theorem of Singer, Saunders and Caviness, Cherry\'s '
                              'procedure over the field of the parameters); special values not decided')
        if out.complete:
            return LiIntegral(None, 'none', 'no antiderivative in elementary functions and logarithmic integrals '
                              '(the theorem of Singer, Saunders and Caviness, Cherry\'s procedure)')
        return _undecided('no antiderivative with the candidates found; %s' % '; '.join(out.notes))
    candidates = out.candidates
    try:
        S = elementary_space(fe, [c.element for c in candidates], DE)
    except NotImplementedError as error:
        return _undecided(str(error))
    if S is None:
        raise RuntimeError('the parametric integration of %s with its logarithmic integrals is inconsistent' % f)
    g = fe
    families: dict[int, list[tuple[Expr, _Candidate]]] = {}
    for c, candidate in zip(S.point, candidates):
        if c.is_zero:
            continue
        g = g - c*candidate.element
        families.setdefault(candidate.family, []).append((c.as_expr(), candidate))
    special: Expr = Integer(0)
    for members in families.values():
        first = members[0][1]
        coefficient = add(*[mul(c, pow(m.variable, Integer(m.power))) for c, m in members])
        special = add(special, root_sum(first.polynomial, Lambda(first.variable, mul(coefficient, first.body)),
                                        first.variable, quadratic=True))
    from .parametric import _integrate
    try:
        ans, rest = _integrate(*frac_in(g, DE.t, cancel=True), DE, 'piecewise')
    except NotImplementedError as error:
        return _undecided(str(error))
    if isinstance(rest, NonElementaryIntegral) or rest != Integer(0):
        raise RuntimeError('the elementary part of the integral of %s is not elementary' % f)
    elementary = DE.restore_hyperbolic(DE.restore_sincos(_subs(ans, DE.backsubs), drop_constants=True),
                                       drop_constants=True)
    if trigonometric and elementary.has(I) and not f.has(I):
        # the exponentials exp(I*u) of the tower as cosines and sines
        real = expand(elementary.rewrite(Cos))
        if not real.has(I):
            elementary = real
    special = _subs(_subs(special, DE.backsubstitutions()), DE.backsubs)
    result = add(elementary, _special_forms(special, x))
    from ..indefinite import is_antiderivative, real_form
    result = real_form(result, f, x)
    if is_antiderivative(result, f, x) is not True:
        return _undecided('the antiderivative %s found did not check' % result)
    return LiIntegral(result, 'found', 'elementary functions and logarithmic integrals')


def li_integrate(f: Expr, x: Symbol) -> LiIntegral:
    """
    The antiderivative of ``f`` in elementary functions and logarithmic
    integrals (``Ei``, ``li``; ``Si``, ``Ci``, ``Shi``, ``Chi`` for the
    pairs of conjugate or opposite arguments), or the proof that there is
    none, for ``f`` in a transcendental elementary tower of exponentials
    and logarithms over ``C(x)`` (trigonometric functions through complex
    exponentials).  See the module docstring for the algorithm and the
    cases it decides; under the time limit of the settings.

    Returns
    =======

    :class:`LiIntegral`: the verdict ``'found'`` with the antiderivative
    (checked by differentiation; with parameters, the cases of their
    isolated values where it is undefined), ``'none'`` (proved: the theorem
    of Singer, Saunders and Caviness and the candidates of every level; not
    given with parameters), or ``'undecided'`` with the reason.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.logarithmic_integrals import li_integrate
    >>> x = symbols('x')
    >>> li_integrate(exp(x)*log(x), x).antiderivative
    exp(x)*log(x) - Ei(x)

    ``exp(x)/log(x)`` and ``log(x)/(x + 1)`` (a dilogarithm) have no such
    antiderivative:

    >>> li_integrate(exp(x)/log(x), x).verdict, li_integrate(log(x)/(x + 1), x).verdict
    ('none', 'none')

    With a parameter, the generic answer and the cases of its special
    values:

    >>> a = symbols('a')
    >>> li_integrate(exp(x)/(x**2 - a), x).antiderivative
    Piecewise((-(-sqrt(a)*exp(sqrt(a))*Ei(-sqrt(a) + x) + sqrt(a)*exp(-sqrt(a))*Ei(sqrt(a) + x))/(2*a), Ne(a, 0)), (Ei(x) - exp(x)/x, True))
    """
    from sympy_extras._timeout import attempt
    found = attempt(lambda: _li_integrate(f, x), settings.timeout, native=True)
    if found is None:
        return _undecided('the time limit was reached')
    if found.antiderivative is None or not any(s != x for s in f.free_symbols):
        return found
    return LiIntegral(_with_cases(found.antiderivative, f, x), found.verdict, found.reason)


def _with_cases(F: Expr, f: Expr, x: Symbol) -> Expr:
    """``F``, an antiderivative of ``f`` for generic values of its
    parameters, with the cases of the isolated values where it is undefined
    and the integrand is not (``Ei(a*x)`` at ``a = 0``, ``Ei(x + sqrt(a))``
    and ``1/sqrt(a)`` at ``a = 0``), the integrand integrated again there
    (:func:`~sympy_extras._special_values.with_special_values`, the
    convention of ``docs/conventions.md``)."""
    from sympy_extras._special_values import defined_problem, replaced_at_point, with_special_values
    from sympy_extras.assumptions.ask import Assumptions
    parameters = sorted((s for s in f.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)

    def at_point(point: dict[Symbol, Expr], assumptions: Assumptions) -> Optional[Expr]:
        return li_integrate(replaced_at_point(f, point), x).antiderivative

    def defined(point: dict[Symbol, Expr]) -> bool:
        return defined_problem(replaced_at_point(f, point), [x])

    return with_special_values(F, parameters, None, at_point, defined, sympy_style=True, keep_unevaluated=False,
                               algebraic_points=True)


def li_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """
    An antiderivative of ``f`` in elementary functions and logarithmic
    integrals found by :func:`li_integrate`, ``None`` when there is none
    or it is not decided.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.logarithmic_integrals import li_antiderivative
    >>> x = symbols('x')
    >>> li_antiderivative(exp(2*x)/(x + 1), x)
    exp(-2)*Ei(2*x + 2)
    >>> li_antiderivative(x/log(x), x)
    Ei(2*log(x))
    """
    return li_integrate(f, x).antiderivative
