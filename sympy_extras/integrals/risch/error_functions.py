r"""
Integration in finite terms with error functions: the antiderivatives
``elementary + Sum(c_i*erf(u_i))`` of the integrands of the Risch algorithm,
or a proof that there is none (Cherry's algorithm over the towers of
:class:`~.risch.DifferentialExtension`).

The theorem
===========

A differential field ``E`` is an *erf-elementary* extension of ``F`` when it
is built from ``F`` by a tower of algebraic, exponential, logarithmic and
error-function extensions (``theta`` with ``D(theta) == D(u)*exp(-u**2)``,
``u`` and ``exp(-u**2)`` in the field below).  The extension of Liouville's
theorem by Singer, Saunders and Caviness [SSC]_ (in the form of Cherry
[Cherry]_, Section 2): if ``f`` in ``F`` (constants algebraically closed) has
an antiderivative in an erf-elementary extension of ``F`` with the same
constants, then::

    f == D(v0) + Sum(c_i*D(v_i)/v_i) + Sum(d_j*D(u_j)*w_j)

with constants ``c_i``, ``d_j``, elements ``v_i``, ``u_j``, ``w_j`` of ``F``
and ``D(w_j)/w_j == -D(u_j**2)``: ``w_j`` is ``exp(-u_j**2)`` up to a
constant, and ``D(u_j)*w_j`` is the derivative of ``sqrt(pi)*erf(u_j)/2``
times that constant.  So ``f`` has such an antiderivative exactly when
``f - Sum(d_j*g_j)`` has an elementary integral over ``F`` for some
constants ``d_j``, the ``g_j == D(u_j)*w_j`` running over the *candidates*
of ``F``: a parametric elementary integration problem
(:func:`~.parametric.elementary_space`).

The candidates
==============

Let ``F = C(x)(t_1, ..., t_n)`` be a transcendental tower whose
exponentials ``t_j == exp(a_j)`` have arguments ``a_j`` free of the
exponentials and whose logarithms and arc-tangents have derivatives free of
them (the trigonometric functions are rewritten through complex
exponentials first).  Then:

1. *the exponentials of the candidates are monomials*: an element ``w`` of
   ``F`` with ``D(w)/w`` the derivative of an element is, up to a constant,
   ``Prod(t_j**n_j)`` times an element free of the exponentials (Risch's
   structure theorem), and ``exp(-u**2) == Prod(t_j**n_j)*const`` with
   ``u**2 + Sum(n_j*a_j)`` a constant ``c`` and no logarithm (a square has an
   even degree in each primitive monomial; ``F`` is purely transcendental
   over ``C(x)``, which is algebraically closed in it): for each *weight*
   ``n`` the ``(c, k, w)`` with ``c - B_n == k*w**2``, ``B_n ==
   Sum(n_j*a_j)``, ``w`` in ``C(x)`` and ``k`` a constant, give the candidate
   ``g == D(w)*Prod(t_j**n_j)`` with integral
   ``exp(c)*sqrt(pi)*erf(sqrt(k)*w)/(2*sqrt(k))``;
2. *finitely many ``c``*: ``c*Q + P`` (``-B_n == P/Q`` in lowest terms) is a
   constant times a square of positive degree only if every root of it is
   double, at a root ``x0`` of ``W == P'*Q - P*Q'``: ``c == -P(x0)/Q(x0)``,
   a root of the resultant ``res_x(c*Q + P, W)``, and ``Q`` must be a square
   itself (``W != 0`` for a nonconstant ``P/Q``);
3. *finitely many weights*: the derivation preserves the decomposition of
   ``F`` into Laurent polynomials in an exponential ``t`` and fractions with
   normal denominators, and each power of ``t`` (its coefficient is twisted
   by ``j*D(a)``, free of the exponentials).  Projecting the identity of
   the theorem on the weight ``n`` (the powers of the exponentials, level by
   level), the candidates of a weight outside the Laurent support of ``f``
   add up to an elementary integral and may be dropped.  The support is
   computed level by level (:func:`_support`).

Error functions in the integrand
================================

An error function ``erf(u)`` of the integrand (``u`` in the tower) is a
primitive monomial ``tau`` on top of the tower with ``D(tau) ==
2*D(u)*exp(-u**2)/sqrt(pi) == b*Prod(t_j**m_j)`` (``erfi(u)`` with
``exp(u**2)``), ``b`` free of the exponentials; ``erfc(u)`` is ``1 -
erf(u)``.  Any number of them:

4. *the candidates do not change*: an element ``w`` of the tower with the
   error functions on top and ``D(w)/w == -D(u**2)`` lies below them (a
   factor of positive degree in a primitive monomial would leave a simple
   pole in ``D(w)/w``), so ``D(u**2)`` lies there too, ``u**2 ==
   Sum(c_j*tau_j) + v``, ``c_j == 0`` (a square has an even degree in each
   ``tau_j``) and ``u`` lies below the error functions;
5. *the weights*: with ``tau_j`` of the weight ``m_j``, the derivation is
   homogeneous of weight zero on the polynomials in the ``tau_j`` over the
   Laurent polynomials in the exponentials (``D(a*tau**k) ==
   D(a)*tau**k + k*a*b*Prod(t_j**m_j)*tau**(k - 1)``).  The projection on
   the polynomial parts in the ``tau_j`` commutes with the derivation (the
   proper fractions in a primitive monomial stay proper under it and under
   products with elements below it), and so does the projection on the
   Laurent parts in the exponentials when the coefficients of the
   monomials ``tau**alpha``, ``alpha != 0``, of ``f`` have no normal
   denominator in the exponentials ``t_j`` with ``m_j != 0``: by induction
   from the highest ``alpha`` down, the parts of ``v0`` normal in those
   exponentials, the only ones whose products with ``Prod(t_j**m_j)`` leak
   into the Laurent parts, vanish (a normal part with a zero derivative is
   zero).  The logarithmic derivatives have the weight zero, so step 3
   holds with the weight ``Sum(alpha_j*m_j) + n`` of ``a*t**n*tau**alpha``;
6. *the error functions are monomials*: no combination
   ``Sum(c_j*D(tau_j))`` is the derivative of an element below them
   (checked by :func:`~.parametric.elementary_space`, :func:`_independent`).

The Fresnel integrals of the integrand are error functions of complex
arguments (:func:`_fresnel_rule`): ``S(z) == ((1 + I)*E(1 + I) + (1 -
I)*E(1 - I))/4`` and ``C(z) == ((1 - I)*E(1 + I) + (1 + I)*E(1 -
I))/4``, ``E(a) == erf(a*sqrt(pi)*z/2)``; the answers are written back
with ``S`` and ``C``.

When every step is complete (the conditions above, the values ``c`` in the
constant field, at most one transcendental constant such as ``pi`` besides
the parameters), the absence of constants ``d_j`` is a proof that ``f``
has no antiderivative in terms of elementary functions and error functions
(in particular no ``erf``, ``erfi``, ``erfc``, Fresnel ``S`` and ``C``
with elementary coefficients).  Otherwise the answer is *undecided*.  The
parameters are generic (transcendental) constants.

Knowles' case: logarithms in the exponents
==========================================

With a logarithm ``log(p)`` in the exponents the candidates are
``D(w)*p**s*exp(B)`` with ``c - B - s*log(p) == k*w**2`` for every integer
``s`` (``exp(-log(x)**2) == D(log(x) - 1/2)*x*exp(-log(x)**2)``), infinitely
many.  Two ways bound them when the logarithms are logarithms of one
linear ``p == a*x + b`` (up to constant factors) [Knowles]_:

- *the substitution* ``p == exp(y)`` (:func:`_logarithmic_substitution`):
  the field and its derivations ``d/dx`` and ``d/dy == (p/a)*d/dx`` have
  the same constants and the same elementary and error-function
  extensions, so ``f`` has an antiderivative with error functions exactly
  when ``p*f/a`` has one in ``y``.  There the powers ``p**s`` are the
  exponentials ``exp(s*y)``, whose weights step 3 bounds, and the
  exponents polynomials in ``y`` (``exp(-1/log(x))/x``,
  ``exp(-log(x)**2)/(x*log(x))``: ``Ei``, no error function;
  ``exp(-log(x + 1)**2)/(x + 2)``);
- *the degree in x* (:func:`_knowles_shifts`, ``p == x``): when the arguments of the
  exponentials and of the error functions are polynomials in ``L ==
  log(x)`` with constant coefficients and ``L`` is the only logarithm,
  the derivation is homogeneous of degree ``-1`` on the Laurent
  polynomials in ``x`` over ``C[L, t_j, 1/t_j, tau_j]``, and the
  candidate of the shift ``s`` has the degree ``s - 1``: only the ``s``
  with ``s - 1`` a degree of the Laurent part of ``f`` in ``x``, or
  ``-1``, matter (the logarithmic derivatives have the degree ``-1``, and
  the normal parts in ``x`` leak into it only: ``N/x == N(0)/x + ...``),
  provided ``f`` has no pole at a polynomial in ``L`` next to an
  exponential or an error function (``L*R`` with a proper ``R`` leaks into
  the polynomial parts): ``exp(-log(x)**4)`` and ``exp(-log(x)**2)/(x +
  1)`` have no antiderivative with error functions.

Beyond the proofs
=================

Answers are also searched where the candidates are not proved complete
(each is checked by differentiation): square completions ``c - B ==
k*w**2`` with ``w`` in the whole tower (``erf(x + exp(x))``), and, with a
logarithm ``log(p)`` in the exponent outside the two cases above, a window
of shifts ``s`` (:func:`_log_shifts`): ``exp(-log(x + 1)**2)``.

Rational powers of a single linear function ``a*x + b`` are integrated in
``u == (a*x + b)**(1/q)`` (:func:`_radical_substitution`): ``f`` has an
antiderivative in terms of elementary functions and error functions
exactly when the integrand in ``u`` has one, so the verdicts carry over
(``exp(-x)/sqrt(x)``, ``cos(x)/sqrt(x)``; ``exp(-x)/x**(1/3)`` has none).

The answers
===========

``k > 0`` gives ``erf``, ``k < 0`` gives ``erfi``, ``k == -I*kappa`` with a
real ``kappa`` (``exp(I*kappa*w**2)``) gives the Fresnel integrals: the
integral of ``D(w)*exp(I*kappa*w**2)`` is ``sqrt(pi/(2*kappa))*(C(z) +
I*S(z))`` with ``z == w*sqrt(2*kappa/pi)``.  A real integrand with a complex
answer (sines and cosines through complex exponentials) is given the real
part of the answer when its imaginary part is constant.  Every answer is
checked by differentiation before it is returned.

This module is original code (no part of it is ported from SymPy).

References
==========

.. [SSC] M. F. Singer, B. D. Saunders, B. F. Caviness, "An extension of
   Liouville's theorem on integration in finite terms", SIAM J. Comput. 14
   (1985) 966-990.
.. [Cherry] G. W. Cherry, "Integration in finite terms with special
   functions: the error function", J. Symbolic Comput. 1 (1985) 283-302.
.. [Knowles] P. H. Knowles, "Integration of a class of transcendental
   Liouvillian functions with error-functions, Part I", J. Symbolic
   Comput. 13 (1992) 525-543; Part II, J. Symbolic Comput. 16 (1993)
   227-241 (Cherry's procedure on a larger class of transcendental
   Liouvillian integrands, logarithms in the exponents among them; the
   bounds used here are proved in this docstring, not transcribed from the
   papers).
.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005 (Chapters 5 and 9, the
   structure theorems).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import exp, log, erf, sin
>>> from sympy_extras.integrals.risch.error_functions import erf_antiderivative, is_erf_elementary
>>> x = symbols('x')
>>> erf_antiderivative(x**2*exp(-x**2), x)
-x*exp(-x**2)/2 + sqrt(pi)*erf(x)/4
>>> erf_antiderivative(exp(-x**2)*erf(x), x)
sqrt(pi)*erf(x)**2/4
>>> erf_antiderivative(sin(x**2), x)
sqrt(2)*sqrt(pi)*fresnels(sqrt(2)*x/sqrt(pi))/2

``exp(-x**2)/x`` (whose integral is the exponential integral
``Ei(-x**2)/2``) and ``exp(-x**2)*log(x)`` have no antiderivative in terms
of elementary functions and error functions:

>>> is_erf_elementary(exp(-x**2)/x, x), is_erf_elementary(exp(-x**2)*log(x), x)
(False, False)
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import I, ImaginaryUnit, Integer, Rational, pi
from sympy_extras.core.parameters import evaluating
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan, cos, sin
from sympy_extras.functions.special.error_functions import (Erf, Erfc, Erfi, FresnelC, FresnelS, erf, erfi, fresnelc,
    fresnels)
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.settings import settings
from .parametric import elementary_space, integrate_unlabeled
from .constants import constant_value
from .risch import TFunc, DifferentialExtension, NonElementaryIntegral, derivation_element, frac_in, unique_dummy
from .tower import RationalFunction, TowerPoly

__all__ = ['ErfIntegral', 'erf_integral', 'erf_antiderivative', 'is_erf_elementary']

#: the powers of the exponentials of the tower, in the order of the tower
Weight = tuple[int, ...]

_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)


@dataclass(frozen=True)
class ErfIntegral:
    """The result of :func:`erf_integral`.

    ``antiderivative`` is an antiderivative in terms of elementary functions
    and error functions (``erf``, ``erfi``, Fresnel integrals), or ``None``;
    ``verdict`` is ``True`` when one was found, ``False`` when none exists
    (a proof: see the module docstring), ``None`` when the question is
    undecided; ``reason`` says why.
    """
    antiderivative: Optional[Expr]
    verdict: Optional[bool]
    reason: str


@dataclass(frozen=True)
class _ErrorFunction:
    """An error function of the integrand, a monomial ``tau`` on top of the
    tower: ``erf(u)`` (``sign == -1``, ``D(tau) == 2*D(u)*exp(-u**2)/sqrt(pi)``)
    or ``erfi(u)`` (``sign == 1``, with ``exp(u**2)``)."""
    node: Expr
    symbol: Dummy
    argument: Expr
    sign: int


@dataclass(frozen=True)
class _Completion:
    """A candidate ``g == D(w)*Prod(t_j**n_j)``, ``n`` the weight, with
    ``c - B_n == k*w**2``: its integral is ``exp(c)`` times the one of
    ``D(w)*exp(-k*w**2)``."""
    weight: Weight
    c: RationalFunction
    k: RationalFunction
    w: RationalFunction
    g: RationalFunction


class _Tower:
    """What the weights need of the tower: the positions of the
    exponentials, their arguments, the weights of the derivatives of the
    error functions on top, and whether the decision is complete."""

    def __init__(self, DE: DifferentialExtension, functions: Sequence[_ErrorFunction],
                 elements: Sequence[RationalFunction]) -> None:
        self.positions: Final[dict[int, int]] = {}
        self.arguments: Final[list[RationalFunction]] = []
        self.shifts: Final[dict[int, Weight]] = {}
        self.reasons: Final[list[str]] = []
        self.size: int = 0
        n = len(DE.T)
        first_function = n - len(functions)
        exponentials: list[Symbol] = []
        for i in range(1, first_function):
            if i <= len(DE.exts) and DE.exts[i - 1] == 'exp':
                self.positions[i] = len(exponentials)
                exponentials.append(DE.T[i])
        self.size = len(exponentials)
        self.exponentials: Final[tuple[Symbol, ...]] = tuple(exponentials)
        for i in range(1, first_function):
            ext = DE.exts[i - 1] if i <= len(DE.exts) else None
            case = DE.cases[i]
            if ext == 'exp':
                argument = DE.extargs[i - 1]
                if argument is None:
                    self.reasons.append('an exponential without its argument')
                    self.arguments.append(_ZERO)
                    continue
                a = RationalFunction.from_expr(argument)
                self.arguments.append(a)
                if a.has(*exponentials):
                    self.reasons.append('the argument %s of an exponential has an exponential' % argument)
            elif ext in ('log', 'atan'):
                if DE.derivation_of(i).has(*exponentials):
                    self.reasons.append('the derivative of the %s %s has an exponential' % (ext, DE.T[i]))
            elif ext == 'tan' or case == 'tan':
                self.reasons.append('a tangent monomial (exponentials hidden in it)')
            else:
                self.reasons.append('a monomial of the kind %s' % case)
        for j, element in enumerate(elements):
            weight = self.weight_of(element)
            if weight is None:
                self.reasons.append('the exponential of %s is not a monomial' % functions[j].node)
                weight = self.zero
            self.shifts[first_function + j] = weight

    @property
    def zero(self) -> Weight:
        return tuple(0 for _ in range(self.size))

    def unit(self, position: int, j: int) -> Weight:
        return tuple(j if i == position else 0 for i in range(self.size))

    def weight_of(self, v: RationalFunction) -> Optional[Weight]:
        """``n`` with ``v == Prod(t_j**n_j)*h``, ``h`` free of the
        exponentials; ``None`` when ``v`` is not such a monomial."""
        out: list[int] = []
        for t in self.exponentials:
            a, d = frac_in(v, t)
            if not a.is_monomial or not d.is_monomial:
                return None
            out.append(a.degree() - d.degree())
        return tuple(out)

    @property
    def complete(self) -> bool:
        return not self.reasons


def _plus(a: Weight, b: Weight) -> Weight:
    return tuple(i + j for i, j in zip(a, b))


def _times(a: Weight, k: int) -> Weight:
    return tuple(k*i for i in a)


def _support(h: RationalFunction, index: int, DE: DifferentialExtension, tower: _Tower) -> set[Weight]:
    """The weights of the candidates which may matter for ``h`` in the field
    ``K_index`` of the levels up to ``index`` (module docstring, step 3):
    the powers of the Laurent parts at the exponentials, through the
    polynomial parts at the primitive levels, with the shifts of the error
    functions on top."""
    zero = tower.zero
    if index == 0 or not h:
        return {zero}
    t = DE.T[index]
    if not h.has(t):
        return _support(h, index - 1, DE, tower)
    num, den = frac_in(h, t, cancel=True)
    out = {zero}
    position = tower.positions.get(index)
    if position is not None:
        # the Laurent part: num/(t**e*den1) == (q + A)/t**e + B/den1
        e = 0
        while e < len(den.rep) and not den.rep[len(den.rep) - 1 - e]:
            e += 1
        te = TowerPoly.monomial(t, e)
        den1 = den.exquo(te) if e else den
        q, r = num.div(den1)
        if e and r:
            q = q + (r*den1.invert(te)).rem(te)
        for j, coefficient in q.terms():
            for w in _support(coefficient, index - 1, DE, tower):
                out.add(_plus(w, tower.unit(position, j - e)))
        return out
    q = num.quo(den)
    shift = tower.shifts.get(index)
    if shift is None:
        for _, coefficient in q.terms():
            out |= _support(coefficient, index - 1, DE, tower)
        return out
    # an error function tau with D(tau) == b*t**m: the weight of
    # a*tau**j is the one of a plus j*m (the derivation is homogeneous of
    # weight zero when tau has the weight m)
    for j, coefficient in q.terms():
        for w in _support(coefficient, index - 1, DE, tower):
            out.add(_plus(w, _times(shift, j)))
    return out


def _polynomial_parts(h: RationalFunction, taus: Sequence[Symbol]) -> dict[tuple[int, ...], RationalFunction]:
    """The coefficients of the polynomial part of ``h`` in the error
    functions ``taus`` (the top of the tower, the last one first), by their
    exponents: the polynomial part in the top one, then in the next one of
    each coefficient, and so on."""
    if not taus:
        return {(): h}
    num, den = frac_in(h, taus[-1], cancel=True)
    out: dict[tuple[int, ...], RationalFunction] = {}
    for j, coefficient in num.quo(den).terms():
        for alpha, c in _polynomial_parts(coefficient, taus[:-1]).items():
            out[alpha + (j,)] = c
    return out


def _junk_free(h: RationalFunction, tower: _Tower) -> bool:
    """Whether the denominator of ``h`` is a monomial in each exponential
    ``t`` of the derivatives ``b*Prod(t_j**m_j)`` of the error functions
    (no normal denominator in ``t``, whose products with ``t**m`` would leak
    into the Laurent parts; the normal parts in the other exponentials stay
    normal: their products with ``b*Prod(t_j**m_j)`` are products with
    elements of the coefficient field, or with monomials below them)."""
    den = h.denominator()
    used = {i for shift in tower.shifts.values() for i, m in enumerate(shift) if m}
    for i, t in enumerate(tower.exponentials):
        if i in used and not frac_in(den, t)[0].is_monomial:
            return False
    return True


# ---------------------------------------------------------------------
# Knowles' case: a logarithm log(x) in the exponents

def _laurent_part(h: RationalFunction, t: Symbol) -> list[tuple[int, RationalFunction]]:
    """The terms ``(j, a_j)`` of the Laurent part of ``h`` in ``t`` (the
    part ``Sum(a_j*t**j)`` of ``h == Sum(a_j*t**j) + B/d``, ``d`` coprime to
    ``t`` and ``deg(B) < deg(d)``)."""
    num, den = frac_in(h, t, cancel=True)
    e = 0
    while e < len(den.rep) and not den.rep[len(den.rep) - 1 - e]:
        e += 1
    te = TowerPoly.monomial(t, e)
    den1 = den.exquo(te) if e else den
    q, r = num.div(den1)
    if e and r:
        q = q + (r*den1.invert(te)).rem(te)
    return [(j - e, coefficient) for j, coefficient in q.terms()]


def _logarithm_of_x(DE: DifferentialExtension, tower: _Tower, arguments: Sequence[RationalFunction]
                    ) -> Optional[Symbol]:
    """The monomial ``L == log(x)`` when the tower is *homogeneous* in
    ``x`` (Knowles' case, module docstring): ``L`` its only logarithm, the
    arguments of the exponentials and of the error functions polynomials in
    ``L`` with constant coefficients, no other monomial; ``None`` otherwise.
    Then the derivation is homogeneous of degree ``-1`` on the Laurent
    polynomials in ``x`` over ``C[L, t_j, 1/t_j, tau_j]`` (``x`` of degree
    one, the monomials of degree zero): ``D(L) == 1/x``,
    ``D(t_j) == D(a_j)*t_j`` and ``D(tau_j) == 2*D(u_j)*exp(-+u_j**2)/sqrt(pi)``
    with ``D(a_j)`` and ``D(u_j)`` in ``C[L]/x``."""
    x = DE.x
    L: Optional[Symbol] = None
    top = len(DE.T) - len(arguments)
    for i in range(1, top):
        ext = DE.exts[i - 1] if i <= len(DE.exts) else None
        if ext == 'log':
            argument = DE.extargs[i - 1]
            if L is not None or argument is None or RationalFunction.from_expr(argument) != \
                    RationalFunction.generator(x):
                return None
            L = DE.T[i]
        elif ext != 'exp':
            return None
    if L is None:
        return None
    others = [x] + [t for t in DE.T[1:] if t != L]
    for a in list(tower.arguments) + list(arguments):
        if a.has(*others) or not a.denominator().is_number:
            return None
    return L


def _knowles_shifts(h: RationalFunction, DE: DifferentialExtension, tower: _Tower,
                    arguments: Sequence[RationalFunction]) -> Optional[set[int]]:
    """The shifts ``s`` of Knowles' candidates ``D(w)*x**s*Prod(t_j**n_j)``
    (``c - B_n - s*log(x) == k*w**2``) which matter for ``h`` (module
    docstring, Knowles' case), or ``None`` when the tower is not
    homogeneous in ``x`` or ``h`` has a pole at a polynomial in ``log(x)``
    in a component of the Laurent parts other than ``t**0*tau**0``.

    The derivation being homogeneous of degree ``-1`` in ``x``, the
    candidate of the shift ``s`` (of degree ``s - 1``) matters only when
    ``s - 1`` is a degree of the Laurent part in ``x`` of ``h`` or ``-1``
    (the degree of the logarithmic derivatives, and of what the normal
    parts in ``x`` leave in the Laurent parts: ``N/x == N(0)/x + ...``)."""
    L = _logarithm_of_x(DE, tower, arguments)
    if L is None:
        return None
    x = DE.x
    n = len(DE.T)
    taus = set(DE.T[n - len(arguments):])
    degrees: set[int] = set()

    def walk(g: RationalFunction, index: int, zero: bool) -> bool:
        if not g:
            return True
        if index == 0:
            degrees.update(j for j, _ in _laurent_part(g, x))
            return True
        t = DE.T[index]
        if not g.has(t):
            return walk(g, index - 1, zero)
        if t in taus:
            num, den = frac_in(g, t, cancel=True)
            return all(walk(c, index - 1, zero and j == 0) for j, c in num.quo(den).terms())
        if t == L:
            num, den = frac_in(g, t, cancel=True)
            q, r = num.div(den)
            if r and not zero:
                # a pole at a polynomial in L next to an exponential or an
                # error function: its derivative leaks into the polynomial
                # parts (L*R)
                return False
            return all(walk(c, index - 1, zero) for _, c in q.terms())
        return all(walk(c, index - 1, zero and j == 0) for j, c in _laurent_part(g, t))

    if not walk(h, n - 1, True):
        return None
    return {d + 1 for d in degrees} | {0}


# ---------------------------------------------------------------------
# the candidates of a weight

def _algebraic_constant(g: Expr) -> bool:
    """``I`` or a square root of an integer (the algebraic generators of
    :class:`~.tower.RationalFunction`)."""
    if isinstance(g, ImaginaryUnit):
        return True
    return isinstance(g, Pow) and isinstance(g.exp, Rational) and g.exp == Rational(1, 2) \
        and isinstance(g.base, Integer)


def _kernels(e: RationalFunction, x: Symbol) -> list[Expr]:
    """The generators of ``e`` which are neither symbols nor algebraic
    numbers (``pi``, ``E``, ``log(2)``)."""
    return [g for g in e.gens if g != x and not isinstance(g, Symbol) and not _algebraic_constant(g)]


def _constant_roots(p: RationalFunction, c: Dummy, variables: Sequence[Expr]
                    ) -> tuple[list[RationalFunction], bool]:
    """The constants ``c0`` with ``p == 0`` at ``c == c0`` (``p`` a
    polynomial in ``c`` over the field of ``variables``, which must vanish
    identically): the factors of degree one in ``c`` and free of the
    variables, over the field of the algebraic numbers of ``p`` (an
    irreducible factor with a variable does not vanish at a constant);
    and whether there are no others (factors of a higher degree in ``c``
    alone, whose roots are not in the field)."""
    from .logderivative import field_factors
    numerator = p.numerator()
    if not numerator:
        return [], False
    if not numerator.has(c):
        return [], True
    poly = TowerPoly.from_element(numerator, c)
    if poly is not None and poly.degree() == 1 and not poly.has(*variables):
        return [-poly.nth(0)/poly.nth(1)], True
    # the transcendental constants as symbols: the factorization goes
    # through expressions
    kernels = sorted({g for g in numerator.gens if g != c and g not in variables and not isinstance(g, Symbol)
                      and not _algebraic_constant(g)}, key=default_sort_key)
    forward: dict[Expr, RationalFunction] = {}
    back: dict[Expr, RationalFunction] = {}
    for g in kernels:
        d = unique_dummy('kernel')
        forward[g] = RationalFunction.generator(d)
        back[d] = RationalFunction.generator(g)
    expr = numerator.xreplace(forward).as_expr() if forward else numerator.as_expr()
    try:
        _, factors = field_factors(expand(expr))
    except (NotImplementedError, BasePolynomialError):
        return [], False
    roots: list[RationalFunction] = []
    complete = True
    for g, _ in factors:
        factor = TowerPoly.from_expr(g, c)
        if back:
            factor = factor.new([a.xreplace(back) for a in factor.rep])
        if factor.degree() <= 0 or factor.has(*variables):
            # a factor without c (zero at special values of the parameters
            # only), or with a variable (no constant root)
            continue
        if factor.degree() == 1:
            roots.append(-factor.nth(0)/factor.nth(1))
        else:
            complete = False
    return roots, complete


def _constant_times_square(e: RationalFunction, variables: Sequence[Expr]
                           ) -> Optional[tuple[RationalFunction, RationalFunction]]:
    """``(k, w)`` with ``e == k*w**2``, ``k`` a constant and ``w`` in the
    field of ``variables`` (a rational function field over the constants),
    or ``None``: the square-free decompositions in the last variable of
    ``e``, the leading coefficient in the others."""
    present = [v for v in variables if e.has(v)]
    if not present:
        return e, _ONE
    v = present[-1]
    num, den = frac_in(e, v, cancel=True)
    w = _ONE
    content = _ONE
    for poly, sign in ((den, -1), (num, 1)):
        lc, factors = poly.sqf_list()
        content = content*lc**sign
        for g, m in factors:
            if m % 2:
                return None
            w = w*g.as_element()**(sign*(m//2))
    inner = _constant_times_square(content, present[:-1])
    if inner is None:
        return None
    k, a = inner
    return k, a*w


def _square_root_constant(P: TowerPoly, Q: TowerPoly) -> Optional[RationalFunction]:
    """The ``c`` (free of ``v``, the generator of ``P``) with ``c*Q + P ==
    LC(P)*w**2`` for a monic polynomial ``w`` in ``v``, ``Q`` free of
    ``v``; ``None`` when there is none (``deg(P)`` odd, or the remainder of
    the square root of ``P/LC(P)`` not of degree zero)."""
    d = P.degree()
    if d % 2:
        return None
    m = d//2
    lc = P.LC()
    monic = [a/lc for a in P.all_coeffs()]
    # w == v**m + Sum(w[i]*v**(m - i)): the coefficient of v**(2*m - i) of
    # w**2 is 2*w[i] + Sum(w[j]*w[i - j], 0 < j < i)
    w = [_ONE]
    for i in range(1, m + 1):
        total = monic[i]
        for j in range(1, i):
            total = total - w[j]*w[i - j]
        w.append(total/2)
    root = TowerPoly.from_list(w, P.gen)
    rest = P - (root*root).mul_ground(lc)
    if rest.degree() > 0:
        return None
    return -rest.nth(0)/Q.nth(0)


def _square_completions(B: RationalFunction, variables: Sequence[Expr]
                        ) -> tuple[list[tuple[RationalFunction, RationalFunction, RationalFunction]], bool]:
    """The ``(c, k, w)`` with ``c - B == k*w**2``, ``w`` not constant in the
    field of ``variables`` (``x`` and the generators of the tower, the
    constants of the others) and ``k`` a constant (module docstring, step
    2), and whether they are all found.  In the last variable ``v`` of
    ``-B == P/Q``: ``Q`` a square, and ``c*Q + P`` a constant times a
    square, with double roots at the roots of ``W == P'*Q - P*Q'`` (the
    derivatives in ``v``) or of degree zero in ``v``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.error_functions import _square_completions
    >>> x = symbols('x')
    >>> _square_completions(RationalFunction.from_expr(-x**2 + x), [x])
    ([(1/4, 1, x - 1/2)], True)
    """
    present = [v for v in variables if B.has(v)]
    if not present:
        return [], True
    v = present[-1]
    P, Q = frac_in(-B, v, cancel=True)
    q_content, q_factors = Q.sqf_list()
    if any(m % 2 for _, m in q_factors):
        return [], True
    # Q == q_content*B0**2
    B0 = _ONE
    for g, m in q_factors:
        B0 = B0*g.as_element()**(m//2)
    roots: list[RationalFunction] = []
    complete = True
    if Q.degree() > 0:
        # w with a numerator free of v: c*Q + P of degree zero, P == alpha*Q
        # + beta, c == -alpha a constant (exp(-1/x**2), w == 1/x)
        alpha, beta = P.div(Q)
        if alpha.degree() <= 0 and beta.degree() <= 0 and beta and not alpha.has(*variables):
            roots.append(-alpha.nth(0))
    W = P.diff()*Q - P*Q.diff()
    if Q.degree() <= 0 and P.degree() > 0:
        # B a polynomial in v: c*Q + P == k*w**2 with w a polynomial in v,
        # whose monic part is the square root of P/LC(P) to the degree
        # deg(P)/2 (its coefficients are fixed by the upper half of those of
        # P, which c does not touch), and c by the remainder, of degree zero
        c0 = _square_root_constant(P, Q)
        if c0 is not None and not c0.has(*variables):
            roots.append(c0)
    elif W.degree() > 0:
        # a numerator with roots in v: they are double roots of c*Q + P,
        # roots of W
        c = unique_dummy('c')
        F = Q.mul_ground(RationalFunction.generator(c)) + P
        found, complete = _constant_roots(F.resultant(W), c, variables)
        roots += [c0 for c0 in found if c0 not in roots]
    out: list[tuple[RationalFunction, RationalFunction, RationalFunction]] = []
    for c0 in roots:
        F0 = Q.mul_ground(c0) + P
        if F0.is_zero:
            continue
        square = _constant_times_square(F0.as_element(), variables)
        if square is None:
            continue
        k, A = square
        k = k/q_content
        w = A/B0
        if not w.has(*variables) or not k:
            continue
        if (c0 - B) != k*w*w:
            # (not expected: the decomposition above is exact)
            complete = False
            continue
        out.append((c0, k, w))
    return out, complete


def _candidates(f: RationalFunction, DE: DifferentialExtension, tower: _Tower, functions: Sequence[_ErrorFunction],
                derivatives: Sequence[RationalFunction], arguments: Sequence[RationalFunction]
                ) -> tuple[list[_Completion], list[str]]:
    """The candidates of the weights of :func:`_support`, without those of
    the error functions of the integrand (their monomials are in the
    tower), and the reasons why the list may be incomplete."""
    x = DE.x
    reasons: list[str] = []
    weights = sorted(_support(f, len(DE.T) - 1, DE, tower))
    top = len(DE.T) - len(functions)
    variables = DE.T[:top]
    knowles = _knowles_shifts(f, DE, tower, arguments)
    out: list[_Completion] = []
    for n in weights:
        if not any(n):
            continue
        B = _ZERO
        monomial = _ONE
        for (index, position), a in zip(sorted(tower.positions.items()), tower.arguments):
            if n[position]:
                B = B + a*n[position]
                monomial = monomial*RationalFunction.generator(DE.T[index])**n[position]
        if any(g != x and g in DE.T for g in B.gens) and knowles is None:
            # exp(-log(x)**2) outside Knowles' case: the shifts x**s are
            # searched in a window only (the arguments of the exponentials
            # with an exponential are refused by _Tower)
            reasons.append('the exponent %s is not a rational function of x' % _in_x(B.as_expr(), DE))
        if len(_kernels(B, x)) > 1:
            reasons.append('several transcendental constants in %s' % B.as_expr())
        completions, complete = _square_completions(B, variables)
        if not complete:
            reasons.append('irrational values of c in the square completion of %s' % B.as_expr())
        shifted = [(c0, k, w, monomial) for c0, k, w in completions]
        # a logarithm log(p) in the exponent: the candidates with the factor
        # p**s, u**2 == c - B - s*log(p) (Knowles), for a window of shifts
        # s (answers only: the window is not proved to be enough)
        for log_index in [i for i in range(1, top) if DE.exts[i - 1] == 'log' and B.has(DE.T[i])]:
            argument = DE.extargs[log_index - 1]
            if argument is None:
                continue
            p = RationalFunction.from_expr(argument)
            shifts = sorted(s for s in knowles if s) if knowles is not None else _log_shifts(f, p, x)
            for shift in shifts:
                B_s = B + RationalFunction.generator(DE.T[log_index])*shift
                for c0, k, w in _square_completions(B_s, variables)[0]:
                    shifted.append((c0, k, w, monomial*p**shift))
        for c0, k, w, factor in shifted:
            g = derivation_element(w, DE)*factor
            if any(tower.shifts[top + i] == n and not (g/d).has(x, *DE.T)
                   for i, d in enumerate(derivatives)):
                continue
            out.append(_Completion(n, c0, k, w, g))
    return out, reasons


def _log_shifts(f: RationalFunction, p: RationalFunction, x: Symbol) -> list[int]:
    """The shifts ``s != 0`` tried for the factor ``p**s`` of a candidate:
    ``-2..2``, and with ``p == x`` one more than the powers of ``x`` in
    ``f`` when its denominator is a monomial in ``x`` (``x**3*exp(-log(x)**2)``
    is ``D(log(x) - 2)*x**4*exp(-log(x)**2)``), up to 12 in size."""
    shifts = {-2, -1, 1, 2}
    if p == RationalFunction.generator(x):
        num, den = frac_in(f, x, cancel=True)
        if den.is_monomial:
            low = den.degree()
            for e, _ in num.terms():
                shifts.add(e - low + 1)
    return sorted(s for s in shifts if s and abs(s) <= 12)


# ---------------------------------------------------------------------
# the integrals of the candidates

def _erf_term(k: Expr, w: Expr) -> Expr:
    """The integral of ``D(w)*exp(-k*w**2)``: ``erf`` for ``k > 0``,
    ``erfi`` for ``k < 0``, the Fresnel integrals for ``k == -I*kappa`` with
    ``kappa`` real, ``sqrt(pi)*erf(sqrt(k)*w)/(2*sqrt(k))`` otherwise (an
    entire function of ``k``)."""
    if k.is_positive is True:
        return mul(sqrt(pi), pow(mul(Integer(2), sqrt(k)), Integer(-1)), erf(mul(sqrt(k), w)))
    if k.is_negative is True:
        minus = mul(Integer(-1), k)
        return mul(sqrt(pi), pow(mul(Integer(2), sqrt(minus)), Integer(-1)), erfi(mul(sqrt(minus), w)))
    kappa = expand(mul(I, k))
    if kappa.is_extended_real is True and kappa.is_zero is False:
        # exp(-k*w**2) == exp(I*kappa*w**2): C(z) + I*S(z), z == w*sqrt(2*|kappa|/pi)
        size = kappa if kappa.is_positive is True else mul(Integer(-1), kappa)
        sign = Integer(1) if kappa.is_positive is True else Integer(-1)
        z = mul(w, sqrt(mul(Integer(2), size, pow(pi, Integer(-1)))))
        return mul(sqrt(mul(pi, pow(mul(Integer(2), size), Integer(-1)))),
                   add(fresnelc(z), mul(sign, I, fresnels(z))))
    return mul(sqrt(pi), pow(mul(Integer(2), sqrt(k)), Integer(-1)), erf(mul(sqrt(k), w)))


def _conjugate(e: Expr) -> Expr:
    """``e`` with ``I`` replaced by ``-I``: the complex conjugate for a real
    ``x`` and real parameters."""
    rule: dict[Basic, Basic] = {I: mul(Integer(-1), I)}
    return e.xreplace(rule).doit()


def _real_part(F: Expr, x: Symbol) -> Optional[Expr]:
    """The real part of ``F`` (a real ``x``, real parameters), when its
    imaginary part is a constant; ``None`` otherwise."""
    from sympy_extras.polys.polytools import cancel
    from sympy_extras.simplify.powsimp import powsimp
    # one exponential in each term (exp(I*a)*exp(I*b) is exp(I*(a + b)), not
    # a product of sines and cosines whose imaginary parts cancel by
    # trigonometric identities only)
    F = powsimp(expand(F))
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Exp):
        e = as_expr(node)
        a = as_expr(e.args[0])
        if not a.has(I):
            continue
        re = expand(mul(Rational(1, 2), add(a, _conjugate(a))))
        im = expand(mul(Rational(1, 2), pow(I, Integer(-1)), add(a, mul(Integer(-1), _conjugate(a)))))
        rule[e] = mul(exp(re), add(cos(im), mul(I, sin(im))))
    E = expand(F.xreplace(rule).doit()) if rule else expand(F)
    conjugate = _conjugate(E)
    real = expand(mul(Rational(1, 2), add(E, conjugate)))
    imaginary = expand(mul(Rational(1, 2), pow(I, Integer(-1)), add(E, mul(Integer(-1), conjugate))))
    if imaginary.has(x) and cancel(imaginary.diff(x)) != Integer(0):
        return None
    return real


# ---------------------------------------------------------------------
# the integrand on the tower

@dataclass(frozen=True)
class _Prepared:
    """The integrand on its tower: ``integrand`` in the field of ``DE``
    (the error functions ``functions`` on top), the symbol standing for
    ``1/sqrt(pi)`` when there are error functions, and ``base``, the tower
    below the error functions."""
    DE: DifferentialExtension
    integrand: RationalFunction
    functions: tuple[_ErrorFunction, ...]
    derivatives: tuple[RationalFunction, ...]
    elements: tuple[RationalFunction, ...]
    rpi: Optional[Dummy]
    base: DifferentialExtension
    arguments: tuple[RationalFunction, ...]


_TRIGONOMETRIC: Final = (Sin, Cos, Tan, Cot, Sec, Csc)


def _constant_function(value: Expr) -> TFunc:
    def function(_: Expr) -> Expr:
        return value
    return function


def _fresnel_rule(f: Expr, x: Symbol) -> tuple[Optional[dict[Basic, Basic]], dict[Expr, Expr]]:
    """The Fresnel integrals of ``f`` through error functions of complex
    arguments, and the values of those in terms of the Fresnel integrals
    (``None`` when an error function does not stay one): with ``E(a) ==
    erf(a*sqrt(pi)*z/2)``, ``E(1 - I) == (1 - I)*(C(z) + I*S(z))`` and
    ``E(1 + I) == (1 + I)*(C(z) - I*S(z))`` (``C(z) + I*S(z)`` is the
    integral of ``exp(I*pi*t**2/2)`` from ``0`` to ``z``), so::

        S(z) == ((1 + I)*E(1 + I) + (1 - I)*E(1 - I))/4
        C(z) == ((1 - I)*E(1 + I) + (1 + I)*E(1 - I))/4
    """
    rule: dict[Basic, Basic] = {}
    values: dict[Expr, Expr] = {}
    plus_i, minus_i = add(Integer(1), I), add(Integer(1), mul(Integer(-1), I))
    for node in f.atoms(FresnelS, FresnelC):
        e = as_expr(node)
        if not e.has(x):
            continue
        z = as_expr(e.args[0])
        plus = erf(mul(plus_i, sqrt(pi), z, Rational(1, 2)))
        minus = erf(mul(minus_i, sqrt(pi), z, Rational(1, 2)))
        if not isinstance(plus, Erf) or not isinstance(minus, Erf):
            return None, {}
        S, C = fresnels(z), fresnelc(z)
        values[plus] = mul(plus_i, add(C, mul(Integer(-1), I, S)))
        values[minus] = mul(minus_i, add(C, mul(I, S)))
        if isinstance(e, FresnelS):
            rule[e] = mul(Rational(1, 4), add(mul(plus_i, plus), mul(minus_i, minus)))
        else:
            rule[e] = mul(Rational(1, 4), add(mul(minus_i, plus), mul(plus_i, minus)))
    return rule, values


def _prepare(f: Expr, x: Symbol) -> tuple[Optional[_Prepared], str]:
    """The tower of ``f`` (module docstring), or ``None`` and the reason."""
    complementary = {as_expr(e): add(Integer(1), mul(Integer(-1), erf(as_expr(as_expr(e).args[0]))))
                     for e in f.atoms(Erfc) if as_expr(e).has(x)}
    if complementary:
        f = f.subs(complementary)
    fresnel, values = _fresnel_rule(f, x)
    if fresnel is None:
        return None, 'a Fresnel integral whose error functions do not separate'
    if fresnel:
        f = f.xreplace(fresnel)
    nodes = sorted((as_expr(e) for e in f.atoms(Erf, Erfi) if as_expr(e).has(x)), key=default_sort_key)
    rpi: Optional[Dummy] = None
    functions: list[_ErrorFunction] = []
    g = f
    if nodes:
        # pi through 1/sqrt(pi), the constant of the derivatives of erf:
        # one transcendental constant
        rpi = Dummy('rpi', positive=True)
        to_rpi: dict[Basic, Basic] = {pi: pow(rpi, Integer(-2))}
        replacements: dict[Basic, Basic] = {}
        for node in nodes:
            symbol = unique_dummy('erf')
            u = as_expr(node.args[0]).subs(to_rpi)
            functions.append(_ErrorFunction(values.get(node, node), symbol, u, -1 if isinstance(node, Erf) else 1))
            replacements[node] = symbol
        g = f.subs(replacements).subs(to_rpi)
    # the exponentials exp(-+u**2) and the arguments u of the error
    # functions in the tower, by fresh parameters s and r
    markers: list[tuple[Dummy, Dummy]] = []
    builder = g
    for function in functions:
        s, r = unique_dummy('s'), unique_dummy('r')
        markers.append((s, r))
        builder = add(builder, mul(s, exp(mul(Integer(function.sign), function.argument**2))), mul(r, function.argument))
    trigonometric = any(as_expr(e).has(x) for e in builder.atoms(*_TRIGONOMETRIC))
    try:
        DE = DifferentialExtension(builder, x, dummy=True, rewrite_complex=True if trigonometric else None)
    except (NotImplementedError, ValueError, BasePolynomialError) as error:
        return None, 'no transcendental tower: %s' % error
    element = DE.fa.as_element()/DE.fd.as_element()
    exponentials: list[RationalFunction] = []
    arguments: list[RationalFunction] = []
    for s, r in markers:
        exponentials.append(element.diff(s))
        arguments.append(element.diff(r))
        element = element.subs(s, _ZERO).subs(r, _ZERO)
    marks = [v for pair in markers for v in pair]
    taus = [function.symbol for function in functions]
    if any(e.has(*marks, *taus) for e in exponentials + arguments) or element.has(*marks):
        return None, 'the error functions are not separated from the tower'
    if not functions:
        return _Prepared(DE, element, (), (), (), None, DE, ()), ''
    assert rpi is not None
    two_rpi = RationalFunction.generator(rpi)*2
    derivatives = tuple(two_rpi*derivation_element(u, DE)*v for u, v in zip(arguments, exponentials))
    T = list(DE.T) + taus
    D = list(DE.D) + [TowerPoly.ground(d, tau) for d, tau in zip(derivatives, taus)]
    fa, fd = frac_in(element, taus[-1], cancel=True)
    top = DifferentialExtension.manual(D, list(DE.exts) + [None]*len(taus), list(DE.extargs) + [None]*len(taus),
                                       list(DE.Tfuncs) + [_constant_function(tau) for tau in taus], DE.backsubs,
                                       DE.x, T, fa, fd)
    top.sincos_args = DE.sincos_args
    top.hyperbolic_args = DE.hyperbolic_args
    return _Prepared(top, element, tuple(functions), derivatives, tuple(exponentials), rpi, DE, tuple(arguments)), ''


def _independent(prepared: _Prepared) -> bool:
    """Whether the error functions of the integrand are algebraically
    independent over the tower below them, so that they are monomials: no
    constants ``c_j``, not all zero, with ``Sum(c_j*D(tau_j))`` the
    derivative of an element of that tower (a primitive ``tau`` with
    ``D(tau) == D(y)`` is ``y`` up to a constant, and elements ``tau_j`` of
    derivatives in a field ``K`` are algebraically dependent over ``K``
    only through such a relation, by the theorem of Ostrowski and Kolchin).
    Tested with the elementary integrals, a larger set: ``False`` means
    undecided."""
    base = _with_integrand(prepared.base, _ZERO)
    S = elementary_space(_ZERO, list(prepared.derivatives), base)
    return S is not None and not any(S.point) and not any(any(b) for b in S.basis)


def _in_x(e: Expr, DE: DifferentialExtension) -> Expr:
    """``e`` with the generators of the tower replaced by their functions
    of ``x``, and the back-substitutions of the tower made."""
    pairs = [(t, value) for t, value in DE.backsubstitutions() if t != value] + list(DE.backsubs)
    return e.subs(pairs) if pairs else e


def _with_integrand(DE: DifferentialExtension, h: RationalFunction) -> DifferentialExtension:
    """A copy of the tower ``DE`` with the integrand ``h``."""
    fa, fd = frac_in(h, DE.T[-1], cancel=True)
    out = DifferentialExtension.manual(DE.D, DE.exts, DE.extargs, DE.Tfuncs, DE.backsubs, DE.x, DE.T, fa, fd)
    out.sincos_args = DE.sincos_args
    out.hyperbolic_args = DE.hyperbolic_args
    return out


def _expanded_arguments(F: Expr) -> Expr:
    """``F`` with the arguments of its error functions expanded when that
    is shorter (``erf(x - pi/2)``, not ``erf(pi*(2*x/pi - 1)/2)``)."""
    rule: dict[Basic, Basic] = {}
    for node in F.atoms(Erf, Erfi):
        e = as_expr(node)
        a = as_expr(e.args[0])
        b = expand(a)
        if b != a and len(str(b)) < len(str(a)):
            rule[e] = erf(b) if isinstance(e, Erf) else erfi(b)
    return F.subs(rule) if rule else F


# ---------------------------------------------------------------------
# radicals of a linear function

def _radical_substitution(f: Expr, x: Symbol) -> Optional[tuple[Expr, Dummy, Expr]]:
    """``(g, u, root)`` when the radicals of ``f`` are rational powers of a
    single linear ``a*x + b``: ``g`` is the integrand in ``u == root ==
    (a*x + b)**(1/q)`` (``x == (u**q - b)/a``, ``dx == q*u**(q - 1)*du/a``),
    ``q`` the common denominator of the exponents; ``None`` otherwise.

    The powers are principal: ``(a*x + b)**(p/q) == u**p`` holds on every
    branch.  ``f`` has an antiderivative in terms of elementary functions
    and error functions exactly when ``g`` has one (``u`` is algebraic over
    ``C(x)`` and ``x`` rational in ``u``), so the verdicts carry over."""
    powers: list[Pow] = []
    for node in f.atoms(Pow):
        if isinstance(node, Pow) and node.base.has(x) and isinstance(node.exp, Rational) \
                and not isinstance(node.exp, Integer):
            powers.append(node)
    if not powers:
        return None
    bases = {node.base for node in powers}
    if len(bases) != 1:
        return None
    base = bases.pop()
    slope = base.diff(x)
    if slope.has(x) or slope.is_zero is not False:
        return None
    q = 1
    for node in powers:
        exponent = node.exp
        if isinstance(exponent, Rational):
            q = q*exponent.q//gcd(q, exponent.q)
    intercept = expand(add(base, mul(Integer(-1), slope, x)))
    u = unique_dummy('u')
    rule: dict[Basic, Basic] = {}
    for node in powers:
        exponent = node.exp
        if isinstance(exponent, Rational):
            rule[node] = pow(u, Integer(exponent.p*(q//exponent.q)))
    g = f.subs(rule)
    g = g.subs(x, mul(add(pow(u, Integer(q)), mul(Integer(-1), intercept)), pow(slope, Integer(-1))))
    g = mul(g, Integer(q), pow(u, Integer(q - 1)), pow(slope, Integer(-1)))
    if g.has(x):
        return None
    for node in g.atoms(Pow):
        if isinstance(node, Pow) and node.base.has(u) and not isinstance(node.exp, Integer):
            return None
    return g, u, pow(base, Rational(1, q))


# ---------------------------------------------------------------------
# logarithms of x: x == exp(y)

def _logarithmic_substitution(f: Expr, x: Symbol) -> Optional[tuple[Expr, Dummy, Expr]]:
    """``(g, y, log(p))`` when the logarithms of ``f`` are logarithms of
    ``c*p``, ``p == a*x + b`` one linear function and ``c`` constants, and
    the powers of ``p`` (or of ``x`` when ``b == 0``) with exponents which
    are not integers are powers of ``p`` itself: ``g`` is the integrand in
    ``y == log(p)`` (``x == (exp(y) - b)/a``, ``dx == exp(y)*dy/a``,
    ``log(c*p) == log(c) + y``, ``p**r == exp(r*y)``); ``None`` otherwise.

    The fields ``C(x, log(p), ...)`` with ``D == d/dx`` and ``C(exp(y), y,
    ...)`` with ``d/dy == (p/a)*d/dx`` are the same field, with the same
    constants and the same exponential, logarithmic and error-function
    extensions (``d/dy(theta) == (p/a)*d/dx(theta)``), so ``f`` has an
    antiderivative in terms of elementary functions and error functions
    exactly when ``g == p*f/a`` has one in ``y``: the verdicts carry over.
    In ``y`` the exponents ``-log(x)**2`` of Knowles' case are polynomials
    in ``y`` and the powers ``p**s`` of his candidates the exponentials
    ``exp(s*y)``, whose weights the theorem of the module docstring bounds."""
    logs = sorted((as_expr(e) for e in f.atoms(Log) if as_expr(e).has(x)), key=default_sort_key)
    if not logs:
        return None
    first = expand(as_expr(logs[0].args[0]))
    slope = first.diff(x)
    if slope.has(x) or slope.is_zero is not False:
        return None
    # p == x + b/a, the monic linear function: log(first) == log(a) + y
    p = expand(mul(first, pow(slope, Integer(-1))))
    y = unique_dummy('y')
    rule: dict[Basic, Basic] = {}
    for node in logs:
        c = mul(as_expr(node.args[0]), pow(p, Integer(-1)))
        if c.has(x) or c.is_zero is not False:
            return None
        rule[node] = y if c == Integer(1) else add(log(c), y)
    for power in f.atoms(Pow):
        if isinstance(power, Pow) and power.base.has(x) and not isinstance(power.exp, Integer):
            if power.exp.has(x) or expand(power.base) != p:
                return None
            rule[power] = exp(mul(power.exp, y))
    g = f.xreplace(rule)
    intercept = expand(add(p, mul(Integer(-1), x)))
    g = mul(g.subs(x, add(exp(y), mul(Integer(-1), intercept))), exp(y))
    if g.has(x):
        return None
    return g, y, log(p)


# ---------------------------------------------------------------------
# the decision

@evaluating
def erf_integral(f: ExprLike, x: Symbol) -> ErfIntegral:
    """
    The integral of ``f`` in terms of elementary functions and error
    functions, decided (module docstring): :class:`ErfIntegral` with the
    antiderivative, or the verdict that there is none, or that the
    question is undecided, and the reason.

    Parameters
    ==========

    f : Expr
        A function of ``x`` built from rational functions, exponentials,
        logarithms, trigonometric and hyperbolic functions (the integrands
        of :func:`~.risch.risch_integrate`), and ``erf``, ``erfc`` and
        ``erfi`` of elements of that field.
    x : Symbol

    Returns
    =======

    ErfIntegral
        ``verdict`` ``True`` with the antiderivative, ``False`` when no
        antiderivative in terms of elementary functions and error functions
        exists (proved by the extension of Liouville's theorem of Singer,
        Saunders and Caviness, with the candidates of Cherry's algorithm
        complete), ``None`` when undecided (a tower outside the conditions of
        the module docstring, irrational values in the square completions,
        or a step of the Risch algorithm which is not implemented).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.risch.error_functions import erf_integral
    >>> x = symbols('x')
    >>> erf_integral(exp(-x**2)/x**2, x).antiderivative
    -sqrt(pi)*erf(x) - exp(-x**2)/x
    >>> r = erf_integral(exp(-x**2)/(exp(x) + 1), x)
    >>> r.verdict, r.reason
    (False, 'no constants d_j with f - Sum(d_j*g_j) elementary for the 1 candidates')

    References
    ==========

    .. [SSC] M. F. Singer, B. D. Saunders, B. F. Caviness, "An extension of
       Liouville's theorem on integration in finite terms", SIAM J. Comput.
       14 (1985).
    .. [Cherry] G. W. Cherry, "Integration in finite terms with special
       functions: the error function", J. Symbolic Comput. 1 (1985).
    """
    f_ = to_expr(f)
    if not f_.has(x):
        return ErfIntegral(mul(f_, x), True, 'a constant')
    found = _substituted(f_, x, _radical_substitution(f_, x))
    if found.verdict is None:
        # Knowles' case: log(x) in the exponents, decided in y == log(x)
        logarithmic = _substituted(f_, x, _logarithmic_substitution(f_, x))
        if logarithmic.verdict is not None:
            return logarithmic
    return found


def _substituted(f_: Expr, x: Symbol, substitution: Optional[tuple[Expr, Dummy, Expr]]) -> ErfIntegral:
    """:func:`_erf_integral` of ``f_``, or of ``g`` in ``u`` for the
    substitution ``(g, u, value)`` (``u == value``, a function of ``x``,
    ``g*du == f_*dx``), the antiderivative brought back and checked."""
    if substitution is None:
        return _erf_integral(f_, x)
    g, u, value = substitution
    found = _erf_integral(g, u)
    if found.antiderivative is None:
        return ErfIntegral(None, found.verdict, '%s (in %s == %s)' % (found.reason, u, value))
    total = found.antiderivative.subs(u, value)
    from ..indefinite import is_antiderivative
    if is_antiderivative(total, f_, x) is not True:
        return ErfIntegral(None, None, 'the antiderivative found does not check: %s' % total)
    return ErfIntegral(total, True, found.reason)


def _erf_integral(f_: Expr, x: Symbol) -> ErfIntegral:
    """:func:`erf_integral` of an integrand without radicals."""
    prepared, why = _prepare(f_, x)
    if prepared is None:
        return ErfIntegral(None, None, why)
    DE = prepared.DE
    tower = _Tower(DE, prepared.functions, prepared.elements)
    reasons = list(tower.reasons)
    if prepared.rpi is not None:
        # pi became the parameter rpi: the tower took it for independent of
        # the other transcendental constants (E, log(2)), which no theorem
        # proves; Schanuel's conjecture does when they are exponentials of
        # algebraic numbers or logarithms of primes (with I*pi, they are
        # the exponentials and the logarithms of Q-linearly independent
        # numbers: settings.assume_schanuel, on by default)
        elements = [prepared.integrand, *prepared.elements, *(DE.derivation_of(i) for i in range(1, len(DE.T)))]
        constants = {g for e in elements for g in _kernels(e, x) if g not in DE.T}
        if constants:
            from . import constants as _constants
            if settings.assume_schanuel and all(_constants._schanuel_atom(g) for g in constants):
                _constants.schanuel_uses += 1
            else:
                reasons.append('pi with the constants %s' % ', '.join(sorted(str(g) for g in constants)))
    if prepared.functions:
        taus = [function.symbol for function in prepared.functions]
        if not all(_junk_free(coefficient, tower)
                   for alpha, coefficient in _polynomial_parts(prepared.integrand, taus).items() if any(alpha)):
            reasons.append('a normal denominator in the exponentials next to the error function')
    try:
        if prepared.functions and not _independent(prepared):
            reasons.append('the error functions %s are not proved independent'
                           % ', '.join(str(function.node) for function in prepared.functions))
        candidates, more = _candidates(prepared.integrand, DE, tower, prepared.functions, prepared.derivatives,
                                       prepared.arguments)
        reasons += more
        S = elementary_space(prepared.integrand, [c.g for c in candidates], DE)
    except (NotImplementedError, BasePolynomialError, ValueError) as error:
        return ErfIntegral(None, None, 'the parametric integration failed: %s' % error)
    if S is None:
        if reasons:
            return ErfIntegral(None, None, 'no answer found, undecided: %s' % '; '.join(reasons))
        # the extension of Liouville's theorem (Singer, Saunders, Caviness;
        # Cherry): the candidates are complete, and no combination of them
        # leaves an elementary integral
        return ErfIntegral(None, False, 'no constants d_j with f - Sum(d_j*g_j) elementary for the %d candidates'
                           % len(candidates))
    h = prepared.integrand
    terms: list[Expr] = []
    for d, candidate in zip(S.point, candidates):
        if not d:
            continue
        h = h - d*candidate.g
        terms.append(mul(d.as_expr(), exp(candidate.c.as_expr()),
                         _erf_term(candidate.k.as_expr(), _in_x(candidate.w.as_expr(), DE))))
    try:
        ans, rest = integrate_unlabeled(h.as_expr(), _with_integrand(DE, h))
    except (NotImplementedError, BasePolynomialError, ValueError) as error:
        return ErfIntegral(None, None, 'the elementary part was not integrated: %s' % error)
    if isinstance(rest, NonElementaryIntegral) or rest != Integer(0):
        return ErfIntegral(None, None, 'the elementary part was not integrated')
    # (the exponentials of numbers as numbers: the ExponentialAtom of the
    # constants of the parametric problem, exp(1/4) in the coefficient of
    # erf(sqrt(2)*x + 1/2))
    total = constant_value(add(ans, *terms))
    back: dict[Basic, Basic] = {function.symbol: function.node for function in prepared.functions}
    if prepared.rpi is not None:
        back[prepared.rpi] = pow(pi, Rational(-1, 2))
    if back:
        total = total.subs(back)
    total = _expanded_arguments(total)
    if total.has(I) and not f_.has(I):
        real = _real_part(total, x)
        if real is not None:
            total = real
    from ..indefinite import is_antiderivative
    if is_antiderivative(total, f_, x) is not True:
        return ErfIntegral(None, None, 'the antiderivative found does not check: %s' % total)
    return ErfIntegral(total, True, 'elementary and error functions')


def erf_antiderivative(f: ExprLike, x: Symbol) -> Optional[Expr]:
    """
    An antiderivative of ``f`` in terms of elementary functions and error
    functions (``erf``, ``erfi``, the Fresnel integrals) by
    :func:`erf_integral`; ``None`` when there is none or the question is
    undecided.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.risch.error_functions import erf_antiderivative
    >>> x = symbols('x')
    >>> erf_antiderivative(exp(x**2), x)
    sqrt(pi)*erfi(x)/2
    >>> erf_antiderivative(exp(-x**2 + x), x)
    sqrt(pi)*exp(1/4)*erf(x - 1/2)/2
    """
    return erf_integral(f, x).antiderivative


def is_erf_elementary(f: ExprLike, x: Symbol) -> Optional[bool]:
    """
    Whether ``f`` has an antiderivative in terms of elementary functions and
    error functions: ``True`` (one was found), ``False`` (proved: there is
    none), ``None`` (undecided); see :func:`erf_integral`.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.integrals.risch.error_functions import is_erf_elementary
    >>> x = symbols('x')
    >>> is_erf_elementary(exp(-x**2)*log(x), x)
    False
    >>> is_erf_elementary(1/log(x), x)
    False
    """
    return erf_integral(f, x).verdict
