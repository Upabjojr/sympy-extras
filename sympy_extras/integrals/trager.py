r"""Trager's algorithm for the integration of algebraic functions, in the
case of a quadratic extension: integrands rational in `x` and in
`y = \sqrt{P(x)}`.

The integrand is written `A(x) + B(x) y` with `A`, `B` rational in `x`,
and `y = d w` with `w^2 = Q` squarefree (`d` collects the repeated factors
of `P`); `A` is integrated by the rational algorithms and `B d w` by the
three steps of Trager's algorithm on the curve `w^2 = Q(x)`
[Trager]_, [Bronstein]_:

1. **Hermite reduction.** The differential `M/(D w)\,dx` has its poles
   at the roots of `D`. A factor `V^k` of `D` with `V` squarefree and
   coprime to `Q` (unramified points) is reduced by subtracting the
   derivative of `S w/V^{k-1}` with `S` found modulo `V` by a Bézout
   computation, down to `k = 1`; a factor `V^k` with `V | Q` (ramified
   points, where the differential has a pole of even order and no
   residue) is reduced by the derivative of `S w/V^k` down to `k = 0`.
   Then the derivative of `S w` with `S` a polynomial lowers the degree
   of the polynomial part of the numerator below `\deg Q - 1`. What is
   left, `r/(D w)`, has simple poles at the finite points; a pole of
   order two or more at infinity (a numerator of degree at least
   `\lfloor \deg Q/2 \rfloor`) cannot be removed by any function of the
   field, so the integral is then not elementary.
2. **Residues.** The residue at the point `(a, w_a)` above a root `a` of
   `D` is `r(a)/(D'(a) w_a)`; the residues are the roots of the
   Rothstein–Trager resultant `\operatorname{Res}_x(D, r^2 - z^2 D'^2 Q)`
   and, for `\deg Q` even, the two points at infinity carry the residues
   `\mp \operatorname{lc}(r)/\sqrt{\operatorname{lc}(Q)}` when `\deg r =
   \deg Q/2 - 1`. The residues which are rational multiples of one
   another form a class with the divisor `\Delta = \sum_P (\rho_P/\rho) P`
   of degree zero.
3. **The logarithmic part.** The class contributes `(\rho/n) \log F` to
   the integral when `n \Delta` is the divisor of a function `F`; `F =
   (u + v w)/\prod G_j^{n q_j}` with `u`, `v` polynomials found by linear
   algebra: `u + v w` must vanish to order `2 n q_j` at the points with
   residue `q_j \rho` (the points above the roots of `G_j`, on the branch
   `w \equiv W_j \pmod{G_j}`) and have bounded pole orders at the points
   at infinity, which is a homogeneous linear system once `w` is lifted
   to a polynomial modulo `G_j^{2 n q_j}` by Newton's iteration and
   expanded in `1/x` at infinity. The multiples `n` of the common
   denominator of the `q_j` are tried in turn; on a curve of genus one
   over the rationals with rational residues the search stops at twelve
   times the denominator by Mazur's theorem, and its failure proves the
   integral not elementary.

Residues which are not rational multiples of one another are first
treated as independent classes. When that leaves the integral undecided
(a class without a function within twelve multiples, residues dependent
over the rationals), the remainder, rational coefficients, goes to the
algorithm of the roots of index `n` below with `n = 2`
(:func:`_square_root_as_index_two`): Trager's general form over a basis
of the span of the residues, with the orders of the divisors found by
their reductions modulo primes, which decides the torsion. The closed
forms of the residues there have ten seconds (fields of degree twelve
from nested radicals); residues without closed forms in a field of degree
at most twelve are taken over the exact splitting field of the residue
polynomial (:func:`_splitting_verdict`, degree at most 24), where a divisor
which is not torsion, or a torsion one with a nonzero differential of the
first kind, proves the integral nonelementary. Integrands with
parameters go through the Hermite reduction, and their logarithmic part
through the general curves.

**Roots of index** `n \geq 3`, `y = P^{1/n}` with `P` squarefree over the
rationals, are integrated by components: `\{1, y, \ldots, y^{n-1}\}` is
an integral basis of the curve `y^n = P` (the affine curve is smooth)
and the derivative of `R y^k` stays in the component `y^k`, so `f =
\sum_k A_k y^k` splits into the differentials `A_k y^k\,dx`, each
elementary or not on its own (the automorphism `y \mapsto \zeta y`
multiplies it by `\zeta^k`). A component is first tried as a Risch
differential equation for the rational `R`; otherwise it goes through
the three steps on the curve `y^n = P` (a component with `\gcd(k, n) >
1` is one of the smaller index `n/\gcd(k, n)`, the square root case
above for `n/\gcd(k, n) = 2`):

1. **Hermite reduction.** `M y^k/(D P^j)\,dx` with a factor `V^e` of `D`
   coprime to `P` is lowered by `S y^k/V^{e-1}`, a factor `V^e` dividing
   `P` (the ramified points, where the pole has order `n e - k + 1` and
   no residue) by `S y^k/V^e` down to `e = 0`, the factor `P^j` by `S
   y^k/P^{j-1}` down to `j = 1` (where the differential has no pole at
   the ramified points), and the polynomial part `q y^k/P` by `c x^i
   y^k` while `\deg q \geq \deg P - 1`. What is left, with `\deg q \leq
   \deg P - 2`, has simple poles at the finite points; a pole of order
   two or more at a point at infinity (its order is `-e (\deg q + 1 -
   \deg P + k \deg P/n) - 1` with `e = n/\gcd(n, \deg P)`) is removed by
   no function of the field, so the integral is then not elementary.
2. **Residues.** The residue at the place `(a, y_a)` above a root `a`
   of `D` is `M(a) y_a^k/(D'(a) P(a))`, so the `n`-th powers of the
   residues are the roots of `\operatorname{Res}_x(D, \tau D'^n P^{n-k} -
   M^n)` and the residues at the `n` places above `a` are the `n`-th
   roots of one of them, the branch `y \equiv W \pmod G` of each place
   recovered from `y^k \equiv \rho D' P/M`. The `n` points at infinity
   carry residues only when `n` divides `\deg P` (`-s^k \kappa` at the
   point where `y \sim s x^{\deg P/n}`, `\kappa` a coefficient of the
   expansion of the differential in `1/x`). The number field of the
   residues (of degree at most twelve, the norms of the residues of
   degree at most two: beyond, the roots are nested radicals) is the
   field of the linear algebra. Beyond these limits the integral is
   only proved not elementary when it is not, through one orbit of
   places whose residues span a direct summand of the residues (Kummer
   theory, checked modulo a prime), over the field of that orbit alone
   (:func:`_orbit_verdict`).
3. **The logarithmic part.** For each orbit `Q_0, \ldots, Q_{n-1}` of
   places under `y \mapsto \zeta y` (the residues `\rho \zeta^{lk}`), a
   function `v` with divisor `m (Q_0 - \sum_l Q_l/n)` is searched for
   `m = n t` with `t` a possible order of a torsion point, as `U/G^{m/n}` with `U
   = \sum_i U_i(x) y^i` vanishing to order `m` on the branch of `Q_0`
   (the branch lifted modulo `G^m` by Hensel's iteration) and its poles
   at infinity bounded by the degrees of the `U_i`; the orbit
   contributes `\sum_l (\rho_l/m) \log v(x, \zeta^l y)` with `\rho_l`
   the residue where `v(x, \zeta^l y)` vanishes, the classical resolvent
   form whose real part is the answer in logarithms and arctangents.
   When the residues of different orbits are dependent over the
   rationals, or an orbit is not torsion by itself, Trager's general
   form is searched instead: over a basis `\beta_j` of the rational
   span of the residues the residue divisor is `\sum_j \beta_j D_j`
   with each `D_j` of degree zero, and `D_j` with `m_j D_j` principal
   contributes `(\beta_j/m_j) \log u_j`. The differential minus the
   logarithmic derivatives found is checked to vanish exactly on the
   curve (what would be left is a differential of the first kind, whose
   integral is not elementary).

   **The torsion test.** A divisor reduced modulo a prime `p >= 3` of the
   field of the residues, unramified and of residue degree one, where
   the curve and the places have good reduction, has the order of the
   divisor when the divisor is torsion (the reduction is injective on
   the torsion of the Jacobian: Katz 1981). That order divides the order
   of the Jacobian over `GF(p)` and the bound `M` of
   :mod:`.superelliptic` on the torsion over the field (from the numbers
   of points of the curve modulo good primes). So the order of `D_j` is
   found by the linear algebra over the prime field, and only that
   order is tried over the field of the residues; two reductions of
   different orders, a reduction of none of the possible orders, or a
   divisor not principal at that order prove `D_j` not torsion and the
   integral not elementary. Without such a prime, the divisors of `M`
   are tried over the field, and without `M` (a curve of large genus,
   whose points are not counted) the multiples up to twelve: a failure
   is then left undecided, never answered.

   **Parameters.** With symbolic parameters the Hermite reduction runs
   over `\mathbb{Q}(a, \ldots)` (generic values). When the norms of the
   residues are rational functions of the parameters whose `n`-th roots
   become rational after `a = \delta^N`, the logarithmic part is found
   over `K(\delta, \ldots)`, `K` a number field, with the orders of the
   residue divisors of a good specialization (injective on the torsion),
   and `\delta = a^{1/N}` gives the antiderivative for every `a`;
   otherwise the verdict at values of the parameters where the reduced
   differential specializes well decides the generic integral when it is
   not elementary there (see :func:`_parametric_component`).

The module works on the objects of the core and imports no SymPy: the
polynomials are the dense ones of :mod:`sympy_extras.polys.polyclasses`
over the typed domains (``QQ``, the number fields of
:class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField` with a
primitive element of the constants, the fields of rational functions of
the parameters, ``EX`` for other constants), the rational parts are
those of :mod:`sympy_extras.integrals.risch.rationaltools`, the Risch
differential equation that of :mod:`sympy_extras.integrals.risch.rde`,
the several and nested radicals go to
:mod:`sympy_extras.integrals.curves`. :mod:`.trager_sympy` is its face on
SymPy objects.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.trager import trager_antiderivative
>>> x = symbols('x')
>>> trager_antiderivative(x/sqrt(x**4 + 1), x)
log(x**2 + sqrt(x**4 + 1))/2

References
==========

.. [Trager] B. M. Trager, *Integration of algebraic functions*, PhD
   thesis, MIT, 1984, chapters 2 and 3.
.. [Bronstein] M. Bronstein, *Symbolic integration tutorial*, ISSAC
   1998, section 4 (algebraic functions); *Symbolic Integration I*,
   Springer, 2005, section 2.5 (the Hermite reduction).
.. [Davenport] J. H. Davenport, *On the integration of algebraic
   functions*, Lecture Notes in Computer Science 102, Springer, 1981.
.. [Mazur] B. Mazur, *Modular curves and the Eisenstein ideal*, Publ.
   Math. IHÉS 47 (1977), the torsion of elliptic curves over the
   rationals.
"""
from __future__ import annotations

import functools
import itertools
import math
import random
from fractions import Fraction
from typing import Callable, Final, Generic, Optional, Sequence, TypeVar

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras._numeric import reliable_complex, reliable_value
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import evalf, numeric_value
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import Derivative, diff, expand, expand_mul
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, ImaginaryUnit, Integer, Rational, number_from_fraction
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Im, Re, Sign
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.functions.elementary.trigonometric import atan
from sympy_extras.functions.special.delta_functions import DiracDelta
from sympy_extras.polys import densebasic
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.expressiondomain import EX
from sympy_extras.polys.domains.fractionfield import FracElement, FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing, SparsePolynomialRing
from sympy_extras.polys.euclidtools import dup_resultant
from sympy_extras.polys.numberfields.minpoly import minimal_polynomial_coeffs
from sympy_extras.polys.numberfields.qqbar import Algebraic, algebraic_roots, primitive_element
from sympy_extras.polys.polyclasses import DensePoly
from sympy_extras.polys.polyerrors import BasePolynomialError, NotInvertible
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.rings import PolyElement
from sympy_extras.polys.polytools import Poly, cancel, factor, factor_list
from sympy_extras.polys.polyutils import dict_from_expr
from sympy_extras.settings import settings
from sympy_extras.simplify.powsimp import powdenest
from sympy_extras.simplify.radsimp import fraction

from .logsums import (lifted, logarithm_sum, poly_expr, root_field, rootsum_choice, rootsum_form, smallest_scaling,
                      trace_of_fraction, written_explicitly)

__all__ = ['trager_antiderivative', 'trager_reduce', 'hermite_reduce_algebraic', 'is_nonelementary_algebraic',
           'rootsum_antiderivative']

T = TypeVar('T')
U = TypeVar('U')

#: an element of a number field: its coordinates in the powers of the
#: generator, highest first
Number = list[Fraction]

#: the reduction of an algebraic integrand on a general curve: ``(F, h)``
#: with ``f == F' + h``, or ``None``
CurveReducer = Callable[[Expr, Symbol], Optional[tuple[Expr, Expr]]]

#: the multiples of the denominator of the residue divisor tried for the
#: torsion order: complete on a curve of genus one over the rationals
#: (Mazur: the torsion of an elliptic curve over Q has order at most 12)
_TORSION_BOUND: Final[int] = 12

#: the largest degree of the number field of the constants and of the
#: residues of a square root (the primitive element of many radicals)
_MAX_FIELD_DEGREE: Final[int] = 32

_FAILURES: Final = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError,
                    ArithmeticError)

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

_COUNTER: Final = itertools.count()


def _fresh(name: str, real: bool = False, positive: bool = False) -> Dummy:
    """A dummy with a name of its own: the typed polynomials identify
    their variables by name."""
    label = '_trager_%s_%d' % (name, next(_COUNTER))
    if positive:
        return Dummy(label, positive=True)
    if real:
        return Dummy(label, real=True)
    return Dummy(label)


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the subtrees of ``rule`` replaced, the rebuilt nodes
    evaluated."""
    if not rule:
        return e
    return as_expr(e._xreplace_evaluated(rule))


def _pows(e: Expr) -> list[Pow]:
    """The powers in ``e``."""
    return [node for node in e.atoms(Pow) if isinstance(node, Pow)]


def _half_integer(node: Pow) -> bool:
    exponent = node.exp
    return isinstance(exponent, Rational) and exponent.q == 2


def _exponent(node: Pow) -> Rational:
    exponent = node.exp
    if not isinstance(exponent, Rational):
        raise TypeError('%s has no rational exponent' % (node,))
    return exponent


def _symbols(e: Expr) -> list[Symbol]:
    return sorted((s for s in e.free_symbols if isinstance(s, Symbol)), key=str)


def _powers_of(e: Expr, y: Symbol) -> dict[int, Expr]:
    """The coefficients of the powers of ``y`` in the polynomial ``e``
    (expanded); ``ValueError`` when ``e`` is not a polynomial in ``y``."""
    collected: dict[int, list[Expr]] = {}
    for term in Add.make_args(expand(e)):
        k = 0
        rest: list[Expr] = []
        for factor_ in Mul.make_args(term):
            if factor_ == y:
                k += 1
            elif isinstance(factor_, Pow) and factor_.base == y and isinstance(factor_.exp, Integer) \
                    and factor_.exp.p >= 0:
                k += factor_.exp.p
            elif factor_.has(y):
                raise ValueError('%s is not a polynomial in %s' % (e, y))
            else:
                rest.append(factor_)
        collected.setdefault(k, []).append(mul(*rest))
    return {k: add(*terms) for k, terms in collected.items()}


# ---------------------------------------------------------------------------
# Number fields and the fields of the computation

class _UnorderedField(AlgebraicField):
    """A number field as the ground of polynomials whose fractions are
    reduced: no element counts as negative (the sign normalisation of the
    denominators is skipped)."""

    def is_negative(self, a: list[Fraction]) -> bool:
        return False


def _algebraic_number(e: Expr) -> Optional[Algebraic]:
    """The algebraic number ``e`` (a constant built from rationals, ``I``
    and radicals), the root of its minimal polynomial nearest to its
    numerical value; ``None`` when it is not one."""
    if e == I:
        return Algebraic.imaginary_unit()
    if isinstance(e, Rational):
        return Algebraic.from_rational(Fraction(e.p, e.q))
    try:
        coefficients = minimal_polynomial_coeffs(e)
        value = complex(evalf(e, 30))
    except _FAILURES:
        return None
    candidates = [(abs(complex(r) - value), r) for r in algebraic_roots(coefficients)]
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    if len(candidates) > 1 and candidates[1][0] < 1e-12 * (1 + abs(value)):
        return None
    return candidates[0][1]


def _horner(coefficients: Sequence[Fraction], point: Number, K: AlgebraicField) -> Number:
    """The polynomial (rational coefficients, highest degree first) at the
    element ``point`` of ``K``."""
    result = K.zero
    for c in coefficients:
        result = K.add(K.mul(result, point), K.from_rational(Fraction(c)))
    return result


class _NumberField:
    """``QQ(theta)`` generated by algebraic constants ``generators``, with
    each one as an element (``coordinates``) and as a polynomial in the
    symbol ``theta`` (``forms``), and ``theta`` as an expression in them
    (``theta = g_1 + c_2 g_2 + ...``, the primitive elements of
    :func:`~sympy_extras.polys.numberfields.qqbar.primitive_element`);
    ``ArithmeticError`` when a generator is not algebraic or the degree
    exceeds ``bound``."""

    def __init__(self, generators: Sequence[Expr], bound: int = _MAX_FIELD_DEGREE) -> None:
        self.theta: Final[Symbol] = _fresh('theta')
        values: list[Algebraic] = []
        for g in generators:
            value = _algebraic_number(g)
            if value is None:
                raise ArithmeticError('%s is not an algebraic number' % (g,))
            values.append(value)
        gamma = values[0]
        gamma_expr = generators[0]
        coordinates: list[Number] = [[Fraction(1), Fraction(0)]]
        for g, value in zip(generators[1:], values[1:]):
            new, p, q = primitive_element(gamma, value)
            if new.degree > bound:
                raise ArithmeticError('the field of the constants is too large')
            K = AlgebraicField([Fraction(c, new.minpoly[0]) for c in new.minpoly], self.theta)
            gamma_in_new = _horner(p, K.alpha, K)
            coordinates = [_horner(c, gamma_in_new, K) for c in coordinates] + [_horner(q, K.alpha, K)]
            c = 0
            if new != gamma:
                c = next(k for k in range(1, 4 * gamma.degree * value.degree + 2) if gamma + k * value == new)
            gamma, gamma_expr = new, add(gamma_expr, mul(Integer(c), g))
        if gamma.degree > bound:
            raise ArithmeticError('the field of the constants is too large')
        minpoly = [Fraction(c, gamma.minpoly[0]) for c in gamma.minpoly]
        self.field: Final[AlgebraicField] = _UnorderedField(minpoly, self.theta)
        self.degree: Final[int] = len(minpoly) - 1
        self.theta_expr: Final[Expr] = gamma_expr
        self.coordinates: Final[dict[Expr, Number]] = {
            g: self.field.convert(element, self.field) for g, element in zip(generators, coordinates)}
        self.forms: Final[dict[Basic, Basic]] = {g: self.field.to_expr(element) for g, element in
                                                 zip(generators, coordinates)}


class _Field(Generic[U]):
    """A field of the computation (``domain``) with the conversion of the
    expressions of its elements: through the forms of the constants in
    the generator of a number field (``number_field``), whose elements
    are written back in the constants."""

    def __init__(self, domain: Domain[U], number_field: Optional[_NumberField], parameters: list[Symbol],
                 rationals: bool) -> None:
        self.domain: Final[Domain[U]] = domain
        self.number_field: Final[Optional[_NumberField]] = number_field
        self.parameters: Final[list[Symbol]] = parameters
        #: whether the field is the rationals
        self.rationals: Final[bool] = rationals
        #: the parameters as the typed polynomials write them back (by
        #: name) and as they are
        self.restore: Final[dict[Basic, Basic]] = {Symbol(p.name): p for p in parameters if Symbol(p.name) != p}

    def element(self, e: Expr) -> U:
        """An expression as an element; ``ValueError`` when it is none."""
        F = self.number_field
        if F is not None:
            e = _replaced(e, F.forms)
        return self.domain.from_expr(e)

    def expr(self, c: U) -> Expr:
        """An element as an expression."""
        e = _replaced(self.domain.to_expr(c), self.restore)
        F = self.number_field
        if F is None:
            return e
        return expand(_replaced(e, {F.theta: F.theta_expr}))

    def poly(self, p: DensePoly[T]) -> DensePoly[U]:
        """A polynomial over another field (whose elements are elements of
        this one) over this one."""
        K = p.domain
        return DensePoly([self.element(K.to_expr(c)) for c in p.rep], self.domain, p.gen)

    def from_expr(self, e: Expr, x: Symbol) -> DensePoly[U]:
        """The polynomial in ``x`` of an expression."""
        coefficients = _powers_of(e, x)
        degree = max(coefficients) if coefficients else 0
        return DensePoly([self.element(coefficients.get(k, _ZERO)) for k in range(degree, -1, -1)], self.domain, x)

    def poly_expr(self, p: DensePoly[U]) -> Expr:
        """The polynomial as an expression in its generator."""
        x = p.gen
        n = p.degree
        terms: list[Expr] = []
        for i, c in enumerate(p.rep):
            if self.domain.is_zero(c):
                continue
            k = n - i
            power = _ONE if k == 0 else (x if k == 1 else pow(x, Integer(k)))
            terms.append(mul(self.expr(c), power))
        return add(*terms)


def _rationals() -> _Field[Fraction]:
    return _Field(QQ, None, [], True)


def _parametric(parameters: list[Symbol]) -> _Field[SparseFracElement[Fraction]]:
    """``QQ(a, b, ...)``."""
    return _Field(SparseFractionField(RationalPolynomialRing([p.name for p in parameters])), None, parameters, False)


def _algebraic(F: _NumberField) -> _Field[Number]:
    """The number field ``F``."""
    return _Field(F.field, F, [], False)


def _algebraic_parametric(F: _NumberField, parameters: list[Symbol]) -> _Field[SparseFracElement[Number]]:
    """``F(a, b, ...)`` with ``F`` a number field."""
    ring: SparsePolynomialRing[Number] = SparsePolynomialRing(F.field, [p.name for p in parameters])
    return _Field(SparseFractionField(ring), F, parameters, False)


def _expressions() -> _Field[Expr]:
    return _Field(EX, None, [], False)


def _constant_kind(exprs: Sequence[Expr], x: Symbol) -> tuple[list[Symbol], bool, bool]:
    """The parameters of the polynomials ``exprs`` in ``x``, whether their
    coefficients need ``I`` (``QQ<I>``) and whether they need other
    constants (``EX``): the domain SymPy's ``Poly`` constructs."""
    parameters = sorted({s for e in exprs for s in _symbols(e) if s != x}, key=str)
    names = [x.name] + [p.name for p in parameters]
    gaussian = False
    parts = [part for e in exprs for part in fraction(cancel(e))]
    for e in parts:
        try:
            dict_from_expr(e, names, QQ)
            continue
        except ValueError:
            pass
        try:
            dict_from_expr(e, names, _gaussian_field())
            gaussian = True
        except ValueError:
            return parameters, False, True
    return parameters, gaussian, False


@functools.cache
def _gaussian() -> _NumberField:
    """The number field ``QQ<I>``."""
    return _NumberField([I])


def _gaussian_field() -> AlgebraicField:
    """``QQ<I>`` with ``I`` itself as the generator."""
    return AlgebraicField([Fraction(1), Fraction(0), Fraction(1)], I)


# ---------------------------------------------------------------------------
# The parsing of the integrand

class _Parsed:
    """The integrand ``A + B*sqrt(base)`` with ``A``, ``B`` rational in
    ``x`` and ``base`` a polynomial."""

    def __init__(self, base: Expr, A: Expr, B: Expr) -> None:
        self.base: Final[Expr] = base
        self.A: Final[Expr] = A
        self.B: Final[Expr] = B


def _parse(f: Expr, x: Symbol) -> Optional[_Parsed]:
    """The integrand as ``A + B*sqrt(P)`` with ``A``, ``B`` rational in
    ``x`` and ``P`` a polynomial, or ``None`` when ``f`` is not a rational
    function of ``x`` and of one square root of a polynomial."""
    bases: set[Expr] = set()
    for node in _pows(f):
        if _half_integer(node):
            base = node.base
            if not base.has(x):
                continue
            if not base.is_polynomial(x):
                return None
            bases.add(base)
    if len(bases) > 1:
        # sqrt(1 - 3*x**2)*sqrt(1 - x**2) is sqrt((1 - 3*x**2)*(1 - x**2))
        # where both radicands are positive, the real domain of the
        # integrand (on which the antiderivative is verified): the
        # integrand must be rational in x and in the product of the roots
        combined = _combined_roots(f, x, sorted(bases, key=str))
        if combined is None:
            return None
        return _parse(combined, x)
    if len(bases) != 1:
        return None
    [base] = bases
    y = _fresh('y')

    def to_y(node: Basic) -> Basic:
        if isinstance(node, Pow) and node.base == base and _half_integer(node):
            return pow(y, Integer(_exponent(node).p))
        return node

    g = as_expr(f.replace(lambda node: isinstance(node, Pow), to_y))
    if not g.is_rational_function(x, y):
        return None
    try:
        P = _powers_of(base, x)
    except ValueError:
        return None
    if max(P) < 1:
        return None
    numerator, denominator = fraction(cancel(g))
    try:
        n0, n1 = _reduce_modulo_curve(numerator, y, base)
        d0, d1 = _reduce_modulo_curve(denominator, y, base)
    except ValueError:
        return None
    norm = expand(d0**2 - d1**2 * base)
    if norm == 0:
        return None
    A = cancel((n0 * d0 - n1 * d1 * base) / norm)
    B = cancel((n1 * d0 - n0 * d1) / norm)
    return _Parsed(base, A, B)


def _combined_roots(f: Expr, x: Symbol, bases: list[Expr]) -> Optional[Expr]:
    """``f`` with its several square roots written through the one root of
    the product of the radicands, when every monomial of ``f`` in the
    roots has either all of them or none (the parity of each exponent
    reduced by ``sqrt(P)**2 = P``); ``None`` otherwise."""
    Y = [_fresh('Y%d' % i) for i in range(len(bases))]
    replacement: dict[Basic, Basic] = {}
    for node in _pows(f):
        base = node.base
        if base in bases and _half_integer(node):
            i = bases.index(base)
            k = _exponent(node).p
            replacement[node] = mul(pow(base, Integer((k - k % 2) // 2)), pow(Y[i], Integer(k % 2)))
    g = _replaced(f, replacement)
    if not g.is_rational_function(x, *Y):
        return None
    numerator, denominator = fraction(cancel(g))
    y = _fresh('y')
    product = mul(*bases)
    rewritten: list[Expr] = []
    for part in (numerator, denominator):
        try:
            poly = Poly(part, *Y)
        except _FAILURES:
            return None
        total: Expr = _ZERO
        for monomial, coefficient in poly.terms():
            parities = [e % 2 for e in monomial]
            factor_: Expr = _ONE
            for i, e in enumerate(monomial):
                factor_ = factor_ * pow(bases[i], Integer((e - e % 2) // 2))
            if all(parities):
                total = total + coefficient * factor_ * y
            elif not any(parities):
                total = total + coefficient * factor_
            else:
                return None
        rewritten.append(total)
    return _replaced(rewritten[0] / rewritten[1], {y: sqrt(product)})


def _reduce_modulo_curve(N: Expr, y: Symbol, P: Expr) -> tuple[Expr, Expr]:
    """``n0, n1`` with ``N(y) == n0 + n1*y`` modulo ``y**2 - P``."""
    n0: Expr = _ZERO
    n1: Expr = _ZERO
    for k, coefficient in _powers_of(N, y).items():
        if k % 2 == 0:
            n0 = n0 + coefficient * pow(P, Integer(k // 2))
        else:
            n1 = n1 + coefficient * pow(P, Integer((k - 1) // 2))
    return expand(n0), expand(n1)


class _Radical(Generic[T]):
    """The integrand ``A + B*y`` on the curve ``y**2 == P`` over the field
    ``F``, with ``y = d*w`` and ``w**2 == Q`` squarefree."""

    def __init__(self, F: _Field[T], x: Symbol, P: DensePoly[T], A: Expr, B: Expr) -> None:
        self.F: Final[_Field[T]] = F
        self.x: Final[Symbol] = x
        self.P: Final[DensePoly[T]] = P
        self.A: Final[Expr] = A
        self.B: Final[Expr] = B
        d, Q = _split_square(P)
        self.d: Final[DensePoly[T]] = d
        self.Q: Final[DensePoly[T]] = Q
        self.P_expr: Final[Expr] = F.poly_expr(P)
        self.d_expr: Final[Expr] = F.poly_expr(d)
        self.Q_expr: Final[Expr] = F.poly_expr(Q)

    @property
    def w(self) -> Expr:
        """``w`` as an expression in ``x``: ``sqrt(P)/d``."""
        return sqrt(self.P_expr) / self.d_expr

    def algebraic_numerator(self) -> tuple[DensePoly[T], DensePoly[T]]:
        """``M, D`` with ``B*y == M/(D*w)``: ``B*y = B*d*w = B*d*Q/w``."""
        e = cancel(self.B * self.d_expr * self.Q_expr)
        numerator, denominator = fraction(e)
        return self.F.from_expr(numerator, self.x), self.F.from_expr(denominator, self.x)


def _split_square(P: DensePoly[T]) -> tuple[DensePoly[T], DensePoly[T]]:
    """``d, Q`` with ``P == d**2 * Q`` and ``Q`` squarefree."""
    content, factors = P.sqf_list()
    K = P.domain
    d = P.new([K.one])
    Q = P.new([content])
    for factor_, multiplicity in factors:
        d = d * factor_**(multiplicity // 2)
        if multiplicity % 2:
            Q = Q * factor_
    return d, Q


def _monomial(c: T, j: int, K: Domain[T], x: Symbol) -> DensePoly[T]:
    """``c*x**j``."""
    return DensePoly([c] + [K.zero] * j, K, x)


# ---------------------------------------------------------------------------
# The Hermite reduction

class _Reduction(Generic[T]):
    """The Hermite reduction of ``M/(D*w)`` on ``w**2 == Q``: ``terms`` are
    the pairs ``(S, T)`` of the exact part ``sum(S*w/T)``, the remainder
    ``r/(D*w)`` has ``D`` squarefree and coprime to ``Q``, and
    ``polynomial`` is the part of ``r`` of degree below ``deg Q - 1``
    left by the reduction at infinity."""

    def __init__(self, terms: list[tuple[DensePoly[T], DensePoly[T]]], r: DensePoly[T], D: DensePoly[T],
                 polynomial: DensePoly[T]) -> None:
        self.terms: Final[list[tuple[DensePoly[T], DensePoly[T]]]] = terms
        self.r: Final[DensePoly[T]] = r
        self.D: Final[DensePoly[T]] = D
        self.polynomial: Final[DensePoly[T]] = polynomial


def _hermite(M: DensePoly[T], D: DensePoly[T], Q: DensePoly[T], x: Symbol) -> _Reduction[T]:
    """Trager's Hermite reduction of ``M/(D*w)`` on the curve ``w**2 == Q``
    (``Q`` squarefree), followed by the reduction of the polynomial part
    at infinity."""
    terms: list[tuple[DensePoly[T], DensePoly[T]]] = []
    one = Q.new([Q.domain.one])
    while True:
        common = M.gcd(D)
        M, D = M.exquo(common), D.exquo(common)
        lead = D.LC
        M, D = M.exquo_ground(lead), D.monic()
        step = _reduction_step(M, D, Q, x)
        if step is None:
            break
        M, D, S, T_ = step
        terms.append((S, T_))
    # the polynomial part: p/w with p reduced below degree deg Q - 1
    p, r1 = M.div(D)
    S, r2 = _reduce_at_infinity(p, Q, x)
    if not S.is_zero:
        terms.append((S, one))
    r = r2 * D + r1
    common = r.gcd(D)
    r, D = r.exquo(common), D.exquo(common)
    return _Reduction(terms, r, D, r2)


def _reduction_step(M: DensePoly[T], D: DensePoly[T], Q: DensePoly[T],
                    x: Symbol) -> Optional[tuple[DensePoly[T], DensePoly[T], DensePoly[T], DensePoly[T]]]:
    """One step of the Hermite reduction: the factor of ``D`` of highest
    multiplicity which is ramified or multiple removed once, returning
    the new ``M``, ``D`` and the term ``S*w/T`` subtracted; ``None`` when
    ``D`` is squarefree and coprime to ``Q``."""
    K = Q.domain
    _, factors = D.sqf_list()
    for V, k in sorted(factors, key=lambda pair: -pair[1]):
        ramified = V.gcd(Q)
        if ramified.degree > 0:
            # the pole has even order 2k at the ramified points: S w/V^k
            V = ramified
            U_ = D.exquo(V**k)
            Q_ = Q.exquo(V)
            inverse = _inverse((U_ * V.diff() * Q_).mul_ground(K.from_int(1 - 2 * k)), V)
            S = (M * inverse).mul_ground(K.from_int(2)).rem(V)
            subtracted = (S.diff() * Q_ * V).mul_ground(K.from_int(2)) + S * Q.diff() \
                - (S * V.diff() * Q_).mul_ground(K.from_int(2 * k))
            M_ = (M - (U_ * subtracted).exquo_ground(K.from_int(2))).exquo(V)
            return M_, U_ * V**(k - 1), S, V**k
        if k >= 2:
            U_ = D.exquo(V**k)
            inverse = _inverse((U_ * V.diff() * Q).mul_ground(K.from_int(k - 1)), V)
            S = -(M * inverse).rem(V)
            subtracted = (S.diff() * Q * V).mul_ground(K.from_int(2)) + S * Q.diff() * V \
                - (S * V.diff() * Q).mul_ground(K.from_int(2 * (k - 1)))
            M_ = (M - (U_ * subtracted).exquo_ground(K.from_int(2))).exquo(V)
            return M_, U_ * V**(k - 1), S, V**(k - 1)
    return None


def _reduce_at_infinity(p: DensePoly[T], Q: DensePoly[T], x: Symbol) -> tuple[DensePoly[T], DensePoly[T]]:
    """``S, r`` with ``p/w == (S*w)' + r/w`` and ``deg r < deg Q - 1``: the
    derivative of ``c*x**j*w`` has the numerator ``c*(2*j + deg Q)*lc(Q)
    x**(j + deg Q - 1) + ...``, so the degrees are peeled one by one."""
    K = Q.domain
    S = Q.new([])
    n = Q.degree
    two = K.from_int(2)
    while not p.is_zero and p.degree >= n - 1:
        j = p.degree - n + 1
        c = K.exquo(K.mul(two, p.LC), K.mul(Q.LC, K.from_int(2 * j + n)))
        monomial = _monomial(c, j, K, x)
        S = S + monomial
        p = p - ((monomial.diff() * Q).mul_ground(two) + monomial * Q.diff()).exquo_ground(two)
    return S, p


def _inverse(p: DensePoly[T], modulus: DensePoly[T]) -> DensePoly[T]:
    """``p**(-1)`` modulo ``modulus``, by the extended Euclidean algorithm
    (over ``QQ<I>(a, b)``, the field of a parametric integrand with
    residues ``I*r(a, b)``, too)."""
    s, _, h = p.gcdex(modulus)
    if h.degree != 0:
        raise NotInvertible('zero divisor')
    return s.exquo_ground(h.LC)


# ---------------------------------------------------------------------------
# The residues and the logarithmic part

def _resultant_in(F: DensePoly[T], G0: DensePoly[T], G1: DensePoly[T], power: int, z: Symbol) -> DensePoly[T]:
    """``Res_x(F, G0 + z**power*G1)`` as a polynomial in ``z``."""
    K = F.domain
    Kz: PolynomialRing[T] = PolynomialRing(K, z.name)

    def lifted(p: DensePoly[T]) -> list[list[T]]:
        return [densebasic.dup_strip([c], K) for c in p.rep]

    zp = [K.one] + [K.zero] * power
    shifted = [Kz.mul(c, zp) for c in lifted(G1)]
    G: list[list[T]] = densebasic.dup_strip(_dense_add(lifted(G0), shifted, Kz), Kz)
    F_: list[list[T]] = lifted(F)
    resultant: list[T] = dup_resultant(F_, G, Kz)
    return DensePoly(resultant, K, z)


def _norm_polynomial(D: DensePoly[Fraction], A: DensePoly[Fraction], B: DensePoly[Fraction], z: Symbol
                     ) -> DensePoly[Fraction]:
    """The monic polynomial in ``z`` whose roots are the values of ``A/B`` at
    the roots of ``D`` (squarefree, ``B`` not zero there), ``Res_x(D, z*B
    - A)`` up to a constant factor: the characteristic polynomial of the
    multiplication by ``nu = A/B`` in ``QQ[x]/(D)``, from the traces of
    the powers of ``nu`` (those of ``x**i`` are Newton's power sums of the
    roots of ``D``) by Newton's identities. The resultant over ``QQ[z]``
    swells with the degrees (30 s where this takes a fraction of one)."""
    if D.degree == 0:
        return DensePoly([Fraction(1)], QQ, z)
    D = D.monic()
    N = D.degree
    nu = (A * _inverse(B.rem(D), D)).rem(D)
    e = D.rep   # monic: x**N + e[1]*x**(N - 1) + ... + e[N]
    sums: list[Fraction] = [Fraction(N)]
    for i in range(1, 2 * N - 1):
        total = Fraction(i) * e[i] if i <= N else Fraction(0)
        for j in range(1, min(i, N + 1)):
            total += e[j] * sums[i - j]
        sums.append(-total)

    def trace(p: DensePoly[Fraction]) -> Fraction:
        degree = p.degree
        return sum((c * sums[degree - i] for i, c in enumerate(p.rep) if c), Fraction(0))

    power = D.new([Fraction(1)])
    traces: list[Fraction] = []
    for _ in range(N):
        power = (power * nu).rem(D)
        traces.append(trace(power))
    # Newton's identities: j*e_j = sum((-1)**(i - 1)*e_(j - i)*p_i)
    elementary: list[Fraction] = [Fraction(1)]
    for j in range(1, N + 1):
        total = Fraction(0)
        for i in range(1, j + 1):
            term = elementary[j - i] * traces[i - 1]
            total += term if i % 2 else -term
        elementary.append(total / j)
    return DensePoly([c if j % 2 == 0 else -c for j, c in enumerate(elementary)], QQ, z)


def _dense_add(f: list[T], g: list[T], K: Domain[T]) -> list[T]:
    """The sum of two dense polynomials (highest degree first)."""
    n = max(len(f), len(g))
    f_ = [K.zero] * (n - len(f)) + f
    g_ = [K.zero] * (n - len(g)) + g
    return densebasic.dup_strip([K.add(a, b) for a, b in zip(f_, g_)], K)


def _residue_polynomial(r: DensePoly[T], D: DensePoly[T], Q: DensePoly[T], z: Symbol) -> DensePoly[T]:
    """The Rothstein–Trager resultant whose roots are the residues at the
    finite points."""
    return _resultant_in(D, r * r, -(D.diff()**2 * Q), 2, z)


def _factor_exprs(F: _Field[T], R: DensePoly[T], z: Symbol) -> list[Expr]:
    """The irreducible factors (as expressions in ``z``) of a polynomial
    over a field of the computation: over the field itself for the
    rationals and the number fields, as a polynomial in ``z`` and the
    parameters otherwise (the whole polynomial when it cannot be
    factored)."""
    try:
        _, factors = R.factor_list()
        return [F.poly_expr(f) for f, _ in factors]
    except NotImplementedError:
        pass
    numerator, _ = fraction(cancel(F.poly_expr(R)))
    try:
        _, found = factor_list(numerator, z)
        return [e for e, _ in found]
    except _FAILURES:
        return [numerator]


def _closed_roots(e: Expr, z: Symbol) -> Optional[list[Expr]]:
    """The roots of the irreducible polynomial ``e`` in ``z`` in closed
    form, ``None`` when some root has none."""
    coefficients = _powers_of(e, z)
    degree = max(coefficients)
    try:
        found = roots(e, z)
        if isinstance(found, dict) and sum(found.values()) == degree:
            return [r for r in found if isinstance(r, Expr)]
        if isinstance(found, dict):
            return None
    except _FAILURES:
        pass
    g = 0
    for k in coefficients:
        g = math.gcd(g, k)
    if g > 1 and degree > g:
        # a polynomial in z**g (the native roots do not decompose it over
        # the parameters): the g-th roots of the roots in z**g
        t = _fresh('t')
        inner = _closed_roots(add(*[c * pow(t, Integer(k // g)) for k, c in coefficients.items()]), t)
        if inner is None:
            return None
        found_: list[Expr] = []
        for root in inner:
            powers = _binomial_roots(root, g, t)
            if powers is None:
                return None
            found_.extend(powers)
        return found_
    # Gaussian coefficients (not taken by the polynomials of the core)
    a = coefficients.get(degree, _ZERO)
    b = coefficients.get(degree - 1, _ZERO)
    if degree == 1:
        return [cancel(-b / a)]
    if degree == 2:
        c = coefficients.get(0, _ZERO)
        root = sqrt(expand(b**2 - 4 * a * c))
        return [expand((-b - root) / (2 * a)), expand((-b + root) / (2 * a))]
    return None


def _binomial_roots(value: Expr, n: int, z: Symbol) -> Optional[list[Expr]]:
    """The ``n`` roots of ``z**n == value``: ``+-sqrt(value)`` for ``n = 2``,
    the principal root times the roots of unity otherwise."""
    if n == 2:
        root = sqrt(value)
        return [-root, root]
    unity = roots(pow(z, Integer(n)) - 1, z)
    if not isinstance(unity, dict) or sum(unity.values()) != n:
        return None
    principal = pow(value, Rational(1, n))
    return [expand_mul(u * principal) for u in unity if isinstance(u, Expr)]


def _residue_values(F: _Field[T], R: DensePoly[T], z: Symbol) -> Optional[list[Expr]]:
    """The nonzero roots of the residue polynomial in closed form, or
    ``None`` when some root has none."""
    values: list[Expr] = []
    for e in _factor_exprs(F, R, z):
        coefficients = _powers_of(e, z)
        degree = max(coefficients)
        if degree == 0:
            continue
        if degree == 1 and coefficients.get(0, _ZERO) == 0:
            continue
        found = _closed_roots(e, z)
        if found is None:
            return None
        values.extend(_denested(root) for root in found)
    return [value for value in values if value != 0]


def _denested(value: Expr) -> Expr:
    """A residue with parameters with its roots of squares taken
    (``sqrt(c**2)`` is ``c``: the sign of a residue is a choice, the
    conjugate function carrying the opposite one)."""
    if not value.free_symbols:
        return value
    return powdenest(factor(value), force=True)


def _algebraic_atoms(values: list[Expr]) -> list[Expr]:
    """The algebraic numbers of the residues ``values``: the radicals and
    ``I`` without symbols, and the values which are irrational constants
    (sorted as strings)."""
    numbers: set[Expr] = set()
    for value in values:
        for node in value.atoms(Pow, ImaginaryUnit):
            if node.free_symbols:
                continue
            if isinstance(node, ImaginaryUnit):
                numbers.add(I)
            elif isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q > 1:
                numbers.add(node)
        if not value.free_symbols and not isinstance(value, Rational):
            numbers.add(value)
    return sorted(numbers, key=str)


class _ResidueClass(Generic[U]):
    """The points whose residues are rational multiples ``q*rho`` of one
    value: for each ``q > 0`` the polynomial ``G`` whose roots are the
    abscissae, the branch ``W`` of ``w`` modulo ``G`` on which the residue
    is ``+q*rho``, and the multiple ``q_infinity`` of ``rho`` at the point
    at infinity where ``w ~ +sqrt(lc Q) x**m`` (its conjugate carries the
    opposite residue)."""

    def __init__(self, rho: Expr, finite: list[tuple[Rational, DensePoly[U], DensePoly[U]]],
                 q_infinity: Rational) -> None:
        self.rho: Final[Expr] = rho
        self.finite: Final[list[tuple[Rational, DensePoly[U], DensePoly[U]]]] = finite
        self.q_infinity: Final[Rational] = q_infinity

    @property
    def denominator(self) -> int:
        return math.lcm(*[q.q for q, _, _ in self.finite], self.q_infinity.q)


def _classes(values: list[U], infinity: Optional[U], L: _Field[U], r: DensePoly[U], D: DensePoly[U],
             Q: DensePoly[U]) -> Optional[list[_ResidueClass[U]]]:
    """The residues (``values`` at the finite points, ``infinity`` at the
    point at infinity where ``w ~ +sqrt(lc Q) x**m``) partitioned into
    classes of rational multiples, with the data of each class."""
    K = L.domain
    representatives: list[U] = []
    members: list[list[U]] = []
    all_values = list(values)
    if infinity is not None:
        all_values.append(infinity)
    for value in all_values:
        for k, representative in enumerate(representatives):
            if isinstance(L.expr(K.exquo(value, representative)), Rational):
                members[k].append(value)
                break
        else:
            representatives.append(value)
            members.append([value])
    classes: list[_ResidueClass[U]] = []
    for representative in representatives:
        rho = L.expr(representative)
        finite: list[tuple[Rational, DensePoly[U], DensePoly[U]]] = []
        seen: set[Rational] = set()
        for value in values:
            ratio = L.expr(K.exquo(value, representative))
            if not isinstance(ratio, Rational):
                continue
            q = Rational(abs(ratio.p), ratio.q)
            if q in seen:
                continue
            seen.add(q)
            residue = value if ratio.p > 0 else K.neg(value)
            G = D.gcd(r * r - (D.diff()**2 * Q).mul_ground(K.mul(residue, residue)))
            if G.degree == 0:
                return None
            W = (r * _inverse(D.diff().mul_ground(residue), G)).rem(G)
            finite.append((q, G, W))
        q_infinity = Rational(0)
        if infinity is not None:
            ratio = L.expr(K.exquo(infinity, representative))
            if isinstance(ratio, Rational):
                q_infinity = ratio
        classes.append(_ResidueClass(rho, finite, q_infinity))
    return classes


def _lift(W: DensePoly[T], G: DensePoly[T], Q: DensePoly[T], N: int) -> DensePoly[T]:
    """``W`` with ``W**2 == Q`` modulo ``G**N`` (Newton's iteration from
    ``W**2 == Q`` modulo ``G``)."""
    modulus = G**N
    two = Q.domain.from_int(2)
    steps = max(1, (N - 1).bit_length() + 1)
    for _ in range(steps):
        W = ((W + Q * _inverse(W, modulus)).exquo_ground(two)).rem(modulus)
    return W


def _series_at_infinity(Q: DensePoly[T], order: int) -> list[T]:
    """The coefficients ``sigma_0 = 1, sigma_1, ...`` of ``sqrt(Q(1/t)
    t**(deg Q) / lc(Q))`` as a power series in ``t`` up to ``t**order``."""
    K = Q.domain
    q = list(Q.monic().rep)  # highest degree first
    q = q + [K.zero] * max(0, order + 1 - len(q))
    sigma = [K.one]
    two = K.from_int(2)
    for k in range(1, order + 1):
        total = q[k] if k < len(q) else K.zero
        for i in range(1, k):
            total = K.sub(total, K.mul(sigma[i], sigma[k - i]))
        sigma.append(K.exquo(total, two))
    return sigma


def _coefficients(p: DensePoly[T], size: int) -> list[T]:
    """The coefficients of ``p`` from degree 0 to ``size - 1``."""
    coefficients = list(reversed(p.rep))
    return coefficients + [p.domain.zero] * (size - len(coefficients))


def _function_with_divisor(cls: _ResidueClass[U], n: int, Q: DensePoly[U], s: Optional[U],
                           x: Symbol) -> Optional[tuple[DensePoly[U], DensePoly[U]]]:
    """``u, v`` with ``u + v*w`` vanishing to order ``2*n*q`` at the points
    of the class with residue ``q*rho`` and with pole orders at infinity
    ``n*(sigma -+ q_infinity)``, ``sigma`` the number of finite zeros;
    ``None`` when no such function exists (``n*Delta`` is not principal
    on the curve)."""
    K = Q.domain
    deg_Q = Q.degree
    m = deg_Q // 2
    sigma = sum((q.p * n // q.q) * G.degree for q, G, _ in cls.finite)
    q_inf = int(Fraction(cls.q_infinity.p, cls.q_infinity.q) * n)
    if deg_Q % 2:
        du, dv = sigma, sigma - m - 1
        E_plus = E_minus = sigma
    else:
        E_plus, E_minus = sigma - q_inf, sigma + q_inf
        E = max(E_plus, E_minus)
        du, dv = E, E - m
    if du < 0:
        return None
    nu, nv = du + 1, max(dv + 1, 0)
    unknowns = nu + nv
    rows: list[list[U]] = []
    for q, G, W in cls.finite:
        N = 2 * q.p * n // q.q
        modulus = G**N
        W_N = _lift(W, G, Q, N)
        size = modulus.degree
        columns: list[list[U]] = []
        for i in range(nu):
            columns.append(_coefficients(_monomial(K.one, i, K, x).rem(modulus), size))
        for i in range(nv):
            columns.append(_coefficients((_monomial(K.one, i, K, x) * W_N).rem(modulus), size))
        for k in range(size):
            rows.append([column[k] for column in columns])
    if deg_Q % 2 == 0 and q_inf != 0:
        if s is None:
            return None
        order = max(0, nv - 1 + m - min(E_plus, E_minus) - 1)
        sigma_series = _series_at_infinity(Q, order)
        for sign_, bound in ((K.one, E_plus), (K.neg(K.one), E_minus)):
            for j in range(bound + 1, du + 1):
                row: list[U] = [K.one if i == j else K.zero for i in range(nu)]
                for k in range(nv):
                    index = k + m - j
                    value = sigma_series[index] if 0 <= index < len(sigma_series) else K.zero
                    row.append(K.mul(K.mul(sign_, s), value))
                rows.append(row)
    if not rows:
        vector: list[U] = [K.one] + [K.zero] * (unknowns - 1)
    else:
        space = K.nullspace(rows, unknowns)
        if not space:
            return None
        vector = space[0]
    u = DensePoly(list(reversed(vector[:nu])), K, x)
    v = DensePoly(list(reversed(vector[nu:nu + nv])), K, x)
    if u.is_zero and v.is_zero:
        return None
    # the norm must be a constant times the product of the G_j**(2 n q_j)
    norm = u * u - v * v * Q
    expected = Q.new([K.one])
    for q, G, _ in cls.finite:
        expected = expected * G**(2 * q.p * n // q.q)
    if norm.is_zero or norm.degree != expected.degree or not (norm - expected.mul_ground(norm.LC)).is_zero:
        return None
    return u, v


class _Pair:
    """``a0 + a1*w`` with ``a0``, ``a1`` rational functions of ``x`` on
    the curve ``w**2 == Q``."""

    def __init__(self, a0: Expr, a1: Expr, Q: Expr, x: Symbol) -> None:
        self.a0: Final[Expr] = a0
        self.a1: Final[Expr] = a1
        self.Q: Final[Expr] = Q
        self.x: Final[Symbol] = x

    def __mul__(self, other: _Pair) -> _Pair:
        return _Pair(cancel(self.a0 * other.a0 + self.a1 * other.a1 * self.Q),
                     cancel(self.a0 * other.a1 + self.a1 * other.a0), self.Q, self.x)

    def __sub__(self, other: _Pair) -> _Pair:
        return _Pair(cancel(self.a0 - other.a0), cancel(self.a1 - other.a1), self.Q, self.x)

    def scaled(self, c: Expr) -> _Pair:
        return _Pair(cancel(c * self.a0), cancel(c * self.a1), self.Q, self.x)

    def derivative(self) -> _Pair:
        # (a1 w)' = a1' w + a1 Q'/(2 w) = (a1' + a1 Q'/(2 Q)) w
        return _Pair(cancel(diff(self.a0, self.x)),
                     cancel(diff(self.a1, self.x) + self.a1 * diff(self.Q, self.x) / (2 * self.Q)), self.Q, self.x)

    def inverse(self) -> _Pair:
        norm = cancel(self.a0**2 - self.a1**2 * self.Q)
        return _Pair(cancel(self.a0 / norm), cancel(-self.a1 / norm), self.Q, self.x)

    def logarithmic_derivative(self) -> _Pair:
        return self.derivative() * self.inverse()

    def is_zero(self) -> bool:
        return self.a0 == 0 and self.a1 == 0


class _LogarithmTerm:
    """``coefficient*log((u + v*w)/denominator)``, a logarithm of the
    logarithmic part: ``(u + v*w)*(u - v*w)`` is a constant times
    ``denominator**2``."""

    def __init__(self, coefficient: Expr, u: Expr, v: Expr, w: Expr, denominator: Expr) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.u: Final[Expr] = u
        self.v: Final[Expr] = v
        self.w: Final[Expr] = w
        self.denominator: Final[Expr] = denominator

    def expr(self) -> Expr:
        return self.coefficient * log((self.u + self.v * self.w) / self.denominator)


def _logarithm_of(term: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(c, a)`` with ``term == c*log(a)`` and ``c`` free of ``x``."""
    if isinstance(term, Log):
        return _ONE, as_expr(term.args[0])
    if not isinstance(term, Mul):
        return None
    logs = [factor_ for factor_ in term.args if isinstance(factor_, Log)]
    if len(logs) != 1:
        return None
    coefficient = mul(*[as_expr(factor_) for factor_ in term.args if factor_ is not logs[0]])
    if coefficient.has(x):
        return None
    return coefficient, as_expr(logs[0].args[0])


def _polynomial_quotient(p: Expr, q: Expr, x: Symbol) -> Optional[Expr]:
    """``p/q`` when ``q`` divides the polynomial ``p`` in ``x``."""
    quotient = cancel(p / q)
    numerator, denominator = fraction(quotient)
    if denominator.has(x) or not numerator.is_polynomial(x):
        return None
    return quotient


def _joined(term: _LogarithmTerm, candidate: Expr, x: Symbol) -> Optional[tuple[_LogarithmTerm, Expr]]:
    """``term`` and the logarithm ``candidate`` of the rational part joined
    into logarithms without the denominator of ``term``, or ``None``.

    ``c*log(N/d)`` changes its imaginary part by ``c*I*pi`` where ``d``
    changes sign and ``N = u + v*w`` does not (``N`` vanishes to an even
    order there, on the branch which vanishes at all), and ``c*log(d*r)``
    of the rational part where ``d*r`` does: the two jumps need not cancel
    although the integrand is continuous there (the bug: the integral of
    the derivative of ``log(3*x - 1 + (2*x - 3)*sqrt(2*x**2 + x - 2))``
    was ``log(N/d)/2 + log(8*d)/2``, which jumps by ``I*pi`` at each real
    root of ``d``). ``c*log(N/d) + c*log(d*r)`` is ``c*log(N) + c*log(r)``
    and ``c*log(N/d) - c*log(d*r)`` is ``-c*log(N') - c*log(r)`` up to
    constants, with ``N' = u - v*w`` and ``N*N'/d**2`` constant;
    ``c*log(N/d) + c*log(p)`` with ``p`` dividing ``d`` is
    ``c*log(N/(d/p))``."""
    found = _logarithm_of(candidate, x)
    if found is None:
        return None
    c, argument = found
    if not argument.has(x) or not argument.is_polynomial(x):
        return None
    ratio = cancel(c / term.coefficient)
    if ratio == _ONE:
        rest = _polynomial_quotient(argument, term.denominator, x)
        if rest is not None:
            return (_LogarithmTerm(c, term.u, term.v, term.w, _ONE),
                    c * log(rest) if rest.has(x) else _ZERO)
        remaining = _polynomial_quotient(term.denominator, argument, x)
        if remaining is not None:
            return _LogarithmTerm(c, term.u, term.v, term.w, remaining), _ZERO
        return None
    if ratio == -_ONE:
        rest = _polynomial_quotient(argument, term.denominator, x)
        if rest is None:
            return None
        norm = cancel(expand(term.u**2 - term.v**2 * term.w**2) / term.denominator**2)
        if norm.has(x) or norm == 0:
            return None
        return (_LogarithmTerm(c, term.u, -term.v, term.w, _ONE),
                c * log(rest) if rest.has(x) else _ZERO)
    return None


def _joined_logarithms(rational: Expr, logs: list[_LogarithmTerm], x: Symbol
                       ) -> tuple[Expr, list[_LogarithmTerm]]:
    """The integral ``rational`` of the rational part and the logarithms
    ``logs`` of the algebraic part, a logarithm with a denominator joined
    with the logarithm of the rational part which compensates it
    (:func:`_joined`), so that the sum jumps only where the integrand does;
    the logarithms of the rational part left over are in the expression."""
    terms = list(Add.make_args(rational))
    joined: list[_LogarithmTerm] = []
    changed = False
    for term in logs:
        found: Optional[tuple[_LogarithmTerm, Expr]] = None
        if term.denominator.has(x):
            for index, candidate in enumerate(terms):
                found = _joined(term, candidate, x)
                if found is not None:
                    terms[index] = found[1]
                    changed = True
                    break
        joined.append(term if found is None else found[0])
    return (add(*terms) if changed else rational), joined


class _Result:
    """The pieces of the integral of ``A + B*y``: the expressions of the
    radicand ``P = d**2*Q``, the rational part, the exact part ``sum(S*w/T)``
    of the Hermite reduction, the logarithms, the remainder, the
    decision and the residues algebraic over the parameters which left
    the logarithmic part undecided."""

    def __init__(self, x: Symbol, P: Expr, d: Expr, Q: Expr, rational_part: Expr, rational_logs: Expr,
                 terms: list[tuple[Expr, Expr]], logs: list[_LogarithmTerm], remainder: _Pair,
                 nonelementary: Optional[bool], generators: Optional[list[Expr]] = None) -> None:
        self.x: Final[Symbol] = x
        self.P: Final[Expr] = P
        self.d: Final[Expr] = d
        self.Q: Final[Expr] = Q
        self.rational_part: Final[Expr] = rational_part
        self.rational_logs: Final[Expr] = rational_logs
        self.terms: Final[list[tuple[Expr, Expr]]] = terms
        self.logs: Final[list[_LogarithmTerm]] = logs
        self.remainder: Final[_Pair] = remainder
        self.nonelementary: Final[Optional[bool]] = nonelementary
        self.generators: Final[list[Expr]] = list(generators or [])

    @property
    def w(self) -> Expr:
        return sqrt(self.P) / self.d

    def exact_part(self) -> Expr:
        w = self.w
        return self.rational_part + add(*[S * w / T_ for S, T_ in self.terms])

    def elementary(self) -> Expr:
        rational, logs = _joined_logarithms(self.rational_part, self.logs, self.x)
        w = self.w
        return (rational + add(*[S * w / T_ for S, T_ in self.terms]) + self.rational_logs
                + add(*[term.expr() for term in logs]))

    def remainder_expr(self) -> Expr:
        # a1 w = a1 Q d / sqrt(P): the radical in the denominator
        return self.remainder.a0 + cancel(self.remainder.a1 * self.Q) * self.d / sqrt(self.P)


def _integrate(f: Expr, x: Symbol, logarithms: bool) -> Optional[_Result]:
    parsed = _parse(f, x)
    if parsed is None:
        return None
    exprs = [parsed.base] + list(fraction(parsed.A)) + list(fraction(parsed.B))
    parameters, gaussian, constants = _constant_kind(exprs, x)
    if constants:
        return _integrate_over(_expressions(), parsed, x, logarithms)
    if gaussian:
        if parameters:
            return _integrate_over(_algebraic_parametric(_gaussian(), parameters), parsed, x, logarithms)
        return _integrate_over(_algebraic(_gaussian()), parsed, x, logarithms)
    if parameters:
        return _integrate_over(_parametric(parameters), parsed, x, logarithms)
    return _integrate_over(_rationals(), parsed, x, logarithms)


def _integrate_over(F: _Field[T], parsed: _Parsed, x: Symbol, logarithms: bool) -> _Result:
    from .risch.rationaltools import ratint, ratint_ratpart
    radical = _Radical(F, x, F.from_expr(parsed.base, x), parsed.A, parsed.B)
    Q = radical.Q
    A = radical.A
    numerator, denominator = fraction(cancel(A))
    if A == 0:
        rational_part: Expr = _ZERO
        rational_logs: Expr = _ZERO
    elif logarithms:
        rational_part, rational_logs = ratint(A, x), _ZERO
    else:
        p, q = F.from_expr(numerator, x), F.from_expr(denominator, x)
        quotient, rest = p.div(q)
        rational_part, rational_logs = ratint_ratpart(F.poly_expr(rest), F.poly_expr(q), x)
        rational_part = rational_part + F.poly_expr(quotient.integrate())
    if Q.degree == 0:
        # sqrt(P) is d*sqrt(c) where d > 0 and -d*sqrt(c) where d < 0: a
        # rational integrand on each component, the antiderivative
        # carrying sign(d) ((b**2/(4*c) + b*x + c*x**2)**(-3/2) is
        # c**(-3/2)*Abs(x + b/(2*c))**(-3))
        constant = sqrt(radical.Q_expr)
        g = radical.B * radical.d_expr * constant
        extra = ratint(g, x) if logarithms else _ZERO
        # (w/sqrt(c) = sqrt(P)/(d*sqrt(c)), +1 or -1 on each component and constant there for complex x
        # too; sign(d), the same for real x, made -sign(x)/x the antiderivative of 1/(x*sqrt(x**2)), wrong
        # off the real line: sympy/sympy#30236)
        orientation = sqrt(radical.P_expr) / (radical.d_expr * constant) if radical.d.degree >= 1 else _ONE
        remainder = _Pair(_ZERO if logarithms else g * orientation, _ZERO, radical.Q_expr, x)
        return _Result(x, radical.P_expr, radical.d_expr, radical.Q_expr, rational_part + orientation * extra,
                       rational_logs, [], [], remainder, False)
    M, D = radical.algebraic_numerator()
    reduction = _hermite(M, D, Q, x)
    r, D = reduction.r, reduction.D
    terms = [(F.poly_expr(S), F.poly_expr(T_)) for S, T_ in reduction.terms]
    Q_expr = radical.Q_expr
    remainder = _Pair(_ZERO, cancel(F.poly_expr(r) / (F.poly_expr(D) * Q_expr)), Q_expr, x)
    m = Q.degree // 2
    if reduction.polynomial.degree >= m and m >= 1:
        # a pole of order at least two at infinity which no function of
        # the field removes: not elementary
        return _Result(x, radical.P_expr, radical.d_expr, Q_expr, rational_part, rational_logs, terms, [], remainder,
                       True)
    if not logarithms or r.is_zero:
        return _Result(x, radical.P_expr, radical.d_expr, Q_expr, rational_part, rational_logs, terms, [], remainder,
                       False if r.is_zero else None)
    logs, remainder, nonelementary, generators = _logarithmic_part(F, reduction, Q, x, remainder, radical.w)
    if nonelementary is None and F.rationals and not remainder.is_zero():
        # undecided: the remainder as the differential of index two on
        # w**2 == Q, where the torsion of the residue divisors is decided by
        # their reductions modulo primes (_logarithms_index_n)
        rationals = _rationals()
        Q_rational = rationals.poly(Q)
        found = attempt(lambda: _square_root_as_index_two(remainder, Q_rational, x, radical.w), _FIELD_SECONDS * 15,
                        native=True)
        if found is not None and found[0] is not None:
            logs = logs + [_ExpressionTerm(found[0], radical.w)]
            remainder, nonelementary = _Pair(_ZERO, _ZERO, Q_expr, x), False
        elif found is not None and found[1] is True:
            nonelementary = True
    return _Result(x, radical.P_expr, radical.d_expr, Q_expr, rational_part, rational_logs, terms, logs, remainder,
                   nonelementary, generators)


def _square_root_as_index_two(remainder: _Pair, Q: DensePoly[Fraction], x: Symbol, w: Expr
                              ) -> tuple[Optional[Expr], Optional[bool]]:
    """The logarithmic part of the reduced differential ``a1*w dx``
    (``remainder``, simple poles at the finite points, ``w**2 == Q``
    squarefree over the rationals) by the algorithm of the roots of index
    ``n`` with ``n = 2`` (:func:`_logarithms_index_n`): over a basis of the
    span of the residues over the rationals, each divisor ``D_j`` is
    proved torsion or not by its reductions modulo primes of the field of
    the residues (their orders, found by the linear algebra or by the
    arithmetic of the divisor classes over ``GF(p)``, are those of
    ``D_j`` when it is torsion: Katz), without the bound of twelve
    multiples of the square-root path. ``(logs, False)`` with the
    logarithms in ``w``, ``(None, True)`` when the integral is proved not
    elementary, ``(None, None)`` when it stays undecided."""
    reduced = _hermite_index_n(remainder.a1, Q, 2, 1, x)
    if reduced is None:
        # a pole of order two or more at infinity which no function of
        # the curve removes (Trager)
        return None, True
    terms, M, D = reduced
    y = sqrt(Q.to_expr())
    exact: Expr = add(*[S_.to_expr() / T_.to_expr() * y for S_, T_ in terms])
    if M.is_zero:
        found: Optional[Expr] = exact
        verdict: Optional[bool] = False
    else:
        logs, verdict = _logarithms_index_n(M, D, Q, 2, 1, x)
        found = None if logs is None else exact + logs
    if found is None:
        return None, verdict
    return _in_the_radical(found, Q.to_expr(), w), False


def _in_the_radical(e: Expr, Q: Expr, w: Expr) -> Expr:
    """``e`` with the powers ``Q**(j/2)`` written in ``w``, ``w**2 == Q``
    (``Q**(j/2) = Q**((j - 1)/2)*w`` for odd ``j``)."""
    rule: dict[Basic, Basic] = {}
    for node in _pows(e):
        if node.base == Q and isinstance(node.exp, Rational) and node.exp.q == 2:
            rule[node] = mul(pow(Q, Rational(node.exp.p - 1, 2)), w)
    return _replaced(e, rule)


#: the logarithmic terms (expressions), the remainder, the decision and
#: the residues algebraic over the parameters which left it undecided
_Logs = tuple[list[_LogarithmTerm], _Pair, Optional[bool], list[Expr]]


def _logarithmic_part(F: _Field[T], reduction: _Reduction[T], Q: DensePoly[T], x: Symbol, remainder: _Pair,
                      w: Expr) -> _Logs:
    """The logarithmic terms of the classes of residues whose divisors
    are torsion, the remainder ``h - sum(dlog)``, the decision, and the
    residues algebraic over the parameters when they left it undecided.

    Over the rationals, the residues of the irreducible factors of the
    residue polynomial which :func:`~.logsums.written_explicitly` does not
    write explicitly (degree three or more, by default) are summed over
    (:func:`_sums_over_roots`); the others are written with their closed
    forms."""
    r, D = reduction.r, reduction.D
    z = _fresh('z')
    R = _residue_polynomial(r, D, Q, z)
    sums: list[_LogarithmTerm] = []
    sums_undecided = False
    if F.rationals and rootsum_choice() is not False:
        rationals = _rationals()
        found = _sums_over_roots(rationals.poly(R), rationals.poly(r), rationals.poly(D), rationals.poly(Q), x, w,
                                 remainder.Q)
        if found is not None:
            explicit, sums, contribution, sums_undecided = found
            R = F.poly(explicit)
            remainder = remainder - contribution
    if F.rationals:
        # the closed forms of the residues can be slow (fields of degree 12
        # from nested radicals, expressions expanded in their generator):
        # beyond the budget the integral is left undecided here, and
        # decided by the reductions of the divisors over the splitting field
        # of the residues (_square_root_as_index_two)
        undecided: _Logs = ([], remainder, None, [])
        closed = attempt(lambda: _explicit_logarithms(F, reduction, Q, x, remainder, w, R, z), _FIELD_SECONDS * 5,
                         native=True)
        logs, remainder, decision, generators = closed if closed is not None else undecided
    else:
        logs, remainder, decision, generators = _explicit_logarithms(F, reduction, Q, x, remainder, w, R, z)
    if F.rationals and any(term.coefficient.has(I) or term.u.has(I) or term.v.has(I) or term.denominator.has(I)
                           for term in logs):
        logs = _real_logarithms_of(logs, _rationals().poly(Q), w, x)
    if sums_undecided and decision is True:
        # a class of the sums without a function found: not a proof
        decision = None
    return sums + logs, remainder, decision, generators


#: the explicit part of the residue polynomial, the sums over the roots of
#: the other factors, the sum of their logarithmic derivatives and whether
#: a class was left undecided
_Sums = tuple[DensePoly[Fraction], list[_LogarithmTerm], _Pair, bool]


class _ExpressionTerm(_LogarithmTerm):
    """Logarithmic terms given as an expression: a sum over the roots of a
    polynomial (:func:`~.logsums.logarithm_sum`) or the real form of
    logarithms with complex coefficients (:func:`_real_logarithms_of`). To
    the code which joins the logarithms of the algebraic and rational
    parts, a logarithm without denominator and without ``w`` (``v = 0``),
    which it leaves alone."""

    def __init__(self, value: Expr, w: Expr) -> None:
        super().__init__(_ONE, _ONE, _ZERO, w, _ONE)
        self.value: Final[Expr] = value

    def expr(self) -> Expr:
        return self.value


def _integer_root(p: int, k: int) -> Optional[int]:
    """The natural number whose ``k``-th power is ``p >= 0``, or ``None``."""
    low, high = 0, 1
    while high**k <= p:
        high *= 2
    while low < high - 1:
        middle = (low + high) // 2
        if middle**k <= p:
            low = middle
        else:
            high = middle
    return low if low**k == p else None


def _real_logarithms_of(logs: list[_LogarithmTerm], Q: DensePoly[Fraction], w: Expr, x: Symbol
                        ) -> list[_LogarithmTerm]:
    """The logarithms ``logs`` of a real integrand (rational coefficients)
    with those which have ``I`` replaced by their real part where ``x``
    and ``w`` are real (``Q > 0``), written with real logarithms and
    arctangents: ``c*log(N/d)`` with ``c = c_r + I*c_i``, ``N = u + v*w =
    N_r + I*N_i`` and ``d = d_r + I*d_i`` gives ``c_r*(log(N_r**2 +
    N_i**2) - log(d_r**2 + d_i**2))/2 - c_i*(atan(N_i/N_r) - atan(d_i/d_r))``
    (the arguments up to piecewise constants, an arctangent turned over
    where its denominator vanishes inside the real domain,
    :func:`_continuous_arctangent`); the logarithms of the moduli are
    split into the factors of ``N_r**2 + N_i**2`` reduced modulo ``w**2 ==
    Q`` (:func:`_log_of_factors`). The real part is an antiderivative:
    the derivative of the logarithmic part is real where the integrand
    is (that of the other terms is: sums over conjugate roots, real
    logarithms), so its imaginary part is locally constant, and the
    derivatives, algebraic functions of ``x`` and ``w``, agree everywhere
    once they agree on an interval. The terms are left as they are when
    ``Q`` is negative on the real line (no interval where ``w`` is real)
    or a real and an imaginary part are not separated.

    The bug: the logarithmic part of ``(2*x**2 + 1)/((x**2 + 1)*sqrt(x**4
    + x**2 + 1))`` was ``-I*log((-I*x + sqrt(x**4 + x**2 + 1))/(x**2 +
    1))/2``, real for real ``x`` but written with ``I``; now
    ``-atan(x/sqrt(x**4 + x**2 + 1))/2``."""
    if not (Q.LC > 0 or Q.count_real_roots() > 0):
        return logs
    X = _fresh('x', real=True)
    W = _fresh('w', real=True)
    Q_X = _replaced(Q.to_expr(), {x: X})
    back: dict[Basic, Basic] = {X: x, W: w}
    kept: list[_LogarithmTerm] = []
    total: Expr = _ZERO
    for term in logs:
        if not (term.coefficient.has(I) or term.u.has(I) or term.v.has(I) or term.denominator.has(I)):
            kept.append(term)
            continue
        c_r, c_i = term.coefficient.as_real_imag()
        u_r, u_i = expand(_replaced(term.u, {x: X})).as_real_imag()
        v_r, v_i = expand(_replaced(term.v, {x: X})).as_real_imag()
        d_r, d_i = expand(_replaced(term.denominator, {x: X})).as_real_imag()
        N_r, N_i = expand(u_r + v_r * W), expand(u_i + v_i * W)
        if any(part.has(Re, Im, I) for part in (c_r, c_i, N_r, N_i, d_r, d_i)):
            return logs
        contribution: Expr = _ZERO
        if c_r != 0:
            contribution = contribution + c_r * (_log_of_factors(N_r**2 + N_i**2, X, W, 2, Q_X)
                                                 - _log_of_factors(d_r**2 + d_i**2, X, W, 2, Q_X)) / 2
        if c_i != 0:
            for numerator, denominator, sign_ in ((N_i, N_r, -_ONE), (d_i, d_r, _ONE)):
                if numerator != 0 and denominator != 0:
                    contribution = contribution + sign_ * c_i * _continuous_arctangent(numerator, denominator, X, W,
                                                                                       2, Q_X)
                elif numerator != 0:
                    # a purely imaginary factor: its argument is constant
                    continue
        total = total + add(*[expand_mul(part, deep=False) for part in Add.make_args(contribution)])
    if total == 0:
        return kept
    return kept + [_ExpressionTerm(_replaced(total, back), w)]


def _rational_roots_of(c: Fraction, k: int) -> list[Fraction]:
    """The rationals ``q`` with ``q**k == c``."""
    if c == 0:
        return [Fraction(0)]
    a, b = _integer_root(abs(c.numerator), k), _integer_root(c.denominator, k)
    if a is None or b is None:
        return []
    root = Fraction(a, b)
    candidates = [root, -root] if k % 2 == 0 else [root if c > 0 else -root]
    return [q for q in candidates if q**k == c]


def _ratio_of(T: DensePoly[Fraction], S: DensePoly[Fraction]) -> Optional[Fraction]:
    """The rational ``q`` with ``T(z) == q**d*S(z/q)`` (the roots of ``T``
    are ``q`` times those of ``S``), both monic of degree ``d``, or
    ``None``."""
    if T.degree != S.degree:
        return None
    t, s = T.rep, S.rep
    for i in range(1, len(s)):
        if s[i] and t[i]:
            for q in _rational_roots_of(Fraction(t[i]) / Fraction(s[i]), i):
                if all(t[j] == s[j] * q**j for j in range(len(s))):
                    return q
            return None
        if s[i] or t[i]:
            return None
    return None


def _sums_over_roots(R: DensePoly[Fraction], r: DensePoly[Fraction], D: DensePoly[Fraction],
                     Q: DensePoly[Fraction], x: Symbol, w: Expr, Q_expr: Expr) -> Optional[_Sums]:
    """The classes of the residues which are summed over: for each
    irreducible factor ``T`` of the residue polynomial ``R`` which is not
    written explicitly, the logarithmic term
    ``RootSum(T, Lambda(t, t/(kappa*n)*log((u + v*w)/G**n)))``, ``u``, ``v``
    and ``G`` polynomials in ``x`` over ``QQ(t) = QQ[t]/(T)``.

    The class of a generic root ``alpha`` of ``T`` is that of
    :class:`_ResidueClass`: the points of residue ``q*alpha`` and their
    conjugates ``(a, -w_a)`` of residue ``-q*alpha``, for the rationals
    ``q`` for which ``q*alpha`` is a residue (the roots of another factor
    ``q**d*T(z/q)``, whose own sum is left out), ``G`` the polynomial of
    their abscissae over ``QQ(alpha)``; its divisor ``Delta(alpha)`` has
    degree zero, and the function of divisor ``n*Delta(alpha)`` found by
    :func:`_function_with_divisor` over ``QQ(alpha)`` gives the term of
    every conjugate of ``alpha`` at once, its conjugates being those of
    ``alpha`` (the integrand has rational coefficients). An even ``T``
    has ``-alpha`` among its roots, of the same class, so that the sum
    counts each class twice: ``kappa = 2``, ``1`` otherwise. ``None``
    when every factor is written explicitly.

    The multiples of the divisor tried are the divisors of a proved bound
    on the order of the torsion of the Jacobian over ``QQ(alpha)``
    (:func:`~.curves_torsion.square_root_torsion_bound`); when none is
    principal and ``alpha`` is outside the span over the rationals of the
    other residues (:func:`~.curves_torsion.isolated_root`), the class is
    proved not torsion and its part is left in the remainder (the integral
    is not elementary); otherwise a class without a function found leaves
    the question undecided."""
    from .curves_torsion import LARGEST_TORSION_ORDER, isolated_root, square_root_torsion_bound, torsion_divisors
    choice = rootsum_choice()
    _, factors = R.factor_list()
    explicit = R.new([QQ.one])
    summed: list[DensePoly[Fraction]] = []
    for factor_, k in factors:
        monic = factor_.monic()
        if written_explicitly(monic.rep, choice):
            explicit = explicit * monic**k
        else:
            summed.append(monic)
    if not summed:
        return None
    groups: list[tuple[DensePoly[Fraction], list[Fraction]]] = []
    for T_ in summed:
        for S, ratios in groups:
            q = _ratio_of(T_, S)
            if q is not None:
                if abs(q) not in ratios:
                    ratios.append(abs(q))
                break
        else:
            groups.append((T_, [Fraction(1)]))
    t = Dummy('t')
    terms: list[_LogarithmTerm] = []
    contribution = _Pair(_ZERO, _ZERO, Q_expr, x)
    undecided = False
    for T_, ratios in groups:
        L = root_field(T_.rep, t)
        alpha = L.alpha
        D_L, r_L, Q_L = lifted(D, L), lifted(r, L), lifted(Q, L)
        finite: list[tuple[Rational, DensePoly[Number], DensePoly[Number]]] = []
        for q in ratios:
            residue = L.mul(L.from_rational(q), alpha)
            G = D_L.gcd(r_L * r_L - (D_L.diff()**2 * Q_L).mul_ground(L.mul(residue, residue)))
            if G.degree == 0:
                return None
            W = (r_L * _inverse(D_L.diff().mul_ground(residue), G)).rem(G)
            finite.append((Rational(q.numerator, q.denominator), G.monic(), W))
        cls: _ResidueClass[Number] = _ResidueClass(t, finite, Rational(0))
        found: Optional[tuple[DensePoly[Number], DensePoly[Number]]] = None
        n = cls.denominator
        # the multiples k of the integral divisor D0 = cls.denominator*Delta(alpha)
        # tried: 1, then the divisors of a proved bound B on the order of
        # the torsion of the Jacobian over QQ(alpha) (from its reductions at
        # primes of any residue degree: curves_torsion.square_root_torsion_bound),
        # those up to LARGEST_TORSION_ORDER when B is larger (then not a proof),
        # 2, ..., 12 when no bound is found
        bound: Optional[int] = None
        multiples = [1]
        position = 0
        while position < len(multiples):
            k = multiples[position]
            position += 1
            n = k * cls.denominator
            found = _function_with_divisor(cls, n, Q_L, None, x)
            if found is not None:
                break
            if position == 1:
                bound = square_root_torsion_bound(list(Q.rep), list(T_.rep))
                if bound is None:
                    multiples.extend(range(2, _TORSION_BOUND + 1))
                else:
                    multiples.extend(k_ for k_ in torsion_divisors(bound) if k_ <= LARGEST_TORSION_ORDER)
        if found is None:
            # No multiple k | B of D0 is principal over QQ(alpha), nor then over
            # the algebraic closure (Hilbert 90: D0 is defined over QQ(alpha)), so
            # D0 is not torsion: the order of a torsion point of J(QQ(alpha))
            # divides B (good reduction at the primes used, and the reduction
            # injective on the torsion prime to p: curves_torsion.torsion_bound).
            # When alpha is outside the span over the rationals of the other
            # residues (curves_torsion.isolated_root; the residues are the roots
            # of R and, for an even degree of Q, at the two places at infinity
            # opposite rational multiples of sqrt(lc(Q)): at a ramified place
            # the residue is its own opposite, zero), the linear form
            # "coordinate of alpha" on the span of the residues gives
            # Delta(alpha) as one of Trager's divisors, which must be torsion
            # if the integral is elementary (Liouville: h = v' + sum c_i
            # u_i'/u_i, the residues sum c_i ord_P(u_i)): not elementary. The
            # part of the class stays in the remainder, which the explicit
            # logarithms then leave nonzero: the verdict True. Otherwise
            # undecided.
            residues = [list(f.rep) for f, _ in factors]
            if Q.degree % 2 == 0:
                residues.append([Fraction(1), Fraction(0), -Fraction(Q.LC)])
            if bound is None or bound > LARGEST_TORSION_ORDER or not isolated_root(list(T_.rep), residues):
                undecided = True
            continue
        u, v = smallest_scaling([found[0], found[1]], L)
        denominator = Q_L.new([L.one])
        for q_, G, _ in cls.finite:
            denominator = denominator * G**(q_.p * n // q_.q)
        kappa = 2 if all(not c for c in T_.rep[1::2]) else 1
        argument = (poly_expr(u, t) + poly_expr(v, t) * w) / poly_expr(denominator, t)
        terms.append(_ExpressionTerm(logarithm_sum(T_.rep, t, Rational(1, kappa * n), argument), w))
        # the sum of the logarithmic derivatives: d log((u + v w)/G**n) =
        # (2 Q (u v' - u' v) + u v Q')/(2 Q (u**2 - v**2 Q)) w, its norm
        # being a constant times G**(2 n)
        A = ((u * v.diff() - u.diff() * v) * Q_L.mul_ground(L.from_int(2)) + u * v * Q_L.diff()).mul_ground(alpha)
        numerator, norm = trace_of_fraction(A, u * u - v * v * Q_L, L)
        a1 = cancel(numerator.to_expr() / (norm.to_expr() * Q_expr * (2 * kappa * n)))
        contribution = _Pair(_ZERO, cancel(contribution.a1 + a1), Q_expr, x)
    return explicit, terms, contribution, undecided


def _explicit_logarithms(F: _Field[T], reduction: _Reduction[T], Q: DensePoly[T], x: Symbol, remainder: _Pair,
                         w: Expr, R: DensePoly[T], z: Symbol) -> _Logs:
    """The logarithmic terms of the residues which are the roots of ``R``
    written in closed form (and of the residue at infinity)."""
    values = _residue_values(F, R, z)
    if values is None:
        return [], remainder, None, []
    m = Q.degree // 2
    infinity: Optional[Expr] = None
    s_value: Optional[Expr] = None
    if Q.degree % 2 == 0:
        s_value = _denested(sqrt(F.expr(Q.LC)))
        if reduction.polynomial.degree == m - 1:
            infinity = -F.expr(reduction.polynomial.LC) / s_value
    if not values and infinity is None:
        # no residue anywhere (or none left by the sums over the roots):
        # the remainder, with simple poles only and no residue, is a
        # differential of the first kind, whose integral is elementary only
        # when it is zero (its integral would be a function of the field
        # without poles, a constant)
        return [], remainder, not remainder.is_zero(), []
    generators = list(values)
    if infinity is not None:
        generators.append(infinity)
    if s_value is not None:
        generators.append(s_value)
    undecided: _Logs = ([], remainder, None, [value for value in generators if value.free_symbols])
    numbers = _algebraic_atoms(generators)
    parameters = F.parameters
    if not numbers:
        if parameters:
            return _logarithms_in(_parametric(parameters), F, reduction, Q, x, remainder, w, values, infinity,
                                  s_value, undecided)
        return _logarithms_in(_rationals(), F, reduction, Q, x, remainder, w, values, infinity, s_value, undecided)
    try:
        N = _NumberField(numbers)
    except ArithmeticError:
        return undecided
    if parameters:
        return _logarithms_in(_algebraic_parametric(N, parameters), F, reduction, Q, x, remainder, w, values,
                              infinity, s_value, undecided)
    return _logarithms_in(_algebraic(N), F, reduction, Q, x, remainder, w, values, infinity, s_value, undecided)


def _logarithms_in(L: _Field[U], F: _Field[T], reduction: _Reduction[T], Q0: DensePoly[T], x: Symbol,
                   remainder: _Pair, w: Expr, values: list[Expr], infinity_value: Optional[Expr],
                   s_value: Optional[Expr], undecided: _Logs) -> _Logs:
    """The logarithmic part over the field ``L`` of the residues."""
    try:
        elements = [L.element(value) for value in values]
        infinity = None if infinity_value is None else L.element(infinity_value)
        s = None if s_value is None else L.element(s_value)
    except _FAILURES:
        return undecided
    K = L.domain
    r, D, Q = L.poly(reduction.r), L.poly(reduction.D), L.poly(Q0)
    classes = _classes(elements, infinity, L, r, D, Q)
    if classes is None:
        return [], remainder, None, []
    genus_one = Q.degree in (3, 4)
    logs: list[_LogarithmTerm] = []
    undecided_ = False
    Q_expr = F.poly_expr(Q0)
    for cls in classes:
        found: Optional[tuple[DensePoly[U], DensePoly[U]]] = None
        n0 = cls.denominator
        n = n0
        for k in range(1, _TORSION_BOUND + 1):
            n = k * n0
            found = _function_with_divisor(cls, n, Q, s, x)
            if found is not None:
                break
        if found is None:
            if not (genus_one and L.rationals):
                undecided_ = True
            continue
        u, v = found
        rho = cls.rho
        # (u + v w)(u - v w) is a constant times the denominator squared:
        # the conjugate gives the reciprocal function and the opposite
        # residue; the sign with positive leading coefficients is taken
        if not v.is_zero and L.expr(K.mul(u.LC, v.LC)).is_negative is True:
            v, rho = -v, -rho
        if L.expr(u.LC).is_negative is True:
            u, v = -u, -v
        denominator = Q.new([K.one])
        for q, G, _ in cls.finite:
            denominator = denominator * G**(q.p * n // q.q)
        u_expr, v_expr, d_expr = L.poly_expr(u), L.poly_expr(v), L.poly_expr(denominator)
        logs.append(_LogarithmTerm(rho / n, u_expr, v_expr, w, d_expr))
        pair = _Pair(u_expr / d_expr, v_expr / d_expr, Q_expr, x)
        remainder = remainder - pair.logarithmic_derivative().scaled(rho / n)
    if remainder.is_zero():
        return logs, remainder, False, []
    return logs, remainder, None if undecided_ else True, []


# ---------------------------------------------------------------------------
# The verification

def _positive_at(e: Expr, values: dict[Basic, Basic]) -> bool:
    """Whether ``e`` is positive at the rational ``values``."""
    v = _replaced(e, values)
    if isinstance(v, Rational):
        return v.p > 0
    if v.free_symbols:
        # a parameter of the radicand which is not one of the integrand
        # (whose remainder was split off): its assumptions decide
        return v.is_positive is True
    found = reliable_value(v, 30)
    return found is not None and found.is_positive is True


def _verified(F: Expr, f: Expr, x: Symbol, P: Expr) -> bool:
    """Whether ``F'`` agrees with ``f`` numerically at points where the
    radicand is positive."""
    # sign(d) in F differentiates to a delta function, which is 0 at every
    # sample point off the zeros of d
    derivative = as_expr(diff(F, x).replace(
        lambda node: isinstance(node, DiracDelta) or (isinstance(node, Derivative) and isinstance(node.expr, Sign)),
        lambda node: _ZERO))
    rng = random.Random(str(f))
    parameters = _symbols(f)
    parameters = [p for p in parameters if p != x]
    # every square root of the integrand as given must be real at the
    # sample (sqrt(x + 1)*sqrt(x + 2) is -sqrt((x + 1)*(x + 2)) below -2)
    radicands = [P] + [node.base for node in _pows(f) if node.has(x) and _half_integer(node)]
    checked = 0
    precision = 120
    for _ in range(40):
        values: dict[Basic, Basic] = {p: Rational(rng.randint(-400, 400), 100) for p in parameters}
        values[x] = Rational(rng.randint(-400, 400), 100)
        try:
            if any(not _positive_at(radicand, values) for radicand in radicands):
                continue
            expected = reliable_value(f, 30, _symbol_values(values))
            found = reliable_value(derivative, 30, _symbol_values(values))
        except _FAILURES:
            continue
        if expected is None or found is None:
            continue
        e = numeric_value(expected, precision)
        g = numeric_value(found, precision)
        if e is None or g is None:
            continue
        with working_precision(precision):
            if abs(g - e) > mpmath.mpf('1e-20') * (1 + abs(e)):
                return False
        checked += 1
        if checked >= 4:
            return True
    return checked > 0


def _symbol_values(values: dict[Basic, Basic]) -> dict[Symbol, Expr]:
    return {s: as_expr(v) for s, v in values.items() if isinstance(s, Symbol)}


# ---------------------------------------------------------------------------
# The public functions

def _curve_reduce(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    from .curves import curve_reduce
    return curve_reduce(f, x)


def trager_reduce(f: ExprLike, x: Symbol, rootsum: Optional[bool] = None) -> Optional[tuple[Expr, Expr]]:
    """``(F, h)`` with ``f == F' + h``: ``F`` the elementary part of the
    integral of the algebraic function ``f`` (the integral of the
    rational part, the exact part of the Hermite reduction and the
    logarithms of the residue classes whose divisors are torsion) and
    ``h`` the remaining integrand, with simple poles only, whose integral
    is not elementary or not found; ``None`` when ``f`` is not an
    algebraic function of ``x`` (one square root, one root of any index,
    or several and nested radicals, these through
    :mod:`sympy_extras.integrals.curves`).

    The logarithms of the residues which are the roots of an irreducible
    polynomial over the rationals of degree three or more (for one square
    root of a polynomial with rational coefficients) are a sum over those
    roots, ``RootSum(R(z), Lambda(z, z*log(v(z, x, y))/(kappa*n)))``
    (:mod:`sympy_extras.integrals.logsums`); rational and quadratic
    residues, and those of an even quartic whose roots are written with
    two square roots, are written explicitly, the logarithms with complex
    coefficients of a real integrand in real form (logarithms of moduli
    and arctangents). ``rootsum=True`` writes a sum for every residue
    polynomial of degree two or more, ``rootsum=False`` the explicit
    form always (``None`` when the roots have no closed form); see
    docs/conventions.md.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.trager import trager_reduce
    >>> x = symbols('x')
    >>> F, h = trager_reduce((x**3 + 1)/((x - 1)**2*sqrt(x**3 + 1)), x)
    >>> F
    -sqrt(x**3 + 1)/(x - 1)
    >>> h
    3*x**2/((2*x - 2)*sqrt(x**3 + 1))
    >>> trager_reduce(1/sqrt(x**3 + 1), x)
    (0, 1/sqrt(x**3 + 1))
    >>> trager_reduce((2*x**2 + 1)/((x**2 + 1)*sqrt(x**4 + x**2 + 1)), x)
    (-atan(x/sqrt(x**4 + x**2 + 1))/2, 3/(2*sqrt(x**4 + x**2 + 1)))
    >>> trager_reduce(1/((x**3 - 2)*sqrt(x**2 + 1)), x)[0]
    RootSum(58320*_t**6 - 3888*_t**4 + 108*_t**2 - 1, Lambda(_t, _t*log((-19440*_t**5 + 756*_t**3 - 6*_t*x - 12*_t + sqrt(x**2 + 1))/(-3240*_t**4 + 216*_t**2 + x - 4))/2))
    """
    f_ = to_expr(f)
    if rootsum is None:
        return _trager_reduce(f_, x, _curve_reduce)
    with rootsum_form(rootsum):
        return _trager_reduce(f_, x, _curve_reduce)


def _trager_reduce(f_: Expr, x: Symbol, curve: CurveReducer) -> Optional[tuple[Expr, Expr]]:
    """:func:`trager_reduce` with the reduction on a general curve
    ``curve`` (the face's writes the residues of fields without radicals
    with SymPy's ``CRootOf``)."""
    g, rational_roots = _polynomial_radicands(f_, x)
    result = attempt(lambda: _integrate(g, x, True), settings.timeout, native=True)
    if result is None:
        found = attempt(lambda: _index_n(f_, x), settings.timeout, native=True)
        if found is None:
            # several or nested radicals, roots of any index together:
            # Trager's algorithm on the curve of a primitive element
            found = attempt(lambda: curve(f_, x), settings.timeout, native=True)
        return found
    back: dict[Basic, Basic] = {}
    original = result.P
    if result.nonelementary is None and result.generators:
        # residues algebraic over the parameters: the parameters made
        # rational (a = delta**2/c for sqrt(a*c)) and the algorithm rerun
        made = _rational_parameters(result.generators, [s for s in _symbols(g) if s != x])
        if made is not None:
            substitution, back_ = made
            g_ = _replaced(g, dict(substitution))
            again = attempt(lambda: _integrate(g_, x, True), settings.timeout, native=True)
            if again is not None and again.nonelementary is not None:
                result, g = again, g_
                rational_roots = [(expand(_replaced(product, dict(substitution))), _replaced(y, dict(substitution)))
                                  for product, y in rational_roots]
                back = dict(back_)
    if result.nonelementary is None and [s for s in _symbols(f_) if s != x]:
        # still undecided with parameters: the logarithmic part over the
        # field of the residues of the parameters, on the general curve
        # (curves_parametric_logs), exact there
        on_curve = attempt(lambda: curve(f_, x), settings.timeout, native=True)
        if on_curve is not None and on_curve[1] == 0:
            return on_curve
    P = result.P
    F = _restored(_original_roots(result.elementary(), g, x, P), rational_roots)
    h = _restored(_original_roots(result.remainder_expr(), g, x, P), rational_roots)
    if back:
        # the radicand in the original parameters again (a + b*x**2 + c*x**4,
        # not the square of the reparametrization expanded)
        P_ = _replaced(P, back)
        F, h = _replaced(F, back), _replaced(h, back)
        F, h, P = _restored(F, [(expand(P_), sqrt(original))]), _restored(h, [(expand(P_), sqrt(original))]), original
    if not _verified(F, f_ - h, x, P):
        return None
    return F, h


def _rational_risch_de(f: Expr, g: Expr, x: Symbol) -> Optional[Expr]:
    """A rational function ``y`` of ``x`` with ``y' + f*y == g``, for
    ``f``, ``g`` rational in ``x`` (the Risch differential equation over
    ``QQ(x)``, :func:`sympy_extras.integrals.risch.rde.rischDE`); ``None``
    when there is none or the algorithm gives up."""
    from .risch import risch
    from .risch.rde import rischDE
    from .risch.tower import RationalFunction, TowerPoly
    fe = RationalFunction.from_expr(f)
    ge = RationalFunction.from_expr(g)

    def solve() -> Expr:
        DE = risch.DifferentialExtension.manual([TowerPoly.one(x)])
        fa, fd = risch.frac_in(fe, x)
        ga, gd = risch.frac_in(ge, x)
        try:
            ya, yd = rischDE(fa, fd, ga, gd, DE)
        except risch.NonElementaryIntegralException:
            raise NotImplementedError('no rational solution')
        return (ya.as_element() / yd.as_element()).as_expr()

    return attempt(solve, settings.timeout, native=True)


class _IndexN:
    """The integral of ``f`` rational in ``x`` and in one root of index
    ``n >= 3``: the elementary part ``F``, the remainder ``h`` (the
    components left) and the verdict: ``True`` when a component is proved
    not elementary (then the integral is not: the component ``A_k*y**k``
    is ``sum(zeta**(-l*k)*f(x, zeta**l*y))/n``, whose integral would be
    elementary with that of ``f``), ``False`` when every component is
    integrated, ``None`` otherwise."""

    def __init__(self, F: Expr, h: Expr, nonelementary: Optional[bool]) -> None:
        self.F: Final[Expr] = F
        self.h: Final[Expr] = h
        self.nonelementary: Final[Optional[bool]] = nonelementary


def _index_n(f: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(F, h)`` for ``f`` rational in ``x`` and in one root ``y = P**(1/n)``
    of index ``n >= 3`` of a squarefree polynomial: ``f`` is
    ``sum(A_k*y**k)`` in the integral basis ``1, y, ..., y**(n - 1)``, and
    the derivative of ``R*y**k`` stays in the component ``y**k`` (``y' =
    P'*y/(n*P)``), so each component integrates on its own, ``R`` a
    rational solution of the Risch differential equation ``R' +
    k*P'/(n*P)*R = A_k``, or, without one, the Hermite reduction and the
    logarithmic part on the curve ``y**n == P``
    (:func:`_component_with_logarithms`); ``h`` collects the components
    left (proved not elementary or undecided)."""
    found = _index_n_integral(f, x)
    if found is None:
        return None
    return found.F, found.h


def _index_n_integral(f: Expr, x: Symbol) -> Optional[_IndexN]:
    """:func:`_index_n` with the verdict (:class:`_IndexN`); ``None`` when
    ``f`` is not of that kind or the answer does not check."""
    from .risch.rationaltools import ratint
    parsed = _root_components(f, x)
    if parsed is None:
        return None
    P_, n, components = parsed
    linear = _linear_radicand(components, P_, n, x)
    if linear is not None and _verified(linear, f, x, P_):
        return _IndexN(linear, _ZERO, False)
    rational: Expr = ratint(components[0], x) if components[0] != 0 else _ZERO
    F: Expr = _ZERO
    h: Expr = _ZERO
    square_root_logs: list[_LogarithmTerm] = []
    proved = False
    undecided = False
    for k in range(1, n):
        A = components[k]
        if A == 0:
            continue
        y = _rational_risch_de(cancel(k * diff(P_, x) / (n * P_)), cancel(A), x)
        if y is None:
            # no rational solution: the logarithmic part on the curve
            component = _component_with_logarithms(A, P_, n, k, x)
            if component.found is None:
                h = h + A * pow(P_, Rational(k, n))
                if component.nonelementary is True:
                    proved = True
                else:
                    undecided = True
            else:
                F = F + component.found[0]
                square_root_logs.extend(component.found[1])
            continue
        F = F + cancel(y) * pow(P_, Rational(k, n))
    # the logarithms of a square root component joined with those of the
    # rational component which compensate their jumps (see _joined)
    rational, joined = _joined_logarithms(rational, square_root_logs, x)
    others = F.atoms(Log)
    F = rational + F + add(*[_square_logarithm(term, P_, n, x, others) for term in joined])
    # (nothing integrated: f == h, the components of the integral basis,
    # which the numerical check could not see as a zero difference)
    if F != 0 and not _verified(F, f - h, x, P_):
        return None
    return _IndexN(F, h, True if proved else (None if undecided else False))


def _linear_radicand(components: list[Expr], P: Expr, n: int, x: Symbol) -> Optional[Expr]:
    """The antiderivative of ``sum(components[k]*P**(k/n))`` for a radicand
    ``P = a*x + b`` of degree one, by the rational substitution ``x = (t**n
    - b)/a``, ``t = P**(1/n)``: one rational integral, whose logarithms
    are those of its own poles; ``None`` when ``P`` is not linear or the
    rational integral is not found. The components integrated one by one
    have poles which cancel in their sum, and their logarithms jump
    there (the bug: the antiderivative of ``1/(sqrt(x) + x**(1/3))`` was
    ``-log(x - 1) + 2*log(x**(1/6) - 1) - 2*log(x**(1/3) - 1) - ...``,
    real for ``x > 1`` and ``2*I*pi`` off for ``0 < x < 1``, where the
    integrand is continuous; it is ``6*x**(1/6) - 3*x**(1/3) + 2*sqrt(x) -
    6*log(x**(1/6) + 1)``)."""
    from .risch.rationaltools import ratint
    coefficients = _powers_of(expand(P), x)
    if max(coefficients) != 1 or any(c.free_symbols for c in coefficients.values()):
        return None
    a, b = coefficients[1], coefficients.get(0, _ZERO)
    t = _fresh('t')
    in_t: dict[Basic, Basic] = {x: (pow(t, Integer(n)) - b) / a}
    integrand = add(*[_replaced(A, in_t) * pow(t, Integer(k)) for k, A in enumerate(components) if A != 0])
    rational = cancel(integrand * n * pow(t, Integer(n - 1)) / a)
    if not rational.is_rational_function(t):
        return None
    found = attempt(lambda: ratint(rational, t), _FIELD_SECONDS * 5, native=True)
    if found is None or found.has(I):
        return None
    return _replaced(found, {t: pow(P, Rational(1, n))})


# ---------------------------------------------------------------------------
# Roots of index n >= 3: the logarithmic part on the curve y**n = P

#: the largest degree over the rationals of the field of the residues on a
#: curve ``y**n = P`` for which the logarithmic part is searched (the
#: linear algebra runs over that field)
_INDEX_N_FIELD_DEGREE: Final[int] = 12

#: the time allowed to the construction of that field (the primitive
#: element of nested radicals may not come within the limit of the
#: integral)
_FIELD_SECONDS: Final[float] = 2.0

#: the largest proved bound on the torsion order whose divisors are tried
#: as the orders of the residue divisors (beyond, the linear systems are
#: too large)
_LARGEST_TORSION_BOUND: Final[int] = 144

#: the primes scanned for two of residue degree one of the field of the
#: residues, modulo which the orders of the residue divisors are computed
_MODULAR_PRIMES: Final[int] = 300

#: the largest number of unknowns of the linear system for ``m*D``
#: principal over a prime field (it grows with ``m``)
_LARGEST_SYSTEM: Final[int] = 240


def _rational_square_root(r: Expr) -> Optional[Rational]:
    """The rational square root of the rational ``r``, or ``None``."""
    if not isinstance(r, Rational) or r.p < 0:
        return None
    p, q = math.isqrt(r.p), math.isqrt(r.q)
    if p * p != r.p or q * q != r.q:
        return None
    return Rational(p, q)


def _constant_times_square(A: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(k, s)`` with ``A == k*s**2``, ``k`` a rational and ``s`` a
    polynomial in ``x`` with rational coefficients, or ``None``."""
    coefficient, factors = factor_list(A, x)
    if not isinstance(coefficient, Rational):
        return None
    root: Expr = _ONE
    for factor_, multiplicity in factors:
        if not isinstance(multiplicity, Integer) or multiplicity.p % 2:
            return None
        root = root * pow(factor_, Integer(multiplicity.p // 2))
    return coefficient, expand(root)


def _square_root_of(u: Expr, v: Expr, Q: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(s, t)``, polynomials in ``x``, with ``u + v*w == k*(s + t*w)**2``
    for a rational ``k`` and ``w**2 == Q``, or ``None``: ``u = k*(s**2 +
    t**2*Q)``, ``v = 2*k*s*t``, so that the norm ``u**2 - v**2*Q`` is the
    square of ``m = k*(s**2 - t**2*Q)``, ``(u + m)/2 = k*s**2`` and ``(u -
    m)/2 = k*t**2*Q``."""
    try:
        if v == 0 or not all(e.is_polynomial(x) for e in (u, v, Q)):
            return None
        norm = _constant_times_square(expand(u**2 - v**2 * Q), x)
        if norm is None:
            return None
        scale = _rational_square_root(norm[0])
        if scale is None:
            return None
        m = scale * norm[1]
        for sign_ in (_ONE, -_ONE):
            A = expand((u + sign_ * m) / 2)
            B = cancel((u - sign_ * m) / (2 * Q))
            if A == 0 or B == 0 or not B.is_polynomial(x):
                continue
            first, second = _constant_times_square(A, x), _constant_times_square(B, x)
            if first is None or second is None:
                continue
            k, s_ = first
            ratio = _rational_square_root(cancel(second[0] / k))
            if ratio is None:
                continue
            t = ratio * second[1]
            if expand(k * (s_**2 + t**2 * Q) - u) != 0:
                continue
            if expand(2 * k * s_ * t - v) == 0:
                return s_, t
            if expand(2 * k * s_ * t + v) == 0:
                return s_, -t
    except _FAILURES:
        return None
    return None


def _square_logarithm(term: _LogarithmTerm, P: Expr, n: int, x: Symbol, others: set[Basic]) -> Expr:
    """The logarithm ``term`` of the square root component of the root
    ``y = P**(1/n)`` (``n`` even, ``w = sqrt(P) = y**(n/2)``): when ``u +
    v*w`` is a constant times the square of ``s + t*w``, twice the
    logarithm of ``s + t*y**(n/2)`` split into the logarithms of its
    factors over the curve (:func:`_log_of_factors`), those of the other
    components.

    The logarithms of the other components are of such factors, which
    change sign inside the real domain where ``s + t*w`` does (the bug:
    the derivative of ``log(y + 1)/3`` with ``y = (1 - 3*x - 2*x**2)**(1/4)``
    integrated to ``-log(y - 1)/6 + log(y + 1)/6 + log(N)/12`` with ``N =
    -(y**2 - 1)**2/2`` of constant sign: the first jumped by ``I*pi/6`` at
    ``x = -3/2``, where the integrand is continuous); written with the
    same factors, ``log(y - 1)/6`` from ``log(N)/12``, the jumps cancel
    term by term (the sum is ``log(y + 1)/3``). The split is kept only
    when each of its logarithms is one of ``others``, those of the other
    components: a factor of its own would bring jumps of its own."""
    P = expand(P)
    if n % 2 or not isinstance(term.w, Pow) or expand(term.w.base) != P or term.w.exp != Rational(1, 2) \
            or term.denominator.has(x):
        return term.expr()
    found = _square_root_of(term.u, term.v, P, x)
    if found is None:
        return term.expr()
    s_, t = found
    X = _fresh('x', real=True)
    Y = _fresh('y', real=True)
    P_X = _replaced(P, {x: X})
    M = expand(_replaced(s_, {x: X}) + _replaced(t, {x: X}) * pow(Y, Integer(n // 2)))
    logs = _replaced(_log_of_factors(M, X, Y, n, P_X), {X: x, Y: pow(P, Rational(1, n))})
    if not logs.atoms(Log) <= others:
        return term.expr()
    return 2 * term.coefficient * logs


class _Component:
    """The integral of a component ``A*y**k`` on ``y**n == P``: the
    antiderivative and the logarithms of a square root component to join
    with those of the rational component (``found``, ``None`` when not
    found), and the verdict (``True`` proved not elementary, ``False``
    found, ``None`` undecided)."""

    def __init__(self, found: Optional[tuple[Expr, list[_LogarithmTerm]]], nonelementary: Optional[bool]) -> None:
        self.found: Final[Optional[tuple[Expr, list[_LogarithmTerm]]]] = found
        self.nonelementary: Final[Optional[bool]] = nonelementary


def _component_with_logarithms(A: Expr, base: Expr, n: int, k: int, x: Symbol) -> _Component:
    """An antiderivative of the component ``A*y**k`` (``A`` rational in
    ``x``, ``y**n == P`` squarefree, ``1 <= k < n``) with logarithms of
    functions of the curve, verified by differentiation, or the proof
    that there is none (a pole of order two at infinity after the
    Hermite reduction, a residue divisor which is not torsion, or a
    differential of the first kind left); undecided otherwise. A
    component with ``gcd(k, n) > 1`` is one of the index ``n/gcd(k, n)``
    (``A*y**2`` on ``y**4 == P`` is ``A*sqrt(P)``), whose logarithms on the
    curve ``w**2 == P`` are returned apart, to be joined with those of the
    rational component (:func:`_joined_logarithms`)."""
    g = math.gcd(k, n)
    if g > 1:
        n, k = n // g, k // g
    if n == 2:
        result = _integrate(A * sqrt(base), x, True)
        if result is None:
            return _Component(None, None)
        if not result.remainder.is_zero():
            return _Component(None, True if result.nonelementary is True else None)
        return _Component((result.exact_part() + result.rational_logs, list(result.logs)), False)
    parameters = sorted({s for s in _symbols(base) + _symbols(A) if s != x}, key=str)
    if parameters:
        return _parametric_component(A, base, n, k, x, parameters)
    try:
        P = _rationals().from_expr(base, x)
    except ValueError:
        return _Component(None, None)
    reduced = _hermite_index_n(A, P, n, k, x)
    if reduced is None:
        # a pole of order two or more at infinity which no function of
        # the curve removes
        return _Component(None, True)
    terms, M, D = reduced
    y = pow(base, Rational(1, n))
    exact: Expr = add(*[S_.to_expr() / T_.to_expr() * pow(y, Integer(k)) for S_, T_ in terms])
    if M.is_zero:
        found: Expr = exact
    else:
        logs, nonelementary = _logarithms_index_n(M, D, P, n, k, x)
        if logs is None:
            return _Component(None, nonelementary)
        found = exact + logs
    if not _verified(found, A * pow(y, Integer(k)), x, base):
        return _Component(None, None)
    return _Component((found, []), False)


#: the values given to the parameters of a component on ``y**n == P`` to
#: decide its integral at one value (:func:`_parametric_component`), and
#: the number of good ones tried
_SPECIAL_VALUES: Final[tuple[int, ...]] = (2, 3, 5, 7, -3, 11, 13, -5)
_SPECIALIZATIONS: Final[int] = 2

#: the values of the new parameters ``delta`` (positive) at which the
#: places of a parametric integrand are specialized for the torsion test
_POSITIVE_VALUES: Final[tuple[int, ...]] = (2, 3, 5, 7, 11, 13)


def _parametric_component(A: Expr, base: Expr, n: int, k: int, x: Symbol, parameters: list[Symbol]) -> _Component:
    """The integral of the component ``A*y**k`` on ``y**n == P`` with the
    parameters ``parameters``, for their generic values: the Hermite
    reduction over ``QQ(a, ...)`` (a pole of order two or more at
    infinity proves the integral not elementary), and the verdict on the
    logarithmic part at values of the parameters where the reduced
    differential ``M*y**k/(D*P) dx`` has a good specialization.

    The argument (Davenport 1981, chapter 6, for constants transcendental
    over the rationals): at a value ``a0`` where the coefficients of ``M``,
    ``D``, ``P`` have no pole, ``P(a0)`` and ``D(a0)`` keep their degrees
    and stay squarefree, and ``D(a0)`` is coprime to ``P(a0)`` and to
    ``M(a0)``, the curve has good reduction (a smooth proper model over
    the local ring at ``a0``) and the residues of the differential are
    regular there. If the generic integral were elementary, the
    differential would be ``sum(beta_j/m_j*du_j/u_j)`` with ``beta_j``
    among its residues (Risch, Trager: it has simple poles only), and,
    each ``u_j`` normalised to a unit at the special fiber, its value at
    ``a0`` would be ``sum(beta_j(a0)/m_j*du_j(a0)/u_j(a0))``: elementary
    too. So a value ``a0`` at which the integral is proved not elementary
    (:func:`_logarithms_index_n`) proves the generic integral not
    elementary. The generic logarithmic part is computed when the
    residues are rational in the parameters up to algebraic constants and
    ``n``-th roots of the parameters, or of one factor ``u*a + v`` linear
    in a parameter (:func:`_parametric_logarithms`);
    the integral is otherwise left undecided unless a specialization
    proves it not elementary."""
    F = _parametric(parameters)
    try:
        P = F.from_expr(base, x)
        reduced = _hermite_index_n_over(A, P, n, k, x, F)
    except _FAILURES:
        return _Component(None, None)
    if reduced is None:
        # a pole of order two or more at infinity for the generic values
        return _Component(None, True)
    terms, M, D = reduced
    y = pow(base, Rational(1, n))
    exact: Expr = add(*[F.poly_expr(S_) / F.poly_expr(T_) * pow(y, Integer(k)) for S_, T_ in terms])
    if not M.is_zero:
        logs, verdict = _parametric_logarithms(M, D, P, F, n, k, x, parameters, base)
        if logs is not None:
            found = exact + logs
            if _verified(found, A * pow(y, Integer(k)), x, base):
                return _Component((found, []), False)
            return _Component(None, None)
        if verdict is True:
            return _Component(None, True)
        tried = 0
        for values in _special_values(parameters):
            special = _specialized([M, D, P], F, values, x)
            if special is None or not _good_specialization(special, P.degree, D.degree):
                continue
            M0, D0, P0 = special
            _, nonelementary = _logarithms_index_n(M0, D0, P0, n, k, x)
            if nonelementary is True:
                return _Component(None, True)
            tried += 1
            if tried == _SPECIALIZATIONS:
                break
        return _Component(None, None)
    if not _verified(exact, A * pow(y, Integer(k)), x, base):
        return _Component(None, None)
    return _Component((exact, []), False)


def _parametric_logarithms(M: DensePoly[SparseFracElement[Fraction]], D: DensePoly[SparseFracElement[Fraction]],
                           P: DensePoly[SparseFracElement[Fraction]], F: _Field[SparseFracElement[Fraction]], n: int,
                           k: int, x: Symbol, parameters: list[Symbol], base: Expr
                           ) -> tuple[Optional[Expr], Optional[bool]]:
    """The logarithmic part of ``M*y**k/(D*P) dx`` on ``y**n == P`` over
    ``QQ(a, ...)`` for generic values of the parameters, as
    :func:`_logarithms_index_n` over the rationals, when the norms
    ``rho**n`` of the residues are rational functions of the parameters
    whose ``n``-th roots are rational after ``a = delta**N`` (``N`` the
    least such power for each parameter ``a`` appearing in a norm with an
    exponent not divisible by ``n``), or after ``u*a + v = delta**N`` when
    the factor of the norms with such an exponent is ``u*a + v`` rather
    than ``a`` (:func:`_root_parts`; ``a = (delta**N - v)/u`` is a
    polynomial in ``delta``): the residues are then in ``K(delta,
    ...)`` with ``K`` the number field of ``zeta`` and of the roots of
    rational constants, where the places and the functions are found.
    The antiderivative in ``delta`` holds for every ``delta`` (an identity
    in ``delta``), so ``delta = a**(1/N)`` (``(u*a + v)**(1/N)``) gives
    the antiderivative in ``a``. The orders of the residue divisors are those of their
    specializations at a value of the ``delta`` where the curve, the
    differential and the places have good reduction (the specialization
    is injective on the torsion of the Jacobian, which is étale in
    characteristic zero), found by :class:`_TorsionSearch` there. Returns
    the logarithms and ``False``, or ``None`` and ``True`` when proved not
    elementary, ``None`` and ``None`` otherwise."""
    d = P.degree
    tau = _fresh('tau')
    R = _resultant_in(D, -(M**n), D.diff()**n * P**(n - k), 1, tau)
    norms: list[Expr] = []
    if R.degree >= 1:
        for e in _factor_exprs(F, R, tau):
            coefficients = _powers_of(e, tau)
            degree = max(coefficients)
            if degree == 0:
                continue
            if degree > 1:
                # norms algebraic over the field of the parameters
                return None, None
            c0 = coefficients.get(0, _ZERO)
            if c0 != 0:
                norms.append(cancel(-c0 / coefficients[1]))
    kappa = _residue_at_infinity(M, D, P, n, k) if d % n == 0 else F.domain.zero
    radicands = list(norms)
    if not F.domain.is_zero(kappa):
        radicands.append(F.expr(P.LC))
    # the base u*a + v of each parameter a whose powers in the norms are not
    # n-th powers (a itself, or one linear factor), the same for all norms
    bases: dict[Symbol, tuple[int, int]] = {}
    for value in radicands:
        found_parts = _root_parts(value, n, parameters)
        if found_parts is None:
            return None, None
        for p, pair in found_parts[3].items():
            if bases.setdefault(p, pair) != pair:
                return None, None
    splits: list[tuple[Rational, dict[Symbol, int], Expr]] = []
    for value in radicands:
        found_parts = _root_parts(value, n, parameters, bases)
        if found_parts is None:
            return None, None
        splits.append(found_parts[:3])
    powers = {p: math.lcm(1, *[n // math.gcd(exponents.get(p, 0), n) for _, exponents, _ in splits])
              for p in parameters}
    deltas = [_fresh(p.name, positive=True) for p in parameters]
    # a = delta**N, or u*a + v = delta**N: a rational function of delta
    to_delta: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    for p, delta in zip(parameters, deltas):
        u_, v_ = bases.get(p, (1, 0))
        to_delta[p] = (pow(delta, Integer(powers[p])) - v_) / u_
        back[delta] = pow(u_ * p + v_, Rational(1, powers[p]))
    z = _fresh('z')
    zeta = _primitive_root_of_unity(n, z)
    if zeta is None:
        return None, None
    constant_roots: list[Expr] = []
    rests: list[Expr] = []
    for c, exponents, g in splits:
        root = _preferably_real_root(c, n, z) if c != 1 else _ONE
        if root is None:
            return None, None
        constant_roots.append(root)
        monomial = mul(*[pow(delta, Integer(powers[p] * exponents.get(p, 0) // n)) for p, delta in zip(parameters, deltas)])
        rests.append(expand_mul(monomial * _replaced(g, to_delta)))
    generators = [zeta] + sorted({r for r in constant_roots if not isinstance(r, Rational)}, key=str)
    N = attempt(lambda: _NumberField(generators, _INDEX_N_FIELD_DEGREE), _FIELD_SECONDS, native=True)
    if N is None or N.degree > _INDEX_N_FIELD_DEGREE:
        return None, None
    ring: SparsePolynomialRing[Number] = SparsePolynomialRing(N.field, [delta.name for delta in deltas])
    K: SparseFractionField[Number] = SparseFractionField(ring)
    L: _Field[SparseFracElement[Number]] = _Field(K, N, list(deltas), False)
    try:
        M_, D_, P_ = (L.from_expr(_replaced(F.poly_expr(p), to_delta), x) for p in (M, D, P))
        values = [K.mul(L.element(root), L.element(rest)) for root, rest in zip(constant_roots, rests)]
        zeta_ = L.element(zeta)
    except _FAILURES:
        return None, None
    finite = _finite_places(M_, D_, P_, n, k, values[:len(norms)], zeta_)
    if finite is None:
        return None, None
    infinite: list[_PlaceAtInfinity[SparseFracElement[Number]]] = []
    if not F.domain.is_zero(kappa):
        infinite = _infinite_places(values[-1], L.element(_replaced(F.expr(kappa), to_delta)), n, k, zeta_, K)
    if not finite and not infinite:
        return None, True if _is_first_kind(_logarithmic_difference([], M_, D_, P_, n, k, x), P_, n) else None
    special = _special_places(finite, infinite, M, D, P, F, N.field, parameters, powers, x, bases)
    if special is None:
        return None, None
    finite0, infinite0, P0 = special
    search = _TorsionSearch(finite0, infinite0, N.field, P0, n, x)
    P_delta = _replaced(base, to_delta)
    logs = _orbit_logarithms(finite, infinite, zeta_, P_, n, x, search)
    if logs is None or not _logarithmic_derivative_matches(logs, M_, D_, P_, n, k, x):
        residues = [place.rho for place in finite] + [point.rho for point in infinite]
        basis = _basis_logarithms(finite, infinite, _parametric_vectors(residues, ring, N.field), P_, n, x, search)
        if basis is None:
            return None, None
        logs, torsion = basis
        if torsion is None:
            return None, None
        if not torsion:
            return None, True
        difference = _logarithmic_difference(logs, M_, D_, P_, n, k, x)
        if any(c.numer for c in difference):
            return None, True if _is_first_kind(difference, P_, n) else None
    return _replaced(_real_logarithms(logs, L, P_delta, n, x), back), False


def _root_parts(value: Expr, n: int, parameters: list[Symbol], fixed: Optional[dict[Symbol, tuple[int, int]]] = None
                ) -> Optional[tuple[Rational, dict[Symbol, int], Expr, dict[Symbol, tuple[int, int]]]]:
    """``c, exponents, g, bases`` with ``value ==
    c*prod(B_a**exponents[a])*g**n``, ``B_a = u*a + v`` for ``u, v =
    bases.get(a, (1, 0))`` (``fixed`` when given: the bases chosen for all
    the norms), ``c`` rational and ``g`` a rational function of the
    parameters, or ``None`` when a factor other than the ``B_a`` has an
    exponent not divisible by ``n``, or two factors linear in the same
    parameter do."""
    numerator, denominator = fraction(cancel(value))
    c: Expr = _ONE
    factors_of: list[tuple[Expr, int]] = []
    for part, sign_ in ((numerator, 1), (denominator, -1)):
        try:
            coefficient, factors = factor_list(part)
        except _FAILURES:
            return None
        c = c * pow(coefficient, Integer(sign_))
        for f, multiplicity in factors:
            if not isinstance(multiplicity, Integer):
                return None
            factors_of.append((f, sign_ * multiplicity.p))
    if not isinstance(c, Rational):
        return None
    linear = [(f, e, _linear_base(f, parameters)) for f, e in factors_of]
    bases: dict[Symbol, tuple[int, int]] = {}
    if fixed is not None:
        bases = dict(fixed)
    else:
        for _, e, base in linear:
            if base is not None and e % n:
                p, u, v = base
                if bases.setdefault(p, (u, v)) != (u, v):
                    return None
    g: Expr = _ONE
    exponents: dict[Symbol, int] = {}
    for f, e, base in linear:
        if base is not None and bases.get(base[0], (1, 0)) == (base[1], base[2]):
            exponents[base[0]] = exponents.get(base[0], 0) + e
        elif e % n == 0:
            g = g * pow(f, Integer(e // n))
        else:
            return None
    return c, exponents, g, {p: base for p, base in bases.items() if base != (1, 0)}


def _linear_base(f: Expr, parameters: list[Symbol]) -> Optional[tuple[Symbol, int, int]]:
    """``a, u, v`` when the irreducible factor ``f`` is ``u*a + v``, ``a`` a
    parameter, ``u`` and ``v`` integers (``u`` positive)."""
    if isinstance(f, Symbol) and f in parameters:
        return f, 1, 0
    present = [p for p in parameters if f.has(p)]
    if len(present) != 1:
        return None
    p = present[0]
    try:
        coefficients = Poly(f, p).all_coeffs()
    except _FAILURES:
        return None
    if len(coefficients) != 2 or not all(isinstance(c, Integer) for c in coefficients):
        return None
    u, v = coefficients
    if not isinstance(u, Integer) or not isinstance(v, Integer):
        return None
    if u.p < 0:
        return p, -u.p, -v.p
    return p, u.p, v.p


def _parametric_vectors(values: list[SparseFracElement[Number]], ring: SparsePolynomialRing[Number],
                        N: AlgebraicField) -> list[list[Fraction]]:
    """The coordinates over the rationals of elements of ``N(delta, ...)``:
    over a common denominator, the coordinates in ``N`` of the
    coefficients of every monomial in the ``delta``."""
    common = ring.one
    for value in values:
        common = ring.mul(common, value.denom)
    numerators = [ring.mul(value.numer, ring.exquo(common, value.denom)) for value in values]
    monomials = sorted({m for p in numerators for m in p.terms})
    vectors: list[list[Fraction]] = []
    for p in numerators:
        vector: list[Fraction] = []
        for row in _number_vectors([p.terms.get(m, N.zero) for m in monomials], N):
            vector.extend(row)
        vectors.append(vector)
    return vectors


def _number_at(c: SparseFracElement[Number], N: AlgebraicField, point: list[int]) -> Number:
    """The element ``c`` of ``N(delta, ...)`` at ``delta = point``;
    ``ZeroDivisionError`` when its denominator vanishes there."""
    def value(p: PolyElement[Number]) -> Number:
        total = N.zero
        for monomial, coefficient in p.terms.items():
            power = 1
            for exponent, v in zip(monomial, point):
                power *= v**exponent
            total = N.add(total, N.mul(coefficient, N.from_int(power)))
        return total
    denominator = value(c.denom)
    if N.is_zero(denominator):
        raise ZeroDivisionError('a pole of the specialization')
    return N.exquo(value(c.numer), denominator)


def _special_places(finite: list[_Places[SparseFracElement[Number]]],
                    infinite: list[_PlaceAtInfinity[SparseFracElement[Number]]], M: DensePoly[SparseFracElement[Fraction]],
                    D: DensePoly[SparseFracElement[Fraction]], P: DensePoly[SparseFracElement[Fraction]],
                    F: _Field[SparseFracElement[Fraction]], N: AlgebraicField, parameters: list[Symbol],
                    powers: dict[Symbol, int], x: Symbol, bases: Optional[dict[Symbol, tuple[int, int]]] = None
                    ) -> Optional[tuple[list[_Places[Number]], list[_PlaceAtInfinity[Number]], DensePoly[Fraction]]]:
    """The places at ``delta = delta0`` (``a = delta0**N``, or ``u*a + v =
    delta0**N`` with ``u, v = bases[a]``) for the first values of
    :data:`_SPECIAL_VALUES` where the reduced differential specializes well
    (:func:`_good_specialization`) and the places keep their degrees, stay
    squarefree, distinct and off the ramified points, with the radicand
    there; ``None`` without such values."""
    count = len(_POSITIVE_VALUES)
    shifts = bases if bases is not None else {}
    for i in range(count):
        deltas = [_POSITIVE_VALUES[(i + j) % count] for j in range(len(parameters))]
        values: dict[Basic, Basic] = {}
        for p, v in zip(parameters, deltas):
            u_, v_ = shifts.get(p, (1, 0))
            values[p] = Rational(v**powers[p] - v_, u_)
        special = _specialized([M, D, P], F, values, x)
        if special is None or not _good_specialization(special, P.degree, D.degree):
            continue
        P0 = special[2]
        try:
            finite0: list[_Places[Number]] = []
            product = DensePoly([N.one], N, x)
            P0_ = DensePoly([N.from_rational(c) for c in P0.rep], N, x)
            seen: set[int] = set()
            for place in finite:
                G0 = DensePoly([_number_at(c, N, deltas) for c in place.G.rep], N, x)
                W0 = DensePoly([_number_at(c, N, deltas) for c in place.W.rep], N, x)
                rho0 = _number_at(place.rho, N, deltas)
                if G0.degree != place.G.degree or not G0.is_squarefree or G0.gcd(P0_).degree > 0 \
                        or N.is_zero(rho0):
                    raise ZeroDivisionError('bad reduction of the places')
                if place.group not in seen:
                    seen.add(place.group)
                    product = product * G0
                finite0.append(_Places(G0, W0.rem(G0), rho0, place.group, P0_, place.n))
            if not product.is_squarefree:
                raise ZeroDivisionError('places meet')
            infinite0: list[_PlaceAtInfinity[Number]] = []
            for point_ in infinite:
                s0 = _number_at(point_.s, N, deltas)
                if N.is_zero(s0):
                    raise ZeroDivisionError('bad reduction at infinity')
                infinite0.append(_PlaceAtInfinity(s0, _number_at(point_.rho, N, deltas)))
        except (ZeroDivisionError, NotInvertible, ValueError):
            continue
        return finite0, infinite0, P0
    return None


def _special_values(parameters: list[Symbol]) -> list[dict[Basic, Basic]]:
    """Values of the parameters (integers, a different one for each
    parameter) at which a parametric integral is specialized."""
    count = len(_SPECIAL_VALUES)
    return [{p: Integer(_SPECIAL_VALUES[(i + j) % count]) for j, p in enumerate(parameters)} for i in range(count)]


def _specialized(polys: list[DensePoly[T]], F: _Field[T], values: dict[Basic, Basic], x: Symbol
                 ) -> Optional[list[DensePoly[Fraction]]]:
    """The polynomials over ``F`` (the rational functions of the
    parameters) with the values ``values`` of the parameters, over the
    rationals, with their degrees; ``None`` when a coefficient has a pole
    there."""
    found: list[DensePoly[Fraction]] = []
    for p in polys:
        coefficients: list[Fraction] = []
        for c in p.rep:
            numerator, denominator = fraction(cancel(F.expr(c)))
            value = _replaced(denominator, values)
            if not isinstance(value, Rational) or value == 0:
                return None
            numerator_value = _replaced(numerator, values)
            if not isinstance(numerator_value, Rational):
                return None
            quotient = numerator_value / value
            if not isinstance(quotient, Rational):
                return None
            coefficients.append(Fraction(quotient.p, quotient.q))
        found.append(DensePoly(coefficients, QQ, x))
    return found


def _good_specialization(special: list[DensePoly[Fraction]], degree_P: int, degree_D: int) -> bool:
    """Whether ``M0, D0, P0`` (``M, D, P`` at values of the parameters) is a
    good specialization of the reduced differential ``M*y**k/(D*P) dx``:
    ``P0`` and ``D0`` of the generic degrees, squarefree, ``D0`` coprime
    to ``P0`` and to ``M0``."""
    M0, D0, P0 = special
    if P0.degree != degree_P or D0.degree != degree_D:
        return False
    if not P0.is_squarefree or not D0.is_squarefree:
        return False
    return P0.gcd(D0).degree == 0 and not M0.is_zero and M0.gcd(D0).degree == 0


def _hermite_index_n(A: Expr, P: DensePoly[Fraction], n: int, k: int, x: Symbol
                     ) -> Optional[tuple[list[tuple[DensePoly[Fraction], DensePoly[Fraction]]], DensePoly[Fraction],
                                         DensePoly[Fraction]]]:
    """:func:`_hermite_index_n_over` the rationals.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.domains import QQ
    >>> from sympy_extras.polys.polyclasses import DensePoly
    >>> from sympy_extras.integrals.trager import _hermite_index_n
    >>> x = symbols('x')
    >>> P = DensePoly.from_expr(x**3 + 1, x, QQ)
    >>> terms, M, D = _hermite_index_n(1/(x**4*(x**3 + 1)), P, 3, 2, x)
    >>> D.to_expr(), [T.to_expr() for _, T in terms]
    (x, [x**3])
    """
    return _hermite_index_n_over(A, P, n, k, x, _rationals())


def _hermite_index_n_over(A: Expr, P: DensePoly[T], n: int, k: int, x: Symbol, F: _Field[T]
                          ) -> Optional[tuple[list[tuple[DensePoly[T], DensePoly[T]]], DensePoly[T], DensePoly[T]]]:
    """The Hermite reduction of ``A*y**k dx`` on ``y**n == P`` over the
    field ``F`` (the rationals, or the rational functions of the
    parameters, whose values are then generic): the terms
    ``(S, T)`` of the exact part ``sum(S*y**k/T)`` and ``M, D`` with
    ``A*y**k == sum((S*y**k/T)') + M*y**k/(D*P)``, ``D`` squarefree and
    coprime to ``P`` (the remainder has simple poles at the finite
    points) and the polynomial part of ``M/D`` of degree below ``deg P -
    1``; ``None`` when the remainder keeps a pole of order two or more at
    infinity, which no function of the curve removes (the integral is
    then not elementary).

    The multiple factor ``V**e`` of the denominator coprime to ``P`` is
    lowered by ``S*y**k/V**(e - 1)``, the factor ``P**j`` (``j >= 2``, the
    ramified points, where a pole of ``P`` of order one is no pole of the
    differential) by ``S*y**k/P**(j - 1)``, and the polynomial part by
    ``c*x**i*y**k``, whose derivative has the numerator ``c*(i + k*deg
    P/n)*lc(P)*x**(i + deg P - 1) + ...`` over ``P``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.trager import _hermite_index_n_over, _parametric
    >>> x, a = symbols('x a')
    >>> F = _parametric([a])
    >>> P = F.from_expr(x**3 + a, x)
    >>> terms, M, D = _hermite_index_n_over(1/(x**4*(x**3 + a)), P, 3, 2, x, F)
    >>> F.poly_expr(D), [F.poly_expr(T) for _, T in terms]
    (x, [x**3])
    """
    K = F.domain

    def ratio(p: int, q: int) -> T:
        return K.exquo(K.from_int(p), K.from_int(q))

    numerator, denominator = fraction(cancel(A))
    M = F.from_expr(numerator, x)
    D = F.from_expr(denominator, x)
    j = 0
    while True:
        quotient, remainder = D.div(P)
        if not remainder.is_zero:
            break
        D, j = quotient, j + 1
    if j == 0:
        M, j = M * P, 1
    terms: list[tuple[DensePoly[T], DensePoly[T]]] = []
    kn = ratio(k, n)
    while j >= 2:
        c = ratio((j - 1) * n - k, n)
        S_ = -(M * _inverse((D * P.diff()).mul_ground(c), P)).rem(P)
        M = (M - D * (S_.diff() * P - (S_ * P.diff()).mul_ground(c))).exquo(P)
        terms.append((S_, P**(j - 1)))
        j -= 1
    while True:
        common = M.gcd(D)
        M, D = M.exquo(common), D.exquo(common)
        _, factors = D.sqf_list()
        ramified = [(V.gcd(P), e) for V, e in factors if V.gcd(P).degree > 0]
        if ramified:
            # a factor V**e of D dividing P: with P = V*P1 the differential
            # is M*y**k/(V**(e + 1)*U*P1), a pole of order n*e - k + 1 at
            # the ramified points, removed down to e = 0 by S*y**k/V**e
            V, e = ramified[0]
            U_ = D.exquo(V**e)
            P1 = P.exquo(V)
            c = ratio(e * n - k, n)
            S_ = -(M * _inverse((U_ * V.diff() * P1).mul_ground(c), V)).rem(V)
            subtracted = S_.diff() * V * P1 + (S_ * V * P1.diff()).mul_ground(kn) - (S_ * V.diff() * P1).mul_ground(c)
            M = (M - U_ * subtracted).exquo(V)
            D = U_ * V**(e - 1)
            terms.append((S_, V**e))
            continue
        multiple = [(V, e) for V, e in factors if e >= 2]
        if not multiple:
            break
        V, e = max(multiple, key=lambda pair: pair[1])
        U_ = D.exquo(V**e)
        c = K.from_int(e - 1)
        S_ = -(M * _inverse((U_ * V.diff() * P).mul_ground(c), V)).rem(V)
        subtracted = S_.diff() * V * P - (S_ * V.diff() * P).mul_ground(c) + (S_ * P.diff() * V).mul_ground(kn)
        M = (M - U_ * subtracted).exquo(V)
        D = U_ * V**(e - 1)
        terms.append((S_, V**(e - 1)))
    q, r = M.div(D)
    d = P.degree
    S_ = P.new([])
    while not q.is_zero and q.degree >= d - 1:
        i = q.degree - d + 1
        c = K.exquo(q.LC, K.mul(P.LC, ratio(i * n + k * d, n)))
        monomial = _monomial(c, i, K, x)
        S_ = S_ + monomial
        q = q - (monomial.diff() * P + (monomial * P.diff()).mul_ground(kn))
    if not S_.is_zero:
        terms.append((S_, P.new([K.one])))
    # the order of q*y**k/P dx at a point at infinity is
    # -e*(deg q + 1 - d + k*d/n) - 1, e = n/gcd(n, d): a pole of order two
    # or more when n*(deg q + 1 - d) + k*d >= gcd(n, d)
    if not q.is_zero and n * (q.degree + 1 - d) + k * d >= math.gcd(n, d):
        return None
    M = q * D + r
    common = M.gcd(D)
    M, D = M.exquo(common), D.exquo(common)
    return terms, M, D


class _Places(Generic[T]):
    """The places of the curve ``y**n == P`` above the roots of ``G``
    (unramified: ``G`` coprime to ``P``) on the branch ``y == W`` modulo
    ``G``, where the differential has the residue ``rho``; ``group`` is
    the index of the norm ``rho**n`` of the residue (the places above
    the same roots on the ``n`` branches share it). Over the field of the
    residues, or over the residue field of a prime of it
    (:class:`_Modular`)."""

    def __init__(self, G: DensePoly[T], W: DensePoly[T], rho: T, group: int, P: DensePoly[T], n: int) -> None:
        self.G: Final[DensePoly[T]] = G
        self.W: Final[DensePoly[T]] = W
        self.rho: Final[T] = rho
        self.group: Final[int] = group
        self.P: Final[DensePoly[T]] = P
        self.n: Final[int] = n
        #: the branch lifted modulo G**N with the inverse of n*W**(n - 1)
        #: there, for the largest N computed (a cache)
        self.lifted: tuple[int, DensePoly[T], DensePoly[T]] = (
            1, W, _inverse((W**(n - 1)).mul_ground(P.domain.from_int(n)), G))

    def branch(self, N: int) -> DensePoly[T]:
        """``W`` with ``W**n == P`` modulo ``G**N``, by Hensel's lifting
        with the precision doubled at each step (``W - (W**n - P)*I`` and
        ``I*(2 - n*W**(n - 1)*I)`` modulo ``G**(2*N)``), continued from
        the largest precision reached before."""
        precision, W, I_ = self.lifted
        K = self.P.domain
        n_ = K.from_int(self.n)
        two = self.G.new([K.from_int(2)])
        while precision < N:
            precision = min(2 * precision, N)
            modulus = self.G**precision
            W = (W - ((_power_modulo(W, self.n, modulus) - self.P) * I_).rem(modulus)).rem(modulus)
            I_ = (I_ * (two - (_power_modulo(W, self.n - 1, modulus).mul_ground(n_) * I_).rem(modulus))).rem(modulus)
        self.lifted = (precision, W, I_)
        return W.rem(self.G**N)


class _PlaceAtInfinity(Generic[T]):
    """The point at infinity of the curve ``y**n == P`` with ``n`` dividing
    ``deg P`` where ``y ~ s*x**(deg P/n)``, ``s`` an ``n``-th root of the
    leading coefficient, and the residue ``rho`` there."""

    def __init__(self, s: T, rho: T) -> None:
        self.s: Final[T] = s
        self.rho: Final[T] = rho


class _LogTermN(Generic[T]):
    """``(beta/m)*(power*log(U) - log(denominator))`` with ``U =
    sum(U[i]*y**i)`` a function of the curve ``y**n == P`` and
    ``denominator`` a polynomial in ``x``, over the field of the
    residues."""

    def __init__(self, beta: T, m: int, U: list[DensePoly[T]], denominator: DensePoly[T], power: int = 1) -> None:
        self.beta: Final[T] = beta
        self.m: Final[int] = m
        self.U: Final[list[DensePoly[T]]] = U
        self.denominator: Final[DensePoly[T]] = denominator
        self.power: Final[int] = power


def _logarithms_index_n(M: DensePoly[Fraction], D: DensePoly[Fraction], P: DensePoly[Fraction], n: int, k: int,
                        x: Symbol) -> tuple[Optional[Expr], Optional[bool]]:
    """The logarithmic part ``sum(beta_j/m_j*log(u_j))`` of the reduced
    differential ``M*y**k/(D*P) dx`` on ``y**n == P`` (``D`` squarefree and
    coprime to ``P``, simple poles at the finite points, ``gcd(k, n) =
    1``) and ``False``, or ``None`` and the verdict when it is not found:
    ``True`` when the integral is proved not elementary, ``None`` when
    it is undecided.

    The residue at the place ``(a, y_a)`` above a root ``a`` of ``D`` is
    ``M(a)*y_a**k/(D'(a)*P(a))``, so the norms ``rho**n`` of the residues
    are the roots of ``Res_x(D, tau*D'**n*P**(n - k) - M**n)`` and the
    residues are their ``n``-th roots; the points at infinity carry a
    residue only when ``n`` divides ``deg P``. Each orbit of places under
    ``y -> zeta*y`` is tried first with a function of divisor ``m*(Q_0 -
    sum(Q_l)/n)`` (:func:`_orbit_logarithms`, the resolvent form); when
    an orbit is not torsion by itself or the residues of the orbits are
    dependent over the rationals, Trager's general form
    (:func:`_basis_logarithms`): over a basis ``beta_j`` of the rational
    span of the residues the residue divisor is ``sum(beta_j D_j)`` with
    ``D_j`` of degree zero, and each ``D_j`` with ``m_j*D_j`` principal
    contributes ``beta_j/m_j*log(u_j)``. The differential minus the
    logarithmic derivatives found is checked to vanish exactly, which it
    must when the integral is elementary (what is left is a differential
    of the first kind).

    The order ``m_j`` tried is the order of ``D_j`` reduced modulo a prime
    of the field of the residues (:class:`_TorsionSearch`: the reduction
    is injective on the torsion), times the denominator of the
    coordinates: a ``D_j`` whose reductions have different orders, or
    which is not principal at that order, is not torsion, and the
    integral is not elementary (Risch, Trager: if it were, the residue
    divisor would be a combination of principal divisors over the basis
    ``beta_j``). When every ``D_j`` is torsion and the logarithmic
    derivatives leave a nonzero differential, that differential is of
    the first kind and the integral is not elementary either. Without
    such a prime the divisors of the bound of
    :func:`~sympy_extras.integrals.superelliptic.torsion_bound` are
    tried, and without a bound (a curve of large genus) the multiples
    up to twelve, a failure being then left undecided.

    When the field of all the residues is too large (degree above
    :data:`_INDEX_N_FIELD_DEGREE`, or norms which are the roots of a
    cubic), the logarithmic part is written as sums over the roots of the
    residues (:func:`_sums_index_n`), or else one orbit of places may prove
    the integral not elementary (:func:`_orbit_verdict`).
    """
    d = P.degree
    at_infinity = (d // n) * n == d
    tau = _fresh('tau')
    # the norms are the values of M**n/(D'**n*P**(n - k)) at the roots of D
    R = _norm_polynomial(D, (M**n).rem(D), (D.diff()**n * P**(n - k)).rem(D), tau)
    if R.degree >= 1 and max(f.degree for f, _ in R.factor_list()[1]) > 2:
        # the n-th roots of the roots of a cubic are nested radicals of
        # Cardano's formula: their number field is beyond the bound below
        # and its construction does not finish; sums over the roots of the
        # residues, or an orbit of places may still prove the integral not
        # elementary
        return _over_the_roots(M, D, P, n, k, x, R)
    norms = _residue_values(_rationals(), R, tau) if R.degree >= 1 else []
    if norms is None:
        return _over_the_roots(M, D, P, n, k, x, R)
    z = _fresh('z')
    zeta = _primitive_root_of_unity(n, z)
    if zeta is None:
        return None, None
    generators: list[Expr] = [zeta]
    principal_roots: list[Expr] = []
    for value in norms:
        root = _preferably_real_root(value, n, z)
        if root is None:
            # the residues are not written in radicals (the square roots
            # of irrational norms, for n = 2)
            return _over_the_roots(M, D, P, n, k, x, R)
        principal_roots.append(root)
        generators.append(root)
    kappa = _residue_at_infinity(M, D, P, n, k) if at_infinity else Fraction(0)
    s0: Optional[Expr] = None
    if kappa != 0:
        s0 = _preferably_real_root(number_from_fraction(P.LC), n, z)
        if s0 is None:
            return None, None
        generators.append(s0)
    distinct = sorted({g for g in generators if not isinstance(g, Rational)}, key=str) or [_ONE]
    N = attempt(lambda: _NumberField(distinct, _INDEX_N_FIELD_DEGREE), _FIELD_SECONDS, native=True)
    if N is None or N.degree > _INDEX_N_FIELD_DEGREE:
        return _over_the_roots(M, D, P, n, k, x, R) if R.degree >= 1 else (None, None)
    L = _algebraic(N)
    K = N.field
    M_, D_, P_ = L.poly(M), L.poly(D), L.poly(P)
    zeta_ = L.element(zeta) if isinstance(zeta, Rational) else N.coordinates[zeta]
    rhos = [L.element(root) if isinstance(root, Rational) else N.coordinates[root] for root in principal_roots]
    found_places = _finite_places(M_, D_, P_, n, k, rhos, zeta_)
    if found_places is None:
        return None, None
    finite = found_places
    infinite: list[_PlaceAtInfinity[Number]] = []
    if s0 is not None:
        s = L.element(s0) if isinstance(s0, Rational) else N.coordinates[s0]
        infinite = _infinite_places(s, K.from_rational(kappa), n, k, zeta_, K)
    if not finite and not infinite:
        # no residue and simple poles only: a nonzero differential of the
        # first kind, whose integral is not elementary
        return None, True if _is_first_kind(_logarithmic_difference([], M_, D_, P_, n, k, x), P_, n) else None
    search = _TorsionSearch(finite, infinite, K, P, n, x)
    # the orbit form first (a function of divisor m*(n*Q - sum of the
    # conjugates of Q) for each orbit of places, which has a plain
    # representative), the basis form when an orbit is not torsion by
    # itself or the residues of different orbits are dependent
    logs = _orbit_logarithms(finite, infinite, zeta_, P_, n, x, search)
    if logs is not None and _logarithmic_derivative_matches(logs, M_, D_, P_, n, k, x):
        return _real_logarithms(logs, L, P.to_expr(), n, x), False
    residues = [place.rho for place in finite] + [point.rho for point in infinite]
    basis = _basis_logarithms(finite, infinite, _number_vectors(residues, K), P_, n, x, search)
    if basis is None:
        return None, None
    logs, torsion = basis
    if torsion is None:
        return None, None
    if not torsion:
        # a divisor of the basis is not principal at any of its possible
        # orders: not torsion, the integral is not elementary
        return None, True
    difference = _logarithmic_difference(logs, M_, D_, P_, n, k, x)
    if any(c.numer for c in difference):
        # every divisor torsion: what is left is a nonzero differential
        # of the first kind, whose integral is not elementary (anything
        # else is a contradiction, left undecided)
        return None, True if _is_first_kind(difference, P_, n) else None
    return _real_logarithms(logs, L, P.to_expr(), n, x), False


def _over_the_roots(M: DensePoly[Fraction], D: DensePoly[Fraction], P: DensePoly[Fraction], n: int, k: int,
                    x: Symbol, R: DensePoly[Fraction]) -> tuple[Optional[Expr], Optional[bool]]:
    """The result of :func:`_logarithms_index_n` when the field of all the
    residues is too large or not written in radicals: the logarithmic part
    as sums over the roots of the residues (:func:`_sums_index_n`), or the
    verdict of one orbit of places (:func:`_orbit_verdict`), or that of all
    the residues over their splitting field (:func:`_splitting_verdict`)."""
    sums = attempt(lambda: _sums_index_n(M, D, P, n, k, x, R), _FIELD_SECONDS * 15, native=True)
    if sums is not None and sums.found is not None:
        return sums.found, False
    if sums is not None and sums.nonelementary:
        return None, True
    verdict = _orbit_verdict(M, D, P, n, k, x, R)
    if verdict is not None:
        return None, verdict
    found = attempt(lambda: _splitting_verdict(M, D, P, n, k, x, R), _FIELD_SECONDS * 15, native=True)
    return None, True if found is True else None


#: the largest degree of the splitting field of the residues in
#: :func:`_splitting_verdict`
_SPLITTING_FIELD_DEGREE: Final[int] = 24


def _splitting_field(polynomials: list[list[Fraction]], bound: int) -> Optional[AlgebraicField]:
    """The splitting field over the rationals of the product of
    ``polynomials`` (rational coefficients, highest degree first), built
    exactly by primitive elements (:func:`~sympy_extras.polys.puiseux.adjoin_root`:
    no root is evaluated numerically), as a field whose elements have no
    sign (:class:`_UnorderedField`); ``None`` when its degree exceeds
    ``bound``."""
    from sympy_extras.polys.puiseux import RATIONALS, adjoin_root, factor_over
    K = RATIONALS
    for f in polynomials:
        while True:
            factors = [g for g, _ in factor_over(K, [K.from_rational(c) for c in f]) if len(g) > 2]
            if not factors:
                break
            g = min(factors, key=len)
            if K.degree * (len(g) - 1) > bound:
                return None
            K, _, _ = adjoin_root(K, g)
    if K.degree == 1:
        return None
    return _UnorderedField(list(K.minpoly), K.alpha_expr)


def _roots_in(K: AlgebraicField, f: list[Fraction]) -> list[Number]:
    """The roots in ``K`` of the polynomial ``f`` with rational
    coefficients (those of its linear factors over ``K``)."""
    from sympy_extras.polys.puiseux import factor_over
    return [K.neg(K.quo(g[1], g[0])) for g, _ in factor_over(K, [K.from_rational(c) for c in f]) if len(g) == 2]


def _splitting_verdict(M: DensePoly[Fraction], D: DensePoly[Fraction], P: DensePoly[Fraction], n: int, k: int,
                       x: Symbol, R: DensePoly[Fraction]) -> Optional[bool]:
    """The verdict on ``M*y**k/(D*P) dx`` on ``y**n == P`` over the splitting
    field ``K`` of the residues (degree at most :data:`_SPLITTING_FIELD_DEGREE`),
    when they have no closed form or their field is too large for the
    closed forms: the places of :func:`_finite_places` and
    :func:`_infinite_places` over ``K``, Trager's divisors over a basis of
    the rational span of all the residues (:func:`_basis_logarithms`, the
    orders of :class:`_TorsionSearch`). ``True`` when one of them is proved
    not torsion, or every one is torsion and a nonzero differential of the
    first kind is left (Risch, Trager); ``False`` when the logarithmic
    derivatives found account for the whole differential (elementary,
    without the expressions of the logarithms over ``K``); ``None``
    otherwise.

    The residues at the places above the roots of ``D`` are the roots of
    ``R(t**n)`` (``R`` the polynomial of their ``n``-th powers), those at
    infinity ``-(s*zeta**l)**k*kappa`` with ``s**n == lc(P)``: ``K`` is the
    splitting field of ``R(t**n)*(t**n - lc(P))*(t**n - 1)``, which
    contains them all and the ``n``-th roots of unity, so that no residue
    is left out of the span (a basis of a smaller span would decide
    nothing)."""
    polynomials: list[list[Fraction]] = []
    _, factors = R.factor_list()
    for f, _ in factors:
        if f.degree >= 1 and f.TC != 0:
            stretched = [Fraction(0)] * (n * f.degree + 1)
            for i, c in enumerate(f.rep):
                stretched[i * n] = c
            polynomials.append(stretched)
    kappa = _residue_at_infinity(M, D, P, n, k) if P.degree % n == 0 else Fraction(0)
    if kappa != 0:
        polynomials.append([Fraction(1)] + [Fraction(0)] * (n - 1) + [-P.LC])
    polynomials.append([Fraction(1)] + [Fraction(0)] * (n - 1) + [Fraction(-1)])
    K = _splitting_field(polynomials, _SPLITTING_FIELD_DEGREE)
    if K is None:
        return None
    unity = _roots_in(K, [Fraction(1)] + [Fraction(0)] * (n - 1) + [Fraction(-1)])
    zeta = next((r for r in unity if all(K.pow(r, d) != K.one for d in range(1, n) if n % d == 0)), None)
    if zeta is None:
        return None
    rhos: list[Number] = []
    norms: list[Number] = []
    for stretched in polynomials[:len(polynomials) - (2 if kappa != 0 else 1)]:
        for rho in _roots_in(K, stretched):
            norm = K.pow(rho, n)
            if norm not in norms:
                norms.append(norm)
                rhos.append(rho)
    M_, D_, P_ = (DensePoly([K.from_rational(c) for c in p.rep], K, x) for p in (M, D, P))
    finite = _finite_places(M_, D_, P_, n, k, rhos, zeta)
    if finite is None:
        return None
    infinite: list[_PlaceAtInfinity[Number]] = []
    if kappa != 0:
        s = next(iter(_roots_in(K, polynomials[-2])), None)
        if s is None:
            return None
        infinite = _infinite_places(s, K.from_rational(kappa), n, k, zeta, K)
    if not finite and not infinite:
        return None
    search = _TorsionSearch(finite, infinite, K, P, n, x)
    residues = [place.rho for place in finite] + [point.rho for point in infinite]
    basis = _basis_logarithms(finite, infinite, _number_vectors(residues, K), P_, n, x, search)
    if basis is None:
        return None
    logs, torsion = basis
    if torsion is False:
        # a divisor of the basis is not principal at any of its possible
        # orders: not torsion, the integral is not elementary
        return True
    if torsion is None:
        return None
    difference = _logarithmic_difference(logs, M_, D_, P_, n, k, x)
    if any(c.numer for c in difference):
        return True if _is_first_kind(difference, P_, n) else None
    return False


#: the largest degree of the field of one orbit of residues in
#: :func:`_orbit_verdict`
_ORBIT_FIELD_DEGREE: Final[int] = 24


def _orbit_verdict(M: DensePoly[Fraction], D: DensePoly[Fraction], P: DensePoly[Fraction], n: int, k: int,
                   x: Symbol, R: DensePoly[Fraction]) -> Optional[bool]:
    """``True`` when the integral of ``M*y**k/(D*P) dx`` on ``y**n == P`` is
    proved not elementary by one orbit of finite places, when the field of
    all the residues is too large (``None`` otherwise).

    The residues at the places above the roots where the norm ``rho**n``
    is a root ``nu`` of a factor ``f`` of ``R`` are ``zeta**l*alpha``,
    ``alpha**n == nu``. If ``nu/nu'`` is not an ``n``-th power in the field
    ``K`` of ``zeta`` and of all the norms for every other norm ``nu'``,
    then ``alpha`` is not in the ``K``-span of the other roots (Kummer
    theory: they are eigenvectors of the Galois group of distinct
    characters), so the rational span of the residues is the direct sum
    of the span of the orbit and of the others, and the divisors of the
    coordinates on a basis of the orbit's span are among those which must
    be torsion if the integral is elementary (Risch, Trager). Not being
    an ``n``-th power is checked modulo a prime ``p = 1 (mod n)`` where
    all the norms are distinct roots of ``R`` (``p`` splits completely in
    ``K``, and an ``n``-th power stays one modulo ``p``); it holds for one
    root of ``f`` if it holds for one root of ``f`` modulo ``p`` (the
    Galois group permutes the roots of ``f`` and the other norms). The
    orbit's divisors are then tested over ``QQ(zeta, alpha)`` alone
    (:class:`_TorsionSearch`). The norm of the residues at infinity is
    one of the others."""
    from sympy_extras.ntheory.generate import nextprime
    _, factors = R.factor_list()
    norm_factors = [f.monic() for f, _ in factors if f.degree >= 1 and not f.TC == 0]
    if not norm_factors:
        return None
    product = R.new([Fraction(1)])
    for f in norm_factors:
        product = product * f
    if P.degree % n == 0:
        # the residues -s**k*kappa*zeta**(l*k) at infinity, of norm
        # (-kappa)**n*lc(P)**k, are among the others
        kappa = _residue_at_infinity(M, D, P, n, k)
        if kappa != 0:
            product = product * R.new([Fraction(1), -((-kappa)**n * P.LC**k)])
    common = math.lcm(*[c.denominator for c in product.rep])
    integral = [int(c * common) for c in product.rep]
    p = n
    independent: list[DensePoly[Fraction]] = []
    for _ in range(_MODULAR_PRIMES):
        p = nextprime(p)
        if p % n != 1 or integral[0] % p == 0 or integral[-1] % p == 0:
            continue
        roots_p = [r for r in range(1, p) if _value_modulo(integral, r, p) == 0]
        if len(roots_p) != len(integral) - 1:
            continue
        exponent = (p - 1) // n
        for f in norm_factors:
            f_common = math.lcm(*[c.denominator for c in f.rep])
            f_integral = [int(c * f_common) % p for c in f.rep]
            for r in roots_p:
                if _value_modulo(f_integral, r, p) != 0:
                    continue
                inverse = _modular_inverse(r, p)
                if all(_power_mod(other * inverse % p, exponent, p) != 1 for other in roots_p if other != r):
                    independent.append(f)
                    break
        break
    for f in sorted(independent, key=lambda f: f.degree):
        verdict = attempt(lambda: _orbit_is_torsion(M, D, P, n, k, x, f), _FIELD_SECONDS * 5, native=True)
        if verdict is False:
            return True
    return None


def _orbit_is_torsion(M: DensePoly[Fraction], D: DensePoly[Fraction], P: DensePoly[Fraction], n: int, k: int,
                      x: Symbol, f: DensePoly[Fraction]) -> Optional[bool]:
    """Whether the divisors of the coordinates of the residues of one orbit
    of places, those where the norm is a root of ``f`` (on a basis of
    their rational span), are torsion: ``False`` when one is proved not
    to be, ``True`` when all are, ``None`` when undecided."""
    f_common = math.lcm(*[c.denominator for c in f.rep])
    inner = [0] * (n * f.degree + 1)
    for i, c in enumerate(f.rep):
        inner[i * n] = int(c * f_common)
    found = _orbit_field(inner, n)
    if found is None:
        return None
    K, zeta, alpha = found
    M_, D_, P_ = (DensePoly([K.from_rational(c) for c in p.rep], K, x) for p in (M, D, P))
    places = _finite_places(M_, D_, P_, n, k, [alpha], zeta)
    if places is None:
        return None
    search = _TorsionSearch(places, [], K, P, n, x)
    basis = _rational_basis_of(_number_vectors([place.rho for place in places], K))
    if basis is None:
        return None
    chosen, coordinates = basis
    torsion: Optional[bool] = True
    for j in range(len(chosen)):
        c_finite = [row[j] for row in coordinates]
        n0 = math.lcm(*[c.denominator for c in c_finite])
        candidates = search.candidates(c_finite, [], n0)
        if not any(_function_with_divisor_n(places, c_finite, [], [], t * n0, P_, n, x) is not None
                   for t in candidates.orders):
            if candidates.decisive:
                return False
            torsion = None
    return torsion


#: the largest degree of an irreducible factor of the residue polynomial
#: whose roots are summed over in :func:`_sums_index_n`
_SUM_FIELD_DEGREE: Final[int] = 24

#: the variable of the sums over the roots of :func:`_sums_index_n`, one
#: for all of them, so that equal sums of two components are one term
_SUM_VARIABLE: Final[Dummy] = Dummy('t')


class _SumsIndexN:
    """The logarithmic part of :func:`_sums_index_n` (``found``), or the
    verdict without it (``nonelementary``: ``True`` when a nonzero
    differential of the first kind is left, ``None`` otherwise)."""

    def __init__(self, found: Optional[Expr], nonelementary: Optional[bool]) -> None:
        self.found: Final[Optional[Expr]] = found
        self.nonelementary: Final[Optional[bool]] = nonelementary


def _sums_index_n(M: DensePoly[Fraction], D: DensePoly[Fraction], P: DensePoly[Fraction], n: int, k: int,
                  x: Symbol, R: DensePoly[Fraction]) -> _SumsIndexN:
    """The logarithmic part of ``M*y**k/(D*P) dx`` on ``y**n == P`` (simple
    poles at the finite points, ``gcd(k, n) = 1``) as sums over the roots
    of the irreducible factors ``h`` of the polynomial ``R(t**n)`` of the
    residues at the finite places (``R`` that of their norms,
    :func:`_logarithms_index_n`), when the field of all the residues is
    too large to be built; the residues at infinity (``n`` dividing ``deg
    P``) are those of what is left, ``M'*y**k/P dx``, whose logarithms are
    found by :func:`_logarithms_index_n` over the small field of the
    points at infinity.

    For a root ``alpha`` of ``h`` the places ``Q_alpha`` of residue
    ``alpha`` are those above the roots of ``G = gcd(D, M**n -
    alpha**n*D'**n*P**(n - k))`` on the branch ``y**k = alpha*D'*P/M``,
    defined over ``QQ(alpha) = QQ[t]/(h)``; the residues of the places above
    one root of ``D`` are ``rho*zeta**(l*k)``, of sum zero, so that the
    residue divisor is ``sum(alpha*E_alpha)`` with ``E_alpha = Q_alpha -
    (deg G/g)*I``, ``I`` the sum of the ``g = gcd(n, deg P)`` points at
    infinity. When ``E_alpha`` is torsion over ``QQ(alpha)`` (its order
    from :class:`_TorsionSearch`, the function ``w`` of divisor ``m*E_alpha``
    by :func:`_function_with_divisor_n`, written as a power when it is
    one), the term of every conjugate of ``alpha`` is
    ``alpha/m*log(w(alpha, x, y))``: the integrand has rational
    coefficients, so the conjugate functions have the conjugate divisors
    (Bronstein's sums over the roots, :mod:`~.logsums`). The sum of the
    logarithmic derivatives over the roots of each ``h`` is a trace over
    ``QQ(x)`` (:func:`~.logsums.trace_of_fraction`), compared exactly with
    the differential: when they differ (and there is no residue at
    infinity) the difference has no residue and simple poles at most, a
    differential of the first kind, whose integral is not elementary when
    it is not zero (Risch, Trager), which :func:`_is_first_kind` checks. A
    quadratic ``h`` with real roots gives its two terms explicitly (unless
    ``rootsum=True``), the others a ``RootSum``. ``E_alpha`` is torsion when the integral
    is elementary and the residues of the places above different roots of
    ``D`` are independent over the rationals, ``n`` prime; otherwise (a
    divisor not torsion by itself, a factor of degree above
    :data:`_SUM_FIELD_DEGREE`) nothing is decided here."""
    none = _SumsIndexN(None, None)
    if rootsum_choice() is False:
        # the explicit form always: the closed forms of the residues
        return none
    choice = rootsum_choice()
    d = P.degree
    g = math.gcd(n, d)
    a, b = _bezout(k, n)
    t = _SUM_VARIABLE
    y = pow(P.to_expr(), Rational(1, n))
    Qx: FractionField[Fraction] = FractionField(PolynomialRing(QQ, x.name))
    totals = [Qx.zero for _ in range(n)]
    terms: list[Expr] = []
    _, norm_factors = R.factor_list()
    for f, _ in norm_factors:
        if f.degree < 1 or f.TC == 0:
            # a zero residue
            continue
        inner = [Fraction(0)] * (n * f.degree + 1)
        for i, c in enumerate(f.rep):
            inner[i * n] = c
        _, factors = DensePoly(inner, QQ, t).factor_list()
        for h, _ in factors:
            if h.degree > _SUM_FIELD_DEGREE:
                return none
            monic = h.monic()
            K = AlgebraicField(list(monic.rep), t)
            alpha = K.alpha
            M_, D_, P_ = lifted(M, K), lifted(D, K), lifted(P, K)
            G = D_.gcd(M_**n - (D_.diff()**n * P_**(n - k)).mul_ground(K.pow(alpha, n)))
            if G.degree == 0:
                return none
            W_k = (D_.diff() * P_ * _inverse(M_, G)).mul_ground(alpha).rem(G)
            W = (_power_modulo(W_k, a, G) * _power_modulo(P_, b, G)).rem(G)
            place = _Places(G, W, alpha, 0, P_, n)
            rate = Fraction(G.degree, g)
            n0 = rate.denominator
            search = _TorsionSearch([place], [], K, P, n, x)
            found: Optional[tuple[list[DensePoly[Number]], DensePoly[Number]]] = None
            m = n0
            for multiple in search.candidates([Fraction(1)], [], n0, rate).orders:
                m = multiple * n0
                found = _function_with_divisor_n([place], [Fraction(1)], [], [], m, P_, n, x, int(m * rate))
                if found is not None:
                    break
            if found is None:
                return none
            w, power = _root_on_the_curve(found[0], place, m, P_, n, x)
            w = smallest_scaling(w, K)
            term = _LogTermN(alpha, m, w, P_.new([K.one]), power)
            for i, R_i in enumerate(_logarithmic_difference([term], P_.new([]), D_, P_, n, k, x)):
                if not R_i.numer:
                    continue
                numerator, denominator = trace_of_fraction(DensePoly(R_i.numer, K, x), DensePoly(R_i.denom, K, x), K)
                # the difference with M = 0 is minus the logarithmic derivative
                totals[i] = Qx.sub(totals[i], Qx.exquo(Qx.from_ring(numerator.rep), Qx.from_ring(denominator.rep)))
            argument = add(*[poly_expr(w_i, t) * pow(y, Integer(i)) for i, w_i in enumerate(w) if not w_i.is_zero])
            scale = Rational(power, m)
            explicit = _explicit_roots(monic) if h.degree == 1 or (h.degree == 2 and choice is None) else None
            if explicit is not None:
                for value in explicit:
                    terms.append(scale * value * log(expand(_replaced(argument, {t: value}))))
            else:
                terms.append(logarithm_sum(list(h.rep), t, scale, argument))
    expected = Qx.exquo(Qx.from_ring(M.rep), Qx.from_ring((D * P).rep))
    difference = [Qx.sub(expected, total) if i == k else Qx.neg(total) for i, total in enumerate(totals)]
    if all(not c.numer for c in difference):
        return _SumsIndexN(add(*terms), False)
    if d % n == 0 and all(not c.numer for i, c in enumerate(difference) if i != k):
        # the residues at infinity: what is left has its poles there and at
        # the ramified points only (simple ones, with no residue), so it is
        # M'*y**k/P dx with M' a polynomial
        left = difference[k]
        quotient, remainder = (DensePoly(left.numer, QQ, x) * P).div(DensePoly(left.denom, QQ, x))
        if not remainder.is_zero:
            return none
        logs, verdict = _logarithms_index_n(quotient, P.new([Fraction(1)]), P, n, k, x)
        if logs is not None:
            return _SumsIndexN(add(*terms) + logs, False)
        # what is left not elementary: neither is the differential
        return _SumsIndexN(None, True if verdict else None)
    # every residue matched: a nonzero differential of the first kind is
    # left, whose integral is not elementary (anything else is a
    # contradiction, left undecided)
    return _SumsIndexN(None, True if _is_first_kind(difference, P, n) else None)


def _explicit_roots(h: DensePoly[Fraction]) -> Optional[list[Expr]]:
    """The roots of the monic ``h`` of degree one, or of degree two with real
    roots, in closed form (``None`` otherwise)."""
    if h.degree == 1:
        c = -h.rep[1]
        return [Rational(c.numerator, c.denominator)]
    if h.degree != 2:
        return None
    _, b, c = h.rep
    discriminant = b * b - 4 * c
    if discriminant <= 0:
        return None
    root = sqrt(Rational(discriminant.numerator, discriminant.denominator))
    middle = Rational(-b.numerator, 2 * b.denominator)
    return [middle + root / 2, middle - root / 2]


def _orbit_field(inner: list[int], n: int) -> Optional[tuple[AlgebraicField, Number, Number]]:
    """``QQ(zeta, alpha)`` with ``zeta`` a primitive ``n``-th root of unity
    and ``alpha`` a root of the integer polynomial ``inner`` (a root of an
    irreducible factor), and the two as its elements; ``None`` beyond
    :data:`_ORBIT_FIELD_DEGREE`."""
    zeta = algebraic_roots(_cyclotomic_polynomial(n))[0]
    roots_ = algebraic_roots(inner)
    if not roots_:
        return None
    alpha = roots_[0]
    if alpha.degree > _ORBIT_FIELD_DEGREE:
        return None
    theta, p, q = primitive_element(zeta, alpha)
    if theta.degree > _ORBIT_FIELD_DEGREE:
        return None
    minpoly = [Fraction(c, theta.minpoly[0]) for c in theta.minpoly]
    K = _UnorderedField(minpoly, _fresh('theta'))
    return K, _horner(p, K.alpha, K), _horner(q, K.alpha, K)


def _power_mod(a: int, e: int, p: int) -> int:
    """``a**e`` modulo ``p``."""
    result = 1
    a %= p
    while e:
        if e & 1:
            result = result * a % p
        a = a * a % p
        e >>= 1
    return result


def _cyclotomic_polynomial(n: int) -> list[int]:
    """The ``n``-th cyclotomic polynomial (integer coefficients, highest
    degree first)."""
    result = [1] + [0] * (n - 1) + [-1]
    for d in range(1, n):
        if n % d == 0:
            result = _integer_quotient(result, _cyclotomic_polynomial(d))
    return result


def _integer_quotient(f: list[int], g: list[int]) -> list[int]:
    """The exact quotient of integer polynomials (``g`` monic)."""
    f = list(f)
    quotient: list[int] = []
    for i in range(len(f) - len(g) + 1):
        c = f[i]
        quotient.append(c)
        for j, b in enumerate(g):
            f[i + j] -= c * b
    return quotient


def _finite_places(M: DensePoly[T], D: DensePoly[T], P: DensePoly[T], n: int, k: int, rhos: list[T], zeta: T
                   ) -> Optional[list[_Places[T]]]:
    """The places of ``y**n == P`` where ``M*y**k/(D*P) dx`` has the
    residues ``rhos`` (one for each norm ``rho**n``) and their multiples by
    the powers of ``zeta``: above the roots of ``G = gcd(D, M**n -
    rho**n*D'**n*P**(n - k))``, on the branch where ``y**k == rho*D'*P/M``
    (``y`` is ``(y**k)**a*P**b`` with ``a*k + b*n == 1``); ``None`` when a
    norm has no roots there."""
    K = P.domain
    a, b = _bezout(k, n)
    finite: list[_Places[T]] = []
    for group, rho in enumerate(rhos):
        norm = K.pow(rho, n)
        G = D.gcd(M**n - (D.diff()**n * P**(n - k)).mul_ground(norm))
        if G.degree == 0:
            return None
        for _ in range(n):
            W_k = (D.diff() * P * _inverse(M, G)).mul_ground(rho).rem(G)
            W = (_power_modulo(W_k, a, G) * _power_modulo(P, b, G)).rem(G)
            finite.append(_Places(G, W, rho, group, P, n))
            rho = K.mul(rho, zeta)
    return finite


def _infinite_places(s: T, kappa: T, n: int, k: int, zeta: T, K: Domain[T]) -> list[_PlaceAtInfinity[T]]:
    """The points at infinity ``y ~ s*zeta**l*x**(deg P/n)`` with their
    residues ``-(s*zeta**l)**k*kappa`` (:func:`_residue_at_infinity`)."""
    infinite: list[_PlaceAtInfinity[T]] = []
    for _ in range(n):
        infinite.append(_PlaceAtInfinity(s, K.neg(K.mul(K.pow(s, k), kappa))))
        s = K.mul(s, zeta)
    return infinite


def _torsion_bound(P: DensePoly[Fraction], n: int, K: AlgebraicField) -> Optional[int]:
    """A multiple of the order of every point of finite order of the
    Jacobian of ``y**n == P`` over the number field ``K``
    (:func:`~sympy_extras.integrals.superelliptic.torsion_bound`), or
    ``None`` when none is found within the limits (a curve of large
    genus)."""
    from .superelliptic import torsion_bound
    minpoly = list(K.minpoly) if K.degree > 1 else None
    return attempt(lambda: torsion_bound(list(P.rep), n, minpoly), _FIELD_SECONDS * 5, native=True)


class _Modular:
    """The places of the residue divisor reduced modulo a prime ``p`` of
    residue degree one of the field of the residues, of good reduction
    for the curve and for the places (the roots of the ``G`` stay simple,
    distinct and off the ramified points): ``finite``, ``infinite`` in
    the order of the places over the field, the radicand ``P`` and the
    order of the Jacobian over the prime field (``None`` when its points
    are not counted)."""

    def __init__(self, p: int, finite: list[_Places[int]], infinite: list[_PlaceAtInfinity[int]], P: DensePoly[int],
                 P_rational: DensePoly[Fraction], jacobian: Optional[int]) -> None:
        self.p: Final[int] = p
        self.finite: Final[list[_Places[int]]] = finite
        self.infinite: Final[list[_PlaceAtInfinity[int]]] = infinite
        self.P: Final[DensePoly[int]] = P
        self.P_rational: Final[DensePoly[Fraction]] = P_rational
        self.jacobian: Final[Optional[int]] = jacobian

    def series(self, exponent: Fraction, order: int) -> list[int]:
        """:func:`_series_of_the_root` of the radicand, over the rationals
        and reduced (its coefficients are integral at ``p``, the binomial
        coefficients of a ``p``-adic integer)."""
        return [_modular_number([c], 0, self.p) for c in _series_of_the_root(self.P_rational, exponent, order)]


def _modular_number(c: Number, image: int, p: int) -> int:
    """The element ``c`` of a number field (coordinates in the powers of its
    generator, highest first) modulo the prime of degree one at which the
    generator is ``image``; ``ZeroDivisionError`` when a denominator is
    divisible by ``p``."""
    total = 0
    for a in c:
        if a.denominator % p == 0:
            raise ZeroDivisionError('not integral at %d' % p)
        total = (total * image + a.numerator * _modular_inverse(a.denominator, p)) % p
    return total


def _modular_inverse(a: int, p: int) -> int:
    """The inverse of ``a`` modulo the prime ``p`` (``a`` not divisible by
    ``p``)."""
    r, r_ = a % p, p
    u, u_ = 1, 0
    while r_:
        quotient = r // r_
        r, r_ = r_, r - quotient * r_
        u, u_ = u_, u - quotient * u_
    return u % p


def _value_modulo(m: list[int], r: int, p: int) -> int:
    """The integer polynomial ``m`` (highest degree first) at ``r`` modulo
    ``p``."""
    total = 0
    for c in m:
        total = (total * r + c) % p
    return total


def _modular_poly(G: DensePoly[Number], image: int, p: int, K: Domain[int]) -> DensePoly[int]:
    return DensePoly([_modular_number(c, image, p) for c in G.rep], K, G.gen)


def _modular_places(finite: list[_Places[Number]], infinite: list[_PlaceAtInfinity[Number]], K: AlgebraicField,
                    P: DensePoly[Fraction], n: int, start: int = 2) -> list[_Modular]:
    """The reductions of the places modulo two primes ``p >= 3`` of ``K``
    (above ``start``) unramified and of residue degree one (a simple root
    ``r`` of the minimal polynomial of the generator modulo ``p``: the
    generator is sent to ``r``), of good reduction for the curve and the
    places, as many as are found among the primes scanned."""
    from sympy_extras.ntheory.generate import nextprime
    from sympy_extras.polys.domains.finitefield import FiniteField
    from .superelliptic import good_reduction, integral_minimal_polynomial, is_countable, jacobian_order, l_polynomial
    rational = [c for c in P.rep]
    if K.degree > 1:
        minimal, scale = integral_minimal_polynomial(list(K.minpoly))
    else:
        minimal, scale = [1, 0], 1
    derivative = [c * (len(minimal) - 1 - i) for i, c in enumerate(minimal[:-1])]
    found: list[_Modular] = []
    p = max(start, 2)
    for _ in range(_MODULAR_PRIMES):
        if len(found) >= 2:
            break
        p = nextprime(p)
        if scale % p == 0 or good_reduction(rational, n, p) is None:
            continue
        m = [c % p for c in minimal]
        root = next((r for r in range(p) if _value_modulo(m, r, p) == 0 and _value_modulo(derivative, r, p) != 0),
                    None)
        if root is None:
            continue
        F = FiniteField(p)
        image = root * _modular_inverse(scale, p) % p
        try:
            P_p = DensePoly([_modular_number([c], 0, p) for c in rational], F, P.gen)
            finite_p: list[_Places[int]] = []
            product = P_p.new([F.one])
            seen: set[int] = set()
            for place in finite:
                G = _modular_poly(place.G, image, p, F)
                W = _modular_poly(place.W, image, p, F)
                if G.degree != place.G.degree or not G.is_squarefree or G.gcd(P_p).degree > 0:
                    raise ZeroDivisionError('bad reduction of the places')
                if place.group not in seen:
                    seen.add(place.group)
                    product = product * G
                finite_p.append(_Places(G, W, _modular_number(place.rho, image, p), place.group, P_p, n))
            if not product.is_squarefree:
                raise ZeroDivisionError('places meet')
            infinite_p: list[_PlaceAtInfinity[int]] = []
            for point in infinite:
                s_ = _modular_number(point.s, image, p)
                if s_ == 0:
                    raise ZeroDivisionError('bad reduction at infinity')
                infinite_p.append(_PlaceAtInfinity(s_, _modular_number(point.rho, image, p)))
        except (ZeroDivisionError, NotInvertible, ValueError):
            continue
        jacobian: Optional[int] = None
        if is_countable(rational, n, p):
            # the points over the fields of p**i elements, fewer by the
            # characters when p = 1 (mod n) (superelliptic.character_l_polynomial)
            try:
                jacobian = jacobian_order(l_polynomial(rational, n, p), p, 1)
            except ValueError:
                jacobian = None
        found.append(_Modular(p, finite_p, infinite_p, P_p, P, jacobian))
    return found


class _Candidates:
    """The orders ``t`` to try for ``t*n0*D`` principal over the field of
    the residues, and whether they are all the possible ones
    (``decisive``: when none of them makes it principal, ``D`` is not
    torsion)."""

    def __init__(self, orders: list[int], decisive: bool) -> None:
        self.orders: Final[list[int]] = orders
        self.decisive: Final[bool] = decisive


class _TorsionSearch:
    """The orders tried for the residue divisors on the places ``finite``,
    ``infinite`` of ``y**n == P`` over the number field ``K``.

    The order of a divisor ``D`` reduced modulo a prime ``p >= 3`` of
    ``K``, unramified and of residue degree one, where the curve and the
    places have good reduction (:func:`_modular_places`), is the order of
    ``D`` when ``D`` is torsion: the reduction is injective on the whole
    torsion of the Jacobian when the ramification index ``e = 1`` is
    below ``p - 1`` (Katz 1981, appendix; Silverman VII.3.1 for elliptic
    curves). It divides the order ``#J(GF(p))`` of the Jacobian there
    (from the numbers of points, when they are counted) and, ``D``
    torsion, the bound ``M`` of :func:`_torsion_bound`; it is found by
    the same linear algebra over ``GF(p)``. Two reductions of different
    orders, or a reduction whose order is none of the possible ones,
    prove ``D`` not torsion; otherwise only that order is tried over
    ``K``, where the linear systems are much slower, and decides. Without
    such a prime, the divisors of ``M`` are tried over ``K`` (decisive),
    and without ``M``, the multiples up to :data:`_TORSION_BOUND` (not
    decisive)."""

    def __init__(self, finite: list[_Places[Number]], infinite: list[_PlaceAtInfinity[Number]], K: AlgebraicField,
                 P: DensePoly[Fraction], n: int, x: Symbol) -> None:
        self.bound: Final[Optional[int]] = _torsion_bound(P, n, K)
        self.n: Final[int] = n
        self.x: Final[Symbol] = x
        modular: list[_Modular] = []
        if self.bound != 1:
            found = attempt(lambda: _modular_places(finite, infinite, K, P, n), _FIELD_SECONDS * 5, native=True)
            modular = found if found is not None else []
        self.modular: Final[list[_Modular]] = modular
        self._places: Final[tuple[list[_Places[Number]], list[_PlaceAtInfinity[Number]], AlgebraicField,
                                  DensePoly[Fraction]]] = (finite, infinite, K, P)
        #: the reductions at larger primes, where the curve has the points
        #: needed by the arithmetic of the divisor classes (computed when
        #: first needed)
        self._larger: Optional[list[_Modular]] = None

    def _larger_primes(self) -> list[_Modular]:
        """The reductions of the places at two primes above
        :func:`_arithmetic_start` (the curve has enough points there for
        :func:`_modular_order`)."""
        if self._larger is None:
            finite, infinite, K, P = self._places
            more = self.n * sum(place.G.degree for place in finite)
            start = _arithmetic_start(P.degree, self.n, more)
            found = attempt(lambda: _modular_places(finite, infinite, K, P, self.n, start), _FIELD_SECONDS * 5,
                            native=True)
            self._larger = found if found is not None else []
        return self._larger

    def _exact_order(self, c_finite: list[Fraction], c_infinite: list[Fraction], n0: int,
                     primes: list[_Modular], rate: Fraction) -> Optional[int]:
        """The order of ``n0*D`` reduced modulo the first of ``primes`` (then
        of the larger primes) where :func:`_modular_order` computes it (zero
        when it divides none of the possible orders), or ``None``."""
        for candidates in (primes, None):
            for modular in candidates if candidates is not None else self._larger_primes():
                known = [b for b in (self.bound, modular.jacobian) if b is not None]
                if not known:
                    continue
                exact = _modular_order(modular, c_finite, c_infinite, n0, functools.reduce(math.gcd, known), self.n,
                                       self.x, rate)
                if exact is not None:
                    return exact
        return None

    def _possible(self, jacobian: Optional[int], n0: int) -> _Candidates:
        """The possible orders ``t`` of a torsion divisor ``n0*D``, from the
        bound ``M`` and the order ``jacobian`` of a reduction of the
        Jacobian (whose divisors are tried), all of them (``decisive``)
        unless some are beyond :data:`_LARGEST_TORSION_BOUND` or they are
        unknown."""
        from .superelliptic import torsion_orders
        known = [b for b in (self.bound, jacobian) if b is not None]
        if not known:
            return _Candidates(list(range(1, _TORSION_BOUND + 1)), False)
        orders = torsion_orders(functools.reduce(math.gcd, known))
        small = [t for t in orders if t <= _LARGEST_TORSION_BOUND]
        return _Candidates(small, len(small) == len(orders))

    def candidates(self, c_finite: list[Fraction], c_infinite: list[Fraction], n0: int,
                   rate: Fraction = Fraction(0)) -> _Candidates:
        """The multiples ``t`` of ``n0`` to try for ``t*n0*D`` principal over
        the field, ``D`` the divisor with the coefficients ``c_finite``,
        ``c_infinite`` on the places, less ``rate`` times every point at
        infinity (``n0*rate`` an integer; none, decisive, when ``D`` is
        proved not torsion)."""
        if not self.modular:
            return self._possible(None, n0)
        found: set[int] = set()
        unknown: list[_Modular] = []
        for modular in self.modular:
            possible = self._possible(modular.jacobian, n0)
            orders = [t for t in possible.orders if _system_size(
                modular.finite, c_finite, c_infinite, t * n0, modular.P.degree, self.n,
                int(t * n0 * rate)) <= _LARGEST_SYSTEM]
            possible = _Candidates(orders, possible.decisive and len(orders) == len(possible.orders))
            order = next((t for t in possible.orders if _function_with_divisor_n(
                modular.finite, c_finite, modular.infinite, c_infinite, t * n0, modular.P, self.n, self.x,
                int(t * n0 * rate), modular.series) is not None), None)
            if order is not None:
                found.add(order)
            elif possible.decisive:
                # the order of the reduction is none of the possible orders
                return _Candidates([], True)
            else:
                unknown.append(modular)
        if unknown:
            # possible orders beyond the linear systems: the order of the
            # reduction by the arithmetic of the divisor classes
            exact = self._exact_order(c_finite, c_infinite, n0, unknown, rate)
            if exact == 0:
                # the order of the reduction is none of the possible orders
                return _Candidates([], True)
            if exact is not None:
                found.add(exact)
        if len(found) > 1:
            return _Candidates([], True)
        if found:
            order = min(found)
            if _system_size(self.modular[0].finite, c_finite, c_infinite, order * n0, self.modular[0].P.degree,
                            self.n, int(order * n0 * rate)) > _LARGEST_SYSTEM:
                # a torsion divisor of a large order (if it is torsion): the
                # function of that divisor is beyond the linear algebra
                return _Candidates([], False)
            return _Candidates(sorted(found), True)
        return _Candidates([], False)


def _arithmetic_start(degree: int, n: int, more: int) -> int:
    """The least ``p`` above which the curve ``y**n = P`` (``deg P =
    degree``) has the affine points over ``GF(p)`` needed by
    :class:`~sympy_extras.integrals.superelliptic.ModularJacobian` (``5*d_0
    + 1 + more``): by the Weil bound, at least ``p + 1 - 2*g*sqrt(p)`` points
    less those at infinity."""
    from .superelliptic import genus
    g = genus(n, degree)
    at_infinity = math.gcd(n, degree)
    needed = 5 * (-(-(2 * g + 1) // at_infinity) * at_infinity) + 1 + more
    p = needed
    while p + 1 - 2 * g * (math.isqrt(p) + 1) - at_infinity < needed:
        p += 1
    return p


def _modular_order(modular: _Modular, c_finite: list[Fraction], c_infinite: list[Fraction], n0: int, multiple: int,
                   n: int, x: Symbol, rate: Fraction = Fraction(0)) -> Optional[int]:
    """The order of the class of ``E = n0*D`` reduced modulo the prime of
    ``modular`` (``D`` the divisor with the coordinates ``c_finite``,
    ``c_infinite`` on its places, less ``rate`` times every point at
    infinity) when it divides ``multiple``, zero when
    it does not; ``None`` when it is not computed (too few points over the
    prime field). The class is that of ``-E`` from ``H^0(D_0 - E)`` (the
    functions ``U/denominator`` of :func:`_divisor_system` with the
    further pole ``D_0`` at infinity), in the arithmetic of
    :class:`~sympy_extras.integrals.superelliptic.ModularJacobian`
    (Khuri-Makdisi's linear algebra over the prime field)."""
    from .superelliptic import ModularJacobian
    p = modular.p
    E_finite = [c * n0 for c in c_finite]
    E_infinite = [c * n0 for c in c_infinite]
    negative = sum(-int(c) * place.G.degree for place, c in zip(modular.finite, E_finite) if c < 0)
    negative += sum(-int(c) for c in E_infinite if c < 0)
    extra = int(n0 * rate)
    negative += extra * math.gcd(n, modular.P.degree)
    factors = {tuple(place.G.rep) for place in modular.finite}
    excluded = [x0 for x0 in range(p) if any(_value_modulo(list(G), x0, p) == 0 for G in factors)]
    try:
        J = ModularJacobian(list(modular.P.rep), n, p, negative, excluded)
    except ValueError:
        return None
    system = _divisor_system(modular.finite, E_finite, modular.infinite, E_infinite, 1, modular.P, n, x,
                             J.c0 + extra, modular.series)
    if system is None:
        return None
    F = modular.P.domain
    if system.rows:
        space = F.nullspace(system.rows, system.unknowns)
    else:
        space = [[F.one if j == i else F.zero for j in range(system.unknowns)] for i in range(system.unknowns)]
    if len(space) != J.degree + 1 - J.genus:   # pragma: no cover (Riemann-Roch)
        return None
    denominators = [_modular_inverse(_value_modulo(list(system.denominator.rep), x0, p), p) for x0, _ in J.points]
    values: list[list[int]] = []
    for vector in space:
        U = system.functions(vector, modular.P, x)
        values.append([v * w % p for v, w in zip(J.values([list(U_i.rep) for U_i in U]), denominators)])
    return J.order(J.from_space(values), multiple)


def _orbit_logarithms(finite: list[_Places[T]], infinite: list[_PlaceAtInfinity[T]], zeta: T, P: DensePoly[T],
                      n: int, x: Symbol, search: _TorsionSearch) -> Optional[list[_LogTermN[T]]]:
    """The logarithmic terms ``rho_l/m*log(v(x, zeta**l*y))`` over each
    orbit ``Q_0, ..., Q_(n-1)`` of places under ``y -> zeta*y`` (the
    ``n`` places above the same roots, or the ``n`` points at infinity),
    with ``v`` of divisor ``m*(Q_0 - sum(Q_l)/n)`` and ``rho_l`` the
    residue at the place where ``v(x, zeta**l*y)`` vanishes, ``m`` ``n``
    times one of the orders of ``search``; ``None`` when no such ``v`` is
    found for an orbit."""
    K = P.domain
    logs: list[_LogTermN[T]] = []
    orbits: list[tuple[list[int], list[int]]] = []
    for group in sorted({place.group for place in finite}):
        orbits.append(([i for i, place in enumerate(finite) if place.group == group], []))
    if infinite:
        orbits.append(([], list(range(len(infinite)))))
    for indices, points_ in orbits:
        # the divisor Q_0 - sum(Q_l)/n of the orbit, nothing elsewhere
        c_finite = [Fraction(0)] * len(finite)
        c_infinite = [Fraction(0)] * len(infinite)
        for position, i in enumerate(indices):
            c_finite[i] = Fraction(n - 1, n) if position == 0 else Fraction(-1, n)
        for position, i in enumerate(points_):
            c_infinite[i] = Fraction(n - 1, n) if position == 0 else Fraction(-1, n)
        places = [finite[i] for i in indices]
        points = [infinite[i] for i in points_]
        found: Optional[tuple[list[DensePoly[T]], DensePoly[T]]] = None
        m = n
        for multiple in search.candidates(c_finite, c_infinite, n).orders:
            m = multiple * n
            found = _function_with_divisor_n(finite, c_finite, infinite, c_infinite, m, P, n, x)
            if found is not None:
                break
        if found is None:
            return None
        V, denominator = found
        power = 1
        if places:
            V, power = _root_on_the_curve(V, places[0], m, P, n, x)
        for l in range(n):
            # v(x, zeta**l*y) vanishes on the branch zeta**(-l)*W_0, at the
            # point at infinity with s = zeta**(-l)*s_0
            U = [V_i.mul_ground(K.pow(zeta, l * i)) for i, V_i in enumerate(V)]
            rho: Optional[T] = None
            if places:
                W = places[0].W.mul_ground(K.pow(zeta, (n - l) % n)).rem(places[0].G)
                rho = next((place.rho for place in places if (place.W - W).is_zero), None)
            else:
                s = K.mul(points[0].s, K.pow(zeta, (n - l) % n))
                rho = next((point.rho for point in points if K.is_zero(K.sub(point.s, s))), None)
            if rho is None:
                return None
            logs.append(_LogTermN(rho, m, U, denominator, power))
    return logs


def _root_on_the_curve(V: list[DensePoly[T]], place: _Places[T], m: int, P: DensePoly[T], n: int,
                       x: Symbol) -> tuple[list[DensePoly[T]], int]:
    """``w, mu`` with ``V == c*w**mu`` on the curve for the largest ``mu``
    dividing ``m`` (``V`` vanishes to order ``m`` at the places of
    ``place`` and has its poles at infinity, so ``w`` vanishes there to
    order ``m/mu`` with a ``mu``-th of the poles: the same linear
    system), or ``V, 1``: ``(y - 1)**3`` on ``y**3 = x**2 + 1`` is written
    ``x**2 - 3*y**2 + 3*y`` in the basis ``1, y, y**2``."""
    d = P.degree
    g = math.gcd(n, d)
    # the poles of V at each point at infinity: (n/g)*(m/n)*deg G for the
    # orbits (m a multiple of n), m*deg G/g for one place (_sums_index_n)
    B = m * place.G.degree // g
    for mu in sorted((mu for mu in range(2, m + 1) if m % mu == 0 and B % mu == 0), reverse=True):
        found = _function_with_divisor_n([place], [Fraction(1)], [], [], m // mu, P, n, x, B // mu)
        if found is None:
            continue
        w, _ = found
        power = _power_on_the_curve(w, mu, P, n, x)
        pairs = [(a, b) for a, b in zip(V, power) if not a.is_zero or not b.is_zero]
        if pairs and all(not a.is_zero and not b.is_zero for a, b in pairs) \
                and all((a * pairs[0][1] - b * pairs[0][0]).is_zero for a, b in pairs):
            return w, mu
    return V, 1


def _power_on_the_curve(w: list[DensePoly[T]], mu: int, P: DensePoly[T], n: int, x: Symbol) -> list[DensePoly[T]]:
    """``w**mu`` in the basis ``1, y, ..., y**(n - 1)`` of the curve
    ``y**n == P``."""
    K = P.domain
    result = [P.new([K.one])] + [P.new([]) for _ in range(n - 1)]
    for _ in range(mu):
        product = [P.new([]) for _ in range(2 * n - 1)]
        for i, a in enumerate(result):
            for j, b in enumerate(w):
                product[i + j] = product[i + j] + a * b
        for i in range(2 * n - 2, n - 1, -1):
            product[i - n] = product[i - n] + product[i] * P
        result = product[:n]
    return result


def _basis_logarithms(finite: list[_Places[T]], infinite: list[_PlaceAtInfinity[T]], vectors: list[list[Fraction]],
                      P: DensePoly[T], n: int, x: Symbol, search: _TorsionSearch
                      ) -> Optional[tuple[list[_LogTermN[T]], Optional[bool]]]:
    """The logarithmic terms ``beta_j/m_j*log(u_j)`` over a basis
    ``beta_j`` of the rational span of the residues, ``u_j`` of divisor
    ``m_j*D_j`` with ``D_j`` the divisor of the coordinates of the
    residues on ``beta_j`` and ``m_j`` the denominator of the
    coordinates times one of the orders of ``search``, and ``True``; the
    terms found and ``False`` when a ``D_j`` is proved not torsion (not
    principal at any of the orders, which were all the possible ones),
    ``None`` when it is not principal at the orders tried; ``None`` when
    the basis is not found. ``vectors`` are the coordinates over the
    rationals of the residues at the places (in a basis of the field over
    the rationals, or over the field of the parameters and the monomials
    in them)."""
    residues = [place.rho for place in finite] + [place.rho for place in infinite]
    basis = _rational_basis_of(vectors)
    if basis is None:
        return None
    chosen, coordinates = basis
    logs: list[_LogTermN[T]] = []
    for j, index in enumerate(chosen):
        c_finite = [row[j] for row in coordinates[:len(finite)]]
        c_infinite = [row[j] for row in coordinates[len(finite):]]
        n0 = math.lcm(*[c.denominator for c in c_finite + c_infinite])
        found: Optional[tuple[list[DensePoly[T]], DensePoly[T]]] = None
        m = n0
        candidates = search.candidates(c_finite, c_infinite, n0)
        for multiple in candidates.orders:
            m = multiple * n0
            found = _function_with_divisor_n(finite, c_finite, infinite, c_infinite, m, P, n, x)
            if found is not None:
                break
        if found is None:
            return logs, False if candidates.decisive else None
        U, denominator = found
        logs.append(_LogTermN(residues[index], m, U, denominator))
    return logs, True


def _preferably_real_root(value: Expr, n: int, z: Symbol) -> Optional[Expr]:
    """A root of the binomial ``z**n - value`` in closed form, a real one
    when there is one (the place of an orbit where the function found is
    real), or ``None`` when the roots have no closed form."""
    candidates: list[Expr]
    if isinstance(value, Rational):
        found = roots(pow(z, Integer(n)) - value, z)
        if not isinstance(found, dict) or sum(found.values()) != n:
            return None
        candidates = sorted((r for r in found if isinstance(r, Expr)), key=str)
    else:
        imaginary = _root_of_imaginary(value, n, z)
        if imaginary is not None:
            return imaginary
        binomial = _binomial_roots(value, n, z) if n != 2 else None
        if binomial is None:
            return None
        candidates = sorted(binomial, key=str)
    for root in candidates:
        if root.is_real is True:
            return root
    return candidates[0]


def _root_of_imaginary(value: Expr, n: int, z: Symbol) -> Optional[Expr]:
    """A root of ``z**n - c*I`` (``value``, ``c`` real and nonzero) written
    with real radicals and ``I``: ``|c|**(1/n)*u`` with ``u =
    exp(+-I*pi/(2*n))`` in closed form (a root of ``z**(4*n) - 1``), so that
    the expressions in the field of the residues separate into real and
    imaginary parts (``I**(1/3)`` is ``(sqrt(3) + I)/2``); ``None`` when
    ``value`` is not of that form or the root of unity has no closed
    form."""
    c = expand(value * -I)
    if c.free_symbols or c.has(I) or not c.is_real:
        return None
    sign_ = numeric_value(c, 80)
    if sign_ is None or abs(sign_) < 1e-10:
        return None
    positive = mpmath.re(sign_) > 0
    unity = roots(pow(z, Integer(4 * n)) - 1, z)
    if not isinstance(unity, dict) or sum(unity.values()) != 4 * n:
        return None
    target = mpmath.exp((1 if positive else -1) * mpmath.mpc(0, 1) * mpmath.pi / (2 * n))
    for u in unity:
        if not isinstance(u, Expr):
            continue
        # (the roots of unity of order 4*n are at least pi/(2*n) apart)
        numeric = numeric_value(u, 80)
        if numeric is not None and abs(numeric - target) < 1e-10:
            modulus = c if positive else -c
            return expand_mul(pow(modulus, Rational(1, n)) * u)
    return None


def _primitive_root_of_unity(n: int, z: Symbol) -> Optional[Expr]:
    """A primitive ``n``-th root of unity in closed form, or ``None``."""
    found = roots(pow(z, Integer(n)) - 1, z)
    if not isinstance(found, dict) or sum(found.values()) != n:
        return None
    divisors = [d for d in range(1, n) if n % d == 0]
    for root in sorted((r for r in found if isinstance(r, Expr)), key=str):
        primitive = True
        for d in divisors:
            value = reliable_complex(expand(pow(root, Integer(d))) - 1, 30)
            if value is None or abs(value) <= 1e-10:
                primitive = False
                break
        if primitive:
            return root
    return None


def _bezout(k: int, n: int) -> tuple[int, int]:
    """``a, b`` with ``a*k + b*n == 1`` for coprime ``k``, ``n``."""
    r, r_ = k, n
    a, a_ = 1, 0
    b, b_ = 0, 1
    while r_:
        quotient = r // r_
        r, r_ = r_, r - quotient * r_
        a, a_ = a_, a - quotient * a_
        b, b_ = b_, b - quotient * b_
    return a, b


def _power_modulo(p: DensePoly[T], exponent: int, G: DensePoly[T]) -> DensePoly[T]:
    """``p**exponent`` modulo ``G``, the inverse of ``p`` modulo ``G``
    raised to ``-exponent`` when ``exponent`` is negative."""
    base = p.rem(G) if exponent >= 0 else _inverse(p.rem(G), G)
    result = p.new([p.domain.one])
    for _ in range(abs(exponent)):
        result = (result * base).rem(G)
    return result


def _series_multiply(a: list[T], b: list[T], order: int, K: Domain[T]) -> list[T]:
    """The product of two power series truncated after ``t**order``."""
    product = [K.zero] * (order + 1)
    for i, a_i in enumerate(a[:order + 1]):
        for j, b_j in enumerate(b[:order + 1 - i]):
            product[i + j] = K.add(product[i + j], K.mul(a_i, b_j))
    return product


def _series_inverse(p: list[T], order: int, K: Domain[T]) -> list[T]:
    """``1/p`` as a power series truncated after ``t**order`` (``p[0]``
    nonzero)."""
    inverse = [K.exquo(K.one, p[0])]
    for i in range(1, order + 1):
        total = K.zero
        for a in range(1, i + 1):
            if a < len(p):
                total = K.add(total, K.mul(p[a], inverse[i - a]))
        inverse.append(K.exquo(K.neg(total), p[0]))
    return inverse


def _series_power(p: list[T], exponent: Fraction, order: int, K: Domain[T]) -> list[T]:
    """``p**exponent`` as a power series truncated after ``t**order``, for
    ``p`` with constant term one: from ``exponent*p'*S == p*S'``,
    ``i*sigma_i = sum(sigma_a*p_(i - a)*(exponent*(i - a) - a))``."""
    sigma = [K.one]
    for i in range(1, order + 1):
        total = K.zero
        for a in range(i):
            if i - a < len(p):
                c = exponent * (i - a) - a
                total = K.add(total, K.mul(K.mul(sigma[a], p[i - a]),
                                           K.exquo(K.from_int(c.numerator), K.from_int(c.denominator))))
        sigma.append(K.exquo(total, K.from_int(i)))
    return sigma


def _series_of_the_root(P: DensePoly[T], exponent: Fraction, order: int) -> list[T]:
    """``(P(1/t)*t**deg P/lc(P))**exponent`` as a power series in ``t``
    truncated after ``t**order``."""
    return _series_power(list(P.monic().rep), exponent, order, P.domain)


def _residue_at_infinity(M: DensePoly[T], D: DensePoly[T], P: DensePoly[T], n: int, k: int) -> T:
    """``kappa`` with the residue ``-s**k*kappa`` of ``M*y**k/(D*P) dx`` at
    the point at infinity where ``y ~ s*x**(deg P/n)`` (``n`` dividing
    ``deg P``): with ``x = 1/t`` the differential is ``-h(1/t)*s**k*
    t**(-k*deg P/n)*S(t)**k/t**2 dt``, ``S`` the series of
    ``(P(1/t)*t**deg P/lc(P))**(1/n)``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.domains import QQ
    >>> from sympy_extras.polys.polyclasses import DensePoly
    >>> from sympy_extras.integrals.trager import _residue_at_infinity
    >>> x = symbols('x')
    >>> P, one = DensePoly.from_expr(x**3 + 1, x, QQ), DensePoly.from_expr(x**0, x, QQ)
    >>> _residue_at_infinity(one, one, P, 3, 2), _residue_at_infinity(one, DensePoly.from_expr(x, x, QQ), P, 3, 2)
    (Fraction(1, 1), Fraction(0, 1))
    """
    K = P.domain
    d = P.degree
    order = k * d // n + 1
    shift = D.degree + d - M.degree
    if shift > order:
        return K.zero
    # M(1/t)/(D(1/t)*P(1/t)) is t**shift times the quotient of the series
    # whose coefficients are those of M and D*P from the leading one (the
    # bug: they were taken from the constant one, right only for D*P and
    # M palindromic; 1/(x**3 + 2)**(1/3) was called not elementary)
    h = _series_multiply(list(M.rep), _series_inverse(list((D * P).rep), order, K), order, K)
    h = [K.zero] * shift + h[:order + 1 - shift]
    product = _series_multiply(h, _series_of_the_root(P, Fraction(k, n), order), order, K)
    return product[order]


def _rref(rows: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """The reduced row echelon form of a rational matrix and its pivot
    columns."""
    matrix = [list(row) for row in rows]
    pivots: list[int] = []
    r = 0
    columns = len(matrix[0]) if matrix else 0
    for c in range(columns):
        pivot = next((i for i in range(r, len(matrix)) if matrix[i][c] != 0), None)
        if pivot is None:
            continue
        matrix[r], matrix[pivot] = matrix[pivot], matrix[r]
        lead = matrix[r][c]
        matrix[r] = [v / lead for v in matrix[r]]
        for i in range(len(matrix)):
            if i != r and matrix[i][c] != 0:
                factor_ = matrix[i][c]
                matrix[i] = [a - factor_ * b for a, b in zip(matrix[i], matrix[r])]
        pivots.append(c)
        r += 1
        if r == len(matrix):
            break
    return matrix, pivots


def _rational_basis(values: list[Number], K: AlgebraicField) -> Optional[tuple[list[int], list[list[Fraction]]]]:
    """The indices of a basis over the rationals of the span of the
    algebraic numbers ``values`` (elements of the number field ``K``) and
    the coordinates of every value in that basis, or ``None`` when a
    value has none (it cannot happen for a basis of the span).

    >>> from fractions import Fraction
    >>> from sympy_extras.core import I, Rational, sqrt
    >>> from sympy_extras.integrals.trager import _NumberField, _rational_basis
    >>> N = _NumberField([Rational(-1, 2) + sqrt(3)*I/2])
    >>> K, zeta = N.field, N.field.alpha
    >>> _rational_basis([K.one, zeta, K.mul(zeta, zeta)], K) == ([0, 1], [[1, 0], [0, 1], [-1, -1]])
    True
    """
    return _rational_basis_of(_number_vectors(values, K))


def _number_vectors(values: list[Number], K: AlgebraicField) -> list[list[Fraction]]:
    """The coordinates of elements of the number field ``K`` over the
    rationals, in the powers of its generator."""
    degree = K.degree
    vectors: list[list[Fraction]] = []
    for value in values:
        coefficients = list(reversed(value))
        vectors.append(coefficients + [Fraction(0)] * (degree - len(coefficients)))
    return vectors


def _rational_basis_of(vectors: list[list[Fraction]]) -> Optional[tuple[list[int], list[list[Fraction]]]]:
    """:func:`_rational_basis` of the values with the coordinates
    ``vectors`` over the rationals."""
    degree = len(vectors[0]) if vectors else 0
    chosen: list[int] = []
    rank = 0
    for index, vector in enumerate(vectors):
        _, pivots = _rref([vectors[i] for i in chosen] + [vector])
        if len(pivots) > rank:
            chosen.append(index)
            rank += 1
    # [B | V] reduced: the coordinates of every value in the basis B
    columns = [vectors[i] for i in chosen] + vectors
    reduced, pivots = _rref([[column[r] for column in columns] for r in range(degree)])
    if list(pivots[:len(chosen)]) != list(range(len(chosen))):
        return None
    coordinates: list[list[Fraction]] = []
    for index in range(len(vectors)):
        column = len(chosen) + index
        coordinates.append([reduced[r][column] for r in range(len(chosen))])
    return chosen, coordinates


class _DivisorSystem(Generic[T]):
    """The linear system of :func:`_function_with_divisor_n`: ``rows`` on
    the ``unknowns`` coefficients of the ``U[i]`` (degrees at most
    ``bounds[i]``, from the position ``offsets[i]``), the ``denominator``
    and the pole orders of the divisor above the factors ``groups``."""

    def __init__(self, rows: list[list[T]], unknowns: int, bounds: list[int], offsets: list[int],
                 denominator: DensePoly[T], pole_orders: dict[int, int], groups: dict[int, DensePoly[T]]) -> None:
        self.rows: Final[list[list[T]]] = rows
        self.unknowns: Final[int] = unknowns
        self.bounds: Final[list[int]] = bounds
        self.offsets: Final[list[int]] = offsets
        self.denominator: Final[DensePoly[T]] = denominator
        self.pole_orders: Final[dict[int, int]] = pole_orders
        self.groups: Final[dict[int, DensePoly[T]]] = groups

    def functions(self, vector: list[T], P: DensePoly[T], x: Symbol) -> list[DensePoly[T]]:
        """The ``U[i]`` of a solution."""
        K = P.domain
        return [DensePoly(list(reversed(vector[self.offsets[i]:self.offsets[i] + self.bounds[i] + 1])), K, x)
                if self.bounds[i] >= 0 else P.new([]) for i in range(len(self.bounds))]


def _divisor_system(finite: list[_Places[T]], c_finite: list[Fraction], infinite: list[_PlaceAtInfinity[T]],
                    c_infinite: list[Fraction], m: int, P: DensePoly[T], n: int, x: Symbol, extra_pole: int = 0,
                    series: Optional[Callable[[Fraction, int], list[T]]] = None) -> Optional[_DivisorSystem[T]]:
    """The linear system of the functions ``U/denominator`` whose divisor is
    at least ``m*sum(c_Q*Q) - extra_pole*(the places at infinity)``
    (:func:`_function_with_divisor_n`); ``None`` when it has no unknowns."""
    K = P.domain
    d = P.degree
    g = math.gcd(n, d)
    e = n // g
    pole_orders = _pole_orders(finite, c_finite, m)
    denominator = P.new([K.one])
    groups: dict[int, DensePoly[T]] = {place.group: place.G for place in finite}
    for group, order_ in pole_orders.items():
        if order_:
            denominator = denominator * groups[group]**order_
    required_infinity = _required_at_infinity(finite, c_finite, c_infinite, m, P.degree, n, extra_pole)
    pole = -min(required_infinity)
    bounds = [(pole - i * (d // g)) // e for i in range(n)]
    offsets: list[int] = []
    unknowns = 0
    for i in range(n):
        offsets.append(unknowns)
        unknowns += max(bounds[i] + 1, 0)
    if unknowns == 0:
        return None
    rows: list[list[T]] = []
    for place, c in zip(finite, c_finite):
        N = int(c * m) + pole_orders[place.group]
        if N <= 0:
            continue
        modulus = place.G**N
        size = modulus.degree
        W_N = place.branch(N)
        powers = [P.new([K.one])]
        for i in range(1, n):
            powers.append((powers[-1] * W_N).rem(modulus))
        columns: list[list[T]] = []
        for i in range(n):
            for a in range(bounds[i] + 1):
                columns.append(_coefficients((_monomial(K.one, a, K, x) * powers[i]).rem(modulus), size))
        for r in range(size):
            rows.append([column[r] for column in columns])
    if infinite and max(required_infinity) > -pole:
        order = pole + max(required_infinity)
        expansions = [series(Fraction(i, n), order) if series is not None else _series_of_the_root(P, Fraction(i, n), order)
                      for i in range(n)]
        for point, required in zip(infinite, required_infinity):
            for r in range(required + pole):
                row: list[T] = []
                for i in range(n):
                    for a in range(bounds[i] + 1):
                        index = -pole + r + a + i * d // n
                        value = expansions[i][index] if 0 <= index <= order else K.zero
                        row.append(K.mul(K.pow(point.s, i), value))
                rows.append(row)
    return _DivisorSystem(rows, unknowns, bounds, offsets, denominator, pole_orders, groups)


def _function_with_divisor_n(finite: list[_Places[T]], c_finite: list[Fraction], infinite: list[_PlaceAtInfinity[T]],
                             c_infinite: list[Fraction], m: int, P: DensePoly[T], n: int, x: Symbol,
                             extra_pole: int = 0, series: Optional[Callable[[Fraction, int], list[T]]] = None
                             ) -> Optional[tuple[list[DensePoly[T]], DensePoly[T]]]:
    """``U, denominator`` with ``U = sum(U[i]*y**i)`` and ``U/denominator``
    of divisor ``m*sum(c_Q*Q)`` over the places ``Q`` of ``finite`` and
    ``infinite`` on the curve ``y**n == P``, or ``None`` when no such
    function exists: ``denominator`` is the product of the ``G**(m*p_G)``
    with ``p_G`` the largest pole order over the branches above ``G``,
    ``U`` must vanish to order ``m*(c_Q + p_G)`` on each branch (a linear
    system in the coefficients of the ``U[i]``, the branches lifted by
    Newton's iteration) and have poles at infinity at most as the
    denominator, less the orders prescribed there, which bounds the
    degrees of the ``U[i]`` (the orders of ``x**a*y**i`` at a point at
    infinity, ``-e*a - i*deg P/g`` with ``g = gcd(n, deg P)``, ``e = n/g``)
    and, at a point at infinity with a residue, is a condition on the
    expansion; the norm of ``U`` is checked to be the expected product.
    ``extra_pole`` allows ``U`` a further pole of that order at every
    point at infinity (the root of a function, :func:`_root_on_the_curve`);
    ``series`` gives the expansions of the powers of the root at infinity
    (:func:`_series_of_the_root` of ``P`` by default; over a finite field,
    those of the rational radicand reduced, :meth:`_Modular.series`)."""
    K = P.domain
    system = _divisor_system(finite, c_finite, infinite, c_infinite, m, P, n, x, extra_pole, series)
    if system is None:
        return None
    rows, unknowns = system.rows, system.unknowns
    pole_orders, groups, denominator = system.pole_orders, system.groups, system.denominator
    if not rows:
        return None
    space = K.nullspace(rows, unknowns)
    if not space:
        return None
    vector = space[0]
    # the space has dimension one; the vector with its first coefficient
    # one has its coefficients in the field of the divisor (real when the
    # places are)
    lead = next((entry for entry in vector if not K.is_zero(entry)), None)
    if lead is None:
        return None
    vector = [K.exquo(entry, lead) for entry in vector]
    U = system.functions(vector, P, x)
    # the norm must be a constant times prod(G**(m*(sum of the c on the
    # branches above G) + n*p_G))
    norm = _norm(U, P, n, x)
    expected = P.new([K.one])
    exponents: dict[int, Fraction] = {}
    for place, c in zip(finite, c_finite):
        exponents[place.group] = exponents.get(place.group, Fraction(0)) + c
    for group, G in groups.items():
        exponent = int(exponents[group] * m) + n * pole_orders.get(group, 0)
        expected = expected * G**exponent
    if norm.is_zero or norm.degree != expected.degree or not (norm - expected.mul_ground(norm.LC)).is_zero:
        return None
    return U, denominator


def _pole_orders(finite: list[_Places[T]], c_finite: list[Fraction], m: int) -> dict[int, int]:
    """The largest pole order of ``m*sum(c_Q*Q)`` over the branches above
    each factor ``G`` (by the index of its group)."""
    pole_orders: dict[int, int] = {}
    for place, c in zip(finite, c_finite):
        pole_orders[place.group] = max(pole_orders.get(place.group, 0), int(-c * m) if c < 0 else 0)
    return pole_orders


def _required_at_infinity(finite: list[_Places[T]], c_finite: list[Fraction], c_infinite: list[Fraction], m: int,
                          d: int, n: int, extra_pole: int = 0) -> list[int]:
    """The orders required of ``U`` at the points at infinity in
    :func:`_function_with_divisor_n` (one for all of them when the
    divisor has none there)."""
    e = n // math.gcd(n, d)
    degrees = {place.group: place.G.degree for place in finite}
    B = sum(e * order_ * degrees[group] for group, order_ in _pole_orders(finite, c_finite, m).items())
    return [-B - extra_pole + int(c * m) for c in c_infinite] if c_infinite else [-B - extra_pole]


def _system_size(finite: list[_Places[T]], c_finite: list[Fraction], c_infinite: list[Fraction], m: int, d: int,
                 n: int, extra_pole: int = 0) -> int:
    """The number of unknowns of the linear system of
    :func:`_function_with_divisor_n` for ``m*D``."""
    g = math.gcd(n, d)
    pole = -min(_required_at_infinity(finite, c_finite, c_infinite, m, d, n, extra_pole))
    return sum(max((pole - i * (d // g)) // (n // g) + 1, 0) for i in range(n))


def _logarithmic_derivative_matches(logs: list[_LogTermN[T]], M: DensePoly[T], D: DensePoly[T], P: DensePoly[T],
                                    n: int, k: int, x: Symbol) -> bool:
    """Whether ``sum((beta/m)*dlog(U/denominator))`` is ``M*y**k/(D*P)``
    exactly on the curve (:func:`_logarithmic_difference`)."""
    return all(not c.numer for c in _logarithmic_difference(logs, M, D, P, n, k, x))


def _logarithmic_difference(logs: list[_LogTermN[T]], M: DensePoly[T], D: DensePoly[T], P: DensePoly[T], n: int,
                            k: int, x: Symbol) -> list[FracElement[T]]:
    """The coefficients ``R_i`` (``i = 0, ..., n - 1``) of ``M*y**k/(D*P) -
    sum((beta/m)*dlog(U/denominator)) == sum(R_i*y**i)`` on the curve: the
    logarithmic derivative of ``U = sum(U_i*y**i)`` is ``sum((U_i' +
    (i/n)*U_i*P'/P)*y**i)`` times the inverse of ``U`` modulo ``y**n - P``
    over the rational functions."""
    K = P.domain
    Kx: FractionField[T] = FractionField(PolynomialRing(K, x.name))
    y = _fresh('y')

    def fraction_of(p: DensePoly[T]) -> FracElement[T]:
        return Kx.from_ring(p.rep)

    def in_y(coefficients: dict[int, FracElement[T]]) -> DensePoly[FracElement[T]]:
        degree = max(coefficients) if coefficients else 0
        return DensePoly([coefficients.get(i, Kx.zero) for i in range(degree, -1, -1)], Kx, y)

    P_ = fraction_of(P)
    modulus = in_y({n: Kx.one, 0: Kx.neg(P_)})
    total = in_y({})
    for term in logs:
        U = in_y({i: fraction_of(U_i) for i, U_i in enumerate(term.U) if not U_i.is_zero})
        dU = in_y({i: Kx.exquo(fraction_of(U_i.diff() * P + (U_i * P.diff()).mul_ground(K.exquo(K.from_int(i), K.from_int(n)))),
                               P_)
                   for i, U_i in enumerate(term.U) if not U_i.is_zero})
        dlog = (dU * _inverse(U, modulus)).rem(modulus).mul_ground(Kx.from_int(term.power))
        if term.denominator.degree >= 1:
            dlog = dlog - in_y({0: Kx.exquo(fraction_of(term.denominator.diff()), fraction_of(term.denominator))})
        total = total + dlog.mul_ground(Kx.exquo(Kx.from_ring([term.beta] if not K.is_zero(term.beta) else []),
                                                 Kx.from_int(term.m)))
    expected = in_y({k: Kx.exquo(fraction_of(M), Kx.mul(fraction_of(D), P_))})
    difference = expected - total
    return [difference.coeff(i) for i in range(n)]


def _is_first_kind(R: list[FracElement[T]], P: DensePoly[T], n: int) -> bool:
    """Whether ``sum(R_i*y**i) dx`` is a nonzero differential of the first
    kind on ``y**n == P`` (``P`` squarefree): it is when ``R_0 == 0`` and
    each ``R_i*y**i dx = B_i*dx/y**(n - i)`` has ``B_i = R_i*P`` a
    polynomial (``x - alpha = u**n``, ``y ~ u`` at a root of ``P``, where
    ``dx/y**(n - i)`` has the order ``i - 1``) of degree at most
    ``(n - i)*deg P/n - 2 + (e - 1)/e``, ``e = n/gcd(n, deg P)`` the
    ramification at infinity. A logarithmic part whose difference with
    the differential is not of that kind was computed wrong (the bug of
    :func:`_residue_at_infinity`), so this check stands between the
    difference and the verdict."""
    d = P.degree
    e = n // math.gcd(n, d)
    if R[0].numer:
        return False
    nonzero = False
    for i in range(1, n):
        if not R[i].numer:
            continue
        nonzero = True
        # B_i = R_i*P: the reduced denominator of R_i must divide P
        quotient, remainder = (DensePoly(R[i].numer, P.domain, P.gen) * P).div(
            DensePoly(R[i].denom, P.domain, P.gen))
        if not remainder.is_zero:
            return False
        if (n - i) * d // math.gcd(n, d) - 2 * e - e * quotient.degree + e - 1 < 0:
            return False
    return nonzero


def _norm(U: list[DensePoly[T]], P: DensePoly[T], n: int, x: Symbol) -> DensePoly[T]:
    """The norm ``Res_y(y**n - P, sum(U[i]*y**i))`` of a function of the
    curve, a polynomial in ``x``."""
    K = P.domain
    Kx: PolynomialRing[T] = PolynomialRing(K, x.name)
    curve: list[list[T]] = [[K.one]] + [[] for _ in range(n - 1)] + [(-P).rep]
    function: list[list[T]] = densebasic.dup_strip([U_i.rep for U_i in reversed(U)], Kx)
    resultant: list[T] = dup_resultant(curve, function, Kx)
    return DensePoly(resultant, K, x)


def _real_logarithms(logs: list[_LogTermN[T]], L: _Field[T], P_expr: Expr, n: int, x: Symbol) -> Expr:
    """``sum((beta/m)*(power*log(U) - log(denominator)))`` in a real form
    where the integrand is real: with ``beta = b_r + I*b_i`` and ``U =
    u_r + I*u_i`` in real ``x`` and ``y = P**(1/n)``, the real part
    ``b_r*log|U| - b_i*arg(U)`` of each term, ``arg U = atan(u_i/u_r)``
    up to a piecewise constant, the moduli written through the factors
    of ``u_r**2 + u_i**2``; the complex form itself when a real and an
    imaginary part are not separated."""
    X = _fresh('x', real=True)
    Y = _fresh('y', real=True)
    y = pow(P_expr, Rational(1, n))
    total: Expr = _ZERO
    complex_form: Expr = _ZERO
    real = True
    P_X = _replaced(P_expr, {x: X})
    back: dict[Basic, Basic] = {X: x, Y: y}
    for term in logs:
        beta = L.expr(term.beta) / term.m
        U = _replaced(add(*[L.poly_expr(U_i) * pow(Y, Integer(i)) for i, U_i in enumerate(term.U)]), {x: X})
        denominator = _replaced(L.poly_expr(term.denominator), {x: X})
        complex_form = complex_form + _replaced(beta * (term.power * log(U) - log(denominator)), back)
        b_r, b_i = beta.as_real_imag()
        u_r, u_i = (expand(part) for part in expand(U).as_real_imag())
        d_r, d_i = (expand(part) for part in expand(denominator).as_real_imag())
        if any(part.has(Re, Im, I) for part in (u_r, u_i, d_r, d_i, b_r, b_i)):
            real = False
            continue
        contribution: Expr = _ZERO
        if b_r != 0:
            contribution = contribution + b_r * (term.power * _log_of_factors(u_r**2 + u_i**2, X, Y, n, P_X)
                                                 - _log_of_factors(d_r**2 + d_i**2, X, Y, n, P_X)) / 2
        if b_i != 0:
            for numerator, denominator_, sign_ in ((u_i, u_r, -term.power), (d_i, d_r, 1)):
                if numerator != 0 and denominator_ != 0:
                    contribution = contribution + sign_ * b_i * _continuous_arctangent(numerator, denominator_, X, Y,
                                                                                       n, P_X)
        # the coefficient distributed over the logarithms, so that the
        # logarithms of the denominators of conjugate terms cancel
        total = total + add(*[expand_mul(part, deep=False) for part in Add.make_args(contribution)])
    if not real:
        return complex_form
    return _replaced(total, back)


def _continuous_arctangent(numerator: Expr, denominator: Expr, X: Symbol, Y: Symbol, n: int, P_X: Expr) -> Expr:
    """``atan(numerator/denominator)``, an argument of ``denominator + I*numerator``
    up to a piecewise constant, in ``X`` and ``Y = P_X**(1/n)``: or
    ``-atan(denominator/numerator)``, which differs from it by a constant
    where neither vanishes, when ``denominator`` vanishes where ``P_X >
    0`` and ``numerator`` does not, so that the arctangent does not jump
    inside the real domain (the bug: the antiderivative of ``1/(x**3 +
    1)**(1/3)`` had ``atan(sqrt(3)*(x**3 + 1)**(1/3)/(2*x + (x**3 +
    1)**(1/3)))``, which jumps by ``pi`` at ``x = -3**(1/3)/3``: its
    increase over ``(-0.79, 0.64)`` was wrong by ``sqrt(3)*pi/3``)."""
    first = atan(factor(numerator) / factor(denominator))
    if _vanishes_inside(denominator, X, Y, n, P_X) is not True:
        return first
    if _vanishes_inside(numerator, X, Y, n, P_X) is not False:
        return first
    return -atan(factor(denominator) / factor(numerator))


def _vanishes_inside(e: Expr, X: Symbol, Y: Symbol, n: int, P_X: Expr) -> Optional[bool]:
    """Whether ``e``, in ``X`` and ``Y = P_X**(1/n)``, vanishes at a real
    ``X`` where ``P_X > 0``; ``None`` when the native solver does not say
    within its time."""
    from sympy_extras.core.relational import eq
    from sympy_extras.sets import FiniteSet, Reals
    from sympy_extras.solvers.solveset import solveset
    on_curve = _replaced(e, {Y: pow(P_X, Rational(1, n))})
    if [s for s in _symbols(on_curve) if s != X]:
        # parameters (a**(1/N) of a parametric integrand): the zeros move
        # with them, not decided
        return None
    found = attempt(lambda: solveset(eq(on_curve, _ZERO), X, Reals), _FIELD_SECONDS, native=True)
    if found is None:
        return None
    if found.is_empty is True:
        return False
    if not isinstance(found, FiniteSet):
        return None
    for root in found.args:
        inside = _replaced(P_X, {X: root}).is_positive
        if inside is None:
            return None
        if inside:
            return True
    return False


def _log_of_factors(p: Expr, X: Symbol, Y: Symbol, n: int, P_X: Expr) -> Expr:
    """``log(p)`` as the sum of the logarithms of the irreducible factors
    of the polynomial ``p`` in ``X``, ``Y`` reduced modulo the curve
    ``Y**n == P_X`` (the constant factor, a constant of integration,
    dropped)."""
    try:
        coefficients = _powers_of(p, Y)
        for i in sorted(coefficients, reverse=True):
            if i >= n:
                c = coefficients.pop(i)
                coefficients[i - n] = coefficients.get(i - n, _ZERO) + c * P_X
        reduced = expand(add(*[c * pow(Y, Integer(i)) for i, c in coefficients.items()]))
        coefficient, factors = factor_list(reduced, X, Y)
    except _FAILURES:
        return log(p)
    total = add(*[multiplicity * log(factor_) for factor_, multiplicity in factors])
    if coefficient.has(X, Y):
        # a polynomial with algebraic coefficients is not factored
        total = total + log(coefficient)
    return total


def _root_components(f: Expr, x: Symbol) -> Optional[tuple[Expr, int, list[Expr]]]:
    """``P, n, [A_0, ..., A_(n-1)]`` with ``f == sum(A_k*P**(k/n))``, for
    ``f`` rational in ``x`` and in the powers of one squarefree polynomial
    ``P`` with denominators of index ``n >= 3``; ``None`` otherwise.

    >>> from sympy_extras.core import Rational, symbols
    >>> from sympy_extras.polys.polytools import cancel
    >>> from sympy_extras.integrals.trager import _root_components
    >>> x = symbols('x')
    >>> P, n, components = _root_components(1/(1 + (x**3 + 1)**Rational(1, 3)), x)
    >>> P, n, [cancel(c*(x**3 + 2)) for c in components]
    (x**3 + 1, 3, [1, -1, 1])
    """
    bases: dict[Expr, int] = {}
    for node in _pows(f):
        exponent = node.exp
        if isinstance(exponent, Rational) and exponent.q > 1 and node.has(x):
            base = node.base
            if not base.is_polynomial(x):
                return None
            bases[base] = math.lcm(bases.get(base, 1), exponent.q)
    if len(bases) != 1:
        return None
    [(base, n)] = bases.items()
    if n < 3:
        return None
    parameters = [s for s in _symbols(f) if s != x]
    try:
        degree, squarefree = (_squarefree_degree(_parametric(parameters), base, x) if parameters
                              else _squarefree_degree(_rationals(), base, x))
    except _FAILURES:
        return None
    if degree < 1 or not squarefree:
        return None
    y = _fresh('y')

    def to_y(node: Basic) -> Basic:
        if isinstance(node, Pow) and node.base == base and isinstance(node.exp, Rational):
            exponent = node.exp
            return pow(y, Integer(exponent.p * n // exponent.q))
        return node

    g = as_expr(f.replace(lambda node: isinstance(node, Pow), to_y))
    if not g.is_rational_function(x, y):
        return None
    numerator, denominator = fraction(cancel(g))
    K = _parametric([x] + parameters)
    try:
        modulus = K.from_expr(pow(y, Integer(n)) - base, y)
        inverse = _inverse(K.from_expr(denominator, y), modulus)
        reduced = (K.from_expr(numerator, y) * inverse).rem(modulus)
    except _FAILURES:
        return None
    return base, n, [cancel(K.expr(reduced.coeff(k))) for k in range(n)]


def _squarefree_degree(F: _Field[T], base: Expr, x: Symbol) -> tuple[int, bool]:
    """The degree of the polynomial ``base`` in ``x`` and whether it is
    squarefree over ``F``."""
    P = F.from_expr(base, x)
    return P.degree, P.is_squarefree


def _polynomial_radicands(f: Expr, x: Symbol) -> tuple[Expr, list[tuple[Expr, Expr]]]:
    """``f`` with each square root of a rational function ``P/Q`` written
    ``sqrt(P*Q)/Q``, and the pairs ``(P*Q, Q*sqrt(P/Q))`` for
    :func:`_restored`: ``y = Q*sqrt(P/Q)`` satisfies ``y**2 = P*Q`` and
    ``y' = (P*Q)'/(2*y)`` for every ``x``, so the algebra in ``sqrt(P*Q)``
    holds for it, whereas ``sqrt(P*Q)`` itself is ``-y`` where ``Q < 0``."""
    replacements: dict[Basic, Basic] = {}
    pairs: list[tuple[Expr, Expr]] = []
    for node in _pows(f):
        if not (_half_integer(node) and node.has(x)):
            continue
        base = node.base
        if base.is_polynomial(x) or not base.is_rational_function(x):
            continue
        numerator, denominator = fraction(cancel(base))
        if not (numerator.is_polynomial(x) and denominator.is_polynomial(x) and denominator.has(x)):
            continue
        k = _exponent(node).p
        product = expand(numerator * denominator)
        replacements[node] = pow(product, node.exp) / pow(denominator, Integer(k))
        pairs.append((product, denominator * sqrt(base)))
    return _replaced(f, replacements), pairs


def _restored(F: Expr, pairs: list[tuple[Expr, Expr]]) -> Expr:
    """``F`` with the powers of ``sqrt(product)`` written as powers of
    ``y`` for each pair ``(product, y)``."""
    if not pairs:
        return F

    def restore(node: Basic) -> Basic:
        if isinstance(node, Pow) and _half_integer(node):
            base = expand(node.base)
            for product, y in pairs:
                if base == product:
                    k = _exponent(node).p
                    return mul(pow(node.base, Integer((k - k % 2) // 2)), pow(y, Integer(k % 2)))
        return node

    return as_expr(F.replace(lambda node: isinstance(node, Pow), restore))


def _rational_parameters(values: list[Expr], parameters: list[Symbol]
                         ) -> Optional[tuple[dict[Basic, Basic], dict[Basic, Basic]]]:
    """A reparametrization making the square roots of ``values`` rational
    functions of the parameters: for the innermost ``sqrt(E)``, ``E``
    written ``s**2*E0`` with ``E0`` squarefree and linear in some
    parameter ``p``, ``p`` is replaced by the solution of ``delta**2 =
    E0`` (``a = delta**2/c`` for ``sqrt(a*c)``), and so on for the roots
    left; the substitution of the parameters and the map back from the
    new symbols. ``None`` when a root is not linear in any parameter.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.trager import _rational_parameters
    >>> a, b, c = symbols('a b c')
    >>> found = _rational_parameters([sqrt(b - 2*sqrt(a*c))/(4*sqrt(a*c))], [a, b, c])
    >>> found is not None and sorted(found[0], key=str) == [a, b] and sorted(found[1].values(), key=str)
    [sqrt(-b + 2*sqrt(a*c)), sqrt(a*c)]
    """
    substitution: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    current = list(values)
    for _ in range(8):
        nodes = [node for value in current for node in _pows(value) if _half_integer(node) and node.free_symbols]
        inner = [node for node in nodes
                 if not any(_half_integer(other) and other.free_symbols for other in _pows(node.base))]
        if not inner:
            break
        node = sorted(inner, key=str)[0]
        numerator, denominator = fraction(cancel(node.base))
        symbols = _symbols(numerator * denominator)
        try:
            content, factors = factor_list(numerator * denominator, *symbols)
        except _FAILURES:
            return None
        E0: Expr = _ONE
        square: Expr = _ONE
        for factor_, multiplicity in factors:
            if not isinstance(multiplicity, Integer):
                return None
            E0 = E0 * pow(factor_, Integer(multiplicity.p % 2))
            square = square * pow(factor_, Integer(multiplicity.p // 2))
        chosen: Optional[Symbol] = None
        # an original parameter first, a symbol of an earlier round else
        candidates = sorted(_symbols(E0), key=lambda p: (p not in parameters, str(p)))
        linear: dict[int, Expr] = {}
        for p in candidates:
            try:
                linear = _powers_of(E0, p)
            except ValueError:
                continue
            if max(linear) == 1:
                chosen = p
                break
        if chosen is None:
            return None
        slope, offset = linear.get(1, _ZERO), linear.get(0, _ZERO)
        delta = _fresh('delta', positive=True)
        value = (delta**2 - offset) / slope
        back[delta] = _replaced(sqrt(E0), back)
        substitution = {q: _replaced(as_expr(e), {chosen: value}) for q, e in substitution.items()}
        if chosen in parameters:
            substitution[chosen] = value
        root = sqrt(content) * square * delta / denominator
        replacement: dict[Basic, Basic] = {other: pow(root, Integer(_exponent(other).p)) for other in nodes
                                           if other.base == node.base}
        current = [cancel(_replaced(_replaced(c, replacement), {chosen: value})) for c in current]
    if not substitution:
        return None
    return substitution, back


def _original_roots(F: Expr, f: Expr, x: Symbol, P: Expr) -> Expr:
    """``F`` with the root of the product of the radicands of ``f`` written
    as the product of its roots when ``f`` has several: ``y = sqrt(x + 1) *
    sqrt(x + 2)`` satisfies ``y**2 = P`` and ``y' = P'/(2*y)`` for every
    ``x``, so the algebra in ``sqrt(P)`` holds for it, whereas ``sqrt(P)``
    itself is ``-y`` below ``-2``."""
    bases = sorted({node.base for node in _pows(f) if node.has(x) and _half_integer(node)
                    and node.base.is_polynomial(x)}, key=str)
    if len(bases) < 2:
        return F
    y = mul(*[sqrt(base) for base in bases])
    P_ = expand(P)

    def restore(node: Basic) -> Basic:
        if isinstance(node, Pow) and _half_integer(node) and expand(node.base) == P_:
            k = _exponent(node).p
            return mul(pow(node.base, Integer((k - k % 2) // 2)), pow(y, Integer(k % 2)))
        return node

    return as_expr(F.replace(lambda node: isinstance(node, Pow), restore))


def trager_antiderivative(f: ExprLike, x: Symbol, rootsum: Optional[bool] = None) -> Optional[Expr]:
    """An antiderivative of the algebraic function ``f`` (rational in
    ``x`` and in radicals of rational functions of ``x``: one square
    root, one root of any index, or several and nested radicals through
    the general curve of :mod:`sympy_extras.integrals.curves`) by
    Trager's algorithm, or ``None`` when the integral is not elementary
    or its logarithmic part is not found; see :func:`trager_reduce` for
    the elementary part alone and the form of the logarithmic part
    (``rootsum``: sums over the roots of the residue polynomial or
    explicit logarithms).

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.trager import trager_antiderivative
    >>> x = symbols('x')
    >>> trager_antiderivative(x/sqrt(x**4 + 1), x)
    log(x**2 + sqrt(x**4 + 1))/2
    >>> trager_antiderivative(1/(x*sqrt(x**2 + 1)), x)
    -log((sqrt(x**2 + 1) + 1)/x)
    >>> trager_antiderivative(1/(x*sqrt(x**3 + 1)), x)
    -log((x**3/2 + sqrt(x**3 + 1) + 1)/x**3)/3
    >>> trager_antiderivative(1/sqrt(x**3 + 1), x) is None
    True
    >>> trager_antiderivative(1/(x*(x**4 + 1)**Rational(1, 4)), x)
    log((x**4 + 1)**(1/4) - 1)/4 - log((x**4 + 1)**(1/4) + 1)/4 + atan((x**4 + 1)**(1/4))/2
    >>> trager_antiderivative(1/((x**2 + 1)*sqrt(x**2 + 2)), x)
    atan(x*sqrt(x**2 + 2))/2
    >>> trager_antiderivative(1/((x**2 + 1)*sqrt(x**2 + 2)), x, rootsum=True)
    RootSum(4*_t**2 + 1, Lambda(_t, _t*log((2*_t + x*sqrt(x**2 + 2))/(x**2 + 1))/2))
    """
    f_ = to_expr(f)
    if rootsum is None:
        return _trager_antiderivative(f_, x, _curve_reduce)
    with rootsum_form(rootsum):
        return _trager_antiderivative(f_, x, _curve_reduce)


def rootsum_antiderivative(f: ExprLike, x: Symbol) -> Optional[Expr]:
    """The antiderivative of :func:`trager_antiderivative` of ``f``, a
    rational function of ``x`` and of the square root of a polynomial of
    degree one or two with rational coefficients, when its logarithmic
    part is a sum over the roots of a residue polynomial (a ``RootSum``,
    ``docs/conventions.md``, "Logarithmic parts of algebraic integrals");
    ``None`` otherwise, and without trying when no irreducible factor of
    degree three or more of the denominator of ``f`` is prime to the
    radicand (the residues are then rational or quadratic).

    The integrals of these radicands are also found by the Euler
    substitutions of :mod:`sympy_extras.integrals.radicals`, which write
    the roots of the residue polynomial by Cardano's formulas (nested
    complex radicals, slow to check): the sum over the roots is the
    form of the algebraic integrals of the library, found in a fraction of
    a second.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.trager import rootsum_antiderivative
    >>> x = symbols('x')
    >>> rootsum_antiderivative(1/((x**3 - 2)*sqrt(x**2 + 1)), x)
    RootSum(58320*_t**6 - 3888*_t**4 + 108*_t**2 - 1, Lambda(_t, _t*log((-19440*_t**5 + 756*_t**3 - 6*_t*x - 12*_t + sqrt(x**2 + 1))/(-3240*_t**4 + 216*_t**2 + x - 4))/2))
    >>> rootsum_antiderivative(1/((x**2 - 2)*sqrt(x**2 + 1)), x) is None
    True
    """
    from sympy_extras.polys.rootoftools import RootSum
    f_ = to_expr(f)
    parsed = _parse(f_, x)
    if parsed is None or [s for s in _symbols(f_) if s != x]:
        return None
    rationals = _rationals()
    try:
        radicand = rationals.from_expr(parsed.base, x)
        denominators = [rationals.from_expr(fraction(cancel(part))[1], x) for part in (parsed.A, parsed.B)]
    except ValueError:
        return None
    if radicand.degree not in (1, 2):
        return None
    if not any(factor_.degree >= 3 and factor_.gcd(radicand).degree == 0
               for denominator in denominators for factor_, _ in denominator.factor_list()[1]):
        return None
    found = trager_antiderivative(f_, x)
    if found is None or not found.has(RootSum):
        return None
    return found


def _trager_antiderivative(f: Expr, x: Symbol, curve: CurveReducer) -> Optional[Expr]:
    found = _trager_reduce(f, x, curve)
    if found is None:
        return None
    F, h = found
    if h != 0:
        return None
    return F


def hermite_reduce_algebraic(f: ExprLike, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(g, h)`` with ``f == g' + h`` and ``h`` with simple poles only at
    the finite points of the curve: Trager's Hermite reduction of the
    algebraic part (the multiple and ramified poles removed, the
    polynomial part reduced at infinity) with the Horowitz–Ostrogradsky
    reduction of the rational part; ``None`` when ``f`` is not a rational
    function of ``x`` and of one square root of a polynomial.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.trager import hermite_reduce_algebraic
    >>> x = symbols('x')
    >>> hermite_reduce_algebraic(x**2/sqrt(x**2 + 1), x)
    (x*sqrt(x**2 + 1)/2, -1/(2*sqrt(x**2 + 1)))
    >>> hermite_reduce_algebraic(1/(x**2*sqrt(x**3 + 1)), x)
    (-sqrt(x**3 + 1)/x, x/(2*sqrt(x**3 + 1)))
    """
    f_ = to_expr(f)
    result = attempt(lambda: _integrate(f_, x, False), settings.timeout, native=True)
    if result is None:
        return None
    g = result.exact_part()
    h = result.rational_logs + result.remainder_expr()
    if not _verified(g, f_ - h, x, result.P):
        return None
    return g, h


def is_nonelementary_algebraic(f: ExprLike, x: Symbol) -> Optional[bool]:
    """Whether the integral of the algebraic function ``f`` is not
    elementary: ``True`` when the reduced integrand keeps a pole of order
    two or more at infinity (which no function of the field removes),
    on a curve of genus one over the rationals with rational residues
    when the residue divisor is not torsion (Mazur's bound), and on a
    curve ``y**n == P`` (``n >= 2``) when a residue divisor is proved not
    torsion by the reductions of the curve modulo primes or a
    differential of the first kind is left (see the module docstring),
    for the generic values of the parameters when there are some (proved
    at one value where the curve and the residues have good reduction,
    see :func:`_parametric_component` and ``docs/conventions.md``);
    ``False`` when an antiderivative is found; ``None`` when the question
    is not settled (orders of the reductions not computed, the
    logarithmic part of a parametric integrand, fields of residues too
    large) or ``f`` is not such a function.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.trager import is_nonelementary_algebraic
    >>> x = symbols('x')
    >>> is_nonelementary_algebraic(1/sqrt(x**3 + 1), x)
    True
    >>> is_nonelementary_algebraic(x/sqrt(x**4 + 1), x)
    False
    >>> is_nonelementary_algebraic(x/sqrt(x**3 + 1), x)
    True
    >>> is_nonelementary_algebraic((2*x**2 + 1)/((x**2 + 1)*sqrt(x**4 + x**2 + 1)), x)
    True

    The divisor of the residues ``+-1/sqrt(2)`` of ``1/((x - 1)*sqrt(x**3 +
    1))`` is not torsion (its reductions modulo primes of ``QQ(sqrt(2))``
    have different orders):

    >>> is_nonelementary_algebraic(1/((x - 1)*sqrt(x**3 + 1)), x)
    True

    On ``y**3 == x**3 + x + 1`` the residue divisor of ``1/(x*y)`` is not
    torsion:

    >>> from sympy_extras.core import Rational
    >>> is_nonelementary_algebraic(1/(x*(x**3 + x + 1)**Rational(1, 3)), x)
    True

    A binomial differential ``x**m*(a + b*x**n)**p`` with rational
    exponents, nonzero numbers ``a``, ``b`` and no parameter (up to a
    locally constant factor, :func:`.algebraic.binomial_exponents`) is
    settled both ways by Chebyshev's criterion
    (:func:`.algebraic.chebyshev_elementary`), of any genus and any root:

    >>> is_nonelementary_algebraic(sqrt(x**7/(1 - 5*x**2)), x)
    True
    >>> from sympy_extras.functions import cbrt
    >>> is_nonelementary_algebraic(sqrt(x)/(1 + cbrt(x)), x)
    False
    """
    return _is_nonelementary_algebraic(to_expr(f), x, _curve_reduce)


def _is_nonelementary_algebraic(f_: Expr, x: Symbol, curve: CurveReducer) -> Optional[bool]:
    from .algebraic import binomial_exponents, chebyshev_elementary
    from .curves import is_nonelementary_on_curve
    binomial = binomial_exponents(f_, x)
    if binomial is not None and not [s for s in _symbols(f_) if s != x]:
        # (a parameter in a constant factor could vanish)
        return not chebyshev_elementary(binomial)
    result = attempt(lambda: _integrate(f_, x, True), settings.timeout, native=True)
    if result is None:
        # one root of index n >= 3: the verdict of the components
        index_n = attempt(lambda: _index_n_integral(f_, x), settings.timeout, native=True)
        if index_n is not None and index_n.nonelementary is not None:
            return index_n.nonelementary
        verdict = attempt(lambda: is_nonelementary_on_curve(f_, x), settings.timeout, native=True)
        return None if verdict is None else verdict
    if result.nonelementary is False:
        # the antiderivative is kept only when it checks
        return False if _trager_antiderivative(f_, x, curve) is not None else None
    if result.nonelementary is None and [s for s in _symbols(f_) if s != x]:
        # with parameters: the verdict on the general curve, whose
        # logarithmic part is computed over the field of the residues
        return attempt(lambda: is_nonelementary_on_curve(f_, x), settings.timeout, native=True)
    return result.nonelementary
