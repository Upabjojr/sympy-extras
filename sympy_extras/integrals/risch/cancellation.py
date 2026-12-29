"""
The cancellation cases of the polynomial (parametric) Risch differential
equation which Bronstein's book leaves out.

The polynomial Risch differential equation ``Dq + b*q == c``, or its
parametric form ``Dq + b*q == Sum(ci*qi)`` with constant ``ci``, has to be
solved in ``k[t]`` with ``deg(q) <= n``. Sections 6.6 and 7.1 of Bronstein's
book (Symbolic Integration I, 2nd edition, Springer 2005) give the
cancellation cases (the leading coefficients of ``Dq`` and ``b*q`` may cancel)
for a primitive, hyperexponential or hypertangent ``t`` only, the last one
with ``sqrt(-1)`` not in ``k``. This module adds:

* **Projection at a constant special point.** If ``alpha`` is a constant with
  ``Dt == 0`` at ``t == alpha``, then ``p == t - alpha`` is a special
  polynomial (``p | Dp``, Definition 3.4.2) and ``D`` commutes with the
  evaluation at ``alpha``: ``D(q(alpha)) == (Dq)(alpha)``. The value
  ``q(alpha)`` of a solution solves the (parametric) Risch differential
  equation ``Dw + b(alpha)*w == Sum(ci*qi(alpha))`` over ``k``, and
  ``h == (q - q(alpha))/p`` solves ``Dh + (b + Dp/p)*h == ...`` with the
  degree bound ``n - 1``. Solving the projected equations parametrically keeps
  every solution, so the recursion is a decision procedure for any ``b``
  and ``n``: :func:`prde_cancel_special`, with its non parametric form
  :func:`cancel_special`. This is the method of ``PolyRischDECancelTan``
  (Section 6.6, where ``p == t**2 + 1`` and the projection is the evaluation
  at ``sqrt(-1)``) for a special polynomial of degree one; it solves the
  hypertangent case with ``sqrt(-1)`` in ``k`` (``alpha == sqrt(-1)``, where
  ``PolyRischDECancelTan``'s coupled system does not apply) and the nonlinear
  monomials whose derivative has a rational root (``Dt == t**2 - 1``, the
  hyperbolic tangent).
* **A root outside the field.** A root ``alpha`` of an irreducible quadratic
  factor of ``Dt`` over ``QQ`` (``Dt == t**2 + 2``, ``t**2 - 2``,
  ``x*(t**2 + t + 1)``) is a constant of ``k(alpha)``; the equation is solved
  there, and the solutions in ``k`` are recovered by the conjugation
  ``alpha -> alpha'``, which fixes ``k`` and the data
  (:func:`prde_cancel_conjugate`, as ``param_coupled_DE_system`` splits real
  and imaginary parts for ``alpha == sqrt(-1)``). :func:`special_points`
  lists the points, :func:`prde_cancel_at` and :func:`cancel_at` choose.
* **General linear monomials.** For ``Dt == a*t + b0`` (``a, b0`` in ``k``, the
  ``other_linear`` case) and ``b`` in ``k``, the coefficient of ``t**i`` of a
  solution solves a Risch differential equation over ``k`` with ``b + i*a``,
  the right hand side corrected by the coefficients above: the parametric
  descent of :func:`prde_cancel_liouvillian` (Section 7.1) applies with
  ``eta == a``; :func:`cancel_linear` is its non parametric form, with
  :func:`linear_cancel_bound` the degree bound when none is given.

A non parametric equation is solved through its parametric form with one
right hand side ``c``: a solution is a vector of the nullspace of the
constraint matrix whose first entry (the coefficient of ``c``) is ``1``. This
costs a parametric solve where Bronstein's algorithms solve one equation
per degree, but it needs no uniqueness of the solutions of the projected
equations: a particular solution of ``Dw + b(alpha)*w == c(alpha)`` need not
lift to a solution in ``k[t]`` when the projected equation has homogeneous
solutions, while the parametric form keeps all of them.

* **A linear differential equation over C(x).** For a nonlinear monomial
  over ``k == C(x)`` without such a root (a Riccati monomial ``Dt == t**2 +
  x``, an irreducible cubic ``Dt == t**3 - 2``, a root depending on a
  parameter ``Dt == t**2 - a``) the coefficients of ``q`` below the leading
  one ``y`` are linear differential expressions in ``y``, and the low
  coefficients of the equation are linear differential equations for
  ``y`` over ``C(x)``, whose rational solutions are computed by Abramov's
  algorithm (:func:`prde_cancel_ode`, :mod:`~.ratsols`).

What is still missing: a nonlinear monomial over a field other than
``C(x)`` without a constant root of ``Dt`` of degree at most 2 over ``QQ``.
There the linear differential equation has coefficients in ``k`` and its
solutions in ``k`` are not computed (:func:`prde_cancel_nonlinear` raises
``NotImplementedError``); Bronstein gives no algorithm (Section 6.6 treats
the hypertangent case only).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.cancellation import cancel_special, constant_roots
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> x, t = symbols('x t')
>>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t**2 - 1, t)])
>>> constant_roots(DE)
[-1, 1]
>>> # Dq - 2*t*q == x*(t**2 - 1) - 2*t: the cancellation case at n == 2 (t == -tanh(x)),
>>> # solved by x**2*(t**2 - 1)/2 + t**2 + C*(t**2 - 1), as D(t**2 - 1) == 2*t*(t**2 - 1)
>>> P = lambda e: TowerPoly.from_expr(e, t)
>>> cancel_special(P(-2*t), P(x*(t**2 - 1) - 2*t), 2, DE, constant_roots(DE)[0])
TowerPoly(t**2*x**2/2 - x**2/2 + 1, t)
"""
from __future__ import annotations

from fractions import Fraction
from typing import Optional

from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import I, ImaginaryUnit, Integer, Rational
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.domains import ZZ
from sympy_extras.polys.euclidtools import dup_gcd
from sympy_extras.polys.factortools import dup_zz_factor
from sympy_extras.polys.rings import Monomial
from .polymatrix import FieldMatrix
from .prde import _all_coefficients_above, param_rischDE, prde_cancel_liouvillian
from .rde import Degree, is_oo, rischDE
from .risch import DecrementLevel, DifferentialExtension, NonElementaryIntegralException, derivation, frac_in
from .tower import RationalFunction, TowerPoly

__all__ = ['field_has_i', 'constant_roots', 'special_points', 'prde_cancel_special', 'cancel_special',
           'prde_cancel_conjugate', 'prde_cancel_at', 'cancel_at', 'prde_cancel_tan_projected',
           'cancel_tan_projected', 'linear_cancel_bound', 'cancel_linear', 'particular_solution',
           'prde_cancel_ode', 'prde_cancel_nonlinear', 'cancel_nonlinear']

_I = RationalFunction.from_expr(I)
_ONE = RationalFunction.from_int(1)
_ZERO = RationalFunction.from_int(0)

#: a constant root of Dt and, when it is not in the field, the algebraic
#: generator (``I`` or ``sqrt(p)``) whose conjugation fixes the field and
#: moves the root
SpecialPoint = tuple[RationalFunction, Optional[Expr]]


def _in_t(p: TowerPoly, DE: DifferentialExtension) -> TowerPoly:
    return p if p.gen == DE.t else p.as_poly_strict(DE.t)


def _el(f: tuple[TowerPoly, TowerPoly]) -> RationalFunction:
    return f[0].as_element()/f[1].as_element()


def field_has_i(DE: DifferentialExtension, *polys: TowerPoly) -> bool:
    """
    Whether ``sqrt(-1)`` is in the field: whether ``I`` appears in ``polys``
    (the data of an equation) or in the derivations of the tower at or below
    the current level.

    When it does not, the constants may be taken real and ``sqrt(-1)`` is not
    in the field, as Bronstein's hypertangent algorithms require.

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.cancellation import field_has_i
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t**2 + 1, t)])
    >>> field_has_i(DE), field_has_i(DE, TowerPoly.from_expr(I*t, t))
    (False, True)
    """
    top = len(DE.T) + DE.level
    return any(p.has(I) for p in polys) or any(d.has(I) for d in DE.D[:top + 1])


def _algebraic_generators(DE: DifferentialExtension, *polys: TowerPoly) -> set[Expr]:
    """The algebraic constants (``I``, ``sqrt(p)`` for primes ``p``) among the
    generators of ``polys`` and of the derivations of the tower at or below
    the current level: they generate the algebraic constants of the field."""
    top = len(DE.T) + DE.level
    found: set[Expr] = set()
    for p in list(polys) + list(DE.D[:top + 1]):
        for g in p.as_element().gens:
            if isinstance(g, ImaginaryUnit) or (isinstance(g, Pow) and isinstance(g.base, Integer)
                                                and g.exp == Rational(1, 2)):
                found.add(g)
    return found


def _constant_part(d: TowerPoly) -> list[int]:
    """The primitive polynomial over ``ZZ`` (dense, in the generator of
    ``d``) whose roots are the roots of ``d`` for every value of the other
    generators: the gcd of the polynomials in the generator multiplying
    each monomial of the others (``[1]`` when there is none)."""
    a = d.as_element()
    gen = d.gen
    if not a or gen not in a.gens:
        return [1]
    i = a.gens.index(gen)
    components: dict[Monomial, dict[int, int]] = {}
    for m, c in a.numer.terms.items():
        key = tuple(e for j, e in enumerate(m) if j != i)
        components.setdefault(key, {})[m[i]] = c
    g: list[int] = []
    for terms in components.values():
        top = max(terms)
        dense = [terms.get(k, 0) for k in range(top, -1, -1)]
        g = dense if not g else dup_gcd(g, dense, ZZ)
        if len(g) <= 1:
            return [1]
    return g


def special_points(DE: DifferentialExtension, *polys: TowerPoly) -> list[SpecialPoint]:
    """
    The constant roots ``alpha`` of ``Dt`` (roots for every value of the
    parameters of its coefficients) which :func:`prde_cancel_at` can project
    at: the rational ones in increasing order, then the roots of the
    irreducible quadratic factors over ``QQ``, each with ``None`` when it is
    in the field and otherwise with an algebraic generator ``g`` (``I`` or
    ``sqrt(p)``) of ``sqrt(discriminant)`` which is not in the field
    (``polys`` are the data of the equation; see :func:`field_has_i`).

    ``t - alpha`` is a special polynomial: ``D(t - alpha) == Dt`` is a
    multiple of it.

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.cancellation import special_points
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr((t - 3)*(t**2 - 2)*x, t)])
    >>> special_points(DE)
    [(3, None), (-sqrt(2), sqrt(2)), (sqrt(2), sqrt(2))]
    """
    d = _in_t(DE.d, DE)
    g = _constant_part(d)
    if len(g) <= 1:
        return []
    present = _algebraic_generators(DE, *polys)
    rational: list[Fraction] = []
    points: list[SpecialPoint] = []
    _, factors = dup_zz_factor(g, ZZ)
    for f, _k in factors:
        if len(f) == 2:
            rational.append(Fraction(-f[1], f[0]))
        elif len(f) == 3:
            a, b, c = f
            root = RationalFunction.from_expr(Pow(Integer(b*b - 4*a*c), Rational(1, 2)))
            missing = [h for h in root.gens if h not in present]
            for sign in (-1, 1):
                theta = (RationalFunction.from_int(-b) + root*sign)/(2*a)
                points.append((theta, missing[0] if missing else None))
    found: list[SpecialPoint] = [(RationalFunction.from_fraction(r), None) for r in sorted(set(rational))]
    # the roots in the field first
    return found + [p for p in points if p[1] is None] + [p for p in points if p[1] is not None]


def constant_roots(DE: DifferentialExtension, *polys: TowerPoly) -> list[RationalFunction]:
    """
    The constants ``alpha`` of the field with ``Dt == 0`` at ``t == alpha``
    which :func:`prde_cancel_special` can project at without extending the
    constants: the points of :func:`special_points` in the field (the
    rational roots of ``Dt`` in increasing order, then the roots of its
    quadratic factors whose square roots are in the field).

    >>> from sympy_extras.core import symbols, I
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.cancellation import constant_roots
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(x*(t**2 + 1), t)])
    >>> constant_roots(DE), constant_roots(DE, TowerPoly.from_expr(I, t))
    ([], [-I, I])
    """
    return [alpha for alpha, g in special_points(DE, *polys) if g is None]


def prde_cancel_special(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension,
                        alpha: RationalFunction) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    Parametric polynomial Risch differential equation by projection at a
    constant special point.

    Explanation
    ===========

    Given a derivation D on k[t], an integer ``n``, ``b`` and ``Q == [q1, ...,
    qm]`` in k[t], and an element ``alpha`` of k with ``D(alpha) == Dt`` at
    ``t == alpha`` (a constant root of ``Dt``, see :func:`constant_roots`, or
    any other solution in k of the differential equation of ``t``, such as
    the rational solutions of a Riccati equation:
    :func:`~.specials.riccati_special_primes`), return ``H == [h1, ...,
    hr]`` in k[t] and a matrix ``A`` with ``m + r`` columns and constant
    entries such that ``Dq + b*q == Sum(ci*qi)`` has a solution ``q`` in
    k[t] with ``deg(q) <= n`` and ``c1, ..., cm`` in Const(k) if and only if
    ``q == Sum(dj*hj)`` with ``d1, ..., dr`` in Const(k) and ``(c1, ..., cm,
    d1, ..., dr)`` a solution of ``A*x == 0``.

    ``p == t - alpha`` divides ``Dp == Dt - D(alpha)`` (``p`` is special),
    and for ``q`` in k[t] the value ``w == q(alpha)`` in k has ``Dw ==
    (Dq)(alpha)``: writing ``Dq == q^D + q'*Dt`` (``q^D`` the derivation of
    the coefficients), ``Dw == q^D(alpha) + q'(alpha)*D(alpha)`` and
    ``D(alpha) == Dt(alpha)``. So ``w`` solves ``Dw + b(alpha)*w ==
    Sum(ci*qi(alpha))``: the
    parametric Risch differential equation over k gives ``w == Sum(dj*wj)``
    under constraints on ``(c, d)``. Then ``h == (q - w)/p`` is in k[t] with
    ``deg(h) <= n - 1`` and ``Dh + (b + Dp/p)*h`` is ``Sum(ci*(qi quo p)) -
    Sum(dj*((D(wj) + b*wj) quo p))``: the remainders by ``p`` add up to the
    projected equation, which the constraints make zero. The recursion ends
    at ``n < 0``, where ``Sum(ci*qi) == 0`` is required. No condition on
    ``b`` is needed; this is used in the cancellation cases (``deg(b) ==
    deg(Dt) - 1`` and ``n == -lc(b)/lc(Dt)``), which Bronstein solves for a
    hypertangent ``t`` with ``sqrt(-1)`` not in k only (Section 6.6, by the
    projection at ``sqrt(-1)`` through a coupled system).
    """
    if is_oo(n):
        raise ValueError("n must be a finite integer in prde_cancel_special().")
    t = DE.t
    b = _in_t(b, DE)
    Q = [_in_t(q, DE) for q in Q]
    m = len(Q)
    if n < 0:
        # only q == 0: Sum(ci*qi) == 0
        A0 = _all_coefficients_above(Q, 0, DE)
        return [], A0 if A0.rows else FieldMatrix.zeros(1, m)

    p = TowerPoly.from_list([RationalFunction.from_int(1), -alpha], t)
    S, remainder = derivation(p, DE).div(p)  # Dp/p
    if not remainder.is_zero:
        raise ValueError("t - (%s) is not a special polynomial in prde_cancel_special()." % alpha)
    divisions = [q.div(p) for q in Q]
    with DecrementLevel(DE):
        ba, bd = frac_in(b.eval(alpha), DE.t)
        G = [frac_in(rem.nth(0), DE.t) for _, rem in divisions]
        W, A = param_rischDE(ba, bd, G, DE)
        values = [_el(w) for w in W]
    R = [TowerPoly.ground(w, t) for w in values]
    Qnew = [quo for quo, _ in divisions] + [-((derivation(r, DE) + b*r).div(p)[0]) for r in R]
    H2, M2 = prde_cancel_special(b + S, Qnew, n - 1, DE, alpha)
    H = R + [p*h for h in H2]
    M = A.row_join(FieldMatrix.zeros(A.rows, len(H2))).col_join(M2)
    return H, M


def particular_solution(H: list[TowerPoly], A: FieldMatrix, DE: DifferentialExtension) -> TowerPoly:
    """
    A solution ``q == Sum(dj*hj)`` of an equation ``Dq + b*q == c`` from the
    answer ``(H, A)`` of its parametric form ``Dq + b*q == c1*c`` (a
    nullspace vector of ``A`` with ``c1 == 1``), or
    ``NonElementaryIntegralException`` when every solution has ``c1 == 0``.
    """
    for v in A.nullspace():
        c1 = v[0, 0]
        if c1.is_zero:
            continue
        q = TowerPoly.zero(DE.t)
        for j, h in enumerate(H):
            dj = v[1 + j, 0]
            if dj:
                q = q + _in_t(h, DE).mul_ground(dj/c1)
        return q
    raise NonElementaryIntegralException("The equation has no polynomial solution of the given degree.")


def cancel_special(b: TowerPoly, c: TowerPoly, n: Degree, DE: DifferentialExtension,
                   alpha: RationalFunction) -> TowerPoly:
    """
    Polynomial Risch differential equation by projection at a constant
    special point.

    Explanation
    ===========

    Given a derivation D on k[t], an integer ``n``, ``b`` and ``c`` in k[t],
    and a constant ``alpha`` of k with ``Dt == 0`` at ``t == alpha``, either
    raise NonElementaryIntegralException, in which case ``Dq + b*q == c`` has
    no solution in k[t] with ``deg(q) <= n``, or return such a solution.
    Solved through :func:`prde_cancel_special` with the one right hand side
    ``c``.
    """
    H, A = prde_cancel_special(b, [c], n, DE, alpha)
    return particular_solution(H, A, DE)


def _generator_element(g: Expr) -> RationalFunction:
    return RationalFunction.from_expr(g)


def prde_cancel_conjugate(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension,
                          alpha: RationalFunction, g: Expr) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    :func:`prde_cancel_special` at a root ``alpha`` of ``Dt`` which is not in
    the field: the constants extended by the algebraic generator ``g`` (``I``
    or ``sqrt(p)``, which is not in the field, and whose conjugation ``g ->
    -g`` moves ``alpha`` to the other root of its quadratic factor).

    Explanation
    ===========

    The computation is over k(alpha), on which the conjugation ``sigma: g
    -> -g`` acts as the automorphism ``alpha -> alpha'`` (the other root)
    with the fixed field k. The data ``b``, ``Q`` are fixed by ``sigma``, so
    ``sigma`` maps the solutions ``(c, q)`` over the extended constants to
    solutions, and those in k are spanned by ``rho(v)`` and
    ``rho(alpha*v)``, ``rho(v) == (v + sigma(v))/2``, for the solutions
    ``v`` given by the nullspace of the extended answer (the splitting of
    ``param_coupled_DE_system`` for ``alpha == I``). The answer is ``H`` the
    ``q`` of these and ``A == [1 | -C]``, ``C`` the matrix of their ``c``:
    ``c == C*d``. (The multiplier is ``alpha``, not ``g``, which need not be
    in k(alpha): ``g == I`` for ``alpha == I*sqrt(2)``.)
    """
    H, A = prde_cancel_special(b, Q, n, DE, alpha)
    m = len(Q)
    minus = -_generator_element(g)

    def rho(e: RationalFunction) -> RationalFunction:
        return (e + e.subs(g, minus))/2

    cs: list[list[RationalFunction]] = []
    qs: list[TowerPoly] = []
    for v in A.nullspace():
        c = [v[i, 0] for i in range(m)]
        q = [v[m + j, 0] for j in range(len(H))]
        for w in (_ONE, alpha):
            cs.append([rho(ci*w) for ci in c])
            total = TowerPoly.zero(DE.t)
            for qj, h in zip(q, H):
                if qj:
                    total = total + _in_t(h, DE).mul_ground(qj*w)
            qs.append(TowerPoly.from_list([rho(e) for e in total.all_coeffs()], DE.t))
    L = len(qs)
    if not L:
        return [], FieldMatrix.eye(m)

    def entry(i: int, j: int) -> RationalFunction:
        if j < m:
            return _ONE if i == j else RationalFunction.from_int(0)
        return -cs[j - m][i]

    return qs, FieldMatrix.from_function(m, m + L, entry)


def prde_cancel_at(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension,
                   point: SpecialPoint) -> tuple[list[TowerPoly], FieldMatrix]:
    """The parametric equation by the projection at a point of
    :func:`special_points`: :func:`prde_cancel_special` at a root in the
    field, :func:`prde_cancel_conjugate` at one outside."""
    alpha, g = point
    if g is None:
        return prde_cancel_special(b, Q, n, DE, alpha)
    return prde_cancel_conjugate(b, Q, n, DE, alpha, g)


def cancel_at(b: TowerPoly, c: TowerPoly, n: Degree, DE: DifferentialExtension, point: SpecialPoint) -> TowerPoly:
    """The equation ``Dq + b*q == c`` (``deg(q) <= n``) by the projection at
    a point of :func:`special_points` (see :func:`prde_cancel_at`), or
    NonElementaryIntegralException when there is no solution."""
    H, A = prde_cancel_at(b, [c], n, DE, point)
    return particular_solution(H, A, DE)


def _tan_b(b0: TowerPoly, n: int, DE: DifferentialExtension) -> TowerPoly:
    """``b0 - n*eta*t`` for a hypertangent ``t`` with ``Dt == eta*(t**2 + 1)``."""
    eta = _in_t(DE.d, DE).exquo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
    return TowerPoly.from_element_strict(_in_t(b0, DE).as_element() - eta*RationalFunction.generator(DE.t)*n,
        DE.t)


def prde_cancel_tan_projected(b0: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                              ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    The parametric tangent cancellation case ``Dq + (b0 - n*eta*t)*q ==
    Sum(ci*qi)`` (``Dt == eta*(t**2 + 1)``, ``b0`` in k, ``deg(q) <= n``) by
    the projection at ``t == sqrt(-1)``, a constant root of ``Dt``
    (:func:`prde_cancel_special`): the answer of
    :func:`~.prde.prde_cancel_tan` when ``sqrt(-1)`` is in k, where its
    coupled system does not apply.
    """
    if is_oo(n):
        raise ValueError("n must be a finite integer in prde_cancel_tan_projected().")
    return prde_cancel_special(_tan_b(b0, n, DE), Q, n, DE, _I)


def cancel_tan_projected(b0: TowerPoly, c: TowerPoly, n: Degree, DE: DifferentialExtension) -> TowerPoly:
    """
    The tangent cancellation case ``Dq + (b0 - n*eta*t)*q == c`` by the
    projection at ``t == sqrt(-1)`` (:func:`cancel_special`): the answer of
    :func:`~.rde.cancel_tan` when ``sqrt(-1)`` is in k.
    """
    if is_oo(n):
        raise ValueError("n must be a finite integer in cancel_tan_projected().")
    return cancel_special(_tan_b(b0, n, DE), c, n, DE, _I)


def linear_cancel_bound(b: TowerPoly, c: TowerPoly, DE: DifferentialExtension) -> Degree:
    """
    A bound on the degree of the solutions in k[t] of ``Dq + b*q == c`` for a
    linear monomial ``Dt == a*t + b0`` (``a != 0``) and ``b`` in k.

    Explanation
    ===========

    ``Dq + b*q`` has degree at most ``deg(q)``. If a solution has degree
    ``N > deg(c) + 1``, its coefficients of ``t**N`` and ``t**(N - 1)`` give
    ``D(qN) == -(b + N*a)*qN`` and ``D(q(N-1)) + (b + (N - 1)*a)*q(N-1) +
    N*b0*qN == 0``, so ``y == q(N-1)/qN`` has ``Dy - a*y == -N*b0``: ``alpha ==
    -y/N`` is in k with ``D(alpha) == a*alpha + b0``, and ``s == t - alpha``
    is hyperexponential (``Ds == a*s``). Without such ``alpha`` (a Risch
    differential equation over k), the bound is ``deg(c) + 1``. With it,
    ``q`` is a polynomial of the same degree in ``s``, and the bound of
    ``RdeBoundDegreeExp`` (Section 6.3 of Bronstein's book) for ``Dq + b*q ==
    c`` over ``k[s]`` applies: ``max(deg(c), m)`` when ``-b == Dz/z + m*a``
    for ``z`` in k* and an integer ``m`` (the parametric logarithmic
    derivative problem), ``deg(c)`` otherwise.
    """
    # Delayed import: prde imports this module's dependencies.
    from .prde import parametric_log_deriv
    t = DE.t
    b, c = _in_t(b, DE), _in_t(c, DE)
    d = _in_t(DE.d, DE)
    if d.degree(t) != 1 or b.degree(t) > 0:
        raise ValueError("linear_cancel_bound() needs Dt linear in t and b in k.")
    dc = c.degree(t) if not c.is_zero else 0
    a, b0 = d.nth(1), d.nth(0)
    with DecrementLevel(DE):
        try:
            rischDE(*frac_in(-a, DE.t), *frac_in(b0, DE.t), DE)
        except NonElementaryIntegralException:
            return dc + 1
        ea, ed = frac_in(a, DE.t)
        A = parametric_log_deriv(*frac_in(-b.nth(0), DE.t), ea, ed, DE)
    if A is not None:
        Qa, m, _ = A
        if Qa == 1:
            return max(dc, m)
    return dc


def cancel_linear(b: TowerPoly, c: TowerPoly, n: Degree, DE: DifferentialExtension) -> TowerPoly:
    """
    Polynomial Risch differential equation, cancellation case, for a
    general linear monomial.

    Explanation
    ===========

    Given a derivation D on k[t] with ``Dt == a*t + b0`` (``a`` and ``b0`` in
    k, ``a != 0``), an integer ``n`` or +oo, ``b`` in k and ``c`` in k[t],
    either raise NonElementaryIntegralException, in which case ``Dq + b*q ==
    c`` has no solution in k[t] with ``deg(q) <= n``, or return such a
    solution. The coefficients of ``t**n, ..., t**0`` of ``q`` solve Risch
    differential equations over k with ``b + i*a``, parametrically
    (:func:`prde_cancel_liouvillian` with the one right hand side ``c``); an
    infinite ``n`` is replaced by :func:`linear_cancel_bound`.
    """
    if c.is_zero:
        return _in_t(c, DE)
    if is_oo(n):
        n = linear_cancel_bound(b, c, DE)
    H, A = prde_cancel_liouvillian(b, [c], n, DE)
    return particular_solution(H, A, DE)


#: ``q == Sum(ops[l]*y^(l)) + Sum(c_i*cs[i])``: a coefficient of a solution
#: as an affine expression in the leading coefficient ``y`` and the
#: constants ``c_i`` of a parametric equation
Affine = tuple[list[RationalFunction], list[RationalFunction]]


def _affine_add(a: Affine, b: Affine) -> Affine:
    ops = [(a[0][l] if l < len(a[0]) else _ZERO) + (b[0][l] if l < len(b[0]) else _ZERO)
           for l in range(max(len(a[0]), len(b[0])))]
    return (ops, [u + v for u, v in zip(a[1], b[1])])


def _affine_scale(a: Affine, k: RationalFunction) -> Affine:
    return ([e*k for e in a[0]], [e*k for e in a[1]])


def _affine_derivative(a: Affine, x: Symbol) -> Affine:
    """``D`` of the expression over ``C(x)`` (``Dx == 1``, the ``c_i``
    constants): ``D(a*y^(l)) == a'*y^(l) + a*y^(l + 1)``."""
    ops = [_ZERO]*(len(a[0]) + 1)
    for l, e in enumerate(a[0]):
        if e:
            ops[l] = ops[l] + e.diff(x)
            ops[l + 1] = ops[l + 1] + e
    return (ops, [e.diff(x) for e in a[1]])


def prde_cancel_ode(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                    ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    The parametric cancellation case of a nonlinear monomial over ``C(x)``
    by a linear differential equation for the leading coefficient.

    Explanation
    ===========

    ``t`` is a monomial over ``k == C(x)`` with ``Dt == Sum(d_i*t**i)`` of
    degree ``delta >= 2``, ``b`` in ``k[t]`` has degree ``delta - 1`` and
    ``lc(b) == -n*lc(Dt)``: the leading coefficients of ``Dq`` and ``b*q``
    cancel for ``q`` of degree ``n``. Returns ``(H, A)`` as
    :func:`prde_cancel_special` does, for ``Dq + b*q == Sum(ci*qi)`` with
    ``deg(q) <= n``.

    The coefficient of ``t**e`` of ``Dq + b*q - Sum(ci*qi)`` is ``D(q_e) +
    Sum((j*d_(e - j + 1) + b_(e - j))*q_j) - C_e``, where the lowest index
    ``j == e - delta + 1`` has the coefficient ``(j - n)*d_delta``, nonzero
    for ``j < n``. So the equations of the degrees ``n + delta - 2``, ...,
    ``delta - 1`` give ``q_(n - 1)``, ..., ``q_0`` as linear differential
    expressions in ``y == q_n`` and the ``c_i``; the equations of the
    degrees ``delta - 2``, ..., ``0`` are then linear differential
    equations for ``y`` over ``C(x)`` (the first one of order ``n + 1``),
    and those above ``n + delta - 2`` linear conditions on the ``c_i``.
    Their rational solutions (:func:`~.ratsols.rational_solutions`) are all
    the solutions. This needs no special polynomial (Bronstein's book solves
    the cancellation case of the hypertangent monomials only, Section 6.6;
    for the Riccati monomial ``Dt == x - t**2``, ``t == Ai'(x)/Ai(x)``, the
    equation is that of the symmetric powers of Airy's operator).
    """
    from .ratsols import apply_operator, rational_solutions
    from .specials import is_base_level
    if is_oo(n) or not is_base_level(DE):
        raise ValueError("prde_cancel_ode() needs a finite n and a monomial over C(x)")
    x = DE.T[0]
    t = DE.t
    d = _in_t(DE.d, DE)
    delta = d.degree()
    b = _in_t(b, DE)
    Q = [_in_t(q, DE) for q in Q]
    m = len(Q)
    if delta < 2 or b.degree() != delta - 1 or not (b.LC() + d.LC()*n).is_zero:
        raise ValueError("prde_cancel_ode() needs deg(b) == deg(Dt) - 1 and lc(b) == -n*lc(Dt)")
    zeros = [_ZERO]*m

    def C(e: int) -> Affine:
        return ([], [q.nth(e) for q in Q])

    q: dict[int, Affine] = {n: ([_ONE], list(zeros))}

    def coefficient(e: int, skip: Optional[int]) -> Affine:
        """The coefficient of ``t**e`` without the term of ``q_skip``."""
        total: Affine = _affine_scale(C(e), -_ONE)
        if e <= n:
            total = _affine_add(total, _affine_derivative(q[e], x))
        for j in range(max(0, e - delta + 1), min(n, e + 1) + 1):
            if j == skip:
                continue
            factor = d.nth(e - j + 1)*j + (b.nth(e - j) if e - j <= delta - 1 else _ZERO)
            if factor:
                total = _affine_add(total, _affine_scale(q[j], factor))
        return total

    for e in range(n + delta - 2, delta - 2, -1):
        j0 = e - delta + 1
        rest = coefficient(e, j0)
        q[j0] = _affine_scale(rest, -(d.LC()*(j0 - n)).invert())
    top = max([n + delta - 1] + [qi.degree() for qi in Q if not qi.is_zero])
    equations: list[tuple[list[RationalFunction], list[RationalFunction]]] = []
    for e in list(range(delta - 1)) + list(range(n + delta - 1, top + 1)):
        ops, cs = coefficient(e, None)
        equations.append((ops, [-c for c in cs]))
    basis = rational_solutions(equations, m, x)
    cs_list: list[list[RationalFunction]] = []
    qs: list[TowerPoly] = []
    for c, y in basis:
        coefficients: list[RationalFunction] = []
        for j in range(n, -1, -1):
            ops, parts = q[j]
            value = apply_operator(ops, y, x)
            for ci, part in zip(c, parts):
                if ci and part:
                    value = value + ci*part
            coefficients.append(value)
        cs_list.append(c)
        qs.append(TowerPoly.from_list(coefficients, t))
    if not qs:
        return [], FieldMatrix.eye(m)

    def entry(i: int, j: int) -> RationalFunction:
        if j < m:
            return _ONE if i == j else _ZERO
        return -cs_list[j - m][i]

    return qs, FieldMatrix.from_function(m, m + len(qs), entry)


def prde_cancel_nonlinear(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                          ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    The parametric cancellation case of a nonlinear monomial (``deg(b) ==
    deg(Dt) - 1``, ``n == -lc(b)/lc(Dt)``), as :func:`prde_cancel_special`
    answers it: by the projection at a constant root of ``Dt``
    (:func:`special_points`), over ``C(x)`` by the linear differential
    equation of the leading coefficient (:func:`prde_cancel_ode`).
    ``NotImplementedError`` otherwise (over other fields without a
    constant root of ``Dt``).
    """
    from .specials import is_base_level
    points = special_points(DE, b, *Q)
    if points:
        return prde_cancel_at(b, Q, n, DE, points[0])
    if is_base_level(DE):
        return prde_cancel_ode(b, Q, n, DE)
    raise NotImplementedError("The cancellation case of a nonlinear monomial over a field other than C(x) "
                              "without a constant root of its derivative is not implemented: it asks for the "
                              "solutions in k of linear differential equations.")


def cancel_nonlinear(b: TowerPoly, c: TowerPoly, n: Degree, DE: DifferentialExtension) -> TowerPoly:
    """The non parametric form of :func:`prde_cancel_nonlinear`: a solution
    of ``Dq + b*q == c`` with ``deg(q) <= n``, or
    NonElementaryIntegralException when there is none."""
    H, A = prde_cancel_nonlinear(b, [c], n, DE)
    return particular_solution(H, A, DE)
