r"""
Integration over the monomials which are neither primitive, nor
hyperexponential, nor hypertangent: linear monomials ``Dt == eta*t + beta``
(``beta != 0``) and nonlinear ones (``deg(Dt) >= 2``) other than the
hypertangents, such as the Riccati monomials ``Dt == t**2 + x`` (``t ==
Ai'(x)/Ai(x)`` up to sign) or ``Dt == t**3 - 2``.

Explanation
===========

:func:`integrate_other_monomial` follows the integration algorithm of
Bronstein's book, Chapter 5, for a general monomial (its Sections 5.3 to 5.6
are written for any monomial, Sections 5.8 to 5.11 specialise the last step):

1. Hermite reduction (Section 5.3) gives ``f == Dg1 + h + r``, ``h`` simple
   with a normal denominator, ``r`` reduced (special denominator and a
   polynomial part).
2. The residue criterion (Section 5.6, Theorem 5.6.1) either proves that
   ``f`` has no elementary integral or gives ``g2`` with ``h - Dg2`` in
   ``k[t]``.
3. At each special irreducible polynomial ``p == t - alpha`` (all of
   ``Sirr``, of degree one and of the first kind:
   :func:`~.specials.degree_one_special_primes`) ``D(b/p**m) == (Db -
   m*(Dp/p)*b)/p**m`` keeps the order of the pole, so the principal part of
   an elementary integral at ``p`` is the unique solution of Risch
   differential equations over ``k`` (``_reduce_at_linear_special_prime``);
   a missing solution proves that the integral is not elementary.
4. What is left is a polynomial ``P``. By Liouville's theorem an elementary
   integral of ``P`` over ``k(t)`` is ``v + Sum(c_i*log(p_i)) + (logarithms
   of elements of k)`` with ``v`` in ``k[t]`` (a pole of ``v`` at a normal
   prime gives ``Dv`` a pole of order 2 at least, at a special one a pole of
   the same order) and ``p_i`` in ``Sirr`` (a normal factor of an argument
   of a logarithm gives a simple pole). For a nonlinear ``t``, polynomial
   reduction (Section 5.4) writes ``P == Dq1 + q2`` with ``deg(q2) <
   deg(Dt)``; ``deg(Dv) == deg(v) + deg(Dt) - 1`` for ``v`` of positive
   degree, so ``v`` is in ``k`` and ``q2 - Sum(c_i*Dp_i/p_i)`` must be in
   ``k``: a linear system over the constants for the ``c_i``. For a linear
   ``t`` the coefficients of ``v`` solve Risch differential equations over
   ``k``, from the highest degree down (in ``s == t - alpha``, a
   hyperexponential monomial, when ``Sirr == {t - alpha}``); without a
   special polynomial ``deg(v) <= deg(P) + 1`` (``deg(Dv) >= deg(v) -
   1``, the top coefficient of degree ``deg(P) + 1`` a solution of the
   homogeneous equation: ``t == x*log(x)``, ``Dt == t/x + 1``, ``D(t**2/x**2)
   == 2*t/x**2``).
5. The remaining element ``w`` of ``k`` is returned to be integrated over
   ``k``: ``f`` has an elementary integral over ``k(t)`` if and only if
   ``w + Sum(e_j*eps_j)`` has one over ``k`` for some constants ``e_j``,
   where the ``eps_j`` in ``k`` are the free directions of step 4 (the
   combinations of the ``Dp_i/p_i`` in ``k``, and the derivatives of the
   polynomials ``z`` of positive degree with ``Dz`` in ``k``). Over ``k ==
   C(x)`` every element has an elementary integral and ``w`` is returned
   as it is; over other fields the ``e_j`` are found, or proved not to
   exist, by the parametric elementary integration over ``k``
   (:func:`~.parametric.elementary_space`, ``NotImplementedError`` for the
   fields it does not handle), and ``w + Sum(e_j*eps_j)`` is returned.

The special polynomials must be known: ``NotImplementedError`` (from
:func:`~.specials.degree_one_special_primes`) for a monomial whose special
polynomials are not computed, or one of the second kind. They are: the
special polynomials of degree one; those with constant coefficients of
``Dt == eta*P(t)``; for a Riccati monomial over ``QQ(x)``, those of the
complete Kovacic cases 1 and 2 (:mod:`.riccati`), with a polynomial of
degree 2 irreducible over ``Qbar(x)``, and over Liouvillian towers when the
coefficients of ``Dt`` are in ``QQ(x)``; for ``deg(Dt) >= 3`` over
``QQ(x)``, none when the residues and the divisors at infinity prove it
(``Dt == t**3 + x``, ``t**3 + x*t + 1``:
:func:`~.specials.no_algebraic_solution_orbits`).

The caller (:func:`~.risch.risch_integrate_separate`) integrates an
integrand of ``k`` over ``k(t)`` too, for the free directions of step 5,
unless ``k`` is ``C(x)``.

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Chapter 5.
"""
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import mul
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions.elementary.exponential import log
from .polymatrix import FieldMatrix
from .risch import (DecrementLevel, DifferentialExtension, NonElementaryIntegral, Substitutions, _back,
                    _derivative_of_fraction, _fraction_expr, _quotient, _reduce_at_linear_special_prime,
                    _residue_derivation_element, _subs, frac_in, hermite_reduce, polynomial_reduce, residue_reduce,
                    residue_reduce_to_basic, unique_dummy)
from .specials import SpecialPrime, constant_coefficient_specials, degree_one_special_primes, is_base_level
from .tower import RationalFunction, TowerPoly

__all__ = ['integrate_other_monomial']

_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)


def _in_t(p: TowerPoly, DE: DifferentialExtension) -> TowerPoly:
    return p if p.gen == DE.t else p.as_poly_strict(DE.t)


def _is_derivative_in_k(e: RationalFunction, DE: DifferentialExtension) -> bool:
    """Whether ``e`` (in ``k``) is ``Du`` for some ``u`` in ``k``."""
    from .prde import is_deriv_in_field
    if e.is_zero:
        return True
    with DecrementLevel(DE):
        ea, ed = frac_in(e, DE.t, cancel=True)
        return is_deriv_in_field(ea, ed, DE) is not None


def integrate_other_monomial(a: TowerPoly, d: TowerPoly, DE: DifferentialExtension,
                             z: Optional[Symbol] = None) -> tuple[Expr, Expr, bool]:
    """
    Integration over a linear monomial (``Dt == eta*t + beta``, ``beta !=
    0``, not hyperexponential) or a nonlinear one other than a hypertangent.

    Explanation
    ===========

    Given a monomial ``t`` over ``k`` of one of these kinds and ``f == a/d``
    in ``k(t)``, return ``g`` elementary over ``k(t)``, ``i`` and ``b`` such
    that ``i == f - Dg`` is in ``k`` and ``f`` has an elementary integral
    over ``k(t)`` if and only if ``i`` has one over ``k`` when ``b`` is
    True, and ``i`` is a :class:`NonElementaryIntegral` of ``f - Dg``,
    proven not elementary over ``k(t)``, when ``b`` is False (the protocol
    of :func:`~.risch.integrate_hypertangent`). See the module docstring
    for the algorithm and the proofs.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.nonlinear import integrate_other_monomial
    >>> x, t = symbols('x t')
    >>> P = lambda e: TowerPoly.from_expr(e, t)

    ``t == Ai'(x)/Ai(x)``, ``Dt == x - t**2``: ``x - t**2 + 2*t == Dt +
    2*t``, and ``2*t`` has no elementary integral over ``Q(x, t)`` (``t``
    has no special polynomial and is not in ``k``; its integral is
    ``2*log(Ai(x))``):

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(x - t**2)])
    >>> integrate_other_monomial(P(x - t**2 + 2*t), P(1), DE)
    (t, Integral(2*t, x), False)

    ``t == tanh(x)``, ``Dt == 1 - t**2``: ``t == D(-log(t - 1)) - 1``, and
    ``-1`` is left to integrate over ``Q(x)``:

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), P(1 - t**2)])
    >>> integrate_other_monomial(P(t), P(1), DE)
    (-log(t - 1), -1, True)
    """
    z = z or unique_dummy("z")
    s = DE.backsubstitutions()
    a, d = _in_t(a, DE), _in_t(d, DE)
    a, d = a.cancel(d, include=True)
    f = _quotient(a, d)

    g1, h, r = hermite_reduce(a, d, DE)
    g2, ok = residue_reduce(h[0], h[1], DE, z=z)
    ans: Expr = add(_subs(_fraction_expr(g1[0], g1[1]), s), residue_reduce_to_basic(g2, DE, z))
    if not ok:
        # Theorem 5.6.1 of Bronstein's book: no elementary integral
        rest = f - _derivative_of_fraction(g1[0], g1[1], DE) - _residue_derivation_element(g2, DE, z)
        return (ans, NonElementaryIntegral(_back(rest, s), DE.x), False)

    # step 3: the special part, prime by prime
    pe = _quotient(h[0], h[1]) - _residue_derivation_element(g2, DE, z) + _quotient(r[0], r[1])
    ra, rd = frac_in(pe, DE.t, cancel=True)
    primes, others, quadratics = _special_polynomials(DE, ra, rd)
    for other in others + quadratics:
        reduced_other = _reduce_at_other_special(ra, rd, other, DE)
        if reduced_other is None:
            # as at the primes of degree one: the principal part is unique
            return (ans, NonElementaryIntegral(_back(_quotient(ra, rd), s), DE.x), False)
        ra, rd, w = reduced_other
        ans = add(ans, _back(w, s))
    for prime in primes:
        reduced = _reduce_at_linear_special_prime(ra, rd, prime.alpha, DE)
        if reduced is None:
            # the principal part at a special prime of the first kind is
            # that of the derivative of the rational part (module docstring)
            return (ans, NonElementaryIntegral(_back(_quotient(ra, rd), s), DE.x), False)
        ra, rd, w = reduced
        ans = add(ans, _back(w, s))
    poly, remainder = ra.div(rd)
    if not remainder.is_zero:
        raise ValueError("%s/%s has poles at primes other than the special ones of %s" % (ra, rd, DE.t))
    if DE.d.degree() >= 2:
        return _nonlinear_polynomial(poly, primes, others, quadratics, ans, DE, s)
    return _linear_polynomial(poly, primes, ans, DE, s)


def _special_polynomials(DE: DifferentialExtension, ra: TowerPoly, rd: TowerPoly
                         ) -> tuple[list[SpecialPrime], list[TowerPoly], list[TowerPoly]]:
    """
    The special irreducible polynomials of ``DE.t``, all of the first
    kind, as ``(primes, others, quadratics)``: those of degree one
    (:func:`~.specials.degree_one_special_primes`), those of higher degree
    with constant coefficients of ``Dt == eta*P(t)`` over ``C(x)``
    (:func:`~.specials.constant_coefficient_specials`, whose roots are
    constants), and the special polynomial of degree 2 of a Riccati monomial
    over ``QQ(x)`` whose roots are of degree 2 over ``Qbar(x)``
    (:func:`~.riccati.riccati_specials`, first kind: over the field of its
    roots ``theta1``, ``theta2`` the quotient ``(t - theta1)/(t -
    theta2)`` is a hyperexponential monomial). For a monomial with ``deg(Dt)
    >= 3`` whose special polynomials are not known otherwise, ``Sirr`` is
    empty when the count of the residues of
    :func:`~.specials.no_algebraic_solution_orbits` proves it.
    ``NotImplementedError`` when they are not known.
    """
    from .specials import no_algebraic_solution_orbits
    delta = DE.d.degree()
    found = constant_coefficient_specials(DE) if delta >= 2 else None
    if found is not None:
        primes, others = found
        return (primes, others, [])
    if delta > 2:
        if no_algebraic_solution_orbits(DE):
            return ([], [], [])
        raise NotImplementedError("The special polynomials of the nonlinear monomial %s with Dt == %s are "
                                  "not known." % (DE.t, DE.d.as_expr()))
    try:
        return (degree_one_special_primes(DE, ra, rd), [], [])
    except NotImplementedError:
        if delta != 2 or not is_base_level(DE):
            raise
        from .riccati import riccati_specials
        specials = riccati_specials(DE)
        if specials.quadratic is None:
            raise
        return ([], [], [specials.quadratic])


def _residue_rde(c: TowerPoly, r: TowerPoly, p: TowerPoly, DE: DifferentialExtension) -> Optional[TowerPoly]:
    """
    The solution ``b`` (a polynomial of degree less than ``deg(p)``) of
    ``D(b) - r*b == c`` in the residue field ``K == C(x)[t]/(p)`` of a
    special irreducible ``p`` over ``C(x)``, or ``None`` when there is none;
    the solution is assumed unique (``p`` of the first kind and ``r ==
    m*(Dp/p)``, ``m != 0``).

    ``D`` acts on ``K`` (``p`` divides ``Dp``): ``D(Sum(beta_l*t**l)) ==
    Sum(beta_l'*t**l) + Sum(beta_l*(l*t**(l - 1)*Dt mod p))``, the second
    sum 0 when ``p`` has constant coefficients (``Dt`` is then 0 modulo
    ``p``). So the coefficients ``beta`` of ``b`` solve ``beta' == A*beta +
    gamma``, ``A`` the matrix of the multiplication by ``r`` less that of
    ``t**l -> l*t**(l - 1)*Dt mod p`` in the basis ``1, t, ...,
    t**(deg(p) - 1)``. With the rows ``R_0 == e_0``, ``R_(i + 1) == R_i' +
    R_i*A`` (``beta_0^(i) == R_i*beta + g_i``), ``R_m == Sum(lam_i*R_i)``
    gives the scalar equation ``beta_0^(m) - Sum(lam_i*beta_0^(i)) == g_m -
    Sum(lam_i*g_i)``, equivalent to the system when the ``R_i`` (``i <
    m``) are independent; its rational solutions
    (:func:`~.ratsols.rational_solutions`) give ``beta_0``, and ``beta`` is
    ``W**-1*(beta_0^(i) - g_i)``. ``NotImplementedError`` when the ``R_i``
    are dependent.
    """
    from .ratsols import rational_solutions
    from .risch import derivation
    x = DE.T[0]
    t = DE.t
    m = p.degree()
    dt = _in_t(DE.d, DE).rem(p)
    images = [(r*TowerPoly.monomial(t, l) - (TowerPoly.monomial(t, l - 1, l)*dt if l else TowerPoly.zero(t))).rem(p)
              for l in range(m)]
    A = [[images[l].nth(j) for l in range(m)] for j in range(m)]
    gamma = [c.nth(j) for j in range(m)]
    rows: list[list[RationalFunction]] = [[_ONE if l == 0 else _ZERO for l in range(m)]]
    shifts: list[RationalFunction] = [_ZERO]
    for i in range(m):
        R, g = rows[-1], shifts[-1]
        rows.append([R[l].diff(x) + sum((R[j]*A[j][l] for j in range(m)), _ZERO) for l in range(m)])
        shifts.append(g.diff(x) + sum((R[j]*gamma[j] for j in range(m)), _ZERO))
    # lam with R_m == Sum(lam_i*R_i): the system W^T*lam == R_m
    W = FieldMatrix.from_rows(rows[:m], m)
    augmented = W.transpose().row_join(FieldMatrix.column(rows[m]))
    reduced, pivots = augmented.rref()
    if len(pivots) < m or m in pivots:
        raise NotImplementedError("_residue_rde(): the first coefficient is not a cyclic vector")
    lam = [reduced[i, m] for i in range(m)]
    ops = [-lam[i] for i in range(m)] + [_ONE]
    rhs = shifts[m] - sum((lam[i]*shifts[i] for i in range(m)), _ZERO)
    for cs, y in rational_solutions([(ops, [rhs])], 1, x):
        if cs[0].is_zero:
            continue
        beta0 = y/cs[0]
        derivatives = [beta0]
        for _ in range(m - 1):
            derivatives.append(derivatives[-1].diff(x))
        system = W.row_join(FieldMatrix.column([derivatives[i] - shifts[i] for i in range(m)]))
        solved, _ = system.rref()
        beta = [solved[i, m] for i in range(m)]
        b = TowerPoly.from_list(list(reversed(beta)), t)
        if not (derivation(b, DE) - r*b - c).rem(p).is_zero:
            raise RuntimeError("_residue_rde(): the solution of the scalar equation does not solve the system")
        return b
    return None


def _reduce_at_other_special(ra: TowerPoly, rd: TowerPoly, p: TowerPoly, DE: DifferentialExtension
                             ) -> Optional[tuple[TowerPoly, TowerPoly, RationalFunction]]:
    """
    ``(qa, qd, w)`` with ``ra/rd - Dw == qa/qd`` without a pole at the
    special irreducible ``p`` of degree 2 or more with constant
    coefficients, ``w`` a sum of terms ``b/p**M`` (``deg(b) < deg(p)``), or
    ``None`` when there is none: ``D(b/p**M) == (Db - M*(Dp/p)*b)/p**M``,
    so the coefficient of ``p**-M`` at the highest order ``M`` solves the
    equation of :func:`_residue_rde` in the residue field, whose
    homogeneous equation has only 0 (``p`` of the first kind, see
    :func:`~.specials.constant_coefficient_specials`): the principal part
    of an integral at ``p`` is unique.
    """
    from .risch import derivation
    s = derivation(p, DE).exquo(p)
    ra, rd = ra.cancel(rd, include=True)
    w = _ZERO
    while True:
        M = 0
        rest = rd
        while rest.degree() > 0:
            q, r = rest.div(p)
            if not r.is_zero:
                break
            rest, M = q, M + 1
        if M == 0:
            return (ra, rd, w)
        c = (ra*rest.invert(p)).rem(p)
        b = _residue_rde(c, s.mul_ground(M), p, DE)
        if b is None:
            return None
        bd = p**M
        w = w + _quotient(b, bd)
        dba = bd*derivation(b, DE) - b*derivation(bd, DE)
        dbd = bd**2
        ra, rd = (ra*dbd - dba*rd).cancel(rd*dbd, include=True)


def _nonlinear_polynomial(p: TowerPoly, primes: list[SpecialPrime], others: list[TowerPoly],
                          quadratics: list[TowerPoly], ans: Expr, DE: DifferentialExtension, s: Substitutions
                          ) -> tuple[Expr, Expr, bool]:
    """Step 4 of the module docstring for a nonlinear ``t``. ``others``
    are the special irreducible polynomials of degree 3 or more of a
    monomial ``Dt == eta*P(t)`` (``P`` with constant coefficients, see
    :func:`~.specials.constant_coefficient_specials`): the logarithms of
    the factors ``t - r`` of such a ``p`` over the algebraic closure have
    the derivatives ``eta*P/(t - r)``, which span ``(Dt/p)*C[t]`` of
    degree less than ``deg(p)`` over the closure (Lagrange's
    interpolation), and over ``C`` itself for a right hand side over
    ``k``; the combination ``(Dt/p)*R(t)`` is the derivative of the
    integral of ``R(t)/p(t)`` in ``t`` (``D(F(t)) == F'(t)*Dt``), whose
    logarithms are those of the factors. ``quadratics`` are special
    polynomials irreducible over ``Cbar(x)`` (:func:`_special_polynomials`):
    one logarithm each.

    Over a field ``k`` other than ``C(x)`` the combinations of the
    logarithms whose derivatives lie in ``k`` (the free directions
    ``eps_j``) leave a choice: ``f`` has an elementary integral iff ``w -
    Sum(e_j*eps_j)`` has one over ``k`` for some constants ``e_j``. The
    ``e_j`` are found, or proved not to exist, by the parametric elementary
    integration over ``k`` (:func:`~.parametric.elementary_space`); when
    there are none, ``w`` itself has no elementary integral over ``k``, and
    handing it down gives the right verdict."""
    from .prde import constant_system
    from .rationaltools import ratint
    q1, q2 = polynomial_reduce(p, DE)
    ans = add(ans, _back(q1.as_element(), s))
    delta = DE.d.degree()
    d = _in_t(DE.d, DE)
    t = DE.t
    logs = [prime.dp_over_p for prime in primes]
    for other in others:
        cofactor = d.exquo(other)
        logs.extend(cofactor*TowerPoly.monomial(t, j) for j in range(other.degree()))
    logs.extend(_dlog(q, DE) for q in quadratics)
    n = len(logs)
    # sum(c_i*Dp_i/p_i) - lam*q2 has no term of positive degree
    M = FieldMatrix.from_function(delta - 1, n + 1,
                                  lambda j, i: logs[i].nth(j + 1) if i < n else -q2.nth(j + 1))
    B, _ = constant_system(M, FieldMatrix.zeros(M.rows, 1), DE)
    kernel = B.nullspace()
    particular = next((v for v in kernel if not v[n, 0].is_zero), None)
    if particular is None:
        # no constants c_i make q2 - Sum(c_i*Dp_i/p_i) an element of k
        return (ans, NonElementaryIntegral(_back(q2.as_element(), s), DE.x), False)
    scale = particular[n, 0].invert()
    c = [particular[i, 0]*scale for i in range(n)]
    if not is_base_level(DE) and n:
        c = _free_directions(c, q2, logs, B, DE)
    w = q2
    for ci, dlog in zip(c, logs):
        if ci:
            w = w - dlog.mul_ground(ci)
    for ci, prime in zip(c, primes):
        if ci:
            ans = add(ans, mul(ci.as_expr(), log(_back(prime.p.as_element(), s))))
    start = len(primes)
    for other in others:
        R = TowerPoly.from_list(list(reversed(c[start:start + other.degree()])), t)
        start += other.degree()
        if not R.is_zero:
            ans = add(ans, _subs(ratint((R.as_expr(), other.as_expr()), t), s))
    for ci, q in zip(c[start:], quadratics):
        if ci:
            ans = add(ans, mul(ci.as_expr(), log(_back(q.as_element(), s))))
    if w.degree() > 0:
        raise RuntimeError("_nonlinear_polynomial(): the logarithmic part did not reduce q2 to k")
    # the part left in k in the symbols of the tower, as the caller reads it
    # with frac_in() (it was back-substituted before round 30: a ValueError
    # on the functions of the lower levels when it was not 0)
    return (ans, w.nth(0).as_expr(), True)


def _dlog(q: TowerPoly, DE: DifferentialExtension) -> TowerPoly:
    """``Dq/q`` for a special polynomial ``q`` (a polynomial)."""
    from .risch import derivation
    return derivation(q, DE).exquo(q)


def _free_directions(c: list[RationalFunction], q2: TowerPoly, logs: list[TowerPoly], B: FieldMatrix,
                     DE: DifferentialExtension) -> list[RationalFunction]:
    """The coefficients ``c`` of the logarithms, moved along the free
    directions (the combinations ``v`` of the logarithms whose derivatives
    ``eps_v`` lie in ``k``) so that the part left in ``k`` has an
    elementary integral over ``k`` when some choice has one (see
    :func:`_nonlinear_polynomial`). The directions which are derivatives in
    ``k`` change nothing; ``NotImplementedError`` from
    :func:`~.parametric.elementary_space` when the parametric problem over
    ``k`` is not implemented."""
    from .parametric import elementary_space
    n = len(logs)
    w0 = q2.nth(0) - sum((ci*dlog.nth(0) for ci, dlog in zip(c, logs) if ci), _ZERO)
    directions: list[list[RationalFunction]] = []
    eps: list[RationalFunction] = []
    for v in B[:, 0:n].nullspace():
        e = _ZERO
        for i in range(n):
            if v[i, 0]:
                e = e + logs[i].nth(0)*v[i, 0]
        if not _is_derivative_in_k(e, DE):
            directions.append([v[i, 0] for i in range(n)])
            eps.append(e)
    if not eps:
        return c
    with DecrementLevel(DE):
        space = elementary_space(w0, eps, DE)
    if space is None:
        # w0 - Sum(e_j*eps_j) has no elementary integral over k for any e_j:
        # neither has w0, which the caller hands down
        return c
    moved = list(c)
    for ej, direction in zip(space.point, directions):
        if ej:
            moved = [ci + ej*vi for ci, vi in zip(moved, direction)]
    return moved


def _linear_polynomial(p: TowerPoly, primes: list[SpecialPrime], ans: Expr, DE: DifferentialExtension,
                       s: Substitutions) -> tuple[Expr, Expr, bool]:
    """Step 4 of the module docstring for a linear ``t``: ``v`` in
    ``k[t]`` with ``p - Dv`` in ``k``, by the parametric Risch differential
    equations of its coefficients."""
    from .prde import param_rischDE
    t = DE.t
    d = _in_t(DE.d, DE)
    eta, beta = d.nth(1), d.nth(0)
    alpha = primes[0].alpha if primes else None
    if alpha is not None:
        # in s == t - alpha: Ds == eta*s
        shifted = TowerPoly.zero(t)
        for coefficient in p.all_coeffs():
            shifted = shifted*TowerPoly.from_list([_ONE, alpha], t) + TowerPoly.ground(coefficient, t)
        p = shifted
        beta = _ZERO
    m = p.degree()
    # deg(v) <= m + 1 when Sirr is empty: deg(Dv) >= deg(v) - 1, since the
    # top two coefficients of Dv vanish only if t + a, a == r_(n - 1)/(n*r_n),
    # is hyperexponential (D(r_n*(t + a)**n) == n*r_n*(t + a)**(n - 1)*(D(t
    # + a) - eta*(t + a)) when D(r_n) == -n*eta*r_n); then r_(m + 1) solves
    # D(r) + (m + 1)*eta*r == 0 (t == x*log(x), Dt == t/x + 1: D(t**2/x**2)
    # == 2*t/x**2; deg(v) <= m was assumed before round 30, a wrong
    # nonelementary verdict). In s == t - alpha, D(r*s**j) == (Dr +
    # j*eta*r)*s**j and deg(v) <= m.
    top = m if alpha is not None else m + 1
    # the coefficients r_j of v (j == 1, ..., top), affine in the parameters
    # lam_0 (== 1 in the end), lam_1, ...: r[j][l] is the coefficient of lam_l
    r: dict[int, list[RationalFunction]] = {}
    nparams = 1
    for j in range(top, 0, -1):
        # D(r_j) + j*eta*r_j == p_j - (j + 1)*beta*r_(j + 1)
        G = [p.nth(j) if l == 0 else _ZERO for l in range(nparams)]
        if j + 1 in r:
            G = [g - r[j + 1][l]*beta*(j + 1) for l, g in enumerate(G)]
        with DecrementLevel(DE):
            fa, fd = frac_in(eta*j, DE.t, cancel=True)
            H, A = param_rischDE(fa, fd, [frac_in(g, DE.t, cancel=True) for g in G], DE)
            hs = [_quotient(ha, hd) for ha, hd in H]
        kernel = A.nullspace()
        r = {i: [sum((v[l, 0]*row[l] for l in range(nparams)), _ZERO) for v in kernel] for i, row in r.items()}
        r[j] = [sum((v[nparams + k, 0]*hk for k, hk in enumerate(hs)), _ZERO) for v in kernel]
        lam0 = [v[0, 0] for v in kernel]
        nparams = len(kernel)
        # keep lam_0 first: change the basis so that only the first vector
        # has a nonzero lam_0
        pivot = next((k for k, l0 in enumerate(lam0) if not l0.is_zero), None)
        if pivot is None:
            # p - Dv is not in k for any v in k[t] of degree top at most
            # (module docstring)
            return (ans, NonElementaryIntegral(_back(p.as_element() if alpha is None else
                                                     _shifted_back(p, alpha, t).as_element(), s), DE.x), False)
        order = [pivot] + [k for k in range(nparams) if k != pivot]
        scale = lam0[pivot].invert()
        for i in r:
            first = r[i][pivot]*scale
            rest = [r[i][k] - first*lam0[k] for k in order[1:]]
            r[i] = [first] + rest
    v = TowerPoly.from_list([r[j][0] if j in r else _ZERO for j in range(top, 0, -1)] + [_ZERO], t) \
        if top > 0 else TowerPoly.zero(t)
    w = p.nth(0) - (beta*v.nth(1) if top > 0 else _ZERO)
    if not is_base_level(DE):
        # the free directions (module docstring, step 5): the polynomials
        # z_l of positive degree with D(z_l) == beta*z_l.nth(1) in k (the
        # other vectors of the kernel), and log(s), D(log(s)) == eta, at a
        # special prime; never derivatives in k for the z_l (z_l - y would
        # be a new constant), changing nothing when eta is one
        zs = [TowerPoly.from_list([r[j][l] if j in r else _ZERO for j in range(top, 0, -1)] + [_ZERO], t)
              for l in range(1, nparams)] if top > 0 else []
        eps = [beta*z.nth(1) for z in zs]
        logarithm = alpha is not None and not _is_derivative_in_k(eta, DE)
        if logarithm:
            eps.append(eta)
        if any(not e.is_zero for e in eps):
            from .parametric import elementary_space
            with DecrementLevel(DE):
                space = elementary_space(w, eps, DE)
            # None: w - Sum(e_j*eps_j) has no elementary integral over k for
            # any e_j, so neither has w, which is handed down
            if space is not None:
                for j, ej in enumerate(space.point):
                    if ej.is_zero:
                        continue
                    w = w - eps[j]*ej
                    if j < len(zs):
                        v = v + zs[j].mul_ground(ej)
                    else:
                        s_poly = TowerPoly.from_list([_ONE, -alpha if alpha is not None else _ZERO], t)
                        ans = add(ans, mul(ej.as_expr(), log(_back(s_poly.as_element(), s))))
    if alpha is not None:
        v = _shifted_back(v, alpha, t)
    ans = add(ans, _back(v.as_element(), s))
    # in the symbols of the tower (see _nonlinear_polynomial)
    return (ans, w.as_expr(), True)


def _shifted_back(p: TowerPoly, alpha: RationalFunction, t: Expr) -> TowerPoly:
    """``p(t - alpha)``: a polynomial in ``s == t - alpha`` in ``t``."""
    result = TowerPoly.zero(p.gen)
    for coefficient in p.all_coeffs():
        result = result*TowerPoly.from_list([_ONE, -alpha], p.gen) + TowerPoly.ground(coefficient, p.gen)
    return result
