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
   hyperexponential monomial, when ``Sirr == {t - alpha}``).
5. The remaining element ``w`` of ``k`` is returned to be integrated over
   ``k``: ``f`` has an elementary integral over ``k(t)`` if and only if
   ``w + Sum(e_j*eps_j)`` has one over ``k`` for some constants ``e_j``,
   where the ``eps_j`` in ``k`` are the free directions of step 4 (the
   combinations of the ``Dp_i/p_i`` in ``k``, and the derivatives of the
   polynomials ``z`` of positive degree with ``Dz`` in ``k``). Over ``k ==
   C(x)`` every element has an elementary integral and ``w`` is returned
   as it is; over other fields the free directions must be derivatives of
   elements of ``k`` (then the ``e_j`` do not matter), and
   ``NotImplementedError`` is raised otherwise.

The special polynomials must be known: ``NotImplementedError`` (from
:func:`~.specials.degree_one_special_primes`) for a monomial whose special
polynomials are not computed, or one of the second kind.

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
    others: list[TowerPoly] = []
    found = constant_coefficient_specials(DE) if DE.d.degree() >= 2 else None
    if found is None and DE.d.degree() > 2:
        raise NotImplementedError("The special polynomials of the nonlinear monomial %s with Dt == %s are "
                                  "not known." % (DE.t, DE.d.as_expr()))
    if found is not None:
        primes, others = found
        for other in others:
            if rd.gcd(other).degree() > 0:
                raise NotImplementedError("integrate_other_monomial(): a pole at the special polynomial %s of "
                                          "degree %d (its roots are constants outside the field)"
                                          % (other.as_expr(), other.degree()))
    else:
        primes = degree_one_special_primes(DE, ra, rd)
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
        return _nonlinear_polynomial(poly, primes, others, ans, DE, s)
    return _linear_polynomial(poly, primes, ans, DE, s)


def _nonlinear_polynomial(p: TowerPoly, primes: list[SpecialPrime], others: list[TowerPoly], ans: Expr,
                          DE: DifferentialExtension, s: Substitutions) -> tuple[Expr, Expr, bool]:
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
    logarithms are those of the factors."""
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
    if w.degree() > 0:
        raise RuntimeError("_nonlinear_polynomial(): the logarithmic part did not reduce q2 to k")
    if not is_base_level(DE) and n:
        # the free directions Sum(e_i*Dp_i/p_i) in k
        for v in B[:, 0:n].nullspace():
            eps = _ZERO
            for i in range(n):
                if v[i, 0]:
                    eps = eps + logs[i].nth(0)*v[i, 0]
            if not _is_derivative_in_k(eps, DE):
                raise NotImplementedError("integrate_other_monomial(): the logarithms of the special "
                                          "polynomials of %s give a free direction %s in k which is not "
                                          "a derivative in k" % (DE.t, eps))
    return (ans, _back(w.nth(0), s), True)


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
    # the coefficients r_j of v (j == 1, ..., m), affine in the parameters
    # lam_0 (== 1 in the end), lam_1, ...: r[j][l] is the coefficient of lam_l
    r: dict[int, list[RationalFunction]] = {}
    nparams = 1
    for j in range(m, 0, -1):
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
            # p - Dv is not in k for any v in k[t] (module docstring)
            return (ans, NonElementaryIntegral(_back(p.as_element() if alpha is None else
                                                     _shifted_back(p, alpha, t).as_element(), s), DE.x), False)
        order = [pivot] + [k for k in range(nparams) if k != pivot]
        scale = lam0[pivot].invert()
        for i in r:
            first = r[i][pivot]*scale
            rest = [r[i][k] - first*lam0[k] for k in order[1:]]
            r[i] = [first] + rest
    if nparams > 1 and not is_base_level(DE):
        raise NotImplementedError("integrate_other_monomial(): a polynomial z of positive degree in %s with Dz in "
                                  "k (a primitive over k) makes the part in k depend on a choice" % (t,))
    v = TowerPoly.from_list([r[j][0] if j in r else _ZERO for j in range(m, 0, -1)] + [_ZERO], t) \
        if m > 0 else TowerPoly.zero(t)
    w = p.nth(0) - (beta*v.nth(1) if m > 0 else _ZERO)
    if alpha is not None:
        v = _shifted_back(v, alpha, t)
        if not is_base_level(DE) and not _is_derivative_in_k(eta, DE):
            # the logarithm of s == t - alpha: D(log(s)) == eta in k
            raise NotImplementedError("integrate_other_monomial(): D(log(%s - alpha)) == %s is not a derivative "
                                      "in k" % (t, eta))
    ans = add(ans, _back(v.as_element(), s))
    return (ans, _back(w, s), True)


def _shifted_back(p: TowerPoly, alpha: RationalFunction, t: Expr) -> TowerPoly:
    """``p(t - alpha)``: a polynomial in ``s == t - alpha`` in ``t``."""
    result = TowerPoly.zero(p.gen)
    for coefficient in p.all_coeffs():
        result = result*TowerPoly.from_list([_ONE, -alpha], p.gen) + TowerPoly.ground(coefficient, p.gen)
    return result
