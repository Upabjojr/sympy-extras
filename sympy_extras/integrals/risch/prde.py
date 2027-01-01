"""
Algorithms for solving Parametric Risch Differential Equations, on the typed
core.

The methods used for solving Parametric Risch Differential Equations parallel
those for solving Risch Differential Equations.  See the outline in the
docstring of rde.py for more information.

The Parametric Risch Differential Equation problem is, given f, g1, ..., gm in
K(t), to determine if there exist y in K(t) and c1, ..., cm in Const(K) such
that Dy + f*y == Sum(ci*gi, (i, 1, m)), and to find such y and ci if they exist.

For the algorithms here G is a list of tuples of factions of the terms on the
right hand side of the equation (i.e., gi in k(t)), and Q is a list of terms on
the right hand side of the equation (i.e., qi in k[t]).  See the docstring of
each function for more information.

Ported from SymPy's ``sympy.integrals.prde`` (in the version of Aaron
Meurer's pull requests, see the notice below), on the polynomials of
:mod:`sympy_extras.integrals.risch.tower` and the matrices of
:mod:`sympy_extras.integrals.risch.polymatrix`.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.prde import limited_integrate
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> x = symbols('x')
>>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x)])
>>> P = lambda e: TowerPoly.from_expr(e, x)
>>> limited_integrate(P(5*x**2), P(3), [(P(1), P(x))], DE)
((TowerPoly(5*x**3/9, x), TowerPoly(1, x)), [0])
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/integrals/prde.py (SymPy 1.14 and Aaron Meurer's pull requests)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: the typed core, the polynomials of integrals.risch.tower and the
# FieldMatrix of polymatrix instead of SymPy's Poly and PolyMatrix; the
# linear systems over the field solved by Gauss-Jordan elimination; the
# cancellation descent keeps a basis of its solutions (gaps round, EP).
# ---------------------------------------------------------------------
# Ported from SymPy (sympy.integrals.prde) and from Aaron Meurer's pull
# requests to SymPy: sympy/sympy#30180 and #30221 ("Risch: Implement most
# remaining exp-log cases from Bronstein", branch risch-rde-cancellation
# @d7dafa43) and #30292 ("Hypertangent cases in the Risch algorithm", branch
# risch-hypertangent @66bc72d6, the version taken here), by Claude Fable 5.1
# for sympy-extras; rewritten on the typed core by Claude Opus 5.5. The
# algorithm is Bronstein's (Symbolic Integration I: Transcendental
# Functions, 2nd edition, Springer 2005) as implemented by Aaron Meurer.
# SymPy's licence (BSD 3-clause, copyright the SymPy Development Team)
# applies to this file: see LICENSE-SymPy in this directory.
from __future__ import annotations

import itertools
from fractions import Fraction
from functools import reduce
from math import gcd as igcd, lcm as ilcm
from types import TracebackType
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Symbol
from .polymatrix import FieldMatrix
from .rde import (_rational_roots, order_at, order_at_oo, weak_normalizer, Degree, finite, is_oo,
    bound_degree, _special_denom_cancel_bound, _no_cancel_equal_applies)
from .risch import (gcdex_diophantine, frac_in, derivation, derivation_element, DifferentialExtension,
    residue_reduce, splitfactor, _residue_derivation_element, DecrementLevel, unique_dummy)
from .constants import normalize_constants
from .tower import RationalFunction, TowerPoly, UnsupportedConstant

__all__ = ['prde_normal_denom', 'real_imag', 'prde_special_denom', 'prde_linear_constraints',
           'poly_linear_constraints', 'constant_system', 'prde_spde', 'prde_no_cancel_b_large',
           'prde_no_cancel_b_small', 'prde_no_cancel_b_equal', 'prde_cancel_liouvillian', 'prde_cancel_tan',
           'param_poly_rischDE', 'param_rischDE', 'limited_integrate_reduce', 'limited_integrate',
           'is_deriv_in_field', 'parametric_log_deriv_heu', 'parametric_log_deriv_structure',
           'parametric_log_deriv', 'is_deriv_k', 'is_log_deriv_k_t_radical', 'is_deriv_k_atan',
           'is_log_deriv_k_t_radical_tan', 'is_log_deriv_k_t_radical_in_field']

zeros = FieldMatrix.zeros
eye = FieldMatrix.eye

#: a fraction of the tower (numerator, denominator)
Fraction2 = tuple[TowerPoly, TowerPoly]
#: the answer terms of the structure theorems: (term, coefficient)
Terms = list[tuple[Expr, Expr]]

_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)


def _el(a: TowerPoly, d: TowerPoly) -> RationalFunction:
    return a.as_element()/d.as_element()


def _in_t(p: TowerPoly, DE: DifferentialExtension) -> TowerPoly:
    return p if p.gen == DE.t else p.as_poly_strict(DE.t)


def _poly(e: RationalFunction, DE: DifferentialExtension) -> TowerPoly:
    return TowerPoly.from_element_strict(e, DE.t)


def _number(q: Fraction) -> Expr:
    return Rational(q.numerator, q.denominator)


def _lcm_polys(polys: Sequence[TowerPoly], start: TowerPoly) -> TowerPoly:
    return reduce(lambda i, j: i.lcm(j), polys, start)


def prde_normal_denom(fa: TowerPoly, fd: TowerPoly, G: list[Fraction2], DE: DifferentialExtension
                      ) -> tuple[TowerPoly, Fraction2, list[Fraction2], TowerPoly]:
    """
    Parametric Risch Differential Equation - Normal part of the denominator.

    Explanation
    ===========

    Given a derivation D on k[t] and f, g1, ..., gm in k(t) with f weakly
    normalized with respect to t, return the tuple (a, b, G, h) such that
    a, h in k[t], b in k<t>, G = [g1, ..., gm] in k(t)^m, and for any solution
    c1, ..., cm in Const(k) and y in k(t) of Dy + f*y == Sum(ci*gi, (i, 1, m)),
    q == y*h in k<t> satisfies a*Dq + b*q == Sum(ci*Gi, (i, 1, m)).

    This is ``ParamRdeNormalDenominator`` from Section 7.1 of Bronstein's
    book.
    """
    # dn is the normal part of the denominator of f in lowest terms
    # (sympy/sympy#32193 RD2)
    fa, fd = _in_t(fa, DE).cancel(_in_t(fd, DE), include=True)
    dn, ds = splitfactor(fd, DE)
    Gds = [_in_t(gd, DE) for _, gd in G]
    gd = _lcm_polys(Gds, TowerPoly.one(DE.t))
    en, es = splitfactor(gd, DE)

    p = dn.gcd(en)
    h = en.gcd(en.diff(DE.t)).quo(p.gcd(p.diff(DE.t)))

    a = dn*h
    c = a*h

    ba = a*fa - dn*derivation(h, DE)*fd
    ba, bd = ba.cancel(fd, include=True)

    G = [(c*_in_t(A, DE)).cancel(_in_t(D, DE), include=True) for A, D in G]

    return (a, (ba, bd), G, h)


def real_imag(ba: TowerPoly, bd: TowerPoly, gen: Symbol) -> tuple[TowerPoly, TowerPoly, TowerPoly]:
    """
    Helper function, to get the real and imaginary part of a rational function
    evaluated at sqrt(-1) without actually evaluating it at sqrt(-1).

    Explanation
    ===========

    Separates the even and odd power terms by checking the degree of terms wrt
    mod 4. Returns a tuple (ba[0], ba[1], bd) where ba[0] is real part
    of the numerator ba[1] is the imaginary part and bd is the denominator
    of the rational function.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.prde import real_imag
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> t = symbols('t')
    >>> real_imag(TowerPoly.from_expr(t**3 + 2*t + 5, t), TowerPoly.from_expr(t, t), t)
    (TowerPoly(1, t), TowerPoly(-5, t), TowerPoly(1, t))
    """
    def parts(p: TowerPoly) -> tuple[RationalFunction, RationalFunction]:
        real, imag = _ZERO, _ZERO
        for k, c in p.as_poly_strict(gen).terms():
            r = k % 4
            if r == 0:
                real = real + c
            elif r == 2:
                real = real - c
            elif r == 1:
                imag = imag + c
            else:
                imag = imag - c
        return real, imag
    bd_real, bd_imag = parts(bd)
    ba_real, ba_imag = parts(ba)
    real_part = TowerPoly.ground(ba_real*bd_real + ba_imag*bd_imag, gen)
    imag_part = TowerPoly.ground(ba_imag*bd_real - ba_real*bd_imag, gen)
    denominator = TowerPoly.ground(bd_real*bd_real + bd_imag*bd_imag, gen)
    return (real_part, imag_part, denominator)


def prde_special_denom(a: TowerPoly, ba: TowerPoly, bd: TowerPoly, G: list[Fraction2], DE: DifferentialExtension,
                       case: str = 'auto') -> tuple[TowerPoly, TowerPoly, list[Fraction2], TowerPoly]:
    """
    Parametric Risch Differential Equation - Special part of the denominator.

    Explanation
    ===========

    Case is one of {'exp', 'tan', 'primitive'} for the hyperexponential,
    hypertangent, and primitive cases, respectively.  For the hyperexponential
    (resp. hypertangent) case, given a derivation D on k[t] and a in k[t],
    b in k<t>, and g1, ..., gm in k(t) with Dt/t in k (resp. Dt/(t**2 + 1) in
    k, sqrt(-1) not in k), a != 0, and gcd(a, t) == 1 (resp.
    gcd(a, t**2 + 1) == 1), return the tuple (A, B, GG, h) such that A, B, h in
    k[t], GG = [gg1, ..., ggm] in k(t)^m, and for any solution c1, ..., cm in
    Const(k) and q in k<t> of a*Dq + b*q == Sum(ci*gi, (i, 1, m)), r == q*h in
    k[t] satisfies A*Dr + B*r == Sum(ci*ggi, (i, 1, m)).

    For case == 'primitive', k<t> == k[t], so it returns (a, b, G, 1) in this
    case.

    For the linear monomials ('other_linear'), the hypertangent monomials
    with sqrt(-1) in the field and the nonlinear monomials whose special
    polynomials are known to be of degree one and of the first kind, the
    special polynomials are treated as t is in the hyperexponential case
    (:func:`~.specials.prde_special_denom_degree_one`), and so are those of
    higher degree with constant coefficients (t**3 - 2, t**2 - a over
    C(x)); a nonlinear monomial whose special polynomials are not known
    raises ``NotImplementedError``.

    This is ``ParamRdeSpecialDenomExp`` and ``ParamRdeSpecialDenomTan``
    from Section 7.1 of Bronstein's book.
    """
    # The cancellation-case bound is shared with special_denom() in rde.py
    # via _special_denom_cancel_bound().  Note that N below is
    # max(0, -nb), following the parametric algorithms of Section 7.1,
    # while the non-parametric special_denom() uses max(0, -nb, n - nc)
    # per Section 6.2; this difference is intentional (it matches the
    # book), not a divergence.
    if case == 'auto':
        case = DE.case

    if case == 'exp':
        p = TowerPoly.monomial(DE.t, 1)
    elif case in ('tan', 'other_linear', 'other_nonlinear'):
        from .specials import has_sqrt_minus_one, special_primes_and_others, prde_special_denom_degree_one
        polys = [a, ba, bd] + [g for pair in G for g in pair]
        if case != 'tan' or has_sqrt_minus_one(DE, *polys):
            primes, others = special_primes_and_others(DE, *polys)
            return prde_special_denom_degree_one(a, ba, bd, G, primes, DE, others)
        p = TowerPoly.from_list([1, 0, 1], DE.t)
    elif case in ('primitive', 'base'):
        B = ba.quo(bd)
        return (a, B, G, TowerPoly.one(DE.t))
    else:
        raise ValueError("case must be one of {'exp', 'tan', 'primitive', "
            "'base', 'other_linear', 'other_nonlinear'}, not %s." % case)

    nb = order_at(ba, p, DE.t) - order_at(bd, p, DE.t)
    nc = min(order_at(Ga, p, DE.t) - order_at(Gd, p, DE.t) for Ga, Gd in G)
    n = min(0, nc - min(0, nb))
    if not nb:
        # Possible cancellation.
        n = _special_denom_cancel_bound(a, ba, bd, n, DE, case)

    N = max(0, -nb)
    pN = p**N
    pn = p**-n  # This is 1/h

    A = a*pN
    B = ba*pN.quo(bd) + (a*derivation(p, DE).quo(p)*pN).mul_ground(n)
    G = [(_in_t(Ga, DE)*pN*pn).cancel(_in_t(Gd, DE), include=True) for Ga, Gd in G]
    h = pn

    # (a*p**N, (b + n*a*Dp/p)*p**N, g1*p**(N - n), ..., gm*p**(N - n), p**-n)
    return (A, B, G, h)


def prde_linear_constraints(a: TowerPoly, b: TowerPoly, G: list[Fraction2], DE: DifferentialExtension
                            ) -> tuple[tuple[TowerPoly, ...], FieldMatrix]:
    """
    Parametric Risch Differential Equation - Generate linear constraints on the constants.

    Explanation
    ===========

    Given a derivation D on k[t], a, b, in k[t] with gcd(a, b) == 1, and
    G = [g1, ..., gm] in k(t)^m, return Q = [q1, ..., qm] in k[t]^m and a
    matrix M with entries in k(t) such that for any solution c1, ..., cm in
    Const(k) and p in k[t] of a*Dp + b*p == Sum(ci*gi, (i, 1, m)),
    (c1, ..., cm) is a solution of Mx == 0, and p and the ci satisfy
    a*Dp + b*p == Sum(ci*qi, (i, 1, m)).

    This is ``LinearConstraints`` from Section 7.1 of Bronstein's book.
    """
    m = len(G)

    Gds = [_in_t(gd, DE) for _, gd in G]
    d = _lcm_polys(Gds[1:], Gds[0])
    Q = [(_in_t(ga, DE)*d.quo(_in_t(gd, DE))).div(d) for ga, gd in G]

    if not all(ri.is_zero for _, ri in Q):
        N = max(ri.degree(DE.t) for _, ri in Q)
        M = FieldMatrix.from_function(N + 1, m, lambda i, j: Q[j][1].nth(i))
    else:
        M = FieldMatrix(0, m, [])  # No constraints, return the empty matrix.

    qs = tuple(q for q, _ in Q)
    return (qs, M)


def poly_linear_constraints(p: Sequence[TowerPoly], d: TowerPoly) -> tuple[tuple[TowerPoly, ...], FieldMatrix]:
    """
    Given p = [p1, ..., pm] in k[t]^m and d in k[t], return
    q = [q1, ..., qm] in k[t]^m and a matrix M with entries in k such
    that Sum(ci*pi, (i, 1, m)), for c1, ..., cm in k, is divisible
    by d if and only if (c1, ..., cm) is a solution of Mx = 0, in
    which case the quotient is Sum(ci*qi, (i, 1, m)).

    There is no named counterpart in Bronstein's book; this is a subroutine
    used by the Section 7.1 algorithms.
    """
    m = len(p)
    divs = [pi.div(d) for pi in p]
    q = tuple(qi for qi, _ in divs)
    r = [ri for _, ri in divs]

    if not all(ri.is_zero for ri in r):
        n = max(ri.degree() for ri in r)
        M = FieldMatrix.from_function(n + 1, m, lambda i, j: r[j].nth(i))
    else:
        M = FieldMatrix(0, m, [])  # No constraints.

    return q, M


def constant_system(A: FieldMatrix, u: FieldMatrix, DE: DifferentialExtension) -> tuple[FieldMatrix, FieldMatrix]:
    """
    Generate a system for the constant solutions.

    Explanation
    ===========

    Given a differential field (K, D) with constant field C = Const(K), a Matrix
    A, and a vector (Matrix) u with coefficients in K, returns the tuple
    (B, v), where B is a Matrix with coefficients in C and v is a vector
    (Matrix) such that either v has coefficients in C, in which case the
    solutions in C of Ax == u are exactly all the solutions of Bx == v, or v
    has a non-constant coefficient, in which case Ax == u has no constant
    solution.  Note that B and v are a reduced *system*, not a solution:
    callers must check that v is constant and then solve Bx == v themselves.

    This algorithm is used both in solving parametric problems and in
    determining if an element a of K is a derivative of an element of K or the
    logarithmic derivative of a K-radical using the structure theorem approach.

    The entries are elements of the field, whose zero is recognized
    exactly (see :mod:`sympy_extras.integrals.risch.tower`).

    This is ``ConstantSystem`` from Section 7.1 of Bronstein's book.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.prde import constant_system
    >>> from sympy_extras.integrals.risch.polymatrix import FieldMatrix
    >>> from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
    >>> x = symbols('x')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x)])
    >>> X = RationalFunction.from_expr(x)
    >>> constant_system(FieldMatrix.from_rows([[X, 1]]), FieldMatrix.column([X]), DE)
    (FieldMatrix([[1, 0], [0, 1]]), FieldMatrix([[1], [0]]))

    so the constant solution of ``x*c1 + c2 == x`` is ``c1 == 1, c2 == 0``.
    """
    if not len(A):
        return A, u
    Au = A.row_join(u)
    Au, _ = Au.rref()
    # As the entries are canonical rational functions of the constants,
    # zero is recognized exactly (no cancel() limitation).

    A, u = Au[:, :-1], Au[:, -1]

    def D(a: RationalFunction) -> RationalFunction:
        return derivation_element(a, DE)

    # Repeat until no entry of A is nonconstant, processing rows appended
    # in earlier iterations as well ("while A is not constant do" in the
    # book's ConstantSystem; iterating over a snapshot of the original
    # rows would let nonconstant entries in the appended rows escape).
    # The safety cap guards against nontermination.
    for _ in range((Au.rows + 1)*(Au.cols + 1)*(len(DE.T) + 1) + 10):
        found: Optional[tuple[int, int]] = None
        for j, i in itertools.product(range(A.cols), range(A.rows)):
            if A[i, j].has(*DE.T):
                found = (i, j)
                break
        if found is None:
            break
        i, j = found
        # This assumes that const(F(t0, ..., tn)) == const(K) == F
        # TODO: If A[i, j] contains symbolic constants, D(A[i, j]) can
        # vanish for special values of them (e.g. an entry y*t is
        # nonconstant except at y == 0), and dividing by it makes the
        # reduced system valid only generically.  The same applies to
        # the pivots of the rref() calls, which also divide by
        # parameter-dependent entries.  The correct result would be a
        # Piecewise over the vanishing conditions of each pivot.
        Ri = A[i, :]
        # Rm+1; m = A.rows
        DAij = D(A[i, j])
        Rm1 = Ri.applyfunc(lambda e: D(e) / DAij)
        um1 = D(u[i, 0]) / DAij

        Aj = A[:, j]
        A = A - Aj * Rm1
        u = u - Aj * um1

        A = A.col_join(Rm1)
        u = u.col_join(FieldMatrix.column([um1]))
    else:
        raise RuntimeError("constant_system() did not reach a constant "
            "system.")

    return (A, u)


def prde_spde(a: TowerPoly, b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
              ) -> tuple[TowerPoly, TowerPoly, list[TowerPoly], list[TowerPoly], Degree]:
    """
    Special Polynomial Differential Equation algorithm: Parametric Version.

    Explanation
    ===========

    Given a derivation D on k[t], an integer n, and a, b, q1, ..., qm in k[t]
    with deg(a) > 0 and gcd(a, b) == 1, return (A, B, Q, R, n1), with
    Qq = [q1, ..., qm] and R = [r1, ..., rm], such that for any solution
    c1, ..., cm in Const(k) and q in k[t] of degree at most n of
    a*Dq + b*q == Sum(ci*gi, (i, 1, m)), p = (q - Sum(ci*ri, (i, 1, m)))/a has
    degree at most n1 and satisfies A*Dp + B*p == Sum(ci*qi, (i, 1, m))

    This is ``ParSPDE`` from Section 7.1 of Bronstein's book.
    """
    a, b = _in_t(a, DE), _in_t(b, DE)
    RZ = [gcdex_diophantine(b, a, _in_t(qi, DE)) for qi in Q]
    R = [r for r, _ in RZ]
    Z = [z for _, z in RZ]

    A = a
    B = b + derivation(a, DE)
    Qq = [zi - derivation(ri, DE) for ri, zi in zip(R, Z)]
    n1 = n - a.degree(DE.t)

    return (A, B, Qq, R, n1)


def _constraints(Q: Sequence[TowerPoly], DE: DifferentialExtension) -> FieldMatrix:
    """The constant system of ``Sum(ci*qi) == 0``."""
    m = len(Q)
    if all(qi.is_zero for qi in Q):
        dc = -1
    else:
        dc = max(qi.degree(DE.t) for qi in Q)
    M = FieldMatrix.from_function(dc + 1, m, lambda i, j: Q[j].nth(i))
    A, _ = constant_system(M, zeros(dc + 1, 1), DE)
    return A


def prde_no_cancel_b_large(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                           ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    Parametric Poly Risch Differential Equation - No cancellation: deg(b) large enough.

    Explanation
    ===========

    Given a derivation D on k[t], n in ZZ, and b, q1, ..., qm in k[t] with
    b != 0 and either D == d/dt or deg(b) > max(0, deg(D) - 1), returns
    h1, ..., hr in k[t] and a matrix A with coefficients in Const(k) such that
    if c1, ..., cm in Const(k) and q in k[t] satisfy deg(q) <= n and
    Dq + b*q == Sum(ci*qi, (i, 1, m)), then q = Sum(dj*hj, (j, 1, r)), where
    d1, ..., dr in Const(k) and A*Matrix([[c1, ..., cm, d1, ..., dr]]).T == 0.

    This is ``ParamPolyRischDENoCancel1`` from Section 7.1 of Bronstein's
    book.
    """
    b = _in_t(b, DE)
    for i in range(len(Q)):
        Q[i] = _in_t(Q[i], DE)
    db = b.degree(DE.t)
    m = len(Q)
    H = [TowerPoly.zero(DE.t)]*m

    for N, i in itertools.product(range(finite(n), -1, -1), range(m)):  # [n, ..., 0]
        si = Q[i].nth(N + db)/b.LC()
        sitn = TowerPoly.monomial(DE.t, N, si)
        H[i] = H[i] + sitn
        Q[i] = Q[i] - derivation(sitn, DE) - b*sitn

    A = _constraints(Q, DE)
    c = eye(m)
    A = A.row_join(zeros(A.rows, m)).col_join(c.row_join(-c))

    return (H, A)


def prde_no_cancel_b_small(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                           ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    Parametric Poly Risch Differential Equation - No cancellation: deg(b) small enough.

    Explanation
    ===========

    Given a derivation D on k[t], n in ZZ, and b, q1, ..., qm in k[t] with
    deg(b) < deg(D) - 1 and either D == d/dt or deg(D) >= 2, returns
    h1, ..., hr in k[t] and a matrix A with coefficients in Const(k) such that
    if c1, ..., cm in Const(k) and q in k[t] satisfy deg(q) <= n and
    Dq + b*q == Sum(ci*qi, (i, 1, m)) then q = Sum(dj*hj, (j, 1, r)) where
    d1, ..., dr in Const(k) and A*Matrix([[c1, ..., cm, d1, ..., dr]]).T == 0.

    This is ``ParamPolyRischDENoCancel2`` from Section 7.1 of Bronstein's
    book.
    """
    b = _in_t(b, DE)
    for i in range(len(Q)):
        Q[i] = _in_t(Q[i], DE)
    m = len(Q)
    H = [TowerPoly.zero(DE.t)]*m

    for N, i in itertools.product(range(finite(n), 0, -1), range(m)):  # [n, ..., 1]
        si = Q[i].nth(N + DE.d.degree(DE.t) - 1)/(DE.d.LC()*N)
        sitn = TowerPoly.monomial(DE.t, N, si)
        H[i] = H[i] + sitn
        Q[i] = Q[i] - derivation(sitn, DE) - b*sitn

    if b.degree(DE.t) > 0:
        for i in range(m):
            si_p = TowerPoly.ground(Q[i].nth(b.degree(DE.t))/b.LC(), DE.t)
            H[i] = H[i] + si_p
            Q[i] = Q[i] - derivation(si_p, DE) - b*si_p
        A = _constraints(Q, DE)
        c = eye(m)
        A = A.row_join(zeros(A.rows, m)).col_join(c.row_join(-c))
        return (H, A)

    # else: b is in k, deg(qi) < deg(Dt)

    t = DE.t
    f_polys: list[TowerPoly]
    B: FieldMatrix
    if DE.case != 'base':
        with DecrementLevel(DE):
            t0 = DE.t  # k = k0(t0)
            ba, bd = frac_in(b, t0)
            Q0 = [frac_in(qi.TC(), t0) for qi in Q]
            f, B = param_rischDE(ba, bd, Q0, DE)

            # f = [f1, ..., fr] in k^r and B is a matrix with
            # m + r columns and entries in Const(k) = Const(k0)
            # such that Dy0 + b*y0 = Sum(ci*qi, (i, 1, m)) has
            # a solution y0 in k with c1, ..., cm in Const(k)
            # if and only y0 = Sum(dj*fj, (j, 1, r)) where
            # d1, ..., dr ar in Const(k) and
            # B*Matrix([c1, ..., cm, d1, ..., dr]) == 0.

        # Transform fractions (fa, fd) in f into constant
        # polynomials fa/fd in k[t].
        f_polys = [TowerPoly.from_element_strict(_el(fa, fd), t) for fa, fd in f]
    else:
        # Base case. Dy == 0 for all y in k and b == 0.
        # Dy + b*y = Sum(ci*qi) is solvable if and only if
        # Sum(ci*qi) == 0 in which case the solutions are
        # y = d1*f1 for f1 = 1 and any d1 in Const(k) = k.

        f_polys = [TowerPoly.one(t)]  # r = 1
        B = FieldMatrix.row_vector([qi.TC() for qi in Q] + [_ZERO])
        # The condition for solvability is
        # B*Matrix([c1, ..., cm, d1]) == 0
        # There are no constraints on d1.

    # Coefficients of t^j (j > 0) in Sum(ci*qi) must be zero.
    d = max(qi.degree(DE.t) for qi in Q)
    if d > 0:
        M = FieldMatrix.from_function(d, m, lambda i, j: Q[j].nth(i + 1))
        A, _ = constant_system(M, zeros(d, 1), DE)
    else:
        # No constraints on the hj.
        A = FieldMatrix(0, m, [])

    # Solutions of the original equation are
    #    y = Sum(dj*fj, (j, 1, r) + Sum(ei*hi, (i, 1, m)),
    # where  ei == ci  (i = 1, ..., m),  when
    # A*Matrix([c1, ..., cm]) == 0 and
    # B*Matrix([c1, ..., cm, d1, ..., dr]) == 0

    # Build combined constraint matrix with m + r + m columns.

    r = len(f_polys)
    Im = eye(m)
    A = A.row_join(zeros(A.rows, r + m))
    B = B.row_join(zeros(B.rows, m))
    C = Im.row_join(zeros(m, r)).row_join(-Im)

    return f_polys + H, A.col_join(B).col_join(C)


def prde_no_cancel_b_equal(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                           ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    Parametric Poly Risch Differential Equation - No cancellation: deg(b) == delta(t) - 1

    Explanation
    ===========

    Given a derivation D on k[t] with delta(t) >= 2, n in ZZ, and
    b, q1, ..., qm in k[t] with deg(b) == delta(t) - 1, returns
    h1, ..., hr in k[t] and a matrix A with coefficients in Const(k)
    such that if c1, ..., cm in Const(k) and q in k[t] satisfy
    deg(q) <= n and Dq + b*q == Sum(ci*qi, (i, 1, m)), then
    q == Sum(dj*hj, (j, 1, r)), where d1, ..., dr in Const(k) and
    A*Matrix([c1, ..., cm, d1, ..., dr]).T == 0.

    This implements the "When delta(t) >= 2 and deg(b) == delta(t) - 1"
    discussion of Section 7.1 of Bronstein's book (neither edition gives
    it as named pseudocode).  Cancellation is only possible at degree
    -lc(b)/lc(Dt); if that ratio is a positive integer at most n, the
    remaining problem at that degree is delegated to the cancellation
    algorithms via param_poly_rischDE() (prde_cancel_tan() in the
    hypertangent case; other nonlinear cases are not implemented and
    raise NotImplementedError there).  In every other case — including
    a ratio above n, which no solution of degree at most n can attain —
    the descent through the degrees decides the equation completely.
    """
    b = _in_t(b, DE)
    m = len(Q)
    Q = [_in_t(q, DE) for q in Q]  # updated in place below; do not mutate the caller's list
    delta = DE.d.degree(DE.t)
    lam = DE.d.LC()

    # The degree at which cancellation could occur.
    # TODO: If b or Dt contains symbolic constants, Mc may be an integer
    # only for special values of them (e.g. b == -y*t gives Mc == y), and
    # the divisions by u below then produce a result that is valid only
    # generically: e.g. H == [-t**3/(y - 3) - 3*t/(y**2 - 4*y + 3)] is
    # undefined at y == 3 and y == 1.  The correct result would be a
    # Piecewise with one condition per loop iteration where
    # N*lam + lc(b) == 0 is solvable in the parameters, with the
    # cancellation algorithms handling those special values.
    Mc = (-b.LC()/lam).as_int()
    # A cancellation degree above the bound n is unattainable
    # (solutions have degree at most n), so treat it like a
    # noninteger ratio: no cancellation at any reachable degree.
    if Mc is not None and Mc > 0 and Mc <= n:
        M = Mc
    else:
        M = -1

    H = [TowerPoly.zero(DE.t)]*m

    for N in range(finite(n), M, -1):  # [n, ..., M + 1]
        u = lam*N + b.LC()  # nonzero, since N != -lc(b)/lam
        for i in range(m):
            si = Q[i].nth(N + delta - 1)/u
            sitn = TowerPoly.monomial(DE.t, N, si)
            H[i] = H[i] + sitn
            Q[i] = Q[i] - derivation(sitn, DE) - b*sitn

    if M == -1:
        # The loop ran through N == 0, so as in prde_no_cancel_b_large()
        # any solution is q == Sum(ci*hi) and the (updated) right hand
        # sides must satisfy Sum(ci*qi) == 0.
        A = _constraints(Q, DE)
        c = eye(m)
        A = A.row_join(zeros(A.rows, m)).col_join(c.row_join(-c))
        return (H, A)

    # We reached the possible-cancellation degree M > 0.  Solve the
    # remaining problem, with the updated right hand sides and degree
    # bound M, by the cancellation algorithms.
    f, B = param_poly_rischDE(TowerPoly.one(DE.t), b, Q, M, DE)
    # Any solution is q == Sum(ci*hi) + Sum(dj*fj), where the fj and the
    # matrix B constrain (c1, ..., cm, d1, ..., dr).  Combine into a
    # relation matrix over the columns
    # (c1, ..., cm, d_h1, ..., d_hm, d_f1, ..., d_fr), where the first
    # block of rows enforces d_hi == ci.
    r = len(f)
    Bc = FieldMatrix.from_function(B.rows, m, lambda i, j: B[i, j])
    Bd = FieldMatrix.from_function(B.rows, r, lambda i, j: B[i, m + j])
    top = eye(m).row_join(-eye(m)).row_join(zeros(m, r))
    bottom = Bc.row_join(zeros(B.rows, m)).row_join(Bd)
    return (H + f, top.col_join(bottom))


def prde_cancel_liouvillian(b: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                            ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    Parametric Poly Risch Differential Equation - Cancellation: Liouvillian case.

    This implements the primitive and hyperexponential cancellation cases
    from the discussion in Section 7.1 of Bronstein's book (neither edition
    gives it as named pseudocode).

    Given a derivation D on k[t] with Dt == a*t + b0 (a and b0 in k: a
    primitive t has a == 0, a hyperexponential one b0 == 0, and the
    ``other_linear`` case is a general linear monomial), an integer n, b in
    k and q1, ..., qm in k[t], return h1, ..., hr in k[t] and a matrix A
    with m + r columns and constant entries such that Dq + b*q ==
    Sum(ci*qi) has a solution q in k[t] of degree at most n with c1, ...,
    cm in Const(k) if and only if q == Sum(dj*hj) with d1, ..., dr in
    Const(k) and A*(c1, ..., cm, d1, ..., dr) == 0.  The coefficient of
    t**i of q solves a parametric Risch differential equation over k with
    b + i*a, its right hand side corrected by the coefficients above (the
    terms i*b0*q_i*t**(i - 1) of D(q_i*t**i)), from i == n down to 0: the
    same descent for every linear monomial.  Dq + b*q has degree at most
    deg(q), so the coefficients of Sum(ci*qi) above n must vanish, which the
    last rows of A require.

    The solutions are kept as a basis of the space of the pairs ``(c, q)``
    solving the equation at the degrees done so far (:class:`_Generators`):
    each degree solves its equation with one right hand side per element
    of the basis and replaces the basis by the one of the new solution
    space.  The book's descent appends the new unknowns of each degree to
    the right hand sides instead, which doubles their number at each
    degree and at each level of the tower below (a relation matrix of
    9862 x 19724 entries, out of memory, for ``erf(x)*erf(2*x)*erf(3*x)``);
    the basis has at most ``m`` elements plus one for each degree done.
    The answer is ``h`` the solutions of the basis and ``A == [I | -C]``,
    ``C`` the constants ``c`` of the basis: ``c == C*d``, ``q ==
    Sum(dj*hj)``.
    """
    if DE.case not in ('primitive', 'exp', 'other_linear'):
        raise ValueError("case must be 'primitive', 'exp' or 'other_linear', not %s." %
            DE.case)

    b = _in_t(b, DE)
    Q = [_in_t(q, DE) for q in Q]
    m0 = len(Q)
    # The coefficients of Sum(ci*qi) above n (task 5: they used to be
    # ignored, so that Dq + q == c1*t**2 with n == 1 over t == exp(x)
    # was accepted with c1 == 1 and q == 0).
    above = _all_coefficients_above(Q, finite(n) + 1, DE)

    # The coefficient of t**i satisfies the equation
    # D(q_i) + (b + i*eta)*q_i == rhs_i over k, where eta == a is the
    # coefficient of t in Dt (Dt/t for a hyperexponential t, 0 for a
    # primitive one).  eta must be computed at the current level, before
    # DecrementLevel is entered below.
    eta = _in_t(DE.d, DE).nth(1)

    if n < 0:
        return ([], above if above.rows else zeros(1, m0))

    basis = _Generators.start(Q, above, DE.t)
    for i in range(finite(n), -1, -1):
        # (with no element left, c == 0 and q has no term of the degrees
        # done: a zero element, whose rows step() drops, so that the
        # homogeneous equations of the lower degrees are solved still)
        basis = basis.padded()
        # Why use DecrementLevel? Assuming that we can solve such problems
        # over 'k' (not k[t])
        with DecrementLevel(DE):
            ba, bd = frac_in(b.as_element() + eta*i, DE.t)
            Qy = [frac_in(r.nth(i), DE.t) for r in basis.rhs]
            fi_fractions, Ai = param_rischDE(ba, bd, Qy, DE)
        fi = [TowerPoly.from_element_strict(_el(fa, fd), DE.t)*TowerPoly.monomial(DE.t, i)
              for fa, fd in fi_fractions]
        # Substituting q == d*h + q_rest into Dq + b*q == Sum(ci*qi)
        # leaves the residual equation
        # D(q_rest) + b*q_rest == Sum(ci*qi) - d*(D(h) + b*h)
        # (see the equation following (7.17) in Section 7.1; the sign of
        # the b*h term is misprinted as a minus in the 1st edition).
        images = [derivation(h, DE) + b*h for h in fi]
        basis = basis.step(_relation_nullspace(Ai, basis.size + len(fi)), fi, images, DE)
    return basis.answer()


class _Generators:
    """A basis of the solutions ``(c, q)`` of a parametric equation ``Dq +
    b*q == Sum(ci*qi)`` at the degrees done so far: for each element the
    constants ``c`` (``m`` of them), the partial solution ``q`` and the
    right hand side left, ``Sum(ci*qi) - (Dq + b*q)``, whose coefficients
    at the degrees done are zero.  The pairs ``(c, q)`` of the elements are
    linearly independent over the constants (:meth:`step` keeps them so), so
    that there are at most ``m`` of them plus one for each degree done (the
    homogeneous equation of one degree has a space of solutions of
    dimension at most one in a field without new constants)."""

    __slots__ = ('m', 'constants', 'solutions', 'rhs', 't')

    def __init__(self, m: int, constants: list[list[RationalFunction]], solutions: list[TowerPoly],
                 rhs: list[TowerPoly], t: Symbol) -> None:
        self.m: Final[int] = m
        self.constants: Final[list[list[RationalFunction]]] = constants
        self.solutions: Final[list[TowerPoly]] = solutions
        self.rhs: Final[list[TowerPoly]] = rhs
        self.t: Final[Symbol] = t

    @property
    def size(self) -> int:
        return len(self.constants)

    def padded(self) -> _Generators:
        """This basis, or a single zero element when it is empty."""
        if self.constants:
            return self
        zero = TowerPoly.zero(self.t)
        return _Generators(self.m, [[_ZERO]*self.m], [zero], [zero], self.t)

    @staticmethod
    def start(Q: Sequence[TowerPoly], above: FieldMatrix, t: Symbol) -> _Generators:
        """The constants allowed by the constraints ``above`` (their
        nullspace), with ``q == 0``."""
        m = len(Q)
        if above.rows:
            constants = [v.flat() for v in above.nullspace()]
        else:
            constants = [[_ONE if j == i else _ZERO for j in range(m)] for i in range(m)]
        rhs = [_combination(c, Q, t) for c in constants]
        return _Generators(m, constants, [TowerPoly.zero(t)]*len(constants), rhs, t)

    def step(self, W: Sequence[Sequence[RationalFunction]], h: Sequence[TowerPoly], images: Sequence[TowerPoly],
             DE: DifferentialExtension) -> _Generators:
        """The basis after one degree: ``W`` a basis of the constants
        ``(e, d)`` (``e`` the coordinates in this basis, ``d`` those of the
        new solutions ``h``, whose images under ``D + b`` are ``images``)
        solving the equation of the degree.  Rows reduced with ``e`` first:
        the rows with ``e != 0`` stay independent (their solutions differ
        from independent old ones by terms of a lower degree); of the rows
        with ``e == 0`` (homogeneous solutions of the degree) those whose
        solution is zero or a constant multiple of the first one are
        dropped."""
        s = self.size
        rows, pivots = FieldMatrix.from_rows(W, s + len(h)).reduced_rows()
        constants: list[list[RationalFunction]] = []
        solutions: list[TowerPoly] = []
        rhs: list[TowerPoly] = []
        homogeneous: list[TowerPoly] = []
        for row, pivot in zip(rows, pivots):
            e = [row.get(j, _ZERO) for j in range(s)]
            d = [row.get(s + j, _ZERO) for j in range(len(h))]
            q = _combination(d, h, self.t)
            c = [_ZERO]*self.m
            for ej, cj in zip(e, self.constants):
                if ej:
                    c = [a + ej*bj for a, bj in zip(c, cj)]
            solution = _combination(e, self.solutions, self.t) + q
            if solution.is_zero and not any(c):
                # no solution (the zero element of padded())
                continue
            if pivot >= s:
                # Dq + b*q == 0 at this degree: a constant multiple of an
                # earlier homogeneous solution adds nothing
                if any(_constant_ratio(q, q0, DE) for q0 in homogeneous):
                    continue
                homogeneous.append(q)
            constants.append(c)
            solutions.append(solution)
            rhs.append(_combination(e, self.rhs, self.t) - _combination(d, images, self.t))
        return _Generators(self.m, constants, solutions, rhs, self.t)

    def answer(self) -> tuple[list[TowerPoly], FieldMatrix]:
        """``(h, A)`` with ``A == [I | -C]``: ``c == C*d`` and ``q ==
        Sum(dj*hj)``; ``([], I)`` when only ``c == 0`` is left."""
        m, r = self.m, self.size
        if not r:
            return [], eye(m)
        entries: list[RationalFunction] = []
        for i in range(m):
            entries.extend(_ONE if j == i else _ZERO for j in range(m))
            entries.extend(-c[i] for c in self.constants)
        return list(self.solutions), FieldMatrix(m, m + r, entries)


def _combination(coefficients: Sequence[RationalFunction], polys: Sequence[TowerPoly], t: Symbol) -> TowerPoly:
    """``Sum(coefficients[j]*polys[j])``."""
    total = TowerPoly.zero(t)
    for c, p in zip(coefficients, polys):
        if c and not p.is_zero:
            total = total + p.mul_ground(c)
    return total


def _constant_ratio(p: TowerPoly, q: TowerPoly, DE: DifferentialExtension) -> bool:
    """Whether ``p/q`` is a constant (free of the generators of the
    tower)."""
    return not (p.as_element()/q.as_element()).has(*DE.T)


def _relation_nullspace(A: FieldMatrix, width: int) -> list[list[RationalFunction]]:
    """A basis of the constants ``v`` of length ``width`` with ``A*v ==
    0``; a matrix without rows (no relation) allows every ``v``."""
    if not A.rows:
        return [[_ONE if j == i else _ZERO for j in range(width)] for i in range(width)]
    if A.cols != width:
        raise RuntimeError('a relation matrix with %d columns for %d unknowns' % (A.cols, width))
    return [v.flat() for v in A.nullspace()]


def _all_coefficients_above(Q: Sequence[TowerPoly], low: int, DE: DifferentialExtension) -> FieldMatrix:
    """The constant system of ``Sum(ci*qi)`` having no term of degree
    ``low`` or more: a matrix with ``len(Q)`` columns (and no rows when the
    ``qi`` have degree below ``low``)."""
    m = len(Q)
    top = max((q.degree(DE.t) for q in Q if not q.is_zero), default=-1)
    if top < low:
        return zeros(0, m)
    M = FieldMatrix.from_function(top - low + 1, m, lambda i, j: Q[j].nth(low + i))
    A, _ = constant_system(M, zeros(M.rows, 1), DE)
    return A


def prde_cancel_tan(b0: TowerPoly, Q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                    ) -> tuple[list[TowerPoly], FieldMatrix]:
    """
    Parametric Poly Risch Differential Equation - Cancellation: Tangent case.

    Explanation
    ===========

    Given a derivation D on k[t], an integer ``n >= 0``, ``b0`` in k
    (a TowerPoly in DE.t of degree 0), and Q = [q1, ..., qm] in k[t]^m,
    with Dt/(t**2 + 1) == eta in k and sqrt(-1) not in k(t), return
    H = [h1, ..., hr] in k[t]^r and a matrix A with m + r columns and
    constant entries such that Dq + (b0 - n*eta*t)*q ==
    Sum(ci*qi, (i, 1, m)) has a solution q of degree at most n in
    k[t] with c1, ..., cm in Const(k) if and only if
    q == Sum(dj*hj, (j, 1, r)) with d1, ..., dr in Const(k) and
    (c1, ..., cm, d1, ..., dr) a solution of Ax == 0.

    As in cancel_tan(), ``n`` appears in the equation itself, so it
    must be a finite integer.

    This is the parametric analogue of cancel_tan()
    (``PolyRischDECancelTan``, Section 6.6 of Bronstein's book); the
    book gives no parametric counterpart, so this follows the pattern
    of the Section 7.1 cancellation discussion applied to the tangent
    projection: the remainders mod t**2 + 1 of any solution satisfy a
    parametric coupled differential system over k, and the quotients
    satisfy the same kind of equation with n - 2 in place of n, whose
    right hand side generators are the quotients by t**2 + 1 of the
    original generators and of the residuals of the coupled system's
    basis (their remainders cancel exactly on the constraint set, so
    dropping them is what makes the recursion's generators
    polynomial).  The recursion takes one generator for each element of
    a basis of the constants (c, e) the coupled system allows, rather
    than all of them, whose number tripled every two degrees.

    When sqrt(-1) is in k (``I`` in b0, the qi or the derivations of the
    tower), the coupled system does not apply (it takes real and
    imaginary parts by conjugation); t - sqrt(-1) is then a special
    polynomial of degree one over k, and the projection at t == sqrt(-1)
    (:func:`~.cancellation.prde_cancel_tan_projected`) answers instead.
    """
    # Delayed import, since cde imports this module at the module
    # level.
    from .cde import param_coupled_DE_system
    from .cancellation import field_has_i, prde_cancel_tan_projected

    m = len(Q)
    if is_oo(n):
        raise ValueError("n must be a finite integer in "
            "prde_cancel_tan().")
    b0 = _in_t(b0, DE)
    Q = [_in_t(q, DE) for q in Q]
    if n > 0 and field_has_i(DE, b0, *Q):
        return prde_cancel_tan_projected(b0, Q, n, DE)

    if n < 0:
        # Only the trivial zero solution is possible: constrain
        # Sum(ci*qi) == 0.
        if all(qi.is_zero for qi in Q):
            return ([], zeros(1, m))
        N = max(qi.degree(DE.t) for qi in Q)
        M = FieldMatrix.from_function(N + 1, m, lambda i, j: Q[j].nth(i))
        A, _ = constant_system(M, zeros(M.rows, 1), DE)
        return ([], A)

    if n == 0:
        # q is in k, so Dq + b0*q is in k: the coefficients of t**j
        # for j >= 1 of Sum(ci*qi) must vanish, and the constant
        # coefficients give a parametric Risch differential equation
        # over k.
        with DecrementLevel(DE):
            b0a, b0d = frac_in(b0.as_element(), DE.t)
            Qy = [frac_in(qi.nth(0), DE.t) for qi in Q]
            f, A0 = param_rischDE(b0a, b0d, Qy, DE)
        H = [TowerPoly.from_element_strict(_el(fa, fd), DE.t) for fa, fd in f]
        r = len(H)
        A = A0
        N = max(qi.degree(DE.t) for qi in Q)
        if N > 0:
            M = FieldMatrix.from_function(N, m, lambda i, j: Q[j].nth(i + 1))
            Ac, _ = constant_system(M, zeros(M.rows, 1), DE)
            A = A.col_join(Ac.row_join(zeros(Ac.rows, r)))
        return (H, A)

    eta = DE.d.exquo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
    p = TowerPoly.from_list([1, 0, 1], DE.t)
    tf = RationalFunction.generator(DE.t)
    b = _poly(b0.as_element() - eta*tf*n, DE)

    # Project mod t - sqrt(-1): with c1i*t + c0i the remainder of qi
    # by p, the remainder u + v*t of any solution satisfies the
    # parametric coupled system Du + b0*u + n*eta*v == Sum(ci*c0i),
    # Dv - n*eta*u + b0*v == Sum(ci*c1i) over k.
    divs = [qi.div(p) for qi in Q]
    with DecrementLevel(DE):
        G = [(frac_in(rem.nth(0), DE.t), frac_in(rem.nth(1), DE.t))
            for _, rem in divs]
        R, An = param_coupled_DE_system(frac_in(b0.as_element(), DE.t),
            frac_in(-eta*n, DE.t), G, DE)
        Re = [(_el(ua, ud), _el(va, vd)) for (ua, ud), (va, vd) in R]
    rp = [_poly(ue + ve*tf, DE) for ue, ve in Re]

    # h == (q - Sum(ej*rj))/p satisfies the same kind of equation with
    # b0 unchanged (b + Dp/p == b0 - (n - 2)*eta*t) and bound n - 2,
    # with generators the quotients by p of the qi and of the
    # residuals -(D(rj) + b*rj); the remainders of the combined right
    # hand side cancel exactly by the An constraints.  The generators are
    # those of a basis w == (c, e) of the constants An allows (gaps round,
    # task EP): SymPy's recursion took the m + r quotients as they are,
    # tripling their number every two degrees (483 h for n == 8).
    t = DE.t
    quotients = [quo for quo, _ in divs]
    residuals = [-((derivation(rj, DE) + b*rj).div(p)[0]) for rj in rp]
    W = _relation_nullspace(An, m + len(rp)) or [[_ZERO]*(m + len(rp))]
    Qnew = [_combination(w[:m], quotients, t) + _combination(w[m:], residuals, t) for w in W]
    H2, M2 = prde_cancel_tan(b0, Qnew, n - 2, DE)
    H = [_combination(w[m:], rp, t) for w in W] + [p*h for h in H2]
    # the columns c, w, d: c == Sum(wk*c(wk)), and M2 on (w, d)
    s, r2 = len(W), len(H2)
    entries: list[RationalFunction] = []
    for i in range(m):
        entries.extend(_ONE if j == i else _ZERO for j in range(m))
        entries.extend(-w[i] for w in W)
        entries.extend([_ZERO]*r2)
    M = FieldMatrix(m, m + s + r2, entries)
    if M2.rows:
        M = M.col_join(zeros(M2.rows, m).row_join(M2))
    return (H, M)


def param_poly_rischDE(a: TowerPoly, b: TowerPoly, q: list[TowerPoly], n: Degree, DE: DifferentialExtension
                       ) -> tuple[list[TowerPoly], FieldMatrix]:
    """Polynomial solutions of a parametric Risch differential equation.

    Explanation
    ===========

    Given a derivation D in k[t], a, b in k[t] relatively prime, and q
    = [q1, ..., qm] in k[t]^m, return h = [h1, ..., hr] in k[t]^r and
    a matrix A with m + r columns and entries in Const(k) such that
    a*Dp + b*p = Sum(ci*qi, (i, 1, m)) has a solution p of degree <= n
    in k[t] with c1, ..., cm in Const(k) if and only if p = Sum(dj*hj,
    (j, 1, r)) where d1, ..., dr are in Const(k) and (c1, ..., cm,
    d1, ..., dr) is a solution of Ax == 0.

    This implements the polynomial parametric RDE procedure of Section 7.1
    of Bronstein's book; there is no single corresponding pseudocode
    function.
    """
    a, b = _in_t(a, DE), _in_t(b, DE)
    q = [_in_t(qi, DE) for qi in q]
    m = len(q)
    if n < 0:
        # Only the trivial zero solution is possible.
        # Find relations between the qi.
        if all(qi.is_zero for qi in q):
            return [], zeros(1, m)  # No constraints.

        N = max(qi.degree(DE.t) for qi in q)
        M = FieldMatrix.from_function(N + 1, m, lambda i, j: q[j].nth(i))
        A, _ = constant_system(M, zeros(M.rows, 1), DE)

        return [], A

    if a.is_ground:
        # Normalization: a = 1.
        lc = a.LC()
        b, q = b.exquo_ground(lc), [qi.exquo_ground(lc) for qi in q]

        if not b.is_zero and (DE.case == 'base' or
                b.degree() > max(0, DE.d.degree() - 1)):
            return prde_no_cancel_b_large(b, q, n, DE)

        elif ((b.is_zero or b.degree() < DE.d.degree() - 1)
                and (DE.case == 'base' or DE.d.degree() >= 2)):
            return prde_no_cancel_b_small(b, q, n, DE)

        elif (DE.d.degree() >= 2 and
              b.degree() == DE.d.degree() - 1 and
              _no_cancel_equal_applies(b, n, DE)):
            return prde_no_cancel_b_equal(b, q, n, DE)

        else:
            # Cancellation cases: the branches above leave b in k for a
            # linear t (deg(Dt) <= 1), and deg(b) == deg(Dt) - 1 with
            # -lc(b)/lc(Dt) == n (a positive integer) for a nonlinear t.
            if DE.case in ('primitive', 'exp', 'other_linear'):
                # other_linear (Dt == a*t + b0): the same descent (task 5)
                return prde_cancel_liouvillian(b, q, n, DE)
            elif DE.case == 'tan':
                # The branches above leave a hypertangent t here only
                # with deg(b) == 1 and -lc(b)/eta == n, a positive
                # integer (_no_cancel_equal_applies()): b == b0 - n*eta*t
                # with b0 == b.nth(0) in k is the general cancellation
                # case, with sqrt(-1) in k or not (prde_cancel_tan()).
                eta = DE.d.exquo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
                if is_oo(n) or b.degree(DE.t) != 1 or not (b.nth(1) + eta*n).is_zero:
                    raise RuntimeError("param_poly_rischDE() reached the "
                        "tangent cancellation case with b != b0 - n*eta*t.")
                return prde_cancel_tan(TowerPoly.ground(b.nth(0), DE.t), q, n, DE)
            else:
                # A nonlinear monomial: the projection at a constant root
                # of Dt, the linear differential equation of the leading
                # coefficient over C(x), the projection at a special point
                # in k (cancellation.prde_cancel_nonlinear); Section 6.6 has
                # the hypertangent case only.
                from .cancellation import prde_cancel_nonlinear
                return prde_cancel_nonlinear(b, q, n, DE)

    # else: deg(a) > 0

    # Iterate SPDE as long as possible cumulating coefficient
    # and terms for the recovery of original solutions.
    alpha, beta = TowerPoly.one(DE.t), [TowerPoly.zero(DE.t)]*m
    d = TowerPoly.one(DE.t)
    while n >= 0:  # and a, b relatively prime
        a, b, q, r, n = prde_spde(a, b, q, n, DE)
        beta = [betai + alpha*ri for betai, ri in zip(beta, r)]
        alpha *= a
        # Solutions p of a*Dp + b*p = Sum(ci*qi) correspond to
        # solutions alpha*p + Sum(ci*betai) of the initial equation.
        d = a.gcd(b)
        if not d.is_ground:
            break

    # a*Dp + b*p = Sum(ci*qi) may have a polynomial solution
    # only if the sum is divisible by d.

    qq, M = poly_linear_constraints(q, d)
    # qq = [qq1, ..., qqm] where qqi = qi.quo(d).
    # M is a matrix with m columns an entries in k.
    # Sum(fi*qi, (i, 1, m)), where f1, ..., fm are elements of k, is
    # divisible by d if and only if M*Matrix([f1, ..., fm]) == 0,
    # in which case the quotient is Sum(fi*qqi).

    A, _ = constant_system(M, zeros(M.rows, 1), DE)
    # A is a matrix with m columns and entries in Const(k).
    # Sum(ci*qqi) is Sum(ci*qi).quo(d), and the remainder is zero
    # for c1, ..., cm in Const(k) if and only if
    # A*Matrix([c1, ...,cm]) == 0.

    V = A.nullspace()
    # V = [v1, ..., vu] where each vj is a column matrix with
    # entries aj1, ..., ajm in Const(k).
    # Sum(aji*qi) is divisible by d with exact quotient Sum(aji*qqi).
    # Sum(ci*qi) is divisible by d if and only if ci = Sum(dj*aji)
    # (i = 1, ..., m) for some d1, ..., du in Const(k).
    # In that case, solutions of
    #     a*Dp + b*p = Sum(ci*qi) = Sum(dj*Sum(aji*qi))
    # are the same as those of
    #     (a/d)*Dp + (b/d)*p = Sum(dj*rj)
    # where rj = Sum(aji*qqi).

    if not V:  # No non-trivial solution.
        return [], eye(m)  # Could return A, but this has
                           # the minimum number of rows.

    Mqq = FieldMatrix.row_vector([qi.as_element() for qi in qq])  # A single row.
    r = [_poly((Mqq*vj).element(0), DE) for vj in V]  # [r1, ..., ru]

    # Solutions of (a/d)*Dp + (b/d)*p = Sum(dj*rj) correspond to
    # solutions alpha*p + Sum(Sum(dj*aji)*betai) of the initial
    # equation. These are equal to alpha*p + Sum(dj*fj) where
    # fj = Sum(aji*betai).
    Mbeta = FieldMatrix.row_vector([bi.as_element() for bi in beta])
    f = [_poly((Mbeta*vj).element(0), DE) for vj in V]  # [f1, ..., fu]

    #
    # Solve the reduced equation recursively.
    #
    g, B = param_poly_rischDE(a.quo(d), b.quo(d), r, n, DE)

    # g = [g1, ..., gv] in k[t]^v and and B is a matrix with u + v
    # columns and entries in Const(k) such that
    # (a/d)*Dp + (b/d)*p = Sum(dj*rj) has a solution p of degree <= n
    # in k[t] if and only if p = Sum(ek*gk) where e1, ..., ev are in
    # Const(k) and B*Matrix([d1, ..., du, e1, ..., ev]) == 0.
    # The solutions of the original equation are then
    # Sum(dj*fj, (j, 1, u)) + alpha*Sum(ek*gk, (k, 1, v)).

    # Collect solution components.
    h = f + [alpha*gk for gk in g]

    # Build combined relation matrix.
    # (built at once: joined a column at a time, the matrix was copied
    # each time)
    A = FieldMatrix.hstack([-eye(m), *V, zeros(m, len(g))])
    A = A.col_join(zeros(B.rows, m).row_join(B))

    return h, A


def _prde_normalized_solve(A: TowerPoly, B: TowerPoly, G: list[Fraction2], gamma: TowerPoly,
                           DE: DifferentialExtension, n: Optional[Degree] = None
                           ) -> tuple[list[Fraction2], FieldMatrix]:
    """
    Common tail of param_rischDE() and limited_integrate().

    Explanation
    ===========

    Given A, B in k[t] and G = [G1, ..., Gm] in k(t)^m with the equation
    A*Dp + B*p == Sum(ci*Gi, (i, 1, m)) already reduced (weakly
    normalized, denominators cleared), return h = [h1, ..., hr] in
    k(t)^r and a matrix C with entries in Const(k) such that solutions
    of the original problem are y == Sum(dj*hj, (j, 1, r))/1 with
    (c1, ..., cm, d1, ..., dr) in the nullspace of C, where the
    returned hj have already been divided by gamma.  If ``n`` is None,
    the degree bound is computed with bound_degree(); otherwise ``n``
    is used as a proven degree bound, avoiding bound_degree() entirely.
    """
    m = len(G)
    A, B, gamma = _in_t(A, DE), _in_t(B, DE), _in_t(gamma, DE)
    g = A.gcd(B)
    a, b = A.quo(g), B.quo(g)
    gs = [_in_t(gia, DE).cancel(_in_t(gid, DE)*g, include=True) for gia, gid in G]

    # a*Dp + b*p = Sum(ci*gi)  may have a polynomial solution
    # only if the sum is in k[t].

    q, M = prde_linear_constraints(a, b, gs, DE)

    # q = [q1, ..., qm] where qi in k[t] is the polynomial component
    # of the partial fraction expansion of gi.
    # M is a matrix with m columns and entries in k.
    # Sum(fi*gi, (i, 1, m)), where f1, ..., fm are elements of k,
    # is a polynomial if and only if M*Matrix([f1, ..., fm]) == 0,
    # in which case the sum is equal to Sum(fi*qi).

    M, _ = constant_system(M, zeros(M.rows, 1), DE)
    # M is a matrix with m columns and entries in Const(k).
    # Sum(ci*gi) is in k[t] for c1, ..., cm in Const(k)
    # if and only if M*Matrix([c1, ..., cm]) == 0,
    # in which case the sum is Sum(ci*qi).

    ## Reduce number of constants at this point

    V = M.nullspace()
    # V = [v1, ..., vu] where each vj is a column matrix with
    # entries aj1, ..., ajm in Const(k).
    # Sum(aji*gi) is in k[t] and equal to Sum(aji*qi) (j = 1, ..., u).
    # Sum(ci*gi) is in k[t] if and only is ci = Sum(dj*aji)
    # (i = 1, ..., m) for some d1, ..., du in Const(k).
    # In that case,
    #     Sum(ci*gi) = Sum(ci*qi) = Sum(dj*Sum(aji*qi)) = Sum(dj*rj)
    # where rj = Sum(aji*qi) (j = 1, ..., u) in k[t].

    if not V:  # No non-trivial solution
        return [], eye(m)

    Mq = FieldMatrix.row_vector([qi.as_element() for qi in q])  # A single row.
    r = [_poly((Mq*vj).element(0), DE) for vj in V]  # [r1, ..., ru]

    # Solutions of a*Dp + b*p = Sum(dj*rj) correspond to solutions
    # y = p/gamma of the initial equation with ci = Sum(dj*aji).

    if n is None:
        # bound_degree() raises NotImplementedError when it cannot decide
        # one of its structure-theorem queries, and we let that propagate.
        # Guessing a finite bound here instead (n = 5 from 2017 to 2026)
        # is unsound: solutions of degree above the guess are silently
        # lost, so a caller like is_deriv_in_field() can be tricked into
        # a false proof that an elementary integral is nonelementary.
        # Falling back to n == oo (as rischDE() does) is not an option
        # either, since the parametric no-cancellation and cancellation
        # algorithms iterate over range(n, ...), which requires a finite
        # bound.
        n = bound_degree(a, b, r, DE, parametric=True)

    h, relation_B = param_poly_rischDE(a, b, r, n, DE)

    # h = [h1, ..., hv] in k[t]^v and and B is a matrix with u + v
    # columns and entries in Const(k) such that
    # a*Dp + b*p = Sum(dj*rj) has a solution p of degree <= n
    # in k[t] if and only if p = Sum(ek*hk) where e1, ..., ev are in
    # Const(k) and B*Matrix([d1, ..., du, e1, ..., ev]) == 0.
    # The solutions of the original equation for ci = Sum(dj*aji)
    # (i = 1, ..., m) are then y = Sum(ek*hk, (k, 1, v))/gamma.

    ## Build combined relation matrix with m + u + v columns.

    # (built at once: joined a column at a time, the matrix was copied
    # each time, 15 of the 17 seconds of erf(x)*erf(2*x))
    relation = FieldMatrix.hstack([-eye(m), *V, zeros(m, len(h))])
    relation = relation.col_join(zeros(relation_B.rows, m).row_join(relation_B))

    ## Eliminate d1, ..., du.

    W = relation.nullspace()

    # W = [w1, ..., wt] where each wl is a column matrix with
    # entries blk (k = 1, ..., m + u + v) in Const(k).
    # The vectors (bl1, ..., blm) generate the space of those
    # constant families (c1, ..., cm) for which a solution of
    # the equation Dy + f*y == Sum(ci*Gi) exists. They generate
    # the space and form a basis except possibly when Dy + f*y == 0
    # is solvable in k(t}. The corresponding solutions are
    # y = Sum(blk'*hk, (k, 1, v))/gamma, where k' = k + m + u.

    v = len(h)
    items: list[RationalFunction] = []
    for wl in W:
        # excise the dj's
        entries = wl.flat()
        items.extend(entries[:m] + (entries[len(entries) - v:] if v else []))

    M = FieldMatrix(len(W), m + v, items)
    N = M.nullspace()

    # N = [n1, ..., ns] where the ni in Const(k)^(m + v) are column
    # vectors generating the space of linear relations between
    # c1, ..., cm, e1, ..., ev.

    C = FieldMatrix.from_rows([ni.flat() for ni in N])  # rows n1, ..., ns.

    return [hk.cancel(gamma, include=True) for hk in h], C


def param_rischDE(fa: TowerPoly, fd: TowerPoly, G: list[Fraction2], DE: DifferentialExtension
                  ) -> tuple[list[Fraction2], FieldMatrix]:
    """
    Solve a Parametric Risch Differential Equation: Dy + f*y == Sum(ci*Gi, (i, 1, m)).

    Explanation
    ===========

    Given a derivation D in k(t), f in k(t), and G
    = [G1, ..., Gm] in k(t)^m, return h = [h1, ..., hr] in k(t)^r and
    a matrix A with m + r columns and entries in Const(k) such that
    Dy + f*y = Sum(ci*Gi, (i, 1, m)) has a solution y
    in k(t) with c1, ..., cm in Const(k) if and only if y = Sum(dj*hj,
    (j, 1, r)) where d1, ..., dr are in Const(k) and (c1, ..., cm,
    d1, ..., dr) is a solution of Ax == 0.

    Elements of k(t) are tuples (a, d) with a and d in k[t].

    This chains together the parametric algorithms of Section 7.1 of
    Bronstein's book; the book does not give it as a single named
    pseudocode function.
    """
    fa, fd = _in_t(fa, DE), _in_t(fd, DE)
    q, (fa, fd) = weak_normalizer(fa, fd, DE)
    # Solutions of the weakly normalized equation Dz + f*z = q*Sum(ci*Gi)
    # correspond to solutions y = z/q of the original equation.
    gamma = q
    G = [(q*_in_t(ga, DE)).cancel(_in_t(gd, DE), include=True) for ga, gd in G]

    a, (ba, bd), G, hn = prde_normal_denom(fa, fd, G, DE)
    # Solutions q in k<t> of  a*Dq + b*q = Sum(ci*Gi) correspond
    # to solutions z = q/hn of the weakly normalized equation.
    gamma *= hn

    A, B, G, hs = prde_special_denom(a, ba, bd, G, DE)
    # Solutions p in k[t] of  A*Dp + B*p = Sum(ci*Gi) correspond
    # to solutions q = p/hs of the previous equation.
    gamma *= hs

    return _prde_normalized_solve(A, B, G, gamma, DE)


def limited_integrate_reduce(fa: TowerPoly, fd: TowerPoly, G: list[Fraction2], DE: DifferentialExtension
                             ) -> tuple[TowerPoly, TowerPoly, TowerPoly, Degree, Fraction2, list[Fraction2]]:
    """
    Simpler version of step 1 & 2 for the limited integration problem.

    Explanation
    ===========

    Given a derivation D on k(t) and f, g1, ..., gn in k(t), return
    (a, b, h, N, g, V) such that a, b, h in k[t], N is a non-negative integer,
    g in k(t), V == [v1, ..., vm] in k(t)^m, and for any solution v in k(t),
    c1, ..., cm in C of f == Dv + Sum(ci*wi, (i, 1, m)), p = v*h is in k<t>, and
    p and the ci satisfy a*Dp + b*p == g + Sum(ci*vi, (i, 1, m)).  Furthermore,
    if S1irr == Sirr, then p is in k[t], and if t is nonlinear or Liouvillian
    over k, then deg(p) <= N.

    S1irr == Sirr holds for the primitive, hyperexponential and hypertangent
    monomials and for the linear monomials Dt == eta*t + beta ('other_linear':
    Sirr is empty or {t - a0} with t - a0 hyperexponential, see
    :mod:`.specials`); for those the special part hs is the lcm of the
    special parts of the denominators.  For a nonlinear monomial it holds when
    its special polynomials are known to be of degree one and of the first
    kind (:func:`~.specials.degree_one_special_primes`), and
    ``NotImplementedError`` is raised otherwise.

    The degree bound is N == deg(hn) + deg(hs) + max(0, 1 - deg(Dt) - mu),
    mu the least order at infinity of f and the wi, for the nonlinear and the
    Liouvillian monomials (the book's).  For a linear monomial which is not
    Liouvillian (the book calls bound_degree() there), deg(Dq) >= deg(q) - 1
    for every q in k[t] (see :mod:`.specials`), so deg(Dv) >= deg(v) - 1 for
    the polynomial part of v and N == deg(hn) + deg(hs) + max(0, 1 - mu), the
    bound of the primitive case, holds: a bound which is one more than the
    book's when t - a0 is hyperexponential, chosen because it needs no
    differential equation over k to be solved.

    This is ``LimitedIntegrateReduce`` from Section 7.2 of Bronstein's
    book.
    """
    fa, fd = _in_t(fa, DE), _in_t(fd, DE)
    G = [(_in_t(ga, DE), _in_t(gd, DE)) for ga, gd in G]
    dn, ds = splitfactor(fd, DE)
    E = [splitfactor(gd, DE) for _, gd in G]
    En = [e for e, _ in E]
    Es = [s for _, s in E]
    c = _lcm_polys(En, dn)  # lcm(dn, en1, ..., enm)
    hn = c.gcd(c.diff(DE.t))
    a = hn
    b = -derivation(hn, DE)
    N = 0

    # These are the cases where we know that S1irr = Sirr
    if DE.case == 'other_nonlinear':
        # raises NotImplementedError when the special polynomials are not
        # known to be of degree one and of the first kind
        from .specials import degree_one_special_primes
        degree_one_special_primes(DE, fa, fd, *[g for pair in G for g in pair])
    hs = _lcm_polys(Es, ds)  # lcm(ds, es1, ..., esm)
    a = hn*hs
    b -= (hn*derivation(hs, DE)).quo(hs)
    mu = min([order_at_oo(fa, fd, DE.t)] + [order_at_oo(ga, gd, DE.t) for
        ga, gd in G])
    # deg(Dt) == 1 for the linear monomials which are not Liouvillian, for
    # which deg(Dq) >= deg(q) - 1 only (see the docstring)
    delta = 0 if DE.case == 'other_linear' else DE.d.degree(DE.t)
    N = hn.degree(DE.t) + hs.degree(DE.t) + max(0, 1 - delta - mu)

    V = [(-a*hn*ga).cancel(gd, include=True) for ga, gd in G]
    # Note: the first component is hn, not a.  Both editions of the book
    # return a here, but that does not satisfy the stated contract when
    # hs != 1: from v == p/a, the original equation multiplied by a**2
    # gives a*Dp - Da*p == a**2*f - Sum(ci*a**2*wi), and dividing through
    # by hs (which divides Da exactly, since hs is special) gives
    # hn*Dp + b*p == a*hn*f - Sum(ci*a*hn*wi) with the b and right hand
    # sides constructed above.
    return (hn, b, a, N, (a*hn*fa).cancel(fd, include=True), V)


def limited_integrate(fa: TowerPoly, fd: TowerPoly, G: list[Fraction2], DE: DifferentialExtension
                      ) -> Optional[tuple[Fraction2, list[RationalFunction]]]:
    """
    Solves the limited integration problem:  f = Dv + Sum(ci*wi, (i, 1, n))

    This implements the limited integration procedure of Section 7.2 of
    Bronstein's book (there is no single corresponding pseudocode
    function).
    """
    fa, fd = _in_t(fa, DE), _in_t(fd, DE)
    fa, fd = fa.mul_ground(fd.LC().invert()), fd.monic()
    # Reduction to a polynomial problem (LimitedIntegrateReduce, Section
    # 7.2): for any solution v in k(t), c1, ..., cm in Const(k) of
    # f == Dv + Sum(ci*wi), p == v*h is in k[t] and satisfies
    # A*Dp + b*p == g + Sum(ci*vi) with deg(p) <= N.
    A, b, h, N, g, V = limited_integrate_reduce(fa, fd, G, DE)
    # Solve the parametric problem with right hand sides [g] + V.
    # Solutions of the original problem correspond to parametric
    # solutions whose g-coefficient is 1.  N is a proven degree bound,
    # so bound_degree() is not needed.
    Q = [g] + V
    hs, C = _prde_normalized_solve(A, b, Q, h, DE, n=N)
    W = [w for w in C.nullspace() if w.element(0)]
    if not W:
        return None
    # we can take any vector from W; take W[0], scaled so that the
    # g-coefficient is 1
    # TODO: If W[0][0] contains symbolic constants, it can vanish for
    # special values of them, making the result valid only generically;
    # a different nullspace vector may serve those special values, and
    # the correct result would be a Piecewise over the corresponding
    # conditions.
    w = (W[0]/W[0].element(0)).flat()
    r = len(hs)
    m = len(w) - r - 1
    constants = w[1: m + 1]
    y = _ZERO
    for i in range(r):
        y = y + w[m + 1 + i]*_el(hs[i][0], hs[i][1])
    Ya, Yd = frac_in(y, DE.t)
    lc = Yd.LC().invert()
    return (Ya.mul_ground(lc), Yd.mul_ground(lc)), constants


def is_deriv_in_field(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension) -> Optional[Fraction2]:
    """
    Checks if f can be written as the derivative of an element of k(t).

    Explanation
    ===========

    f in k(t) is the derivative of an element of k(t) if there exists v in
    k(t) such that f == Dv.  Either returns (va, vd), with va, vd in k[t]
    such that f == D(va/vd), or None, which means that f is not the
    derivative of an element of k(t).  Note that v is determined only up
    to an additive constant.

    This is the in-field integration problem from Section 5.12 of
    Bronstein's book (the "Recognizing Derivatives" subsection; neither
    edition gives it as named pseudocode).  It is solved here as the
    special case of the limited integration problem (Section 7.2) with an
    empty list of special elements.

    See also
    ========
    limited_integrate, is_log_deriv_k_t_radical_in_field
    """
    A = limited_integrate(fa, fd, [], DE)
    if A is None:
        return None
    (va, vd), _ = A
    return (va, vd)


def _solve_c1(ps: Sequence[RationalFunction], qs: Sequence[RationalFunction]) -> Optional[RationalFunction]:
    """The solution ``c1`` of the linear equations ``ps[i] - c1*qs[i] ==
    0`` when it exists and is unique (SymPy's ``solve(eqs, c1)``)."""
    c: Optional[RationalFunction] = None
    for p, q in zip(ps, qs):
        if q:
            c = p/q
            break
    if c is None:
        return None
    for p, q in zip(ps, qs):
        if not (p - c*q).is_zero:
            return None
    return c


def _rational_solution(c: Optional[RationalFunction]) -> Optional[tuple[int, int]]:
    """The numerator and the denominator of a rational ``c1``."""
    if c is None:
        return None
    q = c.as_fraction()
    if q is None:
        return None
    return q.numerator, q.denominator


def parametric_log_deriv_heu(fa: TowerPoly, fd: TowerPoly, wa: TowerPoly, wd: TowerPoly, DE: DifferentialExtension,
                             c1: Optional[Symbol] = None) -> Optional[tuple[int, int, RationalFunction]]:
    """
    Parametric logarithmic derivative heuristic.

    Explanation
    ===========

    Given a derivation D on k[t], f in k(t), and a hyperexponential monomial
    theta over k(t), raises either NotImplementedError, in which case the
    heuristic failed, or returns None, in which case it has proven that no
    solution exists, or returns a solution (n, m, v) of the equation
    n*f == Dv/v + m*Dtheta/theta, with v in k(t)* and n, m in ZZ with n != 0.

    If this heuristic fails, the structure theorem approach will need to be
    used.

    The argument w == Dtheta/theta

    This is ``ParametricLogarithmicDerivative`` from Section 7.3 of
    Bronstein's book.
    """
    # Note: ideally the code here should let n = 1 whenever possible, as the
    # check in special_denom() only succeeds in that case.
    fa, fd, wa, wd = _in_t(fa, DE), _in_t(fd, DE), _in_t(wa, DE), _in_t(wd, DE)

    # Special case when f and w are rational numbers (not in the book, but
    # this fails this heuristic and comes up often enough to add here). In
    # this case, we can set z = 0.
    f = _el(fa, fd).as_fraction()
    w = _el(wa, wd).as_fraction()
    if f is not None and w is not None:
        if f == 0 and w == 0:
            # Any n works: n*0 == Dv/v + m*0 with v == 1, m == 0.
            return (1, 0, _ONE)
        # solve n*x = m*y in integers, i.e., n=y, m=x (after dividing through
        # by gcd(x, y))
        x = f.numerator*w.denominator
        y = w.numerator*f.denominator
        g = igcd(x, y)
        x //= g
        y //= g
        n = y
        m = x
        if n == 0:
            return None
        if n < 0:
            n = -n
            m = -m
        return (n, m, _ONE)

    p, a = fa.div(fd)
    q, b = wa.div(wd)

    B = max(0, DE.d.degree(DE.t) - 1)
    C = max(p.degree(DE.t), q.degree(DE.t))

    if q.degree(DE.t) > B:
        s = _rational_solution(_solve_c1([p.nth(i) for i in range(B + 1, C + 1)],
                                         [q.nth(i) for i in range(B + 1, C + 1)]))
        if s is None:
            # deg(q) > B, no solution for c.
            return None

        M, N = s

        nfmwa = (fa*wd).mul_ground(N) - (wa*fd).mul_ground(M)
        nfmwd = fd*wd
        Qv = is_log_deriv_k_t_radical_in_field(nfmwa, nfmwd, DE, 'auto')
        if Qv is None:
            # (N*f - M*w) is not the logarithmic derivative of a k(t)-radical.
            return None

        Q, v = Qv

        if Q == 0 or v.is_zero:
            return None

        return (Q*N, Q*M, v)

    if p.degree(DE.t) > B:
        return None

    # SymPy multiplies l by lcm(lc(fd), lc(wd)), a constant of k, which
    # scales r1 and r2 below alike and leaves c1 unchanged.
    l = fd.monic().lcm(wd.monic())
    ln, ls = splitfactor(l, DE)
    z = ls*ln.gcd(ln.diff(DE.t))

    if z.degree(DE.t) < 1:
        # The residue equations below would be vacuous, so the heuristic
        # cannot determine the candidate for m/n from them ("failed" in
        # Bronstein's ParametricLogarithmicDerivative).  Solutions may well
        # exist, e.g. f == -1 + 1/(x + 1), w == 1 has the solution
        # (1, -1, x + 1), so returning None here (proven no solution) would
        # be wrong.
        if DE.case == 'base':
            # At the base level, Dv/v is a proper fraction for any
            # v in k(x)*, so n*f == Dv/v + m*w requires the polynomial
            # parts to cancel exactly: n*p == m*q.  This determines
            # c1 == m/n == p/q (a constant), and the rest is decided by
            # is_log_deriv_k_t_radical_in_field(), so this case is
            # complete.
            if q.is_zero:
                if not p.is_zero:
                    # n*p == 0 forces n == 0, which is not allowed.
                    return None
                # p == q == 0: m/n is not determined by the polynomial
                # parts; this needs the structure theorems.
                raise NotImplementedError("parametric_log_deriv_heu() "
                    "heuristic failed: the full parametric logarithmic "
                    "derivative problem (using the structure theorems) is "
                    "not yet implemented.")
            if p.is_zero:
                Mi, Ni = 0, 1
            else:
                if p.mul_ground(q.LC()) != q.mul_ground(p.LC()):
                    # p is not a constant multiple of q, so n*p == m*q has
                    # no solution with n != 0.
                    return None
                cc = (p.LC()/q.LC()).as_fraction()
                if cc is None:
                    # If cc contains symbolic constants, it may be
                    # rational only for special values of them (a
                    # condition like "y in QQ" that is not expressible
                    # as a Piecewise relational); None here is correct
                    # generically and at worst yields a false
                    # nonelementary proof at those values, never a
                    # wrong antiderivative, so no Piecewise handling is
                    # needed.
                    return None
                Mi, Ni = cc.numerator, cc.denominator

            nfmwa = (fa*wd).mul_ground(Ni) - (wa*fd).mul_ground(Mi)
            nfmwd = fd*wd
            Qv = is_log_deriv_k_t_radical_in_field(nfmwa, nfmwd, DE)
            if Qv is None:
                # (N*f - M*w) is not the logarithmic derivative of a
                # k(t)-radical.
                return None

            Q, v = Qv

            if Q == 0 or v.is_zero:
                return None

            return (Q*Ni, Q*Mi, v)

        raise NotImplementedError("parametric_log_deriv_heu() heuristic "
            "failed: the full parametric logarithmic derivative problem "
            "(using the structure theorems) is not yet implemented.")

    u1, r1 = (fa*l.quo(fd)).div(z)  # (l*f).div(z)
    u2, r2 = (wa*l.quo(wd)).div(z)  # (l*w).div(z)

    s = _rational_solution(_solve_c1([r1.nth(i) for i in range(z.degree(DE.t))],
                                     [r2.nth(i) for i in range(z.degree(DE.t))]))
    if s is None:
        # deg(q) <= B, no solution for c.
        return None

    M, N = s

    nfmwa = (fa*wd).mul_ground(N) - (wa*fd).mul_ground(M)
    nfmwd = fd*wd
    Qv = is_log_deriv_k_t_radical_in_field(nfmwa, nfmwd, DE)
    if Qv is None:
        # (N*f - M*w) is not the logarithmic derivative of a k(t)-radical.
        return None

    Q, v = Qv

    if Q == 0 or v.is_zero:
        return None

    return (Q*N, Q*M, v)


def _term_element(e: Optional[Expr]) -> RationalFunction:
    """A term of the structure theorems (a generator or the argument of a
    generator) as an element."""
    if e is None:
        raise NotImplementedError("The structure theorems need the "
            "arguments of the monomials of the tower (DE.extargs).")
    return RationalFunction.from_expr(e)


def _term_expr(e: Optional[Expr]) -> Expr:
    if e is None:
        raise NotImplementedError("The structure theorems need the "
            "arguments of the monomials of the tower (DE.extargs).")
    return e


_I_EL = RationalFunction.generator(I)


class _Generator:
    """
    A monomial ``t_i`` of the tower as a generator of the structure
    theorems: ``kind`` is 'exp' (``t_i == exp(a_i)``), 'log' (``t_i ==
    log(a_i)``), or, when sqrt(-1) is in the field, 'tan' (``t_i ==
    tan(a_i)``, through ``theta_i == exp(2*I*a_i) == (1 + I*t_i)/(1 -
    I*t_i)``, a hyperexponential generator of the same field) and 'atan'
    (``t_i == atan(a_i)``, through ``2*I*t_i == log((1 + I*a_i)/(1 -
    I*a_i))``, a logarithmic one).  The parts are the logarithmic
    derivatives of the multiplicative terms, i.e. the derivatives of the
    additive ones: ``D(additive) == D(multiplicative)/multiplicative``.

    ``argument`` is the ``a_i`` when ``DE.extargs`` does not give it (a
    monomial which is not labeled, or labeled without its argument; see
    :func:`_unlabeled_generator`), and a logarithmic generator with
    ``scale == n`` stands for ``n*t_i == log(a_i)`` (``n*Dt_i ==
    Da_i/a_i``).
    """

    __slots__ = ('kind', 'index', 'argument', 'scale')

    def __init__(self, kind: str, index: int, argument: Optional[RationalFunction] = None, scale: int = 1) -> None:
        self.kind: Final[str] = kind
        self.index: Final[int] = index
        self.argument: Final[Optional[RationalFunction]] = argument
        self.scale: Final[int] = scale

    def _argument(self, DE: DifferentialExtension) -> Expr:
        if self.argument is not None:
            return self.argument.as_expr()
        return _term_expr(_extarg(DE, self.index))

    def _argument_element(self, DE: DifferentialExtension) -> RationalFunction:
        if self.argument is not None:
            return self.argument
        return _term_element(_extarg(DE, self.index))

    def part(self, DE: DifferentialExtension) -> RationalFunction:
        i = self.index
        if self.kind == 'exp':
            return DE.D[i].quo(TowerPoly.monomial(DE.T[i], 1)).as_element()
        if self.kind == 'log':
            return DE.D[i].as_element()*self.scale
        if self.kind == 'tan':
            return DE.D[i].quo(TowerPoly.from_list([1, 0, 1], DE.T[i])).as_element()*_I_EL*2
        return DE.D[i].as_element()*_I_EL*2

    def additive(self, DE: DifferentialExtension) -> Expr:
        """The logarithm of the multiplicative term (up to a constant)."""
        if self.kind == 'exp':
            return self._argument(DE)
        if self.kind == 'log':
            return mul(Integer(self.scale), DE.T[self.index])
        if self.kind == 'tan':
            return mul(Integer(2), I, self._argument(DE))
        return mul(Integer(2), I, DE.T[self.index])

    def additive_element(self, DE: DifferentialExtension) -> RationalFunction:
        if self.kind == 'exp':
            return self._argument_element(DE)
        if self.kind == 'log':
            return RationalFunction.generator(DE.T[self.index])*self.scale
        if self.kind == 'tan':
            return self._argument_element(DE)*_I_EL*2
        return RationalFunction.generator(DE.T[self.index])*_I_EL*2

    def multiplicative_element(self, DE: DifferentialExtension) -> RationalFunction:
        """The exponential of the additive term (up to a constant), an
        element of the field."""
        if self.kind == 'exp':
            return RationalFunction.generator(DE.T[self.index])
        if self.kind == 'log':
            return self._argument_element(DE)
        a = RationalFunction.generator(DE.T[self.index]) if self.kind == 'tan' else \
            self._argument_element(DE)
        return (a*_I_EL + 1)/(1 - a*_I_EL)

    def multiplicative(self, DE: DifferentialExtension) -> Expr:
        if self.kind == 'exp':
            return DE.T[self.index]
        if self.kind == 'log':
            return self._argument(DE)
        return self.multiplicative_element(DE).as_expr()


def _extarg(DE: DifferentialExtension, i: int) -> Optional[Expr]:
    """The argument of the monomial ``DE.T[i]`` given by ``DE.extargs``."""
    return DE.extargs[i - 1] if 0 < i <= len(DE.extargs) else None


class _AtLevel:
    """A context manager putting the tower at the level of ``DE.T[i]``
    (below the current one)."""

    __slots__ = ('DE', 'steps')

    def __init__(self, DE: DifferentialExtension, i: int) -> None:
        self.DE: Final[DifferentialExtension] = DE
        self.steps: Final[int] = len(DE.T) + DE.level - i

    def __enter__(self) -> None:
        for _ in range(self.steps):
            self.DE.decrement_level()

    def __exit__(self, exc_type: Optional[type[BaseException]], exc_value: Optional[BaseException],
                 traceback: Optional[TracebackType]) -> None:
        for _ in range(self.steps):
            self.DE.increment_level()


def _unlabeled_generator(DE: DifferentialExtension, i: int, has_i: bool) -> Optional[_Generator]:
    """
    The generator of the structure theorems for the monomial ``t ==
    DE.T[i]`` whose argument is not known (not labeled in ``DE.exts``, or
    labeled 'exp' or 'log' without ``DE.extargs``), ``None`` when it does
    not contribute; ``NotImplementedError`` when that is not decided.

    The structure theorems describe ``D(K) & LD_QQ(K)`` (the elements
    which are derivatives and logarithmic derivatives of radicals at the
    same time).  For ``t`` over ``k`` and ``Du == Dv/(n*v)`` with ``u``,
    ``v`` in ``k(t)``: the normal poles cancel, and

    - ``t`` primitive: ``u == c*t + u0`` with a constant ``c`` and ``u0``,
      ``v`` in ``k``, so ``c*Dt + Du0`` is in ``LD_QQ(k)``.  When ``n*Dt ==
      Da/a`` for some ``a`` in ``k`` (Section 5.12, in-field recognition)
      ``t`` is ``log(a)/n`` up to a constant: a logarithmic generator.
      When ``Dt`` has no elementary integral over ``k``
      (:func:`~.parametric.elementary_space`) ``c == 0`` (otherwise ``Dt
      == (Dv/(n*v) - Du0)/c`` would have one): no contribution.
    - ``t`` hyperexponential, ``Dt == eta*t``: ``u == u0`` and ``v ==
      w*t**m`` with ``u0``, ``w`` in ``k``, so ``Du0 - (m/n)*eta`` is in
      ``LD_QQ(k)``.  When ``eta == Da`` for some ``a`` in ``k`` (Section
      5.12, :func:`is_deriv_in_field`) ``t`` is ``exp(a)`` up to a
      constant: an exponential generator.  When ``eta`` has no elementary
      integral over ``k``, ``m == 0``: no contribution.
    - ``t`` hypertangent with sqrt(-1) not in the field: no contribution
      (as in Corollary 9.3.2 of Bronstein's book, ``v == w*(t**2 +
      1)**m`` and ``Dv/v`` has the term ``2*m*eta*t``).

    The cases in between (an elementary integral which is not of these
    forms, such as ``Dt == 1/(x**2 + 1)``) raise ``NotImplementedError``.
    """
    case = DE.cases[i]
    t = DE.T[i]
    if case == 'tan' and not has_i:
        return None
    if case == 'primitive':
        beta = DE.D[i].as_element()
        with _AtLevel(DE, i - 1):
            radical = is_log_deriv_k_t_radical_in_field(*frac_in(beta, DE.t, cancel=True), DE)
            if radical is not None:
                n, a = radical
                return _Generator('log', i, argument=a, scale=n)
            from .parametric import elementary_space
            if elementary_space(beta, [], DE) is None:
                return None
        raise NotImplementedError("The structure theorems over the primitive monomial %s (D%s == %s), whose "
                                  "derivative has an elementary integral but is not the logarithmic derivative "
                                  "of a radical, are not implemented." % (t, t, beta.as_expr()))
    if case == 'exp':
        eta = DE.D[i].quo(TowerPoly.monomial(t, 1)).as_element()
        with _AtLevel(DE, i - 1):
            found = is_deriv_in_field(*frac_in(eta, DE.t, cancel=True), DE)
            if found is not None:
                return _Generator('exp', i, argument=_el(*found))
            from .parametric import elementary_space
            if elementary_space(eta, [], DE) is None:
                return None
        raise NotImplementedError("The structure theorems over the hyperexponential monomial %s (D%s/%s == %s), "
                                  "whose logarithmic derivative has an elementary integral but is not a "
                                  "derivative, are not implemented." % (t, t, t, eta.as_expr()))
    raise NotImplementedError("The structure theorems need every monomial of the tower labeled as 'exp', 'log', "
                              "'tan' or 'atan' in DE.exts, or primitive or hyperexponential: %s (D%s == %s) is "
                              "not." % (t, t, DE.D[i].as_expr()))


def _log_generators(DE: DifferentialExtension, E: Sequence[int], L: Sequence[int], T: Sequence[int],
                    A: Sequence[int], has_i: bool) -> list[_Generator]:
    """The generators of the structure theorems for logarithmic
    derivatives, in the order E, L (and T, A when sqrt(-1) is in the
    field): Theorem 9.3.1 of Bronstein's book over the presentation of the
    field in which the hypertangent and arc-tangent monomials are
    replaced by the hyperexponential ``exp(2*I*a_i)`` and the logarithm
    ``2*I*atan(a_i)``; with sqrt(-1) not in the field they do not
    contribute (Corollary 9.3.2 (i) and (ii)).  Then the monomials which
    are not labeled, or whose argument is not given, at or below the
    current level (:func:`_unlabeled_generator`)."""
    known = [i for i in E if _extarg(DE, i) is not None]
    gens = [_Generator('exp', i) for i in known] + \
        [_Generator('log', i) for i in L if _extarg(DE, i) is not None]
    if has_i:
        gens += [_Generator('tan', i) for i in T] + [_Generator('atan', i) for i in A]
    top = len(DE.T) + DE.level
    labeled = set(E) | set(L) | set(T) | set(A)
    for i in range(1, top + 1):
        if i in labeled and _extarg(DE, i) is not None:
            continue
        if i in T or i in A:
            # labeled without its argument: _term_expr() raises when needed
            continue
        g = _unlabeled_generator(DE, i, has_i)
        if g is not None:
            gens.append(g)
    return gens


def parametric_log_deriv_structure(fa: TowerPoly, fd: TowerPoly, wa: TowerPoly, wd: TowerPoly,
                                   DE: DifferentialExtension) -> Optional[tuple[int, int, RationalFunction]]:
    """
    Parametric logarithmic derivative problem via the structure theorems.

    Explanation
    ===========

    Tries to solve n*f == Dv/v + m*w for n, m in ZZ, n != 0, and v in
    k(t)*, by solving the structure equation

        f == (m/n)*w + Sum(ri*Dti/ti, i in E) + Sum(ri*Dti, i in L)

    for rational (m/n, r1, ..., rk), where E and L are the
    hyperexponential and logarithmic monomials of the current tower (up
    to the current level), as in equation (7.44) of Section 7.3 of
    Bronstein's book, with theta adjoined as an extra hyperexponential
    generator.  A solution yields (n, m, v) with
    v == Product(termi**(n*ri)) directly.  With sqrt(-1) in the field the
    hypertangent and arc-tangent monomials take part too, as
    ``exp(2*I*a_i)`` and ``2*I*atan(a_i)`` (see :func:`is_deriv_k`).

    Either returns (n, m, v), or None, which means that f - (m/n)*w is
    not a QQ-linear combination of the logarithmic derivatives available
    from the current tower for any m/n in QQ.  Note that None does NOT
    prove that no solution exists: a solution whose v requires monomials
    not in the tower (e.g. new logarithms) is not found by this method,
    and n need not be the least one.  :func:`parametric_log_deriv`
    decides the problem.

    The rational solutions of the linear system are those of
    :func:`~sympy_extras.integrals.risch.logderivative.rational_constant_solutions`
    (the parameters generic, the constants written in a basis over QQ).
    """
    from .logderivative import rational_constant_solutions
    # Use only the part of the tower visible at the current level: the
    # callers pose this problem inside DecrementLevel, and v must lie in
    # the current field (w itself is usually the log derivative of the
    # monomial one level up, which must not appear in v).
    E_indices, L_indices, T_indices, A_indices, has_i = _structure_tower(DE, fa, fd, wa, wd, unlabeled=True)
    gens = _log_generators(DE, E_indices, L_indices, T_indices, A_indices, has_i)
    parts = [g.part(DE) for g in gens]

    w = _el(wa, wd)
    f = _el(fa, fd)

    S = rational_constant_solutions([[w] + parts], [f], 1 + len(parts), DE)
    if S is None:
        # f - (m/n)*w is not a combination of the available logarithmic
        # derivatives for any m/n.
        return None
    fractions = list(S.point)

    n = reduce(ilcm, [i.denominator for i in fractions], 1)
    xs = [int(i*n) for i in fractions]  # now integers: [m, n*r1, ..., n*rk]
    m = xs[0]
    v = _ONE
    for g, k in zip(gens, xs[1:]):
        if k:
            v = v*g.multiplicative_element(DE)**k
    # Defensive check of n*f == Dv/v + m*w (Dv/v is the same QQ-linear
    # combination of the generator logarithmic derivatives by construction;
    # the numerical constants in their normal form, log(4) == 2*log(2))
    normal = normalize_constants([f, w] + parts, DE.T)
    lhs_check = _ZERO
    for part, k in zip(normal[2:], xs[1:]):
        lhs_check = lhs_check + part*k
    if not (normal[0]*n - normal[1]*m - lhs_check).is_zero:
        raise RuntimeError("The solution of the structure system failed verification.")
    return (n, m, v)


def parametric_log_deriv(fa: TowerPoly, fd: TowerPoly, wa: TowerPoly, wd: TowerPoly, DE: DifferentialExtension
                         ) -> Optional[tuple[int, int, RationalFunction]]:
    """
    Solves the parametric logarithmic derivative problem.

    This is the parametric logarithmic derivative problem from Section 7.3
    of Bronstein's book: n*f == Dv/v + m*w for n, m in ZZ, n != 0, and
    v in k(t)*.  Returns a solution (n, m, v) with the least n > 0, or
    None, which proves that there is none.  The heuristic
    (``ParametricLogarithmicDerivative``) is tried first; when it fails,
    the problem is decided by
    :func:`~sympy_extras.integrals.risch.logderivative.parametric_log_deriv_complete`
    (the in-field recognition of logarithmic derivatives of radicals of
    Section 5.12 run with m/n as an unknown, through the structure of the
    tower down to C(x)).  The parameters of the integrand are generic
    (transcendental over QQ).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.prde import parametric_log_deriv
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1/x, t)],
    ...     exts=['log'], extargs=[x])
    >>> P = lambda e: TowerPoly.from_expr(e, t)

    ``1/(x + 1) == D(x + 1)/(x + 1) + 0*1`` over ``QQ(x, log(x))``, and
    ``1/(x**2 + 1) - c`` is no logarithmic derivative for any c:

    >>> parametric_log_deriv(P(1), P(x + 1), P(1), P(1), DE)
    (1, 0, x + 1)
    >>> parametric_log_deriv(P(1), P(x**2 + 1), P(1), P(1), DE) is None
    True
    """
    try:
        return parametric_log_deriv_heu(fa, fd, wa, wd, DE)
    except NotImplementedError:
        pass
    from .logderivative import parametric_log_deriv_complete
    return parametric_log_deriv_complete(fa, fd, wa, wd, DE)


def _tower_has_I(DE: DifferentialExtension, *polys: TowerPoly) -> bool:
    """
    Checks if sqrt(-1) appears explicitly in polys or in the derivations
    of the tower at or below the current level.
    """
    top = len(DE.T) + DE.level
    return (any(p.has(I) for p in polys) or
        any(d.has(I) for d in DE.D[:top + 1]))


def _structure_tower(DE: DifferentialExtension, *polys: TowerPoly, unlabeled: bool = False
                     ) -> tuple[list[int], list[int], list[int], list[int], bool]:
    """
    The index sets E, L, T and A of the tower at the current level.

    Explanation
    ===========

    Returns the lists of indices into DE.T of the hyperexponential (E),
    logarithmic (L), hypertangent (T) and arc-tangent (A) monomials at
    or below the current level, as labeled by DE.exts; these are the
    index sets (9.6), (9.7), (9.10) and (9.11) of Section 9.3 of
    Bronstein's book; and whether sqrt(-1) is in the field (in the tower
    or in the given polynomials, the inputs of the caller), in which case
    the real version of the theorems (Theorem 9.3.2) does not apply and
    the hypertangent and arc-tangent monomials are exponentials and
    logarithms of the complex version (see :class:`_Generator`).

    The structure theorems of the tangents need every monomial of the
    tower labeled: raises NotImplementedError otherwise, unless
    ``unlabeled`` (the theorems of the exponentials and logarithms, where
    :func:`_log_generators` classifies the monomials which are not
    labeled).
    """
    top = len(DE.T) + DE.level
    if not unlabeled and any(i > len(DE.exts) or DE.exts[i - 1] is None for i in range(1, top + 1)):
        raise NotImplementedError("The structure theorems need every "
            "monomial of the tower labeled as 'exp', 'log', 'tan' or 'atan' "
            "in DE.exts; nonelementary extensions are not supported.")
    E = [i for i in DE.indices('exp') if i <= top]
    L = [i for i in DE.indices('log') if i <= top]
    T = [i for i in DE.indices('tan') if i <= top]
    A = [i for i in DE.indices('atan') if i <= top]
    return E, L, T, A, _tower_has_I(DE, *polys)


def _structure_solve(parts: Sequence[RationalFunction], rhs: RationalFunction, DE: DifferentialExtension
                     ) -> Optional[list[Fraction]]:
    """
    Solves the structure equation Sum(ri*parts[i]) == rhs for ri in QQ.

    Explanation
    ===========

    Returns a list of rational coefficients ri, or None, which means
    that rhs is not a rational combination of parts.  rhs == 0 is
    trivially the empty combination.  The rational solutions are those of
    :func:`~sympy_extras.integrals.risch.logderivative.rational_constant_solutions`:
    a coefficient with a parameter in it (the v of exp(v*log(x))) is a
    constant transcendental over QQ for a generic value of it, and a
    numerical one is decided in a basis over QQ of the constants, by the
    theorems of Baker, Lindemann--Weierstrass and Gelfond--Schneider
    (:mod:`~sympy_extras.integrals.risch.constants`; NotImplementedError
    when no theorem decides it, such as for pi and E; see the discussion
    following Corollary 9.3.1 of Bronstein's book).
    """
    if rhs.is_zero:
        return [Fraction(0)]*len(parts)
    from .logderivative import rational_constant_solutions
    S = rational_constant_solutions([list(parts)], [rhs], len(parts), DE)
    if S is None:
        return None
    result = list(S.point)
    # (checked with the numerical constants in their normal form:
    # log(4) == 2*log(2))
    normal = normalize_constants(list(parts) + [rhs], DE.T)
    total = _ZERO
    for p, q in zip(normal, result):
        total = total + p*RationalFunction.from_fraction(q)
    if not (total - normal[-1]).is_zero:
        raise RuntimeError("The candidate solution of the "
            "structure system failed verification.")
    return result


def _normal_difference(a: RationalFunction, b: RationalFunction, DE: DifferentialExtension) -> RationalFunction:
    """``a - b`` with the numerical constants in their normal form (see
    :func:`~sympy_extras.integrals.risch.constants.normalize_constants`),
    so that a difference which is a constant is seen as one."""
    na, nb = normalize_constants([a, b], DE.T)
    return na - nb


def _df_over_f(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension) -> RationalFunction:
    dfa = fd*derivation(fa, DE) - fa*derivation(fd, DE)
    return dfa.as_element()/(fd*fa).as_element()


def _df(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension) -> RationalFunction:
    dfa = fd*derivation(fa, DE) - fa*derivation(fd, DE)
    return dfa.as_element()/(fd**2).as_element()


def _exprs(u: Sequence[Fraction]) -> list[Expr]:
    return [_number(i) for i in u]


def _powers_of_factors(e: Expr, j: Fraction) -> Expr:
    """``e**j`` as the powers of the square-free factors of the numerator
    and the denominator of ``e`` (so that ``sqrt(x**2)`` is ``x``)."""
    from sympy_extras.polys.polytools import sqf_list
    from sympy_extras.polys.polyerrors import CoercionFailed
    jj = _number(j)
    if j.denominator == 1:
        # an integer power needs no factors (and no domain for I)
        return pow(e, jj)
    n, d = e.as_numer_denom()
    parts: list[Expr] = []
    for f, sign in ((n, 1), (d, -1)):
        try:
            coeff, terms = sqf_list(f)
        except CoercionFailed:
            # coefficients in QQ(I) (sqrt(-1) in the field): the irreducible
            # factors over it, square-free
            from .logderivative import field_factors
            coeff, terms = field_factors(f)
        parts.append(pow(coeff, mul(Integer(sign), jj)))
        for b, k in terms:
            parts.append(pow(b, mul(Integer(sign), k, jj)))
    return mul(*parts)


def _cancel_expr(e: Expr) -> Expr:
    try:
        return RationalFunction.from_expr(e).as_expr()
    except UnsupportedConstant:
        from sympy_extras.polys.polytools import cancel
        return cancel(e)


def is_deriv_k(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension) -> Optional[tuple[Terms, Expr, Expr]]:
    r"""
    Checks if Df/f is the derivative of an element of k(t).

    Explanation
    ===========

    a in k(t) is the derivative of an element of k(t) if there exists b in k(t)
    such that a = Db.  Either returns (ans, u), such that Df/f == Du, or None,
    which means that Df/f is not the derivative of an element of k(t).  ans is
    a list of tuples such that Add(*[i*j for i, j in ans]) == u.  This is useful
    for seeing exactly which elements of k(t) produce u.

    This function uses the structure theorem approach, which says that for any
    f in K, Df/f is the derivative of a element of K if and only if there are ri
    in QQ such that::

            ---               ---       Dt
            \    r  * Dt   +  \    r  *   i      Df
            /     i     i     /     i   ---   =  --.
            ---               ---        t        f
         i in L            i in E         i
               K/C(x)            K/C(x)


    Where C = Const(K), L_K/C(x) = { i in {1, ..., n} such that t_i is
    transcendental over C(x)(t_1, ..., t_i-1) and Dt_i = Da_i/a_i, for some a_i
    in C(x)(t_1, ..., t_i-1)* } (i.e., the set of all indices of logarithmic
    monomials of K over C(x)), and E_K/C(x) = { i in {1, ..., n} such that t_i
    is transcendental over C(x)(t_1, ..., t_i-1) and Dt_i/t_i = Da_i, for some
    a_i in C(x)(t_1, ..., t_i-1) } (i.e., the set of all indices of
    hyperexponential monomials of K over C(x)).  If K is an elementary extension
    over C(x), then the cardinality of L_K/C(x) U E_K/C(x) is exactly the
    transcendence degree of K over C(x).  Furthermore, because Const_D(K) ==
    Const_D(C(x)) == C, deg(Dt_i) == 1 when t_i is in E_K/C(x) and
    deg(Dt_i) == 0 when t_i is in L_K/C(x), implying in particular that E_K/C(x)
    and L_K/C(x) are disjoint.

    log(f) will be the same as u up to a additive constant.  This is because
    they will both behave the same as monomials. For example, both log(x) and
    log(2*x) == log(x) + log(2) satisfy Dt == 1/x, because log(2) is constant.
    Therefore, the term const is returned.  const is such that
    log(const) + f == u.  This is calculated by dividing the arguments of one
    logarithm from the other.

    Towers containing hypertangent ('tan') and arc-tangent ('atan')
    monomials are handled by the real version of the structure theorem
    (Theorem 9.3.2 and Corollary 9.3.2 (i)) when sqrt(-1) is not in K:
    those monomials never contribute to the sum above.  When sqrt(-1) is
    in K (in the tower or in f), the complex theorem applies to the
    presentation of K in which tan(a_i) is replaced by the
    hyperexponential exp(2*I*a_i) == (1 + I*t_i)/(1 - I*t_i) and atan(a_i)
    by the logarithm 2*I*atan(a_i) == log((1 + I*a_i)/(1 - I*a_i)): their
    terms in u are 2*I*a_i and 2*I*t_i.

    The rational coefficients are found by ``ConstantSystem`` and a basis
    over QQ of the constants: the parameters of f are generic
    (transcendental over QQ), see
    :mod:`~sympy_extras.integrals.risch.logderivative`.

    A monomial which is not labeled in ``DE.exts`` (a nonelementary one,
    such as ``erf(x)`` or ``Ei(x)`` in a tower given by hand), or labeled
    'exp' or 'log' without its argument in ``DE.extargs``, is an
    exponential or a logarithm when the in-field algorithms of Section
    5.12 find its argument, and does not contribute when the integral of
    its (logarithmic) derivative is not elementary; NotImplementedError
    otherwise (see :func:`_unlabeled_generator`).  The terms of a
    monomial whose argument was found refer to that argument (determined
    up to a constant).

    This is an application of the Risch structure theorems from Section 9.3
    of Bronstein's book (neither edition gives it as named pseudocode).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.prde import is_deriv_k
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t1, t2 = symbols('x t1 t2')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1/x, t1),
    ...     TowerPoly.from_expr(1/(x + 1), t2)], exts=['log', 'log'], extargs=[x, x + 1])
    >>> is_deriv_k(TowerPoly.from_expr(2*x**2 + 2*x, t2), TowerPoly.from_expr(1, t2), DE)
    ([(t1, 1), (t2, 1)], t1 + t2, 2)

    See also
    ========
    is_log_deriv_k_t_radical_in_field, is_log_deriv_k_t_radical
    """
    # Compute Df/f
    df = _df_over_f(fa, fd, DE)

    # Our assumption here is that each monomial is recursively transcendental
    E, L, T, A, has_i = _structure_tower(DE, fa, fd, unlabeled=True)
    gens = _log_generators(DE, E, L, T, A, has_i)

    u = _structure_solve([g.part(DE) for g in gens], df, DE)
    if u is None:
        # No constant solution
        return None

    terms: list[Expr] = [g.additive(DE) for g in gens]
    ans = list(zip(terms, _exprs(u)))
    result = add(*[mul(i, j) for i, j in ans])
    argterms: list[Expr] = [g.multiplicative(DE) for g in gens]
    l: list[Expr] = []
    for i, j in zip(argterms, u):
        # We need to get around things like sqrt(x**2) != x
        # and also sqrt(x**2 + 2*x + 1) != x + 1
        # Issue 10798: i need not be a polynomial
        l.append(_powers_of_factors(i, j))
    f = _el(fa, fd).as_expr()
    const = _cancel_expr(mul(f, pow(mul(*l), Integer(-1))))

    return (ans, result, const)


def _radical_solution(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension, Df: bool = True
                      ) -> Optional[tuple[list[_Generator], list[Fraction]]]:
    """The generators and the rational coefficients of the structure
    equation of :func:`is_log_deriv_k_t_radical`, ``None`` when it has no
    solution."""
    df = _df(fa, fd, DE) if Df else _el(fa, fd)
    # Our assumption here is that each monomial is recursively transcendental
    E, L, T, A, has_i = _structure_tower(DE, fa, fd, unlabeled=True)
    gens = _log_generators(DE, E, L, T, A, has_i)
    u = _structure_solve([g.part(DE) for g in gens], df, DE)
    if u is None:
        return None
    return gens, u


def exp_radical_tangents(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension) -> list[tuple[int, int]]:
    """
    When ``exp(f)`` is algebraic over the tower through its hypertangent
    monomials (sqrt(-1) in the field): the pairs ``(i, m)`` of the
    monomials ``t_i == tan(a_i)`` whose coefficient in the solution of the
    structure theorem of :func:`is_log_deriv_k_t_radical` has the
    denominator ``m > 1``.  ``exp(2*I*a_i/m)`` is a rational function of
    ``tan(a_i/m)``, and ``tan(a_i)`` one of ``tan(a_i/m)`` (the
    multiple-angle formula), so the tower built with ``tan(a_i/m)`` in
    the place of ``tan(a_i)`` does not need the radical.  Empty when there
    is no such monomial (or no solution).

    >>> from sympy_extras.core import I, symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.prde import exp_radical_tangents
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(1 + t**2, t)],
    ...     exts=['tan'], extargs=[x])

    ``exp(I*x)`` is ``sqrt((1 + I*tan(x))/(1 - I*tan(x)))``, and
    ``(1 + I*tan(x/2))/(1 - I*tan(x/2))``:

    >>> exp_radical_tangents(TowerPoly.from_expr(I*x, t), TowerPoly.from_expr(1, t), DE)
    [(1, 2)]
    """
    found = _radical_solution(fa, fd, DE)
    if found is None:
        return []
    return [(g.index, r.denominator) for g, r in zip(*found) if g.kind == 'tan' and r.denominator > 1]


def is_log_deriv_k_t_radical(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension,
                             Df: bool = True) -> Optional[tuple[Terms, Expr, int, Expr]]:
    r"""
    Checks if Df is the logarithmic derivative of a k(t)-radical.

    Explanation
    ===========

    b in k(t) can be written as the logarithmic derivative of a k(t) radical if
    there exist n in ZZ and u in k(t) with n, u != 0 such that n*b == Du/u.
    Either returns (ans, u, n, const) or None, which means that Df cannot be
    written as the logarithmic derivative of a k(t)-radical.  ans is a list of
    tuples such that Mul(*[i**j for i, j in ans]) == u.  This is useful for
    seeing exactly what elements of k(t) produce u.

    This function uses the structure theorem approach, which says that for any
    f in K, Df is the logarithmic derivative of a K-radical if and only if there
    are ri in QQ such that::

            ---               ---       Dt
            \    r  * Dt   +  \    r  *   i
            /     i     i     /     i   ---   =  Df.
            ---               ---        t
         i in L            i in E         i
               K/C(x)            K/C(x)


    Where C = Const(K), L_K/C(x) = { i in {1, ..., n} such that t_i is
    transcendental over C(x)(t_1, ..., t_i-1) and Dt_i = Da_i/a_i, for some a_i
    in C(x)(t_1, ..., t_i-1)* } (i.e., the set of all indices of logarithmic
    monomials of K over C(x)), and E_K/C(x) = { i in {1, ..., n} such that t_i
    is transcendental over C(x)(t_1, ..., t_i-1) and Dt_i/t_i = Da_i, for some
    a_i in C(x)(t_1, ..., t_i-1) } (i.e., the set of all indices of
    hyperexponential monomials of K over C(x)).

    exp(f) will be the same as u up to a multiplicative constant.  This is
    because they will both behave the same as monomials.  For example, both
    exp(x) and exp(x + 1) == E*exp(x) satisfy Dt == t. Therefore, the term const
    is returned.  const is such that exp(const)*f == u.  This is calculated by
    subtracting the arguments of one exponential from the other.

    Towers containing hypertangent ('tan') and arc-tangent ('atan')
    monomials are handled by the real version of the structure theorem
    (Theorem 9.3.2 and Corollary 9.3.2 (ii)) when sqrt(-1) is not in K:
    those monomials never contribute to the sum above.  When sqrt(-1) is
    in K (in the tower or in f), the complex theorem applies to the
    presentation of K in which tan(a_i) is replaced by the
    hyperexponential exp(2*I*a_i) == (1 + I*t_i)/(1 - I*t_i) and atan(a_i)
    by the logarithm 2*I*atan(a_i) == log((1 + I*a_i)/(1 - I*a_i)): their
    terms in u are (1 + I*t_i)/(1 - I*t_i) and (1 + I*a_i)/(1 - I*a_i).

    The monomials which are not labeled, or labeled without their
    argument, are classified as in :func:`is_deriv_k`.

    This is an application of the structure theorems from Sections 9.3 and
    9.4 of Bronstein's book (neither edition gives it as named pseudocode).

    See also
    ========

    is_log_deriv_k_t_radical_in_field, is_deriv_k
    """
    found = _radical_solution(fa, fd, DE, Df)
    if found is None:
        # No constant solution
        return None
    gens, u = found

    n = reduce(ilcm, [i.denominator for i in u], 1)
    un = [i*n for i in u]
    terms: list[Expr] = [g.multiplicative(DE) for g in gens]
    ans = list(zip(terms, _exprs(un)))
    result = mul(*[pow(i, j) for i, j in ans])

    # exp(f) will be the same as result up to a multiplicative
    # constant.  We now find the log of that constant.
    argterms = [g.additive_element(DE) for g in gens]
    combination = _ZERO
    for i, j in zip(argterms, u):
        combination = combination + i*RationalFunction.from_fraction(j)
    const = _normal_difference(_el(fa, fd), combination, DE)

    return (ans, result, n, const.as_expr())


def is_deriv_k_atan(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension) -> Optional[tuple[Terms, Expr]]:
    r"""
    Checks if Df/(f**2 + 1) is the derivative of an element of k(t).

    Explanation
    ===========

    Df/(f**2 + 1) == D(atan(f)), so this decides whether atan(f) is a
    new monomial over k(t): if not, atan(f) == u + c for some u in k(t)
    and some c in Const(k(t)).  Either returns (ans, u), such that
    Df/(f**2 + 1) == Du, or None, which means that Df/(f**2 + 1) is
    not the derivative of an element of k(t).  ans is a list of tuples
    such that Add(*[i*j for i, j in ans]) == u.

    This function uses the real version of the structure theorem
    (Corollary 9.3.2 (iii) of Bronstein's book), which says that for any
    f in K, Df/(f**2 + 1) is the derivative of an element of K if and
    only if there are ri in QQ such that::

            ---               ---       Dt
            \    r  * Dt   +  \    r  *   i        Df
            /     i     i     /     i   ------  =  ------,
            ---               ---        2          2
         i in A            i in T       t  + 1     f  + 1
               K/C(x)            K/C(x)  i

    where A_K/C(x) is the set of indices of the arc-tangent monomials
    of K over C(x) (Dt_i == Da_i/(a_i**2 + 1) for some a_i in
    C(x)(t_1, ..., t_i-1), labeled 'atan' in DE.exts) and T_K/C(x) is
    the set of indices of the hypertangent monomials (Dt_i/(t_i**2 + 1)
    == Da_i, labeled 'tan'), as defined in (9.10) and (9.11) of
    Section 9.3.  Logarithmic and hyperexponential monomials never
    contribute.  The theorem requires K to be a real elementary
    extension of C(x) with sqrt(-1) not in K.  When sqrt(-1) is in K (in
    the tower or in f), Df/(f**2 + 1) == Dg/(2*I*g) with g == (1 +
    I*f)/(1 - I*f), so atan(f) == u/(2*I) + c where Dg/g == Du is decided
    by the complex structure theorem of :func:`is_deriv_k` (in which the
    exponentials and logarithms of the tower contribute too); then the
    coefficients of ``ans`` are complex numbers.

    The constant c == atan(f) - u is not computed here: it is locally
    constant but in general only piecewise constant as a function (e.g.
    atan(2*x/(1 - x**2)) - 2*atan(x) jumps at x == 1), so callers must
    treat it as an opaque constant, exactly as for the branch constant
    of a logarithm in is_deriv_k().

    Neither edition of Bronstein's book gives this as named pseudocode;
    it is equation (4) of Bronstein, "Simplification of Real Elementary
    Functions" (ISSAC 1989).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.prde import is_deriv_k_atan
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x)], exts=[], extargs=[])
    >>> is_deriv_k_atan(TowerPoly.from_expr(x, x), TowerPoly.from_expr(1, x), DE) is None
    True

    so atan(x) is a monomial over QQ(x).  Over QQ(x, atan(x)),
    atan(2*x/(1 - x**2)) is 2*atan(x) up to a constant:

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x),
    ...     TowerPoly.from_expr(1/(x**2 + 1), t)], exts=['atan'], extargs=[x])
    >>> is_deriv_k_atan(TowerPoly.from_expr(2*x, t), TowerPoly.from_expr(1 - x**2, t), DE)
    ([(t, 2)], 2*t)

    See also
    ========

    is_deriv_k, is_log_deriv_k_t_radical_tan
    """
    E, L, T, A, has_i = _structure_tower(DE, fa, fd)
    if has_i:
        # atan(f) == log(g)/(2*I) up to a constant, g == (1 + I*f)/(1 - I*f):
        # Dg/g == 2*I*Df/(f**2 + 1) == Sum(ri*parts_i) over the complex
        # generators; the hypertangent and arc-tangent ones give the terms
        # a_i and t_i with the coefficients ri (their parts are 2*I*Da_i and
        # 2*I*Dt_i), the others their additive terms with ri/(2*I)
        ga, gd = fd + fa.mul_ground(_I_EL), fd - fa.mul_ground(_I_EL)
        if ga.is_zero or gd.is_zero:
            raise ValueError("atan(%s) is not defined" % _el(fa, fd).as_expr())
        gens = _log_generators(DE, E, L, T, A, True)
        uc = _structure_solve([g.part(DE) for g in gens], _df_over_f(ga, gd, DE), DE)
        if uc is None:
            return None
        half = mul(Rational(-1, 2), I)  # 1/(2*I)
        ans_c: Terms = []
        for g, r in zip(gens, uc):
            if g.kind == 'tan':
                ans_c.append((_term_expr(DE.extargs[g.index - 1]), _number(r)))
            elif g.kind == 'atan':
                ans_c.append((DE.T[g.index], _number(r)))
            elif r:
                # (the terms of the real version and, only when they
                # contribute, those of the exponentials and logarithms)
                ans_c.append((g.additive(DE), mul(half, _number(r))))
        return (ans_c, add(*[mul(i, j) for i, j in ans_c]))

    # Compute Df/(f**2 + 1)
    dfa = fd*derivation(fa, DE) - fa*derivation(fd, DE)
    df = dfa.as_element()/(fa**2 + fd**2).as_element()

    T_part = [DE.D[i].quo(TowerPoly.from_list([1, 0, 1], DE.T[i])).as_element() for i in T]
    A_part = [DE.D[i].as_element() for i in A]

    u = _structure_solve(T_part + A_part, df, DE)
    if u is None:
        # No constant solution
        return None

    terms: list[Expr] = [_term_expr(DE.extargs[i - 1]) for i in T] + [DE.T[i] for i in A]
    ans = list(zip(terms, _exprs(u)))
    result = add(*[mul(i, j) for i, j in ans])

    return (ans, result)


def is_log_deriv_k_t_radical_tan(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension
                                 ) -> Optional[tuple[Terms, Expr, int, Expr]]:
    r"""
    Checks if sqrt(-1)*Df is the logarithmic derivative of a
    k(t)(sqrt(-1))-radical.

    Explanation
    ===========

    By Theorem 5.10.1 of Bronstein's book, this decides whether tan(f)
    is a new monomial over k(t) (with sqrt(-1) not in k(t)): if not,
    then n*f == u + n*c for some integer n > 0, u in k(t) and c in
    Const(k(t)), so tan(f) == tan(u/n + c) is algebraic over k(t)(tan(c))
    (it is in k(t)(tan(c)) itself when n == 1, by the addition formula
    for the tangent).  Either returns (ans, u, n, const) such that
    f == u/n + const, or None, which means that sqrt(-1)*Df is not the
    logarithmic derivative of a k(t)(sqrt(-1))-radical.  ans is a list
    of tuples such that Add(*[i*j for i, j in ans]) == u.

    This function uses the real version of the structure theorem
    (Corollary 9.3.2 (iv) of Bronstein's book), which says that for any
    f in K, sqrt(-1)*Df is the logarithmic derivative of a
    K(sqrt(-1))-radical if and only if there are ri in QQ such that::

            ---               ---       Dt
            \    r  * Dt   +  \    r  *   i
            /     i     i     /     i   ------  =  Df,
            ---               ---        2
         i in A            i in T       t  + 1
               K/C(x)            K/C(x)  i

    where A_K/C(x) and T_K/C(x) are the sets of indices of the
    arc-tangent and hypertangent monomials of K over C(x), as in
    is_deriv_k_atan().  Logarithmic and hyperexponential monomials
    never contribute.  The theorem requires K to be a real elementary
    extension of C(x) with sqrt(-1) not in K.  When sqrt(-1) is in K (in
    the tower or in f), tan(f) is algebraic over K exactly when
    exp(2*I*f) is, i.e. when 2*I*Df is the logarithmic derivative of a
    K-radical, decided by the complex structure theorem of
    :func:`is_log_deriv_k_t_radical`: the hypertangent and arc-tangent
    monomials then contribute as above, and the exponentials and
    logarithms of the tower may too (tan(-I*x/2) == -I*tanh(x/2) is in
    QQ(I)(x, exp(x))): their terms in ans are -I*a_i/2 for exp(a_i) and
    -I*t_i/2 for a logarithm t_i (the tangent of such a term is
    -I*(u - 1)/(u + 1) with u == exp(a_i) or the argument of t_i, see
    :func:`tangent_terms`).

    Neither edition of Bronstein's book gives this as named pseudocode;
    it is equation (3) of Bronstein, "Simplification of Real Elementary
    Functions" (ISSAC 1989).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.prde import is_log_deriv_k_t_radical_tan
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x)], exts=[], extargs=[])
    >>> is_log_deriv_k_t_radical_tan(TowerPoly.from_expr(x, x), TowerPoly.from_expr(1, x), DE) is None
    True

    so tan(x) is a monomial over QQ(x).  Over QQ(x, atan(x)),
    tan(atan(x)/3) is algebraic of degree 3 (Example 1 of the paper):

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x),
    ...     TowerPoly.from_expr(1/(x**2 + 1), t)], exts=['atan'], extargs=[x])
    >>> is_log_deriv_k_t_radical_tan(TowerPoly.from_expr(t, t), TowerPoly.from_expr(3, t), DE)
    ([(t, 1)], t, 3, 0)

    See also
    ========

    is_log_deriv_k_t_radical, is_deriv_k_atan
    """
    found = _tan_solution(fa, fd, DE)
    if found is None:
        # No constant solution
        return None
    gens, u = found
    n = reduce(ilcm, [i.denominator for i in u], 1)
    un = [i*n for i in u]
    terms: list[Expr] = [_tan_term(g, DE) for g in gens]
    ans = list(zip(terms, _exprs(un)))
    result = add(*[mul(i, j) for i, j in ans])
    result_el = _ZERO
    for g, j in zip(gens, un):
        result_el = result_el + _tan_term_element(g, DE)*RationalFunction.from_fraction(j)
    const = _normal_difference(_el(fa, fd), result_el/n, DE)

    return (ans, result, n, const.as_expr())


_TWO_I_EL = _I_EL*2


def _tan_term(g: _Generator, DE: DifferentialExtension) -> Expr:
    """The term ``theta`` of the generator ``g`` in ``f == Sum(ri*theta_i)
    + const`` (:func:`is_log_deriv_k_t_radical_tan`): the argument of a
    tangent, an arc-tangent, ``-I*a/2`` for an exponential ``exp(a)`` and
    ``-I*t/2`` for a logarithm ``t``."""
    if g.kind == 'tan':
        return g._argument(DE)
    if g.kind == 'atan':
        return DE.T[g.index]
    return mul(Rational(-1, 2), I, g.additive(DE))


def _tan_term_element(g: _Generator, DE: DifferentialExtension) -> RationalFunction:
    return g.additive_element(DE)/_TWO_I_EL


def _tan_solution(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension
                  ) -> Optional[tuple[list[_Generator], list[Fraction]]]:
    """The generators and the rational coefficients ``ri`` with ``f ==
    Sum(ri*theta_i) + const`` (:func:`_tan_term`), ``None`` when there are
    none: the tangents and arc-tangents of the tower with all their
    coefficients, the exponentials and logarithms (sqrt(-1) in the field
    only) with the nonzero ones."""
    df = _df(fa, fd, DE)
    E, L, T, A, has_i = _structure_tower(DE, fa, fd)
    if has_i:
        # 2*I*Df == Sum(ri*parts_i) over the complex generators (their
        # parts are D(2*I*theta_i))
        gens = _log_generators(DE, E, L, T, A, True)
        uc = _structure_solve([g.part(DE) for g in gens], df*_TWO_I_EL, DE)
    else:
        # the real version (Corollary 9.3.2 (iv)): the parts Dt_i/(t_i**2 +
        # 1) of the tangents and Dt_i of the arc-tangents
        gens = [_Generator('tan', i) for i in T] + [_Generator('atan', i) for i in A]
        uc = _structure_solve([g.part(DE)/_TWO_I_EL for g in gens], df, DE)
    if uc is None:
        return None
    kept = [(g, r) for g, r in zip(gens, uc) if g.kind in ('tan', 'atan') or r]
    # the tangents first, then the arc-tangents, then the others
    order = {'tan': 0, 'atan': 1, 'exp': 2, 'log': 3}
    kept.sort(key=lambda p: order[p[0].kind])
    return [g for g, _ in kept], [r for _, r in kept]


def tangent_terms(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension
                  ) -> Optional[tuple[list[tuple[Expr, Fraction]], Expr]]:
    """
    ``tan(f)`` over the tower: ``None`` when it is a new monomial (Theorem
    5.10.1 of Bronstein's book), otherwise ``(terms, c)`` with rational
    ``ri`` and ``f == Sum(ri*theta_i) + c``, ``c`` a constant, where the
    ``(tan(theta_i), ri)`` are the terms: a hypertangent monomial
    ``t_i == tan(a_i)`` for ``theta_i == a_i``, the argument ``a_i`` of an
    arc-tangent monomial ``t_i == atan(a_i)`` for ``theta_i == t_i``, and,
    when sqrt(-1) is in the field, ``-I*(u - 1)/(u + 1)`` for ``theta_i ==
    -I*log(u)/2`` with ``u`` an exponential monomial or the argument of a
    logarithmic one (``tan(-I*y/2) == -I*tanh(y/2)``).  When all the ``ri``
    are integers, ``tan(f)`` is in the field (the addition and the
    multiple-angle formulas); otherwise it is algebraic over it.

    ``NotImplementedError`` when an exponential or a logarithm whose
    argument is not given in ``DE.extargs`` takes part.

    >>> from sympy_extras.core import I, symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.prde import tangent_terms
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(I*t, t)],
    ...     exts=['exp'], extargs=[I*x])

    over ``QQ(I)(x, exp(I*x))``, ``tan(x/2) == -I*(exp(I*x) - 1)/(exp(I*x) + 1)``:

    >>> tangent_terms(TowerPoly.from_expr(x, t), TowerPoly.from_expr(2, t), DE)
    ([(-I*(t - 1)/(t + 1), Fraction(1, 1))], 0)
    """
    found = _tan_solution(fa, fd, DE)
    if found is None:
        return None
    gens, u = found
    terms: list[tuple[Expr, Fraction]] = []
    theta = _ZERO
    for g, r in zip(gens, u):
        value: Expr
        if g.kind == 'tan':
            value = DE.T[g.index]
        elif g.kind == 'atan':
            value = g._argument(DE)
        else:
            if g.argument is not None:
                raise NotImplementedError("tan(%s) through the monomial %s, whose argument is not given."
                                          % (_el(fa, fd).as_expr(), DE.T[g.index]))
            m = g.multiplicative(DE)
            value = mul(Integer(-1), I, add(m, Integer(-1)), pow(add(m, Integer(1)), Integer(-1)))
        terms.append((value, r))
        theta = theta + _tan_term_element(g, DE)*RationalFunction.from_fraction(r)
    return terms, _normal_difference(_el(fa, fd), theta, DE).as_expr()


def is_log_deriv_k_t_radical_in_field(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension, case: str = 'auto',
                                      z: Optional[Symbol] = None) -> Optional[tuple[int, RationalFunction]]:
    """
    Checks if f can be written as the logarithmic derivative of a k(t)-radical.

    Explanation
    ===========

    It differs from is_log_deriv_k_t_radical(fa, fd, DE, Df=False)
    for any given fa, fd, DE in that it finds the solution in the
    given field not in some (possibly unspecified extension) and
    "in_field" with the function name is used to indicate that.

    f in k(t) can be written as the logarithmic derivative of a k(t) radical if
    there exist n in ZZ and u in k(t) with n, u != 0 such that n*f == Du/u.
    Either returns (n, u) or None, which means that f cannot be written as the
    logarithmic derivative of a k(t)-radical.

    case is one of {'primitive', 'exp', 'tan', 'auto'} for the primitive,
    hyperexponential, and hypertangent cases, respectively.  If case is 'auto',
    it will attempt to determine the type of the derivation automatically.

    This is the in-field logarithmic derivative of a k(t)-radical problem
    from Section 5.12 of Bronstein's book (the "Recognizing Logarithmic
    Derivatives of k(t)-radicals" subsection; neither edition gives it as
    named pseudocode).  The n returned is the least one.  In the
    hypertangent case the special polynomial is t**2 + 1 when sqrt(-1) is
    not in k(t), and t - I, t + I when it is (in the tower or in f), where
    the polynomial part a + b*t needs b/eta rational (eta == Dt/(t**2 +
    1)) and the parametric logarithmic derivative problem of a and I*eta
    over k.

    See also
    ========
    is_log_deriv_k_t_radical, is_deriv_k
    """
    fa, fd = _in_t(fa, DE), _in_t(fd, DE)
    fa, fd = fa.cancel(fd, include=True)

    z = z or unique_dummy('z')
    H, b = residue_reduce(fa, fd, DE, z=z)
    if not b:
        # I will have to verify, but I believe that the answer should be
        # None in this case. This should never happen for the
        # functions given when solving the parametric logarithmic
        # derivative problem when integration elementary functions (see
        # Bronstein's book, page 255), so most likely this indicates a bug.
        return None

    roots = [(i, _rational_roots(i)) for i, _ in H]
    if not all(len(j) == i.degree() for i, j in roots):
        # If f is the logarithmic derivative of a k(t)-radical, then all the
        # roots of the resultant must be rational numbers.
        return None

    # [(a, i), ...], where i*log(a) is a term in the log-part of the integral
    # of f
    residues = [j for _, j in roots]
    # Note: this might be empty, but everything below should work find in that
    # case (it should be the same as if it were [[1, 1]])
    residueterms: list[tuple[TowerPoly, Fraction]] = []
    for j in range(len(H)):
        for i in residues[j]:
            q = i.as_fraction()
            if q is None:
                return None
            residueterms.append((H[j][1].subs(z, i), q))

    pe = _el(fa, fd) - _residue_derivation_element(H, DE, z)

    found_p = TowerPoly.from_element(pe, DE.t)
    if found_p is None:
        # f - Dg will be in k[t] if f is the logarithmic derivative of a k(t)-radical
        return None
    p = found_p

    if p.degree(DE.t) >= max(1, DE.d.degree(DE.t)):
        return None

    if case == 'auto':
        case = DE.case

    n: int
    u: RationalFunction
    if case == 'exp':
        wa, wd = DE.d.cancel(TowerPoly.monomial(DE.t, 1), include=True)
        with DecrementLevel(DE):
            pa, pd = frac_in(p, DE.t, cancel=True)
            wa, wd = frac_in((wa, wd), DE.t)
            found = parametric_log_deriv(pa, pd, wa, wd, DE)
        if found is None:
            return None
        n, e, u_found = found
        u = u_found*RationalFunction.generator(DE.t)**e

    elif case == 'primitive':
        with DecrementLevel(DE):
            pa, pd = frac_in(p, DE.t)
            radical = is_log_deriv_k_t_radical_in_field(pa, pd, DE, case='auto')
        if radical is None:
            return None
        n, u = radical

    elif case == 'base':
        # TODO: we can use more efficient residue reduction from ratint()
        if fd.gcd(fd.diff()).degree() > 0 or fa.degree() >= fd.degree():
            # f is the logarithmic derivative in the base case if and only if
            # f = fa/fd, fd is square-free, deg(fa) < deg(fd), and
            # gcd(fa, fd) == 1.  The last condition is handled by cancel() above.
            return None
        # Note: if residueterms = [], returns (1, 1)
        # f had better be 0 in that case.
        n = reduce(ilcm, [i.denominator for _, i in residueterms], 1)
        u = _ONE
        for poly, mult in residueterms:
            u = u*poly.as_element()**int(mult*n)
        return (n, u)

    elif case == 'tan' and _tower_has_I(DE, fa, fd):
        # sqrt(-1) in k: the special polynomials are t - I and t + I, with
        # D(t - I)/(t - I) == eta*(t + I) and D(t + I)/(t + I) == eta*(t - I)
        # (eta == Dt/(t**2 + 1) in k), so u == v*(t - I)**e1*(t + I)**e2 with
        # v in k* solves n*(a + b*t) == Du/u iff n*b == (e1 + e2)*eta and
        # n*a == Dv/v + (e1 - e2)*I*eta: b/eta == s1 in QQ, and the
        # parametric logarithmic derivative problem N*a == Dv/v + M*I*eta
        # over k gives (e1 - e2)/n == M/N (unique: I*eta is not the
        # logarithmic derivative of a k-radical, since (1 + I*t)/(1 - I*t)
        # is a hyperexponential monomial over k with that logarithmic
        # derivative times 2).  The least n is a multiple of N making
        # e1 == n*(s1 + M/N)/2 and e2 == n*(s1 - M/N)/2 integers.
        eta = DE.d.quo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
        a, bb = p.nth(0), p.nth(1)
        s1 = (bb/eta).as_fraction()
        if s1 is None:
            return None
        Nv, Mv, v0 = 1, 0, _ONE
        if not a.is_zero:
            with DecrementLevel(DE):
                aa, ad = frac_in(a, DE.t)
                ea, ed = frac_in(eta*_I_EL, DE.t)
                pld = parametric_log_deriv(aa, ad, ea, ed, DE)
            if pld is None:
                return None
            Nv, Mv, v0 = pld
        c2 = Fraction(Mv, Nv)
        h1, h2 = (s1 + c2)/2, (s1 - c2)/2
        n = reduce(ilcm, [Nv, h1.denominator, h2.denominator], 1)
        tf = RationalFunction.generator(DE.t)
        u = v0**(n//Nv)*(tf - _I_EL)**int(n*h1)*(tf + _I_EL)**int(n*h2)

    elif case == 'tan':
        # p == a + b*t with a, b in k, and u == v*(t**2 + 1)**e with v in
        # k* and e in ZZ (the special polynomial is t**2 + 1), so
        # n*p == Du/u is equivalent to n*a == Dv/v and n*b/(2*eta) == e,
        # where eta == Dt/(t**2 + 1) is in k.
        eta = DE.d.quo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
        a, bb = p.nth(0), p.nth(1)
        ratio = (bb/(eta*2)).as_fraction()
        if ratio is None:
            return None
        na: int
        v: RationalFunction
        if a.is_zero:
            na, v = 1, _ONE
        else:
            with DecrementLevel(DE):
                aa, ad = frac_in(a, DE.t)
                radical = is_log_deriv_k_t_radical_in_field(aa, ad, DE, case='auto')
            if radical is None:
                return None
            na, v = radical
        n = ilcm(na, ratio.denominator)
        tf = RationalFunction.generator(DE.t)
        u = v**(n//na)*(tf**2 + 1)**int(n*ratio)

    elif case in ('other_linear', 'other_nonlinear'):
        # XXX: If these are supported by the structure theorems, change to NotImplementedError.
        raise ValueError("The %s case is not supported in this function." % case)

    else:
        raise ValueError("case must be one of {'primitive', 'exp', 'tan', "
        "'base', 'auto'}, not %s" % case)

    common_denom = reduce(ilcm, [j.denominator for _, j in residueterms] + [n], 1)
    scaled = [(i, j*common_denom) for i, j in residueterms]
    m = common_denom//n
    if common_denom != n*m:  # Verify exact division
        raise ValueError("Inexact division")
    result = u**m
    for poly, mult in scaled:
        result = result*poly.as_element()**int(mult)

    return (common_denom, result)
