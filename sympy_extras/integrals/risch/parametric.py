r"""
Parametric elementary integration, and the Risch algorithm over towers with
monomials which are not elementary over the field below them (``erf``,
``Ei``, ``li``, ``Si`` and the like, given as monomials by hand).

The problem
===========

Let ``K = k(t)`` be a differential field of the Risch algorithm and ``t``
a primitive (``Dt`` in ``k``), hyperexponential (``Dt/t`` in ``k``) or
hypertangent (``Dt/(t**2 + 1)`` in ``k``) monomial over ``k``, with no
new constant.  The integration algorithm
reduces an integrand of ``K`` to an element ``f`` of ``k`` whose integral
over ``K`` is to be decided.  By Liouville's theorem, ``f`` has an
elementary integral over ``K`` if and only if there is a constant ``c``
such that::

    f - c*Dt             (t primitive),
    f - c*Dt/t           (t hyperexponential),   or
    f - c*Dt/(t**2 + 1)  (t hypertangent)

has an elementary integral over ``k`` (Bronstein, Sections 5.8, 5.9 and
5.10: for an elementary integral ``v + Sum(c_i*log(u_i))`` of ``f`` over
``K``, the poles of ``v`` and the logarithms of the normal polynomials of
``K`` cancel, ``v`` is ``c*t + v0`` with a constant ``c`` in the
primitive case, the ``u_i`` are ``t**n_i*w_i`` with ``w_i`` in ``k`` in
the hyperexponential case, ``c == Sum(c_i*n_i)``, and powers of ``t +
sqrt(-1)`` and ``t - sqrt(-1)`` times elements of ``k`` in the
hypertangent case, whose logarithmic derivatives are ``eta*(t -+
sqrt(-1))``).  When ``t`` is a logarithm (``Dt == Da/a``), an exponential
(``Dt/t == Da``) or a tangent (``Dt/(t**2 + 1) == Da``) the term ``c*Dt``
has an elementary integral itself and ``c == 0`` does; when
``t`` is not elementary over ``k``, ``c`` matters: the integral of
``x*erf(x)`` over ``QQ(x, exp(-x**2), erf(x))`` is elementary, its
remainder ``-x**2*exp(-x**2)/2`` over ``QQ(x, exp(-x**2))`` is not.

:func:`elementary_space` decides the *parametric elementary integration
problem*: given ``f, g_1, ..., g_m`` in ``K``, the set of the constants
``c`` such that ``f - Sum(c_i*g_i)`` has an elementary integral over
``K``, an affine subspace of ``C**m`` (the elementary integrands form a
vector space over the constants), or ``None`` when it is empty.  It runs
the steps of the integration algorithm with the ``c_i`` as unknowns,
every step being linear in them:

1. Hermite reduction (Section 5.3), of each of ``f`` and the ``g_i``.
2. The residues (Section 5.6, Theorem 5.6.1): the simple part ``A/d``
   (``d`` normal and square-free) has an elementary integral only if its
   residues ``rho(alpha) == (A/Dd)(alpha)`` at the roots ``alpha`` of ``d``
   are constants.  ``rho(alpha)`` lies in the algebraic extension
   ``k(alpha)``, whose derivation is ``D(alpha) == -kappa(d)(alpha)/d'(alpha)``
   (``kappa`` the derivation of the coefficients): ``D(rho(alpha)) == 0`` at
   every root is ``kappa(rho) - rho'*kappa(d)/d' == 0 mod d`` for ``rho ==
   A*(Dd)**-1 mod d``, a linear condition on the ``c_i`` over ``k``,
   whose constant solutions are given by ``ConstantSystem`` (Section 7.1).
   The simple part is then ``D(Sum(rho(alpha)*log(t - alpha)))``, up to
   ``eta*Sum(rho(alpha))`` in the hyperexponential case ``Dt == eta*t``
   and ``eta*Sum(rho(alpha)*(t + alpha))`` in the hypertangent case ``Dt
   == eta*(t**2 + 1)`` (traces, linear too).
3. The special part: in the hypertangent case, the powers of ``t**2 +
   1`` in the denominators, removed by the coupled differential system
   (5.20) of Section 5.10, here a parametric Risch differential equation
   over ``k(sqrt(-1))`` whose solutions are split into real and imaginary
   parts (``sqrt(-1)`` not in ``k``; ``NotImplementedError`` otherwise).
4. The polynomial part ``p == Sum(a_j*t**j)``: in the primitive case
   (Section 5.8) ``a_j == Dv_j + (j + 1)*v_{j+1}*Dt`` from the top down,
   the parametric limited integration problem (Section 7.2) of ``a_j``
   with ``Dt`` and the unknowns; in the hyperexponential case (Section
   5.9) ``a_j == Dv_j + j*eta*v_j`` for ``j != 0``, a parametric Risch
   differential equation (Section 7.1); in the hypertangent case (Section
   5.10) the polynomial reduction leaves ``r1*t + r0``, where
   ``r1/(2*eta)`` (the coefficient of ``log(t**2 + 1)``) must be a
   constant, a linear condition again.
5. The coefficient of ``t**0`` recursively over ``k``, with the extra
   unknown ``c`` of ``c*Dt``, ``c*Dt/t`` or ``c*Dt/(t**2 + 1)`` above
   (none for the monomials labeled as logarithms, exponentials, tangents
   or arc-tangents).

Over ``C(x)`` every rational function has an elementary integral.  The
other monomials (``'other_linear'``, ``'other_nonlinear'``) are not handled
(``NotImplementedError``).

:func:`integrate_unlabeled` is the Risch algorithm over a tower given by
hand: when the remainder handed down past a monomial ``t`` which is not
labeled ``'exp'``, ``'log'``, ``'tan'`` or ``'atan'`` in ``DE.exts`` has no
elementary integral over ``k``, the constant ``c`` above is found (or
proved not to exist) with :func:`elementary_space`.

This module is original code (no part of it is ported from SymPy).

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Chapter 5 (the integration
   algorithm), Section 7.1 (``ConstantSystem``, the parametric Risch
   differential equation), Section 7.2 (limited integration).
.. [SSC] M. F. Singer, B. D. Saunders, B. F. Caviness, "An extension of
   Liouville's theorem on integration in finite terms", SIAM J. Comput.
   14 (1985): integration over towers with ``erf`` and ``Ei``.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> from sympy_extras.integrals.risch.parametric import integrate_unlabeled
>>> x, t1, t2 = symbols('x t1 t2')

``t1 == exp(-x**2)`` and ``t2 == sqrt(pi)*erf(x)/2`` (``Dt2 == t1``), a
monomial which is not labeled:

>>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(-2*x*t1, t1),
...     TowerPoly.from_expr(t1, t2)], exts=['exp', None], extargs=[-x**2, None],
...     fa=TowerPoly.from_expr(x*t2, t2))
>>> integrate_unlabeled(x*t2, DE)
(t1*x/4 + t2*x**2/2 - t2/4, 0)

(the remainder ``-x**2*exp(-x**2)/2`` of the integration over ``t2`` has
no elementary integral over ``QQ(x, t1)``, but ``-x**2*t1/2 + t1/4 ==
-x**2*t1/2 + Dt2/4`` has one).
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import I, Integer
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions.elementary.trigonometric import atan
from .constants import normalize_constants
from .polymatrix import FieldMatrix
from .risch import (DecrementLevel, DifferentialExtension, LaurentPolynomial, NonElementaryIntegral, as_poly_1t,
                    derivation, derivation_element, frac_in, hermite_reduce)
from .tower import RationalFunction, TowerPoly

__all__ = ['CAffine', 'elementary_space', 'has_unlabeled_monomials', 'integrate_unlabeled']

Vector = tuple[RationalFunction, ...]

_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)


# ---------------------------------------------------------------------
# affine subspaces of C**n

class CAffine:
    """The set ``point + span(basis)`` of ``C**dim``, ``C`` the constants
    of the field (the basis vectors need not be independent).

    >>> from sympy_extras.integrals.risch.parametric import CAffine
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> one, two = RationalFunction.from_int(1), RationalFunction.from_int(2)
    >>> S = CAffine(2, (one, two), [(two, one)])
    >>> S.project(1).point
    (1,)
    """

    __slots__ = ('dim', 'point', 'basis')

    def __init__(self, dim: int, point: Vector, basis: Sequence[Vector]) -> None:
        self.dim: Final[int] = dim
        self.point: Final[Vector] = point
        self.basis: Final[tuple[Vector, ...]] = tuple(basis)

    @staticmethod
    def full(dim: int) -> CAffine:
        """The whole of ``C**dim``."""
        return CAffine(dim, tuple(_ZERO for _ in range(dim)),
                       [tuple(_ONE if i == j else _ZERO for j in range(dim)) for i in range(dim)])

    def project(self, r: int) -> CAffine:
        """The projection on the first ``r`` coordinates."""
        return CAffine(r, self.point[:r], [b[:r] for b in self.basis if any(b[:r])])

    def image(self, lam: Sequence[RationalFunction], origin: bool = True) -> Vector:
        """``point + Sum(lam_i*basis_i)`` (without the point if not
        ``origin``)."""
        out = list(self.point) if origin else [_ZERO]*self.dim
        for li, b in zip(lam, self.basis):
            if li:
                for k in range(self.dim):
                    if b[k]:
                        out[k] = out[k] + li*b[k]
        return tuple(out)

    def compose(self, inner: CAffine) -> CAffine:
        """The image of ``inner`` (a subset of the coordinates ``lam`` of
        the basis) under ``lam -> point + Sum(lam_i*basis_i)``; its basis
        is indexed like the one of ``inner`` (the zero vectors kept)."""
        if inner.dim != len(self.basis):
            raise ValueError('the dimensions do not match')
        return CAffine(self.dim, self.image(inner.point), [self.image(v, False) for v in inner.basis])

    def __repr__(self) -> str:
        return 'CAffine(point=%s, basis=%s)' % (list(self.point), [list(b) for b in self.basis])


def _constant_solutions(rows: Sequence[Sequence[RationalFunction]], rhs: Sequence[RationalFunction], n: int,
                        DE: DifferentialExtension) -> Optional[CAffine]:
    """The constant solutions ``c`` of ``Sum(rows[i][j]*c_j) == rhs[i]``
    over the field of the current level (``ConstantSystem``, Section 7.1),
    ``None`` when there is none."""
    if not rows:
        return CAffine.full(n)
    if n == 0:
        return CAffine.full(0) if all(v.is_zero for v in rhs) else None
    from .prde import constant_system
    # the numerical constants in their normal form: no division by a
    # hidden zero such as log(4) - 2*log(2)
    flat = normalize_constants([e for r in rows for e in r] + list(rhs), DE.T)
    A = FieldMatrix.from_rows([flat[i*n:(i + 1)*n] for i in range(len(rows))], cols=n)
    u = FieldMatrix.column(flat[len(rows)*n:])
    B, v = constant_system(A, u, DE)
    if any(e.has(*DE.T) for e in v):
        return None
    R, pivots = B.row_join(v).rref()
    if n in pivots:
        return None
    point = [_ZERO]*n
    for i, j in enumerate(pivots):
        point[j] = R.entry(i, n)
    basis: list[Vector] = []
    for free in range(n):
        if free in pivots:
            continue
        vec = [_ZERO]*n
        vec[free] = _ONE
        for i, j in enumerate(pivots):
            e = R.entry(i, free)
            if e:
                vec[j] = -e
        basis.append(tuple(vec))
    return CAffine(n, tuple(point), basis)


def _nullspace_slice(W: Sequence[FieldMatrix], m: int) -> Optional[tuple[Vector, list[Vector], Vector, list[Vector]]]:
    """From a basis ``W`` of the solutions ``(c_0, c_1, ..., c_m, d_1,
    ...)`` of a homogeneous parametric problem, those with ``c_0 == 1``:
    ``(point_c, basis_c, point_d, basis_d)`` with ``c == (c_1, ...,
    c_m)``; ``None`` when ``c_0`` vanishes on all of them."""
    vectors = [w.flat() for w in W]
    pivot = next((v for v in vectors if v[0]), None)
    if pivot is None:
        return None
    inv = pivot[0].invert()
    p = [e*inv for e in pivot]
    basis_c: list[Vector] = []
    basis_d: list[Vector] = []
    for v in vectors:
        if v is pivot:
            continue
        w = [a - v[0]*b for a, b in zip(v, p)] if v[0] else list(v)
        basis_c.append(tuple(w[1:m + 1]))
        basis_d.append(tuple(w[m + 1:]))
    return tuple(p[1:m + 1]), basis_c, tuple(p[m + 1:]), basis_d


# ---------------------------------------------------------------------
# families f + Sum(u_k*e_k)

class _Family:
    """The elements ``e0 + Sum(u_k*es[k])`` of the field, affine in the
    unknown constants ``u``."""

    __slots__ = ('e0', 'es')

    def __init__(self, e0: RationalFunction, es: Sequence[RationalFunction]) -> None:
        self.e0: Final[RationalFunction] = e0
        self.es: Final[tuple[RationalFunction, ...]] = tuple(es)

    def substitute(self, S: CAffine) -> _Family:
        """The family in the coordinates ``lam`` of ``u == point +
        Sum(lam_i*basis_i)``."""
        return _Family(_combine(self.e0, self.es, S.point), [_combine(_ZERO, self.es, b) for b in S.basis])


def _combine(e0: RationalFunction, es: Sequence[RationalFunction], u: Sequence[RationalFunction]) -> RationalFunction:
    total = e0
    for e, c in zip(es, u):
        if c and e:
            total = total + e*c
    return total


def _labeled(DE: DifferentialExtension, index: int) -> bool:
    """Whether the monomial ``DE.T[index]`` is labeled as a logarithm, an
    exponential, a tangent or an arc-tangent in ``DE.exts``."""
    return 0 < index <= len(DE.exts) and DE.exts[index - 1] is not None


def _current_index(DE: DifferentialExtension) -> int:
    return len(DE.T) + DE.level


def _direction(DE: DifferentialExtension) -> Optional[RationalFunction]:
    """The ``Dt`` (primitive), ``Dt/t`` (hyperexponential) or ``Dt/(t**2 +
    1)`` (hypertangent) of the monomial ``t`` of the current level when it
    is not labeled (the term ``c*Dt`` of the module docstring), ``None``
    otherwise."""
    if _labeled(DE, _current_index(DE)):
        return None
    if DE.case == 'primitive':
        return DE.d.as_element()
    if DE.case == 'exp':
        return DE.d.quo(TowerPoly.monomial(DE.t, 1)).as_element()
    if DE.case == 'tan':
        return DE.d.exquo(TowerPoly.from_list([1, 0, 1], DE.t)).as_element()
    return None


def _direction_integral(DE: DifferentialExtension) -> Expr:
    """The integral over ``k(t)`` of :func:`_direction`: ``t``, ``log(t)``
    or ``atan(t)``."""
    if DE.case == 'primitive':
        return DE.t
    if DE.case == 'exp':
        return log(DE.t)
    return atan(DE.t)


# ---------------------------------------------------------------------
# the space of the parameters

def elementary_space(f: RationalFunction, G: Sequence[RationalFunction], DE: DifferentialExtension
                     ) -> Optional[CAffine]:
    """
    The constants ``c`` such that ``f - Sum(c_i*G[i])`` has an elementary
    integral over the field of the current level of ``DE``: an affine
    subspace of ``C**len(G)`` (:class:`CAffine`), or ``None`` when there is
    none (a proof: see the module docstring).

    ``NotImplementedError`` for the levels which are not primitive,
    hyperexponential or ``C(x)``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
    >>> from sympy_extras.integrals.risch.parametric import elementary_space
    >>> x, t = symbols('x t')
    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(-2*x*t, t)],
    ...     exts=['exp'], extargs=[-x**2])
    >>> R = RationalFunction.from_expr

    ``x**2*exp(-x**2) - c*exp(-x**2)`` has an elementary integral exactly
    for ``c == 1/2``, ``exp(-x**2)/x - c*exp(-x**2)`` for no ``c``:

    >>> elementary_space(R(x**2*t), [R(t)], DE).point
    (1/2,)
    >>> elementary_space(R(t/x), [R(t)], DE) is None
    True
    """
    return _space(_Family(f, [-g for g in G]), DE)


def _space(F: _Family, DE: DifferentialExtension) -> Optional[CAffine]:
    """The constants ``u`` for which ``F.e0 + Sum(u_k*F.es[k])`` has an
    elementary integral over the field of the current level."""
    n = len(F.es)
    case = DE.case
    if case == 'base':
        # every rational function has an elementary integral
        return CAffine.full(n)
    if case not in ('primitive', 'exp', 'tan'):
        raise NotImplementedError('the parametric elementary integration over a %s monomial (%s) is not '
                                  'implemented' % (case, DE.t))
    t = DE.t
    elements = [F.e0] + list(F.es)
    if not any(e.has(t) for e in elements):
        return _down(F, DE)
    if case == 'tan':
        from .risch import _sqrt_minus_one_in_field
        if _sqrt_minus_one_in_field(DE, *[TowerPoly.from_element_strict(e.numerator(), t) for e in elements]):
            raise NotImplementedError('the parametric elementary integration over the hypertangent monomial %s '
                                      'with sqrt(-1) in the field is not implemented' % t)

    # 1. Hermite reduction
    reduced = [hermite_reduce(*frac_in(e, t, cancel=True), DE) for e in elements]
    simple = [h for _, h, _ in reduced]
    rest = [r[0].as_element()/r[1].as_element() for _, _, r in reduced]

    # 2. the residues at the normal poles
    d = TowerPoly.one(t)
    for _, hd in simple:
        d = d.lcm(hd)
    d = d.monic()
    outer = CAffine.full(n)
    if d.degree() > 0:
        Dd = derivation(d, DE)
        inv = Dd.invert(d)
        rho = [((ha*d.quo(hd))*inv).rem(d) for ha, hd in simple]
        kd = derivation(d, DE, coefficientD=True)
        dpinv = d.diff().invert(d)
        deltas = [(derivation(r, DE, coefficientD=True) - r.diff()*kd*dpinv).rem(d) for r in rho]
        rows = [[delta.nth(i) for delta in deltas[1:]] for i in range(d.degree())]
        rhs = [-deltas[0].nth(i) for i in range(d.degree())]
        S = _constant_solutions(rows, rhs, n, DE)
        if S is None:
            return None
        if case == 'exp':
            # Sum(rho(alpha)*D(t - alpha)/(t - alpha)) == simple part +
            # eta*Sum(rho(alpha))
            from .logderivative import _trace
            eta = DE.d.quo(TowerPoly.monomial(t, 1)).as_element()
            rest = [r - eta*_trace(rh, d) for r, rh in zip(rest, rho)]
        elif case == 'tan':
            # D(t - alpha)/(t - alpha) == eta*(t + alpha) + (Dd/d')(alpha)/(t - alpha)
            from .logderivative import _trace
            eta = DE.d.exquo(TowerPoly.from_list([1, 0, 1], t)).as_element()
            tt = TowerPoly.monomial(t, 1)
            rest = [r - eta*(RationalFunction.generator(t)*_trace(rh, d) + _trace((rh*tt).rem(d), d))
                    for r, rh in zip(rest, rho)]
        outer = S
        F = _Family(rest[0], rest[1:]).substitute(S)
    else:
        F = _Family(rest[0], rest[1:])

    # 3. the polynomial part
    if case == 'primitive':
        found = _primitive_polynomial(F, DE)
    elif case == 'exp':
        found = _hyperexponential_polynomial(F, DE)
    else:
        found = _hypertangent_reduced(F, DE)
    if found is None:
        return None
    return outer.compose(found)


def _down(F: _Family, DE: DifferentialExtension) -> Optional[CAffine]:
    """The family in ``k`` (no ``t``): recursively over ``k``, with the
    extra unknown of ``c*Dt`` or ``c*Dt/t`` when ``t`` is not labeled."""
    direction = _direction(DE)
    es = list(F.es) + ([direction] if direction is not None else [])
    with DecrementLevel(DE):
        found = _space(_Family(F.e0, es), DE)
    if found is None:
        return None
    return found.project(len(F.es))


def _limited_space(f: RationalFunction, ws: Sequence[RationalFunction], DE: DifferentialExtension
                   ) -> Optional[tuple[Vector, list[Vector], RationalFunction, list[RationalFunction]]]:
    """All the solutions of the limited integration problem ``f == Dv +
    Sum(c_i*ws[i])`` (Section 7.2) over the field of the current level:
    ``(point_c, basis_c, point_v, basis_v)``, ``c`` and ``v`` affine in the
    same parameters; ``None`` when there is none."""
    from .prde import _prde_normalized_solve, limited_integrate_reduce
    t = DE.t
    fa, fd = frac_in(f, t, cancel=True)
    fa, fd = fa.mul_ground(fd.LC().invert()), fd.monic()
    G = [frac_in(w, t, cancel=True) for w in ws]
    A, b, h, N, g, V = limited_integrate_reduce(fa, fd, G, DE)
    hs, C = _prde_normalized_solve(A, b, [g] + V, h, DE, n=N)
    found = _nullspace_slice(C.nullspace(), len(ws))
    if found is None:
        return None
    point_c, basis_c, point_d, basis_d = found

    def value(d: Vector) -> RationalFunction:
        total = _ZERO
        for di, (ha, hd) in zip(d, hs):
            if di:
                total = total + di*ha.as_element()/hd.as_element()
        return total
    return point_c, basis_c, value(point_d), [value(bd) for bd in basis_d]


def _primitive_polynomial(F: _Family, DE: DifferentialExtension) -> Optional[CAffine]:
    """The polynomial part in the primitive case (``IntegratePrimitivePolynomial``
    of Section 5.8 with the unknowns): ``a_m == Dv + e*Dt`` from the top
    degree down, ``v`` in ``k`` and ``e`` a constant, then ``t**0``."""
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
        # a0 + Sum(u_k*a_k) == Dv + e*Dt: the limited integration of a0
        # with the special elements Dt and -a_k
        with DecrementLevel(DE):
            found = _limited_space(a0, [Dt] + [-ak for ak in a], DE)
        if found is None:
            return None
        point_c, basis_c, point_v, basis_v = found
        # the new unknowns: the parameters of this solution space
        step = CAffine(len(Ps), point_c[1:], [b[1:] for b in basis_c])
        outer = outer.compose(step)

        def new_poly(origin: bool, c: Vector, v: RationalFunction) -> TowerPoly:
            total = P0 if origin else TowerPoly.zero(t)
            for ck, P in zip(c[1:], Ps):
                if ck:
                    total = total + P.mul_ground(ck)
            # minus D(e*t**(m + 1)/(m + 1) + v*t**m)
            q = c[0]*tt**(m + 1)/RationalFunction.from_int(m + 1) + v*tt**m
            return total - TowerPoly.from_element_strict(derivation_element(q, DE), t)
        P0, Ps = new_poly(True, point_c, point_v), [new_poly(False, bc, bv) for bc, bv in zip(basis_c, basis_v)]
        if P0.degree() >= m or any(P.degree() >= m for P in Ps):
            raise RuntimeError('the parametric integration of a primitive polynomial did not lower its degree')
    inner = _down(_Family(P0.nth(0), [P.nth(0) for P in Ps]), DE)
    if inner is None:
        return None
    return outer.compose(inner)


def _hyperexponential_polynomial(F: _Family, DE: DifferentialExtension) -> Optional[CAffine]:
    """The Laurent polynomial part in the hyperexponential case
    (``IntegrateHyperexponentialPolynomial`` of Section 5.9 with the
    unknowns): ``a_j == Dv + j*eta*v`` for ``j != 0``, then ``t**0``."""
    from .prde import param_rischDE
    t = DE.t
    n = len(F.es)
    eta = DE.d.quo(TowerPoly.monomial(t, 1)).as_element()
    L0 = as_poly_1t(F.e0, t)
    Ls = [as_poly_1t(e, t) for e in F.es]
    outer = CAffine.full(n)
    degrees = sorted({j for L in [L0] + Ls for j in L.coefficients if j})
    for j in degrees:
        with DecrementLevel(DE):
            ja, jd = frac_in(eta*j, DE.t, cancel=True)
            G = [frac_in(L.nth(j), DE.t, cancel=True) for L in [L0] + Ls]
            _, C = param_rischDE(ja, jd, G, DE)
            # (the solutions are those of C*(c, d) == 0, of the equation
            # Dv + j*eta*v == c_0*a0_j + Sum(c_k*a_k,j))
            found = _nullspace_slice(C.nullspace(), len(Ls))
        if found is None:
            return None
        point_c, basis_c, _, _ = found
        step = CAffine(len(Ls), point_c, basis_c)
        outer = outer.compose(step)
        L0, Ls = (_laurent_combination(L0, Ls, point_c, True, j),
                  [_laurent_combination(L0, Ls, bc, False, j) for bc in basis_c])
    inner = _down(_Family(L0.nth(0), [L.nth(0) for L in Ls]), DE)
    if inner is None:
        return None
    return outer.compose(inner)


def _split_i(e: RationalFunction) -> tuple[RationalFunction, RationalFunction]:
    """``(a, b)`` with ``e == a + I*b`` (``I`` not in the field of ``a``
    and ``b``; the canonical denominators are free of ``I``)."""
    return e.subs(I, _ZERO), e.diff(I)


def _hypertangent_reduced(F: _Family, DE: DifferentialExtension) -> Optional[CAffine]:
    """The reduced part in the hypertangent case (``IntegrateHypertangentReduced``
    of Section 5.10 with the unknowns, ``sqrt(-1)`` not in ``k``), then the
    polynomial part.

    At the highest power ``m`` of ``t**2 + 1`` in the denominators,
    ``p*(t**2 + 1)**m == a*t + b mod t**2 + 1`` and ``(c*t + d)/(t**2 +
    1)**m`` removes it when ``Dc - 2*m*eta*d == a`` and ``Dd + 2*m*eta*c ==
    b`` (the coupled system (5.20)), that is ``Dy + 2*m*eta*I*y == a +
    I*b`` for ``y == c + I*d`` in ``k(I)``: the parametric Risch
    differential equation over ``k(I)`` (Section 7.1), whose solutions are
    split into their real and imaginary parts to keep the unknowns in
    the constants of ``k``."""
    from .prde import param_rischDE
    from .rde import order_at
    t = DE.t
    h2 = TowerPoly.from_list([1, 0, 1], t)
    eta = DE.d.exquo(h2).as_element()
    outer = CAffine.full(len(F.es))
    tt = RationalFunction.generator(t)
    i_rf = RationalFunction.generator(I)
    while True:
        elements = [F.e0] + list(F.es)
        fractions = [frac_in(e, t, cancel=True) for e in elements]
        m = max(order_at(fd, h2, t) for _, fd in fractions)
        if m <= 0:
            break
        ws: list[RationalFunction] = []
        for fa, fd in fractions:
            r = (fa*h2**m).exquo(fd).rem(h2) if order_at(fd, h2, t) == m else TowerPoly.zero(t)
            ws.append(r.nth(1) + i_rf*r.nth(0))
        n = len(F.es)
        with DecrementLevel(DE):
            fa2, fd2 = frac_in(eta*i_rf*(2*m), DE.t, cancel=True)
            hs, C = param_rischDE(fa2, fd2, [frac_in(w, DE.t, cancel=True) for w in ws], DE)
        nh = len(hs)
        # C*(c_0, ..., c_n, e_1, ..., e_r) == 0 with the c real and the e
        # complex: the real and the imaginary parts of the rows, in the
        # unknowns (c, Re(e), Im(e))
        rows: list[list[RationalFunction]] = []
        for k in range(C.rows):
            row = [_split_i(C.entry(k, j)) for j in range(C.cols)]
            rows.append([a for a, _ in row[:n + 1]] + [a for a, _ in row[n + 1:]] + [-b for _, b in row[n + 1:]])
            rows.append([b for _, b in row[:n + 1]] + [b for _, b in row[n + 1:]] + [a for a, _ in row[n + 1:]])
        width = n + 1 + 2*nh
        W = FieldMatrix.from_rows(rows, cols=width).nullspace() if rows else \
            [FieldMatrix.column([_ONE if i == j else _ZERO for i in range(width)]) for j in range(width)]
        found = _nullspace_slice(W, n)
        if found is None:
            return None
        point_c, basis_c, point_d, basis_d = found
        step = CAffine(n, point_c, basis_c)
        outer = outer.compose(step)

        def removed(origin: bool, c: Vector, e: Vector) -> RationalFunction:
            total = F.e0 if origin else _ZERO
            for ck, ek in zip(c, F.es):
                if ck:
                    total = total + ck*ek
            y = _ZERO
            for j, (ha, hd) in enumerate(hs):
                coefficient = e[j] + i_rf*e[nh + j]
                if coefficient:
                    y = y + coefficient*ha.as_element()/hd.as_element()
            yr, yi = _split_i(y)
            q0 = (yr*tt + yi)/h2.as_element()**m
            return total - derivation_element(q0, DE)
        F = _Family(removed(True, point_c, point_d), [removed(False, bc, bd) for bc, bd in zip(basis_c, basis_d)])

    # the polynomial part (IntegrateHypertangentPolynomial): p == Dq + r1*t
    # + r0, where c == r1/(2*eta) must be a constant (the coefficient of
    # log(t**2 + 1)); r0 is handed down
    from .risch import polynomial_reduce
    parts = [polynomial_reduce(TowerPoly.from_element_strict(e, t), DE)[1] for e in [F.e0] + list(F.es)]
    cs = [r.nth(1)/(eta*2) for r in parts]
    with DecrementLevel(DE):
        derivatives = [derivation_element(c, DE) for c in cs]
        S = _constant_solutions([derivatives[1:]], [-derivatives[0]], len(F.es), DE)
    if S is None:
        return None
    reduced = _Family(parts[0].nth(0), [r.nth(0) for r in parts[1:]]).substitute(S)
    inner = _down(reduced, DE)
    if inner is None:
        return None
    return outer.compose(S).compose(inner)


def _laurent_combination(L0: LaurentPolynomial, Ls: Sequence[LaurentPolynomial], c: Vector, origin: bool,
                         j: int) -> LaurentPolynomial:
    """``L0 + Sum(c_k*Ls[k])`` (without ``L0`` if not ``origin``) without
    its term in ``t**j``."""
    coefficients: dict[int, RationalFunction] = dict(L0.coefficients) if origin else {}
    for ck, L in zip(c, Ls):
        if ck:
            for i, a in L.coefficients.items():
                coefficients[i] = coefficients.get(i, _ZERO) + ck*a
    coefficients.pop(j, None)
    return LaurentPolynomial(coefficients, L0.gen)


# ---------------------------------------------------------------------
# the integration over a tower with monomials which are not labeled

def has_unlabeled_monomials(DE: DifferentialExtension) -> bool:
    """Whether a monomial of the tower is not labeled ``'exp'``,
    ``'log'``, ``'tan'`` or ``'atan'`` in ``DE.exts`` (a tower given by
    hand, with nonelementary monomials such as ``erf`` or ``Ei``).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.parametric import has_unlabeled_monomials
    >>> x, t = symbols('x t')
    >>> has_unlabeled_monomials(DifferentialExtension.manual([TowerPoly.from_expr(1, x),
    ...     TowerPoly.from_expr(1/x, t)]))
    True
    >>> has_unlabeled_monomials(DifferentialExtension.manual([TowerPoly.from_expr(1, x),
    ...     TowerPoly.from_expr(1/x, t)], exts=['log'], extargs=[x]))
    False
    """
    return any(not _labeled(DE, i) for i in range(1, len(DE.T)))


def integrate_unlabeled(f: Expr, DE: DifferentialExtension, conds: str = 'piecewise') -> tuple[Expr, Expr]:
    """
    The integral of ``DE.fa/DE.fd`` over the tower ``DE``, ``(ans, i)``
    as :func:`~.risch.risch_integrate_separate`: ``ans`` elementary and
    ``i`` a :class:`~.risch.NonElementaryIntegral` (proved) or ``0``.

    The integration algorithm of Bronstein's Chapter 5, level by level,
    where the remainder in ``k`` handed down past a primitive or
    hyperexponential monomial ``t`` which is not labeled is the one
    ``f - c*Dt`` (or ``f - c*Dt/t``) with the constant ``c`` of
    :func:`elementary_space` (see the module docstring): ``c == 0`` is
    tried first, the space of the ``c`` only when the remainder is not
    elementary for it.  ``f`` is the integrand as given (the answer
    ``Integral(f)`` when nothing is integrated).

    ``NotImplementedError`` for the monomials which are not labeled and
    neither primitive nor hyperexponential, when the remainder has no
    elementary integral with ``c == 0``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.risch import DifferentialExtension
    >>> from sympy_extras.integrals.risch.tower import TowerPoly
    >>> from sympy_extras.integrals.risch.parametric import integrate_unlabeled
    >>> x, t1, t2 = symbols('x t1 t2')

    ``t1 == exp(x**2)`` and ``t2 == exp(Integral(exp(x**2), x))``, a
    hyperexponential monomial (``Dt2 == t1*t2``) which is not labeled:

    >>> DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(2*x*t1, t1),
    ...     TowerPoly.from_expr(t1*t2, t2)], exts=['exp', None], extargs=[x**2, None],
    ...     fa=TowerPoly.from_expr(t1 + 1, t2))
    >>> integrate_unlabeled(t1 + 1, DE)
    (x + log(t2), 0)
    """
    from .risch import _subs
    ans, i = _integrate(DE.fa, DE.fd, DE, conds)
    result = DE.restore_hyperbolic(DE.restore_sincos(_subs(ans, DE.backsubs), drop_constants=True),
                                   drop_constants=True)
    if isinstance(i, NonElementaryIntegral):
        if result == Integer(0):
            return result, NonElementaryIntegral(f, DE.x)
        return result, NonElementaryIntegral(DE.restore_hyperbolic(DE.restore_sincos(
            _subs(i.function, DE.backsubs))), i.variable)
    return result, Integer(0)


def _integrate(fa: TowerPoly, fd: TowerPoly, DE: DifferentialExtension, conds: str) -> tuple[Expr, Expr]:
    """``(ans, i)`` for ``fa/fd`` over the field of the current level."""
    from .rationaltools import ratint
    from .risch import integrate_hyperexponential, integrate_hypertangent, integrate_primitive
    case = DE.case
    if case != 'base' and not fa.has(DE.t) and not fd.has(DE.t):
        return _hand_down(fa.as_element()/fd.as_element(), DE, conds)
    fa, fd = fa.cancel(fd, include=True)
    if case == 'base':
        return ratint((fa.as_expr(), fd.as_expr()), DE.x), Integer(0)
    if case == 'exp':
        ans, i, b = integrate_hyperexponential(fa, fd, DE, conds=conds)
    elif case == 'primitive':
        ans, i, b = integrate_primitive(fa, fd, DE)
    elif case == 'tan':
        ans, i, b = integrate_hypertangent(fa, fd, DE)
    else:
        raise NotImplementedError('Only exponential, logarithmic, hypertangent and primitive extensions are '
                                  'currently supported.')
    if not b:
        # a proof over k(t) whatever k is (Bronstein, Sections 5.6, 5.8,
        # 5.9, 5.10: no step assumes that k is elementary)
        return ans, i
    below, rest = _hand_down(RationalFunction.from_expr(i), DE, conds)
    return add(ans, below), rest


def _hand_down(g: RationalFunction, DE: DifferentialExtension, conds: str) -> tuple[Expr, Expr]:
    """``(ans, i)`` for ``g`` in ``k`` over ``k(t)``, ``t`` the monomial of
    the current level."""
    labeled = _labeled(DE, _current_index(DE))
    direction = _direction(DE)
    t = DE.t
    with DecrementLevel(DE):
        try:
            ans, i = _integrate(*frac_in(g, DE.t, cancel=True), DE, conds)
            refused: Optional[NotImplementedError] = None
        except NotImplementedError as error:
            ans, i, refused = Integer(0), Integer(0), error
    if refused is None and not isinstance(i, NonElementaryIntegral):
        return ans, i
    if labeled:
        # the derivative of t is a logarithmic derivative or a derivative
        # in k: g has an elementary integral over k(t) iff it has one over k
        if refused is not None:
            raise refused
        return ans, i
    if direction is None:
        if refused is not None:
            raise refused
        raise NotImplementedError('Deciding the integral of %s over the monomial %s, which is neither labeled nor '
                                  'primitive nor hyperexponential (D%s == %s), is not implemented.'
                                  % (g.as_expr(), t, t, DE.d.as_expr()))
    with DecrementLevel(DE):
        S = elementary_space(g, [direction], DE)
    if S is None:
        # no constant c makes g - c*direction elementary over k: by
        # Liouville's theorem (module docstring) g has no elementary
        # integral over k(t)
        if refused is not None:
            return Integer(0), NonElementaryIntegral(g.as_expr(), DE.x)
        return ans, i
    if refused is not None and (S.point[0].is_zero or any(b[0] for b in S.basis)):
        # c == 0 is in the space: the refusal stands
        raise refused
    c = S.point[0]
    term = mul(c.as_expr(), _direction_integral(DE))
    with DecrementLevel(DE):
        below, rest = _integrate(*frac_in(g - c*direction, DE.t, cancel=True), DE, conds)
    if isinstance(rest, NonElementaryIntegral):
        raise NotImplementedError('The integration of %s over %s found no elementary integral for the constant %s '
                                  'of its parametric problem.' % (g.as_expr(), t, c.as_expr()))
    return add(term, below), rest
