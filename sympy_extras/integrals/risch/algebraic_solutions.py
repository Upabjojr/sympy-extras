r"""
A proof that a first order differential equation ``theta' == F(x, theta)``
has no algebraic solution, by the residue theorem on the curve of a
hypothetical one: the special polynomials of nonlinear monomials ``Dt ==
F(x, t)`` over ``QQ(x)`` whose ``Sirr`` is then empty.

Explanation
===========

The special irreducible polynomials of a monomial ``t`` over ``k ==
QQ(x)`` (``p | Dp``, Definition 3.4.2 of Bronstein's book) are those whose
roots are algebraic solutions over ``k`` of ``theta' == F(x, theta) ==
Sum(d_i*theta**i)`` (``Dt == F(x, t)``, of degree ``delta >= 2``). This
module proves, when it can, that there is none, for ``d_delta`` a nonzero
rational number and ``d_i`` in ``QQ[x]``, ``d_0 != 0``.

Let ``theta`` be such a solution, of degree ``m`` over ``Qbar(x)``, and
``X`` the curve of ``Qbar(x, theta)``. The differential ``eta ==
d_delta*theta**(delta - 1)*dx`` has residues summing to 0 on ``X``:

* at a place over a finite ``x0`` where ``theta`` is finite, ``eta`` is
  regular (the ``d_i`` are polynomials);
* at a pole of ``theta`` over a finite ``x0`` (a *movable* singularity),
  with ``v(theta) == -k`` and the ramification ``e``: ``v(theta') ==
  -k - e`` and ``v(d_delta*theta**delta) == -k*delta`` give ``e ==
  k*(delta - 1)``, the leading coefficients ``c**(delta - 1) ==
  -1/((delta - 1)*d_delta)``, and the residue of ``eta`` is ``e*d_delta*
  c**(delta - 1) == -k < 0``;
* at the places over infinity the branches of ``theta`` are formal
  Puiseux series solutions of the equation, ``theta == A*x**mu + ...``
  with ``mu`` the slope of an edge of the Newton polygon of ``F`` at
  infinity (the points ``(i, deg(d_i))``) and ``A`` a root of its edge
  polynomial; ``theta'`` never enters the leading balance (``d_0 != 0``),
  and for a simple root ``A`` the series is unique, every coefficient
  following from the linear term ``F_theta*delta_theta`` which dominates
  ``delta_theta'``. A place with ramification ``e`` and its ``e`` branches
  contributes ``-e`` times the coefficient ``rho`` of ``x**-1`` in
  ``d_delta*theta**(delta - 1)`` along them.

So ``Sum(rho)`` over the ``m`` branches at infinity is ``-Sum(k) <= 0``.
The branches form a multiset of the formal solutions stable under the
conjugations of ``Qbar`` over ``QQ``: grouping the roots ``A`` by the
irreducible factors of the edge polynomials over ``QQ``, ``Sum(rho)`` over
such an orbit is a rational number (a trace). When every orbit has a
positive trace, no algebraic solution exists, and ``Sirr`` is empty.

This is only a sufficient condition: a trace 0 or negative, a multiple
root of an edge polynomial, coefficients which are not polynomials (fixed
singularities at finite points) or not rational, all leave the question
open (``False``).

Examples
========

``Dt == t**3 + x``: the branches at infinity are ``theta == A*x**(1/3) -
x**(-4/3)/(9*A**4) + ...`` with ``A**3 == -1``, and ``theta**2`` has the
coefficient ``rho == 2/9`` of ``x**-1`` on each (the orbits ``A == -1``
and ``A**2 - A + 1 == 0``): no algebraic solution, no special
polynomial. ``Dt == t**2 - x**2 + 1`` has the
solution ``x``, and the orbit ``A == 1`` has the trace 0.

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> from sympy_extras.integrals.risch.algebraic_solutions import no_algebraic_solutions, branch_traces
>>> x, t = symbols('x t')
>>> tower = lambda Dt: DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(Dt, t)])
>>> [(str(mu), [str(c) for c in q], str(trace)) for mu, q, trace in branch_traces(tower(t**3 + x))]
[('1/3', ['1', '1'], '2/9'), ('1/3', ['1', '-1', '1'], '4/9')]
>>> no_algebraic_solutions(tower(t**3 + x)), no_algebraic_solutions(tower(t**2 - x**2 + 1))
(True, False)

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Section 3.4 (special
   polynomials).
.. [Chevalley] C. Chevalley, *Introduction to the Theory of Algebraic
   Functions of One Variable*, AMS, 1951: the residue theorem.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Optional, Sequence

from sympy_extras.polys.domains import QQ
from sympy_extras.polys.densearith import dup_mul, dup_rem
from sympy_extras.polys.euclidtools import dup_gcd, dup_invert
from sympy_extras.polys.factortools import dup_qq_factor
from .risch import DifferentialExtension
from .tower import TowerPoly

__all__ = ['no_algebraic_solutions', 'branch_traces']

#: an element of QQ[A]/(q), dense, highest degree first
Element = list[Fraction]
#: a Laurent series in s: exponent -> coefficient
Series = dict[int, Element]


class _Field:
    """The number field ``QQ[A]/(q)``, ``q`` monic irreducible."""

    def __init__(self, q: Sequence[Fraction]) -> None:
        self.q = list(q)

    def reduce(self, a: Element) -> Element:
        r = dup_rem(a, self.q, QQ)
        while r and r[0] == 0:
            r = r[1:]
        return r

    def add(self, a: Element, b: Element) -> Element:
        n = max(len(a), len(b))
        a2 = [Fraction(0)]*(n - len(a)) + a
        b2 = [Fraction(0)]*(n - len(b)) + b
        out = [u + v for u, v in zip(a2, b2)]
        while out and out[0] == 0:
            out = out[1:]
        return out

    def mul(self, a: Element, b: Element) -> Element:
        if not a or not b:
            return []
        return self.reduce(dup_mul(a, b, QQ))

    def scale(self, a: Element, c: Fraction) -> Element:
        if c == 0:
            return []
        return [u*c for u in a]

    def inv(self, a: Element) -> Element:
        return self.reduce(dup_invert(a, self.q, QQ))

    def trace(self, a: Element) -> Fraction:
        """``Sum(a(A_j))`` over the roots ``A_j`` of ``q`` (Newton's
        identities for the power sums)."""
        n = len(self.q) - 1
        coefficients = [self.q[n - j] for j in range(n + 1)]   # coefficients[j]: of A**j
        sums: list[Fraction] = [Fraction(n)]
        for k in range(1, n):
            value = -k*coefficients[n - k]
            for j in range(1, k):
                value -= coefficients[n - j]*sums[k - j]
            sums.append(value)
        total = Fraction(0)
        for j, c in enumerate(reversed(a)):
            total += c*sums[j]
        return total


def _series_mul(F: _Field, a: Series, b: Series, top: int) -> Series:
    """The product of two power series (nonnegative exponents) up to the
    exponent ``top``."""
    out: Series = {}
    for i, u in a.items():
        for j, v in b.items():
            if i + j > top:
                continue
            out[i + j] = F.add(out.get(i + j, []), F.mul(u, v))
    return {k: v for k, v in out.items() if v}


def _residual(F: _Field, coefficients: list[list[Fraction]], c: list[Element], P: int, e: int, top: int) -> Series:
    """``Sum(d_i(x)*theta**i) - theta'`` with ``theta == s**-P*u``, ``u ==
    Sum(c_k*s**k)``, ``x == s**-e``, at the exponents of ``s`` up to
    ``top``: ``d_i(x)*theta**i == s**(-e*deg(d_i) - i*P)*D_i(s)*u**i``
    with ``D_i(s) == Sum(d_ij*s**(e*(deg(d_i) - j)))``, a polynomial, and
    ``u**i`` a power series, both with nonnegative exponents."""
    u: Series = {k: v for k, v in enumerate(c) if v}
    total: Series = {}
    power: Series = {0: [Fraction(1)]}
    reach = max((top + e*(len(d) - 1) + i*P for i, d in enumerate(coefficients) if d), default=0)
    for i, d in enumerate(coefficients):
        if i:
            power = _series_mul(F, power, u, reach)
        if not d:
            continue
        n = len(d) - 1
        shift = -(e*n + i*P)
        if top - shift < 0:
            continue
        D: Series = {e*(n - j): [d[j]] for j in range(n + 1) if d[j]}
        for k, v in _series_mul(F, D, power, top - shift).items():
            total[k + shift] = F.add(total.get(k + shift, []), v)
    # theta' == -(1/e)*Sum(c_k*(k - P)*s**(k - P + e))
    for k, v in enumerate(c):
        if v and k != P and k - P + e <= top:
            total[k - P + e] = F.add(total.get(k - P + e, []), F.scale(v, Fraction(k - P, e)))
    return {k: v for k, v in total.items() if v}


def _branch_residue(F: _Field, coefficients: list[list[Fraction]], mu: Fraction, W: Fraction,
                    L: Element) -> Element:
    """The coefficient of ``x**-1`` in ``d_delta*theta**(delta - 1)`` along
    the formal solution ``theta == A*x**mu + ...`` (``A`` the generator of
    the field ``F``, a simple root of the edge polynomial; ``W`` the weight
    of the edge, ``L`` the derivative of the edge polynomial at ``A``):
    ``theta == s**-P*Sum(c_k*s**k)``, ``s == x**(-1/e)``, ``mu == P/e``,
    the ``c_k`` one after the other from the coefficient ``L*c_k`` of
    ``s**(k - W*e)`` in the residual, the derivative coming in at higher
    orders only."""
    delta = len(coefficients) - 1
    e = mu.denominator
    P = mu.numerator
    We = int(W*e)
    needed = e + (delta - 1)*P
    if needed < 0:
        return []
    c: list[Element] = [F.reduce([Fraction(1), Fraction(0)])]
    Linv = F.inv(L)
    for K in range(needed):
        top = K + 1 - We
        G = _residual(F, coefficients, c, P, e, top)
        low = [k for k in G if k < top]
        if low:
            raise RuntimeError("algebraic_solutions: the formal solution does not cancel at s**%d" % min(low))
        c.append(F.scale(F.mul(G.get(top, []), Linv), Fraction(-1)))
    # theta**(delta - 1) == s**(-(delta - 1)*P)*(Sum(c_k*s**k))**(delta - 1)
    body: Series = {k: v for k, v in enumerate(c) if v}
    power: Series = {0: [Fraction(1)]}
    for _ in range(delta - 1):
        power = _series_mul(F, power, body, needed)
    lead = coefficients[delta][0]
    return F.scale(power.get(needed, []), lead)


def branch_traces(DE: DifferentialExtension) -> Optional[list[tuple[Fraction, list[Fraction], Fraction]]]:
    """
    The orbits of the formal solutions at infinity of ``theta' ==
    Dt(theta)`` (module docstring) as ``(mu, q, trace)``: the exponent
    ``mu`` of the leading term, the irreducible factor ``q`` of the edge
    polynomial whose roots are the leading coefficients (dense, monic,
    highest degree first), and the sum over its roots of the coefficient of
    ``x**-1`` in ``d_delta*theta**(delta - 1)``. ``None`` when the method
    does not apply (coefficients which are not polynomials over ``QQ`` with
    a rational leading one, ``d_0 == 0``, a multiple root).
    """
    from .specials import _in_t, is_base_level
    d = _in_t(DE.d, DE)
    delta = d.degree()
    if delta < 2 or not is_base_level(DE):
        return None
    x = DE.T[0]
    coefficients: list[list[Fraction]] = []
    for i in range(delta + 1):
        ci = d.nth(i)
        p = TowerPoly.from_element(ci, x)
        if p is None:
            return None
        dense: list[Fraction] = []
        for a in reversed(p.all_coeffs()):
            q = a.as_fraction()
            if q is None:
                return None
            dense.append(q)
        coefficients.append(dense if any(dense) else [])
    if not coefficients[0] or len(coefficients[delta]) != 1:
        return None
    degrees = {i: len(cs) - 1 for i, cs in enumerate(coefficients) if cs}
    # the upper convex hull of the points (i, deg(d_i)), from i == 0 to delta
    hull = [0]
    for i in sorted(degrees)[1:]:
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            # remove i2 if it lies on or below the segment from i1 to i
            if (degrees[i2] - degrees[i1])*(i - i1) <= (degrees[i] - degrees[i1])*(i2 - i1):
                hull.pop()
            else:
                break
        hull.append(i)
    result: list[tuple[Fraction, list[Fraction], Fraction]] = []
    for i1, i2 in zip(hull, hull[1:]):
        mu = Fraction(degrees[i1] - degrees[i2], i2 - i1)
        W = degrees[i1] + i1*mu
        edge = [i for i in degrees if degrees[i] + i*mu == W]
        # the edge polynomial Sum(lc(d_i)*A**(i - i1)), highest degree first
        E = [Fraction(0)]*(max(edge) - i1 + 1)
        for i in edge:
            E[max(edge) - i] = coefficients[i][-1]
        dE = [c*(len(E) - 1 - j) for j, c in enumerate(E[:-1])]
        if len(dup_gcd(E, dE, QQ)) > 1:
            return None
        _, factors = dup_qq_factor(E, QQ)
        for f, _k in factors:
            monic = [c/f[0] for c in f]
            F = _Field(monic)
            # the derivative at A of Sum(lc(d_i)*A**i) over the edge
            L: Element = []
            for i in edge:
                if i:
                    term = [Fraction(i)*coefficients[i][-1]] + [Fraction(0)]*(i - 1)
                    L = F.add(L, F.reduce(term))
            rho = _branch_residue(F, coefficients, mu, W, L)
            result.append((mu, monic, F.trace(rho)))
    return result


#: the answers of no_algebraic_solutions(), by tower
_CACHE: dict[tuple[tuple[TowerPoly, ...], tuple[object, ...]], bool] = {}


def no_algebraic_solutions(DE: DifferentialExtension) -> bool:
    """
    Whether ``theta' == Dt(theta)`` (``DE.t`` a nonlinear monomial over
    ``QQ(x)``) is proved to have no solution algebraic over ``Qbar(x)``:
    every orbit of :func:`branch_traces` has a positive trace (module
    docstring). Then ``DE.t`` has no special polynomial. ``False`` means
    that nothing is proved.
    """
    top = len(DE.T) + DE.level
    key = (tuple(DE.D[:top + 1]), tuple(DE.T[:top + 1]))
    if key in _CACHE:
        return _CACHE[key]
    traces = branch_traces(DE)
    answer = traces is not None and bool(traces) and all(trace > 0 for _, _, trace in traces)
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = answer
    return answer
