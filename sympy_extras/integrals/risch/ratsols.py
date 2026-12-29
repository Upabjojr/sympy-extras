r"""
Rational solutions of linear differential equations over ``C(x)``, with
parameters in the right hand sides, on the polynomials of the Risch
algorithm (:mod:`~sympy_extras.integrals.risch.tower`).

Explanation
===========

Given equations ``L_k(y) == Sum(c_i*g_ki)`` (``L_k`` linear differential
operators with coefficients in ``C(x)``, ``g_ki`` in ``C(x)``),
:func:`rational_solutions` returns a basis of the pairs ``(c, y)``,
``c`` in ``C**m`` and ``y`` in ``C(x)``, which solve all of them. This is
the algorithm of Abramov (denominators) and of Abramov, Bronstein and
Petkovšek (polynomial solutions), written for the exact field elements of
the Risch algorithm:

1. *Denominator.* One of the equations, ``L(y) == g`` of order ``m`` with
   polynomial coefficients ``a_l`` and a polynomial right hand side (the
   denominators cleared), is used. A pole of ``y`` is a root ``c`` of
   ``a_m``: elsewhere ``L(y)`` has a pole of order ``mu + m`` where ``y``
   has one of order ``mu``. At a root ``c``, with ``s == min(nu_c(a_l) -
   l)`` and the indicial polynomial ``I_c(rho) == Sum(lc_c(a_l)*rho*(rho -
   1)*...*(rho - l + 1))`` over the ``l`` attaining ``s`` (``lc_c`` the
   leading coefficient of the expansion at ``c``), a pole of order ``mu``
   of ``y`` makes ``L(y)`` have the order ``s - mu`` unless ``I_c(-mu) ==
   0``; the right hand side has no pole, so ``mu <= max(s, -rho)`` over the
   negative integer roots ``rho`` of ``I_c``. The roots ``c`` are taken
   together, one square-free factor ``h`` of ``a_m`` at a time, split so
   that every ``a_l`` has the same order at all the roots of a factor; the
   integer roots of ``I_c`` for all roots ``c`` of ``h`` are those of the
   resultant ``Res_x(h(x), I_x(rho))`` (with ``lc_c(a_l) ==
   (a_l/h**o)(c)*h'(c)**o``).
2. *Degree.* With ``y == P/Q``, ``Q`` the denominator bound, ``P``
   satisfies ``Lt(P) == g`` with polynomial coefficients ``b_j``; for ``P``
   of degree ``N`` the term of degree ``N + s`` of ``Lt(P)``, ``s ==
   max(deg(b_j) - j)``, is ``I(N)*lc(P)`` with ``I(d) == Sum(lc(b_j)*d*(d -
   1)*...*(d - j + 1))`` over the ``j`` attaining ``s``: ``N`` is a root of
   ``I`` or ``N + s`` is at most the degree of the right hand side.
3. *Linear algebra.* The coefficients of ``P`` and the ``c_i`` are the
   unknowns of a linear system over ``C``, every equation contributing the
   coefficients of its polynomial identity.

Parameters of ``C`` are generic (as everywhere in the Risch algorithm): an
integer root of an indicial polynomial which depends on a parameter is not
an integer.

Examples
========

>>> from sympy_extras.core import symbols, Integer
>>> from sympy_extras.integrals.risch.tower import RationalFunction
>>> from sympy_extras.integrals.risch.ratsols import rational_solutions
>>> x = symbols('x')
>>> F = lambda e: RationalFunction.from_expr(Integer(e) if isinstance(e, int) else e)

``-y'' + x*y == x`` (Airy's operator): ``y == 1``.

>>> rational_solutions([([F(x), F(0), F(-1)], [F(x)])], 1, x)
[([1], 1)]

``x**2*y'' + 4*x*y' + 2*y == 0``: ``1/x`` and ``1/x**2``.

>>> sorted(str(y) for _, y in rational_solutions([([F(2), F(4*x), F(x**2)], [])], 0, x))
['1/x', 'x**(-2)']

References
==========

.. [Abramov] S. A. Abramov, Rational solutions of linear differential and
   difference equations with polynomial coefficients, USSR Computational
   Mathematics and Mathematical Physics 29 (1989).
.. [ABP] S. A. Abramov, M. Bronstein, M. Petkovšek, On polynomial solutions
   of linear operator equations, ISSAC 1995.
"""
from __future__ import annotations

from math import comb
from typing import Sequence

from sympy_extras.core.symbol import Dummy, Symbol
from .polymatrix import FieldMatrix
from .tower import RationalFunction, TowerPoly

__all__ = ['OperatorEquation', 'rational_solutions', 'apply_operator']

#: ``(ops, rhs)``: the equation ``Sum(ops[l]*y^(l)) == Sum(c_i*rhs[i])``
OperatorEquation = tuple[list[RationalFunction], list[RationalFunction]]

_ZERO = RationalFunction.from_int(0)
_ONE = RationalFunction.from_int(1)


def _fraction(e: RationalFunction, x: Symbol) -> tuple[TowerPoly, TowerPoly]:
    from .risch import frac_in
    return frac_in(e, x, cancel=True)


def _order(ops: Sequence[RationalFunction]) -> int:
    for l in range(len(ops) - 1, -1, -1):
        if ops[l]:
            return l
    return -1


def apply_operator(ops: Sequence[RationalFunction], y: RationalFunction, x: Symbol) -> RationalFunction:
    """``Sum(ops[l]*y^(l))``, the derivatives in ``x``.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.ratsols import apply_operator
    >>> x = symbols('x')
    >>> F = RationalFunction.from_expr
    >>> apply_operator([F(x), RationalFunction.from_int(0), RationalFunction.from_int(-1)], F(x**3), x)
    x**4 - 6*x
    """
    total = _ZERO
    derivative = y
    for l, a in enumerate(ops):
        if l:
            derivative = derivative.diff(x)
        if a:
            total = total + a*derivative
    return total


def _common_denominator(elements: Sequence[RationalFunction], x: Symbol) -> TowerPoly:
    den = TowerPoly.one(x)
    for e in elements:
        if e:
            den = den.lcm(_fraction(e, x)[1])
    return den


def _cleared(elements: Sequence[RationalFunction], x: Symbol) -> list[TowerPoly]:
    """The elements times a common denominator, as polynomials in ``x``."""
    den = _common_denominator(elements, x)
    result: list[TowerPoly] = []
    for e in elements:
        if not e:
            result.append(TowerPoly.zero(x))
            continue
        a, d = _fraction(e, x)
        result.append(a*den.exquo(d))
    return result


def _falling(rho: RationalFunction, l: int) -> RationalFunction:
    value = _ONE
    for j in range(l):
        value = value*(rho - j)
    return value


def _integer_roots(p: RationalFunction, gen: Symbol) -> list[int]:
    """The integer roots of the polynomial ``p`` in ``gen`` which are roots
    for every value of the parameters."""
    from .rde import _rational_roots
    roots: list[int] = []
    for r in _rational_roots(TowerPoly.from_element_strict(p, gen)):
        n = r.as_int()
        if n is not None and n not in roots:
            roots.append(n)
    return roots


def _uniform_split(h: TowerPoly, polys: Sequence[TowerPoly]) -> list[tuple[TowerPoly, list[int]]]:
    """Factors of the square-free ``h`` (their product is ``h`` up to a
    constant) with, for each, the order of every polynomial of ``polys``
    (nonzero) at each of its roots, the same for all of them."""
    pieces: list[tuple[TowerPoly, list[int]]] = [(h, [])]
    for f in polys:
        refined: list[tuple[TowerPoly, list[int]]] = []
        for g, orders in pieces:
            rest, rem_f, e = g, f, 0
            while rest.degree() > 0:
                common = rest.gcd(rem_f)
                part = rest.exquo(common)
                if part.degree() > 0:
                    refined.append((part.monic(), orders + [e]))
                if common.degree() <= 0:
                    break
                rest = common
                rem_f = rem_f.exquo(common)
                e += 1
        pieces = refined
    return pieces


def _pole_bound(ops: list[TowerPoly], x: Symbol) -> TowerPoly:
    """A multiple of the denominator of every rational solution of an
    equation with the polynomial coefficients ``ops`` and a polynomial
    right hand side (step 1 of the module docstring)."""
    m = len(ops) - 1
    rho_symbol = Dummy('rho')
    rho = RationalFunction.generator(rho_symbol)
    Q = TowerPoly.one(x)
    nonzero = [(l, a) for l, a in enumerate(ops) if not a.is_zero]
    for f, _ in ops[m].sqf_list()[1]:
        if f.degree() <= 0:
            continue
        for h, orders in _uniform_split(f, [a for _, a in nonzero]):
            shifts = [o - l for o, (l, _) in zip(orders, nonzero)]
            s = min(shifts)
            dh = h.diff()
            indicial = TowerPoly.zero(x)
            for o, shift, (l, a) in zip(orders, shifts, nonzero):
                if shift != s:
                    continue
                u = (a.exquo(h**o)*dh**o).rem(h)
                indicial = indicial + u.mul_ground(_falling(rho, l))
            if h.degree() == 1:
                R = indicial.eval(-h.nth(0)/h.nth(1))
            else:
                R = h.resultant(indicial.rem(h))
            negative = [-r for r in _integer_roots(R, rho_symbol) if r < 0]
            e = max([0, s] + negative)
            if e:
                Q = Q*h**e
    return Q


def _transformed(ops: Sequence[RationalFunction], Q: TowerPoly, x: Symbol) -> list[RationalFunction]:
    """The coefficients of the operator ``P -> L(P/Q)``."""
    inverse = _ONE/Q.as_element()
    derivatives = [inverse]
    for _ in range(len(ops)):
        derivatives.append(derivatives[-1].diff(x))
    result: list[RationalFunction] = []
    for j in range(len(ops)):
        total = _ZERO
        for l in range(j, len(ops)):
            if ops[l]:
                total = total + ops[l]*derivatives[l - j]*comb(l, j)
        result.append(total)
    return result


def _degree_bound(ops: list[TowerPoly], rhs: list[TowerPoly], x: Symbol) -> int:
    """The bound of step 2 of the module docstring (``-1``: only ``P ==
    0``)."""
    d_symbol = Dummy('d')
    d = RationalFunction.generator(d_symbol)
    shifts = [(a.degree() - j, j, a) for j, a in enumerate(ops) if not a.is_zero]
    s = max(shift for shift, _, _ in shifts)
    indicial = _ZERO
    for shift, j, a in shifts:
        if shift == s:
            indicial = indicial + a.LC()*_falling(d, j)
    candidates = [r for r in _integer_roots(indicial, d_symbol) if r >= 0]
    candidates += [g.degree() - s for g in rhs if not g.is_zero]
    return max(candidates, default=-1)


def rational_solutions(equations: Sequence[OperatorEquation], m: int, x: Symbol,
                       max_degree: int = 120) -> list[tuple[list[RationalFunction], RationalFunction]]:
    """
    A basis of the solutions ``(c, y)``, ``c`` in ``C**m`` and ``y`` in
    ``C(x)``, of the equations ``Sum(ops[l]*y^(l)) == Sum(c_i*rhs[i])``
    (see the module docstring). At least one equation must have a nonzero
    operator. ``NotImplementedError`` when the degree bound exceeds
    ``max_degree`` (the linear system would be too large).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.ratsols import rational_solutions
    >>> x = symbols('x')
    >>> F = RationalFunction.from_expr
    >>> zero, one = RationalFunction.from_int(0), RationalFunction.from_int(1)
    >>> rational_solutions([([zero, one], [F(1/x**2), F(x)])], 2, x)   # y' == c1/x**2 + c2*x
    [([-1, 0], 1/x), ([0, 0], 1), ([0, 2], x**2)]
    """
    for ops, rhs in equations:
        if len(rhs) != m:
            raise ValueError("every equation needs %d right hand sides" % m)
    main = max(equations, key=lambda e: _order(e[0]))
    order = _order(main[0])
    if order < 0:
        raise ValueError("rational_solutions() needs an equation with a nonzero operator")
    cleared = _cleared(list(main[0][:order + 1]) + list(main[1]), x)
    Q = _pole_bound(cleared[:order + 1], x)
    transformed = _transformed(main[0][:order + 1], Q, x)
    cleared = _cleared(transformed + list(main[1]), x)
    N = max(_degree_bound(cleared[:order + 1], cleared[order + 1:], x), -1)
    if N > max_degree:
        raise NotImplementedError("rational_solutions(): the degree bound %d is too large" % N)
    q_element = Q.as_element()
    monomials = [RationalFunction.generator(x)**k/q_element for k in range(N + 1)]
    columns = m + N + 1
    rows: list[list[RationalFunction]] = []
    for ops, rhs in equations:
        images = [apply_operator(ops, y, x) for y in monomials]
        polys = _cleared(images + list(rhs), x)
        top = max((p.degree() for p in polys if not p.is_zero), default=-1)
        for e in range(top + 1):
            row = [-polys[N + 1 + i].nth(e) for i in range(m)] + [polys[k].nth(e) for k in range(N + 1)]
            if any(row):
                rows.append(row)
    if not rows:
        rows = [[_ZERO]*columns]
    basis: list[tuple[list[RationalFunction], RationalFunction]] = []
    for v in FieldMatrix.from_rows(rows, columns).nullspace():
        c = [v[i, 0] for i in range(m)]
        y = _ZERO
        for k in range(N + 1):
            p = v[m + k, 0]
            if p:
                y = y + monomials[k]*p
        basis.append((c, y))
    return basis
