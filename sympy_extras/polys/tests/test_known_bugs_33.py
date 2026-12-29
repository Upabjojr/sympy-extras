"""Tests of the known bugs of batch 33 in the polynomials: the domain of
``Poly.monic`` over ``ZZ[a]`` with a numeric leading coefficient is the
polynomial ring ``QQ[a]``, where SymPy goes to the fraction field ``ZZ(a)``
(Upabjojr/sympy-extras#75; a documented difference, docs/conventions.md).
The polynomials are checked against SymPy's, which is the same
polynomial."""
from __future__ import annotations

import sympy

from sympy_extras.core import Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.interop import to_sympy
from sympy_extras.polys.polytools import Poly

a, x = Symbol('a'), Symbol('x')


def test_monic_over_a_polynomial_ring_keeps_the_ring() -> None:
    # SymPy: Poly(2*x + 2*a, x, domain='ZZ[a]').monic() has the domain
    # ZZ(a); here QQ[a], the smallest domain of the result (kept)
    cases: list[tuple[Expr, str, str]] = [
        (2*x + 2*a, 'ZZ[a]', 'QQ[a]'), (2*x**2 + a*x + 1, 'ZZ[a]', 'QQ[a]'), (x + a, 'ZZ[a]', 'ZZ[a]'),
        (2*x + a, 'QQ[a]', 'QQ[a]'), (a*x + 1, 'ZZ[a]', 'ZZ(a)'), (2*x + 2*a, 'ZZ(a)', 'ZZ(a)')]
    sx = sympy.Symbol('x')
    for e, domain, expected in cases:
        p = Poly(e, x, domain=domain)
        m = p.monic()
        assert m.domain == expected, (e, domain, m.domain)
        # the same polynomial as SymPy's (whose domain is the fraction field)
        theirs = sympy.Poly(to_sympy(e), sx, domain=domain).monic()
        assert sympy.simplify(to_sympy(m.as_expr()) - theirs.as_expr()) == 0
        assert m.LC() == 1
        # SymPy's domain is the fraction field, which the polynomial built
        # over it keeps
        assert str(theirs.domain) in ('ZZ(a)', 'QQ(a)')
        assert Poly(e, x, domain='ZZ(a)').monic().domain == 'ZZ(a)'
