"""Regression tests for the bugs found by checking the bug dump
sympy/sympy#32193 (the Risch algorithm and the integration of rational
functions) against this package, group B: the divergent definite
integrals of rational functions with a pole at a root of the casus
irreducibilis or of a quintic."""
from __future__ import annotations

from sympy_extras.core import Integer, Symbol, oo
from sympy_extras.integrals.definite import _finite_at, _Integrator, _rational_pole_divergence, definite_integral
from sympy_extras.polys.cad.indexedroot import IndexedRoot
from sympy_extras.polys.complexrootof import CRootOf

x = Symbol('x')


def test_RT3_pole_at_a_root_of_the_casus_irreducibilis() -> None:
    # sympy/sympy#32193 RT3: the value of 1/(x**3 - 3*x + 1)**k at its pole
    # 0.347..., written IndexedRoot(x**3 - 3*x + 1, x, 1), evaluated to a
    # large finite number (the reciprocal of a hidden zero), so no
    # divergence was looked for at the pole
    c = IndexedRoot(x**3 - 3*x + 1, x, 1)
    for k in (1, 2):
        assert _finite_at((x**3 - 3*x + 1)**-k, x, c) is False
    assert _finite_at(1/(x**3 - 3*x + 1), x, Integer(0)) is True
    # the signs of the infinities, from mpmath.quad of the pieces which
    # end 1e-8 away from the pole: 6.54 on the left, -6.98 on the right
    # of 0.347 for 1/(x**3 - 3*x + 1); -2.07 on the left, 2.81 on the right
    # of -1.167 for 1/(x**5 - x + 1); 2.9e7 for the square
    integrator = _Integrator(None)
    assert integrator._divergence_at(1/(x**3 - 3*x + 1), x, c, '-') == oo
    assert integrator._divergence_at(1/(x**3 - 3*x + 1), x, c, '+') == -oo
    r = CRootOf(x**5 - x + 1, 0)
    assert _rational_pole_divergence(1/(x**5 - x + 1), x, r, '-') == -oo
    assert _rational_pole_divergence(1/(x**5 - x + 1), x, r, '+') == oo
    assert _rational_pole_divergence((x**3 - 3*x + 1)**-2, x, c, '-') == oo
    # not a pole: no verdict
    assert _rational_pole_divergence(1/(x**5 - x + 1), x, CRootOf(x**3 - 3*x + 1, 0), '+') is None
    # the integral of the square, positive with a pole of order 2 in the
    # range, diverges to oo (was unevaluated after a minute of methods)
    assert definite_integral((x**3 - 3*x + 1)**-2, (x, 0, 1)) == oo
