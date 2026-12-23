"""Regression test for the finding M3 of sympy/sympy#31281: the expansion
of a Dirac delta lost the roots which are not found in radicals."""
from __future__ import annotations

from sympy_extras.core import Integer, Symbol
from sympy_extras.core.evalf import to_complex
from sympy_extras.functions import DiracDelta
from sympy_extras.integrals.deltafunctions import expand_diracdelta
from sympy_extras.polys.complexrootof import real_roots

x, a = Symbol('x', real=True), Symbol('a')


def test_every_real_root_of_the_argument() -> None:
    for g in ((x - 1)*(x**5 - x - 1), x**5 - x - 1, x**3 - 2*x + 5, x**3 - 3*x + 1, x**5 - 5*x**3 + 4*x):
        expanded = expand_diracdelta(DiracDelta(g.expand()), x)
        roots = real_roots(g.expand(), x)
        deltas = [d for d in expanded.atoms(DiracDelta) if isinstance(d, DiracDelta)]
        assert len(deltas) == len(roots), g
        for root in roots:
            # the coefficient of the delta at the root: 1/abs(g'(root))
            here = [d for d in deltas if abs(to_complex(d.args[0].subs(x, root))) < 1e-9]
            assert len(here) == 1
            weight = to_complex(expanded.coeff(here[0]))
            assert abs(weight*abs(to_complex(g.diff(x).subs(x, root))) - 1) < 1e-9, (g, root)


def test_multiple_or_missing_roots() -> None:
    for g in ((x - 1)**2, x**2 + 1, (x**5 - x - 1)**2):
        d = DiracDelta(g.expand())
        assert expand_diracdelta(d, x) == d
    assert expand_diracdelta(DiracDelta(2*x), x) == DiracDelta(x)/2
    assert expand_diracdelta(DiracDelta(Integer(3)*x - 3*a), x).atoms(DiracDelta) == {DiracDelta(x - a)}
