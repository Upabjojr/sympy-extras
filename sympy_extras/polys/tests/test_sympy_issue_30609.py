"""sympy/sympy#30609: the lex Gröbner basis of a system over QQ(b, c) hangs
in SymPy's Buchberger; here F4 (the default direct algorithm) and the
grevlex + FGLM route of ``Ideal`` both give it in a fraction of a second.
The basis is the one Oscar Benjamin gives in the issue (up to the leading
coefficients)."""
from __future__ import annotations

import time

from sympy_extras.core import Integer, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.ideals import Ideal, groebner
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.rings import PolyRing, lex
from sympy_extras.settings import settings

x, y, z, b, c = (Symbol(s) for s in 'xyzbc')
F1 = (1 + x*y)**3*z + y**2*(1 + x*y)*(4 + 3*x*y)
F2 = y + 3*x*(1 + x*y)**2*z + 3*x*y**2*(4 + 3*x*y)
F3 = 2*x - 3*x**2*y - x**3*z

# the basis of the issue, each times the inverse of its leading coefficient
EXPECTED: list[tuple[Expr, Expr]] = [
    (Integer(0) - 36*b**7*c**3 - 348*b**6*c**2 + 912*b**5*c - 528*b**4 + x*(27*b**8*c**3 + 57*b**7*c**2 - 168*b**6*c + 84*b**5)
     + z**2*(80 - 72*b*c) + z*(135*b**4*c**2 - 332*b**3*c + 188*b**2), 27*b**8*c**3 + 57*b**7*c**2 - 168*b**6*c + 84*b**5),
    (5*b**6*c**2 + 140*b**5*c - 172*b**4 + y*(27*b**5*c**2 + 84*b**4*c - 84*b**3) + 32*z**2 + z*(64*b**2 - 64*b**3*c),
     27*b**5*c**2 + 84*b**4*c - 84*b**3),
    (b**9*c**3 - 3*b**8*c**2 - 78*b**7*c + 80*b**6 + 8*z**3 + z**2*(6*b**2 - 15*b**3*c)
     + z*(6*b**6*c**2 + 78*b**5*c - 84*b**4), Integer(8)),
]


def _matches(basis: list[Expr]) -> bool:
    assert len(basis) == 3
    for g, (h, lc) in zip(basis, EXPECTED):
        if cancel(g*lc - h) != 0:
            return False
    return True


def test_issue_30609_lex_basis_over_qq_bc() -> None:
    K = SparseFractionField(RationalPolynomialRing(['b', 'c']))
    R = PolyRing(K, ['x', 'y', 'z'], lex)
    start = time.perf_counter()
    G = groebner([R.from_expr(F1), R.from_expr(F2 - b), R.from_expr(F3 - c)], R)
    assert time.perf_counter() - start < 5 * settings.time_scale
    assert _matches([R.to_expr(g) for g in G])
    ideal = Ideal([F1, F2 - b, F3 - c], x, y, z, domain=K, order='lex')
    assert _matches([ideal.to_expr(g) for g in ideal.groebner_basis()])
