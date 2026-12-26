"""sympy/sympy#30517: the discriminant of a polynomial of low degree over
a polynomial ring took minutes (the subresultant pseudo-divisions multiply
the large coefficients again and again); it is now the generic
discriminant with the coefficients put in."""
from __future__ import annotations

import time
from itertools import product
from random import Random

from sympy_extras.core import Integer, Symbol
from sympy_extras.polys.polytools import Poly
from sympy_extras.settings import settings

x, y, z, w, a, b = (Symbol(s) for s in 'xyzwab')


def _random_poly(rng: Random, d: int) -> Poly:
    terms: dict[tuple[int, ...], int] = {k: rng.randint(-100, 100)
                                         for k in product(range(4), range(4), range(4), range(d + 1))}
    return Poly(Poly.from_dict(dict(terms), x, y, z, w).as_expr(), w)


def _specialised(p: Poly, values: dict[Symbol, int]) -> Poly:
    e = p.as_expr().subs([(s, Integer(v)) for s, v in values.items()])
    return Poly(e, w)


def test_issue_30517_cubic_over_zz_xyz_is_fast_and_right() -> None:
    rng = Random(0)
    p = _random_poly(rng, 3)
    start = time.perf_counter()
    D = p.discriminant()
    # minutes before (not finished in 5 min), under a second now
    assert time.perf_counter() - start < 15 * settings.time_scale
    assert not isinstance(D, Poly)
    for values in ({x: 1, y: 2, z: -1}, {x: -3, y: 0, z: 5}, {x: 2, y: -2, z: 7}):
        q = _specialised(p, values)
        assert q.degree() == 3
        expected = q.discriminant()
        got = D.subs([(s, Integer(v)) for s, v in values.items()])
        assert got == expected


def test_issue_30517_generic_formula_agrees_with_the_resultant() -> None:
    # low degrees with parameters, generators and fraction fields; checked
    # against the formulas and against SymPy in the tests of polytools
    assert Poly(a*x**2 + b*x + 3, x).discriminant() == b**2 - 12*a
    assert Poly(a*x**3 - b, x).discriminant() == -27*a**2*b**2
    assert Poly(x**6 + a, x).discriminant() == -46656*a**5
    d = Poly(x**3 + a*x + y, x, y).discriminant()
    assert isinstance(d, Poly) and d.as_expr() == -4*a**3 - 27*y**2
    assert Poly(x**2/a + b*x + 1, x).discriminant() == (a*b**2 - 4)/a
    assert Poly(a*x + b, x).discriminant() == 1
