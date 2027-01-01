"""Regression tests of the simplification of relations with an infinite
coefficient, sympy/sympy#32180 (group C: SI4, SI5). ``oo*x`` is ``oo`` for
``x > 0``, ``-oo`` for ``x < 0`` and ``nan`` at ``x = 0``: the truth values
of the results are compared with those of the input, which mpmath gives
independently."""
from __future__ import annotations

import mpmath

from sympy_extras.core import And, Eq, Gt, Ne, Symbol, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.core.numbers import NaN, Rational
from sympy_extras.assumptions.refine import simplify as refine_simplify, simplify_relational

x, y = Symbol('x', real=True), Symbol('y', real=True)


def _points() -> list[Rational]:
    return [Rational(k, 3) for k in range(-9, 10)]


def test_SI4_terms_with_an_infinite_coefficient_stay_on_their_side() -> None:
    # sympy/sympy#32180 SI4: Eq(oo*x, oo) was Eq(x, nan), false everywhere
    for e in (Eq(oo*x, oo), Ne(oo*x, oo), Eq(oo*(x - 1), oo), Eq(-oo*x, -oo)):
        for found in (e.simplify(), refine_simplify(e), simplify_relational(e, 1.7, False, False, True)):
            assert not found.has(NaN)
            for t in _points():
                want = e.subs(x, t)
                assert want in (true, false)
                assert found.subs(x, t) == want
    # mpmath: oo*x == oo exactly for x > 0
    for k in (-2, -1, 0, 1, 2):
        assert (mpmath.inf*k == mpmath.inf) == (k > 0)
    e2 = Eq(oo*x, oo*y)
    found2 = e2.simplify()
    for t in _points()[::3]:
        for u in _points()[::3]:
            point: dict[Basic, Basic] = {x: t, y: u}
            assert found2.subs(point) == e2.subs(point)


def test_SI5_an_infinite_coefficient_is_not_solved_for() -> None:
    # sympy/sympy#32180 SI5: (y > 1) & Eq(oo*x, 1) was Eq(x, 0) & (y > 1) in
    # SymPy; oo*x is never 1, so the formula is false
    assert Eq(oo*x, 1).simplify() == false
    assert And(Gt(y, 1), Eq(oo*x, 1)).simplify() == false
    assert And(Gt(y, 1), Eq(oo*x + 1, 0)).simplify() == false
    assert refine_simplify(And(Gt(y, 1), Eq(oo*x, 1))) == false
    assert Ne(oo*x, 1).simplify() == true
    assert not any(mpmath.inf*t == 1 or mpmath.inf*t + 1 == 0 for t in (-3, -1, 0, 1, 3))
    # a side which may be infinite is not decided: Eq(oo*x, y) holds at x = 1, y = oo
    r = Symbol('r', extended_real=True)
    assert Eq(oo*x, r).simplify() not in (true, false)
