"""Regression tests of the simplification of ``And`` in
sympy/sympy#32180 (group C: SI5, SI12): the solved equations are
substituted into the other relations, and a substitution which makes a
relation one between numbers which are not real keeps the relation."""
from __future__ import annotations

from sympy_extras.core import And, Eq, Gt, Lt, Symbol, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.core.numbers import Integer, Rational, nan, zoo
from sympy_extras.core.relational import Relational
from sympy_extras.functions import sin, sqrt
from sympy_extras.logic.boolsimp import simplify_boolean

x, y = Symbol('x', real=True), Symbol('y', real=True)
n = Symbol('n', integer=True)


def _grid() -> list[Basic]:
    return [Integer(k) for k in range(-3, 4)] + [Rational(1, 2), Rational(-5, 2)]


def test_SI12_a_substitution_which_leaves_the_reals() -> None:
    # sympy/sympy#32180 SI12: invalid comparison of non-real zoo / I
    for e in (And(Eq(x, 0), Gt(1/x, 1)), And(Eq(x, -1), Lt(sqrt(x), y)), And(Eq(x, 0), Gt(sin(1/x), y))):
        found = simplify_boolean(e)
        # no relation with an undefined side (0 < nan for sin(1/x) > 0)
        assert not any(r.has(nan, zoo) for r in found.atoms(Relational))
        assert found == e.simplify()
        for xv in _grid():
            for yv in _grid():
                point: dict[Basic, Basic] = {x: xv, y: yv}
                try:
                    want = e.subs(point)
                except TypeError:
                    continue
                if want in (true, false):
                    assert found.subs(point) == want


def test_SI12_an_equation_without_integer_solution() -> None:
    # Eq(n, sqrt(2)) is false for an integer n: the And is false
    assert Eq(sqrt(2)*n, 2).simplify() == false
    assert And(Gt(y, 1), Eq(sqrt(2)*n, 2)).simplify() == false


def test_SI5_no_solution_through_an_infinite_coefficient() -> None:
    # sympy/sympy#32180 SI5: Eq(x, 0) & (y > 1), true at x = 0, y = 2 where
    # the input is false
    e = And(Gt(y, 1), Eq(oo*x, 1))
    found = simplify_boolean(e)
    assert found == false
    assert e.subs({x: 0, y: 2}) == false
