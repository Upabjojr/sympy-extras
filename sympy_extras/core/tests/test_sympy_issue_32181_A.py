"""The findings of sympy/sympy#32181 (group A) in the core: the limit of a
``Piecewise`` whose conditions mix the variable with relations of the
parameters, and ``equals`` of a derivative. The limits are checked
against the limits of the branch which holds next to the point for each
sign of the parameters, worked out by hand."""
from __future__ import annotations

from sympy_extras.core import Derivative, Function, Integer, Symbol, and_, oo, or_, true
from sympy_extras.core.limits import limit
from sympy_extras.functions import exp, piecewise, sin

x = Symbol('x', real=True)
y = Symbol('y', real=True)
z = Symbol('z', real=True)
SIGNS = [Integer(-1), Integer(1)]


def test_pc12_limit_with_conditions_of_the_parameters() -> None:
    # sympy/sympy#32181 PC12: the limit at 0 of Piecewise((sin(x)/x, (x < 1)
    # & (y > 0) & (z > 0)), (x, True)) was 0, the limit of the last piece,
    # for every y and z (SymPy raises NotImplementedError from as_set)
    p = piecewise((sin(x)/x, and_(x < 1, y > 0, z > 0)), (x, true))
    found = limit(p, x, Integer(0))
    for u in SIGNS:
        for v in SIGNS:
            assert found.subs({y: u, z: v}) == (1 if u > 0 and v > 0 else 0)
    assert limit(p, x, Integer(2)) == 2
    for c, holds in [(and_(y < 0, z < 0), lambda u, v: u < 0 and v < 0),
                     (or_(y < 0, z < 0), lambda u, v: u < 0 or v < 0),
                     (or_(x > 1, y > 0), lambda u, v: u > 0)]:
        q = piecewise((sin(x)/x, c), (x, true))
        found = limit(q, x, Integer(0))
        for u in SIGNS:
            for v in SIGNS:
                assert found.subs({y: u, z: v}) == (1 if holds(u, v) else 0), (q, u, v)
    # the side decides x > 0: from the right the first piece for y > 0, from the left never
    r = piecewise((Integer(1), and_(x > 0, y > 0)), (Integer(2), true))
    right, left = limit(r, x, Integer(0), '+'), limit(r, x, Integer(0), '-')
    assert [right.subs(y, u) for u in SIGNS] == [2, 1] and left == 2
    s = piecewise((exp(-x), and_(x > 5, y > 0)), (Integer(2), true))
    assert [limit(s, x, oo).subs(y, u) for u in SIGNS] == [2, 0]


def test_equals_of_a_derivative() -> None:
    # Derivative(f(x), x).equals(0) raised "a variable and a count are
    # expected" (the variable of the derivative given a value), reached by
    # simplify of Piecewise((..., Eq(Derivative(f(x), x), 0)), ...)
    f = Function('f')
    assert Derivative(f(x), x).equals(Integer(0)) is not True
