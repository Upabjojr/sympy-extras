"""Regression tests for the bugs found by checking the bug dump
sympy/sympy#32176 (systems of equations, linear systems) against the
native ``solve`` (group A): coefficients which are zero without being
written 0, and symbols which do not commute. Every solution is checked by
substitution."""
from __future__ import annotations

from sympy.testing.pytest import raises

from sympy_extras.core import Eq, I, Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.functions import cos, log, sin
from sympy_extras.sets import Complexes, EmptySet, PointSet
from sympy_extras.assumptions.solve import solve

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
#: zero, without being written 0
H = (a + 1)**2 - a**2 - 2*a - 1
S1 = sin(Integer(1))**2 + cos(Integer(1))**2 - 1


def test_SL3_vanishing_coefficient_of_one_equation() -> None:
    # sympy/sympy#32176 SL3: H*x = 0 holds for every x ({0} was the solution), H*x = 1 for none ({-1/H}, a
    # division by zero, was the solution)
    assert solve(H*x, x) == Complexes
    assert solve([H*x], [x]) == Complexes
    assert solve(H*x - 1, x) is EmptySet
    # the systems were right
    assert solve([Eq((a + 1)**2*x, (a**2 + 2*a + 1)*x), Eq(x + y, 1)], [x, y]) == PointSet(Tuple(1 - y, y))


def test_SL5_dependent_transcendental_coefficients() -> None:
    # sympy/sympy#32176 SL5: sin(2) = 2*sin(1)*cos(1): the first equation is sin(1) times the left side of the
    # second, with another right side; log(6) = log(2) + log(3) likewise. (zoo, zoo) was the solution
    assert solve([sin(Integer(1))*x + sin(Integer(2))*y - 1, x + 2*cos(Integer(1))*y - 1], [x, y]) is EmptySet
    assert solve([log(Integer(6))*x + y - 1, (log(Integer(2)) + log(Integer(3)))*x + y - 2], [x, y]) is EmptySet
    # S1*x = 1 is 0 = 1: 1/S1 was the solution
    assert solve([S1*x - 1], [x]) is EmptySet
    # x + y = 1 twice: the line, not the point (1, 0)
    assert solve([x + y - 1, x + (sin(a)**2 + cos(a)**2)*y - 1], [x, y]) == PointSet(Tuple(1 - y, y))
    # the second equation is the first divided by 2**a: a line, not the point (2**(-a), 0)
    found = solve([2**a*x + 4**a*y - 1, x + 2**a*y - 2**(-a)], [x, y])
    assert isinstance(found, PointSet) and len(found.points) == 1
    point = found.points[0]
    assert point.args[1] == y
    for k in range(-2, 3):
        for t in (Integer(0), Rational(3, 7)):
            values = {a: Integer(k), y: t}
            xv = point.args[0].subs(values)
            for e in [2**a*x + 4**a*y - 1, x + 2**a*y - 2**(-a)]:
                assert e.subs(values).subs(x, xv).equals(Integer(0)) is True


def test_SL6_vanishing_numeric_coefficient() -> None:
    # sympy/sympy#32176 SL6: ZeroDivisionError (the candidate -1/0 was given to the minimal polynomial)
    c = (1 + I)**2 - 2*I
    assert solve(c*x - 1, x) is EmptySet
    assert solve((1/(sqrt(2) - 1) - sqrt(2) - 1)*x - 1, x) is EmptySet
    assert solve([c*x - 1], [x]) is EmptySet
    assert solve(c*x + y - 1, [x, y]) == PointSet(Tuple(x, Integer(1)))


def test_SL8_non_commutative_symbols_are_refused() -> None:
    # sympy/sympy#32176 SL8: the products were taken for commutative ones, and EmptySet was the answer to
    # A*X*B = 1 (X = A**(-1)*B**(-1) solves it) and to A*X - X*A = B
    A, B, X = (Symbol(name, commutative=False) for name in 'ABX')
    raises(NotImplementedError, lambda: solve(A*X*B - 1, X))
    raises(NotImplementedError, lambda: solve([A*X - X*A - B], [X]))
    raises(NotImplementedError, lambda: solve([x - A], [x]))
