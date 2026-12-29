"""The findings of sympy/sympy#32063 (inequality solving in SymPy) which
held here too: ``solve`` over the reals and its SymPy face, and the
translation to polynomial relations; the names of the items are those of
the issue."""
from __future__ import annotations

import sympy

from sympy_extras.assumptions.facts import to_polynomial
from sympy_extras.assumptions.solve import solve
from sympy_extras.assumptions.solve_sympy import solve as solve_sympy
from sympy_extras.core import Integer, Ne, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.functions import asin, cos, log, tan
from sympy_extras.polys.polytools import Poly
from sympy_extras.sets import ConditionSet, Reals, finite_set, interval, union
from sympy_extras.sets.sets import Set

x = Symbol('x', real=True)


def _member(s: Set, v: Expr) -> bool:
    return s.contains(v) is true


def test_IT2_cancelled_terms_keep_their_domain() -> None:
    # sympy/sympy#32063 IT2: the terms which cancel in lhs - rhs are not defined everywhere; each of these
    # was all the real numbers, or Interval.open(-1, oo) for the first
    assert solve(sqrt(x) + x > sqrt(x) - 1, x) == interval(0, oo)
    assert solve(log(x) < log(x) + 1, x) == interval(0, oo, True, True)
    assert solve(asin(x) >= asin(x), x) == interval(-1, 1)
    assert solve(sqrt(x) >= sqrt(x), x) == interval(0, oo)
    without_0 = union(interval(-oo, 0, True, True), interval(0, oo, True, True))
    assert solve(1/x < 1 + 1/x, x) == without_0
    assert solve(2/x + 1 > 2/x, x) == without_0
    found = solve(1/(x**2 - 1) <= 1/(x**2 - 1) + 3, x)
    assert not _member(found, Integer(1)) and not _member(found, Integer(-1))
    assert _member(found, Integer(0)) and _member(found, Integer(2)) and _member(found, Integer(-2))
    # a Boolean combination: under either rule the relation is undefined at 0
    assert solve((1/x < 1 + 1/x) | (x > 5), x) == without_0
    assert solve((1/x < 1 + 1/x) | (x > 5), x, domain_rule='branch') == without_0
    assert solve((sqrt(x) + x > sqrt(x) - 1) | (x < -5), x) == interval(0, oo)
    assert solve((sqrt(x) + x > sqrt(x) - 1) | (x < -5), x, domain_rule='branch') == \
        union(interval(-oo, -5, True, True), interval(0, oo))


def test_IA11_cancelled_denominator_with_a_surd() -> None:
    # sympy/sympy#32063 IA11: the reals with the pole were the answer (the CAD read the difference 1 > 0)
    for c in (Integer(3), pi, sqrt(2)):
        found = solve(1/(x - c) > 1/(x - c) - 1, x)
        assert found == union(interval(-oo, c, True, True), interval(c, oo, True, True))
        assert solve(1/(x - c) < 1/(x - c) - 1, x) == union()
    found = solve(x + 1/(x - sqrt(2)) > 1/(x - sqrt(2)) - 1, x)
    assert found == union(interval(-1, sqrt(2), True, True), interval(sqrt(2), oo, True, True))
    assert solve(sqrt(x - pi) + 1 > sqrt(x - pi), x) == interval(pi, oo)


def test_IT13_bound_at_infinity_where_defined() -> None:
    # sympy/sympy#32063 IT13: tan(x) < oo, log(x) < oo, sqrt(x) > -oo were all the real numbers (normalize makes a
    # bound at infinity true), the poles of tan and the points outside the domains of log and sqrt included
    found = solve(tan(x) < oo, x)
    assert found == ConditionSet(x, Ne(cos(x), 0), Reals)
    assert solve(tan(x) > -oo, x) == found
    assert solve(log(x) < oo, x) == interval(0, oo, True, True)
    assert solve(sqrt(x) > -oo, x) == interval(0, oo)
    assert solve(1/x < oo, x) == union(interval(-oo, 0, True, True), interval(0, oo, True, True))


def test_IT2_to_polynomial_reads_the_sides() -> None:
    # sympy/sympy#32063 IT2: the difference of the sides of 1/x < 1 + 1/x is a polynomial, the sides are not
    assert to_polynomial(1/x < 1 + 1/x, {x}) is None
    assert to_polynomial(x*(1/x + 1) > 0, {x}) is None
    assert to_polynomial(x**2 + 1 > x, {x}) == (x**2 + 1 > x)


def test_IA10_polynomial_beside_a_relation() -> None:
    # sympy/sympy#32063 IA10: a Poly is equated to zero, before or after a relation (it raised TypeError)
    assert solve([Poly(x**2 - 4, x), x > 0], x) == finite_set(2)
    assert solve([x > 0, Poly(x**2 - 4, x)], x) == finite_set(2)
    assert solve(Poly(x**2 - 4, x), x) == finite_set(-2, 2)
    X = sympy.Symbol('X', real=True)
    assert solve_sympy([X > 0, sympy.Poly(X**2 - 4, X)], X) == sympy.FiniteSet(2)
    assert solve_sympy([sympy.Poly(X**2 - 4, X), X > 0], X) == sympy.FiniteSet(2)


def test_IA2_IA4_IA5_right_here() -> None:
    # sympy/sympy#32063 IA2, IA4, IA5: the poles were dropped by SymPy; checks that they stay excluded here
    from sympy_extras.functions import Abs
    assert solve(Abs(x)/x >= 1, x) == interval(0, oo, True, True)
    assert solve(x**2/Abs(x) < 1, x) == union(interval(-1, 0, True, True), interval(0, 1, True, True))
    assert solve(Abs(x)/(x - pi) - pi/(x - pi) > 0, x) == \
        union(interval(-pi, pi, True, True), interval(pi, oo, True, True))
    y = Symbol('y', real=True)
    found = solve(x*(y/x - 1) < 0, x)
    assert found.subs(y, -1) == union(interval(-1, 0, True, True), interval(0, oo, True, True))
    assert found.subs(y, Rational(1, 2)) == interval(Rational(1, 2), oo, True, True)
