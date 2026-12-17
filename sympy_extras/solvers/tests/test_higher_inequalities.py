"""Tests of the inequalities and equations of degree at least 3 in a real
unknown with parameters which are not monotone, and of the formulas with
several relations: ``solve(x**3 - x - a > 0, x, domain=Reals)``,
``x**4 - a > 0``, ``a*x**3 - 1 > 0`` and ``(x**2 - a > 0) & (x < 1)``
were left as ``ConditionSet`` of the inequality. A binomial is solved in
radicals by cases on the signs of its coefficients, the others by the
cases of the cylindrical decomposition with the parameters first.

The oracle is independent of the solver: each formula is a Python
function of ``Fraction``, evaluated exactly at the points of a grid for
each value of the parameters, on both sides of the values at which the
number of roots changes and on them."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Sequence

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Ne, Rational, Symbol, oo, sqrt
from sympy_extras.core.logic import Boolean
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import EmptySet, FiniteSet, Intersection, Set, finite_set, interval, union
from sympy_extras.solvers.tests._grid import members, rational

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')

_POINTS = sorted(set([Fraction(k, 4) for k in range(-12, 13)] + [Fraction(k, 3) for k in (-4, -2, -1, 1, 2, 4)]
                     + [Fraction(-40), Fraction(40)]))
_VALUES = sorted(set([Fraction(k, 2) for k in range(-6, 7)]
                     + [Fraction(p, q) for p, q in ((1, 4), (-1, 4), (1, 16), (3, 8), (-3, 8), (4, 27), (1, 10), (-1, 10),
                                                    (8, 1), (-8, 1), (16, 1), (1, 81))]))

#: a formula, and whether it holds at a point for a value of the parameter
_Case = tuple[Boolean, Callable[[Fraction, Fraction], bool]]


def _solved(found: Set) -> bool:
    return not found.has(Intersection) and not any(isinstance(c, ConditionSet) and c.condition.has(x)
                                                   for c in found.atoms(ConditionSet))


def _check(found: Set, holds: Callable[[Fraction, Fraction], bool], values: Sequence[Fraction] = _VALUES) -> None:
    assert _solved(found), found
    for value in values:
        at_value = found.subs(a, rational(value))
        assert isinstance(at_value, Set), (found, value)
        assert members(at_value, _POINTS) == [holds(p, value) for p in _POINTS], (found, value, at_value)


def test_binomials_of_an_even_degree_or_with_a_parameter_in_the_leading_coefficient() -> None:
    # these were ConditionSet(x, a - x**4 < 0, Reals), ConditionSet(x, a*x**3 - 1 > 0, Reals), ...
    assert solve(x**4 - a <= 0, x, domain=Reals) == union(
        condition_set(x, Eq(a, 0), finite_set(0)),
        condition_set(x, a > 0, interval(-a**Rational(1, 4), a**Rational(1, 4))))
    assert solve(a*x**3 - 1 > 0, x, domain=Reals) == union(
        condition_set(x, a > 0, interval((1/a)**Rational(1, 3), oo, True, True)),
        condition_set(x, a < 0, interval(-oo, -(-1/a)**Rational(1, 3), True, True)))
    cases: list[_Case] = [
        (x**4 - a > 0, lambda t, v: t**4 > v), (x**4 - a >= 0, lambda t, v: t**4 >= v),
        (x**4 - a < 0, lambda t, v: t**4 < v), (x**4 - a <= 0, lambda t, v: t**4 <= v),
        (a - 2*x**6 < 0, lambda t, v: v < 2*t**6),
        (a*x**3 - 1 > 0, lambda t, v: v*t**3 > 1), (a*x**3 + 1 >= 0, lambda t, v: v*t**3 >= -1),
        (a*x**4 - 1 < 0, lambda t, v: v*t**4 < 1), (a*x**4 + 1 <= 0, lambda t, v: v*t**4 <= -1),
        ((a - 1)*x**3 + a <= 0, lambda t, v: (v - 1)*t**3 + v <= 0),
        ((a**2 - 1)*x**4 - a >= 0, lambda t, v: (v**2 - 1)*t**4 >= v)]
    for formula, holds in cases:
        _check(solve(formula, x, domain=Reals), holds)
        _check(solve(formula, x, x < 1, domain=Reals), lambda t, v: holds(t, v) and t < 1)
        _check(solve(formula, x, x >= a, domain=Reals), lambda t, v: holds(t, v) and t >= v)


def test_polynomials_with_a_changing_number_of_roots() -> None:
    cases: list[_Case] = [
        (x**3 - x - a > 0, lambda t, v: t**3 - t > v), (x**3 - x - a <= 0, lambda t, v: t**3 - t <= v),
        (x**3 - 3*x - a >= 0, lambda t, v: t**3 - 3*t >= v),        # double roots at a = -2 and a = 2
        (x**4 - x**2 - a > 0, lambda t, v: t**4 - t**2 > v),        # at a = -1/4 and a = 0
        (a*x**3 - x > 0, lambda t, v: v*t**3 > t), (a*x**3 - x + 1 < 0, lambda t, v: v*t**3 - t + 1 < 0),
        (x*(x - 1)*(x - a) >= 0, lambda t, v: t*(t - 1)*(t - v) >= 0),
        (x**5 - a*x**2 + 1 > 0, lambda t, v: t**5 - v*t**2 + 1 > 0)]
    for formula, holds in cases:
        _check(solve(formula, x, domain=Reals), holds)
        _check(solve(formula, x, x > -1, domain=Reals), lambda t, v: holds(t, v) and t > -1)
        _check(solve(formula, x, x <= a, domain=Reals), lambda t, v: holds(t, v) and t <= v)
    # without a domain: the cases of a real parameter
    r = Symbol('r', real=True)
    found = solve(x**3 - x - r > 0, x)
    of_a = found._xreplace_evaluated({r: a})
    assert isinstance(of_a, Set)
    _check(of_a, lambda t, v: t**3 - t > v)
    # under a statement on the parameter
    found = solve(x**3 - x - a > 0, x, a > 1, domain=Reals)
    _check(found, lambda t, v: t**3 - t > v, [v for v in _VALUES if v > 1])


def test_formulas_of_several_relations() -> None:
    # solve((x**2 - a > 0) & (x < 1), x, domain=Reals) was ConditionSet(x, a - x**2 < 0, Interval.open(-oo, 1))
    cases: list[_Case] = [
        ((x**2 - a > 0) & (x < 1), lambda t, v: t**2 > v and t < 1),
        ((x**2 - a > 0) | (x < a), lambda t, v: t**2 > v or t < v),
        ((x**2 - a >= 0) & (a*x < 1), lambda t, v: t**2 >= v and v*t < 1),
        ((x**3 - a > 0) & Ne(x, 1), lambda t, v: t**3 > v and t != 1),
        ((x**2 < a) | Eq(x, 2), lambda t, v: t**2 < v or t == 2),
        # an inequation was ConditionSet(x, Ne(a, x**2), Intersection(Complexes, Interval(-oo, oo)))
        (Ne(x**2, a), lambda t, v: t**2 != v)]
    for formula, holds in cases:
        _check(solve(formula, x, domain=Reals), holds)
        _check(solve(formula, x, x > a, domain=Reals), lambda t, v: holds(t, v) and t > v)


def test_two_roots_of_different_parameters_as_the_ends_of_an_interval() -> None:
    # solve(x**3 + b <= 0, x, x**2 < 2 - a, domain=Reals) was empty at b = 0: the order of the ends
    # (-b)**(1/3) and sqrt(2 - a) was written with atan2(0, -b), which is no number there
    found = solve(x**3 + b <= 0, x, x**2 < 2 - a, domain=Reals)
    assert _solved(found), found
    for v in (Fraction(1), Fraction(-2), Fraction(2), Fraction(3)):
        for w in (Fraction(0), Fraction(1), Fraction(-1), Fraction(8), Fraction(-8), Fraction(1, 8)):
            at_values = found.subs({a: rational(v), b: rational(w)})
            assert isinstance(at_values, Set)
            assert members(at_values, _POINTS) == [t**3 + w <= 0 and t**2 < 2 - v for t in _POINTS], (v, w, at_values)


def test_the_real_roots_of_a_cubic_with_a_parameter() -> None:
    # solve(x**3 - x - a, x, domain=Reals) had Cardano's formulas under the condition that their imaginary
    # parts vanish, which was not decided where the three roots are real (a = 1/10)
    limit = 2*sqrt(3)/9
    for f, value, count in ((x**3 - x - a, Rational(1, 10), 3), (x**3 - x - a, Integer(0), 3), (x**3 - x - a, limit, 2),
                            (x**3 - x - a, -limit, 2), (x**3 - x - a, Integer(1), 1), (a*x**3 - x + 1, Integer(0), 1),
                            (a*x**3 - x + 1, Rational(4, 27), 2), (a*x**3 - x + 1, Integer(-1), 1),
                            (x**4 + 3*x**3 + 2*x + 1 - a, Rational(-1, 2), 2), (x**5 - x - a, Rational(1, 2), 3)):
        found = solve(f, x, domain=Reals).subs(a, value)
        assert isinstance(found, FiniteSet) and len(found.args) == count, (f, value, found)
        for root in found.args:
            residual = f.subs({a: value, x: root}).evalf(30)
            assert abs(complex(residual)) < 1e-20, (f, value, root)
    found = solve(x**3 - x - a, x, x > 1, domain=Reals)
    assert _solved(found), found
    for value, count in ((Integer(0), 0), (Rational(1, 10), 1), (Integer(1), 1), (Integer(-1), 0)):
        at_value = found.subs(a, value)
        assert at_value == EmptySet if count == 0 else isinstance(at_value, FiniteSet) and len(at_value.args) == count
    # the factors of degree 2 in a power of the unknown stay in radicals
    assert solve(x**3 - a**3, x, domain=Reals) == finite_set(a)
    assert solve((x**2 - a)*(x - 1), x, domain=Reals) == union(
        condition_set(x, a >= 0, finite_set(-sqrt(a), sqrt(a))), finite_set(1))
