"""Tests of the inequalities solved without a domain for an unknown
which is not known to be real: ``solve(x**2 - 1 < 0, x)`` was
``ConditionSet(x, x**2 - 1 < 0, Complexes)`` and ``solve(x**2 - a < 0,
x)`` was ``ConditionSet(x, a - x**2 > 0, Complexes)``. An inequality is
a statement between real numbers: its solutions are real numbers, as
for SymPy's ``solve`` (``(-1 < x) & (x < 1)``), and are those of
``domain=Reals``. With a parameter which is not known to be real the
cases of the real parameter say that it is real (``Eq(im(a), 0)``,
their inequalities on ``re(a)``), and the real solutions at the other
values of the parameter are given where one relation is linear in it
(``0`` for ``a*x < 1``), or left as a ``ConditionSet``.

The oracle is independent of the solver: each inequality is a Python
function of two ``Fraction``, evaluated exactly at the points of a grid
for each real value of the parameter, on both sides of the values at
which the answer changes and on them."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, or_
from sympy_extras.core.relational import Ne, eq
from sympy_extras.functions import Abs, Im, Re
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.fancysets import ComplexesClass
from sympy_extras.sets.sets import EmptySetClass, RealsClass, Set, finite_set, interval, union
from sympy_extras.solvers.tests._grid import members

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
xr = Symbol('x', real=True)
r = Symbol('r', real=True)

_POINTS = sorted(set([Fraction(k, 4) for k in range(-24, 25)] + [Fraction(k, 3) for k in (-8, -4, -2, -1, 1, 2, 4, 8)]
                     + [Fraction(-50), Fraction(50)]))
_VALUES = [Fraction(k, 2) for k in range(-8, 9)] + [Fraction(-1, 4), Fraction(1, 4), Fraction(-1, 100), Fraction(1, 100),
                                                   Fraction(9, 4), Fraction(-9, 4)]

_OPERATORS: dict[str, Callable[[Fraction], bool]] = {
    '<': lambda v: v < 0, '<=': lambda v: v <= 0, '>': lambda v: v > 0, '>=': lambda v: v >= 0}


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _relation(e: Expr, op: str) -> Boolean:
    return {'<': e < 0, '<=': e <= 0, '>': e > 0, '>=': e >= 0}[op]


#: the left sides ``f(x, p)`` of ``f op 0``, and the same functions of two fractions
_SIDES: list[tuple[Callable[[Symbol, Symbol], Expr], Callable[[Fraction, Fraction], Fraction]]] = [
    (lambda u, p: u**2 - p, lambda t, v: t*t - v),
    (lambda u, p: p*u - 1, lambda t, v: v*t - 1),
    (lambda u, p: p*u**2 + u - 1, lambda t, v: v*t*t + t - 1),
    (lambda u, p: (u - p)*(u - 1), lambda t, v: (t - v)*(t - 1)),
    (lambda u, p: u**2 + p*u + 1, lambda t, v: t*t + v*t + 1),
    (lambda u, p: p*u**2 - p, lambda t, v: v*t*t - v),
]


def test_an_inequality_without_a_domain_is_solved_over_the_reals() -> None:
    # was ConditionSet(x, x**2 - 1 < 0, Complexes); SymPy's solve: (-1 < x) & (x < 1)
    assert solve(x**2 - 1 < 0, x) == interval(-1, 1, True, True)
    for build, value_at in _SIDES:
        for op in _OPERATORS:
            for number in (Fraction(-2), Fraction(0), Fraction(1), Fraction(9, 4)):
                relation = _relation(build(x, Symbol('p')).subs(Symbol('p'), _rational(number)), op)
                if not relation.has(x):
                    continue
                found = solve(relation, x)
                assert found == solve(relation, x, domain=Reals), (relation, found)
                assert members(found, _POINTS) == [_OPERATORS[op](value_at(p, number)) for p in _POINTS], (relation, found)


def test_the_cases_of_a_parameter_which_is_not_known_to_be_real() -> None:
    # was ConditionSet(x, a - x**2 > 0, Complexes): the case of domain=Reals, under the statement that
    # the parameter is real, which no value of the parameter makes an error of the core
    found = solve(x**2 - a < 0, x)
    assert found == condition_set(x, and_(eq(Im(a), 0), Re(a) > 0), interval(-sqrt(a), sqrt(a), True, True))
    assert found.subs(a, 4) == interval(-2, 2, True, True)
    assert isinstance(found.subs(a, -1), EmptySetClass) and isinstance(found.subs(a, I), EmptySetClass)
    assert isinstance(found.subs(a, 1 + I), EmptySetClass)
    # an unknown with the flag real and no domain: the same (it was ConditionSet(x, a > x**2, Reals))
    assert solve(xr**2 - a < 0, xr) == condition_set(
        xr, and_(eq(Im(a), 0), Re(a) > 0), interval(-sqrt(a), sqrt(a), True, True))
    # a real parameter: nothing to state
    assert solve(x**2 - r < 0, x) == condition_set(x, r > 0, interval(-sqrt(r), sqrt(r), True, True))
    for build, value_at in _SIDES:
        for op in _OPERATORS:
            found = solve(_relation(build(x, a), op), x)
            assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), found
            for value in _VALUES:
                at_value = found.subs(a, _rational(value))
                assert isinstance(at_value, Set), (found, value)
                expected = [_OPERATORS[op](value_at(p, value)) for p in _POINTS]
                assert members(at_value, _POINTS) == expected, (found, value, at_value)


def test_the_real_solutions_at_a_parameter_which_is_not_real() -> None:
    # a*x < 1 at a = I: the two sides differ by a real number at x = 0 only (and 0 < 1)
    found = solve(a*x < 1, x)
    assert found.subs(a, I) == finite_set(0) and found.subs(a, 2 - 3*I) == finite_set(0)
    assert isinstance(found.subs(a, 0), RealsClass)
    assert found.subs(a, -2) == solve(-2*x < 1, x, domain=Reals)
    # a*x > 1: 0 > 1 is false, no solution there
    assert isinstance(solve(a*x > 1, x).subs(a, I), EmptySetClass)
    # a*x**2 - a <= 0: the zeros of x**2 - 1, where 0 <= 0
    assert solve(a*x**2 - a <= 0, x).subs(a, 1 + I) == finite_set(-1, 1)
    assert isinstance(solve(a*x**2 - a < 0, x).subs(a, 1 + I), EmptySetClass)
    # (x - a)*(x - 1) < 0 = x**2 - x - a*(x - 1): x = 1, where 0 < 0 is false
    assert isinstance(solve((x - a)*(x - 1) < 0, x).subs(a, I), EmptySetClass)


def _gaussian(real: Fraction, imaginary: Fraction) -> Expr:
    return _rational(real) + _rational(imaginary)*I


def test_two_parameters_which_are_not_known_to_be_real() -> None:
    # solve(a*x < b, x) left ConditionSet(x, (b > a*x) & ~(Eq(im(a), 0) & Eq(im(b), 0)), Reals) beside the
    # real cases. With a = u + I*v, b = s + I*t the sides differ by a real number where v*x = t: at
    # x = t/v for v != 0 (where u*t/v < s is asked), at no x for v = 0 and t != 0
    found = solve(a*x < b, x)
    assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), found
    parts = [Fraction(k, 2) for k in range(-4, 5)]
    for u in parts[::2]:
        for v in parts:
            for s in parts[::3]:
                for t in parts[::2]:
                    values: dict[Symbol, Expr] = {a: _gaussian(u, v), b: _gaussian(s, t)}
                    at_values = found.subs(values)
                    assert isinstance(at_values, Set), (found, values)
                    if v != 0:
                        expected = finite_set(_rational(t/v)) if u*t/v < s else finite_set()
                        assert at_values == expected, (values, at_values)
                    elif t != 0:
                        assert isinstance(at_values, EmptySetClass), (values, at_values)
                    else:
                        assert members(at_values, _POINTS) == [u*p < s for p in _POINTS], (values, at_values)
    # a parameter which is not linear: a**2 is real on the imaginary axis too
    found = solve(x**2 + a**2 < 0, x)
    assert found.subs(a, 2*I) == interval(-2, 2, True, True) and isinstance(found.subs(a, 1 + I), EmptySetClass)
    assert isinstance(found.subs(a, 2), EmptySetClass)
    # a member of a conjunction which is a condition on the parameters alone
    # (was ConditionSet(x, Eq(r, 0) & (x**2 < b), Reals))
    assert solve(and_(eq(r, 1), x**2 < r + 3), x) == condition_set(x, eq(r, 1), interval(-2, 2, True, True))


def test_formulas_which_do_not_make_the_unknown_real_are_left() -> None:
    # Abs(x) < 1 holds on the unit disc: not an interval
    found = solve(Abs(x) < 1, x)
    assert isinstance(found, ConditionSet) and isinstance(found.base_set, ComplexesClass)
    found = solve(Re(x) > 1, x)
    assert isinstance(found, ConditionSet) and isinstance(found.base_set, ComplexesClass)
    # an equation beside the inequality in a conjunction: real solutions
    assert solve(and_(eq(x**2, 4), x > 0), x) == finite_set(2)
    assert solve(and_(Ne(x, 0), x**2 < 1), x) == solve(and_(Ne(x, 0), x**2 < 1), x, domain=Reals)


def test_a_set_whose_condition_is_an_inequality_does_not_contain_a_number_which_is_not_real() -> None:
    # ConditionSet(x, x > 1, Complexes).contains(I) raised TypeError('invalid comparison of non-real I'),
    # and so did solve((x > 1) | Eq(x, I), x), whose union asked it
    from sympy_extras.core.logic import false, true
    from sympy_extras.sets import Complexes
    assert condition_set(x, x > 1, Complexes).contains(I) is false
    assert condition_set(x, x > 1, Complexes).contains(Integer(2)) is true
    found = solve(or_(x > 1, eq(x, I)), x)
    assert found == union(interval(1, oo, True, True), finite_set(I))


def test_a_disjunction_of_an_inequality_and_an_equation() -> None:
    # solve((x > 1) | Eq(x, 0), x) was Union(ConditionSet(x, x > 1, Complexes), {0}): the alternative with
    # an inequality is solved over the reals, the other one over the complex numbers
    ray = interval(1, oo, True, True)
    assert solve(or_(x > 1, eq(x, 0)), x) == union(ray, finite_set(0))
    assert solve(or_(x > 1, eq(x**2 + 1, 0)), x) == union(ray, finite_set(I, -I))
    assert solve(or_(x**2 > 1, eq(x, 0), eq(x, 5)), x) == union(interval(-oo, -1, True, True), ray, finite_set(0))
    # a conjunction over the disjunction: by the alternatives of the disjunctive normal form
    assert solve(and_(or_(x > 1, eq(x**2 + 1, 0)), Ne(x, I)), x) == union(ray, finite_set(-I))
    assert solve(and_(or_(x > 1, eq(x**2 + 1, 0)), or_(eq(x**2, 4), eq(x, -I))), x) == finite_set(2, -I)
    assert solve([or_(x > 1, eq(x, I)), Ne(x, 2)], x) == union(
        interval(1, 2, True, True), interval(2, oo, True, True), finite_set(I))
    # (the roots of the equation which are real numbers of the other alternative are no points apart)
    assert solve(or_(x**2 < 4, and_(eq(x**4, 16), Ne(x, 2*I))), x) == union(interval(-2, 2), finite_set(-2*I))
    # an inequation of a number which is not real says nothing of a real unknown
    # (was ConditionSet(x, Ne(x, I), Interval.open(1, oo)))
    assert solve(and_(x > 1, Ne(x, I)), x, domain=Reals) == ray
    assert solve(and_(x > 1, Ne(x - 4 - I, 0)), x) == ray
    assert isinstance(solve(and_(x > 1, eq(x, I)), x, domain=Reals), EmptySetClass)
    # with a statement on the unknown, and over the reals: no point which is not real
    assert solve(or_(x > 1, eq(x**2, -4)), x, x < 5) == interval(1, 5, True, True)
    assert solve(or_(x > 1, eq(x**2, -4)), x, domain=Reals) == ray
    assert solve(or_(x > 1, eq(x**2, -4)), x, Ne(x, 2*I)) == union(ray, finite_set(-2*I))
    # with a parameter: the real cases beside the complex roots
    found = solve(or_(x > a, eq(x**2, a)), x)
    assert found.subs(a, 4) == union(interval(4, oo, True, True), finite_set(-2, 2))
    assert found.subs(a, -4) == union(interval(-4, oo, True, True), finite_set(-2*I, 2*I))
    assert found.subs(a, 2*I) == finite_set(1 + I, -1 - I)
