"""Tests of the real solutions of a polynomial equation whose leading
coefficient vanishes at some values of the parameters, and of the
conditions on two parameters: ``solve(a*x - b, x, x > 0)`` was
``ConditionSet(x, a*b > 0, {b/a})`` (at ``a = b = 0`` every positive
number is a solution), ``solve(a*x**2 + b*x + 1, x, domain=Reals)`` had
no case ``a = 0`` (where ``-1/b`` is the solution), and ``solve(x**2 -
a, x, x > b, domain=Reals, cases=True)`` gave both roots for every
``b``. Every value of the parameters at which the equation loses its
degree is a case of its own now.

The oracle is independent of the solver: at each pair of values of the
parameters the equation is a polynomial with rational coefficients,
whose real roots are computed here from its coefficients (a linear or a
quadratic one, exactly: the roots are compared by their squares), and
the statement on the unknown is evaluated at each. The values are on a
grid which holds the degenerate ones (a leading coefficient which
vanishes, a discriminant which vanishes, a root on the bound of the
statement) and values on both sides of each."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Optional, Sequence

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, and_, false, true
from sympy_extras.core.relational import Ne, eq
from sympy_extras.functions import Im, Re
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import (EmptySetClass, FiniteSet, Interval, RealsClass, Set, Union as SetUnion, finite_set,
    interval, union)
from sympy_extras.solvers.tests._grid import members

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
r, s = Symbol('r', real=True), Symbol('s', real=True)

#: the values of each parameter: 0 (a leading coefficient which vanishes), squares and their roots (a root
#: on a bound, a discriminant which vanishes: b**2 = 4*a at (1, 2), (4, 4), (1/4, 1), (9/4, 3)), and
#: values between them
_VALUES = [Fraction(v) for v in (-4, -3, -2, -1, 0, 1, 2, 3, 4, 9)] + [
    Fraction(-3, 2), Fraction(-1, 2), Fraction(1, 4), Fraction(1, 2), Fraction(3, 2), Fraction(9, 4)]
_POINTS = sorted(set([Fraction(k, 4) for k in range(-40, 41)] + [Fraction(k, 3) for k in (-8, -4, -2, -1, 1, 2, 4, 8)]))

#: a root ``(p + sign*sqrt(d))/q`` of a quadratic with rational coefficients (``d >= 0``, ``q != 0``)
_Root = tuple[Fraction, int, Fraction, Fraction]


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _compare(root: _Root, bound: Fraction) -> int:
    """The sign of ``root - bound``, exactly."""
    p, sign, d, q = root
    # ((p + sign*sqrt(d))/q - bound)*q = sign*sqrt(d) - t
    t = bound*q - p
    above: Fraction
    if sign == 0 or d == 0:
        above = -t
    elif sign > 0:
        above = Fraction(1) if t <= 0 else d - t*t
    else:
        above = Fraction(-1) if t >= 0 else t*t - d
    value = above if q > 0 else -above
    return (value > 0) - (value < 0)


def _real_roots(coefficients: Sequence[Fraction]) -> Optional[list[_Root]]:
    """The real roots of ``c0 + c1*x + c2*x**2``; ``None`` when every
    number is one (the zero polynomial)."""
    c0, c1, c2 = coefficients
    if c2 == 0:
        if c1 == 0:
            return None if c0 == 0 else []
        return [(-c0, 0, Fraction(0), c1)]
    d = c1*c1 - 4*c2*c0
    if d < 0:
        return []
    if d == 0:
        return [(-c1, 0, Fraction(0), 2*c2)]
    return [(-c1, -1, d, 2*c2), (-c1, 1, d, 2*c2)]


_OPERATORS: dict[str, Callable[[int], bool]] = {
    '>': lambda sign: sign > 0, '>=': lambda sign: sign >= 0, '<': lambda sign: sign < 0, '<=': lambda sign: sign <= 0,
    '': lambda sign: True}


def _statement(op: str, bound: Expr) -> Optional[Boolean]:
    if not op:
        return None
    return {'>': x > bound, '>=': x >= bound, '<': x < bound, '<=': x <= bound}[op]


def _check(found: Set, first: Symbol, second: Symbol, coefficients: Callable[[Fraction, Fraction], Sequence[Fraction]],
           op: str, bound: Callable[[Fraction, Fraction], Fraction], first_values: Sequence[Fraction] = _VALUES) -> None:
    """The set at each pair of values of the parameters is the set of
    the real roots of the equation which the statement keeps (every
    real number of the statement for the zero polynomial)."""
    assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet)), found
    for u in first_values:
        for v in _VALUES:
            at_value = found.subs({first: _rational(u), second: _rational(v)})
            assert isinstance(at_value, Set), (found, u, v)
            roots = _real_roots(coefficients(u, v))
            limit = bound(u, v)
            if roots is None:
                # every real number at which the statement holds
                expected_points = [_OPERATORS[op]((p > limit) - (p < limit)) for p in _POINTS]
                assert isinstance(at_value, (Interval, RealsClass)), (found, u, v, at_value)
                assert members(at_value, _POINTS) == expected_points, (found, u, v, at_value)
                continue
            kept = [root for root in roots if _OPERATORS[op](_compare(root, limit))]
            assert isinstance(at_value, (FiniteSet, EmptySetClass)), (found, u, v, at_value)
            elements = [as_expr(e) for e in at_value.args] if isinstance(at_value, FiniteSet) else []
            assert len(elements) == len(kept), (found, u, v, at_value, kept)
            for p, sign, d, q in kept:
                # each expected root is an element: by its defining polynomial and its place
                value = (float(p) + sign*float(d)**0.5)/float(q)
                assert any(abs(float(e) - value) < 1e-9 for e in elements), (found, u, v, at_value, value)


def test_a_linear_equation_whose_coefficient_vanishes() -> None:
    # was ConditionSet(x, a*b > 0, {b/a}): at a = b = 0 every positive number is a solution
    assert solve(a*x - b, x, x > 0, domain=Reals) == union(
        condition_set(x, and_(eq(a, 0), eq(b, 0)), interval(0, oo, True, True)),
        condition_set(x, a*b > 0, finite_set(b/a)))
    for symbols in ((a, b), (r, s)):
        first, second = symbols
        for op in ('', '>', '>=', '<', '<='):
            for domain in (None, Reals):
                if not op and domain is None:
                    # (over the complex numbers the solutions are the generic ones)
                    continue
                statement = _statement(op, Integer(0))
                found = solve(first*x - second, x, statement, domain=domain)
                _check(found, first, second, lambda u, v: (-v, u, Fraction(0)), op, lambda u, v: Fraction(0))
    # the bound of the statement is the parameter of the coefficient
    found = solve(a*x - b, x, x < a, domain=Reals)
    _check(found, a, b, lambda u, v: (-v, u, Fraction(0)), '<', lambda u, v: u)


def test_a_quadratic_equation_whose_leading_coefficient_vanishes() -> None:
    # had no case a = 0: ConditionSet(x, Ne(2*a, 0) & (-4*a + b**2 >= 0), {...}) alone
    found = solve(a*x**2 + b*x + 1, x, domain=Reals)
    assert found.subs({a: 0, b: 2}) == finite_set(-Rational(1, 2))
    assert isinstance(found.subs({a: 0, b: 0}), EmptySetClass)
    _check(found, a, b, lambda u, v: (Fraction(1), v, u), '', lambda u, v: Fraction(0))
    for op in ('>', '<='):
        found = solve(a*x**2 + b*x + 1, x, _statement(op, Integer(0)), domain=Reals)
        _check(found, a, b, lambda u, v: (Fraction(1), v, u), op, lambda u, v: Fraction(0))
    # one parameter: (a <= 1/4) & Ne(a, 0) alone, without the solution -1 at a = 0
    found = solve(a*x**2 + x + 1, x, domain=Reals)
    assert found.subs(a, 0) == finite_set(-1)
    assert found.subs(a, Rational(1, 4)) == finite_set(-2) and isinstance(found.subs(a, 1), EmptySetClass)
    # every coefficient vanishes at a = 1, b = 0: the real line
    found = solve((a - 1)*x**2 + b*x + b, x, domain=Reals)
    assert isinstance(found.subs({a: 1, b: 0}), RealsClass), found
    _check(found, a, b, lambda u, v: (v, v, u - 1), '', lambda u, v: Fraction(0))
    # a coefficient which is not linear in one parameter: under the equation which makes it vanish
    found = solve((a + b)*x**2 + x - 1, x, domain=Reals)
    _check(found, a, b, lambda u, v: (Fraction(-1), Fraction(1), u + v), '', lambda u, v: Fraction(0))
    found = solve((a**2 - 1)*x - a + 1, x, domain=Reals)
    assert isinstance(found.subs(a, 1), RealsClass) and isinstance(found.subs(a, -1), EmptySetClass)
    assert found.subs(a, 2) == finite_set(Rational(1, 3))


def test_two_parameters_one_in_the_equation_one_in_the_statement() -> None:
    # solve(x**2 - a, x, x > b): the root on the bound (a = b**2) and the double root (a = 0) on the grid
    for op in ('>', '>=', '<', '<='):
        for domain in (None, Reals):
            found = solve(x**2 - a, x, _statement(op, b), domain=domain)
            _check(found, a, b, lambda u, v: (-u, Fraction(0), Fraction(1)), op, lambda u, v: v)
    found = solve(r*x**2 - 1, x, x > s)
    _check(found, r, s, lambda u, v: (Fraction(-1), Fraction(0), u), '>', lambda u, v: v)


def test_the_cases_read_the_parameter_of_a_statement() -> None:
    # solve(x**2 - a, x, x > b, domain=Reals, cases=True) was ConditionSet(x, a >= 0, {-sqrt(a), sqrt(a)}):
    # the statement x > b was left out of the cases, its parameter being none of the equation
    # (the cylindrical conditions compare b with sqrt(a) beside a >= 0, and are an error of the core at a
    # negative a: the values of a are those of the cylinder)
    nonnegative = [value for value in _VALUES if value >= 0]
    found = solve(x**2 - a, x, x > b, domain=Reals, cases=True)
    assert found.has(b), found
    _check(found, a, b, lambda u, v: (-u, Fraction(0), Fraction(1)), '>', lambda u, v: v, nonnegative)


def test_the_cylindrical_cases_are_substituted_outside_their_cylinder() -> None:
    # solve(x**2 - a, x, x > b, domain=Reals, cases=True).subs({a: -1, b: 0}) raised TypeError('invalid
    # comparison of non-real -I') from the condition b < -sqrt(a) beside a >= 0: there is no solution
    found = solve(x**2 - a, x, x > b, domain=Reals, cases=True)
    _check(found, a, b, lambda u, v: (-u, Fraction(0), Fraction(1)), '>', lambda u, v: v)
    for u in (-4, -1, Fraction(-1, 2)):
        for v in (-3, 0, 2):
            assert isinstance(found.subs({a: _rational(Fraction(u)), b: _rational(Fraction(v))}), EmptySetClass)
    found = solve(x**2 > a, x, x < b, domain=Reals, cases=True)
    assert found.subs({a: Integer(-1), b: Integer(2)}) == interval(-oo, 2, True, True)
    assert found.subs({a: Integer(4), b: Integer(3)}) == union(interval(-oo, -2, True, True), interval(2, 3, True, True))


def test_a_solution_at_every_value_of_the_parameters_is_under_no_condition() -> None:
    # solve(a*x**2 - x, x, domain=Reals) was Union(ConditionSet(x, Eq(a, 0), {0}), ConditionSet(x, Ne(a, 0),
    # {0}), ConditionSet(x, Ne(a, 0), {1/a})) with the case of the vanishing coefficient: 0 is a solution
    # in both cases
    assert solve(a*x**2 - x, x, domain=Reals) == union(condition_set(x, Ne(a, 0), finite_set(1/a)), finite_set(0))
    found = solve(a*x**3 - x, x, domain=Reals)
    assert found == union(condition_set(x, a > 0, finite_set(-sqrt(1/a), sqrt(1/a))), finite_set(0))
    assert solve((a - 1)*x**2 - x*(x - 1)*a, x, domain=Reals) == finite_set(0, a)
    # a real unknown without a domain, as the regions of the integrals solve for a parameter
    p, real = Symbol('p', real=True), Symbol('t', real=True)
    assert solve(eq(real*p**2 - p, 0), p) == union(condition_set(p, Ne(real, 0), finite_set(1/real)), finite_set(0))
    # an inequation which the conditions imply is not repeated
    assert solve(a*x**2 - x, x, x >= 0) == union(
        condition_set(x, and_(eq(Im(a), 0), Re(a) > 0), finite_set(1/a)), finite_set(0))


def test_the_candidates_of_the_integrals_are_those_of_the_generic_case() -> None:
    # the zeros which the definite integrals place against their range are read from these sets: the
    # case of the vanishing coefficient (every point of the range at a = b = 0, -1 at a = 0) is no
    # candidate at the other values of the parameters, and without it the sets were not read at all
    from sympy_extras.integrals.antiderivative import at_fixed_parameters, real_candidates
    from sympy_extras.integrals.definite import _candidate_points
    found = solve(r*x - s, x, [x > 0, x < 1], domain=Reals)
    assert any(isinstance(part, ConditionSet) and at_fixed_parameters(part, x) for part in found.args)
    assert real_candidates(found, x) == [s/r]
    assert _candidate_points(found, x, Integer(0), Integer(1)) == [s/r]
    found = solve(r*x**2 + x + 1, x, domain=Reals)
    listed = real_candidates(found, x)
    assert listed is not None and len(listed) == 2 and Integer(-1) not in listed
    # (the statement that a solution is real is no value of a parameter)
    assert not at_fixed_parameters(condition_set(x, eq(Im(a), 0), finite_set(a)), x)


def test_a_solution_of_every_case_of_the_lower_equation_is_under_no_condition() -> None:
    # solve(a*x**2 + b*x, x, domain=Reals) was Union(ConditionSet(x, Eq(a, 0) & Eq(b, 0), Reals),
    # ConditionSet(x, Eq(a, 0) & Ne(b, 0), {0}), ConditionSet(x, Ne(a, 0), {0}), ConditionSet(x, Ne(a, 0),
    # {-b/a})): 0 is a solution at every value of the parameters (the equation b*x = 0 of the lower degree
    # has its solutions by cases, and 0 is one in each)
    found = solve(a*x**2 + b*x, x, domain=Reals)
    assert found == union(condition_set(x, and_(eq(a, 0), eq(b, 0)), Reals),
                          condition_set(x, Ne(a, 0), finite_set(-b/a)), finite_set(0))
    forms: list[tuple[Expr, Callable[[Fraction, Fraction, Fraction], Fraction]]] = [
        (a*x**2 + b*x, lambda u, v, p: u*p*p + v*p),
        (a*x**3 + b*x, lambda u, v, p: u*p**3 + v*p),
        ((a - 1)*x**2 + b*x, lambda u, v, p: (u - 1)*p*p + v*p),
        (a*x**2 - b*x**2 + x, lambda u, v, p: (u - v)*p*p + p),
    ]
    for equation, value_at in forms:
        found = solve(equation, x, domain=Reals)
        assert finite_set(0) in (found.args if isinstance(found, SetUnion) else (found,)), found
        for u in _VALUES:
            for v in _VALUES:
                at_values = found.subs({a: _rational(u), b: _rational(v)})
                assert isinstance(at_values, Set), (found, u, v)
                assert members(at_values, _POINTS) == [value_at(u, v, p) == 0 for p in _POINTS], (found, u, v, at_values)
    # under a statement on the unknown which 0 satisfies, and one which it does not
    found = solve(a*x**2 + b*x, x, x >= 0, domain=Reals)
    assert finite_set(0) in found.args and found.subs({a: Integer(0), b: Integer(0)}) == interval(0, oo)
    found = solve(a*x**2 + b*x, x, x > 1, domain=Reals)
    assert found.subs({a: Integer(1), b: Integer(-2)}) == finite_set(2)
    assert isinstance(found.subs({a: Integer(1), b: Integer(2)}), EmptySetClass)


def test_an_equation_of_a_disjunction_whose_coefficient_vanishes() -> None:
    # {-2, 0} for every a, and {b/a, -2} without the case a = b = 0: the alternatives of a disjunction
    # were solved together, by the generic candidates
    a, b, x = Symbol('a'), Symbol('b'), Symbol('x')
    values = [Fraction(0), Fraction(1), Fraction(-2), Fraction(1, 2)]
    points = [Fraction(k, 2) for k in range(-8, 9)]
    cases: list[tuple[Boolean, Callable[[Fraction, Fraction, Fraction], bool]]] = [
        (eq(a*x, 0) | eq(x + 2, 0), lambda t, u, v: u*t == 0 or t == -2),
        (eq(a*x, b) | eq(x + 2, 0), lambda t, u, v: u*t == v or t == -2),
        ((eq(a*x, 0) & (x > 1)) | eq(x, b), lambda t, u, v: (u*t == 0 and t > 1) or t == v),
        (eq(a*x**2 + x, 0) | eq(b*x, 1), lambda t, u, v: u*t**2 + t == 0 or v*t == 1)]
    for formula, holds in cases:
        found = solve(formula, x, domain=Reals)
        for u in values:
            for v in values:
                at_value = found.subs(a, _rational(u)).subs(b, _rational(v))
                assert isinstance(at_value, Set)
                for t in points:
                    inside = at_value.contains(_rational(t))
                    assert (inside is true) == holds(t, u, v) and (inside is true or inside is false), (found, u, v, t)
