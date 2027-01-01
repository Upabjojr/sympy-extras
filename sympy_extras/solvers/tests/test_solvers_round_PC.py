"""Solvers round, task PC: the cases of polynomial systems with parameters
over the complex numbers (``parametric_cases``) are disjoint, joined when
they have the same solutions, solve cubics and quartics by radicals, and
parametrise the families of positive dimension.

Every case is checked at values of the parameters: the cases whose
condition holds (at most one) give exactly the solutions of the system
with the values put in, as counted by its triangular decomposition, and
the radical formulas are compared with the numerical roots of mpmath."""
from __future__ import annotations

import itertools
import random
from typing import Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_digits

from sympy_extras.core import Integer, Rational, Symbol, Tuple, expand
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.regularchains import triangularize
from sympy_extras.sets.sets import PointSet
from sympy_extras.solvers.parametric import ParametricCase, parametric_cases

a, b, c, d, e, f, p, q, s, x, y, z = [Symbol(name) for name in 'abcdefpqsxyz']


def _at(expr: Basic, values: dict[Basic, Basic]) -> Basic:
    return expr._xreplace_evaluated(values)


def _holding(cases: Sequence[ParametricCase], values: dict[Basic, Basic]) -> list[ParametricCase]:
    """The cases whose condition on the parameters holds at the values
    (an inequation in the unknowns is left for the points)."""
    found: list[ParametricCase] = []
    for case in cases:
        holds = _at(case.condition, values)
        if not isinstance(holds, BooleanFalse):
            found.append(case)
    return found


def _value(e: Basic, values: dict[Basic, Basic], digits: int) -> complex:
    put = _at(e, values)
    assert isinstance(put, Expr)
    return complex(put.evalf(digits))


def _check(equations: list[Expr], unknowns: list[Symbol], parameters: list[Symbol],
           special: Sequence[dict[Basic, Basic]] = (), inequations: Sequence[Expr] = (), tries: int = 10,
           cases: Optional[list[ParametricCase]] = None) -> None:
    """At random integer values of the parameters and at the ``special``
    ones, at most one case holds when the system has finitely many
    solutions, and its points are those solutions, as many as the
    triangular decomposition of the system with the values put in has."""
    if cases is None:
        cases = parametric_cases(equations, unknowns, inequations=inequations)
    generator = random.Random(7)
    trials: list[dict[Basic, Basic]] = [{v: Integer(generator.randint(-3, 3)) for v in parameters}
                                        for _ in range(tries)]
    for values in trials + list(special):
        holding = _holding(cases, values)
        system = [_at(g, values) for g in equations]
        excluded = [_at(h, values) for h in inequations]
        chains = triangularize([g for g in system if isinstance(g, Expr)], *unknowns,
                               inequations=[h for h in excluded if isinstance(h, Expr)])
        if any(chain.dimension for chain in chains):
            assert holding, values
            continue
        # finitely many solutions: one case at most, whose points are the solutions
        assert len(holding) <= 1, (values, holding)
        points: set[Tuple] = set()
        for case in holding:
            assert isinstance(case.solutions, PointSet), case
            for point in case.solutions.points:
                specialised = _at(point, values)
                assert isinstance(specialised, Tuple)
                rule: dict[Basic, Basic] = dict(values)
                rule.update({v: w for v, w in zip(unknowns, specialised.args)})
                assert isinstance(_at(case.condition, rule), BooleanTrue), (case, values)
                for g in equations:
                    residual = _at(g, rule)
                    assert isinstance(residual, Expr)
                    if expand(cancel(residual)) != 0:
                        # cube roots (Cardano) do not cancel: the residual is zero to 30 digits
                        assert abs(complex(residual.evalf(30))) < 1e-20, (case, values)
                points.add(specialised)
        assert len(points) == sum(chain.degree for chain in chains), (values, points)


def test_the_cases_are_disjoint() -> None:
    # at a = 1 both the case Eq(a, 1) (the line) and Ne(a + 1, 0) (the point (1/2, 1/2)) held: the
    # cases overlapped, and the point was written twice
    cases = parametric_cases([a*x + y - 1, x + a*y - 1], [x, y])
    assert len(_holding(cases, {a: Integer(1)})) == 1
    assert len(_holding(cases, {a: Integer(-1)})) == 0
    _check([a*x + y - 1, x + a*y - 1], [x, y], [a], special=[{a: Integer(1)}, {a: Integer(-1)}])
    # (a**2 - 1)*x = a - 1: at a = 1 every x, at a = -1 none
    cases = parametric_cases([(a**2 - 1)*x - (a - 1)], [x])
    assert len(_holding(cases, {a: Integer(1)})) == 1 and not _holding(cases, {a: Integer(-1)})
    # the three planes: the cases a = 1 (a plane) and a != -2 overlapped at a = 1
    system = [a*x + y + z - 1, x + a*y + z - 1, x + y + a*z - 1]
    cases = parametric_cases(system, [x, y, z])
    assert len(_holding(cases, {a: Integer(1)})) == 1 and not _holding(cases, {a: Integer(-2)})
    _check(system, [x, y, z], [a], special=[{a: Integer(1)}, {a: Integer(-2)}])


def test_the_cases_with_the_same_solutions_are_joined() -> None:
    # x*(x - a) gave two cases with the condition True, one for each root
    [case] = parametric_cases([x*(x - a)], [x])
    assert case.condition == BooleanTrue() and isinstance(case.solutions, PointSet)
    assert len(case.solutions.points) == 2
    # the example of the comprehensive triangular decomposition: at s = 0 the points (0, 0) and
    # (-1, -1) were two cases with the same condition
    system = [s - (y + 1)*x, s - (x + 1)*y]
    cases = parametric_cases(system, [x, y])
    assert len(cases) == 2 and len(_holding(cases, {s: Integer(0)})) == 1
    _check(system, [x, y], [s], special=[{s: Integer(0)}, {s: Rational(-1, 4)}])
    # a*x = b: b/a holds where b = 0 too (it was a separate case of the triangular decomposition)
    assert [str(case.condition) for case in parametric_cases([a*x - b], [x])] == ['Ne(a, 0)', 'Eq(a, 0) & Eq(b, 0)']


def test_two_linear_equations_in_six_parameters() -> None:
    # nine overlapping cases before; Cramer's formula is the case a*e - b*d != 0, whole
    system = [a*x + b*y - c, d*x + e*y - f]
    cases = parametric_cases(system, [x, y])
    assert str(cases[0].condition) == 'Ne(a*e - b*d, 0)'
    special: list[dict[Basic, Basic]] = [
        {a: Integer(1), b: Integer(2), c: Integer(3), d: Integer(2), e: Integer(4), f: Integer(6)},
        {a: Integer(1), b: Integer(2), c: Integer(3), d: Integer(2), e: Integer(4), f: Integer(5)},
        {a: Integer(0), b: Integer(0), c: Integer(0), d: Integer(0), e: Integer(1), f: Integer(2)},
        {a: Integer(0), b: Integer(0), c: Integer(0), d: Integer(0), e: Integer(0), f: Integer(0)},
        {a: Integer(0), b: Integer(1), c: Integer(2), d: Integer(0), e: Integer(2), f: Integer(4)}]
    _check(system, [x, y], [a, b, c, d, e, f], special=special, tries=6, cases=cases)
    # the lines overlapped: at a = c = d = f = 0, b = 1 the cases {(x, 0)} and {(x, c/b)} both held
    for numbers in itertools.product(range(3), repeat=6):
        values: dict[Basic, Basic] = {v: Integer(n) for v, n in zip([a, b, c, d, e, f], numbers)}
        assert len(_holding(cases, values)) <= 1, values


def _roots_agree(case: ParametricCase, polynomial: Expr, unknown: Symbol, parameters: list[Symbol],
                 seed: int, fixed: Optional[dict[Basic, Basic]] = None) -> None:
    """The formulas of the case, at random rational values of the
    parameters which satisfy its condition, are the roots of the
    polynomial (mpmath's polyroots at 30 digits)."""
    generator = random.Random(seed)
    assert isinstance(case.solutions, PointSet)
    checked = 0
    for _ in range(20):
        values: dict[Basic, Basic] = {v: Rational(generator.randint(-9, 9), generator.randint(1, 4))
                                      for v in parameters}
        values.update(fixed or {})
        if not isinstance(_at(case.condition, values), BooleanTrue):
            continue
        coefficients = [complex(_value(g, values, 40)) for g in Poly(polynomial, unknown).all_coeffs()]
        with working_digits(40):
            try:
                expected = mpmath.polyroots(coefficients, maxsteps=2000, extraprec=200)
            except mpmath.libmp.NoConvergence:
                continue
        found = [complex(_value(point.args[0], values, 30)) for point in case.solutions.points]
        assert len(found) == len(expected)
        for r in expected:
            assert any(abs(complex(r) - w) < 1e-12 * (1 + abs(w)) for w in found), (values, found, expected)
        checked += 1
    assert checked >= 5


def test_cubics_by_cardano() -> None:
    # the solutions of a cubic were not written (None)
    cases = parametric_cases([x**3 + p*x + q], [x])
    assert [str(case.condition) for case in cases] == ['Ne(p, 0)', 'Eq(p, 0)']
    _roots_agree(cases[0], x**3 + p*x + q, x, [p, q], 1)
    _roots_agree(cases[1], x**3 + p*x + q, x, [q], 2, {p: Integer(0)})
    [case] = parametric_cases([x**3 - a], [x])
    _roots_agree(case, x**3 - a, x, [a], 3)
    cubic = a*x**3 + b*x**2 + x - 1
    cases = parametric_cases([cubic], [x])
    general = [case for case in cases if str(case.condition) == 'Ne(a, 0) & Ne(3*a - b**2, 0)']
    assert len(general) == 1
    _roots_agree(general[0], cubic, x, [a, b], 4)
    _check([cubic], [x], [a, b], special=[{a: Integer(3), b: Integer(3)}, {a: Integer(0), b: Integer(0)},
                                          {a: Rational(1, 3), b: Integer(1)}])
    # radicals=False: the equation is kept
    [kept] = parametric_cases([x**3 - a], [x], radicals=False)
    assert kept.solutions is None and kept.equations == [x**3 - a]


def test_quartics_by_ferrari() -> None:
    general = x**4 + p*x + q
    cases = parametric_cases([general], [x])
    found = {str(case.condition): case for case in cases}
    assert set(found) == {'Ne(p, 0) & Ne(q, 0)', 'Eq(q, 0) & Ne(p, 0)', 'Eq(p, 0)'}
    _roots_agree(found['Ne(p, 0) & Ne(q, 0)'], general, x, [p, q], 5)
    _roots_agree(found['Eq(q, 0) & Ne(p, 0)'], general, x, [p], 6, {q: Integer(0)})
    _roots_agree(found['Eq(p, 0)'], general, x, [q], 7, {p: Integer(0)})
    biquadratic = x**4 + a*x**2 + b
    [case] = parametric_cases([biquadratic], [x])
    _roots_agree(case, biquadratic, x, [a, b], 8)
    full = x**4 + x**3 + a*x + b
    found = {str(case.condition): case for case in parametric_cases([full], [x])}
    assert set(found) == {'Ne(a - 4*b, 0) & Ne(8*a + 1, 0)', 'Eq(a, -1/8)', 'Eq(a - 4*b, 0) & Ne(32*b + 1, 0)'}
    _roots_agree(found['Ne(a - 4*b, 0) & Ne(8*a + 1, 0)'], full, x, [a, b], 9)
    _roots_agree(found['Eq(a, -1/8)'], full, x, [b], 10, {a: Rational(-1, 8)})
    # on the line a = 4*b: the case with a written as 4*b
    line = found['Eq(a - 4*b, 0) & Ne(32*b + 1, 0)']
    assert isinstance(line.solutions, PointSet)
    points: list[Tuple] = []
    for point in line.solutions.points:
        put = _at(point, {a: 4*b})
        assert isinstance(put, Tuple)
        points.append(put)
    condition = _at(line.condition, {a: 4*b})
    assert isinstance(condition, Boolean)
    on_line = ParametricCase(condition, PointSet(*points), [])
    _roots_agree(on_line, x**4 + x**3 + 4*b*x + b, x, [b], 11)


def test_fixed_values_of_the_parameters_get_exact_roots() -> None:
    # the cubic at a = 1 was left unsolved (no solutions written): at fixed rational values of the
    # parameters the roots are written as for a polynomial without parameters, radicals=False or not
    cases = parametric_cases([a*x**3 + x - 1, a**2 - a], [x], radicals=False)
    assert sorted(str(case.condition) for case in cases) == ['Eq(a, 0)', 'Eq(a, 1)']
    assert all(case.solutions is not None for case in cases)
    _check([a*x**3 + x - 1, a**2 - a], [x], [a], special=[{a: Integer(0)}, {a: Integer(1)}])


def test_families_of_positive_dimension() -> None:
    # x*y = a: x = a/y for a != 0 (y != 0 in the condition), the two axes for a = 0, one case
    cases = parametric_cases([x*y - a], [x, y])
    for case in cases:
        assert isinstance(case.solutions, PointSet)
        for point in case.solutions.points:
            put = _at(x*y - a, {x: point.args[0], y: point.args[1]})
            assert isinstance(put, Expr)
            assert expand(cancel(put)) == 0 or isinstance(_at(case.condition, {a: Integer(1)}), BooleanFalse)
    assert len(_holding(cases, {a: Integer(0)})) == 1 and len(_holding(cases, {a: Integer(2)})) == 1
    [axes] = _holding(cases, {a: Integer(0)})
    assert isinstance(axes.solutions, PointSet) and set(axes.solutions.points) == {Tuple(0, y), Tuple(x, 0)}
    # a sphere and a plane meet in a circle for every a: one case
    [circle] = parametric_cases([x**2 + y**2 + z**2 - 1, x + y + z - a], [x, y, z])
    assert circle.condition == BooleanTrue() and isinstance(circle.solutions, PointSet)
    generator = random.Random(11)
    for _ in range(4):
        values: dict[Basic, Basic] = {a: Rational(generator.randint(-5, 5), 3),
                                      z: Rational(generator.randint(-5, 5), 7)}
        for point in circle.solutions.points:
            rule: dict[Basic, Basic] = dict(values)
            rule.update({x: _at(point.args[0], values), y: _at(point.args[1], values)})
            for g in (x**2 + y**2 + z**2 - 1, x + y + z - a):
                residual = _at(g, rule)
                assert isinstance(residual, Expr) and abs(complex(residual.evalf(30))) < 1e-20


def test_inequations_and_more_parameters_than_equations() -> None:
    # x**2 = a with x != 1: the root 1 is taken out at a = 1
    cases = parametric_cases([x**2 - a], [x], inequations=[x - 1])
    _check([x**2 - a], [x], [a], inequations=[x - 1], special=[{a: Integer(1)}, {a: Integer(0)}])
    assert len(_holding(cases, {a: Integer(1)})) == 1
    # a*x = b with x != 0
    _check([a*x - b], [x], [a, b], inequations=[x], special=[{a: Integer(0), b: Integer(0)}])
    # one equation, four parameters
    _check([a*x + b*y + c*z - d], [x, y, z], [a, b, c, d], tries=4)
    _check([x**2 + y**2 - a, x - y - b], [x, y], [a, b],
           special=[{a: Integer(2), b: Integer(2)}, {a: Integer(0), b: Integer(0)}, {a: Integer(1), b: Integer(1)}])
    # two quadratics with a common root
    _check([x**2 + a*x + b, x**2 + c*x + d], [x], [a, b, c, d], tries=6,
           special=[{a: Integer(3), b: Integer(2), c: Integer(4), d: Integer(3)},
                    {a: Integer(2), b: Integer(1), c: Integer(2), d: Integer(1)}])
