"""Tests of the native cases of polynomial systems with parameters (on
objects of the core): the solutions of each case satisfy the system, and
at integer values of the parameters the cases which hold give all the
solutions of the specialised system (counted by its triangular
decomposition)."""
from __future__ import annotations

import random
from typing import Sequence

from sympy_extras.core import Integer, Rational, Symbol, Tuple, expand
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.regularchains import triangularize
from sympy_extras.sets.sets import PointSet
from sympy_extras.solvers.parametric import ParametricCase, parametric_cases

a, b, c, x, y = [Symbol(name) for name in 'abcxy']


def _at(e: Basic, values: dict[Basic, Basic]) -> Basic:
    return e._xreplace_evaluated(values)


def _check(equations: list[Expr], unknowns: list[Symbol], parameters: list[Symbol], tries: int = 12,
           special: Sequence[dict[Basic, Basic]] = ()) -> None:
    cases = parametric_cases(equations, unknowns)
    generator = random.Random(1)
    trials: list[dict[Basic, Basic]] = [{p: Integer(generator.randint(-2, 2)) for p in parameters}
                                        for _ in range(tries)]
    for values in trials + list(special):
        points: set[Tuple] = set()
        for case in cases:
            holds = _at(case.condition, values)
            if isinstance(holds, BooleanFalse) or case.solutions is None:
                continue
            assert isinstance(case.solutions, PointSet)
            for point in case.solutions.points:
                specialised = _at(point, values)
                assert isinstance(specialised, Tuple)
                if any(s in specialised.free_symbols for s in unknowns):
                    points.add(Tuple(*[Symbol('free')]))
                    continue
                rule: dict[Basic, Basic] = dict(values)
                rule.update({s: v for s, v in zip(unknowns, specialised.args)})
                # an inequation in the unknowns is decided at the point
                at_point = _at(case.condition, rule)
                assert isinstance(at_point, (BooleanTrue, BooleanFalse)), at_point
                if isinstance(at_point, BooleanFalse):
                    continue
                for e in equations:
                    residual = _at(e, rule)
                    assert isinstance(residual, Expr) and expand(cancel(residual)) == 0
                points.add(specialised)
        system = [_at(e, values) for e in equations]
        chains = triangularize([e for e in system if isinstance(e, Expr)], *unknowns)
        if any(chain.dimension for chain in chains):
            continue
        # finitely many solutions: as many points as the decomposition has
        assert len(points) == sum(chain.degree for chain in chains), (values, points)


def test_the_cases_of_a_linear_and_of_a_quadratic_equation() -> None:
    linear = parametric_cases([a*x - b], [x])
    assert str(linear) == '[ParametricCase(Ne(a, 0), {(b/a,)}), ParametricCase(Eq(a, 0) & Eq(b, 0), {(x,)})]'
    quadratic = parametric_cases([a*x**2 + b*x + c], [x])
    assert [str(case.condition) for case in quadratic] == ['Ne(a, 0)', 'Eq(a, 0) & Ne(b, 0)',
                                                           'Eq(a, 0) & Eq(b, 0) & Eq(c, 0)']
    _check([a*x - b], [x], [a, b])
    _check([a*x**2 + b*x + c], [x], [a, b, c])


def test_systems() -> None:
    cases = parametric_cases([a*x + y - 1, x + a*y - 1], [x, y])
    # the cases are disjoint (solvers round, task PC): a = 1 is not in the case of the point any more
    assert str(cases) == \
        '[ParametricCase(Ne(a - 1, 0) & Ne(a + 1, 0), {(1/(a + 1), 1/(a + 1))}), ParametricCase(Eq(a, 1), {(1 - y, y)})]'
    _check([a*x + y - 1, x + a*y - 1], [x, y], [a])
    _check([x**2 - a, x*y - b], [x, y], [a, b])
    _check([a*x*y - 1, x - b*y], [x, y], [a, b])


def test_inequations_and_higher_degrees() -> None:
    [case] = parametric_cases([a*x - b], [x], inequations=[b])
    assert str(case.condition) == 'Ne(a, 0) & Ne(b, 0)' and str(case.solutions) == '{(b/a,)}'
    # a cubic is solved by radicals (solvers round, task PC); radicals=False keeps the equation
    [cubic] = parametric_cases([x**3 - a], [x], radicals=False)
    assert cubic.solutions is None and cubic.equations == [x**3 - a]
    assert str(cubic) == 'ParametricCase(True, [Eq(-a + x**3, 0)])' and str(cubic.as_formula()) == 'Eq(-a + x**3, 0)'
    [cubic] = parametric_cases([x**3 - a], [x])
    assert str(cubic) == 'ParametricCase(True, {(a**(1/3),), (a**(1/3)*(-1/2 - sqrt(3)*I/2),), ' \
        '(a**(1/3)*(-1/2 + sqrt(3)*I/2),)})'
    # the parameters given: the other symbols are unknowns' coefficients no more
    cases = parametric_cases([a*x - b], [x], parameters=[a, b])
    assert all(isinstance(case, ParametricCase) for case in cases) and len(cases) == 2


def test_the_formulas_are_not_written_where_they_divide_by_zero() -> None:
    # the initial 3*y*(a + 2) of (3*a + 6)*x*y - 1 does not vanish on the chain (y = 0 makes it -1),
    # and y != 0 was dropped; but at a = -1/2 the polynomial below it has the root y = 0, where the
    # formula of x divides by zero: {(-1, -2/9), (zoo, 0)} was the solution there. The case is split
    system = [-3*a*x*y - 6*x*y + 1, a*x*y - 2*a*x + a*y - x*y - x - y]
    cases = parametric_cases(system, [x, y])
    assert any(str(case.condition) == 'Eq(a, -1/2)' and str(case.solutions) == '{(-1, -2/9)}' for case in cases)
    _check(system, [x, y], [a], special=[{a: Rational(-1, 2)}])
    # (at a = 1/2 both roots of 6*a*y + 4*a + y**2 - 3*y - 2 are y = 0, where x*y + 3*y + 2 has none)
    _check([-x*y - 3*y - 2, 2*a*x**2 - x**2 - x*y], [x, y], [a], special=[{a: Rational(1, 2)}])
    _check([2*a*x*y - 2*a*y - x*y - x - y - 3, -3*a*x*y + 2*a + x*y + 3], [x, y], [a],
           special=[{a: Rational(-3, 2)}, {a: Rational(-1, 2)}, {a: Rational(1, 3)}])
