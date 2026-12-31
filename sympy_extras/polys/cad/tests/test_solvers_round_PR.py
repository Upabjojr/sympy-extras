"""Regression tests of the solvers round, task PR: the cases of real
parameters (:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_cases`,
:func:`~sympy_extras.polys.cad.cylindrical.cylindrical_counts`,
:func:`~sympy_extras.solvers.rootclassification.real_solution_classification`).

The expected answers are derived by hand (the quadratic formula, the
discriminant of the cubic, the distance of a line to the centre of a
circle); :func:`_check_cases` compares the cases with the real roots of
the problem specialised at rational values of the parameters, isolated
exactly, as an independent check of the grouping of the cells."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from typing import Optional, Sequence

from sympy_extras.core import Rational, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanTrue, and_, false, true
from sympy_extras.core.numbers import Integer
from sympy_extras.core.relational import Eq, Ne
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.cad.cylindrical import cylindrical_cases, cylindrical_counts
from sympy_extras.polys.cad.indexedroot import IndexedRoot, indexed_root
from sympy_extras.polys.cad.samplepoints import real_roots_of
from sympy_extras.polys.numberfields.qqbar import Algebraic
from sympy_extras.polys.polytools import Poly
from sympy_extras.sets.sets import FiniteSet, PointSet, Reals, Set, finite_set, interval
from sympy_extras.solvers.rootclassification import real_solution_classification

a, b, c, p, q, x, y = (Symbol(name) for name in 'abcpqxy')


def _roots(f: Expr, point: dict[Symbol, Expr]) -> Optional[list[Algebraic]]:
    """The distinct real roots in ``x`` of ``f`` at the rational point,
    ``None`` when it vanishes identically there."""
    specialised = Poly(f.xreplace(point), x)
    if specialised.is_zero:
        return None
    dense: list[Fraction] = []
    for e in specialised.all_coeffs():
        assert isinstance(e, Rational)
        dense.append(Fraction(int(e.p), int(e.q)))
    return real_roots_of(dense) if len(dense) > 1 else []


def _value(e: Expr, point: dict[Symbol, Expr]) -> float:
    return float(e.xreplace(point).evalf(30))


def _truth(condition: Boolean, point: dict[Symbol, Expr]) -> Boolean:
    found = condition.subs(point)
    assert isinstance(found, Boolean)
    return found


def _holding(cases: Sequence[tuple[Boolean, Set]], point: dict[Symbol, Expr]) -> list[Set]:
    found: list[Set] = []
    for condition, solutions in cases:
        value = _truth(condition, point)
        if isinstance(value, BooleanTrue):
            found.append(solutions)
        else:
            assert value is false, (condition, point, value)
    return found


def _check_cases(f: Expr, parameters: Sequence[Symbol], values: Sequence[Expr], radicals: bool = False) -> None:
    """At every point of the grid ``values`` of the parameters, at most
    one case holds, and its solutions are the real roots of ``f``."""
    cases = cylindrical_cases(Eq(f, 0), list(parameters), [x], radicals=radicals)
    for coordinates in product(values, repeat=len(parameters)):
        point = dict(zip(parameters, coordinates))
        holding = _holding(cases, point)
        assert len(holding) <= 1, point
        roots = _roots(f, point)
        if roots is None:
            assert holding == [Reals], point
            continue
        if not roots:
            assert holding == [], point
            continue
        [solutions] = holding
        assert isinstance(solutions, FiniteSet), (point, solutions)
        claimed = sorted(_value(e, point) for e in solutions.elements)
        exact = sorted(float(r) for r in roots)
        assert len(set(round(v, 9) for v in claimed)) == len(exact), (point, claimed, exact)
        for v, w in zip(sorted(set(round(v, 9) for v in claimed)), exact):
            assert abs(v - w) < 1e-8, (point, claimed, exact)


GRID = [Integer(-2), Integer(-1), Rational(-1, 2), Integer(0), Rational(1, 4), Rational(1, 2), Integer(1), Integer(2)]


def test_the_quadratic_formula_covers_its_special_values() -> None:
    # b = 0 and b = c = 0 were cases of their own: the formula holds there (five cases, now three)
    cases = cylindrical_cases(Eq(a*x**2 + b*x + c, 0), [a, b, c], [x])
    discriminant = sqrt(-4*a*c + b**2)
    assert cases == [
        (and_(Ne(a, 0), 4*a*c - b**2 <= 0), finite_set((-b - discriminant)/(2*a), (-b + discriminant)/(2*a))),
        (and_(Eq(a, 0), Ne(b, 0)), finite_set(-c/b)),
        (and_(Eq(a, 0), Eq(b, 0), Eq(c, 0)), Reals)]
    _check_cases(a*x**2 + b*x + c, [a, b, c], GRID[1:-1])


def test_a_value_where_the_formula_fails_stays_a_case() -> None:
    # at a = 0 the quadratic formula divides by zero
    cases = cylindrical_cases(Eq(a*x**2 + x + 1, 0), [a], [x])
    assert (Eq(a, 0), finite_set(-1)) in cases
    _check_cases(a*x**2 + x + 1, [a], GRID + [Rational(1, 4) + Rational(1, 100)])


def test_the_line_and_the_circle() -> None:
    # thirteen cases (a = 0, +-1 and b = +-a, +-1 apart), now one: the distance of the line to the centre
    [(condition, points)] = cylindrical_cases(Eq(x**2 + y**2, 1) & Eq(y, a*x + b), [a, b], [x, y])
    assert condition == (a**2 - b**2 + 1 >= 0)
    # the radicand a**2*b**2 - (a**2 + 1)*(b**2 - 1) is expanded
    assert points.has(sqrt(a**2 - b**2 + 1))
    assert isinstance(points, PointSet) and len(points.points) == 2
    values: list[tuple[Rational, Rational]] = [
        (Integer(0), Integer(0)), (Integer(1), Integer(1)), (Integer(-1), Integer(1)), (Integer(2), Integer(-1)),
        (Integer(0), Integer(1)), (Integer(1), Rational(1, 3)), (Rational(1, 2), Rational(-1, 3))]
    for av, bv in values:
        point: dict[Symbol, Expr] = {a: av, b: bv}
        for solution in points.points:
            sx, sy = (_value(e, point) for e in solution.args if isinstance(e, Expr))
            assert abs(sx**2 + sy**2 - 1) < 1e-12 and abs(sy - float(point[a])*sx - float(point[b])) < 1e-12


def test_points_at_an_isolated_value_are_numbers() -> None:
    # the double root of x**3 + a*x + 1 was IndexedRoot(x**3 - 3*2**(1/3)*x/2 + 1, x, 0) and (..., 1)
    cases = cylindrical_cases(Eq(x**3 + a*x + 1, 0), [a], [x])
    special = -3*2**Rational(1, 3)/2
    assert (Eq(a, special), finite_set(-2**Rational(2, 3), 2**Rational(2, 3)/2)) in cases
    assert [condition for condition, _ in cases] == [a < special, Eq(a, special), a > special]


def test_conditions_with_the_fewest_polynomials() -> None:
    # q between two root functions of p was written for 4*p**3 + 27*q**2 < 0
    cases = cylindrical_cases(Eq(x**3 + p*x + q, 0), [p, q], [x])
    three = [condition for condition, solutions in cases if isinstance(solutions, FiniteSet)
             and len(solutions.elements) == 3]
    assert three == [4*p**3 + 27*q**2 < 0]
    # a**2 != 1 was (a > 1) | (a < -1) | ((a > -1) & (a < 1))
    assert cylindrical_cases(Eq((a**2 - 1)*x, a - 1), [a], [x]) == [
        (and_(Ne(a, -1), Ne(a, 1)), finite_set(1/(a + 1))), (Eq(a, 1), Reals)]
    # a >= 0 was split by the side of b with respect to -sqrt(a) and sqrt(a)
    assert cylindrical_cases(Eq((x**2 - a)*(x - b), 0), [a, b], [x]) == [
        (a < 0, finite_set(b)), (a >= 0, finite_set(-sqrt(a), sqrt(a), b))]
    _check_cases((x**2 - a)*(x - b), [a, b], GRID)


def test_a_boundary_joins_the_closed_set() -> None:
    # at a = 0 the points (-1, 0), (1, 0) were apart from the closed half disc
    cases = cylindrical_cases((x**2 + y**2 <= 1) & (y >= a*x), [a], [x, y])
    assert [condition for condition, _ in cases] == [a <= 0, a > 0]
    # the disc of radius sqrt(a) at a = 0 is a point of the same formula
    [(condition, _)] = cylindrical_cases(x**2 + y**2 <= a, [a], [x, y])
    assert condition == (a >= 0)


def test_counts_of_the_real_solutions() -> None:
    assert cylindrical_counts(Eq(x**3 - 3*x, a), [a], [x]) == [
        ((a > 2) | (a < -2), 1), (Eq(a, -2) | Eq(a, 2), 2), ((a > -2) & (a < 2), 3)]
    # the two parabolas y = x**2 + a and x = y**2 + a meet in 0, 1, 2 or 4 points
    assert real_solution_classification([y - x**2 - a, x - y**2 - a], [x, y]) == [
        (a > Rational(1, 4), 0), (Eq(a, Rational(1, 4)), 1), ((a >= Rational(-3, 4)) & (a < Rational(1, 4)), 2),
        (a < Rational(-3, 4), 4)]
    assert real_solution_classification([x**2 + y**2 - a], [x, y]) == [(a < 0, 0), (Eq(a, 0), 1), (a > 0, None)]
    found = real_solution_classification([x**4 + a*x**2 + b], [x])
    for av, bv in product(GRID, repeat=2):
        point: dict[Symbol, Expr] = {a: av, b: bv}
        [count] = [n for condition, n in found if _truth(condition, point) is true]
        roots = _roots(x**4 + a*x**2 + b, point)
        assert roots is not None and count == len(roots), (point, count)


def test_roots_by_radicals_on_request() -> None:
    # a binomial, a polynomial in x**2 and one in x**3 had IndexedRoot bounds only
    assert cylindrical_cases(Eq(x**3, a), [a], [x]) == [(True, finite_set(indexed_root(a - x**3, x, 0)))]
    assert cylindrical_cases(Eq(x**3, a), [a], [x], radicals=True) == [
        (a <= 0, finite_set(-(-a)**Rational(1, 3))), (a > 0, finite_set(a**Rational(1, 3)))]
    assert cylindrical_cases(Eq(x**4, a), [a], [x], radicals=True) == [
        (a >= 0, finite_set(-a**Rational(1, 4), a**Rational(1, 4)))]
    _check_cases(x**3 - a, [a], GRID, radicals=True)
    _check_cases(x**4 + a, [a], GRID, radicals=True)
    _check_cases(x**4 + a*x**2 + 1, [a], GRID + [Rational(-5, 2), Integer(-3)], radicals=True)
    _check_cases(x**6 + a*x**3 + 1, [a], GRID + [Rational(-5, 2), Integer(3)], radicals=True)
    _check_cases(x**4 - a*x**2 + b, [a, b], GRID, radicals=True)
    for f in [x**3 - a, x**4 + a, x**4 + a*x**2 + 1, x**6 + a*x**3 + 1, x**4 - a*x**2 + b]:
        assert not any(solutions.has(IndexedRoot) for _, solutions in
                       cylindrical_cases(Eq(f, 0), sorted(f.free_symbols - {x}, key=str), [x], radicals=True))


def test_a_root_which_vanishes_on_a_cell_is_zero() -> None:
    # at b = 0 the root 0 of x**4 - a*x**2 + b was IndexedRoot(a*x**2 - x**4, x, 1)
    cases = cylindrical_cases(Eq(x**4 - a*x**2 + b, 0), [a, b], [x])
    assert (and_(Eq(b, 0), a <= 0), finite_set(0)) in cases
    _check_cases(x**4 - a*x**2 + b, [a, b], GRID)


def test_a_bound_inside_a_sector_is_no_section() -> None:
    # at a = 3 the points 1 and 5 of a = 1 and a = 5 are not roots: the run x = 1
    # met the sector 0 < x < 2 only at its sample point 1, and a = 3 joined {1, 5}
    formula = ((Eq(a, 1) | Eq(a, 5)) & Eq((x - a)*(x + a - 6), 0)) | (Eq(a, 3) & (x > 0) & (x < 2))
    assert cylindrical_cases(formula, [a], [x]) == [
        (Eq(a, 1) | Eq(a, 5), finite_set(1, 5)), (Eq(a, 3), interval(0, 2, True, True))]
    # at a = b = 0 the root 0 of a*x**6 - b is no root: every x is a solution
    for radicals in (False, True):
        assert (and_(Eq(a, 0), Eq(b, 0)), Reals) in cylindrical_cases(Eq(a*x**6 - b, 0), [a, b], [x],
                                                                      radicals=radicals)
        _check_cases(a*x**6 - b, [a, b], GRID, radicals=radicals)
