"""Systems of Diophantine equations and inequalities (task DD).

Every answer is compared with a brute-force enumeration of the integer
points of a box: the points of the families in the box are exactly the
solutions there (the families are enumerated over a range of their
parameters wide enough for the box), and every point of a family is a
solution (substituted exactly)."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from typing import Sequence, Union as TUnion

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Pow, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, to_boolean
from sympy_extras.core.numbers import Rational
from sympy_extras.sets import Integers, Naturals, Naturals0
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import EmptySetClass, PointSet, ProductSet, Set, Union
from sympy_extras.solvers.diophantine import diophantine
from sympy_extras.polys.polytools import Poly
from sympy_extras.solvers.diophantine_systems import (IntegerFamily, Statement, _split_statement, diophantine_system,
    integer_points, integer_solution_set, linear_system_cases, solve_unsupported_equation)
from sympy.testing.pytest import raises

x, y, z, w = [Symbol(name) for name in 'xyzw']
a, b, c = [Symbol(name) for name in 'abc']
Point = tuple[int, ...]


def _value(e: Expr, point: dict[Basic, Basic]) -> Fraction:
    v = expand(as_expr(e._xreplace_evaluated(point)))
    assert isinstance(v, Rational), (e, point, v)
    return v.as_fraction()


def _holds(op: str, v: Fraction) -> bool:
    return {'==': v == 0, '!=': v != 0, '<': v < 0, '<=': v <= 0, '>': v > 0, '>=': v >= 0}[op]


def _satisfies(statements: Sequence[Statement], unknowns: Sequence[Symbol], point: Sequence[int],
               bounds: Sequence[tuple[Expr, str]] = ()) -> bool:
    rule: dict[Basic, Basic] = {u: Integer(v) for u, v in zip(unknowns, point)}
    relations = [r for s in statements for r in _split_statement(s)] + list(bounds)
    return all(_holds(op, _value(e, rule)) for e, op in relations)


def _brute(statements: Sequence[Statement], unknowns: Sequence[Symbol], R: int,
           bounds: Sequence[tuple[Expr, str]] = ()) -> set[Point]:
    """The integer points of the box ``[-R, R]**n`` which satisfy the
    statements, by exact evaluation of the polynomials (with rational
    coefficients) of the relations."""
    relations = [r for s in statements for r in _split_statement(s)] + list(bounds)
    compiled: list[tuple[list[tuple[tuple[int, ...], Fraction]], str]] = []
    for e, op in relations:
        terms = [(tuple(m), _fraction(k)) for m, k in Poly(e, *unknowns).terms()]
        compiled.append((terms, op))
    found: set[Point] = set()
    for p in product(range(-R, R + 1), repeat=len(unknowns)):
        if all(_holds(op, sum((k*_monomial(p, m) for m, k in terms), Fraction(0))) for terms, op in compiled):
            found.add(p)
    return found


def _fraction(e: Expr) -> Fraction:
    assert isinstance(e, Rational), e
    return e.as_fraction()


def _monomial(point: Sequence[int], exponents: Sequence[int]) -> int:
    v = 1
    for x_, e in zip(point, exponents):
        v *= x_**e
    return v


def _integer(e: Expr) -> int:
    """The integer value of ``e``: the negative powers of the quadratic
    units of the Pell families are their conjugates over their norms (as
    in test_diophantine.py)."""
    v = expand(e)
    replacements: dict[Basic, Basic] = {}
    for p in v.atoms(Pow):
        if isinstance(p, Pow) and isinstance(p.exp, Integer) and p.exp.p < 0 and p.base.has(Pow):
            roots = [r for r in p.base.atoms(Pow) if isinstance(r, Pow) and r.exp == Rational(1, 2)]
            conjugates: dict[Basic, Basic] = {r: -r for r in roots}
            conjugate = as_expr(p.base.subs(conjugates))
            norm = expand(p.base*conjugate)
            replacements[p] = (conjugate/norm)**(-p.exp.p)
    if replacements:
        v = expand(as_expr(v.subs(replacements)))
    assert isinstance(v, Integer), e
    return v.p


def _family_points(family: IntegerFamily, T: int) -> set[Point]:
    """The points of a family at the parameters in ``[-T, T]`` (``[0, T]``
    for the nonnegative ones)."""
    ranges = [range(0, T + 1) if p.is_nonnegative is True else range(-T, T + 1) for p in family.parameters]
    return {tuple(_integer(v) for v in family.at(values)) for values in product(*ranges)}


def _check(statements: Sequence[Statement], unknowns: Sequence[Symbol], R: int, T: int) -> list[IntegerFamily]:
    """The families of the system against the solutions in the box
    ``[-R, R]**n``; every family exact."""
    families = diophantine_system(statements, unknowns)
    assert all(f.exact for f in families), families
    covered: set[Point] = set()
    for f in families:
        points = _family_points(f, T)
        for p in points:
            assert _satisfies(statements, unknowns, p), (f, p)
        covered |= points
    expected = _brute(statements, unknowns, R)
    assert {p for p in covered if max(abs(v) for v in p) <= R} == expected, (statements, families)
    return families


# ---------------------------------------------------------------------------
# systems of equations

def test_systems_with_finitely_many_solutions() -> None:
    # (no solver took systems of nonlinear Diophantine equations)
    families = _check([x*y*z - 6, x + y + z - 6], [x, y, z], 7, 0)
    assert len(families) == 6
    # (x + 4)*(y + 4) = 8 after the linear equation is substituted
    assert len(_check([x**2 + y**2 - z**2, x + y - z + 4], [x, y, z], 14, 0)) == 8
    # the real solutions are a circle: bounded
    assert len(_check([x*y + y*z + z*x - 1, x + y + z - 2], [x, y, z], 6, 0)) == 3
    # a Pell equation cut by a line: finitely many
    assert _check([x - 2*y - 1, x**2 - 5*y**2 - 1], [x, y], 10, 0) == \
        [IntegerFamily((Integer(1), Integer(0))), IntegerFamily((Integer(9), Integer(4)))]
    # no solution: (x + 1)**2 - y**2 = 4 gives x = 1, -3 and y = 0, then z is not an integer
    assert diophantine_system([x**2 + 2*x - y**2 - 3, x + y - 2*z], [x, y, z]) == []
    _check([x**3 + y**3 - z**3 - 1, x - y], [x, y, z], 6, 0)
    _check([x**2 + y**2 - 5, x**2 - y**2 - 3], [x, y], 4, 0)
    _check([x*y - 2, x**2 - y**2 - 3], [x, y], 4, 0)


def test_systems_with_families() -> None:
    # (z = x*y = x + y - 1: (x - 1)*(y - 1) = 0, two lines)
    families = _check([x*y - z, x + y - z - 1], [x, y, z], 6, 8)
    assert len(families) == 2 and all(len(f.parameters) == 1 for f in families)
    # a linear family substituted in a quadratic equation in its parameters
    _check([x + y - 2*z, x*y - z**2], [x, y, z], 6, 8)
    _check([x - y - 1, x*z - y*z - z], [x, y, z], 5, 7)
    # an equation which factors, next to another one
    _check([(x - y)*(x + y - 2), x + 2*y - z], [x, y, z], 6, 8)


def test_the_parameters_are_named_apart_from_the_unknowns() -> None:
    t0, t = Symbol('t0'), Symbol('t')
    families = diophantine_system([t0 - 2*t - 1], [t0, t])
    assert len(families) == 1 and {p.name for p in families[0].parameters}.isdisjoint({'t0', 't'})


# ---------------------------------------------------------------------------
# inequalities and bounded problems

def test_integer_points_of_bounded_sets() -> None:
    # the bound of each coordinate comes from the exact projection of the set
    found = integer_points([x**2 + y**2 + z**2 <= 10], [x, y, z])
    assert set((_integer(p[0]), _integer(p[1]), _integer(p[2])) for p in found) == \
        _brute([x**2 + y**2 + z**2 - 10 <= 0], [x, y, z], 4)
    assert len(found) == 147
    assert integer_points([x**2 + 3*y**2 <= 13, x*y >= 2], [x, y]) == \
        [(Integer(-3), Integer(-1)), (Integer(-2), Integer(-1)), (Integer(-1), Integer(-2)), (Integer(1), Integer(2)),
         (Integer(2), Integer(1)), (Integer(3), Integer(1))]
    # an ellipsoid with cross terms, and a quartic surface
    statements: list[Statement] = [x**2 + x*y + y**2 + z**2 + x*z <= 7]
    assert {tuple(_integer(v) for v in p) for p in integer_points(statements, [x, y, z])} == \
        _brute(statements, [x, y, z], 5)
    statements = [Eq(x**4 + y**4 + z**4 + x*y*z, 100)]
    assert {tuple(_integer(v) for v in p) for p in integer_points(statements, [x, y, z])} == \
        _brute(statements, [x, y, z], 4)
    # no real point, no integer point; a point only
    assert integer_points([x**2 + y**2 < 0], [x, y]) == []
    assert integer_points([x**2 + y**2 < 1], [x, y]) == [(Integer(0), Integer(0))]
    assert integer_points([x**2 + y**2 < Rational(1, 2), x + y > -1], [x, y]) == [(Integer(0), Integer(0))]


def test_an_unbounded_set_is_refused() -> None:
    raises(ValueError, lambda: integer_points([x**2 - 2*y**2 < 1], [x, y]))
    raises(ValueError, lambda: integer_points([x > y], [x, y]))


def test_inequalities_beside_equations() -> None:
    _check([x*y - 6, x + y > 0], [x, y], 7, 0)
    _check([x**2 - 2*y**2 - 1, x > 0, y > 0, x < 100], [x, y], 100, 0)
    _check([x**2 + y**2 - 25, x - y > 0], [x, y], 6, 0)
    _check([x + y + z - 10, x > 0, y > 0, z > 0], [x, y, z], 11, 0)
    _check([x*y*z - 12, x >= y, y >= z, z > 0], [x, y, z], 13, 0)


def test_a_half_line_of_the_parameter() -> None:
    # x = 3*y + 1 > 0: y >= 0, the image of the nonnegative integers
    families = _check([x - 3*y - 1, x > 0], [x, y], 12, 12)
    assert len(families) == 1 and families[0].parameters[0].is_nonnegative is True
    families = _check([x + y + z - 6, x - y - 2, x > 0], [x, y, z], 10, 12)
    assert len(families) == 1
    _check([x - 3*y - 1, x < 5, x > -20], [x, y], 20, 0)


def test_unresolved_inequalities_are_kept() -> None:
    # the families of a Pell equation are not substituted in an inequality: they are not exact
    families = diophantine_system([x**2 - 2*y**2 - 1, x > 0], [x, y])
    assert families and not any(f.exact for f in families)
    found = integer_solution_set([x**2 - 2*y**2 - 1, x > 0], [x, y])
    assert isinstance(found, ConditionSet) and found.condition == (x > 0)
    # two parameters on an unbounded set: the inequality stays
    families = diophantine_system([x + y + z, x > y], [x, y, z])
    assert len(families) == 1 and not families[0].exact


# ---------------------------------------------------------------------------
# flags and errors

def test_the_sign_flags_are_constraints() -> None:
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    families = diophantine_system([p*q - 6], [p, q])
    assert {tuple(_integer(v) for v in f.values) for f in families} == {(1, 6), (2, 3), (3, 2), (6, 1)}
    n = Symbol('n', nonpositive=True)
    families = diophantine_system([n + x - 2, x - 3 <= 0], [n, x])
    assert {tuple(_integer(v) for v in f.values) for f in families} == {(-1, 3), (0, 2)}


def test_wrong_input() -> None:
    e = Symbol('e', even=True)
    raises(ValueError, lambda: diophantine_system([e + x - 3], [e, x]))
    raises(TypeError, lambda: diophantine_system([x**Rational(1, 2) - y], [x, y]))
    raises(TypeError, lambda: diophantine_system([a*x + y], [x, y]))
    # x**3 + y**3 + z**3 = 33: no method
    raises(NotImplementedError, lambda: diophantine_system([x**3 + y**3 + z**3 - 33], [x, y, z]))


# ---------------------------------------------------------------------------
# parameters

def _cases_at(cases: list[tuple[Boolean, list[IntegerFamily]]], unknowns: Sequence[Symbol],
              values: dict[Basic, Basic], T: int) -> set[Point]:
    """The integer points the cases give at numerical values of the
    parameters."""
    found: set[Point] = set()
    for condition, families in cases:
        holds = to_boolean(condition._xreplace_evaluated(values))
        assert isinstance(holds, (BooleanTrue, BooleanFalse)), (condition, values)
        if isinstance(holds, BooleanFalse):
            continue
        for f in families:
            ranges = [range(-T, T + 1) for _ in f.parameters]
            for at in product(*ranges):
                rule: dict[Basic, Basic] = {**values, **{p: Integer(v) for p, v in zip(f.parameters, at)}}
                point = [expand(as_expr(v._xreplace_evaluated(rule))) for v in f.values]
                if all(isinstance(v, Integer) for v in point):
                    found.add(tuple(_integer(v) for v in point))
                else:
                    # (only a family which is not exact has values which are not integers)
                    assert not f.exact, (f, values)
    return found


def test_linear_equations_with_a_symbolic_right_hand_side() -> None:
    # (gcd(6, 10) = 2 divides c: solve left it as the real solutions under integrality)
    cases = linear_system_cases([Eq(6*x + 10*y, c)], [x, y])
    for v in range(-6, 7):
        statements: list[Statement] = [6*x + 10*y - v]
        assert {p for p in _cases_at(cases, [x, y], {c: Integer(v)}, 30) if max(map(abs, p)) <= 6} == \
            _brute(statements, [x, y], 6), v
    cases = linear_system_cases([x + y - a, x - y - b, x + 2*y + 3*z - c], [x, y, z])
    for va, vb, vc in product(range(-2, 3), repeat=3):
        statements = [x + y - va, x - y - vb, x + 2*y + 3*z - vc]
        assert {p for p in _cases_at(cases, [x, y, z], {a: Integer(va), b: Integer(vb), c: Integer(vc)}, 8)
                if max(map(abs, p)) <= 4} == _brute(statements, [x, y, z], 4)
    # a rational value of the parameter: no integer solution
    assert _cases_at(linear_system_cases([2*x + 4*y - c], [x, y]), [x, y], {c: Rational(1, 2)}, 5) == set()


def test_linear_equation_with_symbolic_coefficients() -> None:
    cases = linear_system_cases([a*x + b*y - c], [x, y])
    for va, vb, vc in product(range(-2, 3), range(-2, 3), range(-3, 4)):
        statements: list[Statement] = [va*x + vb*y - vc]
        found = _cases_at(cases, [x, y], {a: Integer(va), b: Integer(vb), c: Integer(vc)}, 12)
        assert {p for p in found if max(map(abs, p)) <= 3} == _brute(statements, [x, y], 3), (va, vb, vc)
    # a unit coefficient: exact only for parameters known to be integers (the family claimed integer points
    # at a = 1/2 before)
    cases = linear_system_cases([(a + 1)*x + y - c], [x, y])
    assert [f.exact for _, fs in cases for f in fs] == [False]
    values: list[tuple[Rational, Rational]] = [(Rational(1, 2), Integer(1)), (Integer(2), Integer(-1)),
                                               (Rational(-1, 3), Rational(2, 3))]
    for qa, qc in values:
        statements = [(qa + 1)*x + y - qc]
        found = _cases_at(cases, [x, y], {a: qa, c: qc}, 12)
        assert {p for p in found if max(map(abs, p)) <= 4} == _brute(statements, [x, y], 4), (qa, qc)
    cases = linear_system_cases([(a + 1)*x + y - c], [x, y], [a, c])
    assert [f.exact for _, fs in cases for f in fs] == [True]
    for va, vc in product(range(-2, 3), repeat=2):
        found = _cases_at(cases, [x, y], {a: Integer(va), c: Integer(vc)}, 12)
        assert {p for p in found if max(map(abs, p)) <= 3} == _brute([(va + 1)*x + y - vc], [x, y], 3)


def test_linear_equations_with_rational_coefficients() -> None:
    # (TypeError before: symbolic coefficients were taken in one equation only)
    cases = linear_system_cases([x/2 + y/3 - c, x - z], [x, y, z])
    for vc in [Integer(1), Integer(-2), Rational(1, 6), Rational(1, 4)]:
        found = _cases_at(cases, [x, y, z], {c: vc}, 20)
        assert {p for p in found if max(map(abs, p)) <= 6} == _brute([x/2 + y/3 - vc, x - z], [x, y, z], 6), vc


# ---------------------------------------------------------------------------
# solve over the integers and the naturals

def _set_points(found: Set, unknowns: Sequence[Symbol], T: int) -> set[Point]:
    """The points of a solution set at parameters in ``[-T, T]``."""
    if isinstance(found, EmptySetClass):
        return set()
    if isinstance(found, Union):
        return set().union(*[_set_points(s, unknowns, T) for s in found.args if isinstance(s, Set)])
    if isinstance(found, PointSet):
        return {tuple(_integer(as_expr(v)) for v in p.args) for p in found.points}
    if isinstance(found, ImageSet):
        variables = found.variables
        ranges = [range(0, T + 1) if base == Naturals0 else range(-T, T + 1) for base in found.base_sets]
        image = found.image
        assert isinstance(image, Tuple)
        points: set[Point] = set()
        for at in product(*ranges):
            rule: dict[Basic, Basic] = {v: Integer(k) for v, k in zip(variables, at)}
            points.add(tuple(_integer(expand(as_expr(e._xreplace_evaluated(rule)))) for e in image.args))
        return points
    if isinstance(found, ProductSet):
        return set(product(range(-T, T + 1), repeat=len(found.sets)))
    assert isinstance(found, ConditionSet), found
    kept: set[Point] = set()
    for p in _set_points(found.base_set, unknowns, T):
        rule = {u: Integer(v) for u, v in zip(found.symbols, p)}
        holds = to_boolean(found.condition._xreplace_evaluated(rule))
        assert isinstance(holds, (BooleanTrue, BooleanFalse)), (found, p)
        if isinstance(holds, BooleanTrue):
            kept.add(p)
    return kept


def _check_solve(statements: list[TUnion[Expr, Boolean]], unknowns: list[Symbol], domain: Set, R: int, T: int
                 ) -> Set:
    found = solve(statements, unknowns, domain=domain)
    low = 1 if domain == Naturals else 0
    bounds = [] if domain == Integers else [(u - low, '>=') for u in unknowns]
    expected = _brute(statements, unknowns, R, bounds)
    points = _set_points(found, unknowns, T)
    for p in points:
        assert _satisfies(statements, unknowns, p, bounds), (found, p)
    assert {p for p in points if max(map(abs, p)) <= R} == expected, found
    return found


def test_solve_dispatches_the_diophantine_equations() -> None:
    # (these were ConditionSets of the real solutions under integrality, or NotImplementedError)
    assert isinstance(_check_solve([x**2 + y**2 - 25], [x, y], Naturals, 6, 0), PointSet)
    _check_solve([x*y - 6], [x, y], Naturals, 7, 0)
    _check_solve([x*y*z - 6], [x, y, z], Integers, 7, 0)
    _check_solve([x*y*z - 6], [x, y, z], Naturals, 7, 0)
    _check_solve([x**3 - 2*y**3 - 1], [x, y], Integers, 6, 0)
    _check_solve([x**2 + x*y + y**2 + z**2 - 10], [x, y, z], Integers, 5, 0)
    _check_solve([x + y + z - 5], [x, y, z], Naturals, 6, 0)
    _check_solve([x**2 + y**2 - z**2, x + y + z - 12], [x, y, z], Naturals, 12, 0)
    # the Pell equation: the powers of the fundamental unit
    found = solve([x**2 - 2*y**2 - 1], [x, y], domain=Integers)
    assert isinstance(found, Union) and all(isinstance(s, ImageSet) for s in found.args)
    points = _set_points(found, [x, y], 6)
    assert all(u*u - 2*v*v == 1 for u, v in points)
    assert {(u, v) for u, v in points if abs(u) <= 99} == \
        {(u, v) for u in range(-99, 100) for v in range(-70, 71) if u*u - 2*v*v == 1}


def test_solve_bounded_inequalities() -> None:
    found = _check_solve([x**2 + y**2 + z**2 <= 10], [x, y, z], Integers, 4, 0)
    assert isinstance(found, PointSet) and len(found.points) == 147
    _check_solve([x + y < 4], [x, y], Naturals, 5, 0)
    _check_solve([x**2 + 3*y**2 <= 13, x*y >= 2], [x, y], Integers, 5, 0)


def test_solve_with_parameters() -> None:
    found = solve([2*x + 4*y - c], [x, y], domain=Integers)
    assert isinstance(found, ConditionSet)
    for v in range(-5, 6):
        at = found.subs(c, Integer(v))
        assert isinstance(at, Set)
        assert {p for p in _set_points(at, [x, y], 12) if max(map(abs, p)) <= 5} == \
            _brute([2*x + 4*y - v], [x, y], 5), v


def test_solve_keeps_the_other_paths() -> None:
    # linear equations alone: the Hermite normal form of _integer_linear_system, as before
    found = solve([3*x + 5*y - 7], [x, y], domain=Integers)
    assert isinstance(found, ImageSet)
    # inequalities alone on an unbounded set: the cylindrical description
    found = solve([x > y], [x, y], domain=Integers)
    assert isinstance(found, ConditionSet) and isinstance(found.base_set, ProductSet)


# ---------------------------------------------------------------------------
# the equations diophantine had no solver for

def test_diophantine_reaches_the_reduction() -> None:
    # (NotImplementedError: no type for x*y*z = 6, an inhomogeneous general quadratic, a quartic)
    X, Y, Z = [Symbol(name, integer=True) for name in 'XYZ']
    found = diophantine(X*Y*Z - 6)
    assert {tuple(_integer(v) for v in s) for s in found} == _brute([x*y*z - 6], [x, y, z], 7)
    found = diophantine(X**2 + X*Y + Y**2 + Z**2 - 10)
    assert {tuple(_integer(v) for v in s) for s in found} == _brute([x**2 + x*y + y**2 + z**2 - 10], [x, y, z], 5)
    found = diophantine(X**4 + Y**4 + Z**4 + X*Y*Z - 100)
    assert {tuple(_integer(v) for v in s) for s in found} == \
        _brute([x**4 + y**4 + z**4 + x*y*z - 100], [x, y, z], 4)
    assert solve_unsupported_equation(x**3 + y**3 + z**3 - 33, [x, y, z]) is None
    raises(NotImplementedError, lambda: diophantine(X**3 + Y**3 + Z**3 - 33))


def test_products_equal_to_a_constant() -> None:
    # x, x + y and y - z divide 4: |x| <= 4, |y| <= 8, |z| <= 12
    statements: list[Statement] = [x*(x + y)*(y - z) - 4]
    families = diophantine_system(statements, [x, y, z])
    assert all(f.is_point for f in families)
    assert {tuple(_integer(v) for v in f.values) for f in families} == _brute(statements, [x, y, z], 12)
    # a square factor: x**2*y = 12
    statements = [x**2*y - 12]
    families = diophantine_system(statements, [x, y])
    assert {tuple(_integer(v) for v in f.values) for f in families} == _brute(statements, [x, y], 12)
    _check([x*y*w - 2, x + y + w - 4], [x, y, w], 6, 0)
    # an odd constant against an even content: no solution
    assert diophantine_system([2*x*y - 3], [x, y]) == []


def test_equation_true_without_unknowns() -> None:
    # 0 = 0, left when every unknown is known, was taken for a false equation
    u = Symbol('u', integer=True)
    assert [f.values for f in diophantine_system([u - 1, u**2 - 1], [u])] == [(Integer(1),)]
    assert [f.values for f in diophantine_system([u**2 - 1, u**3 - u], [u])] == [(Integer(-1),), (Integer(1),)]
    assert diophantine_system([u - 1, u**2 - 2], [u]) == []
