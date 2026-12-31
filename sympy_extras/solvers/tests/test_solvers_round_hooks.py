"""The solvers round reached through the front ends: the hooks added at the
merge (task IN in ``solve``, task DQ in the Diophantine systems, task TE in
``solveset`` over the complex numbers)."""
import itertools

from sympy_extras.core import Integer, Symbol, Tuple, pi
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import Max, cos, exp, floor, sin
from sympy_extras.assumptions.solve import solve
from sympy_extras.sets import Complexes, Integers, Reals
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import FiniteSet, Set, Union, finite_set
from sympy_extras.solvers.diophantine_systems import diophantine_system
from sympy_extras.solvers.solveset import solveset

x, y = Symbol("x"), Symbol("y")


def test_relations_the_usual_methods_leave_unsolved() -> None:
    # task IN: floor and Max relations were ConditionSets
    assert str(solve(floor(x) > x/2, x, domain=Reals)) == 'Interval(1, oo)'
    assert str(solve(Max(x, 1/x) > 2, x, domain=Reals)) == 'Union(Interval.open(0, 1/2), Interval.open(2, oo))'


def test_integer_points_are_listed() -> None:
    # task IN: bounded sets of integers listed; several unknowns over the integers through the tightened relations
    assert solve(x**2 < 10, x, domain=Integers) == FiniteSet(*[Integer(k) for k in range(-3, 4)])
    points = {(Integer(1), Integer(1)), (Integer(1), Integer(2)), (Integer(1), Integer(3)), (Integer(2), Integer(1)),
              (Integer(3), Integer(1))}
    assert solve([x > 0, y > 0, x*y < 4], [x, y], domain=Integers) == finite_set(*[Tuple(*p) for p in points])


def test_a_system_with_a_general_pythagorean_equation() -> None:
    # task DQ: the quadratics in three unknowns are solved completely, so the systems use them (the general
    # Pythagorean equation made the reduction give up)
    a, b, c = Symbol('a', integer=True), Symbol('b', integer=True), Symbol('c', integer=True)
    families = diophantine_system([a**2 + b**2 - c**2, a + b - 7], [a, b, c])
    assert families is not None
    got: set[tuple[int, ...]] = set()
    for family in families:
        for values in itertools.product(range(-6, 7), repeat=len(family.parameters)):
            rule = dict(zip(family.parameters, [Integer(v) for v in values]))
            point = []
            for v in family.values:
                number = numeric_value(v.subs(rule) if rule else v, 400)
                assert number is not None
                point.append(round(complex(number).real))
            got.add(tuple(point))
    brute = {(p, 7 - p, r) for p in range(-60, 61) for r in range(-120, 121) if p*p + (7 - p)**2 == r*r}
    assert {p for p in got if abs(p[0]) <= 60} == brute
    assert all(p*p + q*q == r*r and p + q == 7 for p, q, r in got)


def _members(found: Set, n: range) -> list[Expr]:
    parts = found.args if isinstance(found, Union) else (found,)
    values: list[Expr] = []
    for part in parts:
        assert isinstance(part, ImageSet) and isinstance(part.image, Expr) and len(part.variables) == 1
        image = part.image
        values.extend(as_expr(image.subs(part.variables[0], Integer(k))) for k in n)
    return values


def test_complex_trigonometric_and_lambert_equations() -> None:
    # task TE (and SY): over the complex numbers, every member a root, pi/4 and -3*pi/4 among them
    roots = solveset(sin(x) - cos(x), x, Complexes)
    members = _members(roots, range(-2, 3))
    for value in members:
        number = numeric_value(sin(value) - cos(value), 100)
        assert number is not None and abs(complex(number)) < 1e-20
    found = [complex(v) for v in (numeric_value(m, 60) for m in members) if v is not None]
    assert any(abs(v - complex(numeric_value(pi/4, 60) or 0)) < 1e-12 for v in found)
    assert any(abs(v + complex(numeric_value(3*pi/4, 60) or 0)) < 1e-12 for v in found)
    lambert = solveset(exp(x) - x - 2, x, Complexes)
    for value in _members(lambert, range(-2, 3)):
        number = numeric_value(exp(value) - value - 2, 100)
        assert number is not None and abs(complex(number)) < 1e-20
