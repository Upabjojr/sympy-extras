"""Regression tests for the bugs found by checking the items SN1-SN14 of
sympy/sympy#32176 (``nonlinsolve`` and its ``substitution``) against
:func:`sympy_extras.assumptions.solve.solve` for systems.

The answers are checked as sets, not by their printed forms: every member
of a family with its integer parameters in a window is substituted into
the equations (numerically, at 20 digits), and the points which the
independent derivation in each test gives are looked for among the
members."""
from __future__ import annotations

import itertools
from typing import Sequence

import pytest

from sympy_extras.core import E, Eq, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.evalf import N
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanTrue, false, true
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import cos, cot, exp, sin, sinh, tan
from sympy_extras.assumptions.solve import _integer_lattice, _integer_solutions, solve
from sympy_extras.sets import Complexes, EmptySet, Integers, Reals
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import Complement, FiniteSet, PointSet, ProductSet, Set, Union, point_set

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
#: a point, or a member of a family, as complex numbers
Point = tuple[complex, ...]


def _number(e: Basic) -> complex:
    """The value of ``e``, a free unknown (standing for itself in a point)
    taken at 5/3."""
    free: dict[Basic, Basic] = {s: Rational(5, 3) for s in e.free_symbols}
    return complex(N(as_expr(e._xreplace_evaluated(free) if free else e), 20))


def _in_base(value: int, base: Set) -> bool:
    found = base.contains(Integer(value))
    assert isinstance(found, BooleanTrue) or found is false, (value, base)
    return found is true


def _members(s: Set, window: range = range(-4, 5)) -> list[Point]:
    """The points of ``s`` with the parameters of its families in the
    window."""
    if s == EmptySet:
        return []
    if isinstance(s, Union):
        return [p for part in s.sets for p in _members(part, window)]
    if isinstance(s, PointSet):
        return [tuple(_number(c) for c in point.args) for point in s.points]
    if isinstance(s, FiniteSet):
        return [(_number(e),) for e in s.elements]
    assert isinstance(s, ImageSet), s
    found: list[Point] = []
    for values in itertools.product(window, repeat=len(s.variables)):
        if not all(_in_base(v, base) for v, base in zip(values, s.base_sets)):
            continue
        image = s.image._xreplace_evaluated({k: Integer(v) for k, v in zip(s.variables, values)})
        coordinates = image.args if isinstance(image, Tuple) else (image,)
        found.append(tuple(_number(c) for c in coordinates))
    return found


def _close(p: Point, q: Point) -> bool:
    return len(p) == len(q) and all(abs(a - b) < 1e-9*(1 + abs(a)) for a, b in zip(p, q))


def _solves(equations: Sequence[Expr], unknowns: Sequence[Symbol], point: Point) -> bool:
    values: dict[Basic, Basic] = {u: _exact(c) for u, c in zip(unknowns, point)}
    for e in equations:
        r = _number(e._xreplace_evaluated(values))
        if not abs(r) < 1e-8:
            return False
    return True


def _exact(c: complex) -> Expr:
    """A float value as an expression of the core (for the residuals)."""
    from sympy_extras.core.numbers import Float
    return as_expr(Float(c.real, 20) + I*Float(c.imag, 20))


def _check(equations: Sequence[Expr], unknowns: Sequence[Symbol], found: Set, expected: Sequence[Point],
           not_expected: Sequence[Point] = ()) -> None:
    members = _members(found)
    for member in members:
        assert _solves(equations, unknowns, member), (member, found)
    for point in expected:
        assert any(_close(point, m) for m in members), (point, found)
    for point in not_expected:
        assert not any(_close(point, m) for m in members), (point, found)


def test_SN1_infinite_coordinates_are_no_solution() -> None:
    # sympy/sympy#32176 SN1: cot(pi*x) is zoo at x = 1 and x = -1; the substitution gave (1, zoo), (-1, zoo)
    assert solve([x**2 - 1, y - cot(pi*x)], [x, y]) == EmptySet
    assert solve([exp(x), y - 1], [x, y]) == EmptySet
    # the families of the other systems of the item: y = +-I, x = log(y) + 2*k*pi*I
    equations = [y**2 + 1, exp(x) - y]
    _check(equations, [x, y], solve(equations, [x, y]),
           [(_number(I*pi/2), 1j), (_number(-I*pi/2), -1j), (_number(5*I*pi/2), 1j), (_number(-3*I*pi/2), 1j)])


def test_SN2_every_candidate_is_tested() -> None:
    # sympy/sympy#32176 SN2: (1, 1) was skipped while (-1, -1) and (1, -1) were removed from the list
    assert solve([x**2 - 1, y**2 - 1, exp(x + y) - exp(2)], [x, y]) == point_set(Tuple(Integer(1), Integer(1)))
    assert solve([x**2 - 1, y**2 - 1, exp(x + y) - exp(-2)], [x, y]) == point_set(Tuple(Integer(-1), Integer(-1)))
    equations = [sinh(x), y**2 - 9, exp(3) + exp(x) - exp(y) - 1]
    _check(equations, [x, y], solve(equations, [x, y]), [(0, 3), (_number(2*pi*I), 3)],
           [(_number(pi*I), 3), (0, -3)])


def test_SN3_equations_in_the_integer_parameters() -> None:
    # sympy/sympy#32176 SN3: x = k*pi of sin(x) = 0 in cos(x/2) = 1 is cos(k*pi/2) = 1, k = 4*m: the equation left
    # in the parameter alone was taken for a nonzero constant, and the answer was EmptySet
    equations = [sin(x), cos(x/2) - 1, y - x]
    found = solve(equations, [x, y])
    _check(equations, [x, y], found, [(0, 0), (_number(4*pi), _number(4*pi)), (_number(-8*pi), _number(-8*pi))],
           [(_number(2*pi), _number(2*pi)), (_number(pi), _number(pi))])
    assert solve([sin(x), exp(y) - 1, x - 1], [x, y]) == EmptySet
    # z = k*pi, x = y or x = -y, x**2 = z or x**2 = -z (NotImplementedError before: x**2 - y**2 was not factored)
    equations = [x**2 - y**2, x*y - z, sin(z)]
    found = solve(equations, [x, y, z])
    r = complex(N(pi, 20))
    expected = [(0, 0, 0), (r**0.5, r**0.5, r), (-r**0.5, -r**0.5, r), (r**0.5, -r**0.5, -r),
                (1j*r**0.5, 1j*r**0.5, -r), ((3*r)**0.5, -(3*r)**0.5, -3*r), (2j*r**0.5, -2j*r**0.5, 4*r)]
    _check(equations, [x, y, z], found, expected, [(1, 1, 1)])
    # more systems of the kind: x = 6*k*pi; x = 2*y in the integers of exp; k = 3*m
    _check([sin(x), cos(x/3) - 1, y - 2], [x, y], solve([sin(x), cos(x/3) - 1, y - 2], [x, y]),
           [(0, 2), (_number(6*pi), 2), (_number(-12*pi), 2)], [(_number(3*pi), 2), (_number(2*pi), 2)])
    equations = [exp(x) - 1, exp(y) - 1, x - 2*y]
    _check(equations, [x, y], solve(equations, [x, y]), [(0, 0), (_number(4*pi*I), _number(2*pi*I))],
           [(_number(2*pi*I), _number(pi*I))])
    equations = [sin(x), sin(y), x - 3*y]
    _check(equations, [x, y], solve(equations, [x, y]), [(0, 0), (_number(3*pi), _number(pi)),
                                                          (_number(-6*pi), _number(-2*pi))])


def test_SN4_branches_checked_for_every_parameter() -> None:
    # sympy/sympy#32176 SN4: x = 2*a*pi*I, y = 2*b*pi*I with x*y = -4*pi**2, a*b = 1; EmptySet before
    found = solve([exp(x) - 1, exp(y) - 1, x*y + 4*pi**2], [x, y])
    assert found == point_set(Tuple(2*pi*I, 2*pi*I), Tuple(-2*pi*I, -2*pi*I))
    # sin(2*k*pi*I) = 0 at k = 0 only (EmptySet before)
    assert solve([exp(x) - 1, sin(x), y - 1], [x, y]) == point_set(Tuple(Integer(0), Integer(1)))
    assert solve([exp(y) - 1, cos(y) - 1, x - 1], [x, y]) == point_set(Tuple(Integer(1), Integer(0)))
    equations = [sin(x), tan(x/2), y - 1]
    _check(equations, [x, y], solve(equations, [x, y]), [(0, 1), (_number(2*pi), 1)], [(_number(pi), 1)])
    equations = [sin(x), sin(y), y - x]
    _check(equations, [x, y], solve(equations, [x, y]), [(0, 0), (_number(pi), _number(pi))],
           [(0, _number(pi)), (_number(2*pi), _number(3*pi))])


def test_SN7_a_slope_in_the_integer_parameter() -> None:
    # sympy/sympy#32176 SN7: y*(2*n*pi - 2*pi) = 0 holds for every y at n = 1
    equations = [sin(x), x*y - 2*pi*y]
    found = solve(equations, [x, y])
    assert isinstance(found, Union) and point_set(Tuple(2*pi, y)) in found.sets
    _check(equations, [x, y], found, [(0, 0), (_number(pi), 0), (_number(-3*pi), 0)])
    # x = 2*n*pi*I, y = 1/n: n = 0 excluded, where x*y = 0
    equations = [exp(x) - 1, x*y - 2*pi*I]
    found = solve(equations, [x, y])
    _check(equations, [x, y], found, [(_number(2*pi*I), 1), (_number(-4*pi*I), -0.5)])
    # a slope with an integer parameter which vanishes nowhere on the family: (2*n - 1)*pi
    equations = [sin(x), y*(x - pi) - 1]
    _check(equations, [x, y], solve(equations, [x, y]), [(0, _number(-1/pi)), (_number(3*pi), _number(1/(2*pi)))])


def test_SN8_systems_of_constants() -> None:
    # sympy/sympy#32176 SN8: an identity, or a statement which is False, raised NotImplementedError
    assert solve([true], [x, y]) == ProductSet(Complexes, Complexes)
    assert solve([Integer(0)], [x, y]) == ProductSet(Complexes, Complexes)
    assert solve([Eq(x, x)], [x, y]) == ProductSet(Complexes, Complexes)
    assert solve([false], [x, y]) == EmptySet
    assert solve([Integer(1)], [x, y]) == EmptySet
    assert solve([x - 1, false], [x, y]) == EmptySet
    assert solve([exp(x) - 1, Eq(Integer(1), Integer(2))], [x, y]) == EmptySet
    assert solve([true], [x, y], domain=Reals) == ProductSet(Reals, Reals)


def test_SN9_SN10_families_without_free_dummies() -> None:
    # sympy/sympy#32176 SN9, SN10: the families bind every parameter they use, and fix the solved unknowns
    for equations in ([sin(x) - y, cos(x) - y], [x + y - 1, exp(x) + exp(y) - E - 1]):
        found = solve(equations, [x, y])
        assert not found.free_symbols, found
    equations = [x + y - 1, exp(x) + exp(y) - E - 1]
    _check(equations, [x, y], solve(equations, [x, y]), [(0, 1), (1, 0), (_number(2*pi*I), _number(1 - 2*pi*I))])


def test_integer_lattice() -> None:
    # the integers among slope*k + offset (sympy/sympy#32176 SN3, SN4)
    assert _integer_lattice(Integer(2), Integer(0)) == [(2, 0)]
    assert _integer_lattice(Integer(2), -Rational(1, 2)) == []
    assert _integer_lattice(I, Integer(0)) == [(0, 0)]
    assert _integer_lattice(2*pi, pi) == []
    assert _integer_lattice(Rational(2, 3), Rational(1, 3)) == [(2, 1)]
    assert _integer_lattice(Integer(0), Integer(5)) == [(0, 5)]
    assert _integer_lattice(Integer(0), sqrt(Integer(2))) is None


def test_integer_solutions() -> None:
    n, m = Dummy('n'), Dummy('m')
    found = _integer_solutions([cos(pi*n) - 1], {n: Integers})
    assert found is not None and len(found) == 1
    rule, fresh = found[0]
    [j] = list(fresh)
    assert rule[n] == 2*j
    found = _integer_solutions([-4*pi**2*n*m + 4*pi**2], {n: Integers, m: Integers})
    assert found is not None
    assert sorted((int(N(r[n])), int(N(r[m]))) for r, _ in found) == [(-1, -1), (1, 1)]
    # the base set of the parameter: n = 0 is not in it
    assert _integer_solutions([exp(2*pi*n) - 1], {n: Complement(Integers, FiniteSet(Integer(0)))}) == []
    assert _integer_solutions([n**2 - 2], {n: Integers}) == []


@pytest.mark.parametrize('equations', [[x*y - 1, x**2 + y**2 - z]])
def test_SN14_returns(equations: list[Expr]) -> None:
    # sympy/sympy#32176 SN14: four branches with z free, y**4 - z*y**2 + 1 = 0, x = 1/y
    found = solve(equations, [x, y, z])
    assert isinstance(found, PointSet) and len(found.points) == 4
    for value in (Integer(3), Rational(1, 3), 2 + 3*I):
        for point in found.points:
            at: dict[Basic, Basic] = {z: value}
            values: dict[Basic, Basic] = {u: as_expr(c._xreplace_evaluated(at)) for u, c in zip([x, y, z], point.args)}
            for e in equations:
                assert abs(_number(e._xreplace_evaluated(values))) < 1e-12
