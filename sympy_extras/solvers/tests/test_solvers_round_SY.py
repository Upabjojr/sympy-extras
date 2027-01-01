"""Regression tests of the solvers round, task SY (the ``solve`` front end
and systems): equations with radicals of several bases over the complex
numbers, systems with radicals, the form of the answers of systems, the
mixed systems over the complex numbers.

Every answer is checked independently of the solver's own checks: each
solution by its residual at 50 digits (mpmath, principal branches), and
the completeness of a finite answer by a numerical root finding from a
grid of starting points in the complex plane (every root found is in the
answer)."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras.core import I, Rational, Symbol, sqrt
from sympy_extras.core._precision import working_digits
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.functions import exp, log, sin, cos, sinh, tan
from sympy_extras.sets.fancysets import Complexes, ImageSet
from sympy_extras.sets.sets import EmptySet, FiniteSet, Reals, Set, Union, finite_elements, point_set
from sympy_extras.solvers.solvers import contained_family, solve_equation, solve_system
from sympy_extras.solvers.solveset import solveset
from sympy_extras.assumptions.solve import solve

x = Symbol('x')
y = Symbol('y')

MpFunction = Callable[[mpmath.mpc], mpmath.mpc]


def _value(e: Expr) -> complex:
    found = numeric_value(e, 200)
    assert found is not None, e
    return complex(found)


def _residual_vanishes(f: MpFunction, v: Expr) -> bool:
    with working_digits(60):
        point = numeric_value(v, 220)
        assert point is not None
        return bool(abs(f(mpmath.mpc(point))) < mpmath.mpf(10)**-40)


def _grid_roots(f: MpFunction, radius: int = 12) -> list[complex]:
    """The roots of ``f`` found by the secant method from a grid of
    starting points (the residual below ``1e-25`` at 40 digits)."""
    found: list[complex] = []
    with working_digits(40):
        for re in range(-radius, radius + 1, 3):
            for im in range(-radius, radius + 1, 3):
                try:
                    z = mpmath.findroot(f, mpmath.mpc(re + 0.5, im + 0.25), tol=mpmath.mpf(10)**-35, maxsteps=200)
                except (ValueError, ZeroDivisionError):
                    continue
                if abs(f(z)) < mpmath.mpf(10)**-25 and not any(abs(complex(z) - w) < 1e-8 for w in found):
                    found.append(complex(z))
    return found


def _complete(f: MpFunction, solutions: Sequence[Expr]) -> bool:
    """Every root found numerically is one of the ``solutions``, and each
    of these is a root."""
    values = [_value(v) for v in solutions]
    return all(_residual_vanishes(f, v) for v in solutions) \
        and all(any(abs(z - w) < 1e-8*max(1.0, abs(w)) for w in values) for z in _grid_roots(f))


def test_radicals_of_several_bases() -> None:
    # solve_equation gave None (unrad of one base only) and solve a ConditionSet of the equation for all of
    # these; the expected answers are by hand (squaring, then the principal branches at each candidate)
    s = mpmath.sqrt
    cases: list[tuple[Expr, MpFunction, list[Expr]]] = [
        (sqrt(2*x + 3) - sqrt(x + 1) - 1, lambda z: s(2*z + 3) - s(z + 1) - 1, [Rational(-1), Rational(3)]),
        (sqrt(x) + sqrt(x - 5) - 5, lambda z: s(z) + s(z - 5) - 5, [Rational(9)]),
        (sqrt(x + 1) - sqrt(x - 1) - 1, lambda z: s(z + 1) - s(z - 1) - 1, [Rational(5, 4)]),
        (sqrt(x) + sqrt(1 - x) - 1, lambda z: s(z) + s(1 - z) - 1, [Rational(0), Rational(1)]),
        (sqrt(3*x + 1) - sqrt(x - 1) - 2, lambda z: s(3*z + 1) - s(z - 1) - 2, [Rational(1), Rational(5)]),
        # the candidate 25/16 of the squares gives 1/2, not 2
        (sqrt(x) - sqrt(x - 1) - 2, lambda z: s(z) - s(z - 1) - 2, []),
        # u + v = 2, u**2 + v**2 = 0: u, v = 1 +- I, x = +-2*I
        (sqrt(x) + sqrt(-x) - 2, lambda z: s(z) + s(-z) - 2, [-2*I, 2*I]),
    ]
    for f, g, expected in cases:
        found = solve_equation(f, x)
        assert found is not None and set(found) == set(expected), (f, found)
        assert _complete(g, found), f
        assert solve(f, x) == (FiniteSet(*expected) if expected else EmptySet), f


def test_cube_roots_take_their_principal_values() -> None:
    # (x + 1)**(1/3) - (x - 1)**(1/3) = 1: v = (x - 1)**(1/3) solves 3*v**2 + 3*v - 1 = 0; the root with
    # v = (-3 - sqrt(21))/6 has x - 1 < 0, whose principal cube root is not real: x = 2*sqrt(21)/9 only
    f = (x + 1)**Rational(1, 3) - (x - 1)**Rational(1, 3) - 1
    found = solve_equation(f, x)
    assert found == [2*sqrt(21)/9]
    principal: MpFunction = lambda z: mpmath.exp(mpmath.log(z + 1)/3) - mpmath.exp(mpmath.log(z - 1)/3) - 1
    assert _complete(principal, found)
    # x**(1/3) = -(x - 2)**(1/3) gives x = 1 for real cube roots; (-1)**(1/3) is exp(I*pi/3): no solution
    assert solve_equation(x**Rational(1, 3) + (x - 2)**Rational(1, 3), x) == []


def test_branches_which_vanish_together() -> None:
    # F = t1*t2 - 1 vanishes at (t1, t2) and (-t1, -t2) alike, and t1 - t2 at (t1, t2) and (-t1, -t2): the
    # values at the other branches did not decide the principal one, and the equations stayed unsolved
    s = mpmath.sqrt
    cases: list[tuple[Expr, MpFunction, list[Expr]]] = [
        (sqrt(x)*sqrt(x + 1) - 1, lambda z: s(z)*s(z + 1) - 1, [(sqrt(5) - 1)/2]),
        (x**Rational(1, 4) - sqrt(x + 2), lambda z: mpmath.exp(mpmath.log(z)/4) - s(z + 2),
         [Rational(-3, 2) - sqrt(7)*I/2, Rational(-3, 2) + sqrt(7)*I/2]),
        (sqrt(x)/sqrt(x - 1) - 2, lambda z: s(z)/s(z - 1) - 2, [Rational(4, 3)]),
    ]
    for f, g, expected in cases:
        found = solve_equation(f, x)
        assert found is not None and len(found) == len(expected), (f, found)
        assert all(any(abs(_value(v) - _value(w)) < 1e-30 for w in expected) for v in found), (f, found)
        assert _complete(g, found), f


def test_radicals_without_a_finite_set_of_candidates() -> None:
    # sqrt(x - 1)*sqrt(x + 1) = sqrt(x**2 - 1) on a region: the eliminant is zero, and nothing is decided
    assert solve_equation(sqrt(x - 1)*sqrt(x + 1) - sqrt(x**2 - 1), x) is None
    # no root at all: the eliminant is a nonzero constant
    assert solve_equation(sqrt(x) + sqrt(x + 1), x) == []


def test_radicals_with_cubic_and_quartic_factors() -> None:
    # the root of a quartic factor is a CRootOf (the formulas of Ferrari took the zero tests two minutes)
    s = mpmath.sqrt
    f = sqrt(x) + sqrt(x + 7) + sqrt(x + 15) - 8
    found = solve_equation(f, x)
    assert found is not None and len(found) == 1
    assert _complete(lambda z: s(z) + s(z + 7) + s(z + 15) - 8, found)
    assert abs(_value(found[0]) - 1.2213361225584423) < 1e-12
    g = 1/sqrt(x) + 1/sqrt(x + 1) - 1
    found = solve_equation(g, x)
    assert found is not None and len(found) == 1
    assert _complete(lambda z: 1/s(z) + 1/s(z + 1) - 1, found)


def test_system_with_radicals_reduced_to_one_equation() -> None:
    # x = 5 - y left sqrt(y) + sqrt(5 - y) = 3 unsolved: ConditionSet
    assert solve([sqrt(x) + sqrt(y) - 3, x + y - 5], [x, y]) == point_set((1, 4), (4, 1))


MpSystem = Callable[[mpmath.mpc, mpmath.mpc], list[mpmath.mpc]]


def _grid_points(f: MpSystem) -> list[tuple[complex, complex]]:
    """The solutions of a system of two equations in two unknowns found by
    Newton's method from a grid of starting points in the complex plane."""
    found: list[tuple[complex, complex]] = []
    starts = [complex(re, im) for re in (-2.7, 0.4, 1.3, 3.6, 7.9) for im in (-1.9, 0.3, 2.2)]
    with working_digits(30):
        for a in starts:
            for b in starts:
                try:
                    z = mpmath.findroot(lambda u, v: f(u, v), (mpmath.mpc(a), mpmath.mpc(b)),
                                        tol=mpmath.mpf(10)**-25, maxsteps=60)
                except (ValueError, ZeroDivisionError):
                    continue
                u, v = mpmath.mpc(z[0]), mpmath.mpc(z[1])
                if max(abs(r) for r in f(u, v)) < mpmath.mpf(10)**-20:
                    point = (complex(u), complex(v))
                    if not any(abs(point[0] - p[0]) + abs(point[1] - p[1]) < 1e-8 for p in found):
                        found.append(point)
    return found


def _system_complete(f: MpSystem, answer: Basic) -> bool:
    """The points of ``answer`` solve the system at 50 digits, and every
    solution found numerically is one of them."""
    points = finite_elements(answer) if isinstance(answer, Set) else None
    assert points is not None, answer
    values: list[tuple[complex, complex]] = []
    for p in points:
        assert isinstance(p, Tuple)
        u, v = as_expr(p.args[0]), as_expr(p.args[1])
        with working_digits(60):
            pu, pv = numeric_value(u, 220), numeric_value(v, 220)
            assert pu is not None and pv is not None
            if max(abs(r) for r in f(mpmath.mpc(pu), mpmath.mpc(pv))) > mpmath.mpf(10)**-40:
                return False
        values.append((_value(u), _value(v)))
    return all(any(abs(z[0] - w[0]) + abs(z[1] - w[1]) < 1e-8 for w in values) for z in _grid_points(f))


def test_systems_with_radicals() -> None:
    # an unknown for each base, the system solved by regular chains, the principal roots kept: the first
    # raised NotImplementedError, the others were ConditionSets
    s = mpmath.sqrt
    cases: list[tuple[list[Expr], MpSystem, Set]] = [
        ([sqrt(x) + sqrt(y) - 3, sqrt(x) - sqrt(y) - 1],
         lambda u, v: [s(u) + s(v) - 3, s(u) - s(v) - 1], point_set((4, 1))),
        # (sqrt(x) - sqrt(y))*(1 - sqrt(x) - sqrt(y)) = 0: the branch sqrt(x) + sqrt(y) = 1 gives (0, 1) and
        # (1, 0), which a first version dropped (a base which is zero has the root zero)
        ([sqrt(x) + y - 1, sqrt(y) + x - 1], lambda u, v: [s(u) + v - 1, s(v) + u - 1],
         point_set((0, 1), (1, 0), ((3 - sqrt(5))/2, (3 - sqrt(5))/2))),
        # a + b = 3, a**3 + b**3 = 9 for the principal cube roots: a*b = 2
        ([x**Rational(1, 3) + y**Rational(1, 3) - 3, x + y - 9],
         lambda u, v: [mpmath.exp(mpmath.log(u)/3) + mpmath.exp(mpmath.log(v)/3) - 3, u + v - 9],
         point_set((1, 8), (8, 1))),
    ]
    for equations, f, expected in cases:
        found = solve(equations, [x, y])
        assert found == expected, (equations, found)
        assert _system_complete(f, found), equations
    # sqrt(y) = -sqrt(x) needs x = y, and then 1 + 1 != 0
    assert solve([sqrt(x) + sqrt(y), x + y - 2], [x, y]) == EmptySet


def test_families_inside_other_families_are_dropped() -> None:
    # (1, 0, z) was listed beside (1, y, z), which contains it ({x: 1, y: 0} beside {x: 1} by solve_system)
    z = Symbol('z')
    equations = [(x - 1)*y, (x - 1)*z]
    found = solve(equations, [x, y, z])
    assert found == point_set((1, y, z), (x, 0, 0))
    elements = finite_elements(found)
    assert elements is not None
    for point in elements:
        assert isinstance(point, Tuple)
        values: dict[Basic, Basic] = dict(zip([x, y, z], point.args))
        assert all(as_expr(e._xreplace_evaluated(values)).expand() == 0 for e in equations)
    assert solve_system(equations, [x, y, z]) == [{x: 1}, {y: 0, z: 0}]
    assert contained_family([Rational(1), Rational(0), z], [Rational(1), y, z], [x, y, z])
    assert not contained_family([Rational(0), y], [x, 1/x], [x, y])


def test_real_solutions_pinned_by_the_decomposition_are_points() -> None:
    # sum((x - 1)**2) = 3 - 2*3 + 3 = 0 for the real solutions: (1, 1, 1) only; the answer was the condition set
    # of Eq(x, 1) & Eq(y, 1) & Eq(z, 2 - y)
    z = Symbol('z')
    found = solve([x**2 + y**2 + z**2 - 3, x + y + z - 3, x*y + y*z + z*x - 3], [x, y, z], domain=Reals)
    assert found == point_set((1, 1, 1))


def _in_families(z: complex, families: Set) -> bool:
    """Whether ``z`` is ``f(n)`` for an integer ``n`` and a family ``f`` of
    ``families`` (images of the integers whose expressions are linear in
    ``n``, or ``f(n)`` an analytic function of ``n`` met by search)."""
    parts = families.args if isinstance(families, Union) else (families,)
    for part in parts:
        assert isinstance(part, ImageSet), part
        variable = part.variables[0]
        for n in range(-8, 9):
            value = _value(as_expr(part.image._xreplace_evaluated({variable: Rational(n)})))
            if abs(value - z) < 1e-8*max(1.0, abs(z)):
                return True
    return False


def test_lambert_forms_over_the_complex_numbers() -> None:
    # x + exp(x) = 2 times exp(-x) is (x - 2)*exp(-x) + 1 = 0: x = 2 - W_n(exp(2)); it was a ConditionSet, and so
    # was the system exp(x) = y, x + y = 2
    found = solveset(x + exp(x) - 2, x, Complexes)
    e = mpmath.e
    with working_digits(30):
        for n in range(-4, 5):
            root = 2 - mpmath.lambertw(e**2, n)
            assert abs(root + mpmath.exp(root) - 2) < mpmath.mpf(10)**-25
            assert _in_families(complex(root), found)
    for z in _grid_roots(lambda v: v + mpmath.exp(v) - 2, radius=15):
        assert _in_families(z, found)
    system = solve([exp(x) - y, x + y - 2], [x, y])
    assert isinstance(system, ImageSet)
    variable = system.variables[0]
    for n in range(-3, 4):
        point = system.image._xreplace_evaluated({variable: Rational(n)})
        assert isinstance(point, Tuple)
        u, v = _value(as_expr(point.args[0])), _value(as_expr(point.args[1]))
        assert abs(complex(mpmath.exp(u)) - v) < 1e-12 and abs(u + v - 2) < 1e-12


def test_trigonometric_equations_over_the_complex_numbers() -> None:
    # sin(x) = cos(x) and the others were ConditionSets over the complex numbers (SymPy's _solve_trig1 writes
    # them with exp(I*x)); the solutions: pi/4 + pi*n, and so on, checked against the roots in a box
    cases: list[tuple[Expr, MpFunction]] = [
        (sin(x) - cos(x), lambda v: mpmath.sin(v) - mpmath.cos(v)),
        (sin(x) + cos(x) - 1, lambda v: mpmath.sin(v) + mpmath.cos(v) - 1),
        (sin(2*x) - cos(x), lambda v: mpmath.sin(2*v) - mpmath.cos(v)),
        (sinh(x) - 1, lambda v: mpmath.sinh(v) - 1),
        (sin(x) - 2*cos(x), lambda v: mpmath.sin(v) - 2*mpmath.cos(v)),
    ]
    for f, g in cases:
        found = solveset(f, x, Complexes)
        roots = _grid_roots(g, radius=9)
        assert roots, f
        assert all(_in_families(z, found) for z in roots), (f, found)
        parts = found.args if isinstance(found, Union) else (found,)
        for part in parts:
            assert isinstance(part, ImageSet)
            variable = part.variables[0]
            for n in (-1, 0, 2):
                v = as_expr(part.image._xreplace_evaluated({variable: Rational(n)}))
                assert _residual_vanishes(g, v), (f, v)
    # tan never takes the value I
    assert solveset(tan(x) - I, x, Complexes) == EmptySet
    z = Symbol('z')
    assert solve([sin(x) - cos(x), x - z], [x, z]) != EmptySet


def test_sums_of_logarithms_over_the_complex_numbers() -> None:
    # log(x) + log(5/2 - x) = 0 was a ConditionSet over the complex numbers: x*(5/2 - x) = 1, and at both roots the
    # imaginary parts of the logarithms are 0; at x = -3, log(x) + log(x + 1) - log(6) is 2*I*pi
    assert solve(log(x) + log(Rational(5, 2) - x), x) == FiniteSet(Rational(1, 2), Rational(2))
    assert solve(log(x) + log(x + 1) - log(6), x) == FiniteSet(Rational(2))
    assert solve(log(x) - log(2*x - 1), x) == FiniteSet(Rational(1))
    assert solve([log(x) - log(y), x + y - 2], [x, y]) == point_set((1, 1))
    assert solve([log(x) + log(y), x + y - Rational(5, 2)], [x, y]) == point_set((2, Rational(1, 2)),
                                                                                    (Rational(1, 2), 2))
    for f, g in [(log(x) + log(x + 1) - log(6), lambda v: mpmath.log(v) + mpmath.log(v + 1) - mpmath.log(6))]:
        assert all(abs(z - 2) < 1e-8 for z in _grid_roots(g))


def test_roots_under_a_condition_on_the_parameters() -> None:
    # sqrt(x) = a was a ConditionSet of the equation over the complex numbers: x = a**2 is a solution where the
    # principal square root of a**2 is a, that is a = 0 or -pi/2 < arg(a) <= pi/2 (sqrt(-1) = I, so a = I gives -1,
    # a = -I nothing); likewise for the cube root with pi/3
    a = Symbol('a')
    found = solve(sqrt(x) - a, x)
    assert found.subs(a, 2) == FiniteSet(Rational(4))
    assert found.subs(a, -2) == EmptySet
    assert found.subs(a, I) == FiniteSet(Rational(-1))
    assert found.subs(a, -I) == EmptySet
    cube = solve(x**Rational(1, 3) - a, x)
    assert cube.subs(a, 2) == FiniteSet(Rational(8))
    assert cube.subs(a, -2) == EmptySet
    assert cube.subs(a, I) == EmptySet


def test_zeros_at_the_poles_of_a_denominator() -> None:
    # found by task IVP: 1/tan(c) = 0 had no root (the numerator of 1/tan(c) is 1), and 1/tan(pi/2) = 1/zoo = 0;
    # 1/tanh(c) vanishes at I*pi/2, a pole of tanh; x*cot(x) had the root 0, where it is 0*zoo = nan
    from sympy_extras.core import pi
    from sympy_extras.functions import cot, tanh
    c = Symbol('c')
    assert solve_equation(1/tan(c), c) == [pi/2]
    assert solve_equation(1/tanh(c), c) == [I*pi/2]
    assert (1/tan(c)).subs(c, pi/2) == 0 and (1/tanh(c)).subs(c, I*pi/2) == 0
    assert solve_equation(x*cot(x), x) == [pi/2]
    assert solve_equation(x/tan(x), x) == [pi/2]
    assert solve_equation(sin(x)*cot(x), x) == [pi/2]
    # the front end: (0, y) was a solution of x/tan(x*y) = 0 (the factor x of the numerator), and x = 1 has the
    # zeros y = pi/2 + n*pi of cot(y)
    found = solve([x/tan(x*y), x - 1], [x, y])
    # (one family since the noon round, task ST, where the union joins the residues of a smaller step)
    parts = found.args if isinstance(found, Union) else (found,)
    assert all(isinstance(part, ImageSet) for part in parts)
    for part in parts:
        assert isinstance(part, ImageSet)
        for n in (-2, 0, 3):
            point = part.image._xreplace_evaluated({part.variables[0]: Rational(n)})
            assert isinstance(point, Tuple) and point.args[0] == 1
            assert (1/tan(as_expr(point.args[1]))) == 0


def test_systems_with_zeros_at_poles() -> None:
    # found by task IVP: solve_system gave [] (the root C1 = 0 of the numerator, where the equations are nan,
    # was its only candidate) and solve EmptySet, though C1 = 1, C2 = pi/2 is a solution
    from sympy_extras.core import pi
    from sympy_extras.sets.conditionset import ConditionSet
    c1, c2 = Symbol('C1'), Symbol('C2')
    equations = [-c1/tan(c1*c2), c1**2/sin(c1*c2)**2 - 1]
    assert all(e._xreplace_evaluated({c1: Rational(1), c2: pi/2}) == 0 for e in equations)
    assert solve_system(equations, [c1, c2]) is None
    assert isinstance(solve(equations, [c1, c2]), ConditionSet)
    # the principal values, as SymPy's solve gives them, on request
    found = solve_system(equations, [c1, c2], principal=True)
    assert found == [{c1: -1, c2: -pi/2}, {c1: 1, c2: pi/2}]
    # (the front end relies on the answers of solve_system being complete: sin(x) = 0 is not solved by default)
    assert solve_system([sin(x), y - x], [x, y]) is None
    assert solve_system([sin(x), y - x], [x, y], principal=True) == [{x: 0, y: 0}, {x: pi, y: pi}]


def test_systems_with_an_equation_in_one_unknown_with_finitely_many_solutions() -> None:
    # found by task IVP: None; log(-C1) - log(1 - C1) + log(2) = 0 is -2*C1 = 1 - C1 for the principal logarithms
    c1, c2 = Symbol('C1'), Symbol('C2')
    equations = [c2 + log(-c1), c2 + log(1 - c1) - log(2)]
    assert solve_system(equations, [c1, c2]) == [{c1: -1, c2: 0}]
    assert all(e._xreplace_evaluated({c1: Rational(-1), c2: Rational(0)}) == 0 for e in equations)


def test_roots_which_positive_parameters_refute_on_request() -> None:
    # found by task IVP: -sqrt(2*C1) - c = 0 has the root c**2/2 where c = 0 or -pi/2 < arg(-c) <= pi/2 (c <= 0
    # for a real c); cases=False drops it, as SymPy's solve does (positive c refute it), every_branch=True keeps it
    c, c1 = Symbol('c'), Symbol('C1')
    f = -sqrt(2*c1) - c
    assert solve_equation(f, c1, cases=False) == []
    assert solve_equation(f, c1, cases=False, every_branch=True) == [c**2/2]
    assert f._xreplace_evaluated({c: Rational(-2), c1: Rational(2)}) == 0
    assert f._xreplace_evaluated({c: Rational(2), c1: Rational(2)}) != 0


def test_equations_which_are_nan_hold_nowhere() -> None:
    # [nan] had the solution {} (every point) and [nan, x - 1] the solution x = 1; x = pi/(2*y) makes the second
    # equation below nan (tan(pi/2) = zoo), and the answer was [{x: nan, y: nan}]. The initial value problems
    # (y'' = 2*y*y', y(0) = 0, y'(0) = 1) substitute such values, and took the nan for a solved equation
    from sympy_extras.core import nan, pi
    assert solve_system([nan], [x]) == []
    assert solve_system([nan, x - 1], [x]) == []
    assert solve_system([x - pi/(2*y), x**2*(tan(x*y)**2 + 1)/tan(x*y)**2 - 1], [x, y]) == []
