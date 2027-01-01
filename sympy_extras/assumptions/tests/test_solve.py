from __future__ import annotations

from sympy import (S, Eq, expand_trig, sqrt, exp, log, sin, cos, pi, Interval, Union, FiniteSet, Range,
    Rational, ConditionSet, ImageSet, Q, CRootOf, Expr, And, Or, ProductSet, symbols, Ne, im, re)
from sympy.abc import x, y, a, n
from sympy.testing.pytest import raises

from sympy_extras.assumptions.solve_sympy import solve
from sympy_extras.assumptions.facts_sympy import element
from sympy_extras._testing import untyped
from sympy_extras._typing_sympy import as_expr


def test_solve_univariate_polynomial() -> None:
    assert solve(x**2 - 2, x) == FiniteSet(-sqrt(2), sqrt(2))
    assert solve(x**2 - 2, x, x > 0) == FiniteSet(sqrt(2))
    assert solve(x**2 - 2, x, x < 0) == FiniteSet(-sqrt(2))
    assert solve(Eq(x**2, 2), x, x > 2) == S.EmptySet
    assert solve(x**2 + 1, x, domain=S.Reals) == S.EmptySet
    assert solve(x**2 + 1, x) == FiniteSet(-S.ImaginaryUnit, S.ImaginaryUnit)
    assert solve((x**2 - 2 > 0) & (x < 3), x, domain=S.Reals) == \
        Union(Interval.open(-S.Infinity, -sqrt(2)), Interval.open(sqrt(2), 3))
    assert solve(x**2 - 2 > 0, x, x > 0) == Interval.open(sqrt(2), S.Infinity)
    assert solve(x**3 - x - 1, x, domain=S.Reals) == FiniteSet(CRootOf(x**3 - x - 1, 0))
    # (bounded sets of integers are listed: solvers round, task IN)
    assert solve(x**2 < 10, x, domain=S.Integers) == FiniteSet(*range(-3, 4))
    assert solve(x**2 < 10, x, domain=S.Naturals) == Range(1, 4)
    assert solve(x**2 - 4, x, element(x, S.Naturals)) == FiniteSet(2)
    assert solve((x - 1)*(x - 2)*(x - 3), x, (x > 1) & (x < 3)) == FiniteSet(2)
    # contradictory assumptions
    assert solve(x**2 - 2, x, (x > 0) & (x < 0)) == S.EmptySet


def test_solve_parameters() -> None:
    assert solve(x**2 - a, x, (x > 0) & (a > 0)) == FiniteSet(sqrt(a))
    # (it was ConditionSet(x, x > 0, {-sqrt(a), sqrt(a)}): the assumption on the unknown at each candidate
    # is a condition on the parameter, and -sqrt(a) is positive for no a)
    assert solve(x**2 - a, x, x > 0) == ConditionSet(x, Eq(im(a), 0) & (re(a) > 0), FiniteSet(sqrt(a)))
    assert solve(x**2 - a, x) == FiniteSet(-sqrt(a), sqrt(a))
    assert solve(a*x - 1, x, a > 0) == FiniteSet(1/a)
    assert solve(x**2 - a, x, (x > 0) & (a < 0)) == S.EmptySet


def test_solve_transcendental() -> None:
    assert solve(exp(x) - 2, x, x > 1) == S.EmptySet
    assert solve(exp(x) - 2, x, x > 0) == FiniteSet(log(2))
    result = solve(sin(x), x, (x > 0) & (x < 4))
    assert result == FiniteSet(pi) or pi in result
    assert solve(exp(x) > 2, x, domain=S.Reals) == Interval.open(log(2), S.Infinity)
    result = solve(sin(x), x, domain=S.Reals)
    # (the families 2*k*pi and 2*k*pi + pi are joined into k*pi: solvers round, task TE)
    assert isinstance(result, ImageSet) or (isinstance(result, Union) and all(isinstance(s, ImageSet) for s in result.args))
    assert result.contains(-2*pi) is S.true and result.contains(3*pi) is S.true and result.contains(1) is S.false


def test_solve_systems() -> None:
    assert solve([x**2 + y**2 - 1, x - y], [x, y], x > 0) == FiniteSet((sqrt(2)/2, sqrt(2)/2))
    assert solve([x**2 + y**2 - 1, x - y], [x, y]) == \
        FiniteSet((-sqrt(2)/2, -sqrt(2)/2), (sqrt(2)/2, sqrt(2)/2))
    assert solve([x**2 + y**2 - 1, x - y], [x, y], x < 0) == FiniteSet((-sqrt(2)/2, -sqrt(2)/2))
    assert solve([x**2 + y**2 + 1, x - y], [x, y], domain=S.Reals) == S.EmptySet
    assert solve([x + y - 3, x - y - 1], [x, y], element(x, S.Integers)) == FiniteSet((2, 1))
    # inequalities in several unknowns make them real, as an inequality in one unknown does (this raised
    # NotImplementedError without domain=Reals; noon round, task AX2)
    assert solve([x > y, y > 0], [x, y]) == solve([x > y, y > 0], [x, y], domain=S.Reals)
    # an unknown met in an inequality only inside re is not made real: still refused
    raises(NotImplementedError, lambda: solve([re(x) > 0, y > 0], [x, y]))


def test_systems_of_inequalities_in_several_unknowns() -> None:
    # sympy-extras#21: these raised NotImplementedError; the set is now
    # described cylindrically, the first unknown between numbers, the second
    # one between functions of the first
    plane = ProductSet(S.Reals, S.Reals)
    assert solve([x > y, y > 0], [x, y], domain=S.Reals) == ConditionSet((x, y), And(x > 0, y > 0, y < x), plane)
    assert solve([x**2 + y**2 <= 1, x + y >= 1], [x, y], domain=S.Reals) == ConditionSet(
        (x, y), And(x >= 0, x <= 1, y >= 1 - x, y <= sqrt(1 - x**2)), plane)
    assert solve([x**2 + y**2 < 0], [x, y], domain=S.Reals) == S.EmptySet
    assert solve([x**2 + y**2 <= 0], [x, y], domain=S.Reals) == FiniteSet((0, 0))
    assert solve([x**2 + y**2 >= 0, x**2 >= 0], [x, y], domain=S.Reals) == plane
    # real unknowns need no domain
    u, v = symbols('u v', real=True)
    assert solve([u*v > 1, u + v < 0], [u, v]) == ConditionSet((u, v), And(u < 0, v < 1/u), plane)
    # the parameter is bounded first, within the assumptions
    found = solve([x**2 + y**2 < a], [x, y], domain=S.Reals)
    assert found == ConditionSet((x, y), And(a > 0, x > -sqrt(a), x < sqrt(a), y > -sqrt(a - x**2),
                                             y < sqrt(a - x**2)), plane)
    assert solve([x**2 + y**2 < a], [x, y], a < 0, domain=S.Reals) == S.EmptySet


def test_real_solutions_in_positive_dimension() -> None:
    # nonlinsolve gave the families x = sqrt(1 - y**2) for every complex y,
    # twice, under a condition Contains(..., Reals) which was not evaluated
    plane = ProductSet(S.Reals, S.Reals)
    circle = solve([Eq(x**2 + y**2, 1)], [x, y], domain=S.Reals)
    assert circle == ConditionSet((x, y), And(x >= -1, x <= 1, Or(Eq(y, sqrt(1 - x**2)), Eq(y, -sqrt(1 - x**2)))), plane)
    half = solve([Eq(x**2 + y**2, 1), x > 0], [x, y], domain=S.Reals)
    assert half == ConditionSet((x, y), And(x > 0, x <= 1, Or(Eq(y, sqrt(1 - x**2)), Eq(y, -sqrt(1 - x**2)))), plane)
    # finitely many solutions: the points, as before
    assert solve([Eq(x**2 + y**2, 1), Eq(x, y), x > 0], [x, y], domain=S.Reals) == FiniteSet((sqrt(2)/2, sqrt(2)/2))
    # over the complex numbers, as before
    assert isinstance(solve([Eq(x**2 + y**2, 1)], [x, y]), FiniteSet)


def test_two_curves_crossing_at_an_irrational_point() -> None:
    # raised GeneratorsNeeded: the union of the curves and of their crossing points was evaluated by SymPy,
    # which tests the points in the ConditionSet by xreplace and reaches the bound variable x of the
    # CRootOf(x**3 + x**2 - 1, 0) in the condition (a SymPy bug, sympy-extras#25)
    # (found.contains((2, 4)) still fails in SymPy for the same reason; subs does not reach the variable)
    found = solve(Eq((y - x**2)*(y**3 + y - x), 0), [x, y], domain=S.Reals)
    # (one cylindrical description, the crossing points inside it: solvers round, task PR)
    assert isinstance(found, ConditionSet)
    condition = found.condition
    assert condition.subs({x: 2, y: 4}) is S.true and condition.subs({x: 10, y: 2}) is S.true
    assert condition.subs({x: 2, y: 5}) is S.false and condition.subs({x: 0, y: 0}) is S.true


def test_solve_errors() -> None:
    raises(ValueError, lambda: solve(S(1), []))
    raises(TypeError, lambda: untyped(solve)(S.Reals, x))


def test_solve_predicates_and_integers() -> None:
    assert solve(n**2 - 4, n, Q.prime(n)) == FiniteSet(2)
    assert solve(n**2 - 9, n, element(n, S.Naturals0)) == FiniteSet(3)
    assert solve(2*x - 1, x, element(x, S.Integers)) == S.EmptySet
    assert solve(2*x - 1, x, element(x, S.Rationals)) == FiniteSet(S.Half)


def test_solve_drops_extraneous_roots() -> None:
    # sympy's solveset returns extraneous roots of radical equations
    f = 2*x**2 + 3*sqrt(x + 6) - 1
    assert solve(f, x, (x > 2) & (x < Rational(7, 2))) == S.EmptySet
    assert solve(f, x, domain=S.Reals) == S.EmptySet
    assert solve(sqrt(x + 2) - x, x, domain=S.Reals) == FiniteSet(2)


def test_solve_periodic_inequality() -> None:
    # sympy's solveset answers a periodic inequality over one period only:
    # solveset(sin(x) > 0, x, S.Reals) is Interval.open(0, pi), which claims
    # that no negative number and nothing beyond pi is a solution
    solutions = solve(sin(x) > 0, x, domain=S.Reals)
    assert solutions.contains(-6) is S.true
    assert solutions.contains(7) is S.true
    assert solutions.contains(4) is S.false
    assert solve(sin(x) > 0, x, (x > 0) & (x < 10)) == \
        Union(Interval.open(0, pi), Interval.open(2*pi, 3*pi))
    # a region of less than one period which is not the one solveset uses
    assert solve(sin(x) > 0, x, (x > 5) & (x < 7)) == Interval.open(2*pi, 7)
    # the end is acos(1/3), written 2*atan(sqrt(2)/2) by the native zeros
    below = solve(cos(x) < Rational(1, 3), x, (x > 0) & (x < 2))
    assert isinstance(below, Interval) and below.left_open and below.right_open and below.end == 2
    assert expand_trig(cos(below.start)) == Rational(1, 3) and 0 < below.start < pi
    # the same truncation over the integers gave Range(1, 4, 1)
    integers = solve(sin(x) > 0, x, element(x, S.Integers))
    assert [k for k in range(-8, 16) if integers.contains(k) is S.true] == \
        [-6, -5, -4, 1, 2, 3, 7, 8, 9, 13, 14, 15]
    # equations keep the periodic family of image sets solveset returns
    roots = solve(Eq(sin(x), 0), x, domain=S.Reals)
    assert isinstance(roots, ImageSet) or (isinstance(roots, Union) and all(isinstance(part, ImageSet) for part in roots.args))
    assert roots.contains(-2*pi) is S.true and roots.contains(pi) is S.true


def test_a_quartic_over_the_complexes_does_not_crash() -> None:
    # sympy-extras#48: the quartic radical form holds a cube root of a
    # complex number evalf cannot close, and SymPy's positivity handler
    # then did ``i._prec`` on an Add -- an AttributeError escaped solve.
    from sympy import Symbol, S
    y = Symbol('y')
    for poly in (y**4 + y + 1, y**4 - y**3 - 10*y**2 + 5*y + 24):
        found = solve([poly], [y], domain=S.Complexes)
        assert len(found.args) == 4
        for root in found.args:
            value = poly.subs(y, root)
            assert abs(complex(value.evalf(40))) < 1e-25


def test_the_same_root_in_two_radical_forms_is_one_solution() -> None:
    # sympy-extras#50: two quadratics in one unknown share exactly one
    # root, 3*sqrt(3)/13 + 15/26, and it came back twice in two radical
    # forms which FiniteSet does not recognise as equal.
    from sympy import Symbol, S, sqrt, Rational, N
    y = Symbol('y')
    e1 = 676*y**2 - 333 - 180*sqrt(3)
    e2 = 676*y**2 - 4056*y + 756*sqrt(3) + 2007
    found = solve([e1, e2], [y], domain=S.Complexes)
    assert len(found.args) == 1
    root = found.args[0]
    assert abs(N(root - (Rational(15, 26) + 3*sqrt(3)/13), 30)) < 1e-25


def test_an_unknown_nonlinsolve_leaves_free_is_solved_by_regular_chains() -> None:
    # the bug: nonlinsolve answers [x**5 - x - 1 - y, y**2 - 2] with
    # {(x, -sqrt(2)), (x, sqrt(2))}, the unknown x left free because its
    # quintic over sqrt(2) is not solved, and solve returned it; the points
    # are now substituted back, and a system they do not satisfy goes through
    # a triangular decomposition and the exact solutions of its chains
    from sympy.abc import z
    system = [x**5 - x - 1 - y, y**2 - 2]
    found = solve(system, [x, y])
    assert isinstance(found, FiniteSet) and len(found) == 10
    assert all(not point.free_symbols for point in found.args)
    real = solve(system, [x, y], domain=S.Reals)
    assert isinstance(real, FiniteSet) and sorted(str(point.args[1]) for point in real.args) == \
        ['-sqrt(2)', '-sqrt(2)', '-sqrt(2)', 'sqrt(2)']
    for point in real.args:
        u, v = as_expr(point.args[0]), as_expr(point.args[1])
        assert abs(complex((u**5 - u - 1 - v).evalf(15))) < 1e-12
    # three equations with six solutions, which nonlinsolve gives as one
    # point with x and y polynomials in a free z
    system = [-2*x*y**2*z**2 + x*y*z + 2*z - 2, x**2 + 2*z + 2, 2*x**2 + y**2*z**2 + 3]
    found = solve(system, [x, y, z])
    assert isinstance(found, FiniteSet) and len(found) == 6
    assert all(not point.free_symbols for point in found.args)
    # the families nonlinsolve finds are kept as they are
    assert solve([x*z - y, y*z - x], [x, y, z]) == FiniteSet((0, 0, z), (-y, y, -1), (y, y, 1))


def test_points_which_do_not_satisfy_the_equations_are_refuted() -> None:
    import sys
    module = sys.modules['sympy_extras.assumptions.solve_sympy']
    equations = [x**5 - x - 1 - y, y**2 - 2]
    assert module._refuted(FiniteSet((x, sqrt(2))), equations, [x, y]) is True
    root = CRootOf(x**10 - 2*x**6 - 2*x**5 + x**2 + 2*x - 1, 3)
    assert module._refuted(FiniteSet((root, sqrt(2))), equations, [x, y]) is False
    assert module._refuted(FiniteSet((root, -sqrt(2))), equations, [x, y]) is True
    # a family with a free unknown which does satisfy its equation
    assert module._refuted(FiniteSet((1/y, y)), [x*y - 1], [x, y]) is False
    # the bug: nonlinsolve puts sets among the coordinates of its points for
    # these two equations in three unknowns, (..., -sqrt(3*z/2 - 5/4),
    # Interval.open(-oo, 5/6)), and substituting them raised AttributeError
    from sympy.abc import z
    found = solve([-2*x**2*y + 2*z - 3, 3*x**2*y - 2*y**2 + 2], [x, y, z])
    assert isinstance(found, ConditionSet) or all(isinstance(value, Expr) for point in found.args
        for value in point.args)


def test_the_cases_of_the_parameters() -> None:
    # sympy-extras#21: solve(a*x - 1, x) is {1/a}, the generic solution; with
    # cases=True the values of the parameters are discussed, as Reduce does
    assert solve(a*x - 1, x) == FiniteSet(1/a)
    assert solve(a*x - 1, x, cases=True) == ConditionSet(x, Ne(a, 0), FiniteSet(1/a))
    b, c = symbols('b c')
    assert solve(a*x - b, x, cases=True) == Union(
        ConditionSet(x, Ne(a, 0), FiniteSet(b/a)), ConditionSet(x, And(Eq(a, 0), Eq(b, 0)), S.Complexes))
    # the assumptions choose among the cases
    assert solve(a*x - b, x, a > 0, cases=True) == FiniteSet(b/a)
    assert solve(a*x - b, x, Eq(a, 0), cases=True) == ConditionSet(x, And(Eq(a, 0), Eq(b, 0)), S.Complexes)
    quadratic = solve(a*x**2 + b*x + c, x, cases=True)
    assert isinstance(quadratic, Union) and len(quadratic.args) == 3
    assert ConditionSet(x, And(Eq(a, 0), Ne(b, 0)), FiniteSet(-c/b)) in quadratic.args
    system = solve([a*x + y - 1, x + a*y - 1], [x, y], cases=True)
    # (disjoint cases: the point of a = 1 is in its family: solvers round, task PC)
    assert system == Union(ConditionSet((x, y), Eq(a, 1), FiniteSet((1 - y, y))),
                           ConditionSet((x, y), Ne(a - 1, 0) & Ne(a + 1, 0), FiniteSet((1/(a + 1), 1/(a + 1)))))
    # no parameter: as without cases
    assert solve(x**2 - 2, x, cases=True) == FiniteSet(-sqrt(2), sqrt(2))


def test_the_cases_of_real_parameters() -> None:
    # over the reals the cases are cells of the space of the parameters
    assert solve(Eq(x**2, a), x, domain=S.Reals, cases=True) == ConditionSet(x, a >= 0, FiniteSet(-sqrt(a), sqrt(a)))
    assert solve(x**2 <= a, x, domain=S.Reals, cases=True) == ConditionSet(x, a >= 0, Interval(-sqrt(a), sqrt(a)))
    assert solve(Eq(x**2, a), x, a > 0, domain=S.Reals, cases=True) == FiniteSet(-sqrt(a), sqrt(a))
    assert solve(Eq(x**2, a), x, a < 0, domain=S.Reals, cases=True) == S.EmptySet
    b = symbols('b')
    assert solve(Eq(a*x, b), x, domain=S.Reals, cases=True) == Union(
        ConditionSet(x, Ne(a, 0), FiniteSet(b/a)), ConditionSet(x, And(Eq(a, 0), Eq(b, 0)), S.Reals))
    found = solve([Eq(x*y, a), Eq(x + y, 1)], [x, y], domain=S.Reals, cases=True)
    assert isinstance(found, Union)
    # (a = 1/4, where the two points meet, is in the case of the formulas, which hold there: solvers round, task PR;
    # a = 0, where the formulas are 0/0, keeps a case of its own)
    assert found.xreplace({a: Rational(1, 4)}) == FiniteSet((Rational(1, 2), Rational(1, 2)))
    assert ConditionSet((x, y), Eq(a, 0), FiniteSet((0, 1), (1, 0))) in found.args
    assert found.xreplace({a: -2}) == FiniteSet((-1, 2), (2, -1))
    assert found.xreplace({a: 1}) == S.EmptySet


def test_the_cases_of_real_parameters_beyond_the_projection_factors() -> None:
    # sympy-extras#9: the signs of the projection factors of the
    # parameters do not describe where the solutions are (a - b**2 has one
    # sign on both sides of the parabola); the cases are cylindrical
    # descriptions, which never needed them, and the condition of each
    # case holds exactly where its solutions are
    from sympy.abc import b
    found = solve(Eq(x**2, a) & (x > b), x, domain=S.Reals, cases=True)
    assert isinstance(found, Union) and len(found.args) == 2
    # (ConditionSet.subs leaves a symbol of the condition alone: xreplace)
    assert found.xreplace({a: 4, b: 1}) == FiniteSet(2)
    assert found.xreplace({a: 4, b: -3}) == FiniteSet(-2, 2)
    assert found.xreplace({a: 4, b: 2}) == S.EmptySet
    assert found.subs(a, -1) == S.EmptySet
    assert found.xreplace({a: 0, b: -1}) == FiniteSet(0)


def test_each_point_of_a_family_has_its_own_memberships() -> None:
    # the bug: the solutions nonlinsolve gives, (y**(1/3), y) and
    # (Abs(y)**(1/3)*sign(y), y), were collected under the condition
    # Contains(-y**(1/3)/2 + sqrt(3)*I*y**(1/3)/2, Interval(-10, 10)): the
    # memberships of the complex branch examined last, which is real at no
    # point but the origin, so that (1, 1) and (-2, -8) were not solutions
    found = solve(Eq(x**3, y), [x, y], domain=Interval(-10, 10))
    assert isinstance(found, ConditionSet)
    assert found.condition.free_symbols <= {x, y}
    for value in [-8, -1, Rational(1, 8), 1, 8]:
        root = -Rational(-value)**Rational(1, 3) if value < 0 else Rational(value)**Rational(1, 3)
        assert found.condition.xreplace({x: root, y: value}) == S.true
    assert found.contains((1, 1)) != S.false
    # outside of the domain
    assert found.condition.xreplace({x: 3, y: 27}) == S.false


def test_real_roots_of_a_quartic_substitute_quickly() -> None:
    # the bug: when the decomposition took too long the real roots were Ferrari's under conditions
    # Eq(im(r), 0) on huge nested radicals, and .subs({a: 0, b: -5}) ran for minutes in SymPy's im (or
    # crashed); the cases are now the counts of real roots by signs of polynomials, the roots indexed
    import time
    import mpmath
    from sympy import Poly, Symbol as SymPySymbol
    b = SymPySymbol('b')
    p = b + x**4 + x**3*(3*b - 2) + x**2*(a - 2) + 4*x - 4
    found = solve(p, x, domain=S.Reals)
    for values in ({a: 0, b: -5}, {a: 1, b: 2}, {a: -3, b: 1}):
        start = time.time()
        at = found.subs(values)
        assert time.time() - start < 10
        assert isinstance(at, FiniteSet), at
        got = sorted(float(as_expr(r).evalf(20)) for r in at.args)
        coefficients = [float(c) for c in Poly(p.subs(values), x).all_coeffs()]
        expected = sorted(float(mpmath.re(r)) for r in mpmath.polyroots(coefficients) if abs(mpmath.im(r)) < 1e-12)
        assert len(got) == len(expected) and all(abs(u - v) < 1e-9 for u, v in zip(got, expected)), values
