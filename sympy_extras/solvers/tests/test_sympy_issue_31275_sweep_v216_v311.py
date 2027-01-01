"""Regression tests for the findings of sympy/sympy#31275 in SymPy's
solvers (V238 to V300) on the native solvers: the expected values are
those of the issue, checked here by substitution or numerically; an
equation which the native solver does not solve must stay unevaluated (a
``ConditionSet`` of the equation, or ``None``), never a wrong set."""
from __future__ import annotations

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Function, I, Integer, Rational, Symbol, Tuple, expand, nan, pi, root, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import false
from sympy_extras.functions import Abs, LambertW, Piecewise, arg, atan, cos, exp, log, sin, tan, tanh
from sympy_extras.sets import (Complexes, ConditionSet, EmptySet, FiniteSet, ImageSet, Integers, PointSet,
                               Reals, Set, Union)
from sympy_extras.solvers.lie import JetSpace, Symmetry, check_symmetry
from sympy_extras.solvers.ode import check_ode_solution, ode_symmetries, solve_ode
from sympy_extras.solvers.solvers import solve_equation, solve_system
from sympy_extras.solvers.solveset import solveset

x, y, z, a, b, r, t = (Symbol('x'), Symbol('y'), Symbol('z'), Symbol('a'), Symbol('b'), Symbol('r'),
                       Symbol('t'))
m, n = Symbol('m'), Symbol('n')
f = Function('f')(x)
C1, C2, C3, C4, C5 = Symbol('C1'), Symbol('C2'), Symbol('C3'), Symbol('C4'), Symbol('C5')


def _values(found: Set) -> list[float]:
    """The elements of a finite set of real numbers as floats, sorted."""
    assert isinstance(found, FiniteSet)
    values = [complex(e.evalf(30)) for e in found.elements]
    assert all(abs(v.imag) < 1e-20 for v in values)
    return sorted(v.real for v in values)


def _unsolved(found: Set, equation: Expr, unknown: Symbol, domain: Set) -> None:
    """``found`` is the unevaluated set of the solutions of ``equation = 0``."""
    assert isinstance(found, ConditionSet)
    assert found.sym == unknown and found.base_set == domain
    condition = found.condition
    assert isinstance(condition, Eq)
    difference = condition.lhs - condition.rhs
    assert expand(difference - equation) == 0 or expand(difference + equation) == 0


# ---------------------------------------------------------------------------
# differential equations

def test_symmetries_are_checked_one_by_one() -> None:
    # sympy/sympy#31275 V238
    # the infinitesimals of SymPy's abaco2_unique_unknown tests, with a function in place of the
    # arbitrary F: each check is a truth value, not a non-empty tuple
    jets = JetSpace([f])
    u = jets.u[0]
    first = f.diff(x) - x**(a - 1)*f**(1 - b)*sin(x**a/a + f**b/b)
    assert check_symmetry(first, f, Symmetry(jets, [x*x**(-a)], [-u*u**(-b)])) is True
    second = f.diff(x) + tan(sin(x**2 + f**2) + atan(x/f))
    assert check_symmetry(second, f, Symmetry(jets, [-u], [x])) is True
    assert check_symmetry(second, f, Symmetry(jets, [u], [x])) is False
    third = (x*f.diff(x) + f + 2*x)**2 - 4*x*f - 4*x**2 - 4*a
    found = ode_symmetries(third, f)
    assert found and all(check_symmetry(third, f, s) for s in found)


def test_variation_of_parameters_solution_is_checked() -> None:
    # sympy/sympy#31275 V243
    # the general solution of f''''' + 2 f''' + f' = 2 x + exp(I x): x**2 for 2 x, and
    # I x**2 exp(I x)/8 at the double root I of the characteristic polynomial
    equation = f.diff(x, 5) + 2*f.diff(x, 3) + f.diff(x) - 2*x - exp(I*x)
    homogeneous = C1 + (C2 + C4*x)*sin(x) + (C3 + C5*x)*cos(x)
    assert check_ode_solution(equation, Eq(f, homogeneous + x**2 + I*x**2*exp(I*x)/8), f) is True
    assert check_ode_solution(equation, Eq(f, homogeneous + I*x**2*exp(I*x)/8), f) is False


def test_exact_equation_check_can_fail() -> None:
    # sympy/sympy#31275 V244
    equation = cos(f) - (x*sin(f) - f**2)*f.diff(x)
    found = solve_ode(equation, f)
    assert found == [Eq(x*cos(f) + f**3/3, C1)]
    assert check_ode_solution(equation, found[0], f) is True
    # the wrong first integral of the issue, which SymPy's assertion would accept
    assert check_ode_solution(equation, Eq(x*cos(f) + f**3, C1), f) is False


def test_lambert_families_are_given_on_both_real_branches() -> None:
    # sympy/sympy#31275 V245
    # the principal branch of LambertW alone is not the general solution of
    # x**2 + x/f + log(f) = C1: with log(f) = C1 - x**2 + w, w*exp(w) =
    # -x*exp(x**2 - C1), whose real solutions are w = LambertW(z) and, for
    # -1/e <= z < 0, w = LambertW(z, -1): both branches together are the
    # relation (the ODE round, task OA, makes such relations explicit only
    # with every real branch)
    equation = (2*x*f + 1)/f + (f - x)/f**2*f.diff(x)
    found = solve_ode(equation, f)
    z = -x*exp(-C1)*exp(x**2)
    assert found == [Eq(f, exp(C1 - x**2 + LambertW(z))), Eq(f, exp(C1 - x**2 + LambertW(z, -1)))]
    # each branch at points where it is real (z = -0.087, -0.226, 0.013, -0.135; the branch -1 where z < 0)
    for solution, real in zip(found, (4, 3)):
        residual = equation.subs(f, solution.rhs).doit()
        assert isinstance(residual, Expr)
        checked = 0
        for x0, c0 in ((Rational(1, 2), Integer(2)), (Rational(1, 3), Rational(1, 2)), (Rational(-1, 4), Integer(3)),
                       (Integer(1), Integer(3))):
            value = complex(solution.rhs.subs({x: x0, C1: c0}).evalf(30))
            if abs(value.imag) > 1e-25:
                continue
            assert abs(complex(residual.subs({x: x0, C1: c0}).evalf(30))) < 1e-20
            checked += 1
        assert checked == real


def test_homogeneous_coefficients_with_a_logarithm() -> None:
    # sympy/sympy#31275 V246
    # SymPy's principal branch of LambertW alone loses the real family on
    # the branch -1; the ODE round (task OA) gives both real branches, which
    # together are the relation (u - 1)*exp(-u) = K*x in u = log(f/x), for
    # every real K (C1 = -K; K = 0 is f = E*x), or the relation itself
    equation = f + (x*log(f/x) - 2*x)*f.diff(x)
    found = solve_ode(equation, f)
    assert len(found) == 2
    principal, lower = (s.rhs for s in found)
    assert isinstance(principal, Expr) and isinstance(lower, Expr)
    assert [w.args for w in principal.atoms(LambertW)] == [(w.args[0],) for w in lower.atoms(LambertW)]
    assert all(len(w.args) == 2 and w.args[1] == -1 for w in lower.atoms(LambertW))
    assert all(check_ode_solution(equation, s, f) is True for s in found)


def test_homogeneous_coefficients_of_degree_three() -> None:
    # sympy/sympy#31275 V247
    equation = 2*x**2*f + f**3 + (x*f**2 - 2*x**3)*f.diff(x)
    found = solve_ode(equation, f)
    assert len(found) == 1 and not found[0].has(LambertW)
    assert check_ode_solution(equation, found[0], f) is True


# ---------------------------------------------------------------------------
# one equation

def test_square_is_nonnegative_on_the_reals() -> None:
    # sympy/sympy#31275 V251
    assert solveset(x**2 >= 0, x, Reals) == Reals
    assert solve(x**2 >= 0, x, domain=Reals) == Reals


def test_circle_and_line_with_exact_coefficients() -> None:
    # sympy/sympy#31275 V254
    # 1/2 -+ 15*sqrt(1111) = -499.474999374969, 500.474999374969, to an epsilon of 1e-11 and not 1e12
    system = [((x - 5)**2/250000 + (y - Rational(1, 2))**2/250000) - 1, x]
    found = solve_system(system, [x, y])
    assert found == [{x: Integer(0), y: Rational(1, 2) - 15*sqrt(1111)},
                     {x: Integer(0), y: Rational(1, 2) + 15*sqrt(1111)}]
    assert abs(complex(found[0][y].evalf()) + 499.474999374969) < 1e-11
    assert abs(complex(found[1][y].evalf()) - 500.474999374969) < 1e-11


def test_issue_24609_has_one_solution() -> None:
    # sympy/sympy#31275 V256
    D_c, V = Symbol('D_c', positive=True), Symbol('V', positive=True)
    p = Symbol('x', positive=True)
    equation = (2**Rational(2, 3)*pi**Rational(2, 3)*D_c*(Rational(231361, 10000) + pi**2/p**2)
                / (6*V**Rational(2, 3)*p**Rational(1, 3))
                - 2**Rational(2, 3)*pi**Rational(8, 3)*D_c/(2*V**Rational(2, 3)*p**Rational(7, 3)))
    assert solve_equation(equation, p) == [100*sqrt(2)*pi/481]


def test_principal_roots_of_opposite_half_planes() -> None:
    # sympy/sympy#31275 V257
    # -sqrt(...) has its argument in (pi/2, 3*pi/2], a principal fifth root in (-pi/5, pi/5]
    equation = sqrt(x + root(x, 3)) + root(x - y, 5)
    wrong = x + (root(x, 3) + x)**Rational(5, 2)
    assert abs(complex(equation.subs(y, wrong).subs(x, 1).evalf())) > 1
    # the candidate of SymPy is no root for a generic x, and is not listed as one; it is the root y = 0
    # at x = 0, where both roots vanish (the equation holds at x = 0, y = 0), and [] with EmptySet, which
    # were returned when no sample value of x made it a root, lost that solution: it is a case under the
    # statement of its residual (since the solvers round, task SY, solveset gives that case: the candidate
    # under the equation at the candidate, which holds at x = 0 and fails at x = 1; it was left unsolved)
    assert equation.subs(y, Integer(0)).subs(x, Integer(0)) == 0
    roots = solve_equation(equation, y)
    assert roots is not None and len(roots) == 1 and isinstance(roots[0], Piecewise)
    assert roots[0].subs(x, Integer(0)) == 0 and roots[0].subs(x, Integer(1)) == nan
    assert solve_equation(equation, y, cases=False) == []
    found = solveset(Eq(equation, 0), y, Complexes)
    assert isinstance(found, ConditionSet) and found.sym == y and found.base_set == FiniteSet(wrong)
    condition = found.condition
    # (gaps round, task SR: the condition is that the value -sqrt(x + x**(1/3)) of the fifth root there is a
    # principal fifth root, zero or with its argument in (-pi/5, pi/5]; it was the equation at the candidate)
    assert not condition.has(y)
    assert found.subs(x, Integer(0)) == FiniteSet(Integer(0))
    for value in (Integer(1), Integer(8), Integer(27)):
        assert condition.subs(x, value) == false
        assert abs(complex(equation.subs(y, wrong).subs(x, value).evalf())) > 0.1


def test_principal_cube_roots_have_no_real_root_solutions() -> None:
    # sympy/sympy#31275 V258
    # 1/3 and -1 are solutions with real_root only: the principal roots give 1 + 0.577*I at 1/3
    first = root(x**3 - 3*x**2, 3) + 1 - x
    assert solve_equation(first, x) == []
    assert solveset(Eq(first, 0), x, Reals) == EmptySet
    assert abs(complex(first.subs(x, Rational(1, 3)).evalf()) - complex(1, 3**-0.5)) < 1e-12
    second = root(x + 1, 3) + root(x**2 - 2, 5) + 1
    # (no solution over the complex numbers either, with the principal roots: u = (x + 1)**(1/3) is a root of
    # -(1 + u)**5 - (u**3 - 1)**2 + 2, and at none of its six roots is u the principal cube root and -1 - u the
    # principal fifth root; it was None before the solvers round, task SY)
    assert solve_equation(second, x) == []
    # (no solution: the real part is at least 1)
    assert solveset(Eq(second, 0), x, Reals) == EmptySet
    assert abs(complex(second.subs(x, -1).evalf())) > 1


def test_power_against_exponential_has_both_lambert_branches() -> None:
    # sympy/sympy#31275 V259
    # x**a = a**x for a = 6/5: x = a on the principal branch and 19.576... on the branch -1
    base = Rational(6, 5)
    found = solve_equation(x**base - base**x, x)
    assert found is not None and len(found) == 2
    values = sorted(complex(e.evalf(30)).real for e in found)
    assert abs(values[0] - 1.2) < 1e-12 and abs(values[1] - 19.5763172597577) < 1e-12


def test_nested_absolute_values_with_parameters() -> None:
    # sympy/sympy#31275 V260
    # ||x + 3| - a| = b: SymPy's condition b >= 0, a + b >= 0, a - b >= 0 on all four roots loses
    # the solutions -2 and -4 at a = 0, b = 1
    # (it was left unsolved; the absolute values are inverted on their ranges now: the roots
    # -3 +- (a + b) under a + b >= 0 and the roots -3 +- (a - b) under a - b >= 0, all under b >= 0)
    found = solveset(Eq(Abs(Abs(x + 3) - a) - b, 0), x, Reals)
    assert isinstance(found, ConditionSet) and not found.condition.has(x) and found.base_set != Reals
    points: list[tuple[int, int]] = [(0, 1), (1, 0), (0, 0), (2, 1), (1, 2), (-1, 2), (-2, 1), (1, -1), (3, 3),
                                     (-1, 0), (0, -1)]
    for a0, b0 in points:
        expected: set[int] = set()
        if b0 >= 0:
            for size in (a0 + b0, a0 - b0):
                if size >= 0:
                    expected |= {-3 + size, -3 - size}
        at = found.subs({a: a0, b: b0})
        assert at is EmptySet or isinstance(at, FiniteSet), (a0, b0, at)
        elements = set() if not isinstance(at, FiniteSet) else {int(e) for e in at.elements if isinstance(e, Integer)}
        assert elements == expected, (a0, b0, at)
        assert all(abs(abs(v + 3) - a0) == b0 for v in elements)
    assert found.subs({a: Integer(0), b: I}) is EmptySet and found.subs({a: I, b: Integer(1)}) is EmptySet
    assert solveset(Eq(Abs(Abs(x + 3)) - 1, 0), x, Reals) == FiniteSet(Integer(-4), Integer(-2))


def test_square_root_with_a_complex_parameter() -> None:
    # sympy/sympy#31275 V261
    # 1/a**2 solves 4*x*(1 - a*sqrt(x)) = 0 only when sqrt(1/a**2) = 1/a: not at a = -1
    equation = 4*x*(1 - a*sqrt(x))
    # (since the solvers round, task SY, 1/a**2 under its exact condition, -pi/2 <= arg(a) < pi/2, that is
    # arg(1/a) in (-pi/2, pi/2]; the equation was left unsolved)
    found = solveset(Eq(equation, 0), x, Complexes)
    assert found == Union(ConditionSet(x, (-pi/2 <= arg(a)) & (arg(a) < pi/2), FiniteSet(a**(-2))),
                          FiniteSet(Integer(0)))
    assert found.subs(a, Integer(-1)) == FiniteSet(Integer(0))
    assert found.subs(a, I) == FiniteSet(Integer(0))
    assert found.subs(a, -I) == FiniteSet(Integer(-1), Integer(0))
    assert found.subs(a, Integer(2)) == FiniteSet(Integer(0), Rational(1, 4))
    assert solveset(Eq(equation.subs(a, -1), 0), x, Complexes) == FiniteSet(Integer(0))
    assert solveset(Eq(equation.subs(a, 2), 0), x, Complexes) == FiniteSet(Integer(0), Rational(1, 4))


def test_real_lambert_equation_without_solution() -> None:
    # sympy/sympy#31275 V262
    # the minimum of x*log(x) + 3*x + 1 on x > 0 is 0.98...: no real solution
    assert solveset(Eq(x*log(x) + 3*x + 1, 0), x, Reals) == EmptySet


def test_cube_against_exponential_has_the_root_three() -> None:
    # sympy/sympy#31275 V263
    values = _values(solveset(Eq(x**3 - 3**x, 0), x, Reals))
    assert len(values) == 2
    assert abs(values[0] - 2.47805268028830) < 1e-12 and abs(values[1] - 3) < 1e-12


def test_power_against_exponential_over_the_reals() -> None:
    # sympy/sympy#31275 V264
    base = Rational(6, 5)
    values = _values(solveset(Eq(x**base - base**x, 0), x, Reals))
    assert len(values) == 2
    assert abs(values[0] - 1.2) < 1e-12 and abs(values[1] - 19.5763172597577) < 1e-12


def test_exponential_equations_with_parameters_over_the_complex_numbers() -> None:
    # sympy/sympy#31275 V267
    # z = (log(2) + 2*n*I*pi)/(log(x) + log(y)) for every integer n, not n = 0 alone
    first = x**z*y**z - 2
    assert solveset(Eq(first, 0), z, Complexes).has(ImageSet)
    shifted = (log(2) + 2*I*pi)/(log(x) + log(y))
    assert abs(complex(first.subs(z, shifted).subs(x, Rational(7, 5)).subs(y, 3).evalf())) < 1e-12


def test_exponential_of_exponential_equal_to_minus_two() -> None:
    # sympy/sympy#31275 V268
    # the expected roots of the test solve 2**exp(y**2/x) = 2 instead of -2
    equation = (2**exp(y**2/x) + 2)/(x**2 + 15)
    assert solveset(Eq(equation, 0), y, Complexes).has(ImageSet)
    right = sqrt(x)*sqrt(log(1 + I*pi/log(2)))
    assert abs(complex(equation.subs(y, right).subs(x, 3).evalf())) < 1e-12


def test_equal_exponentials_of_two_bases() -> None:
    # sympy/sympy#31275 V269
    # a**x = b**x at x = 2*n*I*pi/(log(a) - log(b)) too, not at 0 alone
    equation = a**x - b**x
    assert solveset(Eq(equation, 0), x, Complexes).has(ImageSet)
    other = 2*I*pi/(log(a) - log(b))
    assert abs(complex(equation.subs(x, other).subs(a, 5).subs(b, 7).evalf())) < 1e-12


def test_issue_10864_depends_on_the_exponent() -> None:
    # sympy/sympy#31275 V270
    # x**(y*z) = x: {0, 1} at y*z = 4, {-1, 1} at y*z = -1, every real at y*z = 1
    equation = x**(y*z) - x
    _unsolved(solveset(Eq(equation, 0), x, Reals), equation, x, Reals)


def test_sum_of_logarithms_has_one_real_root() -> None:
    # sympy/sympy#31275 V271
    # at -sqrt(10) the sum of the logarithms is 2*I*pi, not 0
    equation = log(x - 3) + log(x + 3)
    found = solveset(Eq(equation, 0), x, Reals)
    assert found == FiniteSet(sqrt(10))
    assert abs(complex(equation.subs(x, -sqrt(10)).evalf()) - complex(0, 6.283185307179586)) < 1e-12
    assert abs(complex(equation.subs(x, sqrt(10)).evalf())) < 1e-12


def test_logarithm_of_a_power_with_a_complex_exponent() -> None:
    # sympy/sympy#31275 V272
    # log(x**y) = y*log(x) fails at x = E, y = 10*I: not every real x
    equation = log(x**y) - y*log(x)
    found = solveset(Eq(equation, 0), x, Reals)
    assert found != Reals
    _unsolved(found, equation, x, Reals)


def test_logarithmic_equations_of_uselogcombine() -> None:
    # sympy/sympy#31275 V273
    # the first one is an identity (1 - tanh(x) = 2/(exp(2*x) + 1)), the second one has a real root
    first = log(exp(2*x) + 1) + log(-tanh(x) + 1) - log(2)
    found = solveset(Eq(first, 0), x, Reals)
    assert found == Reals
    values = _values(solveset(Eq(log(8*x) - log(sqrt(x) + 1) - 2, 0), x, Reals))
    assert len(values) == 1 and abs(values[0] - 2.33501004422061599) < 1e-12
    exact = ((exp(2) + sqrt(32*exp(2) + exp(4)))/16)**2
    assert abs(values[0] - complex(exact.evalf(30)).real) < 1e-12


def test_issue_10426_solutions_are_compared() -> None:
    # sympy/sympy#31275 V274
    # sin(x + a) = sin(x): a = 2*n*pi - x + asin(sin(x)) or 2*n*pi - x + pi - asin(sin(x))
    found = solveset(Eq(sin(x + a) - sin(x), 0), a, Complexes)
    assert isinstance(found, Union) and len(found.sets) == 2
    constants: list[float] = []
    for part in found.sets:
        assert isinstance(part, ImageSet) and part.base_sets == (Integers,)
        k, = part.variables
        image = part.image
        assert isinstance(image, Expr)
        for point in (Rational(3, 10), Rational(17, 5)):
            value = image.subs(k, 2).subs(x, point)
            assert abs(complex((sin(point + value) - sin(point)).evalf())) < 1e-12
        constants.append(complex(image.subs(k, 0).subs(x, Rational(3, 10)).evalf()).real)
    # at x = 3/10 and n = 0: a = 0 and a = pi - 3/5
    constants.sort()
    assert abs(constants[0]) < 1e-12 and abs(constants[1] - (3.141592653589793 - 0.6)) < 1e-12


# ---------------------------------------------------------------------------
# systems

def test_trigonometric_system_keeps_its_coupling() -> None:
    # sympy/sympy#31275 V265
    # x + y = pi/2, sin(x) + sin(y) = 1: (pi/2 + 2*n*pi, -2*n*pi) and (2*n*pi, pi/2 - 2*n*pi), not
    # the product of two image sets, which contains (3*pi/2, -pi)
    # (since the solvers round, task SY, these two families: sin(x) + cos(x) = 1, that is sin(x + pi/4) =
    # sqrt(2)/2, whose complex solutions are x + pi/4 = pi/4 or 3*pi/4 plus 2*n*pi; it was the ConditionSet of
    # the system)
    found = solve([x + y - pi/2, sin(x) + sin(y) - 1], [x, y])
    assert isinstance(found, Union) and len(found.args) == 2
    points: list[Tuple] = []
    for part in found.args:
        assert isinstance(part, ImageSet) and part.base_sets == (Integers,)
        for k in range(-3, 4):
            point = part.image.subs(part.variables[0], Integer(k))
            assert isinstance(point, Tuple)
            u, v = as_expr(point.args[0]), as_expr(point.args[1])
            assert expand(u + v - pi/2) == 0
            assert expand(sin(u) + sin(v) - 1) == 0
            points.append(point)
    for wanted in ((pi/2, Integer(0)), (Integer(0), pi/2), (5*pi/2, -2*pi)):
        assert Tuple(*wanted) in points
    assert Tuple(3*pi/2, -pi) not in points


def test_transcendental_equation_in_two_real_unknowns() -> None:
    # sympy/sympy#31275 V266
    # x**2 = y**2*exp(-x) for real x, y: y = -+ |x|*exp(x/2), one answer for one call
    p, q = Symbol('x', real=True), Symbol('y', real=True)
    found = solve([p**2 - q**2/exp(p)], [p, q])
    assert isinstance(found, PointSet)
    assert set(found.points) == {Tuple(p, -exp(p/2)*Abs(p)), Tuple(p, exp(p/2)*Abs(p))}
    assert solve(p**2 - q**2/exp(p), q) == FiniteSet(-exp(p/2)*Abs(p), exp(p/2)*Abs(p))


def test_exponential_systems_are_not_solved_by_a_free_unknown() -> None:
    # sympy/sympy#31275 V275
    # 2**x + 2**y = 3, 4**x + 9**y = 5 has isolated solutions ((1, 0) is one): the family
    # (log(3 - 2**y)/log(2), y) leaves 0.1079... in the second equation at y = 1/3
    system = [2**x + 2**y - 3, 4**x + 9**y - 5]
    assert solve_system(system, [x, y]) is None
    assert [e.subs(x, 1).subs(y, 0) for e in system] == [0, 0]
    family = system[1].subs(x, log(3 - 2**y)/log(2)).subs(y, Rational(1, 3))
    assert abs(complex(family.evalf()) - 0.1079585756508646) < 1e-12


def test_issue_19814_has_no_free_unknown() -> None:
    # sympy/sympy#31275 V277
    # 2**m = 2**(2*n), 4*2**m = 2**(4*n) forces 2**(2*n) = 4: (2, 1) is a solution, (0, 0) is not
    system = [2**m - 2**(2*n), 4*2**m - 2**(4*n)]
    assert solve_system(system, [m, n]) is None
    assert [e.subs(m, 2).subs(n, 1) for e in system] == [0, 0]
    assert [e.subs(m, 0).subs(n, 0) for e in system] == [0, 3]


def test_issue_21890_has_the_origin() -> None:
    # sympy/sympy#31275 V278
    system = [4*x**3*y**4 - 2*y, 4*x**4*y**3 - 2*x]
    found = solve_system(system, [x, y])
    assert found is not None and len(found) == 4
    assert {x: Integer(0), y: Integer(0)} in found
    for solution in found:
        assert [expand(e.subs(y, solution[y]).subs(x, solution.get(x, x))) for e in system] == [0, 0]
    assert Tuple(Integer(0), Integer(0)) in solve(system, [x, y]).args


def test_wester_m39_has_sixteen_solutions() -> None:
    # sympy/sympy#31275 V299
    # the eliminant in z is (z - 1)*(3*z**2 - 2*z + 1)*(6*z**5 - 6*z**4 - 9*z**3 - 7*z**2 - 3*z - 1):
    # 2 + 4 + 10 solutions, not the 6 of the first two factors
    system = [x**2*y + 3*y*z - 4, -3*x**2*z + 2*y**2 + 1, 2*y*z**2 - z**2 - 1]
    found = solve(system, [x, y, z])
    assert isinstance(found, PointSet) and len(found) == 16
    points: set[tuple[complex, complex, complex]] = set()
    for point in found:
        u, v, w = (complex(e.evalf(30)) for e in point.args if isinstance(e, Expr))
        assert max(abs(u**2*v + 3*v*w - 4), abs(-3*u**2*w + 2*v**2 + 1), abs(2*v*w**2 - w**2 - 1)) < 1e-12
        points.add((complex(round(u.real, 8), round(u.imag, 8)), complex(round(v.real, 8), round(v.imag, 8)),
                    complex(round(w.real, 8), round(w.imag, 8))))
    assert len(points) == 16
    # the real one of the issue, outside SymPy's list
    assert any(abs(u - 0.5332) < 1e-4 and abs(v - 0.6172) < 1e-4 and abs(w - 2.0655) < 1e-4 for u, v, w in points)


def test_wester_n15_n16_by_cases() -> None:
    # sympy/sympy#31275 V300
    # the solutions in r depend on t: 0 <= r <= 1/(1 - cos(t)), and abs(r) < 3/(abs(sin(t))*(4 - cos(t))), and
    # every r where cos(t) = 1, sin(t) = 0
    for inequality in (Abs(2*r*(cos(t) - 1) + 1) <= 1, r**2*(cos(t) - 4)**2*sin(t)**2 < 9):
        found = solveset(inequality, r, Reals)
        assert not isinstance(found, ConditionSet)
        for angle in (Integer(0), pi/3, Integer(2), pi):
            at = found.subs(t, angle)
            assert isinstance(at, Set)
            for value in (Integer(-3), Rational(-1, 7), Integer(0), Rational(1, 2), Integer(1), Integer(5)):
                assert at.contains(value) == inequality.subs(t, angle).subs(r, value), (angle, value)