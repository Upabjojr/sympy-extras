"""Tests of the cases of the isolated values of the parameters of ODEs
(:mod:`sympy_extras.solvers._special_values`): each case is checked by
substitution into the equation at its point, and the solution there must
be general (its Jacobian with respect to the constants not zero)."""
from __future__ import annotations

from sympy import Derivative, Eq, Function, Integer, Or, Piecewise, Rational, exp, simplify, sin, sqrt, symbols
from sympy.core.basic import Basic
from sympy.core.expr import Expr
from sympy.core.symbol import Symbol

from sympy_extras._special_values_sympy import Point, condition_point
from sympy_extras._typing_sympy import as_boolean, as_expr, free_symbols, sorted_symbols
from sympy_extras.solvers.first_order_sympy import dsolve_first_order, riccati_ode
from sympy_extras.solvers.kovacic_sympy import dsolve_kovacic
from sympy_extras.solvers.linear_ode_sympy import dsolve_linear
from sympy_extras.solvers.second_order_sympy import dsolve_second_order
from sympy_extras.solvers.ode_sympy import solve_ode
from sympy_extras.solvers._special_values_sympy import solution_jacobian

x, k, a, b, c = symbols('x k a b c')
C1, C2 = symbols('C1 C2')
y = Function('y')(x)


def _cases(value: Expr) -> list[tuple[Expr, Point]]:
    """The cases of a value, with their points (the generic one, last,
    with the empty point)."""
    if not isinstance(value, Piecewise):
        return [(value, {})]
    cases: list[tuple[Expr, Point]] = []
    for pair in value.args:
        condition = as_boolean(pair.args[1])
        disjuncts = condition.args if isinstance(condition, Or) else (condition,)
        for disjunct in disjuncts:
            point = condition_point(as_boolean(disjunct))
            assert point is not None, condition
            cases.append((as_expr(pair.args[0]), point))
    return cases


def _solves(equation: Expr, solution: Expr) -> bool:
    return simplify(equation.subs(y, solution).doit()) == 0


def _general(solution: Expr, constants: list[Symbol]) -> bool:
    return simplify(solution_jacobian(solution, constants, x)) != 0


def _check_solution(equation: Expr, solutions: list[Eq], points: list[Point]) -> None:
    """The only solution has the cases of the ``points`` (and no other),
    each a general solution of the equation at its point."""
    assert len(solutions) == 1 and solutions[0].lhs == y
    cases = _cases(as_expr(solutions[0].rhs))
    assert sorted((point for _, point in cases if point), key=str) == sorted(points, key=str)
    for value, point in cases:
        at = as_expr(equation.xreplace(point))
        constants = sorted_symbols(free_symbols(value) - free_symbols(at))
        assert _solves(at, value), (value, point)
        assert _general(value, constants), (value, point)


def _check_basis(equation: Expr, basis: list[Expr], points: list[Point]) -> None:
    """The ``i``-th functions of the cases of every point are a basis of the
    equation at the point."""
    found: list[Point] = []
    for function in basis:
        for _, point in _cases(function):
            if point and point not in found:
                found.append(point)
    assert sorted(found, key=str) == sorted(points, key=str)
    for point in found + [{}]:
        at = as_expr(equation.xreplace(point))
        functions = [_value_at(function, point) for function in basis]
        for function in functions:
            assert _solves(at, function), (function, point)
        combination = as_expr(sum((c*g for c, g in zip(symbols('D1:%d' % (len(basis) + 1)), functions)), Rational(0)))
        assert _general(combination, list(symbols('D1:%d' % (len(basis) + 1)))), (functions, point)


def _value_at(function: Expr, point: Point) -> Expr:
    """The value of a function with cases taken at a point (the generic one
    for the empty point)."""
    for value, case in _cases(function):
        if case == point or not case:
            return value
    raise AssertionError(point)


def test_resonance_of_a_first_order_equation() -> None:
    equation = as_expr(y.diff(x) - k*y - exp(x))
    # the bug: the only answer was C1*exp(k*x) - exp(x)/(k - 1), which
    # divides by zero at k = 1, where the solution is (C1 + x)*exp(x)
    _check_solution(equation, solve_ode(equation, y), [{k: Integer(1)}])
    assert solve_ode(equation, y, special_values=False) == [Eq(y, C1*exp(k*x) - exp(x)/(k - 1))]


def test_resonance_and_a_repeated_root_of_a_second_order_equation() -> None:
    equation = as_expr(y.diff(x, 2) + k**2*y - sin(x))
    # the bug: C1*exp(-I*k*x) + C2*exp(I*k*x) + sin(x)/(k**2 - 1) only,
    # undefined at k = 1 and k = -1 (resonance) and no longer general at
    # k = 0 (a double characteristic root: the two exponentials are 1),
    # where the solution is C1 + C2*x - sin(x)
    _check_solution(equation, solve_ode(equation, y), [{k: Integer(-1)}, {k: Integer(0)}, {k: Integer(1)}])


def test_a_repeated_characteristic_root_without_a_division_by_zero() -> None:
    equation = as_expr(y.diff(x, 2) - (a + b)*y.diff(x) + a*b*y)
    # the bug: C1*exp(a*x) + C2*exp(b*x) only, defined everywhere but a
    # one-parameter family at a = b (the Wronskian (b - a)*exp((a + b)*x)
    # vanishes), where the solution is (C1 + C2*x)*exp(b*x)
    _check_solution(equation, solve_ode(equation, y), [{a: b}])
    _check_basis(equation, dsolve_linear(equation, y), [{a: b}])
    # the Liouvillian solutions have the Wronskian's factor under a root,
    # sqrt(a**2 - 2*a*b + b**2)
    kovacic = dsolve_kovacic(equation, y)
    assert kovacic is not None
    _check_basis(equation, kovacic, [{a: b}])
    # (a division by zero at a = b in the solution of the linearisation)
    second = dsolve_second_order(equation, y)
    assert second is not None
    _check_solution(equation, [s for s in second if isinstance(s, Eq)], [{a: b}])


def test_euler_equation_with_a_repeated_indicial_root() -> None:
    equation = as_expr(x**2*y.diff(x, 2) + a*x*y.diff(x) + 4*y)
    # the bug: the solutions x**r for the roots of r**2 + (a - 1)*r + 4,
    # which coincide at a = -3 (r = 2) and a = 5 (r = -2), where the
    # second solution is x**r*log(x)
    _check_basis(equation, dsolve_linear(equation, y), [{a: Integer(-3)}, {a: Integer(5)}])
    general = as_expr(x**2*y.diff(x, 2) + a*x*y.diff(x) + b*y)
    _check_basis(general, dsolve_linear(general, y), [{b: a**2/4 - a/2 + Rational(1, 4)}])


def test_the_constant_of_a_riccati_solution_disappears() -> None:
    equation = as_expr(y.diff(x) + y**2 + k/x**2)
    # the bug: the solution through the Euler equation u'' + k*u/x**2 = 0
    # had no case for k = 1/4, where its two solutions coincide and the
    # constant C1 of -(u1' + C1*u2')/(u1 + C1*u2) disappears
    solution = riccati_ode(equation, y)
    assert isinstance(solution, Eq)
    _check_solution(equation, [solution], [{k: Rational(1, 4)}])
    first = dsolve_first_order(equation, y)
    assert isinstance(first, Eq)
    _check_solution(equation, [first], [{k: Rational(1, 4)}])


def test_no_case_where_the_order_drops() -> None:
    # C1 + C2*exp(-x/k) is undefined at k = 0, where the equation is y' = 0
    # of the first order: a singular perturbation, no specialisation of the
    # family, which gets no case
    equation = as_expr(k*y.diff(x, 2) + y.diff(x))
    solutions = solve_ode(equation, y)
    assert len(solutions) == 1 and not isinstance(solutions[0].rhs, Piecewise)


def test_problems_without_parameters_are_unchanged() -> None:
    solutions: list[Basic] = list(solve_ode(y.diff(x, 2) + y, y))
    assert len(solutions) == 1 and not solutions[0].has(Piecewise)


def _check_solutions(equation: Expr, solutions: list[Eq], points: list[Point]) -> None:
    """Each solution (each branch) has the cases of the ``points``, each a
    general solution of the equation at its point."""
    assert solutions
    for solution in solutions:
        _check_solution(equation, [solution], points)


def test_each_branch_gets_the_cases() -> None:
    equation = as_expr(y.diff(x) - k*(y + 1/y)/x)
    # the bug: y = +-sqrt(exp(2*k*(C1 + log(x))) - 1) had no case at k = 0,
    # where both branches are y = 0, no general solution of y' = 0 (y = C1):
    # the cases were made for a single explicit solution only
    solutions = solve_ode(equation, y)
    assert len(solutions) == 2
    _check_solutions(equation, solutions, [{k: Integer(0)}])


def test_riccati_point_solved_through_the_basis_of_dsolve_linear() -> None:
    equation = as_expr(y.diff(x) - x*y**2 - (k + 1)*y + (k + 2)/(x + 1))
    # the bug: the general solution in Ei((k + 3)*(x + 1)) is undefined at
    # k = -3 and got no case: the Riccati solver failed there, the only
    # special solution of the linearised equation (a hyper of x + 1) being
    # kept although dsolve_linear finds two, (x + 1)*exp(-x) and
    # (x + 1)*(log(x + 1) + 1/(x + 1))*exp(-x)
    solution = riccati_ode(equation, y)
    assert isinstance(solution, Eq)
    value = as_expr(solution.rhs)
    assert isinstance(value, Piecewise)
    assert [point for _, point in _cases(value) if point] == [{k: Integer(-3)}]
    at = as_expr(equation.xreplace({k: Integer(-3)}))
    case = as_expr(value.args[0].args[0])
    assert _solves(at, case) and _general(case, [C1])


def test_linear_equation_whose_solution_at_the_point_is_implicit() -> None:
    equation = as_expr(y.diff(x) - x + (k*x + 1)*y)
    # the bug: the solution in erfi was undefined at k = 0 and got no case,
    # the solution there (y' = x - y) being the implicit x + log(x - y - 1)
    # = C1 of the first order solvers, which is now inverted (and the
    # classical linear hint tried first)
    solution = dsolve_first_order(equation, y)
    assert isinstance(solution, Eq)
    _check_solution(equation, [solution], [{k: Integer(0)}])


def _check_points_among(equation: Expr, solutions: list[Eq], points: list[Point]) -> None:
    """The only solution has a case for each of the ``points`` (and maybe
    others), each case a general solution of the equation at its point."""
    assert len(solutions) == 1 and solutions[0].lhs == y
    cases = _cases(as_expr(solutions[0].rhs))
    listed = [point for _, point in cases if point]
    for point in points:
        assert point in listed, (point, listed)
    for value, point in cases:
        at = as_expr(equation.xreplace(point))
        constants = sorted_symbols(free_symbols(value) - free_symbols(at))
        assert len(constants) == max(d.derivative_count for d in at.atoms(Derivative))
        assert _solves(at, value) or _solves_at_samples(at, value), (value, point)
        assert _general(value, constants), (value, point)


def _solves_at_samples(equation: Expr, solution: Expr) -> bool:
    """The residual of ``y = solution`` negligible (to 30 digits, beside
    its terms) at two sample points of ``x``, the constants and the
    parameters (simplify does not reduce powers of ``x`` with symbolic
    exponents)."""
    residual = as_expr(equation.subs(y, solution).doit())
    others = sorted_symbols(free_symbols(residual) - {x})
    for shift in (0, 1):
        values: dict[Basic | complex, Expr | complex] = {s: Rational(3 + 2*i + shift, 7 + i) for i, s in enumerate(others)}
        values[x] = Rational(13 + shift, 5)
        at = as_expr(residual.subs(values))
        size = max([abs(as_expr(t.subs(values)).evalf(40)) for t in residual.expand().args] + [Integer(1)])
        if not abs(at.evalf(40)) < size*Rational(1, 10**30):
            return False
    return True


def test_double_root_where_the_coefficient_of_the_solved_parameter_vanishes() -> None:
    equation = as_expr(a*y.diff(x, 2) + b*y.diff(x) + c*y)
    # the bug: the discriminant b**2 - 4*a*c gave the case a = b**2/(4*c)
    # only; at b = c = 0 the generic C1*exp(r1*x) + C2*exp(r2*x) is
    # C1 + C2, one constant, where the solution of a*y'' = 0 is C1 + C2*x
    _check_points_among(equation, solve_ode(equation, y), [{b: Integer(0), c: Integer(0)}])


def test_double_root_under_a_root_of_a_reducible_discriminant() -> None:
    equation = as_expr(y.diff(x, 2) + b*y.diff(x) + k**2*y - exp(x/2))
    # the bug: the Wronskian sqrt(b**2 - 4*k**2) was not factored under
    # its root, and the double roots at b = 2*k and b = -2*k got no case
    # (the generic solution there has one constant)
    _check_points_among(equation, solve_ode(equation, y), [{b: 2*k}, {b: -2*k}])


def test_resonance_found_within_the_budget_of_the_cases() -> None:
    equation = as_expr(a*y.diff(x, 2) + 2*y.diff(x) + k*y - exp(x/2))
    # the bug: the particular solution 4*exp(x/2)/(a + 4*k + 4) is undefined
    # at a = -4*k - 4, whose equation took variation of parameters and
    # simplifications longer than the budget of the cases: no case; the
    # constant coefficients now take undetermined coefficients
    _check_points_among(equation, solve_ode(equation, y), [{a: -4*k - 4}])


def test_double_root_on_a_quadratic_split_over_a_real_field() -> None:
    equation = as_expr(3*y.diff(x, 2) + b*y.diff(x) + k**2*y - x**3 + 3)
    # the bug: the discriminant b**2 - 12*k**2 is irreducible over the
    # rationals, and the double roots at b = 2*sqrt(3)*k, b = -2*sqrt(3)*k
    # got no case
    _check_points_among(equation, solve_ode(equation, y), [{b: 2*sqrt(3)*k}, {b: -2*sqrt(3)*k}])


def test_euler_double_root_at_irrational_values() -> None:
    equation = as_expr(a*x**2*y.diff(x, 2) - x*y.diff(x) - 2*y - x**Rational(3, 2))
    # the bug: the indicial roots coincide at a = -5 + 2*sqrt(6) and a = -5
    # - 2*sqrt(6); the equation there (irrational coefficients) took
    # variation of parameters and its check longer than the budget: no case
    points = [{a: -5 + 2*sqrt(6)}, {a: -5 - 2*sqrt(6)}, {a: Rational(14, 3)}]
    _check_points_among(equation, solve_ode(equation, y), points)


def test_euler_resonance_at_a_rational_function_of_a_parameter() -> None:
    equation = as_expr(a*x**2*y.diff(x, 2) + 2*k*x*y.diff(x) - k*y - x**k)
    # the bug: the particular solution x**k/(k*(a*k - a + 2*k - 1)) is
    # undefined at a = (1 - 2*k)/(k - 1), which was not known real (k - 1
    # may vanish) and whose denominator expand did not find zero: no case
    _check_points_among(equation, solve_ode(equation, y), [{a: (1 - 2*k)/(k - 1)}, {k: Integer(0)}])


def test_euler_resonances_with_three_parameters() -> None:
    n = symbols('n')
    equation = as_expr(a*x**2*y.diff(x, 2) + b*x*y.diff(x) - n*(n + 1)*y - x**2)
    # the bug: x**2/(2*a + 2*b - n**2 - n) had no case at a = -b + n**2/2 +
    # n/2: the check of the solution there by simplify took 20 seconds
    _check_points_among(equation, solve_ode(equation, y), [{a: -b + n**2/2 + n/2}])
    equation = as_expr(a*x**2*y.diff(x, 2) + x*(1 - 2*k)*y.diff(x) + y - 1/sqrt(x))
    # (the right-hand side -3/(4*k*sqrt(x) + 2*sqrt(x)) of the equation at the
    # point is now read as a power of x)
    _check_points_among(equation, solve_ode(equation, y), [{a: -4*k/3 - Rational(2, 3)}])


def test_triple_root_of_a_fourth_order_equation_within_the_budget() -> None:
    equation = as_expr(y.diff(x, 4) + (k - 3)*y.diff(x, 3) + (3 - 3*k)*y.diff(x, 2) + (3*k - 1)*y.diff(x)
                       - k*y - sin(x))
    # the bug: the equation at k = -1 (the root -k is the triple root 1 of
    # the others, a fourth power) took variation of parameters the whole
    # budget of the cases: no case, the generic solution lost a constant
    _check_points_among(equation, solve_ode(equation, y), [{k: Integer(-1)}])


def test_euler_resonance_at_irrational_values() -> None:
    n = symbols('n')
    equation = as_expr(-x**2*y.diff(x, 2)/2 + 3*x*y.diff(x) - n*(n + 1)*y - x**2)
    # the bug: -x**2/(n**2 + n - 5) was not seen undefined at n = -1/2 +
    # sqrt(21)/2 and n = -1/2 - sqrt(21)/2 (the denominator not expanded at
    # irrational values): only the double roots had cases
    points = [{n: -Rational(1, 2) + sqrt(21)/2}, {n: -Rational(1, 2) - sqrt(21)/2}]
    _check_points_among(equation, solve_ode(equation, y), points)


def test_each_branch_gets_its_own_branch_at_the_point() -> None:
    equation = as_expr(y.diff(x) - y**3/x - 2*k*x*y)
    # the bug: Bernoulli's solution was y = 1/sqrt(v) alone (without -1/sqrt(v)); with both branches, both got
    # the case 1/sqrt(-2*C1 - 2*log(x)) at k = 0 (the two branches there at the same distance from them), and
    # the branch -1/sqrt(...) was missing at k = 0
    solutions = solve_ode(equation, y)
    assert len(solutions) == 2
    at = as_expr(equation.xreplace({k: Integer(0)}))
    cases = [_value_at(as_expr(s.rhs), {k: Integer(0)}) for s in solutions]
    assert simplify(cases[0] + cases[1]) == 0 and cases[0] != 0
    for case in cases:
        assert _solves(at, case) and _general(case, [C1])
