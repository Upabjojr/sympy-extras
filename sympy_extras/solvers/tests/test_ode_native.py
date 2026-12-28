"""Tests of the native symmetry method for ODEs
(:mod:`sympy_extras.solvers.ode`) on objects of the core; every solution
is checked by substitution into the equation (the residual simplified by
the native ``simplify``), not against the printed form."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Eq, Function, I, Integer, Ne, Rational, Symbol
from sympy_extras._special_values import condition_point
from sympy_extras.polys.complexrootof import CRootOf
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative
from sympy_extras.functions import Piecewise, besselj, cos, exp, hyper, log, sin, sqrt
from sympy_extras.settings import configure
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers.lie import JetSpace, Symmetry
from sympy_extras.solvers.linear_ode import has_integral
from sympy_extras.solvers.ode import (ReducedODE, canonical_coordinates, check_ode_solution, dsolve_lie,
    ode_symmetries, reduce_order, solve_ode)

x, k = Symbol('x'), Symbol('k')
y = Function('y')(x)


def _residual(equation: Expr, f: AppliedUndef, value: Expr) -> Expr:
    """The equation with ``f = value`` substituted, simplified."""
    replacements: dict[Basic, Basic] = {f: value}
    for d in equation.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == f:
            replacements[d] = value.diff(*d.variables)
    substituted = equation._xreplace_evaluated(replacements)
    assert isinstance(substituted, Expr)
    return simplify(substituted)


def _solves(equation: Expr, solution: Eq) -> bool:
    assert solution.lhs == y and isinstance(solution.rhs, Expr) and not solution.rhs.has(y), solution
    return _residual(equation, y, solution.rhs) == 0


def test_ode_symmetries() -> None:
    assert len(ode_symmetries(y.diff(x, 2), y)) == 8  # sl(3, R)
    [X] = ode_symmetries(y.diff(x, 2) + 2*y.diff(x)/x + y**5, y)
    assert X.generator() == 'x*d/dx - y/2*d/dy'
    [X] = ode_symmetries(y.diff(x) - y**2 - 1/x**2, y)
    assert X.generator() == 'x*d/dx - y*d/dy'


def test_canonical_coordinates() -> None:
    jets = JetSpace([y])
    u = jets.u[0]
    for xi, eta in ((Integer(1), Integer(0)), (Integer(0), u), (x, -u/2), (x, u)):
        found = canonical_coordinates(Symmetry(jets, [xi], [eta]))
        assert found is not None, (xi, eta)
        r, s = found
        # X r = 0 and X s = 1
        assert simplify(xi*r.diff(x) + eta*r.diff(u)) == 0
        assert simplify(xi*s.diff(x) + eta*s.diff(u) - 1) == 0
    assert canonical_coordinates(Symmetry(jets, [x], [-u/2])) == (sqrt(x)*u, log(x))
    assert canonical_coordinates(Symmetry(jets, [0], [0])) is None


def test_reduce_order() -> None:
    jets = JetSpace([y])
    u = jets.u[0]
    reduced = reduce_order(y.diff(x, 2) - y.diff(x)**2/y, y, Symmetry(jets, [0], [x*u]))
    assert isinstance(reduced, ReducedODE)
    assert reduced.r == x and reduced.s == log(u)/x
    v, r = reduced.v, reduced.variable
    assert reduced.ode == v.diff(r) + 2*v/r
    # first order: the reduced equation is a quadrature v = G(r)
    riccati = y.diff(x) - y**2 - 1/x**2
    [X] = ode_symmetries(riccati, y)
    reduced = reduce_order(riccati, y, X)
    assert reduced is not None and not reduced.ode.has(reduced.v.diff(reduced.variable))


def test_dsolve_lie() -> None:
    for equation in (y.diff(x, 2) - y.diff(x)**2/y, y.diff(x, 2) - y.diff(x)**2/y - y.diff(x)/x,
                     y.diff(x) + 2*x*y - x*exp(-x**2)):
        solutions = dsolve_lie(equation, y)
        assert solutions, equation
        for solution in solutions:
            assert _solves(equation, solution), (equation, solution)
    C1, C2 = Symbol('C1'), Symbol('C2')
    assert dsolve_lie(y.diff(x, 2) - y.diff(x)**2/y, y) == [Eq(y, exp(C1*x + C2))]
    # a quadrature which SymPy cannot evaluate is returned as an integral
    found = dsolve_lie(y.diff(x, 2) + 2*y.diff(x)/x + y**5, y, timeout=5)
    assert all(has_integral(s) for s in found)


def test_solve_ode() -> None:
    assert solve_ode(y.diff(x) - y, y) == [Eq(y, Symbol('C1')*exp(x))]
    equation = y.diff(x, 2) - y.diff(x)**2/y - y.diff(x)/x
    [solution] = solve_ode(equation, y)
    assert _solves(equation, solution)
    # the resonance at k = 1 gets its own case, checked there
    [cased] = solve_ode(y.diff(x) - k*y - exp(x), y)
    assert str(cased) == 'Eq(y(x), Piecewise(((C1 + x)*exp(x), Eq(k, 1)), (C1*exp(k*x) - exp(x)/(k - 1), True)))'


def test_check_ode_solution() -> None:
    C1, C2 = Symbol('C1'), Symbol('C2')
    assert check_ode_solution(y.diff(x) - y, Eq(y, C1*exp(x)), y)
    assert not check_ode_solution(y.diff(x) - y, Eq(y, C1*exp(2*x)), y)
    # the right-hand side alone, and the solution written the other way
    assert check_ode_solution(y.diff(x, 2) + y.diff(x), C1 + C2*exp(-x), y)
    assert check_ode_solution(Eq(y.diff(x), y), Eq(C1*exp(x), y), y)
    # an implicit solution, solved for y or differentiated
    assert check_ode_solution(y*y.diff(x) + x, Eq(x**2 + y**2, C1), y)
    # a relation which SymPy's solve gives up on is checked through its
    # derivative (checkodesol raises NotImplementedError; the verdict
    # was None)
    assert check_ode_solution((1 + cos(y))*y.diff(x) - 1, Eq(y + sin(y), x + C1), y) is True
    # the relation solved by LambertW was checked in that form only, which
    # simplify does not prove (None; checkodesol gives False); its
    # derivative proves it
    assert check_ode_solution(y.diff(x) - 1/(y*exp(y)), Eq(x - (y - 1)*exp(y), C1), y) is True
    assert check_ode_solution(y*y.diff(x) - x, Eq(x**2 + y**2, C1), y) is False


def test_solutions_with_cases_are_checked_by_branch() -> None:
    # dsolve's x**(3 - k)*(C1 + Piecewise((x**(k - 3)/(k - 3), Ne(k, 3)),
    # (log(x), True))) of x*y' + (k - 3)*y = 1 was not proved (the residual
    # of the whole Piecewise is not simplified to zero): solve_ode dropped
    # it for the implicit x*(y - 1/(k - 3))**(1/(k - 3)) = C1, undefined
    # at k = 3, where the equation is x*y' = 1
    C1 = Symbol('C1')
    equation = x*y.diff(x) + (k - 3)*y - 1
    good = Eq(y, x**(3 - k)*(C1 + Piecewise((x**(k - 3)/(k - 3), Ne(k, 3)), (log(x), True))))
    assert check_ode_solution(equation, good, y) is True
    # the branch used at k = 3 only (after Ne(k, 3)) is checked there
    wrong = Eq(y, x**(3 - k)*(C1 + Piecewise((x**(k - 3)/(k - 3), Ne(k, 3)), (2*log(x), True))))
    assert check_ode_solution(equation, wrong, y) is False
    [solution] = solve_ode(equation, y)
    assert solution.lhs == y and isinstance(solution.rhs, Expr) and not solution.rhs.has(y)
    for value in (Integer(3), Integer(2), Rational(7, 2)):
        at = solution.rhs._xreplace_evaluated({k: value})
        point = equation._xreplace_evaluated({k: value})
        assert isinstance(at, Expr) and not at.has(nan, zoo) and isinstance(point, Expr)
        assert _residual(point, y, at) == 0
    # cases nested in cases on k < 0 (erf and erfi): the implicit solution
    # which replaced dsolve's was undefined at k = 0, where y' + 2*x*y/(x**2
    # + 1) = 1 is y = (x**3/3 + x + C1)/(x**2 + 1)
    equation = y.diff(x) + (k*x + 2*x/(x**2 + 1))*y - 1
    [solution] = solve_ode(equation, y)
    assert solution.lhs == y and isinstance(solution.rhs, Expr) and not solution.rhs.has(y)
    at = solution.rhs._xreplace_evaluated({k: Integer(0)})
    point = equation._xreplace_evaluated({k: Integer(0)})
    assert isinstance(at, Expr) and not at.has(nan, zoo) and isinstance(point, Expr)
    assert _residual(point, y, at) == 0


def test_implicit_solutions_get_cases_of_the_parameters() -> None:
    # the homogeneous y' = 1 + 2*y/x + k*y**2/x**2 has an implicit solution
    # in sqrt(-1/(4*k - 1)) and 1/k, undefined at k = 1/4 and k = 0 where the
    # equation is defined: no case was made of an implicit solution
    equation = y.diff(x) - 1 - 2*y/x - k*y**2/x**2
    [found] = solve_ode(equation, y)
    assert found.rhs == 0
    for value in (Integer(0), Rational(1, 4), Integer(2)):
        relation = found.lhs._xreplace_evaluated({k: value})
        assert isinstance(relation, Expr) and not relation.has(nan, zoo) and relation.has(y)
        at = equation._xreplace_evaluated({k: value})
        assert isinstance(at, Expr)
        assert check_ode_solution(at, Eq(relation, 0), y) is True


def test_case_from_one_of_the_branches_at_the_point() -> None:
    # y' = y**3/x - 2*k*x*y at k = 0 is separable with the two branches
    # y = +-1/sqrt(-2*C1 - 2*log(x)): the case k = 0 of Bernoulli's
    # 1/sqrt((C1 - Ei(-2*k*x**2))*exp(2*k*x**2)) (Ei(0) there) was lost when
    # the solution at the point was not a single one; the branch nearest
    # to the generic solution is the case
    # (both branches y = +-1/sqrt(...) since Bernoulli's solution has them: it
    # had the branch 1/sqrt(...) alone, and each takes its own branch at k = 0)
    equation = y.diff(x) + 2*k*x*y - y**3/x
    solutions = solve_ode(equation, y)
    assert len(solutions) == 2
    cases: list[Expr] = []
    for solution in solutions:
        assert solution.lhs == y and isinstance(solution.rhs, Expr)
        for value in (Integer(0), Integer(1)):
            at = solution.rhs._xreplace_evaluated({k: value})
            point = equation._xreplace_evaluated({k: value})
            assert isinstance(at, Expr) and not at.has(nan, zoo) and isinstance(point, Expr)
            assert _residual(point, y, at) == 0
            assert at.has(Symbol('C1'))
            if value == 0:
                cases.append(at)
    assert cases[0] != cases[1] and (cases[0] + cases[1]).expand() == 0


def test_unproved_correct_solutions_are_not_rejected() -> None:
    # issue #25: SymPy's checkodesol answers False for these correct
    # solutions (residuals in hyper and besselj which simplify does not
    # reduce to zero); the verdict is None, False only for a residual
    # shown nonzero numerically. Since the ODE round (task OD) the
    # residuals in hyper are proved zero by the equations of the 2F1
    # (solvers.special_check): True
    a, b = Symbol('a'), Symbol('b')
    weber = (x**2)**Rational(3, 4)*exp(-x**2/2)*hyper((a/4 + Rational(3, 4),), (Rational(3, 2),), x**2)/sqrt(x)
    assert check_ode_solution(y.diff(x, 2) - (x**2 + a)*y, Eq(y, weber), y) is True
    kummer = x*y.diff(x, 2) - x*y.diff(x) - a*y
    assert check_ode_solution(kummer, Eq(y, x*hyper((a + 1,), (2,), x)), y) is True
    assert check_ode_solution(kummer, Eq(y, x*hyper((a + 2,), (2,), x)), y) is False
    bessel = sqrt(x)*x**(-a/2)*besselj(a/2 - Rational(1, 2), sqrt(b)*x)
    # (proved since the residual is first tried by the normal forms with its
    # symbols positive)
    assert check_ode_solution(x*y.diff(x, 2) + a*y.diff(x) + b*x*y, Eq(y, bessel), y) is True
    # without the numerical checks a wrong solution is not proved wrong
    assert check_ode_solution(y.diff(x) - y, Eq(y, Symbol('C1')*exp(2*x)), y) is False
    with configure(numerical_checks=False):
        assert check_ode_solution(y.diff(x) - y, Eq(y, Symbol('C1')*exp(2*x)), y) is None
    # an implicit solution which is not proved (no point of the relation
    # is sampled: it is linear in no symbol): unknown, not wrong
    cubic = Eq(x**2*y**2 + y**3 - x**3, 0)
    assert check_ode_solution(y.diff(x)*(2*x**2*y + 3*y**2) - 2*x*y**2 - 3*x**2, cubic, y,
                              solve_for_func=False) is None


def test_every_branch_of_an_implicit_solution_is_checked() -> None:
    # the old module read checkodesol(...)[0], which for a relation solved
    # into several branches is the first (verdict, residual) pair, a
    # nonempty tuple and always true: y**2 = x was a solution of
    # y' = 1/(2 sqrt(x)), whose branch y = -sqrt(x) is not
    assert not check_ode_solution(y.diff(x) - 1/(2*sqrt(x)), Eq(y**2, x), y)
    assert check_ode_solution(2*y*y.diff(x) - 1, Eq(y**2, x), y)


def test_implicit_solutions_are_checked() -> None:
    # relations which the native solve gives up on (or solves into
    # branches which simplify does not prove) were None, right or
    # wrong; they are checked through their derivatives now, a wrong one
    # shown wrong at a point of the relation
    C1, C2, a = Symbol('C1'), Symbol('C2'), Symbol('a')
    cases: list[tuple[Expr, Eq, bool]] = [
        ((1 + cos(y))*y.diff(x) + 1, Eq(y + sin(y), x + C1), False),
        ((5*y**4 + 1)*y.diff(x) - 1, Eq(y**5 + y, x + C1), True),
        ((5*y**4 + 1)*y.diff(x) - 2, Eq(y**5 + y, x + C1), False),
        ((1 + exp(y))*y.diff(x) - 2*x, Eq(y + exp(y), x**2 + C1), True),
        # a parameter of the equation in the relation
        ((1 + a*cos(y))*y.diff(x) - 1, Eq(y + a*sin(y), x + C1), True),
        ((1 + a*cos(y))*y.diff(x) - a, Eq(y + a*sin(y), x + C1), False),
        # the residual y' - y/x = C1*x/y - y/x vanishes modulo the
        # relation only
        (y.diff(x) - y/x, Eq(y**2, C1*x**2), True),
        (y.diff(x) - 2*y/x, Eq(y**2, C1*x**2), False),
        # second order: (y**2)'' = 0, and y'' = -exp(y)*y'**2/(1 + exp(y))
        (y*y.diff(x, 2) + y.diff(x)**2, Eq(y**2, C1*x + C2), True),
        (y*y.diff(x, 2) - y.diff(x)**2, Eq(y**2, C1*x + C2), False),
        ((1 + exp(y))*y.diff(x, 2) + exp(y)*y.diff(x)**2, Eq(y + exp(y), C1*x + C2), True),
        ((1 + exp(y))*y.diff(x, 2) - exp(y)*y.diff(x)**2, Eq(y + exp(y), C1*x + C2), False),
        # a relation without constants which is linear in no symbol: the
        # derivative proves it (solve gives three Cardano branches, and
        # their checks ran out of time: None)
        (y.diff(x)*(2*x**2*y + 3*y**2) + 2*x*y**2 - 3*x**2, Eq(x**2*y**2 + y**3 - x**3, 0), True),
    ]
    for ode, relation, verdict in cases:
        for solve_for_func in (True, False):
            assert check_ode_solution(ode, relation, y, solve_for_func=solve_for_func) is verdict, (ode, relation)
    # without the numerical checks a wrong relation is not shown wrong
    with configure(numerical_checks=False):
        assert check_ode_solution((1 + cos(y))*y.diff(x) + 1, Eq(y + sin(y), x + C1), y) is None
    # the branch y = -sqrt(x) of y**2 = x does not solve y' = 1/(2*sqrt(x));
    # the points sampled have y > 0, where the relation is right: unknown
    # without solving
    assert check_ode_solution(y.diff(x) - 1/(2*sqrt(x)), Eq(y**2, x), y, solve_for_func=False) is None


def test_characteristic_roots_where_the_formulas_of_cardano_and_ferrari_fail() -> None:
    # the bug: the general solutions of y'''' + 2*a*y' - 3*y = 0 and y''' + (2 - a - b)*y' + (5 - 3*a + 2*b)*y
    # = 0, written with Ferrari's and Cardano's roots of their characteristic polynomials, were nan at a = 0
    # and at a = 4, b = -2 (where those are x**4 - 3 and x**3 - 11), with no case: the zeros of the
    # coefficients of degree one of the depressed polynomials are cases now, the equation solved there
    # (and the characteristic polynomial (m - a - 1)**3 - 2, whose Cardano roots were nan for every real a,
    # the coefficient of its depressed cubic zero but not written 0: SymPy's roots too)
    from sympy_extras.core.logic import BooleanTrue
    a, b = Symbol('a'), Symbol('b')
    shifted = y.diff(x, 3) - (3*a + 3)*y.diff(x, 2) + (3*a**2 + 6*a + 3)*y.diff(x) - (a**3 + 3*a**2 + 3*a + 3)*y
    for equation, values in [(y.diff(x, 4) + 2*a*y.diff(x) - 3*y, {a: Integer(0)}),
                             (y.diff(x, 3) + (2 - a - b)*y.diff(x) + (5 - 3*a + 2*b)*y, {a: Integer(4), b: Integer(-2)}),
                             (shifted, {a: Integer(2)})]:
        [solution] = solve_ode(equation, y)
        assert isinstance(solution.rhs, Expr)
        rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
        branch = solution.rhs if not isinstance(solution.rhs, Piecewise) else \
            next(pair.expr for pair in solution.rhs.args if isinstance(pair.cond._xreplace_evaluated(rule), BooleanTrue))
        at_point = branch._xreplace_evaluated(rule)
        assert isinstance(at_point, Expr) and not at_point.has(nan, zoo), at_point
        specialised = equation._xreplace_evaluated(rule)
        assert isinstance(specialised, Expr)
        assert _residual(specialised, y, at_point) == 0
        assert {str(s) for s in at_point.free_symbols} >= {'C1', 'C2', 'C3'}


def _real_number(e: Expr) -> mpmath.mpf:
    """``e``, a real number, with 60 digits in mpmath."""
    value = e.evalf(60)
    assert not value.free_symbols and not value.has(I), e
    return mpmath.mpf(str(value))


def _check_constant_coefficient_case(coefficients: list[list[int]], case: Expr, point: Expr,
                                     discriminant: list[int]) -> None:
    """The case at ``a = point`` of the general solution of ``sum
    c_i(a)*y^(i) = 0`` (``c_i`` the polynomial ``coefficients[i]`` in
    ``a``, highest degree first): ``point`` is a real root of the
    ``discriminant`` of the characteristic polynomial (likewise), and
    each function multiplying a constant solves the equation there, by
    mpmath at 60 digits, their Wronskian not zero."""
    with mpmath.workdps(60):
        value = _real_number(point)
        roots = mpmath.polyroots(discriminant, maxsteps=200, extraprec=200)
        assert min(abs(r - value) for r in roots) < mpmath.mpf(10)**-40
        weights = [mpmath.polyval(c, value) for c in coefficients]
        constants = sorted([s for s in case.free_symbols if isinstance(s, Symbol) and s.name.startswith('C')],
                           key=lambda s: s.name)
        assert len(constants) == len(coefficients) - 1
        rows = []
        for constant in constants:
            g = case.diff(constant)
            derivatives = [_real_number(g.diff(x, i).xreplace({x: Rational(7, 5)}) if i else
                                        g.xreplace({x: Rational(7, 5)})) for i in range(len(coefficients))]
            rows.append(derivatives[:-1])
            residual = mpmath.fsum(w*d for w, d in zip(weights, derivatives))
            scale = max(abs(w*d) for w, d in zip(weights, derivatives))
            assert abs(residual) < scale*mpmath.mpf(10)**-45, (g, residual)
        assert abs(mpmath.det(mpmath.matrix(rows))) > mpmath.mpf(10)**-10


def _equation(coefficients: list[list[int]], a: Symbol) -> Expr:
    total: Expr = Integer(0)
    for i, c in enumerate(coefficients):
        weight: Expr = Integer(0)
        for k, n in enumerate(reversed(c)):
            weight = weight + Integer(n)*a**k
        total = total + weight*(y.diff(x, i) if i else y)
    return total


def test_double_characteristic_root_at_an_irrational_point() -> None:
    a = Symbol('a')
    # y''' + (a - 1)*y' + y = 0: the bug was that the double root at a = 1 - 3*2**(1/3)/2 (the discriminant
    # -4*a**3 + 12*a**2 - 12*a - 23 zero) had no case: the Jacobian of the Cardano roots, which finds the
    # point, took longer than the budget of the candidates, and the generic solution lost a constant there
    coefficients = [[1], [1, -1], [0], [1]]
    solutions = solve_ode(_equation(coefficients, a), y)
    assert len(solutions) == 1 and isinstance(solutions[0].rhs, Piecewise)
    pair = solutions[0].rhs.args[0]
    point = condition_point(pair.cond)
    assert point is not None and list(point) == [a]
    _check_constant_coefficient_case(coefficients, pair.expr, point[a], [-4, 12, -12, -23])
    # y''' + a*y'' + y' + y = 0: the double root at the real root of 4*a**3 - a**2 - 18*a + 31, no small
    # radical, a CRootOf; the points of CRootOf were left out of the cases of ODEs, which then had none
    coefficients = [[1], [1], [1, 0], [1]]
    solutions = solve_ode(_equation(coefficients, a), y)
    assert len(solutions) == 1 and isinstance(solutions[0].rhs, Piecewise)
    found = 0
    for pair in solutions[0].rhs.args[:-1]:
        point = condition_point(pair.cond)
        assert point is not None and list(point) == [a]
        if point[a].has(CRootOf):
            found += 1
            _check_constant_coefficient_case(coefficients, pair.expr, point[a], [-4, 1, 18, -31])
    assert found == 1
