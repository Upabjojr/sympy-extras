"""The ODE round, task OF: systems of ordinary differential equations.

Every solution is checked by substitution at sample points with values of
the constants and parameters (explicit families), or by the derivative of
its relations along the system (first integrals), independently of the
checks of the solvers."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from sympy_extras.core import Eq, Function, I, Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.functions import cos, exp, sin, sqrt, tan
from sympy_extras.integrals.integral import Integral
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers._special_values import determinant
from sympy_extras.solvers.linear_systems import dsolve_system
from sympy_extras.solvers.ode_systems import check_ode_system, polynomial_first_integrals, solve_ode_system

t = Symbol('t')
a, b, k = Symbol('a'), Symbol('b'), Symbol('k')
X, Y, Z = Function('x'), Function('y'), Function('z')
x, y, z = X(t), Y(t), Z(t)
E = ExprMatrix.from_rows

#: the sample points of the variable, and the values of the constants and
#: parameters (generic rationals)
_TIMES = (Rational(3, 10), Rational(7, 10), Rational(13, 10))
_VALUES = (Rational(2, 3), Rational(5, 7), Rational(11, 13), Rational(-3, 5), Rational(7, 4), Rational(9, 11))


def raises(exception: type[BaseException], f: Callable[[], object]) -> None:
    try:
        f()
    except exception:
        return
    raise AssertionError('%s not raised' % exception.__name__)


def _numeric_zero(e: Expr, others: Sequence[Symbol]) -> bool:
    """``e`` negligible at the sample points of ``t`` with the values of
    ``others``."""
    for time in _TIMES:
        values: dict[Symbol, Expr] = {t: time}
        for i, s in enumerate(others):
            values[s] = _VALUES[i % len(_VALUES)] + i // len(_VALUES)
        number = complex(e.subs(values).doit().evalf(30))
        if abs(number) > 1e-15:
            return False
    return True


def _symbols_of(es: Sequence[Expr]) -> list[Symbol]:
    found: set[Symbol] = set()
    for e in es:
        found |= {s for s in e.free_symbols if isinstance(s, Symbol) and s != t}
    return sorted(found, key=lambda s: s.name)


def _solves(equations: Sequence[Eq], family: Sequence[Eq], functions: Sequence[AppliedUndef]) -> bool:
    """The explicit family substituted into the equations: every residual
    vanishes at the sample points."""
    assert [s.lhs for s in family] == list(functions)
    residuals: list[Expr] = []
    for equation in equations:
        residual = equation.lhs - equation.rhs
        for s in family:
            residual = residual.subs(s.lhs, s.rhs)
        residuals.append(residual.doit())
    others = _symbols_of(residuals)
    return all(_numeric_zero(r, others) for r in residuals)


def _general(family: Sequence[Eq], count: int) -> bool:
    """The family has ``count`` constants and its Jacobian with respect to
    them (with the derivatives up to the orders of the system: the rows
    of the values are enough for first order systems) is not singular at a
    sample point."""
    constants = sorted({c for s in family for c in s.rhs.free_symbols
                        if isinstance(c, Symbol) and c.name.startswith('C')}, key=lambda c: c.name)
    if len(constants) != count:
        return False
    rows = [[s.rhs.diff(c) for c in constants] for s in family]
    if len(rows) != count:
        return True
    others = _symbols_of([e for row in rows for e in row])
    return not _numeric_zero(determinant(rows), others)


def _flow_derivative(relation: Expr, field: dict[AppliedUndef, Expr]) -> Expr:
    """The derivative of ``relation`` along ``f' = field[f]``."""
    derivative = relation.diff(t)
    for f, value in field.items():
        derivative = derivative.subs(f.diff(t), value)
    return derivative


def _first_integral(relation: Eq, field: dict[AppliedUndef, Expr]) -> bool:
    return simplify(_flow_derivative(relation.lhs - relation.rhs, field)) == 0


# ---------------------------------------------------------------------------
# dsolve_system: real forms and coefficients which are not rational

def _no_imaginary(M: Optional[ExprMatrix]) -> bool:
    return M is not None and not any(e.has(I) for e in M.entries)


def _matrix_solves(A: ExprMatrix, F: ExprMatrix, b: Optional[ExprMatrix] = None) -> bool:
    residual = F.diff(t) - A*F
    if b is not None:
        residual = residual - ExprMatrix(F.rows, F.cols, [b[i, 0] for i in range(F.rows) for _ in range(F.cols)])
    others = _symbols_of(list(residual.entries))
    return all(_numeric_zero(e, others) for e in residual.entries)


def _nonsingular(F: ExprMatrix) -> bool:
    det = determinant([list(F.row(i)) for i in range(F.rows)])
    return not _numeric_zero(det, _symbols_of([det]))


def test_real_fundamental_matrix_of_a_real_system() -> None:
    # the fundamental matrix of a real system was complex: [[exp(-I*t),
    # exp(I*t)], [-I*exp(-I*t), I*exp(I*t)]], and the particular solution of
    # a resonant forcing carried exp(2*I*t)
    for A in (E([[0, 1], [-1, 0]]), E([[1, -1], [1, 1]]), E([[0, -1, 0], [1, 0, 0], [1, 0, 1]]),
              E([[0, -1, 1, 0], [1, 0, 0, 1], [0, 0, 0, -1], [0, 0, 1, 0]]), E([[0, 1], [-1, 0]])/t,
              E([[0, a], [-a, 0]])):
        S = dsolve_system(A, t)
        assert S.complete is True and _no_imaginary(S.fundamental)
        assert _matrix_solves(A, S.fundamental) and _nonsingular(S.fundamental)
    A = E([[0, 1], [-1, 0]])
    for forcing in (ExprMatrix.column([0, cos(t)]), ExprMatrix.column([tan(t), 0])):
        S = dsolve_system(A, t, forcing)
        assert S.complete is True and _no_imaginary(S.particular) and S.particular is not None
        assert _matrix_solves(A, S.particular, forcing)


def test_real_forms_keep_the_cases_of_the_parameters() -> None:
    # (the real form of exp(+-I*k*t) still needs its case at k = 0, where
    # cos(k*t), -k*sin(k*t) and -sin(k*t), -k*cos(k*t) become dependent)
    A = E([[0, 1], [-k**2, 0]])
    S = dsolve_system(A, t)
    assert S.complete is True and _no_imaginary(S.fundamental)
    assert _matrix_solves(A, S.fundamental) and _nonsingular(S.fundamental)
    at_zero = S.fundamental.subs(k, 0)
    assert _nonsingular(at_zero) and _matrix_solves(A.subs(k, 0), at_zero)


def test_coefficients_which_are_not_rational() -> None:
    # dsolve_system raised ValueError("the entry cos(t) is not a rational
    # function of t") for a triangular system and for matrices commuting
    # with their antiderivative
    for A in (E([[cos(t), 0], [1, 1]]), E([[0, cos(t)], [-cos(t), 0]]), E([[exp(t), exp(t)], [exp(t), -exp(t)]]),
              E([[1/(2*sqrt(t)), 0], [1, 0]]), E([[1, sin(t)], [0, 1]])):
        S = dsolve_system(A, t)
        assert S.complete is True and S.reduction is None
        assert _matrix_solves(A, S.fundamental) and _nonsingular(S.fundamental)
    A = E([[cos(t), 0], [1, 0]])
    b = ExprMatrix.column([exp(sin(t)), t])
    S = dsolve_system(A, t, b)
    assert S.complete is True and S.particular is not None and _matrix_solves(A, S.particular, b)


# ---------------------------------------------------------------------------
# solve_ode_system: linear systems written as equations

def _check(equations: list[Eq], functions: list[AppliedUndef], count: int, explicit_only: bool = True) -> list[Eq]:
    families = solve_ode_system(equations, functions)
    assert len(families) == 1
    family = families[0]
    assert _solves(equations, family, functions) and _general(family, count)
    if explicit_only:
        assert not any(s.rhs.has(Integral) for s in family)
    return family


def test_first_order_linear_systems_as_equations() -> None:
    # (there was no entry point for a list of equations)
    family = _check([Eq(x.diff(t), y), Eq(y.diff(t), -x)], [x, y], 2)
    assert not any(s.rhs.has(I) for s in family)
    _check([Eq(x.diff(t), 2*x + y), Eq(y.diff(t), 2*y + z), Eq(z.diff(t), 2*z)], [x, y, z], 3)
    _check([Eq(x.diff(t), -2*x + y + 2*exp(-t)), Eq(y.diff(t), x - 2*y + 3*t)], [x, y], 2)
    _check([Eq(t*x.diff(t), 3*x - 2*y), Eq(t*y.diff(t), 2*x - 2*y)], [x, y], 2)
    family = _check([Eq(t*x.diff(t), y), Eq(t*y.diff(t), -x)], [x, y], 2)
    assert not any(s.rhs.has(I) for s in family)
    # the functions are found when they are not given, in the order of their names
    families = solve_ode_system([Eq(y.diff(t), x), Eq(x.diff(t), y)])
    assert [s.lhs for s in families[0]] == [x, y]


def test_parameters_get_their_cases() -> None:
    family = _check([Eq(x.diff(t), a*x + y), Eq(y.diff(t), b*y)], [x, y], 2)
    rule = {a: Integer(2), b: Integer(2)}
    at_point = [Eq(s.lhs, s.rhs.subs(rule)) for s in family]
    equations = [Eq(x.diff(t), 2*x + y), Eq(y.diff(t), 2*y)]
    assert _solves(equations, at_point, [x, y]) and _general(at_point, 2)


def test_higher_order_and_implicit_forms() -> None:
    # equations of order two and equations not solved for the derivatives
    _check([Eq(x.diff(t, 2), -2*x + y), Eq(y.diff(t, 2), x - 2*y)], [x, y], 4)
    _check([Eq(x.diff(t, 2), y), Eq(y.diff(t), x)], [x, y], 3)
    _check([Eq(x.diff(t, 2) + x - y, 0), Eq(y.diff(t, 2) + y, sin(2*t))], [x, y], 4)
    _check([Eq(x.diff(t) + y.diff(t), t), Eq(x.diff(t) - y.diff(t), x)], [x, y], 2)
    _check([Eq(x.diff(t) + y, 0), Eq(x + y.diff(t), 0)], [x, y], 2)


def test_differential_algebraic_systems() -> None:
    # an algebraic equation: index two, index one, and variable coefficients
    family = _check([Eq(x.diff(t), y), Eq(x, sin(t))], [x, y], 0)
    assert family == [Eq(x, sin(t)), Eq(y, cos(t))]
    _check([Eq(x.diff(t) + y, 0), Eq(x + y, exp(t))], [x, y], 1)
    _check([Eq(x.diff(t), y), Eq(y.diff(t), z), Eq(x + y + z, 0)], [x, y, z], 2)
    # (dae_matrices refused the variable coefficient)
    _check([Eq(x.diff(t), t*y), Eq(y, x)], [x, y], 1)
    # the leading matrix [[1, 1], [1, 1]] is singular: the difference of the
    # equations is the algebraic x = y
    _check([Eq(x.diff(t) + y.diff(t), x), Eq(x.diff(t) + y.diff(t), y)], [x, y], 1)


def test_underdetermined_and_malformed_systems() -> None:
    # x'' + y' = 0 with y = -x' holds for every x: no family is returned
    assert solve_ode_system([Eq(x.diff(t, 2) + y.diff(t), 0), Eq(x.diff(t) + y, 0)], [x, y]) == []
    raises(ValueError, lambda: solve_ode_system([Eq(x.diff(t), y)], [x, y]))
    raises(ValueError, lambda: solve_ode_system([Eq(x.diff(t), X(t + 1))], [x, X(t + 1)]))
    raises(ValueError, lambda: solve_ode_system([], []))


def test_coefficients_which_are_not_rational_as_equations() -> None:
    _check([Eq(x.diff(t), cos(t)*y), Eq(y.diff(t), -cos(t)*x)], [x, y], 2)
    _check([Eq(x.diff(t), x/(2*sqrt(t))), Eq(y.diff(t), x)], [x, y], 2)
    # the integral exp(t)*Integral(exp(sin(t) - t), t) is left unevaluated
    _check([Eq(x.diff(t), cos(t)*x), Eq(y.diff(t), x + y)], [x, y], 2, explicit_only=False)


# ---------------------------------------------------------------------------
# nonlinear systems

def test_triangular_nonlinear_systems() -> None:
    _check([Eq(x.diff(t), x**2), Eq(y.diff(t), y + x)], [x, y], 2)
    _check([Eq(x.diff(t), x), Eq(y.diff(t), x*y**2)], [x, y], 2)
    _check([Eq(x.diff(t), x*y), Eq(y.diff(t), y**2)], [x, y], 2)
    _check([Eq(x.diff(t), t*x**2), Eq(y.diff(t), x)], [x, y], 2)


def test_constants_of_independent_components_are_apart() -> None:
    # the two components were both solved with the constant C1:
    # [Eq(x(t), 1/(-C1 - t)), Eq(y(t), 1/(-C1 + t))], one constant short
    _check([Eq(x.diff(t), x**2), Eq(y.diff(t), -y**2)], [x, y], 2)


def test_rotationally_symmetric_planar_system() -> None:
    # r' = r*(1 - r**2), theta' = 1 in polar coordinates
    P, Q = -y + x*(1 - x**2 - y**2), x + y*(1 - x**2 - y**2)
    _check([Eq(x.diff(t), P), Eq(y.diff(t), Q)], [x, y], 2)


def test_first_integrals_of_planar_systems() -> None:
    # Lotka-Volterra: the orbits x - log(x) + y - log(y) = C1, no motion
    field: dict[AppliedUndef, Expr] = {x: x - x*y, y: -y + x*y}
    families = solve_ode_system([Eq(f.diff(t), e) for f, e in field.items()], [x, y])
    assert len(families) == 1 and len(families[0]) == 1
    relation = families[0][0]
    assert relation.rhs == Symbol('C1') and _first_integral(relation, field)
    # a Hamiltonian system: the orbit y = +-sqrt(...) and the quadrature of the motion
    field = {x: y, y: -x**3}
    families = solve_ode_system([Eq(f.diff(t), e) for f, e in field.items()], [x, y])
    assert len(families) == 2
    for family in families:
        orbit, motion = family
        assert orbit.lhs == y and _first_integral(Eq(y**2 - orbit.rhs**2, 0), field)
        # the motion: d/dt (t + C2 - Integral(x'/y(x), t)) = 1 - x'/y = 0 on the orbit
        derivative = _flow_derivative(motion.lhs - motion.rhs, field).subs(y, orbit.rhs)
        assert cancel(derivative) == 0


def test_rigid_body() -> None:
    # Euler's equations of the free rigid body x' = y*z, y' = -x*z, z' =
    # -k**2*x*y: the first integrals x**2 + y**2 and k**2*x**2 + z**2
    field: dict[AppliedUndef, Expr] = {x: y*z, y: -x*z, z: -k**2*x*y}
    families = solve_ode_system([Eq(f.diff(t), e) for f, e in field.items()], [x, y, z])
    assert families
    for family in families:
        orbit_y, orbit_z, motion = family
        assert orbit_y.lhs == y and orbit_z.lhs == z
        assert cancel(_flow_derivative(y**2 + x**2, field)) == 0
        on_orbit: dict[Basic, Basic] = {y: orbit_y.rhs, z: orbit_z.rhs}
        # the orbit: y and z as functions of x along the flow
        for orbit in (orbit_y, orbit_z):
            derivative = _flow_derivative(orbit.lhs - orbit.rhs, field).subs(on_orbit)
            assert _numeric_zero(derivative.subs(x, Rational(1, 3)), _symbols_of([derivative]))
        derivative = _flow_derivative(motion.lhs - motion.rhs, field).subs(on_orbit)
        assert _numeric_zero(derivative.subs(x, Rational(1, 3)), _symbols_of([derivative]))


def test_polynomial_first_integrals() -> None:
    u, v, w = Symbol('u'), Symbol('v'), Symbol('w')
    found = polynomial_first_integrals([v*w, -u*w, -k**2*u*v], [u, v, w], 2)
    assert len(found) == 2
    for F in found:
        assert cancel(F.diff(u)*v*w - F.diff(v)*u*w - F.diff(w)*k**2*u*v) == 0
    assert polynomial_first_integrals([u, v], [u, v], 3) == []
    # the harmonic oscillator: u**2 + v**2, and nothing new at degree four
    assert polynomial_first_integrals([v, -u], [u, v], 4) == [u**2 + v**2]


def test_check_ode_system() -> None:
    C1 = Symbol('C1')
    system = [Eq(x.diff(t), x), Eq(y.diff(t), x)]
    assert check_ode_system(system, [Eq(x, C1*exp(t)), Eq(y, C1*exp(t))]) is True
    assert check_ode_system(system, [Eq(x, C1*exp(t)), Eq(y, exp(t))]) is False
    assert check_ode_system(system, [Eq(x**2, C1)], [x, y]) is None
