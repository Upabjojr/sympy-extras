"""Regression tests for sympy/sympy#32046, group A (first order methods,
Riccati and Lie group, higher order methods), on the native solvers.

Every solution is checked by substitution (the residual simplified, or
evaluated with mpmath at 30 digits at points where it is defined, the
constants random), the general solutions by the number of their
independent constants; the expected solutions are those of the issue,
computed by hand there.
"""
from __future__ import annotations

import random

import mpmath

from sympy_extras.core import Eq, Float, Function, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, diff
from sympy_extras.core.numbers import GoldenRatio, nan, zoo
from sympy_extras.functions import cos, exp, sin
from sympy_extras.integrals.integral import Integral
from sympy_extras.solvers.dsolve import dsolve
from sympy_extras.solvers.ode import check_ode_solution, dsolve_lie, solve_ode

x = Symbol('x')
f = Function('f')
y = f(x)
d = y.diff(x)


def _residual(equation: Expr, func: AppliedUndef, rhs: Expr) -> Expr:
    """The equation with ``func`` and its derivatives replaced."""
    rule: dict[Basic, Basic] = {}
    for derivative in equation.atoms(Derivative):
        if isinstance(derivative, Derivative) and derivative.expr == func:
            rule[derivative] = diff(rhs, *derivative.variable_count)
    replaced = equation.xreplace(rule).subs(func, rhs)
    assert isinstance(replaced, Expr)
    return replaced


def _constants(e: Basic) -> list[Symbol]:
    return sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s.name[:1] == 'C' and s.name[1:].isdigit()),
                  key=lambda s: s.name)


def _value(e: Expr) -> complex:
    return complex(e.evalf(30))


def _vanishes(equation: Expr, solution: Eq, points: tuple[Expr, ...] = (Rational(3, 10), Rational(13, 10),
                                                                         Rational(21, 10))) -> bool:
    """Whether the explicit solution solves the equation at the points,
    for random values of its constants (relative to the size of the
    terms, so that a hidden division by zero does not pass)."""
    rhs = solution.rhs
    assert solution.lhs == y and isinstance(rhs, Expr)
    residual = _residual(equation, y, rhs)
    rng = random.Random(1)
    for _ in range(2):
        values: dict[Basic, Basic] = {c: Rational(rng.randint(1, 9), rng.randint(2, 5)) for c in _constants(rhs)}
        for point in points:
            values[x] = point
            r = _value(residual.subs(values))
            size = max(1.0, abs(_value(rhs.subs(values))))
            if not (size < 1e12 and abs(r) < 1e-15*size):
                return False
    return True


def _rank(rhs: Expr, order: int) -> int:
    """The number of independent constants: the rank of the Jacobian of
    ``(y, y', ..., y^(order - 1))`` in the constants at a point."""
    constants = _constants(rhs)
    values: dict[Basic, Basic] = {c: Rational(k + 2, k + 3) for k, c in enumerate(constants)}
    values[x] = Rational(13, 10)
    rows = []
    for i in range(order):
        derivative = diff(rhs, x, i) if i else rhs
        rows.append([_value(diff(derivative, c).subs(values)) for c in constants])
    singular = mpmath.svd_c(mpmath.matrix(rows), compute_uv=False)
    sizes = [abs(complex(v)) for v in singular]
    return sum(1 for v in sizes if v > 1e-12*max(sizes))


# ---------------------------------------------------------------------------
# first order methods

def test_df5_df13_zeros_of_algebraic_factors() -> None:
    # sympy/sympy#32046 DF5: (y**2 - x**2)*y'/(y - x)**2 gave only y = C1 (the
    # zero y = -x of the factor y + x was skipped); y = x, a pole, is no solution
    equation = (y**2 - x**2)*d/(y - x)**2
    found = dsolve(equation, y)
    assert Eq(y, -x) in found and Eq(y, x) not in found
    assert all(_vanishes(equation, s) for s in found)
    # sympy/sympy#32046 DF5: (y**2 - 1)*(y' - 1)/(y - 1)**2 lost y = -1
    equation = (y**2 - 1)*(d - 1)/(y - 1)**2
    found = dsolve(equation, y)
    assert Eq(y, Integer(-1)) in found and Eq(y, Integer(1)) not in found
    assert all(_vanishes(equation, s) for s in found)
    # sympy/sympy#32046 DF13: (x + y)*y' gave only y = C1, not y = -x
    found = dsolve((x + y)*d, y)
    assert Eq(y, -x) in found and len(found) == 2


def test_df8_factorable_with_an_unsolved_factor() -> None:
    # sympy/sympy#32046 DF8: (y' - y)*(y' - sin(x*y) - cos(y)) gave C1*exp(x), the
    # solutions of one factor only, as if they were the general solution
    assert dsolve((d - y)*(d - sin(x*y) - cos(y)), y) == []
    found = dsolve(d*(d*y - x), y)
    assert len(found) == 3 and all(_vanishes(d*(d*y - x), s) for s in found)


def test_df10_factor_without_zeros() -> None:
    # sympy/sympy#32046 DF10: SymPy raised ValueError on the factor exp(y)
    for equation in (exp(y)*d - y*exp(y), exp(x*y)*(d - 1)):
        [s] = dsolve(equation, y)
        assert _vanishes(equation, s) and len(_constants(s)) == 1


def test_df1_integrating_factor_of_x() -> None:
    # sympy/sympy#32046 DF1: cos(y)*y' + sin(y)/x + sin(x), exact once
    # multiplied by x, was not solved (solve_ode spent minutes in the
    # symmetry method); the relation x*sin(y) - x*cos(x) + sin(x) = C1
    equation = cos(y)*d + sin(y)/x + sin(x)
    [relation] = dsolve(equation, y)
    assert relation.lhs != y and check_ode_solution(equation, relation, y) is True
    C1 = Symbol('C1')
    expected = x*sin(y) - x*cos(x) + sin(x) - C1
    lhs, rhs = relation.lhs, relation.rhs
    assert isinstance(lhs, Expr) and isinstance(rhs, Expr)
    # the same relation up to the sign of the constant
    difference = (lhs - rhs - expected).subs({C1: Integer(0)})
    assert difference == 0 or (lhs - rhs + expected).subs({C1: Integer(0)}) == 0


def test_df3_integro_differential_equation() -> None:
    # sympy/sympy#32046 DF3: y' = Integral(y, (x, 0, 1)) gave x = C1 +
    # Integral(y'/Integral(y, (x, 0, 1)), x), the integral taken for a
    # parameter: y = I*(x - C1) with I = Integral(y, (x, 0, 1)) holds for
    # C1 = -1/2 only (the solutions are C1*(2*x + 1))
    equation = d - Integral(y, x, 0, 1)
    assert dsolve_lie(equation, y) == []
    assert solve_ode(equation, y) == []


def test_df12_quadrature_of_a_separable_equation() -> None:
    # sympy/sympy#32046 DF12: SymPy raised TypeError; the implicit
    # quadrature x = C1 + Integral(-y'/(y - y**n), x) is a relation between
    # x and y (the integral of g(y)*y' is a function of y); since integration
    # round 30 the integral has the case n = 1 (y' = 0, y = C1) of its own,
    # so the relation is an implicit Piecewise equal to 0
    n = Symbol('n')
    equation = d + y - y**n
    [relation] = solve_ode(equation, y)
    assert len(_constants(relation)) == 1
    assert check_ode_solution(equation, relation, y) is True


def test_df4_every_branch_of_the_derivative() -> None:
    # sympy/sympy#32046 DF4: y'**(3/2) + 1 = 0 has the two families
    # C1 + x*(-1 -+ sqrt(3)*I)/2; the reduction by a symmetry kept the first
    # root of y' only
    equation = d**Rational(3, 2) + 1
    found = solve_ode(equation, y)
    assert len(found) == 2 and all(_vanishes(equation, s) for s in found)
    slopes = {s.rhs.diff(x) for s in found if isinstance(s.rhs, Expr)}
    assert len(slopes) == 2


# ---------------------------------------------------------------------------
# higher order methods

def test_dh5_float_coefficients() -> None:
    # sympy/sympy#32046 DH5: y'' + 2.0*y' + 1.0*y gave (C1 + x)**1.0*exp(1.0*C2
    # - 1.0*x), without the solution exp(-x); the floats are the rational
    # numbers they store, the double root -1 gives exp(-x), x*exp(-x)
    for equation, order in ((y.diff(x, 2) + Float(2.0)*d + Float(1.0)*y, 2),
                            (y.diff(x, 4) + Float(2.0)*y.diff(x, 2) + Float(1.0)*y, 4),
                            (y.diff(x, 3) - Float(3.0)*y.diff(x, 2) + Float(3.0)*d - Float(1.0)*y, 3)):
        [s] = dsolve(equation, y)
        rhs = s.rhs
        assert isinstance(rhs, Expr)
        assert _vanishes(equation, s) and len(_constants(rhs)) == order and _rank(rhs, order) == order


def test_dh11_resonance_with_hidden_zeros() -> None:
    # sympy/sympy#32046 DH11: GoldenRatio is a root of m**2 - m - 1; the
    # particular solution was exp(GoldenRatio*x)/(GoldenRatio**2 -
    # GoldenRatio - 1), a division by zero; the resonant one is
    # x*exp(GoldenRatio*x)/sqrt(5)
    r = exp(2*I*pi/3)
    # (the root and the derivative of the characteristic polynomial there)
    for equation, root, slope in ((y.diff(x, 2) - d - y - exp(GoldenRatio*x), GoldenRatio, 2*GoldenRatio - 1),
                                  (y.diff(x, 2) + d + y - exp(r*x), r, 2*r + 1),
                                  (y.diff(x, 2) - 2*d - y - exp(x/(sqrt(2) - 1)), 1 + sqrt(2), 2*sqrt(2))):
        [s] = dsolve(equation, y)
        assert not s.has(nan, zoo)
        assert _vanishes(equation, s)
        rhs = s.rhs
        assert isinstance(rhs, Expr)
        # the coefficient of x*exp(root*x) in the particular solution
        particular = rhs.subs({c: Integer(0) for c in _constants(rhs)})
        assert isinstance(particular, Expr)
        ratio = _value((particular/(x*exp(root*x))).subs(x, Rational(7, 10)))
        assert abs(ratio*_value(slope) - 1) < 1e-12
