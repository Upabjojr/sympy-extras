"""Regression tests for the bugs found by checking the bug dump
sympy/sympy#31286 (the solvers of SymPy) against this package."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.assumptions.intervals import evaluate
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Expr, Function, Integer, Rational, Symbol, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import as_expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.logic import false, true
from sympy_extras.core.relational import Eq
from sympy_extras.functions import (acos, acosh, acot, asin, asinh, atanh, cot, coth, exp, log, sin, sinh)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.sets import EmptySet, Integers, Reals
from sympy_extras.sets.fancysets import ImageSet
from sympy_extras.sets.sets import FiniteSet
from sympy_extras.solvers.charpit import check_complete_integral, complete_integral
from sympy_extras.solvers.first_order import chini_ode, lagrange_ode
from sympy_extras.solvers.isolation import TranscendentalRoot
from sympy_extras.solvers.ode import check_ode_solution, solve_ode
from sympy_extras.solvers.pde import pdsolve_lie
from sympy_extras.solvers.recurr import rsolve_linear

x, y = Symbol('x'), Symbol('y')
n = Symbol('n', integer=True)
f = Function('f')(x)
a = Function('a')


def _values(found: Basic) -> list[float]:
    assert isinstance(found, FiniteSet), found
    return sorted(float(as_expr(v)) for v in found.args)


def _close(found: list[float], expected: list[float]) -> bool:
    return len(found) == len(expected) and all(abs(u - v) < 1e-9 for u, v in zip(found, expected))


def _image(found: ImageSet, at: tuple[int, ...]) -> list[float]:
    """The elements of an image of the integers for the integers ``at``."""
    assert found.args[2] == Integers
    [variable] = found.args[0].args
    return [float(as_expr(as_expr(found.args[1]).subs(variable, k))) for k in at]


# ---------------------------------------------------------------------------
# powers of a negative base (V3)

def test_v3_negative_base_over_the_reals() -> None:
    # EmptySet was returned: the inverse log(1/4)/log(-2) is no real number
    assert solve((-2)**x - Rational(1, 4), x, domain=Reals) == FiniteSet(Integer(-2))
    assert solve((-2)**x + Rational(1, 8), x, domain=Reals) == FiniteSet(Integer(-3))
    assert solve(Rational(-1, 2)**x - 4, x, domain=Reals) == FiniteSet(Integer(-2))
    assert solve((-2)**(2*x) - 3*(-2)**x - 4, x, domain=Reals) == FiniteSet(Integer(2))


def test_v3_negative_base_without_or_with_many_solutions() -> None:
    assert solve((-2)**x - 3, x, domain=Reals) == EmptySet
    # {0} was returned: every even number is a solution
    found = solve((-1)**x - 1, x, domain=Reals)
    assert isinstance(found, ImageSet)
    assert _image(found, (-2, 0, 1, 5)) == [-4, 0, 2, 10]


# ---------------------------------------------------------------------------
# several solutions of the inner equation (S8)

def test_s8_periods_of_the_inner_sine() -> None:
    # only asin(LambertW(1)) and pi - asin(LambertW(1)) were returned
    found = solve(sin(x) + log(sin(x)), x, domain=Reals)
    base = float(mpmath.asin(mpmath.lambertw(1).real))
    for k in (-1, 0, 3):
        for root in (base + 2*k*mpmath.pi, mpmath.pi - base + 2*k*mpmath.pi):
            assert abs(mpmath.sin(root) + mpmath.log(mpmath.sin(root))) < 1e-9
    parts = [part for part in found.args if isinstance(part, ImageSet)]
    assert len(parts) == 2
    period = 2*float(mpmath.pi)
    offsets = sorted(_image(part, (0,))[0] % period for part in parts)
    assert _close(offsets, [base, float(mpmath.pi) - base])
    for part in parts:
        first, second = _image(part, (0, 1))
        assert abs(abs(second - first) - period) < 1e-9


def test_s8_even_inner_functions_keep_both_roots() -> None:
    # sqrt(log(2 + sqrt(5))) alone: sinh(x**2) was written with exp(2*log(x))
    root = float(mpmath.sqrt(mpmath.asinh(2)))
    assert _close(_values(solve(sinh(x**2) - 2, x, domain=Reals)), [-root, root])
    outside = solve(sinh(x**2) > 2, x, domain=Reals)
    assert [outside.contains(Integer(k)) for k in (-3, 0, 3)] == [true, false, true]


def test_s8_lambert_of_an_even_power() -> None:
    # one of the two roots, and two of the four, were returned
    w = mpmath.lambertw(1).real
    fourth = float(w**0.25)
    assert _close(_values(solve((x - 1)**4*exp((x - 1)**4) - 1, x, domain=Reals)), [1 - fourth, 1 + fourth])
    inner, outer = float(mpmath.sqrt(1 - mpmath.sqrt(w))), float(mpmath.sqrt(1 + mpmath.sqrt(w)))
    assert _close(_values(solve((x**2 - 1)**2*exp((x**2 - 1)**2) - 1, x, domain=Reals)),
                  [-outer, -inner, inner, outer])


# ---------------------------------------------------------------------------
# the value of an isolated root

@pytest.mark.parametrize('equation, expected', [
    (2*x + asin(x) - Rational(5, 2), '0.79252819703823768335430982164'),
    ((x + 2)*asin(x) - Rational(1, 10), '0.048789921259155554373119138188'),
    (asinh(exp(1/x)) - Rational(1, 10), '-0.43460895756305426479000864033')])
def test_value_of_a_root_of_an_inverse_function(equation: Expr, expected: str) -> None:
    # evalf raised ValueError: the sign near the root was not certified
    [found] = list(solve(equation, x, domain=Reals).args)
    root = as_expr(found)
    # (asinh(exp(1/x)) = 1/10 is solved exactly, 1/log(sinh(1/10)): solvers round, task TE)
    assert isinstance(root, Expr) and (isinstance(root, TranscendentalRoot) or root.is_number)
    with mpmath.workdps(40):
        assert abs(mpmath.mpf(str(root.evalf(28))) - mpmath.mpf(expected)) < mpmath.mpf(10)**-25


def test_interval_arithmetic_of_the_inverse_functions() -> None:
    # None was returned for these functions
    half, third = Rational(1, 2), Rational(1, 3)
    for g, value in ((asin, mpmath.asin), (acos, mpmath.acos), (acot, mpmath.acot), (cot, mpmath.cot),
                     (coth, mpmath.coth), (asinh, mpmath.asinh), (atanh, mpmath.atanh)):
        enclosure = evaluate(g(x), {x: (third, half)})
        assert enclosure is not None
        for t in (mpmath.mpf(1)/3, 0.4, 0.5):
            assert enclosure.a - 1e-12 <= value(t) <= enclosure.b + 1e-12
    assert evaluate(acosh(x), {x: (half, Integer(2))}) is None
    assert evaluate(asin(x), {x: (half, Integer(2))}) is None
    assert evaluate(cot(x), {x: (-half, half)}) is None


# ---------------------------------------------------------------------------
# the check of the solutions of a differential equation (O9)

def test_o9_solution_for_positive_x_only() -> None:
    # True was returned: the residual was simplified for a positive x
    assert check_ode_solution(f.diff(x) - sqrt(x**2), Eq(f, x**2/2), f) is None
    assert check_ode_solution(f.diff(x) - sqrt(x**2) + x, Eq(f, Symbol('C1')), f) is None
    assert check_ode_solution(f.diff(x) - (x**3)**Rational(1, 3), Eq(f, x**2/2), f) is None
    assert check_ode_solution(f.diff(x) - sqrt(x**2), Eq(2*f, x**2), f) is None


def test_o9_solutions_for_every_x() -> None:
    p = Symbol('p', positive=True)
    g = Function('f')(p)
    assert check_ode_solution(g.diff(p) - sqrt(p**2), Eq(g, p**2/2), g) is True
    assert check_ode_solution(f.diff(x) - sqrt(x**2), Eq(f, x*sqrt(x**2)/2), f) is True
    assert check_ode_solution(f.diff(x) - 1/x, Eq(f, log(x) + Symbol('C1')), f) is True
    assert check_ode_solution(f.diff(x) - sqrt(x**2), Eq(f, -x**2/2), f) is False


# ---------------------------------------------------------------------------
# recurrences (R7, R9)

def _check_recurrence(solution: Expr, coefficient: Expr, rhs: Expr, point: dict[Basic, Basic]) -> None:
    """``y(n + 1) = coefficient*y(n) + rhs`` at some integers."""
    for k in range(1, 6):
        at = as_expr(solution.subs(n, k + 1).doit()) - as_expr(coefficient.subs(n, k))*as_expr(
            solution.subs(n, k).doit()) - as_expr(rhs.subs(n, k))
        assert abs(complex(as_expr(at.subs(point)).evalf(30))) < 1e-12


def test_r7_denominators_of_the_coefficients() -> None:
    # the solution of (n + 1)*y(n + 1) = y(n) + 2**(-n) was returned: the
    # right-hand side was not multiplied by the denominator
    equation = a(n + 1) - a(n)/(n + 1) - Integer(2)**(-n)
    found = rsolve_linear(equation, a(n))
    assert found is not None
    _check_recurrence(found, 1/(n + 1), Integer(2)**(-n), {Symbol('C0'): Rational(3, 7)})


def test_r9_parameter_named_as_a_constant() -> None:
    # C0*C0**n and 5*5**n: the parameter C0 was taken for the constant
    C0, C1 = Symbol('C0'), Symbol('C1')
    found = rsolve_linear(a(n + 1) - C0*a(n), a(n))
    assert found is not None and found.free_symbols == {n, C0, C1}
    _check_recurrence(found, C0, Integer(0), {C0: Rational(5, 3), C1: Integer(2)})
    started = rsolve_linear(a(n + 1) - C0*a(n), a(n), {a(0): 5})
    assert started is not None
    assert as_expr(started.subs({n: 3, C0: 2})).doit() == 40


# ---------------------------------------------------------------------------
# the same clash of names in the differential equations

def test_chini_parameter_named_as_the_constant() -> None:
    # Integral(...) = C1**(2/3)*log(x) + C1: one symbol for the parameter
    # and the constant
    C1, C2, k = Symbol('C1'), Symbol('C2'), Symbol('k')
    found = chini_ode(f.diff(x) - f**3 - C1*x**Rational(-3, 2), f)
    other = chini_ode(f.diff(x) - f**3 - k*x**Rational(-3, 2), f)
    assert isinstance(found, Eq) and isinstance(other, Eq)
    assert found.rhs.free_symbols == {x, C1, C2}
    assert found.rhs == other.rhs.subs(C1, C2).subs(k, C1)


def test_lagrange_parameter_named_as_that_of_the_solution() -> None:
    # Eq(x, C1/p**2 - 3*p**2/4) for the coefficient p: a wrong solution
    p = Symbol('p')
    found = lagrange_ode(f - 2*x*f.diff(x) - p*f.diff(x)**2, f)
    assert found is not None
    [at_x, at_y] = found
    assert isinstance(at_x, Eq) and isinstance(at_y, Eq)
    [t] = [s for s in at_x.rhs.free_symbols if s not in (p, Symbol('C1'))]
    assert isinstance(t, Symbol)
    point: dict[Basic, Basic] = {p: Rational(2, 3), t: Rational(7, 5), Symbol('C1'): Integer(3)}
    X, Y = as_expr(at_x.rhs), as_expr(at_y.rhs)
    for e in (Y - 2*X*t - p*t**2, Y.diff(t) - t*X.diff(t)):
        assert abs(complex(as_expr(e.subs(point)).evalf(20))) < 1e-12


def test_solve_ode_parameter_named_as_a_constant_keeps_its_case() -> None:
    # the case C1 = 0 was missing (the solution divides by C1)
    C1, C2 = Symbol('C1'), Symbol('C2')
    [found] = solve_ode(f.diff(x) - C1*f - x, f)
    assert isinstance(found.rhs, Piecewise)
    assert found.rhs.subs(C1, 0) - x**2/2 - C2 == 0


def test_complete_integral_parameter_named_as_a_constant() -> None:
    # u = a*x + b + y was returned for u_x*u_y = a
    u = Function('u')(x, y)
    c = Symbol('a')
    equation = u.diff(x)*u.diff(y) - c
    found = complete_integral(equation, u)
    assert found is not None
    # the parameter and two constants besides it
    assert len(found.rhs.free_symbols) == 5 and c in found.rhs.free_symbols
    assert check_complete_integral(equation, u, found) is True


def test_pdsolve_lie_variable_named_as_the_invariant() -> None:
    z = Symbol('z')
    v = Function('v')(z, y)
    found = pdsolve_lie(v.diff(y) + z*v.diff(z), v)
    # an arbitrary function of z*exp(-y) is among the solutions
    invariants = [s.rhs.args[0] for s in found if isinstance(s.rhs, AppliedUndef)]
    assert invariants and all((as_expr(i).diff(y) + z*as_expr(i).diff(z)).simplify() == 0 for i in invariants)
