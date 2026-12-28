"""Series solutions of ordinary differential equations
(:mod:`sympy_extras.solvers.series_ode`, ODE round task OG). Every series
is checked by substitution: the truncated series put into the equation
(with polynomial coefficients) leaves a residual whose terms are all of
order at least the truncation order less the shift of the equation, the
valuation computed term by term on the expanded residual."""
from __future__ import annotations

from typing import Optional

import pytest

from sympy_extras.core import Function, I, Integer, Rational, Symbol, oo
from sympy_extras.core.add import Add
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul
from sympy_extras.core.order import Order
from sympy_extras.core.power import Pow
from sympy_extras.functions import Erf, cos, exp, sin, sqrt, tan
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import configure
from sympy_extras.solvers._special_values import _vanishes_numerically
from sympy_extras.solvers.series_ode import CoefficientRecurrence, SeriesSolution, classify_point, series_solution

x = Symbol('x')
y = Function('y')(x)
a, nu = Symbol('a'), Symbol('nu')
C1, C2, C3 = Symbol('C1'), Symbol('C2'), Symbol('C3')


def _valuation(e: Expr, t: Expr) -> Optional[Expr]:
    """The least exponent of ``t`` in the expanded ``e`` (a sum of ``c
    t**s log(t)**l``), ``None`` for zero; ``t`` is ``x`` or ``x - x0``."""
    least: Optional[Expr] = None
    for term in Add.make_args(expand(e)):
        if term == 0:
            continue
        exponent: Expr = Integer(0)
        for factor in Mul.make_args(term):
            if factor == t:
                exponent = exponent + 1
            elif isinstance(factor, Pow) and factor.base == t:
                exponent = exponent + factor.exp
            elif isinstance(factor, Log) or (isinstance(factor, Pow) and isinstance(factor.base, Log)):
                continue
            else:
                assert not factor.has(t), factor
        if least is None or (exponent - least).is_negative is True:
            least = exponent
    return least


def _residual_valuation(equation: Expr, s: SeriesSolution) -> Optional[Expr]:
    residual = equation.subs(y, s.truncated)
    assert isinstance(residual, Expr)
    return _valuation(residual.doit(), x)


def _at_least(v: Optional[Expr], bound: Expr) -> bool:
    return v is None or (v - bound).is_nonnegative is True


def test_ordinary_point_taylor_series() -> None:
    eq = y.diff(x, 2) + y
    s, = series_solution(eq, y)
    assert s.kind == 'ordinary' and s.complete and s.constants == (C1, C2)
    # the constants are the Taylor coefficients y(0), y'(0); every term
    # below x**6 is kept (SymPy's 2nd_power_series_ordinary drops x**5)
    assert expand(s.truncated - (C1*(1 - x**2/2 + x**4/24) + C2*(x - x**3/6 + x**5/120))) == 0
    assert s.series.getO() is not None and _residual_valuation(eq, s) == 4
    assert s.recurrence is not None and s.recurrence.is_hypergeometric


def test_airy_recurrence_and_residual() -> None:
    eq = y.diff(x, 2) - x*y
    s, = series_solution(eq, y, n=9)
    R = s.recurrence
    assert isinstance(R, CoefficientRecurrence) and R.order == 3 and R.is_hypergeometric
    ratio = R.ratio
    assert ratio is not None and cancel(ratio*R.s*(R.s - 1) - 1) == 0
    assert _at_least(_residual_valuation(eq, s), Integer(7))
    # non-polynomial coefficients are expanded (SymPy keeps exp(x) whole
    # in its coefficients and gets the series wrong)
    eq = y.diff(x, 2) + exp(x)*y
    s, = series_solution(eq, y, n=6)
    truncated = s.truncated.subs(C2, Integer(0)).subs(C1, Integer(1))
    assert isinstance(truncated, Expr)
    # y = 1 - x**2/2 - x**3/6 + ...: y'' = -exp(x) y
    residual = (truncated.diff(x, 2) + exp(x)*truncated).series(x, Integer(0), 4)
    assert residual.removeO() == 0


def test_point_other_than_zero_and_parameter_point() -> None:
    eq = y.diff(x, 2) - x*y
    s, = series_solution(eq, y, 1, n=4)
    assert s.point == 1
    order = s.series.getO()
    assert isinstance(order, Order) and order.point[0] == 1
    s, = series_solution(y.diff(x, 2) + y, y, a, n=4)
    assert expand(s.truncated - (C1*(1 - (x - a)**2/2) + C2*((x - a) - (x - a)**3/6))) == 0


def test_bessel_zero_logarithm() -> None:
    eq = x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y
    s, = series_solution(eq, y)
    assert s.kind == 'regular singular' and s.exponents == ((0, 2),)
    assert s.basis[1].has(Log) and not s.basis[0].has(Log)
    assert _at_least(_residual_valuation(eq, s), Integer(6))


def test_exponents_differing_by_an_integer() -> None:
    # Bessel of order 1/2: exponents -1/2 and 1/2, no logarithm
    eq = x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - Rational(1, 4))*y
    s, = series_solution(eq, y)
    assert not s.truncated.has(Log) and len(s.constants) == 2
    assert _at_least(_residual_valuation(eq, s), Rational(11, 2))
    # Bessel of order 1: exponents -1 and 1, a logarithm
    eq = x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - 1)*y
    s, = series_solution(eq, y)
    assert s.truncated.has(Log) and len(s.constants) == 2
    assert _at_least(_residual_valuation(eq, s), Integer(5))


def test_triple_exponent_and_resonant_forcing() -> None:
    eq = x**3*y.diff(x, 3) + x*y.diff(x) - y
    s, = series_solution(eq, y)
    assert s.exponents == ((1, 3),)
    assert expand(s.truncated - (C1*x + C2*x*Log(x) + C3*x*Log(x)**2/2)) == 0
    assert _residual_valuation(eq, s) is None
    # x**2 y'' + 3 x y' + y = 1/x: a forcing at the double exponent -1
    eq = x**2*y.diff(x, 2) + 3*x*y.diff(x) + y - 1/x
    s, = series_solution(eq, y, n=4)
    assert expand(s.particular - Log(x)**2/(2*x)) == 0
    residual = (x*eq).subs(y, s.truncated)
    assert isinstance(residual, Expr) and _valuation(residual.doit(), x) is None


def test_complex_exponents_relative_truncation() -> None:
    eq = x**2*y.diff(x, 2) + x*y.diff(x) + y
    s, = series_solution(eq, y, n=4)
    assert s.exponents == ((-I, 1), (I, 1))
    assert expand(s.truncated - (C1*x**(-I) + C2*x**I)) == 0


def test_point_at_infinity() -> None:
    legendre = (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 6*y
    s, = series_solution(legendre, y, oo, n=5)
    assert s.kind == 'regular singular'
    order = s.series.getO()
    assert isinstance(order, Order) and order.point[0] == oo
    # P_2 is a polynomial: its series terminates
    assert any(expand(b - (x**2 - Rational(1, 3))) == 0 for b in s.basis)
    # the residual of each basis series, in T = 1/x, is O(T**5)
    T = Symbol('T', positive=True)
    for b in s.basis:
        residual = legendre.subs(y, b)
        assert isinstance(residual, Expr)
        in_T = residual.doit().subs(x, 1/T)
        assert isinstance(in_T, Expr) and _at_least(_valuation(in_T, T), Integer(5))


def test_irregular_point_formal_series() -> None:
    # x**2 y' + y = x: Euler's divergent series sum (-1)**k k! x**(k+1)
    eq = x**2*y.diff(x) + y - x
    s, = series_solution(eq, y, n=6)
    assert s.kind == 'irregular singular' and not s.complete and s.constants == ()
    expected: Expr = Integer(0)
    for k in range(6):
        expected = expected + (-1)**k*_factorial(k)*x**(k + 1)
    assert expand(s.truncated - expected) == 0
    assert s.closed_form() is None


def _factorial(k: int) -> Integer:
    result = 1
    for i in range(2, k + 1):
        result *= i
    return Integer(result)


def test_parameter_cases() -> None:
    eq = x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - nu**2)*y
    s, = series_solution(eq, y, n=4)
    assert isinstance(s.series, Piecewise)
    conditions = [pair.cond for pair in s.series.args if isinstance(pair, ExprCondPair)]
    assert any(c.has(nu) and c.subs(nu, Integer(0)) == True for c in conditions[:-1])
    # each branch solves the equation at its values
    for value in (Integer(0), Integer(1)):
        branch = s.truncated.subs(nu, value)
        assert isinstance(branch, Expr)
        residual = eq.subs(nu, value).subs(y, branch)
        assert isinstance(residual, Expr)
        assert _at_least(_valuation(residual.doit(), x), Integer(3))


def test_closed_forms() -> None:
    s, = series_solution(y.diff(x, 2) + y, y)
    assert s.closed_form() == C1*cos(x) + C2*sin(x)
    s, = series_solution(y.diff(x) - y, y)
    assert s.closed_form() == C1*exp(x)
    # at regular singular points: Bessel of order 1/2, and Kummer's
    # equation with exponents 0 and 1/2 (an error function)
    eq = x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - Rational(1, 4))*y
    s, = series_solution(eq, y)
    assert s.closed_form() == C1*cos(x)/sqrt(x) + C2*sin(x)/sqrt(x)
    eq = 2*x*y.diff(x, 2) + (1 - 2*x)*y.diff(x) - y
    s, = series_solution(eq, y)
    closed = s.closed_form()
    assert closed is not None and closed.has(Erf)
    residual = eq.subs(y, closed)
    assert isinstance(residual, Expr) and _vanishes_numerically(residual.doit(), x)
    # without numerical checks the sum is given unchecked
    with configure(numerical_checks=False):
        s, = series_solution(y.diff(x, 2) + y, y)
        assert s.closed_form() == C1*cos(x) + C2*sin(x)
    # no sum with logarithms
    s, = series_solution(x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y, y)
    assert s.closed_form() is None


def test_nonlinear_taylor_series() -> None:
    s, = series_solution(y.diff(x) - 1 - y**2, y, n=8, ics={y.func(Integer(0)): Integer(0)})
    assert expand(s.truncated - tan(x).series(x, Integer(0), 8).removeO()) == 0
    s, = series_solution(y.diff(x) - x - y**2, y, n=4)
    residual = (y.diff(x) - x - y**2).subs(y, s.truncated)
    assert isinstance(residual, Expr) and _at_least(_valuation(residual.doit(), x), Integer(3))
    # one series for each branch of y'
    found = series_solution(y.diff(x)**2 - 4*y, y, n=4)
    assert len(found) == 2
    for t in found:
        residual = (y.diff(x)**2 - 4*y).subs(y, t.truncated)
        assert isinstance(residual, Expr) and _at_least(_valuation(residual.doit(), x), Integer(3))


def test_nonlinear_second_order() -> None:
    eq = y.diff(x, 2) + sin(y)
    s, = series_solution(eq, y, n=5)
    assert s.constants == (C1, C2)
    # random values: the residual is O(x**3)
    for v1, v2 in ((Rational(1, 3), Rational(2, 5)), (Integer(2), Rational(-1, 7))):
        t = s.truncated.subs({C1: v1, C2: v2})
        assert isinstance(t, Expr)
        residual = (t.diff(x, 2) + sin(t)).series(x, Integer(0), 3)
        assert residual.removeO() == 0


def test_nonlinear_singular_point() -> None:
    # Lane-Emden of index 5: y = 1/sqrt(1 + x**2/3) for y(0) = 1
    eq = y.diff(x, 2) + 2*y.diff(x)/x + y**5
    s, = series_solution(eq, y, n=6)
    assert s.kind == 'singular' and s.constants == (C1,) and not s.complete
    residual = (x*eq).subs(y, s.truncated)
    assert isinstance(residual, Expr) and _at_least(_valuation(residual.doit(), x), Integer(5))
    s, = series_solution(eq, y, ics={y.func(Integer(0)): Integer(1)})
    assert expand(s.truncated - (1 - x**2/6 + x**4/24)) == 0
    # y'(0) = 0 is forced: a value which contradicts it is refused
    with pytest.raises(ValueError):
        series_solution(eq, y, ics={y.func(Integer(0)): Integer(1), y.diff(x).subs(x, Integer(0)): Integer(1)})
    # x y'' + y' + y**2 = 0: y = C1 - C1**2 x + ...
    eq = x*y.diff(x, 2) + y.diff(x) + y**2
    s, = series_solution(eq, y, n=5)
    residual = eq.subs(y, s.truncated)
    assert isinstance(residual, Expr) and _at_least(_valuation(residual.doit(), x), Integer(4))


def test_initial_values() -> None:
    eq = y.diff(x, 2) + y
    s, = series_solution(eq, y, ics={y.func(Integer(0)): Integer(1), y.diff(x).subs(x, Integer(0)): Integer(0)})
    assert expand(s.truncated - (1 - x**2/2 + x**4/24)) == 0 and s.constants == ()
    # a value not given leaves its constant
    s, = series_solution(y.diff(x, 3) + y, y, n=5, ics={y.func(Integer(0)): Integer(1),
                                                       y.diff(x, 2).subs(x, Integer(0)): Integer(0)})
    assert s.constants == (C2,)
    # the point of the values is the point of the series
    s, = series_solution(y.diff(x, 2) - x*y, y, n=4, ics={y.func(Integer(1)): Integer(1),
                                                         y.diff(x).subs(x, Integer(1)): Integer(0)})
    assert expand(s.truncated - (1 + (x - 1)**2/2 + (x - 1)**3/6)) == 0
    # not at a regular singular point
    with pytest.raises(ValueError):
        series_solution(x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y, y, ics={y.func(Integer(0)): Integer(1)})


def test_classify_point() -> None:
    bessel = x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y
    assert classify_point(bessel, y, 1) == 'ordinary'
    assert classify_point(bessel, y, 0) == 'regular singular'
    assert classify_point(bessel, y, oo) == 'irregular singular'
