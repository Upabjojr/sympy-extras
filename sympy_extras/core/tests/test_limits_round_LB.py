"""Limits with parameters, cases and unevaluated objects (limits round, task
LB). Every value is checked numerically next to the point, at sample values
of the parameters."""
import math

import mpmath
import pytest

from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, oo, pi, zoo
from sympy_extras.core.coreerrors import UnknownSignError
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.limits import Limit, heuristics, limit
from sympy_extras.functions import (asin, ceiling, exp, factorial, floor, frac, log, sign, sin, sqrt)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.integral import Integral

x, y, s = Symbol('x'), Symbol('y'), Symbol('s')
k = Symbol('k', integer=True)
t, a = Symbol('t', real=True), Symbol('a', real=True)
p = Symbol('p', positive=True)


def _value(e: Expr, rule: dict[Basic, Basic]) -> complex:
    found = numeric_value(as_expr(e._xreplace_evaluated(rule)), 200)
    assert found is not None, e
    return complex(found)


def _near(e: Expr, z: Symbol, at: Expr, rule: dict[Basic, Basic]) -> complex:
    """The value of ``e`` at ``at`` (``z`` next to its limit point), the
    parameters at ``rule``."""
    return _value(e, {**rule, z: at})


def test_unevaluated_sums_integrals_and_products() -> None:
    # Sum, Integral and Product in the variable raised NotImplementedError ("Don't know how to calculate the
    # mrv"): they are evaluated, or an infinite series, product or integral is taken at the point, or the
    # limit stays unevaluated
    assert limit(Sum(x**k/factorial(k), (k, 0, oo)), x, 0) == 1
    assert limit(Integral(sin(s)/s, s, 0, x), x, oo) == pi/2
    assert limit(Product(1 + x/k**2, (k, 1, oo)), x, 0) == 1
    assert limit(x*Sum(exp(-k*x), (k, 1, oo)), x, 0, '+') == 1
    assert float(1e-4*mpmath.nsum(lambda j: mpmath.exp(-j*1e-4), [1, mpmath.inf])) == pytest.approx(1, 1e-3)
    assert float(mpmath.nsum(lambda j: 1e-8**j/mpmath.factorial(j), [0, mpmath.inf])) == pytest.approx(1)
    assert float(mpmath.quadosc(lambda u: mpmath.sin(u)/u, [0, mpmath.inf], period=2*mpmath.pi)) \
        == pytest.approx(math.pi/2)
    # no closed form of the series at the point: the limit stays
    stays = Sum(1/(k**k + x), (k, 1, oo))
    assert limit(stays, x, 0) == Limit(stays, x, 0)
    # (the integral with the variable in its integrand, which has to be convergent for x > 0 only)
    assert limit(x*Integral(exp(-x*s)/(1 + s), s, 0, oo), x, oo) == 1
    assert 1e6*float(mpmath.quad(lambda u: mpmath.exp(-1e6*u)/(1 + u), [0, mpmath.inf])) == pytest.approx(1, 1e-5)


def test_limits_containing_limits() -> None:
    # an inner Limit in the outer variable raised NotImplementedError or stayed: it is evaluated first, with
    # the outer variable taken with its sign next to the point (x**y at y = 0 is 1 for x > 0)
    assert limit(Limit(sin(s*x)/x, x, 0)/s, s, 0) == 1
    assert limit(Limit((1 + x/y)**y, y, oo), x, 0) == 1
    assert limit(Limit(x**y, y, 0), x, 0) == 1
    assert limit(Limit(x**y, x, 0), y, 1) == 0


def test_powers_with_a_real_exponent_by_cases() -> None:
    # limit(x**t, x, oo, cases=True) was oo**t, p**x at oo exp(oo*sign(log(p))) for p != 1 and x**2*exp(t*x)
    # at -oo raised "Result depends on the sign of -sign(t)"
    found = limit(x**t, x, oo, cases=True)
    assert isinstance(found, Piecewise)
    assert set(found.args) == set(Piecewise((0, t < 0), (1, Eq(t, 0)), (oo, t > 0)).args)
    found = limit(p**x, x, oo, cases=True)
    assert isinstance(found, Piecewise)
    assert set(found.args) == set(Piecewise((oo, p > 1), (1, Eq(p, 1)), (0, p < 1)).args)
    assert limit(x**2*exp(t*x), x, -oo, cases=True) == Piecewise((0, t > 0), (oo, True))
    assert _near(x**2*exp(t*x), x, Integer(-10**4), {t: Rational(1, 100)}).real < 1e-30
    assert _near(x**2*exp(t*x), x, Integer(-10**4), {t: Integer(0)}).real == 10**8


def test_a_complex_exponent_at_zero() -> None:
    # x**(1 + I) at 0 raised "Not sure of sign of 1 + I": its modulus is x, which goes to 0
    assert limit(x**(1 + I), x, 0) == 0
    assert abs(_near(x**(1 + I), x, Rational(1, 10**20), {})) < 1e-19


def test_values_on_a_branch_cut_from_the_side_of_a_parameter() -> None:
    # log(t + I*x) at 0 from below was log(t), the value from above, wrong for t < 0 where it is
    # log(-t) - I*pi; sqrt(t + I*x) the same (SymPy 1.14 too), asin(t + I*x) from above asin(t), wrong for
    # t > 1. The generic limit cannot be given: UnknownSignError, the cases with cases=True
    for e, side in ((log(t + I*x), '-'), (sqrt(t + I*x), '-'), (asin(t + I*x), '+')):
        with pytest.raises(UnknownSignError):
            limit(e, x, 0, side)
    found = limit(log(t + I*x), x, 0, '-', cases=True)
    assert found == Piecewise((log(t), t > 0), (-oo, Eq(t, 0)), (log(t) - 2*I*pi, t < 0))
    for at in (Integer(-2), Integer(3)):
        want = _near(log(t + I*x), x, -Rational(1, 10**30), {t: at})
        assert abs(_value(found, {t: at}) - want) < 1e-20
    # (from above the value is the one at the point: nothing changes)
    assert limit(log(t + I*x), x, 0, '+') == log(t)
    # wrong whatever the sign: asin(1 + v + I*x) from above was asin(1 + v), the value from below; the limit
    # stays (its imaginary part is acosh(1 + v), not -acosh(1 + v))
    v = Symbol('v', positive=True)
    e = asin(1 + v + I*x)
    assert limit(e, x, 0, '+') == Limit(e, x, 0, '+')
    near = _near(e, x, Rational(1, 10**30), {v: Integer(2)})
    assert near.imag == pytest.approx(math.acosh(3)) and _value(asin(1 + v), {v: Integer(2)}).imag < 0


def test_piecewise_conditions_with_a_parameter() -> None:
    # Piecewise((1, x < t), (2, True)) next to 0 from the right was 2, which is wrong for t > 0
    e = Piecewise((1, x < t), (2, True))
    with pytest.raises(UnknownSignError):
        limit(e, x, 0, '+')
    found = limit(e, x, 0, '+', cases=True)
    assert found == Piecewise((1, t > 0), (2, True))
    for at, want in ((Integer(1), 1), (Integer(0), 2), (Integer(-1), 2)):
        assert _value(found, {t: at}) == _near(e, x, Rational(1, 10**30), {t: at}) == want
    # conditions in the parameters only: the limit of each piece (it stayed unevaluated)
    assert limit(Piecewise((x, Eq(t, 0)), (sin(x)/x, True)), x, 0) == Piecewise((0, Eq(t, 0)), (1, True))
    # a condition with a parameter at an infinite point: invalid comparison of zoo
    assert limit(Piecewise((x, x < a), (x**2, True)), x, oo) == oo


def test_floor_and_ceiling_at_a_point_with_a_parameter() -> None:
    # floor(x + t) at 0 from the left was floor(t), wrong at every integer t (t - 1 there); ceiling(t + x)
    # from the right and frac the same
    assert limit(floor(x + t), x, 0, '-') == ceiling(t) - 1
    assert limit(ceiling(x + t), x, 0, '+') == floor(t) + 1
    assert limit(frac(x + t), x, 0, '-') == t - ceiling(t) + 1
    assert limit(ceiling(t - x), x, 0, '+') == ceiling(t)
    for at in (Integer(2), Rational(5, 2), Integer(-1)):
        h = Rational(1, 10**20)
        assert _value(ceiling(t) - 1, {t: at}) == _near(floor(x + t), x, -h, {t: at})
        assert _value(floor(t) + 1, {t: at}) == _near(ceiling(x + t), x, h, {t: at})
        assert abs(_value(t - ceiling(t) + 1, {t: at}) - _near(frac(x + t), x, -h, {t: at})) < 1e-19


def test_cases_where_another_term_of_a_sum_leads() -> None:
    # exp(x)/(exp(x) + t) at -oo with cases=True was 0: at t = 0 it is 1, where the term exp(x) leads
    found = limit(exp(x)/(exp(x) + t), x, -oo, cases=True)
    assert found == Piecewise((1, Eq(t, 0)), (0, True))
    assert _near(exp(x)/(exp(x) + t), x, Integer(-100), {t: Integer(0)}) == 1
    assert abs(_near(exp(x)/(exp(x) + t), x, Integer(-100), {t: Integer(2)})) < 1e-40


def test_sign_of_a_vanishing_argument_with_a_parameter() -> None:
    # sign(exp(a/x) - 1) at oo was 1, its sign is the one of a (the leading term of the sign went through
    # the series of the argument)
    assert limit(sign(exp(a/x) - 1), x, oo) == sign(a)
    assert _near(sign(exp(a/x) - 1), x, Integer(10**6), {a: Integer(-1)}) == -1


def test_heuristics_at_infinity_forget_the_assumptions_of_the_variable() -> None:
    # heuristics(m*sin(pi/m), m, oo) was 0 for an integer m: 1/m was written in the same integer symbol, and
    # sin(pi/m) became sin(pi*m) = 0
    m = Symbol('m', integer=True, positive=True)
    assert heuristics(m*sin(pi/m), m, oo, '-') == pi
    assert _near(m*sin(pi/m), m, Integer(10**8), {}).real == pytest.approx(math.pi)


def test_bounds_of_oscillations_which_cancel_are_no_limit() -> None:
    # x*(Si(x) - pi/2) + cos(x) at oo was AccumBounds(-2, 2): the bound of x*(Si(x) - pi/2), which is
    # -cos(x) + O(1/x), plus that of cos(x), as if they were independent; the limit is 0 (it stayed unevaluated
    # until known bugs, batch 31, which writes Si(x) in waves of x: -sin(x)/x)
    from sympy_extras.functions import Si, cos
    e = x*(Si(x) - pi/2) + cos(x)
    assert limit(e, x, oo) == 0
    assert abs(float(mpmath.mpf(10)**6*(mpmath.si(10**6) - mpmath.pi/2) + mpmath.cos(10**6))) < 1e-5
    # (one oscillation, or the sum written in one phase: the bounds are exact)
    assert str(limit(sin(x) + cos(x), x, oo)) == 'AccumBounds(-sqrt(2), sqrt(2))'


def test_special_functions_at_a_directed_infinity_are_no_value() -> None:
    # airyai(I*x) at oo was airyai(oo*I), gamma(I*x) gamma(oo*I): a function at an infinity off the real axis
    # which does not evaluate is no value (gamma(I*x) has the value 0 from the asymptotics of task LA:
    # |gamma(I*x)| ~ sqrt(2*pi/x)*exp(-pi*x/2)); airyai(I*x) is zoo since known bugs, batch 31 (its modulus
    # grows as exp(sqrt(2)*x**(3/2)/3) while its phase turns, as exp(I*x)*exp(x))
    from sympy_extras.functions import airyai, gamma
    assert limit(airyai(I*x), x, oo) == zoo
    assert limit(gamma(I*x), x, oo) == 0
