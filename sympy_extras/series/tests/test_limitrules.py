"""Limits which need a case at the poles of a gamma function in the
parameters, an asymptotic form or a modulus, against numerical values and
the limits at given parameters."""
from __future__ import annotations

import time

from sympy_extras.assumptions.limits import limit as limit_under
from sympy_extras.core import Expr, I, Integer, Rational, Symbol, oo, pi, sqrt, zoo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import as_expr
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import (Ei, beta, binomial, catalan, exp, factorial, factorial2, gamma, harmonic, lambertw,
                                    log, polygamma, zeta)
from sympy_extras.functions.elementary.piecewise import Piecewise

a, b, c, x = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('x')


def _number(e: Expr) -> complex:
    value = numeric_value(as_expr(e.doit()), 80)
    assert value is not None, e
    return complex(value)


def _same(first: Expr, second: Expr) -> bool:
    return abs(_number(first) - _number(second)) < 1e-12


def test_poles_of_gamma_functions_in_a_parameter_at_zero() -> None:
    # every one of these was 0 (1 for the quotient) for all b: at the integers where the gamma function has a pole
    # the limit is another one
    cases = [(gamma(x - b)*x, (0, 1, 2, 5)), (x*gamma(x + b), (0, -1, -4)), (x*polygamma(0, x + b), (0, -3)),
             (x**2*polygamma(1, x - b), (0, 2)), (gamma(2*x - b)/gamma(x - b), (0, 1, 3)), (x*factorial(x - b), (1, 2, 4)),
             (x*harmonic(x + b), (-1, -3)), (x*zeta(x + b), (1,))]
    for e, values in cases:
        found = limit(e, x, 0)
        assert isinstance(found, Piecewise), e
        for value in values:
            at = limit(as_expr(e.subs(b, value)), x, 0)
            assert at != 0 and not isinstance(at, Limit)
            assert _same(as_expr(found.subs(b, value)), at), (e, value)
            # (the instance against its value near the point)
            near = as_expr(e.subs(b, value).subs(x, Rational(1, 10**12)))
            assert abs(_number(near) - _number(at)) < 1e-6
        generic = limit(as_expr(e.subs(b, Rational(1, 3))), x, 0)
        assert _same(as_expr(found.subs(b, Rational(1, 3))), generic)


def test_poles_of_gamma_functions_in_a_parameter_at_infinity() -> None:
    found = limit(gamma(-b + 1/x)/x, x, oo)
    for value in (0, 1, 2, 3, 6):
        assert found.subs(b, value) == Rational((-1)**value)/factorial(value)
    for other in (Integer(-2), Rational(1, 2)):
        assert found.subs(b, other) == 0
    # a symbol known to be a nonnegative integer: one value, (-1)**n/n!
    n = Symbol('n', integer=True, nonnegative=True)
    known = limit(gamma(-n + 1/x)/x, x, oo)
    assert not known.has(Piecewise) and known.subs(n, 3) == Rational(-1, 6)
    # no case where the parameter is at no pole
    p = Symbol('p', positive=True)
    assert limit(x*gamma(x + p), x, 0) == 0
    # the pole which the value shows needs none
    assert limit(gamma(x + b), x, 0) == gamma(b)


def test_poles_of_two_parameters() -> None:
    for e in (x*beta(x + a, b), x*binomial(x + a, b)):
        found = limit(e, x, 0)
        for first in (Integer(-1), Integer(-2), Rational(1, 2)):
            at = {a: first, b: Rational(5, 2)}
            assert _same(as_expr(found.subs(at)), limit(as_expr(e.subs(at)), x, 0)), (e, first)
    # (the limit at a = -1 was not found either)
    assert limit(x*beta(x - 1, Rational(5, 2)), x, 0) == Rational(-3, 2)
    # both functions at a pole: the one with b = 0 was lost when the classes were more than the bound
    e = x**2*harmonic(b + 2*x)*polygamma(0, b + x)
    assert limit(e, x, 0).subs(b, -2) == Rational(1, 2)


def test_powers_of_infinity_under_assumptions() -> None:
    # the limit stayed unevaluated: the sign of c - b was decided, and oo**(c - b) kept
    for e in (x*gamma(c + x - 1)/gamma(b + x), gamma(x + c)/gamma(x + b)):
        found = limit_under(e, x, oo)
        assert found.subs({b: 1, c: 2}) == oo and found.subs({b: 2, c: 2}) == 1 and found.subs({b: 2, c: 1}) == 0
    found = limit_under(x*gamma(x)/gamma(b + x), x, oo)
    assert [found.subs(b, value) for value in (0, 1, 2)] == [oo, 1, 0]


def test_exponentials_of_complex_arguments() -> None:
    # "Result depends on the sign of I" was raised
    assert limit(x*exp(1/sqrt(-x)), x, 0) == 0
    assert limit(x*exp(1/sqrt(-x)), x, 0, '-') == -oo
    assert limit(exp(-1/sqrt(x))/x, x, 0, '-') == zoo
    assert limit(exp(-1/sqrt(x))/x, x, 0) == 0
    assert limit(x**3*exp(-x + I*x), x, oo) == 0


def test_ei_along_a_vertical_line() -> None:
    # raised; the values at 10**(-8) differ from the limits by about 10**(-8)
    for e, direction, value in ((Ei(1 - I/x), '+', -I*pi), (Ei(1 - I/x), '-', I*pi), (Ei(I/x), '+', I*pi)):
        assert limit(e, x, 0, direction) == value
        near = Rational(1 if direction == '+' else -1, 10**8)
        assert abs(_number(as_expr(e.subs(x, near))) - _number(value)) < 1e-6


def test_lambertw_at_infinity() -> None:
    # unevaluated
    assert limit(lambertw(x), x, oo) == oo
    assert limit(lambertw(x) - log(x) + log(log(x)), x, oo) == 0
    assert limit(exp(lambertw(x))*log(x)/x, x, oo) == 1
    assert limit(lambertw(x, -1), x, 0, '-') == -oo


def test_double_factorials() -> None:
    # ValueError, for a value of the function at a rational number which is no integer
    assert limit(factorial2(1/x), x, 0) == oo
    assert isinstance(limit(factorial2(1/x), x, 0, '-'), Limit)
    assert limit(factorial2(x)/factorial(x), x, oo) == 0
    # it was 0, the product is factorial(x) at the integers
    assert isinstance(limit(factorial2(x)*factorial2(x - 1)/factorial(x), x, oo), Limit)


def test_catalan_numbers() -> None:
    # not found after 6 s: the series asked for the limit again
    start = time.process_time()
    assert limit(catalan(x - 2), x, 0) == 0
    assert limit(catalan(x - 2)/x, x, 0) == limit(gamma(x - Rational(3, 2))*x/(16*sqrt(pi)*gamma(x + 1))/x, x, 0)
    assert limit(catalan(x - 2)/catalan(x), x, oo) == Rational(1, 16)
    assert time.process_time() - start < 5


def test_sums_of_quotients_of_gamma_functions_and_powers() -> None:
    # 7 s and 11 s for the first two
    third = Rational(1, 3)
    start = time.process_time()
    assert limit(gamma(x + Rational(1, 2))/gamma(x) - sqrt(x), x, oo) == 0
    assert limit(gamma(x + third)/gamma(x) - x**third, x, oo) == 0
    assert limit(x**(2*third)*(gamma(x + third)/gamma(x) - x**third), x, oo) == Rational(-1, 9)
    assert limit(sqrt(x)*(gamma(x + Rational(1, 2))/gamma(x) - sqrt(x)), x, oo) == Rational(-1, 8)
    assert limit(gamma(x + 3)/gamma(x) - x**3 - 3*x**2, x, oo) == oo
    assert limit(gamma(x) - gamma(x + 1), x, oo) == -oo
    assert limit(factorial(x)/x**x + 5, x, oo) == 5
    assert limit(gamma(x + 1) - x*gamma(x), x, oo) == 0
    assert time.process_time() - start < 12
