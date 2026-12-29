"""The Rust port of the corrections of the definite integrals of the commits
9d108498, d8471993, 75ac8344, 9fc14130 and cda141c7 (Mellin values on the whole
strip, cases at algebraic and isolated values of the parameters, conditions
kept from case to case, divergence at an infinite end, the sheet of a polar
argument) on the calls of the Python tests: against the values of the integrals
(mpmath) and, where the form is settled, against the Python."""
from __future__ import annotations

import math
import re
from typing import Callable, Union

import mpmath
import pytest

from sympy_extras.assumptions.facts import element
from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import Limit
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import (Abs, atan, besselj, cos, erfc, exp, exp_polar, gamma, log, meijerg, polar_lift,
                                    sin)
from sympy_extras.functions.elementary.piecewise import piecewise_fold
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.sets import Reals
from sympy_extras.settings import configure
from ..conftest import load

rc = load("sympy_extras_rs.core")

x, t, s, z = Symbol('x'), Symbol('t'), Symbol('s'), Symbol('z')
p, q, a, b = Symbol('p'), Symbol('q'), Symbol('a'), Symbol('b')
NONE = Symbol('NONE')
Z = Integer(0)
Point = dict[Basic, Union[Expr, int]]


def _norm(r: object) -> str:
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(r))


def _rust(op: str, *args: Basic) -> Basic:
    found = rc.logic_call(op, list(args))
    assert isinstance(found, Basic)
    return found


def _definite(f: Expr, low: Expr, high: Expr, *assumptions: Boolean) -> Expr:
    found = _rust('definite', Symbol('integral'), f, x, low, high, Tuple(*assumptions), Tuple())
    assert isinstance(found, Expr)
    return found


def _number(e: Basic) -> complex:
    assert isinstance(e, Expr)
    value = numeric_value(e, 100)
    assert value is not None, e
    return complex(value)


def _at(value: Expr, point: Expr) -> complex:
    return _number(piecewise_fold(value.xreplace({s: point})))


def _undefined(e: Expr) -> bool:
    return e.has(Integral, nan, zoo)


# -- the Mellin values

def test_mellin_values_on_the_whole_strip() -> None:
    value = _definite(x**(s - 1)*(exp(-x) - exp(-2*x)), Z, oo)
    with mpmath.workdps(30):
        kernel: Callable[[mpmath.mpf], mpmath.mpf] = lambda u: u**mpmath.mpf(-1.5)*(mpmath.exp(-u) - mpmath.exp(-2*u))
        whole, unit = mpmath.quad(kernel, [0, 1, mpmath.inf]), mpmath.quad(kernel, [0, 1])
        at_zero = mpmath.quad(lambda u: (mpmath.exp(-u) - mpmath.exp(-2*u))/u, [0, 1])
    assert abs(_at(value, Z) - math.log(2)) < 1e-12
    assert abs(_at(value, Rational(-1, 2)) - complex(whole)) < 1e-12
    value = _definite(x**(s - 1)*(exp(-x) - exp(-2*x)), Z, Integer(1))
    assert abs(_at(value, Rational(-1, 2)) - complex(unit)) < 1e-12
    assert abs(_at(value, Z) - complex(at_zero)) < 1e-12
    value = _definite(x**(s - 1)*(cos(x) - cos(2*x)), Z, oo)
    assert abs(_at(value, Z) - math.log(2)) < 1e-12 and abs(_at(value, Integer(-1)) - math.pi/2) < 1e-12


def test_mellin_values_of_sums_whose_terms_converge_nowhere_together() -> None:
    value = _definite(x**(s - 1)*(log(1 + x) - x), Z, oo)
    for point in (Rational(-3, 2), Rational(-7, 4)):
        assert abs(_at(value, point) - _number(pi/(point*sin(pi*point)))) < 1e-12
    assert piecewise_fold(value.xreplace({s: Rational(-1, 2)})).has(Integral)
    value = _definite(x**(s - 1)*(exp(-x) - 1 + x), Z, oo)
    assert abs(_at(value, Rational(-3, 2)) - _number(gamma(Rational(-3, 2)))) < 1e-12
    value = _definite(x**(s - 1)*(besselj(0, x) - 1), Z, oo)
    with mpmath.workdps(30):
        v = mpmath.mpf(-1)/3
        expected = 2**(v - 1)*mpmath.gamma(v/2)/mpmath.gamma(1 - v/2)
    assert abs(_at(value, Rational(-1, 3)) - complex(expected)) < 1e-12
    value = _definite(x**(s - 1)*(x/(1 + x)**2 - exp(-x)), Z, oo)
    assert abs(_at(value, Rational(1, 2)) - (math.pi/2 - math.sqrt(math.pi))) < 1e-12


# -- the quadrature

def _quadrature(f: Expr, low: Expr, high: Expr) -> Union[complex, None]:
    found = _rust('definite', Symbol('quadrature'), f, x, low, high, Tuple())
    return None if found == NONE else complex(_number(found.args[0]).real, _number(found.args[1]).real)


def test_oscillating_quadratures() -> None:
    # (a diverging rule refuted the right value; the periods of cos(x) - cos(2*x) were summed to 0)
    found = _quadrature(x**Rational(-1, 8)*sin(x), Z, oo)
    assert found is not None and abs(found - complex(mpmath.gamma(0.875)*mpmath.sin(mpmath.pi*0.4375))) < 1e-9
    found = _quadrature((1 - cos(Rational(9, 8)*x))/x**2, Z, oo)
    assert found is None or abs(found - 9*math.pi/16) < 1e-9
    assert _quadrature(cos(x) - cos(2*x), Z, oo) is None
    assert _definite(cos(x) - cos(2*x), Z, oo) != 0
    value = _definite(x**(s - 1)*sin(x), Z, oo, s > -1, s < 1)
    assert not value.has(Integral) and abs(_at(value, Rational(1, 2)) - math.sqrt(math.pi/2)) < 1e-12


def test_a_slow_divergence_does_not_converge() -> None:
    assert _rust('definite', Symbol('converges'), atan(x)/x, x, Z, oo, Tuple()) == false
    assert _rust('definite', Symbol('converges'), exp(-x), x, Z, oo, Tuple()) == true


def test_ends_with_parameters_are_checked_in_both_orders() -> None:
    f = 1/sqrt((x - a)*(b - x))
    wrong = I*(log(I*sqrt(a - b)) - log(-I*sqrt(a - b)))
    real = [element(a, Reals), element(b, Reals)]
    for assumptions, expected in ((real, false), (real + [a > b], true)):
        found = _rust('definite', Symbol('verify'), wrong, f, x, a, b, Tuple(*assumptions), Integer(2), Tuple())
        assert found == expected


# -- the cases of the parameters

@pytest.mark.parametrize('constant', [3, 4])
def test_cases_at_the_real_roots_of_a_cubic(constant: int) -> None:
    f = exp((s**3 - constant*s + 1)*x)
    assert _norm(_definite(f, Z, Integer(1))) == _norm(definite_integral(f, (x, 0, 1)))


REAL: list[Boolean] = [element(p, Reals), element(q, Reals)]


def test_assumption_on_a_symbol_outside_the_integral() -> None:
    cases: list[tuple[Expr, Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf]]] = [
        (Abs(x - p), lambda u, v: abs(u - v)), (1/sqrt(Abs(x - p)), lambda u, v: 1/mpmath.sqrt(abs(u - v)))]
    for f, kernel in cases:
        value = _definite(f, Z, Integer(1), *REAL)
        for at in (Rational(-3, 2), Rational(1, 3), Integer(2), Rational(7, 2)):
            with mpmath.workdps(30):
                v = mpmath.mpf(at.p)/at.q
                expected = mpmath.quad(lambda u: kernel(u, v), [0, v, 1] if 0 < v < 1 else [0, 1])
            assert abs(_number(value.subs({p: at})) - complex(expected)) < 1e-12, (f, at)


def test_isolated_value_inside_the_region_of_another_parameter() -> None:
    with configure(timeout=120):
        value = _definite(sin(x)*x**(p - 1)*exp(-q*x), Z, oo, *REAL)
    for at, expected in ((Rational(1, 2), atan(2)), (Integer(3), atan(Rational(1, 3)))):
        assert value.subs({p: Z, q: at}) == expected
    with configure(timeout=120):
        value = _definite(x**(p - 1)*exp(-x)*cos(q*x), Z, oo, *REAL)
    for at in (Rational(1, 2), Rational(5, 2)):
        assert value.subs({p: at, q: Z}) == gamma(at)


def test_the_value_of_another_case_keeps_its_condition() -> None:
    value = _definite(x**p/(x + q), Z, Integer(1), *REAL)
    diverging: list[Point] = [{p: Rational(-3, 2), q: Integer(-2)}, {p: Integer(-2), q: Integer(3)}]
    for at in diverging:
        found = value.subs(at)
        assert found.has(Integral) or found in (oo, -oo), (at, found)
    for u, v in ((-0.5, -2.0), (0.25, 3.0)):
        found = value.subs({p: Rational(int(4*u), 4), q: Integer(int(v))})
        if not found.has(Integral):
            assert abs(_number(found) - complex(mpmath.quad(lambda w: w**u/(w + v), [0, 1]))) < 1e-9, (u, v)


def test_logarithm_of_the_beta_kernel_where_the_integral_diverges() -> None:
    value = _definite((1 - x)**(q - 1)*log(1 - x), Z, Integer(1), element(q, Reals))
    found = value.subs({q: Rational(-1, 2)})
    assert found.has(Integral) or found == -oo
    assert value.subs({q: Integer(2)}) == Rational(-1, 4)
    value = _definite(x**(p - 1)*(1 - x)**(q - 1)*log(1 - x), Z, Integer(1), *REAL)
    diverging: list[Point] = [{p: Rational(1, 2), q: Rational(-1, 3)}, {p: Integer(2), q: Integer(-1)}]
    for at in diverging:
        found = value.subs(at)
        assert found.has(Integral) or found == -oo, (at, found)
    assert value.subs({p: Integer(1), q: Integer(1)}) == -1


def test_hypergeometric_function_at_one_only_where_it_converges() -> None:
    value = _definite(x**(p - 1)*log(1 + x)/(1 + x)**q, Z, oo, *REAL)
    for u in (Rational(1, 3), Z):
        found = value.subs({p: u, q: Rational(5, 2)})
        if not found.has(Integral):
            v = mpmath.mpf(u.p)/u.q
            expected = mpmath.quad(lambda w: mpmath.exp(w*v)*mpmath.log(1 + mpmath.exp(w))/(1 + mpmath.exp(w))**2.5,
                                   [-mpmath.inf, -10, 0, 10, 50, mpmath.inf])
            assert abs(_number(found) - complex(expected)) < 1e-10, u
    assert abs(_number(value.subs({p: Rational(1, 3), q: Rational(1, 2)})) - 36.75358352736874597) < 1e-10


def test_no_unevaluated_limit_of_a_mellin_transform() -> None:
    value = _definite(sin(p*x)*sin(q*x)/x, Z, oo, *REAL)
    assert not value.has(Limit)
    found = value.subs({p: Integer(2), q: Integer(1)})
    # (atanh(1/2) where the time is enough for the G-function)
    assert found.has(Integral) or abs(_number(found) - math.log(3)/2) < 1e-10


def test_isolated_values_of_a_scaled_arctangent() -> None:
    value = _definite(atan(a*x)/(x*(1 + b**2*x**2)), Z, oo, a > 0, element(b, Reals))
    expected = complex(mpmath.pi*mpmath.log(2)/2)
    points: list[Point] = [{a: 2, b: 2}, {a: 2, b: -2}]
    for point in points:
        assert abs(_number(value.subs(point)) - expected) < 1e-12
    assert value.subs({a: 2, b: 0}) == oo
    assert abs(_number(value.subs({a: 3, b: 2})) - math.pi*math.log(2.5)/2) < 1e-12


def test_isolated_values_of_other_integrals() -> None:
    value = _definite(log(1 + a**2*x**2)/(b**2 + x**2), Z, oo, a > 0, b > 0)
    assert abs(_number(value.subs({a: Rational(1, 2), b: 2})) - math.pi*math.log(2)/2) < 1e-12
    value = _definite(sin(b*x)/(1 + x**2), Z, oo, b > 0)
    assert not value.has(Integral)
    expected = mpmath.quadosc(lambda u: mpmath.sin(2*u)/(1 + u**2), [0, mpmath.inf], omega=2)
    assert abs(_number(value.subs({b: 2})) - complex(expected)) < 1e-10
    # no poles of the reflection formula at the integers
    value = _definite(x**(a - 1)*exp(-x)*cos(b*x), Z, oo, a > 0, element(b, Reals))
    for k in (4, 5):
        expected = mpmath.gamma(k)*mpmath.cos(k*mpmath.atan(1.5))/mpmath.mpf(3.25)**(mpmath.mpf(k)/2)
        assert abs(_number(value.subs({a: k, b: Rational(3, 2)})) - complex(expected)) < 1e-11
    assert _definite(atan(a*x)/x, Z, oo, a > 0) == oo


def test_a_conjunction_of_assumptions_is_read_as_a_list() -> None:
    f = 1/((x + a)*(x + b))
    value = _definite(f, Z, oo, element(a, Reals) & element(b, Reals))
    assert not value.has(meijerg)
    assert value.subs({a: 2, b: 2}) == Rational(1, 2)
    assert abs(_number(value.subs({a: 1, b: 3})) - math.log(3)/2) < 1e-12


def test_a_definite_integral_across_the_imaginary_gap() -> None:
    value = _definite(1/((x**2 + 3)*sqrt(x**2 - 1)), Integer(-2), Integer(2))
    assert abs(_number(value) - complex(0.5617358741879549661, -0.9068996821171089253)) < 1e-12


# -- the sheet of a polar argument, the series of the method of brackets

def test_meijerg_on_the_sheet_of_its_polar_argument() -> None:
    half = Rational(1, 2)
    for argument, root in ((polar_lift(-1 + I)**2, -1 + 1j), (polar_lift(-1 - I)**2, -1 - 1j),
                           (2*exp_polar(3*I*pi/2), -1 + 1j), (polar_lift(1 + I)**2, 1 + 1j), (Rational(1, 4), 0.5)):
        found = rc.numeric_value(meijerg([], [], [half], [], argument), 60)
        assert found is not None, argument
        assert abs(complex(float(found[0]), float(found[1])) - complex(root*mpmath.exp(-root**2))) < 1e-12, argument


def test_a_transform_in_the_left_half_plane() -> None:
    found = _rust('definite', Symbol('conditional'), 2*sqrt(t)*erfc(2*t)*exp(-z*t), t, Z, oo, Tuple())
    assert found != NONE
    value = found.args[0]
    assert isinstance(value, Expr)
    for point in (Rational(-1, 2) + I/2, -1 - 2*I, Rational(1, 2) + I, Integer(-3)):
        w = _number(point)
        expected = mpmath.quad(lambda u: 2*mpmath.sqrt(u)*mpmath.erfc(2*u)*mpmath.exp(-w*u), [0, 1, 3, 8, mpmath.inf])
        assert abs(_number(value.subs(z, point)) - complex(expected)) < 1e-10, point


def test_the_isolated_case_of_a_summation_is_not_the_transform() -> None:
    kernels: list[tuple[Expr, Callable[[mpmath.mpf], mpmath.mpf]]] = [
        (exp(-x)*sin(x/2), lambda u: mpmath.exp(-u)*mpmath.sin(u/2)),
        (x*exp(-2*x)*sin(x), lambda u: u*mpmath.exp(-2*u)*mpmath.sin(u))]
    for f, kernel in kernels:
        found = _rust('brackets', Symbol('brackets'), f, x, s)
        assert found != NONE
        transform = found.args[0]
        assert isinstance(transform, Expr)
        for point in (Rational(1, 2), Integer(1), Integer(2)):
            v = mpmath.mpf(point.p)/point.q
            expected = mpmath.quad(lambda u: u**(v - 1)*kernel(u), [0, 1, 10, mpmath.inf])
            assert abs(_number(transform.subs(s, point)) - complex(expected)) < 1e-10, (f, point)
