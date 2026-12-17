"""Regression tests of definite integrals which stayed unevaluated for
some values of a real parameter: logarithms over poles
(:mod:`sympy_extras.integrals.dilogarithms`), square roots of quadratics
(:mod:`sympy_extras.integrals.quadraticradicals`), denominators with an
exponential, and integrands which vanish at one value of a parameter.
Every value is compared with mpmath's quadrature at parameters on both
sides of the conditions, and no finite value is given where the integral
diverges."""
from __future__ import annotations

from typing import Callable, Mapping, Optional, Sequence

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import I, nan, zoo
from sympy_extras.functions import Piecewise, exp, log
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.dilogarithms import logarithm_over_poles
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.parameterspace import parameter_space
from sympy_extras.integrals.quadraticradicals import quadratic_radical_integral

t = Symbol('t')
a = Symbol('a', real=True)
b = Symbol('b', real=True)

_Values = Mapping[Symbol, Rational]


def _number(value: Expr, values: _Values) -> Optional[complex]:
    """The number of ``value`` at the parameters; ``None`` where it is
    the unevaluated integral, an infinity or undefined."""
    at = value.subs(dict(values))
    assert not isinstance(at, Piecewise), (value, values)
    if at.has(Integral, oo, -oo, nan, zoo):
        return None
    number = numeric_value(at, 60)
    assert number is not None, (value, values)
    return complex(number)


def _float(number: Rational) -> mpmath.mpf:
    return mpmath.mpf(number.p) / number.q


def _agrees(value: Expr, kernel: Callable[[mpmath.mpf], mpmath.mpc], nodes: Sequence[mpmath.mpf], values: _Values) -> None:
    expected = complex(mpmath.quad(kernel, nodes))
    found = _number(value, values)
    assert found is not None, (value, values)
    assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (value, values, found, expected)


def test_logarithm_over_poles_in_the_cells_of_a_parameter() -> None:
    # the bug: log(t**2 + a)/(t + 2) over (0, 1) was unevaluated for every a
    value = definite_integral(log(a + t**2) / (t + 2), (t, 0, 1))
    for ca in (Integer(-3), Integer(-1), Rational(-1, 4), Integer(0), Rational(1, 9), Integer(1), Integer(5)):
        c = _float(ca)
        nodes = [mpmath.mpf(0), mpmath.mpf(1)]
        if -1 < c < 0:
            nodes.insert(1, mpmath.sqrt(-c))
        _agrees(value, lambda u: mpmath.log(mpmath.mpc(u**2 + c)) / (u + 2), nodes, {a: ca})


def test_logarithm_over_poles_at_samples() -> None:
    # the value between the ends in the forms of the cell of the sample:
    # real where the argument is positive
    f = log(t**2 + a) / (t**2 + b)
    for ca, cb in ((Integer(2), Integer(3)), (Rational(1, 3), Integer(5)), (Integer(4), Rational(1, 7))):
        value = logarithm_over_poles(f, t, Integer(0), Integer(2), {a: ca, b: cb})
        assert value is not None
        _agrees(value, lambda u: mpmath.log(u**2 + _float(ca)) / (u**2 + _float(cb)), [mpmath.mpf(0), mpmath.mpf(2)],
                {a: ca, b: cb})
    # a pole in the range, and a logarithm which does not vanish at
    # infinity over a first power, diverge
    assert logarithm_over_poles(log(t + 2) / (t - 1), t, Integer(0), Integer(2)) is None
    assert logarithm_over_poles(log(t**2 + 2) / (t + 1), t, Integer(0), oo) is None


def test_quadratic_radicals_at_samples() -> None:
    f = t * sqrt((a + t) * (t + 1)) / (b + t)
    for ca, cb in ((Integer(3), Integer(2)), (Rational(-3, 2), Integer(2)), (Integer(-5), Rational(-1, 2)),
                   (Rational(1, 2), Integer(-4))):
        value = quadratic_radical_integral(f, t, Integer(1), Integer(2), {a: ca, b: cb})
        assert value is not None
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(1)] + ([-c] if 1 < -c < 2 else []) + [mpmath.mpf(2)]
        _agrees(value, lambda u: u * mpmath.sqrt(mpmath.mpc((c + u) * (u + 1))) / (d + u), nodes, {a: ca, b: cb})
    # real where the integrand is, without the unit
    real = quadratic_radical_integral(f, t, Integer(1), Integer(2), {a: Integer(3), b: Integer(2)})
    assert real is not None and not real.has(I), real
    # the pole -b in the range
    assert quadratic_radical_integral(f, t, Integer(1), Integer(2), {a: Integer(3), b: Rational(-3, 2)}) is None


def test_square_root_with_two_parameters() -> None:
    # the bug: unevaluated in the regions with b < 1 (the root has a zero
    # in the range) and for a pole -2*a above it
    value = definite_integral(1 / ((2*a + t) * sqrt(b - t**2)), (t, 0, 1))
    for ca, cb in ((Integer(1), Integer(2)), (Integer(1), Rational(1, 4)), (Integer(-2), Integer(3)), (Integer(-2), Rational(1, 2)),
                   (Integer(2), Integer(-3)), (Rational(-3, 4), Integer(7))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(0)] + ([mpmath.sqrt(d)] if 0 < d < 1 else []) + [mpmath.mpf(1)]
        _agrees(value, lambda u: 1 / ((2*c + u) * mpmath.sqrt(mpmath.mpc(d - u**2))), nodes, {a: ca, b: cb})
    assert _number(value, {a: Rational(-1, 4), b: Integer(2)}) is None


def test_numerator_zeros_outside_the_range_cut_nothing() -> None:
    # the bug: the space of t*sqrt((a + t)*(t + 1))/(b + t) over (1, 2)
    # was refused for the factors a and b, where a zero of the integrand
    # meets another at t = 0, outside the range
    space = parameter_space(t * sqrt((a + t) * (t + 1)) / (b + t), t, Integer(1), Integer(2), [a, b], [])
    assert space is not None
    assert a not in space.factors and b not in space.factors, space.factors


def test_exponential_denominators() -> None:
    # the bug: 1/(a + exp(t)) over (0, 1) was unevaluated for every a
    value = definite_integral(1 / (a + exp(t)), (t, 0, 1))
    for ca in (Integer(-5), Integer(-3), Rational(-1, 2), Integer(0), Integer(2)):
        _agrees(value, lambda u: 1 / (_float(ca) + mpmath.exp(u)), [mpmath.mpf(0), mpmath.mpf(1)], {a: ca})
    # the pole log(-a) in the closed range
    for ca in (Integer(-1), Integer(-2), Rational(-5, 2)):
        assert _number(value, {a: ca}) is None, ca


def test_exponential_denominators_with_a_parameter_in_the_exponent() -> None:
    # the bug: unevaluated for every a and b
    value = definite_integral(exp(a*t) / (b + exp(t)), (t, 1, oo))
    for ca, cb in ((Rational(1, 2), Integer(2)), (Integer(-3), Integer(-1)), (Integer(0), Integer(5)), (Rational(-1, 2), Integer(0))):
        c, d = _float(ca), _float(cb)
        _agrees(value, lambda u: mpmath.exp(c*u) / (d + mpmath.exp(u)), [mpmath.mpf(1), mpmath.mpf(10), mpmath.inf], {a: ca, b: cb})
    for ca, cb in ((Integer(2), Integer(1)), (Integer(1), Integer(1)), (Integer(0), Integer(-5))):
        assert _number(value, {a: ca, b: cb}) is None, (ca, cb)
    # both sides of a = 1, where the form changes (the bug: the
    # expansion of lerchphi(-1, 1, 1 - a) was nan)
    value = definite_integral(exp(a*t) / (1 + exp(t)), (t, 0, 1))
    for ca in (Integer(-2), Integer(0), Rational(1, 2), Integer(1), Integer(3)):
        _agrees(value, lambda u: mpmath.exp(_float(ca)*u) / (1 + mpmath.exp(u)), [mpmath.mpf(0), mpmath.mpf(1)], {a: ca})


def test_integrand_which_vanishes_at_a_value_of_a_parameter() -> None:
    # the bug: unevaluated at b = 0, where the integrand is 0
    value = definite_integral(b / ((t**2 - a**2) * (t**2 - b)), (t, 0, oo))
    assert _number(value, {a: Integer(0), b: Integer(0)}) in (None, 0)
    assert _number(value, {a: Integer(2), b: Integer(0)}) == 0
    value = definite_integral(a / (t - a), (t, -1, 1))
    assert _number(value, {a: Integer(0)}) == 0
    _agrees(value, lambda u: 3 / (u - 3), [mpmath.mpf(-1), mpmath.mpf(1)], {a: Integer(3)})
    assert _number(value, {a: Rational(1, 2)}) is None


def test_limit_of_a_branch_keeps_its_condition() -> None:
    # the bug, a wrong value: (0, Eq(b, 0)) for every a, the limit at b =
    # 0 of the branch 0 of a = 1 alone; the integral diverges at b = 0
    value = definite_integral((a - 1) / ((t - a) * (t - b)), (t, 0, 1))
    for ca in (Integer(2), Integer(-3), Rational(1, 2)):
        assert _number(value, {a: ca, b: Integer(0)}) is None, (value, ca)
    _agrees(value, lambda u: 1 / ((u - 2) * (u + 1)), [mpmath.mpf(0), mpmath.mpf(1)], {a: Integer(2), b: Integer(-1)})


def test_every_wall_between_regions_with_a_value_is_computed() -> None:
    # the bug: four walls at most were computed, and the fifth one, a = b,
    # had the unevaluated integral, at (2, 2) say
    value = definite_integral(t * sqrt((a + t) * (t + 1)) / (b + t), (t, 1, 2))
    for ca, cb in ((Integer(2), Integer(2)), (Rational(-3, 2), Rational(-5, 2)), (Integer(-3), Integer(-3)), (Integer(1), Integer(1)),
                   (Integer(-1), Integer(1)), (Integer(-2), Integer(-2)), (Integer(-2), Rational(1, 2)), (Integer(3), Integer(1)),
                   (Integer(2), Integer(5)), (Rational(1, 2), Integer(-4)), (Integer(1), Rational(1, 2))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(1)] + ([-c] if 1 < -c < 2 else []) + [mpmath.mpf(2)]
        _agrees(value, lambda u: u * mpmath.sqrt(mpmath.mpc((c + u) * (u + 1))) / (d + u), nodes, {a: ca, b: cb})
    assert _number(value, {a: Integer(2), b: Rational(-3, 2)}) is None


def test_complex_poles_under_a_square_root() -> None:
    # the bug: None for a pair of complex poles, so that the cases had
    # logarithms at complex numbers where the integral is real
    f = (2*t - 3) / ((t**2 - a*t + 1) * sqrt(t**2 + b*t + 2))
    for ca, cb in ((Integer(1), Integer(1)), (Integer(-1), Integer(1)), (Rational(1, 2), Integer(-2)), (Integer(0), Integer(0))):
        value = quadratic_radical_integral(f, t, Integer(0), Integer(2), {a: ca, b: cb})
        assert value is not None and not value.has(I)
        c, d = _float(ca), _float(cb)
        _agrees(value, lambda u: (2*u - 3) / ((u**2 - c*u + 1) * mpmath.sqrt(u**2 + d*u + 2)),
                [mpmath.mpf(0), mpmath.mpf(2)], {a: ca, b: cb})
    # over an infinite range, and with a linear radicand
    for g, kernel in (((t + 2) / ((t**2 + 1) * sqrt(3*t**2 + t + 5)),
                       lambda u: (u + 2) / ((u**2 + 1) * mpmath.sqrt(3*u**2 + u + 5))),
                      ((t - 1) / ((t**2 + t + 1) * sqrt(t + 4)), lambda u: (u - 1) / ((u**2 + u + 1) * mpmath.sqrt(u + 4)))):
        number = quadratic_radical_integral(g, t, Integer(0), oo)
        assert number is not None
        _agrees(number, kernel, [mpmath.mpf(0), mpmath.mpf(1), mpmath.mpf(10), mpmath.inf], {})
    # a square under the root
    square = quadratic_radical_integral(t * sqrt((t + 1)**2) / (b + t), t, Integer(1), Integer(2), {b: Integer(3)})
    assert square is not None
    _agrees(square, lambda u: u * (u + 1) / (3 + u), [mpmath.mpf(1), mpmath.mpf(2)], {b: Integer(3)})


def test_repeated_complex_poles_under_a_square_root_at_samples() -> None:
    # the bug: None for a multiple pair of poles, complex or real, whose
    # quadratic has no factor over the rational functions
    for f, kernel, values in (
            ((t + 1) / ((t**2 + t + a)**3 * sqrt(2*t**2 + t + 3)),
             lambda u, c, d: (u + 1) / ((u**2 + u + c)**3 * mpmath.sqrt(2*u**2 + u + 3)),
             ((Integer(1), Integer(0)), (Integer(-7), Integer(0)), (Rational(1, 2), Integer(0)))),
            (sqrt(t**2 + 2*t + 2) / (t**2 + a)**2, lambda u, c, d: mpmath.sqrt(u**2 + 2*u + 2) / (u**2 + c)**2,
             ((Integer(1), Integer(0)), (Integer(-6), Integer(0))))):
        for ca, cb in values:
            value = quadratic_radical_integral(f, t, Integer(0), Integer(2), {a: ca, b: cb})
            assert value is not None and not value.has(I)
            _agrees(value, lambda u: kernel(u, _float(ca), _float(cb)), [mpmath.mpf(0), mpmath.mpf(1), mpmath.mpf(2)], {a: ca, b: cb})
    # a double real pole in the range, where the integral diverges
    assert quadratic_radical_integral(1 / ((t**2 + a)**2 * sqrt(t + 3)), t, Integer(0), Integer(2), {a: Integer(-2)}) is None
    # over a half-line, and with the sum of the boundary terms at infinity
    for g, kernel_ in ((t**3 / ((t**2 + 2)**2 * sqrt(t**2 + t + 1)), lambda u: u**3 / ((u**2 + 2)**2 * mpmath.sqrt(u**2 + u + 1))),
                       (1 / ((t**2 + t + 5)**2 * sqrt(t + 1)), lambda u: 1 / ((u**2 + u + 5)**2 * mpmath.sqrt(u + 1)))):
        number = quadratic_radical_integral(g, t, Integer(0), oo)
        assert number is not None
        _agrees(number, kernel_, [mpmath.mpf(0), mpmath.mpf(1), mpmath.mpf(10), mpmath.inf], {})


def test_repeated_complex_poles_with_two_parameters() -> None:
    # the bug: no value for a < -1, 0 < b < 1 and for b > 1, a + b < 0, and
    # values with I where the integrals are real
    ca: Rational
    cb: Rational
    value = definite_integral(sqrt(b - t**2) / (t**2 + a)**2, (t, 0, 1))
    for ca, cb in ((Integer(-2), Rational(1, 2)), (Integer(-5), Integer(3)), (Integer(-2), Integer(3)), (Integer(2), Integer(3)),
                   (Integer(2), Rational(1, 2)), (Integer(1), Rational(-1, 2)), (Integer(1), Integer(-3)), (Integer(-2), Integer(-1)),
                   (Integer(-2), Integer(0)), (Integer(2), Integer(0)), (Integer(-2), Integer(1)), (Integer(2), Integer(1)),
                   (Integer(-3), Integer(3)), (Integer(1), Integer(-1))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(0)] + ([mpmath.sqrt(d)] if 0 < d < 1 else []) + [mpmath.mpf(1)]
        _agrees(value, lambda u: mpmath.sqrt(mpmath.mpc(d - u**2)) / (u**2 + c)**2, nodes, {a: ca, b: cb})
        if cb.p >= cb.q:
            assert not value.subs({a: ca, b: cb}).has(I), (ca, cb)
    for ca, cb in ((Rational(-1, 2), Integer(2)), (Integer(-1), Integer(2)), (Integer(0), Integer(1)), (Rational(-1, 4), Rational(1, 4))):
        assert _number(value, {a: ca, b: cb}) is None
    value = definite_integral(1 / ((t**2 + a)**2 * sqrt(t**2 + b)), (t, 0, 1))
    for ca, cb in ((Integer(2), Integer(1)), (Integer(1), Integer(3)), (Integer(-2), Integer(1)), (Integer(1), Rational(-1, 2)),
                   (Integer(-2), Rational(-1, 2)), (Integer(1), Integer(-2)), (Integer(-3), Integer(-2)), (Integer(-2), Integer(-3)),
                   (Integer(2), Integer(2)), (Integer(-2), Integer(-2)), (Integer(2), Integer(-1)), (Integer(-2), Integer(-1))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(0)] + ([mpmath.sqrt(-d)] if -1 < d < 0 else []) + [mpmath.mpf(1)]
        _agrees(value, lambda u: 1 / ((u**2 + c)**2 * mpmath.sqrt(mpmath.mpc(u**2 + d))), nodes, {a: ca, b: cb})
        if cb.p > 0:
            assert not value.subs({a: ca, b: cb}).has(I), (ca, cb)
    for ca, cb in ((Integer(2), Integer(0)), (Rational(-1, 2), Integer(2)), (Integer(0), Integer(0))):
        assert _number(value, {a: ca, b: cb}) is None


def test_repeated_complex_poles_over_the_root_of_a_linear_function() -> None:
    # the bug: no value for any a and b; a = 1/4 is a pole of order four,
    # and at a = b - b**2 a pole is the zero of the radicand
    value = definite_integral(t / ((t**2 + t + a)**2 * sqrt(t + b)), (t, 0, 1))
    for ca, cb in ((Integer(1), Integer(1)), (Integer(1), Rational(-1, 2)), (Integer(1), Integer(-2)), (Integer(1), Integer(0)),
                   (Integer(1), Integer(-1)), (Integer(-3), Integer(1)), (Integer(-3), Integer(5)), (Integer(-3), Integer(-5)),
                   (Rational(1, 4), Integer(1)), (Rational(1, 5), Integer(1)), (Rational(1, 4), Rational(1, 2)),
                   (Rational(2, 9), Rational(1, 3)), (Integer(-6), Integer(3)), (Integer(-6), Integer(-2))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(0)] + ([-d] if -1 < d < 0 else []) + [mpmath.mpf(1)]
        _agrees(value, lambda u: u / ((u**2 + u + c)**2 * mpmath.sqrt(mpmath.mpc(u + d))), nodes, {a: ca, b: cb})
        if cb.p >= 0:
            assert not value.subs({a: ca, b: cb}).has(I), (ca, cb)
    for ca, cb in ((Integer(-1), Integer(2)), (Integer(0), Integer(1)), (Integer(-2), Integer(2))):
        assert _number(value, {a: ca, b: cb}) is None


def test_complex_poles_with_two_parameters() -> None:
    value = definite_integral(t / ((t**2 - a) * sqrt(t**2 + b)), (t, 1, 2))
    for ca, cb in ((Integer(-1), Integer(2)), (Integer(-6), Integer(1)), (Integer(-1), Rational(1, 2)), (Integer(-2), Integer(2)),
                   (Integer(0), Integer(2)), (Rational(1, 2), Integer(1)), (Integer(6), Integer(-1)), (Integer(-1), Integer(-2)),
                   (Integer(-3), Integer(-5)), (Integer(5), Integer(0)), (Integer(0), Integer(0))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(1)] + ([mpmath.sqrt(-d)] if 1 < -d < 4 else []) + [mpmath.mpf(2)]
        _agrees(value, lambda u: u / ((u**2 - c) * mpmath.sqrt(mpmath.mpc(u**2 + d))), nodes, {a: ca, b: cb})
        if cb.p > 0:
            # (the bug: logarithms at complex numbers for a < 0)
            assert not value.subs({a: ca, b: cb}).has(I), (ca, cb)
    assert _number(value, {a: Integer(2), b: Integer(1)}) is None


def test_real_form_where_the_radicand_at_the_poles_is_real() -> None:
    # the bug (of the forms for complex poles before they were finished):
    # 0 at a = 0, b = 1/4, where the form of the other sign of the real
    # part of Q(p + I*q) divides by zero, with no wall there
    f = 1 / ((t**2 - a*t + 1) * sqrt(t**2 + b))
    space = parameter_space(f, t, Integer(0), Integer(1), [a, b], [])
    assert space is not None and a not in space.factors and a**2 + 2*b - 2 in space.factors
    assert any(sample[a] == 0 for region in space.regions for sample in region.samples[:region.cells])
    value = definite_integral(f, (t, 0, 1))
    for ca, cb in ((Integer(0), Rational(1, 4)), (Integer(0), Integer(1)), (Integer(0), Integer(3)), (Integer(1), Rational(1, 2)),
                   (Integer(-1), Rational(1, 2)), (Integer(1), Integer(3)), (Integer(-3), Integer(2)), (Integer(1), Rational(-1, 2))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(0)] + ([mpmath.sqrt(-d)] if -1 < d < 0 else []) + [mpmath.mpf(1)]
        _agrees(value, lambda u: 1 / ((u**2 - c*u + 1) * mpmath.sqrt(mpmath.mpc(u**2 + d))), nodes, {a: ca, b: cb})


def test_pair_of_poles_on_both_sides_of_the_zero_of_the_radicand() -> None:
    # the bug: no value for 0 < -a < b**2, two regions in one (b > 0 and b < 0)
    value = definite_integral(1 / ((t**2 + a) * sqrt(t + b)), (t, 1, oo))
    for ca, cb in ((Rational(-1, 2), Integer(2)), (Rational(-1, 2), Rational(-3, 4)), (Rational(-1, 2), Rational(1, 4)),
                   (Integer(2), Integer(1)), (Integer(2), Integer(0)), (Integer(0), Integer(1)), (Integer(3), Integer(-2))):
        c, d = _float(ca), _float(cb)
        nodes = [mpmath.mpf(1)] + ([-d] if -d > 1 else []) + [mpmath.mpf(10), mpmath.inf]
        _agrees(value, lambda u: 1 / ((u**2 + c) * mpmath.sqrt(mpmath.mpc(u + d))), nodes, {a: ca, b: cb})


def test_exponential_denominators_with_the_pole_outside_of_the_range() -> None:
    # the bug: unevaluated for a <= -1, the pole log(-a) below the range
    # (-E < a) or above it (a < -exp(2))
    value = definite_integral(exp(-a*t) / (a + exp(t)), (t, 1, 2))
    for ca in (Integer(-9), Rational(-15, 2), Rational(-27, 10), Integer(-2), Rational(-3, 2), Integer(-1), Rational(-1, 2),
               Integer(0), Integer(2)):
        c = _float(ca)
        _agrees(value, lambda u: mpmath.exp(-c*u) / (c + mpmath.exp(u)), [mpmath.mpf(1), mpmath.mpf(2)], {a: ca})
    assert _number(value, {a: Integer(-5)}) is None
    # a higher power, the integers where 2F1 has no value among the points
    value = definite_integral(exp(a*t) / (b + exp(t))**3, (t, 1, 2))
    for ca, cb in ((Integer(3), Integer(-2)), (Integer(4), Integer(-1)), (Rational(7, 2), Integer(-2)), (Integer(-2), Integer(-9)),
                   (Integer(0), Integer(-9)), (Integer(1), Integer(-9)), (Integer(3), Integer(0)), (Integer(5), Integer(0)),
                   (Integer(5), Integer(1))):
        c, d = _float(ca), _float(cb)
        _agrees(value, lambda u: mpmath.exp(c*u) / (d + mpmath.exp(u))**3, [mpmath.mpf(1), mpmath.mpf(2)], {a: ca, b: cb})
    assert _number(value, {a: Integer(3), b: Integer(-5)}) is None


def test_rational_integrands_have_real_forms() -> None:
    # the bug: right values with logarithms and arctangents at complex
    # numbers where the integral is real
    for f, kernel, inside, outside in (
            (1 / (t**3 - a), lambda u, c: 1 / (u**3 - c), (Rational(1, 2), Integer(9), Integer(-2), Integer(0)), Integer(3)),
            (1 / (t**4 + a), lambda u, c: 1 / (u**4 + c), (Rational(1, 2), Integer(3), Integer(-20), Integer(0)), Integer(-3)),
            (1 / (t**2 - a), lambda u, c: 1 / (u**2 - c), (Rational(1, 2), Integer(5), Integer(-2), Integer(0)), Integer(2))):
        value = definite_integral(f, (t, 1, 2))
        for ca in inside:
            _agrees(value, lambda u: kernel(u, _float(ca)), [mpmath.mpf(1), mpmath.mpf(2)], {a: ca})
            assert not value.subs(a, ca).has(I), (f, ca)
        assert _number(value, {a: outside}) is None
    value = definite_integral(1 / (t**2 + a*t + b), (t, 0, 1))
    for ca, cb in ((Integer(-3), Integer(-1)), (Integer(1), Integer(-3)), (Integer(-4), Rational(7, 2)), (Integer(3), Integer(1)),
                   (Integer(1), Integer(1)), (Integer(2), Integer(1))):
        c, d = _float(ca), _float(cb)
        _agrees(value, lambda u: 1 / (u**2 + c*u + d), [mpmath.mpf(0), mpmath.mpf(1)], {a: ca, b: cb})
        assert not value.subs({a: ca, b: cb}).has(I), (ca, cb)
    assert _number(value, {a: Integer(0), b: Rational(-1, 4)}) is None


def test_large_values_in_radicals_are_not_simplified() -> None:
    # the bug: the cases of two parameters with a root were simplified for
    # what was left of the time limit, without any change in the large ones
    from sympy_extras.integrals.marichev import takes_time, tidy
    f = t * sqrt((a + t) * (t + 1)) / (b + t)
    value = quadratic_radical_integral(f, t, Integer(1), Integer(2), {a: Integer(3), b: Integer(2)})
    assert value is not None and not takes_time(value)
    tidied = tidy(value)
    _agrees(tidied, lambda u: u * mpmath.sqrt((3 + u) * (u + 1)) / (2 + u), [mpmath.mpf(1), mpmath.mpf(2)], {a: Integer(3), b: Integer(2)})
