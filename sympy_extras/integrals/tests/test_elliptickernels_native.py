"""Regression tests of sympy-extras#53: the complete elliptic integrals as
kernels (:mod:`sympy_extras.integrals.elliptickernels`) and the elliptic
integrals with a real parameter which came back unevaluated. The values
are compared with mpmath's quadrature, the classical ones with
Byrd–Friedman 610-611 and Gradshteyn–Ryzhik 6.141-6.148."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import Piecewise, cos, elliptic_e, elliptic_k, exp_polar
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.integrals.definite import _parameter_cases, _with_principal_forms, definite_integral
from sympy_extras.integrals.elliptic import elliptic_integral
from sympy_extras.integrals.elliptickernels import beta_weight_integral, kernel_antiderivative, kernel_integral
from sympy_extras.integrals.integral import Integral

t = Symbol('t')
a = Symbol('a', real=True)

_Kernel = Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc]


def _float(point: Rational) -> mpmath.mpf:
    return mpmath.mpf(point.p) / point.q


def _number(e: Expr) -> complex:
    value = numeric_value(e, 100)
    assert value is not None, e
    return complex(value)


def _value_at(value: Expr, point: Rational) -> Optional[complex]:
    at = value.subs(a, point)
    assert not isinstance(at, Piecewise), (value, point)
    if at.has(Integral, oo, -oo, nan, zoo):
        return None
    return _number(at)


def _check(value: Expr, g: _Kernel, nodes: Callable[[mpmath.mpf], Sequence[mpmath.mpf]],
           finite: Sequence[Rational], missing: Sequence[Rational] = ()) -> None:
    for point in finite:
        c = _float(point)
        expected = complex(mpmath.quad(lambda u: g(u, c), list(nodes(c))))
        found = _value_at(value, point)
        assert found is not None, (value, point)
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (value, point, found, expected)
    for point in missing:
        assert _value_at(value, point) is None, (value, point)


def _points(*numbers: tuple[int, int]) -> list[Rational]:
    return [Rational(n, d) for n, d in numbers]


def test_kernel_antiderivatives() -> None:
    # #53: p(t)*K(c*t) + q(t)*E(c*t) has the antiderivative A*K + B*E
    for f in (elliptic_k(t), elliptic_e(t), t * elliptic_k(t), t**3 * elliptic_e(t) - 2 * elliptic_k(t),
              (t**2 + 1) * elliptic_k(a * t), elliptic_e(-3 * t) + t * elliptic_k(-3 * t)):
        F = kernel_antiderivative(f, t)
        assert F is not None, f
        difference = diff(F, t) - f
        for values in ({t: Rational(1, 3), a: Rational(5, 7)}, {t: Rational(-7, 3), a: Rational(1, 5)}):
            assert abs(_number(difference.subs(values))) < 1e-25, (f, values)
    # Byrd–Friedman 610.00, 611.00
    assert kernel_antiderivative(elliptic_k(t), t) == (2 * t - 2) * elliptic_k(t) + 2 * elliptic_e(t)
    assert kernel_antiderivative(elliptic_e(t), t) == (2 * t / 3 - Rational(2, 3)) * elliptic_k(t) \
        + (2 * t / 3 + Rational(2, 3)) * elliptic_e(t)
    # other shapes
    assert kernel_antiderivative(elliptic_k(t) / t, t) is None
    assert kernel_antiderivative(elliptic_k(t**2), t) is None
    assert kernel_antiderivative(elliptic_k(t) * elliptic_e(t), t) is None
    assert kernel_antiderivative(elliptic_k(t) + elliptic_e(2 * t), t) is None


def test_kernel_integrals() -> None:
    # #53: Integral(t*elliptic_k(t), (t, 0, 1)) came back unevaluated
    zero, one = Integer(0), Integer(1)
    assert kernel_integral(elliptic_k(t), t, zero, one) == 2
    assert kernel_integral(elliptic_e(t), t, zero, one) == Rational(4, 3)
    assert kernel_integral(t * elliptic_k(t), t, zero, one) == Rational(10, 9)
    for f, kernel in ((t**2 * elliptic_k(t), lambda u: u * u * mpmath.ellipk(u)),
                      (t * elliptic_e(t) - elliptic_k(t), lambda u: u * mpmath.ellipe(u) - mpmath.ellipk(u))):
        for lower, upper in ((zero, one), (Integer(-2), Rational(1, 2)), (Rational(1, 4), Rational(3, 4))):
            found = kernel_integral(f, t, lower, upper)
            assert found is not None
            expected = complex(mpmath.quad(kernel, [_float(lower), _float(upper)]))
            assert abs(_number(found) - expected) < 1e-10, (f, lower, upper)
    assert kernel_integral(elliptic_k(t), t, zero, oo) is None
    assert kernel_integral(elliptic_k(t) / t, t, zero, one) is None
    assert definite_integral(t * elliptic_k(t), (t, 0, 1)) == Rational(10, 9)
    assert definite_integral(elliptic_k(t), (t, 0, 1)) == 2


def test_kernel_with_a_parameter() -> None:
    # #53: Integral(elliptic_k(a*t), (t, 0, 1)) came back unevaluated; the
    # antiderivative is continuous across a*t = 1, the singularity of K,
    # beyond which K is that of the principal branch (complex)
    value = definite_integral(elliptic_k(a * t), (t, 0, 1))
    _check(value, lambda u, c: mpmath.ellipk(c * u),
           lambda c: [0, 1 / c, 1] if c > 1 else [0, 1],
           _points((1, 2), (-3, 1), (9, 10), (1, 1), (0, 1), (2, 1), (5, 1), (-1, 4)))
    found = _value_at(value, Integer(1))
    assert found is not None and abs(found - 2) < 1e-12


def test_beta_weights() -> None:
    # #53: Integral(elliptic_e(t)/sqrt(1 - t), (t, 0, 1)) came back unevaluated
    zero, one = Integer(0), Integer(1)
    assert beta_weight_integral(elliptic_e(t) / sqrt(1 - t), t, zero, one) == pi**2 / 4
    assert beta_weight_integral(elliptic_k(t) / sqrt(1 - t), t, zero, one) == pi**2 / 2
    assert definite_integral(elliptic_e(t) / sqrt(1 - t), (t, 0, 1)) == pi**2 / 4
    found = beta_weight_integral(3 * t * elliptic_e(t), t, zero, one)
    assert found is not None
    assert abs(_number(found) - complex(mpmath.quad(lambda u: 3 * u * mpmath.ellipe(u), [0, 1]))) < 1e-12
    # no closed form of the series at one, another range, another kernel
    assert beta_weight_integral(elliptic_k(t) / sqrt(t), t, zero, one) is None
    assert beta_weight_integral(elliptic_e(t) / sqrt(1 - t), t, zero, Rational(1, 2)) is None
    assert beta_weight_integral(elliptic_e(2 * t) / sqrt(1 - t), t, zero, one) is None
    # the closed form of hyper((1/2, 1/2, 3), (1, 4), 1) which hyperexpand
    # writes divides by zero: refused, the polynomial route has the value
    assert beta_weight_integral(t**2 * elliptic_k(t), t, zero, one) is None
    assert kernel_integral(t**2 * elliptic_k(t), t, zero, one) == Rational(178, 225)


def test_legendre_form_with_a_parameter() -> None:
    # #53: Integral(1/sqrt((1 - t**2)*(1 - a*t**2)), (t, 0, 1)) came back
    # unevaluated for a real a: elliptic_k(a) for 0 < a < 1, where the
    # roots are ordered by the relations of the cell of the parameter
    value = definite_integral(1 / sqrt((1 - t**2) * (1 - a * t**2)), (t, 0, 1))
    _check(value, lambda u, c: 1 / mpmath.sqrt((1 - u * u) * (1 - c * u * u)),
           lambda c: [0, 1 / mpmath.sqrt(c), 1] if c > 1 else [0, 1],
           _points((1, 2), (1, 4), (9, 10), (-1, 1), (-5, 1), (0, 1), (3, 1)))
    found = _value_at(value, Rational(1, 2))
    assert found is not None and abs(found - complex(mpmath.ellipk(mpmath.mpf(1) / 2))) < 1e-12


def test_binomial_radicands_with_a_parameter() -> None:
    # #53: Integral(1/sqrt(t**3 - a), (t, 1, oo)) was 2*hyper((1/6, 1/2),
    # (7/6,), a*exp_polar(2*I*pi)) under Abs(arg(a) + pi) < pi when the
    # time of the cells was short: that value is the integral for
    # 0 < a < 1 only, its projection to the principal sheet in every cell
    polar = 2 * hyper((Rational(1, 6), Rational(1, 2)), (Rational(7, 6),), a * exp_polar(2 * I * pi))
    principal = 2 * hyper((Rational(1, 6), Rational(1, 2)), (Rational(7, 6),), a)
    assert _with_principal_forms([polar, principal, a]) == [principal, polar, a]
    line = _parameter_cases(1 / sqrt(t**3 - a), t, Integer(1), oo, None)
    assert line is not None and line.line.cuts == [Integer(0), Integer(1)]
    line.classify()
    intervals = [state for state in line.states if state.cell.point is None]
    assert len(intervals) == 3 and all(state.divergent is False for state in intervals)
    assert all(line.agrees(state, principal) for state in intervals)
    assert [line.agrees(state, polar) for state in intervals] == [False, True, False]
    for point in _points((-3, 1), (-1, 2), (1, 2), (3, 1)):
        c = _float(point)
        nodes = [1, mpmath.cbrt(c), mpmath.cbrt(c) + 10, mpmath.inf] if c > 1 else [1, 11, mpmath.inf]
        expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 - c), nodes))
        assert abs(_number(principal.subs(a, point)) - expected) < 1e-7 * (1 + abs(expected)), point


def test_cosine_under_a_root() -> None:
    # #53: Integral(1/sqrt(a - cos(t)), (t, 0, pi)) came back unevaluated:
    # at the half angle it is 2*K(-2/(a - 1))/sqrt(a - 1) for a > 1
    value = definite_integral(1 / sqrt(a - cos(t)), (t, 0, pi))
    _check(value, lambda u, c: 1 / mpmath.sqrt(c - mpmath.cos(u)), lambda c: [0, mpmath.pi],
           _points((2, 1), (11, 10), (5, 1), (17, 1)), _points((1, 2), (1, 1)))
    found = elliptic_integral(1 / sqrt(a - cos(t)), t, 0, pi)
    assert found is not None and found.condition == (a - 1 > 0)
    assert found.value == 2 * elliptic_k(-2 / (a - 1)) / sqrt(a - 1)
    assert elliptic_integral(1 / sqrt(a - cos(t)), t, 0, pi, [a < 0]) is None
