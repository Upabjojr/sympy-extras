"""Tests of the front end of the definite integration by Meijer
G-functions (:mod:`sympy_extras.integrals.meijer_substitutions`, task ME):
finite ranges, half lines, substitutions which make the arguments
monomials, and the cases of the parameters. Every value is compared with
mpmath's quadrature of the integrand written independently with mpmath's
functions, at several values of the parameters; each of these integrals
had no value (``None``) before."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_value
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.functions import besselj, cos, cosh, elliptic_e, elliptic_k, exp, log, sin, sqrt
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.hyper import MeijerG
from sympy_extras.integrals.meijer_substitutions import (finite_integral, half_line_integral, integral_up_to,
                                                         monomial_arguments, substitutions)
from sympy_extras.integrals.meijerint import meijerint_definite

ZERO = Integer(0)
ONE = Integer(1)
R = Rational

x = Symbol('x')
a = Symbol('a', positive=True)
b = Symbol('b', positive=True)
r = Symbol('r', real=True)

Integrand = Callable[[mpmath.mpf], mpmath.mpf]


def _value(e: Expr, values: dict[Symbol, Expr]) -> complex:
    found = reliable_value(e, 20, values)
    assert found is not None, e
    return complex(found)


def _quad(integrand: Integrand, points: list[mpmath.mpf]) -> complex:
    with mpmath.workdps(25):
        return complex(mpmath.quad(integrand, points))


#: the ends of the quadrature, from the values of the parameters
Points = Callable[[dict[str, mpmath.mpf]], list[mpmath.mpf]]
#: the integrand written with mpmath, from the values of the parameters
Factory = Callable[[dict[str, mpmath.mpf]], Integrand]


def _numbers(sample: dict[Symbol, Expr]) -> dict[str, mpmath.mpf]:
    """The values of the parameters as mpmath numbers, by name."""
    return {s.name: _mp(v) for s, v in sample.items()}


def _agrees(found: Optional[tuple[Expr, Boolean]], integrand: Factory, points: Points,
            samples: list[dict[Symbol, Expr]]) -> None:
    """The value found is the quadrature at each sample of the parameters,
    where its condition holds."""
    assert found is not None
    value, condition = found
    assert not value.has(MeijerG), value
    for sample in samples:
        holds = condition.subs(sample) if condition is not true else true
        assert holds is true, (condition, sample)
        numbers = _numbers(sample)
        expected = _quad(integrand(numbers), points(numbers))
        got = _value(value, sample)
        assert abs(got - expected) < 1e-12 * max(1.0, abs(expected)), (value, sample, got, expected)


def _fixed(*ends: float) -> Points:
    return lambda s: [mpmath.mpf(e) for e in ends]


def _mp(e: Expr) -> mpmath.mpf:
    found = reliable_value(e, 25, {})
    assert found is not None
    return mpmath.mpf(complex(found).real)


INF = float('inf')
NO_PARAMETERS: list[dict[Symbol, Expr]] = [{}]
A_VALUES: list[dict[Symbol, Expr]] = [{a: R(1, 3)}, {a: ONE}, {a: Integer(3)}]


def test_one_g_function_up_to_its_singular_point() -> None:
    # None before: the Heaviside form K(x**2)*Heaviside(1 - x) failed the
    # conditions of the product theorem (|arg| = pi at the singular point)
    _agrees(meijerint_definite(elliptic_k(x**2) * x, x, ZERO, ONE),
            lambda s: lambda t: mpmath.ellipk(t**2) * t, _fixed(0, 1), NO_PARAMETERS)
    _agrees(meijerint_definite(elliptic_e(x**2) * x, x, ZERO, ONE),
            lambda s: lambda t: mpmath.ellipe(t**2) * t, _fixed(0, 1), NO_PARAMETERS)
    _agrees(meijerint_definite(elliptic_k(x), x, ZERO, ONE),
            lambda s: lambda t: mpmath.ellipk(t), _fixed(0, 1), NO_PARAMETERS)
    _agrees(meijerint_definite(x * elliptic_k(x), x, ZERO, ONE),
            lambda s: lambda t: t * mpmath.ellipk(t), _fixed(0, 1), NO_PARAMETERS)
    assert meijerint_definite(elliptic_k(x**2) * x, x, ZERO, ONE) == (ONE, true)


def test_one_g_function_up_to_a_point() -> None:
    _agrees(integral_up_to(exp(-x**2), x, Integer(2)),
            lambda s: lambda t: mpmath.exp(-t**2), _fixed(0, 2), NO_PARAMETERS)
    _agrees(integral_up_to(exp(-a * x**2) * x**2, x, ONE),
            lambda s: lambda t: mpmath.exp(-s['a'] * t**2) * t**2, _fixed(0, 1), A_VALUES)
    # the singular point of 1/(1 + x**2) is off the positive axis
    _agrees(integral_up_to(1 / (1 + x**2), x, Integer(3)),
            lambda s: lambda t: 1 / (1 + t**2), _fixed(0, 3), NO_PARAMETERS)


def test_singular_point_inside_the_range_is_refused() -> None:
    # K(x**2) has its singular point at x = 1, inside (0, 2), where the
    # G-function is not the function: no value rather than a wrong one
    found = integral_up_to(elliptic_k(x**2) * x, x, Integer(2), heaviside_form=False)
    assert found is None


def test_finite_ranges_split_at_the_points() -> None:
    # None before: the translation by the lower end left exp(-(x - 1)**2)
    _agrees(meijerint_definite(exp(-x**2), x, Integer(-1), Integer(2)),
            lambda s: lambda t: mpmath.exp(-t**2), _fixed(-1, 0, 2), NO_PARAMETERS)
    _agrees(meijerint_definite(exp(-x**2), x, ONE, Integer(2)),
            lambda s: lambda t: mpmath.exp(-t**2), _fixed(1, 2), NO_PARAMETERS)
    _agrees(meijerint_definite(1 / (1 + x**2), x, Integer(-1), Integer(2)),
            lambda s: lambda t: 1 / (1 + t**2), _fixed(-1, 2), NO_PARAMETERS)
    _agrees(meijerint_definite((1 + x**2)**R(-3, 2), x, ONE, Integer(2)),
            lambda s: lambda t: (1 + t**2)**mpmath.mpf(-1.5), _fixed(1, 2), NO_PARAMETERS)
    _agrees(meijerint_definite(sqrt(1 - x**2), x, Integer(-1), ONE),
            lambda s: lambda t: mpmath.sqrt(1 - t**2), _fixed(-1, 1), NO_PARAMETERS)
    # a parameter in an end
    _agrees(meijerint_definite(exp(-a * x**2), x, -ONE, a),
            lambda s: lambda t: mpmath.exp(-s['a'] * t**2), lambda s: [mpmath.mpf(-1), mpmath.mpf(0), s['a']],
            A_VALUES)


def test_reversed_finite_range() -> None:
    found = meijerint_definite(exp(-x**2), x, Integer(2), Integer(-1))
    assert found is not None
    expected = -_quad(lambda t: mpmath.exp(-t**2), _fixed(-1, 2)({}))
    assert abs(_value(found[0], {}) - expected) < 1e-12


def test_finite_integral_helper() -> None:
    found = finite_integral(exp(-x**2), x, Integer(-1), Integer(2), {ZERO})
    assert found is not None and found[1] is true
    expected = _quad(lambda t: mpmath.exp(-t**2), _fixed(-1, 2)({}))
    assert abs(_value(found[0], {}) - expected) < 1e-12


def test_half_line_by_inversion() -> None:
    # (1, oo) is (0, 1) for x = 1/u, the arguments still monomials
    found = half_line_integral(elliptic_k(1 / x**2) / x**3, x, ONE, {ZERO})
    _agrees(found, lambda s: lambda t: mpmath.ellipk(1 / t**2) / t**3, _fixed(1, INF), NO_PARAMETERS)
    _agrees(meijerint_definite(elliptic_k(1 / x**2) / x**3, x, ONE, oo),
            lambda s: lambda t: mpmath.ellipk(1 / t**2) / t**3, _fixed(1, INF), NO_PARAMETERS)


def test_quadratic_substitution() -> None:
    # u = x**2 + 1, then (1, oo) by a Heaviside form: None before
    found = meijerint_definite(sin(sqrt(x**2 + 1)) / sqrt(x**2 + 1), x, ZERO, oo)
    assert found is not None and found[1] is true
    # pi*J0(1)/2 (Gradshteyn-Ryzhik 3.876.1), and by quadrature between the
    # zeros of the oscillation
    with mpmath.workdps(20):
        expected = mpmath.quadosc(lambda t: mpmath.sin(mpmath.sqrt(t**2 + 1)) / mpmath.sqrt(t**2 + 1),
                                  [0, mpmath.inf], zeros=lambda n: mpmath.sqrt((n * mpmath.pi)**2 - 1))
    assert abs(_value(found[0], {}) - complex(expected)) < 1e-12
    assert abs(_value(found[0], {}) - float(mpmath.pi * mpmath.besselj(0, 1) / 2)) < 1e-14
    _agrees(meijerint_definite(exp(-sqrt(x**2 + 1)), x, ZERO, oo),
            lambda s: lambda t: mpmath.exp(-mpmath.sqrt(t**2 + 1)), _fixed(0, INF), NO_PARAMETERS)
    _agrees(meijerint_definite(x * exp(-sqrt(x**2 + 1)), x, ZERO, oo),
            lambda s: lambda t: t * mpmath.exp(-mpmath.sqrt(t**2 + 1)), _fixed(0, INF), NO_PARAMETERS)
    _agrees(meijerint_definite(exp(-b * sqrt(x**2 + a**2)), x, ZERO, oo),
            lambda s: lambda t: mpmath.exp(-s['b'] * mpmath.sqrt(t**2 + s['a']**2)), _fixed(0, INF),
            [{a: R(1, 2), b: ONE}, {a: ONE, b: Integer(2)}, {a: Integer(2), b: R(1, 3)}])
    # both sides of the vertex x = 0
    _agrees(meijerint_definite(exp(-sqrt(x**2 + 1)), x, -oo, oo),
            lambda s: lambda t: mpmath.exp(-mpmath.sqrt(t**2 + 1)), _fixed(-INF, 0, INF), NO_PARAMETERS)


def test_no_closed_form_after_the_substitution() -> None:
    # u = x**2 + 1 leaves J0(sqrt(u))*exp(-u) over (1, oo), three
    # G-functions: the value (1/2)*sum((-1/2)**n*J_n(1)) is a Lommel
    # function of two variables, not a G-function of one
    assert meijerint_definite(besselj(0, sqrt(x**2 + 1)) * x * exp(-x**2), x, ZERO, oo) is None


def test_fractional_substitution() -> None:
    # u = 1/(x + 1): exp(-a*x/(1 + x))/(1 + x)**2 is exp(-a*(1 - u))
    _agrees(meijerint_definite(exp(-a * x / (1 + x)) / (1 + x)**2, x, ZERO, oo),
            lambda s: lambda t: mpmath.exp(-s['a'] * t / (1 + t)) / (1 + t)**2, _fixed(0, INF), A_VALUES)
    _agrees(meijerint_definite(exp(-a * x / (1 + x)) / (1 + x)**3, x, ZERO, oo),
            lambda s: lambda t: mpmath.exp(-s['a'] * t / (1 + t)) / (1 + t)**3, _fixed(0, INF), A_VALUES)
    # left of the pole x1 = 1 (u = 1/(1 - x) increases with x) and right of it
    integrand = exp(-a * x / (x - 1)) / (1 - x)**2

    def numeric(s: dict[str, mpmath.mpf]) -> Integrand:
        return lambda t: mpmath.exp(-s['a'] * t / (t - 1)) / (1 - t)**2
    _agrees(meijerint_definite(integrand, x, Integer(-2), ZERO), numeric, _fixed(-2, 0), A_VALUES)
    _agrees(meijerint_definite(integrand, x, -oo, ZERO), numeric, _fixed(-INF, 0), A_VALUES)
    _agrees(meijerint_definite(integrand, x, Integer(2), Integer(5)), numeric, _fixed(2, 5), A_VALUES)


def test_exponential_substitution() -> None:
    _agrees(meijerint_definite(exp(-x - a * exp(-x)), x, ZERO, oo),
            lambda s: lambda t: mpmath.exp(-t - s['a'] * mpmath.exp(-t)), _fixed(0, INF), A_VALUES)
    _agrees(meijerint_definite(exp(a * x - exp(x)), x, -oo, oo),
            # (the integrand is below exp(-400) beyond 6, where mpmath's nodes would take exp(exp(t)))
            lambda s: lambda t: mpmath.exp(s['a'] * t - mpmath.exp(t)), _fixed(-INF, 0, 6), A_VALUES)
    # the mean of the Gumbel distribution
    found = meijerint_definite(x * exp(-x - exp(-x)), x, -oo, oo)
    assert found is not None and abs(_value(found[0], {}) - float(mpmath.euler)) < 1e-14
    _agrees(meijerint_definite(1 / cosh(x), x, -oo, oo),
            lambda s: lambda t: 1 / mpmath.cosh(t), _fixed(-INF, 0, INF), NO_PARAMETERS)
    _agrees(meijerint_definite(1 / cosh(x), x, ZERO, oo),
            lambda s: lambda t: 1 / mpmath.cosh(t), _fixed(0, INF), NO_PARAMETERS)
    _agrees(meijerint_definite(1 / (exp(x) + 1), x, ZERO, oo),
            lambda s: lambda t: 1 / (mpmath.exp(t) + 1), _fixed(0, INF), NO_PARAMETERS)
    assert meijerint_definite(1 / cosh(x), x, -oo, oo) == (pi, true)


def test_monomial_arguments() -> None:
    assert monomial_arguments(exp(-x) * cos(x**2) / (1 + x)**2, x)
    assert not monomial_arguments(cos(x + 1), x)
    assert not monomial_arguments(exp(-sqrt(x**2 + 1)), x)
    assert not monomial_arguments(1 / cosh(x) + log(1 + exp(x)), x)


def test_no_substitution_for_monomial_arguments() -> None:
    assert substitutions(exp(-x) * sin(x), x, ZERO, oo) == []


def test_complex_end_keeps_sympy_route() -> None:
    # an end off the real axis: the rotation onto the positive axis
    found = meijerint_definite(exp(-x), x, ZERO, I)
    assert found is not None
    assert abs(_value(found[0], {}) - complex(1 - mpmath.exp(-1j))) < 1e-14


def _at(found: Optional[tuple[Expr, Boolean]], sample: dict[Symbol, Expr]) -> complex:
    """The value at the sample, where the condition must hold."""
    assert found is not None
    value, condition = found
    assert condition.subs(sample) is true, (condition, sample)
    return _value(value, sample)


def test_sign_cases_of_a_real_parameter() -> None:
    # the condition was r > 0 only (Eq(Abs(arg(r)), 0)): the value at r =
    # 0 and for r < 0 were missing (the Dirichlet integral, pi*sign(r)/2)
    found = meijerint_definite(sin(r * x) / x, x, ZERO, oo)
    assert found is not None and found[1] is true
    for value, expected in [(Integer(3), 1.0), (R(1, 2), 1.0), (ZERO, 0.0), (R(-1, 3), -1.0), (Integer(-2), -1.0)]:
        assert abs(_at(found, {r: value}) - expected * float(mpmath.pi) / 2) < 1e-14
    # the integral of J_1(r*x)/x is sign(r)
    found = meijerint_definite(besselj(1, r * x) / x, x, ZERO, oo)
    assert found is not None and found[1] is true
    for value, expected in [(Integer(2), 1.0), (ZERO, 0.0), (R(-1, 2), -1.0)]:
        assert abs(_at(found, {r: value}) - expected) < 1e-14
        if value != 0:
            vv = _mp(value)
            with mpmath.workdps(20):
                quadrature = mpmath.quadosc(lambda t: mpmath.besselj(1, vv * t) / t, [0, mpmath.inf],
                                            period=2 * mpmath.pi / abs(vv))
            assert abs(_at(found, {r: value}) - complex(quadrature)) < 1e-10


def test_no_case_where_the_integral_diverges() -> None:
    # exp(-r*x**2) diverges for r <= 0: no case there
    found = meijerint_definite(exp(-r * x**2), x, -oo, oo)
    assert found is not None
    assert not found[0].has(Piecewise)
    assert found[1].subs(r, -1) is not true and found[1].subs(r, 2) is true


def test_isolated_value_of_the_parameters() -> None:
    # sin(a*x)*cos(b*x)/x: pi/2, 0 for a > b, a < b, and pi/4 at a = b,
    # where the generic value was an unevaluated G-function of argument 1
    # and the condition Ne(a**2/b**2, 1)
    found = meijerint_definite(sin(a * x) * cos(b * x) / x, x, ZERO, oo)
    quarter = float(mpmath.pi) / 4
    samples: list[tuple[dict[Symbol, Expr], float]] = [
        ({a: Integer(2), b: ONE}, 2 * quarter), ({a: ONE, b: Integer(3)}, 0.0),
        ({a: R(3, 2), b: R(3, 2)}, quarter), ({a: ONE, b: ONE}, quarter)]
    for sample, expected in samples:
        assert abs(_at(found, sample) - expected) < 1e-14, sample
    # J0(a*x)*sin(b*x)/x: asin(b/a) for b < a, pi/2 for b >= a
    found = meijerint_definite(besselj(0, a * x) * sin(b * x) / x, x, ZERO, oo)
    samples = [({a: Integer(2), b: ONE}, float(mpmath.asin(mpmath.mpf(1) / 2))),
               ({a: ONE, b: Integer(2)}, 2 * quarter), ({a: R(1, 3), b: R(1, 3)}, 2 * quarter)]
    for sample, expected in samples:
        assert abs(_at(found, sample) - expected) < 1e-14, sample
    # sin(a*x)*sin(b*x)/x**2: pi*min(a, b)/2, a = b included
    found = meijerint_definite(sin(a * x) * sin(b * x) / x**2, x, ZERO, oo)
    samples = [({a: Integer(2), b: ONE}, 2 * quarter), ({a: ONE, b: ONE}, 2 * quarter),
               ({a: Integer(5), b: Integer(5)}, 10 * quarter)]
    for sample, expected in samples:
        assert abs(_at(found, sample) - expected) < 1e-13, sample
