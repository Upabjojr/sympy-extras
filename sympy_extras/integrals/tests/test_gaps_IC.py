"""Gaps round, task IC: Fourier integrals whose poles change half plane
with complex parameters (:func:`~sympy_extras.integrals.residues.crossing_oscillatory_integral`),
the principal values of such integrals with parameters not known to be
real, and the keyhole principal value of ``x**s*R(x)`` over ``(0, oo)``
with poles on the positive axis
(:func:`~sympy_extras.integrals.principalvalues.keyhole_principal_value`).

Before: ``x*sin(a*x)/(x**2 - b**2)`` over ``(0, oo)`` needed ``a`` and
``b`` real (its principal value; the ordinary integral, which converges
for ``b`` off the real line, was unevaluated after 66 s), and the
principal value of ``x**s/(1 - x)`` was not found.

Every value is compared with mpmath: ``quadosc`` for the ordinary
integrals at complex ``b`` (and real ``a`` of both signs), the average of
the paths indented above and below the poles for the principal values
(which is the principal value at simple poles), at real and complex
values of the parameters."""
from __future__ import annotations

from typing import Callable, Optional, Union

import mpmath

from sympy_extras.assumptions.facts import element
from sympy_extras.core import I, Integer, Rational, S, Symbol, oo, pi
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.core.relational import Eq
from sympy_extras.functions import Abs, Piecewise, cos, exp, im, re, sign, sin, tan
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.principalvalues import (cauchy_principal_value, fourier_principal_value,
                                                    keyhole_principal_value)
from sympy_extras.integrals.residues import crossing_oscillatory_integral, oscillatory_integral
from sympy_extras.sets import Reals

x = Symbol('x')
a, b, s = Symbol('a'), Symbol('b'), Symbol('s')

Number = Union[mpmath.mpf, mpmath.mpc]
Function = Callable[[Number], Number]


def _at(found: Optional[ConditionalValue], values: dict[Symbol, Expr]) -> Optional[complex]:
    """The value at ``values``: the first branch of a ``Piecewise`` whose
    condition holds there; ``None`` where the condition is false."""
    assert found is not None
    value: Expr = found.value
    if isinstance(value, Piecewise):
        for pair in value.args:
            condition = pair.cond.subs(values)
            if isinstance(condition, BooleanTrue):
                value = pair.expr
                break
            assert isinstance(condition, BooleanFalse), condition
        else:
            return None
    else:
        condition = found.condition.subs(values)
        if not isinstance(condition, BooleanTrue):
            assert isinstance(condition, BooleanFalse), condition
            return None
    result = numeric_value(value.subs(values), 120)
    assert result is not None
    return complex(result)


def _close(u: Optional[complex], v: Number, tolerance: float = 1e-10) -> None:
    assert u is not None
    assert abs(u - complex(v)) < tolerance * (1 + abs(complex(v))), (u, v)


def _quadosc(f: Function, omega: mpmath.mpf, line: bool) -> Number:
    with working_digits(25):
        right = mpmath.quadosc(f, [0, mpmath.inf], omega=omega)
        if not line:
            return right
        return right + mpmath.quadosc(lambda t: f(-t), [0, mpmath.inf], omega=omega)


def _mp(e: Expr) -> mpmath.mpc:
    found = numeric_value(e, 100)
    assert found is not None
    return found


# ---------------------------------------------------------------------------
# The ordinary integrals with complex parameters

SINE = crossing_oscillatory_integral(x*sin(a*x)/(x**2 - b**2), x, S.Zero, oo)

# real values of a of both signs, values of b in both half planes
POINTS: list[tuple[Expr, Expr]] = [(Rational(3, 2), Rational(7, 10) + 9*I/10), (-Rational(3, 2), Rational(7, 10) + 9*I/10),
                                   (Integer(2), -Rational(11, 10) - 2*I/5), (-Rational(4, 5), Rational(13, 10) - 3*I/5),
                                   (Integer(1), 2*I), (Integer(-1), -Rational(1, 2) + 2*I)]


def test_sine_over_the_half_line_exact_form() -> None:
    real_a = element(a, Reals)
    assert SINE == ConditionalValue(
        Piecewise((0, Eq(a, 0)), (pi*sign(a)/2, real_a & Eq(b, 0)),
                  (pi*exp(I*b*Abs(a))*sign(a)/2, real_a & (im(b) > 0)),
                  (pi*exp(-I*b*Abs(a))*sign(a)/2, real_a & (im(b) < 0))),
        Eq(a, 0) | (real_a & Eq(b, 0)) | (real_a & (im(b) > 0)) | (real_a & (im(b) < 0)))


def test_sine_over_the_half_line_values() -> None:
    # the ordinary integral, for b off the real line and real a of both
    # signs; b == 0 (sin(a*x)/x) too
    assert SINE is not None
    for av, bv in POINTS + [(Rational(3, 2), S.Zero), (Integer(-2), S.Zero)]:
        A, B = _mp(av).real, _mp(bv)
        _close(_at(SINE, {a: av, b: bv}), _quadosc(lambda t: t*mpmath.sin(A*t)/(t**2 - B**2), abs(A), False))
    # a == 0: the integrand vanishes, for every b
    assert _at(SINE, {a: Integer(0), b: Rational(6, 5)}) == 0
    # real b != 0: the integral diverges at the pole (only its principal
    # value exists), outside the condition
    assert _at(SINE, {a: Integer(1), b: Rational(6, 5)}) is None
    # a not real: the sine grows
    assert _at(SINE, {a: 1 + I, b: 1 + I}) is None


def test_cosine_and_exponential_over_the_line() -> None:
    cosine = crossing_oscillatory_integral(cos(a*x)/(x**2 - b**2), x, S.Zero, oo)
    exponential = crossing_oscillatory_integral(exp(I*a*x)/(x**2 - b**2), x, -oo, oo)
    assert cosine is not None and exponential is not None
    for av, bv in POINTS[:4]:
        A, B = _mp(av).real, _mp(bv)
        _close(_at(cosine, {a: av, b: bv}), _quadosc(lambda t: mpmath.cos(A*t)/(t**2 - B**2), abs(A), False))
        _close(_at(exponential, {a: av, b: bv}),
               _quadosc(lambda t: mpmath.exp(1j*A*t)/(t**2 - B**2), abs(A), True))
    # a pole on the real line: outside the condition
    assert _at(cosine, {a: Integer(1), b: Rational(6, 5)}) is None


def test_poles_which_meet() -> None:
    # at b == I the poles b and I meet: the generic value divides by zero
    # there, and the value is computed at the double pole
    found = crossing_oscillatory_integral(cos(a*x)/((x**2 - b**2)*(x**2 + 1)), x, S.Zero, oo)
    assert found is not None
    for av, bv in [(Integer(1), I), (-Rational(13, 10), -I)] + POINTS[:2]:
        A, B = _mp(av).real, _mp(bv)
        _close(_at(found, {a: av, b: bv}),
               _quadosc(lambda t: mpmath.cos(A*t)/((t**2 - B**2)*(t**2 + 1)), abs(A), False))


def test_oscillatory_integral_falls_back() -> None:
    assert oscillatory_integral(x*sin(a*x)/(x**2 - b**2), x, S.Zero, oo) == SINE


def test_no_crossing_is_left_to_oscillatory_integral() -> None:
    # the poles of 1/(x**2 + c**2) for a positive c stay in their half
    # planes: not this function's case
    c = Symbol('c', positive=True)
    assert crossing_oscillatory_integral(cos(a*x)/(x**2 + c**2), x, S.Zero, oo) is None


# ---------------------------------------------------------------------------
# Principal values with parameters not known to be real

def _pv_fourier(f: Function, pole: mpmath.mpf, omega: mpmath.mpf) -> Number:
    """The principal value over ``(0, oo)`` with one simple pole ``pole >
    0``: the average of the paths indented above and below it."""
    with working_digits(25):
        d = pole/4
        total = mpmath.mpf(0)
        for side in (1, -1):
            total += mpmath.quad(f, [0, pole - d, pole + side*1j*d, pole + d])
        start = pole + d
        tail = mpmath.quadosc(lambda u: f(start + u), [0, mpmath.inf], omega=omega)
        return total/2 + tail


def test_sine_principal_value_without_assumptions() -> None:
    found = fourier_principal_value(x*sin(a*x)/(x**2 - b**2), x, S.Zero, oo)
    assert found is not None and isinstance(found.value, Piecewise)
    assert cauchy_principal_value(x*sin(a*x)/(x**2 - b**2), x, S.Zero, oo) == found
    # real a and b: pi*cos(a*b)/2*sign(a)
    for av, bv in [(Rational(3, 2), Rational(7, 10)), (-Rational(3, 2), Rational(7, 10)),
                   (Rational(5, 2), -Rational(6, 5))]:
        A, B = _mp(av).real, _mp(bv).real
        _close(_at(found, {a: av, b: bv}),
               _pv_fourier(lambda t: t*mpmath.sin(A*t)/(t**2 - B**2), abs(B), abs(A)))
    # b off the real line: the integral itself
    for av, bv in [POINTS[0], POINTS[3]]:
        A, B = _mp(av).real, _mp(bv)
        _close(_at(found, {a: av, b: bv}), _quadosc(lambda t: t*mpmath.sin(A*t)/(t**2 - B**2), abs(A), False))


# ---------------------------------------------------------------------------
# The keyhole principal value

def _pv_keyhole(f: Function, poles: list[Number]) -> Number:
    """The principal value of the integral of ``f`` over ``(0, oo)`` with
    simple poles on the positive axis: the average of the paths indented
    above and below them."""
    with working_digits(25):
        total = mpmath.mpf(0)
        for side in (1, -1):
            path: list[Number] = [mpmath.mpf(0)]
            previous = mpmath.mpf(0)
            for k, p in enumerate(poles):
                d = (p - previous)/4
                if k + 1 < len(poles):
                    d = min(d, (poles[k + 1] - p)/4)
                path += [p - d, p + side*1j*d, p + d]
                previous = p
            last = path[-1]
            total += mpmath.quad(f, path)
            total += mpmath.quad(f, [last, last + 1, last + 10, 100, 1000, 10**4, 10**6, mpmath.inf])
        return total/2


# real exponents of both signs, complex ones
EXPONENTS: list[Expr] = [S.Zero, -Rational(3, 10), -Rational(7, 10), Rational(1, 2), Rational(3, 10) + I/5,
                         -Rational(2, 5) + 3*I/5, -Rational(1, 2) - 6*I/5]


def test_keyhole_reciprocal() -> None:
    found = keyhole_principal_value(x**s/(1 - x), x)
    assert found == ConditionalValue(pi/tan(pi*s), (re(s) > -1) & (re(s) < 0))
    assert cauchy_principal_value(x**s/(1 - x), x, S.Zero, oo) == found
    for sv in EXPONENTS:
        if sv == 0 or sv == Rational(1, 2) or sv == Rational(3, 10) + I/5:
            continue
        power = _mp(sv)
        _close(_at(found, {s: sv}), _pv_keyhole(lambda t: t**power/(1 - t), [mpmath.mpf(1)]), 1e-7)
    assert _at(found, {s: Rational(1, 2)}) is None


def test_keyhole_integer_exponent_case() -> None:
    # at s == 0 the formula divides by zero: the principal value of
    # 1/((x - 2)*(x + 1)) is a case of its own
    found = keyhole_principal_value(x**s/((x - 2)*(x + 1)), x)
    assert found is not None and isinstance(found.value, Piecewise)
    for sv in EXPONENTS:
        power = _mp(sv)
        _close(_at(found, {s: sv}), _pv_keyhole(lambda t: t**power/((t - 2)*(t + 1)), [mpmath.mpf(2)]), 1e-7)
    found = keyhole_principal_value(x**s/((x - 1)*(x**2 + 1)), x)
    assert found is not None
    for sv in EXPONENTS + [Integer(1), Rational(3, 2)]:
        power = _mp(sv)
        _close(_at(found, {s: sv}), _pv_keyhole(lambda t: t**power/((t - 1)*(t**2 + 1)), [mpmath.mpf(1)]), 1e-7)
    found = keyhole_principal_value(x**s/((x - 1)*(x - 3)), x)
    assert found is not None
    for sv in EXPONENTS:
        power = _mp(sv)
        _close(_at(found, {s: sv}),
               _pv_keyhole(lambda t: t**power/((t - 1)*(t - 3)), [mpmath.mpf(1), mpmath.mpf(3)]), 1e-7)


def test_keyhole_refusals() -> None:
    # an integer exponent: the rational method's case
    assert keyhole_principal_value(x/(1 - x**3), x) is None
    # no pole on the axis: the ordinary keyhole integral of residues
    assert keyhole_principal_value(x**s/(1 + x), x) is None
    # a double pole on the axis: no principal value
    assert keyhole_principal_value(x**s/(1 - x)**2, x) is None
