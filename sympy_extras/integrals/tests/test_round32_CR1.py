"""Integration round 32, task CR1: residues for oscillatory products,
rational functions whose poles change half plane with complex parameters,
and logarithmic kernels (:mod:`sympy_extras.integrals.residues`).

Every value is compared with mpmath (``mpmath.quadosc`` for the
oscillatory integrals, ``mpmath.quad`` otherwise) at several values of the
parameters, of both signs and complex; every condition is checked just
inside and just outside the region where the integral converges. Each of
these integrals gave ``None`` (``residue_integral``) before the round."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, S, Symbol, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import And, BooleanFalse, BooleanTrue, Not, Or, to_boolean
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational
from sympy_extras.functions import abs_, cos, cosh, exp, log, re, sign, sin
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.residues import (crossing_poles_integral, oscillatory_integral, residue_integral)
from sympy_extras.sets.sets import Contains, Reals
from sympy_extras.simplify.simplify import simplify

x = Symbol('x')
a, b = Symbol('a'), Symbol('b')

MpFunction = Callable[[mpmath.mpf], mpmath.mpc]


def _number(e: Expr, values: dict[Symbol, Expr]) -> complex:
    found = reliable_complex(e, 25, values)
    assert found is not None, (e, values)
    return found


def _holds(condition: Basic, values: dict[Symbol, Expr]) -> bool:
    """The truth of a condition at the values of the parameters, decided
    numerically for the relations."""
    c = to_boolean(condition)
    if isinstance(c, BooleanTrue):
        return True
    if isinstance(c, BooleanFalse):
        return False
    if isinstance(c, And):
        return all(_holds(p, values) for p in c.args)
    if isinstance(c, Or):
        return any(_holds(p, values) for p in c.args)
    if isinstance(c, Not):
        return not _holds(c.args[0], values)
    if isinstance(c, Contains):
        assert c.args[1] == Reals
        element = c.args[0]
        assert isinstance(element, Expr)
        return abs(_number(element, values).imag) < 1e-20
    assert isinstance(c, Relational), c
    lhs, rhs = c.args[0], c.args[1]
    assert isinstance(lhs, Expr) and isinstance(rhs, Expr)
    difference = _number(lhs - rhs, values)
    assert abs(difference.imag) < 1e-20
    d = difference.real
    if isinstance(c, Eq):
        return abs(d) < 1e-20
    if isinstance(c, Ne):
        return abs(d) >= 1e-20
    if abs(d) < 1e-20:
        # on the boundary
        return isinstance(c, (Ge, Le))
    if isinstance(c, (Gt, Ge)):
        return d > 0
    assert isinstance(c, (Lt, Le))
    return d < 0


def _at(found: Optional[ConditionalValue], values: dict[Symbol, Expr]) -> Optional[complex]:
    """The value of the result at the parameters, ``None`` where its
    condition fails."""
    assert found is not None
    if not _holds(found.condition, values):
        return None
    value = found.value
    if isinstance(value, Piecewise):
        for pair in value.args:
            if _holds(pair.cond, values):
                return _number(pair.expr, values)
        return None
    return _number(value, values)


def _close(first: complex, second: complex) -> bool:
    return abs(first - second) < 1e-10 * (1 + abs(second))


def _oscillatory_half(f: MpFunction, omega: float) -> complex:
    """``Integral(f, (x, 0, oo))`` as the sum of the integrals between the
    zeros of ``sin(omega*x)`` (``mpmath.quad``), summed by ``mpmath.nsum``
    with its extrapolations, as ``mpmath.quadosc`` does (whose own choice
    of the extrapolation is off by ``3e-5`` for ``sin(x)**2/x**2``)."""
    step = mpmath.pi / omega
    with mpmath.workdps(25):
        total = mpmath.nsum(lambda k: mpmath.quad(f, [k * step, (k + 1) * step]), [0, mpmath.inf])
    return complex(total)


def _oscillatory_line(f: MpFunction, omega: float) -> complex:
    """``Integral(f, (x, -oo, oo))`` as the integral of ``f(x) + f(-x)``
    over ``(0, oo)``."""
    return _oscillatory_half(lambda t: f(t) + f(-t), omega)


def _quad(f: MpFunction, lo: mpmath.mpf, hi: mpmath.mpf) -> complex:
    with mpmath.workdps(25):
        if lo == -mpmath.inf:
            return complex(mpmath.quad(f, [-mpmath.inf, -1, 0, 1, mpmath.inf]))
        return complex(mpmath.quad(f, [lo, 1, mpmath.inf]))


# ---------------------------------------------------------------------------
# Products of oscillatory factors

def test_rtestint_fourier_products() -> None:
    # maxima/rtestint:61 and :62, unevaluated before: the product split into
    # exp(0) - exp(-2*I*x) (and exp(-I*x) - exp(-3*I*x)), each closed in its
    # own half plane
    for shift, expected in ((1, -I * pi * (1 - exp(-2)) / 2), (2, -I * pi * (exp(-1) - exp(-3)) / 2)):
        f = exp(-shift * I * x) * sin(x) / (x**2 + 1)
        found = residue_integral(f, x, -oo, oo)
        assert found is not None and isinstance(found.condition, BooleanTrue)
        assert simplify(found.value - expected) == 0
        reference = _oscillatory_line(lambda t: mpmath.exp(-shift * 1j * t) * mpmath.sin(t) / (t**2 + 1), 1.0)
        assert _close(_number(found.value, {}), reference)


def test_regular_real_poles() -> None:
    # the real line indented above the real poles where the whole integrand
    # is regular
    cases: list[tuple[Expr, Expr, Expr, MpFunction, float, bool]] = [
        (sin(x)**2 / x**2, S.Zero, pi / 2, lambda t: mpmath.sinc(t)**2, 1.0, True),
        (sin(x)**3 / x**3, S.Zero, 3 * pi / 8, lambda t: mpmath.sinc(t)**3, 1.0, True),
        (sin(x) * cos(x) / x, S.Zero, pi / 4, lambda t: mpmath.sinc(2 * t), 2.0, True),
        (sin(x)**2 / x**2, S.NegativeInfinity, pi, lambda t: mpmath.sinc(t)**2, 1.0, False),
        (sin(x) / (x - pi), S.NegativeInfinity, -pi,
         lambda t: -mpmath.sinc(t - mpmath.pi), 1.0, False),
    ]
    for f, lower, expected, numeric, omega, half in cases:
        found = oscillatory_integral(f, x, lower, oo)
        assert found is not None and isinstance(found.condition, BooleanTrue), f
        assert simplify(found.value - expected) == 0, (f, found)
        reference = _oscillatory_half(numeric, omega) if half else _oscillatory_line(numeric, omega)
        assert _close(_number(found.value, {}), reference), (f, reference)


def test_sums_with_polynomial_coefficients() -> None:
    # sum_k P_k(x) exp(I*k*x) over a common denominator: the terms of
    # (1 - cos(x))/x**2 diverge one by one, their sum does not
    cases: list[tuple[Expr, Expr, Expr, MpFunction, float, bool]] = [
        ((1 - cos(x)) / x**2, S.Zero, pi / 2, lambda t: 2 * mpmath.sin(t / 2)**2 / t**2, 0.5, True),
        (1 / x**2 - cos(x) / x**2, S.Zero, pi / 2, lambda t: 2 * mpmath.sin(t / 2)**2 / t**2, 0.5, True),
        (sin(x)**2 * cos(x) / x**2, S.Zero, pi / 4, lambda t: mpmath.sin(t)**2 * mpmath.cos(t) / t**2, 1.0, True),
        (x * exp(I * x) / (x**2 + 1)**2, S.NegativeInfinity, I * pi * exp(-1) / 2,
         lambda t: t * mpmath.exp(1j * t) / (t**2 + 1)**2, 1.0, False),
    ]
    for f, lower, expected, numeric, omega, half in cases:
        found = residue_integral(f, x, lower, oo)
        assert found is not None and isinstance(found.condition, BooleanTrue), f
        assert simplify(found.value - expected) == 0, (f, found)
        reference = _oscillatory_half(numeric, omega) if half else _oscillatory_line(numeric, omega)
        assert _close(_number(found.value, {}), reference), (f, reference)
    # (x - sin(x))/x**3: the tail 1/x**2 does not oscillate, the sum of the
    # integrals between zeros extrapolates it badly (3e-5): 1/x**2 apart
    found = residue_integral((x - sin(x)) / x**3, x, 0, oo)
    assert found is not None and found.value == pi / 4
    with mpmath.workdps(25):
        head = mpmath.quad(lambda t: (t - mpmath.sin(t)) / t**3, [0, 1])
        tail = 1 - mpmath.quadosc(lambda t: mpmath.sin(t) / t**3, [1, mpmath.inf], omega=1)
        assert _close(_number(found.value, {}), complex(head + tail))
    # the constant term of (exp(I*x) - 1)/x decays like 1/x: divergent
    assert oscillatory_integral((exp(I * x) - 1) / x, x, -oo, oo) is None


def test_dirichlet_integral_plain_parameter() -> None:
    # holpy/dirichletIntegral:7: pi*sign(a)/2 for real a; for a not real the
    # integrand grows exponentially and the integral diverges, so the
    # condition is that a is real
    found = residue_integral(sin(a * x) / x, x, 0, oo)
    assert found == ConditionalValue(pi * sign(a) / 2, Contains(a, Reals))
    for value in (Integer(2), Rational(-3, 2), Rational(1, 3)):
        number = float(value)
        reference = _oscillatory_half(lambda t: mpmath.sin(number * t) / t, abs(number))
        assert _close(_number(found.value, {a: value}), reference)
    assert _at(found, {a: S.Zero}) == 0
    # just outside: a complex value
    assert _at(found, {a: 1 + I / 10**6}) is None


def test_frequencies_of_undecided_sign() -> None:
    # the cases k > 0, k < 0, k = 0 of a frequency, joined into Abs and sign
    found = oscillatory_integral(cos(a * x) / (x**2 + 1), x, -oo, oo)
    assert found == ConditionalValue(pi * exp(-abs_(a)), Contains(a, Reals))
    found = oscillatory_integral(x * sin(a * x) / (x**2 + 1), x, -oo, oo)
    assert found == ConditionalValue(pi * sign(a) * exp(-abs_(a)), Contains(a, Reals))
    for value in (Integer(2), Rational(-3, 2)):
        number = float(value)
        reference = _oscillatory_line(lambda t: t * mpmath.sin(number * t) / (t**2 + 1), abs(number))
        assert _close(_number(found.value, {a: value}), reference)
    # the discontinuous factor of Dirichlet: pi/2, pi/4, 0 for |a| < 1, = 1, > 1
    found = oscillatory_integral(sin(x) * cos(a * x) / x, x, 0, oo)
    for value, omega in ((Rational(1, 2), 0.5), (Rational(-1, 2), 0.5), (Integer(2), 1.0), (Integer(-3), 2.0),
                         (Integer(1), 2.0), (Integer(-1), 2.0)):
        number = float(value)
        reference = _oscillatory_half(lambda t: mpmath.sin(t) * mpmath.cos(number * t) / t, omega)
        ours = _at(found, {a: value})
        assert ours is not None and _close(ours, reference), (value, ours, reference)
    assert _at(found, {a: 2 + I / 10**6}) is None


def test_two_frequencies_with_assumptions() -> None:
    # pi*min(a, b)/2 for a, b > 0
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    found = oscillatory_integral(sin(p * x) * sin(q * x) / x**2, x, 0, oo)
    assert found is not None
    for (u, v) in ((Integer(1), Integer(2)), (Integer(3), Integer(2)), (Integer(2), Integer(2))):
        nu, nv = float(u), float(v)
        reference = _oscillatory_half(lambda t: mpmath.sin(nu * t) * mpmath.sin(nv * t) / t**2, 1.0)
        ours = _at(found, {p: u, q: v})
        assert ours is not None and _close(ours, reference)


def test_oscillatory_refusals() -> None:
    # divergent or out of reach: the integral is refused, not given a value
    assert oscillatory_integral(cos(x) / x, x, 0, oo) is None
    assert oscillatory_integral(exp(I * x) * sin(x) / x, x, -oo, oo) is None
    assert oscillatory_integral(sin(x + 1) / x, x, -oo, oo) is None
    assert oscillatory_integral(sin(I * x) / x, x, 0, oo) is None
    # not even: the integral over (0, oo) is not half of the real line
    assert oscillatory_integral(exp(I * x) / (x**2 + 1), x, 0, oo) is None
    # no oscillatory factor at all
    assert oscillatory_integral(1 / (x**2 + 1), x, -oo, oo) is None


# ---------------------------------------------------------------------------
# Poles which change half plane with the parameters

def _check_crossing(f: Expr, lower: Expr, numeric: Callable[[complex], MpFunction], inside: list[Expr],
                    outside: list[Expr]) -> None:
    found = residue_integral(f, x, lower, oo)
    assert found is not None, f
    for value in inside:
        ours = _at(found, {a: value})
        assert ours is not None, (f, value)
        reference = _quad(numeric(_number(value, {})), -mpmath.inf if lower == -oo else mpmath.mpf(0), mpmath.inf)
        assert _close(ours, reference), (f, value, ours, reference)
    for value in outside:
        assert _at(found, {a: value}) is None, (f, value)


def test_partial_fraction_03() -> None:
    # holpy/partialFraction03:2, :3, :4 with a plain (complex) a: the poles
    # are +-I*exp(+-I*a), in the upper half plane by the sign of cos(re(a));
    # a pole is real, and the integral diverges, where cos(re(a)) = 0
    inside = [Rational(1, 3), Integer(2), Rational(-5, 2), Rational(1, 2) + I / 3, 2 - I / 2, Integer(4) + 3 * I]
    outside = [pi / 2, pi / 2 + I, -pi / 2 + I / 5]

    def quartic(z: complex) -> mpmath.mpc:
        return 2 * mpmath.cos(2 * z)

    _check_crossing(x**2 / (x**4 + 2 * x**2 * cos(2 * a) + 1), S.Zero,
                    lambda z: lambda t: t**2 / (t**4 + quartic(z) * t**2 + 1), inside, outside)
    _check_crossing((x**2 + 1) / (x**4 + 2 * x**2 * cos(2 * a) + 1), S.Zero,
                    lambda z: lambda t: (t**2 + 1) / (t**4 + quartic(z) * t**2 + 1), inside, outside)
    _check_crossing((x**2 + 1) / (x**4 + 2 * x**2 * cos(2 * a) + 1), S.NegativeInfinity,
                    lambda z: lambda t: (t**2 + 1) / (t**4 + quartic(z) * t**2 + 1), inside, outside)
    found = residue_integral(x**2 / (x**4 + 2 * x**2 * cos(2 * a) + 1), x, 0, oo)
    positive, negative = Gt(cos(re(a)), 0), Lt(cos(re(a)), 0)
    assert found == ConditionalValue(Piecewise((pi / (4 * cos(a)), positive), (-pi / (4 * cos(a)), negative)),
                                     positive | negative)


def test_partial_fraction_03_odd() -> None:
    # holpy/partialFraction03:5: an odd integrand, 0 wherever it converges
    f = -2 * x * sin(a) / ((x**2 - 2 * x * sin(a) + 1) * (x**2 + 2 * x * sin(a) + 1))
    _check_crossing(f, S.NegativeInfinity,
                    lambda z: lambda t: -2 * t * mpmath.sin(z) / ((t**2 - 2 * t * mpmath.sin(z) + 1)
                                                                * (t**2 + 2 * t * mpmath.sin(z) + 1)),
                    [Rational(1, 3), Integer(2), Rational(1, 2) + I / 3], [pi / 2, 3 * pi / 2 - I])


def test_crossing_poles_quadratics() -> None:
    _check_crossing(1 / (x**2 + a**2), S.NegativeInfinity, lambda z: lambda t: 1 / (t**2 + z**2),
                    [Integer(2), Integer(-3), 1 + 2 * I, -1 + I / 2], [I, -2 * I])
    _check_crossing(1 / (x**2 - 2 * x * cos(a) + 1), S.NegativeInfinity,
                    lambda z: lambda t: 1 / (t**2 - 2 * t * mpmath.cos(z) + 1),
                    [Integer(1), Integer(-2), Integer(4), 1 + I, 4 - I / 3], [pi, pi + I / 2])
    _check_crossing(1 / (x**2 + 2 * x * cosh(a) + 1), S.NegativeInfinity,
                    lambda z: lambda t: 1 / (t**2 + 2 * t * mpmath.cosh(z) + 1),
                    [I, 1 + I, Rational(1, 2) - 2 * I], [Integer(1), 1 + I * pi])
    # the quadratic which does not split over QQ(I)[a] stays with the other
    # methods
    assert crossing_poles_integral(1 / (x**2 + 2 * a * x + 2), x, -oo, oo) is None


# ---------------------------------------------------------------------------
# Logarithmic kernels over (0, oo)

def test_euler_log_sin05_inversion() -> None:
    # holpy/euler_log_sin05:2: x -> 1/x maps log(x)/(x**2 - b*x + 1) to minus
    # itself, so the integral is 0 where it converges; the denominator is
    # proved to have no root in [0, oo) for -2 < b < 2 (and for -3 < b < 2,
    # where the roots are negative)
    f = log(x) / (x**2 - b * x + 1)
    for assumptions in ([b > -2, b < 2], [b > -3, b < 2]):
        assert residue_integral(f, x, 0, oo, assumptions) == ConditionalValue(S.Zero)
    for value in (Rational(1, 2), Rational(-19, 10), Rational(-5, 2), Integer(1)):
        number = float(value)
        reference = _quad(lambda t: mpmath.log(t) / (t**2 - number * t + 1), mpmath.mpf(0), mpmath.inf)
        assert abs(reference) < 1e-15
    # just outside: for 2 <= b < 3 a root is on the positive axis and the
    # integral diverges, so no value is given
    assert residue_integral(f, x, 0, oo, [b > -2, b < 3]) is None


def test_keyhole_with_powers_of_the_logarithm() -> None:
    # the keyhole with log(z)**(n + 1): a triangular system, no limit in
    # the exponent of a power
    cases: list[tuple[Expr, Expr, MpFunction]] = [
        (log(x)**2 / (x**2 + x + 1), 16 * pi**3 / (81 * 3**Rational(1, 2)),
         lambda t: mpmath.log(t)**2 / (t**2 + t + 1)),
        (x * log(x) / (x**3 + 1), 2 * pi**2 / 27, lambda t: t * mpmath.log(t) / (t**3 + 1)),
        (log(x) / ((x + 1) * (x + 2)), log(2)**2 / 2, lambda t: mpmath.log(t) / ((t + 1) * (t + 2))),
        (log(x)**3 / (x**2 + 1), S.Zero, lambda t: mpmath.log(t)**3 / (t**2 + 1)),
        (log(x)**2 / (x**2 + 1), pi**3 / 8, lambda t: mpmath.log(t)**2 / (t**2 + 1)),
    ]
    for f, expected, numeric in cases:
        found = residue_integral(f, x, 0, oo)
        assert found is not None and isinstance(found.condition, BooleanTrue), f
        assert simplify(found.value - expected) == 0, (f, found)
        assert _close(_number(found.value, {}), _quad(numeric, mpmath.mpf(0), mpmath.inf))


def test_keyhole_logarithm_squared_with_parameter() -> None:
    # theta*(pi - theta)*(2*pi - theta)*2/(3*sqrt(4 - b**2)) with theta =
    # acos(b/2): the roots of x**2 - b*x + 1 are exp(+-I*theta), whose
    # logarithms on the branch 0 < arg < 2*pi are I*theta and I*(2*pi - theta)
    found = residue_integral(log(x)**2 / (x**2 - b * x + 1), x, 0, oo, [b > -2, b < 2])
    assert found is not None and isinstance(found.condition, BooleanTrue)
    assert not found.value.has(I)
    for value in (Integer(1), Integer(-1), Rational(3, 2), Rational(-19, 10), Rational(1, 7)):
        number = float(value)
        reference = _quad(lambda t: mpmath.log(t)**2 / (t**2 - number * t + 1), mpmath.mpf(0), mpmath.inf)
        assert _close(_number(found.value, {b: value}), reference), value


def test_sampled_placement_needs_no_crossing() -> None:
    # the bug (before the round): a pole placed at a sample of the
    # parameters, the value checked at two samples below b = 2, was a value
    # for every -2 < b < 3, where for b >= 2 a pole lies on the positive axis
    # and the integral diverges
    assert residue_integral(1 / (x**2 - b * x + 1), x, 0, oo, [b > -2, b < 3]) is None
    found = residue_integral(1 / (x**2 - b * x + 1), x, 0, oo, [b > -2, b < 2])
    assert found is not None
    for value in (Rational(1, 2), Rational(-3, 2), Rational(19, 10)):
        number = float(value)
        reference = _quad(lambda t: 1 / (t**2 - number * t + 1), mpmath.mpf(0), mpmath.inf)
        assert _close(_number(found.value, {b: value}), reference)
    # the kernel of the imaginary part of the roots of x**2 - 2*b*x + 1 is
    # written with atan2 (undefined at b = 1): no cases from it
    assert crossing_poles_integral(1 / (x**2 - 2 * b * x + 1), x, -oo, oo, [b > 0, b < 2]) is None
