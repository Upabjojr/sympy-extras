"""Integration round 32, task CP2: definite integrals with ``re``, ``im``,
``conjugate``, ``Abs``, ``sign`` and ``arg`` of complex functions, principal
powers of negative and complex bases, inverse trigonometric functions of
trigonometric ones, and straight segments between complex ends
(:mod:`sympy_extras.integrals.realparts`).

Every value is compared with ``mpmath.quad`` of the integrand written
directly in mpmath (principal branches, as mpmath has them), the range
split at the points where a branch changes; the census entries are those
of FriCAS's mapleok set (``in1149``, ``in213a``, ...) and Maxima's
``laplace`` tests which the definite integrator left unevaluated."""
from __future__ import annotations

from typing import Callable, Sequence, Union

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import true
from sympy_extras.core.singleton import S
from sympy_extras.assumptions.facts import element
from sympy_extras.functions import acos, acoth, asin, atan, cos, cot, exp, log, sech, sin, tan
from sympy_extras.functions.elementary.complexes import abs_, arg, conjugate, im, re, sign
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.realparts import (bound_variable_renamed, needs_real_parts, real_form,
                                              real_parts_integral, segment_integrand)
from sympy_extras.sets import Reals

z = Symbol('z')
a = Symbol('a')
u = Symbol('u')
v = Symbol('v', positive=True)

Number = Union[mpmath.mpf, mpmath.mpc]


def _number(e: Expr, values: dict[Basic, Basic] = {}) -> complex:
    found = numeric_value(as_expr(e._xreplace_evaluated(values)) if values else e, 100)
    assert found is not None, e
    return complex(found)


def _quad(f: Callable[[Number], Number], points: Sequence[Number]) -> complex:
    return complex(mpmath.quad(f, list(points)))


def _close(found: complex, expected: complex, tolerance: float = 1e-9) -> bool:
    return abs(found - expected) <= tolerance * max(1.0, abs(expected))


def _value(found: object) -> Expr:
    assert isinstance(found, ConditionalValue)
    assert found.condition == true
    return found.value


def _pw(base: Number, exponent: Number) -> mpmath.mpc:
    """The principal power, mpmath's."""
    return mpmath.mpc(base)**exponent


I_ = mpmath.mpc(0, 1)


# -- census entries ---------------------------------------------------------

def test_fricas_in1149_imaginary_part_along_a_segment() -> None:
    # z**(1/6)*im(z) from -I to I along the segment z = I*s: the branch of
    # z**(1/6) is exp(I*pi/12) above the origin, exp(-I*pi/12) below
    value = _value(real_parts_integral(z**Rational(1, 6)*im(z), z, -I, I))
    assert value == -3*sqrt(6)/13 + 3*sqrt(2)/13
    expected = _quad(lambda s: _pw(I_ * s, mpmath.mpf(1)/6) * s * I_, [-1, 0, 1])
    assert _close(_number(value), expected)
    assert _close(_number(value), -12/13*mpmath.sin(mpmath.pi/12))


def test_fricas_in213a_absolute_value_of_a_complex_sum() -> None:
    # (-z)**(-1/3) = z**(-1/3)*exp(-I*pi/3) for 0 < z < 1: |1 + w| = sqrt(1 + |w| + |w|**2)
    value = _value(real_parts_integral(log(abs_(1 + (-z)**Rational(-1, 3))), z, 0, 1))
    assert value == Rational(3, 4)
    expected = _quad(lambda t: mpmath.log(abs(1 + _pw(-t, -mpmath.mpf(1)/3))), [0, 1])
    assert _close(_number(value), expected)


def test_fricas_in2443a_cube_root_of_both_signs() -> None:
    f = log(abs_(1 - 1/z**Rational(1, 3))) + sech(z)
    value = _value(real_parts_integral(f, z, -1, 1))
    assert value == -pi - Rational(5, 4) + 4*atan(S.Exp1)
    expected = _quad(lambda t: mpmath.log(abs(1 - 1/_pw(t, mpmath.mpf(1)/3))) + mpmath.sech(t), [-1, 0, 1])
    assert _close(_number(value), expected)


def test_fricas_in2524a_in2533a_logarithms_of_negative_numbers() -> None:
    f = log(1 + 1/z) + log(abs_(1 + z**Rational(-1, 3)))
    value = _value(real_parts_integral(f, z, -1, 0))
    assert value == Rational(3, 4) + I*pi
    expected = _quad(lambda t: mpmath.log(1 + 1/mpmath.mpc(t)) + mpmath.log(abs(1 + _pw(t, -mpmath.mpf(1)/3))),
                     [-1, 0])
    assert _close(_number(value), expected)
    g = -log(1 - 1/z) + log(abs_(1 - 1/z**Rational(1, 3)))
    value = _value(real_parts_integral(g, z, -1, 0))
    assert value == Rational(1, 4) - 2*log(2)
    expected = _quad(lambda t: -mpmath.log(1 - 1/mpmath.mpc(t)) + mpmath.log(abs(1 - 1/_pw(t, mpmath.mpf(1)/3))),
                     [-1, 0])
    assert _close(_number(value), expected)


def test_fricas_in211_arccosine_of_a_sine() -> None:
    # acos(sin(2*z)) is linear between the multiples of pi/4
    value = _value(real_parts_integral(cos(z)*acos(sin(2*z)), z, 0, 4*pi/3))
    assert value == -2*sqrt(2) - sqrt(3)*pi/12 + 1
    p = mpmath.pi
    expected = _quad(lambda t: mpmath.cos(t)*mpmath.acos(mpmath.sin(2*t)), [0, p/4, p/2, 3*p/4, p, 5*p/4, 4*p/3])
    assert _close(_number(value), expected)


def test_fricas_in249a_cube_root_of_a_negative_base() -> None:
    # sin(z)/(cos(z) - 1) = -cot(z/2) < 0 on (0, pi): the phase exp(I*pi/3)
    value = _value(real_parts_integral((sin(z)/(cos(z) - 1))**Rational(1, 3), z, 0, pi))
    assert value == sqrt(3)*pi/3 + I*pi
    # (the base as -cot(t/2), whose floating-point value has no 0/0 at the
    # nodes of the quadrature next to 0, where cos(t) rounds to 1)
    expected = _quad(lambda t: _pw(-mpmath.cot(t/2), mpmath.mpf(1)/3), [0, mpmath.pi])
    assert _close(_number(value), expected)


def test_fricas_in317_power_of_a_power_with_a_real_exponent() -> None:
    # (cos(z)**a)**(1/a) is cos(z) where cos(z) > 0 and cos(z)*exp(-2*I*pi*k/a),
    # k = ceiling((a - 1)/2), where cos(z) < 0, for a real a
    found = real_parts_integral((cos(z)**a)**(1/a), z, 0, pi)
    assert isinstance(found, ConditionalValue)
    assert found.condition == element(a, Reals)
    for value in (Rational(37, 13), Rational(-5, 3), Rational(1, 2), Rational(-1, 2), Integer(2), Rational(9, 2),
                  Rational(-7, 2), Rational(-1, 1)):
        q = mpmath.mpf(int(value.p))/int(value.q)
        expected = _quad(lambda t: _pw(_pw(mpmath.cos(t), q), 1/q), [0, mpmath.pi/2, mpmath.pi])
        assert _close(_number(found.value, {a: value}), expected), value


def test_fricas_in319a_periodic_times_exponential() -> None:
    # atan(sin(z)/(cos(z) + 1)) = atan(tan(z/2)), of period 2*pi: the
    # geometric series of the periods
    value = _value(real_parts_integral(exp(-z)*atan(sin(z)/(cos(z) + 1)), z, 0, oo))
    assert value == (-pi*exp(-pi) - exp(-2*pi)/2 + Rational(1, 2))/(1 - exp(-2*pi))
    p = mpmath.pi
    expected = _quad(lambda t: mpmath.exp(-t)*(t/2 - p*mpmath.nint(t/(2*p))), [0] + [p*(2*k + 1) for k in range(30)])
    assert _close(_number(value), expected, 1e-12)


def test_fricas_in251a_power_of_minus_one() -> None:
    # (-1)**z = exp(I*pi*z), the principal power
    value = _value(real_parts_integral((-1)**z*exp(-z)*sin(z), z, 0, oo))
    expected = _quad(lambda t: mpmath.exp(mpmath.mpc(-1, mpmath.pi)*t)*mpmath.sin(t), [0, mpmath.inf])
    assert _close(_number(value), expected)
    assert _close(_number(value), complex(1/((1 - mpmath.pi*1j)**2 + 1)))


def test_fricas_in1066a_real_part_and_arccotangent_on_its_cut() -> None:
    value = _value(real_parts_integral(re(z)*acoth(z), z, 0, 1))
    assert value == Rational(1, 2) - I*pi/4
    expected = _quad(lambda t: t*mpmath.acoth(t), [0, 1])
    assert _close(_number(value), expected)


def test_maxima_laplace_61_62_conjugates_on_the_positive_axis() -> None:
    found = real_parts_integral(exp(-u*v)*conjugate(sqrt(u)), u, 0, oo)
    assert _value(found) == sqrt(pi)/(2*v**Rational(3, 2))
    found = real_parts_integral(exp(-u*v)*conjugate(log(u)), u, 0, oo)
    value = _value(found)
    assert _close(_number(value, {v: Rational(3, 2)}), complex(-(mpmath.euler + mpmath.log(1.5))/1.5))
    assert value.has(S.EulerGamma)


# -- the rules -------------------------------------------------------------

def test_sign_and_argument_of_complex_functions() -> None:
    value = _value(real_parts_integral(sign(z**Rational(1, 3)), z, -1, 1))
    assert value == Rational(3, 2) + sqrt(3)*I/2
    assert _value(real_parts_integral(arg(z), z, -1, 1)) == pi


def test_conjugate_and_modulus_of_exponentials() -> None:
    assert _value(real_parts_integral(conjugate((z + I)**2), z, 0, 1)) == -Rational(2, 3) - I
    # |1 + exp(I*z)| = 2*cos(z/2) on (0, pi)
    assert _value(real_parts_integral(abs_(exp(I*z) + 1), z, 0, pi)) == 4


def test_segments_of_the_complex_plane() -> None:
    assert _value(real_parts_integral(re(z), z, 0, 1 + I)) == Rational(1, 2) + I/2
    assert _value(real_parts_integral(im(z**2), z, 0, 1 + I)) == Rational(2, 3) + 2*I/3
    assert _value(real_parts_integral(abs_(z), z, -1 - I, 1 + I)) == sqrt(2)*(1 + I)
    segment = segment_integrand(im(z), z, -I, I)
    assert segment is not None
    g, t = segment
    assert g.subs(t, 1) == 2*I
    assert segment_integrand(im(z), z, 0, 1) is None


def test_periodic_arcsine_of_a_sine_with_a_decaying_exponential() -> None:
    value = _value(real_parts_integral(exp(-2*z)*asin(sin(z)), z, 0, oo))
    p = mpmath.pi
    expected = _quad(lambda t: mpmath.exp(-2*t)*mpmath.asin(mpmath.sin(t)), [0] + [p*(k + 0.5) for k in range(40)])
    assert _close(_number(value), expected, 1e-12)


def test_arctangent_of_a_tangent_over_a_finite_range() -> None:
    value = _value(real_parts_integral(atan(tan(z)), z, 0, 4))
    # z on (0, pi/2), z - pi on (pi/2, 3*pi/2), z - 2*pi beyond
    expected = _quad(lambda t: mpmath.atan(mpmath.tan(t)), [0, mpmath.pi/2, 3*mpmath.pi/2, 4])
    assert _close(_number(value), expected)


def test_real_part_with_a_parameter() -> None:
    value = _value(real_parts_integral(re(z)*exp(-a*z), z, 0, 1))
    for sample in (Rational(3, 2), Rational(-2, 3)):
        q = mpmath.mpf(int(sample.p))/int(sample.q)
        assert _close(_number(value, {a: sample}), _quad(lambda t: t*mpmath.exp(-q*t), [0, 1]))


def test_real_forms_of_the_pieces() -> None:
    form = real_form(abs_(1 + (-z)**Rational(-1, 3)), z, 0, 1)
    assert form is not None and len(form.pieces) == 1
    piece = form.pieces[0]
    assert piece.integrand.subs(piece.variable, 8) == sqrt(7)/2
    form = real_form(log(abs_(1 - 1/z**Rational(1, 3))), z, -1, 1)
    assert form is not None and [(p.left, p.right) for p in form.pieces] == [(-1, 0), (0, 1)]


def test_triggers() -> None:
    assert needs_real_parts(re(z)*exp(-z), z, 0, oo)
    assert not needs_real_parts(exp(-z), z, 0, oo)
    assert not needs_real_parts(abs_(z - 1), z, 0, 2)
    assert needs_real_parts(abs_(z**Rational(1, 3)), z, -1, 1)
    assert needs_real_parts(atan(tan(z)), z, 0, 1)
    assert needs_real_parts(z**2, z, -I, I)
    assert not needs_real_parts((z - 2)**Rational(1, 3), z, 0, 1)
    assert needs_real_parts((z - 2)**Rational(1, 3), z, 0, 1, negative_bases=True)


def test_bound_variable_renamed() -> None:
    renamed = bound_variable_renamed(1/z, z, 1, z)
    assert renamed is not None
    g, t = renamed
    assert g == 1/t and t != z
    assert bound_variable_renamed(1/z, z, 1, 2) is None


# -- refusals --------------------------------------------------------------

@pytest.mark.parametrize('f, lower, upper', [
    # infinitely many pieces accumulating at 0 (fricas in37): not handled
    (atan(tan(1/z)), 0, 1),
    # a pole of cot inside the range: divergent (fricas in2040a); cot(z - 1)
    # at the end (fricas in2112a): left to the definite integrator
    (log(1 - 1/z**4) + cot(z), -1, 1),
    (log(1 - 1/z**4) - cot(z - 1), -1, 1),
    # the sawtooth over a half-line without decay: divergent (fricas in40)
    (atan(tan(z)), 0, oo),
    # pieces which diverge: |1/z + I| ~ 1/|z|, re(z)/z**3 = 1/z**2 at 0,
    # re(z)*|z + I| ~ z**2 at infinity
    (abs_(1/z + I), -1, 1),
    (re(z)/z**3, -1, 1),
    (re(z)*abs_(z + I), 0, oo),
])
def test_refused(f: Expr, lower: Expr, upper: Expr) -> None:
    assert real_parts_integral(f, z, lower, upper) is None
