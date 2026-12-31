"""The findings of sympy/sympy#32178 (meijerint and hyperexpand), group A
(definite integrals and inversion through Meijer G-functions: items MD1-MD8),
and the wrong results of the batch 39 of known bugs found through
sympy/sympy#32173 (FT3, FT5, MH3, LT3, LT6), which the same causes gave
here.

Every value is checked against mpmath's quadrature of the integrand written
with mpmath directly, at values of the parameters of both signs and complex
ones, on both sides of the branch cuts; a value given under a condition is
checked where the condition holds, and the condition must be false where the
value would be wrong.
"""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic, NonRealComparison
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, to_boolean
from sympy_extras.core.relational import gt, ne
from sympy_extras.functions import Si, bessely, cos, erfc, exp, expint, hyper, log
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import _Integrator, _powers_of_zero, definite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.meijer_sheets import sector
from sympy_extras.integrals.meijer_substitutions import _numbers_decided, _roots_in
from sympy_extras.integrals.meijerint import meijerint_definite, meijerint_inversion

x = Symbol('x')

Integrand = Callable[[mpmath.mpf], mpmath.mpc]


def _holds(condition: Boolean, rule: dict[Basic, Basic]) -> bool:
    """Whether ``condition`` is true at ``rule`` (a comparison of a
    complex number is false)."""
    try:
        return isinstance(to_boolean(condition.subs(rule)), BooleanTrue)
    except NonRealComparison:
        return False


def _value(found: Optional[tuple[Expr, Boolean]], rule: dict[Basic, Basic]) -> Optional[complex]:
    """The value of ``found`` at ``rule`` when its condition holds there,
    ``None`` otherwise."""
    assert found is not None
    if not _holds(found[1], rule):
        return None
    number = numeric_value(as_expr(found[0].subs(rule)), 80)
    assert number is not None, (found, rule)
    return complex(number)


def _quad(f: Integrand, points: list[mpmath.mpf]) -> complex:
    return complex(mpmath.quad(f, points))


def _close(one: complex, two: complex) -> bool:
    return abs(one - two) <= 1e-9 * max(1.0, abs(two))


def test_MD1_quartic_gaussian_of_a_real_parameter() -> None:
    # sympy/sympy#32178 MD1: the formula of b > 0 (sqrt(b) and besseli of b**2/8 from the expansion of a G-function
    # of exp_polar(2*I*pi)*polar_lift(b)**2/4) was given for every real b: 2.7613*I at b = -1, where the integral
    # of the positive integrand is 1.3684
    b = Symbol('b', real=True)
    found = meijerint_definite(exp(b*x**2 - x**4), x, -oo, oo)
    for v in (Integer(1), Integer(-1), Rational(-1, 2), Integer(0)):
        bv = float(v)
        expected = 2*_quad(lambda u: mpmath.exp(bv*u**2 - u**4), [0, 1, mpmath.inf])
        value = _value(found, {b: v})
        assert value is not None and _close(value, expected), (v, value, expected)


def test_MD1_quartic_gaussian_of_a_plain_parameter() -> None:
    # sympy/sympy#32178 MD1: with a plain b the same formula was given under no condition; it is the integral for
    # re(b) > 0 only (b = -I: 0.5424 - 1.6081*I, the integral is 1.6081 - 0.5424*I)
    b = Symbol('b')
    found = meijerint_definite(exp(b*x**2 - x**4), x, -oo, oo)
    for v in (Integer(1), Integer(-1), -I, -1 + I, 2 + I, Rational(1, 2) - 3*I):
        bv = complex(v)
        expected = 2*_quad(lambda u: mpmath.exp(bv*u**2 - u**4), [0, 1, mpmath.inf])
        value = _value(found, {b: v})
        assert value is None or _close(value, expected), (v, value, expected)
    assert _value(found, {b: Integer(1)}) is not None


def test_MD1_quartic_gaussian_by_definite_integral() -> None:
    # sympy/sympy#32178 MD1: definite_integral with a plain b had the continuation for re(b) < 0 and the value of
    # the theorems under no condition, wrong at b = -I; that value now holds for re(b) > 0 only (where the
    # continuation is not given the integral is left unevaluated: right)
    b, xr = Symbol('b'), Symbol('x', real=True)
    found = definite_integral(exp(b*xr**2 - xr**4), (xr, -oo, oo))
    for v in (Integer(1), Integer(-1), -I, 2 - 3*I):
        bv = complex(v)
        expected = 2*_quad(lambda u: mpmath.exp(bv*u**2 - u**4), [0, 1, mpmath.inf])
        at = as_expr(found.subs(b, v))
        if at.has(Integral):
            continue
        value = numeric_value(at, 80)
        assert value is not None and _close(complex(value), expected), (v, value, expected)
    assert not as_expr(found.subs(b, Integer(-1))).has(Integral)


def test_MD1_cubic_exponent_of_a_real_parameter() -> None:
    # sympy/sympy#32178 MD1: the integral of exp(b*x - x**3) over (0, oo) was -0.0386 + 1.1110*I at b = -1 (value
    # 0.5689)
    b = Symbol('b', real=True)
    found = meijerint_definite(exp(b*x - x**3), x, Integer(0), oo)
    for v in (Integer(1), Integer(-1), Integer(0)):
        bv = float(v)
        expected = _quad(lambda u: mpmath.exp(bv*u - u**3), [0, 1, mpmath.inf])
        value = _value(found, {b: v})
        assert value is not None and _close(value, expected), (v, value, expected)


def test_MD2_exponential_integral_on_its_sheet() -> None:
    # sympy/sympy#32178 MD2: exp(a*c)*expint(1, a*c) was given where arg(a) + arg(c) leaves (-pi, pi], with the
    # principal expint: -0.1536 + 0.1696*I at a = 1 + 2*I, c = -2 + I (value -0.1698 + 0.2836*I)
    a, c = Symbol('a'), Symbol('c')
    found = meijerint_definite(exp(-a*x)/(x + c), x, Integer(0), oo)
    for av, cv in ((1 + 2*I, -2 + I), (Integer(1), Integer(1)), (1 + 2*I, -2 - I), (Integer(2), -1 + I/10),
                   (Rational(1, 2) + I, -1 + 2*I)):
        ac, cc = complex(av), complex(cv)
        expected = _quad(lambda u: mpmath.exp(-ac*u)/(u + cc), [0, 1, 2, 10, mpmath.inf])
        value = _value(found, {a: av, c: cv})
        assert value is None or _close(value, expected), (av, cv, value, expected)
    assert _value(found, {a: Integer(1), c: Integer(1)}) is not None


def test_MD2_sector_of_the_exponential_integral() -> None:
    # sympy/sympy#32178 MD2: expint(1, a*c) is analytic where arg(a) + arg(c) is inside (-pi, pi)
    a, c = Symbol('a'), Symbol('c')
    region = sector(exp(a*c)*expint(1, a*c), [a, c])
    assert region is not None
    assert _holds(region, {a: Integer(1), c: Integer(2)})
    assert not _holds(region, {a: 1 + 2*I, c: -2 + I})


def test_MD3_sine_integral_off_its_sheet() -> None:
    # sympy/sympy#32178 MD3: the integral of exp(I*a*x)*Si(x) over (0, oo) was a HyperRep Piecewise of
    # sqrt(a**2), wrong at a = -1 + 2*I (1.379 - 0.776*I, value 0.1224 - 0.1479*I) where its condition holds
    a = Symbol('a')
    found = meijerint_definite(exp(I*a*x)*Si(x), x, Integer(0), oo)
    if found is None:
        return
    for v in (-1 + 2*I, -2 + I/2, 1 + 2*I):
        av = complex(v)
        expected = _quad(lambda u: mpmath.exp(1j*av*u)*mpmath.si(u), [0, 5, 20, mpmath.inf])
        value = _value(found, {a: v})
        assert value is None or _close(value, expected), (v, value, expected)


def _laplace(f: Integrand, s: float) -> complex:
    return _quad(lambda u: f(u)*mpmath.exp(-s*u), [0, 1, 5, mpmath.inf])


def test_MD5_inversion_of_a_complementary_error_function() -> None:
    # sympy/sympy#32178 MD5: exp(a**2*s**2)*erfc(a*s) was inverted for every a, as
    # exp(-t**2/(4*a**2))/(sqrt(pi)*a); it is a Laplace transform for |arg(a)| <= pi/4 only (at a = -1/2 the
    # transform of the result at s = 4 is -0.2554, F(4) = 108.94)
    s, t = Symbol('s'), Symbol('t', positive=True)
    for a in (Symbol('a', real=True), Symbol('a')):
        found = meijerint_inversion(exp(a**2*s**2)*erfc(a*s), s, t)
        assert found is not None
        assert not _holds(found[1], {a: Rational(-1, 2)})
        assert not _holds(found[1], {a: I/2})
        assert _holds(found[1], {a: Rational(1, 2)})
        # at a = 1/2 the value is f(t) = 2*exp(-t**2)/sqrt(pi), whose transform at s = 4 is F(4) = exp(4)*erfc(2)
        f = found[0].subs(a, Rational(1, 2))
        for u in (Rational(1, 3), Integer(2)):
            value = numeric_value(as_expr(f.subs(t, u)), 80)
            assert value is not None
            assert _close(complex(value), complex(2*mpmath.exp(-mpmath.mpf(u.p)**2/u.q**2)/mpmath.sqrt(mpmath.pi)))
        transform = _laplace(lambda v: 2*mpmath.exp(-v**2)/mpmath.sqrt(mpmath.pi), 4.0)
        assert _close(transform, complex(mpmath.exp(4)*mpmath.erfc(2)))


def test_MD5_inversion_of_a_logarithm() -> None:
    # sympy/sympy#32178 MD5: log(b*s)/s was inverted as -EulerGamma - log(t/b) for every b; for re(b) < 0 its cut
    # crosses the right half-plane and it has no inverse transform
    s, t = Symbol('s'), Symbol('t', positive=True)
    b = Symbol('b')
    found = meijerint_inversion(log(b*s)/s, s, t)
    assert found is not None
    assert not _holds(found[1], {b: Integer(-1)})
    assert not _holds(found[1], {b: -1 + I})
    assert _holds(found[1], {b: Integer(2)})


def test_FT3_fourier_integral_of_a_real_frequency() -> None:
    # batch 39 item 1 (FT3 of sympy/sympy#32173): the integral for kr > 0 (sqrt(kr) and besseli of
    # pi**2*kr**2*exp_polar(I*pi)/2) was given for every real kr, under True: wrong for kr < 0
    kr = Symbol('kr', real=True)
    found = meijerint_definite(exp(-x**2)/sqrt(x)*exp(-2*I*pi*x*kr), x, Integer(0), oo)
    for v in (Rational(3, 10), Rational(-3, 10), Integer(0)):
        k = float(v)
        expected = _quad(lambda u: mpmath.exp(-u**2)/mpmath.sqrt(u)*mpmath.exp(-2j*mpmath.pi*u*k),
                         [0, 1, mpmath.inf])
        value = _value(found, {kr: v})
        assert value is not None and _close(value, expected), (v, value, expected)


def test_FT5_cosine_transform_of_a_plain_parameter() -> None:
    # batch 39 item 2 (FT5 of sympy/sympy#32173): (sin(w**2/(4*a)) + cos(w**2/(4*a)))/(2*sqrt(a))-like value under
    # a**2 > 0, wrong for a < 0 (-0.4152*I at a = -2, w = 7/10; value 0.4694)
    a, w = Symbol('a'), Symbol('w', positive=True)
    found = meijerint_definite(cos(a*x**2)*cos(w*x), x, Integer(0), oo)
    assert found is not None
    for v in (Integer(2), Integer(-2)):
        av = float(v)
        expected = complex(mpmath.quadosc(lambda u: mpmath.cos(av*u**2)*mpmath.cos(0.7*u), [0, mpmath.inf],
                                          zeros=lambda n: mpmath.sqrt(mpmath.pi*n/abs(av))))
        value = _value(found, {a: v, w: Rational(7, 10)})
        assert value is None or _close(value, expected), (v, value, expected)
    assert _value(found, {a: Integer(2), w: Rational(7, 10)}) is not None


def test_LT6_laplace_transform_of_a_cubic_exponential() -> None:
    # batch 39 item 4 (LT6 of sympy/sympy#32173): the transform of exp(-t**3), sqrt(s)*besseli(-1/3,
    # c*s**(3/2)*exp_polar(I*pi/2)) and others, was given for every s: -0.5314 + 0.3853*I at s = -11/10 (value
    # 1.6812)
    s = Symbol('s')
    found = meijerint_definite(exp(-x**3)*exp(-s*x), x, Integer(0), oo)
    for v in (Rational(-11, 10), -2 + I/2, Integer(1), -1 - 2*I):
        sv = complex(v)
        expected = _laplace(lambda u: mpmath.exp(-u**3), sv.real) if sv.imag == 0 else \
            _quad(lambda u: mpmath.exp(-u**3 - sv*u), [0, 1, 5, mpmath.inf])
        value = _value(found, {s: v})
        assert value is None or _close(value, expected), (v, value, expected)
    assert _value(found, {s: Integer(1)}) is not None


def test_LT3_laplace_transform_of_a_bessel_function_of_complex_frequency() -> None:
    # batch 39 item 4 (LT3 of sympy/sympy#32173): the transform of bessely(0, (1/2 + I)*t), with an asinh whose cut
    # crosses re(s) > 1, was given on all of it: -0.1646 - 0.3722*I at s = 18/5 - 19*I/10 (value -0.4039 +
    # 0.0793*I); the G-function of polar_lift(s)**2 had the same wrong value there (its series have logarithms,
    # whose continuation off the principal sheet the evaluation does not follow)
    s = Symbol('s')
    found = meijerint_definite(bessely(0, (Rational(1, 2) + I)*x)*exp(-s*x), x, Integer(0), oo)
    for v in (Rational(3, 2), Integer(3), Rational(18, 5) - 19*I/10, 2 - 3*I, Rational(18, 5) - 17*I/10):
        sv = complex(v)
        expected = _quad(lambda u: mpmath.bessely(0, (0.5 + 1j)*u)*mpmath.exp(-sv*u), [0, 1, 5, mpmath.inf])
        value = _value(found, {s: v})
        assert value is None or _close(value, expected), (v, value, expected)
    assert _value(found, {s: Integer(3)}) is not None
    # (at s = 1 - I/2 the integral diverges: the case of that isolated value was given)
    assert found is not None and not _holds(found[1], {s: 1 - I/2})


def test_LT3_isolated_value_where_the_integral_diverges() -> None:
    # batch 39 item 4 (LT3): the root of s**2 + (1/2 + I)**2 was -(-24 + 32*I)*sqrt(1200 + 1600*I)/1600, and the
    # condition Ne((-1 + I/2)**2/(1/2 + I)**2, -1) of the integral there was not seen to be false
    s = Symbol('s')
    assert _roots_in(s**2 + (Rational(1, 2) + I)**2, s) == [1 - I/2, -1 + I/2]
    condition = and_(ne((-1 + I/2)**2/(Rational(1, 2) + I)**2, -1), gt(s, 0))
    assert isinstance(_numbers_decided(condition), BooleanFalse)
    assert _numbers_decided(and_(ne((1 + I)**2, 2*I + 1), gt(s, 0))) == gt(s, 0)


def test_MH3_power_of_zero_at_the_lower_end() -> None:
    # batch 39 item 3 (MH3 of sympy/sympy#32173): the antiderivative x**s*hyper((s,), (s + 1,), x)/s of
    # x**(s - 1)*exp(x) was taken at 0 by substitution, -0**s*hyper((s,), (s + 1,), 0)/s left in the value, with
    # no condition: the integral over (0, 1) converges for re(s) > 0 only
    s = Symbol('s')
    F = x**s*hyper((s,), (s + 1,), x)/s
    found = _Integrator(None)._evaluated_antiderivative(F, x**(s - 1)*exp(x), x, Integer(0), Integer(1))
    assert isinstance(found, ConditionalValue)
    assert not found.value.has(Integer(0)**s)
    assert _holds(found.condition, {s: Rational(1, 2)})
    assert not _holds(found.condition, {s: Rational(-1, 2)})
    assert not _holds(found.condition, {s: I})
    value = numeric_value(as_expr(found.value.subs(s, 1 + I)), 80)
    expected = _quad(lambda u: u**(1j)*mpmath.exp(u), [0, 1])
    assert value is not None and _close(complex(value), expected)


def test_MH3_powers_of_zero() -> None:
    # batch 39 item 3: 0**e of a symbolic exponent is 0 for re(e) > 0 only
    s = Symbol('s')
    value, condition = _powers_of_zero(3 + Integer(0)**(s - 1)*x)
    assert value == 3
    assert _holds(condition, {s: Integer(2)}) and not _holds(condition, {s: Rational(1, 2)})
