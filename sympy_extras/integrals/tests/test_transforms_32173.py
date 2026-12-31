"""Regression tests of sympy/sympy#32173, group T: the Mellin, inverse
Mellin, sine, cosine and Hankel transforms.

1. MH8: ``mellin_transform(exp(-c*x)*Heaviside(x - 1), x, s)`` was the
   transform of ``exp(-c*x)`` alone: a step beside a kernel was taken as
   the cut of the kernel even when the kernel carries none.
2. MH10: the strip of ``x**b*exp(-a*x)`` was ``(-b, -b + oo)``, with the
   complex ``b`` and an infinite end not reduced.
3. MH5, MH11, MH1: ``inverse_mellin_transform`` put a pole whose side was
   not decided right of the strip and checked the condition at one point
   only, and inverted the terms of a sum on different strips.
4. MH6: the sine and cosine transforms at a negative variable were the
   formula for a positive one.
5. FT10: ``sine_transform(exp(-x)*cos(2*x), x, k)`` spent the time limit
   for no value.

Every value is checked with mpmath against the defining integral: the
forward Mellin transform of an inverse, ``quad``/``quadosc`` of the sine
and cosine integrals.
"""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.functions import cos, exp, gamma, sin
from sympy_extras.functions.elementary.complexes import re
from sympy_extras.functions.special.delta_functions import heaviside
from sympy_extras.integrals.meijer_transforms import (cosine_transform, hankel_transform, inverse_mellin_transform,
                                                      sine_transform)
from sympy_extras.integrals.mellin import mellin_transform

x, s = Symbol('x'), Symbol('s')
a, b = Symbol('a'), Symbol('b')
p = Symbol('p', positive=True)
_PREC = 80


def _value(e: Expr) -> complex:
    found = numeric_value(e, _PREC)
    assert found is not None, e
    return complex(found)


def _truth(c: Basic) -> bool:
    assert isinstance(c, (BooleanTrue, BooleanFalse)), c
    return isinstance(c, BooleanTrue)


def _close(found: complex, expected: complex, tolerance: float = 1e-8) -> bool:
    return abs(found - expected) <= tolerance * max(1.0, abs(expected))


def _forward_mellin(f: Callable[[mpmath.mpf], mpmath.mpc], s0: complex, cuts: list[float]) -> complex:
    """``Integral(x**(s0 - 1)*f(x), (x, 0, oo))`` by mpmath, the range split
    at the ``cuts`` (the jumps of ``f``)."""
    def integrand(u: mpmath.mpf) -> mpmath.mpc:
        return mpmath.power(u, s0 - 1) * f(u)
    return complex(mpmath.quad(integrand, [0] + cuts + [mpmath.inf]))


def _of_x(value: Expr) -> Callable[[mpmath.mpf], mpmath.mpc]:
    """``value`` (a function of ``x``) at an mpmath point."""
    def f(u: mpmath.mpf) -> mpmath.mpc:
        n, d = float(u).as_integer_ratio()
        return mpmath.mpc(_value(value.subs({x: Rational(n, d)})))
    return f


# ---------------------------------------------------------------------------
# 1. MH8: a step beside a kernel which does not carry the cut

def test_step_beside_a_kernel_without_the_cut() -> None:
    c = Symbol('c', real=True)
    # was gamma(s)/c**s, the transform of exp(-c*x) over (0, oo): 1 at c = 1,
    # s = 2, where the integral over (1, oo) is 2/e (sympy/sympy#32173 MH8)
    assert mellin_transform(exp(-c * x) * heaviside(x - 1), x, s) is None
    # was gamma(s), the same mistake on (0, 1)
    assert mellin_transform(exp(-x) * heaviside(1 - x), x, s) is None
    # a kernel cut at 1 itself is still read with its step: (1 - x)**(1/2) on (0, 1)
    found = mellin_transform((1 - x)**Rational(1, 2) * heaviside(1 - x), x, s)
    assert found is not None and found.strip == (0, oo)
    s0 = complex(0.7, 0.3)
    expected = complex(mpmath.quad(lambda u: mpmath.power(u, s0 - 1) * mpmath.sqrt(1 - u), [0, 1]))
    assert _close(_value(found.transform.subs({s: Rational(7, 10) + 3 * I / 10})), expected)


# ---------------------------------------------------------------------------
# 2. MH10: the strip of a complex power

def test_strip_of_a_complex_power() -> None:
    # was (-b, -b + oo): the end in b itself, not its real part, and an
    # infinite end not reduced (sympy/sympy#32173 MH10)
    found = mellin_transform(x**b * exp(-a * x), x, s)
    assert found is not None
    assert found.strip == (-re(b), oo)
    point = {a: Integer(2), b: Rational(1, 2) + I, s: Rational(3, 10) + I / 10}
    expected = _forward_mellin(lambda u: mpmath.power(u, mpmath.mpc(0.5, 1)) * mpmath.exp(-2 * u),
                               complex(0.3, 0.1), [1.0])
    assert _close(_value(found.transform.subs(point)), expected)
    br = Symbol('b', real=True)
    found = mellin_transform(x**br * exp(-x), x, s)
    assert found is not None and found.strip == (-br, oo)


# ---------------------------------------------------------------------------
# 3. MH5, MH11, MH1: the strip of the inverse Mellin transform

def test_pole_of_undecided_side() -> None:
    # 1/(s - a) over (0, oo): the pole cannot lie in the strip, but it was
    # put right of it, -Heaviside(x - 1)/x**a with the condition re(a) > 1,
    # where the pole is inside the strip (sympy/sympy#32173 MH5)
    assert inverse_mellin_transform(1 / (s - a), s, x, (0, oo)) is None
    # a pole known to lie inside the strip: was -Heaviside(x - 1)/x**p with p > 1
    assert inverse_mellin_transform(1 / (s - p), s, x, (0, oo)) is None
    # over (0, 1) the result put the pole right of the strip: it needs
    # re(a) >= 1, not re(a) > 1/2
    found = inverse_mellin_transform(1 / (s - a), s, x, (0, 1))
    assert found is not None
    value, cond = found
    assert not _truth(cond.subs({a: Rational(3, 4)}))
    assert _truth(cond.subs({a: Integer(2)}))
    at_two = value.subs({a: Integer(2)})
    s0 = complex(0.5, 0.25)
    assert _close(_forward_mellin(_of_x(at_two), s0, [1.0]), complex(1 / (s0 - 2)))
    # the decided cases are unchanged
    found = inverse_mellin_transform(1 / (s + p), s, x, (0, oo))
    assert found is not None
    at = found[0].subs({p: Rational(3, 2)})
    s0 = complex(0.5, 0.7)
    assert _close(_forward_mellin(_of_x(at), s0, [1.0]), complex(1 / (s0 + 1.5)))


def test_open_strips_of_an_undecided_pole() -> None:
    # (-oo, 1): was the condition re(a) > 0, under which the pole may lie
    # in the strip (sympy/sympy#32173 MH11)
    found = inverse_mellin_transform(1 / (s - a), s, x, (-oo, 1))
    assert found is not None
    assert not _truth(found[1].subs({a: Rational(1, 2)}))
    assert _truth(found[1].subs({a: Integer(3)}))
    # (1, oo): was the condition re(a) > 2, the pole inside the strip
    assert inverse_mellin_transform(1 / (s - a), s, x, (1, oo)) is None


def test_terms_inverted_on_different_strips() -> None:
    # the Mellin transform of the window Heaviside(2 - x)*Heaviside(x - 1)
    # as two gamma quotients, each with a pole at 0: its terms were inverted
    # with the pole on different sides, 1 plus the window (sympy/sympy#32173 MH1)
    F = 2**s * gamma(s) / gamma(s + 1) + gamma(-s) / gamma(1 - s)
    assert inverse_mellin_transform(F, s, x, (-oo, oo)) is None
    # over a finite strip the terms are inverted on one line of it: the window
    found = inverse_mellin_transform((2**s - 1) / s, s, x, (-1, 1))
    assert found is not None and isinstance(found[1], BooleanTrue)
    for point, height in ((Rational(1, 2), 0), (Rational(3, 2), 1), (Rational(5, 2), 0)):
        assert _value(found[0].subs({x: point})) == height
    # a pole of F itself in the strip: no inverse (was exp(-x), the inverse over (0, oo))
    assert inverse_mellin_transform(gamma(s), s, x, (-Rational(1, 10), 1)) is None
    # the pole of gamma(s) at 0 cancelled by -1/s: the inverse over (-1, 1)
    found = inverse_mellin_transform(gamma(s) - 1 / s, s, x, (-1, 1))
    assert found is not None
    for s0 in (complex(0.5, 0.2), complex(-0.5, 0.3)):
        expected = complex(mpmath.gamma(s0) - 1 / s0)
        assert _close(_forward_mellin(_of_x(found[0]), s0, [1.0]), expected)


# ---------------------------------------------------------------------------
# 4. MH6: the sign of the variable of the sine, cosine and Hankel transforms

def _oscillatory(f: Callable[[mpmath.mpf], mpmath.mpf], k: float, sine: bool) -> float:
    """``sqrt(2/pi)*Integral(f(t)*sin(k*t), (t, 0, oo))`` (or with the
    cosine) by ``quad`` over the first period and ``quadosc`` after it."""
    def integrand(u: mpmath.mpf) -> mpmath.mpf:
        return f(u) * (mpmath.sin(k * u) if sine else mpmath.cos(k * u))
    period = 2 * mpmath.pi / abs(k)
    total = mpmath.quad(integrand, [0, period]) + mpmath.quadosc(integrand, [period, mpmath.inf], period=period)
    return float(mpmath.sqrt(2 / mpmath.pi) * total)


def test_negative_and_real_transform_variable() -> None:
    kn = Symbol('kn', negative=True)
    kr = Symbol('kr', real=True)
    f = x**Rational(-1, 3)

    def cube_root(u: mpmath.mpf) -> mpmath.mpf:
        return mpmath.power(u, -mpmath.mpf(1) / 3)
    # the cosine transform was sqrt(2)*gamma(2/3)/(2*sqrt(pi)*kn**(2/3)),
    # complex at kn = -3/10 where the transform is 1.2054588 (sympy/sympy#32173 MH6)
    cosine = cosine_transform(f, x, kn)
    assert cosine is not None
    expected = _oscillatory(cube_root, -0.3, False)
    assert _close(_value(cosine[0].subs({kn: -Rational(3, 10)})), expected)
    # the sine transform is odd
    sine = sine_transform(f, x, kn)
    assert sine is not None
    expected = _oscillatory(cube_root, -0.3, True)
    assert _close(_value(sine[0].subs({kn: -Rational(3, 10)})), expected)
    # a real variable: both signs, and 0 at 0 for the sine transform
    sine = sine_transform(f, x, kr)
    assert sine is not None
    for k in (Rational(3, 10), -Rational(7, 5)):
        assert _close(_value(sine[0].subs({kr: k})), _oscillatory(cube_root, float(k), True))
    assert sine[0].subs({kr: Integer(0)}) == 0
    cosine = cosine_transform(f, x, kr)
    assert cosine is not None
    assert _close(_value(cosine[0].subs({kr: -Rational(7, 5)})), _oscillatory(cube_root, -1.4, False))
    # the Hankel transform of an integer order by the parity of J_nu; of
    # another order only for a positive variable
    found = hankel_transform(exp(-x), x, kn, 1)
    assert found is not None
    expected_hankel = float(mpmath.quad(lambda r: mpmath.exp(-r) * mpmath.besselj(1, -0.8 * r) * r, [0, mpmath.inf]))
    assert _close(_value(found[0].subs({kn: -Rational(4, 5)})), expected_hankel)
    assert hankel_transform(exp(-x), x, kn, Rational(1, 2)) is None


# ---------------------------------------------------------------------------
# 5. FT10: a trigonometric factor of the function

def test_trigonometric_factor_taken_into_the_kernel() -> None:
    k = Symbol('k', positive=True)
    # was None after the whole time limit (SymPy: about 180 s) (sympy/sympy#32173 FT10)
    found = sine_transform(exp(-x) * cos(2 * x), x, k)
    assert found is not None and isinstance(found[1], BooleanTrue)
    for kv in (Rational(13, 10), Rational(1, 2), Integer(3)):
        expected = float(mpmath.sqrt(2 / mpmath.pi)
                         * mpmath.quad(lambda u: mpmath.exp(-u) * mpmath.cos(2 * u) * mpmath.sin(float(kv) * u),
                                       [0, mpmath.inf]))
        assert _close(_value(found[0].subs({k: kv})), expected)
    # a frequency w - b of either sign: the cosine transform of cos(x)/(1 + x**2)
    found = cosine_transform(cos(x) / (1 + x**2), x, k)
    assert found is not None
    for kv in (Rational(1, 2), Integer(2)):
        expected = _oscillatory(lambda u: mpmath.cos(u) / (1 + u**2), float(kv), False)
        assert _close(_value(found[0].subs({k: kv})), expected)
    found = cosine_transform(exp(-x) * sin(2 * x), x, k)
    assert found is not None
    expected = float(mpmath.sqrt(2 / mpmath.pi)
                     * mpmath.quad(lambda u: mpmath.exp(-u) * mpmath.sin(2 * u) * mpmath.cos(1.3 * u), [0, mpmath.inf]))
    assert _close(_value(found[0].subs({k: Rational(13, 10)})), expected)
