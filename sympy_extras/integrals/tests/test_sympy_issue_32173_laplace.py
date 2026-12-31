"""Regression tests for the findings of sympy/sympy#32173 (bugs of the
integral transforms) on the Laplace transform and its inverse which this
package had too, named by their item there (LT: the forward transform,
LI: the inverse). The inverse transforms are compared with
``mpmath.invertlaplace`` or with closed forms derived by hand, the forward
ones with ``mpmath.quad`` of the defining integral."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras.core import Derivative, Expr, Float, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import to_complex
from sympy_extras.core.logic import true
from sympy_extras.functions import DiracDelta, cos, heaviside, sin
from sympy_extras.integrals.laplace import transform
from sympy_extras.integrals.meijerint import meijerint_inversion

s, t = Symbol('s'), Symbol('t')
R = Rational
Transform = Callable[[mpmath.mpc], mpmath.mpc]


def _value(e: Expr, point: dict[Basic, Basic]) -> complex:
    value = e.subs(point)
    assert isinstance(value, Expr)
    return to_complex(value)


def _close(found: complex, expected: complex, tolerance: float = 1e-9) -> None:
    assert abs(found - expected) < tolerance * (1 + abs(expected)), (found, expected)


def _talbot(F: Transform, time: float) -> complex:
    return complex(mpmath.invertlaplace(F, time, method='talbot'))


def test_LI6_hidden_zero_discriminant() -> None:
    # sympy/sympy#32173 LI6: completing the square of s**2 + 2*sin(w)*s + 1 - cos(w)**2 left the
    # constant term 1 - sin(w)**2 - cos(w)**2, which is 0 without being 0 structurally; the inverse
    # transform of 1/(s**2 + d), sin(sqrt(d)*t)/sqrt(d), was then divided by it: nan at every w
    # (the value came out right in floating point only by rounding)
    w = Symbol('w', real=True)
    hand: Sequence[tuple[Expr, Callable[[float, float], float]]] = (
        (1 / (s**2 + 2 * sin(w) * s + 1 - cos(w)**2), lambda wv, tv: tv * mpmath.exp(-tv * mpmath.sin(wv))),
        (s / (s**2 + 2 * sin(w) * s + 1 - cos(w)**2),
         lambda wv, tv: (1 - tv * mpmath.sin(wv)) * mpmath.exp(-tv * mpmath.sin(wv))),
        (1 / (s**2 + 1 - sin(w)**2 - cos(w)**2), lambda wv, tv: tv),
    )
    for F, f in hand:
        found = meijerint_inversion(F, s, t)
        assert found is not None
        for wv, wf in ((pi / 6, 0.5235987755982988), (R(7, 10), 0.7)):
            for tv in (R(1, 2), R(13, 5)):
                _close(_value(found[0], {w: wv, t: tv}), complex(f(wf, float(tv))))
    # and the Bromwich integral of the first one at w = 7/10
    found = meijerint_inversion(hand[0][0], s, t)
    assert found is not None

    def F0(z: mpmath.mpc) -> mpmath.mpc:
        return 1 / (z + mpmath.sin(0.7))**2
    for tv in (R(1, 2), R(13, 5)):
        _close(_value(found[0], {w: R(7, 10), t: tv}), _talbot(F0, float(tv)))


def test_LI2_shifted_square_root() -> None:
    # sympy/sympy#32173 LI2: SymPy's entry for 1/(s*(s - a)*sqrt(s)) was applied to sqrt(s + b) and the
    # 3 of 1/(s*(s - 1)*sqrt(s + 3)) was ignored; here the transform was not inverted at all. The shift
    # s -> s - 3 makes it a rational function of sqrt(s): exp(t)*erf(2*sqrt(t))/2 -
    # erf(sqrt(3*t))/sqrt(3) by partial fractions
    found = meijerint_inversion(1 / (s * (s - 1) * sqrt(s + 3)), s, t)
    assert found is not None and found[1] is true

    def F(z: mpmath.mpc) -> mpmath.mpc:
        return 1 / (z * (z - 1) * mpmath.sqrt(z + 3))
    for tv in (R(1, 2), Integer(1), R(13, 5), Integer(5)):
        tf = float(tv)
        expected = mpmath.exp(tf) * mpmath.erf(2 * mpmath.sqrt(tf)) / 2 - mpmath.erf(mpmath.sqrt(3 * tf)) / mpmath.sqrt(3)
        _close(_value(found[0], {t: tv}), complex(expected))
        _close(_value(found[0], {t: tv}), _talbot(F, tf))
    # another shift of the radicand, checked against the Bromwich integral
    found = meijerint_inversion(1 / ((s + 2) * sqrt(s + 1)), s, t)
    assert found is not None

    def G(z: mpmath.mpc) -> mpmath.mpc:
        return 1 / ((z + 2) * mpmath.sqrt(z + 1))
    for tv in (R(1, 2), R(13, 5)):
        _close(_value(found[0], {t: tv}), _talbot(G, float(tv)))


def test_LT16_derivatives_of_steps_and_deltas() -> None:
    u = Symbol('u', positive=True)
    # sympy/sympy#32173 LT16: the unevaluated Derivative(Heaviside(t - 1), t) gave 0, the branches 0 and 1
    # of the step being put inside the Derivative; it is DiracDelta(t - 1), whose transform is exp(-u) by
    # the sifting property, and the one at t = 0 is half of the delta (docs/conventions.md)
    shifted = transform(Derivative(heaviside(t - 1), t), t, u)
    assert shifted is not None
    for uv in (R(1, 2), R(13, 10), Integer(3)):
        _close(_value(shifted, {u: uv}), complex(mpmath.exp(-float(uv))))
    assert transform(Derivative(heaviside(t), t), t, u) == R(1, 2)
    # DiracDelta(t, 1) at the end of the range gave u/2 - DiracDelta(0), its antiderivative evaluated at
    # t = 0, a meaningless value: half of it diverges, so it has no transform under that convention
    found = transform(DiracDelta(t, 1), t, u)
    assert found is None or not found.has(DiracDelta)


def test_LI7_nested_power_of_the_variable() -> None:
    # sympy/sympy#32173 LI7: SymPy inverted sqrt(s**2)/(sqrt(s) + 1)**3 as sqrt(s)/(sqrt(s) + 1)**3; here
    # it was not inverted. sqrt(s**2) is s on re(s) > 0, which determines the transform: the forward
    # transform of the result at s = 3 and s = 2 + I must be F there (3/(sqrt(3) + 1)**3 = 0.1471...)
    F = sqrt(s**2) / (sqrt(s) + 1)**3
    found = meijerint_inversion(F, s, t)
    assert found is not None and found[1] is true
    f = found[0]

    def at(time: mpmath.mpf) -> mpmath.mpc:
        return mpmath.mpc(_value(f, {t: Float(float(time))}))
    for point in (Integer(3), 2 + I):
        z = complex(to_complex(point))
        forward = complex(mpmath.quad(lambda u: at(u) * mpmath.exp(-z * u), [0, 1, 5, 20, mpmath.inf]))
        _close(forward, _value(F, {s: point}), 1e-7)
    # (s**3)**(1/2) has its cuts on the rays arg(s) = +-pi/3, inside every right half-plane: no transform,
    # and not the inverse of sqrt(s)**3/(sqrt(s) + 1)**3
    assert meijerint_inversion((s**3)**R(1, 2) / (sqrt(s) + 1)**3, s, t) is None
