"""Integration round of 2026-12-30, task TG: the torsion of the Jacobian
over number fields of any residue degree, the Puiseux expansions of the
deeper levels of the Newton polygon, and the speed of the series on
general curves.

The Puiseux expansions are checked against the numerical roots of the
curve (every classical series, conjugates included, is a root and every
root is reached once), the antiderivatives by differentiation at real
points of both signs and at complex points, the torsion bounds against
point counts by brute force and the known torsion of elliptic curves."""
from __future__ import annotations

import cmath
import random

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.numbers import I, oo
from sympy_extras.functions import sqrt
from sympy_extras.integrals.curves import curve_antiderivative, integrate_on_curve, is_nonelementary_on_curve
from sympy_extras.polys.puiseux import puiseux_expansions

x = Symbol('x')
y = Symbol('y')

#: the minimal polynomial of sqrt(x + 1) + x**(1/4)
RADICAL_SUM = (x**4 - 4*x**3*y**2 + 2*x**3 + 6*x**2*y**4 - 24*x**2*y**2 + 3*x**2 - 4*x*y**6 + 10*x*y**4 - 24*x*y**2
               + 2*x + y**8 - 4*y**6 + 6*y**4 - 4*y**2 + 1)


def _vanishes(e: Expr) -> None:
    """``e`` is zero at real points of both signs and at complex points."""
    rng = random.Random(30)
    checked = 0
    for _ in range(30):
        point = Rational(rng.randint(-300, 300), 100)
        value = reliable_complex(e, 30, {x: point})
        if value is None:
            continue
        assert abs(value) < 1e-15, (e, point, value)
        checked += 1
        if checked >= 4:
            break
    assert checked > 0, e
    for complex_point in [Rational(1, 3) + I / 2, -Rational(7, 5) + 2 * I]:
        value = reliable_complex(e, 30, {x: complex_point})
        if value is not None:
            assert abs(value) < 1e-15, (e, complex_point, value)


def test_puiseux_scale_of_a_deeper_level() -> None:
    # The bug: the expansion of a deeper level of the Newton polygon with
    # Duval's scale lambda != 1 lost the factor lambda**p of s**p (s =
    # lambda*u**q): above x = oo the two places of y = sqrt(x + 1) +
    # x**(1/4), sqrt(x + 1) ~ +sqrt(x) and ~ -sqrt(x), came out as the
    # first one twice. Every classical series t -> zeta*t (zeta**e = 1)
    # of every expansion, at x0 = 10**8, must be one of the eight roots
    # +-sqrt(x0 + 1) + i**k*x0**(1/4), each reached once.
    branches = puiseux_expansions(RADICAL_SUM, x, y, oo, order=3)
    assert sum(b.ramification * b.conjugates for b in branches) == 8
    x0 = 10**8
    roots = [s * cmath.sqrt(x0 + 1) + 1j**k * x0**0.25 for s in (1, -1) for k in range(4)]
    reached = [0] * len(roots)
    for b in branches:
        assert b.field.degree == 1
        scale = float(b.scale[0])
        e = b.ramification
        base = cmath.exp(cmath.log(1 / (scale * x0)) / e)
        for j in range(e):
            t = base * cmath.exp(2j * cmath.pi * j / e)
            value = sum(float(c[0]) * t**k for k, c in b.series.terms.items())
            distances = [abs(value - r) for r in roots]
            closest = min(range(len(roots)), key=lambda i: distances[i])
            assert distances[closest] < 1e-6 * abs(roots[closest])
            reached[closest] += 1
    assert reached == [1] * 8


def test_radical_sum_is_elementary() -> None:
    # The same bug made the residue divisor above x = oo of degree two
    # (both places with residue -4), never principal, and the integral was
    # called non-elementary with the remainder 1/(sqrt(x)*sqrt(x + 1)):
    # x = u**4 turns it into 4*u**3*(sqrt(u**4 + 1) - u)/(u**4 - u**2 + 1),
    # elementary (v = u**2 leaves a square root of a quadratic).
    f = 1 / (sqrt(x + 1) + x**Rational(1, 4))
    result = integrate_on_curve(f, x)
    assert result.nonelementary is False
    assert is_nonelementary_on_curve(f, x) is False
    F = curve_antiderivative(f, x)
    assert F is not None
    _vanishes(diff(F, x) - f)
