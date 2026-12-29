"""Regression tests of the known bugs, batch 31, in the limits: the
oscillations of the sine integral which cancel against those of a cosine,
the inverse error function at its poles, the Airy function along a ray
off the real axis, the quotient of two Bell numbers, and the series
algorithms inside ``with evaluate(False):`` (sympy/sympy#32043 GP17).
Every limit is compared with values of the expression far on the way."""
from __future__ import annotations

from typing import Callable, TypeVar

import mpmath

from sympy_extras.core import I, Integer, Symbol, evaluate, oo, pi, sqrt, zoo
from sympy_extras.core._precision import working_digits
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import Ci, Si, airyai, airyaiprime, bell, cos, erfinv, exp, lambertw, sin
from sympy_extras.series.formal import FormalPowerSeries, fps
from sympy_extras.series.limitrules import airy_ray_limit
from sympy_extras.series.limitseq import limit_seq
from sympy_extras.series.oscillation import sine_integrals_in_waves
from sympy_extras.series.residues import residue
from sympy_extras.series.sequencenumbers import number_equivalents

x = Symbol('x')
n = Symbol('n', integer=True, positive=True)

T = TypeVar('T')


def test_sine_integral_cancels_against_the_cosine() -> None:
    # (the limit stayed unevaluated after 6 s; before batch 30 it was AccumBounds(-2, 2), the bounds of
    # x*(Si(x) - pi/2) and of cos(x) added as if they were independent)
    assert limit(x*(Si(x) - pi/2) + cos(x), x, oo) == 0
    with working_digits(30):
        for t in (1e3, 1e4 + 0.3, 1e5 + 0.7):
            v = mpmath.mpf(t)
            assert abs(v*(mpmath.si(v) - mpmath.pi/2) + mpmath.cos(v)) < 2/v
    assert sine_integrals_in_waves(x*(Si(x) - pi/2) + cos(x), x, oo, '-') == -sin(x)/x
    # (the other cancellations and the bounds where they leave a wave)
    assert limit(x*Ci(x) - sin(x), x, oo) == 0
    assert limit(x*(Si(x) + pi/2) + cos(x), x, -oo) == 0
    assert limit(x**2*(Si(x) - pi/2) + x*cos(x) + sin(x), x, oo) == 0
    assert limit(x*(Si(x) - pi/2) + sin(x), x, oo) == AccumBounds(-sqrt(2), sqrt(2))
    assert limit(x**3*(Si(x) - pi/2 + cos(x)/x + sin(x)/x**2), x, oo) == AccumBounds(-2, 2)
    # (a remainder which does not vanish in the expression: no rewriting)
    assert sine_integrals_in_waves((Si(x) - pi/2)**2*x**2 + cos(x), x, oo, '-') is None
    assert sine_integrals_in_waves(x*(Si(x) - pi/2) + cos(x), x, Integer(0), '+') is None


def test_inverse_error_function_at_its_poles() -> None:
    # (already oo and -oo on limits-test: a guard)
    assert limit(erfinv(x), x, 1, '-') == oo
    assert limit(erfinv(x), x, -1, '+') == -oo


def test_airy_function_along_a_ray() -> None:
    # (the limit stayed unevaluated; |airyai(I*x)| grows as exp(sqrt(2)*x**(3/2)/3) and its phase turns, as
    # exp(I*x)*exp(x), whose limit is zoo)
    assert limit(airyai(I*x), x, oo) == limit(exp(I*x)*exp(x), x, oo) == zoo
    with working_digits(20):
        assert abs(mpmath.airyai(100j)) > 1e200
        assert abs(mpmath.airyai(100*(1 + 1j))) < 1e-100
    assert limit(airyai(-I*x), x, oo) == zoo
    assert limit(airyai((1 + I)*x), x, oo) == 0
    assert limit(airyaiprime(I*x), x, oo) == zoo
    assert limit(airyaiprime((2 + I)*x), x, oo) == 0
    # (on the boundary 2*pi/3 the modulus grows with a fixed phase: no rule)
    assert airy_ray_limit(airyai((-1 + I*sqrt(3))*x), x, oo, '-') is None
    assert airy_ray_limit(airyai(x), x, oo, '-') is None


def test_quotient_of_bell_numbers() -> None:
    # (limit_seq gave None after 55 s: the quotient of the two asymptotic equivalents of Moser and Wyman,
    # with powers of LambertW(n) and LambertW(n + 1), was too much for Gruntz's algorithm)
    assert limit_seq(bell(n + 1)/bell(n), n) == oo
    assert limit_seq(bell(n)/bell(n + 1), n) == 0
    assert limit_seq(bell(n + 1)*lambertw(n)/(n*bell(n)), n) == 1
    assert limit_seq(bell(n - 1)*bell(n + 1)/bell(n)**2, n) == 1
    with working_digits(30):
        for m in (100, 1000, 4000):
            ratio = mpmath.bell(m + 1)/mpmath.bell(m)/(m/mpmath.lambertw(m).real)
            assert abs(ratio - 1) < 4/mpmath.mpf(m)
    # (in a sum the equivalents of the factors are no equivalent: no rewriting)
    assert number_equivalents(bell(n + 1)/bell(n) + 1, n) is None


def _same_inside(compute: Callable[[], T]) -> None:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)


def test_series_algorithms_inside_the_block() -> None:
    with evaluate(False):
        e = (Integer(1) + 1)*x*x/(x - 1 + 1 + 1)
        s = (n*n + 1)/((Integer(1) + 1)*n*n)
    # (limit_seq gave None inside the block, residue raised RecursionError, the polynomial of a formal series
    # NotImplementedError: "the degree of x**0 at 0")
    _same_inside(lambda: limit_seq(s, n))
    _same_inside(lambda: residue(e/x**3, x, 0))
    # (the series have dummies of their own: compared by their terms)
    series = fps(e, x)
    assert isinstance(series, FormalPowerSeries)
    with evaluate(False):
        inside = fps(e, x)
    assert isinstance(inside, FormalPowerSeries) and inside.polynomial(4) == series.polynomial(4)
    _same_inside(lambda: series.truncate(4))
    _same_inside(lambda: series.polynomial(4))
    _same_inside(lambda: limit(e, x, oo))
    assert not isinstance(limit(e, x, oo), Limit)
