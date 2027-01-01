"""Series round, task LM: the bounds of oscillations in limits
(``series/oscillation.py`` and its use in ``core/limits.py``).

An ``AccumBounds`` limit is the least and the greatest accumulation point
(docs/conventions.md): every pair of bounds here is checked against the
values of the expression at 20000 points of many periods far from the
limit point, evaluated by mpmath directly."""
from __future__ import annotations

from typing import Callable

import mpmath
import pytest

from sympy_extras.core import Expr, I, Rational, Symbol, oo, pi, sqrt, zoo
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.coreerrors import UnknownSignError
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import (abs_, airyai, besselj, bessely, ceiling, cos, exp, floor, frac, fresnelc, log,
                                     max_, min_, sin)
from sympy_extras.series.oscillation import bounds_are_values

x = Symbol('x')
a = Symbol('a', real=True)
n = Symbol('n', integer=True, positive=True)


def _sampled(f: Callable[[mpmath.mpf], mpmath.mpf], start: float) -> tuple[float, float]:
    values = [float(f(mpmath.mpf(start) + mpmath.mpf(k)/331)) for k in range(20000)]
    return min(values), max(values)


def _bounds_match(found: Expr, f: Callable[[mpmath.mpf], mpmath.mpf], start: float = 1e6,
                  tolerance: float = 1e-3) -> None:
    assert isinstance(found, AccumBounds), found
    low, high = numeric_value(found.min, 60), numeric_value(found.max, 60)
    assert low is not None and high is not None
    least, greatest = _sampled(f, start)
    assert abs(float(low.real) - least) < tolerance and abs(float(high.real) - greatest) < tolerance, \
        (found, least, greatest)


@pytest.mark.parametrize('e, f', [
    # the critical values of a trigonometric polynomial in radicals by a resultant (AccumBounds(-2, 2) before, the
    # bounds of interval arithmetic)
    (sin(x) + sin(2*x), lambda t: mpmath.sin(t) + mpmath.sin(2*t)),
    (cos(x) + cos(2*x) + cos(3*x), lambda t: mpmath.cos(t) + mpmath.cos(2*t) + mpmath.cos(3*t)),
    # Max and Min of waves, by their crossings (AccumBounds(-1, 1) before)
    (max_(sin(x), cos(x)), lambda t: max(mpmath.sin(t), mpmath.cos(t))),
    (min_(sin(x), cos(x)), lambda t: min(mpmath.sin(t), mpmath.cos(t))),
    (max_(sin(x), sin(2*x)), lambda t: max(mpmath.sin(t), mpmath.sin(2*t))),
    # integer parts of a wave
    (frac(sin(x)/3 + Rational(1, 2)), lambda t: mpmath.frac(mpmath.sin(t)/3 + 0.5)),
])
def test_exact_bounds_of_oscillations(e: Expr, f: Callable[[mpmath.mpf], mpmath.mpf]) -> None:
    _bounds_match(limit(e, x, oo), f)


def test_exact_bounds_in_radicals() -> None:
    bound = sqrt(Rational(207, 128) + 33*sqrt(33)/128)
    assert limit(sin(x) + sin(2*x), x, oo) == AccumBounds(-bound, bound)
    assert limit(sin(1/x) + sin(2/x), x, 0) == AccumBounds(-bound, bound)
    assert limit(max_(sin(x), cos(x)), x, oo) == AccumBounds(-sqrt(2)/2, 1)
    # floor(sin(x)) takes -1, 0 and 1 (at pi/2 + 2*pi*k): floor(AccumBounds(-1, 1)) before, not evaluated
    assert limit(floor(sin(x)), x, oo) == AccumBounds(-1, 1)
    assert limit(ceiling(sin(x)), x, oo) == AccumBounds(-1, 1)
    assert limit(frac(2*sin(x)), x, oo) == AccumBounds(0, 1)


def test_bounds_which_are_not_values_are_refused() -> None:
    # floor(x) + frac(x) is x: the sum of the bounds of the terms, AccumBounds(-1, 1), was the limit of a function
    # which is 0 (frac(u) written u - floor(u) where this cancels an integer part)
    assert limit(floor(x) - x + frac(x), x, oo) == 0
    assert limit(floor(x) - x + frac(x) + 1/x, x, oo) == 0
    # frac(x) + frac(-x) is 0 at the integers and 1 elsewhere: no wrong bounds
    found = limit(frac(x) + frac(-x), x, oo)
    assert found == AccumBounds(0, 1) or isinstance(found, Limit)
    # values within +-1.46, not AccumBounds(-E, E)
    assert isinstance(limit(exp(sin(x))*cos(x), x, oo), Limit)
    assert not bounds_are_values(exp(sin(x))*cos(x), AccumBounds(-exp(1), exp(1)), x, oo, '-')
    assert bounds_are_values(sin(x)*sin(sqrt(2)*x), AccumBounds(-1, 1), x, oo, '-')


def test_waves_of_rational_multiples_of_pi_at_the_integers() -> None:
    # sin(pi*n/3)**2 is 0 or 3/4 (it was AccumBounds(0, 1), the range of the phase)
    assert limit(sin(pi*n/3)**2, n, oo) == AccumBounds(0, Rational(3, 4))
    assert limit(sin(n)*cos(n), n, oo) == AccumBounds(Rational(-1, 2), Rational(1, 2))


def test_an_infinity_times_an_oscillation() -> None:
    # x*log(sin(x) + 1) was unevaluated, (sin(x) + 1)**x raised NotImplementedError after 20 s, x**sin(x) took 90 s
    assert limit(x*log(sin(x) + 1), x, oo) == AccumBounds(-oo, oo)
    assert limit((sin(x) + 1)**x, x, oo) == AccumBounds(0, oo)
    assert limit(x**sin(x), x, oo) == AccumBounds(0, oo)
    assert limit(x*(sin(x) + 1), x, oo) == AccumBounds(0, oo)
    for t in (mpmath.mpf(10)**6 + 3*mpmath.pi/2 + mpmath.mpf(10)**-4, mpmath.mpf(10)**6 + mpmath.pi/2):
        # the values near sin = -1 are tiny, near sin = 1 huge
        value = (mpmath.sin(t) + 1)**t
        assert value < 1e-10 or value > 1e100


def test_both_sides_of_an_oscillation() -> None:
    # each side is 1, the limit from both sides stayed unevaluated
    assert limit(sin(1/x)**2 + cos(1/x)**2, x, 0, '+-') == 1


def test_products_of_bounds_evaluated() -> None:
    # AccumBounds(-1, 1)/pi before
    found = limit(x*(fresnelc(x) - Rational(1, 2)), x, oo)
    assert found == AccumBounds(-1/pi, 1/pi)
    _bounds_match(found, lambda t: t*(mpmath.fresnelc(t) - 0.5), 1e4, 1e-3)
    found = limit(airyai(-x)*x**Rational(1, 4), x, oo)
    assert found == AccumBounds(-1/sqrt(pi), 1/sqrt(pi))


def test_side_of_an_integer_part_in_a_parameter() -> None:
    # ceiling(a*x) at 0 from the right raised "Not sure of the side from which _w*a tends to 0", which the cases did
    # not split
    found = limit(ceiling(a*x), x, 0, '+', cases=True)
    assert found.subs(a, 2) == 1 and found.subs(a, -2) == 0 and found.subs(a, 0) == 0
    with pytest.raises(UnknownSignError):
        limit(ceiling(a*x), x, 0, '+')


def test_bessel_functions_at_infinity_in_waves() -> None:
    # Hankel's expansions (DLMF 10.17.3, 10.17.4): all unevaluated before
    found = limit(sqrt(x)*besselj(0, x), x, oo)
    assert found == AccumBounds(-sqrt(2/pi), sqrt(2/pi))
    _bounds_match(found, lambda t: mpmath.sqrt(t)*mpmath.besselj(0, t), 1e4)
    assert limit(sqrt(x)*bessely(1, x), x, oo) == AccumBounds(-sqrt(2/pi), sqrt(2/pi))
    assert limit(x*besselj(1, x)**2, x, oo) == AccumBounds(0, 2/pi)
    assert limit(x*(besselj(0, x)**2 + bessely(0, x)**2), x, oo) == 2/pi
    found = limit(x**Rational(3, 2)*(besselj(0, x) - sqrt(2/(pi*x))*cos(x - pi/4)), x, oo)
    assert found == AccumBounds(-sqrt(2/pi)/8, sqrt(2/pi)/8)

    def remainder(t: mpmath.mpf) -> mpmath.mpf:
        return t**1.5*(mpmath.besselj(0, t) - mpmath.sqrt(2/(mpmath.pi*t))*mpmath.cos(t - mpmath.pi/4))
    _bounds_match(found, remainder, 1e4)


def test_complex_oscillations() -> None:
    # cos(x) + I*sin(x) runs over the unit circle: its limit was AccumBounds(-2, 2), and that of sin(x) + I*sin(2*x),
    # a closed curve, (1 + I)*AccumBounds(-1, 1)
    assert isinstance(limit(cos(x) + I*sin(x), x, oo), Limit)
    assert isinstance(limit(sin(x) + I*sin(2*x), x, oo), Limit)
    # a line in the plane is kept
    assert limit(I*sin(x), x, oo) == I*AccumBounds(-1, 1)
    assert limit((2 + I)*sin(x), x, oo) == (2 + I)*AccumBounds(-1, 1)


def test_exponentials_of_imaginary_arguments_in_waves() -> None:
    # unevaluated before
    assert limit(exp(I*x)/2 + exp(-I*x)/2, x, oo) == AccumBounds(-1, 1)
    assert limit(exp(2*I*x) + exp(-2*I*x), x, oo) == AccumBounds(-2, 2)
    assert limit((exp(x) + exp(-x))/2, x, I*oo) == AccumBounds(-1, 1)
    assert limit(exp(I/x) + exp(-I/x), x, 0) == AccumBounds(-2, 2)
    # (complex values: not the bounds of a real function)
    assert isinstance(limit(exp(I*x), x, oo), Limit)
    assert limit(x*exp(I*x), x, oo) == zoo


def test_range_through_one_wave_with_abs() -> None:
    # the core writes Abs(sin(x))**3 as sin(x)**2*Abs(sin(x)): the bounds of its factors are not values in general,
    # the extremes of h(s) = s**2*|s| - s/2 on [-1, 1] are
    assert limit(abs_(sin(x))**3, x, oo) == AccumBounds(0, 1)
    assert limit(abs_(sin(x))**3 - sin(x)/2, x, oo) == AccumBounds(-sqrt(6)/18, Rational(3, 2))
    found = limit(abs_(cos(x))**5 + cos(x), x, oo)
    _bounds_match(found, lambda t: abs(mpmath.cos(t))**5 + mpmath.cos(t))


def test_waves_dense_at_the_integers() -> None:
    # Weyl's polynomials and slowly varying arguments are dense modulo 2*pi
    for e in (sin(n**2), sin(sqrt(n)), cos(log(n)), sin(n)):
        assert limit(e, n, oo) == AccumBounds(-1, 1), e
    assert limit(sin(n)**2 + sin(2*n), n, oo) == AccumBounds(Rational(1, 2) - sqrt(5)/2, Rational(1, 2) + sqrt(5)/2)
