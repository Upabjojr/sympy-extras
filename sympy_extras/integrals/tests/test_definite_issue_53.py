"""Regression tests for the open items of sympy-extras#53 (definite
integration): the integer parts between symbolic ends, the rational
functions of ``sin`` and ``cos`` with parameters over a part of a period,
and the pole placements of the period integrals with several parameters.
Every value is compared with mpmath's quadrature at samples of the
parameters on both sides of every case boundary."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.assumptions.facts import element
from sympy_extras.core import I, Integer, Rational, S, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, exp, sin, tan
from sympy_extras.functions.elementary.integers import ceiling, floor, frac
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.sets import Reals
from sympy_extras.integrals.residues import (_crossings, _placement_proved, _pole_in_range, _real_roots,
                                             partial_period_integral, period_integral)

x, p = Symbol('x'), Symbol('p')
a, b = Symbol('a', real=True), Symbol('b', real=True)
n = Symbol('n', integer=True, positive=True)


def _number(e: Expr, values: dict[Basic, Basic]) -> complex:
    value = numeric_value(e.subs(values), 80)
    assert value is not None, e
    return complex(value)


def _steps(g: Callable[[mpmath.mpf], mpmath.mpf], lower: Rational, upper: Rational, denominator: int) -> complex:
    """``Integral(g, (lower, upper))`` by quadrature, the range cut at the
    multiples of ``1/denominator`` (the jumps of the integer parts)."""
    lo, hi = mpmath.mpf(lower.p) / lower.q, mpmath.mpf(upper.p) / upper.q
    cuts = [mpmath.mpf(j) / denominator for j in range(-40 * denominator, 40 * denominator + 1)]
    inner = sorted(q for q in cuts if min(lo, hi) < q < max(lo, hi))
    points = [lo] + (inner if lo < hi else inner[::-1]) + [hi]
    return complex(mpmath.quad(g, points))


#: ends on both sides of 0, in both orders, at and between the integers
_ENDS: list[tuple[Rational, Rational]] = [
    (Rational(17, 5), Rational(-23, 7)), (Rational(-13, 4), Rational(37, 6)), (Integer(5), Rational(7, 2)),
    (Rational(1, 3), Rational(2, 3)), (Integer(-2), Integer(3)), (Rational(-9, 2), Rational(-1, 7))]


def test_integer_parts_between_symbolic_ends() -> None:
    # #53
    # floor(x) over (0, n) and over (0, a) came back unevaluated: the range
    # was only cut at the integers between numeric ends
    assert definite_integral(floor(x), (x, 0, n)) == n * (n - 1) / 2
    value = definite_integral(floor(x), (x, 0, a), a > 0)
    assert not is_unevaluated(value)
    assert value.subs(a, Rational(7, 2)) == Rational(9, 2)
    # a*floor(a) - floor(a)*(floor(a) + 1)/2, also for a < 0
    for end in (Rational(17, 5), Integer(4), Rational(1, 2), Rational(-13, 4), Integer(-3)):
        expected = end * floor(end) - floor(end) * (floor(end) + 1) / 2
        assert value.subs(a, end) == expected
        assert abs(_number(value, {a: end}) - _steps(mpmath.floor, Integer(0), end, 1)) < 1e-12
    # a plain symbol under an assumption which makes it real; not for one
    # which may be complex
    assert not is_unevaluated(definite_integral(floor(x), (x, 0, p), p > 0))
    assert is_unevaluated(definite_integral(floor(x), (x, 0, p)))
    value = definite_integral(frac(x), (x, 0, a), a > 0)
    for end in (Rational(17, 5), Integer(4), Rational(1, 2)):
        assert abs(_number(value, {a: end}) - _steps(lambda t: t - mpmath.floor(t), Integer(0), end, 1)) < 1e-12
    assert definite_integral(floor(x) * frac(x)**2, (x, -n, n)) == -n / 3


def test_polynomials_in_integer_parts_between_two_symbolic_ends() -> None:
    # #53
    # both ends symbolic, in either order and of either sign, linear
    # arguments with a rational slope (negative too) and a shift
    cases: list[tuple[Expr, Callable[[mpmath.mpf], mpmath.mpf], int]] = [
        (ceiling(x), mpmath.ceil, 1),
        (x * frac(2 * x + 1), lambda t: t * (2 * t + 1 - mpmath.floor(2 * t + 1)), 2),
        (x * floor(-x / 3), lambda t: t * mpmath.floor(-t / 3), 1),
        (floor(x + Rational(1, 3)) * ceiling(x + Rational(1, 3)),
         lambda t: mpmath.floor(t + mpmath.mpf(1) / 3) * mpmath.ceil(t + mpmath.mpf(1) / 3), 3)]
    for f, g, denominator in cases:
        value = definite_integral(f, (x, a, b))
        assert not is_unevaluated(value), f
        for lower, upper in _ENDS:
            expected = _steps(g, lower, upper, denominator)
            assert abs(_number(value, {a: lower, b: upper}) - expected) < 1e-9 * (1 + abs(expected)), (f, lower, upper)


def test_integer_parts_with_a_real_shift() -> None:
    # #53
    # a parameter in the argument, numeric ends: floor(x + a) over (0, 1)
    value = definite_integral(floor(x + a), (x, 0, 1))
    assert not is_unevaluated(value)
    for shift in (Rational(17, 5), Rational(-13, 4), Integer(2), Rational(1, 3)):
        expected = _steps(lambda t: mpmath.floor(t + mpmath.mpf(shift.p) / shift.q), Integer(0), Integer(1), 60)
        assert abs(_number(value, {a: shift}) - expected) < 1e-12
    # many levels between numeric ends: more than the range is cut at
    assert definite_integral(floor(x), (x, 0, 1000)) == 499500
    # not a polynomial in the integer part, or two different arguments:
    # nothing rather than a guess
    assert is_unevaluated(definite_integral(exp(floor(x)), (x, 0, a)))
    assert is_unevaluated(definite_integral(floor(x) * floor(2 * x), (x, 0, a)))


# -- the pole placements of the period integrals with several parameters ----

c, d, e = Symbol('c'), Symbol('d'), Symbol('e')


def _at(found: Optional[ConditionalValue], values: dict[Basic, Basic]) -> Optional[complex]:
    """The number of a result with cases at the values of the parameters,
    ``None`` where no case holds."""
    assert found is not None
    cases = found.cases()
    pairs = cases if cases is not None else [(found.value, found.condition)]
    for branch, condition in pairs:
        holds = condition.subs(values)
        assert holds in (S.true, S.false), (condition, values)
        if holds == S.true:
            return _number(branch, values)
    return None


def _period(g: Callable[[mpmath.mpf], mpmath.mpc]) -> complex:
    """``Integral(g, (0, 2*pi))`` by quadrature."""
    return complex(mpmath.quad(g, [0, mpmath.pi / 2, mpmath.pi, 3 * mpmath.pi / 2, 2 * mpmath.pi]))


def _close(value: Optional[complex], expected: complex) -> bool:
    return value is not None and abs(value - expected) < 1e-10 * (1 + abs(expected))


def test_pole_places_read_at_a_sample_are_proved_with_two_parameters() -> None:
    # #53
    # the bug: under c > 1 and d > 0, 1/(c + d*cos(x)) over a period was
    # 2*pi/sqrt(c**2 - d**2) with no condition, the poles placed at one
    # sample with d < c and the value checked at two more; for d >= c a
    # pole is on the unit circle and the integral diverges. The place is
    # now proved on the cell c - d > 0 of the crossing polynomials
    f = 1 / (c + d * cos(x))
    found = period_integral(f, x, 0, 2 * pi, [c > 1, d > 0])
    assert found is not None and found.condition != S.true
    for cv, dv in ((Integer(2), Integer(1)), (Integer(5), Rational(1, 2)), (Rational(3, 2), Rational(7, 5))):
        expected = _period(lambda t: 1 / (float(cv) + float(dv) * mpmath.cos(t)))
        assert _close(_at(found, {c: cv, d: dv}), expected)
    for cv, dv in ((Integer(2), Integer(3)), (Integer(2), Integer(2)), (Rational(3, 2), Rational(8, 5))):
        assert _at(found, {c: cv, d: dv}) is None


def test_period_cases_of_the_crossing_polynomials() -> None:
    # #53
    # under c > 1 alone the same integral came out for every real d; the
    # cells of the signs of d, c - d and c + d are the cases, those with
    # d > 0, d < 0 and the line d = 0 between them joined
    f = 1 / (c + d * cos(x))
    found = period_integral(f, x, 0, 2 * pi, c > 1)
    assert found is not None
    for cv, dv in ((Integer(2), Integer(1)), (Integer(2), Integer(-1)), (Integer(2), Integer(0)),
                   (Integer(3), Rational(-14, 5)), (Integer(3), Rational(14, 5))):
        expected = _period(lambda t: 1 / (float(cv) + float(dv) * mpmath.cos(t)))
        assert _close(_at(found, {c: cv, d: dv}), expected)
    for cv, dv in ((Integer(2), Integer(3)), (Integer(2), Integer(-3)), (Integer(2), Integer(2)),
                   (Integer(3), Rational(-16, 5)), (Integer(3), Rational(16, 5))):
        assert _at(found, {c: cv, d: dv}) is None


def test_period_case_on_the_hyperplane_between_two_cells() -> None:
    # #53
    # cos(x)/(c + d*cos(x)) under c > 0 and -1 < d < 1 was given for every
    # such c and d (wrong for c <= Abs(d)); the value of the cells is not
    # defined at d = 0, which is a case of its own
    f = cos(x) / (c + d * cos(x))
    found = period_integral(f, x, 0, 2 * pi, [c > 0, d < 1, d > -1])
    assert found is not None
    for cv, dv in ((Integer(2), Rational(1, 2)), (Integer(2), Rational(-1, 2)), (Rational(1, 2), Rational(1, 3)),
                   (Rational(1, 2), Rational(-1, 3))):
        expected = _period(lambda t: mpmath.cos(t) / (float(cv) + float(dv) * mpmath.cos(t)))
        assert _close(_at(found, {c: cv, d: dv}), expected)
    assert _at(found, {c: Integer(2), d: Integer(0)}) == 0
    for cv, dv in ((Rational(1, 4), Rational(1, 2)), (Rational(1, 4), Rational(-1, 2)), (Rational(1, 2), Rational(1, 2))):
        assert _at(found, {c: cv, d: dv}) is None


def test_period_cells_with_different_values() -> None:
    # #53
    # the Poisson kernel with two parameters came back unevaluated under
    # c > 0 and d > 0 (the sample c = d has a pole on the circle): the
    # values on the two sides of c = d, and no case on the line
    f = 1 / (c**2 - 2 * c * d * cos(x) + d**2)
    found = period_integral(f, x, 0, 2 * pi, [c > 0, d > 0])
    assert found is not None
    for cv, dv in ((Integer(2), Integer(1)), (Integer(1), Integer(2)), (Rational(11, 10), Integer(1)),
                   (Integer(1), Rational(11, 10))):
        expected = _period(lambda t: 1 / (float(cv)**2 - 2 * float(cv) * float(dv) * mpmath.cos(t) + float(dv)**2))
        assert _close(_at(found, {c: cv, d: dv}), expected)
    assert _at(found, {c: Integer(1), d: Integer(1)}) is None
    # three parameters, the sign of the discriminant c**2 - d**2 - e**2
    # proved by the decision procedure under linear assumptions
    f = 1 / (c + d * cos(x) + e * sin(x))
    found = period_integral(f, x, 0, 2 * pi, [c > d + e, d > 0, e > 0])
    assert found is not None and found.condition == S.true
    expected = _period(lambda t: 1 / (3 + mpmath.cos(t) + 1.5 * mpmath.sin(t)))
    assert _close(_at(found, {c: Integer(3), d: Integer(1), e: Rational(3, 2)}), expected)


def test_places_are_not_guessed_on_a_set_which_is_not_convex() -> None:
    # #53
    # c**2 > d**2 holds on two sectors, on which the value has opposite
    # signs: a place read at a sample of one of them proves nothing about
    # the other. Nothing is returned (or cases which are right on both)
    f = 1 / (c + d * cos(x))
    found = period_integral(f, x, 0, 2 * pi, c**2 > d**2)
    if found is not None:
        for cv, dv in ((Integer(2), Integer(1)), (Integer(-2), Integer(1)), (Integer(-2), Integer(-1))):
            expected = _period(lambda t: 1 / (float(cv) + float(dv) * mpmath.cos(t)))
            assert _close(_at(found, {c: cv, d: dv}), expected)
    # a parameter over the integers is not a connected set either
    m = Symbol('m', integer=True)
    assert not _placement_proved(f.subs(d, m), x, [], [c, m], [c > m, m > 0])
    assert _placement_proved(f, x, [], [c, d], [c > d, d > 0])


def test_crossings_of_a_denominator_with_complex_coefficients() -> None:
    # #53
    # 1/(c + 2*cos(x) + I*(sin(x) - 1/2)) has a pole on the unit circle at
    # c = sqrt(3) and c = -sqrt(3) only (sin(x) = 1/2 and cos(x) = -c/2),
    # which the discriminant of the form in tan(x/2), a polynomial with
    # complex coefficients, did not give: no crossing was found, and the
    # places read at one sample were kept for every c. The real zeros are
    # the common zeros of the real and the imaginary part (a resultant);
    # at c = 0 the radicand of the poles is real and negative, where the
    # two poles may exchange their expressions
    f = 1 / (c + 2 * cos(x) + I * (sin(x) - Rational(1, 2)))
    assert _crossings(f, x, c) == [-sqrt(3), Integer(0), sqrt(3)]
    found = period_integral(f, x, 0, 2 * pi, c > 2)
    expected = _period(lambda t: 1 / (3 + 2 * mpmath.cos(t) + 1j * (mpmath.sin(t) - 0.5)))
    assert _close(_at(found, {c: Integer(3)}), expected), found


# -- rational functions of sin and cos with a parameter over a part of a period

def _range(g: Callable[[mpmath.mpf], mpmath.mpf], lower: float, upper: float) -> complex:
    """``Integral(g, (lower, upper))`` by quadrature on eight subranges."""
    return complex(mpmath.quad(g, mpmath.linspace(lower, upper, 9)))


def test_partial_ranges_with_a_parameter_above_one() -> None:
    # #53
    # 1/(a + cos(x)) over (0, 1) and (0, pi/2) under a > 1 came back
    # unevaluated (the antiderivative through tan(x/2) has complex
    # logarithms): the arctangent form, real on the range
    f = 1 / (a + cos(x))
    for upper, end in ((Integer(1), 1.0), (pi / 2, float(mpmath.pi / 2)), (pi, float(mpmath.pi))):
        value = definite_integral(f, (x, 0, upper), a > 1)
        assert not is_unevaluated(value) and not value.has(I), upper
        for av in (Rational(11, 10), Integer(2), Integer(7)):
            expected = _range(lambda t: 1 / (float(av) + mpmath.cos(t)), 0.0, end)
            assert abs(_number(value, {a: av}) - expected) < 1e-8 * (1 + abs(expected)), (upper, av)
    assert definite_integral(f, (x, 0, pi), a > 1) == pi / sqrt(a**2 - 1)


def test_partial_range_cases_of_the_parameter() -> None:
    # #53
    # without assumptions: the arctangent for Abs(a) > 1, the logarithm of
    # a positive quotient for -cos(1) < a < 1, where the pole acos(-a) is
    # beyond the range, tan(1/2) at a = 1, and no case for -1 <= a <=
    # -cos(1), where the pole is in the range and the integral diverges
    f = 1 / (a + cos(x))
    found = partial_period_integral(f, x, 0, 1)
    assert found is not None and not found.value.has(I)
    for av in (Integer(-3), Rational(-101, 100), Rational(-54, 100), Rational(-1, 2), Integer(0), Rational(99, 100),
               Integer(1), Rational(101, 100), Integer(7)):
        expected = _range(lambda t: 1 / (float(av) + mpmath.cos(t)), 0.0, 1.0)
        assert _close(_at(found, {a: av}), expected), av
    # -cos(1) = -0.5403...
    for bad in (Integer(-1), Rational(-99, 100), Rational(-3, 4), Rational(-541, 1000), -cos(1)):
        assert _at(found, {a: bad}) is None, bad
    # under -1 < a < 1 the logarithmic case alone, with its condition
    found = partial_period_integral(f, x, 0, 1, (a > -1) & (a < 1))
    assert found is not None and found.cases() is None
    assert found.condition.subs(a, Rational(-3, 4)) == S.false and found.condition.subs(a, Rational(-1, 2)) == S.true
    # the pole always in the range: nothing
    assert partial_period_integral(f, x, 0, pi, (a > -1) & (a < 1)) is None


def test_partial_ranges_with_logarithms_and_quarter_periods() -> None:
    # #53
    # a numerator which leaves a logarithm; the range (0, pi), where
    # tan(x/2) is infinite at the end, cut into quarter periods; a range
    # beyond (-pi, pi)
    f = sin(x) / (a + cos(x))
    found = partial_period_integral(f, x, 0, pi)
    assert found is not None
    for av in (Integer(-3), Rational(-101, 100), Rational(11, 10), Integer(2)):
        expected = mpmath.log((float(av) + 1) / (float(av) - 1))
        assert _close(_at(found, {a: av}), complex(expected)), av
    for bad in (Integer(-1), Integer(0), Rational(1, 2), Integer(1)):
        assert _at(found, {a: bad}) is None
    found = partial_period_integral(1 / (a + cos(x)), x, 3, 4, a > 1)
    assert found is not None and found.condition == S.true
    for av in (Rational(11, 10), Integer(2)):
        expected = _range(lambda t: 1 / (float(av) + mpmath.cos(t)), 3.0, 4.0)
        assert _close(_at(found, {a: av}), expected), av
    # the parameter as a coefficient: the pole enters the range at
    # a = -2/cos(1), and the value at the cut a = 2 is a case of its own
    found = partial_period_integral(1 / (2 + a * cos(x)), x, 0, 1)
    assert found is not None
    for av in (Integer(-4), Rational(-3, 2), Integer(0), Rational(19, 10), Integer(2), Rational(21, 10), Integer(7)):
        expected = _range(lambda t: 1 / (2 + float(av) * mpmath.cos(t)), 0.0, 1.0)
        assert _close(_at(found, {a: av}), expected), av
    for bad in (Integer(-3), Integer(-2), Rational(-37, 10)):
        assert _at(found, {a: bad}) is None, bad


def test_helpers_of_the_partial_ranges() -> None:
    # #53
    half = tan(Rational(1, 2))
    # the cuts: real roots with tan(1/2) in the coefficients
    assert _real_roots(a**2 - 1, a) == [Integer(-1), Integer(1)]
    assert _real_roots(a**2 + half, a) == []
    roots = _real_roots(a + (a - 1) * half**2 + 1, a)
    assert roots is not None and len(roots) == 1
    assert abs(_number(roots[0], {}) - complex(-mpmath.cos(1))) < 1e-30
    # a pole in the closed range, at an end included
    assert _pole_in_range(1 / (Rational(-1, 2) + cos(x)), x, Integer(0), Integer(2)) is True
    assert _pole_in_range(1 / (Rational(-1, 2) + cos(x)), x, Integer(0), Integer(1)) is False
    assert _pole_in_range(1 / (cos(x) - cos(1)), x, Integer(0), Integer(1)) is True
    assert _pole_in_range(1 / (1 + cos(x)), x, Integer(0), Integer(1)) is False
    # no cut on the real line of the parameter: the value for its real
    # values, said for a parameter not known to be real
    found = partial_period_integral(1 / (p**2 + 2 + cos(x)), x, 0, 1)
    assert found is not None and found.condition == element(p, Reals)
    expected = _range(lambda t: 1 / (2.25 + mpmath.cos(t)), 0.0, 1.0)
    assert _close(_at(found, {p: Rational(-1, 2)}), expected)
    found = partial_period_integral(1 / (a**2 + 2 + cos(x)), x, 0, 1)
    assert found is not None and found.condition == S.true
    # two parameters, a parameter in an end, whole periods: not this method
    assert partial_period_integral(1 / (a + b * cos(x)), x, 0, 1) is None
    assert partial_period_integral(1 / (a + cos(x)), x, 0, b) is None
    assert partial_period_integral(1 / (a + cos(x)), x, 0, 2 * pi, a > 1) is None
