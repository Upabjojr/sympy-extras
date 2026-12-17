"""Regression tests of sympy-extras#53: ``log(P(t))*R(t)`` with a rational
antiderivative of ``R`` by parts onto a rational integrand
(:mod:`sympy_extras.integrals.logarithmic`), the limits of its
antiderivatives, and the definite integrals with a real parameter which
came back unevaluated. Every value is compared with mpmath's quadrature
on both sides of every boundary of its cases."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import EulerGamma, I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.logic import true
from sympy_extras.core.relational import eq
from sympy_extras.functions import Ei, Piecewise, atan, exp, log
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.integrals.antiderivative import antiderivative
from sympy_extras.integrals.definite import _parameter_cases, conditional_integral, definite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.logarithmic import (limit_at_infinity, limit_at_point, logarithm_times_rational,
                                                rational_antiderivative)
from sympy_extras.polys.polytools import cancel

t = Symbol('t')
x = Symbol('x')
a = Symbol('a', real=True)
b = Symbol('b', real=True)
s = Symbol('s', positive=True)

_Kernel = Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc]


def _float(point: Rational) -> mpmath.mpf:
    return mpmath.mpf(point.p) / point.q


def _number(e: Expr) -> complex:
    value = numeric_value(e, 100)
    assert value is not None, e
    return complex(value)


def _value_at(value: Expr, point: Rational) -> Optional[complex]:
    """The number the value gives at ``a = point``; ``None`` where it is
    the unevaluated integral or an infinity."""
    at = value.subs(a, point)
    assert not isinstance(at, Piecewise), (value, point)
    if at.has(Integral, oo, -oo):
        return None
    return _number(at)


def _check(value: Expr, g: _Kernel, ends: tuple[float, float], finite: Sequence[Rational],
           singular: Optional[Callable[[mpmath.mpf], Sequence[mpmath.mpf]]] = None) -> None:
    """``value`` against the quadrature of ``g(t, a)`` at the points
    (cut at the ``singular`` points of the range)."""
    for point in finite:
        c = _float(point)
        nodes = [mpmath.mpf(ends[0]), mpmath.mpf(ends[1])]
        if singular is not None:
            inside = sorted(r for r in singular(c) if nodes[0] < r < nodes[1])
            nodes[1:1] = inside
        if nodes[-1] == mpmath.inf:
            nodes[-1:] = [nodes[-2] + 10, mpmath.inf]
        expected = complex(mpmath.quad(lambda u: g(u, c), nodes))
        found = _value_at(value, point)
        assert found is not None, (value, point)
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (value, point, found, expected)


def _points(*numbers: tuple[int, int]) -> list[Rational]:
    return [Rational(p, q) for p, q in numbers]


def _is_antiderivative(F: Expr, f: Expr) -> None:
    difference = diff(F, t) - f
    for values in ({t: Rational(7, 3), a: Rational(5, 7), b: Rational(11, 3), s: Rational(3, 5)},
                   {t: Rational(1, 3), a: Rational(-5, 7), b: Rational(-1, 3), s: Rational(13, 5)}):
        assert abs(_number(difference.subs(values))) < 1e-25, (F, f, values)


def test_logarithm_by_parts() -> None:
    # #53: log(P)*R by parts onto a rational integrand
    for f in (log(t**2 + s) / (t + 1)**2, log(t**2 - s) / (t + 1)**2, log(t**2 + a) / (t + 1)**2,
              log(a * t**2 + 1) / (t + 1)**2, log(t**3 - a) / (t + 1)**2, log(t**2 - a * t + 1) / (t + 1)**2,
              log(t**2 + a * t + b) / (t + 1)**3, log(t**4 + 1) / (t + 1)**2, log(t**2 - a**2) / (t + 1)**2,
              log(t**2 + a) / t**2, log(t**3 + s) * t**2, log((t + a)**2 * (t**2 + 1)) / (t - 2)**2):
        F = logarithm_times_rational(f, t)
        assert F is not None, f
        _is_antiderivative(F, f)
        # the forms of a cell of the parameters are antiderivatives as well
        for sample in ({a: Rational(-3, 2), b: Rational(1, 5)}, {a: Rational(5, 2), b: Rational(3)}):
            F = logarithm_times_rational(f, t, sample)
            assert F is not None, f
            _is_antiderivative(F, f)
    # R with a residue (a dilogarithm), a logarithm of something else
    assert logarithm_times_rational(log(t) / (t + 1), t) is None
    assert logarithm_times_rational(log(t**2 + 1) / (t**2 + 4), t) is None
    assert logarithm_times_rational(log(sqrt(t) + 1) / t**2, t) is None
    # the general driver finds it at once (it had no antiderivative
    # within the time of its step)
    F = antiderivative(log(t**2 + s) / (t + 1)**2, t, None)
    assert F is not None
    _is_antiderivative(F, log(t**2 + s) / (t + 1)**2)


def test_rational_antiderivative_forms() -> None:
    # #53: the forms of a quadratic factor follow the sign of its discriminant
    assert rational_antiderivative(1 / (t**2 + s), t) == atan(t / sqrt(s)) / sqrt(s)
    real = rational_antiderivative(1 / (t**2 - s), t)
    assert real is not None and not real.has(atan(t)) and real.has(log(t - sqrt(s)))
    _is_antiderivative(real, 1 / (t**2 - s))
    # read at a sample of the parameter when it is not known
    below = rational_antiderivative(1 / (t**2 + a), t, sample={a: Integer(-2)})
    above = rational_antiderivative(1 / (t**2 + a), t, sample={a: Integer(2)})
    assert below is not None and above is not None and above == atan(t / sqrt(a)) / sqrt(a)
    assert below.has(log(t - sqrt(-a)))
    for F in (below, above):
        _is_antiderivative(F, 1 / (t**2 + a))
    # a binomial by the logarithms at its roots
    cubic = rational_antiderivative(1 / (t**3 - a), t, sample={a: Integer(-2)})
    assert cubic is not None
    _is_antiderivative(cubic, 1 / (t**3 - a))
    assert rational_antiderivative(1 / (t + a), t, logarithms=False) is None
    assert rational_antiderivative(1 / (t**3 + t + a), t) is None
    assert rational_antiderivative(sqrt(t), t) is None


def test_structural_limits() -> None:
    # #53: the limits of the antiderivatives, the logarithms cancelling
    F = logarithm_times_rational(log(a * t**2 + 1) / (t + 1)**2, t, {a: Integer(3)})
    assert F is not None
    limit = limit_at_infinity(F, t, {a: Integer(3)})
    assert limit is not None
    far = _number(F.subs({t: Integer(10)**40, a: Integer(3)}))
    assert abs(_number(limit.subs(a, 3)) - far) < 1e-30
    # no finite limit, another shape
    assert limit_at_infinity(log(t + 1), t) is None
    assert limit_at_infinity(t * log(t**2 + 1) - t * log(t**2), t) is None
    assert limit_at_infinity(sqrt(t), t) is None
    assert limit_at_infinity(log(s * t**2 + 1) / 2 - log(t + 1) + atan(t / s) - log(t) / t, t) == log(s) / 2 + pi / 2
    # at a zero of the polynomial of a logarithm, from both sides
    G = t * log(t**2 - a) - sqrt(a) * log(t - sqrt(a))
    sample = {a: Rational(1, 2)}
    for direction, step in (('+', 1), ('-', -1)):
        found = limit_at_point(G, t, sqrt(a), direction, sample)
        assert found is not None
        with mpmath.workdps(80):
            root = mpmath.sqrt(mpmath.mpf(1) / 2)
            u = root + step * mpmath.mpf(10)**(-30)
            near = complex(u * mpmath.log(u**2 - mpmath.mpf(1) / 2) - root * mpmath.log(u - root))
        assert abs(_number(found.subs(a, Rational(1, 2))) - near) < 1e-25
    # a pole at the point: no finite limit
    assert limit_at_point(log(t - 1) / (t - 1), t, Integer(1), '+', {}) is None


def test_log_quadratic_over_the_half_line() -> None:
    # #53: Integral(log(a*t**2 + 1)/(t + 1)**2, (t, 0, oo)) came back
    # unevaluated for a > 0; it is (pi*sqrt(a) + a*log(a))/(a + 1) there,
    # and complex for a < 0, where the argument of the logarithm changes
    # its sign at 1/sqrt(-a)
    value = definite_integral(log(a * t**2 + 1) / (t + 1)**2, (t, 0, oo))
    _check(value, lambda u, c: mpmath.log(c * u * u + 1) / (u + 1)**2, (0, mpmath.inf),
           _points((1, 4), (1, 1), (3, 1), (17, 1), (0, 1), (-1, 4), (-1, 1), (-3, 1)),
           lambda c: [1 / mpmath.sqrt(-c)] if c < 0 else [])
    found = _value_at(value, Integer(4))
    assert found is not None and abs(found - (2 * mpmath.pi + 4 * mpmath.log(4)) / 5) < 1e-12


def test_log_quadratic_with_a_linear_term() -> None:
    # #53: Integral(log(t**2 - a*t + 1)/(t + 1)**2, (t, 0, oo)) had no
    # value in the bounded cell -2 < a < 2 (no positive symbol there)
    value = definite_integral(log(t**2 - a * t + 1) / (t + 1)**2, (t, 0, oo))

    def zeros(c: mpmath.mpf) -> list[mpmath.mpf]:
        if c * c <= 4:
            return []
        root = mpmath.sqrt(c * c - 4)
        return [(c - root) / 2, (c + root) / 2]

    _check(value, lambda u, c: mpmath.log(u * u - c * u + 1) / (u + 1)**2, (0, mpmath.inf),
           _points((-5, 1), (-21, 10), (-19, 10), (-1, 1), (0, 1), (1, 1), (19, 10), (21, 10), (3, 1)), zeros)
    # #53: at a = 2, where the two zeros meet at t = 1 and the values of
    # both neighbouring cells divide by zero, the case was 2*Subs(Derivative(
    # hyper((1, 2), (_beta + 1,), -1), _beta), _beta, 1) - 1 + log(2), a
    # value of the methods at the cut which has no number and was not
    # checked; the antiderivative by parts at the cut gives 0 (the
    # quadrature cut at t = 1: -4e-33), and 2 at a = -2
    assert value.subs(a, 2) == 0
    assert value.subs(a, -2) == 2
    with mpmath.workdps(30):
        assert abs(mpmath.quad(lambda u: mpmath.log((u - 1)**2) / (u + 1)**2, [0, 1, 2, mpmath.inf])) < 1e-25


def test_cut_of_the_line_with_a_logarithm() -> None:
    # #53: the value at a cut of the line of the parameter by the
    # antiderivative by parts at the cut, between the singular points
    # inside the range
    line = _parameter_cases(log(t**2 - a * t + 1) / (t + 1)**2, t, Integer(0), oo, None)
    assert line is not None and line.line.cuts == [Integer(-2), Integer(2)]
    line.classify()
    cuts = [state for state in line.states if state.cell.point is not None]
    assert [state.cell.point for state in cuts] == [Integer(-2), Integer(2)]
    assert all(state.divergent is False for state in cuts)
    for state, expected in zip(cuts, (Integer(2), Integer(0))):
        cut = state.cell.point
        assert cut is not None
        candidates = list(line._cut_candidates(state, cut))
        assert candidates and candidates[0] == expected
        assert line.agrees(state, candidates[0])


def test_log_quadratic_over_a_cube() -> None:
    # #53: Integral(log(t**2 + a)/(t + 1)**3, (t, 0, oo)) came back
    # unevaluated in every cell of the real parameter (fixed in 872cdb4
    # without a test of its own): complex for a < 0, where the argument
    # of the logarithm changes its sign at sqrt(-a), with the cases a = -1
    # (the zero at the pole of the antiderivative) and a = 0
    value = definite_integral(log(t**2 + a) / (t + 1)**3, (t, 0, oo))
    _check(value, lambda u, c: mpmath.log(u * u + c) / (u + 1)**3, (0, mpmath.inf),
           _points((-5, 1), (-3, 2), (-11, 10), (-1, 1), (-9, 10), (-1, 2), (-1, 10), (0, 1), (1, 10), (1, 1), (7, 1)),
           lambda c: [mpmath.sqrt(-c)] if c < 0 else [])
    assert value.subs(a, 0) == -1
    found = _value_at(value, Integer(1))
    assert found is not None and abs(found - (mpmath.pi / 4 - mpmath.mpf(1) / 2)) < 1e-12
    found = _value_at(value, Integer(-1))
    assert found is not None and abs(found - 3j * mpmath.pi / 8) < 1e-12


def test_log_of_a_quadratic_in_the_parameter() -> None:
    # #53: Integral(log(t**2 + a*t + a)/(t + 1)**2, (t, 0, oo)) came back unevaluated
    value = definite_integral(log(t**2 + a * t + a) / (t + 1)**2, (t, 0, oo))

    def zeros(c: mpmath.mpf) -> list[mpmath.mpf]:
        if c * c - 4 * c <= 0:
            return []
        root = mpmath.sqrt(c * c - 4 * c)
        return [(-c - root) / 2, (-c + root) / 2]

    _check(value, lambda u, c: mpmath.log(u * u + c * u + c) / (u + 1)**2, (0, mpmath.inf),
           _points((-3, 1), (-1, 2), (1, 2), (2, 1), (39, 10), (41, 10), (7, 1)), zeros)


def _second_order_kernel(u: mpmath.mpf, c: mpmath.mpf) -> mpmath.mpf:
    """``(exp(c*u) - 1 - c*u)/u**2``, by its series where the difference
    cancels."""
    w = c * u
    if abs(w) < 1e-3:
        return c * c * (mpmath.mpf(1) / 2 + w / 6 + w * w / 24 + w**3 / 120)
    return (mpmath.expm1(w) - w) / (u * u)


def test_exponential_integral_with_a_parameter_of_either_sign() -> None:
    # the bug: Integral((exp(a*x) - 1)/x, (x, 0, 1)) with a real a was
    # Ei(a) - log(a) - EulerGamma, which has the imaginary part -pi for
    # a < 0 (-1.319 - 3.14159*I at a = -2 for -1.31926335616954): the limit
    # of the antiderivative Ei(a*x) - log(x) at 0 was taken as for a > 0.
    # The same on other ranges, and with the 2F2 of the Mellin method on
    # the negative axis (the range (-1, 1) had the imaginary part -pi)
    cases: list[tuple[Expr, tuple[int, int], Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpf], list[int]]] = [
        ((exp(a * t) - 1) / t, (0, 1), lambda u, c: mpmath.expm1(c * u) / u, [0, 1]),
        ((exp(a * t) - 1) / t, (0, 2), lambda u, c: mpmath.expm1(c * u) / u, [0, 2]),
        ((exp(a * t) - 1) / t, (-1, 0), lambda u, c: mpmath.expm1(c * u) / u, [-1, 0]),
        ((1 - exp(-a * t**2)) / t, (0, 1), lambda u, c: -mpmath.expm1(-c * u * u) / u, [0, 1]),
        ((exp(a * t) - exp(2 * a * t)) / t, (0, 1), lambda u, c: (mpmath.exp(c * u) - mpmath.exp(2 * c * u)) / u, [0, 1]),
        # (one order further, whose value a*Ei(a) - a*log(a) - ... had the imaginary part -a*pi for a < 0;
        # the kernel by its series near 0, where the difference cancels)
        ((exp(a * t) - 1 - a * t) / t**2, (0, 1), _second_order_kernel, [0, 1])]
    for f, (lower, upper), kernel, nodes in cases:
        value = definite_integral(f, (t, lower, upper))
        for point in _points((-2, 1), (-1, 2), (0, 1), (1, 2), (3, 1)):
            c = _float(point)
            expected = mpmath.quad(lambda u: kernel(u, c), nodes)
            found = _value_at(value, point)
            assert found is not None, (f, lower, upper, point, value)
            assert abs(found - complex(expected)) < 1e-8 * (1 + abs(expected)), (f, lower, upper, point, found)
    assert definite_integral((exp(a * t) - 1) / t, (t, 0, 1)) == Piecewise(
        (Integer(0), eq(a, 0)), (Ei(a) - log(abs_(a)) - EulerGamma, true))
    # across 0, where the two halves are those of a negative parameter
    found_ = conditional_integral((exp(a * t) - 1) / t, t, Integer(-1), Integer(1), [a < 0])
    assert found_ is not None
    for point in _points((-2, 1), (-1, 2)):
        c = _float(point)
        expected = mpmath.quad(lambda u: mpmath.expm1(c * u) / u, [-1, 0, 1])
        number = numeric_value(found_.value.subs(a, point), 100)
        assert number is not None and abs(complex(number) - complex(expected)) < 1e-8


def test_limits_at_infinity_with_square_roots() -> None:
    # the bug: the limits under the assumptions took four seconds each for
    # the algebraic antiderivatives of 1/(sqrt((a + t)*(t + 1))*(t + 1)**3)
    root = sqrt(t**2 + a*t)
    cases: list[tuple[Expr, Expr]] = [
        (t - root, -a/2), ((t + root)**2/(t + 1)**2, Integer(4)), (log(t + root) - log(t), log(2)),
        ((t - root)*(t + root)/t, -a), (atan(root/t), pi/4), (root/(t**2 + 1), Integer(0)),
        (sqrt(4*t**2 + a) - 2*t + log(t + 1)/root, Integer(0)), (1/(t - root) - 1/(t - sqrt(t**2 + a*t + 1)), Integer(0))]
    for F, expected in cases:
        found = limit_at_infinity(F, t)
        assert found is not None, F
        at = {a: Rational(3, 2)}
        difference = numeric_value((found - expected).subs(at), 80)
        number = numeric_value(F.subs(at).subs(t, Integer(10)**9), 200)
        target = numeric_value(expected.subs(at), 80)
        assert difference is not None and abs(complex(difference)) < 1e-15, (F, found)
        assert number is not None and target is not None and abs(complex(number - target)) < 1e-7, F
    assert limit_at_infinity(t - sqrt(4*t**2 + a), t) is None
    # (an odd degree under the root, and an oscillating factor: left alone)
    assert limit_at_infinity(sqrt(t + a) - sqrt(t), t) is None


def test_side_of_the_cut_at_infinity() -> None:
    # the bug: the logarithms at two conjugate roots had the same limit at
    # -oo, and the candidate for 1/(t**2 - b*t + 1)**2 over the line was 0
    below, above = limit_at_infinity(log(-t - I) - log(t), t), limit_at_infinity(log(-t + I) - log(t), t)
    assert below == -I*pi and above == I*pi
    root = sqrt(a)
    assert limit_at_infinity(log(root - t) - log(t), t) is None
    assert limit_at_infinity(log(root - t) - log(t), t, {a: Integer(-2)}) == I*pi
    assert limit_at_infinity(log(-root - t) - log(t), t, {a: Integer(-2)}) == -I*pi


def test_whole_line_whatever_the_time() -> None:
    # (the bug: a value with the time limit of 30 s and none with 120)
    value = definite_integral((t**2 - b*t + 1)**(-2), (t, -oo, oo))
    for point in (Rational(-3, 2), Integer(0), Integer(1)):
        number = numeric_value(value.subs(b, point), 80)
        c = mpmath.mpf(point.p)/point.q
        assert number is not None and abs(complex(number) - complex(4*mpmath.pi/(4 - c**2)**1.5)) < 1e-12, point


def test_powers_of_a_quadratic_denominator() -> None:
    at = {a: Rational(3, 7), b: Rational(-5, 4), t: Rational(9, 10)}
    for f in ((t**2 - b*t + 1)**(-2), (3*t + a)/(a*t**2 + t + b)**3, t/(t**2 + a)**2, 1/((t + 1)*(t**2 + a*t + 1)**2)):
        F = rational_antiderivative(f, t, sample=at)
        assert F is not None, f
        difference = numeric_value((diff(F, t) - f).subs(at), 100)
        assert difference is not None and abs(complex(difference)) < 1e-20, (f, F)
    rational = rational_antiderivative(t/(t**2 + a)**2, t, logarithms=False)
    assert rational is not None and cancel(rational + 1/(2*(t**2 + a))) == 0
    assert rational_antiderivative(1/(t**2 + a)**2, t, logarithms=False) is None
