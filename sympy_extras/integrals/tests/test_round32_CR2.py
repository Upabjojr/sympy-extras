"""Integration round 32, task CR2: Cauchy principal values
(:mod:`sympy_extras.integrals.principalvalues`).

Every value is compared with mpmath's quadrature of the integral with
symmetric holes: around each real pole ``p`` the integrand is folded,
``int_0^d (f(p + t) + f(p - t)) dt`` (regular at a simple pole), and over
the real line the two tails are folded too, ``int_M^oo (f(t) + f(-t))
dt``, the symmetric limit at infinity; ``quadosc`` for the oscillatory
tails. The folded integrand is bounded, and its part over ``(0,
10**-15)`` is left out (``p + t`` rounds to ``p`` there). The census
entries (maxima/rtestint, maxima/wester, holpy) were unevaluated before,
also with ``principal_value=True``.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import mpmath
import pytest

from sympy_extras.assumptions.facts import element
from sympy_extras.core._precision import working_digits
from sympy_extras.core import I, Integer, Rational, S, Symbol, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.core.relational import Ne
from sympy_extras.functions import Piecewise, cos, exp, log, sin, sqrt, tanh
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.principalvalues import (cauchy_principal_value, fourier_principal_value,
                                                    rational_principal_value, symmetric_principal_value)
from sympy_extras.sets import Reals

x = Symbol('x')
a, b = Symbol('a'), Symbol('b')

Number = Union[mpmath.mpf, mpmath.mpc]
Function = Callable[[Number], Number]


def _folded(f: Function) -> Function:
    def folded(t: Number) -> Number:
        return f(t) + f(-t)
    return folded


def _pv(f: Function, lower: Number, upper: Number, poles: Sequence[Number],
        omega: Optional[Number] = None) -> Number:
    """The principal value of the integral of ``f`` over ``(lower,
    upper)``, the real poles inside listed, by mpmath (symmetric holes;
    the symmetric limit at infinity over the real line)."""
    with working_digits(30):
        inside = sorted(mpmath.mpf(p) for p in poles)
        finite = [mpmath.mpf(v) for v in (lower, upper) if mpmath.isfinite(v)]
        marks = sorted(finite + inside)
        gaps = [v - u for u, v in zip(marks, marks[1:])]
        d = min(gaps + [mpmath.mpf(1)]) / 4
        total: Number = mpmath.mpf(0)
        # (the folded integrand is bounded: its part over (0, 10**-15) is
        # left out, where p + t would round to p)
        start = mpmath.mpf(10)**-15
        for p in inside:
            total += mpmath.quad(lambda t: f(p + t) + f(p - t), [start, d])
        tail: Optional[Function] = None
        if lower == -mpmath.inf and upper == mpmath.inf:
            M = max([abs(p) for p in inside] + [mpmath.mpf(0)]) + 1
            tail = _folded(f)
            lo, hi = -M, M
        elif upper == mpmath.inf:
            M = max(inside + [mpmath.mpf(lower)]) + 1
            tail = f
            lo, hi = mpmath.mpf(lower), M
        else:
            M = mpmath.mpf(0)
            lo, hi = mpmath.mpf(lower), mpmath.mpf(upper)
        if tail is not None:
            if omega is None:
                total += mpmath.quad(tail, [M, 2 * M, mpmath.inf])
            else:
                # (from 0: quadosc integrates from its first zero, which
                # would lie before M, across the poles of the tail)
                shifted = tail
                total += mpmath.quadosc(lambda u: shifted(M + u), [0, mpmath.inf], omega=omega)
        edges = [lo] + [q for p in inside for q in (p - d, p + d)] + [hi]
        for i in range(0, len(edges), 2):
            # (cut off the middle, a node of the quadrature, where a
            # removable singularity may be)
            u, v = edges[i], edges[i + 1]
            total += mpmath.quad(f, [u, u + (v - u)*mpmath.mpf('0.4142'), v])
        return total


def _mp(r: Rational) -> mpmath.mpf:
    return mpmath.mpf(r.p)/r.q


def _value(found: Optional[ConditionalValue], values: Optional[dict[Symbol, Expr]] = None) -> complex:
    assert found is not None
    v = found.value if values is None else found.value.subs(values)
    return complex(v.evalf(30))


def _close(u: complex, v: Number, tolerance: float = 1e-10) -> None:
    assert abs(u - complex(v)) < tolerance * (1 + abs(complex(v))), (u, v)


# ---------------------------------------------------------------------------
# The census entries

def test_reciprocal_over_the_line() -> None:
    # maxima/rtestint:130, :258
    assert cauchy_principal_value(1/x, x, -oo, oo) == ConditionalValue(0)
    assert _pv(lambda t: 1/t, -mpmath.inf, mpmath.inf, [0]) == 0


def test_two_poles_inside() -> None:
    # maxima/rtestint:131
    found = cauchy_principal_value(1/((x - 2)*(x - 1)), x, Integer(0), Integer(3))
    assert found == ConditionalValue(-2*log(2))
    _close(_value(found), _pv(lambda t: 1/((t - 2)*(t - 1)), 0, 3, [1, 2]))


def test_reciprocal_over_minus_one_one() -> None:
    # maxima/rtestint:253
    assert cauchy_principal_value(1/x, x, Integer(-1), Integer(1)) == ConditionalValue(0)


def test_sine_squared_over_x() -> None:
    # maxima/rtestint:132: no pole, the symmetric limit at infinity
    found = cauchy_principal_value(sin(x)**2/x, x, -oo, oo)
    assert found == ConditionalValue(0)
    _close(_value(found), _pv(lambda t: mpmath.sin(t)**2/t, -mpmath.inf, mpmath.inf, [], omega=2))


@pytest.mark.parametrize('sign', [1, -1])
def test_exponential_times_sinc(sign: int) -> None:
    # maxima/rtestint:213, :214
    found = cauchy_principal_value(exp(sign*I*x)*sin(x)/x, x, -oo, oo)
    assert found == ConditionalValue(pi/2)
    numeric = _pv(lambda t: mpmath.exp(sign*1j*t)*mpmath.sin(t)/t, -mpmath.inf, mpmath.inf, [], omega=2)
    _close(_value(found), numeric)


def test_symbolic_ends() -> None:
    # maxima/wester:3: the pole a in the middle of the straight path, for
    # every complex a
    found = cauchy_principal_value(1/(x - a), x, a - 1, a + 1)
    assert found == ConditionalValue(0)
    for value in (mpmath.mpf('0.3'), mpmath.mpf(-2), mpmath.mpc(1, 2)):
        numeric = _pv(lambda t: 2/((value - 1 + 2*t) - value), 0, 1, [mpmath.mpf(1)/2])
        _close(_value(found), numeric)


def test_quintic_cyclotomic() -> None:
    # maxima/wester:18: deg Q = deg P + 1, the half circle at infinity
    f = 5*x**3/(x**4 + x**3 + x**2 + x + 1)
    found = cauchy_principal_value(f, x, -oo, oo)
    assert found is not None and not found.value.has(I)
    numeric = _pv(lambda t: 5*t**3/(t**4 + t**3 + t**2 + t + 1), -mpmath.inf, mpmath.inf, [])
    _close(_value(found), numeric)
    _close(_value(found), -mpmath.pi*(mpmath.sqrt(10 + 2*mpmath.sqrt(5)) + mpmath.sqrt(10 - 2*mpmath.sqrt(5)))/2)


@pytest.mark.parametrize('av, bv', [(Integer(1), Integer(1)), (Rational(5, 2), Rational(7, 10)),
                                    (Rational(3, 10), Integer(3))])
def test_cosine_over_quadratic_and_quartic(av: Rational, bv: Rational) -> None:
    # holpy/Chapter3Practice02:1, 03:1
    found = cauchy_principal_value(cos(a*x)/(b**2 - x**2), x, -oo, oo, [a > 0, b > 0])
    assert found == ConditionalValue(pi*sin(a*b)/b)
    A, B = _mp(av), _mp(bv)
    _close(_value(found, {a: av, b: bv}),
           _pv(lambda t: mpmath.cos(A*t)/(B**2 - t**2), -mpmath.inf, mpmath.inf, [-B, B], omega=A))
    found = cauchy_principal_value(cos(a*x)/(b**4 - x**4), x, -oo, oo, [a > 0, b > 0])
    assert found is not None
    _close(_value(found, {a: av, b: bv}),
           _pv(lambda t: mpmath.cos(A*t)/(B**4 - t**4), -mpmath.inf, mpmath.inf, [-B, B], omega=A))
    _close(_value(found, {a: av, b: bv}), mpmath.pi*(mpmath.sin(A*B) + mpmath.exp(-A*B))/(2*B**3))


@pytest.mark.parametrize('av, bv', [(Integer(1), Integer(1)), (Rational(5, 2), Rational(7, 10)),
                                    (Rational(3, 10), Integer(3))])
def test_sine_over_half_line(av: Rational, bv: Rational) -> None:
    # holpy/Chapter3Practice04:1: a pole at b on (0, oo), the integral
    # divergent and its principal value pi*cos(a*b)/2
    found = cauchy_principal_value(x*sin(a*x)/(x**2 - b**2), x, S.Zero, oo, [a > 0, b > 0])
    assert found == ConditionalValue(pi*cos(a*b)/2)
    A, B = _mp(av), _mp(bv)
    _close(_value(found, {a: av, b: bv}),
           _pv(lambda t: t*mpmath.sin(A*t)/(t**2 - B**2), 0, mpmath.inf, [B], omega=A))


def test_sine_over_half_line_without_assumptions() -> None:
    # complex a and b: the sine grows, or the poles leave the real line.
    # Since the gaps round (task IC) the cases: a and b real (the
    # principal value), b off the real line (the integral itself); see
    # integrals/tests/test_gaps_IC.py for the values
    found = cauchy_principal_value(x*sin(a*x)/(x**2 - b**2), x, S.Zero, oo)
    assert found is not None and isinstance(found.value, Piecewise)
    assert found.value.subs({a: Integer(2), b: Integer(1)}) == pi*cos(2)/2


def test_sign_cases_of_a_frequency() -> None:
    c = Symbol('c', real=True)
    found = cauchy_principal_value(x*sin(c*x)/(x**2 - b**2), x, S.Zero, oo, [b > 0])
    assert found is not None
    assert isinstance(found.value, Piecewise)
    B = mpmath.mpf(3)/2
    for cv in (Rational(7, 4), Rational(-1, 3)):
        C = mpmath.mpf(cv.p)/cv.q
        numeric = _pv(lambda t: t*mpmath.sin(C*t)/(t**2 - B**2), 0, mpmath.inf, [B], omega=abs(C))
        _close(_value(found, {c: cv, b: Rational(3, 2)}), numeric)
    assert found.value.subs({c: 0, b: 1}) == 0


def test_one_over_x_minus_two() -> None:
    # holpy/chapter1_practice01_01:1
    found = cauchy_principal_value(1/(x - 2), x, Integer(0), Integer(8))
    assert found == ConditionalValue(log(3))
    _close(_value(found), _pv(lambda t: 1/(t - 2), 0, 8, [2]))


# ---------------------------------------------------------------------------
# The rational method

def test_even_orders_diverge() -> None:
    assert cauchy_principal_value(1/x**2, x, Integer(-1), Integer(1)) is None
    assert cauchy_principal_value((x + 1)/x**3, x, Integer(-1), Integer(2)) is None
    assert cauchy_principal_value(1/x**2, x, -oo, oo) is None


def test_odd_orders_have_a_principal_value() -> None:
    found = cauchy_principal_value(1/x**3, x, Integer(-1), Integer(2))
    assert found == ConditionalValue(Rational(3, 8))
    found = cauchy_principal_value((x**2 + 1)/x**3, x, Integer(-1), Integer(2))
    assert found is not None
    with working_digits(30):
        d = mpmath.mpf(1)/4
        numeric = mpmath.quad(lambda t: (t**2 + 1)/t**3 + (t**2 + 1)/(-t)**3, [0, d])
        numeric += mpmath.quad(lambda t: (t**2 + 1)/t**3, [-1, -d]) + mpmath.quad(lambda t: (t**2 + 1)/t**3, [d, 2])
    _close(_value(found), numeric)
    assert cauchy_principal_value(1/x**3, x, -oo, oo) == ConditionalValue(0)


def test_poles_at_the_ends_diverge() -> None:
    assert cauchy_principal_value(1/x, x, Integer(0), Integer(1)) is None
    assert cauchy_principal_value(1/(x - 1), x, Integer(0), Integer(1)) is None
    # the symmetric limit is taken over the whole line only
    assert cauchy_principal_value(1/(x + 1), x, Integer(0), oo) is None


def test_complex_pole_on_the_line() -> None:
    found = cauchy_principal_value(1/(x - I), x, -oo, oo)
    assert found == ConditionalValue(I*pi)
    _close(_value(found), _pv(lambda t: 1/(t - 1j), -mpmath.inf, mpmath.inf, []))


def test_complex_segment_through_a_pole() -> None:
    assert cauchy_principal_value(1/x, x, -1 - I, 1 + I) == ConditionalValue(0)
    found = cauchy_principal_value(1/(x*(x - 3)), x, -1 - I, 1 + I)
    assert found is not None
    # x = (1 + I)*(2*t - 1), the pole 0 at t = 1/2
    w = mpmath.mpc(1, 1)
    numeric = _pv(lambda t: 2*w/((w*(2*t - 1))*(w*(2*t - 1) - 3)), 0, 1, [mpmath.mpf(1)/2])
    _close(_value(found), numeric)


def test_half_lines() -> None:
    found = cauchy_principal_value(1/(x**2 - 1), x, S.Zero, oo)
    assert found == ConditionalValue(0)
    found = cauchy_principal_value(1/(x**3 - 1), x, S.Zero, oo)
    assert found is not None and not found.value.has(I)
    _close(_value(found), _pv(lambda t: 1/(t**3 - 1), 0, mpmath.inf, [1]))
    found = cauchy_principal_value(1/(x**3 + 1), x, -oo, S.Zero)
    assert found is not None
    _close(_value(found), _pv(lambda t: 1/(1 - t**3), 0, mpmath.inf, [1]))
    found = cauchy_principal_value(x/(x**4 - 16), x, Integer(1), oo)
    assert found is not None
    _close(_value(found), _pv(lambda t: t/(t**4 - 16), 1, mpmath.inf, [2]))


def test_colliding_poles_get_a_condition() -> None:
    # the poles b and -b meet at b = 0, where 1/x**2 has no principal value
    found = rational_principal_value(1/(x**2 - b**2), x, -oo, oo, element(b, Reals))
    assert found == ConditionalValue(0, Ne(b, 0))
    assert rational_principal_value(1/x**2, x, -oo, oo) is None
    with working_digits(30):
        assert abs(_pv(lambda t: 1/(t**2 - mpmath.mpf('0.01')**2), -mpmath.inf, mpmath.inf,
                       [mpmath.mpf('-0.01'), mpmath.mpf('0.01')])) < 1e-8
    assert rational_principal_value(1/(x**2 - b**2), x, -oo, oo, b > 0) == ConditionalValue(0)
    # complex b: undecided
    assert rational_principal_value(1/(x**2 - b**2), x, -oo, oo) is None


def test_parametric_pole_inside() -> None:
    found = cauchy_principal_value(1/(x - a), x, Integer(0), Integer(1), [a > 0, a < 1])
    assert found is not None
    for av in (Rational(1, 3), Rational(9, 10)):
        A = mpmath.mpf(av.p)/av.q
        _close(_value(found, {a: av}), _pv(lambda t: 1/(t - A), 0, 1, [A]))
    # undecided: the pole may be outside, inside, at an end
    assert cauchy_principal_value(1/(x - a), x, Integer(0), Integer(1), a > 0) is None


# ---------------------------------------------------------------------------
# The exponential method

def test_frequencies_whose_parts_diverge() -> None:
    # sin(x)**2/x**2: each exponential term has a double pole, the sum none
    found = cauchy_principal_value(sin(x)**2/x**2, x, -oo, oo)
    assert found == ConditionalValue(pi)
    found = cauchy_principal_value(sin(x)/x**2, x, -oo, oo)
    assert found == ConditionalValue(0)
    assert cauchy_principal_value(cos(x)/x, x, -oo, oo) == ConditionalValue(0)
    # a double pole left: no principal value
    assert cauchy_principal_value(cos(x)/x**2, x, -oo, oo) is None
    # exp(x) is not a frequency
    assert fourier_principal_value(exp(x)/x, x, -oo, oo) is None


def test_shifted_cosine() -> None:
    found = cauchy_principal_value(cos(2*x + 1)/(x - 1), x, -oo, oo)
    assert found is not None
    numeric = _pv(lambda t: mpmath.cos(2*t + 1)/(t - 1), -mpmath.inf, mpmath.inf, [1], omega=2)
    _close(_value(found), numeric)


def test_frequency_with_two_real_poles() -> None:
    found = cauchy_principal_value(exp(3*I*x)/((x - 1)*(x + 2)), x, -oo, oo)
    assert found is not None
    numeric = _pv(lambda t: mpmath.exp(3j*t)/((t - 1)*(t + 2)), -mpmath.inf, mpmath.inf, [-2, 1], omega=3)
    _close(_value(found), numeric)


# ---------------------------------------------------------------------------
# The antiderivative methods

def test_symmetric_limit_of_an_antiderivative() -> None:
    assert symmetric_principal_value(tanh(x), x) == ConditionalValue(0)
    found = cauchy_principal_value(1/(x - 1) + exp(-x**2), x, -oo, oo)
    assert found == ConditionalValue(sqrt(pi))
    numeric = _pv(lambda t: 1/(t - 1) + mpmath.exp(-t**2), -mpmath.inf, mpmath.inf, [1])
    _close(_value(found), numeric)


def test_finite_range_by_the_antiderivative() -> None:
    found = cauchy_principal_value(sin(x)/(x - 1), x, Integer(0), Integer(2))
    assert found is not None
    _close(_value(found), _pv(lambda t: mpmath.sin(t)/(t - 1), 0, 2, [1]))


def test_constant_factor() -> None:
    found = cauchy_principal_value(3*cos(a*x)/(b**2 - x**2), x, -oo, oo, [a > 0, b > 0])
    assert found == ConditionalValue(3*pi*sin(a*b)/b)


def test_face() -> None:
    import sympy
    from sympy_extras.integrals.principalvalues_sympy import cauchy_principal_value as face
    t = sympy.Symbol('t')
    found = face(sympy.cos(t)/(1 - t**2), t, -sympy.oo, sympy.oo)
    assert found is not None
    assert found.value == sympy.pi*sympy.sin(1)


# ---------------------------------------------------------------------------
# Parameters

c = Symbol('c')


@pytest.mark.parametrize('values', [(Integer(1), Integer(1), Integer(2)), (Rational(5, 2), Rational(1, 3), Integer(1)),
                                    (Rational(1, 5), Integer(3), Rational(7, 4))])
def test_parametric_cosine_with_two_real_poles(values: tuple[Rational, Rational, Rational]) -> None:
    found = cauchy_principal_value(cos(a*x)/((x - b)*(x + c)), x, -oo, oo, [a > 0, b > 0, c > 0])
    assert found is not None and found.condition == S.true
    A, B, C = (_mp(v) for v in values)
    numeric = _pv(lambda t: mpmath.cos(A*t)/((t - B)*(t + C)), -mpmath.inf, mpmath.inf, [-C, B], omega=A)
    _close(_value(found, dict(zip((a, b, c), values))), numeric)


@pytest.mark.parametrize('values', [(Integer(1), Integer(2)), (Rational(1, 3), Rational(5, 2))])
def test_parametric_rational_with_the_half_circle(values: tuple[Rational, Rational]) -> None:
    # deg Q = deg P + 1: the half circle at infinity contributes -pi*I*c
    found = cauchy_principal_value(x**3/((x**2 - b**2)*(x**2 + c**2)), x, -oo, oo, [b > 0, c > 0])
    assert found == ConditionalValue(0)
    # a polynomial part (the constant 1) has no principal value
    assert cauchy_principal_value((x**3 + 1)/((x - b)*(x**2 + c**2)), x, -oo, oo, [b > 0, c > 0]) is None
    f = (x**3 + 1)/((x - b)*(x**2 + c**2)) - 1
    found = cauchy_principal_value(f, x, -oo, oo, [b > 0, c > 0])
    assert found is not None
    B, C = (_mp(v) for v in values)
    # (the same function over one denominator: the difference with 1 loses
    # every digit at the large nodes of the tail)
    numeric = _pv(lambda t: (B*t**2 - C**2*t + 1 + B*C**2)/((t - B)*(t**2 + C**2)), -mpmath.inf, mpmath.inf, [B])
    _close(_value(found, dict(zip((b, c), values))), numeric)


@pytest.mark.parametrize('bv', [Integer(1), Rational(1, 3), Integer(5)])
def test_parametric_half_line(bv: Rational) -> None:
    found = cauchy_principal_value(1/(x**4 - b**4), x, S.Zero, oo, b > 0)
    assert found == ConditionalValue(-pi/(4*b**3))
    B = _mp(bv)
    _close(_value(found, {b: bv}), _pv(lambda t: 1/(t**4 - B**4), 0, mpmath.inf, [B]))


def test_pole_off_the_line_on_either_side() -> None:
    assert cauchy_principal_value(1/(x - I*c), x, -oo, oo, c > 0) == ConditionalValue(I*pi)
    assert cauchy_principal_value(1/(x - I*c), x, -oo, oo, c < 0) == ConditionalValue(-I*pi)
    for cv in (Rational(1, 2), Rational(-3, 2)):
        C = _mp(cv)
        numeric = _pv(lambda t: 1/(t - 1j*C), -mpmath.inf, mpmath.inf, [])
        expected = mpmath.pi*1j if cv > 0 else -mpmath.pi*1j
        _close(complex(expected), numeric)


def test_sign_cases_of_an_exponential() -> None:
    s = Symbol('s', real=True)
    found = cauchy_principal_value(exp(I*s*x)/(x - 1), x, -oo, oo)
    assert found is not None
    for sv in (Integer(2), Rational(-1, 2)):
        S_ = _mp(sv)
        numeric = _pv(lambda t: mpmath.exp(1j*S_*t)/(t - 1), -mpmath.inf, mpmath.inf, [1], omega=abs(S_))
        _close(_value(found, {s: sv}), numeric)
    assert found.value.subs({s: 0}) == 0
