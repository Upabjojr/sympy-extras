"""Regression tests of the known bugs of batch 37: three missing answers.

1. The antiderivatives of ``bessely(0, x)`` and ``besselk(0, x)`` were
   refused (rightly: the G-function candidates hold for ``re(x) > 0``
   only); they are now given in Struve functions, DLMF 10.22.2 and
   10.43.2, with the other integer orders by the recurrences.
2. ``Integral(sqrt(1 - t**2*x**2)/sqrt(1 - x**2), (x, 0, 1))`` with a
   plain ``t`` was ``elliptic_e(t**2)`` under ``|arg(-t**2)| < pi``, a
   condition which shuts out every real ``t``.
3. ``-2*x*sin(a)/((x**2 - 2*x*sin(a) + 1)*(x**2 + 2*x*sin(a) + 1))`` over
   the real line stayed unevaluated for a plain ``a``: an odd integrand
   over a symmetric range is 0 where the integral converges.

Every new answer is checked numerically with mpmath: the antiderivatives
by central differences at 400 bits at real points of both signs and at
complex points in the four quadrants, the definite integrals against
mpmath's quadrature at real values of both signs and complex values of
the parameters."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.functions import Piecewise, besselk, bessely, elliptic_e, elliptic_k, elliptic_pi, sin
from sympy_extras.integrals.cylinderfunctions import cylinder_antiderivative
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.elliptic import sine_substitution
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral, is_unevaluated
from sympy_extras.integrals.oddintegrands import odd_rational_integral

x = Symbol('x')

# ---------------------------------------------------------------------------
# 1. Bessel Y and K antiderivatives

#: real points of both signs, and complex points in the four quadrants (the
#: left half-plane among them, where the G-function forms are wrong)
POINTS = [Rational(3, 2), Rational(-236, 97), Rational(7, 10), Rational(-13, 10),
          Rational(3, 2) + 5*I/4, Rational(-1, 2) + 7*I/5, 1 - 2*I, Rational(-9, 5) - 3*I/2, Rational(2, 7) + 3*I]

_PREC = 400
_STEP = Rational(1, 10**40)


def _mp(point: Expr) -> mpmath.mpc:
    value = numeric_value(point, _PREC)
    assert value is not None
    return value


def _derivative(F: Expr, point: Expr) -> mpmath.mpc:
    """``F'(point)`` by central differences, from the values of ``F``."""
    above = numeric_value(F.xreplace({x: point + _STEP}), _PREC)
    below = numeric_value(F.xreplace({x: point - _STEP}), _PREC)
    assert above is not None and below is not None, (F, point)
    with working_precision(_PREC):
        return (above - below) / (2*_mp(_STEP))


def _check(F: Expr, f: Callable[[mpmath.mpc], mpmath.mpc], points: list[Expr] = POINTS) -> None:
    """``F' == f`` at the ``points``, ``f`` an mpmath function."""
    for point in points:
        found = _derivative(F, point)
        with working_precision(_PREC):
            expected = f(_mp(point))
            assert abs(found - expected) <= abs(expected)*mpmath.mpf(10)**-30, (F, point, found, expected)


def test_bessel_y_and_k_of_order_zero() -> None:
    # both were Integral(..., x): the G-function candidates
    # x*meijerg(..., x**2/4)/2 hold for re(x) > 0 only, and no other
    # method had an antiderivative
    F = indefinite_integral(bessely(0, x), x)
    assert not F.has(Integral)
    _check(F, lambda t: mpmath.bessely(0, t))
    G = indefinite_integral(besselk(0, x), x)
    assert not G.has(Integral)
    _check(G, lambda t: mpmath.besselk(0, t))


def test_bessel_y_and_k_of_other_integer_orders() -> None:
    for n in range(-4, 5):
        F = cylinder_antiderivative(bessely(n, x), x)
        assert F is not None
        _check(F, lambda t: mpmath.bessely(n, t))
        G = cylinder_antiderivative(besselk(n, x), x)
        assert G is not None
        _check(G, lambda t: mpmath.besselk(n, t))
    # a linear argument and a constant factor
    a = Symbol('a')
    H = cylinder_antiderivative(3*bessely(2, 2*x + 1) - a*besselk(3, x/3), x)
    assert H is not None
    H = H.xreplace({a: Rational(1, 7) + I})
    _check(H, lambda t: 3*mpmath.bessely(2, 2*t + 1) - (mpmath.mpf(1)/7 + 1j)*mpmath.besselk(3, t/3))
    # the order 2 by the method of indefinite_integral
    K = indefinite_integral(besselk(2, x), x)
    assert not K.has(Integral)
    _check(K, lambda t: mpmath.besselk(2, t))
    # other functions and arguments are not taken
    assert cylinder_antiderivative(bessely(Rational(1, 3), x), x) is None
    assert cylinder_antiderivative(bessely(0, x**2), x) is None
    assert cylinder_antiderivative(bessely(0, x) + x, x) is None


# ---------------------------------------------------------------------------
# 2. Complete elliptic integrals with a modulus in a parameter

t, n = Symbol('t'), Symbol('n')

#: values of the parameter: real of both signs, below and above 1 in
#: modulus (where m = t**2 lies on the cut of the functions), and complex
_T_VALUES: list[complex] = [0.5, -0.5, 1.5, -2.0, 0.3 + 0.4j, -1.2 + 0.7j, 1.1 - 0.9j]


def _quadrature(f: Callable[[mpmath.mpf], mpmath.mpc], m: complex) -> mpmath.mpc:
    """The integral of ``f`` over ``(0, 1)``, cut at the branch point
    ``1/sqrt(m)`` when it lies inside."""
    with working_precision(120):
        cuts = [mpmath.mpf(0), mpmath.mpf(1)]
        if m.imag == 0 and m.real > 1:
            cuts.insert(1, 1/mpmath.sqrt(mpmath.mpf(m.real)))
        return mpmath.quad(f, cuts)


def _agrees(value: Expr, parameter: Symbol, at: complex, expected: mpmath.mpc) -> None:
    number = numeric_value(value.xreplace({parameter: Rational(round(at.real*10), 10)
                                           + I*Rational(round(at.imag*10), 10)}), 120)
    assert number is not None, (value, at)
    with working_precision(120):
        assert abs(number - expected) <= mpmath.mpf(10)**-12 * max(1, abs(expected)), (value, at, number, expected)


def test_elliptic_e_of_a_plain_modulus() -> None:
    f = sqrt(1 - t**2*x**2)/sqrt(1 - x**2)
    value = definite_integral(f, (x, 0, 1))
    # was Piecewise((elliptic_e(t**2), Abs(arg(-t**2)) < pi), (Integral(...), True)):
    # the unevaluated integral for every real t
    assert value == elliptic_e(t**2)
    for v in _T_VALUES:
        m = v*v
        expected = _quadrature(lambda u: mpmath.sqrt(1 - m*u**2)/mpmath.sqrt(1 - u**2), m)
        _agrees(value, t, v, expected)


def test_elliptic_k_and_pi_of_a_plain_modulus() -> None:
    k_form = 1/(sqrt(1 - t**2*x**2)*sqrt(1 - x**2))
    # was elliptic_k(t**2) under the same condition
    assert definite_integral(k_form, (x, 0, 1)) == elliptic_k(t**2)
    assert definite_integral(1/sqrt((1 - t**2*x**2)*(1 - x**2)), (x, 0, 1)) == elliptic_k(t**2)
    pi_form = 1/((1 - x**2/2)*sqrt(1 - t**2*x**2)*sqrt(1 - x**2))
    # was the unevaluated integral, after three minutes
    pi_value = definite_integral(pi_form, (x, 0, 1))
    assert pi_value == elliptic_pi(Rational(1, 2), t**2)
    square_form = x**2/(sqrt(1 - t**2*x**2)*sqrt(1 - x**2))
    # was the value under the condition |arg(-t**2)| < pi
    square_value = definite_integral(square_form, (x, 0, 1))
    assert isinstance(square_value, Piecewise) and not is_unevaluated(square_value)
    for v in _T_VALUES:
        m = v*v
        _agrees(elliptic_k(t**2), t, v, _quadrature(lambda u: 1/(mpmath.sqrt(1 - m*u**2)*mpmath.sqrt(1 - u**2)), m))
        _agrees(pi_value, t, v, _quadrature(
            lambda u: 1/((1 - u**2/2)*mpmath.sqrt(1 - m*u**2)*mpmath.sqrt(1 - u**2)), m))
        _agrees(square_value, t, v, _quadrature(
            lambda u: u**2/(mpmath.sqrt(1 - m*u**2)*mpmath.sqrt(1 - u**2)), m))
    # the characteristic in a parameter, placed by the assumptions
    assert definite_integral(1/((1 - n*x**2)*sqrt(1 - t**2*x**2)*sqrt(1 - x**2)), (x, 0, 1), n < 1) \
        == elliptic_pi(n, t**2)


def test_elliptic_e_of_a_linear_modulus() -> None:
    f = sqrt(1 - t*x**2)/sqrt(1 - x**2)
    # was elliptic_e(t) under Abs(arg(-t)) < pi: unevaluated for t > 0
    value = definite_integral(f, (x, 0, 1))
    assert value == elliptic_e(t)
    for v in [0.5, -3.0, 2.5, 1.0 + 1.0j, -0.4 - 2.0j]:
        expected = _quadrature(lambda u: mpmath.sqrt(1 - v*u**2)/mpmath.sqrt(1 - u**2), v)
        _agrees(value, t, v, expected)
    # sqrt((1 - x**2)*(1 - t*x**2)), a combination of K and E
    g = sqrt((1 - x**2)*(1 - t*x**2))
    found = sine_substitution(g, x, Integer(0), Integer(1))
    assert found is not None and found.condition == BooleanTrue()
    for v in [0.5, -3.0, 2.5, 1.0 + 1.0j]:
        expected = _quadrature(lambda u: mpmath.sqrt((1 - u**2)*(1 - v*u**2)), v)
        _agrees(found.value, t, v, expected)


# ---------------------------------------------------------------------------
# 3. Odd integrands over a symmetric range

a = Symbol('a')


def _truth(condition: Boolean, rule: dict[Symbol, Expr]) -> bool:
    """The value of a condition at numbers, each relation decided by its
    numerical value at 60 digits."""
    at = condition._xreplace_evaluated({s: v for s, v in rule.items()})
    assert isinstance(at, (BooleanTrue, BooleanFalse)), (condition, rule, at)
    return isinstance(at, BooleanTrue)


def _has_real_root(squares: list[mpmath.mpc], lower: float, upper: float) -> bool:
    """Whether a polynomial in ``x**2`` with the roots ``squares`` in
    ``x**2`` has a root ``x`` on ``[lower, upper]`` (to 1e-20)."""
    with working_precision(200):
        found = [sign*mpmath.sqrt(square) for square in squares for sign in (1, -1)]
        return any(abs(mpmath.im(r)) < mpmath.mpf(10)**-20 and lower - 1e-20 <= mpmath.re(r) <= upper + 1e-20
                   for r in found)


def test_odd_integrand_over_the_real_line() -> None:
    f = -2*x*sin(a)/((x**2 - 2*x*sin(a) + 1)*(x**2 + 2*x*sin(a) + 1))
    value = definite_integral(f, (x, -oo, oo))
    # was the unevaluated integral (126 s): it is 0 unless sin(a) is real
    # with |sin(a)| >= 1, where a pole lies on the real line
    assert isinstance(value, Piecewise)
    (zero, condition), (otherwise, _) = value.args[0].args, value.args[1].args
    assert zero == 0 and isinstance(otherwise, Integral)
    assert isinstance(condition, Boolean)
    samples = [Integer(0), Rational(1, 3), Rational(-7, 4), Rational(3, 2) + I/5, Rational(-1, 2) - 2*I, 2*I,
               Rational(157, 100), Rational(157, 100) + I/10, Integer(3), Rational(31, 10) + I]
    for sample in samples:
        s_value = numeric_value(sin(sample), 200)
        assert s_value is not None
        # the poles: the roots of (x**2 + 1)**2 - 4*sin(a)**2*x**2
        with working_precision(200):
            root = 2*s_value*mpmath.sqrt(s_value**2 - 1)
            squares = [2*s_value**2 - 1 + root, 2*s_value**2 - 1 - root]
        pole = _has_real_root(squares, -1e30, 1e30)
        assert _truth(condition, {a: sample}) is not pole, sample
        if not pole:
            with working_precision(120):
                s = s_value
                g: Callable[[mpmath.mpf], mpmath.mpc] = \
                    lambda u: -2*u*s/((u**2 - 2*u*s + 1)*(u**2 + 2*u*s + 1))
                # both halves converge (no principal value) and cancel
                right = mpmath.quad(g, [0, 1, mpmath.inf])
                assert mpmath.isfinite(right)
                assert abs(mpmath.quad(g, [-mpmath.inf, -1, 0]) + right) < mpmath.mpf(10)**-20
    # on the lines re(a) = pi/2 + k*pi, sin(a) is real with |sin(a)| >= 1:
    # a pole on the real line
    assert _truth(condition, {a: pi/2 + I/3}) is False
    assert _truth(condition, {a: -pi/2}) is False
    # a real a: the condition on sin(a) alone
    ar = Symbol('ar', real=True)
    real_value = definite_integral(f.xreplace({a: ar}), (x, -oo, oo))
    assert isinstance(real_value, Piecewise) and real_value.args[0].args[0] == 0
    real_condition = real_value.args[0].args[1]
    assert isinstance(real_condition, Boolean)
    assert _truth(real_condition, {ar: pi/2}) is False
    for value_ in [Integer(0), Integer(1), Rational(-3, 2), Rational(16, 10), Integer(-2)]:
        s_number = numeric_value(sin(value_), 60)
        assert s_number is not None
        with working_precision(60):
            inside = abs(s_number) < 1
        assert _truth(real_condition, {ar: value_}) is inside


def test_odd_rational_integrands_and_their_conditions() -> None:
    b = Symbol('b')
    # a degree gap of 1: the principal value 0 is not the integral
    assert odd_rational_integral(x/(x**2 + 1), x, -oo, oo) is None
    assert is_unevaluated(definite_integral(x/(x**2 + 1), (x, -oo, oo)))
    # a pole at 0
    assert odd_rational_integral(1/(x*(x**2 + 1)), x, -oo, oo) is None
    # no parameters: plainly 0
    found = odd_rational_integral(x**3/(x**6 + x**2 + 1), x, -oo, oo)
    assert found is not None and found.value == 0 and found.condition == BooleanTrue()
    # a finite range, a pole at +-sqrt(-b) inside it for -1 <= b <= 0
    found = odd_rational_integral(x**3/(x**2 + b), x, Integer(-1), Integer(1))
    assert found is not None and found.value == 0
    for sample in [Rational(-1, 2), Integer(-1), Integer(0), Rational(-3, 2), Rational(1, 2), Rational(-1, 2) + I/10,
                   I, Rational(-11, 10) + I]:
        b_value = numeric_value(sample, 60)
        assert b_value is not None
        pole = _has_real_root([-b_value], -1, 1)
        assert _truth(found.condition, {b: sample}) is not pole, sample
    # over the line: x/(x**4 + b) has the real poles +-(-b)**(1/4) for b <= 0
    found = odd_rational_integral(x/(x**4 + b), x, -oo, oo)
    assert found is not None
    for sample in [Integer(1), Integer(-1), Integer(0), I, Rational(-2, 3) + I/5]:
        b_value = numeric_value(sample, 60)
        assert b_value is not None
        with working_precision(200):
            pole = _has_real_root([mpmath.sqrt(-b_value), -mpmath.sqrt(-b_value)], -1e30, 1e30)
        assert _truth(found.condition, {b: sample}) is not pole, sample
    # an even integrand is not taken
    assert odd_rational_integral(1/(x**2 + 1), x, -oo, oo) is None
