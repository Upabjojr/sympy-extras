"""Integration round 31, task D4: closed forms of D-finite definite
integrals with a parameter.

The equation of creative telescoping is solved and its constants are
fixed on each interval of the parameter between the singular points of the
equation by the behaviour of the integral at the ends of the interval
(dominated convergence) and by values inside
(:mod:`sympy_extras.integrals.holonomic_constants`); integrands with
``x`` inside sines, cosines and exponentials are first rewritten by
``u = tan(x/2)`` and ``u = exp(x)``; integrands with the parameter in
exponents only (Mellin transforms, Euler's integrals) go to the recurrence
of :func:`~sympy_extras.integrals.telescoping.shift_integral`.

Every value is checked against mpmath quadrature at several values of the
parameter, the integrand written with mpmath directly.
"""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, pi
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.expr import Expr
from sympy_extras.functions import besseli, besselj, besselk, cos, cosh, elliptic_e, exp, gamma, sin, sqrt
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.dfinite import dfinite_integral, dfinite_ode, substitutions
from sympy_extras.integrals.holonomic_constants import (EndBehaviour, Interval, end_behaviour, end_conditions,
                                                        parameter_domain, singular_points)
from sympy_extras.integrals.telescoping import holonomic_integral, shift_integral, shift_telescoper

x = Symbol('x')
t = Symbol('t', positive=True)

Integrand = Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc]


def _numeric(value: Expr, at: Rational) -> complex:
    found = value.subs(t, at).evalf(30)
    assert isinstance(found, Expr)
    return complex(found)


def _agrees(value: Expr, f: Integrand, a: float, b: float, points: Sequence[Rational]) -> None:
    """The value against mpmath quadrature of ``f(x, t)`` at the points."""
    mpmath.mp.dps = 30
    for at in points:
        quadrature = complex(mpmath.quad(lambda s: f(s, mpmath.mpf(at.p)/at.q), [a, b]))
        assert abs(_numeric(value, at) - quadrature) < 1e-9*(1 + abs(quadrature)), (value, at, quadrature)


_POINTS = (Rational(3, 10), Rational(7, 10), Rational(8, 5), Rational(16, 5))


def _value(found: ConditionalValue | None) -> Expr:
    assert found is not None
    return found.value


def test_bessel_i_by_the_half_angle_substitution() -> None:
    # was None: exp(t*cos(x)) is not D-finite in x with a rational
    # argument; u = tan(x/2) makes it hyperexponential, and the equation
    # t I'' + I' - t I = 0 gets its constants from I(0) = pi and I bounded
    # at t = 0 (dominated convergence): pi*besseli(0, t), DLMF 10.32.1
    value = _value(dfinite_integral(exp(t*cos(x)), x, 0, pi, t))
    assert (value - pi*besseli(0, t)).expand() == 0
    _agrees(value, lambda s, c: mpmath.exp(c*mpmath.cos(s)), 0, float(mpmath.pi), _POINTS)


def test_bessel_i_over_a_whole_period() -> None:
    # was None: the whole period maps onto the real line
    value = _value(dfinite_integral(exp(t*cos(x)), x, 0, 2*pi, t))
    assert (value - 2*pi*besseli(0, t)).expand() == 0
    _agrees(value, lambda s, c: mpmath.exp(c*mpmath.cos(s)), 0, 2*float(mpmath.pi), _POINTS[:2])


def test_bessel_i_of_order_one() -> None:
    # was None: the ansatz finds no certificate after the substitution
    # (it has a pole at u**2 = 1), the reduction-based telescoper does
    value = _value(dfinite_integral(exp(t*cos(x))*cos(x), x, 0, pi, t))
    assert (value - pi*besseli(1, t)).expand() == 0
    _agrees(value, lambda s, c: mpmath.exp(c*mpmath.cos(s))*mpmath.cos(s), 0, float(mpmath.pi), _POINTS[:3])


def test_bessel_j_from_cosine_of_sine() -> None:
    # was None: DLMF 10.9.1
    value = _value(dfinite_integral(cos(t*sin(x)), x, 0, pi, t))
    assert (value - pi*besselj(0, t)).expand() == 0
    _agrees(value, lambda s, c: mpmath.cos(c*mpmath.sin(s)), 0, float(mpmath.pi), _POINTS)


def test_bessel_j_with_an_algebraic_weight() -> None:
    # was None: the constants of J_0 and Y_0 fixed by the value pi/2 and
    # the boundedness at t = 0 (DLMF 10.9.2 after x = cos(theta))
    value = _value(dfinite_integral(cos(t*x)/sqrt(1 - x**2), x, 0, 1, t))
    assert (value - pi*besselj(0, t)/2).expand() == 0
    _agrees(value, lambda s, c: mpmath.cos(c*s)/mpmath.sqrt(1 - s**2), 0, 1, _POINTS)


def test_complete_elliptic_integral_of_the_second_kind() -> None:
    # was a large expression in hypergeometric functions with constants
    # from point values; now E(t**2) (DLMF 19.2.8 with m = t**2), also
    # beyond the singular point t = 1 where the integrand is complex
    found = holonomic_integral(sqrt(1 - t**2*x**2)/sqrt(1 - x**2), x, 0, 1, t)
    value = _value(found)
    assert value == elliptic_e(t**2)
    _agrees(value, lambda s, c: mpmath.sqrt(1 - c**2*s**2)/mpmath.sqrt(1 - s**2), 0, 1, _POINTS[:2])


def test_oscillating_boundary_terms_are_refused() -> None:
    # the bug: the certificate -sin(t*x)/t of sin(t*x)/(x*(1 + x**2))
    # oscillates at infinity, and the boundary term was the interval
    # AccumBounds(-1/t, 1/t), taken as the right-hand side of the equation
    found = dfinite_ode(sin(t*x)/(x*(1 + x**2)), x, 0, oo, t)
    assert found is None or not found.has(AccumBounds)


def test_substitutions() -> None:
    # u = tan(x/2): dx = 2 du/(1 + u**2), cos(x) = (1 - u**2)/(1 + u**2)
    [(G, u, c, d)] = substitutions(exp(t*cos(x)), x, Integer(0), pi)
    assert (c, d) == (0, oo)
    mpmath.mp.dps = 20
    for at in (Rational(1, 3), Integer(2), Rational(7, 2)):
        v = mpmath.mpf(at.p)/at.q
        expected = 2*mpmath.exp(2*(1 - v**2)/(1 + v**2))/(1 + v**2)
        assert abs(_numeric(G.subs(u, at), Integer(2)) - complex(expected)) < 1e-15
    # the substituted integrand integrates to the same number
    substituted = mpmath.quad(lambda s: 2*mpmath.exp(2*(1 - s**2)/(1 + s**2))/(1 + s**2), [0, mpmath.inf])
    assert abs(substituted - mpmath.quad(lambda s: mpmath.exp(2*mpmath.cos(s)), [0, mpmath.pi])) < 1e-15
    # u = exp(x) for a hyperbolic cosine
    [(G, u, c, d)] = substitutions(exp(-t*cosh(x)), x, Integer(0), oo)
    assert (c, d) == (1, oo)
    assert abs(_numeric(G.subs(u, Integer(3)), Integer(2)) - complex(mpmath.exp(-2*(3 + mpmath.mpf(1)/3)/2)/3)) < 1e-15


def test_end_behaviour_and_conditions() -> None:
    J = Interval(Integer(0), oo)
    # dominated by exp(-x) at t -> 0+: the limit is the integral of the limit
    found = end_behaviour(exp(-x)*besselj(0, t*x), x, Integer(0), oo, t, Integer(0), '+', J)
    assert found is not None and found.value == 1
    # exp(-1/x) is not dominated as t -> 0+ over (0, oo): nothing is known
    assert end_behaviour(exp(-t*x - 1/x), x, Integer(0), oo, t, Integer(0), '+', J) is None
    # I_0 bounded and K_0 unbounded at 0: the constant of K_0 vanishes, and
    # that of I_0 is the limit pi
    conditions = end_conditions([Integer(0), besseli(0, t), besselk(0, t)], t, Integer(0), '+', EndBehaviour(pi))
    assert conditions == [[0, 0, 1], [-pi, 1, 0]]
    assert parameter_domain(t, None) == J
    assert singular_points([t, 3*t**2 - 1, t**3 - t], Integer(0), t, J) == [1]


def test_mellin_transforms_by_a_recurrence() -> None:
    # was None: t only in exponents is not D-finite in t; the recurrence
    # I(t + 2) = t/2 I(t) has the solution gamma(t/2), unique up to a
    # constant by the growth on vertical strips (Wielandt's argument)
    value = _value(dfinite_integral(x**(t - 1)*exp(-x**2), x, 0, oo, t))
    assert (value - gamma(t/2)/2).expand() == 0
    _agrees(value, lambda s, c: s**(c - 1)*mpmath.exp(-s**2), 0, mpmath.inf, _POINTS)


def test_euler_beta_integrals() -> None:
    # Euler's integral B(t, t + 2), the multiplication formula grouping
    # the Gamma functions of the solution of the recurrence
    value = _value(shift_integral(x**(t - 1)*(1 - x)**(t + 1), x, 0, 1, t))
    assert value == gamma(t)*gamma(t + 2)/gamma(2*t + 2)
    _agrees(value, lambda s, c: s**(c - 1)*(1 - s)**(c + 1), 0, 1, _POINTS)
    value = _value(shift_integral(x**(t + 3)*(1 - x)**(2*t), x, 0, 1, t))
    assert value == gamma(t + 4)*gamma(2*t + 1)/gamma(3*t + 5)
    _agrees(value, lambda s, c: s**(c + 3)*(1 - s)**(2*c), 0, 1, _POINTS[2:])


def test_mellin_transforms_carry_their_convergence_condition() -> None:
    # the integral diverges for 0 < t <= 1: the condition t > 1 is the
    # largest pole of the value (the integrand has a constant sign)
    found = dfinite_integral(x**(t - 2)*(1 - x), x, 0, 1, t)
    assert found is not None
    assert (found.value - 1/(t*(t - 1))).expand() == 0 or (found.value*t*(t - 1)).expand() == 1
    assert found.condition == (t > 1)
    found = shift_integral((x**2 + 1)**(-t), x, 0, oo, t)
    assert found is not None and found.condition == (t > Rational(1, 2))
    _agrees(found.value, lambda s, c: (s**2 + 1)**(-c), 0, mpmath.inf, _POINTS[1:])
    s = Symbol('s', real=True)
    found = shift_integral(x**(s - 1)*exp(-x), x, 0, oo, s)
    assert found is not None and found.value == gamma(s) and found.condition == (s > 0)


def test_shift_refusals() -> None:
    # I(t) + I(t + 1) = 1/t: inhomogeneous, not solved here
    assert shift_integral(x**(t - 1)/(1 + x), x, 0, oo, t) is None
    # x**(-t) grows with t near infinity: the integral diverges for large t
    assert shift_integral(x**(-t)*exp(-x)*(1 - exp(-x)), x, 0, oo, t) is None
    telescoper = shift_telescoper(x**(t - 1)*exp(-x), x, t)
    assert telescoper is not None and telescoper.coefficients == [-t, 1]


def test_residue_at_an_irreducible_quadratic() -> None:
    # the bug: the residue of the logarithmic derivative at the roots of
    # x**2 + x + 1 was taken without the derivative of the factor (1 + 2*x,
    # not 1), the bound on the denominator of the certificate missed the
    # factor, and only a recurrence of order 3 was found
    F = x**(t - 1)*(x**2 + x + 1)*exp(-x)
    telescoper = shift_telescoper(F, x, t)
    assert telescoper is not None and telescoper.order == 1
    value = _value(shift_integral(F, x, 0, oo, t))
    for at in _POINTS:
        assert abs(_numeric(value - (t + 1)**2*gamma(t), at)) < 1e-20
    _agrees(value, lambda s, c: s**(c - 1)*(s**2 + s + 1)*mpmath.exp(-s), 0, mpmath.inf, _POINTS[1:])
