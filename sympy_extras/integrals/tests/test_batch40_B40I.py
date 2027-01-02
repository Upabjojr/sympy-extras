"""Batch 40, task B40I: Fourier integrals with a pole on the range.

``x*sin(a*x)/(x**2 - b**2)`` over ``(0, oo)`` for real or positive ``a``,
``b`` came back unevaluated after 95-190 s: the cases of the position of
the pole and the pieces around it spent the budget on an integral which
diverges (a simple pole at ``|b|`` where the numerator ``b*sin(a*b)`` is
not zero). The values checked here are checked against mpmath
(``quadosc``, the principal values by the subtraction of the pole).
"""
from __future__ import annotations

import mpmath

from sympy_extras._timeout import clock
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, exp, log, sin, sqrt
from sympy_extras.integrals.definite import _entire_in, _pole_of_an_entire_quotient, definite_integral
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.settings import settings

x = Symbol('x')
a, b = Symbol('a', real=True), Symbol('b', real=True)
ap, bp = Symbol('a', positive=True), Symbol('b', positive=True)


def test_entire_numerators() -> None:
    assert _entire_in(x*sin(a*x) + exp(x**2)*cos(x), x)
    assert not _entire_in(sin(x)/x, x)
    assert not _entire_in(log(x + 2), x)
    assert not _entire_in(sqrt(x), x)


def test_pole_of_an_entire_quotient() -> None:
    f = x*sin(a*x)/(x**2 - b**2)
    assert _pole_of_an_entire_quotient(f, x, [b], True)
    assert _pole_of_an_entire_quotient(f, x, [-b], True)
    # the numerator vanishes at the pole for every value: regular there
    assert not _pole_of_an_entire_quotient(sin(a*(x - b))/(x - b), x, [b], True)
    # a double pole: no simple one (a signed infinity is possible)
    assert not _pole_of_an_entire_quotient(cos(x)/(x - b)**2, x, [b], True)
    assert _pole_of_an_entire_quotient(cos(x)/(x - b)**2, x, [b], False)
    # a point which is no pole, a numerator which is not entire
    assert not _pole_of_an_entire_quotient(f, x, [b + 1], True)
    assert not _pole_of_an_entire_quotient(log(x)/(x - b), x, [b], True)


def test_divergent_at_a_simple_pole_quickly() -> None:
    # real b != 0 with sin(a*b) != 0: a simple pole on (0, oo), divergent
    # (the integral converges on the curves sin(a*b) = 0 only); unevaluated,
    # now in a second rather than after 95-190 s
    for f in (x*sin(a*x)/(x**2 - b**2), x*sin(ap*x)/(x**2 - bp**2), x*sin(ap*x)/(x**2 - 4),
              x*sin(3*x)/(x**2 - bp**2), cos(ap*x)/(x**2 - bp**2), cos(a*x)/(x**2 - b**2)):
        start = clock()
        found = definite_integral(f, (x, 0, oo))
        assert is_unevaluated(found), (f, found)
        assert clock() - start < 10*settings.time_scale, f


def _principal_value(alpha: float, beta: float) -> mpmath.mpf:
    """PV of the integral of x*sin(alpha*x)/(x**2 - beta**2) over (0, oo),
    beta > 0: the pole subtracted on (0, 2*beta), where the principal value
    of 1/(x - beta) is 0, and quadosc beyond."""
    def g(t: mpmath.mpf) -> mpmath.mpf:
        return t*mpmath.sin(alpha*t)/(t + beta)
    near = mpmath.quad(lambda t: (g(t) - g(beta))/(t - beta), [0, beta, 2*beta])
    far = mpmath.quadosc(lambda t: t*mpmath.sin(alpha*t)/(t**2 - beta**2), [2*beta, mpmath.inf], omega=abs(alpha))
    return near + far


def test_principal_value_checked() -> None:
    mpmath.mp.dps = 20
    value = definite_integral(x*sin(ap*x)/(x**2 - bp**2), (x, 0, oo), principal_value=True)
    assert value == pi*cos(ap*bp)/2
    for alpha, beta in ((Rational(13, 10), Rational(7, 10)), (Integer(2), Rational(3, 2)),
                        (Rational(1, 2), Rational(5, 2))):
        closed = numeric_value(value.subs({ap: alpha, bp: beta}), 80)
        assert closed is not None
        assert abs(complex(closed) - complex(_principal_value(float(alpha), float(beta)))) < 1e-12
    # real a, b of both signs: -pi*cos(a*b)/2 for a < 0 (odd in a, even in b)
    real = definite_integral(x*sin(a*x)/(x**2 - b**2), (x, 0, oo), principal_value=True)
    for alpha, beta in ((Rational(-13, 10), Rational(7, 10)), (Rational(13, 10), Rational(-7, 10)),
                        (Integer(-2), Rational(-3, 2))):
        closed = numeric_value(real.subs({a: alpha, b: beta}), 80)
        assert closed is not None
        reference = _principal_value(float(alpha), abs(float(beta)))
        assert abs(complex(closed) - complex(reference)) < 1e-12, (alpha, beta, real)


def test_plain_parameters_checked() -> None:
    # complex b off the real line, real a: pi*exp(I*b*|a|)*sign(a)/2 above
    mpmath.mp.dps = 20
    A, B = Symbol('a'), Symbol('b')
    found = definite_integral(x*sin(A*x)/(x**2 - B**2), (x, 0, oo))
    for alpha, beta in ((1.3, 0.7 + 0.4j), (-1.3, 0.7 + 0.4j), (2.0, 0.3j), (0.7, -1 - 0.5j)):
        reference = mpmath.quadosc(lambda t: t*mpmath.sin(alpha*t)/(t**2 - beta**2), [0, mpmath.inf],
                                   omega=abs(alpha))
        point: dict[Expr, Expr] = {A: _exact(alpha), B: _exact(beta.real) + _exact(beta.imag)*I}
        closed = numeric_value(found.subs(point), 80)
        assert closed is not None and abs(complex(closed) - complex(reference)) < 1e-10, (alpha, beta, found)


def _exact(value: float) -> Expr:
    return Rational(round(value*10), 10)


def test_heurisch_after_a_proved_verdict() -> None:
    # Cherry's algorithm proves that erf(x)*erf(2*x)*erf(3*x) has no
    # antiderivative in elementary functions and error functions; the
    # components of heurisch are all such functions, so every candidate
    # would be one: the method stops before its linear systems (72 s)
    from sympy_extras.functions import erf
    from sympy_extras.functions.special.error_functions import Ei, Si
    from sympy_extras.integrals.heurisch import heurisch_cases
    from sympy_extras.integrals.indefinite import _NOT_ERF_ELEMENTARY, _error_functions
    f = erf(x)*erf(2*x)*erf(3*x)
    assert _error_functions(f, x, None) is None
    assert (f, x) in _NOT_ERF_ELEMENTARY
    start = clock()
    assert heurisch_cases(f, x, True) is None
    assert clock() - start < settings.time_scale
    # not where a component is outside the class: Ei and Si are candidates
    for g, found in ((exp(x)/x, Ei(x)), (sin(x)/x, Si(x))):
        assert _error_functions(g, x, None) is None and (g, x) in _NOT_ERF_ELEMENTARY
        assert heurisch_cases(g, x, True) == found
