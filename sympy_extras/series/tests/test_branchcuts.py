"""Limits of special functions on their branch cuts and at their poles,
against the values of the functions near the point."""
from __future__ import annotations

import mpmath

from sympy_extras.core import EulerGamma, Expr, I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import (Ei, LambertW, airybi, arg, asin, atan, besselk, catalan, conjugate, cos,
                                    dirichlet_eta, elliptic_e, elliptic_k, elliptic_pi, erf, erfc, exp, expint,
                                    frac, gamma, harmonic, hyper, legendre, li, log, loggamma, lowergamma, lucas,
                                    polygamma, polylog, sign, sin, subfactorial, tan, tanh, uppergamma, zeta)

x = Symbol('x')
half, third = Rational(1, 2), Rational(1, 3)


def _value(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, 200)
    assert value is not None, e
    return mpmath.mpc(value)


def _check(e: Expr, direction: str = '+') -> None:
    """The limit at 0 exists and the function is near it, and nearer closer to 0."""
    found = limit(e, x, 0, direction)
    assert not found.has(Limit), e
    target = _value(found)
    side = 1 if direction == '+' else -1
    errors = [abs(_value(e.subs(x, Rational(side, 10**digits))) - target) for digits in (6, 12)]
    assert errors[1] < 1e-7 and errors[1] <= errors[0], (e, found, errors)


def test_the_side_of_the_cut() -> None:
    # the limit was the value on the cut, from one of its sides only: limit(expint(1, -1 - I*x), x, 0) was
    # -Shi(1) - Chi(-1) = -1.90 - 3.14*I, the function tends to -1.90 + 3.14*I
    for f in (lambda z: expint(1, z), lambda z: expint(Rational(4, 3), z), lambda z: uppergamma(third, z),
              lambda z: lowergamma(third, z), lambda z: besselk(0, z), loggamma, Ei, arg, LambertW):
        for e in (f(-1 - half - I*x), f(-1 - half + I*x)):
            for direction in '+-':
                _check(e, direction)
    for f in (elliptic_k, elliptic_e, lambda z: polylog(2, z), lambda z: polylog(half, z),
              lambda z: hyper((1, half, third), (3, Rational(4, 3)), z), lambda z: hyper((1, half), (3,), z)):
        for e in (f(2 + I*x), f(2 - I*x)):
            for direction in '+-':
                _check(e, direction)
    _check(expint(2, -2 + I*x))  # (the rewriting by Ei was another branch)
    # inside a product and a sum, by Gruntz's algorithm
    _check(x**x*expint(1, -1 - I*x) + elliptic_k(2 + I*x)*exp(-x))
    _check(loggamma(-half - I*x)**2)
    _check(li(half + I*x))
    assert limit(elliptic_k(2 + I*x), x, 0) == conjugate(elliptic_k(2))
    # the next term of the function is needed: not the one of the other side
    assert isinstance(limit((elliptic_k(2 + I*x) - elliptic_k(2 - I*x))/x - 1/x, x, 0), Limit)


def test_conjugates_on_the_cut() -> None:
    # conjugate(loggamma(-1/2)) was loggamma(-1/2), whose imaginary part is -pi (SymPy 1.14 too)
    for e in (loggamma(-half), uppergamma(third, -half), lowergamma(third, -half), elliptic_pi(Rational(5, 2), half),
              legendre(half, -Rational(3, 2))):
        assert abs(_value(conjugate(e)) - mpmath.conj(_value(e))) < 1e-40, e
        assert abs(_value(e).imag) > 0.1
    z = Symbol('z')
    assert conjugate(loggamma(z)).subs(z, -half) == conjugate(loggamma(-half))
    assert conjugate(loggamma(half + I)) == loggamma(half - I)
    assert conjugate(legendre(2, z)) == legendre(2, conjugate(z))


def test_loggamma_at_negative_arguments() -> None:
    # log(gamma(z)) was taken for loggamma(z), another branch where z < 0: log(2*sqrt(pi)) + I*pi here,
    # and I*pi for the second one
    for e in (loggamma(x - half), x**x*loggamma(x - Rational(3, 2)), loggamma(-x) - loggamma(x),
              loggamma(x) - loggamma(x - 1), log(x) + loggamma(x - 1), loggamma(x - 2) - loggamma(2*x - 3)):
        _check(e)
    assert limit(loggamma(-x) - loggamma(x), x, 0) == -I*pi
    assert limit(log(x) + loggamma(x), x, 0) == 0


def test_poles_of_polygamma() -> None:
    # the value zoo was taken at the poles: gamma(2*x - 1)/digamma(-x - 2) had the limit 0 and
    # polygamma(1, 3*x/2 - 1) - 2/x - log(x) the limit -oo; the others stayed unevaluated
    for e in (gamma(2*x - 1)/polygamma(0, -x - 2), polygamma(0, x) + 1/x, x**2*polygamma(1, x),
              (3*x)**3*polygamma(2, 3*x - 3), polygamma(1, 2*x - 2)/polygamma(1, x - 1),
              polygamma(1, x - 2) - 1/x**2, polygamma(0, x)/gamma(x), x**x*(polygamma(0, 2*x) + 1/(2*x))):
        _check(e)
    assert limit(polygamma(1, 3*x/2 - 1) - 2/x - log(x), x, 0) == oo
    assert limit(polygamma(0, x), x, -1, '+') == -oo and limit(polygamma(0, x), x, -1, '-') == oo
    assert limit(polygamma(0, x) + 1/x, x, 0, '-') == -EulerGamma


def test_no_direction_is_the_positive_one() -> None:
    # by Gruntz's algorithm, whose variable w goes to 0+ and which names no direction: -EulerGamma - I*pi (the
    # logarithm of -w in Ei(-w)), 0 and 1 were the limits
    assert limit(log(x) + expint(1, x), x, 0) == -EulerGamma
    assert limit(log(x - 2) + expint(1, x - 2), x, 2, '+') == -EulerGamma
    assert limit(log(x) - li(1 - x), x, 0) == -EulerGamma
    assert limit(frac(2 - x) + exp(-1/x), x, 0) == limit(frac(2 - exp(-1/x)), x, 0) == 1
    assert limit(sign(exp(-2/x) - exp(-1/x)) + exp(-1/x), x, 0) == Integer(-1)


def test_powers_and_logarithms_inside_a_function() -> None:
    # the argument was substituted with its value on the cut: limit(sin(sqrt(-1 - I*x)), x, 0) was I*sinh(1), the
    # function tends to -I*sinh(1) (SymPy 1.14 has the same error)
    root, logarithm = sqrt(-1 - I*x), log(-1 - I*x)
    for f in (sin, cos, tan, exp, tanh, asin, erf, erfc, gamma, loggamma, Ei, lambda u: besselk(0, u),
              lambda u: hyper((1, 1), (2,), u), lambda u: polylog(2, u), lambda u: 2**u):
        for u in (root, logarithm, root + x/3):
            _check(f(u))
    _check(x**x*sin(root) + exp(-1/x))
    for e in (sin(sqrt(-1 + I*x)), cos(asin(2 + I*x)/3), cos(asin(2 - I*x)/3), exp(atan(2*I + x)/3), exp(atan(2*I - x)/3),
              log(logarithm), sin(log(x - 1 - I*x**2)), sin((-2 - I*x)**third)/(1 + x)):
        for direction in '+-':
            _check(e, direction)
    a = Symbol('a', positive=True)
    found = limit(sin(sqrt(-a - I*x)), x, 0)
    assert abs(_value(found.subs(a, 2)) - _value(sin(sqrt(-2 - I*Rational(1, 10**30))))) < 1e-25


def test_functions_without_an_expansion_at_infinity() -> None:
    # 0, 0, 0, 0, -oo and oo: the function taken for a constant (SymPy 1.14 has the same limits)
    x = Symbol('x')
    for e in (subfactorial(1/x)*exp(-1/x), x*lucas(-1/x), x*zeta(-1/x), exp(-1/x)*zeta(-1/x),
              lucas(-1/x) - 1/x, dirichlet_eta(-1/x) + 1/x):
        assert isinstance(limit(e, x, 0), Limit), e
    # E1(-t) = -Ei(t) - I*pi on the cut (DLMF 6.2.4, mpmath.e1(-30) = -3.7e11 - I*pi): the real part dominates, so
    # the three limits are -oo since the series round (SymPy 1.14: 0, 0 and oo)
    for e in (expint(1, -1/x), x*expint(1, -1/x), expint(1, -1/x) + 1/x):
        assert limit(e, x, 0) == -oo, e
    # (SymPy: oo; erfc(I*y) ~ -I*exp(y**2)/(sqrt(pi)*y) along the imaginary axis, DLMF 7.12.1, limits round LA)
    assert limit(erfc(sqrt(-1/x)) + 1/x, x, 0) == -oo*I
    # airybi(t) grows like exp(2*t**(3/2)/3)/(sqrt(pi)*t**(1/4)) (sympy/sympy#10804)
    assert limit(exp(-1/x)*airybi(1/x), x, 0) == oo
    # 0 and -oo: catalan(n) is equivalent to 4**n/(sqrt(pi)*n**(3/2))
    for e in (catalan(1/x)*exp(-1/x), catalan(1/x) - 1/x):
        assert limit(e, x, 0) == oo, e
    # lucas'(0), without a value, is 0: oo*sign(lucas'(0)); the limit is lucas''(0)/2
    assert isinstance(limit((lucas(sin(x)) - 2)/x**2, x, 0), Limit)
    for e, value in ((x*zeta(1/x), 0), (zeta(1/x), 1), (x*harmonic(1/x), 0), (x*elliptic_k(1/x), 0)):
        assert limit(e, x, 0) == value, e


def test_incomplete_gamma_functions_are_not_compared() -> None:
    # the comparison with values raised a RecursionError of mpmath, after a minute, for lowergamma(n + 1, -1)
    from sympy_extras.series.branchcuts import contradicted
    n = Symbol('n', integer=True, positive=True)
    assert not contradicted(lowergamma(n + 1, -1)/gamma(n + 1), Integer(0), n, oo, '-')
