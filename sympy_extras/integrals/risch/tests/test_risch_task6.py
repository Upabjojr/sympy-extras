"""Radicals inside a transcendental tower (:mod:`..algebraic`): every
integrand here made ``risch_integrate`` raise ``NotImplementedError``
("Couldn't find an elementary transcendental extension") before. Each
antiderivative is checked by differentiation, evaluated with mpmath at real,
negative and complex points, among them points off the strip
``|Im x| < pi`` (where ``log(exp(x)) != x``) and with ``|Re x| > pi/2``
(where ``atan(tan(x)) != x``); each nonelementary verdict cites the theorem
it rests on."""
from __future__ import annotations

from typing import Final

from pytest import raises

from sympy_extras.core import I, Integer, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import atan, exp, log, sin, sqrt, tan
from sympy_extras.functions.elementary.trigonometric import Tan
from sympy_extras.integrals.risch.algebraic import _parametrise, integrate_algebraic, radicands
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate
from sympy_extras.integrals.risch.tower import RationalFunction

x, a, u, T = Symbol('x'), Symbol('a'), Symbol('u'), Symbol('T')

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(-13, 10), Rational(23, 10),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I,
                              Rational(1, 2) + 4*I, Rational(-1, 3) - 5*I, Rational(5, 2) + I/3,
                              -4 + I/5]


def _value(e: Expr, point: Expr) -> complex:
    found = numeric_value(e.subs(x, point), 100)
    assert found is not None, (e, point)
    return complex(found)


def _is_antiderivative(F: Expr, f: Expr, points: list[Expr] = _POINTS) -> bool:
    """``F' == f`` at the points (the derivative symbolic, the values by
    mpmath at 100 bits)."""
    d = diff(F, x) - f
    for p in points:
        if abs(_value(d, p)) > 1e-15*(1 + abs(_value(f, p))):
            return False
    return True


def _check(f: Expr) -> Expr:
    """The elementary antiderivative of ``f``, checked."""
    F = risch_integrate(f, x)
    assert not F.has(NonElementaryIntegral), (f, F)
    assert _is_antiderivative(F, f), (f, F)
    return F


def _nonelementary(f: Expr) -> None:
    """``f`` proved nonelementary, the elementary part checked."""
    A, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral), (f, A, rest)
    if A != 0:
        assert _is_antiderivative(A, f - rest.function), (f, A, rest)


def test_roots_of_exponentials() -> None:
    # sqrt(exp(x) + 1) is algebraic over QQ(x, exp(x)): u = sqrt(exp(x) + 1)
    # makes the integrand 2*u**2
    assert _check(exp(x)*sqrt(exp(x) + 1)) == 2*(exp(x) + 1)**Rational(3, 2)/3
    _check(1/sqrt(exp(x) + 1))
    _check(exp(-x)*sqrt(1 + exp(x)))
    # x itself is the primitive log(u**2 - 1) over QQ(u): written c*x, not
    # log(exp(x)), so the answer holds at x = 1/2 + 4*I too
    _check(x*exp(x)*sqrt(exp(x) + 1))
    _check(x*exp(x)/sqrt(exp(x) + 1))
    _check(diff(x**2*sqrt(exp(x) + 1), x))
    _check(diff(log(x)*sqrt(exp(x) + 1), x))
    _check(diff(exp(x**2)*sqrt(exp(x) - 1), x))
    # the exponentials as integer powers of exp(x/2)
    _check(exp(x/2)*sqrt(exp(x) + 1))
    # powers of a positive number are exponentials
    F = _check(2**x*sqrt(2**x + 1))
    assert F.has(2**x)


def test_roots_of_x() -> None:
    assert _check(log(x)/sqrt(x)) == 2*sqrt(x)*log(x) - 4*sqrt(x)
    _check(exp(sqrt(x)))
    _check(x*exp(sqrt(x))/sqrt(x))
    _check(sqrt(x)*log(x + 1))
    _check(x**Rational(1, 3)*exp(x**Rational(1, 3)))
    _check((x + 1)**Rational(2, 3)*log(x + 1))
    _check(diff(x**2*(1 + x)**Rational(1, 3)*exp(x), x))
    _check(diff(sqrt(x)*exp(sqrt(x) + x), x))
    _check(diff(atan(sqrt(x)), x))
    _check(diff(sqrt(x)*atan(x), x))
    # a Moebius radicand
    _check(diff(sqrt((x + 1)/(x - 1))*exp(x), x))


def test_roots_of_logarithms_and_arc_tangents() -> None:
    # u = sqrt(log(x)): x = exp(u**2), exactly
    assert _check(sqrt(log(x))/x) == 2*log(x)**Rational(3, 2)/3
    _check(1/(x*sqrt(1 + log(x))))
    _check(log(x)**Rational(1, 3)/x)
    _check(diff(exp(x)*sqrt(log(x)), x))
    _check(sqrt(atan(x))/(1 + x**2))
    # tan(atan(x)) is written x (the core does not evaluate it)
    F = _check(diff(x*atan(x)**Rational(3, 2), x))
    assert not F.has(Tan)


def test_roots_of_tangents() -> None:
    # u = sqrt(tan(x)), x = atan(u**2) up to a multiple of pi: the classical
    # integral, rational in u
    _check(sqrt(tan(x)))
    _check(sqrt(tan(x))*(1 + tan(x)**2))
    # x itself through the stand-in atan(u**2), written x: right at
    # x = 5/2 + I/3, where atan(tan(x)) == x - pi
    F = _check(diff(x*tan(x)**Rational(3, 2), x))
    assert F.has(x*tan(x)**Rational(3, 2))


def test_euler_substitutions() -> None:
    # square roots of quadratics: u = y + theta, (y - 1)/theta, y/(theta - r)
    _check(diff(x*sqrt(exp(2*x) + 1), x))
    _check(exp(x)*sqrt(1 - exp(2*x)))
    _check(1/(x*sqrt(log(x)**2 + 1)))
    _check(exp(x)*sqrt(exp(2*x) + exp(x) + 1))
    _check(diff(sqrt(x**2 - 1)*log(x), x))


def test_several_and_nested_roots() -> None:
    # the innermost radicand first: x, then sqrt(x) + 1 as u + 1
    _check(sqrt(1 + sqrt(x)))
    _check(diff(log(1 + sqrt(x)), x))
    _check(sqrt(x)*sqrt(x + 1))
    _check(sqrt(exp(x))*sqrt(exp(x) + 1))


def test_algebraic_integrands() -> None:
    # Trager's algorithm for the algebraic ones, in x or in theta = exp(x)
    assert _check(x/sqrt(x**4 + 1)) == log(x**2 + sqrt(x**4 + 1))/2
    _check(1/(x*sqrt(x**2 + 1)))
    _check(sqrt(1 - x**2))
    # an elliptic integral: a differential of the first kind (no residue,
    # no pole), not elementary by Liouville's theorem (Trager, ch. 4)
    _nonelementary(1/sqrt(x**3 + 1))
    _nonelementary(sqrt(x**3 + 1))
    # in theta = exp(x): sqrt(theta**3 + 1) d theta
    _nonelementary(exp(x)*sqrt(exp(3*x) + 1))


def test_nonelementary() -> None:
    # 2*Integral(exp(u**2), u): the Risch differential equation y' + 2*u*y
    # == 2 has no rational solution (Liouville; Bronstein, theorem 5.9.1)
    _nonelementary(exp(x)/sqrt(x))
    _nonelementary(sqrt(x)*exp(x/2))
    _nonelementary(x**Rational(3, 2)*exp(x))
    # Fresnel's integrals: 2*u**2*sin(u**2) and 2*u**2*exp(I*u**2)
    _nonelementary(sqrt(x)*sin(x))
    _nonelementary(sqrt(x)*exp(I*x))
    # u = sqrt(1 + exp(x)): 2*u**2*t/(u**2 - 1) with the primitive t =
    # log(u**2 - 1); the integral of 2*u**2/(u**2 - 1) is not a constant
    # multiple of t plus a rational function (Bronstein, theorem 5.8.1),
    # a dilogarithm
    _nonelementary(x*sqrt(1 + exp(x)))
    # u = sqrt(log(x)), x = exp(u**2): 2*u**2*exp(u**2), the error function
    _nonelementary(sqrt(log(x)))
    # the elementary part and the nonelementary rest, checked together
    _nonelementary(sqrt(atan(x)))
    _nonelementary(x**2*exp(2*x)/sqrt(exp(x) - 1))
    _nonelementary(x*sqrt(tan(x)))
    # the integral of asinh(x)/x is a dilogarithm
    _nonelementary(sqrt(1 + x**2)*log(x))
    _nonelementary(x*exp(x)*sqrt(exp(2*x) - 1))


def test_parameters() -> None:
    # generic answers, as for the transcendental towers
    F = risch_integrate(exp(a*x)*sqrt(exp(a*x) + 1), x)
    assert F == 2*(exp(a*x) + 1)**Rational(3, 2)/(3*a)
    f = sqrt(a*x + 3)*log(x)
    F = risch_integrate(f, x)
    assert _is_antiderivative(F.subs(a, 2), f.subs(a, 2))
    assert _is_antiderivative(F.subs(a, Rational(-1, 3) + I), f.subs(a, Rational(-1, 3) + I))


def test_not_handled() -> None:
    # several radicands which are not rational in one generator are
    # decided since integration round 32 when the radicals are independent
    # (mixed_exponential.py, test_round32_RTE.py: sqrt(x + exp(x))*sqrt(x +
    # log(x)) and sqrt(x)*sqrt(exp(x) + 1)*sqrt(x + log(x)) are proved
    # nonelementary); dependent radicals are not: NotImplementedError as
    # before (about the integrand itself, not a transformed one); the
    # polynomials in log(x) over a curve, log(x)/sqrt(x**3 + 1), are decided
    # since the round of 2026-12-29 (algebraic_primitive.py,
    # test_round29_A2.py); tan(atan(x)/2), which is x/(1 + sqrt(1 + x**2)),
    # is integrated since round 30 (algebraic_exponential.py,
    # test_round30_E1.py)
    assert isinstance(risch_integrate(sqrt(x + exp(x))*sqrt(x + log(x)), x), NonElementaryIntegral)
    assert isinstance(risch_integrate(sqrt(x)*sqrt(exp(x) + 1)*sqrt(x + log(x)), x), NonElementaryIntegral)
    with raises(NotImplementedError) as e:
        # sqrt(x + exp(x))*sqrt(x**3 + x**2*exp(x)) is +-x*(x + exp(x)):
        # every change of variable leaves dependent roots
        risch_integrate(sqrt(x)*sqrt(exp(x) + x)*sqrt(x**2*exp(x) + x**3), x)
    assert 'sqrt(x)*sqrt(x + exp(x))*sqrt(x**3 + x**2*exp(x))' in str(e.value)
    # no roots: not this module's
    assert integrate_algebraic(exp(x), x) is None


def test_radicands() -> None:
    assert radicands(sqrt(1 + sqrt(x))*exp(x), x) == [x, sqrt(x) + 1]
    assert radicands(sqrt(2)*exp(x), x) == []


def _is_zero(e: Expr) -> bool:
    return RationalFunction.from_expr(e).is_zero


def test_parametrisations() -> None:
    # y**N == R(s(u)) identically for the root r(u) of each parametrisation
    for R, N in [((2*T + 1)/(T - 3), 3), (T + 1, 2), (1/(T + 2), 5)]:
        p = _parametrise(R, T, N, u)
        assert p is not None and p.euler == 'moebius'
        assert _is_zero(p.r**N - R.subs(T, p.s))
    for R, kind in [(T**2 + 1, 'leading'), (1 - T**2, 'constant'), (2*T**2 - 5*T + 2, 'root'),
                    (4*T**2 + T + 7, 'leading')]:
        p = _parametrise(R, T, 2, u)
        assert p is not None and p.euler == kind, R
        assert _is_zero(p.r**2 - R.subs(T, p.s))
    # a repeated root (a reducible curve), no rational point, a cubic
    for R in [T**2, -T**2 - 1, 2*T**2 + 3, T**3 + 1]:
        assert _parametrise(R, T, 2, u) is None
    assert _parametrise(T**2 + 1, T, 3, u) is None
    assert _parametrise(Integer(2), T, 2, u) is None


def test_sympy_face() -> None:
    from sympy import exp as sexp, log as slog, sqrt as ssqrt, symbols as ssymbols
    from sympy_extras.integrals.risch.risch_sympy import is_nonelementary, risch_antiderivative
    sx = ssymbols('x')
    F = risch_antiderivative(ssqrt(sx)*slog(sx), sx)
    assert F is not None and (F.diff(sx) - ssqrt(sx)*slog(sx)).simplify() == 0
    assert is_nonelementary(sexp(sx)/ssqrt(sx), sx) is True


_NATIVE: Final[str] = r'''
import sys
from sympy_extras.core import symbols
from sympy_extras.functions import exp, sqrt, tan
from sympy_extras.integrals.risch.risch import risch_integrate, NonElementaryIntegral
x = symbols('x')
assert str(risch_integrate(exp(x)*sqrt(exp(x) + 1), x)) == '2*(exp(x) + 1)**(3/2)/3'
assert risch_integrate(x*exp(x)*sqrt(exp(x) + 1), x).has(x)      # the stand-in of x
assert risch_integrate(sqrt(tan(x)), x).has(x)
assert isinstance(risch_integrate(exp(x)/sqrt(x), x), NonElementaryIntegral)
assert isinstance(risch_integrate(1/sqrt(x**3 + 1), x), NonElementaryIntegral)   # Trager
print('SYMPY' if 'sympy' in sys.modules else 'FREE')
'''


def test_native_radicals_do_not_load_sympy() -> None:
    """The changes of variable, the stand-in towers and Trager's algorithm
    behind ``risch_integrate`` load no SymPy."""
    import subprocess
    import sys
    out = subprocess.run([sys.executable, '-c', _NATIVE], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == 'FREE', out.stdout
