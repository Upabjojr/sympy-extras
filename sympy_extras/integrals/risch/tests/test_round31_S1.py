"""Regression tests of the integration round of 2026-12-30, task S1: the
antiderivatives in terms of elementary functions and error functions
(``erf``, ``erfi``, the Fresnel integrals) of the integrands of the Risch
algorithm, and the proofs that there is none (Cherry's algorithm through the
extension of Liouville's theorem of Singer, Saunders and Caviness), module
``sympy_extras/integrals/risch/error_functions.py``.  Before, the Risch
algorithm left these integrals unevaluated (``NonElementaryIntegral``,
"not elementary" only) and raised ``NotImplementedError`` on integrands with
an error function (``exp(-x**2)*erf(x)``, ``erf(x)**2``)."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import atan, cos, erf, erfc, erfi, exp, fresnelc, fresnels, log, sin, sinh, tan
from sympy_extras.functions.special.error_functions import Erf, FresnelC, FresnelS
from sympy_extras.integrals.risch.error_functions import (ErfIntegral, erf_antiderivative, erf_integral,
    is_erf_elementary)
from sympy_extras.integrals.risch.risch import NonElementaryIntegral
from sympy_extras.integrals.risch.tower import RationalFunction
from sympy_extras.polys.polytools import cancel

x = Symbol('x')
a, b = Symbol('a', positive=True), Symbol('b', positive=True)
y = Symbol('y')

_POINTS = (Rational(7, 10), Rational(-13, 10), Rational(1, 2) + Rational(3, 4)*I)


def _close(e: Expr, values: dict[Symbol, Expr]) -> bool:
    z = reliable_complex(e, 15, values)
    return z is not None and abs(z) < 1e-9


def check_antiderivative(F: Expr, f: Expr, parameters: Sequence[Symbol] = ()) -> None:
    """F' == f, symbolically or at real, negative and complex points."""
    assert not F.has(NonElementaryIntegral), F
    d = diff(F, x) - f
    if cancel(d) == 0:
        return
    for point in _POINTS:
        values: dict[Symbol, Expr] = {x: point}
        for k, p in enumerate(parameters):
            values[p] = Rational(2*k + 3, 7)
        assert _close(d, values), (F, f, point)


def check_quadrature(F: Expr, f: Callable[[mpmath.mpc], mpmath.mpc], ends: tuple[Expr, Expr]) -> None:
    """F(end) - F(start) is the integral of f by mpmath's quadrature along
    the segment (an independent numerical check)."""
    start, end = ends
    v0 = reliable_complex(F, 20, {x: start})
    v1 = reliable_complex(F, 20, {x: end})
    assert v0 is not None and v1 is not None
    z0 = mpmath.mpc(complex(start.evalf()))
    z1 = mpmath.mpc(complex(end.evalf()))
    with mpmath.workdps(20):
        q = mpmath.quad(lambda s: f(z0 + s*(z1 - z0))*(z1 - z0), [0, 1])
    assert abs(complex(q) - (v1 - v0)) < 1e-10, (F, complex(q), v1 - v0)


def answer(f: Expr) -> Expr:
    r = erf_integral(f, x)
    assert r.verdict is True and r.antiderivative is not None, (f, r)
    check_antiderivative(r.antiderivative, f)
    return r.antiderivative


def proved_none(f: Expr) -> None:
    r = erf_integral(f, x)
    assert r == ErfIntegral(None, False, r.reason), (f, r)
    assert r.reason.startswith('no constants d_j'), r.reason
    assert erf_antiderivative(f, x) is None and is_erf_elementary(f, x) is False


# ---------------------------------------------------------------------
# the Gaussian family: erf of the completed square


def test_gaussians() -> None:
    assert answer(exp(-x**2)) == sqrt(pi)*erf(x)/2
    assert answer(x**2*exp(-x**2)) == -x*exp(-x**2)/2 + sqrt(pi)*erf(x)/4
    assert answer(exp(-x**2 + x)) == sqrt(pi)*exp(Rational(1, 4))*erf(x - Rational(1, 2))/2
    # erf plus an elementary part
    assert answer(exp(-x**2)/x**2) == -sqrt(pi)*erf(x) - exp(-x**2)/x
    F = answer((x**2 + 1)*exp(-x**2 + x))
    assert F.has(Erf) and F.has(exp(-x**2 + x))
    # w == 1/x (the square completion with a denominator), w == x + 1/x
    assert answer(exp(-1/x**2)/x**2) == -sqrt(pi)*erf(1/x)/2
    assert answer((x**2 - 1)*exp(-(x**2 + 1)**2/x**2)/x**2) == sqrt(pi)*erf(x + 1/x)/2
    # a constant in the exponent: exp(-pi*x**2), exp(-x**2 + sqrt(2)*x)
    assert answer(exp(-pi*x**2)) == erf(sqrt(pi)*x)/2
    assert answer(exp(-x**2 + sqrt(2)*x)) == sqrt(pi)*exp(Rational(1, 2))*erf(x - sqrt(2)/2)/2
    # elementary after all
    assert answer(x**3*exp(-x**4)) == -exp(-x**4)/4
    assert answer((2*x**2 + 1)*exp(-x**2)/x**2) == -exp(-x**2)/x


def test_gaussians_by_quadrature() -> None:
    check_quadrature(answer(x**2*exp(-x**2)), lambda z: z**2*mpmath.exp(-z**2),
                     (Rational(-3, 2), Rational(1, 2) + I))
    check_quadrature(answer(exp(-x**2)/x**2), lambda z: mpmath.exp(-z**2)/z**2, (Rational(1, 2), Rational(5, 2)))
    check_quadrature(answer(exp(-1/x**2)/x**2), lambda z: mpmath.exp(-1/z**2)/z**2,
                     (Rational(-3), Rational(-1, 2)))


def test_erfi() -> None:
    assert answer(exp(x**2)) == sqrt(pi)*erfi(x)/2
    assert answer((1 + 1/x**2)*exp(x**2)) == 3*sqrt(pi)*erfi(x)/2 - exp(x**2)/x
    assert answer(sinh(x**2)) == -sqrt(pi)*erf(x)/4 + sqrt(pi)*erfi(x)/4


def test_fresnel() -> None:
    # real integrands: the real part of the answer, Fresnel S and C
    z = sqrt(2)*x/sqrt(pi)
    assert answer(sin(x**2)) == sqrt(2)*sqrt(pi)*fresnels(z)/2
    assert answer(cos(x**2)) == sqrt(2)*sqrt(pi)*fresnelc(z)/2
    assert answer(x**2*sin(x**2)) == -x*cos(x**2)/2 + sqrt(2)*sqrt(pi)*fresnelc(z)/4
    assert answer(sin(x**2)*cos(x**2)) == sqrt(pi)*fresnels(2*x/sqrt(pi))/4
    assert answer(sin(x**2)**2) == x/2 - sqrt(pi)*fresnelc(2*x/sqrt(pi))/4
    F = answer(cos(x**2 + x))
    assert not F.has(I) and F.has(FresnelS) and F.has(FresnelC)
    check_quadrature(F, lambda s: mpmath.cos(s**2 + s), (Rational(-2), Rational(3, 2)))
    check_quadrature(answer(sin(x**2)), lambda s: mpmath.sin(s**2), (Rational(-1, 3), Rational(2)))


def test_complex_exponents() -> None:
    # exp(-x**2)*sin(x): erf at complex arguments, conjugate to each other
    F = answer(exp(-x**2)*sin(x))
    assert F.has(erf(x + I/2)) and F.has(erf(x - I/2))
    check_quadrature(F, lambda s: mpmath.exp(-s**2)*mpmath.sin(s), (Rational(-1), Rational(2)))
    answer(exp(-x**2)*cos(x)**2)
    assert answer(exp(x**2 + I*x)) == sqrt(pi)*exp(Rational(1, 4))*erfi(x + I/2)/2


# ---------------------------------------------------------------------
# error functions in the integrand: monomials on top of the tower


def test_error_functions_in_the_integrand() -> None:
    assert answer(exp(-x**2)*erf(x)) == sqrt(pi)*erf(x)**2/4
    assert answer(erf(x)**2) == (x*erf(x)**2 - sqrt(2)*erf(sqrt(2)*x)/sqrt(pi)
                                 + 2*exp(-x**2)*erf(x)/sqrt(pi))
    assert answer(x*erf(x)) == x**2*erf(x)/2 + x*exp(-x**2)/(2*sqrt(pi)) - erf(x)/4
    assert answer(erfc(x)) == -x*erf(x) + x - exp(-x**2)/sqrt(pi)
    assert answer(exp(x**2)*erfi(x)) == sqrt(pi)*erfi(x)**2/4
    assert answer(x*exp(-x**2)*erf(x)) == sqrt(2)*erf(sqrt(2)*x)/4 - exp(-x**2)*erf(x)/2
    assert answer(exp(-x**2)*erf(x)/(erf(x) + 1)) == -sqrt(pi)*log(erf(x) + 1)/2 + sqrt(pi)*erf(x)/2
    assert answer(exp(x - exp(2*x))*erf(exp(x))) == sqrt(pi)*erf(exp(x))**2/4
    F = answer(erf(2*x + 1))
    assert F.has(erf(2*x + 1))
    check_quadrature(answer(erf(x)**2), lambda s: mpmath.erf(s)**2, (Rational(-1, 2), Rational(3, 2) + I/2))


# ---------------------------------------------------------------------
# the proofs: no antiderivative with elementary functions and error functions


def test_proved_not_erf_elementary() -> None:
    # By the theorem of Singer, Saunders and Caviness (Cherry, J. Symbolic
    # Comput. 1 (1985), Section 2), f has an antiderivative in terms of
    # elementary functions and error functions exactly when f - Sum(d_j*g_j)
    # has an elementary one for constants d_j, the g_j running over the
    # candidates D(w)*exp(-k*w**2 + c); here the candidates are complete
    # and no d_j exist.
    # exp(-x**2)/x: its integral is Ei(-x**2)/2
    proved_none(exp(-x**2)/x)
    # Cherry's examples: a logarithm, a normal denominator in the exponential
    proved_none(exp(-x**2)*log(x))
    proved_none(exp(-x**2)/(exp(x) + 1))
    proved_none(x**2*exp(-x**2)*log(x))
    proved_none(exp(x)*exp(-x**2)/x**2)
    proved_none(x*exp(-x**2)/(x**2 + 1))
    proved_none(exp(-x**2)*atan(x))
    proved_none(exp(-x**2)*tan(x))
    # no candidate at all: exp(-x**3) (an incomplete gamma function),
    # exp(x)/x and 1/log(x) (Ei and li)
    proved_none(exp(-x**3))
    proved_none(exp(x)/x)
    proved_none(1/log(x))
    # an error function in the integrand: erf(x)/x (a 2F2), erf(x)/x**2
    # (Ei(-x**2)), erf(x)**3 and exp(-2*x**2)*erf(x) (Owen's T function)
    proved_none(erf(x)/x)
    proved_none(erf(x)/x**2)
    proved_none(erf(x)**3)
    proved_none(exp(-2*x**2)*erf(x))
    proved_none(exp(-x**2)*erf(x)/x)


def test_parameters() -> None:
    # the parameters are generic: the special values are the cases of
    # indefinite_integral
    F = erf_antiderivative(exp(-a*x**2), x)
    assert F == sqrt(pi)*erf(sqrt(a)*x)/(2*sqrt(a))
    F = erf_antiderivative(x*exp(-a*x**2 + b*x), x)
    assert F is not None and F.has(Erf)
    check_antiderivative(F, x*exp(-a*x**2 + b*x), [a, b])
    assert erf_antiderivative(exp(-y*x**2), x) == sqrt(pi)*erf(x*sqrt(y))/(2*sqrt(y))
    assert is_erf_elementary(exp(-y*x**2)/x, x) is False


# ---------------------------------------------------------------------
# beyond the proofs: answers found, verdicts undecided


def test_undecided() -> None:
    # a logarithm in the exponent with another logarithm: the shifts x**s
    # of Knowles' candidates are searched in a window only, no proof
    # (exp(-log(x)**2)/(x + 1) is decided since round 32, task ERF)
    r = erf_integral(exp(-log(x)**2)*log(x + 1), x)
    assert r.verdict is None and r.antiderivative is None and 'log(x)**2' in r.reason
    # a normal denominator in the exponential of the derivative of the
    # error function (exp(-x**2)*erf(x)/(exp(x) + 1), a normal denominator
    # in another exponential, is decided since round 32, task ERF)
    r = erf_integral(exp(-x**2)*erf(x)/(exp(-x**2) + 1), x)
    assert r.verdict is None and 'normal denominator' in r.reason
    # radicals of two bases: no transcendental tower
    assert erf_integral(exp(-x)/(sqrt(x)*sqrt(x + 1)), x).verdict is None
    # pi (from the derivative of erf) with another transcendental constant:
    # their independence is not proved (without Schanuel's conjecture; with
    # it, on by default, log(2)*erf(x)/x is decided since round 32, task ERF)
    from sympy_extras.settings import configure
    with configure(assume_schanuel=False):
        r = erf_integral(log(2)*erf(x)/x, x)
    assert r.verdict is None and 'log(2)' in r.reason
    assert is_erf_elementary(erf(x)/x, x) is False


def test_constants_in_the_arguments() -> None:
    # the arguments of the error functions expanded: erf(x - pi/2)
    assert answer(exp(pi*x)*erf(x)) == exp(pi*x)*erf(x)/pi - exp(pi**2/4)*erf(x - pi/2)/pi
    assert answer(pi*exp(-x**2)*erf(x)) == pi**Rational(3, 2)*erf(x)**2/4


def test_answers_beyond_the_proofs() -> None:
    # exponents with a logarithm or an exponential: answers are found (and
    # checked), the proofs are not available
    assert answer(exp(-log(x)**2)/x) == sqrt(pi)*erf(log(x))/2
    assert answer(log(x)*exp(-log(x)**2)/x) == -exp(-log(x)**2)/2
    assert answer((exp(x) + 1)*exp(-(x + exp(x))**2)) == sqrt(pi)*erf(x + exp(x))/2


def test_logarithmic_exponents() -> None:
    # the factors x**s of Knowles' candidates: exp(-log(x)**2) ==
    # D(log(x) - 1/2)*x*exp(-log(x)**2)
    F = answer(exp(-log(x)**2))
    assert F == sqrt(pi)*exp(Rational(1, 4))*erf(log(x) - Rational(1, 2))/2
    check_quadrature(F, lambda z: mpmath.exp(-mpmath.log(z)**2), (Rational(1, 3), Rational(5, 2) + I))
    assert answer(x**3*exp(-log(x)**2)) == sqrt(pi)*exp(4)*erf(log(x) - 2)/2
    assert answer(exp(-log(x)**2)/x**2) == sqrt(pi)*exp(Rational(1, 4))*erf(log(x) + Rational(1, 2))/2
    answer(exp(-log(x)**2)*log(x))
    answer(exp(-log(x + 1)**2))
    # the lognormal distribution: its distribution function and its first
    # moment
    sigma, mu = Symbol('sigma', positive=True), Symbol('mu', real=True)
    density = exp(-(log(x) - mu)**2/(2*sigma**2))/x
    G = erf_antiderivative(density, x)
    assert G == sqrt(2)*sqrt(pi)*sigma*erf(sqrt(2)*(log(x) - mu)/(2*sigma))/2
    check_antiderivative(G, density, [sigma, mu])
    G = erf_antiderivative(x*density, x)
    assert G is not None and G.has(Erf)
    check_antiderivative(G, x*density, [sigma, mu])


def test_radicals() -> None:
    # x == u**q, u == (a*x + b)**(1/q): exp(-x)/sqrt(x) == 2*exp(-u**2)
    F = answer(exp(-x)/sqrt(x))
    assert F == sqrt(pi)*erf(sqrt(x))
    check_quadrature(F, lambda z: mpmath.exp(-z)/mpmath.sqrt(z), (Rational(1, 2), Rational(2) + I))
    assert answer(sqrt(x)*exp(-x)) == -sqrt(x)*exp(-x) + sqrt(pi)*erf(sqrt(x))/2
    assert answer(exp(-2*x - 1)/sqrt(2*x + 1)) == sqrt(pi)*erf(sqrt(2*x + 1))/2
    F = answer(cos(x)/sqrt(x))
    assert F == sqrt(2)*sqrt(pi)*fresnelc(sqrt(2)*sqrt(x)/sqrt(pi))
    check_quadrature(F, lambda z: mpmath.cos(z)/mpmath.sqrt(z), (Rational(1, 4), Rational(3)))
    F = answer(x**Rational(3, 2)*exp(-x))
    assert F.has(erf(sqrt(x)))
    # elementary after all
    assert answer(exp(-sqrt(x))) == (-2*sqrt(x) - 2)*exp(-sqrt(x))
    # the verdicts carry over: exp(-x)/x**(1/3) == 3*u*exp(-u**3) (an
    # incomplete gamma function), proved by the theorem in u
    proved_none(exp(-x)/x**Rational(1, 3))


def _completions(B: Expr) -> tuple[list[tuple[Expr, Expr, Expr]], bool]:
    from sympy_extras.integrals.risch.error_functions import _square_completions
    found, complete = _square_completions(RationalFunction.from_expr(B), [x])
    return [(c.as_expr(), k.as_expr(), w.as_expr()) for c, k, w in found], complete


def test_square_completions() -> None:
    # c - B == k*w**2: -x**2 + x == 1/4 - (x - 1/2)**2
    assert _completions(-x**2 + x) == ([(Rational(1, 4), 1, x - Rational(1, 2))], True)
    # B == -(x**2 + 1)**2/x**2: c - B == (x + 1/x)**2 at c == 0, and
    # (x - 1/x)**2 at c == -4
    assert _completions(-(x**2 + 1)**2/x**2) == ([(0, 1, (x**2 + 1)/x), (-4, 1, (x**2 - 1)/x)], True)
    # no square: -x**3, -x**2 + 1/x
    assert _completions(-x**3) == ([], True)
    assert _completions(-x**2 + 1/x) == ([], True)
