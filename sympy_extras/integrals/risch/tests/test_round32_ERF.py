"""Regression tests of the integration round of 2026-12-31, task ERF:
products of error functions and Knowles' decision procedures, module
``sympy_extras/integrals/risch/error_functions.py``.

Before (master c4582f74): two error functions in the integrand were
undecided ("more than one error function in the integrand"), the Fresnel
integrals of the integrand had no tower, the logarithms in the exponents
(Knowles' case, ``exp(-log(x)**2)/(x + 1)``) were undecided, ``exp(-x**4 +
x)`` was undecided ("irrational values of c"), a normal denominator in
another exponential next to an error function was undecided, and the
constants ``exp(1/4)`` of the parametric problem came back as the symbols
``_exp_atom`` (the answer did not check).

The verdicts ``False`` are proofs: by the extension of Liouville's theorem
of Singer, Saunders and Caviness (Cherry, J. Symbolic Comput. 1 (1985),
Section 2), ``f`` has an antiderivative in terms of elementary functions and
error functions exactly when ``f - Sum(d_j*g_j)`` has an elementary one for
constants ``d_j``, the ``g_j`` running over the candidates
``D(w)*exp(-k*w**2 + c)``; the module docstring proves that the candidates
computed are complete (the weights of the error functions, the
substitution ``x == exp(y)`` and the degree in ``x`` in Knowles' case), and
no ``d_j`` exist."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff, expand
from sympy_extras.functions import cos, erf, erfi, exp, fresnelc, fresnels, log, sin
from sympy_extras.functions.special.error_functions import Erf
from sympy_extras.integrals.risch.constants import ExponentialAtom
from sympy_extras.integrals.risch.error_functions import (ErfIntegral, erf_antiderivative, erf_integral,
    is_erf_elementary)
from sympy_extras.integrals.risch.risch import NonElementaryIntegral
from sympy_extras.integrals.risch.tower import RationalFunction
from sympy_extras.polys.polytools import cancel

x = Symbol('x')
a = Symbol('a', positive=True)

_POINTS = (Rational(7, 10), Rational(-13, 10), Rational(1, 2) + Rational(3, 4)*I)


def _close(e: Expr, values: dict[Symbol, Expr]) -> bool:
    z = reliable_complex(e, 15, values)
    return z is not None and abs(z) < 1e-9


def check_antiderivative(F: Expr, f: Expr, parameters: Sequence[Symbol] = (),
                         points: Sequence[Expr] = _POINTS) -> None:
    """F' == f, symbolically or at real, negative and complex points."""
    assert not F.has(NonElementaryIntegral), F
    assert not any(isinstance(s, ExponentialAtom) for s in F.free_symbols), F
    d = diff(F, x) - f
    if cancel(d) == 0:
        return
    for point in points:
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
    q = mpmath.quad(lambda s: f(z0 + s*(z1 - z0))*(z1 - z0), [0, 1])
    assert abs(complex(q) - (v1 - v0)) < 1e-9, (F, complex(q), v1 - v0)


def answer(f: Expr, points: Sequence[Expr] = _POINTS) -> Expr:
    r = erf_integral(f, x)
    assert r.verdict is True and r.antiderivative is not None, (f, r)
    check_antiderivative(r.antiderivative, f, points=points)
    return r.antiderivative


def proved_none(f: Expr) -> None:
    r = erf_integral(f, x)
    assert r == ErfIntegral(None, False, r.reason), (f, r)
    assert r.reason.startswith('no constants d_j'), r.reason
    assert erf_antiderivative(f, x) is None and is_erf_elementary(f, x) is False


def derivative(F: Expr) -> Expr:
    return expand(diff(F, x))


# ---------------------------------------------------------------------
# several error functions in the integrand


def test_two_error_functions_proved() -> None:
    # erf(x) and erf(2*x) are the monomials tau_1, tau_2 of D(tau_j) ==
    # b_j*t**m_j (t == exp(-x**2), m == 1, 4); the derivation is
    # homogeneous of weight zero when tau_j has the weight m_j, so only the
    # weight 5 of x*tau_1*tau_2 matters: the one candidate x*exp(-5*x**2)
    # (erf(sqrt(5)*x)), and no d makes the rest elementary
    proved_none(x*erf(x)*erf(2*x))
    assert '1 candidates' in erf_integral(x*erf(x)*erf(2*x), x).reason
    # weight (1, 1) of erf(x)*erf(x + 1) (exp(-x**2), exp(-(x + 1)**2))
    proved_none(erf(x)*erf(x + 1))
    # erfi(x) next to erf(x): x*erf(x)*erfi(x) has the weight zero part
    # x*tau_1*tau_2, no candidate (an integral of exp(x**2)*erf(x)
    # remains, a 2F2)
    proved_none(x*erf(x)*erfi(x))


def test_two_error_functions_answered() -> None:
    F = answer(erf(x)*erf(2*x))
    assert F.has(erf(sqrt(5)*x))
    check_quadrature(F, lambda s: mpmath.erf(s)*mpmath.erf(2*s), (Rational(-1, 2), Rational(3, 2) + I/2))
    F = answer(erf(x)*erfi(x))
    check_quadrature(F, lambda s: mpmath.erf(s)*mpmath.erfi(s), (Rational(-1), Rational(1, 3)))
    F = answer(x**2*erf(x)**2)
    check_quadrature(F, lambda s: s**2*mpmath.erf(s)**2, (Rational(1, 5), Rational(2)))
    # derivatives of known antiderivatives: the verdict must not be False
    for G in [(x**2 + 1)*erf(x)*erf(x + 1), x*erf(x)*erf(2*x) + erf(sqrt(5)*x),
              erf(x)*erf(x + 1)/(exp(x) + 1)]:
        F = answer(derivative(G))
        check_antiderivative(F, derivative(G))


def test_constants_written_back() -> None:
    # the constant exp(1/4) of the candidate erf(sqrt(2)*x + 1/2) came back
    # as an ExponentialAtom of the parametric problem: the answer did not
    # check
    G = x*erf(x + 1) + erf(sqrt(2)*x + Rational(1, 2))
    assert answer(derivative(G)) == G


def test_normal_denominators_elsewhere() -> None:
    # 1/(exp(x) + 1) is normal in exp(x), not in exp(-x**2), the
    # exponential of the derivative of erf(x): its products with
    # exp(-x**2) stay normal, the candidates are complete
    proved_none(exp(-x**2)*erf(x)/(exp(x) + 1))
    answer(derivative(erf(x)**2/(exp(x) + 1)))
    answer(derivative(erf(x)*log(exp(x) + 1)))
    # a normal denominator in exp(-x**2) itself stays undecided
    assert erf_integral(exp(-x**2)*erf(x)/(exp(-x**2) + 1), x).verdict is None


def test_independent_error_functions() -> None:
    from sympy_extras.integrals.risch.error_functions import _independent, _prepare
    prepared, _ = _prepare(erf(x)*erf(2*x)*erf(x + 1), x)
    assert prepared is not None and _independent(prepared)


# ---------------------------------------------------------------------
# Fresnel integrals in the integrand


def test_fresnel_in_the_integrand() -> None:
    S, C = fresnels(x), fresnelc(x)
    F = answer(S**2)
    assert F == x*S**2 + 2*cos(pi*x**2/2)*S/pi - sqrt(2)*fresnels(sqrt(2)*x)/(2*pi)
    check_quadrature(F, lambda s: mpmath.fresnels(s)**2, (Rational(-1, 2), Rational(2)))
    F = answer(C**2)
    assert F == x*C**2 - 2*sin(pi*x**2/2)*C/pi + sqrt(2)*fresnels(sqrt(2)*x)/(2*pi)
    check_quadrature(F, lambda s: mpmath.fresnelc(s)**2, (Rational(1, 3), Rational(5, 2)))
    F = answer(C*S)
    assert not F.has(I)
    check_quadrature(F, lambda s: mpmath.fresnelc(s)*mpmath.fresnels(s), (Rational(-2), Rational(1)))
    assert answer(S) == x*S + cos(pi*x**2/2)/pi
    assert answer(x*S) == x**2*S/2 + x*cos(pi*x**2/2)/(2*pi) - C/(2*pi)
    assert answer(sin(pi*x**2/2)*S) == S**2/2
    assert answer(cos(pi*x**2/2)*C) == C**2/2
    F = answer(fresnelc(2*x))
    check_quadrature(F, lambda s: mpmath.fresnelc(2*s), (Rational(0), Rational(3, 2)))


def test_fresnel_proved() -> None:
    # S(z) and C(z) are combinations of E(1 + I) and E(1 - I), E(a) ==
    # erf(a*sqrt(pi)*z/2), of the weights -1 and 1 in exp(I*pi*x**2/2):
    # S(x)/x has no candidate, x*S(x)**2 leaves an integral of
    # x*exp(I*pi*x**2/2)*E(1 + I)*... of the weight zero
    proved_none(fresnels(x)/x)
    proved_none(x*fresnels(x)**2)
    answer(derivative(x*fresnelc(x)*fresnels(x)))
    answer(derivative(fresnels(x)/(x + 1)))


def test_fresnel_through_indefinite_integral() -> None:
    from sympy_extras.integrals.indefinite import verified_antiderivative
    found = verified_antiderivative(fresnels(x)**2, x)
    assert found is not None and found[1] == 'error functions'
    S = fresnels(x)
    assert found[0] == x*S**2 + 2*cos(pi*x**2/2)*S/pi - sqrt(2)*fresnels(sqrt(2)*x)/(2*pi)


# ---------------------------------------------------------------------
# Knowles' case: log(x) in the exponents


def test_knowles_proved() -> None:
    # In y == log(x) (x == exp(y), d/dy == x*d/dx: the same field,
    # constants and extensions) the shifts x**s are the exponentials
    # exp(s*y), whose weights are bounded; or the derivation is
    # homogeneous of degree -1 in x and the candidate of the shift s has
    # the degree s - 1 (module docstring).
    # exp(-log(x)**2)/(x + 1): no Laurent part in x, only s == 0
    proved_none(exp(-log(x)**2)/(x + 1))
    proved_none(x*exp(-log(x)**2)/(x**2 + 1))
    # exp(-log(x)**4): x*exp(-y**4)... no square completion of y**4 - y
    proved_none(exp(-log(x)**4))
    # exp(-y**2)/y (Ei(-y**2)/2), exp(-1/y) (Ei too), exp(-y**3)
    proved_none(exp(-log(x)**2)/(x*log(x)))
    proved_none(exp(-1/log(x))/x)
    proved_none(exp(-log(x)**3)/x)
    # an error function: erf(log(x))/(x + 1), exp(-2*y**2)*erf(y)
    # (Owen's T function)
    proved_none(erf(log(x))/(x + 1))
    proved_none(exp(-2*log(x)**2)*erf(log(x))/x)
    # a logarithm of a linear p == x + 1: y == log(x + 1), x == exp(y) - 1
    proved_none(exp(-log(x + 1)**2)/(x + 2))
    proved_none(erf(log(x + 1))/x)
    # a power of x: sqrt(x) == exp(y/2)
    proved_none(sqrt(x)*exp(-log(x)**2)/(x + 1))


def test_knowles_answered() -> None:
    F = answer(exp(-log(x)**2)/sqrt(x), points=(Rational(7, 10), Rational(13, 10), Rational(1, 2) + Rational(3, 4)*I))
    assert F == sqrt(pi)*exp(Rational(1, 16))*erf(log(x) - Rational(1, 4))/2
    check_quadrature(F, lambda s: mpmath.exp(-mpmath.log(s)**2)/mpmath.sqrt(s), (Rational(1, 3), Rational(5, 2)))
    F = answer(exp(-log(2*x)**2))
    check_quadrature(F, lambda s: mpmath.exp(-mpmath.log(2*s)**2), (Rational(1, 4), Rational(2) + I))
    G = erf_antiderivative(x**a*exp(-log(x)**2), x)
    assert G is not None and G.has(Erf)
    check_antiderivative(G, x**a*exp(-log(x)**2), [a])
    F = answer(exp(-log(x + 1)**2)/sqrt(x + 1), points=(Rational(7, 10), Rational(1, 2) + Rational(3, 4)*I))
    assert F == sqrt(pi)*exp(Rational(1, 16))*erf(log(x + 1) - Rational(1, 4))/2
    check_quadrature(answer(exp(-log(2*x + 1)**2)), lambda s: mpmath.exp(-mpmath.log(2*s + 1)**2),
                     (Rational(0), Rational(3, 2)))
    F = answer(x**Rational(1, 3)*erf(log(x)), points=(Rational(7, 10), Rational(1, 2) + Rational(3, 4)*I))
    assert F == 3*x**Rational(4, 3)*erf(log(x))/4 - 3*exp(Rational(4, 9))*erf(log(x) - Rational(2, 3))/4
    F = answer(x*erf(log(x)))
    check_quadrature(F, lambda s: s*mpmath.erf(mpmath.log(s)), (Rational(1, 2), Rational(3)))
    # derivatives of known antiderivatives
    for G in [x*erf(log(x))/(x + 1), x**2*erf(log(x) + Rational(1, 2))/(x + 1), exp(-log(x)**2)/log(x),
              x*erf(log(x) + 1)*erf(log(x)), log(x + 1)*erf(log(x)), x**3*erf(sqrt(2)*log(x)) + x*exp(-log(x)**4)]:
        answer(derivative(G))


def test_square_root_completion() -> None:
    # c - B == k*w**2 for a polynomial B of degree 4: the square root of
    # -B/LC(B) to the degree 2, the remainder of degree zero; before, the
    # roots of the resultant (irrational) left it undecided
    from sympy_extras.integrals.risch.error_functions import _square_completions

    def completions(B: Expr) -> tuple[list[tuple[Expr, Expr, Expr]], bool]:
        found, complete = _square_completions(RationalFunction.from_expr(B), [x])
        return [(c.as_expr(), k.as_expr(), w.as_expr()) for c, k, w in found], complete
    assert completions(-x**4 + x) == ([], True)
    assert completions(3 - (x**2 + x)**2) == ([(3, 1, x**2 + x)], True)
    assert completions(-2*a*x**2 - x**4) == ([(a**2, 1, x**2 + a)], True)
    # exp(-x**4 + x): an incomplete gamma function, no candidate
    proved_none(exp(-x**4 + x))
    assert answer((2*x + 1)*exp(-(x**2 + x)**2)) == sqrt(pi)*erf(x**2 + x)/2


def test_pi_with_other_constants() -> None:
    # pi (of the derivatives of erf) and log(2) or E: algebraically
    # independent by Schanuel's conjecture (settings.assume_schanuel, on
    # by default; I*pi and log(2), or 1 and I*pi, are linearly independent
    # over QQ), so the tower with 1/sqrt(pi) as a parameter is right and
    # the verdicts are proofs under the conjecture
    from sympy_extras.core import E
    from sympy_extras.core.numbers import EulerGamma
    from sympy_extras.settings import configure
    proved_none(log(2)*erf(x)/x)
    proved_none(E*erf(x)/x)
    with configure(assume_schanuel=False):
        assert erf_integral(log(2)*erf(x)/x, x).verdict is None
    # Euler's constant: no theorem, no assumption by default
    assert erf_integral(EulerGamma*erf(x)/x, x).verdict is None
