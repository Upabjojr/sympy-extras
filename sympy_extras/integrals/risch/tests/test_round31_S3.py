"""Tests of the integration round of 2026-12-30, task S3: integration in
elementary functions and dilogarithms over towers of logarithms
(:mod:`sympy_extras.integrals.risch.polylogarithms`, new module).

Before this module, ``log(x)*log(1 - x)/x`` and ``log(1 - x)**2/x`` had no
decision (the indefinite integrator spent 86 s on the first one and left it
unevaluated), ``log(x**2 + 1)/x`` and ``atan(x)/x`` were found only by the
heuristic routes, and ``acoth(x)/x``, ``log(x)**2/(x - 1)**2`` or
``log(x)/(x**2 + x + 1)`` by no method of the Risch package.

The verdicts ``expressible == False`` are proofs: Theorem 1.1 of Kaur and
Srinivasan (arXiv:2104.12504, after Baddoura, J. Symbolic Comput. 41 (2006))
gives the form of every antiderivative in a transcendental
dilogarithmic-elementary extension, which over a tower of logarithms of
rational functions is ``w + Integral(Sum(t_k*G_k) + G_0)`` with ``w`` a
polynomial in the logarithms and ``G`` with simple poles (see the module
docstring); the coefficients of degree at least 2 of ``w'`` must then be
derivatives of rational functions, a linear system on the constants of
``w`` which has no solution for these integrands.

Every antiderivative is checked here independently of the core's
derivative: SymPy's ``lambdify`` of the answer is differentiated by mpmath
at real points of both signs and at a complex point, and its increment on
a short segment is compared with mpmath's quadrature of the integrand.
"""
from __future__ import annotations

from typing import Callable, Optional

import mpmath
import sympy

from sympy_extras._numeric_sympy import sympy_expr
from sympy_extras.core import I, Rational, Symbol, pi
from sympy_extras.core.expr import Expr
from sympy_extras.functions import acot, acoth, atan, atanh, exp, log, sqrt
from sympy_extras.functions.special.zeta_functions import PolyLog, polylog
from sympy_extras.integrals.logarithmic import logarithm_power_times_rational
from sympy_extras.integrals.risch.polylogarithms import DilogDecision, dilog_antiderivative, dilog_integrate

x = Symbol('x')
a = Symbol('a')
p = Symbol('p', positive=True)

#: the points of the checks: real ones of both signs and a complex one
POINTS: list[complex] = [0.35, 2.7, -0.6, -3.4, 0.4 + 0.9j]


def numerical(e: Expr, values: Optional[dict[Symbol, Expr]] = None) -> Callable[[mpmath.mpc], mpmath.mpc]:
    """``e`` as a function of ``x`` evaluated by mpmath (through SymPy)."""
    replaced = e if values is None else e.xreplace(dict(values))
    function: Callable[[mpmath.mpc], mpmath.mpc] = sympy.lambdify(sympy.Symbol('x'), sympy_expr(replaced), 'mpmath')
    return function


def check(F: Expr, f: Expr, values: Optional[dict[Symbol, Expr]] = None) -> None:
    """``F' == f`` by mpmath, independently of the core: the numerical
    derivative of ``F`` at the points where both are finite, and ``F(b) -
    F(a)`` against the quadrature of ``f`` on a short segment."""
    Fn, fn = numerical(F, values), numerical(f, values)
    checked = 0
    with mpmath.workdps(30):
        for point in POINTS:
            z = mpmath.mpc(point)
            try:
                derivative = mpmath.diff(Fn, z)
                value = fn(z)
            except (ZeroDivisionError, ValueError):
                continue
            assert abs(derivative - value) < mpmath.mpf(10)**-15 * (1 + abs(value)), (F, f, point)
            left, right = z - mpmath.mpf(1) / 20, z + mpmath.mpf(1) / 20
            assert abs(Fn(right) - Fn(left) - mpmath.quad(fn, [left, right])) < mpmath.mpf(10)**-15, (F, f, point)
            checked += 1
    assert checked >= 3, (F, f)


def found(f: Expr) -> Expr:
    """The antiderivative of ``f``, which must exist; checked."""
    decision = dilog_integrate(f, x)
    assert decision.expressible is True, decision
    F = decision.antiderivative
    assert F is not None, decision
    check(F, f)
    return F


def refused(f: Expr) -> DilogDecision:
    """``f`` has no antiderivative in elementary functions and dilogarithms (proved)."""
    decision = dilog_integrate(f, x)
    assert decision.expressible is False and decision.antiderivative is None, decision
    assert 'Kaur and Srinivasan, Theorem 1.1' in decision.reason, decision
    return decision


def test_examples_of_the_task() -> None:
    # Li2(1 - x)' == -log(x)/(1 - x)*(-1)
    assert found(log(x)/(1 - x)) == polylog(2, 1 - x)
    assert found(log(1 + x)/x) == -polylog(2, -x)
    # log(x**2 + 1) - 1 == x**2: the argument -x**2 of Baddoura's form (no
    # method of the Risch package answered; the heuristic routes found it)
    assert found(log(x**2 + 1)/x) == -polylog(2, -x**2)/2
    F = found(log(x)/(x**2 - 1))
    assert F.has(PolyLog) and not F.has(I)
    # atan(x)/x: the inverse tangent integral, with I*Li2 (no real form in Li2)
    F = found(atan(x)/x)
    assert F == I*polylog(2, -I*x)/2 - I*polylog(2, I*x)/2


def test_trilogarithms_are_refused() -> None:
    # needs Li3: the coefficient of log(1 - x)**2 of w' would be 1/x -
    # 3*c/(x - 1), never a derivative (Kaur-Srinivasan, Theorem 1.1)
    decision = refused(log(1 - x)**2/x)
    assert 'order 3' in decision.reason
    # (its antiderivative in Li3, by the logarithmic module, is right: the
    # integral exists, but not in elementary functions and dilogarithms)
    F = logarithm_power_times_rational(log(1 - x)**2/x, x)
    assert F is not None and F.has(PolyLog)
    check(F, log(1 - x)**2/x)
    # log(x)*log(1 - x)/x == (Li3(x) - log(x)*Li2(x))': the indefinite
    # integrator spent 86 s on it and left it unevaluated
    assert 'order 3' in refused(log(x)*log(1 - x)/x).reason
    assert 'order 3' in refused(log(x)*log(1 - x)/(x*(1 - x))).reason
    assert 'order 4' in refused(log(x)**2*log(1 - x)/x).reason
    refused(atan(x)**2/x)
    refused(log(x)*atan(x)/x)
    refused(log(x)*(log(1 - x) + log(1 + x))/x)


def test_degree_two_and_more() -> None:
    # w is a polynomial in the logarithms: elementary parts of any degree
    assert found(log(x)**2/x) == log(x)**3/3
    found(log(x)**2/(x - 1)**2)
    # the derivative of a polynomial of degree 3 in two logarithms, plus a
    # part of degree 1 in Li2
    W = log(x)**2*log(1 - x)/(x + 1) + x*log(1 - x)**3
    f = W.diff(x) + log(x)/(x + 2)
    found(f)
    found((atan(x)*log(x)**2 + x*atan(x)**3).diff(x) + atan(x)/x)


def test_inverse_tangents() -> None:
    assert found(atanh(x)/x) == polylog(2, x)/2 - polylog(2, -x)/2
    # acoth(x) == atanh(1/x): the value of 1 + 1/x at infinity gives Li2(-1/x)
    assert found(acoth(x)/x) == polylog(2, -1/x)/2 - polylog(2, 1/x)/2
    found(acot(x)/x)
    found(atan(2*x + 1)/(x + 1))
    # log(1 + I*x) - log(1 - I*x) == 2*I*atan(x) at every point
    F = found(log(x)/(x**2 + 1))
    assert F.has(atan(x)*log(x))


def test_orbits_and_algebraic_poles() -> None:
    # (x**2 + 2) - 1 == x**2 + 1: one dilogarithm for the conjugate poles
    assert found(2*x*log(x**2 + 2)/(x**2 + 1)) == -polylog(2, -x**2 - 1)
    found(log(x)/(x**2 + x + 1))
    found(log(x**2 - 2)/(x - 1))
    found(log(x)/((x - 1)*(x - 2)*(x - 3)))
    found(log(x**2 + x + 1)/x)
    # an irreducible quintic: the antiderivative exists, its roots are not written
    decision = dilog_integrate(log(x)/(x**5 - x - 1), x)
    assert decision.expressible is True and decision.antiderivative is None


def test_parameters_and_constants() -> None:
    F = dilog_antiderivative(log(1 - a*x)/x, x)
    assert F == -polylog(2, a*x)
    F = dilog_antiderivative(log(x)/(x - a), x)
    assert F is not None
    check(F, log(x)/(x - a), {a: Rational(3, 2)})
    check(F, log(x)/(x - a), {a: Rational(-5, 7)})
    F = dilog_antiderivative(log(x)/(x - p), x)
    assert F is not None and F.has(log(p))
    check(F, log(x)/(x - p), {p: Rational(5, 3)})
    assert dilog_antiderivative(pi*log(1 + x)/x, x) == -pi*polylog(2, -x)
    assert dilog_antiderivative(log(2)*log(x)/(1 - x), x) == log(2)*polylog(2, 1 - x)
    # with a parameter the linear system is solved over QQ(a): only a
    # generic verdict (at a == 0 the integrand vanishes)
    decision = dilog_integrate(log(x)*log(1 - a*x)/x, x)
    assert decision.expressible is None and 'generic' in decision.reason
    # radicals: cancel may miss a relation between them, no proof either
    decision = dilog_integrate(sqrt(2)*log(x)*log(1 - x)/x, x)
    assert decision.expressible is None and 'generic' in decision.reason
    decision = dilog_integrate(log(x)*log(1 - sqrt(3)*x)/x, x)
    assert decision.expressible is None and 'generic' in decision.reason
    F = dilog_antiderivative(log(1 + sqrt(2)*x)/x, x)
    assert F is not None
    check(F, log(1 + sqrt(2)*x)/x)


def test_outside_the_class() -> None:
    for f in (exp(x)*log(x), log(log(x))/x, log(x)/log(x + 1), 1/(x + 1), log(x + I)/x):
        decision = dilog_integrate(f, x)
        assert decision.expressible is None and decision.antiderivative is None, (f, decision)
    # log(2*x) - log(x) is a constant: the functions are dependent
    decision = dilog_integrate(log(x)*log(2*x)/x, x)
    assert decision.expressible is None and 'independent' in decision.reason
