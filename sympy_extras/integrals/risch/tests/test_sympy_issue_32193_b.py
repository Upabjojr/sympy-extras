"""Regression tests for the bugs found by checking the bug dump
sympy/sympy#32193 (the Risch algorithm and the integration of rational
functions) against this package, group B: the Risch differential
equation, its parametric version and the rational functions. Every
solution of a differential equation is checked by substitution, every
antiderivative by differentiation."""
from __future__ import annotations

from typing import Union

import mpmath

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.function import diff
from sympy_extras.functions import Atan, exp, tan
from sympy_extras.integrals.risch.prde import param_rischDE
from sympy_extras.integrals.risch.rationaltools import ratint
from sympy_extras.integrals.risch.rde import no_cancel_b_small, rischDE
from sympy_extras.integrals.risch.risch import DifferentialExtension, NonElementaryIntegral, risch_integrate
from sympy_extras.integrals.risch.tower import TowerPoly
from sympy_extras.polys.polytools import cancel

x, t = Symbol('x'), Symbol('t')


def P(e: Union[Expr, int], gen: Symbol) -> TowerPoly:
    return TowerPoly.from_expr(e, gen)


def test_RD2_unreduced_coefficient_of_the_equation() -> None:
    # sympy/sympy#32193 RD2: f == -(x + 2)/x**3 given as the unreduced
    # (-x**3 - 2*x**2)/x**5 (cancel_exp builds b + m*Dt/t so) made the
    # normal part of the denominator of f too large and the bound h of the
    # denominator of y too small: "no solution" for y == 1/x
    DE = DifferentialExtension.manual([P(1, x)])
    ga, gd = P(-x**2 - x - 2, x), P(x**4, x)
    for fa, fd in [(P(-x**3 - 2*x**2, x), P(x**5, x)), (P(-x - 2, x), P(x**3, x))]:
        ya, yd = rischDE(fa, fd, ga, gd, DE)
        y = ya.as_expr()/yd.as_expr()
        f = fa.as_expr()/fd.as_expr()
        assert cancel(diff(y, x) + f*y - ga.as_expr()/gd.as_expr()) == 0
        # the parametric version: y == 1/x with the coefficient 1 of g
        h, A = param_rischDE(fa, fd, [(ga, gd)], DE)
        assert [cancel(a.as_expr()/d.as_expr()) for a, d in h] == [1/x]
    # the integral: the integrand is the derivative of F, and was taken
    # for a proof that no elementary antiderivative exists
    F = exp(1/x**2)*exp(1/x)/x
    r = risch_integrate(diff(F, x), x)
    assert not isinstance(r, NonElementaryIntegral) and not r.has(NonElementaryIntegral)
    assert cancel((r - F).expand()) == 0


def test_RD6_no_cancel_b_small_solution_in_the_base_field() -> None:
    # sympy/sympy#32193 RD6: for t == tan(x) (Dt == t**2 + 1) and deg(b) <
    # deg(Dt) - 1, deg(c) < deg(Dt) - 1 with a degree bound n > 0 means
    # that the rest of q lies in k, not that there is no solution
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1, t)])
    for n in (0, 1, 2):
        # Dq + q == 1: q == 1 is in k; the remaining problem is returned
        assert no_cancel_b_small(P(1, t), P(1, t), n, DE) == (P(0, t), P(1, t), P(1, t))
    # Dy + y == 2*t**3 + t**2 + 2*t + 1 has the solution y == t**2 + 1
    g = 2*t**3 + t**2 + 2*t + 1
    ya, yd = rischDE(P(1, t), P(1, t), P(g, t), P(1, t), DE)
    y = ya.as_expr()/yd.as_expr()
    assert cancel(diff(y, x) + (t**2 + 1)*diff(y, t) + y - g) == 0
    assert cancel(y - (t**2 + 1)) == 0
    # through the public integrator: the derivative of exp(x)/cos(x)**2
    # (and of exp(2*x)/cos(x)**2/2) was declared nonelementary
    T = tan(x)
    for f, F in [(exp(x)*(2*T**3 + T**2 + 2*T + 1), (T**2 + 1)*exp(x)),
                 (exp(2*x)*(T**3 + T**2 + T + 1), (T**2 + 1)*exp(2*x)/2)]:
        assert cancel((diff(F, x) - f).expand()) == 0
        r = risch_integrate(f, x)
        assert not r.has(NonElementaryIntegral)
        assert cancel((r - F).expand()) == 0


def _value(e: Expr) -> mpmath.mpc:
    found = numeric_value(e, 120)
    assert found is not None
    return found


def test_RT1_conjugate_roots_printed_differently() -> None:
    # sympy/sympy#32193 RT1: the roots of 125*t**4 + 5*t + 1 are written
    # with sqrt(-1/20 - sqrt(5)/50), whose conjugate() is not found among
    # them: all four were taken as real, and the antiderivative of this
    # real f >= 0 without real poles was complex logarithms jumping from
    # 2.39 to -2.39 at x == 0, where f is continuous (f(0) == 0). The
    # pairs are found by the values now: real arctangents, continuous
    f = x**2*(x**2 + 1)/(x**8 + x**7 - 3*x**6 - 2*x**5 + 5*x**4 + 2*x**3 - 3*x**2 - x + 1)
    F = ratint(f, x)
    assert F.has(Atan)

    def difference(a: Expr, b: Expr) -> mpmath.mpc:
        # F(b) - F(a), the subtraction at the precision of the evaluation
        return _value(F.subs(x, b) - F.subs(x, a))

    assert abs(difference(-Rational(1, 1000), Rational(1, 1000))) < 1e-8
    # mpmath.quad of f at 30 digits over (-1, 1) and (0, 1)
    assert abs(difference(Integer(-1), Integer(1)) - mpmath.mpf('2.39026573179324476')) < 1e-15
    assert abs(difference(Integer(0), Integer(1)) - mpmath.mpf('1.72961253195441993')) < 1e-15
    # the derivative at a few points, by a central difference
    h = Rational(1, 10**12)
    for point in (Rational(-7, 3), Rational(1, 7), Rational(19, 10)):
        derivative = difference(point - h, point + h)/(2*mpmath.mpf(10)**-12)
        assert abs(derivative - _value(f.subs(x, point))) < 1e-9
    # the logarithms of linear polynomials x - c, c not real, do not jump
    # on the real line: their roots keep the complex form, which is shorter
    g = 1/(x**4 + x**3 + x**2 + x + 1)
    G = ratint(g, x)
    # (g is 1 - x + O(x**3) at 0: the integral over (-1/1000, 1/1000) is 1/500 + O(1e-9))
    assert abs(_value(G.subs(x, Rational(1, 1000)) - G.subs(x, -Rational(1, 1000))) - mpmath.mpf('0.002')) < 1e-8
    assert abs(_value(G.subs(x, 1) - G.subs(x, -1)) - mpmath.mpf('1.84074627734262876')) < 1e-15
