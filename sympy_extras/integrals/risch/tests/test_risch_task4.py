"""The Risch differential equation over monomials other than the primitive,
hyperexponential and hypertangent ones (linear monomials Dt == eta*t + beta,
the hypertangent monomials with sqrt(-1) in the field) and the special
denominator of the hypertangent case (sympy_extras.integrals.risch.specials).

Every solution is checked by substituting it into the equation with the
derivation of the tower, and the integrals by differentiation and
numerically with mpmath."""
from __future__ import annotations

from typing import Callable, Union

import mpmath
from pytest import raises

from sympy_extras.core import Derivative, I, Lambda, Rational
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Function
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import tan
from sympy_extras.integrals.risch.prde import limited_integrate_reduce, param_rischDE, prde_special_denom
from sympy_extras.integrals.risch.rde import bound_degree, rischDE, special_denom
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral, derivation,
                                                risch_integrate)
from sympy_extras.integrals.risch.specials import (SpecialPrime, degree_one_special_primes, linear_bound_degree,
                                                   linear_special_point, riccati_special_primes)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

x, t, th, i = Symbol('x'), Symbol('t'), Symbol('th'), Symbol('i')
X = TowerPoly.from_expr(1, x)
Fraction2 = tuple[TowerPoly, TowerPoly]


def P(e: Union[Expr, int]) -> TowerPoly:
    """A polynomial in ``t``."""
    return TowerPoly.from_expr(e, t)


def rde_rhs(f: Fraction2, y: Fraction2, DE: DifferentialExtension) -> Fraction2:
    """``Dy + f*y`` as a fraction."""
    (fa, fd), (ya, yd) = f, y
    num = (derivation(ya, DE)*yd - ya*derivation(yd, DE))*fd + fa*ya*yd
    return num.cancel(yd*yd*fd, include=True)


def solves(f: Fraction2, g: Fraction2, y: Fraction2, DE: DifferentialExtension) -> bool:
    """Whether ``Dy + f*y == g`` (exactly, in the tower)."""
    ha, hd = rde_rhs(f, y, DE)
    return (ha*g[1] - g[0]*hd).is_zero


def numerically_zero(F: Callable[[mpmath.mpc], mpmath.mpc]) -> bool:
    """``F`` vanishes at a positive, a negative and a complex point (30
    digits)."""
    with mpmath.workdps(30):
        return all(abs(F(mpmath.mpc(z))) < mpmath.mpf(10)**-20
                   for z in (mpmath.mpf('0.7'), mpmath.mpf('-1.3'), mpmath.mpc('0.4', '0.3')))


def test_tan_special_denominator_arctangent_part() -> None:
    # t == tan(x): y == (x + t)/(t**2 + 1) solves Dy + b*y == (x**2 + 2)/(x**2 + 1)
    # with b == -x/(x**2 + 1) + (2 + 1/(x**2 + 1))*t.  The leading coefficient
    # of y at t**2 + 1 is x + I, whose logarithmic derivative has the
    # imaginary part -1/(x**2 + 1), the derivative of an arc-tangent: the old
    # code asked whether alpha - 2*m*eta was a logarithmic derivative in k,
    # kept the denominator of y at 1 and raised NonElementaryIntegralException.
    DE = DifferentialExtension.manual([X, P(t**2 + 1)])
    b = (P(-x/(x**2 + 1) + (2 + 1/(x**2 + 1))*t), P(1))
    g = (P(x**2 + 2), P(x**2 + 1))
    assert rde_rhs(b, (P(x + t), P(t**2 + 1)), DE) == g
    y = rischDE(b[0], b[1], g[0], g[1], DE)
    assert solves(b, g, y, DE)
    assert special_denom(P(1), b[0], b[1], g[0], g[1], DE)[3] == P(t**2 + 1)

    # numerically, the solution found
    def F(z: mpmath.mpc) -> mpmath.mpc:
        def Y(w: mpmath.mpc) -> mpmath.mpc:
            return (w + mpmath.tan(w))/(mpmath.tan(w)**2 + 1)
        B = -z/(z**2 + 1) + (2 + 1/(z**2 + 1))*mpmath.tan(z)
        return mpmath.diff(Y, z) + B*Y(z) - (z**2 + 2)/(z**2 + 1)
    assert y == (P(t + x), P(t**2 + 1))
    assert numerically_zero(F)


def test_tan_special_denominator_false_nonelementary() -> None:
    # The same equation through risch_integrate: th == E(x) with
    # D(th) == b*th over Q(x, tan(x)); the integral of g*th is y*th, which
    # the old code reported as a NonElementaryIntegral.
    b = -x/(x**2 + 1) + (2 + 1/(x**2 + 1))*t
    fa = TowerPoly.from_expr((x**2 + 2)*th, th)
    fd = TowerPoly.from_expr(x**2 + 1, th)
    E = Function('E')
    DE = DifferentialExtension.manual([X, P(t**2 + 1), TowerPoly.from_expr(th*b, th)],
                                      Tfuncs=[Lambda(i, tan(i)), Lambda(i, E(i))], fa=fa, fd=fd)
    result = risch_integrate(fa.as_expr()/fd.as_expr(), x, extension=DE)
    assert not result.has(NonElementaryIntegral)
    # by differentiation, with E'(x) == b*E(x), divided by E(x)
    derivative = result.diff(x).subs(Derivative(E(x), x), b.subs(t, tan(x))*E(x))
    error = (derivative - (x**2 + 2)/(x**2 + 1)*E(x)).subs(E(x), 1)
    for point in (Rational(7, 10), Rational(-13, 10), Rational(2, 5) + 3*I/10):
        assert abs(complex(error.subs(x, point).evalf())) < 1e-12


def test_tan_with_sqrt_minus_one() -> None:
    # With I in the field t**2 + 1 == (t - I)*(t + I) and the special part of
    # the denominator is found at each factor; the old code took t**2 + 1 as
    # one prime, missed the pole of y == x/(t - I) and raised
    # NonElementaryIntegralException.
    DE = DifferentialExtension.manual([X, P(t**2 + 1)])
    primes = degree_one_special_primes(DE, P(I*t))
    assert [p.p for p in primes] == [P(t - I), P(t + I)]
    for b, y in [((P(x*t), P(1)), (P(x), P(t - I))), ((P(2*t + x), P(1)), (P(t + x), P(t - I)))]:
        g = rde_rhs(b, y, DE)
        found = rischDE(b[0], b[1], g[0], g[1], DE)
        assert solves(b, g, found, DE)


def test_linear_special_point() -> None:
    # Dt == eta*t + beta: t - a0 is special iff D(a0) == eta*a0 + beta
    DE = DifferentialExtension.manual([X, P(t + 1)])      # t == exp(x) - 1
    assert linear_special_point(DE) == RationalFunction.from_int(-1)
    DE = DifferentialExtension.manual([X, P(t + x)])      # t == exp(x) - x - 1
    assert linear_special_point(DE) == RationalFunction.from_expr(-x - 1)
    DE = DifferentialExtension.manual([X, P(t + 1/x)])    # t == exp(x)*Integral(exp(-x)/x)
    assert linear_special_point(DE) is None
    assert degree_one_special_primes(DE) == []
    DE = DifferentialExtension.manual([X, P(-t/x + 1/x**2)])  # t == log(x)/x
    assert linear_special_point(DE) is None
    # the special prime of a linear monomial
    DE = DifferentialExtension.manual([X, P(t + x)])
    (p,) = degree_one_special_primes(DE)
    assert p.p == P(t + x + 1) and p.lam == RationalFunction.from_int(1)
    raises(ValueError, lambda: SpecialPrime(RationalFunction.from_int(0), DE))


def test_other_linear_rischDE() -> None:
    # The old code raised NotImplementedError in special_denom() for every
    # linear monomial which is neither primitive nor hyperexponential.
    # Dt == t + 1/x (no special polynomial): Dy + t*y == g, y == t**2 + x
    DE = DifferentialExtension.manual([X, P(t + 1/x)])
    f = (P(t), P(1))
    g = rde_rhs(f, (P(t**2 + x), P(1)), DE)
    y = rischDE(f[0], f[1], g[0], g[1], DE)
    assert solves(f, g, y, DE) and y == (P(t**2 + x), P(1))
    # Dt == t + 1 (t + 1 special): poles at t + 1
    DE = DifferentialExtension.manual([X, P(t + 1)])
    for f, yy in [((P(t**2), P(1)), (P(t + x), P((t + 1)**2))),
                  ((P(t**2 + 2*t), P(1)), (P(x*t + 3), P(t + 1)))]:
        g = rde_rhs(f, yy, DE)
        y = rischDE(f[0], f[1], g[0], g[1], DE)
        assert solves(f, g, y, DE)
    # Dy + t**2*y == t - 1: the only solutions have a pole at t + 1 although
    # g has none (the leading coefficients cancel there: -b(-1) - (-1)*1 == 0)
    f, g = (P(t**2), P(1)), (P(t - 1), P(1))
    y = rischDE(f[0], f[1], g[0], g[1], DE)
    assert y == (P(1), P(t + 1)) and solves(f, g, y, DE)


def test_other_linear_degree_bound() -> None:
    # t == log(x)/x: Dt == -t/x + 1/x**2.  D(x*t) == 1/x lowers the degree:
    # the bound max(0, deg(c) - deg(a)) of a hyperexponential monomial is 0
    # for t*Dq + q == (x + 1/x)*t, whose solution x*t has degree 1.
    DE = DifferentialExtension.manual([X, P(-t/x + 1/x**2)])
    assert linear_bound_degree(P(t), P(1), 1, DE) == 1
    assert bound_degree(P(t), P(1), P((x + 1/x)*t), DE) == 1
    # Dy + y/t == x + 1/x through rischDE (normal_denom gives a == t)
    f, g = (P(1), P(t)), (P(x**2 + 1), P(x))
    y = rischDE(f[0], f[1], g[0], g[1], DE)
    assert y == (P(x*t), P(1)) and solves(f, g, y, DE)
    # with t - a0 special the bound is that of the hyperexponential monomial
    # t + 1: deg(q) <= deg(c) - max(deg(a), deg(b))
    DE = DifferentialExtension.manual([X, P(t + 1)])
    assert bound_degree(P(1), P(t), P(t**3), DE) == 2
    # deg(b) > deg(a): deg(q) == deg(c) - deg(b)
    DE = DifferentialExtension.manual([X, P(t + 1/x)])
    assert bound_degree(P(1), P(t**2), P(t**5), DE) == 3


def test_other_linear_parametric() -> None:
    # Dy + t*y == c1*t + c2*g2 with g2 == D(t + x) + t*(t + x): y == c1 + c2*(t + x)
    DE = DifferentialExtension.manual([X, P(t + 1/x)])
    g2 = rde_rhs((P(t), P(1)), (P(t + x), P(1)), DE)
    h, A = param_rischDE(P(t), P(1), [(P(t), P(1)), g2], DE)
    assert len(h) == 2 and A.rank() == 2
    for k, rhs in enumerate([(P(t), P(1)), g2]):
        # the solution for ci == 1, the other 0
        null = [w for w in A.nullspace() if not w.element(k).is_zero and w.element(1 - k).is_zero]
        assert null
        w = null[0]
        y = RationalFunction.from_int(0)
        for j, (ha, hd) in enumerate(h):
            y = y + w.element(2 + j)*ha.as_element()/hd.as_element()
        y = y/w.element(k)
        ya = TowerPoly.from_element_strict(y.numerator(), t)
        yd = TowerPoly.from_element_strict(y.denominator(), t)
        assert solves((P(t), P(1)), rhs, (ya, yd), DE)
    # the special part of the denominator in the parametric problem: Dt == t + 1
    DE = DifferentialExtension.manual([X, P(t + 1)])
    A_, B_, G_, hs = prde_special_denom(P(1), P(t**2), P(1), [(P(t - 1), P(1))], DE)
    assert hs == P(t + 1)


def test_other_linear_limited_integrate_reduce() -> None:
    # The old code raised NotImplementedError for any linear monomial which
    # is neither primitive nor hyperexponential.  f == D(t**2) + 3*t:
    # p == v*h == t**2 must be of degree at most N.
    DE = DifferentialExtension.manual([X, P(t + 1/x)])
    f = rde_rhs((P(0), P(1)), (P(t**2), P(1)), DE)
    fa, fd = (f[0] + P(3*t)*f[1]), f[1]
    a, b, h, N, g, V = limited_integrate_reduce(fa, fd, [(P(t), P(1))], DE)
    assert h == P(1) and N >= 2


def test_nonlinear_unknown_specials() -> None:
    # A nonlinear monomial whose special polynomials are not known still
    # raises NotImplementedError (no denominator is guessed): Dt == t**3 +
    # 1/x is not a Riccati monomial, its coefficients are not constant, and
    # the conditions at infinity of specials.no_algebraic_solution_orbits
    # prove nothing (a coefficient which is not a polynomial).
    # (Dt == t**2 + x, the Riccati equation of Airy's, has no special
    # polynomial since round 29, task R1: test_round29_R1.py; Dt == t**3 + x,
    # the example here before, none since round 30, task K1:
    # test_round30_K1.py; Dt == t**3 + x*t + 1, none since round 32, task
    # RX: test_round32_RX.py.)
    for d in (t**3 + 1/x,):
        DE = DifferentialExtension.manual([X, P(d)])
        raises(NotImplementedError, lambda: special_denom(P(1), P(t), P(1), P(1), P(1), DE))
        raises(NotImplementedError, lambda: limited_integrate_reduce(P(t), P(1), [(P(1), P(1))], DE))


def test_riccati_special_primes() -> None:
    # t == tanh(x): Dt == 1 - t**2, Sirr == {t - 1, t + 1}
    DE = DifferentialExtension.manual([X, P(1 - t**2)])
    assert sorted(str(p.p) for p in riccati_special_primes(DE)) == [str(P(t + 1)), str(P(t - 1))]
    # Dt == -t**2 + x**2 + 1: the rational solution x of the Riccati
    # equation, found by Kovacic's algorithm; t - x is the only special
    # polynomial (D(sigma) == 2*x*sigma + 1 has no rational solution)
    DE = DifferentialExtension.manual([X, P(-t**2 + x**2 + 1)])
    assert [p.p for p in riccati_special_primes(DE)] == [P(t - x)]
    # t == 1 + 1/log(x): Dt == -(t - 1)**2/x, t - 1 of the second kind
    # (D(1/(t - 1)) == 1/x: the order at t - 1 rises under D)
    DE = DifferentialExtension.manual([X, P(-(t - 1)**2/x)])
    assert DE.case == 'other_nonlinear'
    raises(NotImplementedError, lambda: riccati_special_primes(DE))


def test_riccati_rischDE() -> None:
    # The old code raised NotImplementedError in special_denom() for every
    # nonlinear monomial other than the hypertangent ones.
    DE = DifferentialExtension.manual([X, P(1 - t**2)])
    cases = [((P(t**3), P(1)), (P(x), P(t - 1))),
             ((P(x*t**2), P(1)), (P(t + x), P((t - 1)*(t + 1)**2))),
             ((P(t**2), P(1)), (P(1), P(t + 1)))]
    for f, yy in cases:
        g = rde_rhs(f, yy, DE)
        y = rischDE(f[0], f[1], g[0], g[1], DE)
        assert solves(f, g, y, DE)
    # Dy + (t**2 + t + 2)*y == t + 1: no polynomial solution (deg(b*y) >
    # deg(Dy)) and g has no pole, but the leading coefficients cancel at
    # t + 1 (-b(-1) - n*2 == 0 for n == -1): y == 1/(t + 1)
    f, g = (P(t**2 + t + 2), P(1)), (P(t + 1), P(1))
    y = rischDE(f[0], f[1], g[0], g[1], DE)
    assert y == (P(1), P(t + 1)) and solves(f, g, y, DE)
    DE = DifferentialExtension.manual([X, P(-t**2 + x**2 + 1)])
    f = (P(t**3), P(1))
    g = rde_rhs(f, (P(x), P(t - x)), DE)
    y = rischDE(f[0], f[1], g[0], g[1], DE)
    assert y == (P(x), P(t - x)) and solves(f, g, y, DE)
    # the parametric special denominator and the limited integration
    # reduction over t == tanh(x)
    DE = DifferentialExtension.manual([X, P(1 - t**2)])
    hs = prde_special_denom(P(1), P(t**2 + t + 2), P(1), [(P(t + 1), P(1))], DE)[3]
    assert hs == P(t + 1)
    basis, _ = param_rischDE(P(t**2 + t + 2), P(1), [(P(t + 1), P(1))], DE)
    assert basis == [(P(1), P(t + 1))]
    f = rde_rhs((P(0), P(1)), (P(x), P(t - 1)), DE)
    reduced = limited_integrate_reduce(f[0], f[1], [(P(1), P(1))], DE)
    assert reduced[2] == P(t - 1)
