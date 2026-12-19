"""Regressions of the audit of 2026-12-17: values of the special functions
which disagreed with the numerical value of the unevaluated node, or with
the value before a rewrite. The expected values are those of mpmath at the
same point, or of an integral or a series written out here."""
from __future__ import annotations

from typing import Callable

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core.evalf import to_complex
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand_func
from sympy_extras.core.numbers import zoo
from sympy_extras.functions import (AssocLegendre, Beta, BesselK, Binomial, ChebyshevU, DirichletEta, Ei, EllipticPi,
                                    Expint, Gamma, Jacobi, Laguerre, SiNode, UpperGamma, YnmNode, Ynm, Zeta,
                                    assoc_legendre, besseli, besselj, besselk, bessely, Ci, Chi, dirichlet_eta,
                                    elliptic_pi, erf, exp_polar, expint, jacobi, jn, log, lowergamma, Shi, Si,
                                    unbranched_argument, uppergamma, zeta)
from sympy_extras.functions.special.bessel import BesselI, BesselJ, SphericalJ
from sympy_extras.functions.special.error_functions import EiNode, ShiNode

HALF = Rational(1, 2)
THIRD = Rational(1, 3)


def close(e: Expr, value: complex, tolerance: float = 1e-12) -> bool:
    return abs(to_complex(e) - complex(value)) < tolerance * (1 + abs(complex(value)))


def test_third_kind_of_parameter_zero() -> None:
    # atan(sqrt(1 - n)*tan(z))/sqrt(1 - n) is the integral for abs(z) < pi/2 only: elliptic_pi(1/3, 2, 0)
    # was -1.298..., a period less (SymPy too)
    for z in (Integer(1), Integer(2), Integer(-8), Integer(5)):
        for n in (THIRD, Integer(-2)):
            expected = mpmath.quad(lambda t: 1/(1 - complex(to_complex(n)).real*mpmath.sin(t)**2),
                                   mpmath.linspace(0, to_complex(z).real, 9))
            assert close(elliptic_pi(n, z, Integer(0)), expected), (n, z)
    x = Symbol('x')
    assert elliptic_pi(THIRD, x, Integer(0)) == EllipticPi(THIRD, x, Integer(0))
    assert close(elliptic_pi(THIRD, 2 + I, Integer(0)), to_complex(EllipticPi(THIRD, 2 + I, Integer(0))))


def test_expint_at_zero() -> None:
    # the integral of t**(-nu) over (1, oo) was nan at nu = 3/2 (SymPy too)
    nu = Symbol('nu')
    p = Symbol('p', positive=True)
    assert expint(Rational(3, 2), Integer(0)) == 2
    assert expint(Integer(4), Integer(0)) == THIRD
    assert expint(1 + p, Integer(0)) == 1/p
    assert expint(HALF, Integer(0)) == zoo
    assert expint(nu, Integer(0)) == Expint(nu, Integer(0))


def test_infinite_values_have_no_number() -> None:
    # mpmath gives gamma(-1/2) for uppergamma(-1/2, 0) and zeta(3/2) for zeta(3/2, 0), both infinite
    assert not UpperGamma(-HALF, Integer(0)).evalf().is_Float
    assert not Zeta(Rational(3, 2), Integer(0)).evalf().is_Float
    assert not DirichletEta(Rational(3, 2), Integer(-1)).evalf().is_Float


def test_zeta_at_a_nonpositive_integer_parameter() -> None:
    # the terms (a + k)**(-s) are finite for re(s) < 0: zeta(-1/2, -1) was nan (SymPy too)
    assert close(zeta(-HALF, Integer(-1)), mpmath.zeta(-0.5) + 1j)
    assert close(zeta(-HALF, Integer(0)), mpmath.zeta(-0.5))
    assert close(dirichlet_eta(-HALF, Integer(-1)), 1j + mpmath.altzeta(-0.5))


def test_eta_at_one_is_the_difference_of_two_poles() -> None:
    # the numerical value of dirichlet_eta(1, 1/2) was 0
    assert close(DirichletEta(Integer(1), HALF), mpmath.pi/2)


def test_orders_which_are_no_integers_keep_their_sign() -> None:
    # (-1)**m*factorial(n - m)/factorial(n + m) holds for an integer order m: assoc_legendre(-1/2, -1/2, 1 + I)
    # was zoo, assoc_legendre(3/2, -1/2, -2) and Ynm(3, -1/2, 1, 1) other numbers (SymPy too)
    assert assoc_legendre(-HALF, -HALF, 1 + I) == AssocLegendre(-HALF, -HALF, 1 + I)
    assert assoc_legendre(Rational(3, 2), -HALF, Integer(-2)) == AssocLegendre(Rational(3, 2), -HALF, Integer(-2))
    assert Ynm(Integer(3), -HALF, Integer(1), Integer(1)) == YnmNode(Integer(3), -HALF, Integer(1), Integer(1))
    assert close(Ynm(Integer(3), Integer(-2), Integer(1), Integer(1)), mpmath.spherharm(3, -2, 1, 1))


def test_jacobi_of_opposite_parameters() -> None:
    # written with assoc_legendre, of which the factor (1 + x)**(3/4) is 0 at x = -1 where the other is infinite:
    # jacobi(4, 3/2, -3/2, -1) was 0 (SymPy too)
    x = Symbol('x')
    three_halves = Rational(3, 2)
    assert jacobi(Integer(4), three_halves, -three_halves, Integer(-1)) == Rational(-5, 128)
    assert jacobi(Integer(4), three_halves, -three_halves, x).subs(x, -1) == Rational(-5, 128)
    assert jacobi(Integer(0), Integer(1), Integer(-1), x) == 1
    for value in (Rational(1, 3), Integer(3), -2 + I):
        for degree, a in ((4, three_halves), (3, Integer(1)), (2, -HALF)):
            expected = mpmath.jacobi(degree, to_complex(a).real, -to_complex(a).real, to_complex(value))
            assert close(jacobi(Integer(degree), a, -a, value), expected), (degree, a, value)
    # a degree which is no integer, beyond the cuts
    assert jacobi(I, three_halves, -three_halves, Integer(3)) == Jacobi(I, three_halves, -three_halves, Integer(3))


def test_values_which_are_exactly_zero() -> None:
    # mpmath raises ValueError ("hypsum() failed to converge") where the hypergeometric sum cancels
    for e in (besselk(Rational(-3, 2), Integer(-1)), BesselK(Rational(3, 2), Integer(-1)),
              ChebyshevU(Integer(2), HALF), Laguerre(Integer(1), Integer(1)),
              Jacobi(Integer(3), Integer(4), Integer(4), Integer(0))):
        assert to_complex(e) == 0, e


def test_numbers_of_the_nodes_follow_the_values() -> None:
    # laguerre(-1, 2) is exp(2) and binomial(-1, -1) is 0 by evaluation, the nodes had the values 0 and 1
    assert close(Laguerre(Integer(-1), Integer(2)), mpmath.e**2)
    assert close(Laguerre(Integer(-3), Integer(2)), mpmath.e**2*mpmath.laguerre(2, 0, -2))
    assert to_complex(Binomial(Integer(-1), Integer(-1))) == 0


def test_beta_of_one_argument_in_gamma() -> None:
    # ValueError: not enough values to unpack
    x = Symbol('x')
    assert Beta(x).rewrite(Gamma).subs(x, 3) == Rational(1, 30)


@pytest.mark.parametrize('z', [Integer(-2), -2 + I, -1 - 2*I, 2*I, -3*I, Integer(3), 1 + I])
def test_polar_rewrites_keep_the_value(z: Expr) -> None:
    # the rewrites multiply the argument by exp_polar(+-I*pi) or exp_polar(+-I*pi/2), and the numerical value
    # forgot the sheet: Ci(-2).rewrite(expint) was 0.42298 without I*pi, besseli(1/3, -2).rewrite(besselj) ...
    for f in (Ci, Chi, Si, Shi):
        for target in (Expint, EiNode, UpperGamma):
            assert close(f(z).rewrite(target), to_complex(f(z))), (f, target)
    for other in (Expint, UpperGamma, SiNode):
        assert close(Ei(z).rewrite(other), to_complex(Ei(z))), other
    for nu in (THIRD, -2 * THIRD, I, Integer(2)):
        assert close(besseli(nu, z).rewrite(BesselJ), to_complex(besseli(nu, z))), nu
        assert close(besseli(nu, z).rewrite(SphericalJ), to_complex(besseli(nu, z))), nu
        assert close(besselj(nu, z).rewrite(BesselI), to_complex(besselj(nu, z))), nu


def test_values_on_the_sheets() -> None:
    # the series in powers of z times exp(a*log(z)) or plus log(z), with the logarithm log(2) + 2*pi*I of the sheet
    # (an integer order as the limit of the orders next to it)
    with mpmath.workdps(120):
        logarithm = mpmath.log(2) + 2j*mpmath.pi

    def lower(a: mpmath.mpf) -> mpmath.mpc:
        return mpmath.exp(a*logarithm)*mpmath.fsum((-2)**k/(mpmath.factorial(k)*(a + k)) for k in range(120))

    def upper(a: mpmath.mpf) -> mpmath.mpc:
        return mpmath.gamma(a) - lower(a)

    def first(nu: mpmath.mpf, sign: int) -> mpmath.mpc:
        return mpmath.exp(nu*(logarithm - mpmath.log(2)))*mpmath.rgamma(nu + 1)*mpmath.hyp0f1(nu + 1, sign)

    def second(nu: mpmath.mpf) -> mpmath.mpc:
        return (first(nu, -1)*mpmath.cospi(nu) - first(-nu, -1))/mpmath.sinpi(nu)

    def modified(nu: mpmath.mpf) -> mpmath.mpc:
        return mpmath.pi/2*(first(-nu, 1) - first(nu, 1))/mpmath.sinpi(nu)

    with mpmath.workdps(120):
        third, near = mpmath.mpf(1)/3, mpmath.mpf(10)**-20
        cases: list[tuple[Callable[[Expr], Expr], mpmath.mpc]] = [
            (log, logarithm), (Ei, mpmath.ei(2) + 2j*mpmath.pi), (Ci, mpmath.ci(2) + 2j*mpmath.pi),
            (Chi, mpmath.chi(2) + 2j*mpmath.pi),
            (lambda z: expint(Integer(1), z), upper(near)),
            (lambda z: expint(Integer(3), z), mpmath.exp((2 + near)*logarithm)*upper(-2 - near)),
            (lambda z: expint(THIRD, z), mpmath.exp(-2*third*logarithm)*upper(2*third)),
            (lambda z: uppergamma(THIRD, z), upper(third)), (lambda z: uppergamma(Integer(0), z), upper(near)),
            (lambda z: lowergamma(THIRD, z), lower(third)),
            (lambda z: besselj(THIRD, z), first(third, -1)), (lambda z: besseli(THIRD, z), first(third, 1)),
            (lambda z: jn(THIRD, z), mpmath.sqrt(mpmath.pi/2)*mpmath.exp(-logarithm/2)*first(third + 0.5, -1)),
            (lambda z: bessely(THIRD, z), second(third)), (lambda z: besselk(THIRD, z), modified(third)),
            (lambda z: bessely(Integer(2), z), second(2 + near)), (lambda z: besselk(Integer(1), z), modified(1 + near))]
        for k, (g, expected) in enumerate(cases):
            # 2*exp_polar(2*I*pi), and another form of it which no constructor takes apart
            for w in (2*exp_polar(2*I*pi), Integer(-2)*exp_polar(I*pi)):
                assert close(g(w), expected), (k, w)


def test_argument_of_a_product_of_numbers() -> None:
    # 3*pi/2, the sum of the arguments of -3 and I (SymPy too)
    assert unbranched_argument(-3*I) == -pi/2
    assert unbranched_argument(-3*I*exp_polar(-I*pi/2)) == -pi


def test_expand_func_of_the_exponential_integral() -> None:
    # the rewrites of Ei at the polar argument of E1(x) = -Ei(x*exp_polar(-I*pi)) - I*pi
    for s in (Symbol('x'), Symbol('r', real=True), Symbol('p', positive=True)):
        for nu in (1, 3):
            e = expint(Integer(nu), s)
            for value in (THIRD, Integer(2)) if s.is_positive else (THIRD, Integer(2), Integer(-2)):
                assert close(expand_func(e).subs(s, value), to_complex(e.subs(s, value))), (e, value)
    for z in (Integer(2), THIRD, -2 + I):
        assert close(expand_func(expint(Integer(1), z)), to_complex(expint(Integer(1), z)))


def test_ei_of_a_real_symbol() -> None:
    # Ei(x) is real on the negative axis, the rewrites were off by I*pi there (SymPy too)
    x = Symbol('x', real=True)
    g = Symbol('g', negative=True)
    for target in (SiNode, Expint, UpperGamma):
        for value in (-3, -HALF, 2):
            assert close(Ei(x).rewrite(target).subs(x, value), mpmath.ei(to_complex(Integer(1)*value).real)), target
    assert Ei(g).rewrite(Expint) == -expint(Integer(1), -g)
    for f in (Shi, Chi, Si, Ci):
        for other in (EiNode, Expint, UpperGamma):
            for value in (-3, -HALF, 2):
                # (Shi(x) and Chi(x) in Ei were off by I*pi/2 for a negative x)
                at = Integer(1)*value
                assert close(f(x).rewrite(other).subs(x, at), to_complex(f(at))), (f(x), other, value)


def test_ei_of_a_complex_symbol() -> None:
    # audit of 2026-12-19: for a symbol with no assumption the rewrites were the forms of a number off the negative
    # axis, Ei(x).rewrite(Shi) was Chi(x) + Shi(x) (I*pi too much at x = -3), Ei(x).rewrite(expint) and
    # rewrite(uppergamma) -expint(1, x*exp_polar(I*pi)) - I*pi, Shi(x).rewrite(Ei) and Chi(x).rewrite(Ei) were off by
    # -I*pi/2 and I*pi/2 at a negative x (SymPy too)
    x = Symbol('x')
    for value in (Integer(-3), -HALF, Integer(2), -2 + I, 1 - 3*I, 3*I, -2*I):
        for target in (SiNode, ShiNode, Expint, UpperGamma):
            assert close(Ei(x).rewrite(target).subs(x, value), to_complex(Ei(value))), (target, value)
        for f in (Shi, Chi, Si, Ci):
            assert close(f(x).rewrite(EiNode).subs(x, value), to_complex(f(value))), (f, value)
    assert close(Ei(x).rewrite(ShiNode).subs(x, Integer(-3)), mpmath.ei(-3))
    assert close(Chi(x).rewrite(EiNode).subs(x, Integer(-3)), mpmath.chi(-3))
    # a positive symbol keeps SymPy's forms
    p = Symbol('p', positive=True)
    assert Ei(p).rewrite(ShiNode) == Chi(p) + Shi(p)


def test_rewrites_of_nested_functions_keep_the_value() -> None:
    # arguments of which no fact tells the sign, and which contain polar numbers inside another function
    v = Rational(-9, 16) + 3*I/8
    for e in (Ei(-1/Shi(Integer(1))**2), Shi(erf(v)), Ci(-3*I*Shi(Integer(1))), Chi(v*Shi(Integer(1))), Ei(erf(Integer(-3)))):
        for target in (Expint, UpperGamma):
            assert close(e.rewrite(target), to_complex(e)), (e, target)


def test_a_polar_factor_distributed_over_a_sum() -> None:
    # -2 - pi times exp_polar(I*pi) is on the sheet 1 as the sum of the products
    a, b = Symbol('a'), Symbol('b')
    e = expint(Integer(1), a*exp_polar(I*pi) + b*exp_polar(I*pi)).subs({a: Integer(-2), b: -pi})
    assert close(e, mpmath.e1(2 + mpmath.pi) - 2j*mpmath.pi)
