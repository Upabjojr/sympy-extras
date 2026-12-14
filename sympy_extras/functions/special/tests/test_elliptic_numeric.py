"""Regression tests of the numerical values of the elliptic integral of
the third kind at complex arguments.

The bug: the case ``-8 < a < 0`` of the integral of
``sqrt(t**3 - a)/(t + 2)**3`` over ``(1, oo)``, written with
``(-a)**(1/3)``, did not take the value ``a = 1`` in minutes. Its
elliptic integrals are then at a characteristic ``n > 1`` and a
parameter with imaginary parts of rounding noise, at an amplitude with
``m*sin(phi)**2 = 1``; mpmath integrates ``R_J`` numerically there, on a
path ``1e-49`` away from a pole or a branch point, and every product
which held such a node evaluated it at 160 bits to know its sign,
whether it was asked or not (``is_commutative`` filled all the facts)."""
from __future__ import annotations

import time

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import asin, elliptic_pi
from sympy_extras.functions.special.elliptic_integrals import carlson_rj, third_kind_value

x = Symbol('x')


def test_third_kind_next_to_the_cut_of_the_characteristic() -> None:
    # n = 1.866... - 1e-49*I, m = 0.933... + 1e-48*I: minutes at 160 bits (the path of mpmath's integral
    # passed 1e-49 away from the pole), 0.94 s at 53 bits
    with mpmath.workprec(160):
        n = mpmath.mpc(1 + mpmath.sqrt(3)/2, mpmath.mpf(10)**-49)
        m = mpmath.mpc((2 + mpmath.sqrt(3))/4, mpmath.mpf(10)**-48)
        start = time.perf_counter()
        value = third_kind_value(n, None, m)
        assert time.perf_counter() - start < 5
        # the value on the side of the cut n > 1 where the imaginary part of n is negative, which is the one at
        # the real n, of mpmath too: R_J(0, 1 - m, 1, p) at p = 1 - n + 0*I, above the negative axis
        above = third_kind_value(n.real + mpmath.mpc(0, mpmath.mpf(10)**-20), None, m.real)
        below = third_kind_value(n.real - mpmath.mpc(0, mpmath.mpf(10)**-20), None, m.real)
        assert abs(value - below) < mpmath.mpf(10)**-18 and abs(value - above) > 1
        assert abs(value - third_kind_value(mpmath.mpc(n.real), None, mpmath.mpc(m.real))) < mpmath.mpf(10)**-40
        # against mpmath, where its integral has room: p = 1 - n at 1e-3 from the negative axis
        for shift in (mpmath.mpf(10)**-3, -mpmath.mpf(10)**-3):
            ours = third_kind_value(n.real + mpmath.mpc(0, shift), None, m.real)
            with mpmath.workprec(60):
                theirs = mpmath.ellippi(n.real + mpmath.mpc(0, shift), m.real)
            assert abs(ours - theirs) < mpmath.mpf(10)**-13, shift


def test_third_kind_at_the_branch_point_of_the_amplitude() -> None:
    # m*sin(phi)**2 = 1 up to the rounding: 1 - m*s**2 was 1e-49*(a + b*I), a branch point of the integrand
    # next to the start of the path, and the integral took a minute at 160 bits
    with mpmath.workprec(160):
        m = mpmath.mpc((2 + mpmath.sqrt(3))/4)
        phi = mpmath.asin(1/mpmath.sqrt(m)) + mpmath.mpc(0, mpmath.mpf(10)**-49)
        for n in (mpmath.mpc(0.5), mpmath.mpc(1 + mpmath.sqrt(3)/2)):
            start = time.perf_counter()
            value = third_kind_value(n, phi, m)
            assert time.perf_counter() - start < 10, n
            # the integral of Legendre's form over (0, 1/sqrt(m)), cut at 1 where sqrt(1 - t**2) becomes
            # imaginary; the side of the cuts is the one of mpmath for real arguments (c**2 < 0 real: +0*I),
            # and the pole of n > 1 at 1/sqrt(n) < 1 is passed in the complex plane
            top = (1/mpmath.sqrt(m)).real

            def integrand(t: mpmath.mpc) -> mpmath.mpc:
                return 1/((1 - n*t**2)*mpmath.sqrt(1 - t**2)*mpmath.sqrt(1 - m*t**2))

            with mpmath.workprec(100):
                candidates = []
                for pole_side in (mpmath.mpc(0, 0.2), mpmath.mpc(0, -0.2)):
                    first = mpmath.quad(integrand, [0, 0.5 + pole_side, 1]) if n.real > 1 \
                        else mpmath.quad(integrand, [0, 1])
                    second = mpmath.quad(lambda t: 1/((1 - n*t**2)*mpmath.sqrt(t**2 - 1)*mpmath.sqrt(1 - m*t**2)),
                                         [1, top])
                    candidates.extend([first + mpmath.mpc(0, 1)*second, first - mpmath.mpc(0, 1)*second])
                # (the quadrature has 15 digits next to its singular end; the candidates differ by more than 1)
                assert min(abs(value - c) for c in candidates) < mpmath.mpf(10)**-12, (n, value, candidates)


def test_third_kind_values_are_those_of_mpmath() -> None:
    # Carlson's algorithm where mpmath integrates (real x, y, z and any p; elsewhere after a check at 53 bits):
    # the same values, to the accuracy of mpmath's integral (6e-26 at 110 bits, 1e-33 at 45 digits, where the
    # algorithm has all of them: both compared with the values at 70 digits)
    incomplete = [(mpmath.mpc(0.75), mpmath.mpc(-1.75), mpmath.mpc(1.75)), (mpmath.mpc(3), mpmath.mpc(1), mpmath.mpc(0.5)),
                  (mpmath.mpc(0.25, 1), mpmath.mpc(1, 0.5), mpmath.mpc(0.5, -1)),
                  (mpmath.mpc(3), mpmath.mpc(4.5), mpmath.mpc(0.5)), (mpmath.mpc(0.3), mpmath.mpc(0.7), mpmath.mpc(0.6)),
                  (mpmath.mpc(1.5, -0.5), mpmath.mpc(1.25, -0.25), mpmath.mpc(-0.75, 0.5))]
    # (the complete integrals of n > 1 or complex n take mpmath seconds each: two of them, at 53 bits)
    complete = [(mpmath.mpc(2.5, 1), None, mpmath.mpc(0.25)), (mpmath.mpc(1.75), None, mpmath.mpc(-2.5))]
    # (the amplitude 4.5 takes mpmath 7 s at 53 bits and 2 s at 110, the first point 2 s at 110)
    for prec, points in ((53, incomplete[:3] + incomplete[4:] + complete), (110, incomplete[1:])):
        with mpmath.workprec(prec):
            for n, phi, m in points:
                ours = third_kind_value(n, phi, m)
                theirs = mpmath.ellippi(n, m) if phi is None else mpmath.ellippi(n, phi, m)
                assert abs(ours - theirs) <= mpmath.mpf(2)**(-min(prec, 80) + 14)*max(1, abs(theirs)), (prec, n, phi, m)
    # the special values are mpmath's
    with mpmath.workprec(80):
        assert third_kind_value(mpmath.mpc(0), None, mpmath.mpc(0.5)) == mpmath.ellipk(0.5)
        assert third_kind_value(mpmath.mpc(0.5), mpmath.mpc(0), mpmath.mpc(0.5)) == 0
        assert mpmath.isinf(third_kind_value(mpmath.mpc(1), None, mpmath.mpc(0.5)))


def test_carlson_algorithm_is_checked_where_it_is_not_proved() -> None:
    # x below the negative axis with p < 0: the duplication takes a wrong branch (-2.89 + 8.79*I for
    # -2.73 - 7.74*I); the check at 53 bits finds it and the value is the one of mpmath's integral
    with mpmath.workprec(100):
        args = (mpmath.mpc(-0.5, -0.01), mpmath.mpc(0.3), mpmath.mpc(1), mpmath.mpc(-1))
        wrong = mpmath.elliprj(*args, integration=0)
        right = mpmath.elliprj(*args)
        assert abs(wrong - right) > 1
        assert abs(carlson_rj(*args) - right) < mpmath.mpf(10)**-25
        # real x, y, z and p on either side of its cut, and on it: no integral, mpmath's values
        for p in (mpmath.mpc(-1.25, 0.5), mpmath.mpc(-1.25, -0.5), mpmath.mpc(-1.25), mpmath.mpc(-0.04)):
            real = (mpmath.mpc(0.5), mpmath.mpc(0.75), mpmath.mpc(1.5), p)
            assert abs(carlson_rj(*real) - mpmath.elliprj(*real)) < mpmath.mpf(10)**-16, p
    with mpmath.workprec(53):
        # (one of them zero: mpmath's integral takes seconds)
        real = (mpmath.mpc(0), mpmath.mpc(0.75), mpmath.mpc(1.5), mpmath.mpc(-1.25))
        with mpmath.workprec(110):
            ours = carlson_rj(*real)
        assert abs(ours - mpmath.elliprj(*real)) < mpmath.mpf(10)**-12


def test_numerical_node_in_a_product_and_its_value() -> None:
    # the node of the substitution a = 1 in the case a < 0: built and multiplied at once, and its value at
    # 30 digits in seconds
    n = 1 + sqrt(3)/2
    m = (2 + sqrt(3))/4
    start = time.perf_counter()
    node = elliptic_pi(n, m)
    product = (x*node*sqrt(3)).subs(x, Integer(2)) + Rational(1, 3)*elliptic_pi(Rational(1, 2), asin(Rational(1, 3)), m)
    value = numeric_value(product, 120)
    assert time.perf_counter() - start < 10
    assert value is not None
    with mpmath.workprec(120):
        n_, m_ = 1 + mpmath.sqrt(3)/2, (2 + mpmath.sqrt(3))/4
        expected = 2*mpmath.sqrt(3)*(mpmath.elliprf(0, 1 - m_, 1) + n_*mpmath.elliprj(0, 1 - m_, 1, 1 - n_, integration=0)/3) \
            + mpmath.ellippi(0.5, mpmath.asin(mpmath.mpf(1)/3), m_)/3
        assert abs(value - expected) < mpmath.mpf(10)**-30
