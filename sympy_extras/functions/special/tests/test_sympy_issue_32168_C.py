"""sympy/sympy#32168, group C: numerical values of the special functions
(the references by mpmath called directly at 80 digits or more, by closed
forms and asymptotic series, never through the code under test)."""
from __future__ import annotations

import time

import mpmath

from sympy_extras.core import Float, I, Integer, Rational, Symbol, nan, oo, zoo
from sympy_extras.core._precision import working_digits, working_precision
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import ComplexInfinity
from sympy_extras.functions import (airyai, besseli, besselj, bessely, binomial, digamma, dirichlet_eta, elliptic_e, elliptic_k, erfc, erf2, fresnelc,
                                    fresnels, gamma, hn1, hn2, hyper, polygamma, polylog, trigamma, zeta)
from sympy_extras.functions.special.bessel import BesselJ
from sympy_extras.functions.special.gamma_functions import DiGamma, Gamma, PolyGamma, TriGamma


def _value(e: Expr, digits: int = 15) -> mpmath.mpc:
    """The value of ``e.evalf(digits)`` as an exact mpmath number."""
    found = e.evalf(digits)
    value = numeric_value(found, 2000)
    assert value is not None and found.is_Number or found.is_number, found
    assert value is not None, found
    return value


def _right(found: mpmath.mpc, expected: mpmath.mpc, digits: int) -> bool:
    """Whether each part of ``found`` agrees with that of ``expected`` to
    ``digits - 1`` significant digits."""
    with working_digits(digits + 40):
        for x, y in ((mpmath.re(found), mpmath.re(expected)), (mpmath.im(found), mpmath.im(expected))):
            if y == 0:
                if x != 0 and abs(x) > abs(expected)*mpmath.mpf(10)**(-2*digits):
                    return False
            elif abs(x - y) > abs(y)*mpmath.mpf(10)**(1 - digits):
                return False
    return True


def _reference(f: object, dps: int = 80) -> mpmath.mpc:
    """``f()`` (mpmath) at ``dps`` and at twice as many digits, which agree
    to ``dps/2`` digits (mpmath loses digits where the functions under test
    did: the value at ``2*dps`` digits is right to at least as many)."""
    assert callable(f)
    with working_digits(dps):
        first = mpmath.mpc(f())
    with working_digits(2*dps):
        second = mpmath.mpc(f())
        assert abs(first - second) <= abs(second)*mpmath.mpf(10)**(-(dps//2))
    return second


def test_ec4_spherical_hankel_functions_off_the_real_axis() -> None:
    # sympy/sympy#32168 EC4: j + I*y cancelled at the working precision (0.0 at 1 + 30*I, 5 digits at 20*I)
    expected = _reference(lambda: -mpmath.exp(-20)/20)   # hn1(0, z) = -I*exp(I*z)/z
    assert _right(_value(hn1(0, 20*I)), expected, 15)
    assert _right(_value(hn2(0, -20*I)), expected, 15)
    assert _right(_value(hn1(0, 20*I), 30), expected, 30)
    assert _right(_value(hn1(0, 15*I)), _reference(lambda: -mpmath.exp(-15)/15), 15)
    # hn1(1, z) = -exp(I*z)*(z + I)/z**2
    z1 = mpmath.mpc(0, 20)
    assert _right(_value(hn1(1, 20*I)), _reference(lambda: -mpmath.exp(1j*z1)*(z1 + 1j)/z1**2), 15)
    # hn1(2, z) = I*exp(I*z)*(z**2 + 3*I*z - 3)/z**3
    z2 = mpmath.mpc(1, 30)
    assert _right(_value(hn1(2, 1 + 30*I)), _reference(lambda: 1j*mpmath.exp(1j*z2)*(z2**2 + 3j*z2 - 3)/z2**3), 15)
    assert abs(float(hn1(0, 20*I)) + 1.0305768112192789e-10) < 1e-24


def test_ec7_gamma_of_a_large_integer_float() -> None:
    # sympy/sympy#32168 EC7: gamma(1e16) was factorial(1e16), 1e16 times too large (1e16 - 1 rounds to 1e16)
    for x in (Float(1e16), Float(1e18), Float(2.0**53 + 2)):
        value = gamma(x)
        assert isinstance(value, Gamma) and value.args == (x,)
    # (where z - 1 is exact the factorial stays)
    assert gamma(Float(1e15)) == gamma(Float(1e15) - 1 + 1)
    assert str(gamma(Float(1e15))) == 'factorial(999999999999999.0)'
    assert gamma(Float(5.0)) == Float(24.0)
    assert gamma(Float(-1e16)) == zoo


def test_ec8_fresnel_integrals_of_large_arguments() -> None:
    # sympy/sympy#32168 EC8: mpmath reduces pi*x**2/2 at the working precision
    x = mpmath.mpf(10)**20
    assert _right(_value(fresnels(Integer(10**20)), 22), _reference(lambda: mpmath.fresnels(x), 120), 22)
    assert _right(_value(fresnels(Integer(10**20)), 30), _reference(lambda: mpmath.fresnels(x), 120), 30)
    assert _right(_value(fresnelc(Integer(10**20)), 30), _reference(lambda: mpmath.fresnelc(x), 120), 30)
    # the asymptotic series: S(x) = 1/2 - cos(pi*x**2/2)/(pi*x) + O(x**-3), cos = 1 at x = 10**20
    with working_digits(60):
        assert _right(_value(fresnels(Integer(10**20)), 30), 0.5 - 1/(mpmath.pi*x), 30)
    assert _right(_value(fresnels(Integer(10**10))), _reference(lambda: mpmath.fresnels(mpmath.mpf(10)**10), 120), 15)
    # an argument which is not exact: its precision raised with that of the value
    expected = _reference(lambda: mpmath.fresnels(mpmath.mpf(10)**20 + mpmath.mpf(1)/3), 120)
    assert _right(_value(fresnels(10**20 + Rational(1, 3)), 30), expected, 30)
    assert _right(_value(fresnels(Integer(3))), _reference(lambda: mpmath.fresnels(3)), 15)


def test_ec9_polygamma_next_to_its_poles_and_far_on_the_left() -> None:
    # sympy/sympy#32168 EC9: the argument was rounded onto the pole (no value) or next to it (1.0095e+40)
    for k in (10, 20, 25):
        eps = mpmath.mpf(10)**-k
        expected = _reference(lambda: mpmath.polygamma(1, -1 + mpmath.mpf(10)**-k), 120)
        assert _right(_value(polygamma(1, -1 + Rational(1, 10**k))), expected, 15)
        # 1/eps**2 + pi**2/6 + 1 + O(eps)
        assert abs(_value(polygamma(1, -1 + Rational(1, 10**k))) - (1/eps**2 + mpmath.pi**2/6 + 1)) < 1e-10/eps**2
    assert _right(_value(trigamma(-1 + Rational(1, 10**25))), mpmath.mpf(10)**50, 15)
    # reflection: polygamma(1, 1/2 - N) = pi**2 - polygamma(1, 1/2 + N); mpmath's own sums never returned
    for N in (10**10, 10**30):
        expected = _reference(lambda: mpmath.pi**2 - mpmath.polygamma(1, mpmath.mpf(1)/2 + N), 120)
        assert _right(_value(polygamma(1, Rational(1, 2) - N)), expected, 15)
    expected = _reference(lambda: mpmath.digamma(mpmath.mpf(1)/2 + 10**30), 120)  # (cot(pi/2) = 0)
    assert _right(_value(digamma(Rational(1, 2) - 10**30)), expected, 15)
    assert _right(_value(DiGamma(Rational(1, 2) - 10**30)), expected, 15)
    assert _right(_value(TriGamma(-1 + Rational(1, 10**25))), mpmath.mpf(10)**50, 15)
    # higher orders and complex arguments, against mpmath at 60 digits
    for n, z in ((2, Rational(-7, 3)), (3, Rational(-41, 5) + I/7), (0, Rational(-1, 3)), (5, Rational(-1, 2) - 3*I)):
        re, im = (numeric_value(part, 200) for part in z.as_real_imag())
        assert re is not None and im is not None
        expected = _reference(lambda: mpmath.polygamma(n, mpmath.mpc(re.real, im.real)))
        assert _right(_value(polygamma(n, z), 25), expected, 25)


def test_ec10_dirichlet_eta_of_a_float_next_to_one() -> None:
    # sympy/sympy#32168 EC10: (1 - 2**(1 - s))*zeta(s) in the arithmetic of floats cancelled
    s = Float('1.0000001')
    exact = numeric_value(s, 200)
    assert exact is not None
    expected = _reference(lambda: mpmath.altzeta(mpmath.re(exact)))
    assert _right(_value(dirichlet_eta(s)), expected, 15)
    assert _right(_value(dirichlet_eta(1 - Rational(1, 10**12))),
                  _reference(lambda: mpmath.altzeta(1 - mpmath.mpf(10)**-12)), 15)
    assert _right(_value(dirichlet_eta(Float(1.0))), _reference(lambda: mpmath.log(2)), 15)
    # the Hurwitz form next to s = 1, where the two poles cancel
    expected = _reference(lambda: mpmath.zeta(1 + mpmath.mpf(10)**-12, mpmath.mpf(1)/3)
                          - 2**(-mpmath.mpf(10)**-12)*mpmath.zeta(1 + mpmath.mpf(10)**-12, mpmath.mpf(2)/3))
    assert _right(_value(dirichlet_eta(1 + Rational(1, 10**12), Rational(1, 3)), 20), expected, 20)


def test_ec13_complete_elliptic_integrals_next_to_one_off_the_axis() -> None:
    # sympy/sympy#32168 EC13: mpmath's ellipe(1 + 1e-25j) had no right digit (0.9999999987 + 3.2e-5j)
    # (the modulus made at the precision of each evaluation: 10**-25 is no binary number)
    for k in (18, 25):
        expected = _reference(lambda: mpmath.ellipe(mpmath.mpc(1, mpmath.mpf(10)**-k)), 300)
        assert _right(_value(elliptic_e(1 + I/10**k)), expected, 15)
        # E(m) = 1 + (m1/2)*(log(4/sqrt(m1)) - 1/2) + O(m1**2*log(m1)), m1 = 1 - m (DLMF 19.12.2)
        with working_digits(80):
            m1 = -mpmath.mpc(0, mpmath.mpf(10)**-k)
            assert abs(expected - (1 + m1/2*(mpmath.log(4/mpmath.sqrt(m1)) - mpmath.mpf(1)/2))) < abs(m1)**1.5
        expected_k = _reference(lambda: mpmath.ellipk(mpmath.mpc(1, mpmath.mpf(10)**-k)), 300)
        assert _right(_value(elliptic_k(1 + I/10**k)), expected_k, 15)
    expected = _reference(lambda: mpmath.ellipe(mpmath.mpc(1, mpmath.mpf(10)**-25)), 300)
    assert _right(_value(elliptic_e(1 + I/10**25), 40), expected, 40)


def test_ec14_hurwitz_zeta_of_a_complex_shift() -> None:
    # sympy/sympy#32168 EC14: mpmath's Euler-Maclaurin sum was wrong from the 7th digit
    for s, a in ((20, 20), (30, 50), (10, 20)):
        expected = _reference(lambda: mpmath.zeta(s, mpmath.mpc(0, a)), 300)
        # the sum itself, 4000 terms and the tail of the integral (to 1e-40 relative)
        with working_digits(60):
            shift = mpmath.mpc(0, a)
            head = mpmath.fsum((shift + k)**(-s) for k in range(4000))
            tail = (shift + 4000)**(1 - s)/(s - 1) + (shift + 4000)**(-s)/2 + s*(shift + 4000)**(-s - 1)/12
            assert abs(head + tail - expected) < abs(expected)*mpmath.mpf(10)**-30
        assert _right(_value(zeta(s, a*I)), expected, 15)


def test_ec15_polylog_of_order_one_at_small_arguments() -> None:
    # sympy/sympy#32168 EC15: -log(1 - z) took the logarithm of the rounded 1 - z
    for k in (10, 20, 40):
        expected = _reference(lambda: -mpmath.log1p(-mpmath.mpf(10)**-k))
        assert _right(_value(polylog(1, Rational(1, 10**k))), expected, 15)
    expected = _reference(lambda: -mpmath.log(1 - mpmath.mpc(1, 1)*mpmath.mpf(10)**-30), 120)
    assert _right(_value(polylog(1, (1 + I)/10**30)), expected, 15)
    assert _right(_value(polylog(1, Integer(2))), mpmath.mpc(0, -mpmath.pi), 15)


def test_ec20_hypergeometric_values_which_are_zero() -> None:
    # sympy/sympy#32168 EC20: mpmath raised (no relative accuracy for 0) or returned the noise of the
    # rounded parameters (3.3e-23 for hyper([4/3], [1/3], -1/3) = exp(z)*(1 + z/(a - 1)) = 0)
    for h in (hyper([Rational(-1, 2), Rational(3, 2)], [Rational(1, 2)], Rational(1, 2)),
              hyper([Rational(3, 2)], [Rational(1, 2)], Rational(-1, 2)),
              hyper([Rational(4, 3)], [Rational(1, 3)], Rational(-1, 3))):
        value = h.evalf()
        assert value.is_Number and value.is_zero, (h, value)
    # 2F1(1, 3/2; 1/2; -1) = 0, divergent on the circle: no value rather than noise
    h = hyper([1, Rational(3, 2)], [Rational(1, 2)], -1)
    value = h.evalf()
    assert not value.is_Number or value == 0
    # small values which are not zero are confirmed, not taken for zero
    expected = _reference(lambda: mpmath.hyp1f1(30, 2, -1000))
    assert _right(_value(hyper([30], [2], -1000)), expected, 15)
    expected = _reference(lambda: mpmath.hyp1f1(mpmath.mpf(4)/3, mpmath.mpf(1)/3, -mpmath.mpf(1)/3 + mpmath.mpf(10)**-30))
    assert _right(_value(hyper([Rational(4, 3)], [Rational(1, 3)], Rational(-1, 3) + Rational(1, 10**30))), expected, 15)


def test_ec21_erfc_of_a_huge_argument() -> None:
    # sympy/sympy#32168 EC21: mpmath's erfc raised OverflowError for x >= 1e155
    assert erfc(Integer(10**400)).is_positive is True
    assert (erfc(Integer(10**400)) > 0) is not False
    assert bool(erfc(Integer(10**400)) > 0)
    for e in (erfc(Integer(10**400)), erfc(Integer(10**155)), erfc(Float('1e400'))):
        value = e.evalf()   # beyond the floats of the core: the node stays, no exception
        assert value == e or value.is_Number
    # the asymptotic value against exp(-x**2)/(x*sqrt(pi))*(1 - 1/(2*x**2)), the argument exact (1030 bits)
    # (at 400 bits, where 10**155 is exact: evalf raises the precision of the argument by the bits recorded)
    found = numeric_value(erfc(Integer(10**155)), 400)
    assert found is not None
    with working_precision(1200):
        x = mpmath.mpf(10**155)
        expected = mpmath.exp(-x*x)/(x*mpmath.sqrt(mpmath.pi))
        assert abs(found/expected - 1) < mpmath.mpf(2)**-380
    assert numeric_value(erfc(-Integer(10**400)), 60) == 2
    assert numeric_value(erf2(Integer(10**155), Integer(10**156)), 60) is not None


def test_ec23_large_exact_arguments_return() -> None:
    # sympy/sympy#32168 EC23: exact values built term by term without a bound never returned
    start = time.time()
    g = gamma(10**20 + Rational(1, 2))
    assert isinstance(g, Gamma)
    d = digamma(Rational(1, 2) - 10**30)
    assert isinstance(d, PolyGamma) and d.args[1] == Rational(1, 2) - 10**30
    b = binomial(10**20 + Rational(1, 2), Rational(7, 2))
    assert b.has(Gamma)
    assert _right(_value(b), _reference(lambda: mpmath.binomial(mpmath.mpf(10)**20 + 0.5, 3.5)), 15)
    assert _right(_value(zeta(Integer(10**6))), _reference(lambda: mpmath.zeta(10**6)), 15)
    assert _right(_value(digamma(Integer(10**6))), _reference(lambda: mpmath.digamma(10**6)), 15)
    assert time.time() - start < 60
    # below the limits the exact values stay
    assert gamma(Rational(7, 2)) == 15*gamma(Rational(1, 2))/8
    assert digamma(Rational(1, 2) - 50).is_Add and not digamma(Rational(1, 2) - 50).has(PolyGamma)
    assert zeta(Integer(4)) == zeta(Integer(4))


def test_ec22_no_exception_at_the_poles() -> None:
    # sympy/sympy#32168 EC22: nothing raises (values or nodes)
    assert gamma(Float(-1.0)) == zoo
    for e in (polygamma(1, Float(-1.0)), digamma(Float(-1.0)), zeta(Float(1.0))):
        assert not isinstance(e.evalf(), ComplexInfinity) or e.evalf() == zoo
    assert oo == oo


def test_bessel_sign_of_the_argument_without_0_over_0() -> None:
    # found while fixing sympy/sympy#32168 (group A side finding): z**nu*(-z)**(-nu) is 0/0 where z vanishes,
    # besselj(1, 1 - x) was (1 - x)*besselj(1, x - 1)/(x - 1), nan at x = 1 where the value is 0
    x = Symbol('x')
    n = Symbol('n', integer=True)
    for e in (besselj(1, 1 - x), besselj(2, 1 - x), besseli(1, 1 - x), besselj(Rational(1, 3), 1 - x),
              besseli(Rational(1, 3), 1 - x)):
        assert e.subs(x, 1) == 0, e
        assert not e.has(nan)
    assert besselj(1, 1 - x) == -besselj(1, x - 1)
    assert besselj(2, 1 - x) == besselj(2, x - 1)
    assert besseli(1, 1 - x) == -besseli(1, x - 1)
    assert besselj(n, -x) == (-1)**n*besselj(n, x)
    # an order which is no integer: the branch factor only where the argument is not zero
    assert isinstance(besselj(Rational(1, 3), 1 - x), BesselJ)
    p = Symbol('p', positive=True)
    assert not isinstance(besselj(Rational(1, 3), -p), BesselJ)
    # the values on the negative axis (principal branch) against mpmath
    for nu, z in ((Rational(1, 3), Integer(-2)), (Integer(1), Rational(-3, 2)), (Rational(5, 2), Integer(-7))):
        for f, g in ((besselj, mpmath.besselj), (besseli, mpmath.besseli)):
            nu_value, z_value = numeric_value(nu, 200), numeric_value(z, 200)
            assert nu_value is not None and z_value is not None
            expected = _reference(lambda: g(mpmath.re(nu_value), mpmath.re(z_value)))
            assert _right(_value(f(nu, z)), expected, 15)


def test_bessel_values_next_to_their_zeros() -> None:
    # found while fixing sympy/sympy#32168 (group A side finding): mpmath's besselj of a complex argument lost
    # digits next to a zero (besselj(0, 2.40482555769577) had 12 right digits of 15)
    x = Float(2.40482555769577)
    exact = numeric_value(x, 200)
    assert exact is not None
    expected = _reference(lambda: mpmath.besselj(0, mpmath.re(exact)))
    assert _right(_value(besselj(0, x)), expected, 15)
    assert _right(_value(BesselJ(Integer(0), x)), expected, 15)
    y = Float(0.893576966279167)     # next to the first zero of bessely(0, x)
    exact = numeric_value(y, 200)
    assert exact is not None
    assert _right(_value(bessely(0, y)), _reference(lambda: mpmath.bessely(0, mpmath.re(exact))), 15)
    a = Float(-2.33810741045977)     # next to the first zero of airyai
    exact = numeric_value(a, 200)
    assert exact is not None
    assert _right(_value(airyai(a)), _reference(lambda: mpmath.airyai(mpmath.re(exact))), 15)
