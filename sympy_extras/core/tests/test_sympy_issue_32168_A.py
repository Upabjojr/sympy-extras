"""The findings of sympy/sympy#32168 (group A: the accuracy of ``evalf``,
the exact decisions taken from numerical values, ``Float`` and
``round``) which were wrong here too. The references are mpmath's values
computed directly at 60 digits (more where the argument needs them),
never through ``evalf``."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import mpmath
import pytest

from sympy_extras.core import Expr, Float, I, Integer, Number, Pow, Rational, nan, oo, pi, sqrt, zoo
from sympy_extras.core._precision import working_digits
from sympy_extras.functions import (Abs, Ci, RisingFactorial, acos, airyai, atan, besselj, cos, elliptic_k, erf, erf2,
    exp, gamma, harmonic, li, log, loggamma, sin, sinh, zeta)

Reference = Callable[[], mpmath.mpc]


def _parts(value: Expr) -> tuple[Fraction, Fraction]:
    parts: list[Fraction] = []
    for part in value.as_real_imag():
        assert isinstance(part, Number), value
        exact = part.exact_value()
        assert exact is not None, value
        parts.append(exact)
    return parts[0], parts[1]


def _assert_digits(e: Expr, reference: Reference, digits: int = 15, reference_digits: int = 60) -> None:
    """``e.evalf(digits)`` agrees with ``reference()`` (mpmath at
    ``reference_digits`` digits) to ``digits`` digits, in each part."""
    value = e.evalf(digits)
    real, imaginary = _parts(value)
    with working_digits(reference_digits):
        expected = mpmath.mpc(reference())
        found = mpmath.mpc(mpmath.mpf(real.numerator) / real.denominator,
                           mpmath.mpf(imaginary.numerator) / imaginary.denominator)
        error = abs(found - expected)
        assert error <= abs(expected) * mpmath.mpf(10)**(1 - digits), (e, value, expected)


def _is_float_zero(value: Expr) -> bool:
    return isinstance(value, Float) and value.as_fraction() == 0


def test_special_functions_of_rounded_arguments() -> None:
    # sympy/sympy#32168 EA2: an expression with a special function was
    # evaluated once, its arguments rounded to the working precision:
    # gamma(-10 + 10**-12) had 9 right digits, besselj(0, 10**10 + 1/3) 11,
    # zeta(1 + 10**-20), li(1 + 10**-20), Ci(10**30 + 1/3) and
    # airyai(-10**22 - 1/7) none (the last of the wrong sign)
    mpf = mpmath.mpf
    cases: list[tuple[Expr, Reference]] = [
        (gamma(-10 + Rational(1, 10**12)), lambda: mpmath.gamma(-10 + mpf(1)/10**12)),
        (besselj(0, 10**10 + Rational(1, 3)), lambda: mpmath.besselj(0, mpf(10)**10 + mpf(1)/3)),
        (zeta(1 + Rational(1, 10**20)), lambda: mpmath.zeta(1 + mpf(1)/10**20)),
        (li(1 + Rational(1, 10**20)), lambda: mpmath.li(1 + mpf(1)/10**20)),
        (Ci(10**30 + Rational(1, 3)), lambda: mpmath.ci(mpf(10)**30 + mpf(1)/3)),
        (airyai(-10**22 - Rational(1, 7)), lambda: mpmath.airyai(-mpf(10)**22 - mpf(1)/7)),
        (gamma(-10 + Rational(1, 10**30)), lambda: mpmath.gamma(-10 + mpf(1)/10**30)),
        (elliptic_k(1 - Rational(1, 10**25)), lambda: mpmath.ellipk(1 - mpf(1)/10**25)),
        # an elementary function next to a special one: no second evaluation
        # of the whole expression, sin(10**30 + 1/3)*gamma(1/3) was -0.2414
        (sin(10**30 + Rational(1, 3)) * gamma(Rational(1, 3)),
         lambda: mpmath.sin(mpf(10)**30 + mpf(1)/3) * mpmath.gamma(mpf(1)/3)),
        (acos(1 - Rational(1, 10**40)) * erf(1), lambda: mpmath.acos(1 - mpf(1)/10**40) * mpmath.erf(1)),
        (Pow(1 + Rational(1, 10**20), 10**20) * gamma(Rational(1, 3)),
         lambda: (1 + mpf(1)/10**20)**(mpf(10)**20) * mpmath.gamma(mpf(1)/3)),
    ]
    for e, reference in cases:
        _assert_digits(e, reference)
    _assert_digits(besselj(0, 10**10 + Rational(1, 3)), cases[1][1], 30)
    # exact arguments and well conditioned functions are unchanged
    _assert_digits(gamma(Rational(1, 3)) + besselj(0, 3), lambda: mpmath.gamma(mpf(1)/3) + mpmath.besselj(0, 3))


def test_special_functions_refined_at_the_higher_precision() -> None:
    # sympy/sympy#32168 EA2, the refinement itself: the function was
    # evaluated at the working precision with the arguments of more bits.
    # A rule which rounds its arguments to the precision of mpmath (besselj
    # takes the real values as mpmath reals) lost them: besselj(0, 10**10 +
    # 1/3) had 12 right digits of 15, 17 of 20
    mpf = mpmath.mpf
    for digits in (15, 20, 30):
        _assert_digits(besselj(0, 10**10 + Rational(1, 3)), lambda: mpmath.besselj(0, mpf(10)**10 + mpf(1)/3), digits)
    # a rule which cancels, erf2's erf(y) - erf(x) or harmonic's
    # digamma(x + 1) + EulerGamma, gave noise at every refinement, so no
    # value: its lost bits are left to the evaluation around
    _assert_digits(erf2(Rational(1, 3), Rational(1, 3) + Rational(1, 10**30)),
                   lambda: mpmath.erf(mpf(1)/3 + mpf(10)**-30) - mpmath.erf(mpf(1)/3), 20, 100)
    _assert_digits(harmonic(Rational(1, 10**40)), lambda: mpmath.harmonic(mpf(10)**-40), 15, 100)
    # a zero at arguments which change is 0: RisingFactorial(-26, -19/3)
    # has gamma(-26) in its denominator (no value, complex() raised)
    assert _is_float_zero(RisingFactorial(-26, Rational(-19, 3)).evalf())
    assert complex(RisingFactorial(-26, Rational(-19, 3))) == 0
    # a number next to an integer is evaluated with the bits which tell it
    # from the integer: acos(1 - 10**-200)*erf(1) was 0.0, li(1 + 10**-100)
    # and gamma(-10 + 10**-300) had no value
    _assert_digits(acos(1 - Rational(1, 10**200)) * erf(1), lambda: mpmath.acos(1 - mpf(10)**-200) * mpmath.erf(1),
                   15, 400)
    _assert_digits(li(1 + Rational(1, 10**100)), lambda: mpmath.li(1 + mpf(10)**-100), 15, 200)
    _assert_digits(gamma(-10 + Rational(1, 10**300)), lambda: mpmath.gamma(-10 + mpf(10)**-300), 15, 400)
    # beyond 1024 bits after the point (mpmath's gamma takes seconds there):
    # no value, not a wrong one
    far = gamma(-10 + Rational(1, 10**1000))
    assert far.evalf().has(far.args[0])


def test_logarithm_of_an_argument_next_to_one() -> None:
    # sympy/sympy#32168 EA4: log(1 + 10**-130).evalf() was 0.0, the
    # argument rounded to 1 at the first two precisions, whose two zeros
    # were taken for an agreement
    mpf = mpmath.mpf
    for k in (120, 124, 125, 130):
        _assert_digits(log(1 + Rational(1, 10**k)), lambda: mpmath.log1p(mpf(1)/10**k))
        _assert_digits(log(1 - Rational(1, 10**k)), lambda: mpmath.log1p(-mpf(1)/10**k))
    _assert_digits(log(1 + exp(-300)), lambda: mpmath.log1p(mpmath.exp(-300)))
    _assert_digits(acos(1 - Rational(1, 10**100)), lambda: mpmath.acos(1 - mpf(1)/10**100), 15, 200)
    # a value which is 0 at every precision tried is 0
    assert _is_float_zero(log(1 + Rational(1, 10**700)).evalf())
    _assert_digits(log(1 + Rational(1, 10**700)), lambda: mpmath.log1p(mpf(1)/10**700), 1000, 1100)


def test_functions_of_a_hidden_zero() -> None:
    # sympy/sympy#32168 EA5: an exact zero evaluated to its rounding error,
    # with the digits asked: z0.evalf() was 3.3e-200, sqrt(z0) 1.8e-100,
    # sqrt(-z0) 1.8e-100*I, erf(z0) 3.7e-200
    z0 = (pi + 1)**2 - pi**2 - 2*pi - 1
    d = sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6))
    for e in (z0, sqrt(z0), sqrt(-z0), sqrt(Abs(z0)), z0**Rational(1, 3), atan(z0), erf(z0), sinh(z0), z0**pi,
              sin(z0), Abs(sqrt(d)), 2 + z0 - 2):
        assert _is_float_zero(e.evalf()), e
    assert (1/sqrt(z0)).evalf() == zoo
    # besselj(1, z0) is built as z0*besselj(1, -z0)/(-z0): its factors
    # evaluated one by one give 0.0*zoo, which is not taken for its value
    assert not besselj(1, z0).evalf().has(nan)
    assert (3 + z0).evalf() == Float(3)
    # tiny numbers which are not zero keep their value
    mpf = mpmath.mpf
    s = sqrt(10**240 + 1) - 10**120
    for e, reference in ((s, lambda: 1/(mpmath.sqrt(mpf(10)**240 + 1) + mpf(10)**120)),
                         (sin(s), lambda: mpmath.sin(1/(mpmath.sqrt(mpf(10)**240 + 1) + mpf(10)**120))),
                         (1/s, lambda: mpmath.sqrt(mpf(10)**240 + 1) + mpf(10)**120)):
        _assert_digits(e, reference)
    e2 = sin(1)**2 + cos(1)**2 - 1 + exp(-400)
    _assert_digits(e2, lambda: mpmath.exp(-400))
    _assert_digits(loggamma(e2), lambda: mpmath.loggamma(mpmath.exp(-400)))
    _assert_digits(gamma(e2), lambda: mpmath.gamma(mpmath.exp(-400)))


def test_float_from_a_string_with_separators() -> None:
    # sympy/sympy#32168 EF1: Float('1.2_5', 5) was 0.125 (mpmath counted
    # the separator as a digit) and Float('1.5_0', 5) raised
    assert Float('1.2_5', 5) == Float('1.25', 5)
    assert Float('1.2_5', precision=53) == Float(1.25)
    assert Float('3.14_15', 10) == Float('3.1415', 10)
    assert Float('0.000_001', 3) == Float('1e-6', 3)
    assert Float('1.5_0', 5) == Float(1.5) and Float('1.0_0', 5) == Float(1) and Float('1.5_0e2', 5) == Float(150)
    assert Float('1_000.5') == Float(1000.5) and Float('1.2_5') == Float(1.25)
    for text in ('1__2', '_1', '1_', '1._5', '1_.5', '1e_5', '.e5', '-.e5'):
        with pytest.raises(ValueError):
            Float(text)


def test_round_with_an_infinite_part() -> None:
    # sympy/sympy#32168 EF8: (oo*I).round() raised
    assert oo.round() == oo and (-oo).round(2) == -oo and zoo.round() == zoo and nan.round() == nan
    assert (oo*I).round() == oo*I
    assert (1 + oo*I).round(2) == Float(1) + oo*I
    assert (oo + I).round() == oo + I
    assert (Rational(5, 2) - oo*I).round() == 2 - oo*I
    assert (oo + pi*I).round(2) == oo + Float('3.14', 3)*I


def test_float_precision_is_positive() -> None:
    # sympy/sympy#32168 EF10: Float(1.5, precision=0) was a float of
    # precision 0 (SymPy's hung)
    for p in (0, -5):
        with pytest.raises(ValueError):
            Float(1.5, precision=p)
        with pytest.raises(ValueError):
            Float('1.5', precision=p)
    assert Float(1.5, precision=1).precision == 1


def test_float_of_a_numpy_integer() -> None:
    # sympy/sympy#32168 EF17: Float(numpy.int64(n)) raised AttributeError
    numpy = pytest.importorskip('numpy')
    n = 2**62 + 1
    assert Float(numpy.int64(n)) == Float(n)
    assert Float(numpy.int64(n), 30) == Float(Integer(n), 30)
    assert Float(numpy.int32(7)) == Float(7)
