"""sympy/sympy#32168, group C: the combinatorial functions (the references
by mpmath called directly at 80 digits and more, and by exact sums)."""
from __future__ import annotations

import time
from fractions import Fraction

import mpmath

from sympy_extras.core import Float, Integer, Rational, Symbol, zoo
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import bernoulli, binomial, factorial, ff, genocchi, harmonic, rf
from sympy_extras.functions.combinatorial.factorials import (EXACT_FACTORIAL_LIMIT, EXACT_PRODUCT_LIMIT, Binomial,
                                                             Factorial, FallingFactorial, RisingFactorial)
from sympy_extras.functions.combinatorial.numbers import Bernoulli, Harmonic
from sympy_extras.functions.special.zeta_functions import (EXACT_BERNOULLI_LIMIT, EXACT_TERMS_LIMIT, bernoulli_number,
                                                           harmonic_number)


def _value(e: Expr, digits: int = 15) -> mpmath.mpc:
    found = e.evalf(digits)
    value = numeric_value(found, 2000)
    assert value is not None and found.is_Number, found
    return value


def _right(found: mpmath.mpc, expected: mpmath.mpf, digits: int) -> bool:
    with working_digits(digits + 40):
        return bool(mpmath.im(found) == 0 and abs(mpmath.re(found) - expected) <= abs(expected)*mpmath.mpf(10)**(1 - digits))


def test_ec11_harmonic_of_a_small_argument() -> None:
    # sympy/sympy#32168 EC11: digamma(x + 1) + EulerGamma cancelled (harmonic(10**-20) right to 4 digits)
    for k in (10, 15, 20, 40):
        with working_digits(200):
            x = mpmath.mpf(10)**-k
            # H(x) = sum((-1)**(j + 1)*zeta(j + 1)*x**j, j >= 1) for |x| < 1
            expected = mpmath.fsum((-1)**(j + 1)*mpmath.zeta(j + 1)*x**j for j in range(1, 40))
            assert abs(expected - mpmath.harmonic(x)) < abs(expected)*mpmath.mpf(10)**-60
        assert _right(_value(harmonic(Rational(1, 10**k))), expected, 15)
        assert _right(_value(harmonic(Rational(1, 10**k)), 30), expected, 30)
    # the generalised harmonic numbers: zeta(m) - zeta(m, x + 1) cancels likewise
    with working_digits(200):
        x = mpmath.mpf(10)**-20
        expected = mpmath.zeta(3) - mpmath.zeta(3, 1 + x)
    assert _right(_value(harmonic(Rational(1, 10**20), 3)), expected, 15)
    # (a float argument: its exact binary value)
    s = Float(1e-20)
    exact = numeric_value(s, 200)
    assert exact is not None
    with working_digits(200):
        expected = mpmath.harmonic(mpmath.re(exact))
    assert _right(_value(harmonic(s)), expected, 15)
    assert _right(_value(harmonic(Rational(7, 2))), mpmath.harmonic(mpmath.mpf(7)/2), 15)


def test_ec16_factorial_powers_at_the_poles() -> None:
    # sympy/sympy#32168 EC16: the node stayed and its value was the rounding noise around the pole
    assert rf(Rational(1, 3), Rational(-7, 3)) == zoo      # gamma(-2)/gamma(1/3)
    assert rf(Rational(-7, 3), Rational(1, 3)) == zoo      # gamma(-2)/gamma(-7/3)
    assert rf(-2, Rational(1, 3)) == 0                     # gamma(-5/3)/gamma(-2)
    assert rf(0, Rational(1, 2)) == 0
    assert ff(Rational(1, 3), Rational(7, 3)) == 0         # gamma(4/3)/gamma(-1)
    assert ff(-2, Rational(1, 2)) == zoo                   # gamma(-1)/gamma(-3/2)
    assert ff(-1, Rational(1, 2)) == zoo
    # the regular values stay
    assert isinstance(rf(Rational(1, 3), Rational(1, 2)), RisingFactorial)
    assert isinstance(ff(Rational(1, 3), Rational(1, 2)), FallingFactorial)
    with working_digits(80):
        expected = mpmath.gamma(mpmath.mpf(4)/3)/mpmath.gamma(mpmath.mpf(5)/6)
    assert _right(_value(ff(Rational(1, 3), Rational(1, 2))), expected, 15)
    # (an integer x below 0 and an order which is no integer: zero; rf(0, k) as well)
    assert rf(-5, Rational(7, 2)) == 0
    # a symbol stays
    k = Symbol('k')
    assert isinstance(rf(Rational(1, 3), k), RisingFactorial)


def test_ec19_bernoulli_of_an_integer_float() -> None:
    # sympy/sympy#32168 EC19
    assert abs(float(bernoulli(Float(2.0))) - 1/6) < 1e-15
    assert bernoulli(Float(3.0)).is_zero
    assert genocchi(Float(3.0)).is_zero


def test_ec23_large_exact_arguments_return() -> None:
    # sympy/sympy#32168 EC23: exact values built term by term without a bound never returned
    start = time.time()
    assert isinstance(bernoulli(10**20), Bernoulli)
    assert isinstance(bernoulli(EXACT_BERNOULLI_LIMIT + 2), Bernoulli)
    assert isinstance(harmonic(10**20), Harmonic)
    assert isinstance(harmonic(EXACT_TERMS_LIMIT + 1), Harmonic)
    assert isinstance(factorial(EXACT_FACTORIAL_LIMIT + 1), Factorial)
    assert isinstance(binomial(10**20, 10**19), Binomial)
    assert isinstance(binomial(Rational(1, 2), 10**20), Binomial)
    assert isinstance(rf(Rational(1, 2), 10**20), RisingFactorial)
    assert isinstance(ff(Rational(1, 3), 10**30), FallingFactorial)
    assert isinstance(rf(Symbol('x'), 10**20), RisingFactorial)
    with working_digits(80):
        expected = mpmath.harmonic(10**6)
        expected_b = mpmath.binomial(mpmath.mpf(1)/2, 10**20)
    assert _right(_value(harmonic(10**6)), expected, 15)
    assert _right(_value(binomial(Rational(1, 2), 10**20)), expected_b, 15)
    # below the limits the exact values stay, now by mpmath's bernfrac and by binary splitting
    assert bernoulli(1000) == Rational(*bernoulli_number(1000).as_integer_ratio())
    assert isinstance(bernoulli(EXACT_BERNOULLI_LIMIT), Rational)
    h = harmonic(EXACT_TERMS_LIMIT)
    assert isinstance(h, Rational)
    assert rf(Rational(1, 2), EXACT_PRODUCT_LIMIT).is_Rational
    assert isinstance(binomial(10**20, EXACT_PRODUCT_LIMIT), Integer)
    assert time.time() - start < 120


def test_bernoulli_and_harmonic_numbers() -> None:
    # bernoulli_number by mpmath's bernfrac against the recurrence sum(binomial(n + 1, k)*B_k, k <= n) = 0
    # (with B_1 = -1/2 there; SymPy's convention is B_1 = 1/2)
    numbers = [Fraction(1)]
    for n in range(1, 60):
        numbers.append(Fraction(-1, n + 1)*sum((Fraction(_binomial(n + 1, k))*numbers[k] for k in range(n)), Fraction(0)))
    for n in range(60):
        assert bernoulli_number(n) == (-numbers[n] if n == 1 else numbers[n])
    # harmonic_number by binary splitting against the plain sum
    for n, m in ((1, 1), (7, 1), (100, 1), (37, 2), (50, 5), (1000, 3)):
        assert harmonic_number(n, m) == sum(Fraction(1, k**m) for k in range(1, n + 1))
    assert harmonic_number(0, 1) == 0
    assert harmonic(10) == Rational(7381, 2520)
    assert harmonic(4, 2) == Rational(205, 144)


def _binomial(n: int, k: int) -> int:
    result = 1
    for i in range(k):
        result = result*(n - i)//(i + 1)
    return result
