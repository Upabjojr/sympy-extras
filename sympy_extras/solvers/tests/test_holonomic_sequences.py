"""Tests of :mod:`sympy_extras.solvers.holonomic_sequences` (task RD).

Every result is checked against an independent computation: the terms by
brute force (binomial sums, convolutions, products of the terms), the
differential equations by applying them to the truncated series, the
asymptotic estimates by the terms at large indices and by the constants
known from the literature.
"""
from __future__ import annotations

import random
from fractions import Fraction
from math import comb, factorial

import mpmath

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.functions import re as real_part
from sympy_extras.functions.combinatorial.factorials import factorial as factorial_expr
from sympy_extras.solvers.holonomic_sequences import (
    HolonomicFunction, HolonomicSequence, differential_equation_to_recurrence, find_linear_recurrence,
    guess_holonomic_sequence, holonomic_function, holonomic_sequence, recurrence_to_differential_equation)
from sympy.testing.pytest import raises

n, x = Symbol('n'), Symbol('x')
a, f, y = Function('a'), Function('f'), Function('y')

CATALAN = HolonomicSequence([[-4, -2], [1, 2]], [1])
FIBONACCI = HolonomicSequence([[-1], [-1], [1]], [0, 1])


def catalan_numbers(count: int) -> list[int]:
    return [comb(2*m, m)//(m + 1) for m in range(count)]


def motzkin_numbers(count: int) -> list[int]:
    return [sum(comb(m, 2*k)*comb(2*k, k)//(k + 1) for k in range(m//2 + 1)) for m in range(count)]


def apery_numbers(count: int) -> list[int]:
    return [sum(comb(m, k)**2*comb(m + k, k)**2 for k in range(m + 1)) for m in range(count)]


def delannoy_numbers(count: int) -> list[int]:
    return [sum(comb(m, k)*comb(m + k, k) for k in range(m + 1)) for m in range(count)]


def derangements(count: int) -> list[int]:
    return [sum((-1)**k*factorial(m)//factorial(k) for k in range(m + 1)) for m in range(count)]


def fractions(values: list[int]) -> list[Fraction]:
    return [Fraction(v) for v in values]


# ---------------------------------------------------------------------------
# the sequences

def test_terms_and_validation() -> None:
    assert CATALAN.terms(200) == fractions(catalan_numbers(200))
    assert FIBONACCI.term(100) == 354224848179261915075
    assert CATALAN.order == 1 and CATALAN.degree == 1 and CATALAN.start == 0
    # too few values, and values which contradict the recurrence
    raises(ValueError, lambda: HolonomicSequence([[-1], [-1], [1]], [0]))
    raises(ValueError, lambda: HolonomicSequence([[-1], [-1], [1]], [0, 1, 1, 3]))
    raises(ValueError, lambda: HolonomicSequence([[0], [0]], [1]))
    raises(ValueError, lambda: HolonomicSequence([[1]], [], -1))
    # more values than needed are checked and trimmed
    assert HolonomicSequence([[-1], [-1], [1]], [0, 1, 1, 2, 3, 5]).initial == [0, 1]


def test_free_values_at_the_zeros_of_the_leading_coefficient() -> None:
    # (n - 3) a(n + 1) = (n - 1) a(n): a(4) is free
    s = HolonomicSequence([[-1, 1], [1, -3]], [1, Fraction(1, 3), 0, 0, 7])
    assert s.terms(8) == [1, Fraction(1, 3), 0, 0, 7, 21, 42, 70]
    raises(ValueError, lambda: HolonomicSequence([[-1, 1], [1, -3]], [1, Fraction(1, 3)]))


def test_normalisation_of_a_zero_trailing_coefficient() -> None:
    # a(n + 2) = a(n + 1) for n >= 0 is a(m + 1) = a(m) for m >= 1: a(0) is free
    s = HolonomicSequence([[], [-1], [1]], [5, 2])
    assert s.coefficients == [[-1], [1]] and s.start == 1
    assert s.terms(5) == [5, 2, 2, 2, 2]


def test_zero_from() -> None:
    assert HolonomicSequence([[-1, 5], [1]], [1]).zero_from() == 6
    assert HolonomicSequence([[1]], [3, 4], start=2).zero_from() == 2
    assert HolonomicSequence([[1]], []).is_zero()
    assert CATALAN.zero_from() is None
    # the state reaches zero only through a zero of the trailing coefficient
    s = HolonomicSequence([[-1, 3], [0], [1]], [1, 1])        # a(n + 2) = (n - 3) a(n)
    assert s.zero_from() is None                              # the even terms stay nonzero
    assert s.terms(10)[5::2] == [0, 0, 0] and s.terms(10)[8] == 9


# ---------------------------------------------------------------------------
# parsing

def test_holonomic_sequence_parsing() -> None:
    catalan = holonomic_sequence(Eq((n + 2)*y(n + 1), (4*n + 2)*y(n)), y(n), [1])
    assert catalan.terms(30) == fractions(catalan_numbers(30))
    # a negative least shift moves the index up
    fibonacci = holonomic_sequence(Eq(y(n), y(n - 1) + y(n - 2)), y(n), [0, 1])
    assert fibonacci.terms(20) == FIBONACCI.terms(20)
    # a positive least shift leaves the first value free
    s = holonomic_sequence(y(n + 2) - 2*y(n + 1), y(n), [7, 1])
    assert s.terms(5) == [7, 1, 2, 4, 8] and s.start == 1
    # rational coefficients are cleared
    harmonic_like = holonomic_sequence(y(n + 1) - y(n) - y(n)/(n + 1), y(n), [1])
    assert harmonic_like.terms(6) == [1, 2, 3, 4, 5, 6]
    raises(ValueError, lambda: holonomic_sequence(y(n + 1) - y(n)**2, y(n), [1]))
    raises(ValueError, lambda: holonomic_sequence(y(2*n) - y(n), y(n), [1]))


def test_polynomial_right_hand_side() -> None:
    # y(n + 1) = y(n) + n**2: the sums of squares
    s = holonomic_sequence(y(n + 1) - y(n) - n**2, y(n), [0])
    assert s.terms(30) == [Fraction(sum(k*k for k in range(m))) for m in range(30)]
    # (n + 1) y(n + 1) = y(n) + 1
    t = holonomic_sequence((n + 1)*y(n + 1) - y(n) - 1, y(n), [2])
    values = [Fraction(2)]
    for m in range(25):
        values.append((values[-1] + 1)/(m + 1))
    assert t.terms(26) == values


# ---------------------------------------------------------------------------
# guessing

def test_guess_catalan_motzkin_apery() -> None:
    motzkin = guess_holonomic_sequence(motzkin_numbers(16))
    assert motzkin is not None and motzkin.order == 2
    assert motzkin.terms(120) == fractions(motzkin_numbers(120))
    assert motzkin_numbers(10) == [1, 1, 2, 4, 9, 21, 51, 127, 323, 835]
    apery = guess_holonomic_sequence(apery_numbers(25))
    assert apery is not None
    assert apery.coefficients == [[1, 3, 3, 1], [-34, -153, -231, -117], [1, 6, 12, 8]]
    assert apery.terms(60) == fractions(apery_numbers(60))
    catalan = guess_holonomic_sequence(catalan_numbers(12))
    assert catalan is not None and catalan.coefficients == CATALAN.coefficients


def test_guess_is_checked_on_the_held_back_terms() -> None:
    # the first 15 terms are 2**n, then the pattern breaks: the guess made on
    # the first 12 (2 a(n) = a(n + 1)) fails on the last ones
    terms = [2**k for k in range(15)] + [2**15 + 1, 2**16 + 2, 2**17 + 4]
    assert guess_holonomic_sequence(terms) is None
    # primes
    assert guess_holonomic_sequence([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]) is None
    raises(ValueError, lambda: guess_holonomic_sequence([1, 2, 3], check=3))


def test_find_linear_recurrence() -> None:
    fibonacci = find_linear_recurrence(FIBONACCI.terms(12))
    assert fibonacci is not None and fibonacci.coefficients == [[-1], [-1], [1]]
    squares = find_linear_recurrence([k*k for k in range(11)])
    assert squares is not None and squares.recurrence(a, n) == -a(n) + 3*a(n + 1) - 3*a(n + 2) + a(n + 3)
    tribonacci = [0, 0, 1]
    for _ in range(20):
        tribonacci.append(tribonacci[-1] + tribonacci[-2] + tribonacci[-3])
    found = find_linear_recurrence(tribonacci[:14])
    assert found is not None and found.terms(23) == fractions(tribonacci)
    assert find_linear_recurrence([factorial(k) for k in range(12)]) is None
    assert find_linear_recurrence(FIBONACCI.terms(12), max_order=1) is None
    # constant coefficients on the first terms only
    assert find_linear_recurrence([1, 1, 1, 1, 1, 1, 1, 1, 2, 3]) is None
    # an eventually zero sequence
    found = find_linear_recurrence([3, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert found is not None and found.terms(12) == [3] + [0]*11


# ---------------------------------------------------------------------------
# closure properties

def random_sequence(rng: random.Random) -> HolonomicSequence:
    """A random holonomic sequence of order 1 or 2 with small coefficients
    (the leading coefficient may vanish at nonnegative integers: the values
    there are part of the initial values)."""
    while True:
        order = rng.randint(1, 2)
        degree = rng.randint(0, 2)
        operator = [[rng.randint(-3, 3) for _ in range(degree + 1)] for _ in range(order + 1)]
        if not any(operator[0]) or not any(operator[-1]):
            continue
        initial = [Fraction(rng.randint(-4, 4), rng.randint(1, 3)) for _ in range(12)]
        start = rng.randint(0, 1)
        for m in range(len(initial) - order):
            # make the values satisfy the recurrence where it determines them
            lead = sum(c*m**(len(operator[-1]) - 1 - k) for k, c in enumerate(operator[-1]))
            rest = sum(sum(c*m**(len(p) - 1 - k) for k, c in enumerate(p))*initial[m + i]
                       for i, p in enumerate(operator[:-1]))
            if m >= start and lead:
                initial[m + order] = -rest/lead
            elif m >= start and rest:
                break
        else:
            try:
                return HolonomicSequence(operator, initial, start)
            except ValueError:
                continue


def test_closure_properties_random() -> None:
    rng = random.Random(20261227)
    count = 30
    for _ in range(6):
        u, v = random_sequence(rng), random_sequence(rng)
        U, V = u.terms(count), v.terms(count)
        assert (u + v).terms(count) == [p + q for p, q in zip(U, V)]
        assert (u - v).terms(count) == [p - q for p, q in zip(U, V)]
        assert (u*v).terms(count) == [p*q for p, q in zip(U, V)]
        partial = u.partial_sums().terms(count)
        assert partial == [sum(U[:m + 1], Fraction(0)) for m in range(count)]
        convolution = u.cauchy_product(v).terms(count)
        assert convolution == [sum((U[k]*V[m - k] for k in range(m + 1)), Fraction(0)) for m in range(count)]
        applied = u.apply_operator([[1, 0], [2], [-1, 1]]).terms(count - 2)
        W = u.terms(count)
        assert applied == [m*W[m] + 2*W[m + 1] + (1 - m)*W[m + 2] for m in range(count - 2)]


def test_closure_of_known_sequences() -> None:
    catalan = catalan_numbers(40)
    assert (CATALAN*CATALAN).terms(40) == [Fraction(c*c) for c in catalan]
    # the Cauchy square of the Catalan numbers is the shifted sequence (C(x)**2 = (C(x) - 1)/x)
    square = CATALAN.cauchy_product(CATALAN)
    assert square.terms(40) == fractions(catalan_numbers(41)[1:])
    assert square.order == 1 and square.coefficients == [[-4, -6], [1, 3]]
    # exp(x)**2 = exp(2 x)
    inverse_factorials = HolonomicSequence([[-1], [1, 1]], [1])
    assert inverse_factorials.cauchy_product(inverse_factorials).terms(20) == [
        Fraction(2**k, factorial(k)) for k in range(20)]
    # the partial sums of the Motzkin numbers, against the brute force
    motzkin = guess_holonomic_sequence(motzkin_numbers(16))
    assert motzkin is not None
    assert motzkin.partial_sums().terms(50) == [Fraction(sum(motzkin_numbers(m + 1))) for m in range(50)]
    # constants
    assert (CATALAN + 1).terms(5) == [2, 2, 3, 6, 15]
    assert (2 - CATALAN).terms(4) == [1, 1, 0, -3]
    assert (3*CATALAN).terms(4) == [3, 3, 6, 15]


def test_cauchy_product_leading_coefficients_with_a_constant_factor() -> None:
    # the leading coefficients of the differential equations have a constant
    # factor which the reduced denominators must keep (a wrong equation and a
    # ValueError before)
    u = HolonomicSequence([[3, 1, -1], [3, -1, 2]], [-4])
    v = HolonomicSequence([[3, 2, -2], [-3, 1, 1], [2, -2, -1]], [-1, -1, Fraction(-4, 3)], start=1)
    U, V = u.terms(40), v.terms(40)
    assert u.cauchy_product(v).terms(40) == [sum((U[k]*V[m - k] for k in range(m + 1)), Fraction(0))
                                             for m in range(40)]
    # a larger product: orders 2 and 3 of the differential equations, degree 6
    u = HolonomicSequence([[-3, 1], [-2, 0], [2, 1]], [2, -1])
    v = HolonomicSequence([[-2, 3, -3], [2, -3, 2], [3, 0, 2]], [-2, Fraction(1, 3)])
    U, V = u.terms(40), v.terms(40)
    assert u.cauchy_product(v).terms(40) == [sum((U[k]*V[m - k] for k in range(m + 1)), Fraction(0))
                                             for m in range(40)]


def test_closure_with_late_start() -> None:
    # 1/n from n = 1 on, a(0) = 0: the harmonic numbers as partial sums
    inverses = HolonomicSequence([[1, 0], [-1, -1]], [0, 1], start=1)
    harmonic = inverses.partial_sums()
    assert harmonic.terms(30) == [sum((Fraction(1, k) for k in range(1, m + 1)), Fraction(0)) for m in range(30)]
    shifted = inverses.shifted(3)
    assert shifted.terms(10) == [Fraction(1, k + 3) for k in range(10)]


def test_equals_and_minimized() -> None:
    # Cassini: F(n + 1)**2 - F(n) F(n + 2) = (-1)**n
    cassini = FIBONACCI.shifted(1)*FIBONACCI.shifted(1) - FIBONACCI*FIBONACCI.shifted(2)
    alternating = HolonomicSequence([[1], [1]], [1])
    assert cassini.equals(alternating)
    assert not cassini.equals(alternating.scaled(2))
    minimal = cassini.minimized()
    assert minimal.order == 1 and minimal.coefficients == [[1], [1]] and minimal.initial == [1]
    # a recurrence which is already minimal stays
    assert CATALAN.minimized() is CATALAN
    apery = guess_holonomic_sequence(apery_numbers(25))
    assert apery is not None and apery.minimized().order == 2


# ---------------------------------------------------------------------------
# generating functions

def apply_ode(function: HolonomicFunction, series: list[Fraction]) -> list[Fraction]:
    """The coefficients of ``sum Q_k f^(k) - g`` for the truncated series,
    exact below ``len(series) - order``."""
    count = len(series) - function.order
    result = [Fraction(0)]*count
    for k, q in enumerate(function.coefficients):
        derivative = [series[m + k]*Fraction(factorial(m + k), factorial(m)) for m in range(len(series) - k)]
        degree = len(q) - 1
        for position, c in enumerate(q):
            power = degree - position
            for m in range(count - power):
                if m < len(derivative):
                    result[m + power] += c*derivative[m]
    for position, c in enumerate(function.inhomogeneous):
        power = len(function.inhomogeneous) - 1 - position
        if power < count:
            result[power] -= c
    return result


def test_differential_equation_of_the_generating_function() -> None:
    sequences = [CATALAN, FIBONACCI, guess_holonomic_sequence(motzkin_numbers(16)),
                 guess_holonomic_sequence(apery_numbers(25)), HolonomicSequence([[-1, 3], [0], [1]], [1, 1]),
                 HolonomicSequence([[1, 0], [-1, -1]], [0, 1], start=1), HolonomicSequence([[1]], [3, 4], start=2)]
    for s in sequences:
        assert s is not None
        for homogeneous in (False, True):
            function = s.generating_function(homogeneous)
            assert not homogeneous or not function.inhomogeneous
            assert apply_ode(function, s.terms(40)) == [0]*(40 - function.order)
            # back to the sequence
            assert function.sequence().terms(40) == s.terms(40)
    assert CATALAN.differential_equation(f, x) == (2*x - 1)*f(x) + (4*x**2 - x)*f(x).diff(x) + 1
    assert FIBONACCI.differential_equation(f, x) == (x**2 + x - 1)*f(x) + x


def test_recurrence_to_differential_equation_symbolic() -> None:
    expr = recurrence_to_differential_equation(y(n + 2) - y(n + 1) - y(n), y(n), f(x))
    assert expr == (x**2 + x - 1)*f(x) + y(0) - x*y(0) + x*y(1)
    numeric = recurrence_to_differential_equation(y(n + 2) - y(n + 1) - y(n), y(n), f(x), [2, 1])
    assert numeric == (x**2 + x - 1)*f(x) + 2 + x - 2*x
    raises(ValueError, lambda: recurrence_to_differential_equation(y(n + 1) - y(n) - 1, y(n), f(x)))


def test_differential_equation_to_recurrence() -> None:
    # Airy: f'' = x f, (n + 3)(n + 2) a(n + 3) = a(n)
    recurrence, start = differential_equation_to_recurrence(Eq(f(x).diff(x, 2), x*f(x)), f(x), y(n))
    assert recurrence == -y(n) + (n**2 + 5*n + 6)*y(n + 3) and start == 0
    recurrence, start = differential_equation_to_recurrence(Eq((1 - 4*x)*f(x).diff(x), 2*f(x)), f(x), y(n))
    assert recurrence == (-4*n - 2)*y(n) + (n + 1)*y(n + 1) and start == 0
    # f' = f + x**2: the relation holds from n = 3 on (f' = f + 1 + ...)
    recurrence, start = differential_equation_to_recurrence(Eq(f(x).diff(x), f(x) + x**2), f(x), y(n))
    assert recurrence == -y(n) + (n + 1)*y(n + 1) and start == 3


def test_holonomic_function() -> None:
    sine = holonomic_function(Eq(f(x).diff(x, 2), -f(x)), f(x), [0, 1])
    assert sine.series(12) == [Fraction(0) if k % 2 == 0 else Fraction((-1)**(k//2), factorial(k)) for k in range(12)]
    # Bessel J0 at its regular singular point: x f'' + f' + x f = 0, only f(0) is free
    bessel = holonomic_function(x*f(x).diff(x, 2) + f(x).diff(x) + x*f(x), f(x), [1])
    assert bessel.series(20) == [Fraction((-1)**(k//2), 4**(k//2)*factorial(k//2)**2) if k % 2 == 0 else Fraction(0)
                                 for k in range(20)]
    # the given coefficient of x contradicts the equation
    raises(ValueError, lambda: holonomic_function(x*f(x).diff(x, 2) + f(x).diff(x) + x*f(x), f(x), [1, 1]))
    # an ordinary point needs as many values as the order
    raises(ValueError, lambda: holonomic_function(Eq(f(x).diff(x, 2), -f(x)), f(x), [0]))
    # an inhomogeneous equation: f' = f + 1, f(0) = 0 is exp(x) - 1
    shifted_exp = holonomic_function(Eq(f(x).diff(x), f(x) + 1), f(x), [0])
    assert shifted_exp.series(10) == [Fraction(0)] + [Fraction(1, factorial(k)) for k in range(1, 10)]
    assert shifted_exp.homogeneous().series(10) == shifted_exp.series(10)
    raises(ValueError, lambda: holonomic_function(Eq(f(x).diff(x), f(x)**2), f(x), [1]))


# ---------------------------------------------------------------------------
# asymptotics

def check_estimate(s: HolonomicSequence, rho: float, alpha: float, mu: int, constant: float, tolerance: float) -> None:
    """``a(N)/(factorial(N)**mu rho**N N**alpha)`` at large ``N`` close to
    the constant (the estimate's own growth is not used)."""
    with mpmath.workdps(30):
        for N in (400, 800):
            value = s.term(N)
            growth = mpmath.factorial(N)**mu*mpmath.mpf(rho)**N*mpmath.mpf(N)**alpha
            ratio = mpmath.mpf(value.numerator)/value.denominator/growth
            assert abs(ratio/constant - 1) < tolerance*400/N


def test_asymptotics_order_one_exact() -> None:
    estimate = CATALAN.asymptotic_estimate()
    assert estimate is not None and estimate.method == 'product'
    assert estimate.as_expr(n) == 4**n/(sqrt(pi)*n**Rational(3, 2))
    check_estimate(CATALAN, 4, -1.5, 0, float(1/mpmath.sqrt(mpmath.pi)), 0.01)
    # binomial(2 n, n) ~ 4**n/sqrt(pi n)
    central = HolonomicSequence([[-4, -2], [1, 1]], [1])
    estimate = central.asymptotic_estimate()
    assert estimate is not None and estimate.as_expr(n) == 4**n/(sqrt(pi)*sqrt(n))
    # n! exactly, and (2 n - 1)!! = (2 n)!/(2**n n!) ~ 2**n n!/sqrt(pi n)
    estimate = HolonomicSequence([[-1, -1], [1]], [1]).asymptotic_estimate()
    assert estimate is not None and estimate.as_expr(n) == factorial_expr(n)
    estimate = HolonomicSequence([[-2, -1], [1]], [1]).asymptotic_estimate()
    assert estimate is not None and estimate.as_expr(n) == 2**n*factorial_expr(n)/(sqrt(pi)*sqrt(n))
    # 1/n from n = 1 on: an exact constant 1 although a(0) = 0
    estimate = HolonomicSequence([[1, 0], [-1, -1]], [0, 1], start=1).asymptotic_estimate()
    assert estimate is not None and estimate.as_expr(n) == 1/n
    # alternating signs: a(n + 1) = -(n + 1) a(n), a(0) = -1: -(-1)**n n!
    estimate = HolonomicSequence([[1, 1], [1]], [-1]).asymptotic_estimate()
    assert estimate is not None and estimate.as_expr(n) == -(-1)**n*factorial_expr(n) and estimate.sign == -1
    # complex roots: a(n + 1) = (n**2 + 1)/(n**2 + 3) a(n), the constant
    # gamma(i sqrt(3)) gamma(-i sqrt(3))/(gamma(i) gamma(-i)) = sinh(pi)/(sqrt(3) sinh(sqrt(3) pi))
    # (|gamma(i y)|**2 = pi/(y sinh(pi y)))
    s = HolonomicSequence([[-1, 0, -1], [1, 0, 3]], [1])
    estimate = s.asymptotic_estimate()
    assert estimate is not None and estimate.power == 0 and estimate.base == 1
    assert estimate.constant is not None and estimate.sign == 1
    with mpmath.workdps(30):
        known = mpmath.sinh(mpmath.pi)/(mpmath.sqrt(3)*mpmath.sinh(mpmath.sqrt(3)*mpmath.pi))
        computed = mpmath.mpf(str(real_part(estimate.constant.evalf(30))))
        assert abs(computed/known - 1) < mpmath.mpf(10)**-25
        value = s.term(4000)
        assert abs(mpmath.mpf(value.numerator)/value.denominator/known - 1) < 1e-3


def test_asymptotics_birkhoff_adams() -> None:
    motzkin = guess_holonomic_sequence(motzkin_numbers(16))
    assert motzkin is not None
    estimate = motzkin.asymptotic_estimate()
    assert estimate is not None and estimate.method == 'Birkhoff-Adams' and estimate.sign == 1
    assert estimate.growth(n) == 3**n/n**Rational(3, 2) and estimate.constant is None
    # the constant is 3 sqrt(3)/(2 sqrt(pi)) (Flajolet-Sedgewick, Analytic Combinatorics, VI.5)
    check_estimate(motzkin, 3, -1.5, 0, float(3*mpmath.sqrt(3)/(2*mpmath.sqrt(mpmath.pi))), 0.02)
    apery = guess_holonomic_sequence(apery_numbers(25))
    assert apery is not None
    estimate = apery.asymptotic_estimate()
    assert estimate is not None and estimate.sign == 1
    assert estimate.base == 17 + 12*sqrt(2) and estimate.power == Rational(-3, 2)
    # (1 + sqrt(2))**2/(2**(9/4) pi**(3/2)) (van der Poorten, A proof that Euler missed)
    rho = 17 + 12*mpmath.sqrt(2)
    check_estimate(apery, float(rho), -1.5, 0, float((1 + mpmath.sqrt(2))**2/(2**2.25*mpmath.pi**1.5)), 0.02)
    # central Delannoy numbers ~ (3 + 2 sqrt(2))**n/sqrt(n)
    delannoy = guess_holonomic_sequence(delannoy_numbers(20))
    assert delannoy is not None
    estimate = delannoy.asymptotic_estimate()
    assert estimate is not None and estimate.base == 3 + 2*sqrt(2) and estimate.power == Rational(-1, 2)
    # Fibonacci: the golden ratio, the constant 1/sqrt(5)
    estimate = FIBONACCI.asymptotic_estimate()
    assert estimate is not None and estimate.base == Rational(1, 2) + sqrt(5)/2 and estimate.power == 0
    check_estimate(FIBONACCI, float((1 + mpmath.sqrt(5))/2), 0, 0, float(1/mpmath.sqrt(5)), 1e-10)


def test_asymptotics_negative_and_factorial() -> None:
    # (-2)**n + 1: the dominant root is negative
    s = HolonomicSequence([[-2], [1], [1]], [2, -1])
    assert s.terms(6) == [2, -1, 5, -7, 17, -31]
    estimate = s.asymptotic_estimate()
    assert estimate is not None and estimate.as_expr(n, Integer(1)) == (-2)**n and estimate.sign == 1
    # the derangements ~ n!/e: a polygon of two edges (Wong and Li)
    d = HolonomicSequence([[-1, -1], [-1, -1], [1]], [1, 0])
    assert d.terms(30) == fractions(derangements(30))
    estimate = d.asymptotic_estimate()
    assert estimate is not None and estimate.method == 'Wong-Li' and estimate.growth(n) == factorial_expr(n)
    check_estimate(d, 1, 0, 1, float(1/mpmath.e), 1e-10)
    # a single edge of slope -1: a(n + 2) = (n + 1)(3 a(n + 1) - 2 (n + 2) a(n))... built as n!*b(n)
    # with b(n + 2) = 3 b(n + 1) - 2 b(n): a(n) = n! (2**n + 1)
    s = HolonomicSequence([[2, 6, 4], [-3, -6], [1]], [2, 3])
    assert s.terms(10) == [Fraction(factorial(k)*(2**k + 1)) for k in range(10)]
    estimate = s.asymptotic_estimate()
    assert estimate is not None and estimate.method == 'Birkhoff-Adams'
    assert estimate.growth(n) == 2**n*factorial_expr(n) and estimate.power == 0


def test_asymptotics_not_proved() -> None:
    # a subdominant solution: 2**(-n) solves a(n + 2) - 5/2 a(n + 1) + a(n) = 0, whose dominant
    # root is 2; the certificate never finds the state in the cone, and no growth 2**n is claimed
    s = HolonomicSequence([[2], [-5], [2]], [1, Fraction(1, 2)])
    assert s.asymptotic_estimate() is None
    # two roots of the same modulus
    assert HolonomicSequence([[-4], [0], [1]], [2, 0]).asymptotic_estimate() is None
    # a double root: n 2**n
    assert HolonomicSequence([[4], [-4], [1]], [0, 2]).asymptotic_estimate() is None
    # the involutions grow like factorial(n)**(1/2) exp(sqrt(n)): a fractional slope
    involutions = HolonomicSequence([[-1, -1], [-1], [1]], [1, 1])
    assert involutions.terms(8) == [1, 1, 2, 4, 10, 26, 76, 232]
    assert involutions.asymptotic_estimate() is None
    formal = involutions.formal_solutions()
    assert len(formal) == 2 and all(s.factorial_power == Fraction(1, 2) and s.power is None for s in formal)


def test_asymptotics_eventually_zero() -> None:
    estimate = HolonomicSequence([[-1, 5], [1]], [1]).asymptotic_estimate()
    assert estimate is not None and estimate.sign == 0 and estimate.as_expr(n) == 0


def test_formal_solutions() -> None:
    d = HolonomicSequence([[-1, -1], [-1, -1], [1]], [1, 0])
    solutions = d.formal_solutions()
    assert [s.as_expr(n) for s in solutions] == [(-1)**n/n, factorial_expr(n)]
    # the formal solution (-1)**n/n: the recurrence on it is of lower order
    double = HolonomicSequence([[4], [-4], [1]], [0, 2]).formal_solutions()
    assert len(double) == 1 and double[0].multiplicity == 2 and double[0].power is None and double[0].base == 2
    apery = guess_holonomic_sequence(apery_numbers(25))
    assert apery is not None
    assert {s.base for s in apery.formal_solutions()} == {17 + 12*sqrt(2), 17 - 12*sqrt(2)}
    assert {s.power for s in apery.formal_solutions()} == {Rational(-3, 2)}

