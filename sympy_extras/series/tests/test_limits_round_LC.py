"""Regression tests of the limits round, task LC (limits of sequences):
each test has assertions which failed before its fix (a wrong value,
``None`` or an error; the others guard what is kept), and the new values
are checked against the terms computed with mpmath far out."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import E, GoldenRatio, Rational, Symbol, TribonacciConstant, oo, pi, sqrt
from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.concrete.expr_with_limits import Product
from sympy_extras.functions import (andre, bell, bernoulli, ceiling, cos, euler, exp, factorial, fibonacci, floor, frac,
                                    genocchi, log, lucas, partition, sin, sinh, tribonacci)
from sympy_extras.series.limitseq import limit_seq

n = Symbol('n', integer=True, positive=True)
k = Symbol('k', integer=True)


def _number(e: Expr) -> mpmath.mpf:
    value = numeric_value(e, 60)
    assert value is not None, e
    return mpmath.re(value)


def _close_far_out(term: Callable[[int], mpmath.mpf], value: Expr, sizes: tuple[int, ...] = (200, 1600)) -> None:
    """The terms at the sizes approach ``value``, the last within 1e-2."""
    target = _number(value)
    errors = [abs(term(size) - target) for size in sizes]
    assert errors[-1] < errors[0] and errors[-1] < 1e-2, (value, errors)


def _bounds_far_out(term: Callable[[int], mpmath.mpf], bounds: Expr, start: int, count: int) -> None:
    """The least and the greatest of ``count`` terms from ``start`` are the
    ends of the bounds within 2e-2."""
    assert isinstance(bounds, AccumBounds)
    values = [term(size) for size in range(start, start + count)]
    assert abs(min(values) - _number(bounds.min)) < 2e-2, (bounds, min(values))
    assert abs(max(values) - _number(bounds.max)) < 2e-2, (bounds, max(values))


def test_bounds_of_a_function_are_not_those_of_the_sequence() -> None:
    # the bug: the bounds of the limit of the function of a real variable were returned, although the terms
    # at the integers converge: sin(pi*sqrt(n**2 + 1)) is (-1)**n*sin(pi*(sqrt(n**2 + 1) - n)), which tends
    # to 0 (AccumBounds(-1, 1) was returned)
    assert limit_seq(sin(pi*sqrt(n**2 + 1)), n) == 0
    assert limit_seq(sin(pi*sqrt(n**2 + n))**2, n) == 1
    assert limit_seq(sin(pi*(n + 1/n)), n) == 0
    found = limit_seq(n*sin(pi*sqrt(n**2 + 1)), n)
    assert found == accum_bounds(-pi/2, pi/2)
    with mpmath.workdps(40):
        _bounds_far_out(lambda size: size*mpmath.sin(mpmath.pi*mpmath.sqrt(size**2 + 1)), found, 2000, 40)
        _close_far_out(lambda size: mpmath.sin(mpmath.pi*mpmath.sqrt(size**2 + size))**2, Rational(1))
    assert limit_seq(n*sin(pi*(n + 1/n)), n) == accum_bounds(-pi, pi)
    # the values of a power, a factorial or an exponential modulo 2*pi are not known: no limit
    assert limit_seq(sin(2**n), n) is None
    assert limit_seq(sin(factorial(n)), n) is None
    # dense values keep the bounds (Weyl; a slowly varying argument)
    for e in (sin(n**2), sin(sqrt(n)), sin(pi*sqrt(2)*n), cos(log(n)), sin(n)):
        assert limit_seq(e, n) == accum_bounds(-1, 1), e


def test_factorial_times_a_series_constant() -> None:
    # the bug: limit_seq(n*sin(2*pi*E*factorial(n)), n) was AccumBounds(-oo, oo); E*n! is an integer plus
    # 1/(n + 1) + 1/((n + 1)*(n + 2)) + ..., and the limit is 2*pi
    assert limit_seq(n*sin(2*pi*E*factorial(n)), n) == 2*pi
    assert limit_seq(sin(2*pi*E*factorial(n)), n) == 0
    assert limit_seq(n**2*(1 - cos(2*pi*E*factorial(n))), n) == 2*pi**2
    assert limit_seq(n*sin(2*pi*E*factorial(n + 1)), n) == 2*pi
    # an odd multiple of pi: the parity of the integer part, n + 1 modulo 2
    assert limit_seq(n*sin(pi*E*factorial(n)), n) == accum_bounds(-pi, pi)
    # 1/E: the tail alternates; sinh(1): the odd terms of the series of E only
    assert limit_seq(n*sin(2*pi*factorial(n)/E), n) == accum_bounds(-2*pi, 2*pi)
    assert limit_seq(n*sin(2*pi*sinh(1)*factorial(n)), n) == accum_bounds(0, 2*pi)
    assert limit_seq(sin(pi*E*factorial(n)/2)**2, n) == accum_bounds(0, 1)

    def term(f: Callable[[mpmath.mpf], mpmath.mpf]) -> Callable[[int], mpmath.mpf]:
        def at(size: int) -> mpmath.mpf:
            with mpmath.workdps(int(mpmath.log10(mpmath.factorial(size))) + 40):
                return +f(mpmath.mpf(size))
        return at

    _close_far_out(term(lambda s: s*mpmath.sin(2*mpmath.pi*mpmath.e*mpmath.factorial(s))), 2*pi, (60, 300))
    _close_far_out(term(lambda s: s**2*(1 - mpmath.cos(2*mpmath.pi*mpmath.e*mpmath.factorial(s)))), 2*pi**2,
                   (60, 300))
    for e, f in ((n*sin(2*pi*factorial(n)/E), lambda s: s*mpmath.sin(2*mpmath.pi*mpmath.factorial(s)/mpmath.e)),
                 (n*sin(2*pi*sinh(1)*factorial(n)), lambda s: s*mpmath.sin(2*mpmath.pi*mpmath.sinh(1)*mpmath.factorial(s))),
                 (n*sin(pi*E*factorial(n)), lambda s: s*mpmath.sin(mpmath.pi*mpmath.e*mpmath.factorial(s)))):
        bounds = limit_seq(e, n)
        assert bounds is not None
        _bounds_far_out(term(f), bounds, 1200, 4)


def test_integer_parts_and_signs_by_the_classes() -> None:
    # the bug: frac(n/2) had the bounds AccumBounds(0, 1) of the function; it takes the values 0 and 1/2
    assert limit_seq(frac(n/2), n) == accum_bounds(0, Rational(1, 2))
    assert limit_seq(frac(n/3 + Rational(1, 2)), n) == accum_bounds(Rational(1, 6), Rational(5, 6))
    assert limit_seq(ceiling(n/2) - n/2, n) == accum_bounds(0, Rational(1, 2))
    # (None before)
    assert limit_seq((-1)**floor(n/2), n) == accum_bounds(-1, 1)
    assert limit_seq((-1)**floor(n/3)*n/(n + 1), n) == accum_bounds(-1, 1)
    assert limit_seq(cos(pi*n**2), n) == accum_bounds(-1, 1)
    assert limit_seq((-1)**(n*(n - 1)/2), n) == accum_bounds(-1, 1)
    assert limit_seq(floor(n/3)/n, n) == Rational(1, 3)


def test_bernoulli_euler_and_genocchi_numbers() -> None:
    # the bug: limit_seq(bernoulli(2*n)*(2*pi)**(2*n)/(factorial(2*n)*(-1)**(n + 1)), n) was None after
    # 38 s; bernoulli(2*n) = (-1)**(n + 1)*2*(2*n)!*zeta(2*n)/(2*pi)**(2*n)
    assert limit_seq(bernoulli(2*n)*(2*pi)**(2*n)/(factorial(2*n)*(-1)**(n + 1)), n) == 2
    assert limit_seq(bernoulli(2*n + 2)/(bernoulli(2*n)*n**2), n) == -1/pi**2
    assert limit_seq(bernoulli(n)/factorial(n), n) == 0
    assert limit_seq(bernoulli(n)*(2*pi)**n/factorial(n), n) == accum_bounds(-2, 2)
    assert limit_seq(euler(2*n)*(pi/2)**(2*n + 1)/(factorial(2*n)*(-1)**n), n) == 2
    assert limit_seq(euler(2*n + 2)/(euler(2*n)*n**2), n) == -16/pi**2
    assert limit_seq(genocchi(2*n)*(2*pi)**(2*n)/((-1)**n*factorial(2*n)*(4**n - 1)), n) == 4
    with mpmath.workdps(30):
        _close_far_out(lambda size: mpmath.bernoulli(2*size + 2)/(mpmath.bernoulli(2*size)*size**2), -1/pi**2, (20, 160))
        _close_far_out(lambda size: mpmath.eulernum(2*size + 2)/(mpmath.eulernum(2*size)*size**2), -16/pi**2,
                       (40, 640))


def test_lucas_bell_tribonacci_andre_and_partition_numbers() -> None:
    # (all None before; Binet's formula for the Lucas numbers, asymptotic equivalents for the others)
    assert limit_seq(lucas(n)/fibonacci(n), n) == sqrt(5)
    assert limit_seq(lucas(n + 1)/lucas(n), n) == GoldenRatio
    assert limit_seq(fibonacci(n)**(1/n), n) == GoldenRatio
    assert limit_seq(bell(n)/factorial(n), n) == 0
    assert limit_seq(tribonacci(n + 1)/tribonacci(n), n) == TribonacciConstant
    assert limit_seq(andre(n)*(pi/2)**(n + 1)/factorial(n), n) == 2
    assert limit_seq(partition(n)*4*sqrt(3)*n/exp(pi*sqrt(2*n/3)), n) == 1
    # an equivalent is not taken in a sum, nor in a power whose exponent grows
    from sympy_extras.series.sequencenumbers import number_equivalents
    assert number_equivalents(bell(n)/factorial(n) - 1/n, n) is None
    assert number_equivalents(bell(n)**n, n) is None
    assert number_equivalents(bell(n)**(1/n)/n, n) is not None
    with mpmath.workdps(30):
        _close_far_out(lambda size: mpmath.bell(size)/mpmath.factorial(size), Rational(0), (20, 160))


def test_roots_by_the_quotients_of_consecutive_terms() -> None:
    # the bug: limit_seq((n**n/factorial(n))**(1/n), n) was oo and that of (factorial(2*n)/(factorial(n)*n**n))**(1/n)
    # was 0 (Gruntz's algorithm on exp(loggamma); SymPy has both); a(n)**(1/n) tends to the limit of
    # a(n + 1)/a(n)
    assert limit_seq((n**n/factorial(n))**(1/n), n) == E
    assert limit_seq((factorial(2*n)/(factorial(n)*n**n))**(1/n), n) == 4*exp(-1)
    assert limit_seq(Product(1 + k/n, (k, 1, n))**(1/n), n) == 4*exp(-1)
    with mpmath.workdps(30):
        _close_far_out(lambda size: (mpmath.mpf(size)**size/mpmath.factorial(size))**(mpmath.mpf(1)/size), E)


def test_simpler_forms_of_numbers() -> None:
    # right before, in longer forms: 1/(gamma(1 - I)*gamma(1 + I)), 8/((sqrt(3) - 3*I)*(sqrt(3) + 3*I))
    assert limit_seq(Product(1 + 1/k**2, (k, 1, n)), n) == sinh(pi)/pi
    assert limit_seq(Product((k**3 - 1)/(k**3 + 1), (k, 2, n)), n) == Rational(2, 3)
    assert limit_seq(fibonacci(2*n)/fibonacci(n)**2, n) == sqrt(5)
    assert limit_seq(fibonacci(n)*sqrt(5)/GoldenRatio**n, n) == 1


def test_limit_in_an_integer_variable_at_infinity() -> None:
    # the bug (core/limits.py, SymPy too): the limit of m*sin(pi/m) at oo was 0 for an integer m, and that of
    # sin(pi/(2*m)) was -I for an odd m: 1/m was written in m, whose assumptions made sin(pi*m) 0
    from sympy_extras.core.limits import limit
    m = Symbol('m', integer=True, positive=True)
    odd = Symbol('o', odd=True, positive=True)
    assert limit(m*sin(pi/m), m, oo) == pi
    assert limit(sin(pi/(2*odd)), odd, oo) == 0
    assert limit(odd*sin(pi/(2*odd)), odd, oo) == pi/2
    assert limit_seq(n*sin(pi/n), n) == pi
    assert limit_seq(n*sin(pi/(2*n)), n) == pi/2


def test_convergent_products_without_a_closed_form() -> None:
    # (None before) the partial products tend to the infinite product, which is not 0: the sum of f(k) - 1,
    # of one sign, converges, and every factor is positive
    assert limit_seq(Product(1 + 1/2**k, (k, 1, n)), n) == Product(1 + 1/2**k, (k, 1, oo))
    assert limit_seq(Product(1 + 1/2**k, (k, 1, n))/(n + 1)*n, n) == Product(1 + 1/2**k, (k, 1, oo))
    # the infinite product is not taken in a sum, nor for a product which diverges
    assert limit_seq(n*(Product(1 + 1/2**k, (k, 1, n)) - 1), n) in (oo, None)
    assert limit_seq(Product(1 + 1/k, (k, 1, n))/n, n) == 1
    with mpmath.workdps(30):
        value = mpmath.nprod(lambda j: 1 + mpmath.mpf(2)**-j, [1, mpmath.inf])
        partial = mpmath.fprod(1 + mpmath.mpf(2)**-j for j in range(1, 200))
        assert abs(value - partial) < 1e-25


def test_means_of_fractional_parts() -> None:
    # (None before) the fractional parts of k*sqrt(2) are equidistributed in [0, 1) (Weyl): the mean of a
    # polynomial in them is its integral over [0, 1]; a rational slope: the mean over a period
    from sympy_extras.concrete.expr_with_limits import Sum
    assert limit_seq(Sum(frac(k*sqrt(2)), (k, 1, n))/n, n) == Rational(1, 2)
    assert limit_seq(Sum(frac(k*sqrt(2))**2, (k, 1, n))/n, n) == Rational(1, 3)
    assert limit_seq(Sum(frac(k/3), (k, 1, n))/n, n) == Rational(1, 3)
    assert limit_seq(Sum(frac(k*pi), (k, 1, n))**2/n**2, n) == Rational(1, 4)
    with mpmath.workdps(30):
        _close_far_out(lambda size: mpmath.fsum(mpmath.frac(j*mpmath.sqrt(2))**2 for j in range(1, size + 1))/size,
                       Rational(1, 3), (500, 8000))
