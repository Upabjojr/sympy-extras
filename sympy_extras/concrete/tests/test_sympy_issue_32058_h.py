"""The findings of sympy/sympy#32058 (group H: Sum, Product, Sum.evalf,
gosper) on the native sums and products, checked against the terms added
or multiplied one by one (Karr's convention for reversed ranges) and
against mpmath."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import mpmath
import pytest

from sympy_extras.concrete.delta import deltaproduct
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.gosper import gosper_sum
from sympy_extras.core import E, Expr, Integer, Rational, S, Symbol, nan, oo, zoo
from sympy_extras.functions import binomial, factorial
from sympy_extras.functions.special.tensor_functions import KroneckerDelta

k, n, j, m = (Symbol(s, integer=True) for s in 'knjm')
N = Symbol('N', integer=True, nonnegative=True)
x = Symbol('x')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)


def _rational(q: Fraction) -> Expr:
    return Rational(q.numerator, q.denominator)


def _value(e: object) -> complex:
    assert isinstance(e, Expr)
    return complex(e.evalf(30))


def _karr_sum(term: Callable[[int], Fraction], a: int, b: int) -> Fraction:
    """The sum from ``a`` to ``b`` in Karr's convention."""
    if b >= a - 1:
        return sum((term(i) for i in range(a, b + 1)), Fraction(0))
    return -sum((term(i) for i in range(b + 1, a)), Fraction(0))


def _karr_product(term: Callable[[int], Fraction], a: int, b: int) -> Fraction | None:
    """The product from ``a`` to ``b`` in Karr's convention, ``None`` for
    the reciprocal of 0."""
    p = Fraction(1)
    for i in (range(a, b + 1) if b >= a - 1 else range(b + 1, a)):
        p *= term(i)
    if b >= a - 1:
        return p
    return None if p == 0 else 1 / p


def _binomial2(t: int) -> Fraction:
    return Fraction(t * (t - 1), 2)


def test_series_past_a_zero_term() -> None:
    # SE2: Sum(k*2**k, (k, -oo, 3)) was 34 (the hypergeometric series of the
    # reflected terms stopped at the zero term k = 0, and the terms before
    # it were added twice), (-oo, 1) 2, (-oo, 2) 10; Sum(k/2**k, (k, -2, oo))
    # was not evaluated. S(b) = (b - 1)*2**(b + 1) is the sum of k*2**k to b.
    for b in range(-3, 5):
        assert Sum(k * 2**k, (k, -oo, b)).doit() == (b - 1) * Rational(2)**(b + 1), b
    assert Sum(k * 3**k, (k, -oo, 2)).doit() == Rational(81, 4)    # was 21
    assert Sum(k**2 * 2**k, (k, -oo, 1)).doit() == 8               # was 2
    # forward: the sum of k/2**k from 1 on is 2, the terms before it added
    for a, expected in ((-1, 0), (-2, -8), (-3, -32)):
        before = _karr_sum(lambda t: Fraction(t) * Fraction(2)**(-t), a, 0)
        assert expected == 2 + before
        assert Sum(k / 2**k, (k, a, oo)).doit() == expected, a
    # the series of k*x**k from -1, at x = 1/3: -3 + 3/4
    found = Sum(k * x**k, (k, -1, oo)).doit()
    assert found.subs(x, Rational(1, 3)) == Rational(-9, 4)
    # a pole of the term ratio at k = -3 (1/(k + 3)! is 0 before): -2*E
    found = Sum(k / factorial(k + 3), (k, -3, oo)).doit()
    mpmath.mp.dps = 30
    exact = mpmath.nsum(lambda t: t / mpmath.factorial(t + 3), [-3, mpmath.inf])
    assert abs(_value(found) - complex(exact)) < 1e-25
    assert found == -2 * E


def test_reversed_non_integer_limits() -> None:
    # SE11: RecursionError (the limits were reversed back and forth). A
    # non-integer limit is taken in the closed form S(b) - S(a - 1), S(t) =
    # t*(t + 1)/2 for k and t*(t + 1)*(2*t + 1)/6 for k**2
    def first(t: Fraction) -> Fraction:
        return t * (t + 1) / 2

    def second(t: Fraction) -> Fraction:
        return t * (t + 1) * (2 * t + 1) / 6

    for a, b in ((Fraction(5, 2), Fraction(1)), (Fraction(3, 2), Fraction(1)), (Fraction(1), Fraction(5, 2))):
        assert Sum(k, (k, _rational(a), _rational(b))).doit() == _rational(first(b) - first(a - 1)), (a, b)
    a, b = Fraction(7, 2), Fraction(1)
    assert Sum(k**2, (k, _rational(a), _rational(b))).doit() == _rational(second(b) - second(a - 1))


def test_gosper_sum_with_a_removable_pole_of_the_certificate() -> None:
    # SE4: gosper_sum(binomial(n - k, 2), (k, 0, n - 1)) was 0 (the term at
    # the upper end is 0 where the certificate has a pole); SE5:
    # gosper_sum(binomial(-k, 2), (k, 0, N)) was 0 (the certificate,
    # uncancelled, had a pole at k = 0). Checked at every integer n,
    # reversed ranges included.
    cases: list[tuple[Expr, tuple[Symbol, Expr, Expr], Callable[[int, int], Fraction], Callable[[int], tuple[int, int]]]]
    cases = [(binomial(n - k, 2), (k, Integer(0), n - 1), lambda t, v: _binomial2(v - t), lambda v: (0, v - 1)),
             (binomial(n - k, 2), (k, Integer(0), n), lambda t, v: _binomial2(v - t), lambda v: (0, v)),
             (binomial(n - k, 2), (k, Integer(1), n - 1), lambda t, v: _binomial2(v - t), lambda v: (1, v - 1)),
             (binomial(n - k, 2) * 2**k, (k, Integer(0), n - 1),
              lambda t, v: _binomial2(v - t) * Fraction(2)**t, lambda v: (0, v - 1)),
             (binomial(-k, 2), (k, Integer(0), n), lambda t, v: _binomial2(-t), lambda v: (0, v))]
    for term, limits, exact, bounds in cases:
        found = gosper_sum(term, limits)
        assert found is not None, term
        for v in range(-5, 10):
            low, high = bounds(v)
            expected = _karr_sum(lambda t: exact(t, v), low, high)
            got = found.subs(n, Integer(v))
            if got.has(zoo, nan):
                continue
            assert got == _rational(expected), (term, limits, v, got, expected)
        # defined for every n >= 0 (where the certificate has a pole for some n, as at k = 1 for n = 2, gosper_sum
        # holds only for the others: Sum.doit adds their cases)
        if term in (binomial(n - k, 2), binomial(-k, 2)) and limits[1] == 0:
            for v in range(0, 10):
                assert not found.subs(n, Integer(v)).has(zoo, nan), (term, v)
    # (-1)**k*binomial(-k, 4) from 0 to N was -1/32
    found = gosper_sum((-1)**k * binomial(-k, 4), (k, Integer(0), N))
    assert found is not None
    # (at N = 0 the certificate has a pole at the upper end: Sum.doit adds that case)
    assert Sum((-1)**k * binomial(-k, 4), (k, 0, N)).doit().subs(N, Integer(0)) == 0
    for v in range(1, 8):
        expected = _karr_sum(lambda t: Fraction((-1)**t * t * (t + 1) * (t + 2) * (t + 3), 24), 0, v)
        assert found.subs(N, Integer(v)) == _rational(expected), v


def test_alternating_series_in_evalf() -> None:
    # SC2: the exponent of the polynomial decay took the sign of the leading
    # coefficient of the numerator for positive: the divergent sum of
    # (-1)**k*(k + 3)/(k + 2) was 1.30685281944005, and the convergent one
    # of (-1)**k/(k - 1/2) raised "Sum diverges like n^0"
    for f in ((-1)**k * (k + 3) / (k + 2), (-1)**k * (2 * k + 1) / (2 * k + 3)):
        with pytest.raises(ValueError, match='diverges'):
            Sum(f, (k, 0, oo))._numeric_node(53)
    mpmath.mp.dps = 30
    found = Sum((-1)**k / (k - S.Half), (k, 0, oo)).evalf(30)
    assert abs(_value(found) - complex(-2 - mpmath.pi / 2)) < 1e-25
    found = Sum((-1)**k / (2 * k - 5), (k, 0, oo)).evalf(20)
    exact = mpmath.nsum(lambda t: (-1)**int(t) / (2 * t - 5), [0, mpmath.inf])
    assert abs(_value(found) - complex(exact)) < 1e-15
    # the ones which were right stay right: log(2) and pi/4
    assert abs(_value(Sum((-1)**k / (k + 1), (k, 0, oo)).evalf(20)) - complex(mpmath.log(2))) < 1e-15
    assert abs(_value(Sum((-1)**k / (2 * k + 1), (k, 0, oo)).evalf(20)) - complex(mpmath.pi / 4)) < 1e-15


def test_alternating_series_decaying_like_a_fractional_power() -> None:
    # SC2: Richardson's extrapolation gives wrong digits for terms decaying
    # like n**(-1/2) (mpmath: 0.70965 for 1/sqrt(2) at 15 digits), and its
    # loop never ended: no numerical value is claimed
    found = Sum((-1)**k * binomial(2 * k, k) / 4**k, (k, 0, oo)).evalf()
    if not found.has(Sum):
        assert abs(_value(found) - 2**-0.5) < 1e-12


def test_delta_product_with_a_delta_inside_a_factor() -> None:
    # SP1: the product of 1 + x*(1 + KroneckerDelta(k, 2)) from 1 to 3 was
    # 4*x + 1 (the term x*(1 + KroneckerDelta(k, 2)) was taken for a delta)
    assert (Product(1 + x * (1 + KroneckerDelta(k, 2)), (k, 1, 3)).doit()
            - (1 + x)**2 * (1 + 2 * x)).expand() == 0
    found = Product(1 + x * (1 + KroneckerDelta(k, j)), (k, 1, n)).doit()
    for xv in (Fraction(2), Fraction(-1), Fraction(1, 3)):
        for nv in range(-4, 6):
            for jv in range(-3, 6):
                expected = _karr_product(lambda t: 1 + xv * (1 + (t == jv)), 1, nv)
                got = found.subs({x: _rational(xv), n: Integer(nv), j: Integer(jv)})
                if expected is None:
                    assert got.has(zoo, nan), (xv, nv, jv, got)
                else:
                    assert got == _rational(expected), (xv, nv, jv, got, expected)


def test_delta_product_over_reversed_ranges() -> None:
    # SP8: the product of 2*KroneckerDelta(k, j) from 1 to n was 0 at n = -1,
    # j = 0 (Karr: 1/2); the product of 1 + KroneckerDelta(k, j) from 1 to -2
    # was 1 (Karr: 1/((1 + KroneckerDelta(0, j))*(1 + KroneckerDelta(-1, j))))
    for f, term in ((2 * KroneckerDelta(k, j), lambda t, jv: Fraction(2 * (t == jv))),
                    (1 + KroneckerDelta(k, j), lambda t, jv: Fraction(1 + (t == jv)))):
        found = Product(f, (k, 1, n)).doit()
        for nv in range(-4, 6):
            for jv in range(-3, 6):
                expected = _karr_product(lambda t: term(t, jv), 1, nv)
                got = found.subs({n: Integer(nv), j: Integer(jv)})
                if expected is None:
                    assert got.has(zoo, nan), (f, nv, jv, got)
                else:
                    assert got == _rational(expected), (f, nv, jv, got, expected)
    for low, high in ((1, -2), (3, 0), (0, -3), (2, 2), (1, 0)):
        found = deltaproduct(1 + KroneckerDelta(k, j), (k, Integer(low), Integer(high)))
        for jv in range(-4, 5):
            expected = _karr_product(lambda t: Fraction(1 + (t == jv)), low, high)
            assert expected is not None
            assert found.subs(j, Integer(jv)) == _rational(expected), (low, high, jv)


def test_delta_product_without_a_delta_term() -> None:
    # SP11: AssertionError (SymPy: RecursionError): after the delta of k the
    # rest KroneckerDelta(j, m) + k has no delta of k
    for f, term in ((KroneckerDelta(j, k) + KroneckerDelta(j, m) + k,
                     lambda t, jv, mv, xv: Fraction((jv == t) + (jv == mv) + t)),
                    (KroneckerDelta(j, k) + x + KroneckerDelta(j, m),
                     lambda t, jv, mv, xv: (jv == t) + xv + (jv == mv))):
        for limits in ((k, 1, 3), (k, 1, n)):
            found = Product(f, limits).doit()
            for mv in (2, 7):
                for xv in (Fraction(2), Fraction(-1)):
                    for nv in (range(-4, 6) if limits[2] == n else range(3, 4)):
                        for jv in range(-3, 6):
                            expected = _karr_product(lambda t: term(t, jv, mv, xv), 1, nv)
                            got = found.subs({x: _rational(xv), n: Integer(nv), j: Integer(jv), m: Integer(mv)})
                            if expected is None:
                                assert got.has(zoo, nan), (f, nv, jv, mv, got)
                            else:
                                assert got == _rational(expected), (f, nv, jv, mv, xv, got, expected)


def test_products_of_factors_which_do_not_commute() -> None:
    # SP3: the product of A**k*B from 1 to n was B**n*A**(n**2/2 + n/2), at
    # n = 2 B**2*A**3 where it is A*B*A**2*B
    for f in (A**k * B, A**k * B**k, A * B**k):
        found = Product(f, (k, 1, n)).doit()
        for nv in range(0, 4):
            expected: Expr = Integer(1)
            for t in range(1, nv + 1):
                expected = expected * f.subs(k, Integer(t))
            assert found.subs(n, Integer(nv)).doit() == expected, (f, nv)
    assert Product(A**k * B, (k, 1, 2)).doit() == A * B * A**2 * B
    # a commutative factor which depends on k and a constant one which does not commute
    found = Product(x**k * A * B, (k, 1, n)).doit()
    for nv in range(0, 4):
        expected = Integer(1)
        for t in range(1, nv + 1):
            expected = expected * x**t * A * B
        assert (found.subs(n, Integer(nv)) - expected).expand() == 0, nv
    # SP14: PolynomialError (SymPy: AttributeError) for a polynomial in k with
    # a coefficient which does not commute
    found = Product(A * k, (k, 1, n)).doit()
    assert found == factorial(n) * A**n
    for f in (A + k, A * k + B):
        found = Product(f, (k, 1, n)).doit()
        assert found.subs(n, Integer(2)).doit() == f.subs(k, Integer(1)) * f.subs(k, Integer(2))
