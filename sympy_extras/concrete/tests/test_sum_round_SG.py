"""Summation round, task SG: sums of C-finite sequences (``cfinite``),
telescoping products of doubling arguments and rising factorials over
factorials (``products``).

The closed forms are checked against the terms added or multiplied one by
one, exactly at the integers (Karr's convention below the range), and the
infinite ones against partial sums and products computed by mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.concrete.cfinite import cfinite_sum
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.products import _trig_nodes, mahler_telescoper, plain_factorials, product
from sympy_extras.concrete.summations import summation
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import ComplexInfinity, NaN
from sympy_extras.core.relational import Eq, Lt, Ne
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.functions import cos, cosh, factorial, log, rf, sin, sinh
from sympy_extras.functions.combinatorial.factorials import Factorial, RisingFactorial
from sympy_extras.functions.combinatorial.numbers import fibonacci, lucas, tribonacci
from sympy_extras.functions.elementary.complexes import Abs
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.polynomials import chebyshevt, chebyshevu
from sympy_extras.polys.polytools import cancel

k = Symbol('k', integer=True)
n = Symbol('n', integer=True)
x = Symbol('x')


def _e(b: object) -> Expr:
    assert isinstance(b, Expr)
    return b


def _zero(e: Expr) -> bool:
    return expand(e) == 0 or cancel(e) == 0


def _direct_sum(f: Expr, a: int, m: int) -> Expr:
    if m >= a - 1:
        return add(*[_e(f.subs(k, Integer(j))) for j in range(a, m + 1)])
    return -add(*[_e(f.subs(k, Integer(j))) for j in range(m + 1, a)])


def _direct_product(f: Expr, a: int, m: int) -> Expr:
    if m >= a - 1:
        return mul(*[_e(f.subs(k, Integer(j))) for j in range(a, m + 1)])
    return 1/mul(*[_e(f.subs(k, Integer(j))) for j in range(m + 1, a)])


def _exact_sums(value: Expr, f: Expr, a: int, values: range = range(0, 21)) -> None:
    for m in values:
        assert _zero(_e(value.subs(n, Integer(m))) - _direct_sum(f, a, m)), (f, m)


def _number(e: Expr) -> complex:
    z = reliable_complex(e, 30)
    assert z is not None, e
    return z


def _close(value: complex, expected: complex) -> bool:
    return abs(value - expected) <= 1e-12*max(1.0, abs(expected))


# ---------------------------------------------------------------------
# sums of C-finite sequences


def test_fibonacci_sums_in_closed_form() -> None:
    # all of these were left unevaluated (Sum(...)) before the C-finite method
    assert summation(fibonacci(k), (k, 0, n)) == fibonacci(n + 2) - 1
    assert summation(fibonacci(k)**2, (k, 0, n)) == fibonacci(n)*fibonacci(n + 1)
    assert summation(lucas(k), (k, 0, n)) == lucas(n + 2) - 1
    found = summation(k*fibonacci(k), (k, 0, n))
    assert found == n*fibonacci(n + 2) - fibonacci(n + 3) + 2
    _exact_sums(found, k*fibonacci(k), 0, range(-3, 21))
    for f, a in [(fibonacci(k)*fibonacci(k + 1), 0), ((-1)**k*fibonacci(k), 0), (fibonacci(3*k + 2), 0),
                 (k**2*fibonacci(k), 1), (fibonacci(k)**3, 0), (fibonacci(k)*lucas(k), 0), (fibonacci(2*k)*fibonacci(k), 0),
                 (fibonacci(k) + k**2 + 2**k, 0), (fibonacci(k)*fibonacci(k + 3)*Rational(1, 3)**k, 0)]:
        value = summation(f, (k, a, n))
        assert not value.has(Sum), f
        _exact_sums(value, f, a, range(-2, 21))


def test_fibonacci_sums_with_a_parameter() -> None:
    value = summation(fibonacci(k)*x**k, (k, 0, n))
    assert not value.has(Sum)
    # including the zeros of 1 - x - x**2, where the generic form is 0/0
    for v in [Rational(1, 3), Rational(-5, 2), 2 + I, Integer(1), Integer(-1), -Rational(1, 2) + sqrt(5)/2,
              -Rational(1, 2) - sqrt(5)/2]:
        _exact_sums(_e(value.subs(x, v)), _e((fibonacci(k)*x**k).subs(x, v)), 0, range(0, 12))
    chebyshev = summation(chebyshevt(k, x), (k, 0, n))
    for v in [Rational(1, 3), Integer(1), Integer(-1), Integer(3)]:
        _exact_sums(_e(chebyshev.subs(x, v)), chebyshevt(k, v), 0, range(0, 12))
    second = summation(chebyshevu(k, x)**2, (k, 0, n))
    for v in [Rational(1, 3), Integer(1), Integer(-1), Integer(3)]:
        _exact_sums(_e(second.subs(x, v)), chebyshevu(k, v)**2, 0, range(0, 10))


def test_infinite_fibonacci_sums() -> None:
    assert summation(fibonacci(k)/2**k, (k, 0, oo)) == 2
    assert summation(fibonacci(2*k + 1)/4**k, (k, 0, oo)) == Rational(12, 5)
    assert summation(lucas(k)/2**k, (k, 0, oo)) == 6
    assert summation(tribonacci(k)/2**k, (k, 0, oo)) == 4
    assert summation(fibonacci(k)/3**k, (k, 1, oo)) == Rational(3, 5)
    found = summation(fibonacci(k)*x**k, (k, 0, oo))
    # the generating function x/(1 - x - x**2) inside the radius of convergence 1/GoldenRatio
    assert isinstance(found, Piecewise)
    assert _zero(found.args[0].expr - x/(1 - x - x**2))
    assert found.args[0].cond == Lt(Abs(x), sqrt(5)/2 - Rational(1, 2))
    assert isinstance(found.args[1].expr, Sum)
    second = summation(k*fibonacci(k)**2*x**k, (k, 0, oo))
    assert isinstance(second, Piecewise)
    for v in [Rational(1, 5), Rational(-1, 4), Rational(1, 6) + I/7]:
        expected = mpmath.nsum(lambda j: j*mpmath.fib(j)**2*_number(v)**j, [0, mpmath.inf])
        assert _close(_number(_e(second.args[0].expr.subs(x, v))), complex(expected)), v


def test_cfinite_sum_of_sequences_defined_from_zero_on() -> None:
    # tribonacci numbers are defined from 0 on only: the post-processing of summation takes the summand below the
    # range, where they raise, and reads those terms as undefined (known bugs, batch 29: the sum was vetoed)
    value = cfinite_sum(tribonacci(k), k, 0, n)
    assert value == tribonacci(n + 3)/2 - tribonacci(n + 1)/2 - Rational(1, 2)
    _exact_sums(_e(value), tribonacci(k), 0, range(0, 21))
    assert summation(tribonacci(k), (k, 0, n)) == value
    # a range with the undefined term tribonacci(-1) has no sum
    assert summation(tribonacci(k), (k, -1, n)) == Sum(tribonacci(k), (k, -1, n))


def test_cfinite_sum_declines_other_terms() -> None:
    assert cfinite_sum(fibonacci(k**2), k, 0, n) is None
    assert cfinite_sum(fibonacci(k)/k, k, 1, n) is None
    assert cfinite_sum(fibonacci(x*k), k, 0, n) is None


# ---------------------------------------------------------------------
# products


def test_rising_factorials_over_factorials_are_rational() -> None:
    # was RisingFactorial(2, n)/factorial(n) (SymPy's form); the classes of rising factorials whose exponents add up
    # to 0 are rational functions of n
    assert product(1 + 1/k, (k, 1, n)) == n + 1
    assert str(product(1 - 1/k**2, (k, 2, n))) == '(n + 1)/(2*n)'
    assert str(product(k/(k + 2), (k, 1, n))) == '2/((n + 1)*(n + 2))'
    for f, a in [(1 + 1/k, 1), (1 - 1/k**2, 2), (k/(k + 2), 1), ((k + 1)**2/(k*(k + 2)), 1), ((k + x + 1)/(k + x), 1)]:
        value = product(f, (k, a, n))
        assert not value.has(RisingFactorial, Factorial), f
        for m in range(a - 1, 15):
            assert _zero(_e(value.subs(n, Integer(m))) - _direct_product(f, a, m)), (f, m)
    # a class whose exponents do not add up to 0 is kept
    assert plain_factorials(rf(Rational(1, 2), n)/factorial(n)) == rf(Rational(1, 2), n)/factorial(n)
    assert str(plain_factorials(rf(3, n - 1)*factorial(n - 1)/rf(2, n - 1)**2)) == '(n + 1)/(2*n)'


def test_mahler_telescoper() -> None:
    u = Symbol('u')
    assert mahler_telescoper(1 + u, u, 2) == (1, u - 1)
    assert mahler_telescoper(1 - u + u**2, u, 2) == (1, u**2 + u + 1)
    assert mahler_telescoper(1 + u + u**2, u, 3) == (1, u - 1)
    # no rational solution: the fixed point -1 of u -> u**3, the cycle of the cube roots of unity under squaring
    assert mahler_telescoper(1 + u**3, u, 3) is None
    assert mahler_telescoper(1 + u + u**2, u, 2) is None
    assert mahler_telescoper(1 + 2*u, u, 2) is None


def test_infinite_products_of_doubling_arguments() -> None:
    # all of these were left unevaluated
    assert Product(cos(x/2**k), (k, 1, oo)).doit() == Piecewise((1, Eq(x, 0)), (sin(x)/x, True))
    assert Product(cosh(x/2**k), (k, 1, oo)).doit() == Piecewise((1, Eq(x, 0)), (sinh(x)/x, True))
    assert product(cos(pi/2**k), (k, 2, oo)) == 2/pi
    p = Product(1 + x**(2**k), (k, 0, oo))
    assert p.doit() == Piecewise((1/(1 - x), Lt(Abs(x), 1)), (p, True))
    assert product(1 + Rational(1, 2)**(2**k), (k, 0, oo)) == 2
    assert product(2*cos(2*x/3**k) - 1, (k, 1, oo)) == cos(x)
    # 1/cos(x/2**k): x/sin(x) is 0/0 at x = 0, where every factor is 1
    assert product(1/cos(x/2**k), (k, 1, oo)) == Piecewise((1, Eq(x, 0)), (x/sin(x), True))
    # (the factors tend to 1 like 4**-k for the arguments divided by 2, 3; like x**(2**k) for the powers, whose
    # exact values are too large to take far)
    checks: list[tuple[Expr, int, list[Expr], int]] = [
        (cos(x/2**k), 1, [Rational(7, 10), 2 + I, Integer(-5), pi], 60),
        (cos(x/2**k), 3, [Rational(7, 10), 2 + I], 60),
        (cos(x/2**k)**2, 1, [Rational(7, 10), 2 + I], 60),
        ((1 + 2*cos(x/3**k))/3, 1, [Rational(7, 10), 2 + I], 40),
        ((1 + 2*cosh(x/3**k))/3, 1, [Rational(7, 10), 2 + I], 40),
        (1 + x**(2**k), 1, [Rational(1, 3), Rational(-1, 2), Rational(1, 2) + I/2], 12),
        (1 + x**(3**k) + x**(2*3**k), 0, [Rational(1, 3), Rational(-1, 2) + I/3], 8),
        (1 + x**(-2**k), 0, [Integer(3), -3 + I], 12),
        ((1 + x**(Rational(1, 2)**k))/2, 1, [Integer(3), Rational(1, 2), 2 + I, Integer(-2)], 60),
    ]
    for f, a, values, last in checks:
        value = product(f, (k, a, oo))
        for v in values:
            at = _e(value.subs(x, v))
            assert not at.has(Product), (f, v)
            expected = mpmath.mpf(1)
            for j in range(a, last):
                expected *= _number(_e(f.subs({x: v, k: Integer(j)})))
            assert _close(_number(at), complex(expected)), (f, v)


def test_finite_products_of_doubling_arguments() -> None:
    value = product(1 + x**(2**k), (k, 0, n))
    assert value == Piecewise((2**(n + 1), Eq(x, 1)), ((x**(2**(n + 1)) - 1)/(x - 1), True))
    for f, a in [(1 + x**(2**k), 0), (1/(1 + x**(2**k)), 0), (1 + x**(2**k), 2), ((1 + x**(2**k))**2, 1),
                 (1 + x**(3**k) + x**(2*3**k), 0)]:
        found = product(f, (k, a, n))
        for v in [Rational(1, 3), Rational(-5, 2), 2 + I, Integer(1), Integer(-1)]:
            at = _e(found.subs(x, v))
            for m in range(-1, 6):
                direct = _direct_product(_e(f.subs(x, v)), a, m)
                if direct.has(NaN, ComplexInfinity):
                    continue
                closed = _e(at.subs(n, Integer(m)))
                closed = _e(closed.doit()) if closed.has(Product) else closed
                assert _zero(closed - direct), (f, v, m)
    trig = product(cos(x/2**k), (k, 1, n))
    # where sin(x/2**n) = 0 the quotient is 0/0, the product stays there
    assert trig == Piecewise((sin(x)/(2**n*sin(x/2**n)), Ne(sin(x/2**n), 0)), (Product(cos(x/2**k), (k, 1, n)), True))
    assert isinstance(trig, Piecewise)
    for v in [Rational(7, 10), 2 + I, Integer(3)]:
        for m in range(-2, 12):
            closed = _e(trig.args[0].expr.subs({x: v, n: Integer(m)}))
            assert _close(_number(closed), _number(_direct_product(_e(cos(x/2**k).subs(x, v)), 1, m))), (v, m)


def test_constant_factor_of_an_infinite_product() -> None:
    # the bug: the constant factor 1/2 of (1 + x**(1/2**k))/2 was taken out as (1/2)**oo = 0, times the product of
    # the rest, unevaluated: 0, where the product is (x - 1)/log(x); and (1 + x**(2**k))/2 gave 0, wrong at x = 1
    # (every factor is 1) and for |x| > 1 (the product diverges)
    assert product((1 + x**(Rational(1, 2)**k))/2, (k, 1, oo)) == Piecewise((1, Eq(x, 1)), ((x - 1)/log(x), True))
    found = product((1 + x**(2**k))/2, (k, 1, oo))
    assert found != 0 and found.has(Product)


def test_the_order_of_the_functions_of_a_product() -> None:
    # the reference argument was that of the first node of a set, another from one run to another
    e = cos(2*x)*sin(x)*sin(3*x)*cosh(x)*sinh(2*x)
    nodes = _trig_nodes(e)
    assert len(nodes) == 5
    assert nodes == sorted(nodes, key=default_sort_key)
