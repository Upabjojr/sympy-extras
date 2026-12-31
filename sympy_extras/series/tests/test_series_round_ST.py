"""Regression tests of the series and asymptotics round, task ST
(sequences and their asymptotics): each test has assertions which failed
before (``None``, or a module which did not exist), and the values are
checked against numbers computed independently with mpmath (partial sums,
exact coefficients from recurrences)."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import mpmath

from sympy_extras.core import Dummy, EulerGamma, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Derivative, Function, Subs
from sympy_extras.core.order import Order
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.functions import binomial, cos, exp, factorial, log, stieltjes, zeta
from sympy_extras.series.eulermaclaurin import product_expansion, sum_expansion
from sympy_extras.series.discreteasymptotic import discrete_asymptotic
from sympy_extras.series.limitseq import limit_seq
from sympy_extras.series.sequences import RecursiveSeq
from sympy_extras.solvers.holonomic_sequences import HolonomicSequence
from sympy_extras.series.singularityanalysis import coefficient_asymptotic

n = Symbol('n', integer=True, positive=True)
k = Symbol('k', integer=True, positive=True)
x = Symbol('x')
N = Symbol('N')
s = Symbol('s')


def _number(e: Expr) -> mpmath.mpf:
    value = numeric_value(e, 50)
    assert value is not None, e
    return mpmath.re(value)


def _exact(e: Expr) -> Fraction:
    """The real number ``e`` with about 60 digits (``numeric_value`` takes
    bits), as a fraction: the comparisons below are exact."""
    value = numeric_value(e, 200)
    assert value is not None, e
    return Fraction(mpmath.nstr(value.real, 55))


def _zeta_derivative(a: int) -> Expr:
    return Subs(Derivative(zeta(s), s), s, Integer(a))


def _main(e: Expr) -> Expr:
    """``e`` without its order terms (also inside products)."""
    zero: dict[Basic, Basic] = {o: Integer(0) for o in e.atoms(Order)}
    return e.subs(zero)


def _order_expr(e: Expr) -> Expr:
    """The expression of the order term of ``e``."""
    orders = [o for o in e.atoms(Order) if isinstance(o, Order)]
    assert len(orders) == 1, e
    return orders[0].expr


def _at(e: Expr, symbol: Symbol, value: int) -> mpmath.mpf:
    return _number(_main(e).subs(symbol, Integer(value)))


# limits of sequences with sums and products whose constants are given by the Euler-Maclaurin formula

def test_limit_seq_euler_maclaurin_constants() -> None:
    # all None before: the constants of the expansions of the sums
    assert limit_seq(Sum(1/sqrt(k), (k, 1, n)) - 2*sqrt(n), n) == zeta(Rational(1, 2))
    assert limit_seq(Sum(log(k), (k, 1, n)) - n*log(n) + n - log(n)/2, n) == log(2*pi)/2
    assert limit_seq(Sum(log(k)/k, (k, 1, n)) - log(n)**2/2, n) == stieltjes(1)
    assert limit_seq(Sum(sqrt(k), (k, 1, n)) - Rational(2, 3)*n**Rational(3, 2) - sqrt(n)/2, n) \
        == zeta(-Rational(1, 2))
    assert limit_seq(Sum(k**Rational(-1, 3), (k, 1, n)) - Rational(3, 2)*n**Rational(2, 3), n) \
        == zeta(Rational(1, 3))
    assert limit_seq(Sum(k**2*log(k), (k, 1, n)) - (n**3/3 + n**2/2 + n/6)*log(n) + n**3/9 - n/12, n) \
        == zeta(3)/(4*pi**2)
    # independently: the partial sums far out (the next term is 1/(360*m), the rounding errors 1e-7)
    m = 1000
    total = mpmath.fsum(mpmath.mpf(j)**2*mpmath.log(j) for j in range(1, m + 1))
    tail = total - (mpmath.mpf(m)**3/3 + mpmath.mpf(m)**2/2 + mpmath.mpf(m)/6)*mpmath.log(m) \
        + mpmath.mpf(m)**3/9 - mpmath.mpf(m)/12
    assert abs(tail - _number(zeta(3)/(4*pi**2))) < 1e-5


def test_limit_seq_derivative_of_zeta() -> None:
    # None before: the constant 1/12 - zeta'(-1) (the logarithm of Glaisher's constant)
    found = limit_seq(Sum(k*log(k), (k, 1, n)) - (n**2/2 + n/2 + Rational(1, 12))*log(n) + n**2/4, n)
    assert found == Rational(1, 12) - _zeta_derivative(-1)
    m = 3000
    total = mpmath.fsum(j*mpmath.log(j) for j in range(1, m + 1))
    tail = total - (mpmath.mpf(m)**2/2 + mpmath.mpf(m)/2 + mpmath.mpf(1)/12)*mpmath.log(m) + mpmath.mpf(m)**2/4
    assert abs(tail - (mpmath.mpf(1)/12 - mpmath.zeta(-1, derivative=1))) < 1e-6


def test_limit_seq_speeds_of_convergence() -> None:
    # the speed of convergence of a sum whose infinite sum has a closed form (None before)
    assert limit_seq(n*(Sum(1/(k**2 + 1), (k, 1, oo)) - Sum(1/(k**2 + 1), (k, 1, n))), n) == 1
    assert limit_seq(sqrt(n)*(zeta(Rational(3, 2)) - Sum(k**Rational(-3, 2), (k, 1, n))), n) == 2


def test_limit_seq_products_by_their_logarithms() -> None:
    # 87 s and None before: Glaisher's constant
    found = limit_seq(Product(k**k, (k, 1, n))/(n**(n**2/2 + n/2 + Rational(1, 12))*exp(-n**2/4)), n)
    assert found == exp(Rational(1, 12) - _zeta_derivative(-1))
    # 156 s and None before
    assert limit_seq(Product(k**(1/k), (k, 1, n))*exp(-log(n)**2/2), n) == exp(stieltjes(1))
    m = 3000
    value = mpmath.exp(mpmath.fsum(mpmath.log(j)/j for j in range(1, m + 1)) - mpmath.log(m)**2/2)
    assert abs(value - _number(exp(stieltjes(1)))) < 1e-2


# the expansions themselves

def test_sum_expansion() -> None:
    found = sum_expansion(1/k, k, 1, N, 4)
    assert found is not None
    assert found.as_expr() == EulerGamma + log(N) + 1/(2*N) - 1/(12*N**2) + Order(N**-4, (N, oo))
    found = sum_expansion(log(k), k, 1, N, 2)
    assert found is not None
    assert found.as_expr() == N*log(N) - N + log(N)/2 + log(2*pi)/2 + 1/(12*N) + Order(N**-2, (N, oo))
    # a polynomial: exact
    found = sum_expansion(k**2, k, 1, N)
    assert found is not None and found.exact
    assert found.as_expr() == N**3/3 + N**2/2 + N/6
    # a rational summand: the constant from the infinite sum of the convergent part
    found = sum_expansion(1/(k + Rational(1, 2)), k, 1, N, 2)
    assert found is not None
    m = 2000
    exact = mpmath.fsum(1/(j + mpmath.mpf(1)/2) for j in range(1, m + 1))
    approximation = _at(found.as_expr(), N, m)
    # the remainder O(N**-2)
    assert abs(exact - approximation) < 1e-6


def test_product_expansion() -> None:
    point = Dummy('N', positive=True)
    found = product_expansion((2*k - 1)/(2*k), k, 1, point, 2)
    assert found is not None
    m = 1000
    exact = mpmath.fprod((2*j - 1)/mpmath.mpf(2*j) for j in range(1, m + 1))
    approximation = _at(found.as_expr(), point, m)
    assert abs(exact/approximation - 1) < 1e-8


# coefficients of generating functions by singularity analysis

def _recurrence(start: list[int], step: Callable[[int, list[Fraction]], Fraction], size: int) -> list[Fraction]:
    values = [Fraction(a) for a in start]
    for m in range(len(values), size + 1):
        values.append(step(m, values))
    return values


def _relative_errors(found: Expr, coefficients: list[Fraction], sizes: tuple[int, ...]) -> list[float]:
    errors: list[float] = []
    for size in sizes:
        exact = coefficients[size]
        errors.append(float(abs(_exact(_main(found).subs(n, Integer(size))) - exact)/exact))
    return errors


def test_coefficient_asymptotic_algebraic() -> None:
    catalan = coefficient_asymptotic((1 - sqrt(1 - 4*x))/(2*x), x, n, 2)
    assert catalan == 4**n*(1 - Rational(9, 8)/n + Order(n**-2, (n, oo)))/(sqrt(pi)*n**Rational(3, 2))
    # Motzkin and large Schröder numbers (irrational singularity 3 - 2*sqrt(2)): relative errors O(n**-3)
    motzkin = coefficient_asymptotic((1 - x - sqrt(1 - 2*x - 3*x**2))/(2*x**2), x, n, 3)
    assert motzkin is not None
    values = _recurrence([1, 1], lambda m, a: Fraction((2*m + 1)*a[m - 1] + 3*(m - 1)*a[m - 2], m + 2), 400)
    errors = _relative_errors(motzkin, values, (100, 400))
    assert errors[1] < 3e-7 and errors[0]/errors[1] > 50
    schroeder = coefficient_asymptotic((1 - x - sqrt(1 - 6*x + x**2))/(2*x), x, n, 3)
    assert schroeder is not None
    values = _recurrence([1, 2], lambda m, a: Fraction(3*(2*m - 1)*a[m - 1] - (m - 2)*a[m - 2], m + 1), 400)
    errors = _relative_errors(schroeder, values, (100, 400))
    assert errors[1] < 3e-8 and errors[0]/errors[1] > 50


def test_coefficient_asymptotic_logarithms() -> None:
    assert coefficient_asymptotic(log(1/(1 - x)), x, n) == (1 + Order(n**-3, (n, oo)))/n
    found = coefficient_asymptotic(log(1 - x)/(1 - x), x, n, 3)
    assert found is not None
    # -harmonic(n)
    values = [Fraction(0)]
    for m in range(1, 1001):
        values.append(values[-1] - Fraction(1, m))
    for size in (200, 1000):
        exact = mpmath.mpf(values[size].numerator)/values[size].denominator
        assert abs(_at(found, n, size) - exact) < 1e-9


def test_coefficient_asymptotic_poles() -> None:
    # exact contributions of the poles, the next singularities in the order term
    assert coefficient_asymptotic(1/(1 - x)**3, x, n) == n**2/2 + 3*n/2 + 1
    assert coefficient_asymptotic(1/(1 - x**2), x, n) == (-1)**n/2 + Rational(1, 2)
    assert coefficient_asymptotic(1/((1 - x)**2*(1 - 2*x)), x, n) == 4*2**n + Order(n, (n, oo))
    # derangements: the remainder of an entire function, O(2**(-n))
    derangements = coefficient_asymptotic(exp(-x)/(1 - x), x, n)
    assert derangements is not None and _main(derangements) == exp(-1)
    assert _exact(_order_expr(derangements).subs(n, Integer(10))) == Fraction(1, 1024)
    fibonacci = coefficient_asymptotic(1/(1 - x - x**2), x, n)
    assert fibonacci is not None
    values = _recurrence([1, 1], lambda m, a: a[m - 1] + a[m - 2], 300)
    assert _relative_errors(fibonacci, values, (300,))[0] < 1e-40
    tribonacci = coefficient_asymptotic(1/(1 - x - x**2 - x**3), x, n)
    assert tribonacci is not None
    values = _recurrence([1, 1, 2], lambda m, a: a[m - 1] + a[m - 2] + a[m - 3], 300)
    assert _relative_errors(tribonacci, values, (300,))[0] < 1e-40


def test_coefficient_asymptotic_refusals() -> None:
    # not analytic at 0, not of the forms handled
    assert coefficient_asymptotic(1/x, x, n) is None
    assert coefficient_asymptotic(exp(x), x, n) is None
    assert coefficient_asymptotic(1 + x**2, x, n) == 0


# limits of recursive sequences

def test_limit_of_recursive_sequences() -> None:
    # unevaluated before (limit_seq raised a TypeError on a RecursiveSeq)
    y = Function('y')
    assert limit_seq(RecursiveSeq(sqrt(2 + y(n - 1)), y(n), n, [0])) == 2
    assert limit_seq(RecursiveSeq(1 + 1/y(n - 1), y(n), n, [1])) == (1 + sqrt(5))/2
    assert limit_seq(RecursiveSeq((y(n - 1) + 2/y(n - 1))/2, y(n), n, [1])) == sqrt(2)
    # a fixed point from the start
    assert limit_seq(RecursiveSeq(2*y(n - 1) - 1, y(n), n, [1])) == 1
    # independently
    a = mpmath.mpf(1)
    for _ in range(60):
        a = 1 + 1/a
    assert abs(a - (1 + mpmath.sqrt(5))/2) < 1e-20
    # kept: no closed form of the fixed point of cos, a repelling fixed point, no limit
    assert limit_seq(RecursiveSeq(cos(y(n - 1)), y(n), n, [1])) is None
    assert limit_seq(RecursiveSeq(2*y(n - 1), y(n), n, [1])) is None
    assert limit_seq(RecursiveSeq(1 - y(n - 1), y(n), n, [0])) is None


def test_discrete_asymptotic() -> None:
    found = discrete_asymptotic(Sum(1/k**2, (k, 1, n)), n, 4)
    assert found == pi**2/6 - 1/n + 1/(2*n**2) - 1/(6*n**3) + Order(n**-4, (n, oo))
    # a recurrence with constant coefficients: the poles of its rational generating function
    fibonacci = discrete_asymptotic(HolonomicSequence([[-1], [-1], [1]], [0, 1]), n)
    assert fibonacci is not None
    values = _recurrence([0, 1], lambda m, a: a[m - 1] + a[m - 2], 300)
    assert _relative_errors(fibonacci, values, (300,))[0] < 1e-40
    # Stirling's series of a hypergeometric term
    found = discrete_asymptotic(binomial(2*n, n), n, 2)
    assert found is not None
    exact = mpmath.binomial(2000, 1000)
    assert abs(_at(found, n, 1000)/exact - 1) < 1e-6
    # a generating function of a first-order equation: central Delannoy numbers, 1/sqrt(1 - 6*x + x**2)
    delannoy = discrete_asymptotic(HolonomicSequence([[1, 1], [-6, -9], [1, 2]], [1, 3]), n, 2)
    assert delannoy is not None
    values = _recurrence([1, 3], lambda m, a: Fraction((6*m - 3)*a[m - 1] - (m - 1)*a[m - 2], m), 400)
    errors = _relative_errors(delannoy, values, (100, 400))
    # the relative error O(n**-2): divided by 16 from 100 to 400
    assert errors[1] < 1e-6 and errors[0]/errors[1] > 10
    # sums dominated by their last terms (a ratio of the terms tending to 2, a ratio growing like k)
    found = discrete_asymptotic(Sum(2**k/k, (k, 1, n)), n, 3)
    assert found == 2**n*(2 + 2/n + 6/n**2 + Order(n**-3, (n, oo)))/n
    values = [Fraction(0)]
    for m in range(1, 401):
        values.append(values[-1] + Fraction(2**m, m))
    errors = _relative_errors(found, values, (100, 400))
    assert errors[1] < 1e-6 and errors[0]/errors[1] > 30
    found = discrete_asymptotic(Sum(factorial(k), (k, 1, n)), n, 3)
    assert found == (1 + 1/n + 1/n**2 + Order(n**-3, (n, oo)))*factorial(n)
    # not handled: a summand with n, a recurrence whose generating function is not hyperexponential (Apery)
    assert discrete_asymptotic(Sum(binomial(n, k)**2, (k, 0, n)), n) is None
    apery = HolonomicSequence([[1, 3, 3, 1], [-34, -153, -231, -117], [1, 6, 12, 8]], [1, 5])
    assert discrete_asymptotic(apery, n) is None
