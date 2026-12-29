"""Regression tests of the known bugs, batch 31, in the sums: the sum of
``binomial(n - k, k)`` (Fibonacci numbers), whose terms vanish beyond
``k = n/2``, and the summation algorithms inside ``with evaluate(False):``
(sympy/sympy#32043 GP17). Every closed form is compared with the terms
added up, below the range by Karr's convention."""
from __future__ import annotations

from typing import Callable

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Expr, Integer, Symbol, evaluate
from sympy_extras.core.add import add
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.products import product
from sympy_extras.concrete.summations import summation
from sympy_extras.concrete.zeilberger import _fibonacci_solution, zeilberger_sum
from sympy_extras.concrete._sum_checks import _vanishing_below, term_at
from sympy_extras.functions import binomial, fibonacci, lucas
from sympy_extras.functions.combinatorial.numbers import Fibonacci

k = Symbol('k', integer=True)
n = Symbol('n', integer=True)
m = Symbol('m', integer=True, nonnegative=True)


def _karr(f: Expr, low: int, high: int) -> Expr:
    """The sum of the terms from ``low`` to ``high``, by Karr's convention
    below the range: minus the terms from ``high + 1`` to ``low - 1``."""
    if high >= low:
        return add(*[term_at(f, k, Integer(j)) for j in range(low, high + 1)])
    return -add(*[term_at(f, k, Integer(j)) for j in range(high + 1, low)])


def test_fibonacci_sum_of_binomials() -> None:
    # (Sum.doit left it unevaluated: Zeilberger's recurrence S(n + 2) = S(n + 1) + S(n) had a right-hand side
    # with zoo, the certificate's gamma form taken beyond the range where binomial(-2, n + 2) is (-1)**n*(n + 3))
    found = Sum(binomial(n - k, k), (k, 0, n)).doit()
    assert not found.has(Sum)
    assert found.has(Fibonacci)
    for v in range(-12, 31):
        assert found.subs(n, Integer(v)) == _karr(binomial(Integer(v) - k, k), 0, v), v
        if v >= 0:
            assert found.subs(n, Integer(v)) == fibonacci(Integer(v + 1))
    natural = Sum(binomial(m - k, k), (k, 0, m)).doit()
    assert natural == fibonacci(m + 1)


def test_sums_with_natural_boundaries() -> None:
    # (the same recurrence with other summands: compared with the terms, n = -8..15)
    for f in (binomial(n - k, k)*2**k, (-1)**k*binomial(n - k, k)):
        found = Sum(f, (k, 0, n)).doit()
        assert not found.has(Sum), f
        for v in range(-8, 16):
            difference = reliable_complex(found.subs(n, Integer(v)) - _karr(f.subs(n, Integer(v)), 0, v), 20)
            assert difference is not None and abs(difference) < 1e-15, (f, v)


def test_zeilberger_sum_of_binomials_in_fibonacci_numbers() -> None:
    assert zeilberger_sum(binomial(m - k, k), (k, 0, m), m) == fibonacci(m + 1)
    # (the first values of the recurrence decide between the Fibonacci and the Lucas numbers, and the shift)
    one = Integer(1)
    assert _fibonacci_solution([-one, -one, one], [Integer(2), one], m, 0) == lucas(m)
    assert _fibonacci_solution([-one, -one, one], [Integer(3), Integer(5)], m, 2) == fibonacci(m + 2)
    assert _fibonacci_solution([-one, -one, one], [one, Integer(3)], m, 0) == fibonacci(m) + fibonacci(m + 1) \
        or _fibonacci_solution([-one, -one, one], [one, Integer(3)], m, 0) == lucas(m + 1)
    assert _fibonacci_solution([-one, one, one], [one, one], m, 0) is None


def test_binomials_vanish_below_the_range() -> None:
    # (no constant case below the range was found for binomial(n - k, k), 0 for k <= -1)
    assert _vanishing_below(binomial(n - k, k), k) == -1
    assert _vanishing_below(binomial(n - k, 2*k + 3), k) == -2
    assert _vanishing_below(binomial(n, k)/binomial(n + k, k), k) is None


def _same_inside(compute: Callable[[], Expr]) -> None:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)


def test_sums_inside_the_block() -> None:
    with evaluate(False):
        f = (Integer(1) + 1)*k*k + k
        g = (Integer(1) + 1)**k/(k + 1 - 1 + 1)
    # (Sum.doit raised RecursionError inside the block)
    _same_inside(lambda: Sum(f, (k, 1, n)).doit())
    _same_inside(lambda: summation(f, (k, 1, n)))
    _same_inside(lambda: Sum(g, (k, 0, n)).doit())
    _same_inside(lambda: product(f, (k, 1, n)))
    _same_inside(lambda: Product(1 + 1/k, (k, 1, n)).doit())
    assert Sum(f, (k, 1, n)).doit() == (2*n**3/3 + 3*n**2/2 + 5*n/6)
