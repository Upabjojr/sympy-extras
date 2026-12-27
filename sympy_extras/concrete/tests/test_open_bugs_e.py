"""Open bugs, group E (sympy-extras#75): products and sums of polynomials
whose coefficients are now in ``EX`` (``sqrt(2)``) or in ``ZZ[pi]``."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Symbol, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.concrete.products import product
from sympy_extras.concrete.summations import summation
from sympy_extras.functions.combinatorial.factorials import RisingFactorial

k = Symbol('k', integer=True)
n = Symbol('n', integer=True)


def test_products_with_algebraic_and_pi_coefficients() -> None:
    # Poly(k - sqrt(2), k) is over EX now: the product keeps the roots of
    # the number field (the guard in _eval_product)
    assert product(k - sqrt(2), (k, 1, n)) == RisingFactorial(1 - sqrt(2), n)
    assert product(k - pi, (k, 1, n)) == RisingFactorial(1 - pi, n)
    assert product(k**2 - 2, (k, 1, n)) == RisingFactorial(1 - sqrt(2), n)*RisingFactorial(1 + sqrt(2), n)


def test_telescoping_sum_with_pi() -> None:
    found = summation(1/((k + pi)*(k + pi + 1)), (k, 1, n))
    for m in (1, 2, 7):
        value = found._xreplace_evaluated({n: Integer(m)})
        assert isinstance(value, Expr)
        got = numeric_value(value, 100)
        assert got is not None
        expected = mpmath.fsum(1/((j + mpmath.pi)*(j + mpmath.pi + 1)) for j in range(1, m + 1))
        assert abs(got - expected) < 1e-12
