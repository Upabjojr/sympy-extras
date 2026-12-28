"""The findings of sympy/sympy#32058 (group H) on the derivatives of the
core: with respect to an applied function inside a sum, a product or a
substitution, and of powers of a base which does not commute."""
from __future__ import annotations

import pytest

from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import Derivative, Expr, Function, Integer, Subs, Symbol, expand

k, n = Symbol('k', integer=True), Symbol('n', integer=True)
x = Symbol('x')
f = Function('f')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)


def test_derivative_with_respect_to_a_function_inside_a_sum() -> None:
    # SC8: 0 for each: the bound k was taken for a symbol other than 2
    for node, expected in ((Sum(f(k), (k, 1, 3)), Integer(1)), (Sum(x * f(k)**2, (k, 1, 3)), 2 * x * f(2)),
                           (Product(f(k), (k, 1, 3)), f(1) * f(3)), (Subs(f(x), x, 2), Integer(1)),
                           (Sum(f(k), (k, 4, 6)), Integer(0)), (Sum(f(k), (k, 1, 0)), Integer(0))):
        found = node.diff(f(2))
        assert found == expected, (node, found)
        # the same as the derivative of the terms written out
        assert expand(found - node.doit().diff(f(2))) == 0, node
    # f(k) over a symbolic range: f(2) is a term for some n only, refused
    with pytest.raises(NotImplementedError):
        Sum(f(k), (k, 1, n)).diff(f(2))
    # a bound variable which f is not applied to stays apart
    assert expand(Sum(k * f(2), (k, 1, n)).diff(f(2)).doit() - n * (n + 1) / 2) == 0


def _ordered_product(factors: list[Expr]) -> Expr:
    result: Expr = Integer(1)
    for factor in factors:
        result = result * factor
    return result


def test_derivative_of_a_power_which_does_not_commute() -> None:
    # SP5: the derivative of (A + x*B)**2 was 2*(x*B + A)*B (the derivative
    # of the base put last): Product(A + x*B, (k, 1, 2)).diff(x).doit() was
    # 2*x*B**2 + 2*B*A instead of A*B + B*A + 2*x*B**2
    u = A + x * B
    assert expand(Product(u, (k, 1, 2)).diff(x).doit()) == expand(A * B + B * A + 2 * x * B**2)
    for power in range(1, 5):
        # the product rule on the factors one by one
        expected = sum((_ordered_product([u] * i + [B] + [u] * (power - 1 - i)) for i in range(power)), Integer(0))
        assert expand((u**power).diff(x) - expected) == 0, power
    # a symbolic power: no closed form claimed
    assert isinstance((u**n).diff(x), Derivative)
