"""The findings of sympy/sympy#32058 (group H) on ``simplify``: products
of factors which do not commute keep their order."""
from __future__ import annotations

from sympy_extras.concrete.expr_with_limits import Product
from sympy_extras.core import Expr, Integer, Symbol
from sympy_extras.simplify.simplify import simplify

k, n, m = (Symbol(s, integer=True) for s in 'knm')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)


def _at(e: Expr, values: dict[Symbol, int]) -> Expr:
    return e.subs({s: Integer(v) for s, v in values.items()}).doit()


def test_products_which_do_not_commute_keep_their_order() -> None:
    # SP4: Product(A, (k, 1, n))*Product(B, (k, 1, n)) was (A*B)**n, and
    # A*Product(B, (k, 1, n))*A**2 was A**3*B**n
    expressions: list[Expr] = [Product(A, (k, 1, n)) * Product(B, (k, 1, n)), A * Product(B, (k, 1, n)) * A**2,
                               Product(A**k, (k, 1, n)) * B * Product(A**k, (k, n + 1, m)),
                               Product(A**k, (k, 1, n)) * Product(A**k, (k, n + 1, m)) * B,
                               B * Product(A**k, (k, n + 1, m)) * Product(A**k, (k, 1, n))]
    for e in expressions:
        found = simplify(e)
        for values in ({n: 2, m: 3}, {n: 1, m: 3}, {n: 3, m: 4}):
            assert _at(found, values) == _at(e, values), (e, values, found)
    assert simplify(expressions[0]) != (A * B)**n
    # adjacent ranges in their order are joined (and the powers of A multiplied)
    assert simplify(expressions[3]) == Product(A**k, (k, 1, m)).doit() * B
