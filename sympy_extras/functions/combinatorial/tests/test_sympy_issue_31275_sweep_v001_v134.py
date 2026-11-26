"""Regression test for the finding V71 of sympy/sympy#31275 in the
combinatorial functions: the rewrite of the factorial powers as binomial
coefficients compared with their values at the integers, with an index
for which the rewrite does something."""
from __future__ import annotations

from typing import Callable

from sympy_extras.core import Dummy, Integer
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Binomial, ff, rf


def _mismatches(function: Callable[[Expr, Expr], Expr], index: Dummy, lowest: int) -> list[tuple[int, int]]:
    """The integers ``(i, j)``, ``j >= lowest``, at which the rewrite as
    binomial coefficients of ``function(a, index)`` is not its value."""
    a = Dummy()
    rewritten = function(a, index).rewrite('binomial')
    return [(i, j) for i in range(-5, 6) for j in range(lowest, 6)
            if rewritten.subs([(a, i), (index, j)]).doit() != function(Integer(i), Integer(j))]


def test_factorial_powers_as_binomial_coefficients_at_the_integers() -> None:
    # sympy/sympy#31275 V71
    # SymPy's test rewrites rf(a, b) with b a Dummy without assumptions: nothing is rewritten and
    # rf(i, j) is compared with itself. With an integer b SymPy's rewrite is wrong at half of the
    # points (the negative j, V72); here it is guarded and right at each of them
    k = Dummy(integer=True)
    m = Dummy(integer=True, nonnegative=True)
    for function in (rf, ff):
        assert function(Dummy(), k).rewrite('binomial').has(Binomial)
        assert function(Dummy(), m).rewrite('binomial').has(Binomial)
        assert _mismatches(function, k, -5) == []
        assert _mismatches(function, m, 0) == []
        # without assumptions on the index the rewrite does not apply
        plain = function(Dummy(), Dummy())
        assert plain.rewrite('binomial') == plain
