"""Regression test for the finding V152 of sympy/sympy#31275: the binomial
coefficient of a negative integer modulo an integer."""
from __future__ import annotations

from sympy_extras.core import Integer, mod
from sympy_extras.functions import binomial


def test_binomial_of_a_negative_integer_modulo() -> None:
    # sympy/sympy#31275 V152
    # SymPy's binomial_mod(-1, 1, 10) is 0, against its definition
    # binomial(n, m) % k: binomial(-1, 1) = -1, which is 9 modulo 10
    # (there is no binomial_mod here: the definition itself)
    assert binomial(-1, 1) == -1
    assert mod(binomial(-1, 1), 10) == 9
    assert mod(binomial(Integer(-4), Integer(3)), Integer(7)) == Integer(-20) % 7 == 1
