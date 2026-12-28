"""The findings of sympy/sympy#32063 (inequality solving in SymPy) which
reached the integrals here: the names of the items are those of the
issue."""
from __future__ import annotations

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.expr import as_expr
from sympy_extras.functions import piecewise
from sympy_extras.integrals.conditions import plain_symbols, symbol_facts
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import Integral

x = Symbol('x', real=True)


def test_IA1_extended_positive_parameter_of_a_piecewise_integrand() -> None:
    # sympy/sympy#32063 IA1: the integral of Piecewise((1, p*x > 1), (0, True)) over (0, 5) is Max(0, 5 - 1/p);
    # with an extended positive p it was 0: the samples of p of the numerical check were negative, at which
    # 0 is the value
    p = Symbol('p', extended_positive=True)
    found = definite_integral(piecewise((1, p*x > 1), (0, True)), (x, Integer(0), Integer(5)))
    for value, expected in ((Integer(1), Integer(4)), (Rational(1, 2), Integer(3)), (Rational(1, 10), Integer(0))):
        at = as_expr(found.subs(p, value))
        # (the value, or the integral left unevaluated)
        assert at == expected or isinstance(at, Integral), (value, at)
    assert found.subs(p, Rational(1, 10)) == 0


def test_IA1_symbol_facts_of_extended_signs() -> None:
    # sympy/sympy#32063 IA1: a value of an extended positive symbol is a positive number
    p = Symbol('p', extended_positive=True)
    q = Symbol('q', extended_nonpositive=True)
    plain = plain_symbols([p, q])
    assert symbol_facts([p, q], plain) == [plain[p] > 0, plain[q] <= 0]
