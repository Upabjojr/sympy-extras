"""Regression test: a product does not evaluate its numerical factors.

The bug: ``Mul`` asks every factor whether it commutes, the question
filled all the facts of the node, and for a numerical function those
include the sign of its value, found by evaluating it at 53 and 160
bits. A substitution into an expression with elliptic integrals of the
third kind at complex arguments evaluated each of them (minutes)
although nothing asked for a sign."""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core import Integer, Symbol, pi
from sympy_extras.core.assumptions import NUMERIC_PENDING, facts_of
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import DefinedFunction

x = Symbol('x')
_CALLS: list[int] = []


class Counted(DefinedFunction):
    """A function whose numerical evaluations are counted; its value is
    the argument less 3."""

    function_name = 'counted'

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        return None

    def numeric(self, values: Sequence[mpmath.mpc]) -> Optional[mpmath.mpc]:
        _CALLS.append(1)
        return values[0] - 3

    def _eval_facts(self) -> dict[str, bool]:
        return {'commutative': True}


def test_commutativity_does_not_evaluate() -> None:
    del _CALLS[:]
    node = Counted(pi)
    assert node.is_commutative is True and not _CALLS
    product = x*node*Integer(2)
    assert product.subs(x, Integer(5)) == 10*node and not _CALLS
    assert (node + x).subs(x, node) == 2*node and not _CALLS
    # the facts of the structure are kept, marked as not complete
    assert node._facts_cache is not None and NUMERIC_PENDING in node._facts_cache
    assert node.is_commutative is True and not _CALLS
    # the sign is found when it is asked, once, and nothing of the mark is left in the facts
    assert node.is_positive is True and len(_CALLS) == 2
    assert node.is_real is True and node.is_zero is False and node.is_commutative is True and len(_CALLS) == 2
    assert NUMERIC_PENDING not in facts_of(node) and NUMERIC_PENDING not in node.assumptions0
    # asked first, the sign is found at once
    other = Counted(Integer(2))
    assert other.is_negative is True and other.is_commutative is True
    assert NUMERIC_PENDING not in facts_of(Counted(Integer(1)))
    # a symbolic argument has nothing pending
    symbolic = Counted(x)
    assert symbolic.is_commutative is True and symbolic._facts_cache is not None
    assert NUMERIC_PENDING not in symbolic._facts_cache


def test_a_sum_with_real_numbers_which_cancel_may_be_imaginary() -> None:
    # False: one real number which is not zero was taken for a real part which is not zero
    from sympy_extras.core import I, Integer, sqrt
    from sympy_extras.functions import Max
    e = sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6)) + I
    assert e.is_imaginary is not False and e.is_real is False
    assert (Max(Integer(-1), Integer(-3)) + 1 + I).is_imaginary is not False
    assert (1 + I).is_imaginary is False and (sqrt(2) + sqrt(3) + I).is_imaginary is False
    assert (sqrt(2) - 1 + I).is_imaginary is False
