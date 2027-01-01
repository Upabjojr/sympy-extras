"""The findings of sympy/sympy#32181 (group A) in the definite
integration: a ``Piecewise`` with a ``Contains`` condition. The values
are the lengths of the sets on which the integrands are 1, by hand."""
from __future__ import annotations

from sympy_extras.core import Integer, Rational, Symbol, and_, not_, or_, true
from sympy_extras.core.expr import Expr
from sympy_extras.functions import piecewise
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.sets import Contains, Integers, interval

x = Symbol('x', real=True)
UNIT = Contains(x, interval(Integer(0), Integer(1)))


def _value_or_unevaluated(found: Expr, expected: Expr) -> None:
    assert found == expected or is_unevaluated(found), (found, expected)


def test_pc13_contains_condition_is_not_decided_at_a_sample_point() -> None:
    # sympy/sympy#32181 PC13: the Contains condition was decided at the
    # midpoint of the range for the whole of it: 2 for 1, and 0 for 1 with
    # the negation (SymPy raises "Illegal operator Contains")
    for p, lower, upper, expected in [
            (piecewise((Integer(1), UNIT), (Integer(0), true)), 0, 2, Integer(1)),
            (piecewise((Integer(1), not_(UNIT)), (Integer(0), true)), 0, 2, Integer(1)),
            (piecewise((Integer(1), and_(x < 3, not_(UNIT))), (Integer(0), true)), 0, 4, Integer(2)),
            (piecewise((x, UNIT), (Integer(1), true)), -1, 2, Rational(5, 2)),
            (piecewise((Integer(1), or_(UNIT, x > 3)), (Integer(0), true)), 0, 4, Integer(2)),
            (piecewise((Integer(1), Contains(x, Integers)), (Integer(0), true)), 0, 3, Integer(0))]:
        _value_or_unevaluated(definite_integral(p, (x, Integer(lower), Integer(upper))), expected)
