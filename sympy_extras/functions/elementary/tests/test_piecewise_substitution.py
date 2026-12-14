"""Regression tests of the substitution into a ``Piecewise``: the
conditions are substituted first, the expression of a pair whose
condition became false is left alone, and so is every pair after a
condition which became true (SymPy's ``Piecewise._eval_subs``).

The bug: ``subs`` substituted every expression before it looked at the
conditions, so the value at ``a = 1`` of the seven cases of the integral
of ``sqrt(t**3 - a)/(t + 2)**3`` over ``(1, oo)`` did not come in five
minutes (the cases of ``a < 0``, written with ``(-a)**(1/3)``, evaluate
elliptic integrals at complex arguments there). The expensive cases are
played here by a function which refuses to be evaluated at a number."""
from __future__ import annotations

from typing import Optional

import pytest
import sympy

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import DefinedFunction
from sympy_extras.core.logic import and_, false, true
from sympy_extras.core.numbers import Number
from sympy_extras.core.relational import eq, gt, lt
from sympy_extras.functions import Piecewise, piecewise
from sympy_extras.functions.elementary.tests.test_piecewise import cases
from sympy_extras.interop import to_sympy

x, y, z = Symbol('x'), Symbol('y'), Symbol('z')


class Trap(DefinedFunction):
    """A function whose value at a number must not be asked for."""

    function_name = 'trap'
    nargs = frozenset({1})

    @classmethod
    def eval(cls, *args: Expr) -> Optional[Expr]:
        [arg] = args
        if isinstance(arg, Number):
            raise AssertionError('the case which does not apply was evaluated at %s' % (arg,))
        return None


def _everywhere(e: Piecewise, old: Basic, new: Basic) -> Basic:
    """The substitution in every pair, then the evaluation (the way of
    the core before the fix)."""
    args = tuple(pair._subs(old, new) for pair in e.args)
    if all(after is before for after, before in zip(args, e.args)):
        return e
    return e._evaluated(args)


def test_the_trap_is_one() -> None:
    with pytest.raises(AssertionError):
        Trap(x).subs(x, 1)
    e = Piecewise((Trap(x), lt(x, 0)), (x, true))
    with pytest.raises(AssertionError):
        _everywhere(e, x, Integer(1))


def test_a_case_which_does_not_apply_is_not_substituted() -> None:
    e = Piecewise((Trap(x), lt(x, 0)), (Trap(x) + 1, eq(x, 0)), (x**2, lt(x, 5)), (Trap(x), true))
    # a false condition: its expression is left alone; a true one: nothing after it is looked at
    assert e.subs(x, 2) == 4
    assert e.subs({x: Rational(1, 2)}) == Rational(1, 4)
    assert e.subs([(y, 3), (x, 2)]) == 4
    assert e.xreplace({x: Integer(2)}).doit() == 4
    assert e._xreplace_evaluated({x: Integer(2)}) == 4
    # inside another expression
    assert (y * e + 1).subs(x, 2) == 4 * y + 1
    # the case which applies is still evaluated
    with pytest.raises(AssertionError):
        e.subs(x, -1)
    with pytest.raises(AssertionError):
        e.subs(x, 7)


def test_an_undecided_condition_keeps_its_case() -> None:
    e = Piecewise((x * y, lt(y, 0)), (Trap(x), lt(x, 0)), (x + y, and_(gt(x, 0), lt(y, 5))), (Trap(x) + y, lt(x, 1)),
                  (z, true))
    expected = piecewise((y, lt(y, 0)), (1 + y, lt(y, 5)), (z, true))
    assert e.subs(x, 1) == expected
    assert e._xreplace_evaluated({x: Integer(1)}) == expected
    # SymPy's substitution of the same cases without the traps
    g = Piecewise((x * y, lt(y, 0)), (z, lt(x, 0)), (x + y, and_(gt(x, 0), lt(y, 5))), (z + y, lt(x, 1)), (z, true))
    assert to_sympy(g.subs(x, 1)) == to_sympy(g).subs(sympy.Symbol('x'), 1)
    assert to_sympy(g.subs(x, -1)) == to_sympy(g).subs(sympy.Symbol('x'), -1)
    # no condition holds: nan, as the evaluation of the cases which are left
    assert Piecewise((Trap(x), lt(x, 0)), (Trap(x), gt(x, 1))).subs(x, Rational(1, 2)) == piecewise((x, false))


def test_the_same_as_the_substitution_everywhere() -> None:
    values = [Integer(-3), Integer(-2), Integer(0), Rational(1, 2), Integer(1), Integer(2), Integer(3), Integer(6),
              y, y + 1, x + 1]
    seen = 0
    for pairs in cases():
        e = Piecewise(*pairs)
        f = piecewise(*pairs)
        for old in (x, y, z):
            for new in values:
                for node in (e, f):
                    if not isinstance(node, Piecewise):
                        continue
                    found = node.subs(old, new)
                    assert found == _everywhere(node, old, new), (node, old, new)
                    assert found == node._xreplace_evaluated({old: new}), (node, old, new)
                    seen += 1
        assert e.doit() == f, pairs
    assert seen > 500


def test_nothing_to_substitute_is_the_same_node() -> None:
    e = Piecewise((x**2, lt(x, 0)), (x, true))
    assert e.subs(y, 1) is e
    assert e._xreplace_evaluated({y: Integer(1)}) is e
    # a node which was not evaluated stays so when nothing changes, and
    # is evaluated when something does, in a case which is not reached too
    u = Piecewise((x, false), (y, true), (z, lt(x, 0)))
    assert u.subs(Symbol('w'), 1) is u
    assert u._xreplace_evaluated({Symbol('w'): Integer(1)}) is u
    assert u.subs(y, 2) == 2
    assert u.subs(x, 2) == y and u.subs(z, 2) == y
    assert u._xreplace_evaluated({z: Integer(2)}) == y
    assert u.doit() == y


def test_doit_leaves_the_cases_which_do_not_apply() -> None:
    e = Piecewise((Trap(Integer(1)), lt(Integer(1), 0)), (y, lt(Integer(0), 1)), (Trap(Integer(2)), true))
    assert e.doit() == y
