"""The substitution into a ``Piecewise`` of the Rust core against
``sympy_extras.functions.elementary.piecewise``: the conditions are
substituted first, the expression of a pair whose condition became false
is left alone, and so is every pair after a condition which became true
(SymPy's ``Piecewise._eval_subs``); ``subs``, the evaluating ``xreplace``
and ``doit``. The cases which must not be evaluated hold ``Mod(1, x)``,
which raises ``ZeroDivisionError`` at ``x = 0`` in both cores. And the
numerical value of a node which was not evaluated."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import and_, false, true
from sympy_extras.core.mod import Mod, mod
from sympy_extras.core.relational import Lt, eq, gt, lt
from sympy_extras.functions import Piecewise, piecewise
from sympy_extras.functions.elementary.tests.test_piecewise import cases, x, y

from ..conftest import load

rc = load("sympy_extras_rs.core")

# (the symbols of the cases themselves: a symbol replaced by itself is
# the same object in Python, and the node is not rebuilt, as in Rust)
z = Symbol('z')


def outcome(f: Callable[[], Basic]) -> str:
    try:
        found = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return str(found)


def agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> None:
    got = outcome(rust)
    assert got != 'SKIP', 'not ported'
    assert got == outcome(python)


def trap(arg: Expr) -> Expr:
    """``Mod(1, arg)``: a division by zero at ``arg = 0``."""
    return mod(Integer(1), arg)


def _rule(old: Basic, new: Basic) -> Tuple:
    return Tuple(Tuple(old, new))


#: a case which does not apply is not substituted (the bug: every
#: expression was substituted before the conditions were looked at, and
#: Mod(1, 0) raised)
SUBSTITUTIONS: list[tuple[Piecewise, Basic, Basic]] = [
    (Piecewise((trap(x), lt(x, 0)), (trap(x) + 1, eq(x, 1)), (x**2, lt(x, 5)), (trap(x), true)), x, Integer(2)),
    (Piecewise((trap(x), lt(x, 0)), (trap(x) + 1, eq(x, 1)), (x**2, lt(x, 5)), (trap(x), true)), x,
     Rational(1, 2)),
    (Piecewise((trap(x - 2), lt(x, 0)), (x**2, lt(x, 5)), (trap(x - 2), true)), x, Integer(2)),
    (Piecewise((trap(x), gt(x, 0)), (x + 1, true)), x, Integer(0)),
    (Piecewise((x + 1, eq(x, 0)), (trap(x), true)), x, Integer(0)),
    # the case which applies is still evaluated: the error in both
    (Piecewise((x + 1, gt(x, 0)), (trap(x), true)), x, Integer(0)),
    # an undecided condition keeps its case
    (Piecewise((x * y, lt(y, 0)), (trap(x - 1), lt(x, 0)), (x + y, and_(gt(x, 0), lt(y, 5))),
               (trap(x - 1) + y, lt(x, 1)), (z, true)), x, Integer(1)),
    (Piecewise((x * y, lt(y, 0)), (z, lt(x, 0)), (x + y, and_(gt(x, 0), lt(y, 5))), (z + y, lt(x, 1)), (z, true)),
     x, Integer(-1)),
    # no condition holds: nan
    (Piecewise((trap(x - Rational(1, 2)), lt(x, 0)), (trap(x - Rational(1, 2)), gt(x, 1))), x, Rational(1, 2)),
    # nothing to substitute, and a node which was not evaluated
    (Piecewise((x**2, lt(x, 0)), (x, true)), y, Integer(1)),
    (Piecewise((x, false), (y, true), (z, lt(x, 0))), Symbol('w'), Integer(1)),
    (Piecewise((x, false), (y, true), (z, lt(x, 0))), y, Integer(2)),
    (Piecewise((x, false), (y, true), (z, lt(x, 0))), x, Integer(2)),
    (Piecewise((x, false), (y, true), (z, lt(x, 0))), z, Integer(2)),
]


@pytest.mark.parametrize('i', range(len(SUBSTITUTIONS)))
def test_substitution_looks_at_the_conditions_first(i: int) -> None:
    e, old, new = SUBSTITUTIONS[i]
    agree(lambda: rc.subs(e, old, new), lambda: e.subs(old, new))
    agree(lambda: rc.logic_call('xreplace_evaluated', [e, _rule(old, new)]),
          lambda: e._xreplace_evaluated({old: new}))
    agree(lambda: rc.subs(y * e + 1, old, new), lambda: (y * e + 1).subs(old, new))


def test_nothing_to_substitute_is_the_same_node() -> None:
    e = Piecewise((x**2, lt(x, 0)), (x, true))
    assert rc.equal(rc.subs(e, y, Integer(1)), e)
    u = Piecewise((x, false), (y, true), (z, lt(x, 0)))
    found = rc.subs(u, Symbol('w'), Integer(1))
    assert isinstance(found, Piecewise) and found.args == u.args


def test_doit_leaves_the_cases_which_do_not_apply() -> None:
    # (Mod(1, 0), not evaluated, raises when it is)
    zero = Mod(Integer(1), Integer(0))
    for e in (Piecewise((zero, Lt(Integer(1), Integer(0))), (y, Lt(Integer(0), Integer(1))), (zero, true)),
              Piecewise((x, false), (y, true), (z, lt(x, 0))),
              Piecewise((zero, Lt(Integer(0), Integer(1))), (y, true))):
        agree(lambda: rc.logic_call('root_sum', [Symbol('doit'), e]), lambda: e.doit())


def test_the_same_as_the_python_substitution() -> None:
    values = [Integer(-3), Integer(-2), Integer(0), Rational(1, 2), Integer(1), Integer(2), Integer(3), Integer(6),
              y, y + 1, x + 1]
    seen = 0
    for pairs in cases():
        e = Piecewise(*pairs)
        try:
            f: Basic = piecewise(*pairs)
        except (TypeError, ValueError):
            f = e
        for old in (x, y, z):
            for new in values:
                for node in (e, f):
                    if not isinstance(node, Piecewise):
                        continue
                    agree(lambda: rc.subs(node, old, new), lambda: node.subs(old, new))
                    seen += 1
                    if new == old:
                        # (the identity of the objects decides whether a node
                        # which was not evaluated is rebuilt, and the bridge
                        # does not keep it for the values of a rule)
                        continue
                    agree(lambda: rc.logic_call('xreplace_evaluated', [node, _rule(old, new)]),
                          lambda: node._xreplace_evaluated({old: new}))
        agree(lambda: rc.logic_call('root_sum', [Symbol('doit'), e]), lambda: e.doit())
    assert seen > 500


def _value(e: Expr) -> Optional[complex]:
    found = numeric_value(e, 120)
    return None if found is None else complex(found)


def _rust_value(e: Expr) -> Optional[complex]:
    found = rc.numeric_value(e, 120)
    return None if found is None else complex(float(found[0]), float(found[1]))


NUMERIC: list[Piecewise] = [
    # the bug: a node which was not evaluated had no numerical value
    Piecewise((sqrt(2), Lt(Integer(1), Integer(0))), (sqrt(3), true)),
    # the first condition which holds decides, a numerical comparison too
    Piecewise((sqrt(2), Lt(sqrt(2), sqrt(3))), (sqrt(3), true)),
    # no value under an undecided condition, nor when no condition holds
    Piecewise((sqrt(2), Lt(Symbol('x'), Integer(0))), (sqrt(3), true)),
    Piecewise((sqrt(2), Lt(Integer(1), Integer(0)))),
]


@pytest.mark.parametrize('i', range(len(NUMERIC)))
def test_value_of_a_node_which_was_not_evaluated(i: int) -> None:
    e = NUMERIC[i]
    expected, got = _value(e), _rust_value(e)
    if expected is None:
        assert got is None
        assert i >= 2
        return
    assert got is not None and abs(got - expected) < 1e-15, (got, expected)
