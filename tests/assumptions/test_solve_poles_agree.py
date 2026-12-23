"""The Rust port of the inequalities with poles over a period, of a tangent
and a number, and of an unknown beside a transcendental function
(``assumptions/solve.py``, ``solvers/isolation.py``) against the Python, on
the calls of ``assumptions/tests/test_solve_native.py``."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import And, Ge, Gt, Integer, Le, Lt, Ne, Or, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.logic import Boolean, and_, false, to_boolean
from sympy_extras.functions import cos, cot, csc, exp, log, sec, sin, tan
from sympy_extras.sets import ConditionSet, Integers
from sympy_extras.solvers.isolation import TranscendentalRoot

from ..conftest import load

rc = load("sympy_extras_rs.core")
x = Symbol('x')


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return str(r)


def _cases() -> list[tuple[Boolean, Optional[Boolean]]]:
    cases: list[tuple[Boolean, Optional[Boolean]]] = [(to_boolean(Gt(tan(x), 2)), and_(x > 1, x < 5))]
    for number in (Integer(2), Integer(0), Rational(-1, 2), -sqrt(3)):
        for f in (tan(x), cot(x)):
            cases += [(to_boolean(relation), None) for relation in (Gt(f, number), Ge(f, number), Lt(f, number), Le(f, number))]
    for u in (2*x + 1, 1 - 3*x, x/2, pi/3 - x):
        for f in (sin(u), cos(u), tan(u), cot(u)):
            cases += [(to_boolean(Gt(f, Rational(1, 3))), None), (to_boolean(Ge(1 - 2*f, 1)), None)]
    cases += [(formula, None) for formula in (
        tan(x)**2 <= 3, tan(x) + cot(x) > 2, sec(x) > 2, csc(x) <= -2, tan(x)*cos(x) < Rational(1, 2),
        sin(x) + tan(x) > 0, sin(x)/cos(x) > 2, 1/(2*sin(x) - 1) >= 1, tan(x) >= cot(x), and_(tan(x) > 2, tan(x) < 5),
        to_boolean(And(sin(x) > 0, cos(x) < 0)), to_boolean(Or(tan(x) > 2, tan(x) < -1)))]
    cases += [(tan(x) > x, and_(x > 0, x < 10)), (tan(x) < 2*x, and_(x > 0, x < 4)), (log(x) > x - 2, None),
              (tan(x) > x, and_(x > -pi/2, x < pi/2)), (tan(x) > x, None), (to_boolean(Ne(log(x), x - 2)), None)]
    return cases


CASES = _cases()


@pytest.mark.parametrize('i', range(len(CASES)))
def test_inequalities(i: int) -> None:
    formula, given = CASES[i]
    rs = outcome(lambda: rc.logic_call('assume_solve', [
        Tuple(formula), Tuple(x), Tuple() if given is None else Tuple(given), Symbol('NONE'), false]))
    assert rs == outcome(lambda: solve(formula, x, given)), (formula, given)


def test_the_solutions_are_found() -> None:
    # (the bugs: each of these was a ConditionSet of the inequality itself)
    for formula, given in ((tan(x) > x, and_(x > 0, x < 10)), (log(x) > x - 2, None)):
        found = rc.logic_call('assume_solve', [
            Tuple(formula), Tuple(x), Tuple() if given is None else Tuple(given), Symbol('NONE'), false])
        assert found.has(TranscendentalRoot) and not found.has(ConditionSet), formula


def test_the_variable_of_a_root_is_bound() -> None:
    # (the bug: the value replaced the bound variable inside the root too)
    r = TranscendentalRoot(x + exp(x)/5, x, Rational(-1, 4), Rational(-1, 8))
    t = Symbol('t')
    for rule in ((x, Integer(2)), (x, t)):
        found = rc.logic_call('xreplace_evaluated', [r, Tuple(Tuple(*rule))])
        assert found == r._xreplace_evaluated({rule[0]: rule[1]})


def test_the_unknowns_in_another_order() -> None:
    # (the bug: NotImplementedError, the inequality is not solved for n; it is solved for m)
    m, n = Symbol('m'), Symbol('n')
    for formula in (exp(m) < n + exp(n)/5, exp(n) < m + exp(m)/5):
        rs = outcome(lambda: rc.logic_call('assume_solve', [Tuple(formula), Tuple(m, n), Tuple(), Integers, false]))
        assert 'log' in rs and rs == outcome(lambda: solve([formula], [m, n], domain=Integers)), formula
