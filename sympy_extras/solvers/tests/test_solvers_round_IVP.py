"""Initial and boundary value problems: task IVP of the solvers round.

Each test failed on master c4582f74 (a wrong answer, an answer lost, a
refusal or an error) and passes after the change. The answers are
checked against solutions derived by hand, by substitution into the
equation and the conditions, numerically at random points.
"""
from __future__ import annotations

from typing import Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Eq, Function, Rational, Symbol
from sympy_extras.core.expr import Expr, ExprLike
from sympy_extras.functions import tan, tanh
from sympy_extras.solvers.ode import solve_ode
from sympy.testing.pytest import raises

x = Symbol('x')
f = Function('y')
y = f(x)


def d(n: int, point: ExprLike) -> Expr:
    """The key of the condition on the ``n``-th derivative at ``point``."""
    return y.diff(x, n).subs(x, point)


def _value(e: Expr) -> Optional[complex]:
    return reliable_complex(e, 30)


def _same(a: Expr, b: Expr, points: tuple[Rational, ...] = (Rational(1, 3), Rational(-2, 5), Rational(3, 7))
          ) -> bool:
    """Whether ``a`` and ``b`` agree at the points (numerically)."""
    for p in points:
        v = _value((a - b).subs(x, p))
        if v is None or abs(v) > 1e-20:
            return False
    return True


def _rhs(solutions: list[Eq]) -> list[Expr]:
    out: list[Expr] = []
    for s in solutions:
        assert s.lhs == y
        rhs = s.rhs
        assert isinstance(rhs, Expr)
        out.append(rhs)
    return out


# ---------------------------------------------------------------------------
# solutions lost: the equations of the constants not solved, [] taken for a proof

def test_coth_family_at_a_pole():
    # y' = y**2 - 1 has the family 1/tanh(C1 - x): y(0) = 0 needs tanh(C1) infinite, C1 = I*pi/2; [] before
    found = _rhs(solve_ode(y.diff(x) - y**2 + 1, y, ics={f(0): 0}))
    assert len(found) == 1 and _same(found[0], -tanh(x))


def test_autonomous_second_order_cot_family():
    # y'' = 2*y*y' (y' = y**2 + c): the family -C1/tan(C1*(C2 + x)); y(0) = 0, y'(0) = 1 is tan(x); [] before
    found = _rhs(solve_ode(y.diff(x, 2) - 2*y*y.diff(x), y, ics={f(0): 0, d(1, 0): 1}))
    assert len(found) == 1 and _same(found[0], tan(x))


def test_unique_problem_never_empty():
    # an initial value problem analytic at its point has a solution (Cauchy): not finding it is no proof of none
    from sympy_extras.functions import exp
    from sympy_extras.solvers.ivp import apply_conditions
    C1 = Symbol('C1')
    # (a family which misses the solution tan(x) of y' = 1 + y**2 through y(0) = 0, standing for a solver
    # whose family has no member through the point: [] before)
    with raises(NotImplementedError):
        apply_conditions([Eq(y, exp(C1) + x)], y.diff(x) - 1 - y**2, y, {f(0): 0})
