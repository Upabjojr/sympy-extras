"""Limits under assumptions at a point with parameters and with signs of
expressions of the parameters (limits round, task LB)."""
from sympy_extras.assumptions.limits import limit
from sympy_extras.core import Eq, Integer, Rational, Symbol, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.functions import exp
from sympy_extras.functions.elementary.piecewise import Piecewise

x = Symbol('x')
t = Symbol('t', real=True)


def _value(e: Expr, rule: dict[Basic, Basic]) -> complex:
    found = numeric_value(as_expr(e._xreplace_evaluated(rule)), 200)
    assert found is not None, e
    return complex(found)


def test_a_point_with_a_parameter() -> None:
    # x/(x - t) at t kept unevaluated limits for t != 0: the point was not written in the distance to it
    found = limit(x/(x - t), x, t)
    assert found == Piecewise((oo, t > 0), (1, Eq(t, 0)), (-oo, t < 0))
    assert _value(x/(x - t), {t: Integer(2), x: 2 + Rational(1, 10**20)}).real > 10**20
    assert _value(x/(x - t), {t: Integer(-2), x: -2 + Rational(1, 10**20)}).real < -10**20


def test_the_sign_of_a_negated_sign() -> None:
    # x**2*exp(t*x) at -oo stayed unevaluated: Gruntz's dependency on the sign of -sign(t) was not read
    found = limit(x**2*exp(t*x), x, -oo)
    assert found == Piecewise((0, t > 0), (oo, True))
    assert abs(_value(x**2*exp(t*x), {t: Rational(1, 10), x: Integer(-10**4)})) < 1e-300
    assert _value(x**2*exp(t*x), {t: Integer(0), x: Integer(-10**4)}).real == 10**8
