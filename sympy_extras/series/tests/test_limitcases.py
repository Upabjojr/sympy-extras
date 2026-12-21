"""The cases of limits at the isolated values of the parameters
(``limit(..., cases=True)``, :mod:`sympy_extras.series.limitcases`): each
case checked at its point against the limit of the expression written
there and against mpmath at points next to the limit point, the generic
value at points off the special ones."""
from __future__ import annotations

from typing import Optional

import mpmath

import sympy_extras.interop as _interop  # SymPy for what is not ported
from sympy_extras.core import Integer, Rational, Symbol, nan, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import log, sin
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.core.logic import true
from sympy_extras.core.relational import eq

a, b, c, x = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('x')
r = Symbol('r', real=True)
assert _interop is not None


def _at(e: Expr, point: dict[Symbol, Expr]) -> Expr:
    rule: dict[Basic, Basic] = {p: v for p, v in point.items()}
    return as_expr(e._xreplace_evaluated(rule))


def _numerical_limit(e: Expr, x0: Expr, direction: str) -> Optional[mpmath.mpc]:
    """The values of ``e`` next to ``x0`` (mpmath), ``None`` when they do not
    settle; ``mpmath.inf`` (with its sign) for values running off."""
    values: list[mpmath.mpc] = []
    for k in (20, 30, 40):
        h = Rational(1, 10**k)
        if x0 == oo:
            point: Expr = 1/h
        else:
            point = x0 + h if direction == '+' else x0 - h
        value = numeric_value(_at(e, {x: point}), 200)
        if value is None:
            return None
        values.append(value)
    if all(abs(v) > 10**15 for v in values) or (
            all(abs(v.imag) < 10**-20 for v in values) and abs(values[-1]) > 50
            and (values[0].real < values[1].real < values[2].real or values[0].real > values[1].real > values[2].real)
            and abs(values[2] - values[1]) > abs(values[1] - values[0]) / 2):
        # (running off: fast, or as a logarithm, by as much for each power of ten of the step)
        return mpmath.mpc(mpmath.inf if values[-1].real > 0 else -mpmath.inf)
    if abs(values[-1] - values[-2]) < mpmath.mpf(10)**-8:
        return values[-1]
    return None


def _check(e: Expr, x0: Expr, direction: str, points: list[dict[Symbol, Expr]],
           generic_points: list[dict[Symbol, Expr]]) -> Expr:
    """The cases of ``limit(e, x, x0, direction, cases=True)``: a
    ``Piecewise`` which at each special point is the limit of ``e``
    written there (exactly and by mpmath), and at the generic points the
    generic limit."""
    result = limit(e, x, x0, direction, cases=True)
    assert isinstance(result, Piecewise), result
    for point in points + generic_points:
        value = _at(result, point)
        instance = _at(e, point)
        expected = limit(instance, x, _at(x0, point), direction) if not instance.has(nan) else nan
        assert value == expected, (point, value, expected)
        if value == nan:
            continue
        numerical = _numerical_limit(instance, _at(x0, point), direction)
        assert numerical is not None, point
        if value == oo or value == -oo:
            assert numerical.real == (mpmath.inf if value == oo else -mpmath.inf), (point, numerical)
        else:
            exact = numeric_value(value, 200)
            assert exact is not None and abs(exact - numerical) < mpmath.mpf(10)**-6, (point, value, numerical)
    return result


def test_limit_stays_generic_by_default() -> None:
    # user decision 2026-12-21: the generic limit by default, as SymPy's limit and Mathematica's Limit
    assert limit(x/(x + b), x, 0) == 0
    assert limit(sin(a*x)/(b*x), x, 0) == a/b


def test_limit_cases_of_a_vanishing_denominator() -> None:
    # limit(x/(x + b), x, 0) is 0, but x/(x + b) is 1 at b = 0: cases=True says so
    result = _check(x/(x + b), Integer(0), '+', [{b: Integer(0)}], [{b: Integer(3)}, {b: Rational(-2, 7)}])
    assert result == piecewise((Integer(1), eq(b, 0)), (Integer(0), true))
    # the same through Limit.doit and Expr.limit
    assert Limit(x/(x + b), x, 0).doit(cases=True) == result
    assert (x/(x + b)).limit(x, 0, cases=True) == result


def test_limit_cases_of_an_expression_undefined_at_the_point() -> None:
    # sin(a*x)/(b*x) at b = 0 is undefined for every x: no limit (nan), not the zoo of a/b
    result = limit(sin(a*x)/(b*x), x, 0, cases=True)
    assert isinstance(result, Piecewise)
    assert _at(result, {b: Integer(0)}) == nan
    _check(sin(a*x)/(b*x), Integer(0), '+', [], [{a: Integer(2), b: Integer(3)}, {a: Integer(0), b: Integer(5)}])


def test_limit_cases_of_the_signs_of_an_exponent() -> None:
    # limit(x**r, x, 0, '+') raised UnknownSignError; with cases=True: 0 for r > 0, 1 at r = 0, oo for r < 0
    for e in [x**r, (x**r - 1)/x]:
        result = _check(e, Integer(0), '+', [{r: Integer(0)}],
                        [{r: Integer(2)}, {r: Rational(1, 2)}, {r: Integer(-1)}, {r: Rational(-3, 2)}])
        assert not result.has(Limit)
    # a parameter which may be complex: the sign cases, then the unevaluated limit
    result = limit(x**a, x, 0, '+', cases=True)
    assert isinstance(result, Piecewise) and result.args[-1].expr == Limit(x**a, x, 0, '+')
    assert _at(result, {a: Integer(0)}) == 1 and _at(result, {a: Integer(2)}) == 0 and _at(result, {a: Integer(-1)}) == oo


def test_limit_cases_cascade() -> None:
    # x/(x**2 + b*x + c) at 0: 0, but 1/b at c = 0 and oo at b = c = 0
    _check(x/(x**2 + b*x + c), Integer(0), '+', [{b: Integer(2), c: Integer(0)}, {b: Integer(-3), c: Integer(0)},
                                                 {b: Integer(0), c: Integer(0)}],
           [{b: Integer(2), c: Integer(3)}, {b: Integer(0), c: Integer(1)}])
    # at infinity: a/b, but oo*sign(a) at b = 0 and 1/2 at a = b = 0
    _check((a*x + 1)/(b*x + 2), oo, '+', [{a: Integer(0), b: Integer(0)}, {a: Integer(3), b: Integer(0)}],
           [{a: Integer(1), b: Integer(2)}, {a: Integer(0), b: Integer(4)}])


def test_limit_cases_at_a_nonzero_value() -> None:
    # x/(x - b) at 1 from the right: 1/(1 - b), but oo at b = 1; log(x + b) at 0: log(b), but -oo at b = 0
    _check(x/(x - b), Integer(1), '+', [{b: Integer(1)}], [{b: Integer(3)}, {b: Integer(-2)}])
    _check(log(x + b), Integer(0), '+', [{b: Integer(0)}], [{b: Integer(3)}, {b: Rational(1, 2)}])


def test_limit_without_special_values_has_no_cases() -> None:
    # nothing special: the generic value alone, no Piecewise
    assert limit(sin(b*x)/sin(x), x, 0, cases=True) == b
    assert limit((1 + a/x)**x, x, oo, cases=True) == limit((1 + a/x)**x, x, oo)
    assert limit(sin(x)/x, x, 0, cases=True) == 1
