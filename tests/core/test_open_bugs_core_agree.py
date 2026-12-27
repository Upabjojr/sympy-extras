"""The fixes of SymPy's open bugs in the core of the Rust port (limits,
series, order terms, high derivatives, simplification), against the Python on
the inputs of its regression tests (``core/tests/test_open_bugs_a.py``,
``test_open_bugs_g.py``, ``test_sympy_recent_b.py``,
``test_sympy_issue_31330.py``, ``test_limits.py``,
``assumptions/tests/test_open_bugs_a.py``, ``test_open_bugs_f.py``,
``simplify/tests/test_open_bugs_c.py``)."""
from __future__ import annotations

import re
import time
from typing import Any, Callable, Optional

import pytest

from sympy_extras.assumptions.limits import limit as limit_under
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import (Derivative, Eq, Function, I, Integer, Ne, Rational, Subs, Symbol, Tuple, diff,
                               nan, oo, order, pi, sqrt, srepr, zoo)
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.order import Order
from sympy_extras.functions import (Abs, Max, Min, besselj, bessely, beta, ceiling, cos, erf2, exp, floor, gamma,
                                    lambertw, log, lowergamma, sin, tan, uppergamma)
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import besselsimp, simplify
from sympy_extras.simplify.trigsimp import trigsimp

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, z, a, b, c, k, s, t, u = (Symbol(name) for name in 'x y z a b c k s t u'.split())
N, D = Symbol('N'), Symbol('D')
real = Symbol('x', real=True)
large = Symbol('n')
n = Symbol('n', positive=True, integer=True)
q, r = Symbol('q', positive=True), Symbol('r', positive=True)
f, g = Function('f'), Function('g')
zero, one, two = Integer(0), Integer(1), Integer(2)


def _text(call: Callable[[], Any]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = call()
    except Exception as error:
        assert 'not ported' not in str(error), error
        # (the bridge raises an UnknownSignError as the NotImplementedError which it is a subclass of)
        return 'NotImplementedError' if isinstance(error, NotImplementedError) else type(error).__name__
    if found is None or found == Tuple():
        return 'None'
    return re.sub(r'\b_([a-zA-Z]+)_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Any], python: Callable[[], Any]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _op(call: str, name: str, *args: Basic) -> Any:
    return rc.logic_call(call, [Symbol(name), *args])


def _limit(e: Expr, v: Symbol, point: Expr, direction: str = '+') -> str:
    return _agree(lambda: _op('series', 'limit', e, v, point, Symbol(direction)), lambda: limit(e, v, point, direction))


# ---------------------------------------------------------------------------
# the limits

PIECEWISE: list[tuple[Expr, Expr]] = [
    (Piecewise((1, Eq(a, 0)), (sin(a*x)/x, True)), zero), (Piecewise((0, Ne(a, 0)), (x, True)), a),
    (Piecewise((0, Ne(a, 0)), (x, True)), one)]


@pytest.mark.parametrize('case', range(len(PIECEWISE)))
def test_a_condition_on_the_parameters_keeps_its_case(case: int) -> None:
    e, point = PIECEWISE[case]
    for direction in '+-':
        _limit(e, x, point, direction)
    assert _limit(PIECEWISE[0][0], x, zero) == 'Piecewise((1, Eq(a, 0)), (a, True))'


MIN_MAX: list[tuple[Expr, Symbol, Expr, str]] = [
    (Min(real, real**2, real**3), real, zero, '+'), (Min(real, real**2, real**3), real, zero, '-'),
    (Min(real, real**2, real**3), real, oo, '+'), (Min(real, real**2, real**3), real, -oo, '+'),
    (Max(real, real**2, real**3), real, -oo, '+'), (Max(sin(real)/real, 2), real, zero, '+'),
    (Max(sin(real), 0), real, oo, '+'), (real*Max(1/real, 3), real, zero, '+'),
    (Min(y, y**2)/y, y, zero, '+'), (Min(y, y**2)/y, y, zero, '-')]


@pytest.mark.parametrize('case', range(len(MIN_MAX)))
def test_limits_of_min_and_max(case: int) -> None:
    e, v, point, direction = MIN_MAX[case]
    assert _limit(e, v, point, direction) != 'NotImplementedError'


def test_the_leading_term_of_nested_moduli() -> None:
    e = Abs(real**2 - Abs(real))
    assert _agree(lambda: _op('series', 'leading', e, Tuple(real)), lambda: e.as_leading_term(real)) == 'x'


def test_limits_of_moduli_of_complex_geometric_terms() -> None:
    for v in (x, real):
        for base, expected in ((3*I, '0'), (2*I, '1'), (Rational(3, 2)*I, 'oo')):
            assert _limit(Abs((1 + (-2)**v)/(1 + base**v)), v, oo) == expected
    assert _limit(Abs(x*(-2)**x + 3**x)/3**x, x, oo) == '1'
    assert _limit(x**5*Abs((1 + (-2)**x)/(1 + (3*I)**x)), x, oo) == '0'


SEVERAL: list[Expr] = [exp(x)*erf2(exp(-x), 2*exp(-x)), x*erf2(1/x, 3/x), x*erf2(exp(-x), 1/x),
                       beta(1/x, 1/x)/x, lowergamma(x, x)/gamma(x), uppergamma(x, x)/gamma(x)]


@pytest.mark.parametrize('e', SEVERAL, ids=str)
def test_functions_of_several_moving_arguments(e: Expr) -> None:
    assert _limit(e, x, oo) != 'NotImplementedError'


def _quotient(exponent: Expr, rate: Expr) -> Expr:
    m, base = large, large + rate*(large - rate + 1)
    return ((2*m*(m - rate + 1)/base)**exponent + (rate - 1)*(m*(m - rate + 2)/base)**exponent - m)/(m**exponent - m)


def test_symbolic_powers_of_rational_functions() -> None:
    # sympy/sympy#5172
    _limit(_quotient(1 + q, r), large, oo)
    _limit(_quotient(1 + q, two), large, oo)
    assert _limit(_quotient(1 - q, r), large, oo) == '1'
    e = zoo*(large**2/(3*large - 2) + 2*large*(large - 1)/(3*large - 2) - large)
    assert _limit(e, large, oo) == 'nan'


def test_limits_under_assumptions_with_degenerate_parameters() -> None:
    # sympy/sympy#5172 with the cases of the parameters
    rate = Symbol('r')
    cases: list[tuple[Expr, Optional[Basic]]] = [(_quotient(c, rate), rate > 0), (_quotient(c, two), None),
                                                (_quotient(c, rate), None)]
    for e, assumption in cases:
        given = Tuple() if assumption is None else Tuple(assumption)
        ours = _op('assumption_limits', 'limit', e, large, oo, Symbol('+'), given)
        theirs = limit_under(e, large, oo) if assumption is None else limit_under(e, large, oo, assumptions=rate > 0)
        assert isinstance(ours, Piecewise) and isinstance(theirs, Piecewise)
        assert str(ours) == str(theirs)


def test_limits_of_partial_sums() -> None:
    m = large
    _limit(Sum(c/(1 + r)**t, (t, 1, m)), m, oo)
    assert _limit(Sum(1/k, (k, 1, m)), m, oo) == 'oo'
    assert _limit(Sum(1/k, (k, 1, m)) - Sum(1/k, (k, 1, 2*m)), m, oo) == '-log(2)'
    e = Sum(c/(1 + s)**t, (t, 1, m))
    _limit(e, m, oo)
    assert _op('series', 'limit', e, m, oo, Symbol('+')).has(Limit)


# ---------------------------------------------------------------------------
# the series and the order terms

def _series(e: Expr, v: Symbol, count: int) -> str:
    return _agree(lambda: _op('series', 'series', e, v, zero, Integer(count), Symbol('+')),
                  lambda: e.series(v, 0, count))


def test_series_with_a_symbolic_power() -> None:
    for e in ((N - 1)**D, ((N - 1)**D + 1)/(N**D - 1), (N - 1)**D/(N**D - 1)):
        assert 'O(N**3)' in _series(e, N, 3)


def test_series_of_a_substitution_with_the_variable_in_the_point() -> None:
    e = Subs(Derivative(f(x, y, z), x), y, g(x, z))
    shifted = f(x, y, z).diff(x).subs(x, x + z)
    assert isinstance(shifted, Expr)
    for node, count in ((e, 2), (e, 3), (shifted, 2)):
        ours = _op('series', 'series', node, z, zero, Integer(count), Symbol('+'))
        theirs = node.series(z, 0, count)
        # (the bound variables are dummies: compared as values, not as text)
        assert ours == theirs and ours.has(Order)


def _contains(bound: Expr, e: Expr, v: Symbol) -> str:
    big = order(bound, (v, oo))
    assert isinstance(big, Order)
    return _agree(lambda: _op('series', 'contains', big, e), lambda: big.contains(e))


def test_order_terms_of_functions_which_jump() -> None:
    m = large
    e = 1/(1 + floor(sqrt(m)) - sqrt(m))
    assert _contains(one, e, m) == _contains(sqrt(m), e, m) == 'None'
    assert _contains(one, 1/(2 + floor(sqrt(m)) - sqrt(m)), m) == 'True'
    assert _contains(sqrt(m), floor(sqrt(m)), m) == 'True'
    for term in (e, floor(sqrt(m)) - sqrt(m)):
        _order(term, m, oo)


def _order(e: Expr, v: Symbol, point: Expr) -> str:
    return _agree(lambda: _op('series', 'order', e, Tuple(Tuple(v, point))), lambda: order(e, (v, point)))


def test_order_terms_of_cancelling_sums() -> None:
    h = exp(1/n) - 1
    for e in (h, 2*h):
        assert _order(e, n, oo) == str(order(1/n, (n, oo)))
        assert _contains(1/n, e, n) == 'True'
        assert _contains(e, one, n) == 'False'
    for e in (exp(x) - 1, 2*exp(x) - 2):
        assert _order(e, x, zero) == 'O(x)'
    _order(large**a + large**b, large, oo)


def test_order_terms_with_an_exponent_depending_on_the_variable() -> None:
    for e in (n**(2 + 1/n), n**(2 + 1/log(n + 1)), n):
        assert _contains(n**2, e, n) == 'True'
    assert _contains(n**2, order(n**(2 + 1/n), (n, oo)), n) == 'True'
    assert _contains(n**2, n**3, n) == 'False'
    _contains(one, tan(x), x)
    _contains(exp(x)*sin(x), exp(x), x)
    _order(tan(x), x, oo)
    # (the port decided by the power of x alone, whatever the accumulation bounds beside it: O(x))
    assert _order(tan(x) - x, x, oo) != 'O(x, (x, oo))'


# ---------------------------------------------------------------------------
# the derivatives, the facts of the logarithm

DERIVATIVES: list[tuple[Expr, int]] = [
    (exp(x**3 - 2*x), 3), (exp(x**3 - 2*x), 20), (exp(Rational(3, 7)*x**3 + x**2/3 - 3), 7), (exp(-x**4 + I*x), 6),
    (exp(a*x**2 + x/a), 2), (exp(a*x**2 + x/a), 4), (exp(2*x), 5), (exp(x**2), 1), (exp(x)*x, 3),
    # coefficients in ZZ[pi], ZZ[sin(a)] and EX
    (exp(pi*x**3 + x), 4), (exp(sin(a)*x**2 + x), 4), (exp(x**3 + sqrt(2)*x), 4), (exp(sin(a)*x**2 + sqrt(2)*x), 4)]


@pytest.mark.parametrize('case', range(len(DERIVATIVES)))
def test_derivatives_of_exponentials_of_polynomials(case: int) -> None:
    e, count = DERIVATIVES[case]
    found = _op('root_sum', 'doit', Derivative(e, (x, count)))
    assert srepr(found) == srepr(diff(e, x, count))


def test_the_sixtieth_derivative_is_fast() -> None:
    e = exp(x**3 - 2*x)
    start = time.perf_counter()
    found = _op('root_sum', 'doit', Derivative(e, (x, 60)))
    assert time.perf_counter() - start < 0.4*settings.time_scale
    assert found == diff(e, x, 60)


def test_logarithm_of_an_infinite_product_is_not_finite() -> None:
    e = log((b + 3)*lambertw(1/(b + 3))/a**5)/(3*log(a))
    assert _op('series', 'subs', e, a, zero) is nan or _op('series', 'subs', e, a, zero) == nan
    for argument, expected in ((zoo*b, False), (oo*b, False), (b, None)):
        node = log(argument)
        assert rc.facts(rc.roundtrip(node)).get('finite') is node.is_finite is expected


# ---------------------------------------------------------------------------
# the simplification

def _simplified(e: Expr) -> str:
    return _agree(lambda: _op('simplify', 'simplify', e), lambda: simplify(e, rational=False))


def test_floor_plus_ceiling_of_the_negative() -> None:
    assert _simplified(floor(x) + ceiling(-x)) == '0'
    assert _simplified(ceiling(x) + floor(-x)) == '0'
    assert _simplified(2*floor(x + y) + 2*ceiling(-x - y) + y) == 'y'


def test_complex_exponentials_to_cosines() -> None:
    e = (exp(I*s)/2 + exp(-I*s)/2)*cos(t) + cos(s)
    for node in (e, exp(x) + exp(-x), exp(I*x) + 1):
        _agree(lambda: _op('trigsimp', 'trigsimp', node, Symbol('matching')), lambda: trigsimp(node))
    assert 'exp' not in _simplified(e)
    residual = (-exp(2*I*x) + exp(I*x)*(exp(I*x) + exp(-I*x)) - 1)/((exp(2*I*x) + 1)*cos(x))
    assert _simplified(residual) == '0'


def test_besselsimp_with_symbolic_orders() -> None:
    def chain(make: Callable[[Expr, Expr], Expr], first: Expr, count: int) -> Expr:
        total: Expr = zero
        for i in range(count):
            total = total + make(first + i, x)
        return total
    nodes: list[Expr] = [chain(besselj, a, 3) + chain(besselj, b, 3), chain(bessely, a - 1, 3), chain(besselj, a, 4),
                         chain(besselj, zero, 3), chain(besselj, a, 2)]
    for node in nodes:
        _agree(lambda: _op('simplify', 'besselsimp', node), lambda: besselsimp(node))
