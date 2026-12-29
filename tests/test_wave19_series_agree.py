"""The series and leading terms of the limits round in the Rust port (the
port of ``git diff 76ea5811 37bbb71d`` in ``core/series.py``, ``order.py``,
``add.py``, ``power.py``, ``mod.py``, ``function.py``,
``functions/_leading_terms.py``, ``functions/_series_rules.py`` and
``functions/elementary``): the cases of the Python regression tests of
sympy/sympy#32055 (groups F and G), of sympy/sympy#32058 (group H) and of
the known bugs, batch 31, in both."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

import sympy_extras.functions as fn
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import (Expr, Function, I, Integer, O, Rational, S, Subs, Symbol, Tuple, evaluate, expand, oo,
                               sqrt)
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import diff
from sympy_extras.core.limits import limit
from sympy_extras.core.mod import mod
from sympy_extras.core.order import Order
from sympy_extras.functions.elementary._series import moving_side

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y, z, a, h = (Symbol(name) for name in 'xyzah')
p = Symbol('p', positive=True)
q = Symbol('q', negative=True)
r = Symbol('r', real=True)
t = Symbol('t', positive=True)
xn = Symbol('xn', negative=True)
an = Symbol('an', negative=True)
LOGX = Symbol('LOGX')
ZERO, ONE, MINUS = Integer(0), Integer(1), Integer(-1)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        assert 'not ported' not in str(e), e
        return 'NotImplementedError'
    except Exception as e:   # the kind of error must agree
        return type(e).__name__


def call(op: str, *args: Basic) -> Basic:
    found = rc.logic_call('series', [Symbol(op), *args])
    assert isinstance(found, Basic)
    return found


def agree(rust: Callable[[], object], python: Callable[[], object], what: object) -> None:
    assert outcome(rust) == outcome(python), what


# ---------------------------------------------------------------------------
# series

SERIES: list[tuple[Expr, Symbol, Expr, int, str]] = [
    # LS6: the side of a base with a power of x below the cut
    (sqrt(-x - I*x**2), x, ZERO, 2, '+'), (sqrt(-1/x - I), x, ZERO, 2, '+'),
    ((-x - I*x**2)**Rational(1, 3), x, ZERO, 2, '+'), (1/sqrt(-x - I*x**2), x, ZERO, 2, '+'),
    (sqrt(-x + I*x**2), x, ZERO, 2, '+'), (sqrt(-1 - I*x**2), x, ZERO, 3, '+'),
    # LS7: a negative symbol
    (sqrt(xn**2 + 1), xn, -oo, 3, '+'), (sqrt(xn**2 + xn**3), xn, ZERO, 3, '-'), (fn.abs_(xn + 1)/xn, xn, -oo, 3, '+'),
    (sqrt(x**2 + 1), x, -oo, 3, '+'),
    # LO1, LO2, LO16: symbolic exponents
    (x**a*fn.atan(x), x, oo, 3, '+'), (x**a*(1 + 1/x), x, oo, 3, '+'), ((x + 1)**q, x, oo, 3, '+'),
    ((x + 1)**p, x, oo, 3, '+'), ((-fn.log(1 - t))**(a - 1), t, ZERO, 2, '+'),
    (fn.polylog(an, 1 - t) - fn.gamma(1 - an)*(-fn.log(1 - t))**(an - 1), t, ZERO, 2, '+'),
    (x**(x + 1), x, ZERO, 3, '+'), (x**(1 + 1/fn.log(x)), x, ZERO, 3, '+'),
    (fn.exp(-sqrt(-fn.log(x))), x, ZERO, 2, '+'), (fn.exp(-1/x), x, ZERO, 3, '+'), (x**p, x, ZERO, 3, '+'),
    (fn.exp(-fn.log(x)**2), x, ZERO, 3, '+'), (fn.exp(-fn.exp(1/x)), x, ZERO, 3, '+'),
    # LO4: a symbolic rate
    (1/(1 + fn.exp(p*x)), x, oo, 2, '+'),
    # LO7: an infinity of unknown sign
    (fn.atan(a*x), x, oo, 2, '+'), (fn.atan(a/x), x, ZERO, 2, '+'), (fn.atan(p*x), x, oo, 2, '+'),
    # LS1: the order term of exp
    (fn.log(1 + fn.exp(sqrt(x))), x, ZERO, 2, '+'), (1/(1 + fn.exp(sqrt(x))), x, ZERO, 3, '+'),
    (fn.cos(fn.exp(sqrt(x)) - 1), x, ZERO, 2, '+'),
    # LS11: atan of several poles
    (fn.atan(1/x - 1/x**2), x, ZERO, 3, '+'), (fn.atan(x - x**2), x, oo, 3, '+'), (fn.atan(x**2 + x), x, -oo, 3, '+'),
    (fn.atan(-1/x**2), x, ZERO, 3, '+'),
    # LS12: atan2 on its cut
    (fn.atan2(-x, x - 1), x, ZERO, 3, '+'), (fn.atan2(fn.sin(x), -fn.cos(x)), x, ZERO, 3, '-'),
    (fn.atan2(x, MINUS), x, ZERO, 3, '-'), (fn.atan2(x, x - 1), x, ZERO, 3, '+'),
    # LS14: sign of a complex argument
    (fn.sign(1 + I*x), x, ZERO, 3, '+'), (fn.sign(x + I*x**2), x, ZERO, 3, '+'), (fn.sign(-1 + I*r), r, ZERO, 3, '+'),
    (fn.sign(1 + x), x, ZERO, 3, '+'), (fn.sign(-x), x, ZERO, 3, '+'),
    # LF3: Mod
    (mod(x, Integer(2)), x, Integer(2), 3, '-'), (mod(x, Integer(2)), x, Integer(2), 3, '+'),
    (mod(x, a), x, ZERO, 3, '+'),
    # LF7, LF10: the integer parts
    (fn.floor(h + a), h, ZERO, 2, '+'), (fn.floor(h + a), h, ZERO, 2, '-'), (fn.ceiling(h + r), h, ZERO, 2, '-'),
    (fn.frac(1 - h), h, ZERO, 3, '+'), (fn.sign(fn.floor(h)), h, ZERO, 2, '-'),
    (fn.floor(fn.exp(-1/h)), h, ZERO, 2, '+'),
]


@pytest.mark.parametrize('i', range(len(SERIES)), ids=lambda i: '%s-%s%s' % (SERIES[i][0], SERIES[i][2], SERIES[i][4]))
def test_series(i: int) -> None:
    e, v, x0, terms, dir = SERIES[i]
    agree(lambda: call('series', e, v, x0, Integer(terms), Symbol(dir)), lambda: e.series(v, x0, terms, dir), SERIES[i])


ASERIES: list[tuple[Expr, int, bool]] = [
    ((x + 1)**p, 3, False), (fn.exp(x**2)*fn.erfc(x), 3, False), (fn.exp(x)*fn.Ei(-x), 3, False), (S.One, 6, False),
    (y, 6, False), (y + 1, 6, False), (x**(1/fn.log(x)), 6, False), (fn.exp(1/x + fn.exp(-x**2)), 3, False),
    (fn.exp(1/x + fn.exp(-x**2)), 3, True), (fn.exp(1/x + fn.exp(-p*x)), 3, True), (1/(1 + fn.exp(p*x)), 2, False)]


@pytest.mark.parametrize('i', range(len(ASERIES)), ids=lambda i: str(ASERIES[i][0]))
def test_aseries(i: int) -> None:
    e, n, hir = ASERIES[i]
    agree(lambda: call('aseries', e, x, Integer(n), ZERO, Symbol(str(hir))), lambda: e.aseries(x, n=n, hir=hir), e)


NSERIES: list[tuple[Expr, int, Expr, Optional[Symbol]]] = [
    (fn.exp(sqrt(x)), 2, ONE, None), (fn.exp((x + 1)*fn.log(x)), 3, ONE, None),
    (fn.exp(-sqrt(-fn.log(x))), 2, ONE, None), (fn.exp((-x - 1)*fn.log(x)), 1, ZERO, None),
    (fn.exp((-x - 1)*fn.log(x)), 0, ZERO, None), (fn.exp((-x - 1)*fn.log(x)), 2, ZERO, LOGX),
    (fn.frac(-x), 2, ONE, None), (fn.frac(-x), 2, MINUS, None), (fn.ceiling(x + 1), 2, ONE, None),
    (mod(1 - x, Integer(3)), 2, ONE, None)]


@pytest.mark.parametrize('i', range(len(NSERIES)), ids=lambda i: str(NSERIES[i]))
def test_eval_nseries(i: int) -> None:
    e, n, cdir, logx = NSERIES[i]
    given: list[Basic] = [e, x, Integer(n), cdir]
    if logx is not None:
        given.append(logx)
    agree(lambda: call('eval_nseries', *given), lambda: e._eval_nseries(x, n, logx, cdir), NSERIES[i])


def test_lazy_series() -> None:
    cases: list[tuple[Expr, Symbol, Expr, str]] = [
        (fn.log(1 + x)*x**a, x, ZERO, '+'), (sqrt(xn**2 + 1), xn, -oo, '+'), (sqrt(xn**2 + xn**3), xn, ZERO, '-'),
        (fn.exp(x), x, ONE, '+')]
    for e, v, x0, dir in cases:
        terms = e.lseries(v, x0, dir)
        assert str(call('lseries', e, v, x0, Symbol(dir), Integer(2))) == str(Tuple(next(terms), next(terms))), e


# ---------------------------------------------------------------------------
# leading terms

LEADING: list[tuple[Expr, Symbol, Expr, Optional[Symbol]]] = [
    (sqrt(-x - I*x**2), x, ZERO, None), (sqrt(-x*fn.exp(I*x)), x, ZERO, None),
    ((-x**2 - I*x**3)**Rational(3, 2), x, ZERO, None), (sqrt(-x + I*x**2), x, ONE, None),
    (sqrt(x)*fn.log(1 + sqrt(x)) - x, x, MINUS, None), (sqrt(x)*fn.log(1 + sqrt(x)) - x, x, ONE, None),
    (fn.cos(1/fn.log(x)) - 1, x, ZERO, None), (fn.cos(1/fn.log(x)) - 1, x, ZERO, LOGX),
    (x**(x + 1), x, ZERO, None), (x**(x + 1), x, ZERO, LOGX), (fn.exp((x + 1)*fn.log(x)), x, ZERO, None),
    (fn.exp((-h - 1)*fn.log(h)), h, ZERO, LOGX), (x**(-x - 1) - fn.log(1/x) - 1/x, x, ZERO, None),
    # LF3, LF7, LF10, LF15
    (mod(x + 2, Integer(2)), x, MINUS, None), (mod(x + 2, Integer(2)), x, ONE, None), (mod(1/x, Integer(2)), x, ONE, None),
    (fn.log(fn.ceiling(x + 1)), x, MINUS, None),
    (fn.floor(h + a), h, ONE, None), (fn.floor(h + a), h, MINUS, None), (fn.ceiling(h + a), h, ONE, None),
    (fn.frac(h + a), h, MINUS, None), (fn.frac(h + r), h, ONE, None), (fn.frac(-h), h, ONE, None),
    (fn.floor(fn.log(h - 1)), h, ONE, None), (fn.floor(fn.log(h - 1)), h, MINUS, None),
    (fn.floor(fn.exp(-1/h)), h, ONE, None), (fn.ceiling(fn.exp(-1/h)), h, ONE, None), (fn.floor(h**h), h, ONE, None),
    (fn.sign(fn.floor(h + Rational(1, 2))), h, ONE, None), (fn.sign(fn.floor(h)), h, MINUS, None),
    (fn.sign(fn.exp(r*x) - 1), x, ONE, None), (fn.sign(fn.exp(r*x) - 1), x, MINUS, None),
    # LG1: the log scale
    (fn.digamma(fn.log(1/x)), x, ONE, LOGX), (fn.loggamma(fn.log(1/x)), x, ONE, LOGX),
    (fn.trigamma(fn.log(1/x)), x, ONE, LOGX), (fn.harmonic(fn.log(1/x)), x, ONE, LOGX),
    (fn.li(1/x), x, ONE, LOGX), (fn.Ei(fn.log(1/x)), x, ONE, LOGX), (fn.Ei(2*fn.log(x) + 1), x, ONE, LOGX),
    (fn.digamma(I/x), x, ONE, None), (fn.digamma(3/x), x, ONE, LOGX),
    # the rays of erf and erfc
    (fn.erf((1 + I)/x), x, ONE, None), (fn.erf(-(1 + I)/x), x, ONE, None), (fn.erfc((1 + I)/x), x, ONE, None),
    (fn.erfc(-(2 + I)/x), x, ONE, None), (fn.erfc(1/x), x, ONE, None),
]


@pytest.mark.parametrize('i', range(len(LEADING)), ids=lambda i: str(LEADING[i]))
def test_leading_terms(i: int) -> None:
    e, v, cdir, logx = LEADING[i]
    given: list[Basic] = [e, Tuple(v), cdir]
    if logx is not None:
        given.append(logx)
    agree(lambda: call('leading', *given), lambda: e.as_leading_term(v, logx=logx, cdir=cdir), LEADING[i])


def test_moving_side() -> None:
    cases: list[Expr] = [
        fn.exp(-1/t), -fn.exp(-1/t), fn.floor(t + Rational(1, 2)), t**t - 1, fn.cos(t)**2 + fn.sin(t)**2 - 1,
        fn.cos(t) - 1, fn.cos(fn.atan2(ZERO, t - 1)/2), a*t, 1/t - 1/t**2]
    for d in cases:
        side = moving_side(d, t)
        assert str(call('moving_side', d, t)) == ('()' if side is None else str(side)), d


def test_direction_of_a_flat_function() -> None:
    assert str(call('dir', fn.exp(-1/x), x, ONE)) == str(fn.exp(-1/x).dir(x, ONE)) == 'nan'


# ---------------------------------------------------------------------------
# order terms

def test_order_contains() -> None:
    o = Order(x**-3, (x, oo))
    for e in (x**a, x**-4, x**-2):
        found = call('contains', o, e)
        assert (None if isinstance(found, Tuple) else bool(found)) is o.contains(e), e


def test_order_substitution() -> None:
    w = Symbol('w', positive=True)
    cases: list[tuple[Expr, Basic]] = [
        (O(1/x, (x, oo)), p*y), (1/x + O(1/x**2, (x, oo)), p*y), (O(x**2), fn.exp(-p*y)),
        (fn.atan(x).series(x, oo, 3), p*y), (O(x), y*z), (O(1/x**2, (x, oo)), x*y), (fn.atan(x).series(x, oo, 3), x/y),
        (O(1/x**2, (x, oo)), x*w), (O((x - 1)**2, (x, 1)), x*y), (O(x - 1, (x, 1)), ONE), (O(x**2), ZERO),
        (O(x), y*z + 1)]
    for e, new in cases:
        agree(lambda: call('subs', e, x, new), lambda: e.subs(x, new), (e, new))


# ---------------------------------------------------------------------------
# limits by these leading terms

LIMITS: list[tuple[Expr, Symbol, Expr, str]] = [
    (sqrt(-x - I*x**2)/sqrt(x), x, ZERO, '+'), ((fn.cos(1/fn.log(x)) - 1)*fn.log(x)**2, x, ZERO, '+'),
    (fn.cos(1/fn.log(x)) - 1, x, oo, '+'), ((x**(x + 1) - x)/(x**2*fn.log(x)), x, ZERO, '+'),
    ((fn.log(1 + fn.exp(sqrt(x))) - fn.log(2) - sqrt(x)/2)/x, x, ZERO, '+'),
    ((1/fn.Si(x**Rational(1, 3)) - 1/fn.Shi(x**Rational(1, 3)))/x**Rational(1, 3), x, ZERO, '+'),
    (mod(x, Integer(2)), x, Integer(2), '-')]


@pytest.mark.parametrize('i', range(len(LIMITS)), ids=lambda i: str(LIMITS[i][0]))
def test_limits(i: int) -> None:
    e, v, v0, dir = LIMITS[i]
    agree(lambda: call('limit', e, v, v0, Symbol(dir)), lambda: limit(e, v, v0, dir), LIMITS[i])


# ---------------------------------------------------------------------------
# derivatives (sympy/sympy#32058 SC8, SP5)

def test_derivative_with_respect_to_a_function_inside_a_sum() -> None:
    k, n = Symbol('k', integer=True), Symbol('n', integer=True)
    f = Function('f')
    two = f(2)
    nodes: list[Expr] = [
        Sum(f(k), (k, 1, 3)), Sum(x*f(k)**2, (k, 1, 3)), Product(f(k), (k, 1, 3)), Subs(f(x), x, 2),
        Sum(f(k), (k, 4, 6)), Sum(f(k), (k, 1, 0)), Sum(f(k), (k, 1, n)), Sum(k*f(2), (k, 1, n))]
    for node in nodes:
        agree(lambda: call('diff', node, two), lambda: node.diff(two), node)


def test_derivative_of_a_power_which_does_not_commute() -> None:
    n = Symbol('n', integer=True)
    A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
    u = A + x*B
    for power in (ONE, Integer(2), Integer(3), Integer(4), MINUS, n, Integer(65)):
        agree(lambda: call('diff', u**power, x), lambda: (u**power).diff(x), power)


# ---------------------------------------------------------------------------
# inside `with evaluate(False):` (known bugs, batch 31)

def test_core_algorithms_inside_the_block() -> None:
    with evaluate(False):
        e = (Integer(1) + 3)*S.Half + x*x + (x + 1)**2
        f = (x*x - 1)/(x - 1) + Integer(1)/(x + 1)

    def inside(op: str, *args: Basic) -> Expr:
        found = rc.logic_call('unevaluated', [Symbol('series'), Symbol(op), *args])
        assert isinstance(found, Expr)
        return found

    plus = Symbol('+')
    assert expand(inside('diff', e, x)) == expand(diff(e, x))
    assert str(inside('limit', f, x, ONE, plus)) == str(limit(f, x, 1))
    assert str(inside('limit', f, x, oo, plus)) == str(limit(f, x, oo))
    assert str(inside('series', f, x, ZERO, Integer(3), plus)) == str(f.series(x, 0, 3))
    assert str(inside('nseries', e, x, Integer(3))) == str(e.nseries(x, 0, 3))
