"""The Rust port of the series machinery (``core/order.py``,
``core/series.py`` and the series methods of the core classes, ``exp``
and ``log``) against the Python modules: order terms, their arithmetic and
``contains``, leading terms, ``leadterm``, ``nseries`` and ``series``,
compared as strings; a part the Rust core does not have yet counts as
``'SKIP'``."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.order import Order, order
from sympy_extras.core import pi
from sympy_extras.core import I
from sympy_extras.functions import (acos, acosh, acot, acoth, acsc, acsch, asec, asech, asin, asinh, atan, atanh, cos,
    cosh, cot, coth, csc, csch, exp, log, sec, sech, sin, sinh, sqrt, tan, tanh)

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
xp = Symbol('xp', positive=True)


def call(op: str, *args: Basic) -> Basic:
    return rc.logic_call('series', [Symbol(op), *args])


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError:
        return 'SKIP'
    except Exception as e:   # the kind of error must agree
        return type(e).__name__


def agree(python: Callable[[], object], rust: Callable[[], object]) -> None:
    r = outcome(rust)
    if r == 'SKIP':
        return
    assert r == outcome(python)


EXPRESSIONS: list[Basic] = [
    x, x**2 + x, 1/x + 1, (1 + x)/x, 1/(1 + x), x*y + x**2*y, exp(x), exp(x)/x, log(1 + x), log(x), x*log(x),
    exp(x**2) - 1, (1 + x)**Rational(1, 2), sqrt(x + x**2), 1/(1 - x), x**x, exp(1/x), log(1 + x)/x, (exp(x) - 1)/x,
    (1 + x)**y, exp(x)*log(1 + x), 1/(x + x**2), (1 - exp(x))**2, sqrt(1 + x) - 1, log(2 + x), exp(2 + x),
    x**3*exp(x), log(1 + x)**2, exp(x)**2, 1/(1 + exp(x)), log(exp(x) + 1), (x + 2)**-2, x/(1 - x - x**2),
    exp(-x)*(1 + x), log((1 + x)/(1 - x)), y*exp(y*x), (1 + 2*x)**Rational(3, 2), 1/sqrt(1 - x), x**y,
    exp(x*y) - exp(x), log(x + x**2), x**2*log(x)**2, 1/log(1 + x), sqrt(xp + xp**3),
    # the trigonometric and hyperbolic functions
    sin(x), cos(x), tan(x), cot(x), sec(x), csc(x), sinh(x), cosh(x), tanh(x), coth(x), sech(x), csch(x),
    sin(x)/x, (1 - cos(x))/x**2, tan(x) - x, x/sin(x), sin(2*x + 1), cos(pi/2 + x), tan(pi/2 + x), cot(pi + x),
    sec(pi/2 + x), csc(pi + x), sin(1/x), cos(1/x), tan(1/x), sin(x)**2 + cos(x)**2, exp(sin(x)), log(cos(x)),
    sinh(x)/x, cosh(x) - 1, tanh(2*x), coth(x) - 1/x, sech(x**2), csch(x)*x, sin(x)*sinh(x), cos(x + y),
    tan(x)**2, sin(sin(x)), cos(x)**Rational(1, 2), 1/(1 - cos(x)), sinh(1/x), tanh(1/x),
    # the inverse functions: at zero, at the branch points, on the branch cuts from both sides
    asin(x), acos(x), atan(x), acot(x), asec(x), acsc(x), asinh(x), acosh(x), atanh(x), acoth(x), asech(x), acsch(x),
    asin(1 - x), asin(x - 1), acos(1 - x**2), acos(x - 1), atan(I + x), acot(I - x), asec(1 + x), acsc(-1 - x),
    asinh(I + x), acosh(1 + x), acosh(x - 1), atanh(1 - x), acoth(1 + x), asech(1 - x), asech(x - 1), acsch(I + x),
    asin(2 + I*x), asin(2 - I*x), acos(-2 + I*x), acos(-2 - I*x), atan(2*I + x), atan(2*I - x), acot(I/2 + x),
    asec(Rational(1, 2) + I*x), acsc(Rational(-1, 2) - I*x), asinh(2*I + x), asinh(-2*I - x), acosh(-2 + I*x),
    acosh(Rational(1, 2) - I*x), atanh(2 + I*x), atanh(-2 - I*x), acoth(Rational(1, 2) + I*x), asech(2 + I*x),
    acsch(I/2 + x), atan(1/x), acot(1/x), asin(x)/x, atan(x)**2, asinh(sin(x)), acos(cos(x) - x**3),
]


@pytest.mark.parametrize('i', range(len(EXPRESSIONS)))
def test_leading_terms(i: int) -> None:
    e = EXPRESSIONS[i]
    agree(lambda: e.as_leading_term(x), lambda: call('leading', e, Tuple(x)))
    agree(lambda: e.leadterm(x), lambda: tuple(call('leadterm', e, x).args))


@pytest.mark.parametrize('i', range(len(EXPRESSIONS)))
def test_nseries(i: int) -> None:
    e = EXPRESSIONS[i]
    for n in (0, 1, 3, 5):
        agree(lambda: e.nseries(x, 0, n), lambda: call('nseries', e, x, Integer(n)))


@pytest.mark.parametrize('i', range(len(EXPRESSIONS)))
def test_series(i: int) -> None:
    e = EXPRESSIONS[i]
    for x0, n, d in [(0, 4, '+'), (0, 3, '-'), (1, 3, '+'), (-2, 2, '+'), (0, 0, '+')]:
        agree(lambda: e.series(x, x0, n, d), lambda: call('series', e, x, Integer(x0), Integer(n), Symbol(d)))


ORDERS: list[tuple[Basic, tuple[tuple[Basic, Basic], ...]]] = [
    (x, ()), (x**2 + x, ()), (1 + x, ()), (x*y + x**2, ()), (x*(x + y), ((x, 0), (y, 0))), (Integer(3), ()),
    (2*x**3, ()), (x**2 + 1/x, ((x, 0),)), (x**2 + x, ((x, oo),)), (exp(x) - 1, ()), (x*log(x) + x, ()),
    (log(x)**2 + x, ()), (1/x + x**3, ((x, oo),)), (x - 1, ((x, 1),)), (y*x, ((x, 0),)), (x**Rational(1, 2) + x, ()),
    (sqrt(x)*x, ()), (x**y, ((x, 0),)), (exp(x), ((x, oo),)),
]


@pytest.mark.parametrize('i', range(len(ORDERS)))
def test_order(i: int) -> None:
    e, limits = ORDERS[i]
    agree(lambda: order(e, *[Tuple(s, p) for s, p in limits]),
          lambda: call('order', e, Tuple(*[Tuple(s, Integer(p) if isinstance(p, int) else p) for s, p in limits])))


CONTAINS: list[tuple[Basic, Basic]] = [
    (order(x), x**2), (order(x**2), x), (order(x), y), (order(x), Integer(1)), (order(1, x), x), (order(x), order(x**2)),
    (order(x**2), order(x)), (order(x*log(x)), x), (order(x), x*log(x)), (order(x**2, Tuple(x, oo)), x),
    (order(x), order(x, Tuple(x, oo))), (order(x*y), x**2*y), (order(x + x**2), x**3), (order(1/x), Integer(5)),
    (order(x**Rational(3, 2)), x**2), (order(log(x)), Integer(1)), (order(x), exp(x) - 1),
]


@pytest.mark.parametrize('i', range(len(CONTAINS)))
def test_contains(i: int) -> None:
    o, e = CONTAINS[i]
    agree(lambda: {True: 'True', False: 'False', None: '()'}[o.contains(e)], lambda: call('contains', o, e))


def test_order_arithmetic_and_parts() -> None:
    terms = [[x, order(x**2)], [x**2, order(x)], [Integer(1), order(1, x)], [Integer(3), order(x)],
             [x, x**3, order(x**2)], [order(x), order(x**2)], [order(x), order(y)], [exp(x), order(x)],
             [x**2, order(x**2, Tuple(x, oo))]]
    for t in terms:
        agree(lambda: sum(t, Integer(0)), lambda: call('add', Tuple(*t)))
    for f in [[x, order(x)], [order(x), order(x)], [order(x), order(y)], [Integer(2), order(x)], [1/x, order(x**3)],
              [order(x), order(x, Tuple(x, oo))]]:
        agree(lambda: f[0]*f[1], lambda: call('mul', Tuple(*f)))
    for b, e in [(order(x), Integer(2)), (order(x), Integer(-1)), (order(x), Rational(1, 2)), (order(x), y),
                 (order(x), Integer(0))]:
        agree(lambda: b**e, lambda: call('pow', b, e))
    for s in [x + x**2 + order(x**3), order(x**2), Integer(1) + order(1, x), x + order(x*log(x)),
              x + order(x**2*log(x)**2), x + y, order(x**Rational(5, 2))]:
        agree(lambda: s.getn() if s.getn() is not None else '()', lambda: call('getn', s))
    for s in [x + 1 + 1/x**5, 1 + x, x + x**2, x*y + x**2 + y**2, x + log(x)]:
        agree(lambda: s.extract_leading_order([x]), lambda: tuple(tuple(p.args) for p in call('extract', s, Tuple(x)).args))
    for o, old, new in [(order(x), x, y), (order(x**2), x, 2*x), (order(x), x, x - 1), (order(x), x, x**2),
                        (order(x*y), y, Integer(1)), (order(x, Tuple(x, oo)), x, 1/x), (order(x), x, x + 1)]:
        agree(lambda: o.subs(old, new), lambda: call('subs', o, old, new))
    assert str(call('order', x**2 + x, Tuple())) == str(Order(x))


def test_dir() -> None:
    from sympy_extras.core import I
    for e, cdir in [(x, Integer(1)), (x**2, Integer(-1)), (-x + x**2, Integer(1)), (I*x, Integer(1)),
                    (x**3 - x, I)]:
        agree(lambda: e.dir(x, cdir), lambda: call('dir', e, x, cdir))


LSERIES: list[Basic] = [cos(x), exp(x), sin(x)/x, 1/(1 - x), x + x**3, exp(x)*sin(x), log(1 + x), sqrt(1 + x),
                        Integer(3), x, x**2 + 1, atan(x), 1/x + 1, (1 + x)**I]


@pytest.mark.parametrize('i', range(len(LSERIES)))
def test_lseries(i: int) -> None:
    from itertools import islice
    e = LSERIES[i]
    for x0, d in [(0, '+'), (1, '+'), (0, '-')]:
        agree(lambda: tuple(islice(e.lseries(x, x0, d), 5)),
              lambda: tuple(call('lseries', e, x, Integer(x0), Symbol(d), Integer(5)).args))


# the Python work merged from integration22: an exponent with a symbol of
# unknown sign (UnknownSignError: the expression itself, the incomparable
# orders, the order reached), and Stirling's series of products of gamma
# functions at infinity
from sympy_extras.functions import binomial, factorial, gamma  # noqa: E402

_w, _b = Symbol('w'), Symbol('b')
_bp = Symbol('bp', positive=True)
_np = Symbol('np')

SYMBOLIC_EXPONENTS: list[Basic] = [
    exp(_w**_b), _w**_b*exp(_w), 1/(1 - _w**_bp), exp(_w)/_w**_bp, exp(_w**_bp), _w**_b + _w,
]


@pytest.mark.parametrize('i', range(len(SYMBOLIC_EXPONENTS)))
def test_series_symbolic_exponents(i: int) -> None:
    e = SYMBOLIC_EXPONENTS[i]
    for n in (1, 3):
        agree(lambda: e.series(_w, 0, n, '+'), lambda: call('series', e, _w, Integer(0), Integer(n), Symbol('+')))


STIRLING: list[Basic] = [
    binomial(2*_np, _np)/4**_np, gamma(_np), gamma(_np + 1)/(_np*gamma(_np - 1)), factorial(_np),
    gamma(_np + 1)/gamma(_np), gamma(2*_np)/gamma(_np)**2, gamma(_np + Rational(1, 2))/gamma(_np),
    sqrt(_np)*binomial(2*_np, _np)/4**_np, gamma(_np)/3**_np, factorial(2*_np)/(factorial(_np)**2*4**_np),
]


@pytest.mark.parametrize('i', range(len(STIRLING)))
def test_stirling_series(i: int) -> None:
    e = STIRLING[i]
    for n in (1, 2, 3):
        agree(lambda: e.series(_np, oo, n), lambda: call('series', e, _np, oo, Integer(n), Symbol('+')))


def test_airy_series() -> None:
    """The series of airyai and airybi from the closed forms of their
    Taylor terms (they raised not ported: the classes were taken for ones
    with a series of their own)."""
    from sympy_extras.functions import airyai, airybi
    for e in [airyai(x), airybi(x), airyai(2*x), airybi(x**2), airyai(x)*airybi(x), airyai(x + x**2)]:
        for n in (1, 3, 6):
            agree(lambda: e.series(x, 0, n, '+'), lambda: call('series', e, x, Integer(0), Integer(n), Symbol('+')))


def test_unsupported_orders() -> None:
    """The orders SymPy does not support raise its NotImplementedError in
    the Rust port too, not a not-ported one (which the agree tests skip)."""
    cases: list[tuple[Callable[[], object], Callable[[], object]]] = [
        (lambda: order(x*y, (x, 0), (y, oo)), lambda: call('order', x*y, Tuple(Tuple(x, Integer(0)), Tuple(y, oo)))),
        (lambda: order(x)*order(x, (x, oo)), lambda: call('mul', Tuple(order(x), order(x, (x, oo))))),
    ]
    for python, rust in cases:
        with pytest.raises(NotImplementedError) as expected:
            python()
        with pytest.raises(NotImplementedError) as got:
            rust()
        assert 'not ported' not in str(got.value), got.value
        assert str(expected.value) in str(got.value), (expected.value, got.value)


@pytest.mark.parametrize('direction', ['+', '-'])
def test_exponential_of_a_logarithmic_argument(direction: str) -> None:
    # the terms in 1/log(x) were taken for a Taylor series (29318f05)
    for e in (exp(1/log(x)), x*exp(1/log(x)), exp(x + 1/log(x)), exp(x*log(x) + 1/log(x)), atan(x*log(x)),
              exp(3 + 1/log(x) + x/log(x))):
        got = outcome(lambda: call('series', e, x, Integer(0), Integer(3), Symbol(direction)))
        assert got == outcome(lambda: e.series(x, 0, 3, dir=direction)), e


def test_first_solution_under_a_condition_on_the_parameters() -> None:
    # the images under Ne(k, 0) were no first solution (ffc94da9)
    from sympy_extras.core.order import _solve_for
    k, d = Symbol('k'), Symbol('d')
    assert call('solve_for', k - exp(-d), d) == -log(k)
    for e in (k - exp(-d), k - 2*exp(3*d), d*exp(d) - k, k*d - 1, d**2 - k):
        assert outcome(lambda: call('solve_for', e, d)) == outcome(lambda: _solve_for(e, d)), e
