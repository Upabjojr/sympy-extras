"""The limits round in the Rust port where its areas meet: the leading terms
of the special functions on the scale of ``logx`` (sympy/sympy#32055 LG1),
the limits through the tractable forms, the cuts whose side a parameter
decides, and the algorithms inside ``evaluate(False)`` (known bugs, batch
31)."""
from __future__ import annotations

from typing import Any, Callable, Optional

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, evaluate, oo
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import (Abs, Ei, acos, asin, atan, besseli, ceiling, digamma, erf, erfc, erfi, exp, floor,
    gamma, harmonic, li, log, loggamma, polygamma, sin, sqrt, uppergamma, zeta)
from sympy_extras.functions.special.error_functions import eis, erfs
from sympy_extras.functions.special.struve import struveh, struvel

from .conftest import load

rc = load("sympy_extras_rs.core")
x, h = Symbol('x'), Symbol('h')
t = Symbol('t', real=True)
logx = Dummy('logx')


def _text(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def _leading(e: Expr, v: Symbol, lx: Optional[Expr] = None, cdir: int = 0) -> Any:
    args: list[Any] = [Symbol('leading'), e, Tuple(v), Integer(cdir)]
    return rc.logic_call('series', args + ([] if lx is None else [lx]))


def _limit(e: Expr, v: Symbol, at: Expr, dir: str = '+') -> Any:
    return rc.logic_call('series', [Symbol('limit'), e, v, at, Symbol(dir)])


@pytest.mark.parametrize('f', [digamma, harmonic, loggamma, eis, Ei, erfs, log, lambda e: polygamma(1, e),
                               lambda e: li(exp(e))])
def test_leading_terms_on_the_log_scale(f: Callable[[Expr], Expr]) -> None:
    e = f(log(1/h))
    assert _leading(e, h, logx) == e.as_leading_term(h, logx=logx), e
    assert _text(lambda: _leading(e, h)) == _text(lambda: e.as_leading_term(h)), e


def test_leading_terms_of_the_helpers() -> None:
    for e in (erfs(1/x), erfs((1 + I)/x), eis(1/x), li(1/x), erfs(1/x)**2, erfs(-1/x)):
        for cdir in (0, 1):
            assert _text(lambda: _leading(e, x, None, cdir)) == _text(lambda: e.as_leading_term(x, cdir=Integer(cdir))), e


#: (expression, point, side)
LIMITS: list[tuple[Expr, Expr, str]] = [
    (erf((1 + I)*x), oo, '-'), (gamma(I*x), oo, '-'), (log(ceiling(x)), Integer(1), '-'), (log(floor(x)), Integer(2), '-'),
    (Abs(erf((1 + I)*x) - 1), oo, '-'), (li(x)*log(x)/x, oo, '-'), (log(x)*(li(x)*log(x)/x - 1), oo, '-'),
    (digamma(log(x))/log(log(x)), oo, '-'), (harmonic(log(x)) - log(log(x)), oo, '-'),
    (erfc(sqrt(-1/x)) + 1/x, Integer(0), '+'), (uppergamma(Rational(1, 3), x)*exp(x), oo, '-'),
    (struveh(1, x), oo, '-'), (struvel(0, x)*exp(-x)*sqrt(x), oo, '-'), (besseli(0, x)*exp(-x)*sqrt(x), oo, '-'),
    (zeta(x, 2)*2**x, oo, '-'), (erfi(x)*exp(-x**2)*x, oo, '-'), (loggamma(x)/(x*log(x)), oo, '-'),
    (exp(x)*erfc(sqrt(x)), oo, '-'), (atan(1/x), Integer(0), '-'), (floor(1/x)*x, Integer(0), '+'),
    (asin(2 + I*x*t), Integer(0), '+'), (acos(-2 + I*x*t), Integer(0), '+'), (log(-1 + I*x*t), Integer(0), '+')]


@pytest.mark.parametrize('case', range(len(LIMITS)), ids=[str(e) for e, _, _ in LIMITS])
def test_limits(case: int) -> None:
    e, at, side = LIMITS[case]
    assert _text(lambda: _limit(e, x, at, side)) == _text(lambda: limit(e, x, at, side))


def test_limits_inside_evaluate_false() -> None:
    # (the algorithms evaluate, whatever the block around the call says)
    for e, at in ((sin(x)/x, Integer(0)), ((1 + 1/x)**x, oo), (x*(sqrt(x**2 + 1) - x), oo), (gamma(x)*x, Integer(0))):
        found = rc.logic_call('unevaluated', [Symbol('series'), Symbol('limit'), e, x, at, Symbol('+')])
        with evaluate(False):
            expected = limit(e, x, at)
        assert found == expected == limit(e, x, at), e
