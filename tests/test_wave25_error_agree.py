"""The answers in error functions, logarithmic integrals and dilogarithms of the
integration round of 2026-12-30 (tasks S1, S2 and S3) in the Rust port against
the Python, on the inputs of its regression tests
(``integrals/risch/tests/test_round31_S1.py``, ``_S2.py`` and ``_S3.py``): the
antiderivatives, the verdicts and the reasons."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence

import pytest

from sympy_extras.core import E, I, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import false, true
from sympy_extras.functions import (acot, acoth, atan, atanh, cos, cosh, erf, erfc, erfi, exp, log, sin, sinh, tan)
from sympy_extras.integrals.risch.error_functions import _square_completions, erf_integral
from sympy_extras.integrals.risch.logarithmic_integrals import li_integrate
from sympy_extras.integrals.risch.polylogarithms import dilog_integrate
from sympy_extras.integrals.risch.tower import RationalFunction

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
a, b, p = (Symbol(name, positive=True) for name in 'a b p'.split())
c = Symbol('c')
sigma, mu = Symbol('sigma', positive=True), Symbol('mu', real=True)
NONE = Symbol('NONE')


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _decision(antiderivative: Optional[Expr], verdict: Basic, reason: str) -> Tuple:
    return Tuple(NONE if antiderivative is None else antiderivative, verdict, Symbol(reason))


def _truth(value: Optional[bool]) -> Basic:
    return NONE if value is None else true if value else false


def _python(name: str, f: Expr) -> Tuple:
    if name == 'erf_integral':
        error = erf_integral(f, x)
        return _decision(error.antiderivative, _truth(error.verdict), error.reason)
    if name == 'li_integrate':
        logarithmic = li_integrate(f, x)
        return _decision(logarithmic.antiderivative, Symbol(logarithmic.verdict), logarithmic.reason)
    dilogarithm = dilog_integrate(f, x)
    return _decision(dilogarithm.antiderivative, _truth(dilogarithm.expressible), dilogarithm.reason)


def _agree(name: str, f: Expr) -> Tuple:
    """Python's decision, which the Rust one equals."""
    expected = _python(name, f)
    assert _text(lambda: rc.logic_call('risch_forms', [Symbol(name), f, x])) == _text(lambda: expected)
    return expected


def _check(name: str, f: Expr, verdict: Basic) -> None:
    assert _agree(name, f).args[1] == verdict


ERF_FOUND: Final[Sequence[Expr]] = (
    exp(-x**2), x**2*exp(-x**2), exp(-x**2 + x), exp(-x**2)/x**2, (x**2 + 1)*exp(-x**2 + x), exp(-1/x**2)/x**2,
    (x**2 - 1)*exp(-(x**2 + 1)**2/x**2)/x**2, exp(-pi*x**2), exp(-x**2 + sqrt(2)*x), x**3*exp(-x**4),
    (2*x**2 + 1)*exp(-x**2)/x**2, exp(x**2), (1 + 1/x**2)*exp(x**2), sinh(x**2), sin(x**2), cos(x**2),
    x**2*sin(x**2), sin(x**2)*cos(x**2), sin(x**2)**2, cos(x**2 + x), exp(-x**2)*sin(x), exp(-x**2)*cos(x)**2,
    exp(x**2 + I*x), pi,
    # error functions in the integrand
    exp(-x**2)*erf(x), erf(x)**2, x*erf(x), erfc(x), exp(x**2)*erfi(x), x*exp(-x**2)*erf(x),
    exp(-x**2)*erf(x)/(erf(x) + 1), exp(x - exp(2*x))*erf(exp(x)), erf(2*x + 1), exp(pi*x)*erf(x),
    pi*exp(-x**2)*erf(x),
    # parameters
    exp(-a*x**2), x*exp(-a*x**2 + b*x), exp(-y*x**2),
    # exponents with a logarithm or an exponential
    exp(-log(x)**2)/x, log(x)*exp(-log(x)**2)/x, (exp(x) + 1)*exp(-(x + exp(x))**2), exp(-log(x)**2),
    x**3*exp(-log(x)**2), exp(-log(x)**2)/x**2, exp(-log(x)**2)*log(x), exp(-log(x + 1)**2),
    exp(-(log(x) - mu)**2/(2*sigma**2))/x, exp(-(log(x) - mu)**2/(2*sigma**2)),
    # radicals of a linear function
    exp(-x)/sqrt(x), sqrt(x)*exp(-x), exp(-2*x - 1)/sqrt(2*x + 1), cos(x)/sqrt(x), x**Rational(3, 2)*exp(-x),
    exp(-sqrt(x)))

ERF_NONE: Final[Sequence[Expr]] = (
    exp(-x**2)/x, exp(-x**2)*log(x), exp(-x**2)/(exp(x) + 1), x**2*exp(-x**2)*log(x), exp(x)*exp(-x**2)/x**2,
    x*exp(-x**2)/(x**2 + 1), exp(-x**2)*atan(x), exp(-x**2)*tan(x), exp(-x**3), exp(x)/x, 1/log(x), erf(x)/x,
    erf(x)/x**2, erf(x)**3, exp(-2*x**2)*erf(x), exp(-x**2)*erf(x)/x, exp(-y*x**2)/x, exp(-x)/x**Rational(1, 3),
    # undecided before round 32
    exp(-log(x)**2)/(x + 1), exp(-x**2)*erf(x)/(exp(x) + 1), log(2)*erf(x)/x)

ERF_UNDECIDED: Final[Sequence[Expr]] = (
    exp(-log(x)**2)*log(x + 1), exp(-x**2)*erf(x)/(exp(-x**2) + 1), exp(-x)/(sqrt(x)*sqrt(x + 1)))


@pytest.mark.parametrize('f', ERF_FOUND, ids=str)
def test_error_functions_found(f: Expr) -> None:
    _check('erf_integral', f, true)


@pytest.mark.parametrize('f', ERF_NONE, ids=str)
def test_error_functions_refused(f: Expr) -> None:
    _check('erf_integral', f, false)


@pytest.mark.parametrize('f', ERF_UNDECIDED, ids=str)
def test_error_functions_undecided(f: Expr) -> None:
    _check('erf_integral', f, NONE)


@pytest.mark.parametrize('B', [-x**2 + x, -(x**2 + 1)**2/x**2, -x**3, -x**2 + 1/x], ids=str)
def test_square_completions(B: Expr) -> None:
    def python() -> Tuple:
        found, complete = _square_completions(RationalFunction.from_expr(B), [x])
        return Tuple(Tuple(*[Tuple(*[e.as_expr() for e in square]) for square in found]), _truth(complete))

    assert _text(lambda: rc.logic_call('risch_forms', [Symbol('square_completions'), B, Tuple(x)])) == _text(python)


LI_FOUND: Final[Sequence[Expr]] = (
    exp(x)/x, exp(x)/x**2, exp(2*x)/(x + 1), exp(x)*log(x), exp(exp(x)), exp(x)/(x*(x + 1)),
    x*exp(x**2)/(x**2 + 2), exp(x**2 + x)/(2*x + 1), 2**x/x,
    # a zero at infinity
    exp(1/x), exp(x/(x + 1))/(x + 1),
    1/log(x), x/log(x), 1/log(x)**2, 1/log(x + 1), 1/(log(x) + 1), log(log(x)), x**2/log(x)**3, 1/log(x**2),
    1/(log(x)**2 - 2), 1/(log(x)**2 + 1),
    # mixed towers
    (x + 1)*exp(x)/(x + log(x)), exp(-x)*(1 - x)/(log(x) - x), 1/log(x) + exp(x)/x**3,
    exp(x)*exp(exp(x))/(exp(x) + 1),
    # real forms and complex arguments
    sin(x)/x, cos(x)/x, sinh(x)/x, cosh(x)/x, sin(x)/x**2, cos(x)**3/x, sin(x)**2/x, log(x)*sin(2*x),
    exp(x)/(x**2 + 1), exp(x)/(x**3 + x + 1),
    # a parameter, with the case of its special value (since round 32)
    exp(c*x)/x)

LI_NONE: Final[Sequence[Expr]] = (
    exp(x)/log(x), exp(x)/(x*log(x)), log(x)/(x + 1), log(x)/log(x + 1), exp(x**2), 1/log(log(x)), tan(x)/x,
    exp(x)/(x*exp(x) + 1))

LI_UNDECIDED: Final[Sequence[Expr]] = (x**x/log(x), exp(c*x)/log(x), exp(x)*atan(x))


@pytest.mark.parametrize('f', LI_FOUND, ids=str)
def test_logarithmic_integrals_found(f: Expr) -> None:
    _check('li_integrate', f, Symbol('found'))


@pytest.mark.parametrize('f', LI_NONE, ids=str)
def test_logarithmic_integrals_refused(f: Expr) -> None:
    _check('li_integrate', f, Symbol('none'))


@pytest.mark.parametrize('f', LI_UNDECIDED, ids=str)
def test_logarithmic_integrals_undecided(f: Expr) -> None:
    _check('li_integrate', f, Symbol('undecided'))


DILOG_FOUND: Final[Sequence[Expr]] = (
    log(x)/(1 - x), log(1 + x)/x, log(x**2 + 1)/x, log(x)/(x**2 - 1), atan(x)/x, log(x)**2/x,
    log(x)**2/(x - 1)**2, (log(x)**2*log(1 - x)/(x + 1) + x*log(1 - x)**3).diff(x) + log(x)/(x + 2),
    (atan(x)*log(x)**2 + x*atan(x)**3).diff(x) + atan(x)/x, atanh(x)/x, acoth(x)/x, acot(x)/x,
    atan(2*x + 1)/(x + 1), log(x)/(x**2 + 1), 2*x*log(x**2 + 2)/(x**2 + 1), log(x)/(x**2 + x + 1),
    log(x**2 - 2)/(x - 1), log(x)/((x - 1)*(x - 2)*(x - 3)), log(x**2 + x + 1)/x, log(x)/(x**5 - x - 1),
    log(1 - c*x)/x, log(x)/(x - c), log(x)/(x - p), pi*log(1 + x)/x, log(2)*log(x)/(1 - x), log(1 + sqrt(2)*x)/x)

DILOG_NONE: Final[Sequence[Expr]] = (
    log(1 - x)**2/x, log(x)*log(1 - x)/x, log(x)*log(1 - x)/(x*(1 - x)), log(x)**2*log(1 - x)/x, atan(x)**2/x,
    log(x)*atan(x)/x, log(x)*(log(1 - x) + log(1 + x))/x)

DILOG_UNDECIDED: Final[Sequence[Expr]] = (
    log(x)*log(1 - c*x)/x, sqrt(2)*log(x)*log(1 - x)/x, log(x)*log(1 - sqrt(3)*x)/x, exp(x)*log(x), log(log(x))/x,
    log(x)/log(x + 1), 1/(x + 1), log(x + I)/x, log(x)*log(2*x)/x, E*x)


@pytest.mark.parametrize('f', DILOG_FOUND, ids=str)
def test_dilogarithms_found(f: Expr) -> None:
    _check('dilog_integrate', f, true)


@pytest.mark.parametrize('f', DILOG_NONE, ids=str)
def test_dilogarithms_refused(f: Expr) -> None:
    _check('dilog_integrate', f, false)


@pytest.mark.parametrize('f', DILOG_UNDECIDED, ids=str)
def test_dilogarithms_undecided(f: Expr) -> None:
    _check('dilog_integrate', f, NONE)
