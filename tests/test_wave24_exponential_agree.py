"""The exponentials and tangents over an algebraic function field, the radicals
hidden in transcendental functions, the constant radicals and the cases of the
parameters (integration round 30, task E1 and the part of X1 in ``algebraic.py``)
in the Rust port against the Python, on the inputs of the regression tests
``integrals/risch/tests/test_round30_E1.py``, ``test_round30_X1.py`` and of the
changed cases of ``test_round29_A3.py``."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional

import pytest

from sympy_extras.core import Expr, I, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import diff
from sympy_extras.functions import (acoth, atan, atanh, cos, cosh, cot, exp, log, sin, sinh, sqrt, tan)
from sympy_extras.integrals.risch.algebraic import integrate_algebraic, parameter_cases
from sympy_extras.integrals.risch.algebraic_exponential import Stage, integrate_algebraic_exponential
from sympy_extras.integrals.risch.risch import risch_integrate, risch_integrate_separate

from .conftest import load

rc = load("sympy_extras_rs.core")
x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
NONE: Final[Symbol] = Symbol('NONE')

Integral = Optional[tuple[Expr, Expr]]


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        # (a ValueError with this message in the Rust)
        if type(error).__name__ == 'NonElementaryIntegralException' or str(error).startswith('NonElementaryIntegral'):
            return 'NonElementary'
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+)(_[a-z]+)?_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _form(name: str, *args: Basic) -> Callable[[], Basic]:
    return lambda: rc.logic_call('risch_forms', [Symbol(name), *args])


def _pair(found: Integral) -> Basic:
    return NONE if found is None else Tuple(*found)


def _id(value: object) -> str:
    return str(value)


#: the curve of genus one of the tangents
Y: Final[Expr] = sqrt(x**3 + 1)
T: Final[Expr] = tan(Y)

HIDDEN: Final[list[Expr]] = [
    # exponentials of rational multiples of atanh and acoth
    exp(atanh(x)), exp(atanh(x)/2), x*exp(atanh(x)/2), exp(atanh(x)/2)/x, exp(atanh(x)/3), exp(3*atanh(x)/2)/(1 + x),
    exp(1 + atanh(x)/2), x*exp(atanh(x**2)/2), x*exp(atanh(x**2)), exp(-atanh(x)), exp(acoth(x)), exp(acoth(x)/2),
    # tangents of half arc tangents
    tan(atan(x)/2), cot(atan(x)/2), tan(3*atan(x)/2), x*tan(atan(x**2)/2), exp(I*atan(x)),
]

TANGENTS: Final[list[Expr]] = [
    x**2*cot(Y)/Y, x**2*cot(Y)**2/Y, cot(Y), 1/T, x**2/(Y*(T + 1)), diff(x/(T + 1)**2, x) + x**2/(Y*(T + 1)),
    1/(T + 1), diff(log(T + x), x), diff(T/(T**2 - x), x), diff(log(T**2 + x) + T**2/(T + Y), x),
    x**2*T/(Y*(T + 1)*(1 + T**2)), x**2*cot(Y)/Y + T,
    # residues which are constant but not rational: refused
    x**2/(Y*(T**2 - 2)),
    # a special part only
    diff(x/(1 + T**2), x),
]

TANGENTS_AND_EXPONENTIALS: Final[list[Expr]] = [
    diff(T*exp(x), x), diff((T**2 + x)*exp(Y), x), diff((T**3*Y + x*T)*exp(x*Y), x), diff(T*sinh(x), x),
    diff(T*exp(x), x) + x**2*cot(Y)/Y, exp(x)*T, x**2*exp(Y)*T/Y, exp(x)*T**2, x**2*exp(Y)/Y + T,
    # refused: a sine, two tangents
    sin(x)*T, exp(x)*T*tan(sqrt(x)),
]

LOGARITHMS: Final[list[Expr]] = [
    diff(log(x)*exp(Y), x), diff((log(x)**2 + x*log(x + 1))*exp(Y), x), diff(log(x)*exp(sqrt(x)), x),
    diff(log(x)*sin(Y), x), diff(log(x)*sinh(Y), x), diff(log(x)*cos(Y) + log(x)*cosh(Y), x),
    diff(log(x)*exp(Y), x) + log(x), log(x)*exp(Y), log(x)*exp(sqrt(x)), diff(log(x)*exp(Y), x) + log(x)/Y,
    # refused: dependent logarithms, a logarithm in a denominator
    log(x)*log(x**2)*exp(Y), exp(Y)/log(x),
]

PARAMETERS: Final[list[Expr]] = [
    diff((x + a)*exp(a*Y), x), diff(Y*exp(a*x + Y)/(a + 1), x), x**2*exp(a*Y)/Y, diff(exp(a*sqrt(x + b)), x),
    exp(sqrt(x + a)), diff(a*Y*sinh(b*Y), x), exp(a*Y), diff(exp(a*Y), x) + exp(a)*x/Y,
    # refused: sines, logarithms and tangents with parameters
    x**2*sin(a*Y)/Y, log(x)*exp(a*Y), tan(a*Y),
]

NOT_HANDLED: Final[list[Expr]] = [1/(exp(Y) + 1), x*exp(x)]

EXPONENTIALS: Final[list[Expr]] = (HIDDEN + TANGENTS + TANGENTS_AND_EXPONENTIALS + LOGARITHMS + PARAMETERS
                                   + NOT_HANDLED)


@pytest.mark.parametrize('f', EXPONENTIALS, ids=_id)
def test_algebraic_exponential(f: Expr) -> None:
    _agree(_form('algebraic_exponential', f, x, Symbol('any')), lambda: _pair(integrate_algebraic_exponential(f, x)))


@pytest.mark.parametrize('f', [exp(atanh(x)/2), cot(Y), log(x)*exp(Y), exp(a*Y), exp(a*sqrt(x + sqrt(x)))], ids=_id)
@pytest.mark.parametrize('stage', ['first', 'last'])
def test_stages(f: Expr, stage: Stage) -> None:
    _agree(_form('algebraic_exponential', f, x, Symbol(stage)),
           lambda: _pair(integrate_algebraic_exponential(f, x, stage)))


@pytest.mark.parametrize('f', EXPONENTIALS, ids=_id)
def test_risch_integrate(f: Expr) -> None:
    _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))


# ---------------------------------------------------------------------------
# constant radicals and the isolated values of the parameters (algebraic.py)

C: Final[Expr] = 2**Rational(1, 3)

CONSTANT_RADICALS: Final[list[Expr]] = [
    C*x, C*sqrt(exp(x) + 1), (x + C)*sqrt(exp(x) + 1), (x + C)**2*sqrt(log(x)), C**2*x + C*sqrt(log(x))/x,
    C*exp(x)*sqrt(exp(x) + 1), 3**Rational(2, 5)*sqrt(log(x))/x,
    # with the radicals over the tower (radical_tower.py)
    diff(3*3**Rational(1, 3)*x*exp(x)**Rational(4, 3), x), diff((x + C)**2*sqrt(x + exp(x)), x),
    C*(x*tan(x))**Rational(2, 3), (x + C)*sqrt(x + exp(x)), C/(x + exp(x))**Rational(1, 3),
    # left to the tower: a denominator, two bases, an even index
    sqrt(log(x))/(x + C), (C + 3**Rational(1, 3))*sqrt(log(x)), 2**Rational(1, 4)*sqrt(log(x))/x,
]

MOEBIUS: Final[list[Expr]] = [
    sqrt(a*exp(x) + b), sqrt(a*x + b), sqrt(a*log(x) + b)/x, 1/sqrt(a*exp(x) + b), sqrt((a*x + 1)/(x + b)),
]


@pytest.mark.parametrize('f', CONSTANT_RADICALS + MOEBIUS, ids=_id)
def test_changes_of_variable(f: Expr) -> None:
    _agree(_form('algebraic', f, x), lambda: _pair(integrate_algebraic(f, x)))


@pytest.mark.parametrize('conds', ['piecewise', 'none'])
def test_parameter_cases(conds: str) -> None:
    root = sqrt(a*exp(x) + b)
    f, generic = root, 2*root + sqrt(b)*log((root - sqrt(b))/(root + sqrt(b)))
    for parts in ([a], [a*(b - 1)], [b], [a**2 + 1], [x]):
        text = _agree(_form('parameter_cases', f, x, generic, Tuple(*parts), Symbol(conds)),
                      lambda: parameter_cases(f, x, generic, parts, conds=conds))
        if conds == 'piecewise' and parts == [a]:
            assert 'Eq(a, 0)' in text


def test_separate_parts() -> None:
    # the parts left, not only the verdicts
    for f in (x**2*cot(Y)/Y + T, x**2*exp(Y)/Y + T, diff(log(x)*exp(Y), x) + log(x)/Y):
        found = integrate_algebraic_exponential(f, x)
        assert found is not None and found == risch_integrate_separate(f, x)
        _agree(_form('algebraic_exponential', f, x, Symbol('any')), lambda: _pair(found))
