"""Integration round 32, tasks CR1 and CR2, in the Rust port against the
Python, on the inputs of the Python regression tests
(``integrals/tests/test_round32_CR1.py`` and ``test_round32_CR2.py``) and
more: products of oscillatory factors, poles which change half plane with the
parameters, logarithms over ``(0, oo)`` with an integer power
(:mod:`sympy_extras.integrals.residues`) and Cauchy principal values
(:mod:`sympy_extras.integrals.principalvalues`)."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence

import pytest

from sympy_extras.assumptions.facts import element
from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.relational import gt, lt
from sympy_extras.functions import cos, cosh, exp, log, sin, tanh
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.principalvalues import (cauchy_principal_value, fourier_principal_value,
                                                    rational_principal_value, subtracted_principal_value,
                                                    symmetric_principal_value)
from sympy_extras.integrals.residues import crossing_poles_integral, oscillatory_integral, residue_integral
from sympy_extras.sets import Reals

from .conftest import load

rc = load("sympy_extras_rs.core")
x = Symbol('x')
a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
p, q = Symbol('p', positive=True), Symbol('q', positive=True)
r = Symbol('r', real=True)
NONE = Symbol('NONE')
Z, ONE = Integer(0), Integer(1)

Case = tuple[Expr, Expr, Expr, list[Boolean]]
Method = Callable[[Expr, Symbol, Expr, Expr, list[Boolean]], Optional[ConditionalValue]]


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


def _call(name: str, case: Case) -> Basic:
    f, lower, upper, facts = case
    found = rc.logic_call('residues', [Symbol(name), f, x, lower, upper, Tuple(*facts), Symbol('full')])
    assert isinstance(found, Basic)
    return found


def _value(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


def _agree(name: str, method: Method, case: Case) -> None:
    f, lower, upper, facts = case
    assert _text(lambda: _call(name, case)) == _text(lambda: _value(method(f, x, lower, upper, facts)))


# ---------------------------------------------------------------------------
# Products of oscillatory factors

OSCILLATORY: Final[list[Case]] = [
    (sin(x)**2/x**2, Z, oo, []),
    (sin(x)**3/x**3, Z, oo, []),
    (sin(x)*cos(x)/x, Z, oo, []),
    (sin(x)**2/x**2, -oo, oo, []),
    (sin(x)/(x - pi), -oo, oo, []),
    ((exp(I*x) - 1)/x, -oo, oo, []),
    (cos(a*x)/(x**2 + 1), -oo, oo, []),
    (x*sin(a*x)/(x**2 + 1), -oo, oo, []),
    (sin(x)*cos(a*x)/x, Z, oo, []),
    (sin(p*x)*sin(q*x)/x**2, Z, oo, []),
    (cos(r*x)/(x**2 + 4), Z, oo, []),
    (cos(a*x)/(x**2 + b**2), Z, oo, [gt(a, 0), gt(b, 0)]),
    # refused: divergent or out of reach
    (cos(x)/x, Z, oo, []),
    (exp(I*x)*sin(x)/x, -oo, oo, []),
    (sin(x + 1)/x, -oo, oo, []),
    (sin(I*x)/x, Z, oo, []),
    (exp(I*x)/(x**2 + 1), Z, oo, []),
    (1/(x**2 + 1), -oo, oo, []),
    (sin(x)/x, Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(OSCILLATORY)))
def test_oscillatory_integrals(case: int) -> None:
    _agree('oscillatory_integral', oscillatory_integral, OSCILLATORY[case])


# ---------------------------------------------------------------------------
# Poles which change half plane, logarithms, and the entry point

_QUARTIC = x**4 + 2*x**2*cos(2*a) + 1

RESIDUE: Final[list[Case]] = [
    (exp(-I*x)*sin(x)/(x**2 + 1), -oo, oo, []),
    (exp(-2*I*x)*sin(x)/(x**2 + 1), -oo, oo, []),
    ((1 - cos(x))/x**2, Z, oo, []),
    (1/x**2 - cos(x)/x**2, Z, oo, []),
    (sin(x)**2*cos(x)/x**2, Z, oo, []),
    (x*exp(I*x)/(x**2 + 1)**2, -oo, oo, []),
    ((x - sin(x))/x**3, Z, oo, []),
    (sin(a*x)/x, Z, oo, []),
    (x**2/_QUARTIC, Z, oo, []),
    ((x**2 + 1)/_QUARTIC, Z, oo, []),
    ((x**2 + 1)/_QUARTIC, -oo, oo, []),
    (-2*x*sin(a)/((x**2 - 2*x*sin(a) + 1)*(x**2 + 2*x*sin(a) + 1)), -oo, oo, []),
    (1/(x**2 + a**2), -oo, oo, []),
    (1/(x**2 - 2*x*cos(a) + 1), -oo, oo, []),
    (1/(x**2 + 2*x*cosh(a) + 1), -oo, oo, []),
    (log(x)/(x**2 - b*x + 1), Z, oo, [gt(b, -2), lt(b, 2)]),
    (log(x)/(x**2 - b*x + 1), Z, oo, [gt(b, -3), lt(b, 2)]),
    (log(x)/(x**2 - b*x + 1), Z, oo, [gt(b, -2), lt(b, 3)]),
    (log(x)**2/(x**2 + x + 1), Z, oo, []),
    (x*log(x)/(x**3 + 1), Z, oo, []),
    (log(x)/((x + 1)*(x + 2)), Z, oo, []),
    (log(x)**3/(x**2 + 1), Z, oo, []),
    (log(x)**2/(x**2 + 1), Z, oo, []),
    (log(x)**2/(x**2 - b*x + 1), Z, oo, [gt(b, -2), lt(b, 2)]),
    (1/(x**2 - b*x + 1), Z, oo, [gt(b, -2), lt(b, 3)]),
    (1/(x**2 - b*x + 1), Z, oo, [gt(b, -2), lt(b, 2)]),
]


@pytest.mark.parametrize('case', range(len(RESIDUE)))
def test_residue_integrals(case: int) -> None:
    _agree('residue_integral', residue_integral, RESIDUE[case])


CROSSING: Final[list[Case]] = [
    (x**2/_QUARTIC, Z, oo, []),
    (1/(x**2 + a**2), -oo, oo, []),
    (1/(x**2 + a**2), Z, oo, []),
    (1/((x**2 + a**2)*(x**2 + b**2)), -oo, oo, []),
    (1/(x**2 + p**2), -oo, oo, []),
    (1/(x**2 + 2*a*x + 2), -oo, oo, []),
    (1/(x**2 - 2*b*x + 1), -oo, oo, [gt(b, 0), lt(b, 2)]),
    (1/(x**2 + x + a**2), Z, oo, []),
    (x/(x**2 + a**2), -oo, oo, []),
]


@pytest.mark.parametrize('case', range(len(CROSSING)))
def test_crossing_poles(case: int) -> None:
    _agree('crossing_poles_integral', crossing_poles_integral, CROSSING[case])


# ---------------------------------------------------------------------------
# Principal values

RATIONAL: Final[list[Case]] = [
    (1/x, -oo, oo, []),
    (1/((x - 2)*(x - 1)), Z, Integer(3), []),
    (1/x, Integer(-1), ONE, []),
    (1/(x - a), a - 1, a + 1, []),
    (x/(x**2 + 1), -oo, oo, []),
    (5*x**3/(x**4 + x**3 + x**2 + x + 1), -oo, oo, []),
    (1/(x - 2), Z, Integer(8), []),
    (1/x**2, Integer(-1), ONE, []),
    ((x + 1)/x**3, Integer(-1), Integer(2), []),
    (1/x**2, -oo, oo, []),
    (1/x**3, Integer(-1), Integer(2), []),
    ((x**2 + 1)/x**3, Integer(-1), Integer(2), []),
    (1/x**3, -oo, oo, []),
    (1/x, Z, ONE, []),
    (1/(x - 1), Z, ONE, []),
    (1/(x + 1), Z, oo, []),
    (1/(x - I), -oo, oo, []),
    (1/x, -1 - I, 1 + I, []),
    (1/(x*(x - 3)), -1 - I, 1 + I, []),
    (1/(x**2 - 1), Z, oo, []),
    (1/(x**3 - 1), Z, oo, []),
    (1/(x**3 + 1), -oo, Z, []),
    (x/(x**4 - 16), ONE, oo, []),
    (1/(x**2 - b**2), -oo, oo, [element(b, Reals)]),
    (1/(x**2 - b**2), -oo, oo, [gt(b, 0)]),
    (1/(x**2 - b**2), -oo, oo, []),
    (1/(x - a), Z, ONE, [gt(a, 0), lt(a, 1)]),
    (1/(x - a), Z, ONE, [gt(a, 0)]),
    (x**3/((x**2 - b**2)*(x**2 + c**2)), -oo, oo, [gt(b, 0), gt(c, 0)]),
    ((x**3 + 1)/((x - b)*(x**2 + c**2)), -oo, oo, [gt(b, 0), gt(c, 0)]),
    ((x**3 + 1)/((x - b)*(x**2 + c**2)) - 1, -oo, oo, [gt(b, 0), gt(c, 0)]),
    (1/(x**4 - b**4), Z, oo, [gt(b, 0)]),
    (1/(x - I*c), -oo, oo, [gt(c, 0)]),
    (1/(x - I*c), -oo, oo, [lt(c, 0)]),
    (1/(x**5 - x - 1), Z, Integer(2), []),
]


@pytest.mark.parametrize('case', range(len(RATIONAL)))
def test_rational_principal_values(case: int) -> None:
    _agree('rational_principal_value', rational_principal_value, RATIONAL[case])


FOURIER: Final[list[Case]] = [
    (sin(x)**2/x, -oo, oo, []),
    (exp(I*x)*sin(x)/x, -oo, oo, []),
    (exp(-I*x)*sin(x)/x, -oo, oo, []),
    (cos(a*x)/(b**2 - x**2), -oo, oo, [gt(a, 0), gt(b, 0)]),
    (cos(a*x)/(b**4 - x**4), -oo, oo, [gt(a, 0), gt(b, 0)]),
    (x*sin(a*x)/(x**2 - b**2), Z, oo, [gt(a, 0), gt(b, 0)]),
    (x*sin(a*x)/(x**2 - b**2), Z, oo, []),
    (x*sin(r*x)/(x**2 - b**2), Z, oo, [gt(b, 0)]),
    (cos(r*x)/(x**2 - 1), -oo, oo, []),
    (sin(x)**2/x**2, -oo, oo, []),
    (sin(x)/x**2, -oo, oo, []),
    (cos(x)/x, -oo, oo, []),
    (cos(x)/x**2, -oo, oo, []),
    (exp(x)/x, -oo, oo, []),
    (cos(2*x + 1)/(x - 1), -oo, oo, []),
    (exp(3*I*x)/((x - 1)*(x + 2)), -oo, oo, []),
    (cos(a*x)/((x - b)*(x + c)), -oo, oo, [gt(a, 0), gt(b, 0), gt(c, 0)]),
    (exp(I*r*x)/(x - 1), -oo, oo, []),
    (sin(x)/(x*cosh(x)), -oo, oo, []),
    (sin(x)/x, Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(FOURIER)))
def test_fourier_principal_values(case: int) -> None:
    _agree('fourier_principal_value', fourier_principal_value, FOURIER[case])


CAUCHY: Final[list[Case]] = [
    (3*cos(a*x)/(b**2 - x**2), -oo, oo, [gt(a, 0), gt(b, 0)]),
    (Rational(2, 3)/(x - 2), Z, Integer(8), []),
    (1/(x - 1) + exp(-x**2), -oo, oo, []),
    (tanh(x), -oo, oo, []),
    (sin(x)/(x - 1), Z, Integer(2), []),
    (cos(x)/x, Z, oo, []),
    (exp(x)/(x - a), Z, a + 1, []),
    (Integer(3), Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(CAUCHY)))
def test_cauchy_principal_values(case: int) -> None:
    _agree('cauchy_principal_value', cauchy_principal_value, CAUCHY[case])


SYMMETRIC: Final[Sequence[Expr]] = [tanh(x), x*exp(-x**2), exp(x)]


@pytest.mark.parametrize('case', range(len(SYMMETRIC)))
def test_symmetric_principal_values(case: int) -> None:
    f = SYMMETRIC[case]
    assert _text(lambda: _call('symmetric_principal_value', (f, -oo, oo, []))) == \
        _text(lambda: _value(symmetric_principal_value(f, x)))


SUBTRACTED: Final[list[Case]] = [
    (sin(x)/(x - 1), Z, Integer(2), []),
    (exp(x)/x, Integer(-1), ONE, []),
    (exp(x)/x**2, Integer(-1), ONE, []),
    (sin(x)/(x - 3), Z, Integer(2), []),
    (exp(x)/(x - a), Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(SUBTRACTED)))
def test_subtracted_principal_values(case: int) -> None:
    _agree('subtracted_principal_value', subtracted_principal_value, SUBTRACTED[case])
