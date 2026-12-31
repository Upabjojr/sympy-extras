"""Algebraic functions over towers of logarithms and inverse functions,
polylogarithms of weight 3 and more and logarithmic integrals with parameters
(tasks RTL and PL of the integration round of 2026-12-31) in the Rust port
against the Python, on the inputs of its regression tests
(``integrals/risch/tests/test_round32_RTL.py`` and ``test_round32_PL.py``):
the antiderivatives, the remainders, the verdicts and the reasons."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.logic import false, true
from sympy_extras.core.relational import Ne
from sympy_extras.functions import acos, acosh, asin, asinh, atan, atanh, exp, log, sin, sqrt
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.error_functions import Ei
from sympy_extras.functions.special.zeta_functions import polylog
from sympy_extras.integrals.primitive_parts import primitive_by_parts
from sympy_extras.integrals.risch.algebraic_primitive import integrate_primitive_over_curve
from sympy_extras.integrals.risch.higher_polylogarithms import higher_polylog_integrate, real_forms
from sympy_extras.integrals.risch.logarithmic_integrals import li_integrate
from sympy_extras.integrals.risch.mixed_primitive import integrate_mixed_arcs
from sympy_extras.integrals.risch.polylogarithms import polylog_integrate

from .conftest import load

rc = load("sympy_extras_rs.core")
x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
NONE = Symbol('NONE')


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        # (a refusal of the module, for its callers, is a NotImplementedError in the Rust)
        return type(error).__name__.replace('_Refused', 'NotImplementedError')
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _form(name: str, *args: Basic) -> Callable[[], Basic]:
    return lambda: rc.logic_call('risch_forms', [Symbol(name), *args])


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _pair(found: Optional[tuple[Expr, Expr]]) -> Basic:
    return NONE if found is None else Tuple(*found)


def _optional(e: Optional[Expr]) -> Basic:
    return NONE if e is None else e


def _weight(weight: Optional[int]) -> Basic:
    return NONE if weight is None else Integer(weight)


def _truth(value: Optional[bool]) -> Basic:
    return NONE if value is None else true if value else false


# ---------------------------------------------------------------------------
# algebraic functions over towers of logarithms and inverse functions (RTL)

Y: Expr = sqrt(x**3 + 1)
S2: Expr = sqrt(x**2 - 1)

#: dependent radicals in the derivatives of the functions
DEPENDENT_RADICALS: Final[Sequence[Expr]] = (
    asin(x)*acosh(x**2), x*acosh(x**2)/sqrt(1 - x**4), x*acosh(x**2)**2/sqrt(1 - x**4),
    acosh(x**2)/sqrt(1 - x**2))

#: radicands which mix x with the functions of a conic
MIXED: Final[Sequence[Expr]] = (
    diff(sqrt(x + asin(x)), x), diff((x + acos(x))**Rational(1, 3), x), diff(x*sqrt(x + acosh(x)), x),
    diff(sqrt(1 - x**2)*sqrt(x**2 + asin(x)), x), sqrt(x + asinh(x))*(1 + 1/sqrt(x**2 + 1)),
    sqrt(x + asin(x)), sqrt(asin(x) + sqrt(1 - x**2)),
    # square roots dependent on the conic's
    1/(S2*sqrt(acosh(x))), 1/(S2*acosh(x)), diff(S2*sqrt(acosh(x)), x), S2*sqrt(acosh(x)),
    (x + S2)/(x*S2*sqrt(acosh(x))), sqrt(acosh(x))*(1 + x/S2))

#: functions in the denominators
FRACTIONS: Final[Sequence[Expr]] = (
    diff(Y/log(x), x), diff(sqrt(x**4 + 1)/atan(x), x), diff(log(x)/asin(x**2), x),
    diff(Y*log(x)/(log(x)**2 + 1), x), diff(Y/(log(x) + 1)**3, x), diff(Y/log(x)**2 + log(log(x)), x),
    x/(sqrt(x**4 - 1)*acosh(x**2)),
    Y/log(x), 1/(Y*log(x)), 1/(x*Y*(log(x)**2 + 1)), sqrt(x)/asin(x), x*Y/log(x)**2)


@pytest.mark.parametrize('f', [*DEPENDENT_RADICALS, *MIXED, *FRACTIONS], ids=str)
def test_primitive_over_curve(f: Expr) -> None:
    _agree(_form('primitive_over_curve', f, x), lambda: _pair(integrate_primitive_over_curve(f, x)))


@pytest.mark.parametrize('f', [*MIXED, asin(x), sqrt(x)*asin(x), log(x)/Y], ids=str)
def test_mixed_arcs(f: Expr) -> None:
    _agree(_form('mixed_arcs', f, x), lambda: _pair(integrate_mixed_arcs(f, x)))


def test_dependent_radicals_are_decided() -> None:
    found = rc.logic_call('risch_forms', [Symbol('primitive_over_curve'), DEPENDENT_RADICALS[0], x])
    assert found.args[0] == x*acosh(x**2)*asin(x) + sqrt(1 - x**2)*acosh(x**2)


@pytest.mark.parametrize('f', [
    asin(x**2), sqrt(x)*asin(x), x**Rational(1, 3)*asin(x), asin(x)*asinh(x), atan(x)/sqrt(x), log(x)/Y,
    sqrt(x)*log(x)], ids=str)
def test_primitive_by_parts(f: Expr) -> None:
    _agree(_form('primitive_by_parts', f, x, Tuple()), lambda: _optional(primitive_by_parts(f, x)))


# ---------------------------------------------------------------------------
# polylogarithms of weight 3 and more (PL)

L, M, N = log(x), log(1 - x), log(1 + x)

#: the integrands with an antiderivative, by its weight
POLYLOG_FOUND: Final[Sequence[tuple[Expr, int]]] = (
    (L*M/x, 3), (L*N/x, 3), (L*M/(1 - x), 3), (L*log(2 - x)/x, 3), (L*M/(x*(1 - x)), 3), (L**2/(x**2 - 1), 3),
    # three letters
    (L*M/(x + 1), 3), (M*N/x, 3), (L*M/(x - 2), 3),
    # inverse tangents and quadratic letters
    (atan(x)*L/x, 3), (atan(x)**2/x, 3), (L*log(x**2 + 1)/x, 3), (log(x**2 + 1)**2/x, 3), (N**2/x, 3),
    # weight 4
    (L**2*M/x, 4), (L**2*N/x, 4), (M**3/x, 4), (L*M**2/x, 4),
    # polylogarithms in the integrand
    (polylog(2, x)/(1 - x), 3), (polylog(2, x)/x, 3), (polylog(2, -x)/x, 3), (polylog(2, x**2)/x, 3),
    (M*polylog(2, x)/x, 4), (polylog(3, x)/(1 - x), 4),
    # rational coefficients, dilogarithms
    (L*M/x**2, 2), (L*M/(x + 1)**2, 2), (L**2*M/(x - 2)**2 + L*M/x, 3), (N/x, 2), (atanh(x)/x, 2), (L, 1))

#: those without one among the candidates
POLYLOG_NOT_FOUND: Final[Sequence[Expr]] = (L*M*N/x, exp(x)*L, log(L)/x, I*L*M/x)


def _polylog(f: Expr) -> Tuple:
    d = polylog_integrate(f, x)
    return Tuple(_optional(d.antiderivative), _weight(d.weight), _truth(d.dilogarithmic), Symbol(d.reason))


def _higher(f: Expr) -> Tuple:
    d = higher_polylog_integrate(f, x)
    return Tuple(_optional(d.antiderivative), _weight(d.weight), Symbol(d.reason))


@pytest.mark.parametrize('f, weight', POLYLOG_FOUND, ids=str)
def test_polylogarithms_found(f: Expr, weight: int) -> None:
    _agree(_form('polylog_integrate', f, x), lambda: _polylog(f))
    found = rc.logic_call('risch_forms', [Symbol('polylog_integrate'), f, x])
    assert found.args[0] != NONE and found.args[1] == weight


@pytest.mark.parametrize('f', POLYLOG_NOT_FOUND, ids=str)
def test_polylogarithms_not_found(f: Expr) -> None:
    _agree(_form('polylog_integrate', f, x), lambda: _polylog(f))


@pytest.mark.parametrize('f', [log(a*x)*M/x, *POLYLOG_NOT_FOUND], ids=str)
def test_higher_polylogarithms(f: Expr) -> None:
    _agree(_form('higher_polylog_integrate', f, x), lambda: _higher(f))


@pytest.mark.parametrize('F', [
    I*polylog(3, I*x)/2 + I*polylog(3, -I*x)/2, polylog(3, I*x) + polylog(3, -I*x),
    L*polylog(2, I*x) - L*polylog(2, -I*x) + x, I*log(1 - I*x)*L - I*log(1 + I*x)*L + polylog(2, x)], ids=str)
def test_real_forms(F: Expr) -> None:
    _agree(_form('polylog_real_forms', F), lambda: real_forms(F))


# ---------------------------------------------------------------------------
# logarithmic integrals with parameters (PL)

LI: Final[Sequence[tuple[Expr, str]]] = (
    (exp(a*x)/x, 'found'), (exp(x)/(x**2 - a), 'found'), (exp(a*x)*log(x), 'found'),
    (exp(a*x)/(x*(x + b)), 'found'), (sin(a*x)/(x + b), 'found'), (exp(a*x)/log(x), 'undecided'),
    (exp(x)/log(x), 'none'), (1/log(x), 'found'))


@pytest.mark.parametrize('f, verdict', LI, ids=str)
def test_logarithmic_integrals_with_parameters(f: Expr, verdict: str) -> None:
    def python() -> Tuple:
        d = li_integrate(f, x)
        return Tuple(_optional(d.antiderivative), Symbol(d.verdict), Symbol(d.reason))

    _agree(_form('li_integrate', f, x), python)
    assert rc.logic_call('risch_forms', [Symbol('li_integrate'), f, x]).args[1] == Symbol(verdict)


def test_cases_of_a_parameter() -> None:
    found = rc.logic_call('risch_forms', [Symbol('li_integrate'), exp(a*x)/x, x])
    assert found.args[0] == Piecewise((Ei(a*x), Ne(a, 0)), (log(x), True))
