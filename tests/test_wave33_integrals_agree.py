"""Wave 33, the limits and integrals of batch 40 (task B40I) and the limit
cases fixed beside it, in the Rust port: the Python regression tests
``test_batch40_B40I.py`` (``assumptions``, ``core``, ``functions/elementary``,
``integrals``, ``integrals/risch``) and ``series/tests/test_known_bugs_40.py``
with the functions of the port in the place of the Python ones, and the two
compared on the same inputs."""
from __future__ import annotations

import re
from types import ModuleType
from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras._timeout import clock
from sympy_extras.assumptions.tests import test_batch40_B40I as assumptions_tests
from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import diff
from sympy_extras.core.limits import limit
from sympy_extras.core.logic import false, true
from sympy_extras.core.tests import test_batch40_B40I as core_tests
from sympy_extras.functions import acot, atan, cos, cosh, erf, erfc, exp, fresnelc, log, sin, sinh, sqrt, tanh
from sympy_extras.functions.elementary.tests import test_batch40_B40I as elementary_tests
from sympy_extras.functions.special.error_functions import Ei, Si
from sympy_extras.integrals.definite import _entire_in, _pole_of_an_entire_quotient, definite_integral
from sympy_extras.integrals.heurisch import heurisch_cases
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.integrals.risch.mixed_exponential import integrate_exponential_of_radical
from sympy_extras.integrals.risch.risch import risch_integrate
from sympy_extras.integrals.risch.tests import test_batch40_B40I as risch_tests
from sympy_extras.integrals.tests import test_batch40_B40I as integrals_tests
from sympy_extras.series.tests import test_known_bugs_40 as series_tests
from sympy_extras.settings import settings

from .conftest import load

rc = load("sympy_extras_rs.core")
x = Symbol('x')
a, b = Symbol('a', real=True), Symbol('b', real=True)
ap, bp = Symbol('a', positive=True), Symbol('b', positive=True)
A = Symbol('a')
NONE: Final[Symbol] = Symbol('NONE')

Integral = Optional[tuple[Expr, Expr]]
Range = tuple[Symbol, ExprLike, ExprLike]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python ones

def _call(name: str, op: str, *args: Basic) -> Basic:
    found: Basic = rc.logic_call(name, [Symbol(op), *args])
    return found


def _expr(name: str, op: str, *args: Basic) -> Expr:
    found = _call(name, op, *args)
    assert isinstance(found, Expr), found
    return found


def _limit(e: ExprLike, z: Symbol, z0: ExprLike, dir: str = '+', cases: bool = False) -> Expr:
    return _expr('series', 'limit_with_cases' if cases else 'limit', to_expr(e), z, to_expr(z0), Symbol(dir))


def _noise(e: Expr, z: Symbol, z0: Expr, dir: str) -> bool:
    return _call('series', 'values_are_noise', e, z, z0, Symbol(dir)) == true


def _entire(e: Expr, v: Symbol) -> bool:
    return _call('definite', 'entire_in', e, v) == true


def _pole(f: Expr, v: Symbol, inside: Sequence[Expr], simple: bool) -> bool:
    found = _call('definite', 'pole_of_an_entire_quotient', f, v, Tuple(*inside), true if simple else false)
    return found == true


def _definite(f: ExprLike, limits: Range, principal_value: bool = False) -> Expr:
    v, lower, upper = limits
    options = Tuple(Symbol('principal_value')) if principal_value else Tuple()
    return _expr('definite', 'integral', to_expr(f), v, to_expr(lower), to_expr(upper), Tuple(), options)


def _exponential(f: Expr, v: Symbol) -> Integral:
    found = _call('risch_forms', 'exponential_of_radical', f, v)
    if found == NONE:
        return None
    assert isinstance(found, Tuple)
    elementary, rest = found.args
    assert isinstance(elementary, Expr) and isinstance(rest, Expr)
    return elementary, rest


def _risch(f: Expr, v: Symbol) -> tuple[Expr, Expr]:
    """``risch_integrate_separate``, for an answer without a remainder."""
    found = to_expr(rc.logic_call('risch_integrate', [f, v]))
    assert not is_unevaluated(found), (f, found)
    return found, Integer(0)


# ---------------------------------------------------------------------------
# the Python regression tests

Replacement = Union[Callable[..., Expr], Callable[..., bool], Callable[..., Integral]]

KNOWN: Final[list[tuple[ModuleType, dict[str, Replacement]]]] = [
    (assumptions_tests, {'limit': _limit}),
    (core_tests, {'limit': _limit, '_values_are_noise': _noise}),
    (elementary_tests, {'limit': _limit}),
    (series_tests, {'limit': _limit}),
    (risch_tests, {'integrate_exponential_of_radical': _exponential, 'risch_integrate_separate': _risch}),
    (integrals_tests, {'_entire_in': _entire, '_pole_of_an_entire_quotient': _pole, 'definite_integral': _definite}),
]
#: (``test_heurisch_after_a_proved_verdict`` imports the Python functions itself, and ``test_noise_is_seen`` is about
#: the rounding noise of mpmath's ``erf``: both below)
CASES: Final[list[tuple[ModuleType, dict[str, Replacement], str]]] = [
    (module, functions, name) for module, functions in KNOWN for name in sorted(dir(module))
    if name.startswith('test_') and name not in ('test_heurisch_after_a_proved_verdict', 'test_noise_is_seen')]


@pytest.mark.parametrize('case', range(len(CASES)),
                         ids=[f"{'-'.join(module.__name__.split('.')[1:-2])}-{name[5:]}" for module, _, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, functions, name = CASES[case]
    for key, function in functions.items():
        monkeypatch.setattr(module, key, function)
    test: Callable[[], None] = vars(module)[name]
    test()


def test_values_without_noise() -> None:
    # the erf of the Rust keeps the small imaginary part of erf(z) - 1, which is noise in mpmath's: its values
    # agree at the two precisions, and do not contradict the limit 0 (test_known, error functions at infinity)
    e = x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1)
    assert not _noise(e, x, oo, '-')
    assert _call('series', 'contradicted', e, Integer(0), x, oo, Symbol('-')) == false
    assert not _noise(x*exp(-x), x, oo, '-')
    assert not _noise(erf(1/x), x, Integer(0), '+')


def test_heurisch_after_a_proved_verdict() -> None:
    f = erf(x)*erf(2*x)*erf(3*x)
    assert _call('indefinite', 'error_functions', f, x) == Tuple(NONE, true)
    start = clock()
    assert _call('heurisch', 'cases', f, x, true) == NONE
    assert clock() - start < settings.time_scale
    # not where a component is outside the class: Ei and Si are candidates
    for g, found in ((exp(x)/x, Ei(x)), (sin(x)/x, Si(x))):
        assert _call('indefinite', 'error_functions', g, x) == Tuple(NONE, true)
        assert _call('heurisch', 'cases', g, x, true) == found
    # an antiderivative found is no verdict of this kind
    assert _call('indefinite', 'error_functions', exp(x**2)*x + exp(-x**2), x) != Tuple(NONE, true)


# ---------------------------------------------------------------------------
# the two on the same inputs

def _text(f: Callable[[], object]) -> str:
    """The answer as text, the numbers of the dummies left out, or the name
    of the exception; a function which is not ported fails."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


@pytest.mark.parametrize('z', [x, Symbol('x', real=True), Symbol('x', positive=True)], ids=['plain', 'real', 'positive'])
def test_error_functions_on_a_ray(z: Symbol) -> None:
    # (0 by the modulus where the sign of the exponent is not known, or refused alike)
    k = erf(sqrt(2)*z*exp(I*pi/8)) - 1
    for factor in (exp(z), exp(z**2), z*exp(z**2), z, exp(z)/z):
        e = factor*k
        assert _text(lambda: _limit(e, z, oo)) == _text(lambda: limit(e, z, oo)), e


def _agree(rust: Callable[[], object], python: Callable[[], object]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


LIMITS: Final[list[tuple[Expr, Expr, str, bool]]] = [
    # the signs of products and quotients of parameters
    (atan(a*b*x), oo, '+', True), (atan(a*b*x), -oo, '+', True), (tanh(a*b*x), oo, '+', True),
    (exp(a*b*x), oo, '+', True), (atan(x/(a - 1)), oo, '+', True), (exp(x/(a - 1)), oo, '+', True),
    (tanh(x/(a - 1)), oo, '+', True), (exp(x*(a**2 - 1)), oo, '+', True), (exp(x*(a**2 - b**2)), oo, '+', True),
    (atan(a*x/b), oo, '+', True), (exp(-x/(a*b)), oo, '+', True), (exp(a*b*x), oo, '+', False),
    # acot of an infinite argument, the case of a side free of the variable
    (acot(1/(a*x)), Integer(0), '+', False), (acot(1/(A*x)), Integer(0), '-', False),
    (acot(a/x), Integer(0), '+', True),
    (acot(x/(a - 1)), oo, '+', True), (acot(A*x), oo, '+', True), (acot(A*x), -oo, '+', True),
    (acot(A*x) + 1/x, oo, '+', True), (cos(acot(A/x)), Integer(0), '+', True),
    # erf minus 1 in a sector
    (x*exp(x**2)*(erf(sqrt(2)*x*exp(I*pi/8)) - 1), oo, '+', False),
    (x*exp(x**2)*(erf(x*exp(I*pi/5)) - 1), oo, '+', False), (exp(I*x), oo, '+', False),
    (exp(I/x), Integer(0), '+', False), (exp(x**2)*erfc(x), oo, '+', False),
    # an oscillating power in a sum
    (x**sin(x) + x, oo, '+', False), (-x**sin(x) - x, oo, '+', False), (x**sin(x) - x**2, oo, '+', False),
    (x**sin(x) - x**2, -oo, '+', False), (x**sin(x) - x, oo, '+', False), (x**sin(x) + x, -oo, '+', False),
    (2*x**sin(x) + x**2, oo, '+', False), (x**(sin(x)/2) + 1, oo, '+', False), (I*x**sin(x) + x**2, oo, '+', False),
    (I*x**sin(x) + x, oo, '+', False), ((x + I)**sin(x) + x, oo, '+', False), (x**(sin(x) - 3) + 1/x, oo, '+', False),
    (x**(cos(x) - 2) + 5, oo, '+', False), (x**sin(x) + x**cos(x), oo, '+', False),
    (x**(-sin(1/x)) + 1/x**2, Integer(0), '+', False), (a*x**sin(x) + x**2, oo, '+', False),
]


@pytest.mark.parametrize('e, z0, dir, cases', LIMITS, ids=str)
def test_limits(e: Expr, z0: Expr, dir: str, cases: bool) -> None:
    _agree(lambda: _limit(e, x, z0, dir, cases), lambda: limit(e, x, z0, dir, cases=cases))


def _pair(found: Integral) -> Basic:
    return NONE if found is None else Tuple(*found)


E: Final[Expr] = exp(x)
Y: Final[Expr] = sqrt(x + E)
Y2: Final[Expr] = sqrt(E + A**2*x**2/4)

EXPONENTIALS: Final[list[tuple[Expr, Optional[bool]]]] = [
    *[(diff(F, x), True) for F in (
        x*exp(A*Y), Y*exp(A*Y), x*exp(sqrt(x + A*E)), exp(2*Y2)/(x*(Y2 - A*x/2)), exp(A*Y)/A, exp(Y/(A - 1))/(A - 1),
        sqrt(E - x)*exp(Y), x*sqrt(x)*exp(Y), sqrt(x)*exp(2*Y)/(x + 1), (E + 2)**Rational(1, 3)*Y*exp(Y),
        sqrt(x*E)*exp(Y), sqrt(x)*exp(Y) + sqrt(E - x)*exp(-Y), sqrt(A*x + 1)*exp(Y), sqrt(x)*sqrt(E - x)*exp(Y))],
    *[(f, False) for f in (
        exp(A*Y), sqrt(E - x)*exp(Y), sqrt(x)*exp(Y), diff(sqrt(x)*exp(2*Y), x) + sqrt(E - x)*exp(Y),
        diff(sqrt(x)*exp(Y), x) + sqrt(x)*exp(Y), exp(Y)*sqrt(x) + sqrt(x))],
    # not decided: theta in a denominator, two radicands in the exponent, dependent radicals
    *[(f, None) for f in (exp(Y)/(1 + exp(Y)), exp(Y + sqrt(E - x)), exp(Y)*sqrt(2*x + 2*E), exp(Y)*sqrt(x + Y))],
]


@pytest.mark.parametrize('f, elementary', EXPONENTIALS, ids=str)
def test_exponentials_of_a_radical(f: Expr, elementary: Optional[bool]) -> None:
    text = _agree(lambda: _pair(_exponential(f, x)), lambda: _pair(integrate_exponential_of_radical(f, x)))
    assert (text == 'NONE') == (elementary is None)
    if elementary is not None:
        assert ('Integral' not in text) == elementary
        _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))


ENTIRE: Final[list[Expr]] = [
    x*sin(a*x) + exp(x**2)*cos(x), sinh(x)*cosh(a*x + 1)**2, sin(x)/x, log(x + 2), sqrt(x), x**a, exp(1/x), log(a)*x,
    tanh(x), exp(sin(x))]
QUOTIENTS: Final[list[tuple[Expr, list[Expr]]]] = [
    (x*sin(a*x)/(x**2 - b**2), [b]), (x*sin(a*x)/(x**2 - b**2), [-b]), (x*sin(a*x)/(x**2 - b**2), [b + 1]),
    (x*sin(a*x)/(x**2 - b**2), []), (sin(a*(x - b))/(x - b), [b]), (cos(x)/(x - b)**2, [b]), (log(x)/(x - b), [b]),
    (exp(x)/(x**2 - 1) + 1/(x - a), [a, Integer(1)]), ((x - 1)/(x**2 - 1), [Integer(1)]), (cos(x)/(sin(x) + a), [a])]


def test_poles_of_entire_quotients() -> None:
    for e in ENTIRE:
        assert _entire(e, x) == _entire_in(e, x), e
    for f, inside in QUOTIENTS:
        for simple in (False, True):
            assert _pole(f, x, inside, simple) == _pole_of_an_entire_quotient(f, x, inside, simple), (f, inside, simple)


INTEGRALS: Final[list[tuple[Expr, Range, bool]]] = [
    (x*sin(ap*x)/(x**2 - bp**2), (x, 0, oo), False), (x*sin(ap*x)/(x**2 - bp**2), (x, 0, oo), True),
    (x*sin(a*x)/(x**2 - b**2), (x, 0, oo), False), (cos(ap*x)/(x**2 - bp**2), (x, 0, oo), False),
    (x*sin(ap*x)/(x**2 - 4), (x, 0, oo), False), (exp(x)/(x - 1), (x, 0, 2), False), (exp(x)/(x - 1), (x, 0, 2), True),
    (sin(x - 1)/(x - 1), (x, 0, 2), False), (1/(x - a), (x, 0, 1), False), (cos(x)/(x - 1)**2, (x, 0, 2), False)]


@pytest.mark.parametrize('f, limits, principal_value', INTEGRALS, ids=str)
def test_integrals_with_a_pole_on_the_range(f: Expr, limits: Range, principal_value: bool) -> None:
    _agree(lambda: _definite(f, limits, principal_value),
           lambda: definite_integral(f, limits, principal_value=principal_value))


@pytest.mark.parametrize('f', [erf(x)*erf(2*x), exp(-x**2)*erf(x), exp(x)/x, sin(x)/x, fresnelc(x)*erf(x),
                               exp(-x**2)*log(x), exp(a*x**2)], ids=str)
def test_heurisch_told_of_the_verdict(f: Expr) -> None:
    def python() -> Basic:
        found = heurisch_cases(f, x, True)
        return NONE if found is None else found
    _agree(lambda: _call('heurisch', 'cases', f, x, true), python)
