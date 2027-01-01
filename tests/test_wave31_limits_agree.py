"""The limits of the gaps round in the Rust port (``core/gruntz.py``,
``core/limits.py``, ``functions/_rewrites_misc.py``,
``functions/special/_tractable.py``, ``_bessel_at_zero.py``,
``_incomplete_gamma_uniform.py``, ``bessel.py``, ``gamma_functions.py``):
the Python regression tests with the functions of the port in the place of
the Python ones, and the two compared on the same inputs."""
from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, Optional

import pytest

from sympy_extras.core import (ITE, E, Expr, I, Integer, Rational, Symbol, Tuple, eq, ne, oo, pi,
                               sqrt)
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import to_expr
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.limits import limit
from sympy_extras.core.logic import true
from sympy_extras.core.tests import test_gaps_LO as core_LO
from sympy_extras.functions import (atan, besseli, besselj, besselk, bessely, cos, digamma, exp, gamma, hankel1,
                                    hankel2, log, loggamma, lowergamma, sign, sin, uppergamma, zeta)
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special._tractable import tractable_at_infinity
from sympy_extras.functions.special.struve import struveh, struvel
from sympy_extras.functions.special.tests import test_gaps_LS as special_LS
from sympy_extras.series.tests import test_gaps_LO as series_LO

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
a = Symbol('a', real=True)
b, c = Symbol('b'), Symbol('c')
p = Symbol('p', positive=True)
r = Symbol('r', real=True)
m = Symbol('m', negative=True)
s = Symbol('s', positive=True, noninteger=True)


def _call(op: str, *args: Any) -> Any:
    """An operation of the group ``series``, on arguments with floats too."""
    return rc.logic_call('floats', [Symbol('series'), Symbol(op), *args])


def _limit(e: Any, z: Any, z0: Any, dir: str = '+', cases: bool = False) -> Any:
    return _call('limit_with_cases' if cases else 'limit', to_expr(e), z, to_expr(z0), Symbol(dir))


def _gruntz(e: Any, z: Any, z0: Any, dir: str = '+') -> Any:
    return _call('gruntz', to_expr(e), z, to_expr(z0), Symbol(dir))


def _series(e: Any, z: Optional[Symbol] = None, x0: Any = 0, n: int = 6, dir: str = '+', logx: Any = None,
            cdir: Any = 0) -> Any:
    assert logx is None and cdir == 0
    return _call('series', e, x if z is None else z, to_expr(x0), Integer(n), Symbol(dir))


def _leading(e: Any, *symbols: Any, logx: Any = None, cdir: Any = 0) -> Any:
    assert logx is None and cdir == 0
    return _call('leading', e, Tuple(*symbols))


def _rewrite(e: Any, target: str) -> Any:
    return rc.logic_call('rewrite', [e, Symbol(target), Integer(1)])


# ---------------------------------------------------------------------------
# the Python regression tests (the bridge raises an UnknownSignError as the
# NotImplementedError which it is a subclass of)

KNOWN: list[tuple[ModuleType, dict[str, Any]]] = [
    (core_LO, {'limit': _limit, 'gruntz': _gruntz, 'UnknownSignError': NotImplementedError}),
    (special_LS, {'limit': _limit, 'UnknownSignError': NotImplementedError}),
    # (the tests of the enclosures themselves are those of the area of the inequalities)
    (series_LO, {'limit': _limit}),
]
CASES: list[tuple[ModuleType, dict[str, Any], str]] = [
    (module, functions, name) for module, functions in KNOWN for name in sorted(dir(module))
    if name.startswith('test_')
    and name not in ('test_the_bounds_hold', 'test_the_helpers', 'test_digamma_of_nested_gamma_functions')]


@pytest.mark.parametrize('case', range(len(CASES)),
                         ids=[f"{module.__name__.split('.')[1]}-{module.__name__[-2:]}-{name[5:]}"
                              for module, _, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, functions, name = CASES[case]
    for key, function in functions.items():
        monkeypatch.setattr(module, key, function)
    if module is special_LS:
        # (these call the methods of the expressions)
        monkeypatch.setattr(Expr, 'series', _series)
        monkeypatch.setattr(Expr, 'as_leading_term', _leading)
    getattr(module, name)()


def test_struve_tail_at_an_argument_going_to_the_variable_of_gruntz() -> None:
    # test_known_bugs_39.py
    d = exp(-x)

    def modified(nu: Expr, at: Expr) -> Expr:
        return struvel(nu, at) - besseli(nu, at)

    def ordinary(nu: Expr, at: Expr) -> Expr:
        return struveh(nu, at) - bessely(nu, at)

    zero, two, third = Integer(0), Integer(2), Rational(1, 3)
    assert _limit(x**2*exp(x)*(modified(zero, x - d) - modified(zero, x)), x, oo) == -2/pi
    assert _limit(exp(x)*(modified(two, x - d) - modified(two, x)), x, oo) == 2/(3*pi)
    assert _limit(exp(x)*(ordinary(two, x - d) - ordinary(two, x)), x, oo) == -2/(3*pi)
    found = _limit(x**Rational(5, 3)*exp(x)*(modified(third, x - d) - modified(third, x)), x, oo)
    assert abs(complex(found.evalf(20)) + 0.528942493) < 1e-8


def test_ite_rewrite_keeps_equalities_of_complex_variables() -> None:
    # test_sympy_issue_32181_A.py
    assert _rewrite(piecewise((a, ne(z, I)), (b, true)), 'ITE') == ITE(ne(z, I), a, b)
    assert _rewrite(piecewise((a, ne(r, I)), (b, true)), 'ITE') == a
    for e in (piecewise((a, z < 0), (b, z >= 0)), piecewise((a, eq(z, I)), (b, true)),
              piecewise((a, eq(r, 1)), (b, true)), piecewise((a, ne(z, 1)), (b, eq(z, 1))),
              piecewise((a, eq(z, 1)), (b, ne(z, 1))), piecewise((a, ne(x, y)), (b, true))):
        assert _text(lambda: _rewrite(e, 'ITE')) == _text(lambda: Basic.rewrite(e, ITE)), e


# ---------------------------------------------------------------------------
# the two on the same inputs

def _text(f: Callable[[], object]) -> str:
    """The answer as a string, or the class of the error; a function which
    is not ported is an error of its own, never equal to Python's."""
    try:
        return str(f())
    except NotImplementedError as e:
        return str(e) if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


LIMITS: list[tuple[Expr, Expr, str]] = [
    # atan of a real parameter times the variable
    (atan(a*x), oo, '-'), (atan(a*x), -oo, '+'), (atan(a/x), Integer(0), '+'), (atan(a/x), Integer(0), '-'),
    (atan(x/a), oo, '-'), (atan((1 - 2*a)*x), oo, '-'), (atan(a*r*x), oo, '-'), (atan(a*p*x), oo, '-'),
    (atan(p*x), oo, '-'), (atan(c*x), oo, '-'), (atan(a*x) + atan(-a*x), oo, '-'), (atan(a**2*x), oo, '-'),
    (x*(atan(a*x) - pi/2), oo, '-'), (x*(atan(a*x) - pi*sign(a)/2), oo, '-'), (x*atan(a*x), oo, '-'),
    (atan(a*x)*sin(x), oo, '-'), (exp(atan(a*x)), oo, '-'),
    # oscillating powers
    (x**sin(x), oo, '-'), (x**sin(x), -oo, '+'), ((-x)**sin(x), -oo, '+'), (x**sin(x) - x, oo, '-'),
    (x**(2*sin(x)) - x, oo, '-'), ((sin(x) + 1)**x, -oo, '+'), ((sin(x) + 1)**x, oo, '-'),
    (x**cos(1/x), Integer(0), '+'), (x**cos(1/x), Integer(0), '-'), ((x**2)**sin(x), -oo, '+'),
    ((2 + sin(x))**cos(x), oo, '-'), ((1/x)**sin(x), oo, '-'), (x**2 + x**sin(x), oo, '-'),
    # a logarithm of w in an exponent
    ((x + 1)**(x + 1)/x**x - E*x, oo, '-'), ((x + 2)**x/x**x, oo, '-'), (x*((1 + 1/x)**x - E), oo, '-'),
    (x**(1 + 1/x) - x, oo, '-'),
    # incomplete gamma functions of two moving arguments
    ((uppergamma(x, x)/gamma(x) - Rational(1, 2))*sqrt(x), oo, '-'), (lowergamma(x, x)/gamma(x), oo, '-'),
    (uppergamma(x, 2*x)/gamma(x), oo, '-'), (uppergamma(x, x + sqrt(x))/gamma(x), oo, '-'),
    ((lowergamma(x, x/2)*exp(x/2)*x/(x/2)**x - 2)*x, oo, '-'),
    # leading terms with functions of infinite values, nested gamma functions
    (gamma(log(gamma(x))), oo, '-'), (gamma(gamma(x))/gamma(x), oo, '-'), (loggamma(loggamma(x))/x, oo, '-'),
    (digamma(gamma(x))/x, oo, '-'),
    # Bessel functions at 0
    (x**p*besselk(p, x), Integer(0), '+'), (x**(-m)*bessely(m, x), Integer(0), '+'),
    (x**(1 + I)*besselk(1 + I, x), Integer(0), '+'), (x**(1 + I)*hankel2(1 + I, x), Integer(0), '+'),
    (x**a*besselk(a, x), Integer(0), '+'), (besselk(I, x), Integer(0), '+'), (x**s*hankel1(s, x), Integer(0), '-'),
]


@pytest.mark.parametrize('case', range(len(LIMITS)))
def test_limits(case: int) -> None:
    e, z0, dir = LIMITS[case]
    assert _text(lambda: _limit(e, x, z0, dir)) == _text(lambda: limit(e, x, z0, dir)), (e, z0, dir)


def test_cases_of_the_parameters() -> None:
    inputs: list[tuple[Expr, Expr]] = [
        (atan(a*x), oo), (atan(a*x), -oo), (atan(x/a), oo), (atan((a - 1)*x), oo), (x*(atan(a*x) - pi/2), oo),
        (exp(x*(atan(a*x) - pi/2)), oo), (x**a*besselk(a, x), Integer(0))]
    for e, z0 in inputs:
        assert _text(lambda: _limit(e, x, z0, cases=True)) == _text(lambda: limit(e, x, z0, cases=True)), (e, z0)


X = Symbol('X', positive=True)
GRUNTZ: list[Expr] = [
    X*(atan(a*X) - pi/2), X*(atan(p*X) - pi/2), -X + (X + 1)**(X + 1)*exp(-1)/X**X,
    ((X + 1)**(X + 1)*exp(-X - 1) - X**(X + 1)*exp(-X))*exp(X)/X**X, log((X + 1)/X)*X,
    (2*X*sqrt(E) - 2*E*exp(exp(digamma(digamma(X)))) - E)/X, gamma(log(gamma(X))),
    (uppergamma(X + 1, X) - X*uppergamma(X, X))*exp(X)/X**X, uppergamma(X, X**2)*exp(X**2)/X**(2*X - 2),
    # (a zero test of a coefficient with a derivative in a parameter)
    (zeta(X + exp(-X)) - 1 - 2**-(X + exp(-X)) - 3**-(X + exp(-X)) + Integer(5)**-X)*Integer(5)**X,
]


@pytest.mark.parametrize('case', range(len(GRUNTZ)))
def test_gruntz(case: int) -> None:
    e = GRUNTZ[case]
    assert _text(lambda: _gruntz(e, X, oo)) == _text(lambda: gruntz(e, X, oo)), e


SERIES: list[tuple[Expr, Expr, int]] = [
    (uppergamma(x + 1, x), oo, 3), (lowergamma(x + 1, x), oo, 3), (uppergamma(x, x), oo, 2), (lowergamma(x, x), oo, 2),
    (uppergamma(x + Rational(1, 3), x - 1), oo, 2), (uppergamma(x, 2*x), oo, 3), (lowergamma(2*x, x), oo, 3),
    (uppergamma(2*x, x), oo, 2), (lowergamma(x, 2*x), oo, 2), (uppergamma(x, x**2), oo, 3),
    (besselk(s, x), Integer(0), 4), (bessely(s, x), Integer(0), 4), (hankel1(s, x), Integer(0), 4),
    (hankel2(s, x), Integer(0), 3), (besselj(-s, x), Integer(0), 4), (besseli(-s, x), Integer(0), 4),
    (besselk(Rational(1, 3) + I, x), Integer(0), 4), (hankel1(-Rational(1, 3) + I, x), Integer(0), 3),
    (besselk(p, x), Integer(0), 3), (bessely(b, x), Integer(0), 3), (besselk(2, x), Integer(0), 4),
]


@pytest.mark.parametrize('case', range(len(SERIES)))
def test_series(case: int) -> None:
    e, x0, n = SERIES[case]
    assert _text(lambda: _series(e, x, x0, n)) == _text(lambda: e.series(x, x0, n)), (e, x0, n)


def test_leading_terms() -> None:
    functions: list[Callable[[Any, Any], Expr]] = [besselk, bessely, hankel1, hankel2, besselj, besseli]
    orders: list[Expr] = [1 + I, -Rational(1, 2) - I, -1 + I, p, m, s, -s, a, b, I, Integer(0), Integer(-2),
                          Rational(-5, 4)]
    for function in functions:
        for order in orders:
            for at in (x, 2*x**2):
                e = function(order, at)
                assert _text(lambda: _leading(e, x)) == _text(lambda: e.as_leading_term(x)), e


def test_the_tractable_forms() -> None:
    for e in (uppergamma(x, x), lowergamma(x, x), uppergamma(x + 1, x), uppergamma(x, 2*x), lowergamma(2*x, x),
              uppergamma(x, 3), lowergamma(3, x), struveh(2, x), struvel(2, x)):
        found = _call('tractable_at_infinity', e, x)
        ours = None if isinstance(found, Tuple) and not found.args else found
        assert str(ours) == str(tractable_at_infinity(e, e.args, x)), e
