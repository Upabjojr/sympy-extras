"""The nonlinear recurrences in the Rust port against the Python: the
regression tests of ``solvers/tests/test_nonlinear_recurrences.py`` and of
``test_rsolve.py`` run on the Rust functions, and the answers of the two
compared as text on their equations."""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import pytest

from sympy_extras.core import Eq, Expr, Function, Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import to_expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.settings import configure
from sympy_extras.solvers import nonlinear_recurrences as nonlinear
from sympy_extras.solvers.rsolve import rsolve
from sympy_extras.solvers.tests import test_nonlinear_recurrences, test_rsolve

from .conftest import load

rc = load("sympy_extras_rs.core")

n, a, b, c, x = (Symbol(name) for name in 'n a b c x'.split())
y = Function('y')
NONE = Symbol('NONE')

Equation = Union[Expr, Eq]
Value = Union[Expr, int]
#: the initial values as the Python takes them
Init = Union[Mapping[AppliedUndef, Value], Mapping[int, Value], Sequence[Value]]
Solver = Callable[[Equation, AppliedUndef, Optional[Init]], Optional[Expr]]


def _expression(found: Any) -> Optional[Expr]:
    assert isinstance(found, Expr)
    return None if found == NONE else found


def _pairs(init: Optional[Init]) -> Tuple:
    """The initial values as the pairs of the bridge."""
    if init is None:
        return Tuple()
    items: list[tuple[Union[AppliedUndef, int], Value]] = []
    if isinstance(init, Mapping):
        items.extend(init.items())
    else:
        items.extend(enumerate(init))
    return Tuple(*[Tuple(to_expr(key), to_expr(value)) for key, value in items])


def _rust(name: str) -> Solver:
    def solve(equation: Equation, function: AppliedUndef, init: Optional[Init] = None) -> Optional[Expr]:
        return _expression(rc.logic_call('rsolve', [Symbol(name), equation, function, _pairs(init)]))
    return solve


def _iterate_map(f: Expr, v: Symbol, start: Expr, index: Symbol) -> Optional[Expr]:
    return _expression(rc.logic_call('rsolve', [Symbol('iterate_map'), f, v, Tuple(Tuple(start, index))]))


def _text(call: Callable[[], Optional[Basic]]) -> str:
    """The answer as text, or the name of the exception, the numbers of the
    dummies left out."""
    try:
        found = call()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return re.sub(r'\b_([a-zA-Z]+)_?\d*\b', r'\1', str(found))


# ---------------------------------------------------------------------------
# the regression tests of the Python on the Rust functions

RUST: dict[str, Callable[..., Optional[Expr]]] = {
    'iterate_map': _iterate_map, 'rsolve': _rust('rsolve'), 'rsolve_map': _rust('rsolve_map'),
    'rsolve_multiplicative': _rust('rsolve_multiplicative'), 'rsolve_nonlinear': _rust('rsolve_nonlinear'),
    'rsolve_periodic': _rust('rsolve_periodic'), 'rsolve_riccati': _rust('rsolve_riccati')}

NONLINEAR = '''periodic_moebius periodic_higher_order periodic_not multiplicative_coefficient_in_n
    multiplicative_alternating multiplicative_rational_exponents riccati_bernoulli riccati_first_values
    riccati_constant_solution map_square_minus_two map_chebyshev map_logistic map_monomial map_rational
    map_not_solved iterate_map init_beyond_the_order parameter_cases linear_after_cancellation'''.split()


def _replaced(module: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, function in RUST.items():
        if hasattr(module, name):
            monkeypatch.setattr(module, name, function)


@pytest.mark.parametrize('name', NONLINEAR)
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _replaced(test_nonlinear_recurrences, monkeypatch)
    getattr(test_nonlinear_recurrences, 'test_' + name)()


def test_multiplicative_of_rsolve(monkeypatch: pytest.MonkeyPatch) -> None:
    _replaced(test_rsolve, monkeypatch)
    test_rsolve.test_multiplicative()


def test_every_test_is_listed() -> None:
    # (the budget of the cases cannot be patched in Rust: the unit test cases_out_of_time)
    names = {name[5:] for name in dir(test_nonlinear_recurrences) if name.startswith('test_')}
    assert names == set(NONLINEAR) | {'parameter_cases_out_of_time'}


# ---------------------------------------------------------------------------
# the answers of the two compared

EQUATIONS: list[tuple[Equation, Optional[Init]]] = [
    # periodic
    (Eq(y(n + 1), -1/(y(n) + 1)), None),
    (Eq(y(n + 1), -1/(y(n) + 1)), [-1]),
    (Eq(y(n + 1), (2*y(n) - 1)/(y(n) + 1)), [3]),
    (Eq(y(n + 1), (a*y(n) + 1)/(y(n) - a)), None),
    (Eq(y(n + 1), (1 + sqrt(5))/2 - 1/y(n)), [2]),
    (Eq(y(n + 2), (y(n + 1) + 1)/y(n)), None),
    (Eq(y(n + 2), (y(n + 1) + 1)/y(n)), [1, 2]),
    (Eq(y(n + 2), (y(n + 1) + 1)/y(n)), [1, -2]),
    (Eq(y(n + 2), (y(n + 1) + a)/y(n)), None),
    (Eq(y(n + 3), (1 + y(n + 1) + y(n + 2))/y(n)), None),
    (Eq(y(n), y(n - 1)/y(n - 2)), None),
    # multiplicative
    (Eq(y(n + 1), (n + 1)*y(n)**2), None),
    (Eq(y(n + 1), n*y(n)**2), None),
    (Eq(y(n + 1), 2**n*y(n)**2), [1]),
    (Eq(y(n + 1), 3*2**n*y(n)**3), None),
    (Eq(y(n + 2), (n + 1)*y(n + 1)*y(n)), None),
    (Eq(y(n + 1), (n + 1)/y(n)), None),
    (Eq(y(n + 1), (n + 1)**2/(n + 2)/y(n)), None),
    (Eq(y(n + 1), c*sqrt(y(n))), None),
    (Eq(y(n + 1), 2*sqrt(y(n))), None),
    (Eq(y(n + 1), (n + 1)*y(n)**Rational(1, 3)), None),
    (Eq(y(n + 1), y(n)**Rational(3, 2)), [4]),
    (Eq(y(n + 1), y(n)**Rational(3, 2)), [-4]),
    (Eq(y(n + 1), y(n)**2*(y(n) + 1)), None),
    # Riccati
    (Eq(y(n + 1), y(n)/(n*y(n) + 1)), None),
    (Eq(y(n + 1), (n + 1)*y(n)/(y(n) + n + 1)), None),
    (Eq(y(n + 1), 2*y(n)/(y(n) + 2**n)), None),
    (Eq(y(n + 1), (n*y(n) + 1)/(y(n) + n)), None),
    (Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), None),
    (Eq(y(n + 1), (a*y(n) + 1)/(y(n) + a)), [2]),
    (Eq(y(n + 1), a*y(n)/(y(n) + 1)), None),
    (Eq(y(n + 1), 1/(1 + y(n))), [1]),
    (Eq(y(n + 1), 1/(1 + y(n))), None),
    # maps
    (Eq(y(n + 1), y(n)**2 - 2), None),
    (Eq(y(n + 1), y(n)**2 - 2), [3]),
    (Eq(y(n + 1), y(n)**2 - 2), {1: 7}),
    (Eq(y(n + 1), 2*y(n)**2 - 1), {y(0): Rational(1, 2)}),
    (Eq(y(n + 1), -4*y(n)**3 + 3*y(n)), None),
    (Eq(y(n + 1), 8*y(n)**4 - 8*y(n)**2 + 1), [Rational(1, 3)]),
    (Eq(y(n + 1), ((3*y(n) + 1)**3 - 3*(3*y(n) + 1) - 1)/3), None),
    (Eq(y(n + 1), 4*y(n)*(1 - y(n))), [Rational(1, 4)]),
    (Eq(y(n + 1), 2*y(n)*(1 - y(n))), None),
    (Eq(y(n + 1), a*(y(n) - 1)**3 + 1), None),
    (Eq(y(n + 1), (y(n)**2 + 2)/(2*y(n))), None),
    (Eq(y(n + 1), (y(n)**2 + a)/(2*y(n))), None),
    (Eq(y(n + 1), -(y(n)**2 + 1)/(2*y(n))), None),
    (Eq(y(n + 1), -(y(n)**2 + 1)/(2*y(n))), [1]),
    (Eq(y(n + 1), y(n)**2/(1 - 2*y(n)**2)), None),
    (Eq(y(n + 1), y(n)**2/(1 - 2*y(n)**2)), [0]),
    (Eq(y(n + 1), 1/y(n)**2 + b), None),
    # linear once cancelled, and what is no recurrence of this form
    (Eq(y(n + 1), (1 - y(n))/(y(n) - 1)), [5]),
    (Eq(y(n + 1), y(n)**2/y(n) + 1), [0]),
    (Eq(y(n + 2), y(n + 1)**2), None),
    (Eq(y(n + 1)**2, y(n)), None),
    (Eq(y(2*n), y(n)**2), None)]

SOLVERS: list[tuple[str, Solver]] = [
    ('rsolve', rsolve), ('rsolve_nonlinear', nonlinear.rsolve_nonlinear),
    ('rsolve_periodic', nonlinear.rsolve_periodic), ('rsolve_multiplicative', nonlinear.rsolve_multiplicative),
    ('rsolve_riccati', nonlinear.rsolve_riccati), ('rsolve_map', nonlinear.rsolve_map)]


@pytest.mark.parametrize('equation, init', EQUATIONS, ids=str)
def test_agree(equation: Equation, init: Optional[Init]) -> None:
    for name, python in SOLVERS:
        found = _text(lambda: _rust(name)(equation, y(n), init))
        assert found == _text(lambda: python(equation, y(n), init)), name


@pytest.mark.parametrize('f, start', [
    (x**2 - 2, Integer(3)), (4*x*(1 - x), Rational(1, 4)), (2*x*(1 - x), a), (x**3 + x, Integer(1)),
    ((x + 1)/(x + 2), Integer(1)), (x**2 + n, Integer(1)), ((x**2 + 3)/(2*x), a), (1/x**2, a),
    (x**3/(3*x**2 + 3*x + 1), a), ((x**3 + 3*x)/(3*x**2 + 1), Integer(-1))], ids=str)
def test_iterate_map(f: Expr, start: Expr) -> None:
    assert _text(lambda: _iterate_map(f, x, start, n)) == _text(lambda: nonlinear.iterate_map(f, x, start, n))


def test_first_answer_does_not_depend_on_the_time_without_parameters() -> None:
    equation = Eq(y(n + 1), (y(n)**2 + 2)/(2*y(n)))
    with configure(timeout=300.0):
        expected = _text(lambda: rsolve(equation, y(n)))
    assert _text(lambda: _rust('rsolve')(equation, y(n), None)) == expected
