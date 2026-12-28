"""Initial and boundary value problems (``solvers/ivp.py``) and the driver
``solve_ode`` of the ODE round (``solvers/ode.py``, ``solvers/pde.py``): the
Python regression tests of ``test_ode_round_OE.py``, ``test_ode_native.py``,
``test_sympy_issue_31275_sweep_v216_v311.py`` and
``test_sympy_issue_32046_a.py``/``_b.py`` run with the functions of the Rust
port, and the answers of the two compared."""
from __future__ import annotations

import re
from types import ModuleType
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import pytest

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.functions import cos, exp, log, sin
from sympy_extras.settings import settings
from sympy_extras.solvers import ivp, ode, pde
from sympy_extras.solvers.ivp import Condition
from sympy_extras.solvers.tests import (test_ode_native, test_ode_round_OE, test_sympy_issue_31275_sweep_v216_v311,
                                        test_sympy_issue_32046_a, test_sympy_issue_32046_b)
from ..conftest import load

rc = load("sympy_extras_rs.core")

Ics = Mapping[Basic, ExprLike]
NONE = Symbol('NONE')


def _call(group: str, name: str, *args: Any) -> Any:
    try:
        found = rc.logic_call(group, [Symbol(name), *args])
    except NotImplementedError as e:
        # (the conditions which cannot be applied raise NotImplementedError in Python too: a gap of the port is
        # none of them)
        if 'not ported' in str(e):
            pytest.fail(str(e))
        raise
    return None if found == NONE else found


def _flag(b: bool) -> Symbol:
    return Symbol('yes' if b else 'no')


def _pairs(ics: Optional[Ics]) -> Basic:
    if ics is None:
        return NONE
    return Tuple(*[Tuple(key, to_expr(value)) for key, value in ics.items()])


def _read(t: Any) -> Condition:
    point, order, value, right = t.args
    return Condition(point, int(order), value, '+' if str(right).lower() == 'true' else '-')


def _initial_conditions(ics: Ics, y: Any) -> list[Condition]:
    return [_read(c) for c in _call('first_order', 'initial_conditions', _pairs(ics), y).args]


def _system_conditions(ics: Ics, functions: Sequence[Any]) -> list[tuple[int, Condition]]:
    found = _call('first_order', 'system_conditions', _pairs(ics), Tuple(*functions))
    return [(int(p.args[0]), _read(p.args[1])) for p in found.args]


def _apply_conditions(solutions: Sequence[Any], equation: Any, y: Any, ics: Ics, timeout: Optional[float] = None,
                      cases: bool = True) -> list[Any]:
    return list(_call('first_order', 'apply_conditions', Tuple(*solutions), equation, y, _pairs(ics),
                      _flag(cases)).args)


def _apply_system_conditions(families: Sequence[Sequence[Any]], equations: Sequence[Any], functions: Sequence[Any],
                             ics: Ics, cases: bool = True) -> list[list[Any]]:
    found = _call('first_order', 'apply_system_conditions', Tuple(*[Tuple(*f) for f in families]),
                  Tuple(*equations), Tuple(*functions), _pairs(ics), _flag(cases))
    return [list(family.args) for family in found.args]


def _solve_ode(equation: Any, y: Any, degree: int = 2, check: bool = True, special_values: bool = True,
               ics: Optional[Ics] = None, explicit: bool = True) -> list[Any]:
    return list(_call('first_order', 'solve_ode', equation, y, Integer(degree), _flag(check), _flag(special_values),
                      _pairs(ics), _flag(explicit)).args)


def _dsolve_lie(equation: Any, y: Any, degree: int = 2, check: bool = True, special_values: bool = True) -> list[Any]:
    return list(_call('first_order', 'dsolve_lie', equation, y, Integer(degree), _flag(check),
                      _flag(special_values)).args)


def _check(equation: Any, solution: Any, y: Any, solve_for_func: bool = True) -> Optional[bool]:
    # (the settings of Python are not those of the port: the numerical checks are passed on)
    found = _call('first_order', 'check_ode_solution', equation, solution, y, _flag(solve_for_func),
                  _flag(settings.numerical_checks))
    return None if found is None else str(found).lower() == 'true'


def _pdsolve_lie(equation: Any, u: Any) -> list[Any]:
    return list(_call('systems', 'pdsolve_lie', equation, u, Integer(2), _flag(True)).args)


def _check_pde(equation: Any, u: Any, value: Any) -> bool:
    return str(_call('systems', 'check_pde_solution', equation, u, value)).lower() == 'true'


#: the functions of the port, by the names of the Python ones
FUNCTIONS: dict[str, Callable[..., Any]] = {
    'solve_ode': _solve_ode, 'dsolve_lie': _dsolve_lie, 'check_ode_solution': _check,
    'initial_conditions': _initial_conditions, 'apply_conditions': _apply_conditions,
    'pdsolve_lie': _pdsolve_lie, 'check_pde_solution': _check_pde}

#: the tests of a module which solve or check differential equations with these functions
NAMES: list[tuple[ModuleType, list[str]]] = [
    # (test_sympy_face is a test of the SymPy face, which is not ported)
    (test_ode_round_OE, [name for name in dir(test_ode_round_OE)
                         if name.startswith('test_') and name != 'test_sympy_face']),
    (test_ode_native, ['test_unproved_correct_solutions_are_not_rejected']),
    (test_sympy_issue_31275_sweep_v216_v311, [
        'test_variation_of_parameters_solution_is_checked', 'test_exact_equation_check_can_fail',
        'test_lambert_families_are_given_on_both_real_branches', 'test_homogeneous_coefficients_with_a_logarithm',
        'test_homogeneous_coefficients_of_degree_three']),
    (test_sympy_issue_32046_a, [
        'test_df3_integro_differential_equation', 'test_df12_quadrature_of_a_separable_equation',
        'test_df4_every_branch_of_the_derivative']),
    (test_sympy_issue_32046_b, [
        'test_unknown_at_other_arguments', 'test_derivative_as_substitution',
        'test_pde_unknown_at_other_arguments', 'test_conditions_on_translates_of_a_family',
        'test_conditions_on_constant_solutions']),
]
CASES: list[tuple[ModuleType, str]] = [(module, name) for module, names in NAMES for name in names]


@pytest.mark.parametrize('case', range(len(CASES)),
                         ids=[module.__name__.rsplit('.', 1)[1][5:] + '-' + name[5:] for module, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, name = CASES[case]
    for key, function in FUNCTIONS.items():
        if hasattr(module, key):
            monkeypatch.setattr(module, key, function)
    getattr(module, name)()


# ---------------------------------------------------------------------------
# the answers compared with those of Python

x = Symbol('x')
k, lam, L, a, b = Symbol('k'), Symbol('lam'), Symbol('L'), Symbol('a'), Symbol('b')
C1, C2 = Symbol('C1'), Symbol('C2')
f = Function('y')
y = f(x)


def d(n: int, point: ExprLike) -> Expr:
    """The key of the condition on the ``n``-th derivative at ``point``."""
    return y.diff(x, n).subs(x, point)


def _text(found: Any) -> str:
    """The printed form without the numbers of the dummy symbols."""
    return re.sub(r'\b_([a-zA-Z]+)(_\d+)?\b', r'_\1', str(found))


def _outcome(function: Callable[[], Any]) -> str:
    """The printed answer, or the class of the exception."""
    try:
        return _text(function())
    except (ValueError, NotImplementedError) as e:
        return type(e).__name__


#: a general solution, its equation and the conditions: the general solution is given, so that only the
#: conditions are compared
GIVEN: list[tuple[list[Any], Expr, dict[Basic, ExprLike]]] = [
    ([Eq(y, C1*exp(x))], y.diff(x) - y, {f(0): a}),
    ([Eq(y, C1*sin(x) + C2*cos(x))], y.diff(x, 2) + y, {f(0): 0, f(L): 1}),
    ([Eq(y, C1*sin(x) + C2*cos(x))], y.diff(x, 2) + y, {f(0): 0, f(pi): 1}),
    ([Eq(y, C1*sin(x) + C2*cos(x))], y.diff(x, 2) + y, {f(oo): 0}),
    ([Eq(y, C1*sin(k*x) + C2*cos(k*x))], y.diff(x, 2) + k**2*y, {f(0): 0, f(pi): 0}),
    ([Eq(y, C1*exp(x) + C2*exp(-x))], y.diff(x, 2) - y, {f(0): 1, f(oo): 0}),
    ([Eq(y, C1/x + C2*x)], x**2*y.diff(x, 2) + x*y.diff(x) - y, {f(0): 0, f(1): b}),
    ([Eq(y, C1 + C2*log(x))], x*y.diff(x, 2) + y.diff(x), {f(0): 1}),
    ([Eq(y, (C1 + sin(x))/x)], x*y.diff(x) + y - cos(x), {f(0): 2}),
    ([Eq(y, C1*exp(1/x))], x**2*y.diff(x) + y, {f(0): 0, f(-1): 1}),
    ([Eq(y, 1/(-C1 - x))], y.diff(x) - y**2, {f(0): 0}),
    ([Eq(y, C1*x + C1**2)], y - x*y.diff(x) - y.diff(x)**2, {f(0): 1}),
    ([Eq(y**2 + x**2, C1)], y*y.diff(x) + x, {f(0): 2}),
    ([], y.diff(x) - y, {f(0): 1}),
]


@pytest.mark.parametrize('case', range(len(GIVEN)))
@pytest.mark.parametrize('cases', [True, False])
def test_conditions_on_a_given_solution(case: int, cases: bool) -> None:
    solutions, equation, ics = GIVEN[case]
    expected = _outcome(lambda: ivp.apply_conditions(solutions, equation, y, ics, None, cases))
    assert _outcome(lambda: _apply_conditions(solutions, equation, y, ics, None, cases)) == expected


BAD: list[dict[Basic, ExprLike]] = [{f(x): 1}, {Function('z')(0): 1}, {f(0): x}, {f(0): f(1)},
                                    {d(1, 0): 2, f(0): a}, {}]


@pytest.mark.parametrize('case', range(len(BAD)))
def test_the_form_of_the_conditions(case: int) -> None:
    assert _outcome(lambda: _initial_conditions(BAD[case], y)) == \
        _outcome(lambda: ivp.initial_conditions(BAD[case], y))


def test_conditions_on_a_system() -> None:
    t = Symbol('t')
    X, Y = Function('x'), Function('y')
    u, v = X(t), Y(t)
    equations = [u.diff(t) - v, v.diff(t) + k**2*u]
    family = [Eq(u, C1*sin(k*t) + C2*cos(k*t)), Eq(v, C1*k*cos(k*t) - C2*k*sin(k*t))]
    problems: list[dict[Basic, ExprLike]] = [
        {X(0): 1, Y(0): 0}, {X(0): 1}, {X(0): 0, X(pi): 0}, {u.diff(t).subs(t, 0): 1, X(0): a}]
    for ics in problems:
        assert _text(_system_conditions(ics, [u, v])) == _text(ivp.system_conditions(ics, [u, v]))
        expected = _outcome(lambda: ivp.apply_system_conditions([family], equations, [u, v], ics))
        assert _outcome(lambda: _apply_system_conditions([family], equations, [u, v], ics)) == expected
    # a function which is none of the system's
    other: dict[Basic, ExprLike] = {Function('z')(0): 1}
    assert _outcome(lambda: _system_conditions(other, [u, v])) == 'ValueError'


#: equations, with conditions or without, whose answers do not go through the modules of the other areas
SOLVED: list[tuple[Union[Expr, Eq], Optional[dict[Basic, ExprLike]]]] = [
    (y.diff(x, 2) + y, {f(0): 0, d(1, 0): 1}),
    (y.diff(x, 2) + 4*y - sin(x), {f(0): 0, d(1, 0): 0}),
    (y.diff(x) - k*y - exp(x), {f(0): 0}),
    (Eq(y.diff(x, 2), -lam*y), {d(1, 0): 0, d(1, pi): 0}),
    (y.diff(x, 2) + y - f(1), None),
    (y.diff(x) - f(x - 1), {f(0): 1}),
]


@pytest.mark.parametrize('case', range(len(SOLVED)))
def test_solve_ode(case: int) -> None:
    equation, ics = SOLVED[case]
    expected = _outcome(lambda: ode.solve_ode(equation, y, ics=ics))
    assert _outcome(lambda: _solve_ode(equation, y, ics=ics)) == expected


def test_the_unknown_at_other_arguments() -> None:
    assert _check(y.diff(x) - y + x*f(0), Eq(y, C1*(x + 1)), y) is \
        ode.check_ode_solution(y.diff(x) - y + x*f(0), Eq(y, C1*(x + 1)), y)
    s, t, zero = Symbol('s'), Symbol('t'), Integer(0)
    U = Function('u')
    u = U(s, t)
    equation = u.diff(s) + u.diff(t) + u + U(zero, zero)
    for value in (C1*exp(-s) - C1/2, C1*exp(-s) - U(zero, zero), C1*exp(-s) + Rational(1, 2)):
        assert _check_pde(equation, u, value) is pde.check_pde_solution(equation, u, value)
    assert _pdsolve_lie(equation, u) == pde.pdsolve_lie(equation, u) == []
