"""The step forms, the distributional quadratures, the Laplace transform
method and the ODE round of ``dsolve`` (tasks OC of the round and
sympy/sympy#32046) in the Rust port: the Python regression tests run with
the functions of the port, each result compared with the one of the Python
function, and further right-hand sides, transforms and equations compared
one by one."""
from __future__ import annotations

import re
from types import ModuleType
from typing import Any, Callable, Mapping, Optional, Sequence, TypeVar, Union

import pytest

from sympy_extras.core import Eq, Float, Function, Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, diff
from sympy_extras.core.logic import true
from sympy_extras.core.numbers import GoldenRatio, pi
from sympy_extras.functions import (Abs, DiracDelta, Heaviside, Max, Min, Piecewise, cos, exp, log, sign,
                                    sin)
from sympy_extras.functions.elementary.piecewise import piecewise_fold
from sympy_extras.integrals.integral import Integral
from sympy_extras.solvers import distributional, laplace_ode
from sympy_extras.solvers.dsolve import dsolve
from sympy_extras.solvers.ode import check_ode_solution, solve_ode
from sympy_extras.solvers.tests import test_ode_round_OC as steps
from sympy_extras.solvers.tests import test_sympy_issue_32046_a as issue

from ..conftest import load

rc = load("sympy_extras_rs.core")
NONE, YES = Symbol('NONE'), Symbol('yes')
x, s, t = Symbol('x'), Symbol('s'), Symbol('t')
y = Function('y')(x)
u, v = Function('u')(t), Function('v')(t)
T = TypeVar('T')
Conditions = Mapping[Basic, ExprLike]


def norm(value: object) -> str:
    """The printed value without the numbers of the dummies."""
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(value))


def call(name: str, *args: Basic) -> Optional[Basic]:
    """The result of the port, on arguments which may have floats."""
    found = rc.logic_call('floats', [Symbol('first_order'), Symbol(name), *args])
    assert isinstance(found, Basic)
    return None if found == NONE else found


class _Reference:
    """The Python functions are patched by those which compare: while one of
    them runs, the functions it calls (itself, when it recurses) are the
    Python ones."""

    def __init__(self) -> None:
        self.running: bool = False

    def value(self, function: Callable[[], T]) -> T:
        outer = self.running
        self.running = True
        try:
            return function()
        finally:
            self.running = outer


REFERENCE = _Reference()


def same(found: Optional[Basic], expected: Optional[Basic], what: object) -> None:
    assert norm(found) == norm(expected), what


def the_expression(name: str, expected: Optional[Expr], *args: Basic) -> Optional[Expr]:
    """The expression (or ``None``) of the port, equal to the Python one."""
    found = call(name, *args)
    same(found, expected, (name, args))
    assert found is None or isinstance(found, Expr)
    return found


def the_equations(name: str, expected: Sequence[Eq], *args: Basic) -> list[Eq]:
    """The list of equations of the port, equal to the Python one."""
    found = call(name, *args)
    assert found is not None
    same(found, Tuple(*expected), (name, args))
    return [e for e in found.args if isinstance(e, Eq)]


def conditions(ics: Optional[Conditions]) -> Tuple:
    return Tuple(*[Tuple(k, to_expr(value)) for k, value in ics.items()]) if ics is not None else Tuple()


python_step_form = distributional.step_form
python_step_antiderivative = distributional.step_antiderivative
python_in_family = distributional.in_family
python_distributional_check = distributional.distributional_check
python_dsolve_laplace = laplace_ode.dsolve_laplace
python_dsolve_laplace_system = laplace_ode.dsolve_laplace_system
python_laplace_transform_steps = laplace_ode.laplace_transform_steps
python_inverse_laplace_rational = laplace_ode.inverse_laplace_rational


def the_step_form(e: Expr, z: Symbol) -> Optional[distributional.StepForm]:
    if REFERENCE.running:
        return python_step_form(e, z)
    expected = REFERENCE.value(lambda: python_step_form(e, z))
    fields = None if expected is None else Tuple(
        Tuple(*expected.points), Tuple(*expected.pieces),
        Tuple(*[Tuple(m.point, Integer(m.order), m.weight) for m in expected.masses]))
    same(call('step_form', e, z), fields, e)
    return expected


def the_step_antiderivative(e: Expr, z: Symbol) -> Optional[Expr]:
    if REFERENCE.running:
        return python_step_antiderivative(e, z)
    return the_expression('step_antiderivative', REFERENCE.value(lambda: python_step_antiderivative(e, z)), e, z)


def the_distributional_check(equation: Expr, solution: Expr, f: AppliedUndef, after: Optional[Expr] = None
                             ) -> Optional[bool]:
    if REFERENCE.running:
        return python_distributional_check(equation, solution, f, after)
    expected = REFERENCE.value(lambda: python_distributional_check(equation, solution, f, after))
    found = call('distributional_check', equation, solution, f, NONE if after is None else after)
    value = None if found is None else found == true
    assert value is expected, (equation, solution)
    return value


def the_inverse(R: Expr, z: Symbol, w: Symbol) -> Optional[Expr]:
    if REFERENCE.running:
        return python_inverse_laplace_rational(R, z, w)
    expected = REFERENCE.value(lambda: python_inverse_laplace_rational(R, z, w))
    return the_expression('inverse_laplace_rational', expected, R, z, w)


def the_laplace(equation: Basic, f: AppliedUndef, ics: Optional[Conditions] = None) -> Optional[Eq]:
    if REFERENCE.running:
        return python_dsolve_laplace(equation, f, ics)
    expected = REFERENCE.value(lambda: python_dsolve_laplace(equation, f, ics))
    found = call('dsolve_laplace', equation, f, conditions(ics))
    same(found, expected, equation)
    assert found is None or isinstance(found, Eq)
    return found


def the_laplace_system(equations: Sequence[Basic], functions: Sequence[AppliedUndef],
                       ics: Optional[Conditions] = None) -> Optional[list[Eq]]:
    if REFERENCE.running:
        return python_dsolve_laplace_system(equations, functions, ics)
    expected = REFERENCE.value(lambda: python_dsolve_laplace_system(equations, functions, ics))
    found = call('dsolve_laplace_system', Tuple(*equations), Tuple(*functions), conditions(ics))
    same(found, None if expected is None else Tuple(*expected), equations)
    return None if found is None else [e for e in found.args if isinstance(e, Eq)]


def the_solutions(equation: Union[Expr, Eq], f: AppliedUndef, *options: Any, **named: Any) -> list[Eq]:
    # (the options: solve_ode calls itself with them for the special values of the parameters)
    if REFERENCE.running:
        return solve_ode(equation, f, *options, **named)
    assert not options and not named
    return the_equations('solve_ode', REFERENCE.value(lambda: solve_ode(equation, f)), equation, f, Integer(2), YES,
                         YES)


def the_check(equation: Expr, solution: Basic, f: AppliedUndef, *options: Any, **named: Any) -> Optional[bool]:
    if REFERENCE.running:
        return check_ode_solution(equation, solution, f, *options, **named)
    assert not options and not named
    expected = REFERENCE.value(lambda: check_ode_solution(equation, solution, f))
    found = call('check_ode_solution', equation, solution, f, YES)
    value = None if found is None else found == true
    assert value is expected, (equation, solution)
    return value


def the_dsolve(equation: Basic, f: AppliedUndef) -> list[Eq]:
    if REFERENCE.running:
        return dsolve(equation, f)
    return the_equations('dsolve', REFERENCE.value(lambda: dsolve(equation, f)), equation, f)


def the_fold(e: Expr) -> Expr:
    expected = piecewise_fold(e)
    found = rc.logic_call('piecewise_fold', [e])
    assert isinstance(found, Expr)
    same(found, expected, e)
    return found


#: the tests of the module, and the functions which they import themselves
STEP_TESTS: list[str] = sorted(name for name in dir(steps) if name.startswith('test_'))
IMPORTED: dict[str, Callable[..., object]] = {
    'sympy_extras.solvers.ode.solve_ode': the_solutions,
    'sympy_extras.solvers.ode.check_ode_solution': the_check,
    'sympy_extras.solvers.distributional.step_form': the_step_form,
    'sympy_extras.solvers.distributional.step_antiderivative': the_step_antiderivative,
    'sympy_extras.solvers.distributional.distributional_check': the_distributional_check,
    'sympy_extras.solvers.laplace_ode.dsolve_laplace': the_laplace,
    'sympy_extras.solvers.laplace_ode.dsolve_laplace_system': the_laplace_system,
    'sympy_extras.solvers.laplace_ode.inverse_laplace_rational': the_inverse}


def run(module: ModuleType, name: str) -> None:
    """The test ``name`` of the module."""
    test: Callable[[], None] = vars(module)[name]
    test()


@pytest.mark.parametrize('name', STEP_TESTS)
def test_known_steps(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for path, function in IMPORTED.items():
        monkeypatch.setattr(path, function)
    monkeypatch.setattr(steps, 'piecewise_fold', the_fold)
    run(steps, name)


@pytest.mark.parametrize('name', [
    'test_df5_df13_zeros_of_algebraic_factors', 'test_df8_factorable_with_an_unsolved_factor',
    'test_df10_factor_without_zeros', 'test_df1_integrating_factor_of_x', 'test_dh5_float_coefficients',
    'test_dh11_resonance_with_hidden_zeros'])
def test_known_dsolve(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(issue, 'dsolve', the_dsolve)
    monkeypatch.setattr(issue, 'check_ode_solution', the_check)
    run(issue, name)


a, b = Symbol('a'), Symbol('b')
STEPS: list[Expr] = [
    Heaviside(x - 1)*x**2, Heaviside(1 - x), Heaviside(x**2 - 1), sign(x**2 - 2), Abs(x**2 - 1), Abs(x - a),
    Heaviside(x - a), Heaviside(x - a)*Heaviside(x - a - 1), Heaviside(x - a)*Heaviside(x - b), Max(x, 1, x**2),
    Min(x, 0) + Max(x, 2), exp(Abs(x)), Abs(x)*sign(x - 1), DiracDelta(3 - 2*x), DiracDelta(x**2 - 1),
    x**2*DiracDelta(x - 1, 2), cos(x)*DiracDelta(x - pi, 1) + DiracDelta(x - pi, 1), DiracDelta(x)*DiracDelta(x - 1),
    exp(DiracDelta(x)), Heaviside(x)*DiracDelta(x), x*Abs(x)*DiracDelta(x, 1), Abs(sin(x)),
    Piecewise((x, x < 0), (x**2, x < 1), (Integer(1), True)), Piecewise((x, a > 0), (Abs(x), True)),
    Piecewise((Integer(1), x < a), (Integer(0), True)), Integral(Heaviside(x), x)]


@pytest.mark.parametrize('e', STEPS, ids=str)
def test_step_forms(e: Expr) -> None:
    assert distributional.has_steps(e, x)
    the_step_form(e, x)
    the_step_antiderivative(e, x)
    for like in (Heaviside(x), Abs(x), Max(x, 0)):
        the_expression('in_family', python_in_family(e, x, like), e, x, like)


@pytest.mark.parametrize('e', [
    Heaviside(t - 1)*t + DiracDelta(t - 2, 1) + sin(t), Heaviside(t + 1), exp(-t)*cos(2*t)*t, Max(1 - t, 0),
    t**2*exp(a*t)*sin(3*t + 1), DiracDelta(t) + DiracDelta(t, 2), Piecewise((t, t < 1), (exp(t), True)), log(t),
    Abs(t - 2)*sign(t - 3), Heaviside(t - a)], ids=str)
def test_laplace_transforms(e: Expr) -> None:
    expected = python_laplace_transform_steps(e, t, s)
    same(call('laplace_transform_steps', e, t, s),
         None if expected is None else Tuple(*[Tuple(p, r) for p, r in expected]), e)


@pytest.mark.parametrize('R', [
    1/(s**2 + a*s), (s**4 + 1)/(s**2 + 1)**2, 1/(s**2 + 2*s + 5), s, Integer(3), 1/(s**2 - a),
    (s + a)/(s*(s + 1)**3)], ids=str)
def test_inverse_laplace_transforms(R: Expr) -> None:
    the_inverse(R, s, t)


def test_laplace_equations() -> None:
    the_laplace(u.diff(t, 2) + a*u.diff(t) - Heaviside(t - 1), u)
    the_laplace(Eq(u.diff(t) + u, Abs(t - 1)), u, {u.subs(t, 0): b})
    the_laplace(u.diff(t, 3) - u - sin(t), u, {u.subs(t, 0): 1})
    # no linear equation with constant coefficients
    assert the_laplace(u.diff(t) + t*u - 1, u) is None
    assert the_laplace(u.diff(t) + u**2, u) is None
    # the name C1 is taken
    the_laplace(u.diff(t) + Symbol('C1')*u, u)
    the_laplace_system([u.diff(t, 2) - v, v.diff(t) + u - DiracDelta(t)], [u, v], {v.subs(t, 0): 2})


C1, C2 = Symbol('C1'), Symbol('C2')


@pytest.mark.parametrize('equation, solution, after', [
    (y.diff(x) + y - Heaviside(x), C1*exp(-x) + (1 - exp(-x))*Heaviside(x), None),
    (y.diff(x) + y - Heaviside(x), C1*exp(-x) + Heaviside(x), None),
    (y.diff(x) + y - Heaviside(x), C1*exp(-x) + 1 - exp(-x), Integer(0)),
    (y.diff(x, 2) - DiracDelta(x - a), C1 + C2*x + (x - a)*Heaviside(x - a), None),
    (y.diff(x, 2) - DiracDelta(x - a), C1 + C2*x + x*Heaviside(x - a), None),
    (y.diff(x) - sign(y), x, None), (y.diff(x)**2 - 1, Abs(x), None)], ids=str)
def test_distributional_checks(equation: Expr, solution: Expr, after: Optional[Expr]) -> None:
    the_distributional_check(equation, solution, y, after)


d = diff(y, x)


@pytest.mark.parametrize('equation', [
    # products of factors
    (x + y)*d, (y**2 - x**2)*d/(y - x)**2, (y**3 - x)*(d - y), (y**2 + 1)*(d - x), sin(y)*(d - 1), exp(y)*d - y*exp(y),
    (d - y)*(d - sin(x*y) - cos(y)), d*(d*y - x), (d - 1)**2*(y - x),
    # integrating factors of x and of y
    cos(y)*d + sin(y)/x + sin(x), (x*y**2 + exp(y))*d + y**3/2 + y,
    2*x*y + (y**2 - 3*x**2)*d, (3*x*y + y**2) + (x**2 + x*y)*d,
    # the sign of x in a homogeneous equation
    x*d - y - sqrt(x**2 + y**2), x*d - y + sqrt(x**2 - y**2),
    # resonance at a root whose polynomial is a hidden zero
    y.diff(x, 2) - d - y - exp(GoldenRatio*x), y.diff(x, 2) - 2*d - y - x*exp(x/(sqrt(2) - 1)),
    y.diff(x, 2) - 2*d - y - exp((1 + sqrt(2))*x)*cos(sqrt(3)*x),
    # floats
    d + Float(0.5)*y, y.diff(x, 2) + Float(1.5)*y, y.diff(x, 2) - d - Float(1.0)*y, y.diff(x, 2) + Float(4)*y - x,
    y.diff(x, 2) + Float('0.25', 30)*d, d - Float(2.0)*y**2,
    # steps
    d + y - Heaviside(x - 1), y.diff(x, 2) + y - sign(x), y.diff(x, 2) + 4*y - DiracDelta(x - pi),
    x*d + y - Max(x, 1), d - Piecewise((Integer(1), x < 0), (x, x < Rational(1, 2)), (Integer(0), True))], ids=str)
def test_dsolve(equation: Expr) -> None:
    the_dsolve(equation, y)
