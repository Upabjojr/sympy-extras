"""The systems of ordinary differential equations of the ODE round (task OF
and sympy/sympy#32046, group B) in the Rust port: the Python regression
tests, which check the answers by substitution, run with the functions of
:mod:`~sympy_extras.solvers.linear_systems` and
:mod:`~sympy_extras.solvers.ode_systems` of the port, and the answers
compared with the Python ones."""
from __future__ import annotations

import re
from types import ModuleType
from typing import Callable, Mapping, Optional, Sequence

import pytest

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.functions import cos, exp, log, sin, sqrt, tan
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.solvers import linear_systems, ode_systems
from sympy_extras.solvers.linear_systems import LinearSystemSolution, cyclic_reduction
from sympy_extras.solvers.tests import test_ode_round_OF, test_sympy_issue_32046_b
from ..conftest import load

rc = load("sympy_extras_rs.core")

_NONE = Symbol('NONE')


def _call(name: str, *args: Basic) -> Basic:
    try:
        found = rc.logic_call('systems', [Symbol(name), *args])
    except NotImplementedError as e:
        if 'not ported' in str(e):
            pytest.skip(str(e)[:100])
        raise
    assert isinstance(found, Basic)
    return found


def _flag(b: bool) -> Symbol:
    return Symbol('yes' if b else 'no')


def _truth(b: Basic) -> Optional[bool]:
    return None if b == _NONE else str(b).lower() == 'true'


def _written(m: Optional[ExprMatrix]) -> Basic:
    return _NONE if m is None else Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _expr(e: Basic) -> Expr:
    assert isinstance(e, Expr)
    return e


def _equation(e: Basic) -> Eq:
    assert isinstance(e, Eq)
    return e


def _read(m: Basic) -> ExprMatrix:
    rows, cols, entries = m.args
    return ExprMatrix(int(str(rows)), int(str(cols)), [_expr(e) for e in entries.args])


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python ones

def _dsolve_system(A: ExprMatrix, x: Symbol, b: Optional[ExprMatrix] = None) -> LinearSystemSolution:
    fundamental, particular, complete, reduced = _call('dsolve_system', _written(A), x, _written(b)).args
    return LinearSystemSolution(_read(fundamental), None if particular == _NONE else _read(particular),
                                _truth(complete), cyclic_reduction(A, x) if _truth(reduced) else None)


def _dsolve_linear_system(A: ExprMatrix, x: Symbol) -> list[ExprMatrix]:
    return [_read(m) for m in _call('dsolve_linear_system', _written(A), x).args]


def _solve_ode_system(equations: Sequence[Basic], functions: Optional[Sequence[AppliedUndef]] = None,
                      special_values: bool = True, ics: Optional[Mapping[Basic, Expr]] = None) -> list[list[Eq]]:
    conditions = _NONE if ics is None else Tuple(*[Tuple(key, value) for key, value in ics.items()])
    found = _call('solve_ode_system', Tuple(*equations), _NONE if functions is None else Tuple(*functions),
                  _flag(special_values), conditions)
    return [[_equation(s) for s in family.args] for family in found.args]


def _check_ode_system(equations: Sequence[Basic], family: Sequence[Eq],
                      functions: Optional[Sequence[AppliedUndef]] = None) -> Optional[bool]:
    return _truth(_call('check_ode_system', Tuple(*equations), Tuple(*family),
                        _NONE if functions is None else Tuple(*functions)))


def _polynomial_first_integrals(field: Sequence[Expr], variables: Sequence[Symbol], degree: int) -> list[Expr]:
    found = _call('polynomial_first_integrals', Tuple(*field), Tuple(*variables), Integer(degree))
    return [_expr(e) for e in found.args]


# ---------------------------------------------------------------------------
# the Python regression tests

_OF: list[str] = ['test_real_fundamental_matrix_of_a_real_system',
                  'test_real_forms_keep_the_cases_of_the_parameters', 'test_coefficients_which_are_not_rational',
                  'test_first_order_linear_systems_as_equations', 'test_parameters_get_their_cases',
                  'test_higher_order_and_implicit_forms', 'test_differential_algebraic_systems',
                  'test_underdetermined_and_malformed_systems', 'test_coefficients_which_are_not_rational_as_equations',
                  'test_triangular_nonlinear_systems', 'test_constants_of_independent_components_are_apart',
                  'test_rotationally_symmetric_planar_system', 'test_first_integrals_of_planar_systems',
                  'test_rigid_body', 'test_polynomial_first_integrals', 'test_check_ode_system']
_GROUP_B: list[str] = ['test_check_ode_system_every_family', 'test_check_ode_system_not_solved',
                       'test_check_ode_system_positive_axis_only', 'test_system_initial_conditions',
                       'test_system_conditions_cases_and_free_constants']
_REGRESSIONS: list[tuple[ModuleType, str]] = [(test_ode_round_OF, name) for name in _OF] \
    + [(test_sympy_issue_32046_b, name) for name in _GROUP_B]


@pytest.mark.parametrize('module, name', _REGRESSIONS, ids=[name for _, name in _REGRESSIONS])
def test_python_regression_tests(module: ModuleType, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ported: dict[str, Callable[..., object]] = {
        'dsolve_system': _dsolve_system, 'solve_ode_system': _solve_ode_system,
        'check_ode_system': _check_ode_system, 'polynomial_first_integrals': _polynomial_first_integrals}
    for function, replacement in ported.items():
        if hasattr(module, function):
            monkeypatch.setattr(module, function, replacement)
    getattr(module, name)()


# ---------------------------------------------------------------------------
# the answers of the two ports

t = Symbol('t')
a, b, k = Symbol('a'), Symbol('b'), Symbol('k')
C1 = Symbol('C1')
x, y, z = Function('x')(t), Function('y')(t), Function('z')(t)
u, v, w = Symbol('u'), Symbol('v'), Symbol('w')
E = ExprMatrix.from_rows


def _same(found: object, expected: object) -> None:
    """The same text, the numbers of the dummies apart."""
    def text(value: object) -> str:
        return re.sub(r'\b_([a-zA-Z]+)(_\d+)?\b', r'\1', str(value))
    assert text(found) == text(expected)


_MATRICES: list[tuple[ExprMatrix, Optional[ExprMatrix]]] = [
    (E([[0, 1], [-1, 0]]), None),
    (E([[1, -1], [1, 1]]), None),
    (E([[0, -1, 0], [1, 0, 0], [1, 0, 1]]), None),
    (E([[0, 1], [-1, 0]])/t, None),
    (E([[0, a], [-a, 0]]), None),
    (E([[0, 1], [-1, 0]]), ExprMatrix.column([0, cos(t)])),
    (E([[0, 1], [-1, 0]]), ExprMatrix.column([tan(t), 0])),
    (E([[0, 1], [-k**2, 0]]), None),
    (E([[cos(t), 0], [1, 1]]), None),
    (E([[0, cos(t)], [-cos(t), 0]]), None),
    (E([[exp(t), exp(t)], [exp(t), -exp(t)]]), None),
    (E([[1/(2*sqrt(t)), 0], [1, 0]]), None),
    (E([[1, sin(t)], [0, 1]]), None),
    (E([[cos(t), 0], [1, 0]]), ExprMatrix.column([exp(sin(t)), t])),
]


@pytest.mark.parametrize('case', range(len(_MATRICES)))
def test_dsolve_system_agrees(case: int) -> None:
    A, forcing = _MATRICES[case]
    found, expected = _dsolve_system(A, t, forcing), linear_systems.dsolve_system(A, t, forcing)
    _same(found.fundamental, expected.fundamental)
    _same(found.particular, expected.particular)
    assert found.complete is expected.complete
    assert (found.reduction is None) == (expected.reduction is None)
    if forcing is None:
        _same(_dsolve_linear_system(A, t), linear_systems.dsolve_linear_system(A, t))


_SYSTEMS: list[tuple[list[Eq], list[AppliedUndef]]] = [
    ([Eq(x.diff(t), y), Eq(y.diff(t), -x)], [x, y]),
    ([Eq(x.diff(t), 2*x + y), Eq(y.diff(t), 2*y + z), Eq(z.diff(t), 2*z)], [x, y, z]),
    ([Eq(x.diff(t), -2*x + y + 2*exp(-t)), Eq(y.diff(t), x - 2*y + 3*t)], [x, y]),
    ([Eq(t*x.diff(t), 3*x - 2*y), Eq(t*y.diff(t), 2*x - 2*y)], [x, y]),
    ([Eq(t*x.diff(t), y), Eq(t*y.diff(t), -x)], [x, y]),
    ([Eq(x.diff(t), a*x + y), Eq(y.diff(t), b*y)], [x, y]),
    ([Eq(x.diff(t, 2), -2*x + y), Eq(y.diff(t, 2), x - 2*y)], [x, y]),
    ([Eq(x.diff(t, 2), y), Eq(y.diff(t), x)], [x, y]),
    ([Eq(x.diff(t, 2) + x - y, 0), Eq(y.diff(t, 2) + y, sin(2*t))], [x, y]),
    ([Eq(x.diff(t) + y.diff(t), t), Eq(x.diff(t) - y.diff(t), x)], [x, y]),
    ([Eq(x.diff(t) + y, 0), Eq(x + y.diff(t), 0)], [x, y]),
    ([Eq(x.diff(t), y), Eq(x, sin(t))], [x, y]),
    ([Eq(x.diff(t) + y, 0), Eq(x + y, exp(t))], [x, y]),
    ([Eq(x.diff(t), y), Eq(y.diff(t), z), Eq(x + y + z, 0)], [x, y, z]),
    ([Eq(x.diff(t), t*y), Eq(y, x)], [x, y]),
    ([Eq(x.diff(t) + y.diff(t), x), Eq(x.diff(t) + y.diff(t), y)], [x, y]),
    ([Eq(x.diff(t, 2) + y.diff(t), 0), Eq(x.diff(t) + y, 0)], [x, y]),
    ([Eq(x.diff(t), cos(t)*y), Eq(y.diff(t), -cos(t)*x)], [x, y]),
    ([Eq(x.diff(t), x/(2*sqrt(t))), Eq(y.diff(t), x)], [x, y]),
    ([Eq(x.diff(t), cos(t)*x), Eq(y.diff(t), x + y)], [x, y]),
    ([Eq(x.diff(t), x**2), Eq(y.diff(t), y + x)], [x, y]),
    ([Eq(x.diff(t), x), Eq(y.diff(t), x*y**2)], [x, y]),
    ([Eq(x.diff(t), x*y), Eq(y.diff(t), y**2)], [x, y]),
    ([Eq(x.diff(t), t*x**2), Eq(y.diff(t), x)], [x, y]),
    ([Eq(x.diff(t), x**2), Eq(y.diff(t), -y**2)], [x, y]),
    ([Eq(x.diff(t), -y + x*(1 - x**2 - y**2)), Eq(y.diff(t), x + y*(1 - x**2 - y**2))], [x, y]),
    ([Eq(x.diff(t), x - x*y), Eq(y.diff(t), -y + x*y)], [x, y]),
    ([Eq(x.diff(t), y), Eq(y.diff(t), -x**3)], [x, y]),
    ([Eq(x.diff(t), y*z), Eq(y.diff(t), -x*z), Eq(z.diff(t), -k**2*x*y)], [x, y, z]),
]


@pytest.mark.parametrize('case', range(len(_SYSTEMS)))
def test_solve_ode_system_agrees(case: int) -> None:
    equations, functions = _SYSTEMS[case]
    _same(_solve_ode_system(equations, functions), ode_systems.solve_ode_system(equations, functions))


def test_errors_agree() -> None:
    shifted = Function('x')(t + 1)
    malformed: list[tuple[list[Eq], list[AppliedUndef]]] = [
        ([Eq(x.diff(t), y)], [x, y]), ([Eq(x.diff(t), shifted)], [x, shifted]), ([], [])]
    for equations, functions in malformed:
        for solve in (_solve_ode_system, ode_systems.solve_ode_system):
            with pytest.raises(ValueError):
                solve(equations, functions)
    for check in (_check_ode_system, ode_systems.check_ode_system):
        # (a family of another function is no solution)
        assert check([Eq(x.diff(t), x)], [Eq(z, C1)]) is False


def test_polynomial_first_integrals_agree() -> None:
    fields: list[tuple[list[Expr], list[Symbol], int]] = [
        ([v*w, -u*w, -k**2*u*v], [u, v, w], 2), ([u, v], [u, v], 3), ([v, -u], [u, v], 4),
        ([v*w, -u*w, -2*u*v], [u, v, w], 2), ([a*v*w, b*u*w, k*u*v], [u, v, w], 2),
        ([v, -Rational(3, 2)*u], [u, v], 2)]
    for field, variables, degree in fields:
        _same(_polynomial_first_integrals(field, variables, degree),
              ode_systems.polynomial_first_integrals(field, variables, degree))


def test_check_ode_system_agrees() -> None:
    system = [Eq(x.diff(t), y), Eq(y.diff(t), -x)]
    right = [Eq(x, C1*sin(t)), Eq(y, C1*cos(t))]
    wrong = [Eq(x, C1*sin(t)), Eq(y, C1*sin(t))]
    logarithm = [Eq(x.diff(t), log(t**2)), Eq(y.diff(t), 1)]
    cases: list[tuple[list[Eq], list[Eq], Optional[bool]]] = [
        (system, right, True), (system, wrong, False), (system, right + wrong, False),
        (system, right + right, True), (system, right + right[:1], None),
        (system, [Eq(3*x, 3*C1*sin(t)), right[1]], True), (system, [Eq(C1*sin(t), x), right[1]], True),
        (system, [Eq(x**2, C1), right[1]], None),
        (logarithm, [Eq(x, 2*t*log(t) - 2*t), Eq(y, t)], None),
        (logarithm, [Eq(x, t*log(t**2) - 2*t), Eq(y, t)], True)]
    for equations, family, expected in cases:
        assert _check_ode_system(equations, family) is expected
        assert ode_systems.check_ode_system(equations, family) is expected
