"""The gaps round (task SR, equations with radicals) and known bugs batch 39
(group B) in the Rust port: the Python regression tests, which check the
answers by substitution and numerically, run with the functions of the port in
the place of the Python ones, and the answers of the two compared on the same
inputs."""
from __future__ import annotations

import re
from types import ModuleType
from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras._special_values import _windows
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import (Derivative, Eq, Float, I, Integer, Lambda, Ne, Rational, Symbol, Tuple, eq, false,
                               lt, nan, ne, oo, sqrt, sympify, true, zoo)
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Subs
from sympy_extras.core.limits import limit
from sympy_extras.core.logic import Boolean
from sympy_extras.core.tests import test_known_bugs_39 as core_bugs
from sympy_extras.functions import cos, exp, re as real_part, sin
from sympy_extras.functions.elementary.miscellaneous import max_, min_
from sympy_extras.functions.special.bessel import besseli, bessely
from sympy_extras.functions.special.struve import struveh, struvel
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.steps import (DeterminantSteps, Step, determinant_steps, echelon_steps, inverse_steps,
                                         rref_steps, solve_steps)
from sympy_extras.matrices.tests import test_known_bugs_39 as matrix_bugs
from sympy_extras.sets import Complexes, Reals, Set
from sympy_extras.solvers.radical_equations import eliminate, radical_tower, radical_values
from sympy_extras.solvers.solvers import (Solution, radical_condition, radical_degree_values, solve_equation,
                                          solve_system)
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.tests import test_conditional_roots as conditional
from sympy_extras.solvers.tests import test_gaps_SR as radicals
from sympy_extras.solvers.tests import test_known_bugs_39 as solver_bugs
from sympy_extras.solvers.tests import test_solveset_native as native
from sympy_extras.solvers.tests import test_sympy_issue_31275_sweep_v216_v311 as sweep

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, a, b = Symbol('x'), Symbol('y'), Symbol('a'), Symbol('b')
r, p = Symbol('r', real=True), Symbol('p', positive=True)
R = Rational

Statements = Union[Basic, Sequence[Basic]]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python ones

def _call(group: str, *args: Basic) -> Basic:
    if any(argument.has(Float) for argument in args):
        found = rc.logic_call('with_floats', [Symbol(group), *args])
    else:
        found = rc.logic_call(group, list(args))
    assert isinstance(found, Basic)
    return found


def _optional(group: str, *args: Basic) -> Optional[Basic]:
    found = _call(group, *args)
    return None if found == NONE else found


def _flag(value: bool) -> Boolean:
    return true if value else false


def _items(given: Optional[Statements]) -> Tuple:
    if given is None:
        return Tuple()
    return Tuple(given) if isinstance(given, Basic) else Tuple(*given)


def _solve(statements: Statements, unknowns: Optional[Statements] = None, assumptions: Optional[Statements] = None,
           domain: Optional[Set] = None, cases: bool = False) -> Basic:
    return _call('assume_solve', _items(statements), NONE if unknowns is None else _items(unknowns),
                 _items(assumptions), NONE if domain is None else domain, _flag(cases), Symbol('formula'))


def _solveset(relation: Basic, unknown: Symbol, domain: Set) -> Basic:
    return _call('transcendental', Symbol('solveset'), relation, unknown, domain)


def _solve_equation(f: Expr, unknown: Symbol, cases: bool = True, lead_cases: bool = True) -> Optional[list[Basic]]:
    assert cases or lead_cases
    op = ('equation' if lead_cases else 'generic') if cases else 'candidates'
    found = _optional('solve', Symbol(op), f, unknown)
    return None if found is None else list(found.args)


def _solve_system(equations: Sequence[Expr], unknowns: Sequence[Symbol]) -> Optional[list[dict[Basic, Basic]]]:
    found = _optional('solve', Symbol('system'), Tuple(*equations), Tuple(*unknowns), false)
    return None if found is None else [{pair.args[0]: pair.args[1] for pair in s.args} for s in found.args]


def _radical_condition(f: Expr, unknown: Symbol, v: Expr, real: bool = False) -> Optional[Basic]:
    return _optional('solve', Symbol('radical_condition'), f, unknown, v, _flag(real))


def _radical_degree_values(f: Expr, unknown: Symbol) -> list[tuple[Basic, Basic]]:
    found = _call('solve', Symbol('radical_degree_values'), f, unknown)
    return [(pair.args[0], pair.args[1]) for pair in found.args]


def _eq(lhs: Union[Basic, int], rhs: Union[Basic, int]) -> Basic:
    return _call('eq', sympify(lhs), sympify(rhs))


def _ne(lhs: Union[Basic, int], rhs: Union[Basic, int]) -> Basic:
    return _call('ne', sympify(lhs), sympify(rhs))


# ---------------------------------------------------------------------------
# the regression tests of the Python

PORT: Final[dict[str, Callable[..., object]]] = {
    'solve': _solve, 'solveset': _solveset, 'solve_equation': _solve_equation, 'solve_system': _solve_system,
    'radical_condition': _radical_condition, 'radical_degree_values': _radical_degree_values, 'eq': _eq, 'ne': _ne}


def _tests(module: ModuleType, *names: str) -> list[tuple[ModuleType, str]]:
    """The tests of the module with these names, all of them when none is
    given."""
    return [(module, name) for name in names or tuple(name for name in vars(module) if name.startswith('test_'))]


KNOWN: Final[list[tuple[ModuleType, str]]] = [
    *_tests(radicals), *_tests(solver_bugs), *_tests(core_bugs, 'test_nan_equals_nothing'),
    *_tests(conditional, 'test_radicals', 'test_roots_which_positive_parameters_refute',
            'test_solveset_lists_no_conditional_root'),
    *_tests(native, 'test_unsolved_relations_are_condition_sets', 'test_relations_solved_by_the_inequality_solver'),
    *_tests(sweep, 'test_principal_roots_of_opposite_half_planes')]


@pytest.mark.parametrize('module, name', KNOWN, ids=[f"{m.__name__.rsplit('.', 1)[1]}-{name}" for m, name in KNOWN])
def test_known(module: ModuleType, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for function, port in PORT.items():
        if function in vars(module):
            monkeypatch.setattr(module, function, port)
    vars(module)[name]()


# ---------------------------------------------------------------------------
# the answers of the two compared

def _text(f: Callable[[], object]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


EQUATIONS: Final[list[Expr]] = [
    sqrt(x) + sqrt(x + a) - 1, sqrt(x) + sqrt(x + 1) - a, sqrt(x + a) - sqrt(x) - b, sqrt(x) + sqrt(x + r) - 1,
    sqrt(x + sqrt(x)) - 2, sqrt(x - sqrt(x + 1)) - 1, (x + sqrt(x))**R(1, 3) - 2, sqrt(x) + sqrt(x + sqrt(x)) - 2,
    sqrt(x + sqrt(x)) - a, sqrt(x) + sqrt(1/x) - 2, sqrt(x) - x + a, sqrt(x) - a*x - 1, sqrt(x) - sqrt(x - 1) - a,
    a*sqrt(x) + b, sqrt(x) + sqrt(x + p) - 3, sqrt(x - a) - sqrt(x)/2,
    2*x/(3*sqrt(1/(x*a))) - a*y - b]


@pytest.mark.parametrize('case', range(len(EQUATIONS)))
def test_radical_equations(case: int) -> None:
    f = EQUATIONS[case]
    assert _text(lambda: _solve_equation(f, x)) == _text(lambda: solve_equation(f, x))
    assert _text(lambda: _solve_equation(f, x, lead_cases=False)) == _text(
        lambda: solve_equation(f, x, lead_cases=False))
    assert _text(lambda: _radical_degree_values(f, x)) == _text(lambda: radical_degree_values(f, x))
    for domain in (Complexes, Reals):
        assert _text(lambda: _solveset(Eq(f, 0), x, domain)) == _text(lambda: solveset(Eq(f, 0), x, domain)), domain


ROOTS: Final[list[tuple[Expr, Expr]]] = [
    (sqrt(x) + sqrt(x + a) - 1, (a - 1)**2/4), (sqrt(x) + sqrt(x + r) - 1, (r - 1)**2/4),
    (sqrt(x) + sqrt(x + a) - 1, a), (sqrt(x) + sqrt(x + 1) - a, ((a**2 - 1)/(2*a))**2),
    (sqrt(x) - x + a, a + (1 + sqrt(4*a + 1))/2), (sqrt(x) - x + a, a + (1 - sqrt(4*a + 1))/2),
    (sqrt(x + a) - sqrt(x) - b, (a - b**2)**2/(4*b**2)), (sqrt(x + sqrt(x)) - 2, R(9, 2) - sqrt(17)/2),
    ((x + a)**R(1, 3) + sqrt(x + a) - 2, 1 - a), (x - a, a)]


def _python_radical_values(f: Expr, v: Expr) -> Optional[Basic]:
    tower = radical_tower(f, x)
    elimination = None if tower is None else eliminate(tower)
    found = None if elimination is None else radical_values(elimination, v)
    if elimination is None or found is None:
        return None
    return Tuple(Tuple(*[Integer(q) for q in elimination.tower.indices]), Tuple(elimination.eliminant),
                 Tuple(*found.values), Tuple(*found.bases), Tuple(*[_flag(c) for c in found.principal]),
                 Tuple(*found.subresultants), Tuple(*found.poles))


@pytest.mark.parametrize('case', range(len(ROOTS)))
def test_values_and_conditions_of_the_radicals(case: int) -> None:
    f, v = ROOTS[case]
    assert _text(lambda: _optional('solve', Symbol('radical_values'), f, x, v)) == _text(
        lambda: _python_radical_values(f, v))
    for real in (False, True):
        assert _text(lambda: _radical_condition(f, x, v, real)) == _text(lambda: radical_condition(f, x, v, real)), real


def _solutions(found: Union[list[Solution], list[dict[Basic, Basic]], None]) -> Optional[list[list[tuple[str, str]]]]:
    """(the order of the unknowns in a solution is not compared)"""
    return None if found is None else [sorted((str(k), str(v)) for k, v in s.items()) for s in found]


def test_nested_values_of_a_system_are_denested() -> None:
    # (1 - sqrt(3/2 - sqrt(5)/2) is 3/2 - sqrt(5)/2)
    systems: list[list[Expr]] = [[sqrt(x) + y - 1, sqrt(y) + x - 1], [sqrt(x) + y - 2, sqrt(y) + x - 2]]
    for system in systems:
        found, wanted = _solve_system(system, [x, y]), solve_system(system, [x, y])
        assert _solutions(found) == _solutions(wanted), system


HIDDEN: Final[Expr] = as_expr((1 + I)**2 - 2*I)
CIRCLE: Final[Expr] = as_expr(sin(a)**2 + cos(a)**2 - 1)


def test_hidden_zeros() -> None:
    relations: list[Boolean] = [
        Eq(HIDDEN*x - 1, 0), Eq(HIDDEN*x, 0), Eq(CIRCLE*x**2 + x - 1, 0), Eq((x**2 - 4)/(CIRCLE*x**2 + x - 2), 0),
        Eq(CIRCLE*x + b, 0), Eq((x - 1)/(HIDDEN*x + 1), 0), HIDDEN*x**2 + x - 1 > 0, Eq(CIRCLE*x/(x - 1), 0)]
    for relation in relations:
        for domain in (Complexes, Reals):
            assert _text(lambda: _solveset(relation, x, domain)) == _text(lambda: solveset(relation, x, domain)), (
                relation, domain)


def test_relations_sent_to_the_inequality_solver() -> None:
    relations: list[Boolean] = [
        x**2/4 - cos(x) >= 0, Ne(x*exp(x), 1), sin(x) > 0, x + cos(x) < 1, x*exp(x) < 1, sin(x) < a]
    for relation in relations:
        assert _text(lambda: _solveset(relation, x, Reals)) == _text(lambda: solveset(relation, x, Reals)), relation


def test_front_end() -> None:
    for f in (sqrt(x) + sqrt(x + a) - 1, sqrt(x) - a*x - 1, sqrt(x + sqrt(x)) - 2):
        for domain in (None, Reals):
            assert _text(lambda: _solve(f, x, domain=domain)) == _text(lambda: solve(f, x, domain=domain)), (f, domain)


def test_nan_in_relations() -> None:
    values: list[Expr] = [nan, x, r, Integer(1), oo, -oo, zoo, x + 1]
    for left in values:
        for right in values:
            assert _eq(left, right) == eq(left, right) and _ne(left, right) == ne(left, right), (left, right)


def test_nodes_which_a_substitution_does_not_change() -> None:
    nodes: list[Basic] = [
        Derivative(x**2, x), Derivative(x**2, x) + y, Derivative(x**2*y, x), Subs(x**2, x, 2), Subs(x**2 + y, x, 2),
        Lambda(x, x**2), core_bugs.f(2*x).diff(x)]
    rules: list[dict[Basic, Basic]] = [{}, {y: Integer(1)}, {y: Integer(3)}]
    for node in nodes:
        for rule in rules:
            pairs = Tuple(*[Tuple(k, v) for k, v in rule.items()])
            assert _text(lambda: _call('xreplace_evaluated', node, pairs)) == _text(
                lambda: node._xreplace_evaluated(rule)), (node, rule)


# (the helpers of the Struve functions: ported with functions/special/_tractable.py and core/gruntz.py, area limits)
def test_struve_tails() -> None:
    d = exp(-x)
    cases: list[Expr] = [
        x**2*exp(x)*((struvel(0, x - d) - besseli(0, x - d)) - (struvel(0, x) - besseli(0, x))),
        exp(x)*((struvel(2, x - d) - besseli(2, x - d)) - (struvel(2, x) - besseli(2, x))),
        exp(x)*((struveh(2, x - d) - bessely(2, x - d)) - (struveh(2, x) - bessely(2, x)))]
    for e in cases:
        assert _call('series', Symbol('limit'), e, x, oo, Symbol('+')) == limit(e, x, oo), e


def test_windows_of_the_real_part_of_a_parameter() -> None:
    conditions: list[Boolean] = [
        lt(max_(0, real_part(a)), min_(1, real_part(a) + 1)), lt(max_(0, a), min_(1, a + 1)),
        lt(real_part(a + b), 1), lt(real_part(a), real_part(b))]
    for condition in conditions:
        found = _call('special_values', Symbol('windows'), Tuple(condition), Tuple(a, b))
        assert {w.args[0]: (float(str(w.args[1])), float(str(w.args[2]))) for w in found.args} == _windows(
            [condition], [a, b]), condition


# ---------------------------------------------------------------------------
# the elimination steps of matrices of floats

def _matrix(m: ExprMatrix) -> Tuple:
    return Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _encoded(found: Union[list[Step], DeterminantSteps]) -> Tuple:
    if isinstance(found, DeterminantSteps):
        return Tuple(_encoded(list(found.steps)), Integer(found.exchanges), Tuple(*found.diagonal), found.value)
    return Tuple(*[Tuple(Symbol(str(s.operation)), _matrix(s.matrix)) for s in found])


def test_steps_of_floats_pivot_by_modulus() -> None:
    real = ExprMatrix.from_rows([[Float(v) for v in row] for row in matrix_bugs.ROWS])
    turned = ExprMatrix.from_rows([[(1 + I)*Float(v) for v in row] for row in matrix_bugs.ROWS])
    exact = ExprMatrix.from_rows([[1, 2, 0], [3, 4, 1], [5, 0, 2]])
    mixed = ExprMatrix.from_rows([[Float(0.5), a, Integer(1)], [Float(2.0), Integer(1), a], [Integer(1), a, a]])
    column = ExprMatrix.column([Float(0.5), Float(1.0), Float(2.0)])
    for m in (real, turned, exact, mixed):
        found = {
            'echelon_steps': echelon_steps(m), 'rref_steps': rref_steps(m), 'inverse_steps': inverse_steps(m)}
        for name, steps in found.items():
            assert str(_call('matfunctions', Symbol(name), _matrix(m))) == str(_encoded(steps)), (name, m)
        assert str(_call('matfunctions', Symbol('determinant_steps'), _matrix(m))) == str(
            _encoded(determinant_steps(m))), m
        assert str(_call('matfunctions', Symbol('solve_steps'), _matrix(m), _matrix(column))) == str(
            _encoded(solve_steps(m, column))), m
    # (the exchange of the second step: the entry of the first two rows is the residue -4.6e-17)
    operations = [str(step.args[0]) for step in _call('matfunctions', Symbol('solve_steps'), _matrix(turned),
                                                      _matrix(column)).args]
    assert any('<->' in operation for operation in operations)
