"""The first order solvers, the explicit forms of implicit solutions and the
reductions of nonlinear equations of the ODE round in the Rust port, against
the Python on the cases of its regression tests
(``solvers/tests/test_ode_round_OA.py`` and ``test_ode_round_OB.py``).

The results are compared as they are printed: the constants have the same
names, and no dummy is left in a solution."""
from __future__ import annotations

from typing import Optional, Sequence, Union

import pytest

from sympy_extras.core import Eq, Expr, Function, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.functions import LambertW, asin, atan, cos, cot, exp, log, sin, sqrt, tan
from sympy_extras.solvers.first_order import (bernoulli_relation, clairaut_ode, completed_solutions, dalembert_ode,
                                              dsolve_first_order, first_order_solutions, higher_degree_ode,
                                              riccati_by_substitution, singular_solutions, solvable_for_x_ode,
                                              solvable_for_y_ode)
from sympy_extras.solvers.implicit_forms import explicit_branches, explicit_forms, holds_wherever_real, real_verdict
from sympy_extras.solvers.nonlinear_ode import dsolve_nonlinear, scaling_symmetry, total_antiderivative
from sympy_extras.solvers.ode import solve_ode

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, C1, NONE = Symbol('x'), Symbol('C1'), Symbol('NONE')
YES, NO = Symbol('yes'), Symbol('no')
y = Function('y')(x)
yp, ypp, yppp = y.diff(x), y.diff(x, 2), y.diff(x, 3)

Result = Union[Basic, Sequence[Basic], bool, None]


def _shown(value: Result) -> str:
    if value is None:
        return str(NONE)
    if isinstance(value, bool):
        return str(true if value else false)
    if isinstance(value, Basic):
        return str(value)
    return str(Tuple(*value))


def _rust(name: str, *args: Basic) -> str:
    return str(rc.logic_call('first_order', [Symbol(name), *args]))


# the new solvers of first_order.py

RELATIONS = [
    yp + y - x*sqrt(y),
    yp - y/x - x**2*y**Rational(2, 3),
    yp - y**2,
    # a parameter named as the constant of the solution
    yp + C1*y - sqrt(y),
]


@pytest.mark.parametrize('case', range(len(RELATIONS)))
def test_bernoulli_relation(case: int) -> None:
    equation = RELATIONS[case]
    assert _rust('bernoulli_relation', equation, y) == _shown(bernoulli_relation(equation, y))


RICCATI = [
    yp + y**2*sin(x) - 2*sin(x)/cos(x)**2,
    yp - y**2/x - log(x)**2/x,
    yp - y**2*exp(x) - 2*exp(-x),
    # rational coefficients: left to riccati_ode
    yp + y**2 - 2/x**2,
]


@pytest.mark.parametrize('case', range(len(RICCATI)))
def test_riccati_by_substitution(case: int) -> None:
    equation = RICCATI[case]
    assert _rust('riccati_by_substitution', equation, y) == _shown(riccati_by_substitution(equation, y))


@pytest.mark.parametrize('case', range(2))
def test_dsolve_first_order_reaches_the_new_methods(case: int) -> None:
    equation = [RELATIONS[0], RICCATI[0]][case]
    assert _rust('dsolve_first_order', equation, y, NO) == _shown(dsolve_first_order(equation, y, False))


CLAIRAUT = [y - x*yp - yp**2, y - x*yp - 1/yp, y - x*yp - sqrt(1 + yp**2)]
LAGRANGE = [y - x*yp**2 - yp, y - 2*x*yp - yp**2]
QUADRATIC = [yp**2 - 4*y, yp**2 + y**2 - 1, x*yp**2 - 2*y*yp + x, yp**3 - 4*x*y*yp + 8*y**2]
SOLVABLE = [y - yp*sin(yp) - cos(yp), y - yp**2 - yp**3, x - y/yp - yp]


@pytest.mark.parametrize('case', range(len(CLAIRAUT)))
def test_clairaut(case: int) -> None:
    assert _rust('clairaut_ode', CLAIRAUT[case], y) == _shown(clairaut_ode(CLAIRAUT[case], y))


@pytest.mark.parametrize('case', range(len(LAGRANGE)))
def test_dalembert(case: int) -> None:
    assert _rust('dalembert_ode', LAGRANGE[case], y) == _shown(dalembert_ode(LAGRANGE[case], y))


@pytest.mark.parametrize('case', range(len(SOLVABLE)))
def test_solvable_for_y_or_x(case: int) -> None:
    equation = SOLVABLE[case]
    assert _rust('solvable_for_y_ode', equation, y) == _shown(solvable_for_y_ode(equation, y))
    assert _rust('solvable_for_x_ode', equation, y) == _shown(solvable_for_x_ode(equation, y))


HIGHER = CLAIRAUT + LAGRANGE + QUADRATIC + [yp - y]


@pytest.mark.parametrize('case', range(len(HIGHER)))
def test_higher_degree(case: int) -> None:
    equation = HIGHER[case]
    assert _rust('higher_degree_ode', equation, y) == _shown(higher_degree_ode(equation, y))
    assert _rust('first_order_solutions', equation, y) == _shown(first_order_solutions(equation, y))


SINGULAR: list[tuple[Expr, list[Basic]]] = [
    (yp**2 - 4*y, [Eq(y, (C1 + x)**2)]),
    (yp**3 - 4*x*y*yp + 8*y**2, [Eq(y, C1*(x - C1)**2)]),
    (x*yp**2 - 2*y*yp + x, [Eq(y, (C1**2 + x**2)/(2*C1))]),
    (yp**2 + y**2 - 1, []),
    (yp - y, []),
]


@pytest.mark.parametrize('case', range(len(SINGULAR)))
def test_singular_solutions(case: int) -> None:
    equation, general = SINGULAR[case]
    expected = singular_solutions(equation, y, general)
    assert _rust('singular_solutions', equation, y, Tuple(*general)) == _shown(expected)


@pytest.mark.parametrize('explicit', [True, False])
def test_completed_solutions(explicit: bool) -> None:
    cases = [(yp - cos(y)**2, [Eq(tan(y), C1 + x)]), (yp**2 - 4*y, [Eq(y, (C1 + 2*x)**2/4)]),
             (ypp - y, [Eq(y, C1*exp(x))])]
    for equation, solutions in cases:
        expected = completed_solutions(equation, solutions, y, explicit)
        found = _rust('completed_solutions', equation, Tuple(*solutions), y, YES if explicit else NO)
        assert found == _shown(expected)


# implicit_forms.py

IMPLICIT = [
    (yp - cos(y)**2, Eq(tan(y), C1 + x)),
    (yp - 1 - y**2, Eq(atan(y), C1 + x)),
    ((1 + x**2)*yp - (1 + y**2), Eq(atan(y), C1 + atan(x))),
    (yp - y/(x*(1 + y)), Eq(y + log(y), C1 + log(x))),
    (yp - exp(-x)*y**2 - y - exp(x), Eq(atan(y*exp(-x)), C1 + x)),
    # stays implicit: sin(C1 + x) solves it only where cos(C1 + x) >= 0
    (yp - sqrt(1 - y**2), Eq(asin(y), C1 + x)),
    # explicit already, and of another order
    (yp - y, Eq(y, C1*exp(x))),
    (ypp - y, Eq(log(y), C1 + x)),
]


@pytest.mark.parametrize('case', range(len(IMPLICIT)))
def test_explicit_forms(case: int) -> None:
    equation, solution = IMPLICIT[case]
    expected = explicit_forms(equation, [solution], y)
    assert _rust('explicit_forms', equation, Tuple(solution), y) == _shown(expected)


def test_unchecked_lower_branch_keeps_the_relation(monkeypatch: pytest.MonkeyPatch) -> None:
    import sympy_extras.solvers.implicit_forms as implicit_forms
    relation, equation = y + log(y) - C1 - log(x), yp - y/(x*(1 + y))
    expected = explicit_branches(relation, equation, y)
    assert expected == [LambertW(C1*x), LambertW(C1*x, -1)]
    assert _rust('explicit_branches', relation, equation, y) == _shown(expected)
    monkeypatch.setattr(implicit_forms, '_LOWER_SAMPLES', 0)
    assert explicit_branches(relation, equation, y) is None
    assert _rust('explicit_branches', relation, equation, y, Integer(0)) == _shown(None)


def test_real_verdicts() -> None:
    lambert = yp - y/(x*(1 + y))
    cases: list[tuple[Expr, Expr]] = [
        (yp - cos(y)**2, atan(C1 + x)), (yp - sqrt(1 - y**2), sin(C1 + x)), (lambert, LambertW(x - 1000, -1)),
        (lambert, LambertW(C1*x, -1)), (lambert, LambertW(C1*x, -1) + 1)]
    verdicts: list[Optional[bool]] = []
    for equation, value in cases:
        verdicts.append(real_verdict(equation, y, value))
        assert _rust('real_verdict', equation, y, value) == _shown(verdicts[-1])
        expected = holds_wherever_real(equation, y, value)
        assert _rust('holds_wherever_real', equation, y, value) == _shown(expected)
    assert verdicts == [True, False, None, True, False]


# nonlinear_ode.py

def test_total_antiderivative() -> None:
    for expression in (y*ypp + yp**2 - 1, y*yppp + 3*yp*ypp, y*ypp - yp**2, ypp - 6*y**2 - x):
        assert _rust('total_antiderivative', expression, y) == _shown(total_antiderivative(expression, y))


def test_scaling_symmetry() -> None:
    for equation in (ypp + 2*yp/x + y**5, ypp + yp/x + exp(y), y*ypp - yp**2 - x*y**2, ypp - 6*y**2 - x,
                     x**2*ypp + x*yp + x*y*yp):
        scaling = scaling_symmetry(equation, y)
        expected = None if scaling is None else Tuple(Symbol(scaling.kind), scaling.weight)
        assert _rust('scaling_symmetry', equation, y) == _shown(expected)


NONLINEAR = [
    y*ypp + yp**2 - 1,
    ypp - yp**2 - 1,
    yppp - ypp**2,
    ypp - y*yp,
    y*ypp - yp**2 - 1,
    ypp + 1/y**2,
    ypp - 2*y**3,
    y*yppp + 3*yp*ypp,
    y*yppp - yp*ypp,
    ypp - (1 + yp**2)**Rational(3, 2),
    x**2*ypp + x*yp + x*y*yp,
    ypp + 2*yp/x + y**5,
    ypp - y**2/x**5,
    ypp + cot(y)*yp**2 + yp/x,
    # no closed form, and a linear equation: nothing
    ypp - 6*y**2 - x,
    ypp + y,
    # a parameter: its cases
    ypp - Symbol('k')*yp**2,
]


@pytest.mark.parametrize('case', range(len(NONLINEAR)))
def test_dsolve_nonlinear(case: int) -> None:
    equation = NONLINEAR[case]
    assert _rust('dsolve_nonlinear', equation, y, YES, YES) == _shown(dsolve_nonlinear(equation, y))


# the chain of solve_ode

CHAIN = [
    yp - cos(y)**2, yp - 1 - y**2, (1 + x**2)*yp - (1 + y**2), yp - y/(x*(1 + y)), yp - exp(-x)*y**2 - y - exp(x),
    yp - sqrt(1 - y**2), RELATIONS[0], RICCATI[0], x*yp - y - sqrt(x**2 + y**2), y + (x*log(y/x) - 2*x)*yp,
] + CLAIRAUT[:2] + LAGRANGE + QUADRATIC + SOLVABLE[1:] + NONLINEAR[:5]


@pytest.mark.parametrize('case', range(len(CHAIN)))
def test_solve_ode(case: int) -> None:
    equation = CHAIN[case]
    expected = solve_ode(equation, y)
    assert _rust('solve_ode', equation, y, Integer(2), YES, YES) == _shown(expected)
