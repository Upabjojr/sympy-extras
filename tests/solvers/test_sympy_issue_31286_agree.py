"""The bugs of sympy/sympy#31286 (the solvers of SymPy) in the Rust port:
the tests of ``sympy_extras/solvers/tests/test_sympy_issue_31286.py`` run
with the functions of the port, whose results are also compared with those
of the Python functions; the values of the isolated roots, the enclosures
of the inverse functions, and the names of the constants."""
from __future__ import annotations

import re
from typing import Callable, Optional, Union

import mpmath
import pytest

from sympy_extras.assumptions.intervals import evaluate
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Expr, Function, Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import mpf_to_fraction
from sympy_extras.core.expr import as_expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.numbers import number_from_fraction
from sympy_extras.core.relational import Eq
from sympy_extras.functions import acos, acosh, acot, asin, asinh, atanh, cot, coth, exp, log
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import Set
from sympy_extras.solvers.charpit import check_complete_integral, complete_integral
from sympy_extras.solvers.first_order import chini_ode, dsolve_first_order, lagrange_ode
from sympy_extras.solvers.isolation import TranscendentalRoot
from sympy_extras.solvers.ode import check_ode_solution, solve_ode
from sympy_extras.solvers.pde import pdsolve_lie
from sympy_extras.solvers.recurr import rsolve_linear
from sympy_extras.solvers.tests import test_sympy_issue_31286 as known

from ..conftest import load

rc = load("sympy_extras_rs.core")
NONE, YES = Symbol('NONE'), Symbol('yes')
x, y = Symbol('x'), Symbol('y')
f = Function('f')(x)


def norm(value: object) -> str:
    """The printed value without the numbers of the dummies."""
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(value))


def call(group: str, *args: Basic) -> Optional[Basic]:
    found = rc.logic_call(group, list(args))
    assert isinstance(found, Basic)
    return None if found == NONE else found


def same(found: Optional[Basic], expected: Optional[Basic], what: object) -> Optional[Basic]:
    """The result of the port, equal to the Python one."""
    assert norm(found) == norm(expected), what
    return found


def items(found: Optional[Basic], expected: Optional[list[Basic]], what: object) -> Optional[list[Basic]]:
    same(found, None if expected is None else Tuple(*expected), what)
    return None if found is None else list(found.args)


def the_solve(equation: Union[Expr, Boolean], unknown: Symbol, domain: Set) -> Optional[Basic]:
    found = call('assume_solve', Tuple(equation), Tuple(unknown), Tuple(), domain, Symbol('False'), Symbol('formula'))
    expected = solve(equation, unknown, domain=domain)
    return same(found, expected, equation)


def the_check(equation: Expr, solution: Basic, g: AppliedUndef) -> Optional[bool]:
    found = call('first_order', Symbol('check_ode_solution'), equation, solution, g, YES)
    value = None if found is None else found == true
    assert value is check_ode_solution(equation, solution, g), (equation, solution)
    return value


def the_recurrence(equation: Expr, unknown: AppliedUndef,
                   init: Optional[dict[AppliedUndef, Union[Expr, int]]] = None) -> Optional[Basic]:
    given: Basic = NONE if init is None else Tuple(*[Tuple(k, v) for k, v in init.items()])
    found = call('recurr', Symbol('rsolve_linear'), equation, unknown, given, Integer(0), Integer(0), Integer(6))
    return same(found, rsolve_linear(equation, unknown, init), equation)


def the_chini(equation: Expr, g: AppliedUndef) -> Optional[Basic]:
    return same(call('first_order', Symbol('chini_ode'), equation, g), chini_ode(equation, g), equation)


def the_lagrange(equation: Expr, g: AppliedUndef) -> Optional[list[Basic]]:
    return items(call('first_order', Symbol('lagrange_ode'), equation, g), lagrange_ode(equation, g), equation)


def the_solutions(equation: Expr, g: AppliedUndef) -> Optional[list[Basic]]:
    found = call('first_order', Symbol('solve_ode'), equation, g, Integer(2), YES, YES)
    return items(found, list(solve_ode(equation, g)), equation)


def the_complete_integral(equation: Expr, u: AppliedUndef) -> Optional[Basic]:
    return same(call('systems', Symbol('complete_integral'), equation, u), complete_integral(equation, u), equation)


def the_complete_check(equation: Expr, u: AppliedUndef, solution: Basic) -> bool:
    value = call('systems', Symbol('check_complete_integral'), equation, u, solution) == true
    assert value is check_complete_integral(equation, u, solution)
    return value


def the_reductions(equation: Expr, u: AppliedUndef) -> Optional[list[Basic]]:
    found = call('systems', Symbol('pdsolve_lie'), equation, u, Integer(2), YES)
    return items(found, list(pdsolve_lie(equation, u)), equation)


REPLACED: dict[str, Callable[..., object]] = {
    'solve': the_solve, 'check_ode_solution': the_check, 'rsolve_linear': the_recurrence, 'chini_ode': the_chini,
    'lagrange_ode': the_lagrange, 'solve_ode': the_solutions, 'complete_integral': the_complete_integral,
    'check_complete_integral': the_complete_check, 'pdsolve_lie': the_reductions}
KNOWN: list[str] = [
    'test_v3_negative_base_over_the_reals', 'test_v3_negative_base_without_or_with_many_solutions',
    'test_s8_periods_of_the_inner_sine', 'test_s8_even_inner_functions_keep_both_roots',
    'test_s8_lambert_of_an_even_power', 'test_o9_solution_for_positive_x_only', 'test_o9_solutions_for_every_x',
    'test_r7_denominators_of_the_coefficients', 'test_r9_parameter_named_as_a_constant',
    'test_chini_parameter_named_as_the_constant', 'test_lagrange_parameter_named_as_that_of_the_solution',
    'test_solve_ode_parameter_named_as_a_constant_keeps_its_case',
    'test_complete_integral_parameter_named_as_a_constant', 'test_pdsolve_lie_variable_named_as_the_invariant']


@pytest.mark.parametrize('name', KNOWN)
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for function, replacement in REPLACED.items():
        monkeypatch.setattr(known, function, replacement)
    getattr(known, name)()


@pytest.mark.parametrize('equation, expected', [
    (2*x + asin(x) - Rational(5, 2), '0.79252819703823768335430982164'),
    ((x + 2)*asin(x) - Rational(1, 10), '0.048789921259155554373119138188'),
    (asinh(exp(1/x)) - Rational(1, 10), '-0.43460895756305426479000864033')])
def test_value_of_a_root_of_an_inverse_function(equation: Expr, expected: str) -> None:
    # ValueError: the sign near the root was not certified
    found = the_solve(equation, x, Reals)
    assert found is not None
    [root] = found.args
    if not isinstance(root, TranscendentalRoot):
        # (asinh(exp(1/x)) = 1/10 is solved exactly, 1/log(sinh(1/10)), since the solvers round, task TE)
        exact = as_expr(root)
        assert exact.is_number
        with mpmath.workdps(40):
            assert abs(mpmath.mpf(str(exact.evalf(28))) - mpmath.mpf(expected)) < mpmath.mpf(10)**-25
        return
    value = rc.logic_call('isolation', [Symbol('approximation'), root, Integer(100)])
    assert value == number_from_fraction(root.approximation(100))
    with mpmath.workdps(40):
        assert abs(mpmath.mpf(value.p)/value.q - mpmath.mpf(expected)) < mpmath.mpf(10)**-25


def endpoint(value: object) -> str:
    m = mpmath.mpf(value)
    if mpmath.isinf(m):
        return 'oo' if m > 0 else '-oo'
    return str(number_from_fraction(mpf_to_fraction(m)))


HALF, THIRD = Rational(1, 2), Rational(1, 3)
BOXES: list[tuple[Expr, Expr]] = [
    (THIRD, HALF), (-HALF, HALF), (HALF, Integer(2)), (Integer(-1), Integer(1)), (Integer(1), Integer(3)),
    (Integer(-3), Integer(-2)), (Integer(0), HALF), (-HALF, Integer(0)), (Integer(0), Integer(0)),
    (Integer(1), Integer(1)), (Integer(4), Integer(5)), (-HALF, -THIRD)]


@pytest.mark.parametrize('g', [asin, acos, acot, cot, coth, asinh, acosh, atanh], ids=lambda g: str(g.__name__))
def test_enclosures_of_the_inverse_functions(g: Callable[[Expr], Expr]) -> None:
    # None was returned for these functions
    for lo, hi in BOXES:
        enclosure = evaluate(g(x), {x: (lo, hi)})
        expected = None if enclosure is None else Tuple(Symbol(endpoint(enclosure.a)), Symbol(endpoint(enclosure.b)))
        found = call('intervals', Symbol('evaluate'), g(x), Tuple(Tuple(x, lo, hi)))
        assert str(found) == str(expected), (g(x), lo, hi)


def test_parameters_named_as_the_constants_of_first_order_equations() -> None:
    C1, C2 = Symbol('C1'), Symbol('C2')
    equations: list[Expr] = [f.diff(x) - C1*f, f.diff(x) - C1*f - x, f.diff(x) - C1*f - C2, f.diff(x) - C1*f**2,
                             f.diff(x) - f/x - C2*x, f.diff(x) - sqrt(C1)*x]
    for equation in equations:
        found = call('first_order', Symbol('dsolve_first_order'), equation, f, YES)
        same(found, dsolve_first_order(equation, f), equation)


def test_a_constant_logarithm_is_no_composition() -> None:
    # x**2 > log(2 + sqrt(5)) was solved for t = x**2 without end: the stack of the port overflowed
    bound = log(2 + sqrt(5))
    for equation in (x**2 > bound, x**2 >= bound, x**4 < exp(2)):
        found = call('assume_solve', Tuple(equation), Tuple(x), Tuple(), Reals, Symbol('False'), Symbol('formula'))
        assert isinstance(found, Set) and not isinstance(found, ConditionSet), equation
        for k in range(-3, 4):
            assert found.contains(Integer(k)) == equation.subs(x, k), (equation, k)


def test_solutions_checked_at_negative_x() -> None:
    solutions: list[tuple[Expr, Basic]] = [
        (f.diff(x) - sqrt(x**2), Eq(f, x*sqrt(x**2)/2 + 1)), (f.diff(x) - sqrt(x**2), Eq(f**2, x**4/4)),
        (f.diff(x) - 2*x, Eq(f, x**2)), (f.diff(x)*x - f, Eq(f, sqrt(x**2))), (f.diff(x)**2 - x**2, Eq(f, x**2/2))]
    for equation, solution in solutions:
        the_check(equation, solution, f)
