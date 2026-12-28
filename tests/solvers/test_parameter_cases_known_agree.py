"""The Python tests of the cases of the parameters in the solutions of
differential equations and systems (``solvers/_special_values.py``,
``dsolve.py``, ``first_order.py``, ``ode.py``, ``dae.py``,
``linear_systems.py``) and of the solution sets, which check the answers by
substitution, run with the functions of the Rust port."""
from __future__ import annotations

from types import ModuleType
from typing import Any, Callable, Optional

import pytest

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol, Tuple
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import besselj, sqrt
from sympy_extras.interop import from_sympy, to_sympy
from sympy_extras.matrices import ExprMatrix
from sympy_extras.sets import Complexes
from sympy_extras.solvers.dae import DAESolution
from sympy_extras.solvers.linear_systems import LinearSystemSolution, cyclic_reduction
from sympy_extras.solvers.tests import (test_dae_native, test_dsolve_native, test_first_order_native,
                                        test_kovacic_native, test_linear_systems_native, test_ode,
                                        test_ode_native, test_ode_special_values, test_solveset_native)
from ..conftest import load

rc = load("sympy_extras_rs.core")


def _call(group: str, name: str, *args: Any) -> Any:
    found = rc.logic_call(group, [Symbol(name), *args])
    return None if str(found) == 'NONE' else found


def _flag(b: bool) -> Symbol:
    return Symbol('yes' if b else 'no')


def _solve_ode(equation: Any, y: Any, degree: int = 2, check: bool = True, special_values: bool = True) -> list[Any]:
    return list(_call('first_order', 'solve_ode', equation, y, Integer(degree), _flag(check),
                      _flag(special_values)).args)


def _dsolve(equation: Any, y: Any) -> list[Any]:
    return list(_call('first_order', 'dsolve', equation, y).args)


def _check(equation: Any, solution: Any, y: Any) -> Optional[bool]:
    found = _call('first_order', 'check_ode_solution', equation, solution, y, _flag(True))
    return None if found is None else str(found).lower() == 'true'


def _riccati(equation: Any, y: Any) -> Any:
    return _call('first_order', 'riccati_ode', equation, y, _flag(True))


def _first_order(equation: Any, y: Any) -> Any:
    return _call('first_order', 'dsolve_first_order', equation, y, _flag(True))


def _solution_cases(solutions: list[Any], equation: Any, y: Any, solve: Callable[[Any], list[Any]]) -> Any:
    # the solutions at a point of these tests do not depend on it
    found = _call('first_order', 'solution_cases', Tuple(*solutions), equation, y, Tuple(*solve(equation)))
    return None if found is None else list(found.args)


def _matrix(m: Optional[ExprMatrix]) -> Any:
    return Symbol('NONE') if m is None else Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _read(t: Any) -> ExprMatrix:
    return ExprMatrix(int(t.args[0]), int(t.args[1]), list(t.args[2].args))


def _exponential(M: ExprMatrix, x: Symbol) -> ExprMatrix:
    return _read(_call('systems', 'matrix_exponential', _matrix(M), x))


def _dsolve_dae(A: ExprMatrix, B: ExprMatrix, f: Optional[ExprMatrix], x: Symbol) -> DAESolution:
    found = _call('systems', 'dsolve_dae', _matrix(A), _matrix(B), _matrix(f), x)
    return DAESolution(_read(found.args[0]), list(found.args[1].args), int(found.args[2]))


def _dsolve_system(A: ExprMatrix, x: Symbol, b: Optional[ExprMatrix] = None) -> LinearSystemSolution:
    fundamental, particular, complete, reduced = _call('systems', 'dsolve_system', _matrix(A), x, _matrix(b)).args
    return LinearSystemSolution(_read(fundamental), None if str(particular) == 'NONE' else _read(particular),
                                None if str(complete) == 'NONE' else str(complete).lower() == 'true',
                                cyclic_reduction(A, x) if str(reduced).lower() == 'true' else None)


def _solveset(relation: Any, x: Any, domain: Any = Complexes, generic: bool = False) -> Any:
    return rc.logic_call('transcendental', [Symbol('solveset'), relation, x, domain, _flag(generic)])


def _sympy_solve_ode(equation: Any, y: Any, **options: Any) -> list[Any]:
    return [to_sympy(s) for s in _solve_ode(from_sympy(equation), from_sympy(y), **options)]


NAMES: list[tuple[ModuleType, dict[str, Any], list[str]]] = [
    (test_dsolve_native, {'dsolve': _dsolve},
     ['test_explicit_solutions_and_branches_of_first_order_equations',
      'test_undetermined_coefficients_with_parameters']),
    (test_first_order_native, {'riccati_ode': _riccati, 'dsolve_first_order': _first_order},
     ['test_riccati_particular_solution_is_not_the_general_one',
      'test_riccati_solution_at_cancelling_hypergeometric_parameters',
      'test_implicit_solutions_get_cases_of_the_parameters']),
    (test_ode_native, {'solve_ode': _solve_ode, 'check_ode_solution': _check},
     ['test_solutions_with_cases_are_checked_by_branch', 'test_implicit_solutions_get_cases_of_the_parameters']),
    (test_kovacic_native, {'solution_cases': _solution_cases}, ['test_implicit_solution_at_the_point_is_inverted']),
    (test_ode, {'solve_ode': _sympy_solve_ode}, ['test_bernoulli_solution_valid_where_its_base_is_positive']),
    (test_ode_special_values, {'solve_ode': _sympy_solve_ode},
     ['test_each_branch_gets_the_cases', 'test_riccati_point_solved_through_the_basis_of_dsolve_linear',
      'test_linear_equation_whose_solution_at_the_point_is_implicit',
      'test_double_root_where_the_coefficient_of_the_solved_parameter_vanishes',
      'test_double_root_under_a_root_of_a_reducible_discriminant',
      'test_resonance_found_within_the_budget_of_the_cases',
      'test_double_root_on_a_quadratic_split_over_a_real_field', 'test_euler_double_root_at_irrational_values',
      'test_euler_resonance_at_a_rational_function_of_a_parameter', 'test_euler_resonances_with_three_parameters',
      'test_triple_root_of_a_fourth_order_equation_within_the_budget',
      'test_euler_resonance_at_irrational_values']),
    (test_dae_native, {'matrix_exponential': _exponential, 'dsolve_dae': _dsolve_dae},
     ['test_matrix_exponential_where_two_eigenvalues_meet',
      'test_dsolve_dae_at_the_special_values_of_a_parameter']),
    (test_linear_systems_native, {'dsolve_system': _dsolve_system},
     ['test_dsolve_system_at_the_special_values_of_a_parameter',
      'test_dsolve_system_euler_system_where_two_exponents_meet',
      'test_dsolve_system_two_parameters_where_two_eigenvalues_meet',
      'test_dsolve_system_derogatory_constant_matrix_with_parameters',
      'test_dsolve_system_resonance_on_a_line_of_two_parameters']),
    (test_solveset_native, {'solveset': _solveset},
     ['test_parametric_roots_at_a_pole_are_conditional', 'test_real_logarithms_need_positive_arguments',
      'test_poles_which_together_cancels_are_not_solutions',
      'test_exponential_equations_over_the_complex_numbers', 'test_logarithmic_equations_over_the_complex_numbers',
      'test_lambert_equation_with_a_negative_exponent', 'test_tangent_does_not_take_its_asymptotic_values',
      'test_factors_divided_by_may_vanish', 'test_lambert_equation_whose_divisors_vanish',
      'test_inner_equations_of_periodic_functions_have_all_their_solutions',
      'test_images_with_a_pole_at_an_integer_omit_it',
      'test_real_solutions_of_periodic_functions_of_nonlinear_arguments_are_real',
      'test_numerator_free_of_the_unknown_may_vanish',
      'test_real_images_with_their_poles_omitted_stay_solved']),
]
CASES = [(module, functions, name) for module, functions, names in NAMES for name in names]


@pytest.mark.parametrize('case', range(len(CASES)), ids=[name[5:] for _, _, name in CASES])
def test_known(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    module, functions, name = CASES[case]
    for key, function in functions.items():
        assert hasattr(module, key)
        monkeypatch.setattr(module, key, function)
    getattr(module, name)()


def test_bessel_solution_is_proved() -> None:
    # None before b78feeae: the residual is first tried by the normal forms with its symbols positive
    x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
    y = Function('y')(x)
    solution = sqrt(x)*x**(-a/2)*besselj(a/2 - Rational(1, 2), sqrt(b)*x)
    assert _check(x*y.diff(x, 2) + a*y.diff(x) + b*x*y, Eq(y, solution), y) is True


def test_case_from_one_of_the_branches_at_the_point() -> None:
    # separable at k = 0 with two branches: the case of the branch 1/sqrt(...) is the one nearest to it (6b0d06d5)
    x, k, C1 = Symbol('x'), Symbol('k'), Symbol('C1')
    y = Function('y')(x)
    equation = y.diff(x) + 2*k*x*y - y**3/x
    solution = _solve_ode(equation, y)[0]
    for value in (Integer(0), Integer(1)):
        at = solution.rhs.subs(k, value)
        assert at.has(C1) and not at.has(nan, zoo)
        assert _check(equation.subs(k, value), Eq(y, at), y) is True
