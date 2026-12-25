"""The tests of :mod:`sympy_extras.solvers.lie` on published symmetries
(issue #76: compound arguments of arbitrary functions, coupled systems,
symbolic powers) and those of :mod:`~sympy_extras.solvers.undefinedpartials`
run with the functions of the Rust port."""
from __future__ import annotations

from typing import Any, Optional

import pytest

from sympy_extras.core import Expr, Function, Integer, Symbol, Tuple, diff, expand
from sympy_extras.core.basic import Basic
from sympy_extras.solvers.lie import JetSpace, Symmetry, infinitesimal_condition, leading_derivatives, symmetries
from sympy_extras.solvers.tests import test_lie_known as known
from ..conftest import load

rc = load("sympy_extras_rs.core")


def _listed(e: Any) -> Tuple:
    return Tuple(*e) if isinstance(e, (list, tuple)) else Tuple(e)


def _check_symmetry(equations: Any, functions: Any, field: Symmetry) -> bool:
    return bool(rc.logic_call('lie', [Symbol('check'), _listed(equations), _listed(functions),
                                      Tuple(*field.xi, *field.eta)]))


def _condition(equations: Any, functions: Any, field: Symmetry) -> list[Expr]:
    return list(rc.logic_call('lie', [Symbol('condition'), _listed(equations), _listed(functions),
                                      Tuple(*field.xi, *field.eta)]).args)


def _system(equations: Any, functions: Any) -> tuple[list[Any], ...]:
    found = rc.logic_call('lie', [Symbol('system'), _listed(equations), _listed(functions)])
    return tuple(list(part.args) for part in found.args)


class _Field:
    def __init__(self, generator: str) -> None:
        self._generator = generator

    def generator(self) -> str:
        return self._generator


def _symmetries(equations: Any, functions: Any, degree: int = 2) -> list[_Field]:
    found = rc.logic_call('lie', [Symbol('symmetries'), _listed(equations), _listed(functions), Integer(degree),
                                  Tuple(), Symbol('True')])
    return [_Field(str(s.args[2])) for s in found.args]


def _leading(jets: JetSpace, equations: list[Expr]) -> dict[Symbol, Expr]:
    found = rc.logic_call('lie', [Symbol('leading'), Tuple(*equations), Tuple(*jets.functions)])
    return {pair.args[0]: pair.args[1] for pair in found.args}


def _ode_solution(equation: Expr, solution: Basic, y: Expr) -> Optional[bool]:
    found = str(rc.logic_call('first_order', [Symbol('check_ode_solution'), equation, solution, y, Symbol('yes')]))
    return None if found == 'NONE' else found.lower() == 'true'


def _pde_solution(equation: Expr, u: Expr, value: Expr) -> bool:
    return bool(rc.logic_call('systems', [Symbol('check_pde_solution'), equation, u, value]))


NAMES = ['test_issue_76_published_generators', 'test_coupled_systems', 'test_powers_with_symbolic_exponents',
         'test_functions_of_several_compound_arguments', 'test_leading_derivatives_of_a_coupled_system',
         'test_leading_derivative_inside_a_partial_derivative', 'test_scalings_of_a_system_are_found',
         'test_infinitesimal_condition_of_an_arbitrary_function',
         'test_determining_system_with_an_arbitrary_function',
         'test_solutions_with_functions_of_several_compound_arguments']


@pytest.mark.parametrize('name', NAMES)
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for key, function in {'check_symmetry': _check_symmetry, 'infinitesimal_condition': _condition,
                          'determining_system': _system, 'symmetries': _symmetries, 'leading_derivatives': _leading,
                          'check_ode_solution': _ode_solution, 'check_pde_solution': _pde_solution,
                          '_check_face': lambda cases: None}.items():
        assert hasattr(known, key)
        monkeypatch.setattr(known, key, function)
    getattr(known, name)()


def test_partials_of_undefined_functions() -> None:
    f, g, x, z = known.f, known.g, known.x, known.z
    expressions: list[Expr] = [f(x + z, x*z), f(x*z, x*z), f(x + z, x), f(x, x), f(g(x*z), z), f(g(x + z, x), x - z)]
    for e in expressions:
        for first, second in [([x, z], [z, x]), ([x, x, z], [z, x, x]), ([x, z, z], [z, x, z])]:
            value, other = e, e
            for s1, s2 in zip(first, second):
                value, other = diff(value, s1), diff(other, s2)
            back, difference = rc.logic_call('lie', [Symbol('partials'), Tuple(value, other), Tuple()]).args
            assert difference == 0
            _, difference = rc.logic_call('lie', [Symbol('partials'), Tuple(value, back), Tuple()]).args
            assert difference == 0


def test_leading_derivatives_agree() -> None:
    a, v, r, x, t = known.a, known.v, known.r, known.x, known.t
    jets = JetSpace([v, r])
    eqs = [jets.to_jet(e) for e in [v.diff(t) + v*v.diff(x) - a*r.diff(x),
                                    r*(v.diff(x) + 1) + r.diff(t) + v*r.diff(x)]]
    for given in [eqs, [eqs[1]], [eqs[0], 2*eqs[0]]]:
        found, expected = _leading(jets, given), leading_derivatives(jets, given)
        assert list(found) == list(expected)
        assert all(expand(found[s] - expected[s]) == 0 for s in found)


def test_radial_gas_dynamics_of_issue_79() -> None:
    # the heuristic gcd of the eliminated conditions ran out of memory in the Python
    r, g, p0, t = Symbol('r'), Symbol('g'), Symbol('p0'), known.t
    rho, v, p = (Function(name)(r, t) for name in ('rho', 'u', 'p'))
    eqs: list[Expr] = [rho.diff(t) + v*rho.diff(r) + rho*(v.diff(r) + 2*v/r),
                       v.diff(t) + v*v.diff(r) + p0*p.diff(r)/rho,
                       p.diff(t) + v*p.diff(r) + g*p*(v.diff(r) + 2*v/r)]
    expected = symmetries(eqs, [rho, v, p])
    assert len(expected) == 4
    assert [s.generator() for s in _symmetries(eqs, [rho, v, p])] == [s.generator() for s in expected]
    for field in expected:
        assert _check_symmetry(eqs, [rho, v, p], field)
    other = Symmetry(expected[0].jets, [r, Integer(0)], [Integer(0)]*3)
    assert not _check_symmetry(eqs, [rho, v, p], other)
    found, wanted = _condition(eqs, [rho, v, p], other), infinitesimal_condition(eqs, [rho, v, p], other)
    assert [str(c) for c in found] == [str(c) for c in wanted]
