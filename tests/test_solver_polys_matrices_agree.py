"""The Python regression tests of the fixes of the solvers, polynomials and
matrices ed74592f, 68e37f1e, e26d7263 and a4575f5c (the degenerate values of
the formulas of Cardano and Ferrari, the vanishing leading coefficients, the
square roots in inequalities, the parser of ``Piecewise`` and ``ITE``, the
units of large regulators), which check the answers by substitution or
numerically, run with the functions of the Rust port in the place of the
Python ones; and the answers of the two compared."""
from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import sympy_extras.functions as fn
from sympy_extras.core import Function, I, Integer, Rational, Symbol, Tuple, expand, oo, sqrt
from sympy_extras.core.logic import false, true
from sympy_extras.interop import from_sympy, to_sympy
from sympy_extras.matrices import ExprMatrix

from .conftest import load
from .solvers import test_parameter_cases_known_agree as odes
from .test_ported_regressions_agree import (_all, _Case, _call, _eigenvalues, _matrix, _matrix_cases, _matrices, _numbers, _pair,
                                            _read, _roots, _solve)
from .test_ported_sums_agree import _HYPER, _ZEROS

rc = load("sympy_extras_rs.core")
x, y, z, a, b = (Symbol(name) for name in 'x y z a b'.split())


# ---------------------------------------------------------------------------
# polynomials, parsing

def _multiplicities(found: Any) -> dict[Any, int]:
    return {r: int(m) for r, m in (pair.args for pair in found.args)}


def _generic_roots(f: Any, *gens: Any) -> dict[Any, int]:
    return _multiplicities(rc.logic_call('polyroots', [Symbol('generic_roots'), f, Tuple(*gens)]))


def _formula_degeneracies(f: Any, *gens: Any) -> list[Any]:
    return list(rc.logic_call('polyroots', [Symbol('formula_degeneracies'), f, Tuple(*gens)]).args)


def _roots_cases(f: Any, *gens: Any) -> list[Any]:
    found = rc.logic_call('polyroots', [Symbol('roots_cases'), f, Tuple(*gens)])
    return [SimpleNamespace(condition=condition, roots=_multiplicities(roots),
                            point={point.args[0]: point.args[1]} if isinstance(point, Tuple) else {})
            for condition, roots, point in (case.args for case in found.args)]


def _factor_zeros(g: Any, symbols: Any, deadline: Any) -> list[dict[Any, Any]]:
    found = rc.logic_call('special_values', [Symbol('factor_zeros'), g, Tuple(*symbols)])
    return [{p: v for p, v in (pair.args for pair in point.args)} for point in found.args]


def _parse(text: str, evaluate: bool = True) -> Any:
    return rc.logic_call('parse', [Symbol(text), true if evaluate else false])


def _parse_boolean(text: str, evaluate: bool = True) -> Any:
    return rc.logic_call('parse_boolean', [Symbol(text), true if evaluate else false])


def _normal_form(e: Any) -> Any:
    return rc.logic_call('calculus', [Symbol('normal_form'), e])


def _thue(F: Any, m: int, u: Any, v: Any, bound: int = 64) -> list[tuple[int, ...]]:
    return [_numbers(s) for s in rc.logic_call('thue', [F, Integer(m), u, v]).args]


# ---------------------------------------------------------------------------
# solvers, matrices

def _solve_equation(f: Any, u: Any, cases: bool = True, lead_cases: bool = True) -> Optional[list[Any]]:
    assert cases or lead_cases
    found = _call('solve', Symbol(('equation' if lead_cases else 'generic') if cases else 'candidates'), f, u)
    return None if found is None else list(found.args)


def _sympy_solve(statements: Any, unknowns: Any, domain: Any = None) -> Any:
    return to_sympy(_solve(from_sympy(statements), from_sympy(unknowns),
                           domain=None if domain is None else from_sympy(domain)))


def _linalg(name: str, *matrices: ExprMatrix) -> Any:
    return rc.logic_call('linalg', [Symbol(name), *map(_matrix, matrices)])


def _rref(m: ExprMatrix) -> Any:
    echelon, pivots = _linalg('rref', m).args
    return _read(echelon), _numbers(pivots)


def _lu(m: ExprMatrix) -> Any:
    from sympy_extras.matrices.decompositions import LUDecomposition
    lower, upper, permutation, rank = rc.logic_call('eigen', [Symbol('lu'), _matrix(m)]).args
    return LUDecomposition(_read(lower), _read(upper), _numbers(permutation), int(rank))


def _dare_solve(*matrices: ExprMatrix) -> Any:
    found = rc.logic_call('eigen', [Symbol('dare_solve'), *map(_matrix, matrices)])
    return _read(found) if isinstance(found, Tuple) else None


def _dlqr(*matrices: ExprMatrix) -> Any:
    return _pair(rc.logic_call('eigen', [Symbol('dlqr'), *map(_matrix, matrices)]))


class _Curve:
    """``diffgeom.classical.Curve`` by the port."""
    def __init__(self, components: Any, parameter: Any) -> None:
        self.given = [Tuple(*components), parameter]

    def _of(self, method: str) -> Any:
        return rc.logic_call('calculus', [Symbol('curve'), Symbol(method), *self.given])

    def tangent(self) -> Any:
        return list(self._of('tangent').args)

    def curvature(self) -> Any:
        return self._of('curvature')

    def signed_curvature(self) -> Any:
        return self._of('signed_curvature')

    def speed(self) -> Any:
        return self._of('speed')


# ---------------------------------------------------------------------------

_POLYROOTS = 'sympy_extras.polys.polyroots.'
_ROOTS: dict[str, Any] = {
    'roots': _roots, _POLYROOTS + 'generic_roots': _generic_roots, _POLYROOTS + 'roots_cases': _roots_cases,
    _POLYROOTS + 'formula_degeneracies': _formula_degeneracies}
_LINALG: dict[str, Any] = {
    'det': lambda m: _linalg('det', m), 'rank': lambda m: int(_linalg('rank', m)), 'rref': _rref,
    'nullspace': lambda m: _matrices(_linalg('nullspace', m)), 'inverse': lambda m: _read(_linalg('inverse', m)),
    'sympy_extras.matrices.decompositions.lu': _lu}
_PARSING: dict[str, Any] = {
    'parse': _parse, 'sympy_extras.core.parsing.parse': _parse, 'sympy_extras.core.parsing.parse_boolean': _parse_boolean}
_ODES: dict[str, Any] = {'solve_ode': odes._solve_ode, 'check_ode_solution': odes._check}

CASES: list[_Case] = (
    _all('concrete.tests.test_common_zeros', _ZEROS,
         'sums_with_geometric_parts_converging_on_a_set products_of_powers_converging_on_a_set')
    + _all('diffgeom.tests.test_classical', {'Curve': _Curve}, 'constant_curve_is_degenerate')
    + _all('matrices.tests.test_linalg', _LINALG,
           'singular_matrix_with_cube_roots pivot_zero_by_a_relation_is_named')
    + _all('simplify.tests.test_hyperexpand', {k: v for k, v in _HYPER.items() if '.' in k},
           'parameter_made_by_rational_with_denominator_one')
    + _all('solvers.tests.test_dsolve_native',
           {'dsolve': odes._dsolve, 'sympy_extras.solvers.ode.check_ode_solution': odes._check},
           'bernoulli_gives_both_branches_of_an_even_power')
    + _all('solvers.tests.test_ode_native', _ODES,
           'case_from_one_of_the_branches_at_the_point '
           'characteristic_roots_where_the_formulas_of_cardano_and_ferrari_fail')
    + _all('solvers.tests.test_ode_special_values', {'solve_ode': odes._sympy_solve_ode},
           'each_branch_gets_its_own_branch_at_the_point')
    + _all('polys.tests.test_polyroots', _ROOTS,
           'roots_cases_at_the_degenerate_values_of_the_formulas '
           'generic_roots_of_a_cubic_whose_depressed_coefficient_is_zero_unwritten coefficients_with_nested_radicals '
           'decomposable_factors_of_a_product decomposable_sextic_is_fast')
    + _all('matrices.tests.test_parametric', {'parametric_cases': _matrix_cases},
           'eigenvalues_where_the_formulas_of_cardano_and_ferrari_fail')
    + _all('solvers.tests.test_solveset_native', {'solveset': odes._solveset},
           'cardano_and_ferrari_formulas_at_their_degenerate_values')
    + _all('tests.test_special_values_native', {'sympy_extras._special_values._factor_zeros': _factor_zeros},
           'real_roots_of_a_reducible_polynomial_with_a_casus_irreducibilis_factor')
    + _all('assumptions.tests.test_solve_native', {'solve': _solve},
           'generic_roots_of_cubics_and_quartics_have_the_cases_of_their_formulas sums_of_square_roots_in_inequalities '
           'unsolved_condition_sets_are_met_with_the_domain_of_their_condition square_roots_in_two_unknowns')
    + _all('assumptions.tests.test_solve', {'solve': _sympy_solve}, 'real_roots_of_a_quartic_substitute_quickly')
    + _all('solvers.tests.test_solvers_native', {'solve_equation': _solve_equation},
           'roots_where_the_leading_coefficient_vanishes_have_their_cases')
    + _all('core.tests.test_parsing', _PARSING, 'piecewise_and_ite_are_read_natively')
    + _all('matrices.tests.test_riccati', {'dare_solve': _dare_solve, 'dlqr': _dlqr},
           'discrete_systems_with_two_inputs_are_fast')
    + _all('simplify.tests.test_normalform', {'normal_form': _normal_form}, 'exponentials_with_different_constant_terms')
    + _all('solvers.tests.test_thue_native', {'thue': _thue}, 'forms_with_large_unit_regulators_are_fast'))


@pytest.mark.parametrize('module, name, functions', CASES, ids=[name for _, name, _ in CASES])
def test_known(module: str, name: str, functions: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.' + module)
    for place, function in functions.items():
        if '.' in place:
            owner, attribute = place.rsplit('.', 1)
            target = importlib.import_module(owner)
            assert hasattr(target, attribute), place
            monkeypatch.setattr(target, attribute, function)
        elif hasattr(known, place):
            monkeypatch.setattr(known, place, function)
    getattr(known, name)()


# ---------------------------------------------------------------------------
# the methods, and the answers of the two compared

def test_acot_rewrite_where_the_argument_vanishes() -> None:
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core import pi
    from sympy_extras.functions.elementary import trigonometric as t
    u = Symbol('x', real=True)
    node = t.Acot(-u**2)
    for target in ('asin', 'acos', 'asec', 'acsc'):
        found = rc.logic_call('rewrite', [node, Symbol(target), Integer(1)])
        assert str(found) == str(node.rewrite(target)), target
        assert found.subs(u, 0) == pi/2, (target, found)
        for v in (Rational(1, 2), Integer(-3)):
            p, q = reliable_complex(t.acot(-v**2), 15), reliable_complex(found.subs(u, v), 15)
            assert p is not None and q is not None and abs(p - q) < 1e-12, (target, v)


def test_zero_dimensional_system_with_many_unknowns() -> None:
    from sympy_extras._timeout import clock
    zd, rings, d = (load('sympy_extras_rs.polys.' + name) for name in ('zerodim', 'rings', 'domains'))
    R = rings.PolyRing(d.QQ, ['x%d' % i for i in range(7)], rings.lex)
    gens = R.gens
    system = [gens[i] - R.from_int(i) for i in range(6)] + [gens[6]*gens[6] - R.from_int(2)]
    started = clock()
    found = zd.solve_zero_dimensional(system, R)
    assert clock() - started < 10
    assert len(found) == 2
    for point in found:
        assert [int(v.rational_value()) for v in point[:6]] == list(range(6))
        assert repr(point[6]).startswith('Algebraic([1, 0, -2], ')


_POLYNOMIALS: list[Any] = [
    x**3 + (2 - a - b)*x + 5 - 3*a + 2*b, x**4 + 2*a*x - 3, x**4 + (2*a + 5*b - 1)*x - 1, x**3 - 3*a*x + 1,
    expand((x - a - 1)**3 - 2), expand((x**3 + a*x + a - 1)*(x**3 + b*x + b - 2)), a*x**2 + b*x + 1,
    x**3 - (3*a + 1)*x**2 - (3*b + 3)*x - 1, x**4 + a*x**2 + b, x**3 + a, x**3 + a*x**2 + b*x - 1]


@pytest.mark.parametrize('i', range(len(_POLYNOMIALS)))
def test_cases_of_the_formulas_agree(i: int) -> None:
    from sympy_extras.polys.polyroots import formula_degeneracies, generic_roots, roots_cases
    f = _POLYNOMIALS[i]
    assert _generic_roots(f, x) == generic_roots(f, x)
    assert [str(g) for g in _formula_degeneracies(f, x)] == [str(g) for g in formula_degeneracies(f, x)]
    found, expected = _roots_cases(f, x), roots_cases(f, x)
    assert [(str(c.condition), c.roots, c.point or None) for c in found] == \
        [(str(c.condition), c.roots, c.point or None) for c in expected]


@pytest.mark.parametrize('i', range(9))
def test_roots_agree(i: int) -> None:
    from sympy_extras.polys.polyroots import roots
    nested = sqrt(2 + sqrt(Integer(2)))
    cases: list[Any] = [
        z**3 - nested*z + sqrt(Integer(2)), z**4 - nested*z - sqrt(Integer(2)), z**6 + 6*z**4 + 9*z**2 + 1,
        expand((z**6 + 6*z**4 + 9*z**2 + 1)*(z**2 - 2)), expand((z**8 + 3*z**4 + 1)*(z**2 - 2)), z**3 - 3*z + 1,
        z**6 - 2*z**3 + 5, expand((z**2 - nested)*(z - 1)), z**3 + sqrt(1 + sqrt(Integer(3)))]
    assert _roots(cases[i], z) == roots(cases[i], z)


def test_roots_with_parameters_in_denominators_agree() -> None:
    # the bug: the common denominator was kept when the denominators were cleared, and every one of these failed
    from sympy_extras.polys.polyroots import roots
    for e in (a*z**4 + z**2 + 1, a*z**4 + b*z**2 + 1, a*z**4 + z + 1, z**2 + z/a + 1/a, z**3 + z/a + 1,
              z**3 + z**2/a + z/a, 16*z**2 + 8*z/a + a**(-2) - 4/a, z**2/b + z/a + 1):
        assert _roots(e, z) == roots(e, z), e


@pytest.mark.parametrize('i', range(9))
def test_solutions_of_equations_agree(i: int) -> None:
    from sympy_extras.solvers.solvers import solve_equation
    c = Symbol('c')
    cases: list[Any] = [
        a*x**2 + b*x + c, a*x**3 + x + 1, (a - 1)*x**2 + 2*x + a, a*x - b, a*x**2 + b*x, (a**2 - 1)*x**2 + x - 1,
        x**4 + 2*a*x - 3, a*x**4 + x**2 + 1, (a + b)*x**2 - x + 1]
    for generic in (False, True):
        found = _solve_equation(cases[i], x, lead_cases=not generic)
        assert str(found) == str(solve_equation(cases[i], x, lead_cases=not generic)), (cases[i], generic)


@pytest.mark.parametrize('i', range(10))
def test_solutions_of_inequalities_with_roots_agree(i: int) -> None:
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.sets import Reals
    cases: list[Any] = [
        sqrt(2*x - 2) - sqrt(3*x + 4) - 2 <= 0, sqrt(x + 5) - sqrt(x) > 1, sqrt(x**2 + 1) - sqrt(x) - 2*sqrt(3 - x) > -1,
        sqrt(x) + sqrt(1 - x) >= 1, sqrt(x - 1)*sqrt(x + 2) < x, sqrt(x + sqrt(x)) < 2,
        (sqrt(x + 2) - x*fn.cos(x)**3 - fn.exp(x) > 0) | (1/(x + 3) > 1), x**4 + a*x**2 + b*x - 1 >= 0,
        x**3 + a*x + b > 0, x**3*(3*b - 2) + x**4 + b + 4*x - 4 < 0]
    assert str(_solve(cases[i], x, domain=Reals)) == str(solve(cases[i], x, domain=Reals)), cases[i]


def test_sums_with_geometric_parts_agree() -> None:
    from sympy_extras.concrete._common_zeros import sum_convergence_conditions
    from .test_ported_sums_agree import _sum_convergence_conditions
    k = Symbol('k', integer=True)
    for term in ((a - b)*2**k, (a - b)*fn.exp(k), (a - b)*2**k + 1/k**2, (a*b - 1)*3**k + (-1)**k/k,
                 (a - b)*k*(-1)**k + 2**(-k), (a - b)**2*k**2*2**k + (a - 1)*3**k + 1/k**2, (a - b)*I**k/k + 2**(-k)):
        assert str(_sum_convergence_conditions(term, k, [a, b])) == str(sum_convergence_conditions(term, k, [a, b])), term


def test_products_of_powers_agree() -> None:
    from sympy_extras.concrete.products import product
    from .test_ported_sums_agree import _product
    k = Symbol('k', integer=True)
    for term in (2**(a - b), a*b, fn.exp(a - b)):
        assert str(_product(term, (k, 1, oo))) == str(product(term, (k, 1, oo))), term


def test_linear_algebra_with_roots_agrees() -> None:
    from sympy_extras.core.power import pow
    from sympy_extras.matrices import linalg
    from sympy_extras.matrices.eigen import eigenvalues
    c, c2, q = pow(Integer(2), Rational(1, 3)), pow(Integer(2), Rational(2, 3)), pow(Integer(3), Rational(1, 4))
    given: list[list[list[Any]]] = [
        [[1, c], [c2, 2]], [[1, c], [c, 2]], [[x, c, q], [c2*x, 2, c2*q], [1, I, 3]], [[1, sqrt(2)], [q, x]]]
    for rows in given:
        m = ExprMatrix.from_rows(rows)
        assert _LINALG['det'](m) == linalg.det(m) and _LINALG['rank'](m) == linalg.rank(m), rows
        assert _rref(m) == linalg.rref(m) and _LINALG['nullspace'](m) == linalg.nullspace(m), rows
    companion = ExprMatrix.from_rows([[0, 0, 0, 3], [1, 0, 0, -2*a], [0, 1, 0, 0], [0, 0, 1, 0]])
    assert _eigenvalues(companion) == eigenvalues(companion)


def test_both_branches_of_bernoulli_equations_agree() -> None:
    from sympy_extras.solvers.dsolve import dsolve
    k = Symbol('k')
    f = Function('y')(x)
    for equation in (f.diff(x) - f**3/x - 2*x*f, f.diff(x) - f**2/x - f, f.diff(x) + 2*k*x*f - f**3/x,
                     f.diff(x) - f - x*f**4, f.diff(x) - f - x*f**5):
        assert [str(s) for s in odes._dsolve(equation, f)] == [str(s) for s in dsolve(equation, f)], equation


_FORMULAS = ['x < 1', 'x <= 1 & y > 2', 'a | b & c', '~a', '~(a | b)', 'a ^ b', 'a & b ^ c | a', 'Eq(x, 1)', 'Ne(x, y)',
             'ITE(a, b, c)', 'ITE(true, b, c)', 'And(a, b)', 'Or(a, Not(b))', 'Implies(a, b)', 'Equivalent(a, b)', 'True',
             'False', '(x + 1)*2 > y', '(x > 1)', '((x + 1) > 1) | a', 'x < y < z', 'x + 1', 'a &', '& a', 'x < ', 'Xor(a, b, c)']
_PIECEWISE = ['Piecewise((x, x > 0), (0, True))', 'Piecewise((x, (x > 0) & a), (y, Eq(x, 2)), (z, True)) + 1',
              'Piecewise((x, x > 0))', 'Piecewise()', 'Piecewise(x, y)', 'Piecewise((x, x))', 'Piecewise((x, x > 0, 1))']


@pytest.mark.parametrize('evaluate', [True, False])
def test_formulas_are_read_alike(evaluate: bool) -> None:
    from sympy_extras.core.parsing import parse, parse_boolean
    from .core.test_integers_agree import outcome

    def normalized(r: Any) -> Any:
        return 'ERROR ValueError' if r == 'ERROR ParseUnsupported' else r
    for text in _FORMULAS:
        assert outcome(lambda: _parse_boolean(text, evaluate)) == \
            normalized(outcome(lambda: parse_boolean(text, evaluate))), text
    for text in _PIECEWISE:
        assert outcome(lambda: _parse(text, evaluate)) == normalized(outcome(lambda: parse(text, evaluate))), text


def test_normal_forms_with_constant_terms_agree() -> None:
    from sympy_extras.core import E
    from sympy_extras.simplify.normalform import normal_form
    exp = fn.exp
    for e in (exp(x + 1) - E*exp(x), exp(2*x + 1)/exp(x) + exp(x + 3), exp(x) + exp(x + 1), (exp(x + 1) + 1)/(exp(x) - 2),
              exp(x/2 + 1)**2 - E**2*exp(x), fn.sinh(x + 1) - fn.sinh(x), exp(x + sqrt(2)) + exp(x), exp(x + 1) + E,
              exp(x*y + a) + exp(x*y), fn.cosh(x + 1)*exp(-x)):
        assert str(_normal_form(e)) == str(normal_form(e)), e
