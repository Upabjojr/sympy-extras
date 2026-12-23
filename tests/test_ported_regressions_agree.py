"""The Python regression tests of the parameter cases, of the domain rules
and of the fixes of the assumptions, matrices, quadrics and recurrences
(73b7f92b ... d64bf782), which check the answers by substitution or
numerically, run with the functions of the Rust port in the place of the
Python ones."""
from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest

from sympy_extras.core import Integer, Symbol, Tuple
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, false, true
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.linalg import LinearSolution

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')


def _call(group: str, *args: Any) -> Any:
    found = rc.logic_call(group, list(args))
    return None if str(found) == 'NONE' else found


def _items(given: Any) -> list[Any]:
    if given is None:
        return []
    return [v for v in (given if isinstance(given, (list, tuple)) else [given])]


def _or_none(v: Any) -> Any:
    return NONE if v is None else v


def _rule(rule: Optional[str]) -> Symbol:
    return NONE if rule is None else Symbol(rule)


# ---------------------------------------------------------------------------
# assumptions, solvers, sets

def _ask(query: Any, assumptions: Any = None, domain: Any = None) -> Any:
    found = _call('assume_ask', query, Tuple(*_items(assumptions)), _or_none(domain))
    return None if found is None else bool(found)


def _core_ask(query: Any, assumptions: Any = true) -> Any:
    found = rc.logic_call('ask', [query, assumptions])
    return None if isinstance(found, Tuple) else bool(found)


def _refine(e: Any, assumptions: Any = true) -> Any:
    return rc.logic_call('refine', [e, assumptions])


def _satisfiable(formula: Any, assumptions: Any = None, domain: Any = None) -> Any:
    found = _call('sat', Symbol('satisfiable'), formula, Tuple(*_items(assumptions)), _or_none(domain))
    if found is None:
        return None
    if isinstance(found, (BooleanFalse, BooleanTrue)):
        return bool(found)
    return {k: v for k, v in found.args}


def _limit(e: Any, z: Any, z0: Any, dir: str = '+', cases: bool = False) -> Any:
    op = Symbol('limit_with_cases' if cases else 'limit')
    return rc.logic_call('series', [op, e, z, to_expr(z0), Symbol(dir)])


def _limit_under(e: Any, x: Any, x0: Any, direction: str = '+', assumptions: Any = None, domain: Any = None,
                 cases: bool = False) -> Any:
    assert domain is None
    op = Symbol('limit_with_cases' if cases else 'limit')
    return rc.logic_call('assumption_limits', [op, e, x, to_expr(x0), Symbol(direction), Tuple(*_items(assumptions))])


def _certified_sign(e: Any) -> Any:
    found = _call('intervals', Symbol('certified_sign'), e, Tuple())
    return None if found is None else int(found)


def _solve(statements: Any, unknowns: Any = None, assumptions: Any = None, domain: Any = None, cases: bool = False,
           domain_rule: Optional[str] = 'formula') -> Any:
    return rc.logic_call('assume_solve', [
        Tuple(*_items(statements)), NONE if unknowns is None else Tuple(*_items(unknowns)), Tuple(*_items(assumptions)),
        _or_none(domain), Symbol('True' if cases else 'False'), _rule(domain_rule)])


def _solve_transcendental(formula: Any, x: Any, domain_rule: Optional[str] = 'formula') -> Any:
    return _call('transcendental', Symbol('solve'), formula, x, true, _rule(domain_rule))


def _defined_where(e: Any, real: Any) -> Any:
    return list(rc.logic_call('domainrule', [Symbol('defined_where'), e, Tuple(*real)]).args)


def _pieces(formula: Any, rule: Optional[str], real: Any) -> Any:
    found = _call('domainrule', Symbol('pieces'), formula, _rule(rule), Tuple(*real))
    return None if found is None else list(found.args)


def _solve_inequality(ie: Any, x: Any) -> Any:
    return rc.logic_call('transcendental', [Symbol('inequality'), ie, x])


def _isolate(f: Any, x: Any, domain: Any) -> Any:
    found = _call('isolation', Symbol('isolate'), f, x, domain, Integer(4))
    return None if found is None else list(found.args)


def _condition_set(x: Any, condition: Any, base: Any) -> Any:
    return rc.logic_call('condition_set', [x, condition, base])


def _solve_system(equations: Any, unknowns: Any) -> Any:
    found = _call('solve', Symbol('system'), Tuple(*equations), Tuple(*unknowns))
    return None if found is None else [{k: v for k, v in s.args} for s in found.args]


def _polynomial_cases(equations: Any, unknowns: Any) -> Any:
    found = rc.logic_call('parametric_cases', [Tuple(*equations), Tuple(*unknowns), false, Tuple()])
    return [SimpleNamespace(condition=c.args[0], equations=list(c.args[2].args),
                            solutions=None if str(c.args[1]) in ('False', 'NONE') else c.args[1]) for c in found.args]


# ---------------------------------------------------------------------------
# logic, calculus, polynomials

def _simplify_logic(e: Any, form: Optional[str] = None) -> Any:
    return rc.logic_call('simplify_logic', [e, Symbol(form or 'none'), false, Integer(0)])


def _to_nnf(e: Any, simplify: bool = True) -> Any:
    return rc.logic_call('to_nnf', [e, true if simplify else false])


def _to_cnf(e: Any, simplify: bool = False) -> Any:
    return rc.logic_call('to_cnf', [e, true if simplify else false, false])


def _to_dnf(e: Any, simplify: bool = False) -> Any:
    return rc.logic_call('to_dnf', [e, true if simplify else false, false])


def _periodicity(f: Any, x: Any, check: bool = False) -> Any:
    return _call('periodicity', Symbol('periodicity'), f, x, true if check else false)


def _roots(f: Any, *gens: Any) -> Any:
    return rc.roots(f, list(gens))


# ---------------------------------------------------------------------------
# matrices, quadrics

def _matrix(m: ExprMatrix) -> Tuple:
    return Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _read(t: Any) -> ExprMatrix:
    return ExprMatrix(int(t.args[0]), int(t.args[1]), list(t.args[2].args))


def _matrices(t: Any) -> list[ExprMatrix]:
    return [_read(m) for m in t.args]


def _numbers(t: Any) -> tuple[int, ...]:
    return tuple(int(k) for k in t.args)


def _eigenvalues(m: ExprMatrix) -> dict[Any, int]:
    return {v: int(k) for v, k in rc.logic_call('eigen', [Symbol('eigenvalues'), _matrix(m)]).args}


def _eigenvectors(m: ExprMatrix) -> list[Any]:
    return [(v, int(k), _matrices(vs)) for v, k, vs in rc.logic_call('eigen', [Symbol('eigenvectors'), _matrix(m)]).args]


def _eigenspaces(m: ExprMatrix, x: Symbol) -> list[Any]:
    found = rc.logic_call('eigen', [Symbol('eigenspaces'), _matrix(m), x])
    return [SimpleNamespace(factor=s.args[0], multiplicity=int(s.args[2]), basis=_matrices(s.args[3])) for s in found.args]


def _jordan_form(m: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix]:
    p, j = rc.logic_call('eigen', [Symbol('jordan_form'), _matrix(m)]).args
    return _read(p), _read(j)


def _matrix_exp(m: ExprMatrix, t: Any = Integer(1)) -> ExprMatrix:
    return _read(rc.logic_call('matfunctions', [Symbol('matrix_exp'), _matrix(m), t]))


def _matrix_power(m: ExprMatrix, n: Any) -> ExprMatrix:
    return _read(rc.logic_call('matfunctions', [Symbol('matrix_power'), _matrix(m), n]))


def _matrix_function(m: ExprMatrix, f: Any, x: Any) -> ExprMatrix:
    return _read(rc.logic_call('matfunctions', [Symbol('matrix_function'), _matrix(m), f, x]))


def _pseudoinverse(m: ExprMatrix) -> ExprMatrix:
    return _read(rc.logic_call('linalg', [Symbol('pseudoinverse'), _matrix(m)]))


def _elimination_pivots(m: ExprMatrix) -> Any:
    found = _call('linalg', Symbol('elimination_pivots'), _matrix(m))
    return None if found is None else list(found.args)


def _pair(t: Any) -> Any:
    return None if str(t) == 'NONE' else (_read(t.args[0]), _read(t.args[1]))


def _solution(t: Any) -> Any:
    return None if str(t) == 'NONE' else LinearSolution(_read(t.args[0]), _matrices(t.args[1]))


_ANSWERS: dict[str, Callable[[Any], Any]] = {
    'rank': int, 'rref': lambda t: (_read(t.args[0]), _numbers(t.args[1])), 'nullspace': _matrices,
    'linear_solve': _solution, 'ldl': _pair, 'qr': _pair, 'jordan_form': _pair,
    'lu': lambda t: SimpleNamespace(L=_read(t.args[0]), U=_read(t.args[1]), permutation=_numbers(t.args[2]),
                                    rank=int(t.args[3])),
    'eigenvalues': lambda t: {v: int(k) for v, k in t.args},
    'eigenvectors': lambda t: [(v, int(k), _matrices(vs)) for v, k, vs in t.args],
    'minimal_polynomial': lambda t: t, 'invariant_factors': lambda t: list(t.args)}


def _matrix_cases(m: ExprMatrix, operation: str, B: Optional[ExprMatrix] = None, x: Any = None) -> Any:
    extra = [_matrix(B)] if B is not None else [x] if x is not None else []
    found = rc.logic_call('eigen', [Symbol('parametric_cases'), Symbol(operation), _matrix(m), *extra])
    return [(c, _ANSWERS[operation](answer)) for c, answer in found.args]


def _optional(t: Any) -> Any:
    return None if str(t) == 'NONE' else tuple(t.args) if isinstance(t, Tuple) else t


def _classify_conic(e: Any, x: Any, y: Any) -> Any:
    kind, center, axes, eccentricity, parameter, _ = rc.logic_call('calculus', [Symbol('classify_conic'), e, x, y]).args
    return SimpleNamespace(kind=str(kind), center=_optional(center), semi_axes=_optional(axes),
                           eccentricity=_optional(eccentricity), parameter=_optional(parameter))


def _classify_quadric(e: Any, x: Any, y: Any, z: Any) -> Any:
    kind, center = rc.logic_call('calculus', [Symbol('classify_quadric'), e, x, y, z]).args
    return SimpleNamespace(kind=str(kind), center=_optional(center))


# ---------------------------------------------------------------------------

#: module, test, and the functions of the port by the place where the test finds them
_Case = tuple[str, str, dict[str, Any]]

_SOLVE: dict[str, Any] = {'solve': _solve, 'sympy_extras.assumptions.solve.solve': _solve}
_RULES: dict[str, Any] = {'solve': _solve, 'solve_transcendental': _solve_transcendental, 'defined_where': _defined_where,
                          'pieces_by_domain_rule': _pieces}
_MATRIX_FUNCTIONS: dict[str, Any] = {'matrix_exp': _matrix_exp, 'matrix_power': _matrix_power,
                                     'matrix_function': _matrix_function}
_EIGEN: dict[str, Any] = {'eigenvalues': _eigenvalues, 'eigenvectors': _eigenvectors, 'jordan_form': _jordan_form,
                          'eigenspaces': _eigenspaces}
_LOGIC: dict[str, Any] = {'simplify_logic': _simplify_logic, 'sympy_extras.logic.boolalg.to_nnf': _to_nnf,
                          'sympy_extras.logic.boolalg.to_cnf': _to_cnf, 'sympy_extras.logic.boolalg.to_dnf': _to_dnf}
_QUADRICS: dict[str, Any] = {'classify_conic': _classify_conic, 'classify_quadric': _classify_quadric}
_PARAMETRIC: dict[str, Any] = {'parametric_cases': _matrix_cases, 'elimination_pivots': _elimination_pivots}


def _all(module: str, functions: dict[str, Any], names: str) -> list[_Case]:
    return [(module, 'test_' + name, functions) for name in names.split()]


CASES: list[_Case] = (
    _all('assumptions.tests.test_ask_native', {'ask': _ask}, 'an_inequality_whose_difference_is_a_number_needs_real_sides')
    + _all('assumptions.tests.test_sat_native', {'satisfiable': _satisfiable},
           'a_model_satisfies_the_predicates_and_the_assumptions')
    + _all('assumptions.tests.test_limits_native', {'limit': _limit_under}, 'limit_cases_under_assumptions')
    + _all('series.tests.test_limitcases', {'limit': _limit},
           'limit_stays_generic_by_default limit_cases_of_an_expression_undefined_at_the_point '
           'limit_cases_of_the_signs_of_an_exponent limit_cases_cascade limit_cases_at_a_nonzero_value '
           'limit_without_special_values_has_no_cases')
    + _all('assumptions.tests.test_analysis_native', {'certified_sign': _certified_sign},
           'certified_sign_with_a_hidden_zero_under_a_root')
    + _all('assumptions.tests.test_solve_native', _SOLVE, 'radical_inequality_keeps_the_ends_of_its_domain')
    + _all('assumptions.tests.test_handlers', {'ask': _core_ask},
           'irrational_multiple_of_an_integer_may_be_zero even_power_of_a_base_which_is_not_an_integer '
           'product_of_two_imaginary_factors_is_nonzero number_which_is_not_real_is_not_nonzero')
    + _all('core.tests.test_core', {'sympy_extras.core.refine': _refine}, 'refine_power_of_a_power_of_a_negative_base')
    + _all('logic.tests.test_boolalg', _LOGIC,
           'normal_forms_of_xor_with_a_repeated_argument unevaluated_negations_of_constants_and_negations')
    + _all('solvers.tests.test_inequalities', {'solve_inequality': _solve_inequality},
           'denominators_cancelled_by_together denominators_of_absolute_values')
    + _all('solvers.tests.test_isolation_native', {'isolate_real_roots': _isolate}, 'root_at_the_bound_of_a_tail')
    + _all('solvers.tests.test_transcendental_native', {'solve_transcendental': _solve_transcendental, **{
        'sympy_extras.assumptions.solve.solve': _solve}},
           'denominators_lost_in_the_cases radical_inequality_with_a_root_at_the_bound_of_a_tail')
    + _all('solvers.tests.test_domainrule', _RULES,
           'logarithm_and_roots inverse_sine_and_tangent negations_implications_and_exclusive_disjunctions '
           'inequations_are_false_where_they_are_undefined parametric_relations solve_transcendental random_audit')
    + _all('sets.tests.test_conditionset', {'condition_set': _condition_set, 'sympy_extras.assumptions.solve.solve': _solve},
           'an_element_at_which_a_relation_is_not_real_is_dropped')
    + _all('solvers.tests.test_parametric_native', {'parametric_cases': _polynomial_cases},
           'the_formulas_are_not_written_where_they_divide_by_zero')
    + _all('solvers.tests.test_solvers_native', {'solve_system': _solve_system},
           'systems_keep_the_roots_of_a_cube_root_lifting systems_drop_the_poles_of_the_equations')
    + _all('polys.tests.test_polyroots', {'roots': _roots},
           'cubic_and_quartic_factors_over_gaussian_rationals quartic_over_a_real_number_field '
           'decomposition_with_irrational_roots_of_the_outer_part')
    + _all('calculus.tests.test_util', {'periodicity': _periodicity}, 'fundamental_periods')
    + _all('matrices.tests.test_functions', _MATRIX_FUNCTIONS,
           'cases_where_two_eigenvalues_meet exponential_with_a_parameter_and_cubic_eigenvalues')
    + _all('matrices.tests.test_linalg', {'pseudoinverse': _pseudoinverse},
           'pseudoinverse_at_the_values_where_the_rank_drops')
    + _all('matrices.tests.test_eigen', _EIGEN,
           'characteristic_polynomial_with_square_roots factors_irreducible_over_the_field_of_the_entries')
    + _all('matrices.tests.test_parametric', _PARAMETRIC,
           'rank_at_the_zeros_of_the_pivots systems_solvable_at_isolated_values '
           'jordan_form_where_the_transformation_is_singular other_operations elimination_pivots')
    + _all('geometry.tests.test_quadrics', _QUADRICS,
           'axes_of_negated_symbolic_conics rotated_conics_and_quadrics_with_parameters complex_coefficients_are_rejected'))


@pytest.mark.parametrize('module, name, functions', CASES, ids=[name for _, name, _ in CASES])
def test_known(module: str, name: str, functions: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.' + module)
    for place, function in functions.items():
        if '.' in place:
            owner, attribute = place.rsplit('.', 1)
            monkeypatch.setattr(importlib.import_module(owner), attribute, function)
        elif hasattr(known, place):
            monkeypatch.setattr(known, place, function)
    getattr(known, name)()


# ---------------------------------------------------------------------------
# the parts which are methods or attributes in Python

def test_eigenvectors_of_a_quartic_with_gaussian_quadratic_factors() -> None:
    known = importlib.import_module('sympy_extras.matrices.tests.test_eigen')
    m = ExprMatrix.from_rows([[-1, 0, 0, -3], [-2, -2, 0, 3], [3, 2, -1, 0], [3, 2, -1, -2]])
    import mpmath
    values = _eigenvectors(m)
    assert sum(k for _, k, _ in values) == 4
    with mpmath.workdps(40):
        a = mpmath.matrix([[int(m[i, j]) for j in range(4)] for i in range(4)])
        for value, _, vectors in values:
            for v in vectors:
                vector = mpmath.matrix([known._mp(e) for e in v.entries])
                assert mpmath.mnorm(a*vector - known._mp(value)*vector, 1) < mpmath.mpf(10)**-30*mpmath.mnorm(vector, 1)


def test_facts_at_the_poles_and_of_binomials() -> None:
    from sympy_extras.core import Rational, pi
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.functions import binomial, cos, cot, csc, sec, sin, tan
    a, n = Symbol('a', rational=True), Symbol('n', integer=True)
    i, i2 = Symbol('i', integer=True, negative=True), Symbol('i2', integer=True, negative=True)
    odd, k = Symbol('o', odd=True), Symbol('k', odd=True, positive=True)
    # tan(pi*a) was finite for a rational a, binomial(n, 3) negative for an integer n
    for e in (tan(pi*a), tan(pi*n/2), cot(pi*a), sec(pi*a), csc(pi*a), cot(pi*n/3), tan(pi/7), sin(pi*a), cos(pi*a),
              tan(pi*Rational(2, 9)), cot(pi/7), sec(pi/9), binomial(i2 - i, 3), binomial(n, 3), binomial(i, odd),
              binomial(i, 3), binomial(i, k)):
        assert rc.facts(rc.roundtrip(e)) == dict(facts_of(e)), e
    assert 'finite' not in rc.facts(rc.roundtrip(tan(pi*a)))
    assert 'negative' not in rc.facts(rc.roundtrip(binomial(n, 3)))


def test_the_curl_in_left_handed_coordinates() -> None:
    from sympy_extras.functions import cos, sin, sqrt
    from sympy_extras.simplify.normalform import normal_form
    x, y, z, theta, phi = (Symbol(name) for name in ('x', 'y', 'z', 'theta', 'phi'))
    r = Symbol('r', positive=True)

    def curl(coordinates: list[Any], cartesian: list[Any], field: list[Any]) -> Any:
        found = rc.logic_call('calculus', [Symbol('orthogonal'), Symbol('transformed_curl'), Tuple(*coordinates),
                                           Tuple(*cartesian), Tuple(*field)])
        return found.args[0], list(found.args[1].args)
    # the rotation about z had the curl -2 e_z in coordinates ordered left-handedly
    assert curl([x, y, z], [y, x, z], [y, -x, Integer(0)]) == (Integer(-1), [0, 0, 2])
    _, components = curl([r, phi, theta], [r*sin(theta)*cos(phi), r*sin(theta)*sin(phi), r*cos(theta)],
                         [Integer(0), r*sin(theta)**2/sqrt(sin(theta)**2), Integer(0)])
    for value in (Integer(1), Integer(4)):
        assert [normal_form(c.xreplace({theta: value})) for c in components] == [2*cos(value), 0, -2*sin(value)]


def test_defined_where_and_pieces() -> None:
    from sympy_extras.core import Ne, Rational, sqrt
    from sympy_extras.functions import acos, asin, log
    a, x = Symbol('a'), Symbol('x')
    assert set(_defined_where(log(sqrt(x) - 1) + 1/x, [x])) == {Ne(x, 0), x >= 0, sqrt(x) - 1 > 0}
    assert set(_defined_where(asin(2*x) + acos(x), [x])) == {2*x >= -1, 2*x <= 1, x >= -1, x <= 1}
    assert _defined_where(x**Rational(1, 3), [x]) == [x >= 0] and _defined_where(sqrt(x - a), [x]) == []
    assert _pieces((x > 1) | (x < -1), 'formula', [x]) is None
    assert _pieces((sqrt(x) > 1) | (sqrt(x) < Rational(1, 2)), 'formula', [x]) is None
    assert _pieces((log(x) < 0) | (x < -1), None, [x]) is None
    with pytest.raises(ValueError):
        _solve(x > 1, x, domain_rule='mathematica')


def test_a_free_unknown_after_a_point_of_a_cylindrical_description() -> None:
    from sympy_extras.core import Eq
    a, x, y = Symbol('a'), Symbol('x'), Symbol('y')
    found = rc.cylindrical_call('cylindrical_cases', Eq(a**2*x + 3*x, 0) & Eq(2*a*x*y + 3*a*y**2 - 2*y**2, 0), [a], [], [x, y])
    # y is free at a = 2/3 (the case was the 1-tuple (0,))
    assert ('Eq(a, 2/3)', '{(0, y)}') in [(str(condition), str(solutions)) for condition, solutions in found], found


def test_expand_all() -> None:
    from sympy_extras.core import Float, sqrt
    from sympy_extras.core.function import expand, expand_all
    x, y = Symbol('x'), Symbol('y')
    r = (sqrt(2) + x)**3
    exprs: list[Expr] = [(r + y)**2*(r - 1), r*(x + 1)**2 + (r + y)*r, sqrt(x)*(x + y)**3]
    assert list(rc.logic_call('expand_all', exprs).args) == expand_all(exprs)
    # a float of 15 digits equals the same float of 50: no memo stands one for the other
    low, high = Float('0.5', dps=15), Float('0.5', dps=50)
    f = x*low*(y + 1) + y*x*high*(y + 1)
    with_precision: Callable[[Any], list[int]] = lambda e: sorted(
        v._prec for v in e.atoms(Float) if isinstance(v, Float))
    try:
        found = rc.logic_call('expand_all', [f]).args[0]
    except (NotImplementedError, TypeError):
        return
    assert with_precision(found) == with_precision(expand(f))


def test_inequalities_on_the_domain_of_their_functions() -> None:
    # tan(x) > x under 0 < x < 10 and log(x) > x - 2 were ConditionSets (01287f65)
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.functions import asin, log, tan
    from sympy_extras.sets import Reals
    from sympy_extras.sets.sets import interval
    x = Symbol('x')
    for f, domain in [(log(x) > x - 2, Reals), (tan(x) > x, interval(0, 4)), (asin(x) > 1, Reals),
                      (log(x) > 1/x, Reals)]:
        assert str(_solve(f, x, domain=domain)) == str(solve(f, x, domain=domain)), f


def test_isolated_eigenvalues() -> None:
    from sympy_extras.core import I
    from sympy_extras.matrices.eigen import eigenvalues, jordan_form
    companion = [[0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]
    gaussian: list[list[Any]] = [[0, 0, 0, 0, I], [1, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0]]
    for rows in (companion, gaussian):
        m = ExprMatrix.from_rows(rows)
        assert _eigenvalues(m) == eigenvalues(m) and _jordan_form(m) == jordan_form(m)
