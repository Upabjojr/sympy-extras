"""Regression tests of the port for the Python fixes found by the random
audits of the parameters, of the printers, of the number theory and of the
satisfiability (6e515baa, c3a6b230, 94630981, 69907c52, ac82365e, a61a8e3d,
292d459c, e0e0a33b, b5396716, 006671d0): the port against the Python on the
inputs of the Python tests, and those tests with the functions of the port
in the place of the Python ones where they check by substitution."""
from __future__ import annotations

import importlib
from typing import Any, Optional

import pytest

import sympy_extras.functions as fn
from sympy_extras.core import (Add, And, Eq, Float, Function, I, Integer, Lt, Mul, Ne, Or, Pow, Rational, Symbol, Tuple, Xor,
                               oo, sqrt, sstr)
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, Equivalent, false, true
from sympy_extras.matrices import ExprMatrix

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, y, z, a, b, c, n, s, t = (Symbol(name) for name in 'x y z a b c n s t'.split())


def _or_none(found: Any) -> Any:
    return None if str(found) == 'NONE' else found


# ---------------------------------------------------------------------------
# printers (69907c52, e0e0a33b)

_EMPTY: list[Any] = [Add(), Mul(), And(), Or(), Xor(), Equivalent(), Add(x, Add()), Mul(Integer(2), Add()), Mul(Integer(2), Mul()),
                     Pow(Add(), Integer(2)), Equivalent(x < 1), Equivalent(x < 1, y < 1)]
_POWERS: list[Any] = [Pow(fn.sin(x), Float(-1.0)), Pow(fn.sin(x), -y), Pow(fn.sin(x), Integer(2)), Pow(fn.sin(x), y),
                      Pow(fn.asin(x), Add(Integer(-2), Integer(1))), Pow(fn.sin(x), Mul(Integer(-1), Integer(1))),
                      Pow(fn.sin(x), Add(Integer(1), -y))]
_SIGNS: list[Any] = [Mul(Integer(-1), Mul(x, Pow(y, Integer(-1)))), Mul(Integer(-1), Mul(x, y)),
                     Mul(Integer(-1), fn.elementary.complexes.Conjugate(Pow(x, Integer(-1))))]


@pytest.mark.parametrize('e', _EMPTY + _POWERS + _SIGNS, ids=lambda e: type(e).__name__ + '_' + str(e).replace(' ', ''))
def test_printers(e: Any) -> None:
    from sympy_extras.printing.latex import latex
    from sympy_extras.printing.pretty.pretty import pretty
    assert rc.sstr(e) == sstr(e)
    assert rc.latex(e) == latex(e)
    for unicode in (True, False):
        assert rc.pretty(e, {'use_unicode': unicode, 'wrap_line': False}) == pretty(e, use_unicode=unicode, wrap_line=False)


def test_what_the_printers_give() -> None:
    assert [rc.sstr(e) for e in _EMPTY[:6]] == ['0', '1', 'True', 'False', 'False', 'Equivalent()']
    assert rc.latex(_POWERS[0]) == r'\left(\sin{\left(x \right)}\right)^{-1.0}'
    assert rc.pretty(_SIGNS[0], {'use_unicode': False}).split('\n')[1] == '- -'


# ---------------------------------------------------------------------------
# satisfiability (ac82365e)

def _sat(op: str, formula: Any, assumptions: Any = (), variables: Any = (), domain: Any = None) -> Any:
    given = assumptions if isinstance(assumptions, (list, tuple)) else [] if assumptions is None else [assumptions]
    return _or_none(rc.logic_call('sat', [Symbol(op), formula, Tuple(*given), NONE if domain is None else domain,
                                          Tuple(*variables), Integer(1)]))


def _satisfiable(formula: Any, assumptions: Any = (), domain: Any = None) -> Any:
    found = _sat('satisfiable', formula, assumptions, domain=domain)
    if found is None or isinstance(found, (BooleanFalse, BooleanTrue)):
        return None if found is None else bool(found)
    return {k: v for k, v in found.args}


def _tautology(formula: Any, assumptions: Any = (), domain: Any = None) -> Any:
    found = _sat('tautology', formula, assumptions, domain=domain)
    return None if found is None else bool(found)


def _find_instance(formula: Any, variables: Any, domain: Any = None, assumptions: Any = (), count: int = 1) -> Any:
    from sympy_extras.sets.sets import Reals
    found = _sat('find_instance', formula, assumptions, variables, Reals if domain is None else domain)
    return None if found is None else [{k: v for k, v in w.args} for w in found.args]


def test_relations_without_variables_are_decided() -> None:
    # satisfiable(Eq(1, 1)) raised PolynomialError
    one, two = Integer(1), Integer(2)
    for formula, holds in ((Eq(one, one), True), (Lt(one, two), True), (Eq(one, two), False), (Eq(sqrt(two), 0), False)):
        assert (_satisfiable(formula) is not False) is holds and _tautology(formula) is holds, formula
    assert _satisfiable(And(Lt(one, two), x > 0)) == {x: Integer(1)}
    assert _satisfiable(Or(Eq(fn.sin(one), 0), Eq(x, 2))) == {x: Integer(2)}


def test_flags_of_the_symbols_are_assumptions() -> None:
    # satisfiable((p - 1)*(p + 2) < -2) gave {p: -1/2} for a positive p
    p, m = Symbol('p', positive=True), Symbol('m', integer=True, negative=True)
    assert _satisfiable((p - 1)*(p + 2) < -2) is False and _tautology((p - 1)*(p + 2) >= -2) is True
    assert _find_instance((p - 1)*(p + 2) < -2, [p]) == []
    model = _satisfiable((p - 1)*(p + 2) < 0)
    assert set(model) == {p} and 0 < model[p] < 1
    assert _satisfiable(Eq(m**2, 4)) == {m: Integer(-2)}
    [instance] = _find_instance(p**2 < 4, [p])
    assert set(instance) == {p} and 0 < instance[p] < 2


# ---------------------------------------------------------------------------
# undefined functions, derivatives, metrics (ac82365e, b5396716)

def test_undefined_functions_are_equal_by_the_closure_of_their_assumptions() -> None:
    g, h = Function('g', real=True), Function('g', real=True, finite=True)
    assert g(x) == h(x) and rc.equal(g(x), h(x)) and not rc.equal(g(x), Function('g')(x))
    assert rc.sub(g(x), h(x)) == 0
    for f in (Function('f', nargs=2), Function('f', nargs=(1, 2), positive=True)):
        assert rc.roundtrip(f(x, y)) == f(x, y)


def test_derivative_with_its_variable_replaced_by_a_function() -> None:
    f, g = Function('f'), Function('g')
    for e in (f(x).diff(x), f(x).diff((x, n))):
        for new in (g(y), y, Integer(0)):
            assert rc.subs(e, {x: new}) == e.subs(x, new)
    assert str(rc.subs(f(x).diff(x), {x: g(y)})) == 'Subs(Derivative(f(x), x), x, g(y))'


def _metric(rows: list[list[Any]], coordinates: list[Symbol], method: str, *args: Any) -> Any:
    m = ExprMatrix.from_rows(rows)
    given = Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))
    return rc.logic_call('calculus', [Symbol('metric'), Symbol(method), given, Tuple(*coordinates), *args])


def test_geodesics_with_an_undefined_function() -> None:
    from sympy_extras.diffgeom import Metric
    A = Function('a')
    rows: list[list[Any]] = [[Integer(-1), Integer(0)], [Integer(0), A(t)**2]]
    assert list(_metric(rows, [t, x], 'geodesic_equations', s).args) == Metric(rows, [t, x]).geodesic_equations(s)


def test_degenerate_metrics() -> None:
    # a diagonal entry which is zero only after simplification
    for rows in ([[1, 0], [0, fn.sin(x)**2 + fn.cos(x)**2 - 1]], [[1, 0], [0, 0]], [[1, 1], [1, 1]]):
        with pytest.raises(ValueError, match='degenerate'):
            _metric(rows, [x, y], 'inverse')


def test_normal_forms_of_exponentials_of_sums() -> None:
    from sympy_extras.simplify.normalform import normal_form
    exp = fn.exp
    for e in (exp(x + 1)*exp(-x - 1), exp(-x*y - Rational(2, 3))*exp(x*y + Rational(2, 3)), exp(2*x + 2) - exp(x + 1)**2,
              exp(x/2 + y/3)*exp(-3*x - 2*y), exp(2*x + 2), exp(-x - 1), exp(x + 1)*exp(-x), exp(x + 1) - exp(x + 2)):
        assert rc.logic_call('calculus', [Symbol('normal_form'), e]) == normal_form(e), e


# ---------------------------------------------------------------------------
# number theory (292d459c)

def test_mod_and_mod_inverse_by_negative_moduli() -> None:
    from math import gcd
    from sympy_extras.core import mod, mod_inverse
    k = Symbol('k', integer=True)
    for e, m in [(-k, -3), (8 - 11*k, -4), (-3*k + 2, -5), (-7*k, -2), (-7*k, 4)]:
        assert rc.logic_call('mod', [e, Integer(m)]) == mod(e, m), (e, m)
    for u in range(-12, 13):
        for m in range(-11, 12):
            if m and gcd(u, m) == 1:
                assert int(rc.logic_call('mod_inverse', [Integer(u), Integer(m)])) == mod_inverse(u, m), (u, m)


def test_jacobi_symbol_of_a_modulus_which_may_be_one() -> None:
    from sympy_extras.functions.combinatorial.numbers import jacobi_symbol
    q = Symbol('q', integer=True, nonnegative=True)
    odd = Symbol('odd', integer=True, positive=True, odd=True)
    for m, modulus in [(2*q + 1, 2*q + 1), (Integer(0), 2*q + 1), (3*(2*q + 1), 2*q + 1), (odd, odd), (Integer(0), odd),
                       (2*q + 3, 2*q + 3), (Integer(0), 2*q + 3), (Integer(9), Integer(3)), (Integer(2), Integer(7))]:
        assert rc.logic_call('jacobi_symbol', [m, modulus]) == jacobi_symbol(m, modulus), (m, modulus)


def test_chinese_remainder_of_residues_outside_the_range() -> None:
    port = load("sympy_extras_rs.polys.modulargroebner")
    for u, m, v, p in ((14, 3, 0, 5), (-475, 3, 330, 184), (318, 131, 446, 195), (-38, 52, 398, 1)):
        found = port.chinese_remainder(u, m, v, p)
        assert 0 <= found < m*p and (found - u) % m == 0 and (found - v) % p == 0


def _solve(statements: Any, unknowns: Any = None, assumptions: Any = (), domain: Any = None, cases: bool = False) -> Any:
    items = list(statements) if isinstance(statements, (list, tuple)) else [statements]
    given = list(assumptions) if isinstance(assumptions, (list, tuple)) else [assumptions]
    wanted = NONE if unknowns is None else Tuple(*(unknowns if isinstance(unknowns, (list, tuple)) else [unknowns]))
    return rc.logic_call('assume_solve', [Tuple(*items), wanted, Tuple(*given), NONE if domain is None else domain,
                                          Symbol('True' if cases else 'False'), Symbol('formula')])


@pytest.mark.parametrize('name', ['integer_linear_equation_with_two_parameters'])
def test_solve_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.assumptions.tests.test_solve_native')
    monkeypatch.setattr(known, 'solve', _solve)
    getattr(known, 'test_' + name)()


# ---------------------------------------------------------------------------
# roots (006671d0)

def _roots(f: Any, *gens: Any, filter: Optional[str] = None, predicate: Any = None) -> Any:
    if predicate is not None:
        found = rc.roots(f, list(gens))
        return {r: m for r, m in found.items() if predicate(r)}
    return rc.roots(f, list(gens)) if filter is None else rc.roots(f, list(gens), filter=filter)


@pytest.mark.parametrize('name', ['filters_keep_the_roots_of_the_casus_irreducibilis',
                                  'filters_and_predicates_apply_to_the_root_zero'])
def test_roots_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.polys.tests.test_polyroots')
    monkeypatch.setattr(known, 'roots', _roots)
    getattr(known, 'test_' + name)()


def test_binomial_radicals_are_the_indexed_roots() -> None:
    # rootof(x**8 + 1, 4) was 0.38 - 0.92*I, the root of index 4 is 0.92 - 0.38*I
    from sympy_extras.polys.complexrootof import all_roots, rootof
    from sympy_extras.polys.roots import radical_form
    for f, size in [(x**8 + 1, 8), (2*x**6 + 5, 6), (x**6 - 7, 6), (x**5 + Rational(1, 3), 5)]:
        found = rc.logic_call('all_roots', [f, Integer(0), true])
        assert list(found.args) == all_roots(f), f
        for k in range(size):
            assert rc.logic_call('rootof', [f, Integer(k), Integer(0), true]) == rootof(f, k), (f, k)
            node = rootof(f, k, radicals=False)
            form = _or_none(rc.logic_call('radical_form', [node]))
            assert form == radical_form(node), (f, k)


# ---------------------------------------------------------------------------
# matrices (a61a8e3d)

def _matrix_power(m: ExprMatrix, exponent: Any) -> ExprMatrix:
    e = exponent if isinstance(exponent, Expr) else Integer(exponent)
    found = rc.logic_call('matfunctions', [Symbol('matrix_power'), Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries)), e])
    return ExprMatrix(int(found.args[0]), int(found.args[1]), list(found.args[2].args))


@pytest.mark.parametrize('name', ['power_of_a_nilpotent_block_in_closed_form',
                                  'powers_below_the_index_of_the_eigenvalue_zero'])
def test_matrix_powers(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.matrices.tests.test_functions')
    monkeypatch.setattr(known, 'matrix_power', _matrix_power)
    getattr(known, 'test_' + name)()


# ---------------------------------------------------------------------------
# periods, optima, special points, Laplace (94630981)

def test_periods_with_parameters() -> None:
    from sympy_extras.calculus.util import periodicity
    from sympy_extras.functions import Abs, sin, tan
    from sympy_extras.core import Mod
    for f in (sin(b*x), Mod(b*x, 3), Mod(x, -3), Mod(x, b), sin(b*c*x), tan(x/b), b*sin(x)**2, sin(x/3) + Mod(x, 2)):
        found = rc.logic_call('periodicity', [Symbol('periodicity'), f, x, false])
        assert (None if found == Tuple() else found) == periodicity(f, x), f
    assert str(rc.logic_call('periodicity', [Symbol('periodicity'), Mod(x, b), x, false])) == str(Abs(b))


def test_cancelled_denominators_stay_excluded() -> None:
    from sympy_extras.calculus.optimization import minimize_parametric, value_range
    f = (x**2 - 1)/(x - 1)
    region = And(x >= 1, x <= 2)
    assert rc.logic_call('calculus', [Symbol('value_range'), f, true, NONE]) == value_range(f)
    optimum = rc.logic_call('calculus', [Symbol('minimize'), f, region, NONE])
    assert optimum.args[0] == 2 and str(optimum.args[1]) == 'False' and optimum.args[2] == Tuple()
    assert str(rc.logic_call('calculus', [Symbol('minimize'), (x**3 - x)/x, true, NONE]).args[1]) == 'False'
    found = rc.logic_call('calculus', [Symbol('minimize_parametric'), z*f, region, NONE, Tuple(z)])
    assert [tuple(case.args) for case in found.args] == [tuple(case) for case in minimize_parametric(z*f, region, parameters=[z])]


def test_the_zeros_of_an_absolute_value_are_those_of_its_argument() -> None:
    found = rc.logic_call('special_values', [Symbol('points'), 1/fn.Abs(a*b), Tuple(a, b), Tuple()])
    assert found == Tuple(Tuple(Tuple(a, Integer(0))), Tuple(Tuple(b, Integer(0))))


def test_laplace_transform_with_a_parameter_of_known_sign() -> None:
    from sympy_extras.integrals.laplace import laplace_rules
    f = fn.Abs(fn.sin(c*t))
    found = rc.logic_call('residues', [Symbol('laplace_rules'), f, t, s, Integer(0), Tuple(c > 0), Symbol('full')])
    expected = laplace_rules(f, t, s, [c > 0])
    assert expected is not None and tuple(found.args) == (expected.value, expected.condition)


# ---------------------------------------------------------------------------
# sets, limits, sums, radicals (6e515baa, 1e2a1151, c3a6b230, ac82365e)

def _condition_set(variable: Any, condition: Any, base: Any) -> Any:
    return rc.logic_call('condition_set', [variable, condition, base])


@pytest.mark.parametrize('name', ['equations_between_numbers_decided', 'nested_conditions_which_contradict_each_other'])
def test_condition_sets(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.sets.tests.test_conditionset')
    monkeypatch.setattr(known, 'condition_set', _condition_set)
    monkeypatch.setattr('sympy_extras.sets.conditionset.condition_set', _condition_set)
    getattr(known, 'test_' + name)()


def test_union_sorted_with_a_real_number_written_with_complex_radicals() -> None:
    from sympy_extras.sets.sets import finite_set, interval, union
    w = Integer(1)/2 + sqrt(3)*I/2
    root = w**(-Integer(1)/3) + w**(Integer(1)/3)
    parts = [interval(Integer(5), Integer(6)), finite_set(root)]
    assert rc.logic_call('union', parts) == union(*parts)


def test_arctangent_of_an_argument_with_an_infinite_value() -> None:
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import atan
    for p in (Symbol('a', real=True), a):
        for e, point, side in ((atan(1/(p*x)), Integer(0), '+'), (atan(1/(p*x)), Integer(0), '-'),
                               (atan(p/x), Integer(0), '+'), (atan(p*x), oo, '-')):
            found = rc.logic_call('series', [Symbol('limit'), e, x, point, Symbol(side)])
            assert found == limit(e, x, point, side), (e, point, side)


def test_unevaluated_limits_of_sums() -> None:
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    k = Symbol('k')
    zero = Add(Integer(-1), Integer(1))
    term = fn.RisingFactorial(k + 1, -k)
    assert rc.logic_call('sum_doit', [Sum(term, (k, Integer(0), zero))]) == 1
    assert rc.logic_call('product_doit', [Product(term, (k, Integer(0), zero))]) == 1
    for upper, value in ((zero, 1.0), (Add(Integer(2), Integer(1)), 8/3)):
        found = rc.numeric_value(Sum(1/fn.factorial(k), (k, Integer(0), upper)), 60)
        assert found is not None and abs(complex(*map(float, found)) - value) < 1e-15


def test_radsimp_drops_a_radical_whose_terms_cancel() -> None:
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import log
    r = sqrt(-I)
    for e in (1/(r - 2), log(1/(r - 2)), log((Rational(1, 2) + r)/(r - 2)) - log((Rational(1, 2) - r)/(-r - 2))):
        found = rc.logic_call('radsimp', [Symbol('radsimp'), e, true, Integer(4)])
        assert abs(to_complex(found) - to_complex(e)) < 1e-12, (e, found)


def test_principal_branch_of_zero() -> None:
    from sympy_extras.core import pi
    for period in (2*pi, Integer(3), oo, -Symbol('w', negative=True)):
        assert rc.logic_call('principal_branch', [Integer(0), period]) == 0


def test_condition_set_of_a_parameter() -> None:
    # (the cases of a vanishing coefficient are the relation Ne(a, 0))
    from sympy_extras.sets.sets import finite_set
    assert _condition_set(x, Ne(a, 0), finite_set(2/a)).args[1] == Ne(a, 0)


# ---------------------------------------------------------------------------
# partial differential equations (c3a6b230)

def test_first_order_equations_give_an_arbitrary_function() -> None:
    from sympy_extras.solvers.pde import check_pde_solution
    u = Function('u')(t, x)
    for pde in (u.diff(t) + x*u.diff(x), u + 2*u.diff(t) - 2*u.diff(x), u.diff(t) - t*u.diff(x), t*u.diff(t) + x*u.diff(x) + u):
        found = rc.logic_call('systems', [Symbol('pdsolve_lie'), pde, u, Integer(2), Symbol('yes')])
        assert any('F(' in str(solution) for solution in found.args), (pde, found)
        for solution in found.args:
            assert check_pde_solution(pde, u, solution.args[1]), (pde, solution)
