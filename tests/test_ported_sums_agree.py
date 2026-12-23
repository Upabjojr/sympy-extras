"""The Python regression tests of the sums, products and special values of the
parameters (77b5ccd5 ... d46496cc), which check the answers term by term or
against mpmath, run with the functions of the Rust port in the place of the
Python ones, and the answers of the two compared as strings."""
from __future__ import annotations

import importlib
from typing import Any

import mpmath
import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.expr import Expr, to_expr

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')


def _none(found: Any) -> Any:
    return None if str(found) == 'NONE' else found


def _limits(limit: Any) -> Tuple:
    items: Any = limit.args if isinstance(limit, Tuple) else limit
    v, a, b = items
    return Tuple(v, to_expr(a), to_expr(b))


def _flag(special_values: bool) -> list[Any]:
    return [] if special_values else [Symbol('nospecial')]


def _summation(f: Any, limit: Any, special_values: bool = True) -> Any:
    return rc.logic_call('summation', [to_expr(f), _limits(limit), *_flag(special_values)])


def _product(f: Any, limit: Any, special_values: bool = True) -> Any:
    return rc.logic_call('product', [to_expr(f), _limits(limit), *_flag(special_values)])


def _sum_doit(s: Any, deep: bool = True, special_values: bool = True) -> Any:
    return rc.logic_call('sum_doit', [s])


def _product_doit(p: Any, deep: bool = True, special_values: bool = True) -> Any:
    return rc.logic_call('product_doit', [p])


def _zeilberger_sum(term: Any, limit: Any, n: Any = None, max_order: int = 4, special_values: bool = True) -> Any:
    return _none(rc.logic_call('zeilberger', [Symbol('zeilberger_sum'), to_expr(term), _limits(limit),
                                              NONE if n is None else n, NONE, Integer(max_order),
                                              Integer(int(special_values))]))


def _common_zeros(conditions: Any, parameters: Any) -> Any:
    found = rc.logic_call('series', [Symbol('common_zeros'), Tuple(*conditions), Tuple(*parameters)])
    return [(zero.args[0], {p: v for p, v in (pair.args for pair in zero.args[1:])}) for zero in found.args]


def _sum_convergence_conditions(term: Any, k: Any, parameters: Any) -> Any:
    found = _none(rc.logic_call('series', [Symbol('sum_convergence_conditions'), term, k, Tuple(*parameters)]))
    return None if found is None else list(found.args)


def _infinite_rational_product(term: Any, k: Any, m: Any) -> Any:
    return _none(rc.logic_call('series', [Symbol('infinite_rational_product'), term, k, m]))


def _limit(e: Any, z: Any, z0: Any, dir: str = '+') -> Any:
    return rc.logic_call('series', [Symbol('limit'), to_expr(e), z, to_expr(z0), Symbol(dir)])


def _limit_seq(e: Any, n: Any = None, trials: int = 5) -> Any:
    return _none(rc.logic_call('limit_seq', [Symbol('limit'), e, NONE if n is None else n, Integer(trials)]))


def _lowergamma(a: Any, x: Any) -> Any:
    return rc.logic_call('lowergamma', [to_expr(a), to_expr(x)])


def _lerchphi(z: Any, s: Any, a: Any) -> Any:
    return rc.logic_call('lerchphi', [to_expr(z), to_expr(s), to_expr(a)])


def _hyper(ap: Any, bq: Any, z: Any) -> Any:
    return rc.logic_call('hyper', [Tuple(*map(to_expr, ap)), Tuple(*map(to_expr, bq)), to_expr(z)])


def _hyperexpand(f: Any) -> Any:
    from sympy_extras.core import false
    return rc.logic_call('hyperexpand', [f, false, Symbol('default'), NONE])


def _solve(statements: Any, unknown: Any, domain: Any = None, domain_rule: str = 'formula') -> Any:
    return rc.logic_call('assume_solve', [Tuple(statements), Tuple(unknown), Tuple(), NONE if domain is None else domain,
                                          Symbol('False'), Symbol(domain_rule)])


def _defined_where(e: Any, real: Any) -> Any:
    return list(rc.logic_call('domainrule', [Symbol('defined_where'), e, Tuple(*real)]).args)


def _point(point: Any) -> Tuple:
    return Tuple(*[Tuple(p, v) for p, v in point.items()])


def _points(found: Any) -> list[Any]:
    return [{p: v for p, v in (pair.args for pair in point.args)} for point in found.args]


def _special_points(value: Any, parameters: Any, assumptions: Any = None) -> Any:
    return _points(rc.logic_call('special_values', [Symbol('points'), value, Tuple(*parameters), Tuple()]))


def _replaced_at_point(e: Any, point: Any) -> Any:
    return rc.logic_call('special_values', [Symbol('replaced'), e, _point(point)])


_CONCRETE = 'sympy_extras.concrete.'
_SUMS: dict[str, Any] = {
    'summation': _summation, _CONCRETE + 'summations.summation': _summation, _CONCRETE + 'summations.sum_doit': _sum_doit}
_PRODUCTS: dict[str, Any] = {'product': _product, 'infinite_rational_product': _infinite_rational_product}
_ZEROS: dict[str, Any] = {
    'common_zeros': _common_zeros, 'sum_convergence_conditions': _sum_convergence_conditions,
    _CONCRETE + 'summations.sum_doit': _sum_doit, _CONCRETE + 'products.product_doit': _product_doit}
_GAMMA: dict[str, Any] = {'lowergamma': _lowergamma, 'sympy_extras.functions.lowergamma': _lowergamma}
_HYPER: dict[str, Any] = {
    'hyper': _hyper, 'sympy_extras.functions.special.hyper.hyper': _hyper,
    'sympy_extras.simplify.hyperexpand.hyperexpand': _hyperexpand}
_DOMAINS: dict[str, Any] = {'solve': _solve, 'defined_where': _defined_where}


def _all(module: str, functions: dict[str, Any], names: str) -> list[tuple[str, str, dict[str, Any]]]:
    return [(module, 'test_' + name, functions) for name in names.split()]


CASES: list[tuple[str, str, dict[str, Any]]] = (
    _all('concrete.tests.test_summations', _SUMS,
         'divergent_partial_fractions_with_symbolic_coefficients_are_not_added '
         'geometric_sum_of_negative_powers_at_a_zero_base closed_forms_with_zoo_are_left_unevaluated '
         'hypergeometric_sum_with_a_binomial_below_the_range gosper_sum_at_the_empty_range '
         'hypergeometric_series_which_ends_at_a_zero_of_the_term '
         'infinite_sum_with_a_quotient_of_gamma_functions_at_their_poles '
         'hypergeometric_series_with_a_zero_of_the_term_at_a_parameter_value sum_by_divergent_lerchphi_functions '
         'finite_hypergeometric_sum_before_a_pole_of_the_term '
         'finite_hypergeometric_sum_with_a_lower_parameter_which_cancels '
         'infinite_sum_with_a_zero_of_a_polynomial_factor_at_a_parameter_value '
         'infinite_sum_without_polar_numbers_on_the_principal_sheet finite_sum_at_a_pole_of_lowergamma '
         'finite_sum_at_a_point_of_the_parameter_and_the_limit finite_sum_at_every_pole_of_the_gosper_closed_form '
         'finite_sum_at_a_zero_base_with_a_negative_exponent_at_the_point '
         'empty_sum_whose_term_has_a_pole_at_a_parameter_value '
         'telescoping_sums_with_rising_factorials_and_signs_are_fast '
         'sum_at_a_zero_base_over_the_reversed_half_line')
    + _all('concrete.tests.test_sum_checks', _SUMS,
           'telescoping_series_with_a_parameter_converges_where_the_shifted_term_vanishes '
           'telescoping_series_with_a_parameter_has_the_telescoped_value_where_it_converges '
           'binomial_coefficients_of_the_index_are_summed_as_polynomials '
           'series_of_powers_over_factorials_of_a_shifted_index_at_a_zero_base '
           'series_with_an_incomplete_gamma_function_at_its_pole series_in_the_square_of_a_symbol_is_even '
           'terminating_series_from_a_positive_lower_limit hypergeometric_series_whose_generic_first_term_is_zero '
           'series_with_an_inverse_hyperbolic_tangent_at_its_singular_point')
    + _all('concrete.tests.test_sum_checks', {**_SUMS, 'sympy_extras.functions.lerchphi': _lerchphi},
           'lerch_phi_at_a_zero_shift_is_infinite')
    + _all('concrete.tests.test_zeilberger', {'zeilberger_sum': _zeilberger_sum},
           'closed_form_below_the_start_of_the_recurrence closed_form_with_gamma_functions_at_a_parameter_value '
           'closed_form_at_the_zero_of_the_base_of_a_power closed_form_at_a_point_of_the_parameter_and_the_limit '
           'closed_form_at_a_parameter_value_below_the_range')
    + _all('concrete.tests.test_products', _PRODUCTS,
           'product_of_a_linear_factor_has_a_case_where_its_closed_form_is_undefined wallis_product')
    + _all('concrete.tests.test_infinite_products', _PRODUCTS,
           'infinite_products_of_rational_terms_without_parameters infinite_product_with_roots_as_crootof '
           'infinite_product_with_a_zero_factor_or_a_pole_in_the_range infinite_product_over_the_negative_integers '
           'euler_sine_product_has_the_case_of_its_isolated_value '
           'infinite_product_convergent_at_isolated_values_only '
           'infinite_product_with_a_parameter_is_defined_at_integer_roots infinite_rational_product_directly')
    + _all('concrete.tests.test_common_zeros', _ZEROS,
           'common_zeros sums_converging_on_a_line sum_at_the_zero_of_a_definite_form products_converging_on_curves '
           'product_cases_are_not_nested divergent_sums_with_a_vanishing_factor')
    + _all('core.tests.test_limits', {'limit': _limit}, 'functions_of_an_argument_which_jumps_at_the_point')
    + _all('series.tests.test_limitseq', {**_SUMS, 'limit_seq': _limit_seq},
           'polygamma_functions_of_an_argument_which_tends_to_minus_infinity')
    + _all('functions.special.tests.test_incomplete_gamma', _GAMMA, 'lowergamma_at_its_poles')
    + _all('functions.special.tests.test_hyper', _HYPER, 'equal_nonpositive_integer_parameters_are_not_cancelled')
    + _all('simplify.tests.test_hyperexpand', _HYPER,
           'argument_which_is_not_a_symbol_is_expanded_on_its_principal_sheet')
    + _all('solvers.tests.test_domainrule', _DOMAINS,
           'functions_with_poles_of_their_own piecewise_and_sums_have_conditions '
           'complementary_relations_are_not_taken_for_true sums_in_relations_are_normalised'))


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
# the parts which are methods in Python, and the answers of the two compared

def test_series_of_functions_of_a_logarithmic_argument() -> None:
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import atan, log, sin, sqrt, tanh
    x = Symbol('x')
    # atan(1/log(x)) had the series O(x**4): the order of O(1/log(x)) was taken as -1
    for e in (atan(1/log(x)), sin(1/log(x)), tanh(1/log(x)), atan(log(x)), atan(log(log(x))), atan(log(x) + x),
              atan(1/log(x) + x), sin(2 + 1/log(x) + sqrt(x)), log(1 + 1/log(x)), log(2 + 1/log(x) + x)):
        found = rc.logic_call('series', [Symbol('series'), e, x, Integer(0), Integer(3), Symbol('+')])
        assert str(found) == str(e.series(x, 0, 3))
        assert found.free_symbols == {x}, (e, found)
        for j in (10, 20):
            difference = numeric_value((e - found.removeO()).subs(x, Rational(1, 10**j)), 200)
            assert difference is not None and abs(difference) < 10.0**(-2.5*j), (e, j, found)


def test_power_series_of_factored_polynomials() -> None:
    from sympy_extras.core import sqrt
    from sympy_extras.series.formal import FormalPowerSeries, fps
    x = Symbol('x')
    for p in ((x + Rational(1, 3))*(x + 1), (x + Rational(1, 3))/sqrt(2), (x + 1)**3*(2*x - 5)):
        flags = [Symbol(v) for v in ('True', 'True', 'False')]
        found = rc.logic_call('calculus', [Symbol('formal'), Symbol('truncate'), p, x, Integer(0), Integer(1), *flags])
        expected = fps(p, x)
        assert isinstance(expected, FormalPowerSeries)
        assert found == expected.truncate(), p


def test_radius_with_equal_nonpositive_integer_parameters() -> None:
    from sympy_extras.functions.special.hyper import Hyper
    m, n, z = Symbol('m', integer=True), Symbol('n', integer=True), Symbol('z')
    cases: list[tuple[list[Any], list[Any]]] = [
        ([-2, 1], [-2]), ([1 - n, 1], [-m]), ([-n, 1, 2], [-m]), ([n], [m]), ([0], [0]), ([-1, 1, 2], [-4])]
    for ap, bq in cases:
        node = Hyper([to_expr(p) for p in ap], [to_expr(p) for p in bq], z)
        assert str(rc.logic_call('hyper_radius', [node])) == str(node.radius_of_convergence), node


def test_numerical_lerchphi_of_the_alternating_series() -> None:
    from sympy_extras.core import I
    from sympy_extras.functions.special.zeta_functions import LerchPhi
    for order in (1, 2, 3):
        for re, im in ((Rational(16, 3), Integer(0)), (Rational(-7, 2), Integer(0)), (Integer(2), Integer(-3)),
                       (Rational(-21, 4), Rational(1, 2))):
            found = rc.numeric_value(LerchPhi(Integer(-1), Integer(order), re + im*I), 100)
            with mpmath.workdps(40):
                a = mpmath.mpc(mpmath.mpf(re.p)/re.q, mpmath.mpf(im.p)/im.q)
                expected = mpmath.lerchphi(-1, order, a)
                assert found is not None
                value = mpmath.mpc(*[mpmath.mpf(part.numerator)/part.denominator for part in found])
                assert abs(value - expected) < 1e-25*max(1, abs(expected))


def test_points_at_real_roots_of_cubics() -> None:
    from sympy_extras._special_values import equality_points
    from sympy_extras.functions import cos, exp
    from sympy_extras.polys.complexrootof import rootof
    a, x = Symbol('a'), Symbol('x')
    third = Rational(1, 3)
    assert _special_points(1/(a**3 - 2), [a]) == [{a: 2**third}]
    assert _special_points(1/((a - 1)*(a**3 - 2)), [a]) == [{a: 1}, {a: 2**third}]
    value = (exp(a**3 - 3*a + 1) - 1)/(a**3 - 3*a + 1)
    found = _special_points(value, [a])
    assert sorted(found, key=lambda point: str(point[a])) == [{a: -2*cos(pi/9)}, {a: 2*cos(2*pi/9)},
                                                              {a: 2*cos(4*pi/9)}]
    found = _special_points(1/(a**3 - 4*a + 1), [a])
    assert found == [{a: rootof(a**3 - 4*a + 1, i)} for i in range(3)]
    root = 2*cos(2*pi/9)
    assert _replaced_at_point(x*(a**3 - 3*a + 1) + a**4, {a: root}) == _replaced_at_point(3*a**2 - a, {a: root})
    assert _replaced_at_point(exp((a**3 - 3*a + 1)*x), {a: root}) == 1
    cases = rc.logic_call('special_values', [Symbol('algebraic'), value, Tuple(a), Integer(1)])
    assert len(equality_points(cases, [a])) == 3


_K, _N, _M = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('m', integer=True, nonnegative=True)
_A, _B, _X = Symbol('a'), Symbol('b'), Symbol('x')


def _answers() -> list[tuple[Expr, Any, Any]]:
    from sympy_extras.functions import binomial, factorial, rf
    k, n, a, b, x = _K, _N, _A, _B, _X
    return [
        (a**(-k), 0, n), (-3/a**k, 0, n - 1), (1/(k*(k - 1)), 1, n), ((-1)**k*binomial(n, k)/(k + 2), 0, n - 1),
        (binomial(n, k)**2/2**k, 0, n - 1), (binomial(a, k)/2**k, 2, oo), (1/(k**2 - a**2), 1, oo),
        ((k - 3)*x**k/factorial(k), 0, oo), (1/((a + k)*factorial(k)), 0, oo), (1/rf(a, k), 0, n),
        (k*binomial(a, k)/binomial(n, k), 1, n), (x**k/k - x**(k + 1)/(k + 1), 2, oo), (x**k - x**(k + 1), 2, oo),
        (binomial(k, 2), 0, n), (binomial(k, 3)*x**k, 0, n), (x**k/factorial(k + a), 1, oo), (x**(2*k)/rf(a, k), 0, oo),
        (x**k/(k**2 - Rational(1, 4)), 1, oo), ((a*k + b)/(k*(k + 1)), 1, oo), (((a - b)*k + 1)/(k**2 + 1), 1, oo),
        ((a + b + 3)/k, 1, oo), (1/(k*(k + a**2 + b**2)), 1, oo), (x**k*binomial(2, k), 1, oo),
        (1/(k + 3) - 1/(k + 4), 0, oo), ((-1)**k*(2*k + 2*a + 1)/((k + a)*(k + a + 1)), 0, n),
        (2**k*binomial(n, k)/rf(a + 1, k), 1, n), (Rational(-5, 2)/a**k, 1, n - 1)]


@pytest.mark.parametrize('i', range(27))
def test_sums_agree(i: int) -> None:
    from sympy_extras.concrete.summations import summation
    f, low, high = _answers()[i]
    assert str(_summation(f, (_K, low, high))) == str(summation(f, (_K, low, high)))


@pytest.mark.parametrize('i', range(12))
def test_products_agree(i: int) -> None:
    from sympy_extras.concrete.products import product
    k, n, a, b = _K, _N, _A, _B
    cases: list[tuple[Expr, Any, Any]] = [
        (a*k + 1, 1, n), ((a + k)/(a*k + 1), 1, n), (1 - a**2/k**2, 1, oo), ((a + k)/k, 1, oo),
        ((k + a)*(k + b)/(k*(k + 1)), 1, oo), ((k + a)/(k + b), 1, oo), ((k**2 + a*k + b)/(k**2 + 1), 1, oo),
        ((k**2 + a**2 + b**2)/k**2, 1, oo), (1 + 1/k**3, 1, oo), ((k**2 + 1)/(k**2 - 1), 2, oo), (1 + 1/k, 1, oo),
        ((a + k - 4)/(k - 4), -1, oo)]
    f, low, high = cases[i]
    assert str(_product(f, (k, low, high))) == str(product(f, (k, low, high)))


@pytest.mark.parametrize('i', range(6))
def test_zeilberger_sums_agree(i: int) -> None:
    from sympy_extras.concrete.zeilberger import zeilberger_sum
    from sympy_extras.functions import binomial, factorial, rf
    k, n, m, a = _K, _N, _M, _A
    cases: list[tuple[Expr, Any, Any, Symbol]] = [
        ((-1)**k*binomial(n, k)*binomial(n + k, k), 0, n, n), (a**k*k*binomial(n, k), 0, n + 1, n), (binomial(n, k), 0, n, n),
        ((-1)**k*rf(a, k)*binomial(m, k)/factorial(k), 1, m, m), (k*(-a)**k*binomial(n, k), 0, n, n),
        ((-1)**k*binomial(n, k)/binomial(a + k, k), 0, n, n)]
    f, low, high, over = cases[i]
    assert str(_zeilberger_sum(f, (k, low, high), over)) == str(zeilberger_sum(f, (k, low, high), over))
