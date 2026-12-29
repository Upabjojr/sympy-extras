"""The limits of sequences and the integrals of the limits round and of the
known bugs, batches 30 and 31 (``series/limitseq.py`` with
``sequenceclasses.py`` and ``sequencenumbers.py``, ``series/formal.py``,
``integrals/*``): the Python regression tests run with the functions of the
Rust port in the place of the Python ones, and the answers of the two
compared."""
from __future__ import annotations

import importlib
import re
from typing import Any, Callable

import pytest

from sympy_extras.assumptions.facts import element
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import (E, GoldenRatio, Integer, Rational, S, Symbol, Tuple, evaluate, mod, oo, pi, sqrt)
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import (andre, atan, bell, bernoulli, ceiling, cos, euler, exp, factorial, fibonacci, floor,
                                    frac, genocchi, hyper, log, lucas, partition, sin, sinh, tan, tribonacci)
from sympy_extras.integrals import dfinite, reduction, telescoping
from sympy_extras.integrals.antiderivative import _arctangent_shape, quick_shape
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.marichev import combined_hypergeometric
from sympy_extras.sets import Naturals
from sympy_extras.series.formal import FormalPowerSeries, fps
from sympy_extras.series.limitseq import limit_seq
from sympy_extras.series.sequenceclasses import class_forms, dense_oscillations
from sympy_extras.series.sequencenumbers import _bell_shifts, exact_number_forms, number_equivalents

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')

n = Symbol('n', integer=True, positive=True)
k = Symbol('k', integer=True)
x, t, w = Symbol('x'), Symbol('t'), Symbol('w', positive=True)


# ---------------------------------------------------------------------------
# the functions of the Rust port under the names of the Python ones

def _none(found: Any) -> Any:
    return None if str(found) == 'NONE' else found


def _items(assumptions: Any) -> Tuple:
    if assumptions is None:
        return Tuple()
    return Tuple(*assumptions) if isinstance(assumptions, (list, tuple)) else Tuple(assumptions)


def _limit_seq(e: Any, index: Any = None, trials: int = 5) -> Any:
    return _none(rc.logic_call('limit_seq', [Symbol('limit'), to_expr(e), NONE if index is None else index,
                                             Integer(trials)]))


def _sequence(name: str, e: Any, index: Any) -> Any:
    return _none(rc.logic_call('limit_seq', [Symbol(name), to_expr(e), index]))


def _number_equivalents(e: Any, index: Any) -> Any:
    return _sequence('number_equivalents', e, index)


def _limit(e: Any, z: Any, z0: Any, dir: str = '+') -> Any:
    return rc.logic_call('series', [Symbol('limit'), to_expr(e), z, to_expr(z0), Symbol(dir)])


def _definite(f: Any, limits: Any, assumptions: Any = None) -> Any:
    v, a, b = limits
    return rc.logic_call('definite', [Symbol('integral'), to_expr(f), v, to_expr(a), to_expr(b), _items(assumptions),
                                      Tuple()])


def _indefinite(f: Any, v: Any) -> Any:
    return rc.logic_call('indefinite', [Symbol('integral'), to_expr(f), v, Symbol('True')])


def _antiderivative_call(name: str, *args: Any) -> Any:
    return _none(rc.logic_call('antiderivative', [Symbol(name), *args]))


def _antiderivative(f: Any, v: Any, assumptions: Any = None) -> Any:
    assert assumptions is None
    return _antiderivative_call('antiderivative', f, v)


def _real_logarithms(F: Any, v: Any) -> Any:
    return _antiderivative_call('real_logarithms', F, v)


def _one_sided_limit(F: Any, v: Any, point: Any, direction: str, assumptions: Any = None) -> Any:
    return _antiderivative_call('limit', F, v, to_expr(point), Symbol(direction), *_items(assumptions).args)


def _rust_arctangent_shape(f: Any, v: Any) -> bool:
    return str(_antiderivative_call('arctangent_shape', f, v)).lower() == 'true'


def _telescoping(name: str) -> Callable[..., Any]:
    def call(F: Any, v: Any, a: Any, b: Any, parameter: Any, assumptions: Any = None) -> Any:
        found = _none(rc.logic_call('telescoping', [Symbol(name), to_expr(F), v, to_expr(a), to_expr(b), parameter,
                                                    _items(assumptions), Integer(0)]))
        if found is None or name.endswith('_ode'):
            return found
        return ConditionalValue(found.args[0], found.args[1])
    return call


_SERIES = 'sympy_extras.series.'
_SEQUENCES: dict[str, Any] = {
    'limit_seq': _limit_seq, 'number_equivalents': _number_equivalents, 'sympy_extras.core.limits.limit': _limit,
    _SERIES + 'sequencenumbers.number_equivalents': _number_equivalents}
_INTEGRALS: dict[str, Any] = {
    'definite_integral': _definite, 'antiderivative': _antiderivative, 'real_logarithms': _real_logarithms,
    'one_sided_limit': _one_sided_limit, '_arctangent_shape': _rust_arctangent_shape}
_TELESCOPING: dict[str, Any] = {
    'holonomic_ode': _telescoping('holonomic_ode'), 'holonomic_integral': _telescoping('holonomic_integral'),
    'dfinite_ode': _telescoping('dfinite_ode'), 'dfinite_integral': _telescoping('dfinite_integral'),
    'sympy_extras.integrals.reduction.reduction_ode': _telescoping('reduction_ode'),
    'sympy_extras.integrals.reduction.reduction_integral': _telescoping('reduction_integral')}


def _all(module: str, functions: dict[str, Any], names: str) -> list[tuple[str, str, dict[str, Any]]]:
    return [(module, 'test_' + name, functions) for name in names.split()]


CASES: list[tuple[str, str, dict[str, Any]]] = (
    _all('series.tests.test_limits_round_LC', _SEQUENCES,
         'bounds_of_a_function_are_not_those_of_the_sequence factorial_times_a_series_constant '
         'integer_parts_and_signs_by_the_classes bernoulli_euler_and_genocchi_numbers '
         'lucas_bell_tribonacci_andre_and_partition_numbers roots_by_the_quotients_of_consecutive_terms '
         'simpler_forms_of_numbers limit_in_an_integer_variable_at_infinity '
         'convergent_products_without_a_closed_form means_of_fractional_parts')
    + _all('series.tests.test_known_bugs_31', _SEQUENCES, 'quotient_of_bell_numbers')
    + _all('series.tests.test_sympy_issue_32055_F', _SEQUENCES, 'lg6_limit_seq_of_rounded_sequences')
    + _all('integrals.tests.test_known_bugs_30', _INTEGRALS,
           'arctangent_across_its_jump bessel_j0_under_statements')
    + _all('integrals.tests.test_known_bugs_31', _INTEGRALS,
           'arctangent_of_a_reciprocal_at_every_real_point arctangent_of_a_reciprocal_at_zero')
    + _all('integrals.tests.test_telescoping_native', _TELESCOPING, 'singularities_inside_the_range')
    + _all('integrals.tests.test_dfinite_native', _TELESCOPING,
           'equations_across_a_pole integer_parameters_are_refused'))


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
# the answers of the two compared

def _text(value: Any) -> str:
    """The value as a string without the numbers of the dummies."""
    if isinstance(value, ConditionalValue):
        value = Tuple(value.value, value.condition)
    return re.sub(r'\b_?([a-zA-Z]+)\d+\b', r'\1', str(value))


def _sequences() -> list[Expr]:
    return [
        sin(pi*sqrt(n**2 + 1)), n*sin(pi*sqrt(n**2 + 1)), n*sin(pi*(n + 1/n)), sin(2**n), sin(n**2), sin(sqrt(n)),
        cos(log(n)), sin(pi*sqrt(2)*n), tan(pi*sqrt(n**2 + n)), n*sin(2*pi*E*factorial(n)),
        n*sin(pi*E*factorial(n)), n*sin(2*pi*factorial(n)/E), n*sin(2*pi*sinh(1)*factorial(n)),
        sin(pi*E*factorial(n)/2)**2, n*sin(2*pi*(E + cos(1))*factorial(n)), frac(n/2), frac(n/3 + Rational(1, 2)),
        ceiling(n/2) - n/2, floor(n**2/3)/n**2, (-1)**floor(n/2), (-1)**(n*(n - 1)/2), mod(n, 2)/n,
        bernoulli(2*n + 2)/(bernoulli(2*n)*n**2), bernoulli(n)*(2*pi)**n/factorial(n),
        euler(2*n + 2)/(euler(2*n)*n**2), genocchi(2*n)*(2*pi)**(2*n)/((-1)**n*factorial(2*n)*(4**n - 1)),
        lucas(n)/fibonacci(n), fibonacci(n)**(1/n), bell(n)/factorial(n), bell(n + 1)/bell(n),
        tribonacci(n + 1)/tribonacci(n), andre(n)*(pi/2)**(n + 1)/factorial(n),
        partition(n)*4*sqrt(3)*n/exp(pi*sqrt(2*n/3)), (n**n/factorial(n))**(1/n),
        (factorial(2*n)/(factorial(n)*n**n))**(1/n), Product(1 + k/n, (k, 1, n))**(1/n),
        Product(1 + 1/k**2, (k, 1, n)), Product((k**3 - 1)/(k**3 + 1), (k, 2, n)), fibonacci(2*n)/fibonacci(n)**2,
        fibonacci(n)*sqrt(5)/GoldenRatio**n, n*sin(pi/(2*n)), Product(1 + 1/2**k, (k, 1, n)),
        Product(1 + 1/2**k, (k, 1, n))/(n + 1)*n, Product(1 + 1/k, (k, 1, n))/n,
        Sum(frac(k*sqrt(2)), (k, 1, n))/n, Sum(frac(k*sqrt(2))**2, (k, 1, n))/n, Sum(frac(k/3), (k, 1, n))/n,
        Sum(frac(k*pi), (k, 1, n))**2/n**2]


@pytest.mark.parametrize('i', range(48))
def test_sequences(i: int) -> None:
    e = _sequences()[i]
    assert _text(_limit_seq(e, n)) == _text(limit_seq(e, n)), e


def test_count_of_the_sequences() -> None:
    assert len(_sequences()) == 48


def test_forms_on_the_classes_of_the_index() -> None:
    for e in (frac(n/2), sin(pi*sqrt(n**2 + 1)), sin(pi*n**2/3 + 1/n), tan(pi*n/4), floor(n**2/3 + Rational(1, 2)),
              (-1)**(n*(n - 1)/2), bernoulli(n) + euler(3*n + 1), sin(pi*E*factorial(n)/3 + 1/n), sin(n), sin(2**n),
              cos(2*pi*(E + 1/E)*factorial(2*n + 1)), Sum(sin(pi*k*n), (k, 1, n))):
        expected = Tuple(*[Tuple(form.node, Integer(form.period), Tuple(*[form.at(j) for j in range(form.period)]))
                           for form in class_forms(e, n, set())])
        assert _text(_sequence('class_forms', e, n)) == _text(expected), e


def test_dense_oscillations() -> None:
    a = Symbol('a', real=True)
    for e in (sin(n**2), sin(sqrt(n)), sin(pi*n/2), sin(2**n), sin(pi*n + log(n)), sin(a*n), frac(sqrt(2)*n),
              floor(n/2), sin(n*log(n)), sin(n + 1/n), sin(n + log(n)), n):
        found = str(_sequence('dense_oscillations', e, n)).lower() == 'true'
        assert found == dense_oscillations(e, n), e


def test_combinatorial_numbers() -> None:
    for e in (bernoulli(2*n), bernoulli(n), lucas(n + 1), genocchi(2*n)/n, factorial(n)):
        assert _text(_sequence('exact_number_forms', e, n)) == _text(exact_number_forms(e, n)), e
    for e in (euler(2*n)/factorial(2*n), euler(n), tribonacci(n) + 1, andre(n), partition(n)**2, bell(n)**(1/n)/n,
              bell(n)**n, bell(n + 1)/bell(n), bell(n + 1)/bell(n) + 1, factorial(n)):
        assert _text(_sequence('number_equivalents', e, n)) == _text(number_equivalents(e, n)), e
    for e in (bell(n + 2)/bell(n), bell(n - 1)*bell(n + 1)/bell(n)**2, bell(n)*bell(2*n)):
        assert _text(_sequence('bell_shifts', e, n)) == _text(_bell_shifts(e, n)), e


def test_combined_hypergeometric_functions() -> None:
    h = Rational(1, 2)
    first, second = hyper([-h], [h, 1], -w**2/4), hyper([h], [3*h, 2], -w**2/4)
    for e in (2*first - w**2*second, first + second, 2*first, first + 1, first + hyper([h], [3*h, 2], w), w**2 + w,
              hyper([1], [2], w) + hyper([2], [3], w), 3*hyper([1], [2], w) + w*hyper([2], [3], w)):
        found = rc.logic_call('marichev', [Symbol('combined_hypergeometric'), e])
        assert _text(found) == _text(combined_hypergeometric(e)), e


def test_shape_of_an_arctangent() -> None:
    for f in (pi/2 - x**2*atan(2*x + 1), atan(x)**2, exp(x)*atan(x), atan(x)*atan(x + 1), atan(x**2), x*atan(x)):
        assert _rust_arctangent_shape(f, x) == _arctangent_shape(f, x), f
        assert str(_antiderivative_call('shape', f, x).args[1]).lower() == str(quick_shape(f, x)).lower(), f


def _definite_cases() -> list[tuple[Expr, tuple[Symbol, int, Any], list[Boolean]]]:
    a, b, c, d = Symbol('a'), Symbol('b'), Symbol('c', positive=True), Symbol('c', real=True)
    return [
        (atan(1/x), (x, 0, 1), []), (atan(1/(x + 1)), (x, 0, 1), []), (atan(1/(x - 2)), (x, 0, 1), []),
        (atan(1/(x - c)), (x, 0, 1), []), (atan(1/(x - d)), (x, 0, 1), []),
        (sin(a*sqrt(x**2 + b**2))/sqrt(x**2 + b**2), (x, 0, oo), [a > 0, b > 0])]


@pytest.mark.parametrize('i', range(6))
def test_definite_integrals(i: int) -> None:
    f, limits, assumptions = _definite_cases()[i]
    assert _text(_definite(f, limits, assumptions)) == _text(definite_integral(f, limits, assumptions)), f


def test_equations_of_parametric_integrals() -> None:
    m = Symbol('m')
    cases: list[tuple[Expr, Any, Any, Any]] = [
        (t/(1 - x)**2, 0, 2, None), (t/(1 - x)**3, 0, 2, None), (t/(3 - x)**2, 0, 2, None),
        (exp(-t/x)/x**2, -1, 1, None), (exp(-t/x)/x**2, 0, 1, None), (t/sqrt(x), -1, 1, None),
        (exp(t*x)/(1 - x)**2, 0, 2, None), (exp(-t*x**2), 0, oo, [t > 0])]
    for f, a, b, assumptions in cases:
        for name, function in (('holonomic_ode', telescoping.holonomic_ode), ('reduction_ode', reduction.reduction_ode),
                               ('dfinite_ode', dfinite.dfinite_ode)):
            assert _text(_telescoping(name)(f, x, a, b, t, assumptions)) \
                == _text(function(f, x, a, b, t, assumptions)), (name, f)
    found = _telescoping('dfinite_integral')(cos(2*x)*cos(m*x), x, -pi, pi, m, [element(m, Naturals)])
    assert found is None


def test_expressions_built_inside_the_block() -> None:
    # (the switches of Python do not reach the port: the unevaluated expressions do)
    with evaluate(False):
        e = (Integer(1) + 3)*S.Half + x*x + (x + 1)**2
        r = (Integer(1) + 1)/(x*x + 1)
        s = (n*n + 1)/((Integer(1) + 1)*n*n)
        p = (Integer(1) + 1)*x*x/(x - 1 + 1 + 1)
    assert _limit_seq(s, n) == limit_seq(s, n) == Rational(1, 2)
    assert _indefinite(e, x) == indefinite_integral(e, x)
    assert _indefinite(r, x) == indefinite_integral(r, x)
    assert _definite(e, (x, 0, 1)) == definite_integral(e, (x, 0, 1)) == Rational(14, 3)
    series = fps(p, x)
    assert isinstance(series, FormalPowerSeries)
    flags = [Symbol(v) for v in ('True', 'True', 'False')]
    found = rc.logic_call('calculus', [Symbol('formal'), Symbol('truncate'), p, x, Integer(0), Integer(1), *flags])
    assert found == series.truncate()
