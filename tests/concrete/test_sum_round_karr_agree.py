"""The difference fields, the C-finite sums and the telescoping products of
the summation round in the Rust port: the Python regression tests of
``concrete/tests/test_sum_round_SB.py`` (karr, pisigma),
``test_sum_round_SG.py`` (cfinite, products), ``test_karr.py`` and
``test_products.py`` run with the functions of the Rust port in the place of
the Python ones, and the answers of the two compared."""
from __future__ import annotations

import importlib
from typing import Any, Callable, Optional

import pytest

from sympy_extras.concrete.cfinite import cfinite_sum, cfinite_sum_method
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.karr import difference_field_sum, karr_sum
from sympy_extras.concrete.products import mahler_telescoper, plain_factorials, product, telescoping_product
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import to_expr
from sympy_extras.functions import binomial, cos, cosh, exp, factorial, harmonic, log, rf, sin, sinh
from sympy_extras.functions.combinatorial.numbers import fibonacci, lucas, tribonacci
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.polynomials import chebyshevt, chebyshevu

from ..conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
k, n = Symbol('k'), Symbol('n')
K, N = Symbol('k', integer=True), Symbol('n', integer=True)
J = Symbol('j', integer=True)
m, r, x, u = Symbol('m'), Symbol('r'), Symbol('x'), Symbol('u')
HALF = Rational(1, 2)


# ---------------------------------------------------------------------
# the functions of the Rust port with the signatures of the Python ones

def _none(found: Any) -> Any:
    return None if found == NONE else found


def _limits(limit: Any) -> Tuple:
    items: Any = limit.args if isinstance(limit, Tuple) else limit
    v, a, b = items
    return Tuple(v, to_expr(a), to_expr(b))


def _summation(f: Any, limit: Any) -> Any:
    return rc.logic_call('summation', [to_expr(f), _limits(limit)])


def _product(f: Any, limit: Any) -> Any:
    return rc.logic_call('product', [to_expr(f), _limits(limit)])


def _sum_doit(s: Any, deep: bool = True, special_values: bool = True) -> Any:
    return rc.logic_call('sum_doit', [s])


def _product_doit(p: Any, deep: bool = True, special_values: bool = True) -> Any:
    return rc.logic_call('product_doit', [p])


def _method(name: str) -> Callable[[Any, Any, Any, Any], Any]:
    def called(f: Any, i: Any, a: Any, b: Any) -> Any:
        return _none(rc.logic_call('karr', [Symbol(name), to_expr(f), i, to_expr(a), to_expr(b)]))
    return called


_difference_field_sum = _method('difference_field_sum')
_cfinite_sum = _method('cfinite_sum')


def _karr_sum(f: Any, limit: Any, new_sums: bool = False) -> Any:
    flags = [Symbol('auto'), Symbol('special')] + ([Symbol('newsums')] if new_sums else [])
    return _none(rc.logic_call('karr', [Symbol('karr_sum'), to_expr(f), *_limits(limit).args, *flags]))


def _karr_summation(f: Any, limit: Any) -> Any:
    return rc.logic_call('karr', [Symbol('summation'), to_expr(f), *_limits(limit).args, Symbol('auto'),
                                  Symbol('special')])


def _plain_factorials(e: Any) -> Any:
    return rc.logic_call('series', [Symbol('plain_factorials'), e])


def _mahler_telescoper(R: Any, v: Any, q: int) -> Optional[tuple[Any, Any]]:
    found = _none(rc.logic_call('series', [Symbol('mahler_telescoper'), R, v, Integer(q)]))
    return None if found is None else (found.args[0], found.args[1])


def _telescoping_product(term: Any, limits: Any) -> Any:
    return _none(rc.logic_call('series', [Symbol('telescoping_product'), term, *_limits(limits).args]))


# ---------------------------------------------------------------------
# the Python regression tests with them

_CONCRETE = 'sympy_extras.concrete.'
_DOIT: dict[str, Any] = {_CONCRETE + 'summations.sum_doit': _sum_doit, _CONCRETE + 'products.product_doit': _product_doit}
_SB: dict[str, Any] = {**_DOIT, 'difference_field_sum': _difference_field_sum, 'karr_sum': _karr_sum}
_SG: dict[str, Any] = {**_DOIT, 'summation': _summation, 'product': _product, 'cfinite_sum': _cfinite_sum,
                       'plain_factorials': _plain_factorials, 'mahler_telescoper': _mahler_telescoper}


def _all(module: str, functions: dict[str, Any], names: str) -> list[tuple[str, str, dict[str, Any]]]:
    return [(module, 'test_' + name, functions) for name in names.split()]


CASES: list[tuple[str, str, dict[str, Any]]] = (
    _all('test_sum_round_SB', _SB,
         'harmonic_sums_reach_doit harmonic_over_k harmonic_times_rational_functions symbolic_order '
         'powers_of_a_symbolic_order new_sums_with_powers_of_two new_sums_grouped_by_hypergeometric_term '
         'karr_sum_new_sums binomial_times_harmonic the_empty_range_of_a_definite_sum limits_without_symbols '
         'symbolic_lower_limit the_method_refuses_other_sums')
    + _all('test_sum_round_SG', _SG,
           'fibonacci_sums_in_closed_form fibonacci_sums_with_a_parameter infinite_fibonacci_sums '
           'cfinite_sum_of_sequences_defined_from_zero_on cfinite_sum_declines_other_terms '
           'rising_factorials_over_factorials_are_rational mahler_telescoper infinite_products_of_doubling_arguments '
           'finite_products_of_doubling_arguments constant_factor_of_an_infinite_product')
    + _all('test_karr', {**_DOIT, 'summation': _karr_summation}, 'summation')
    + _all('test_products', {**_DOIT, 'product': _product},
           'product_matches_sympy wallis_product product_doit_matches_sympy'))


@pytest.mark.parametrize('module, name, functions', CASES, ids=[name for _, name, _ in CASES])
def test_known(module: str, name: str, functions: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module(_CONCRETE + 'tests.' + module)
    for place, function in functions.items():
        if '.' in place:
            owner, attribute = place.rsplit('.', 1)
            monkeypatch.setattr(importlib.import_module(owner), attribute, function)
        else:
            assert hasattr(known, place), place
            monkeypatch.setattr(known, place, function)
    getattr(known, name)()


# ---------------------------------------------------------------------
# the answers of the two compared

def _agree(got: Optional[Basic], wanted: Optional[Basic]) -> None:
    """The same value, up to the names of the bound variables, printed the
    same way."""
    if got is None or wanted is None:
        assert got is None and wanted is None, (got, wanted)
        return
    assert got == wanted or got.dummy_eq(wanted), (got, wanted)
    assert str(got) == str(wanted)


_KARR: list[tuple[Expr, Any, Any]] = [
    (harmonic(k), 1, n), (k*harmonic(k), 1, n), (harmonic(k)**2, 1, n), (k**2*harmonic(k, 2), 1, n),
    (harmonic(k)*harmonic(k, 2), 1, n), (harmonic(2*k), 0, n), (harmonic(k)/k, 1, n), (harmonic(k)/(k + 1), 0, n),
    (harmonic(k)/k**2, 1, n), (harmonic(k)/(k + 1)**2, 0, n), (harmonic(k, r), 1, n), (k*harmonic(k, r), 1, n),
    (k**2*harmonic(k + 1, r), 0, n), (harmonic(k) + harmonic(k, r), 1, n), (k**(-r), 1, n), (1/sqrt(k), 1, n),
    (k/(k + 1)**r, 0, n), (k/sqrt(k + 1), 0, n), (sqrt(k), 1, n), (k**(-r), 0, n), (k**(-r), m, n),
    (2**k*harmonic(k), 1, n), (2**k*harmonic(k), 0, n), (harmonic(k)/2**k, 1, n), (k*2**k*harmonic(k), 0, n),
    (3**k*harmonic(k, 2), 1, n), (k*factorial(k)*harmonic(k), 1, n), (binomial(2*k, k)*harmonic(k)/4**k, 0, n),
    (harmonic(k, 2) + binomial(2*k, k)*harmonic(k)/(4**k*(k + 1)), 1, n),
    ((2*k + 1)*harmonic(k + 1) + binomial(2*k, k)*harmonic(k, 2)/(4**k*(k + 1)), 1, n),
    (binomial(n, k)*harmonic(k), 0, n), (binomial(n, k)**2*harmonic(k), 0, n), (harmonic(k)/(n + 1 - k), 1, n),
    ((-1)**k*binomial(n, k)*harmonic(k), 0, n), (harmonic(k), 1, 150), (2**k*harmonic(k), 1, 120),
    (harmonic(k), m, n), (harmonic(k), m + 1, n), (harmonic(k)**2, m, n + 2), (k*harmonic(k + 1), m, n),
    (harmonic(k), m - 1, n), (Sum(1/J**2, (J, 1, k)), 1, n), (Sum(harmonic(J)/J, (J, 1, k)), 1, n),
    (sin(k), 1, n), (2**k/k, 1, n), (harmonic(k)/2**k, 1, oo)]


@pytest.mark.parametrize('case', range(len(_KARR)))
def test_difference_fields(case: int) -> None:
    f, a, b = _KARR[case]
    a, b = to_expr(a), to_expr(b)
    _agree(_difference_field_sum(f, k, a, b), difference_field_sum(f, k, a, b))
    _agree(_summation(f, (k, a, b)), summation(f, (k, a, b)))


def test_karr_sum_with_new_sums() -> None:
    for f in (2**k*harmonic(k), harmonic(k)/k**2, 2**k*harmonic(k)**2, 3**k*harmonic(k, 2), harmonic(k),
              harmonic(k)/(k*2**k), k*2**k*harmonic(k)):
        for a in (Integer(1), m):
            _agree(_karr_sum(f, (k, a, n), new_sums=True), karr_sum(f, (k, a, n), new_sums=True))
            _agree(_karr_sum(f, (k, a, n)), karr_sum(f, (k, a, n)))


def _towers() -> list[tuple[Any, list[Any]]]:
    """Fields with elements to reduce, those of ``test_reduce`` and
    ``test_sum_depth`` among them."""
    from sympy_extras.concrete.pisigma import rational_pisigma_field
    F, p = rational_pisigma_field(k).add_pi(2, 2**k)
    F, h = F.add_sigma(1/(k + 1), harmonic(k))
    E, t = rational_pisigma_field(k).add_sigma(1/(k + 1), harmonic(k))
    E, q = E.add_pi(2, 2**k)
    G, g = rational_pisigma_field(k).add_sigma(1/(k + 1), harmonic(k))
    G, s = G.add_sigma((g + 1/(k + 1))/(k + 1), Sum(harmonic(J)/J, (J, 1, k)))
    return [(F, [p*h, h, h/k**2, p*h**2, k*p*h, p]), (E, [t*q, t, q]), (G, [k, g, s, g*s, 1/k, k*s, s**2])]


@pytest.mark.parametrize('index', range(3))
def test_reduction_of_the_depth(index: int) -> None:
    F, fs = _towers()[index]
    extensions = [(e.kind, e.symbol, e.value, e.expr) for e in F.extensions]
    report = rc.pisigma_report_ops(F.k, list(F.params), extensions, Integer(1), fs)
    elements = [F.from_expr(f) for f in fs]
    assert report['sum_depth'] == [F.sum_depth(f) for f in elements]
    for f, found in zip(elements, report['reduce']):
        expected = F.reduce(f)
        if expected is None:
            assert found is None
        else:
            assert repr(found) == repr([F.to_expr(e, substitute=False) for e in expected])


_GOLDEN = sqrt(5)/2 - HALF
_CFINITE: list[tuple[Expr, Any, Any]] = [
    (fibonacci(K), 0, N), (fibonacci(K)**2, 0, N), (lucas(K), 0, N), (K*fibonacci(K), 0, N),
    (fibonacci(K)*fibonacci(K + 1), 0, N), ((-1)**K*fibonacci(K), 0, N), (fibonacci(3*K + 2), 0, N),
    (K**2*fibonacci(K), 1, N), (fibonacci(K)**3, 0, N), (fibonacci(K)*lucas(K), 0, N),
    (fibonacci(2*K)*fibonacci(K), 0, N), (fibonacci(K) + K**2 + 2**K, 0, N),
    (fibonacci(K)*fibonacci(K + 3)*Rational(1, 3)**K, 0, N), (fibonacci(K), m, N), (fibonacci(5 - K), 0, N),
    (fibonacci(K)*x**K, 0, N), (chebyshevt(K, x), 0, N), (chebyshevu(K, x)**2, 0, N), (K*chebyshevu(K, x), 0, N),
    (fibonacci(K)/2**K, 0, oo), (fibonacci(2*K + 1)/4**K, 0, oo), (lucas(K)/2**K, 0, oo), (tribonacci(K)/2**K, 0, oo),
    (fibonacci(K)/3**K, 1, oo), (fibonacci(K)*x**K, 0, oo), (K*fibonacci(K)**2*x**K, 0, oo), (fibonacci(K), 0, oo),
    (tribonacci(K), 0, N), (tribonacci(K)*x**K, 0, oo), (tribonacci(K, x), 0, N), (fibonacci(K, x), 1, N),
    (fibonacci(K, x), 0, N), (fibonacci(K)*_GOLDEN**K, 0, N), (fibonacci(K)*sqrt(2), 0, N),
    (fibonacci(K)*sqrt(2)**K, 0, N), (fibonacci(K)*exp(-K), 0, oo), (chebyshevt(K, sqrt(2)), 0, N),
    (fibonacci(K)*I**K, 0, N), (fibonacci(K**2), 0, N), (fibonacci(K)/K, 1, N), (fibonacci(x*K), 0, N)]


@pytest.mark.parametrize('case', range(len(_CFINITE)))
def test_cfinite_sums(case: int) -> None:
    f, a, b = _CFINITE[case]
    a, b = to_expr(a), to_expr(b)
    _agree(_cfinite_sum(f, K, a, b), cfinite_sum(f, K, a, b))
    _agree(_method('cfinite_sum_method')(f, K, a, b), cfinite_sum_method(f, K, a, b))
    _agree(_summation(f, (K, a, b)), summation(f, (K, a, b)))


_PRODUCTS: list[tuple[Expr, Any, Any]] = [
    (1 + 1/K, 1, N), (1 - 1/K**2, 2, N), (K/(K + 2), 1, N), ((K + 1)**2/(K*(K + 2)), 1, N), ((K + x + 1)/(K + x), 1, N),
    (cos(x/2**K), 1, oo), (cosh(x/2**K), 1, oo), (cos(pi/2**K), 2, oo), (1 + x**(2**K), 0, oo),
    (1 + HALF**(2**K), 0, oo), (2*cos(2*x/3**K) - 1, 1, oo), (1/cos(x/2**K), 1, oo), (cos(x/2**K), 3, oo),
    (cos(x/2**K)**2, 1, oo), ((1 + 2*cos(x/3**K))/3, 1, oo), ((1 + 2*cosh(x/3**K))/3, 1, oo), (1 + x**(2**K), 1, oo),
    (1 + x**(3**K) + x**(2*3**K), 0, oo), (1 + x**(-2**K), 0, oo), ((1 + x**(HALF**K))/2, 1, oo),
    ((1 + x**(2**K))/2, 1, oo), (1 + x**(2**K), 0, N), (1/(1 + x**(2**K)), 0, N), (1 + x**(2**K), 2, N),
    ((1 + x**(2**K))**2, 1, N), (1 + x**(3**K) + x**(2*3**K), 0, N), (cos(x/2**K), 1, N), (cos(2**K*x), 0, N),
    (sinh(x/2**K), 1, N), (1 + (-1)**(2**K), 2, N), (cos(x/2**K), m, N), (x**(2**K), 0, N), (cos(x*K), 1, N),
    (log(K), 1, N)]


@pytest.mark.parametrize('case', range(len(_PRODUCTS)))
def test_products(case: int) -> None:
    f, a, b = _PRODUCTS[case]
    limits = (K, to_expr(a), to_expr(b))
    _agree(_telescoping_product(f, limits), telescoping_product(f, limits))
    _agree(_product(f, limits), product(f, limits))
    node = Product(f, limits)
    _agree(_product_doit(node), node.doit())


def test_plain_factorials() -> None:
    for e in (rf(HALF, N)/factorial(N), rf(3, N - 1)*factorial(N - 1)/rf(2, N - 1)**2, rf(2, N)/factorial(N),
              x*rf(x, N)/rf(x + 2, N), rf(x, N + 1)/rf(x, N)*factorial(N), sin(N), factorial(N),
              Piecewise((rf(2, N)/factorial(N), x > 0), (factorial(N), True))):
        _agree(_plain_factorials(e), plain_factorials(to_expr(e)))


def test_mahler_equations() -> None:
    cases: list[tuple[Expr, int]] = [
        (1 + u, 2), (1 - u + u**2, 2), (1 + u + u**2, 3), (1 + u**3, 3), (1 + u + u**2, 2), (1 + 2*u, 2), (1/(1 + u), 2),
        (u*(1 + u), 2), (3*(1 + u)*(1 - u + u**2), 2), (u, 3), (Integer(5), 2), (1 + x*u, 2), (Integer(0), 2)]
    for R, q in cases:
        found, expected = _mahler_telescoper(R, u, q), mahler_telescoper(R, u, q)
        if expected is None:
            assert found is None, (R, q, found)
        else:
            assert found is not None, (R, q, expected)
            _agree(found[0], expected[0])
            _agree(found[1], expected[1])
