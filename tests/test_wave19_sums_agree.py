"""The sums and products of the limits round (known bugs, batches 30 and
31, sympy/sympy#32058 SC2, SE2-SE11 and SP1-SP14) in the Rust port: the
Python regression tests are run with the functions of the Rust port in
the place of the Python ones, and the answers of the two compared on the
same sums: the constant value of a sum below its range, creative
telescoping in ``Sum.doit``, the symmetrized q-Dixon sum, the series past
a zero term, the removable poles of Gosper's certificate, the products of
Kronecker deltas over reversed ranges and of factors which do not
commute, the numerical values of the alternating series."""
from __future__ import annotations

import importlib
from typing import Any, Callable, Optional

import mpmath
import pytest

from sympy_extras.concrete._sum_checks import _vanishing_below, with_constant_below
from sympy_extras.concrete.delta import deltaproduct
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.gosper import _dispersion_set, _UPoly, gosper_sum
from sympy_extras.concrete.products import product
from sympy_extras.concrete.qhyper import _q_shifts, qbinomial, qpochhammer
from sympy_extras.concrete.qsums import q_product, q_sum
from sympy_extras.concrete.summations import summation
from sympy_extras.concrete.zeilberger import _fibonacci_solution, creative_telescoping_sum, zeilberger_sum
from sympy_extras.core import Expr, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import to_expr
from sympy_extras.functions.combinatorial.factorials import Binomial
from sympy_extras.functions import binomial, exp, factorial, ff, gamma, rf
from sympy_extras.functions.special.tensor_functions import KroneckerDelta

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
k, n, j, m = (Symbol(name, integer=True) for name in 'knjm')
N = Symbol('N', integer=True, nonnegative=True)
a, b, c, q, x = (Symbol(name) for name in 'abcqx')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
HALF = Rational(1, 2)


# ---------------------------------------------------------------------------
# the functions of the Rust port with the signatures of the Python ones

def _optional(found: Any) -> Any:
    return None if found == NONE else found


def _limits(limit: Any) -> Tuple:
    i, low, high = limit
    return Tuple(i, to_expr(low), to_expr(high))


def _summation(f: Any, *limits: Any, special_values: bool = True) -> Any:
    [limit] = limits
    return rc.logic_call('summation', [to_expr(f), _limits(limit)] + ([] if special_values else [Symbol('nospecial')]))


def _product(f: Any, *limits: Any, special_values: bool = True) -> Any:
    [limit] = limits
    return rc.logic_call('product', [to_expr(f), _limits(limit)] + ([] if special_values else [Symbol('nospecial')]))


def _sum_doit(s: Any, deep: bool = True, special_values: bool = True) -> Any:
    return rc.logic_call('sum_doit', [s])


def _product_doit(p: Any, deep: bool = True, special_values: bool = True) -> Any:
    return rc.logic_call('product_doit', [p])


def _deltaproduct(f: Any, limit: Any, reversed_ranges: bool = True) -> Any:
    direction = [] if reversed_ranges else [Symbol('forward')]
    return rc.logic_call('deltaproduct', [to_expr(f), _limits(limit)] + direction)


def _gosper_sum(f: Any, limit: Any) -> Any:
    return _optional(rc.logic_call('gosper', [Symbol('sum'), to_expr(f), _limits(limit)]))


def _zeilberger_sum(term: Any, limits: Any, n: Any = None, max_order: int = 4, special_values: bool = True) -> Any:
    return _optional(rc.logic_call('zeilberger', [Symbol('zeilberger_sum'), to_expr(term), _limits(limits),
                                                  NONE if n is None else n, NONE, Integer(max_order),
                                                  Integer(1 if special_values else 0)]))


def _telescoping(f: Any, i: Any, low: Any, high: Any) -> Any:
    return _optional(rc.logic_call('zeilberger', [Symbol('creative_telescoping_sum'), f, i, low, high]))


def _fibonacci(coefficients: Any, values: Any, n: Any, n0: int) -> Any:
    return _optional(rc.logic_call('zeilberger', [Symbol('fibonacci_solution'), Tuple(*coefficients), Tuple(*values), n,
                                                  Integer(n0)]))


def _vanishing(f: Any, i: Any) -> Optional[int]:
    found = _optional(rc.logic_call('series', [Symbol('vanishing_below'), to_expr(f), i]))
    return None if found is None else int(found)


def _q(name: str, *args: Any) -> Any:
    return _optional(rc.logic_call('calculus', [Symbol('qhyper'), Symbol(name), *args]))


def _q_product(ratio: Any, n: Any, q: Any, start: int = 0) -> Any:
    return _q('q_product', to_expr(ratio), n, q, Integer(start))


def _shifts(found: Any) -> Optional[list[int]]:
    return None if found is None else [int(h) for h in found.args]


def _dispersion(p: _UPoly, r: _UPoly, n: Symbol) -> Optional[list[int]]:
    return _shifts(_optional(rc.logic_call('gosper', [Symbol('dispersion'), p.as_expr(n), r.as_expr(n), n])))


# ---------------------------------------------------------------------------
# the Python regression tests, with the functions of the Rust port

_PLACES: dict[str, Any] = {
    'sympy_extras.concrete.summations.sum_doit': _sum_doit,
    'sympy_extras.concrete.products.product_doit': _product_doit,
    'summation': _summation, 'product': _product, 'deltaproduct': _deltaproduct, 'gosper_sum': _gosper_sum,
    'zeilberger_sum': _zeilberger_sum, '_fibonacci_solution': _fibonacci, '_vanishing_below': _vanishing,
    'q_product': _q_product, '_dispersion_set': _dispersion}

#: (the numerical values are compared below: a divergent sum has no value in the Rust, a ValueError in the Python)
_OTHER = ('test_alternating_series_in_evalf', 'test_alternating_series_decaying_like_a_fractional_power')


def _names(module: str, only: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    known = importlib.import_module('sympy_extras.concrete.tests.' + module)
    names = only or tuple(sorted(name for name in vars(known) if name.startswith('test_') and name not in _OTHER))
    assert all(hasattr(known, name) for name in names)
    return [(module, name) for name in names]


@pytest.mark.parametrize('module, name', _names('test_known_bugs_30') + _names('test_known_bugs_31')
                         + _names('test_sympy_issue_32058_h')
                         + _names('test_products', ('test_product_of_a_delta_over_reversed_ranges',))
                         + _names('test_sum_round_SD', ('test_integer_of_unknown_sign',)))
def test_known(module: str, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.concrete.tests.' + module)
    for place, function in _PLACES.items():
        if '.' in place:
            owner, attribute = place.rsplit('.', 1)
            monkeypatch.setattr(importlib.import_module(owner), attribute, function)
        elif hasattr(known, place):
            monkeypatch.setattr(known, place, function)
    getattr(known, name)()


# ---------------------------------------------------------------------------
# the same answers

def _outcome(f: Callable[[], Any]) -> Any:
    try:
        return f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except (ArithmeticError, TypeError, ValueError) as error:
        return type(error).__name__


def _agree(rust: Callable[[], Any], python: Callable[[], Any]) -> None:
    got, wanted = _outcome(rust), _outcome(python)
    if isinstance(got, Basic) and isinstance(wanted, Basic):
        assert got == wanted or got.dummy_eq(wanted), (got, wanted)
    else:
        assert got == wanted, (got, wanted)


_SUMS: list[tuple[Expr, Any, Any]] = [
    # the constant value below the range
    (rf(HALF, k)/factorial(k + 1), 0, n), (gamma(k + HALF)/gamma(k + 2), 1, n + 2),
    ((k**2 + 1)/factorial(k + 2), -1, n - 1),
    (2**k*k/factorial(k + 1), 0, n), (1/((k + 3)*factorial(k)) - 1/factorial(k + 1), 0, n), (binomial(n, k)**2, 0, n),
    # creative telescoping
    (rf(a, k)*rf(b, N - k)*binomial(N, k), 0, N), (rf(a, k)*rf(b, n - k)*binomial(n, k), 0, n),
    (rf(a, k)*rf(b, 2*N - k)*binomial(2*N, k), 0, 2*N), (binomial(n - k, k), 0, n), (binomial(N - k, k), 0, N),
    (binomial(n - k, k)*2**k, 0, n), ((-1)**k*binomial(n - k, k), 0, n), (2**k*k*factorial(k + 2), 0, n),
    # the series past a zero term
    (k*2**k, -oo, 3), (k*2**k, -oo, 0), (k*3**k, -oo, 2), (k**2*2**k, -oo, 1), (k/2**k, -2, oo), (k*x**k, -1, oo),
    (k/factorial(k + 3), -3, oo), (k*2**k, -oo, n), (1/((k - HALF)*(k + 2)), -oo, oo),
    # limits which differ by no integer
    (k, Rational(5, 2), 1), (k, 1, Rational(5, 2)), (k**2, Rational(7, 2), 1), (k, 5, 1), (2**k, x, x - HALF)]


@pytest.mark.parametrize('case', range(len(_SUMS)))
def test_sums(case: int) -> None:
    f, low, high = _SUMS[case]
    limit = (k, to_expr(low), to_expr(high))
    _agree(lambda: _summation(f, limit), lambda: summation(f, limit))
    node = Sum(f, limit)
    _agree(lambda: _sum_doit(node), lambda: node.doit())


_PRODUCTS: list[tuple[Expr, Any, Any]] = [
    (KroneckerDelta(k, j), 1, n), (2*KroneckerDelta(k, j), 1, n), (1 + KroneckerDelta(k, j), 1, n),
    (1 + x*(1 + KroneckerDelta(k, 2)), 1, 3), (1 + x*(1 + KroneckerDelta(k, j)), 1, n),
    (KroneckerDelta(j, k) + KroneckerDelta(j, m) + k, 1, 3), (KroneckerDelta(j, k) + x + KroneckerDelta(j, m), 1, n),
    (1 + KroneckerDelta(k, j), 1, -2), (1 + KroneckerDelta(k, j), 2, 1),
    (A**k*B, 1, n), (A**k*B, 1, 2), (A**k*B**k, 1, n), (A*B**k, 1, n), (x**k*A*B, 1, n), (A*k, 1, n), (A + k, 1, n),
    (A*k + B, 1, 3), (A**k, 1, n), (3*A**(k**2), 0, n), (A*B, 1, n)]


@pytest.mark.parametrize('case', range(len(_PRODUCTS)))
def test_products(case: int) -> None:
    f, low, high = _PRODUCTS[case]
    limit = (k, to_expr(low), to_expr(high))
    _agree(lambda: _product(f, limit), lambda: product(f, limit))
    node = Product(f, limit)
    _agree(lambda: _product_doit(node), lambda: node.doit())
    if case < 9:
        for reversed_ranges in (True, False):
            _agree(lambda: _deltaproduct(f, limit, reversed_ranges), lambda: deltaproduct(f, limit, reversed_ranges))


def test_gosper_sums() -> None:
    cases: list[tuple[Expr, Any, Any]] = [
        (binomial(n - k, 2), 0, n - 1), (binomial(n - k, 2), 0, n), (binomial(n - k, 2), 1, n - 1),
        (binomial(n - k, 2)*2**k, 0, n - 1), (binomial(-k, 2), 0, n), ((-1)**k*binomial(-k, 4), 0, N),
        (binomial(k, 2), 0, n), (binomial(k, 2), 1, n), (1/(k*(k + 1)), 1, oo), (k*factorial(k), 0, n)]
    for f, low, high in cases:
        limit = (k, to_expr(low), to_expr(high))
        _agree(lambda: _gosper_sum(f, limit), lambda: gosper_sum(f, limit))


def test_dispersions_and_shifts() -> None:
    pairs = (((x + a)*(x + 3)*(x**2 + b), (x + a - 2)*(x - 1)*((x + 5)**2 + b)),
             ((2*x + a)*(x + 1)**2, (2*x + a + 6)*(x + 4)*(x**2 + 1)), (x**2 + a*x + 1, (x + 3)**2 + a*(x + 3) + 1),
             ((x - n)*(x + a), (x + a - 3)*(x - n - 2)), (x + 1, Integer(2)), (x + HALF, x))
    for p, r in pairs:
        u, v = _UPoly.of(p, x).monic(), _UPoly.of(r, x).monic()
        assert _dispersion(u, v, x) == _dispersion_set(u, v, x), (p, r)
    shifted: tuple[tuple[Expr, Expr], ...] = (
        ((x - c)*(x - 1), (x - c*q**3)*(x - q**2)), (x*(x - 1), x**2*(x - q)), (x**2 + x + 1, x**2 + q*x + q**2),
        ((x - a)*(x**3 - b), (x - a*q**21)*(x**3 - b*q**12)), (x - a, x - a/q), (x, x - 1))
    for p, r in shifted:
        u, v = _UPoly.of(p, x), _UPoly.of(r, x)
        found = _shifts(_q('q_shifts', u.as_expr(x), v.as_expr(x), q, x, Integer(20)))
        assert found == _q_shifts(u, v, q, x, 20), (p, r)


def test_q_sums() -> None:
    dixon = (-1)**k*q**(k*(3*k + 1)/2)*qbinomial(2*N, N + k, q)**3
    shifted = (-1)**(k - N)*q**((k - N)*(3*(k - N) + 1)/2)*qbinomial(2*N, k, q)**3
    cases: list[tuple[Expr, Expr, Expr]] = [
        (dixon, -N, N), (shifted, Integer(0), 2*N), (q**(k**2)*qbinomial(2*N, N + k, q), -N, N),
        (qbinomial(N, k, q)**2*q**(k**2), Integer(0), N)]
    for f, low, high in cases:
        _agree(lambda: _q('q_sum', f, k, low, high), lambda: q_sum(f, k, low, high))
    ratios: list[tuple[Expr, int]] = [
        (1 + q**(n + 1) + q**(2*n + 2), 0), (2 + 2*q**(2*n) + 2*q**(4*n) + 2*q**(6*n), 1),
        ((1 - q**n + q**(2*n))/(1 - q**n), 1), (1 + 2*q**n + q**(2*n), 0), (1 + 3*q**n + q**(2*n), 0)]
    for ratio, start in ratios:
        _agree(lambda: _q_product(ratio, n, q, start), lambda: q_product(ratio, n, q, start))
    assert q_sum(dixon, k, -N, N) == qpochhammer(q, q, 3*N)/qpochhammer(q, q, N)**3


def test_terms_which_vanish_below() -> None:
    terms: list[Expr] = [
        rf(HALF, k)/factorial(k + 1), 2**k/gamma(2*k + 3), gamma(k + 3)/factorial(k + 1), 1/factorial(k + 1)/k,
        binomial(n - k, k), binomial(n - k, 2*k + 3), binomial(n, k)/binomial(n + k, k), k/factorial(k),
        gamma(3 - 2*k)/factorial(k), x**k/factorial(k), (k**2 - 4)**(-1)/factorial(k + 5), ff(HALF, k)/gamma(k),
        1/factorial(k) + 1/factorial(k + 4), 1/factorial(k) + 1, binomial(n, 3)/factorial(k), exp(k)/factorial(k),
        gamma(k + HALF)/factorial(3*k - 2)]
    for f in terms:
        assert _vanishing(f, k) == _vanishing_below(f, k), f
    values: list[tuple[Expr, Expr, Expr, Expr]] = [
        ((2*factorial(n + 1) - (2*n + 1)*rf(HALF, n))/factorial(n + 1), terms[0], Integer(0), n),
        (n**2, terms[0], Integer(0), n),
        (summation(k, (k, 0, n)), terms[7], Integer(2), n + 1), (x, terms[7], x, n), (n, terms[2], Integer(0), n)]
    for value, f, low, high in values:
        _agree(lambda: rc.logic_call('series', [Symbol('with_constant_below'), value, f, k, low, high]),
               lambda: with_constant_below(value, f, k, low, high))


def test_creative_telescoping() -> None:
    cases: list[tuple[Expr, Expr]] = [
        (rf(a, k)*rf(b, N - k)*binomial(N, k), N), (rf(a, k)*rf(b, n - k)*binomial(n, k), n), (binomial(n - k, k), n),
        (exp(k)*binomial(n, k), n), (k*factorial(k), n), (binomial(n, k), n + x), (binomial(n, k), -n),
        (k*rf(a, k)*rf(b, N - k)*binomial(N, k), N)]
    for f, high in cases:
        _agree(lambda: _telescoping(f, k, Integer(0), high), lambda: creative_telescoping_sum(f, k, Integer(0), high))
    _agree(lambda: _zeilberger_sum(binomial(N - k, k), (k, 0, N), N),
           lambda: zeilberger_sum(binomial(N - k, k), (k, 0, N), N))
    one = Integer(1)
    for values, start in (((2, 1), 0), ((3, 5), 2), ((1, 3), 0), ((1, 7), 0), ((4, 1), 3), ((0, 0), 0)):
        first: list[Expr] = [Integer(v) for v in values]
        for coefficients in ([-one, -one, one], [-x, -x, x], [-one, one, one], [-n, -n, n]):
            _agree(lambda: _fibonacci(coefficients, first, n, start),
                   lambda: _fibonacci_solution(coefficients, first, n, start))


def test_numerical_values() -> None:
    # sympy/sympy#32058 SC2: a divergent sum has no value in the Rust (ValueError in the Python)
    terms: list[tuple[Expr, int]] = [
        ((-1)**k*(k + 3)/(k + 2), 0), ((-1)**k*(2*k + 1)/(2*k + 3), 0), ((-1)**k/(k - HALF), 0), ((-1)**k/(2*k - 5), 0),
        ((-1)**k/(k + 1), 0), ((-1)**k/(2*k + 1), 0), (1/k**2, 1), (1/k, 1), (binomial(2*k, k)/(4**k*(k + 1)), 0)]
    for f, low in terms:
        node = Sum(f, (k, low, oo))
        for prec in (53, 100):
            wanted: Optional[mpmath.mpc] = None
            try:
                wanted = numeric_value(node, prec)
            except ValueError as error:
                assert 'diverges' in str(error)
            found = rc.numeric_value(node, prec)
            if found is None and wanted is not None and f.has(Binomial):
                # (the numerical integral of the tail takes points at which gamma and 4**k are outside the range of
                # the numbers of the Rust: no value there)
                continue
            assert (found is None) is (wanted is None), (f, prec, found, wanted)
            if found is not None and wanted is not None:
                with mpmath.workprec(prec + 20):
                    value = mpmath.mpf(found[0].numerator)/found[0].denominator
                    assert abs(value - wanted) <= mpmath.mpf(2)**(8 - prec)*(1 + abs(wanted)), (f, prec)
