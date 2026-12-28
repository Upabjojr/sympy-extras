"""The summation round in the Rust port: :mod:`sympy_extras.concrete.creative`
(``sum_recurrence``, the cases of ``definite_sum``),
:mod:`~sympy_extras.concrete.multisums`, :mod:`~sympy_extras.concrete.zeilberger`
(``wz_prove`` with parameters) and :mod:`~sympy_extras.concrete.rational`
(``polygamma_sum``, ``residue_sum``, the alternating decomposition), against
the Python on the inputs of its regression tests
(``concrete/tests/test_sum_round_SA.py``, ``test_sum_round_SE.py``)."""
from __future__ import annotations

import random
import re
from typing import Callable, Optional, Union

import pytest

from sympy_extras.concrete import creative, multisums, rational, zeilberger
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Eq, Expr, I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.functions import Piecewise, binomial, factorial, rf, tanh
from ..conftest import load

rc = load("sympy_extras_rs.core")

NONE = Symbol('NONE')
n, k, m = Symbol('n'), Symbol('k'), Symbol('m')
x, a, b, c = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('c')
N = Symbol('N', integer=True, nonnegative=True)
M = Symbol('m', integer=True)
i, j = Symbol('i', integer=True), Symbol('j', integer=True)
ZERO = Integer(0)

Found = Union[Basic, bool, None]
Limit = tuple[Symbol, Expr, Expr]


def _text(f: Callable[[], Found]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except (ValueError, TypeError, NotImplementedError, ArithmeticError) as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    if found is None or found == NONE:
        return 'None'
    return re.sub(r'\b_?([a-zA-Z]+)_\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Found], python: Callable[[], Found]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _op(call: str, name: str, *args: Basic) -> Basic:
    found = rc.logic_call(call, [Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


# ---------------------------------------------------------------------------
# sums of rational functions (test_sum_round_SA)

RATIONAL_SUMS: list[tuple[Expr, Expr, Expr]] = [
    # complex poles
    (1/(k**2 + k + 1), ZERO, oo), (1/(k**3 + 1), ZERO, oo), (1/(k**2 - k + Rational(1, 3)), ZERO, oo),
    (1/((2*k + 1)**2 + 1), ZERO, oo), (1/(k*(k**2 + 1)), Integer(1), oo),
    (1/((k**2 + 1)*((k + 1)**2 + 1)*(k**2 + 3)), ZERO, oo), (1/(k**3 + 2), Integer(1), oo),
    (1/(k**3 + k + 1), ZERO, oo),
    # real forms
    (1/(k**4 + 1), Integer(1), oo), (1/(k**4 + 1), -oo, oo), ((-1)**k/(k**4 + 1), ZERO, oo),
    (1/(k**6 + 1), ZERO, oo), (1/(k**4 + 4), ZERO, oo), (k**2/(k**4 + 4), Integer(1), oo),
    (1/(k**2 + 1)**2, ZERO, oo), (1/(k**2 + 1), ZERO, oo),
    # parameters
    (1/(k**2 + a**2), ZERO, oo), (1/(k**2 + a**2), -oo, oo), ((-1)**k/(k**2 + a**2), Integer(1), oo),
    (1/(k**2 + a**2), Integer(1), oo), (1/(k**2 + a*k + 1), ZERO, oo), (1/((k + a)*(k + b)), ZERO, oo),
    # a symbolic end
    (1/(k**2 + 1), ZERO, n), (1/(k**2 + 1)**2, ZERO, n), ((-1)**k/(k**2 + 1), ZERO, n), (k**2/(k**2 + 1), ZERO, n),
    ((-1)**k*k**2/(k**2 + 1), ZERO, n), (1/(k**3 + 1), ZERO, n), (k/(k**2 + 1) + (-1)**k, ZERO, n),
    (1/(k**4 + 1), Integer(1), n), (1/(k**2 + a**2), ZERO, n), (1/(k**2 + 1), m, n),
    # alternating sums
    ((-1)**k/(k**2 + 1), ZERO, oo), ((-1)**k/(k**2 + k + 1), ZERO, oo), ((-1)**(k + 1)/(k**2 + 2*k + 2), ZERO, oo),
    ((-1)**k*k/(k**2 + 1), Integer(1), oo), ((-1)**k/(k**2 + 1) + 3*(-1)**k/((k + 2)**2 + 1), ZERO, oo),
    (1/(k**2 + 1) + (-1)**k/(k**2 + 4), ZERO, oo),
    # from -oo and over the integers
    (1/(k**2 + 1), -oo, Integer(-1)), (1/(k**2 + k + 1), -oo, Integer(3)), (1/(k**2 + k + 1), -oo, oo),
    ((-1)**k/(k**2 + 2), -oo, oo),
    # double poles
    (1/(k**2 + k + 1)**2, ZERO, oo), ((-1)**k/(k**2 + 1)**2, Integer(1), oo),
    # refused: divergent, a pole in the range, a number of terms, no poles, another summand
    (k/(k**2 + 1), ZERO, oo), ((-1)**k*k**2/(k**2 + 1), ZERO, oo), (1/((k - 3)*(k**2 + 1)), ZERO, oo),
    (1/(k**2 + 1), ZERO, Integer(500)), (k**2, ZERO, n), (2**k/(k**2 + 1), ZERO, n)]


@pytest.mark.parametrize('case', RATIONAL_SUMS, ids=str)
def test_polygamma_sum(case: tuple[Expr, Expr, Expr]) -> None:
    f, low, high = case
    _agree(lambda: _op('rational', 'polygamma_sum', f, k, low, high), lambda: rational.polygamma_sum(f, k, low, high))


def test_polygamma_sum_values() -> None:
    assert str(_op('rational', 'polygamma_sum', 1/(k**2 + k + 1), k, ZERO, oo)) == 'sqrt(3)*pi*tanh(sqrt(3)*pi/2)/3'
    assert _op('rational', 'polygamma_sum', k/(k**2 + 1), k, ZERO, oo) == NONE


def test_residue_sum() -> None:
    cases: list[tuple[Expr, Expr]] = [
        (1/(k**4 + 4), ZERO), (1/(k**4 + 1), Integer(1)), (1/(k**4 + 1), -oo), (1/(k**6 + 1), ZERO),
        (1/(k**2 + 1), ZERO), ((-1)**k/(k**2 + 1), ZERO), (1/(k**2 + a**2), ZERO), (1/(k**2 + I), ZERO)]
    for f, low in cases:
        text = _agree(lambda: _op('rational', 'residue_sum', f, k, low, oo),
                      lambda: rational.residue_sum(f, k, low, oo))
        if f.free_symbols == {k} and not f.has(I):
            assert text != 'None' and not re.search(r'\bI\b|CRootOf', text), (f, text)


def test_numerical_confirmation() -> None:
    right = pi*tanh(sqrt(3)*pi/2)/sqrt(3)
    f = 1/(k**2 + k + 1)
    for value, expected in ((right, True), (right + Rational(1, 10**6), False)):
        assert bool(_op('rational', 'confirmed', value, f, k, ZERO, oo)) is expected
        assert rational._confirmed(value, f, k, ZERO, oo) is expected
    g = 1/(k**2 + 1)
    finite = rational.polygamma_sum(g, k, ZERO, n)
    assert finite is not None
    assert bool(_op('rational', 'confirmed', finite, g, k, ZERO, n)) is True
    assert bool(_op('rational', 'confirmed', finite + Rational(1, 10**8), g, k, ZERO, n)) is False


def test_alternating_abramov_decomposition() -> None:
    rng = random.Random(5)
    terms: list[Expr] = [
        1/(k**2 + 1) + 1/((k + 2)**2 + 1), (2*k + 1)/(k*(k + 1)), k**3 + 1/(k**2 + 3), k**2 + k, k,
        1/((k + 1)*(k + 3)) + 1/(k**2 + k + 1), 1/(k**2 + 1) + 1/((k + 1)**2 + 1), 2**k]
    for _ in range(6):
        shift = rng.randint(1, 3)
        terms.append(Integer(rng.randint(1, 4))/(k**2 + 2) + Integer(rng.randint(-3, 3))/((k + shift)**2 + 2))

    def python(f: Expr, sign: int) -> Basic:
        found = rational.abramov_decomposition(f, k, sign=sign)
        return Tuple(found.g, found.h)
    for f in terms:
        for sign in (1, -1):
            _agree(lambda: _op('rational', 'abramov_decomposition', f, k, Integer(sign)), lambda: python(f, sign))
    assert _agree(lambda: _op('rational', 'abramov_decomposition', k, k, Integer(2)),
                  lambda: python(k, 2)) == 'ValueError'


def test_rational_sum_with_a_polygamma_remainder() -> None:
    f = 1/(k**2 + 1)
    text = _agree(lambda: _op('rational', 'rational_sum', f, k, ZERO, n, Symbol('special')),
                  lambda: rational.rational_sum(f, (k, 0, n)))
    assert 'Sum' not in text and 'polygamma' in text


# ---------------------------------------------------------------------------
# the recurrences of the sums without a closed form (test_sum_round_SE)

def _recurrence(f: Expr, limits: Limit, name: str = 'S', homogeneous: bool = False) -> Optional[Basic]:
    found = creative.sum_recurrence(f, limits, name=name, homogeneous=homogeneous)
    if found is None:
        return None
    recurrence, initial = found
    return Tuple(recurrence, Tuple(*[Tuple(point, value) for point, value in initial.items()]))


RECURRENCES: list[tuple[Expr, Limit, str, bool]] = [
    (binomial(n, k)**3, (k, ZERO, n), 'S', False),
    (binomial(n, k)**2*binomial(n + k, k)**2, (k, ZERO, n), 'S', False),
    (binomial(n, k)*binomial(n + k, k), (k, ZERO, n), 'S', False),
    (binomial(n, k)**2*binomial(n + k, k), (k, ZERO, n), 'S', False),
    (binomial(n, k)**2*x**k, (k, ZERO, n), 'S', False),
    (binomial(n, k)**3, (k, Integer(1), n - 1), 'S', False),
    (binomial(2*n, k), (k, ZERO, n), 'S', False),
    (binomial(2*n, k), (k, ZERO, n), 'S', True),
    (binomial(n, k)*Sum(binomial(k, j)**2, (j, 0, k)), (k, ZERO, n), 'S', False),
    (binomial(n, k)*Sum(binomial(k, j)**3, (j, 0, k)), (k, ZERO, n), 'S', False),
    (binomial(N, i)**3, (i, ZERO, N), 'F', False)]


@pytest.mark.parametrize('case', RECURRENCES, ids=str)
def test_sum_recurrence(case: tuple[Expr, Limit, str, bool]) -> None:
    f, limits, name, homogeneous = case
    flag = Symbol('homogeneous' if homogeneous else 'inhomogeneous')
    _agree(lambda: _op('creative', 'sum_recurrence', f, Tuple(*limits), NONE, Integer(4), Symbol(name), flag),
           lambda: _recurrence(f, limits, name, homogeneous))


# ---------------------------------------------------------------------------
# multiple sums

DOUBLE_SUMS: list[tuple[Expr, Limit, Limit]] = [
    (binomial(N, i)*binomial(i, j)*(-1)**j, (j, ZERO, i), (i, ZERO, N)),
    (binomial(N, i)*binomial(N - i, j), (j, ZERO, N - i), (i, ZERO, N)),
    (binomial(N, j)*binomial(j, i), (j, i, N), (i, ZERO, N)),
    (binomial(N, j)*binomial(j, i)*(-1)**i*i, (i, ZERO, j), (j, ZERO, N)),
    (binomial(N, j), (j, ZERO, i), (i, ZERO, N)),
    (binomial(N, i)*binomial(N, j), (j, ZERO, i), (i, ZERO, N)),
    (binomial(N, i)*binomial(N, j), (j, ZERO, i - 1), (i, ZERO, N)),
    (binomial(N, i)*binomial(i, j)*x**j, (j, ZERO, i), (i, ZERO, N))]


@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('case', DOUBLE_SUMS, ids=str)
def test_double_sum(case: tuple[Expr, Limit, Limit], nested: bool) -> None:
    f, inner, outer = case
    s = Sum(Sum(f, inner), outer) if nested else Sum(f, inner, outer)
    for name, python in (('double_sum', multisums.double_sum), ('multiple_sum', multisums.multiple_sum)):
        _agree(lambda: _op('multisums', name, s), lambda: python(s))
    _agree(lambda: rc.logic_call('sum_doit', [s]), lambda: s.doit())


def test_double_sum_of_one_limit() -> None:
    s = Sum(binomial(N, i), (i, 0, N))
    assert _agree(lambda: _op('multisums', 'double_sum', s), lambda: multisums.double_sum(s)) == 'None'


def test_piecewise_sum() -> None:
    cases: list[tuple[Expr, Expr, Expr]] = [
        (Piecewise((1, Eq(i, 0)), (0, True)), ZERO, N), (Piecewise((binomial(N, i), i <= N), (0, True)), ZERO, N),
        (Piecewise((1, Eq(i, 1)), (0, True)), Integer(2), M), (Piecewise((1, i < 3), (0, True)), ZERO, N),
        (2*i*Piecewise((1, Eq(i, 1)), (3, True)), ZERO, N), (Piecewise((i, x > 0), (1, True)), ZERO, N),
        (Piecewise((i, Eq(i, x)), (1, True)), ZERO, N), (binomial(N, i), ZERO, N)]
    for f, low, high in cases:
        _agree(lambda: _op('multisums', 'piecewise_sum', f, i, low, high),
               lambda: multisums.piecewise_sum(f, i, low, high))


def test_on_range() -> None:
    cases: list[Expr] = [Piecewise((binomial(2*i, i), i >= 0), (0, True))*binomial(N, i),
                         Piecewise((1, i < 3), (0, True)), Piecewise((1, i < 0), (i, i <= N), (0, True))]
    for f in cases:
        _agree(lambda: _op('multisums', 'on_range', f, i, ZERO, N), lambda: multisums.on_range(f, i, ZERO, N))


def test_exchanged_limits() -> None:
    cases: list[tuple[Limit, Limit]] = [
        ((j, ZERO, i), (i, ZERO, N)), ((j, ZERO, N - i), (i, ZERO, N)), ((j, i, N), (i, ZERO, N)),
        ((j, ZERO, i), (i, ZERO, M)), ((j, ZERO, 2*i), (i, ZERO, N)), ((j, ZERO, i - 1), (i, ZERO, N))]

    def python(inner: Limit, outer: Limit) -> Optional[Basic]:
        found = multisums.exchanged_limits(inner, outer)
        return None if found is None else Tuple(Tuple(*found[0]), Tuple(*found[1]))
    for inner, outer in cases:
        _agree(lambda: _op('multisums', 'exchanged_limits', Tuple(*inner), Tuple(*outer)),
               lambda: python(inner, outer))


# ---------------------------------------------------------------------------
# WZ proofs with parameters

WZ_IDENTITIES: list[tuple[Expr, Expr, Optional[bool]]] = [
    (binomial(a, k)*binomial(b, n - k), binomial(a + b, n), True), (binomial(n, k)*x**k, (1 + x)**n, True),
    ((-1)**k*binomial(n, k)/(k + a), factorial(n)/rf(a, n + 1), True),
    (rf(-n, k)*rf(a, k)/(rf(c, k)*factorial(k)), rf(c - a, n)/rf(c, n), True),
    (binomial(n, k), 2**(n + 1), False), (binomial(n, k)*x**k, 2*(1 + x)**n, False)]


@pytest.mark.parametrize('case', WZ_IDENTITIES, ids=str)
def test_wz_with_parameters(case: tuple[Expr, Expr, Optional[bool]]) -> None:
    term, closed, expected = case
    text = _agree(lambda: _op('zeilberger', 'wz_prove', term, closed, n, k, ZERO, ZERO),
                  lambda: zeilberger.wz_prove(term, closed, n, k))
    assert text == str(expected)
    _agree(lambda: _op('zeilberger', 'wz_certificate', term, closed, n, k, ZERO, ZERO),
           lambda: zeilberger.wz_certificate(term, closed, n, k))


# ---------------------------------------------------------------------------
# the cases of the parameters in definite_sum

@pytest.mark.parametrize('special', [True, False])
@pytest.mark.parametrize('f', [(-1)**k*binomial(n, k)/binomial(a + k, k), k*x**k*binomial(n, k),
                               (-1)**k*binomial(a, k)], ids=str)
def test_definite_sum_cases(f: Expr, special: bool) -> None:
    flag = Symbol('special' if special else 'nospecial')
    _agree(lambda: _op('creative', 'definite_sum', f, Tuple(k, 0, n), NONE, Integer(4), Tuple(), flag),
           lambda: creative.definite_sum(f, (k, 0, n), special_values=special))
