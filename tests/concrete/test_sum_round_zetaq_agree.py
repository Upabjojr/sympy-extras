"""The summation round in the Rust port, areas ``eulersums``, ``zetasums``,
``qsums`` and ``qhyper``, against the Python on the inputs of its regression
tests (``concrete/tests/test_sum_round_SC.py`` and
``concrete/tests/test_sum_round_SF.py``)."""
from __future__ import annotations

import re
from typing import Any, Callable, Sequence

import pytest

from sympy_extras.concrete.eulersums import (alternating_euler_sum, euler_series_method, harmonic_series,
                                             quadratic_euler_sum, zeta_ones)
from sympy_extras.concrete.qhyper import QPochhammer, normal_in, q_ratio, qbinomial, qpochhammer, qzeilberger
from sympy_extras.concrete.qsums import q_bases, q_infinite_sum, q_normal, q_product, q_sum, qzeilberger_sum
from sympy_extras.concrete.summations import summation
from sympy_extras.concrete.zetasums import zeta_value_series
from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import factorial, harmonic, polygamma, zeta

from ..conftest import load
from ..core.test_bridge_agree import close

rc = load("sympy_extras_rs.core")

k = Symbol('k', integer=True)
n, m, N = (Symbol(name, integer=True, nonnegative=True) for name in ('n', 'm', 'N'))
q, x, z, a, b, c = (Symbol(name) for name in 'qxzabc')
y = Symbol('y', positive=True)
NONE = Symbol('NONE')
P = QPochhammer


def _text(f: Callable[[], Any]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    if found is None or found == NONE:
        return 'None'
    if isinstance(found, (list, tuple)):
        found = Tuple(*found)
    return re.sub(r'\b_([a-zA-Z]+)_?\d+\b', r'_\1', str(found))


def _agree(rust: Callable[[], Any], python: Callable[[], Any]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _euler(name: str, *args: Basic) -> Any:
    return rc.logic_call('eulersums', [Symbol(name), *args])


def _q(name: str, *args: Basic) -> Any:
    return rc.logic_call('calculus', [Symbol('qhyper'), Symbol(name), *args])


def _summation(term: Expr, lower: Expr, upper: Expr) -> str:
    return _agree(lambda: rc.logic_call('summation', [term, Tuple(k, lower, upper)]),
                  lambda: summation(term, (k, lower, upper)))


# ---------------------------------------------------------------------------
# Euler sums and series of zeta values

def test_values_of_the_tables() -> None:
    for p, r in [(2, 0), (2, 1), (3, 1), (2, 2), (4, 1), (4, 2), (3, 2), (2, 4), (3, 3), (5, 1), (1, 1), (2, -1)]:
        _agree(lambda: _euler('zeta_ones', Integer(p), Integer(r)), lambda: zeta_ones(p, r))
    for s in range(1, 10):
        _agree(lambda: _euler('quadratic_euler_sum', Integer(s)), lambda: quadratic_euler_sum(s))
    for p, s in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 8), (2, 1), (2, 2), (1, 5), (3, 1)]:
        _agree(lambda: _euler('alternating_euler_sum', Integer(p), Integer(s)), lambda: alternating_euler_sum(p, s))


#: the summands of test_sum_round_SC.py which have a closed form, with the lower limit
CLOSED: list[tuple[Expr, int]] = [
    (harmonic(k)/k**2, 1), ((-1)**(k + 1)*harmonic(k)/k, 1), (harmonic(k)/(k*(k + 1)), 1), (harmonic(k, 2)/k**2, 1),
    (harmonic(k)**2/k**2, 1), (harmonic(k)*x**k, 1), (harmonic(k)/factorial(k), 1), (harmonic(k)/k**8, 1),
    (harmonic(k)/(k*(k + 1)*(k + 2)), 1), (harmonic(k)/k - harmonic(k)/(k + 1), 1), (harmonic(k)/(k + 1)**2, 0),
    (harmonic(k - 1)/k**3, 1), (harmonic(k + 2, 3)*(2*k - 1)/(k**2*(k + 1)**3), 1), (harmonic(k, 2)/(k*(k + 1)), 1),
    (polygamma(1, k + 1)/k, 1), (polygamma(0, k + 2)/(k**2*(k + 3)), 1), (polygamma(2, k), 1),
    (polygamma(3, k + 1)*k, 1), (harmonic(k)**2/((k + 1)*(k + 2)), 0), (harmonic(k)**2/k**3, 1),
    (harmonic(k + 1)**2/(k + 2)**2 - harmonic(k)/k**4, 1), (harmonic(k)*polygamma(0, k + 1)/k**2, 1),
    (harmonic(k)/k**2 + 1/(k**2 + 1), 1), (zeta(Integer(3)) - harmonic(k, 3), 1),
    (k*(zeta(Integer(4)) - harmonic(k, 4)), 1), (a*harmonic(k)/k**2, 1), ((-1)**k*harmonic(k)/k**2, 1),
    ((-1)**k*harmonic(k)/k**3, 1), ((-1)**k*harmonic(k)/k**6, 1), ((-1)**k*harmonic(k)/(k + 1), 1),
    ((-1)**k*harmonic(k, 2)/(k*(k + 1)), 1), ((-1)**k*polygamma(0, k)/k, 1), ((-1)**k*harmonic(k + 1)/(k + 2)**2, 0),
    (harmonic(k)/2**k, 1), (harmonic(k, 3)*Rational(-1, 3)**k, 1), (k*harmonic(k)**2*Rational(1, 2)**k, 1),
    (harmonic(k)*Rational(-1, 3)**k/k, 1), (harmonic(k)*Rational(1, 2)**k/(k + 2), 2),
    (k**2*harmonic(k)*3**k/factorial(k), 1), ((-1)**k*harmonic(k)/factorial(k), 1),
    (polygamma(0, k + 2)*(-2)**k*(1 - k)/factorial(k), 2), (harmonic(k)*x**k/(k + 1), 1),
    (harmonic(k)*x**k/factorial(k), 1), (harmonic(k)*y**k/factorial(k), 1), (harmonic(k)*y**k, 1)]

#: the summands left alone: divergent, unknown values, undefined terms
LEFT_ALONE: list[tuple[Expr, int]] = [
    (harmonic(k)/k, 1), (harmonic(k)*2**k, 1), (harmonic(k, 2)/k**6, 1), (harmonic(k)/(k + a)**2, 1),
    (harmonic(k)/k**a, 1), (harmonic(k)/k**2, 0), (polygamma(0, k)/k**2, 0), (harmonic(k)*(-1)**k, 1),
    (harmonic(k, 3)/(k + 3), 0), (harmonic(k)*harmonic(k, 2)/k**3, 1), (polygamma(1, k) - 1/k, 1),
    (harmonic(k)*I**k, 1), ((-1)**k*harmonic(k, 2)/k**2, 1), (harmonic(k)/k**2, -1)]


@pytest.mark.parametrize('i', range(len(CLOSED)))
def test_harmonic_series(i: int) -> None:
    term, lower = CLOSED[i]
    text = _agree(lambda: _euler('harmonic_series', term, k, Integer(lower)),
                  lambda: harmonic_series(term, k, lower))
    assert text != 'None'
    assert not _summation(term, Integer(lower), oo).startswith('Sum(')


@pytest.mark.parametrize('i', range(len(LEFT_ALONE)))
def test_harmonic_series_left_alone(i: int) -> None:
    term, lower = LEFT_ALONE[i]
    text = _agree(lambda: _euler('harmonic_series', term, k, Integer(lower)),
                  lambda: harmonic_series(term, k, lower))
    assert text == 'None'


def test_the_method_refuses_other_sums() -> None:
    cases: list[tuple[Expr, Expr, Expr]] = [
        (harmonic(k)/k**2, Integer(1), Integer(10)), (1/k**2, Integer(1), oo), (harmonic(k)/k**2, n, oo)]
    for term, lower, upper in cases:
        text = _agree(lambda: _euler('euler_series_method', term, k, lower, upper),
                      lambda: euler_series_method(term, k, lower, upper))
        assert text == 'None'


ZETA: list[tuple[Expr, int]] = [
    (zeta(k) - 1, 2), (zeta(2*k) - 1, 1), ((-1)**k*(zeta(k) - 1), 2), (zeta(2*k)/4**k, 1), (k*(zeta(k + 1) - 1), 1),
    (zeta(k)/2**k, 2), (zeta(2*k + 1) - 1, 1), ((zeta(2*k) - 1)/2**k, 1), (k*(-1)**k*(zeta(2*k) - 1), 1),
    (x**k*zeta(k), 2), (zeta(k) - 1, 1), (zeta(k)/k - 1/k, 2)]


@pytest.mark.parametrize('i', range(len(ZETA)))
def test_zeta_value_series(i: int) -> None:
    term, lower = ZETA[i]
    text = _agree(lambda: _euler('zeta_value_series', term, k, Integer(lower)),
                  lambda: zeta_value_series(term, k, lower))
    assert (text == 'None') is (i >= 9)
    _summation(term, Integer(lower), oo)


# ---------------------------------------------------------------------------
# q-hypergeometric sums

_VANDERMONDE: Expr = qpochhammer(q**(-n), q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))
_SAALSCHUTZ: Expr = qpochhammer(q**(-n), q, k)*qpochhammer(a, q, k)*qpochhammer(b, q, k)/(
    qpochhammer(q, q, k)*qpochhammer(c, q, k)*qpochhammer(a*b*q**(1 - n)/c, q, k))*q**k

#: the finite sums of test_sum_round_SF.py: the term, the limits
FINITE: list[tuple[Expr, int, Expr]] = [
    (q**(k*(k - 1)/2)*qbinomial(n, k, q)*x**k, 0, n), (qbinomial(n, k, q)**2*q**(k**2), 0, n),
    (_VANDERMONDE*q**k, 0, n), (_VANDERMONDE*(c*q**n/b)**k, 0, n),
    (qbinomial(m, k, q)*qbinomial(n, N - k, q)*q**((m - k)*(N - k)), 0, N), (q**k*qbinomial(m + k, k, q), 0, n),
    ((-1)**k*qbinomial(n, k, q)*q**(k*(k - 1)/2), 0, n), (q**k/((1 - q**k)*(1 - q**(k + 1))), 1, n),
    (qbinomial(n, k, q), 0, n), (q**k, 0, n)]


@pytest.mark.parametrize('i', range(len(FINITE)))
def test_finite_q_sums(i: int) -> None:
    term, lower, upper = FINITE[i]
    _agree(lambda: _q('q_sum', term, k, Integer(lower), upper), lambda: q_sum(term, k, Integer(lower), upper))
    _summation(term, Integer(lower), upper)


def test_qzeilberger_sums() -> None:
    for term in (_VANDERMONDE*q**k, _SAALSCHUTZ, qbinomial(n, k, q)**2*q**(k**2)):
        text = _agree(lambda: _q('qzeilberger_sum', term, k, Integer(0), n, q),
                      lambda: qzeilberger_sum(term, (k, 0, n), q))
        assert text != 'None'


#: the infinite sums: the term, the lower limit, whether a theorem applies
INFINITE: list[tuple[Expr, int, bool]] = [
    (qpochhammer(a, q, k)/qpochhammer(q, q, k)*z**k, 0, True),
    (qpochhammer(a, q, k)/qpochhammer(q, q, k)*z**k, 2, True),
    (z**k/qpochhammer(q, q, k), 0, True),
    (q**(k*(k - 1)/2)*z**k/qpochhammer(q, q, k), 0, True),
    (qpochhammer(a, q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*(c/(a*b))**k, 0, True),
    (qpochhammer(a, q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(a*q/b, q, k))*(-q/b)**k, 0, True),
    (qpochhammer(a, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*(-1)**k*q**(k*(k - 1)/2)*(c/a)**k, 0, True),
    (q**(k**2)/qpochhammer(q, q, k), 0, True),
    (q**(k**2 + k)/qpochhammer(q, q, k), 0, True),
    (qpochhammer(a, q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*z**k, 0, False)]


@pytest.mark.parametrize('i', range(len(INFINITE)))
def test_infinite_q_sums(i: int) -> None:
    term, lower, closed = INFINITE[i]
    text = _agree(lambda: _q('q_infinite_sum', term, k, Integer(lower), oo, q),
                  lambda: q_infinite_sum(term, (k, lower, oo), q))
    assert (text != 'None') is closed
    if closed:
        _summation(term, Integer(lower), oo)


def test_q_bases() -> None:
    terms: list[Expr] = [qbinomial(n, k, q)*x**k, q**k/(1 - q**k), z**k/qpochhammer(q**2, q**2, k), k*x**k,
                         x**k/(k + 1), q**(k**2)*x**(k**2)]
    for term in terms:
        _agree(lambda: _q('q_bases', term, k), lambda: q_bases(term, k))
    # a base which is in the limits is not constant
    assert _agree(lambda: _q('q_sum', q**(k**2), k, Integer(0), q), lambda: q_sum(q**(k**2), k, Integer(0), q)) == 'None'


def test_q_product_and_normal_form() -> None:
    ratios: list[tuple[Expr, int]] = [
        (1 + x*q**n, 0), ((1 - a*q**n)/(1 - c*q**n), 1), (2*q**n, 0), (1 + q**n + q**(2*n), 0),
        ((1 - q**(2*n + 1))*q**(3*n)/(a - b*q**n)**2, 2), (n*q**n, 0)]
    for ratio, start in ratios:
        _agree(lambda: _q('q_product', ratio, n, q, Integer(start)), lambda: q_product(ratio, n, q, start))
    forms: list[tuple[Expr, Sequence[Symbol]]] = [
        (P(a, q, n + 1) - (1 - a*q**n)*P(a, q, n), []), (P(q, q, n + 1)/P(q, q, n), []),
        (q**(n*(n + 1)/2) - q**n*q**(n*(n - 1)/2), []), (x**(n + 1) - x*x**n, []),
        ((c*q**n/b)**n*b**n, [n]), (P(a*q**2, q, n)/P(a, q, n), [])]
    for form, integers in forms:
        _agree(lambda: _q('q_normal', form, q, *integers), lambda: q_normal(form, q, integers))


def test_qzeilberger_recurrences() -> None:
    for term in (qbinomial(n, k, q)**2*q**(k**2), _VANDERMONDE*(c*q**n/b)**k):
        def python() -> Any:
            found = qzeilberger(term, n, k, q, max_order=1)
            return None if found is None else Tuple(Tuple(*found.coefficients), found.certificate)
        assert _agree(lambda: _q('qzeilberger', term, n, k, q, Integer(1)), python) != 'None'


def test_ratios_of_shifted_first_arguments() -> None:
    for term in (P(a*q**k, q, n), P(a*q**(2*k), q**2, k), P(a*x**k, q, k), (c*q**n/b)**k*P(b, q, k)):
        _agree(lambda: _q('q_ratio', term, k, q), lambda: q_ratio(term, k, q))
    _agree(lambda: _q('normal_in', q**(-n - 1)/q**(-n), n, q), lambda: normal_in(q**(-n - 1)/q**(-n), n, q))


def test_numeric_values_of_the_symbol() -> None:
    half, third = Rational(1, 2), Rational(1, 3)
    nodes: list[Expr] = [
        P(half, third, oo), P(half, third, Rational(5, 2)), P(half, third, -2), P(half, third, 4), P(half, Integer(3), 4),
        P(2 + I, third + I/4, oo), P(2 + I, third + I/4, half), P(half, Rational(-1, 3), 0)]
    for node in nodes:
        expected = numeric_value(node, 60)
        found = rc.numeric_value(node, 60)
        assert expected is not None and found is not None and close(found, expected, 60), node
    # no value for |q| >= 1, nor at a pole
    for node in (P(half, Integer(3), oo), P(half, Integer(3), half), P(third, third, -1)):
        assert numeric_value(node, 60) is None and rc.numeric_value(node, 60) is None, node
