"""The series and the divergence proofs of integration round 32 (tasks SE and
DV) in the Rust port against the Python, on the inputs of the regression tests
(``integrals/tests/test_round32_SE.py``, ``test_round32_DV.py``,
``test_summability.py``): the definite integrals answered by convergent series
(:mod:`~sympy_extras.integrals.series_values`), the proofs of divergence
(:mod:`~sympy_extras.integrals.divergence`), the summation of the terms at the
integers (:func:`~sympy_extras.concrete._evalf.direct_sum`) and the conditions
on the regulator of the summability methods."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional

import mpmath
import pytest

from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.concrete._evalf import direct_sum
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, and_, false, true
from sympy_extras.core.numbers import number_from_fraction
from sympy_extras.core.relational import eq, ge, gt, lt
from sympy_extras.functions import (abs_, acoth, asinh, atan, atanh, cos, cosh, cot, csc, exp, factorial, gamma, im,
                                    log, sin, sinh, tan)
from sympy_extras.functions.special.polynomials import hermite
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.divergence import (Divergence, divergence_condition, divergences, integral_divergence,
                                               local_divergence)
from sympy_extras.integrals.series_values import (exponential_log_series, exponential_polynomial_series,
                                                  series_value)
from sympy_extras.integrals.summability import _near_the_point, summable_integral

from .conftest import load

rc = load("sympy_extras_rs.core")

x, y, z, t, u, w = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('t'), Symbol('u'), Symbol('w')
a, b, c, n, s, v = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('n'), Symbol('s'), Symbol('v')
k = Symbol('k', integer=True, nonnegative=True)
NONE = Symbol('NONE')
Z, ONE = Integer(0), Integer(1)


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _value(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


# ---------------------------------------------------------------------------
# 1. Definite integrals answered by series

Series = Callable[[Expr, Symbol, Expr, Expr, Assumptions], Optional[ConditionalValue]]
SERIES: Final[dict[str, Series]] = {'series_value': series_value, 'exponential_log_series': exponential_log_series,
                                    'exponential_polynomial_series': exponential_polynomial_series}

LOG, POLYNOMIAL, VALUE = 'exponential_log_series', 'exponential_polynomial_series', 'series_value'

SERIES_CASES: Final[list[tuple[str, Expr, Expr, Expr, list[Boolean]]]] = [
    # the sophomore's dream and its family
    (VALUE, x**x, Z, ONE, []),
    (VALUE, x**(-x), Z, ONE, []),
    (LOG, x**(x**2), Z, ONE, []),
    (LOG, x**sqrt(x), Z, ONE, []),
    (LOG, x**x * log(x), Z, ONE, []),
    (LOG, x**x * log(x)**2, Z, ONE, []),
    (LOG, x**(x * log(x)), Z, ONE, []),
    (LOG, x**(I * x), Z, ONE, []),
    (LOG, x**(1 + I) * x**x, Z, ONE, []),
    (LOG, 3 * x**(x / 2) / sqrt(x), Z, ONE, []),
    (LOG, exp(-2 * x**Rational(3, 2) * log(x)**3) * log(x), Z, ONE, []),
    (LOG, x**2 * x**x, Z, ONE, []),
    (LOG, exp(-x), Z, ONE, []),
    (LOG, exp(c * x**a), Z, ONE, []),
    (LOG, n * x**(k * x), Z, ONE, []),
    # the parameters and the conditions
    (LOG, x**(c * x**a), Z, ONE, [ge(a, 0)]),
    (LOG, x**(c * x**a), Z, ONE, []),
    (LOG, x**(c * x**a), Z, ONE, [gt(a, 0)]),
    (LOG, x**(c * x**a), Z, ONE, [lt(a, 0)]),
    (LOG, exp(x**a * log(x)**2), Z, ONE, []),
    (LOG, x**b * x**x, Z, ONE, []),
    (LOG, x**x / x, Z, ONE, []),
    (LOG, x**x / x**2, Z, ONE, []),
    # the refusals
    (VALUE, x**(1 / x), Z, ONE, []),
    (VALUE, x**(x**I), Z, ONE, []),
    (VALUE, x**x * x**(x**2), Z, ONE, []),
    (VALUE, x**x, Z, Integer(2), []),
    (LOG, exp(-log(x)**2), Z, ONE, []),
    (VALUE, (1 + I)**(x * log(x)), Z, ONE, []),
    (VALUE, 2**(x * log(x)), Z, ONE, []),
    # exponentials of polynomials: Hermite's series
    (POLYNOMIAL, exp(-x**4 - (1 - x)**2), -oo, oo, []),
    (POLYNOMIAL, exp(-x**6 + x**4 + x**2), Z, oo, []),
    (POLYNOMIAL, exp(-x**4 + x**2 + x), -oo, Z, []),
    (POLYNOMIAL, exp(-x**4 + x**2 + x), -oo, oo, []),
    (POLYNOMIAL, x**2 * exp(-2 * x**4 - x**2 / 2 + 3 * x), -oo, oo, []),
    (POLYNOMIAL, x * exp(-x**8 - x**6 + x**3), -oo, oo, []),
    (POLYNOMIAL, sqrt(x) * exp(-x**4 + x**2 - x), Z, oo, []),
    (POLYNOMIAL, x**b * exp(-x**4 + x**2 + x), Z, oo, []),
    (POLYNOMIAL, exp((-1 + I) * x**4 + x**2 + x), -oo, oo, []),
    # a single lower term, summed in closed form
    (POLYNOMIAL, exp(-x**3 + x), Z, oo, []),
    (POLYNOMIAL, exp(-x**4 + x), -oo, oo, []),
    (POLYNOMIAL, x * exp(-x**4 + x), -oo, oo, []),
    (POLYNOMIAL, exp(-x**4 + x**2), -oo, oo, []),
    (POLYNOMIAL, exp(-(x - 1)**4), -oo, oo, []),
    (POLYNOMIAL, x * exp(-x**4 + x**2), -oo, oo, []),
    # parameters
    (POLYNOMIAL, exp(-a * x**4 - x**2 + 2 * x), -oo, oo, []),
    (POLYNOMIAL, exp(-a * x**4 - x**2 + 2 * x), -oo, oo, [gt(a, 0)]),
    (POLYNOMIAL, exp(-x**4 + a * x**2 + x), -oo, oo, []),
    (POLYNOMIAL, exp(-x**4 + a * x**2 + x), -oo, oo, [gt(a, 0)]),
    # the refusals
    (POLYNOMIAL, exp(x**4 - x), -oo, oo, []),
    (POLYNOMIAL, exp(-x**5 + x), -oo, oo, []),
    (POLYNOMIAL, exp(-x**6 + x**3 + x**2 + x), Z, oo, []),
    (POLYNOMIAL, exp(-x**4 + x**2 + x), ONE, oo, []),
    (POLYNOMIAL, sqrt(x) * exp(-x**4 + x**2 + x), -oo, oo, []),
    (VALUE, exp(-x**4 - (1 - x)**2), -oo, oo, []),
]


@pytest.mark.parametrize('case', range(len(SERIES_CASES)))
def test_series_values(case: int) -> None:
    name, f, lower, upper, facts = SERIES_CASES[case]
    assert _text(lambda: _call('series_integral', Symbol(name), f, x, lower, upper, Tuple(*facts), NONE)) == \
        _text(lambda: _value(SERIES[name](f, x, lower, upper, facts)))


# ---------------------------------------------------------------------------
# 2. The numerical values of the series by their terms at the integers

DIRECT: Final[list[tuple[Expr, int]]] = [
    ((-1)**(k + 1) / k**k, 1),
    ((-1)**k * (k / 2 + 1)**(-k - 1), 0),
    (gamma(k / 2 + Rational(1, 4)) * hermite(2 * k, 1) / (2 * factorial(2 * k)), 0),
    (I**k * k**20 / 2**k, 0),
    (Integer(3)**(-k**2), 2),
    # not summed: too slow, or divergent
    (1 / k**2, 1),
    ((-1)**k / (k + 1), 0),
    (Integer(2)**k, 0),
]


@pytest.mark.parametrize('case', range(len(DIRECT)))
@pytest.mark.parametrize('prec', [53, 200])
def test_direct_sum(case: int, prec: int) -> None:
    f, start = DIRECT[case]
    found = _call('series_integral', Symbol('direct_sum'), f, k, Integer(start), Integer(prec), Tuple(), NONE)
    expected = direct_sum(f, k, start, prec)
    if expected is None:
        assert found == NONE
        return
    assert isinstance(found, Tuple)
    with working_precision(prec + 20):
        value = numeric_value(as_expr(found.args[0]) + I * as_expr(found.args[1]), prec + 20)
        assert value is not None
        assert abs(value - expected) <= abs(expected) * mpmath.mpf(2)**(-prec)


VALUES: Final[list[Expr]] = [Sum(f, (k, Integer(start), oo)) for f, start in DIRECT[:6]]


@pytest.mark.parametrize('case', range(len(VALUES)))
def test_values_of_sums(case: int) -> None:
    expected = numeric_value(VALUES[case], 100)
    found = rc.numeric_value(VALUES[case], 100)
    if expected is None:
        assert found is None
        return
    assert found is not None
    with working_precision(120):
        real, imaginary = (numeric_value(number_from_fraction(part), 120) for part in found)
        assert abs(real + mpmath.mpc(0, 1) * imaginary - expected) <= abs(expected) * mpmath.mpf(2)**-90


# ---------------------------------------------------------------------------
# 3. Proofs of divergence

def _proof(found: Optional[Divergence]) -> Basic:
    if found is None:
        return NONE
    return Tuple(found.point, Symbol(found.side), Symbol(found.kind), found.condition, Symbol(found.reason))


Range = tuple[Symbol, Expr, Expr]

DIVERGENT: Final[list[tuple[Expr, Range, list[Boolean]]]] = [
    # the census of round 32
    (1/x, (x, -oo, oo), []),
    (1/((x - 2)*(x - 1)), (x, Z, Integer(3)), []),
    (sin(x)**2/x, (x, -oo, oo), []),
    (exp(I*x)*sin(x)/x, (x, -oo, oo), []),
    (exp(-I*x)*sin(x)/x, (x, -oo, oo), []),
    (1/x, (x, Integer(-1), ONE), []),
    (cos(x), (x, Z, oo), []),
    (sin(u) + cos(u), (u, Z, oo), []),
    (x**2*sin(x)**2/(x**2 + 1), (x, -oo, oo), []),
    (5*x**3/(x**4 + x**3 + x**2 + x + 1), (x, -oo, oo), []),
    (I*z/(I*z + 1), (z, Z, oo), []),
    (-I*z/(I*z + 1), (z, Z, oo), []),
    (-I*z**3/(I*z**3 + 1), (z, Z, oo), []),
    (sqrt(I*z/(I*z + 1)), (z, Z, oo), []),
    (log(-z)*log(z)**2, (z, Z, oo), []),
    (sqrt(1/(z - I))*log(z), (z, ONE, oo), []),
    (sqrt(1/(z + I))*log(z), (z, ONE, oo), []),
    (log(z)/sqrt(I/(z - I)), (z, ONE, oo), []),
    (log(z)**2, (z, -oo, oo), []),
    (log(1 - z**2) + sinh(sqrt(z)), (z, Z, oo), []),
    (sqrt(1 + I/z) - log(1 - 1/z**2), (z, Z, oo), []),
    (atan(tan(z)), (z, Z, oo), []),
    (sqrt((sin(z) + 1)*(cos(z) + 1)), (z, Z, oo), []),
    (-z/((z - 1)*sqrt(-I*z + 1)), (z, Z, ONE), []),
    (sqrt(1 - I/z)/(z**2 - 1), (z, Z, ONE), []),
    (log(1 - 1/z**4) + cot(z), (z, Integer(-1), ONE), []),
    (-csc(z - 1) - 1/z**Rational(1, 3), (z, Integer(-1), ONE), []),
    (1/(sin(z) - Rational(1, 2)), (z, Z, ONE), []),
    (sqrt(z**2 + 1) + atanh(1/z), (z, Z, oo), []),
    (atanh(1/sqrt(z)) + z**Rational(-1, 3), (z, Z, oo), []),
    (log(1 - 1/sqrt(z) + sqrt(2)/z**Rational(1, 4)), (z, Z, oo), []),
    (1/(x - 2), (x, Z, Integer(8)), []),
    (1/(sin(z) + cos(2*z)), (z, Integer(-1), ONE), []),
    (-1/sinh(z - 1) + 1/sqrt(I*z), (z, Z, pi), []),
    # parameters
    (1/(x - a), (x, a - 1, a + 1), []),
    ((x - a)**-2, (x, a - 1, a + 1), []),
    ((x - a - 2*I)**-2, (x, a - 1, a + 1), [gt(a, 0)]),
    (a*sin(y) + b*cos(y), (y, -oo, ONE), []),
    ((a*sin(z) + b*cos(z))**3, (z, -oo, ONE), []),
    (a*sin(5*w) + b*cos(7*w), (w, -oo, ONE), []),
    (a*sin(5*w) + b*cos(7*w), (w, -oo, ONE), [gt(a, 0)]),
    (exp(-u*v)*cosh(7*u), (u, Z, oo), []),
    (exp(-u*v)*cosh(7*u), (u, Z, oo), [gt(v, 7)]),
    (exp(-u*v)*cosh(7*u), (u, Z, oo), [lt(v, 7)]),
    (exp(-u*v)*log(u), (u, Z, oo), []),
    (exp(-u*v)*log(7*u), (u, Z, oo), []),
    (sin(a*x)/x, (x, Z, oo), []),
    (sin(a*x)/x, (x, Z, oo), [gt(a, 0)]),
    # logarithms and essential singularities
    (1/(x*log(x)), (x, Integer(2), oo), []),
    (1/(x*log(x)), (x, Z, Rational(1, 2)), []),
    (1/(x*sqrt(log(x))), (x, Integer(2), oo), []),
    (exp(1/x), (x, Z, ONE), []),
    (sin(1/x)/x**2, (x, Z, ONE), []),
    # the ranges
    (1/x, (x, ONE, ONE), []),
    (1/x, (x, ONE, Integer(-1)), []),
    (exp(x), (x, oo, Z), []),
    (1/x, (x, a, b), [lt(a, 0), gt(b, 0)]),
    (1/(x - 1), (x, a, b), [gt(a, 0), gt(b, 0), lt(a, 1)]),
    # convergent integrals: no verdict
    (sin(x)/x, (x, Z, oo), []),
    (sin(x)/x, (x, -oo, oo), []),
    (sin(x**2), (x, Z, oo), []),
    (exp(I*x**2), (x, -oo, oo), []),
    (cos(x)/sqrt(x), (x, Z, oo), []),
    (exp(I*x)*x**(-1 + I), (x, ONE, oo), []),
    (sin(x)/sqrt(x) + cos(x)/log(x), (x, Integer(2), oo), []),
    (x*sin(x)/(x**2 + 1), (x, Z, oo), []),
    (sin(x)*log(x)/x, (x, ONE, oo), []),
    (sin(x)**3/x, (x, Z, oo), []),
    (1/sqrt(x), (x, Z, ONE), []),
    (log(x), (x, Z, ONE), []),
    (1/(x*log(x)**2), (x, Z, Rational(1, 2)), []),
    (1/(x*log(x)**2), (x, Integer(2), oo), []),
    (exp(-x**2), (x, -oo, oo), []),
    ((cos(x) - 1)/x**2, (x, Z, oo), []),
    (log(abs_(x)), (x, Integer(-1), ONE), []),
    (sin(x)/(x + I), (x, -oo, oo), []),
    (x**10*exp(-x), (x, Z, oo), []),
    (sin(x)/x**Rational(3, 2), (x, Z, oo), []),
    (1/sinh(x)**2 - 1/x**2, (x, Z, ONE), []),
    (exp(-x)*cos(x), (x, Z, oo), []),
    (exp(-2*I*x)*sin(x)/(x**2 + 1), (x, -oo, oo), []),
    (acoth((1 - z)/(z + 1))/sqrt(I*z), (z, Z, ONE), []),
    (exp(1/x), (x, Integer(-1), Z), []),
    (exp(-1/x)/x**5, (x, Z, ONE), []),
    (-acoth(z) + asinh(z), (z, Integer(-1), ONE), []),
    # hidden zeros
    # (not exp(I*x) - exp(I*(sin(1)**2 + cos(1)**2)*x) and (sin(1)**2 + cos(1)**2 - 1)*cos(x): both languages take the
    # rounding error of a hidden zero for a number which is not zero, at some of the precisions; the Python does with
    # cosh(1)**2 - sinh(1)**2 - 1)
    ((sin(1)**2 + cos(1)**2 - 1)/x, (x, ONE, oo), []),
]


@pytest.mark.parametrize('case', range(len(DIVERGENT)))
def test_integral_divergence(case: int) -> None:
    f, limits, facts = DIVERGENT[case]
    assert _text(lambda: _call('residues', Symbol('integral_divergence'), f, *limits, Tuple(*facts), NONE)) == \
        _text(lambda: _proof(integral_divergence(f, limits, facts)))


ALL_POINTS: Final[list[int]] = [0, 1, 5, 9, 31, 34, 37, 41, 46, 53, 54]


@pytest.mark.parametrize('case', ALL_POINTS)
def test_divergences(case: int) -> None:
    f, limits, facts = DIVERGENT[case]
    assert _text(lambda: _call('residues', Symbol('divergences'), f, *limits, Tuple(*facts), NONE)) == \
        _text(lambda: Tuple(*[_proof(found) for found in divergences(f, limits, facts)]))
    assert _text(lambda: _call('residues', Symbol('divergence_condition'), f, *limits, Tuple(*facts), NONE)) == \
        _text(lambda: divergence_condition(f, limits, facts))


LOCAL: Final[list[tuple[Expr, Symbol, Expr, str, list[Boolean], Expr]]] = [
    (t**(I*v)*exp(-s*t), t, oo, '-', [], ONE),
    (exp(-c/x), x, Z, '+', [], ONE),
    (exp(-c/x), x, Z, '+', [gt(c, 0)], ONE),
    (exp(-c/x), x, Z, '+', [lt(c, 0)], ONE),
    ((1 - sqrt(x))**n, x, ONE, '-', [], ONE),
    ((1 - sqrt(x))**n, x, ONE, '-', [gt(n, -1)], ONE),
    (1/(x - I), x, I, '+', [], 1 + I),
    (1/(x - I), x, I, '-', [], a),
    (1/x, x, Z, '0', [], ONE),
    (1/x, x, oo, '+', [], ONE),
    (1/x, x, -oo, '-', [], ONE),
]


@pytest.mark.parametrize('case', range(len(LOCAL)))
def test_local_divergence(case: int) -> None:
    f, variable, point, side, facts, direction = LOCAL[case]
    assert _text(lambda: _call('residues', Symbol('local_divergence'), f, variable, point, direction, Tuple(*facts),
                               Symbol(side))) == \
        _text(lambda: _proof(local_divergence(f, variable, point, side, facts, direction)))


# ---------------------------------------------------------------------------
# 4. The conditions on the regulator of the summability methods

eps = Symbol('epsilon', positive=True)

REGULATED: Final[list[tuple[Boolean, Expr]]] = [
    (true, Z),
    (gt(eps, abs_(im(b))), Z),
    (gt(eps, abs_(im(b))), oo),
    (lt(im(b), eps), Z),
    (ge(im(b) - 2*eps, 0), Z),
    (ge(im(b) - 2*eps, 0), oo),
    (and_(gt(eps, abs_(im(b))), gt(a, 0)), Z),
    (gt(eps, 1), Z),
    (gt(eps, 1), oo),
    (gt(eps**2, abs_(im(b))), Z),
    (gt(a*eps, 1), Z),
    (eq(eps, a), Z),
    (false, Z),
]


@pytest.mark.parametrize('case', range(len(REGULATED)))
def test_near_the_point(case: int) -> None:
    condition, point = REGULATED[case]

    def expected() -> Basic:
        found = _near_the_point(condition, eps, point)
        return NONE if found is None else found
    assert _text(lambda: _call('residues', Symbol('near_the_point'), condition, eps, point, Z, Tuple(), NONE)) == \
        _text(expected)


@pytest.mark.parametrize('method', ['abel', 'cesaro', 'gaussian'])
@pytest.mark.parametrize('f', [sin(b*x), cos(b*x), exp(x)])
def test_means(f: Expr, method: str) -> None:
    assert _text(lambda: _call('residues', Symbol('summable_integral'), f, x, Z, oo, Tuple(), Symbol(method))) == \
        _text(lambda: _value(summable_integral(f, x, 0, oo, method)))
