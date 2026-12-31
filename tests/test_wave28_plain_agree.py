"""Integration round 32, task DP, in the Rust port against the Python, on
the inputs of its regression tests (``integrals/tests/test_round32_DP.py``)
and more: definite integrals with plain (complex) parameters
(``integrals/plainparameters.py``), with ends not known to be real
(``integrals/segments.py``), and the hooks of ``integrals/definite.py``
which call the methods of the round (``test_round32_hooks.py``)."""
from __future__ import annotations

import re as regex
from typing import Callable, Final, Optional

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.numbers import Rational as RationalNumber
from sympy_extras.core.relational import eq, gt, lt
from sympy_extras.functions import (Abs, acosh, acoth, acot, asin, asinh, atan, besseli, besselj, besselk, bessely, cos,
                                    cosh, erf, erfc, exp, gamma, hermite, log, lowergamma, polygamma, sin, sinh, sqrt,
                                    uppergamma)
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import conditional_integral, definite_integral
from sympy_extras.integrals.plainparameters import (
    _Tube, analytic_on_tube, continued_integral, divergent_exponential_polynomial, exponential_polynomial_integral,
    exponential_substitution_integral, gaussian_integral, plain_parameter_integral, plain_parameters,
    positive_real_parts)
from sympy_extras.integrals.segments import (checked_on_segment, end_parameters, not_on_segment,
                                             segment_rational_integral, singular_points)

from .conftest import load

rc = load("sympy_extras_rs.core")
x, t, u, v, z = Symbol('x'), Symbol('t'), Symbol('u'), Symbol('v'), Symbol('z')
a, b, n, s, p, q = Symbol('a'), Symbol('b'), Symbol('n'), Symbol('s'), Symbol('p'), Symbol('q')
mu, sigma = Symbol('mu'), Symbol('sigma')
r, positive = Symbol('r', real=True), Symbol('c', positive=True)
NONE = Symbol('NONE')
Z, ONE, TWO = Integer(0), Integer(1), Integer(2)
HALF, THIRD = Rational(1, 2), Rational(1, 3)

#: an integrand, its variable, the ends and the assumptions
Case = tuple[Expr, Symbol, Expr, Expr, list[Boolean]]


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
    return regex.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call('definite', [Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


def _plain(name: str, *args: Basic) -> Basic:
    return _call('plain', Symbol(name), *args)


def _value(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


def _truth(value: bool) -> Symbol:
    return Symbol(str(value))


# ---------------------------------------------------------------------------
# 1. The rules of plainparameters

RULES: Final[dict[str, Callable[[Expr, Symbol, Expr, Expr, list[Boolean]], Optional[ConditionalValue]]]] = {
    'exponential_polynomial': exponential_polynomial_integral,
    'gaussian': gaussian_integral,
    'exponential_substitution': exponential_substitution_integral,
    'plain_parameter': plain_parameter_integral,
    'segment_rational': segment_rational_integral,
}

LAPLACE: Final[list[Case]] = [
    (exp(-u*v)*cosh(7*u), u, Z, oo, []),
    (exp(-u*v)*log(u), u, Z, oo, []),
    (exp(-u*v)*log(a*u), u, Z, oo, []),
    (exp(-u*v)*log(u)**2*u, u, Z, oo, []),
    (u**(1/n)*exp(-u*v), u, Z, oo, []),
    (t**(I*v)*exp(-s*t), t, Z, oo, []),
    (t**(I*v)*exp(-s*t), t, Z, oo, [gt(s, 0)]),
    (exp(-s*t)*sinh(a*t)**2, t, Z, oo, []),
    (exp(-p*t)*sinh(t)**3, t, Z, oo, []),
    ((exp(-a*x) - exp(-b*x))/x, x, Z, oo, []),
    (exp(-a*x)/x, x, Z, oo, []),
    (exp(-s*x)*cos(b*x), x, Z, oo, []),
    (exp(-x*v)*sin(x)/x, x, Z, oo, []),
    (exp(-x*v)*(1 - cos(x))/x**2, x, Z, oo, []),
    (x**n*exp(-s*x), x, TWO, oo, []),
    (x**n*exp(-s*x), x, positive, oo, []),
    (x**n*exp(-s*x), x, Integer(-1), oo, []),
    (x**n*log(x)*exp(-s*x), x, TWO, oo, []),
    ((x + 1)*exp(-s*x), x, ONE, oo, []),
    ((x + 1)*exp(s*x), x, -oo, ONE, []),
    (exp(-a*x)*exp(b*log(x)), x, Z, oo, []),
    (exp(-a*x), x, Z, ONE, []),
    (exp(-a*x), x, b, oo, []),
    (exp(-r*x), x, Z, oo, []),
    (exp(-a*x), x, Z, oo, [gt(a, 0)]),
    (exp(-a*x**2), x, Z, oo, []),
    (exp(-a*x)*besselj(0, x), x, Z, oo, []),
    (exp((a - b)*x), x, Z, oo, []),
    (x**a, x, Z, oo, []),
]

GAUSSIANS: Final[list[Case]] = [
    (exp(-(x - mu)**2), x, -oo, oo, []),
    (exp(-(x - mu)**2/(2*sigma**2)), x, Z, oo, []),
    (exp(-(x + mu)**2/(2*sigma**2)), x, -oo, Z, []),
    (exp(-(x - mu)**2/(2*sigma**2)), x, -oo, oo, [gt(sigma, 0)]),
    (x**2*exp(-a*x**2), x, -oo, oo, []),
    (x**3*exp(-a*x**2), x, -oo, oo, []),
    (exp(-x**2 + b*x), x, Z, oo, []),
    (exp(-a*x**2)*cos(b*x), x, Z, oo, []),
    (exp(-a*x**2)*cos(b*x), x, -oo, oo, []),
    ((x + 1)**2*exp(-a*x**2 + b*x), x, ONE, oo, []),
    (x**9*exp(-a*x**2), x, Z, oo, []),
    (exp(-positive*x**2), x, -oo, oo, []),
    (exp(-x**2)*b, x, -oo, oo, []),
    (exp(-a*x**2)/x, x, ONE, oo, []),
    (exp(-a*x**2), x, Z, ONE, []),
    (exp(-I*a*x**2), x, Z, oo, []),
]

NESTED: Final[list[Case]] = [
    (exp(-a*exp(u))*exp(-u*v), u, Z, oo, []),
    (exp(-a*exp(u))*exp(-u*v), u, -oo, oo, []),
    (exp(-a*exp(u) - u*v), u, Z, oo, []),
    (exp(-a*exp(u)), u, Z, ONE, []),
    (exp(-a*u), u, Z, oo, []),
]


@pytest.mark.parametrize('rule', ['exponential_polynomial', 'gaussian', 'exponential_substitution', 'plain_parameter'])
@pytest.mark.parametrize('case', range(len(LAPLACE + GAUSSIANS + NESTED)))
def test_rules(rule: str, case: int) -> None:
    f, y, lower, upper, facts = (LAPLACE + GAUSSIANS + NESTED)[case]
    assert _text(lambda: _plain(rule, f, y, lower, upper, Tuple(*facts))) == \
        _text(lambda: _value(RULES[rule](f, y, lower, upper, facts)))


CONTINUED: Final[list[Case]] = [
    (exp(-t*cosh(x)), x, Z, oo, []),
    (exp(-t**2*cosh(x)), x, Z, oo, []),
    (exp(t*cosh(x)), x, Z, oo, []),
    (exp(-a*x - b*x), x, Z, oo, []),
    (exp(-t*cosh(x))*sin(x), x, Z, oo, []),
    (t*exp(-t*cosh(x)), x, Z, oo, []),
]


@pytest.mark.parametrize('case', range(len(CONTINUED)))
def test_continued_integral(case: int) -> None:
    f, y, lower, upper, facts = CONTINUED[case]
    assert _text(lambda: _plain('continued', f, y, lower, upper, Tuple(*facts))) == \
        _text(lambda: _value(continued_integral(
            f, y, lower, upper, facts,
            lambda g, w, c, d, at: conditional_integral(g, w, c, d, at))))


@pytest.mark.parametrize('f', [
    exp(-7*u)*cosh(7*u), exp(-8*u)*cosh(7*u), exp(-u)/u, exp(-u)/sqrt(u), exp(I*u), exp(I*u)/u, exp(-u)*log(u)/u,
    (exp(-u) - exp(-2*u))/u, u**(I - 1)*exp(-u), Integer(1)/(u + 1), u**-2, exp(-u)*a, exp(-u*pi)*sin(u)/u**2])
def test_divergent_exponential_polynomial(f: Expr) -> None:
    assert _text(lambda: _plain('divergent', f, u, Z, oo)) == \
        _text(lambda: _truth(divergent_exponential_polynomial(f, u, Z, oo)))


REAL_PARTS: Final[list[tuple[list[Expr], list[Boolean]]]] = [
    ([s - 2*a, s, s + 2*a], []),
    ([I*v + 1], []),
    ([1 + 1/n], []),
    ([v - 7, 2*v - 14, v], []),
    ([a + b, a - b, a], [gt(b, 0)]),
    ([a*b], []),
    ([Integer(1), a], []),
    ([Integer(-1), a], []),
    ([sigma**-2], []),
    ([sigma**-2], [gt(sigma, 0)]),
    ([I*a + b + r, 3*b - I*a/2], []),
    ([], []),
]


@pytest.mark.parametrize('case', range(len(REAL_PARTS)))
def test_positive_real_parts(case: int) -> None:
    expressions, facts = REAL_PARTS[case]
    assert _text(lambda: _plain('positive_real_parts', Tuple(*expressions), Tuple(*facts))) == \
        _text(lambda: positive_real_parts(expressions, facts))


@pytest.mark.parametrize('facts', [[], [gt(b, 0)], [and_(gt(a, 0), lt(b, 1))]])
def test_plain_parameters(facts: list[Boolean]) -> None:
    e = a*x + b*positive + r*n
    assert _text(lambda: _plain('plain_parameters', e, x, Tuple(*facts))) == \
        _text(lambda: Tuple(*plain_parameters(e, x, facts)))


y1, y2 = Symbol('y1', positive=True), Symbol('y2', positive=True)
ANALYTIC: Final[list[Expr]] = [
    besselk(0, y1), log(y1 + 1) + sqrt(y1)/(y1 + 2), log(y1 - 1), 1/(y1 - 1), 1/(y1 - 2), 1/(y1**2 + y1 + 1),
    1/(y1**2 - 5*y1 + 7), 1/(y1**2 + 1), 1/((y1 + 1)*(y1 + y2)), 1/(y1 - y2), 1/(y1*y2 + 1), gamma(y1), gamma(y1 - 1),
    gamma(y1 - y2), polygamma(1, y1), besselj(HALF, y1), besseli(2, y1 - 5), bessely(1, y1 + y2), besselk(y1, y2),
    uppergamma(y1 - 3, y2), uppergamma(y1, y2 - 3), lowergamma(y1, y2), erf(y1)*exp(-y1**2)*sinh(y1), erfc(y1)/y2,
    y1**y2, (y1 + I)**THIRD, (y1 - I)**-1, Abs(y1 + I), atan(y1), log(2)*y1, y1**THIRD*log(-3),
]


@pytest.mark.parametrize('case', range(len(ANALYTIC)))
def test_analytic_on_tube(case: int) -> None:
    e = ANALYTIC[case]
    rows: list[tuple[int, int, Expr]] = [(1, 0, Z), (0, 1, Z)]
    for extra in ([], [(-1, 0, Integer(3))], [(1, -1, ONE)]):
        given = rows + extra
        inequalities: list[tuple[dict[Symbol, RationalNumber], Expr]] = [
            ({k: Integer(c) for k, c in ((y1, c1), (y2, c2)) if c != 0}, c0) for c1, c2, c0 in given]
        written = Tuple(*[Tuple(Tuple(Integer(c1), Integer(c2)), c0) for c1, c2, c0 in given])
        assert _text(lambda: _plain('analytic_on_tube', e, Tuple(y1, y2), written)) == \
            _text(lambda: _truth(analytic_on_tube(e, _Tube([y1, y2], inequalities))))


# ---------------------------------------------------------------------------
# 2. Ends not known to be real

SEGMENTS: Final[list[Case]] = [
    (1/x, x, ONE, b, []),
    (1/x, x, b, TWO, []),
    (1/x, x, Integer(-1), b, []),
    (1/x, x, p, q, []),
    (1/x, x, ONE, r, []),
    (1/x, x, ONE, b, [gt(b, 0)]),
    (1/x, x, ONE, b, [eq(b**2 - 3, 0)]),
    (1/x, x, ONE, b, [eq(b**2 + 3, 0)]),
    (1/x, x, Z, b, []),
    (1/x, x, ONE, oo, []),
    (1/(x**2 + 1), x, Z, b, []),
    (x/(x**2 + 1), x, Z, b, []),
    (x**2, x, Z, b, []),
    (x**3/(x - 2)**2, x, Z, b, []),
    (1/(x**2 - a), x, Z, b, []),
    (1/(x + b), x, Z, b, []),
    (a/(x - 1)**3, x, I, I*b, []),
    (1/(x**5 - x - 1), x, Z, b, []),
    (sqrt(x), x, ONE, b, []),
]


@pytest.mark.parametrize('case', range(len(SEGMENTS)))
def test_segment_rational_integral(case: int) -> None:
    f, y, lower, upper, facts = SEGMENTS[case]
    assert _text(lambda: _plain('segment_rational', f, y, lower, upper, Tuple(*facts))) == \
        _text(lambda: _value(segment_rational_integral(f, y, lower, upper, facts)))
    assert _text(lambda: _plain('end_parameters', y, lower, upper, Tuple(*facts))) == \
        _text(lambda: Tuple(*end_parameters(y, lower, upper, facts)))


@pytest.mark.parametrize('point, lower, upper, plain', [
    (Z, ONE, b, [b]), (I, Z, b, [b]), (I*p, Z, p, [p]), (-I, Z, b, [b]), (ONE, ONE, b, [b]), (a, Z, b, [b]),
    (Z, p, q, [p, q]), (HALF, b, TWO, [b])])
def test_not_on_segment(point: Expr, lower: Expr, upper: Expr, plain: list[Symbol]) -> None:
    def expected() -> Basic:
        found = not_on_segment(point, lower, upper, plain)
        return NONE if found is None else found
    assert _text(lambda: _plain('not_on_segment', point, lower, upper, Tuple(*plain))) == _text(expected)


@pytest.mark.parametrize('f', [
    log(x)/(x**2 + 1) + sqrt(x - 2), sin(x)/x, besselk(0, x) + exp(x), besselj(0, x), besselj(HALF, x), atan(x),
    acot(x), asinh(x), asin(2*x), acoth(x), acosh(x + 1), exp(1/x), 2**x, x**x, gamma(x), 1/sin(x), Abs(x), x**3,
    log(x**2 + a), 1/(x**7 + x + 1), log(log(x)), erf(x)*cos(x), Integer(3)])
def test_singular_points(f: Expr) -> None:
    def expected() -> Basic:
        found = singular_points(f, x)
        return NONE if found is None else Tuple(*found)
    assert _text(lambda: _plain('singular_points', f, x)) == _text(expected)


CHECKED: Final[list[tuple[Expr, Boolean, Expr, Expr, Expr, list[Boolean]]]] = [
    (log(Abs(b)), true, 1/x, ONE, b, []),
    (log(b)**2/2, true, log(x)/x, ONE, b, []),
    (log(b)**2, true, log(x)/x, ONE, b, []),
    (atan(b), true, 1/(x**2 + 1), Z, b, []),
    (b**3/3, true, x**2, Z, b, []),
    (b**3/3, true, x**2, Z, b, [gt(b, 0)]),
    (log(b), gt(b, 0), 1/x, ONE, b, []),
    (gamma(b), true, gamma(x), ONE, b, []),
    (exp(-b), true, exp(-x), b, oo, []),
]


@pytest.mark.parametrize('case', range(len(CHECKED)))
def test_checked_on_segment(case: int) -> None:
    value, condition, f, lower, upper, facts = CHECKED[case]
    assert _text(lambda: _plain('checked_on_segment', value, condition, f, x, lower, upper, Tuple(*facts))) == \
        _text(lambda: _value(checked_on_segment(ConditionalValue(value, condition), f, x, lower, upper, facts)))


# ---------------------------------------------------------------------------
# 3. Through definite.py

CONDITIONAL: Final[list[Case]] = [
    (exp(-u*v)*cosh(7*u), u, Z, oo, []),
    (exp(-u*v)*log(u), u, Z, oo, []),
    (exp(-u*v)*log(a*u), u, Z, oo, []),
    (u**(1/n)*exp(-u*v), u, Z, oo, []),
    (t**(I*v)*exp(-s*t), t, Z, oo, []),
    (exp(-a*exp(u))*exp(-u*v), u, Z, oo, []),
    (exp(-s*t)*sinh(a*t)**2, t, Z, oo, []),
    ((exp(-a*x) - exp(-b*x))/x, x, Z, oo, []),
    (1/x, x, b, TWO, []),
    (1/x, x, Integer(-1), b, []),
    (log(x)/x, x, ONE, b, []),
    (1/(x**2 + 1), x, Z, b, []),
    (x/(x**2 + 1), x, Z, b, []),
]


@pytest.mark.parametrize('case', range(len(CONDITIONAL)))
def test_conditional_integral(case: int) -> None:
    f, y, lower, upper, facts = CONDITIONAL[case]
    assert _text(lambda: _call('conditional', f, y, lower, upper, Tuple(*facts))) == \
        _text(lambda: _value(conditional_integral(f, y, lower, upper, facts)))


real_a, natural = Symbol('a', real=True), Symbol('n', integer=True, nonnegative=True)
DEFINITE: Final[list[Case]] = [
    (exp(-t*cosh(x)), x, Z, oo, []),
    (exp(-(x - mu)**2/(2*sigma**2)), x, Z, oo, []),
    (exp(-(x + mu)**2/(2*sigma**2)), x, -oo, Z, []),
    (sqrt(1 + x**2/p**2), x, Z, p, []),
    (exp(-u*v)*log(u), u, Z, oo, []),
    (exp(-u*v)*cosh(7*u), u, Z, oo, []),
    (exp(-positive*x), x, Z, oo, []),
    (1/x, x, ONE, b, []),
    (1/x, x, p, q, []),
    (x**2, x, Z, b, []),
    # the hooks of the other methods of the round (test_round32_hooks.py)
    (1/z, z, ONE, z, []),
    (Abs(exp(I*z) - 2), z, Z, ONE, []),
    (sin(real_a*x)/x, x, Z, oo, []),
    (x*sin(real_a*x)/(x**2 + 1), x, -oo, oo, []),
    (sqrt(1/(z - I))*log(z), z, ONE, TWO, []),
    (hermite(2*natural, sqrt(x))*exp(-positive*x)/sqrt(x), x, Z, oo, []),
    (exp(-x**2 - 1/x**2), x, Z, oo, []),
    (x**x, x, Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integrals(case: int) -> None:
    f, y, lower, upper, facts = DEFINITE[case]
    assert _text(lambda: _call('integral', f, y, lower, upper, Tuple(*facts), Tuple())) == \
        _text(lambda: definite_integral(f, (y, lower, upper), facts))


def test_principal_value_asked_for() -> None:
    k, m = Symbol('a', positive=True), Symbol('b', positive=True)
    f = cos(k*x)/(m**2 - x**2)
    assert _text(lambda: _call('integral', f, x, -oo, oo, Tuple(), Tuple(Symbol('principal_value')))) == \
        _text(lambda: definite_integral(f, (x, -oo, oo), principal_value=True))
