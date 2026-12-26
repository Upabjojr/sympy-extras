"""The Rust port of ``series/limitseq.py`` (``limit_seq``,
``difference_delta``, ``dominant``) against the Python one on the
calls of the tests (read with the core's parser: plain symbols, no
Sum; the numbers of the dummies are not compared)."""
from __future__ import annotations

import re
from typing import Callable

import pytest

from sympy_extras.core import Integer, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.parsing import parse
from sympy_extras.series.limitseq import difference_delta, dominant, limit_seq

from ..conftest import load

rc = load("sympy_extras_rs.core")


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return 'None' if r is None or str(r) == 'NONE' else re.sub(r'\b_?([a-zA-Z]+)\d+\b', r'\1', str(r))


#: (operation, expression, variable, the trials or the step)
CASES: list[tuple[str, ...]] = [
    ('difference', 'n*(n + 1)', 'n', '1'),
    ('difference', 'k*n*(n + 1)', 'n', '2'),
    ('difference', 'k*n*(n + 1)', 'n', 'oo'),
    ('difference', '4**n', 'n', '1'),
    ('difference', '4**n', 'n', '2'),
    ('difference', '4**(2*n)', 'n', '1'),
    ('difference', '4**(2*n)', 'n', '2'),
    ('difference', 'n**4', 'n', '1'),
    ('difference', 'n**n', 'n', '1'),
    ('difference', 'n*(n + 1) + n', 'n', '1'),
    ('difference', 'n*(n + 1) + n', 'n', '2'),
    ('dominant', '5*n**3 + 4*n**2 + n + 1', 'n'),
    ('dominant', '2**n + 3**n + n**5', 'n'),
    ('limit', '(5*n**3 + 3*n**2 + 4)/(3*n**3 + 4*n - 5)', 'n', '5'),
    ('limit', 'binomial(2*n, n)/4**n', 'm', '5'),
    ('limit', '3', 'n', '5'),
    ('limit', '(-1)**n/n**2', 'n', '5'),
    ('limit', '(-2)**(n + 1)/(3**n + n)', 'n', '5'),
    ('limit', '((-1)**n + 2*n)/(n + 1)', 'n', '5'),
    ('limit', '0', 'n', '5'),
    ('limit', '1', 'n', '5'),
    ('limit', '(-1/5)**n', 'n', '5'),
    ('limit', '(I/3)**n', 'n', '5'),
    ('limit', 'sqrt(n)*(I/2)**n', 'n', '5'),
    ('limit', 'n**7*(I/3)**n', 'n', '5'),
    ('limit', 'n/(n + 1) + (I/2)**n', 'n', '5'),
    ('limit', '(-1)**n', 'n', '5'),
    ('limit', 'sin(pi*n/2)**2', 'n', '5'),
    ('limit', '2*(-3)**n/(3**n + n)', 'n', '5'),
    ('limit', '2*(-1)**n + 3*n/(n + 1)', 'n', '5'),
    ('limit', '(-2)**n', 'n', '5'),
    ('limit', 'subfactorial(n)/factorial(n)', 'n', '5'),
    ('limit', '5**n/factorial(n)', 'n', '5'),
    ('limit', '2**n/factorial(n)', 'n', '5'),
    ('limit', '1/gamma(n + 1/2)', 'n', '5'),
    ('limit', 'binomial(2*n, n)/4**n', 'n', '5'),
    ('limit', 'fibonacci(n + 1)/fibonacci(n)', 'n', '5'),
    ('limit', '(1 + 1/n)**n', 'n', '5'),
    ('limit', '_x**n/factorial(n)', 'n', '5'),
    ('limit', '0**n/factorial(n)', 'n', '5'),
    ('limit', '(-_x)**n/factorial(n)', 'n', '5'),
    ('limit', '(_x/n + 1)**n', 'n', '5'),
    ('limit', 'exp(-_q*n)', 'n', '5'),
    ('limit', 'exp(_q*n)', 'n', '5'),
    ('limit', '(-_a)**n', 'n', '5'),
    ('limit', 'n**_a', 'n', '5'),
    ('limit', 'n**2', 'n', '5'),
    ('limit', 'sqrt(n)', 'n', '5'),
    ('limit', 'n**3', 'n', '5'),
    ('limit', 'n', 'n', '5'),
    ('limit', '1/n', 'n', '5'),
    ('limit', 'n**(-5/2)', 'n', '5'),
    ('limit', 'n**(-3)', 'n', '5'),
    ('limit', '-log(n) + harmonic(n)', 'n', '5'),
    ('limit', '(-1)**n/n', 'n', '5'),
    ('limit', 'sin(pi*n)', 'n', '5'),
    ('limit', 'n*exp(-_q*n)', 'n', '5'),
    ('limit', 'exp(_q*n)/n', 'n', '5'),
    ('limit', '_a**n', 'n', '5'),
    ('limit', '2**n', 'n', '5'),
    ('limit', '3**n', 'n', '5'),
    ('limit', '5**n', 'n', '5'),
    ('limit', '(1/2)**n', 'n', '5'),
    ('limit', '(-5/2)**n', 'n', '5'),
    ('limit', '0**n', 'n', '5'),
    ('limit', '(5/2)**n', 'n', '5'),
    ('limit', '(-1/2)**n', 'n', '5'),
    ('limit', '(-3)**n', 'n', '5'),
]


@pytest.mark.parametrize('case', CASES)
def test_agrees(case: tuple[str, ...]) -> None:
    kind, source = case[0], case[1]
    e = parse(source)
    args: list[Basic]
    if kind == 'limit':
        n = None if case[2] == 'None' else parse(case[2])
        assert n is None or isinstance(n, Symbol)
        trials = int(case[3])
        py = outcome(lambda: limit_seq(e, n, trials))
        args = [Symbol('limit'), e, Symbol('NONE') if n is None else n, Integer(trials)]
    elif kind == 'difference':
        var, step = parse(case[2]), parse(case[3])
        assert isinstance(var, Symbol)
        v: Symbol = var
        py = outcome(lambda: difference_delta(e, v, step))
        args = [Symbol('difference'), e, var, step]
    else:
        var = parse(case[2])
        assert isinstance(var, Symbol)
        w: Symbol = var
        py = outcome(lambda: dominant(e, w))
        args = [Symbol('dominant'), e, var]
    rs = outcome(lambda: rc.logic_call('limit_seq', args))
    if rs == 'SKIP':
        pytest.skip('not ported')
    if source == 'fibonacci(n + 1)/fibonacci(n)':
        assert rs == 'GoldenRatio'
    assert py == rs


def _sum_cases() -> list[Expr]:
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import atan, cos, log, sin, sqrt
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    a = Symbol('a', real=True)
    return [
        Sum(sin(k)**2, (k, 1, n))/n, Sum(cos(k), (k, 1, n))/n, Sum(sin(k)**2, (k, 1, n))/sqrt(n),
        Sum(cos(k), (k, 1, n)), Sum(sin(2*k + 1), (k, 1, n))/n, Sum(atan(k), (k, 1, n))/n,
        Sum(1/k, (k, 1, n))/log(n), Sum(k**2, (k, 1, n))/n**3, Sum(k**a, (k, 1, n))/n**(a + 1),
        Sum(1/k, (k, 1, n)), Sum(k, (k, 1, n))/(n**2*(2 + cos(n))),
    ]


@pytest.mark.parametrize('i', range(11))
def test_sums_agree(i: int) -> None:
    """The sums of the Python work merged from integration22: the sums of
    sines and cosines in closed form, the denominator of Stolz and Cesaro
    strictly monotone and unbounded, real parameters in the constants."""
    e = _sum_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs, e


def _convergent_sum_cases() -> list[Expr]:
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.functions import exp, factorial, log, sin, sqrt
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    f = 1/(k**2*log(k + 1))
    g = 1/(k**3 + k + 1)
    return [
        # convergent sums as constants
        Sum(f, (k, 1, n)), Sum(f, (k, 1, 2*n)), Sum(f, (k, 1, n))/Sum(g, (k, 1, n)),
        Sum(1/k**2, (k, 1, n))/Sum(1/k**3, (k, 1, n)), Sum(f, (k, 1, n))**2 + 1/n, Sum(f, (k, 1, n))/n,
        n*Sum(f, (k, 1, n)), n**2*Sum(-f, (k, 1, n))/(n + 1), Sum(1/k, (k, 1, n))/Sum(f, (k, 1, n)),
        Sum(sin(k)/k**2, (k, 1, n)), Sum((-1)**k/k, (k, 1, n)), Sum(1/factorial(k)**2, (k, 0, n)),
        n*(Sum(1/k**2, (k, 1, n)) - Sum(1/k**2, (k, 1, n + 1))),
        # sums over moving ranges: Cauchy, Riemann, squeezed
        Sum(f, (k, n, 2*n)), Sum(1/k, (k, n, 2*n)), Sum(1/k**2, (k, n, 2*n)), Sum((-1)**k/k, (k, n, 2*n)),
        Sum(1/(n + k), (k, 1, n)), Sum(1/k, (k, n + 1, 3*n)), Sum(n/(n**2 + k**2), (k, 1, n)),
        Sum(k/(n**2 + k**2), (k, 1, n)), Sum(exp(k/n), (k, 0, n))/n, Sum(1/sqrt(k), (k, n, 4*n))/sqrt(n),
        Sum(sqrt(k/n)/n, (k, 1, n)), Sum(sqrt(k/n)/n, (k, 1, n + 5)), Sum(1/(k - n/2), (k, 1, n)),
        Sum(log(k/n)/n, (k, 1, n)), Sum(1/sqrt(k*n), (k, 1, n)), Sum(log(1 - k/n)/n, (k, 1, n - 1)),
        Sum(1/sqrt(k*(n - k)), (k, 1, n - 1)), Sum(log(k/n)/n, (k, 0, n)), Sum(sin(n/k)/n, (k, 1, n)),
        Sum(1/sqrt(n**2 + k), (k, 1, n)),
    ]


@pytest.mark.parametrize('i', range(33))
def test_convergent_sums_agree(i: int) -> None:
    """_split_sums: the convergent sums as constants (_limit_with_constants),
    the sums over ranges which move with n (Cauchy's criterion, Riemann sums,
    improper Riemann sums, sums of nearly equal terms)."""
    e = _convergent_sum_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert py == rs, e


def _wave_cases() -> list[Expr]:
    """The Python work of cc0379ef: Riemann sums with real parameters in the
    integrand, waves of a frequency free of n (their mean times the
    integral), trigonometric series with a closed form."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import pi
    from sympy_extras.functions import cos, exp, log, sin, sqrt
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    x, p, a = Symbol('x', real=True), Symbol('p', positive=True), Symbol('a', real=True)
    z = Symbol('z')
    return [
        Sum(sin(k*x/n)/n, (k, 1, n)), Sum(cos(k*x/n)/n, (k, 1, n)), Sum(exp(k*x/n)/n, (k, 1, n)),
        Sum(sin(k*x/n)**2/n, (k, 1, n)), Sum(k*sin(k*x/n)/n**2, (k, 1, n)), Sum(1/(n + k*p), (k, 1, n)),
        Sum(n/(n**2 + p*k**2), (k, 1, n)), n*Sum(sin(k*x/n)/n, (k, 1, n))/(n + 1) + Sum(1/k**2, (k, 1, n)),
        Sum(1/(n + x*k), (k, 1, n)), Sum(1/(k - p*n), (k, 1, n)), Sum(sin(k*z/n)/n, (k, 1, n)),
        Sum((-1)**k*(k/n)**2/n, (k, 1, n)), Sum((-1)**k*exp(k/n)/n, (k, 1, n)), Sum((-1)**k*sqrt(k/n)/n, (k, 1, n)),
        Sum((-1)**k/n, (k, 1, n)), Sum(cos(k)*(k/n)/n, (k, 1, n)), Sum(sin(pi*k/n)*cos(k)/n, (k, 1, n)),
        Sum((-1)**k*k/n**2, (k, 1, n)), Sum((-1)**k*cos(k/n)/n, (k, 1, n)), Sum((-1)**k*log(k/n)/n, (k, 1, n)),
        Sum(sin(k*x)/n, (k, 1, n)), Sum(sin(k)**2*exp(-k/n)/n, (k, 1, 2*n)), Sum((2 + cos(k))*(k/n)/n, (k, 1, n)),
        Sum(cos(k*x)/n, (k, 1, n)), Sum(cos(k*x + 1)/n, (k, 1, n)), Sum(cos(k*x)**2/n, (k, 1, n)),
        Sum((-1)**k*cos(k*x)/n, (k, 1, n)), Sum(sin(k*x)*sin(k)/n, (k, 1, n)), Sum(cos(k*x)/sqrt(k*n), (k, 1, n)),
        Sum(cos(k*z)/n, (k, 1, n)), Sum(cos(k)/(k - n/2), (k, 1, n)), Sum(sin(k)/k, (k, 1, n)),
        Sum(sin(2*k)/k, (k, 1, n)), Sum(cos(k)/k, (k, 1, n)), Sum(sin(a*k)/k, (k, 1, n)), Sum(cos(k*a)/k, (k, 1, n)),
        Sum(sin(k)/k, (k, 1, n))/Sum(sin(2*k)/k, (k, 1, n)),
    ]


@pytest.mark.parametrize('i', range(37))
def test_wave_sums_agree(i: int) -> None:
    e = _wave_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert py == rs, e


def test_wave_cases_count() -> None:
    assert len(_wave_cases()) == 37


def _pole_cases() -> list[Expr]:
    """The Python work of 4b50039e and 068d8b5a: Riemann sums of integrands
    with removable singularities, integrals taken from the other end, a
    simple pole at an end (harmonic numbers), conditions which only exclude
    a value of a real parameter, closed forms checked on each side of a
    parameter."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Rational, pi
    from sympy_extras.functions import atan, cos, exp, log, sin, sinh, sqrt
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    x, p, a = Symbol('x', real=True), Symbol('p', positive=True), Symbol('a', real=True)
    c, half = 1/sqrt(2), Rational(1, 2)
    return [
        # removable singularities
        Sum(sin(k*x/n)/k, (k, 1, n)), Sum(sin(k*x/n)/k, (k, 1, 2*n)), Sum(sinh(k*x/n)/k, (k, 1, n)),
        Sum((1 - cos(k/n))/k, (k, 1, n)), Sum((exp(k/n) - 1)/k, (k, 1, n)), Sum(log(1 + k/n)/k, (k, 1, n)),
        Sum(atan(k/n)/k, (k, 1, n)), Sum(n*(1 - cos(k/n))/k**2, (k, 1, n)),
        Sum(sin(k/n - c)/(k/n - c)/n, (k, 1, n)), Sum(sin(k*x/n)/k, (k, 0, n)),
        Sum(sin(k/n - half)/(k/n - half)/n, (k, 1, n)), Sum((k/n)/((k/n)**2 + x**2)/n, (k, 1, n)),
        # a closed form which holds on one side of a parameter
        Sum((exp(k*x/n) - 1)/k, (k, 1, n)), Sum((exp(k*p/n) - 1)/k, (k, 1, n)),
        # a pole at an end
        Sum(cos(k/n)/k, (k, 1, n)), Sum(cos(k/n)/k, (k, 1, n)) - log(n), Sum(exp(k/n)/k, (k, 1, n)) - log(n),
        Sum(exp(k/n)/k, (k, 2, 3*n))/log(n), Sum(cos(k/n)/k, (k, 3, 2*n)) - log(n),
        Sum(cos(k/n)/(n - k), (k, 1, n - 1)) - cos(1)*log(n), n*Sum(1/(k*(n - k)), (k, 1, n - 1))/log(n),
        n*Sum(1/(k*(n - k)), (k, 1, n - 1)) - 2*log(n), Sum(cos(k*x/n)/k, (k, 1, n)) - log(n),
        Sum(n*cos(k/n)/k**2, (k, 1, n))/n**2,
        # integrals which were not taken
        Sum(n*(cos(k*a/n) - 1)/k**2, (k, 1, n)), Sum(sin(a*k/n)*cos(k/n)/k, (k, 1, n)),
        Sum(sin(pi*k/n)/(n - k), (k, 1, n - 1)), Sum(sin(pi*k/n)/(n - k), (k, 0, n - 1)),
    ]


@pytest.mark.parametrize('i', range(28))
def test_pole_sums_agree(i: int) -> None:
    e = _pole_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert rs != 'SKIP', e
    assert py == rs, e


def test_pole_cases_count() -> None:
    assert len(_pole_cases()) == 28


def _higher_pole_cases() -> list[Expr]:
    """The Python work of 7f7aa689 and 7be96b7a: Riemann sums with a pole
    of a higher order at an end (tails of zeta(m, c)), and a pole inside
    the interval which stays."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import pi
    from sympy_extras.functions import cos, exp, log
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    double = Sum(n*cos(k/n)/k**2, (k, 1, n))
    return [
        double/n, double - n*pi**2/6, Sum(n*exp(k/n)/k**2, (k, 2, n)) - n*(pi**2/6 - 1) - log(n),
        Sum(k/(n - k)**2, (k, 0, n - 1)) - n*pi**2/6 + log(n), Sum(n**2*cos(k/n)/k**3, (k, 1, n))/n**2,
        Sum(1/(k - n/2), (k, 1, n)),
    ]


@pytest.mark.parametrize('i', range(6))
def test_higher_pole_sums_agree(i: int) -> None:
    e = _higher_pole_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert rs != 'SKIP', e
    assert py == rs, e


def test_higher_pole_cases_count() -> None:
    assert len(_higher_pole_cases()) == 6


def _trigonometric_pole_cases() -> list[Expr]:
    """The Python work of 5fc96fa5: Riemann sums with a pole of a higher
    order at the upper end and a trigonometric numerator (the mirrored
    integrand over its denominator, its terms collected by their constant
    factors, the sines and cosines of sums by the addition formulas)."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import pi
    from sympy_extras.functions import cos, log, sin
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    cosine = Sum(n*cos(k/n)/(n - k)**2, (k, 0, n - 1))
    sine = Sum(n*sin(k/n)/(n - k)**2, (k, 0, n - 1))
    square = Sum(n*cos(pi*k/n)**2/(n - k)**2, (k, 1, n - 1))
    double = Sum(n*cos(2*k/n)/(n - k)**2, (k, 0, n - 2))
    return [
        cosine/n, cosine - n*cos(1)*pi**2/6 - sin(1)*log(n), sine/n, sine - n*sin(1)*pi**2/6 + cos(1)*log(n),
        square/n, square - n*pi**2/6, double - n*cos(2)*(pi**2/6 - 1) - 2*sin(2)*log(n),
        Sum(n*sin(k/n)*cos(k/n)/(n - k)**2, (k, 0, n - 1))/n,
        Sum(n*sin(k/n)**2/(n - k)**2, (k, 0, n - 1)) - n*sin(1)**2*pi**2/6 + sin(2)*log(n),
    ]


@pytest.mark.parametrize('i', range(9))
def test_trigonometric_pole_sums_agree(i: int) -> None:
    # (the bug: limit_seq(Sum(n*cos(k/n)/(n - k)**2, (k, 0, n - 1))/n, n) was None after 40 s, the mirrored
    # integrand being integrated expanded, term by term)
    e = _trigonometric_pole_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert rs != 'SKIP', e
    assert py == rs, e


def test_trigonometric_pole_cases_count() -> None:
    assert len(_trigonometric_pole_cases()) == 9


def test_collected_by_constants_and_angle_sums() -> None:
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions import cos, sin
    from sympy_extras.series.limitseq import _angle_sums_expanded, _collected_by_constants
    x = Dummy('x')
    cases: list[Expr] = [
        cos(1)*cos(x)/x**2 + sin(1)*sin(x)/x**2 - sin(1)/x - cos(1)/x**2,
        (cos(2 - 2*x) - 1)/x**2 + 3*sin(1)/x, cos(1)*x/(x + 1) + 2*cos(1)/(x + 1) + sin(2)*x,
    ]
    for e in cases:
        py = outcome(lambda: _collected_by_constants(e, x))
        rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('collected_by_constants'), e, x]))
        assert py == rs, e
    for e in [cos(2*(x - 1)), sin(1 - x)**2 + cos(x + 3), sin(x)*cos(2*x + 1) + sin(5)]:
        py = outcome(lambda: _angle_sums_expanded(e, x))
        rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('angle_sums_expanded'), e, x]))
        assert py == rs, e


def _polygamma_sum_cases() -> list[Expr]:
    """The Python work of 1165e44f: rational sums with a pole inside the
    range, summed in polygamma functions (the reflection formula for an
    argument which tends to -oo), one limit for each class of n when the
    slope of the pole is a fraction (their bounds), divergent sums of this
    kind with their closed form, polygamma constants brought into (0, 1]."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Rational, pi, sqrt
    from sympy_extras.functions import log
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    third, half, quarter = Rational(1, 3), Rational(1, 2), Rational(1, 4)
    return [
        Sum(1/(k - n + third), (k, 1, 2*n)), Sum(n/((k + n)*(k - n + third)), (k, 1, 2*n)),
        Sum(1/(k - n + sqrt(2)), (k, 1, 2*n)), Sum(1/(3*k - 2*n + half), (k, n, 2*n)),
        Sum(1/(k + n + third), (k, 1, n)), Sum(1/(k - 2*n - third), (k, 1, n)),
        Sum(1/(k - n - third), (k, 1, n)) + log(n), Sum(1/(k + third), (k, 1, n)) - log(n),
        Sum(n/(k + half)**2, (k, 1, n)) - n*(pi**2/2 - 4), Sum(n/k**2, (k, 1, n)) - n*pi**2/6,
        Sum(1/(k - n/2 + third), (k, 1, n)), Sum(1/(2*k - n - third), (k, 1, n)),
        Sum(1/(k - n/2 + third)**2, (k, 1, n)), Sum(1/(k - n/3 + quarter), (k, 1, n)),
        Sum(1/(k - n/2 + half), (k, 1, n)), Sum(1/(k - n/3 + third), (k, 1, n)), Sum(1/(k - n/2), (k, 1, n)),
        Sum(1/(k - sqrt(2)*n/2 + 1), (k, 1, 2*n)), Sum(n/(k - n/2 + third)**2, (k, 1, n)),
        Sum(1/(k - n/2 + quarter)**2, (k, 1, n)),
    ]


@pytest.mark.parametrize('i', range(20))
def test_polygamma_sums_agree(i: int) -> None:
    # the bug: limit_seq(Sum(1/(k - n + 1/3), (k, 1, 2*n)), n) was None (a pole of the summand between the
    # limits); it is sqrt(3)*pi/3
    e = _polygamma_sum_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert rs != 'SKIP', e
    assert py == rs, e


def test_polygamma_sum_cases_count() -> None:
    assert len(_polygamma_sum_cases()) == 20


def _periodic_wave_cases() -> list[Expr]:
    """The Python work of f6551a58 and 24c3b0d8: trigonometric functions of
    pi*n*p/q + c by the classes of the index; within the time limit."""
    from sympy_extras.core import Rational, pi
    from sympy_extras.functions import Abs, cos, cot, log, sec, sin, tan
    n = Symbol('n', integer=True)
    c = Symbol('c', real=True)
    return [
        cot(pi*n - pi/3), sin(pi*n/2)**2 + cos(pi*n/2)**2, n*cot(pi*n + c)/(2*n + 1), sin(pi*n/2),
        cos(2*pi*n/3) + sin(n)/n, n*sin(pi*n/3)/(n + 1), tan(pi*n/4 + pi/8), sin(pi*n/2) + cos(n), n*sin(pi*n/2),
        tan(pi*n/2), cos(pi*n/2 + c), cot(pi*n - pi/3) + 1/n, sec(pi*n/7), sin(pi*n/2)*log(n)/n + cos(pi*n/2),
        Abs(sin(pi*n/2))*log(n)/n, sin(pi*n/50), cos(Rational(4, 3)*pi*n)/n,
    ]


@pytest.mark.parametrize('i', range(17))
def test_periodic_waves_agree(i: int) -> None:
    # the bug: limit_seq(cot(pi*n - pi/3), n) was AccumBounds(-oo, oo); it is the constant -sqrt(3)/3
    e = _periodic_wave_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert rs != 'SKIP', e
    assert py == rs, e


def test_periodic_wave_cases_count() -> None:
    assert len(_periodic_wave_cases()) == 17


def test_time_limit_of_a_sequence() -> None:
    # the hang: the differences of Abs(sin(n))*log(n)/n grow at every trial; None when the time is up
    import time
    from sympy_extras.functions import Abs, log, sin
    n = Symbol('n', integer=True)
    started = time.monotonic()
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), Abs(sin(n))*log(n)/n, n, Integer(5)]))
    assert rs in ('None', '0')
    assert time.monotonic() - started < 120


def _interior_pole_cases() -> list[Expr]:
    """The Python work of 7eb7ebad: sums with a pole inside the range with a
    polynomial part or a numerator which is no rational function."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Rational
    from sympy_extras.functions import cos, exp
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    third, half, quarter = Rational(1, 3), Rational(1, 2), Rational(1, 4)
    return [
        Sum(k/(n*(k - n + third)), (k, 1, 2*n)), Sum(k**2/(n**2*(k - n + third)), (k, 1, 2*n)),
        Sum((k + n)/(n*(k - 2*n + quarter)), (k, 1, 3*n)), Sum(k/(n*(k - n/2 + third)), (k, 1, n)),
        Sum(k/(k - n + third), (k, 1, 2*n)), Sum(cos(k/n)/(k - n + third), (k, 1, 2*n)),
        Sum(cos(k/n)/(k - n/2 + third), (k, 1, n)), Sum(exp(k/n)/(3*k - 2*n + half), (k, 1, n)),
        Sum(cos(k/n)/(k - n/2), (k, 1, n)),
    ]


@pytest.mark.parametrize('i', range(9))
def test_interior_poles_agree(i: int) -> None:
    # the bug: limit_seq of these sums was None
    e = _interior_pole_cases()[i]
    n = Symbol('n', integer=True)
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert rs != 'SKIP', e
    assert py == rs, e
    assert (py == 'None') == (i == 8), e


def test_interior_pole_cases_count() -> None:
    assert len(_interior_pole_cases()) == 9


@pytest.mark.parametrize('i', range(6))
def test_interior_poles_with_a_rational_factor(i: int) -> None:
    # the bug (0ab71ae1): limit_seq of these sums was None
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.core import Expr, Rational
    from sympy_extras.functions import cos, exp
    k = Symbol('k', integer=True)
    n = Symbol('n', integer=True)
    third, quarter = Rational(1, 3), Rational(1, 4)
    sums: list[Expr] = [
        Sum(n*cos(k/n)/((k + n)*(k - n + third)), (k, 1, 2*n)),
        Sum(n*exp(-k/n)/((k - n + third)*(k - 2*n + quarter)), (k, 1, 3*n)),
        Sum(cos(k/n)/(k - n + third)**2, (k, 1, 2*n)), Sum(n*cos(k/n)/((k + n)*(k - n/2 + third)), (k, 1, n)),
        Sum(cos(k/n)/(k + n), (k, 1, n)), Sum(exp(-k/n)/(k - n + third), (k, 1, 2*n))]
    e = sums[i]
    py = outcome(lambda: limit_seq(e, n, 5))
    rs = outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)]))
    assert py != 'None' and rs == py, e


def test_equal_limits_of_the_even_and_odd_terms() -> None:
    from sympy_extras.core import GoldenRatio
    from sympy_extras.functions import fibonacci, lucas
    from sympy_extras.simplify.simplify import simplify
    for index in [Symbol('n'), Symbol('m', integer=True, positive=True)]:
        minus = Integer(-1)**index
        for e in [fibonacci(index + 1)/fibonacci(index), lucas(index)/fibonacci(index), minus, minus/index + 2,
                  minus*(1 + 1/index)]:
            py = outcome(lambda: limit_seq(e, index))
            assert outcome(lambda: rc.logic_call('limit_seq', [Symbol('limit'), e, index, Integer(5)])) == py, e
        # the limits of the two classes are simplified only when they are written differently, and the
        # writing depends on the order of the dummies: the same number, in two forms
        e = fibonacci(index + 2)/fibonacci(index)
        for found in [limit_seq(e, index), rc.logic_call('limit_seq', [Symbol('limit'), e, index, Integer(5)])]:
            assert found is not None and simplify(found) == GoldenRatio**2
