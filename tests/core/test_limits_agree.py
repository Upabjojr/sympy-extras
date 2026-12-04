"""The Rust port of ``core/limits.py`` and ``core/gruntz.py`` against the
Python modules: limits from both sides, at the infinities and two-sided,
compared as strings (a part the Rust core does not have yet counts as
``'SKIP'``)."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.limits import limit
from sympy_extras.functions import Abs, asin, atan, cos, cosh, exp, log, sign, sin, sqrt, tan, tanh

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
n = Symbol('n', positive=True)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError:
        return 'SKIP'
    except Exception as e:
        return type(e).__name__


from sympy_extras.functions import Ei, erf, erfc, erfi, expint, li  # noqa: E402

CASES: list[tuple[Basic, Basic]] = [
    # the helpers _erfs and _eis of the Gruntz algorithm
    (erf(x), oo), (erf(x), -oo), (x*exp(x**2)*erfc(x), oo), (exp(x**2)*erfc(x)*x**3 - x**2/sqrt(3), oo),
    (erfi(x)*exp(-x**2)*x, oo), (Ei(x)*exp(-x)*x, oo), (Ei(x)/exp(x), oo), (li(x)*log(x)/x, oo),
    (x*exp(x)*expint(2, x), oo), (exp(x)*expint(1, x)*x, oo), (erf(x) - 1, oo), ((erf(x) - 1)*exp(x**2)*x, oo),
    (atan(x) - 1, oo), (x*(atan(x) - 3*atan(Integer(1))*2/3), oo),
    (sin(x)/x, Integer(0)), (1/x, Integer(0)), (x*log(x), Integer(0)), (x**x, Integer(0)), (exp(1/x), Integer(0)),
    ((1 + 1/x)**x, oo), (log(x)/x, oo), (exp(x)/x**10, oo), (x*sin(1/x), Integer(0)), ((1 - cos(x))/x**2, Integer(0)),
    (atan(x), oo), (exp(-x)*x**5, oo), (sqrt(x**2 + x) - x, oo), (tanh(x), oo), (log(1 + x)/x, Integer(0)),
    ((exp(x) - 1)/x, Integer(0)), (x**(1/x), oo), (sin(x), oo), (1/x, oo), (x/(x + 1), oo),
    ((x**2 + 3)/(2*x**2 - 1), oo), (log(x), Integer(0)), (exp(x), -oo), (x*exp(-x), oo), (Abs(x)/x, Integer(0)),
    (sign(x), Integer(0)), (exp(x)*(exp(1/x - exp(-x)) - exp(1/x)), oo), (log(log(x))/log(x), oo),
    ((3**x + 5**x)**(1/x), oo), (x**2*exp(-x**2), oo), (cosh(x)/exp(x), oo), (y/x, Integer(0)), (x*y, Integer(0)),
    (sin(y*x)/x, Integer(0)), (1/sqrt(x), Integer(0)), (x**Rational(1, 3), Integer(0)), (asin(x)/x, Integer(0)),
    (tan(x)/x, Integer(0)), (exp(1/x)*x, Integer(0)), (log(x)**2/x, oo), ((1 + 2/x)**(3*x), oo), (n**(1/n), oo),
    (exp(-1/x**2)/x**10, Integer(0)), (1/x, -oo), (x**3 - x**5, oo),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_limit(i: int) -> None:
    e, p = CASES[i]
    for d in (['+', '-'] if p == 0 else ['+']):
        r = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(d)]))
        if r != 'SKIP':
            assert r == outcome(lambda: limit(e, x, p, d)), (e, p, d)


def test_two_sided() -> None:
    for e in [1/x, x**2, 1/x**2, sin(x)/x, exp(1/x)]:
        r = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, Integer(0), Symbol('+-')]))
        if r != 'SKIP':
            assert r == outcome(lambda: limit(e, x, 0, '+-'))


# the Python work merged from integration22: products of gamma functions at
# infinity by Stirling's series, hypergeometric polynomials written out,
# and a variable in the parameters taken positive at +oo
from sympy_extras.functions import binomial, factorial, gamma, hyper  # noqa: E402

LATER_CASES: list[tuple[Basic, Basic]] = [
    (sqrt(x)*binomial(2*x, x)/4**x, oo), (gamma(x)/3**x, oo), (binomial(2*x, x)/4**x, oo),
    (gamma(x + 1)/(x*gamma(x)), oo), (factorial(x)/x**x, oo), (gamma(2*x)/gamma(x)**2, oo),
    (-gamma(x)*2**x, oo), (gamma(x + Rational(1, 2))/(sqrt(x)*gamma(x)), oo),
    ((hyper((x - 2,), (3,), Rational(1, 2)) - hyper((-2,), (3,), Rational(1, 2)))/x, Integer(0)),
    (hyper((-3,), (2,), x), Integer(1)), (x*hyper((-2,), (Rational(1, 2),), Rational(1, 3)), oo),
]


@pytest.mark.parametrize('i', range(len(LATER_CASES)))
def test_later_limit(i: int) -> None:
    e, p = LATER_CASES[i]
    r = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol('+')]))
    if r != 'SKIP':
        assert r == outcome(lambda: limit(e, x, p, '+')), (e, p)


# the Python work of cc0379ef and 4241d260: hypergeometric functions at the
# singular point 1 (by the excess of the parameters), factors replaced by
# equivalent functions at -oo and +oo, Gauss's sum and 1F0 with the variable
# in the parameters, meijerg through closed forms, elliptic_k and elliptic_e
# at 1, polylog at -oo, the leading term of a Piecewise next to 0
def _singular_cases() -> list[tuple[Basic, Basic, str]]:
    from sympy_extras.core import Eq, Ne, pi
    from sympy_extras.functions import Piecewise, elliptic_e, elliptic_k, meijerg, polylog
    half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)
    a = Symbol('a')
    one = Integer(1)
    return [
        (hyper((1, 1), (3,), x), one, '-'), (hyper((-half, half), (1,), x), one, '-'),
        (hyper((1, 1, 1), (2, 2), x), one, '-'), (hyper((third, half), (2,), x), one, '-'),
        (hyper((half, half), (1,), x), one, '-'), (sqrt(1 - x)*hyper((1, 1), (3*half,), x), one, '-'),
        (hyper((half, half), (1,), x)/log(1 - x), one, '-'), ((1 - x)*hyper((2, 2, 1), (1, 3), x), one, '-'),
        ((1 - x)**third*hyper((-half, third, 2), (half, 1), x), one, '-'),
        (hyper((1, 1), (2,), 1 - 1/x)/log(x), oo, '+'), ((1 - x)*hyper((1, 1), (3*half,), x)**2, one, '-'),
        (x*hyper((half, 1), (3*half,), x**2) - log((1 + x)/(1 - x))/2, one, '-'),
        (hyper((half, half), (1,), x) + log(1 - x)/pi, one, '-'), (hyper((1, third), (2,), x), one, '+'),
        (sqrt(x)*hyper((half, half), (1,), -x)/log(x), oo, '+'),
        (x**quarter*hyper((quarter, 3*quarter), (half,), -x), oo, '+'),
        (x*hyper((1, 1, 1), (2, 2), -x)/log(x)**2, oo, '+'),
        (x**third*hyper((third, 2*third), (3*half,), -x), oo, '+'),
        (hyper((third, Rational(1, 5)), (Rational(1, 7),), -x), oo, '+'),
        (x**third*hyper((third,), (5*quarter,), -x), oo, '+'),
        (x**Rational(11, 12)*exp(-x)*hyper((third,), (5*quarter,), x), oo, '+'),
        (sqrt(x)*hyper((half,), (1,), -x), oo, '+'), (sqrt(x)*hyper((half, 1), (), -x), oo, '+'),
        (x*hyper((1, 1), (), -x), oo, '+'), (x*hyper((1, 1), (), -x)/log(x), oo, '+'),
        (x**(3*quarter)*exp(-2*sqrt(x))*hyper((), (2,), x), oo, '+'),
        (x**(5*quarter)*exp(-2*sqrt(x))*hyper((1,), (2, 2), x), oo, '+'),
        (hyper((1,), (half, 3*half), -x), oo, '+'),
        (hyper((1, 1), (x + 2,), 1), Integer(0), '+'), (x*hyper((1, 1), (x + 2,), 1), Integer(0), '+'),
        (hyper((1, x), (x + 2,), 1), oo, '+'), (hyper((1, x), (x + 2,), 1)/x, oo, '+'),
        (hyper((1, 1), (x,), 1), oo, '+'), (hyper((-x,), (), half), oo, '+'),
        (2**x*hyper((-x,), (), half), oo, '+'), (hyper((x, x), (1,), 1), oo, '+'),
        (meijerg((), (), (0,), (), x), oo, '+'), (exp(x)*meijerg((), (), (0,), (), x), oo, '+'),
        (polylog(2, -x)/log(x)**2, oo, '+'), (polylog(2, -x), oo, '+'), (polylog(2, -x)/x, oo, '+'),
        (polylog(3, -x)/log(x)**3, oo, '+'),
        (elliptic_e(x), one, '-'), (elliptic_k(x), one, '-'), (elliptic_k(x)/log(1 - x), one, '-'),
        (elliptic_k(1 - 1/x)/log(x), oo, '+'),
        (Piecewise((x, Eq(exp(a/x), 1)), (x**2, True))/x, oo, '+'),
        (Piecewise((x, Eq(a/x, 0)), (x**2, True))/x, oo, '+'), (Piecewise((x, Eq(1/x, 0)), (x**2, True))/x, oo, '+'),
        (Piecewise((5, Eq(x, 0)), (sin(x)/x, True)), Integer(0), '+'),
        (Piecewise((sin(x)/x, Ne(x, 0)), (5, True)), Integer(0), '+'),
        (Piecewise((sin(x)/x, x > 0), (2, True)), Integer(0), '+'),
        (Piecewise((sin(x)/x, x > 0), (2, True)), Integer(0), '-'),
        (Piecewise((1, Eq(a, 0)), (sin(a*x)/x, True)), Integer(0), '+'),
        (Piecewise((x, x < 1), (x**2, True)), Integer(0), '+'),
        (cos(atan(x)/2), oo, '+'), (sin(atan(x)/2), -oo, '+'), (cos(atan(sqrt(x))/2), oo, '+'),
    ]


@pytest.mark.parametrize('i', range(58))
def test_singular_hypergeometric_limit(i: int) -> None:
    e, p, d = _singular_cases()[i]
    py = outcome(lambda: limit(e, x, p, d))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(d)]))
    assert rs == py, (e, p, d)


def test_singular_cases_count() -> None:
    assert len(_singular_cases()) == 58


def test_polylog_at_minus_infinity() -> None:
    from sympy_extras.functions import polylog
    assert str(rc.logic_call('polylog', [Integer(2), -oo])) == str(polylog(2, -oo)) == '-oo'
