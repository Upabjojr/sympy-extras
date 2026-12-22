"""The Rust port of ``core/limits.py`` and ``core/gruntz.py`` against the
Python modules: limits from both sides, at the infinities and two-sided,
compared as strings (a part the Rust core does not have yet counts as
``'SKIP'``)."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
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


# the Python work of 4b50039e, 17bc2dbc and e1aa048d: the next terms of
# hyper at 1 (Hyper.expansion_at_one, every term of a 3F2 from the
# differential equation), the cut beyond 1, waves at -oo, unbounded
# oscillations, Kummer functions and incomplete gamma functions with both
# arguments moving, Ei of a real multiple of the variable at 0, and no
# retry where no variable helps
def _expansion_cases() -> list[tuple[Expr, Expr, str]]:
    from sympy_extras.core import E, Function, pi
    from sympy_extras.functions import Ei, elliptic_e, elliptic_k, lowergamma, uppergamma
    half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)
    one, zero = Integer(1), Integer(0)
    a = Symbol('a', real=True)
    q = Symbol('q', positive=True)
    m = Symbol('m', negative=True)
    f = Function('f')
    h = hyper((third, half), (2,), x)
    gauss = gamma(2)*gamma(Rational(7, 6))/(gamma(Rational(3, 2))*gamma(Rational(5, 3)))
    p4 = hyper((1, 1, 1, 1), (2, 2, 2), x)
    g = hyper((third, half, 1), (Rational(5, 4), 2), x)
    a5, b5 = (Integer(2), third, Rational(5, 4)), (3*half, Rational(25, 12))
    quotient = gamma(b5[0])*gamma(b5[1])/(gamma(a5[0])*gamma(a5[1])*gamma(a5[2]))
    w = hyper((1,), (half, 3*half), -x)
    near = x - x**Rational(3, 4)
    return [
        # the next terms at 1
        (hyper((half, half), (1,), 1 - 1/x) - log(x)/pi, oo, '+'),
        (hyper((half, half), (1,), x**2) + log(1 - x)/pi, one, '-'),
        (elliptic_k(x) + log(1 - x)/2, one, '-'), ((elliptic_e(x) - 1)/((1 - x)*log(1 - x)), one, '-'),
        ((elliptic_e(x) - 1 + (1 - x)*log(1 - x)/4)/(1 - x), one, '-'),
        ((h - gauss)/(1 - x), one, '-'), ((h - hyper((third, half), (2,), 1))/(1 - x), one, '-'),
        ((hyper((half, 3*half), (5*half,), x) - 3*pi/4)/sqrt(1 - x), one, '-'),
        ((hyper((1, 1), (3,), x) - 2)/((1 - x)*log(1 - x)), one, '-'),
        ((hyper((1, 1), (3,), x) - 2 - 2*(1 - x)*log(1 - x))/(1 - x), one, '-'),
        (hyper((1, 1), (3*half,), x) - pi/(2*sqrt(1 - x)), one, '-'),
        (hyper((half, 3*half), (1,), x) - 2/(pi*(1 - x)) + log(1 - x)/(2*pi), one, '-'),
        ((p4 - hyper((1, 1, 1, 1), (2, 2, 2), 1))/(1 - x), one, '-'),
        ((p4 - hyper((1, 1, 1, 1), (2, 2, 2), 1))/(1 - x)**2, one, '-'),
        ((g - hyper((third, half, 1), (Rational(5, 4), 2), 1))/(1 - x)**Rational(5, 12), one, '-'),
        (hyper(a5, b5, x) + quotient*log(1 - x), one, '-'),
        ((hyper((1, 1, 1), (2, 2), x) - pi**2/6)/(1 - x), one, '-'),
        ((hyper((1, 1, 1), (2, 2), x) - pi**2/6 - (1 - x)*log(1 - x))/(1 - x), one, '-'),
        ((hyper((half, half, 1), (1, 1), x) + log(1 - x)/pi - 4*log(2)/pi)/((1 - x)*log(1 - x)), one, '-'),
        (hyper((1, 1, 1, 1), (Rational(4, 3),)*3, x) + gamma(Rational(4, 3))**3*log(1 - x), one, '-'),
        (hyper((1, 1, 1), (3*half, 3*half), x) + pi*log(1 - x)/4, one, '-'),
        # on the cut beyond 1
        (hyper((1, 1, 1), (2, 2), x), one, '+'), (hyper((1, 1, 1, 1), (2, 2, 2), x), one, '+'),
        (hyper((third, quarter), (1,), x), one, '+'), (hyper((half, half), (1,), x) + log(x - 1)/pi, one, '+'),
        (sqrt(x - 1)*hyper((1, 1), (3*half,), x), one, '+'),
        ((hyper((third, half), (1,), x) - hyper((third, half), (1,), 1))/(x - 1)**Rational(1, 6), one, '+'),
        ((h - hyper((third, half), (2,), 1))/(1 - x), one, '+'),
        # waves at -oo
        (x**Rational(1, 8)*w, oo, '+'), (w + 1/x, oo, '+'), (hyper((1,), (half, 3*half), -x**2), oo, '+'),
        (x**quarter*w, oo, '+'), (sqrt(x)*w**2, oo, '+'), (x*w, oo, '+'),
        (hyper((), (Rational(7, 3),), -x), oo, '+'), (hyper((), (half,), -x), oo, '+'),
        (hyper((), (quarter,), -x), oo, '+'), (x**quarter*hyper((quarter,), (half, 3*quarter), -x), oo, '+'),
        (hyper((), (1, 1), -x), oo, '+'), (exp(-2*x**third)*hyper((), (1, 1), -x), oo, '+'),
        (w/cos(2*sqrt(x) - pi/4), oo, '+'),
        # unbounded oscillations
        (x*cos(x), oo, '+'), (x*cos(sqrt(x)), oo, '+'), (exp(x)*cos(x), oo, '+'), (x*(cos(x) + 2), oo, '+'),
        (-x*(cos(x) + 2), oo, '+'), (x**2*sin(x)**2, oo, '+'), (cos(x)/x, oo, '+'), (cos(x), oo, '+'),
        # Kummer functions and incomplete gamma functions with both arguments moving
        (hyper((1,), (x,), x), oo, '+'), (hyper((1,), (x,), x)/sqrt(x), oo, '+'),
        (hyper((1,), (x + 1,), x)/sqrt(x), oo, '+'), (hyper((1,), (2*x,), 2*x)/sqrt(x), oo, '+'),
        (hyper((1,), (x,), x + sqrt(x))/sqrt(x), oo, '+'), (exp(-x)*hyper((1,), (x,), 2*x), oo, '+'),
        (hyper((1,), (2*x,), x), oo, '+'), (lowergamma(x, x)/gamma(x), oo, '+'),
        (uppergamma(x, x)/gamma(x), oo, '+'), (uppergamma(x, x + sqrt(x))/gamma(x), oo, '+'),
        (lowergamma(x, 2*x)/gamma(x), oo, '+'), (hyper((2,), (x,), x), oo, '+'), (hyper((2,), (x,), x)/x, oo, '+'),
        (hyper((3,), (x,), x)/x**(3*half), oo, '+'),
        (uppergamma(x, 2*x)/gamma(x), oo, '+'), (lowergamma(x, x/2)/gamma(x), oo, '+'),
        (uppergamma(x, x/2)/gamma(x), oo, '+'), (uppergamma(x, 2*x)*x*exp(2*x)/(2*x)**x, oo, '+'),
        (lowergamma(x, x/2)*x*exp(x/2)/(x/2)**x, oo, '+'), (uppergamma(x, 3*x)*exp(3*x)/(3*x)**x, oo, '+'),
        (lowergamma(x, near)*exp(near)*x**Rational(3, 4)/near**x, oo, '+'),
        (hyper((1,), (x,), x - x**Rational(3, 4))/x**quarter, oo, '+'),
        # Ei of a real multiple of the variable at 0
        (Ei(a*x) - log(x), zero, '+'), (Ei(q*x) - log(x), zero, '+'), (Ei(m*x) - log(x), zero, '+'),
        (Ei(a*x) - log(x) + (1 - exp(a*x))/x, zero, '+'), (Ei(a*x) - log(-x), zero, '-'),
        (Ei(q*x) - log(-x), zero, '-'), (Ei(-x) - log(-x), zero, '-'), (Ei(a*x**2) - 2*log(-x), zero, '-'),
        # no retry where no variable helps; the retries
        (f(x) + sin(x)/x, zero, '+'), (sqrt(1 - x)*f(x) + f(x)*log(1 - x), one, '-'), (f(y) + sin(x)/x, zero, '+'),
        (1 - hyper((1,), (2*x,), x)/2 + pi*(1 - x)**half, one, '-'), (E - hyper((1,), (2,), x), one, '-'),
    ]


@pytest.mark.parametrize('i', range(84))
def test_expansion_limit(i: int) -> None:
    e, p, d = _expansion_cases()[i]
    py = outcome(lambda: limit(e, x, p, d))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(d)]))
    assert rs == py, (e, p, d)


def test_expansion_cases_count() -> None:
    assert len(_expansion_cases()) == 84


# the Python work of 7f7aa689, bdabee9e and c785d46d: polylog, lerchphi and
# zeta at their singular points, Kummer functions of a non-integer upper
# parameter with both arguments moving, sums which vanish identically, the
# tail of an incomplete gamma function against gamma by Stirling's formula
# and Hermite functions of sqrt(x)
def _special_cases() -> list[tuple[Expr, Expr, str]]:
    from sympy_extras.core import EulerGamma, pi
    from sympy_extras.functions import (atanh, digamma, hermite, hermite_prob, lerchphi, lowergamma, polylog,
                                        uppergamma, zeta)
    half, third, quarter, sixth = Rational(1, 2), Rational(1, 3), Rational(1, 4), Rational(1, 6)
    one, zero = Integer(1), Integer(0)
    a = Symbol('a')
    q = Symbol('q', positive=True)
    s, t, m = Symbol('s'), Symbol('t'), Symbol('m')
    near = x - x**(3*quarter)
    return [
        # polylog and lerchphi where the series diverges at 1
        (polylog(half, x), one, '-'), (polylog(-half, x), one, '-'), (polylog(1, x), one, '-'),
        (polylog(Rational(3, 2), x), one, '-'), (polylog(2, x), one, '-'), (polylog(q + 1, x), one, '-'),
        (polylog(1 - q, x), one, '-'), (polylog(a, x), one, '-'), (lerchphi(x, a, 2), one, '-'),
        (polylog(half, x)*sqrt(1 - x), one, '-'), (polylog(half, x) - sqrt(pi)/sqrt(1 - x), one, '-'),
        (polylog(Rational(-5, 2), x)*(1 - x)**Rational(7, 2), one, '-'), (polylog(-3, x)*(1 - x)**4, one, '-'),
        (polylog(1, x) + log(1 - x), one, '-'), (polylog(1, x)/log(1 - x), one, '-'),
        ((polylog(Rational(3, 2), x) - zeta(Rational(3, 2)))/sqrt(1 - x), one, '-'),
        ((polylog(2, x) - pi**2/6)/((1 - x)*log(1 - x)), one, '-'),
        ((polylog(3, x) - zeta(3))/(1 - x), one, '-'), (x*polylog(half, 1 - x**2), zero, '+'),
        (lerchphi(x, half, 2), one, '-'), (lerchphi(x, 2, 2), one, '-'), (lerchphi(x, 3, half), one, '-'),
        (lerchphi(x, half, 2)*sqrt(1 - x), one, '-'), (lerchphi(x, 1, 2)/log(1 - x), one, '-'),
        # zeta at its pole
        (zeta(x), one, '+'), (zeta(x), one, '-'), ((x - 1)*zeta(x), one, '+'), ((x - 1)*zeta(x, 2), one, '+'),
        (zeta(x) - 1/(x - 1), one, '+'), ((zeta(x) - 1/(x - 1) - EulerGamma)/(x - 1), one, '-'),
        (zeta(x, third) - 1/(x - 1) + digamma(third), one, '-'), ((1 - 2**(1 - x))*zeta(x), one, '+'),
        (zeta(x), Integer(2), '+'), (zeta(x), oo, '+'), (zeta(x, 2), one, '-'),
        # Kummer functions of a non-integer upper parameter with both arguments moving
        (hyper((third,), (x,), x), oo, '+'), (hyper((third,), (x,), x)/x**sixth, oo, '+'),
        (hyper((third,), (x + 1,), x)/x**sixth, oo, '+'), (hyper((third,), (2*x,), x), oo, '+'),
        (hyper((third,), (x,), x - x**(3*quarter))/x**Rational(1, 12), oo, '+'),
        (hyper((third,), (x,), 2*x)*exp(-x*(1 - log(2)))*x**sixth, oo, '+'),
        (hyper((Rational(5, 2),), (x,), x + sqrt(x))/x**Rational(5, 4), oo, '+'),
        (hyper((Rational(5, 2),), (x,), x - 2*sqrt(x))/x**Rational(5, 4), oo, '+'),
        (hyper((-third,), (x,), x), oo, '+'),
        # sums which vanish identically
        (x*hyper((half, 1), (3*half,), x**2) - log((x + 1)/(1 - x))/2, one, '-'),
        (atanh(x) - log((x + 1)/(1 - x))/2 + (1 - x)**3, one, '-'),
        ((atanh(x) - log((x + 1)/(1 - x))/2 + (1 - x)**3)/(1 - x)**3, one, '-'),
        # the tail of an incomplete gamma function against gamma
        (lowergamma(x, near)/gamma(x), oo, '+'), (uppergamma(x, x + x**(3*quarter))/gamma(x), oo, '+'),
        (lowergamma(x, near), oo, '+'),
        (x**quarter*exp(x**quarter/3 + sqrt(x)/2)*lowergamma(x, near)/gamma(x), oo, '+'),
        (sqrt(x)*exp(x*(1 - log(2)))*uppergamma(x, 2*x)/gamma(x), oo, '+'),
        # Hermite functions of sqrt(x)
        (hermite(third, sqrt(x))/sqrt(x), zero, '+'), (hermite_prob(third, sqrt(x))/sqrt(x), zero, '+'),
        (exp(-s*x)*hermite(m, sqrt(x))/sqrt(x), zero, '+'), (hermite(Rational(-7, 3), 1 + sqrt(x)), zero, '+'),
        (t*hermite(m, x), zero, '+'),
    ]


@pytest.mark.parametrize('i', range(57))
def test_special_limit(i: int) -> None:
    e, p, d = _special_cases()[i]
    py = outcome(lambda: limit(e, x, p, d))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(d)]))
    assert rs == py, (e, p, d)


def test_special_cases_count() -> None:
    assert len(_special_cases()) == 57


def test_vanishes_on_the_way() -> None:
    from sympy_extras.core.limits import _vanishes_on_the_way
    from sympy_extras.functions import atanh, cosh, sinh
    half = Rational(1, 2)
    one = Integer(1)
    cases: list[tuple[Expr, Expr, str]] = [
        (x*hyper((half, 1), (3*half,), x**2) - log((x + 1)/(1 - x))/2, one, '-'),
        (atanh(x) - log((x + 1)/(1 - x))/2, one, '-'), (cosh(x)**2 - sinh(x)**2 - 1 + exp(-x) - 1/exp(x), oo, '-'),
        (atanh(x) - log((x + 1)/(1 - x))/2, one, '+'), (exp(-1/(1 - x)**2) + x - x, one, '-'),
        (exp(-1/(1 - x)**2) + exp(-2/(1 - x)**2), one, '-'),
        (atanh(x) - log((x + 1)/(1 - x))/2 + (1 - x)**70, one, '-'),
    ]
    for e, p, d in cases:
        py = outcome(lambda: _vanishes_on_the_way(e, x, p, d))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('vanishes_on_the_way'), e, x, p, Symbol(d)]))
        assert py != 'SKIP' and rs == py, (e, p, d)


# the Python work of 41d90fe4, 836cf272, 6f9546e9 and bf7a74a6: the Hurwitz
# zeta function where its second argument tends to a non-positive integer,
# Kummer functions of a negative non-integer upper parameter with both
# arguments moving, the sign of a constant gamma function of a negative
# number, a leading term c*(-x)**e from the left with a parameter in the
# exponent (BoundedDummy)
def _hurwitz_kummer_cases() -> list[tuple[Expr, Expr, str]]:
    from fractions import Fraction

    from sympy_extras.core import pi
    from sympy_extras.core.symbol import BoundedDummy
    from sympy_extras.functions import gamma, polylog, zeta
    half, third = Rational(1, 2), Rational(1, 3)
    one, zero = Integer(1), Integer(0)
    found: list[tuple[Expr, Expr, str]] = [
        (zeta(2, x), zero, '+'), (zeta(2, x), zero, '-'), (zeta(3, x), zero, '+'), (zeta(3, x), zero, '-'),
        (zeta(half, x), zero, '+'), (x**2*zeta(2, x), zero, '+'),
        (x**Rational(3, 2)*zeta(Rational(3, 2), x), zero, '+'), (zeta(2, x) - 1/x**2, zero, '+'),
        ((zeta(2, x) - 1/x**2 - pi**2/6)/x, zero, '+'), (zeta(2, x), -one, '+'), (zeta(3, x), Integer(-2), '-'),
        (zeta(2, x) - 1/(x + 1)**2, -one, '+'), (zeta(2, x**2), zero, '+'), (zeta(-half, x), zero, '+'),
        (zeta(2, x), half, '+'),
        # the sign of a constant gamma function of a negative number
        (exp(x)*gamma(-third), oo, '+'), (exp(x)/gamma(-third), oo, '+'), (exp(x)*gamma(-4*third), oo, '+'),
        (exp(x)*gamma(third), oo, '+'), (exp(-x)*gamma(-third), oo, '+'),
        (exp(x)*gamma(Symbol('p', positive=True)), oo, '+'),
        # from the left with a parameter between two numbers in the exponent
        (sqrt(1 - x)*polylog(BoundedDummy('d', Fraction(0), Fraction(1, 2)), x), one, '-'),
        (sqrt(1 - x)*polylog(BoundedDummy('d', Fraction(1, 2), Fraction(1)), x), one, '-'),
        (sqrt(1 - x)*polylog(half, x), one, '-'),
    ]
    for top in (-third, Rational(-3, 2), Rational(-7, 4)):
        norm = x**(top/2)
        beta = x - top - 1
        inside = x**top*(1 - x/(2*x))**(top - 1)*exp(2*x - beta + beta*log(beta/(2*x)))*sqrt(x)/(2*x)
        found += [
            (hyper((top,), (x,), x)/norm, oo, '+'), (hyper((top,), (x,), x), oo, '+'),
            (hyper((top,), (x + 1,), x)/norm, oo, '+'), (hyper((top,), (x,), x + sqrt(x))/norm, oo, '+'),
            (hyper((top,), (x,), x - 2*sqrt(x))/norm, oo, '+'), (hyper((top,), (2*x,), x), oo, '+'),
            (hyper((top,), (x,), 2*x)/inside, oo, '+'), (hyper((top,), (x,), 2*x), oo, '+'),
        ]
    return found


@pytest.mark.parametrize('i', range(48))
def test_hurwitz_kummer_limit(i: int) -> None:
    e, p, d = _hurwitz_kummer_cases()[i]
    py = outcome(lambda: limit(e, x, p, d))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(d)]))
    assert py != 'SKIP' and rs == py, (e, p, d)


def test_hurwitz_kummer_cases_count() -> None:
    assert len(_hurwitz_kummer_cases()) == 48


def _message(f: Callable[[], object]) -> str:
    try:
        return 'value ' + str(f())
    except NotImplementedError as e:
        return 'NotImplementedError ' + str(e)


def test_the_sign_which_is_asked_for() -> None:
    # zeta(1, a) is infinite whatever a: the position of the order with respect to 1 is asked for; from the
    # left the sign of the exponent d - 1/2 of the leading term gamma(1 - d)*(1 - x)**(d - 1/2)
    from fractions import Fraction

    from sympy_extras.core.symbol import BoundedDummy
    from sympy_extras.functions import polylog, zeta
    d = BoundedDummy('d', Fraction(0), Fraction(1))
    for e, p, side in ((zeta(Symbol('s'), x), Integer(0), '+'), (sqrt(1 - x)*polylog(d, x), Integer(1), '-')):
        py = _message(lambda: limit(e, x, p, side))
        rs = _message(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(side)]))
        assert py.startswith('NotImplementedError Not sure of sign of') and re_dummies(rs) == re_dummies(py), e


def re_dummies(text: str) -> str:
    import re
    return re.sub(r'\b_?([a-zA-Z]+)\d+\b', r'\1', text)


def test_leading_term_of_hurwitz_zeta_at_zero() -> None:
    # (not in SymPy: the leading term of zeta(3, x) at 0 is x**(-3), DLMF 25.11.3)
    from sympy_extras.functions import zeta
    for e in (zeta(3, x), zeta(2, x + 1), zeta(Rational(1, 2), x**2), zeta(2, x - 2)):
        py = outcome(lambda: e.as_leading_term(x))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)]))
        assert rs == py, e


def _kummer_minus_infinity_cases() -> list[tuple[Expr, Expr, str]]:
    """The Python work of 341569ae: Kummer functions of a moving lower
    parameter whose argument tends to ``-oo`` (``(b/(b - w))**a``), and the
    cases of an argument tending to ``+oo`` next to them."""
    from sympy_extras.core import pi
    from sympy_extras.functions.special.hyper import hyper
    third = Rational(1, 3)
    return [(hyper((a,), (b,), w)*factor, oo, '+') for a, b, w, factor in [
        (sqrt(2), x, -x, Integer(1)), (third, x, -x, Integer(1)), (-third, x, -x, Integer(1)),
        (Rational(-3, 2), x, -2*x, Integer(1)), (-sqrt(2), 2*x, -3*x, Integer(1)), (pi, x + 5, -x/3, Integer(1)),
        (third, x**2, -x, Integer(1)), (sqrt(2), x, -x**2, x**sqrt(2)), (sqrt(2), x, x/2, Integer(1)),
        (third, x, x/2, Integer(1)), (sqrt(2), x, x, Integer(1)), (third, x, x, Integer(1)),
        (-sqrt(2), x, x, Integer(1)), (sqrt(2), x, x, x**(-sqrt(2)/2)), (third, x, x, x**Rational(-1, 6)),
    ]]


@pytest.mark.parametrize('i', range(15))
def test_kummer_minus_infinity_limit(i: int) -> None:
    # the bug: limit(hyper((sqrt(2),), (x,), -x), x, oo) and limit(hyper((1/3,), (x,), -x), x, oo) stayed
    # unevaluated; they are 2**(-sqrt(2)) and 2**(-1/3)
    e, p, d = _kummer_minus_infinity_cases()[i]
    py = outcome(lambda: limit(e, x, p, d))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(d)]))
    assert py != 'SKIP' and rs == py, (e, p, d)
    assert 'Limit' not in py, e


def test_kummer_minus_infinity_cases_count() -> None:
    assert len(_kummer_minus_infinity_cases()) == 15


def test_digamma_differences_next_to_a_constant() -> None:
    # the bug: the limit of 1 - digamma(3*x) + digamma(x) at oo was 1 (SymPy 1.14 too), it is 1 - log(3): the
    # leading term of digamma at infinity lacked the logarithm of the coefficient
    from sympy_extras.functions import digamma, polygamma
    cases: list[Expr] = [1 - digamma(3*x) + digamma(x), digamma(2*x) - digamma(x), digamma(x/2) - log(x),
                         2 + polygamma(0, 5*x) - polygamma(0, x), digamma(3/x)]
    for e in cases:
        for p in (oo, Integer(0)):
            py = outcome(lambda: limit(e, x, p, '+'))
            rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol('+')]))
            assert py != 'SKIP' and rs == py, (e, p)
    for e in (digamma(3/x), polygamma(0, 5/x), digamma(1/x)):
        py = outcome(lambda: e.as_leading_term(x))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)]))
        assert py != 'SKIP' and rs == py, e
    assert str(limit(1 - digamma(3*x) + digamma(x), x, oo)) == '1 - log(3)'


def test_zeta_at_a_trivial_zero_given_by_its_properties() -> None:
    # the bug: the limit of x**(-4*j)*zeta(-4*j, x + 1) at 0 was 0 for a positive integer j (the value
    # zeta(-4*j) was taken for the leading term); it is oo
    from sympy_extras.functions import zeta
    from sympy_extras.functions.special.zeta_functions import Zeta
    j, j0 = Symbol('j', integer=True, positive=True), Symbol('j0', integer=True, nonnegative=True)
    for e in (x**(-4*j)*zeta(-4*j, x), x**(-4*j0 - 2)*zeta(-4*j0 - 2, x), x**(-4*j)*zeta(-4*j, x + 1)):
        py = outcome(lambda: limit(e, x, Integer(0), '+'))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, Integer(0), Symbol('+')]))
        assert py != 'SKIP' and rs == py, e
    for e in (Zeta(-4*j, x + 1), Zeta(-4*j0 - 2, x + 1), Zeta(-2*j, 1 + x**2)):
        py = outcome(lambda: e.as_leading_term(x))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)]))
        assert py != 'SKIP' and rs == py, e
    assert outcome(lambda: Zeta(-4*j, x + 1).as_leading_term(x)) == str(4*j*x*zeta(1 - 4*j))


def _on_the_way_cases() -> list[tuple[Expr, Expr, str]]:
    """The Python work of 79ab6520 and 791a8426: an expression written with
    zoo which is zoo at every point of the approach."""
    from sympy_extras.core.numbers import zoo
    from sympy_extras.functions import gamma, polylog
    j = Symbol('j', integer=True)
    zero, one = Integer(0), Integer(1)
    return [
        (zoo*x, zero, '+'), (zoo + x, one, '+'), (zoo*log(x), one, '-'), (zoo*log(x)**2 + polylog(3, x), one, '-'),
        (zoo*(x - 1) + 1/x, zero, '+'), (1 + zoo*exp(-x), oo, '+'), (zoo*sqrt(x)*exp(x), zero, '+'),
        (zoo*x, -oo, '+'), (zoo*sin(1/x), zero, '+'), (zoo*x + zoo, zero, '+'), (zoo*x*Symbol('a'), zero, '+'),
        (zoo + gamma(1 - j)/x, oo, '+'),
    ]


@pytest.mark.parametrize('i', range(12))
def test_complex_infinity_on_the_way(i: int) -> None:
    # the bug: limit(zoo*x, x, 0) and limit(zoo*log(x) + polylog(2, x), x, 1, '-') stayed unevaluated
    e, p, d = _on_the_way_cases()[i]
    py = outcome(lambda: limit(e, x, p, d))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, p, Symbol(d)]))
    assert py != 'SKIP' and rs == py, (e, p, d)
    assert (py == 'zoo') == (i < 8), e


def test_on_the_way_cases_count() -> None:
    assert len(_on_the_way_cases()) == 12


def test_a_sum_which_factors_and_expands_again() -> None:
    # the hang: the heuristics factor the sum, find no limit of the product, expand it again with ratsimp and
    # take the limit of the sum, without end
    from sympy_extras.functions import Abs
    p = Symbol('x', positive=True)
    e = log(p)*(Abs(sin(1/p)) - Abs(sin(1 + 1/p)))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, p, Integer(0), Symbol('+')]))
    # (later Python commits find the bounds of this limit)
    assert rs.startswith('Limit(') or rs == outcome(lambda: limit(e, p, 0))


def test_constants_of_4f3_functions_at_one() -> None:
    # the bug (791a8426): these limits stayed unevaluated, the constant of a 4F3 of an integer excess was not known
    from sympy_extras.core import pi
    from sympy_extras.functions import gamma, hyper, zeta
    four = Rational(4, 3)
    cases: list[Expr] = [
        hyper((1, 1, 1, 1), (four, four, four), x) + gamma(four)**3*log(1 - x),
        (hyper((1, 1, 1, 1), (2, 2, 2), x) - hyper((1, 1, 1, 1), (2, 2, 2), 1)
         - (1 - x)*(zeta(3) - pi**2/6) + (1 - x)**2*log(1 - x)/2)/(1 - x)**2,
    ]
    for e in cases:
        py = outcome(lambda: limit(e, x, 1, '-'))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, Integer(1), Symbol('-')]))
        assert 'Limit' not in py and rs == py, e
