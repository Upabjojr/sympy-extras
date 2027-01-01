"""The series round (tasks FA and FPS) in the Rust port against the Python,
on the inputs of the regression tests (``series/tests/test_series_round_FA.py``,
``test_series_round_FPS.py``): the residues at infinity, at symbolic poles, at
branch points and at essential singularities, the closed forms of the Fourier
coefficients with the cases of the isolated values, the half-range series and
the sums at a point, the continued fractions, the formal power series of the
named functions, by Lagrange inversion and by the holonomic route."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Union

import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, Tuple, oo, pi, zoo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_
from sympy_extras.functions import (
    Heaviside, abs_, atan, besseli, besselj, besselk, beta, binomial, cos, cosh, cot, coth, digamma, erf, erfc, erfi,
    exp, factorial, gamma, harmonic, hyper, lambertw, log, loggamma, lowergamma, piecewise, polygamma, sec, sech, sign,
    sin, sinh, sqrt, tan, tanh, uppergamma, zeta)
from sympy_extras.series.approximants import (
    corresponding_fraction, corresponding_fraction_coefficients, taylor_coefficients, thiele_interpolate)
from sympy_extras.series.formal import FormalPowerSeries, fps
from sympy_extras.series.fourier import (
    FiniteFourierSeries, FourierSeries, fourier_cosine_series, fourier_series, fourier_sine_series)
from sympy_extras.series.fouriercoefficients import (
    FourierCoefficients, fourier_coefficients, fourier_sum_at, half_range_coefficients)
from sympy_extras.series.residues import residue

from .conftest import load

rc = load("sympy_extras_rs.core")

x, z = Symbol('x'), Symbol('z')
a, b, c, nu = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('nu')
n = Symbol('n', integer=True, nonnegative=True)
index = Symbol('n', integer=True, positive=True)
NONE: Final[Symbol] = Symbol('NONE')
ZERO: Final[Integer] = Integer(0)
HALF: Final[Rational] = Rational(1, 2)


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:   # the kind of error must agree
        return type(error).__name__
    return re.sub(r'\b_([a-zA-Z]+)_?\d+\b', r'_\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _calculus(name: str, *args: Basic) -> Basic:
    return _call('calculus', Symbol(name), *args)


# ---------------------------------------------------------------------------
# 1. Residues

m = Symbol('m', integer=True)

RESIDUES: list[tuple[Expr, Expr]] = [
    (z/(z - 1), oo), (z**3/(z**4 + 1), oo), (1/z, -oo), (exp(1/z), zoo), (z**2 + 1/z**2, oo), (sin(z)/z**4, oo),
    (gamma(z), -n), (polygamma(0, z), -n), (polygamma(1, z), -n), (gamma(2*z + 1), -(n + 1)/2),
    (gamma(z), m), (gamma(z), -n - HALF),
    (sqrt(z), ZERO), (sqrt(z)*exp(z), ZERO), (sqrt(z**2)/z**2, ZERO), (log(z), ZERO),
    (cosh(sqrt(z))/z, ZERO), (sin(sqrt(z))/z**Rational(3, 2), ZERO),
    (beta(z, HALF), ZERO), (beta(z, HALF), Integer(-1)), (lowergamma(z, 1), ZERO), (harmonic(z), Integer(-2)),
    (factorial(z), Integer(-3)), (binomial(z, 2)/z, ZERO),
    (exp(1/z)/(1 - z), ZERO), (exp(1/z)/(z*(1 - z)), ZERO), (exp(1/z**2)/(1 - z), ZERO),
    (sin(1/z)/(z - 2), ZERO), (exp(z + 1/z), ZERO), (cos(z)*exp(1/z), ZERO), (z**2*exp(1/z), ZERO),
    (gamma(1/z), ZERO),
    (gamma(z)**2, Integer(-1)), (zeta(z)**2, Integer(1)), (cot(z)**3, ZERO), (1/(z**2 + 1)**3, I),
    (pi/(z**2*sin(pi*z)), ZERO),
]


@pytest.mark.parametrize('i', range(len(RESIDUES)), ids=lambda i: str(RESIDUES[i]))
def test_residue(i: int) -> None:
    e, point = RESIDUES[i]
    assert _text(lambda: _call('series', Symbol('residue'), e, z, point)) == _text(lambda: residue(e, z, point))


# ---------------------------------------------------------------------------
# 2. Fourier coefficients

L = Symbol('L', positive=True)
p, q, h = Symbol('a', positive=True), Symbol('b', positive=True), Symbol('c', positive=True)
r = Symbol('b', real=True)
STEP: Final[Expr] = piecewise((1, x < h), (0, True))
SQUARE: Final[Expr] = piecewise((-1, x < 0), (1, True))

#: the function, the interval, the assumptions
COEFFICIENTS: list[tuple[Expr, tuple[Expr, Expr], tuple[Boolean, ...]]] = [
    (x, (-pi, pi), ()), (x**2, (-pi, pi), ()), (SQUARE, (-pi, pi), ()),
    (piecewise((x, x < 1), (2 - x, True)), (ZERO, Integer(2)), ()),
    (x*sin(x), (-pi, pi), ()), (x*sin(x)**2, (-pi, pi), ()), (x*sin(pi*x/L), (-L, L), ()),
    (cos(p*x), (-pi, pi), ()), (exp(r*x)*sin(x), (-pi, pi), ()), (exp(r*x), (-pi, pi), ()),
    (exp(x), (-pi, pi), ()), (cosh(x), (Integer(-1), Integer(1)), ()), (sinh(2*x), (ZERO, Integer(1)), ()),
    (cos(x)**3*exp(x), (-pi, pi), ()), (x*exp(I*x), (-pi, pi), ()),
    (STEP, (ZERO, 2*pi), (h < 2*pi,)), (STEP, (ZERO, 2*pi), ()),
    (piecewise((0, x < p), (1, x < p + q), (0, True)), (ZERO, p + q + 1), ()),
    (piecewise((x, x > 0), (0, True)), (Integer(-1), Integer(1)), ()),
    (piecewise((x, and_(x > 0, x < HALF)), (0, True)), (Integer(-1), Integer(1)), ()),
    (piecewise((x, x < 0), (1, x < 1)), (Integer(-2), Integer(2)), ()),
    (abs_(x), (-pi, pi), ()), (abs_(sin(x)), (-pi, pi), ()), (abs_(cos(x)), (-pi, pi), ()),
    (sign(x)*x**2, (-pi, pi), ()), (x*Heaviside(x), (Integer(-1), Integer(1)), ()),
    (log(x), (ZERO, Integer(1)), ()), (x, (Integer(1), ZERO), ()),
]


def _shown(found: FourierCoefficients) -> Basic:
    return Tuple(found.a0, found.an, found.bn, found.n, found.omega)


@pytest.mark.parametrize('i', range(len(COEFFICIENTS)), ids=lambda i: str(COEFFICIENTS[i][:2]))
def test_fourier_coefficients(i: int) -> None:
    f, interval, facts = COEFFICIENTS[i]
    got = _text(lambda: _calculus('fourier_coefficients', f, x, Tuple(*interval), index, Tuple(*facts)))
    assert got == _text(lambda: _shown(fourier_coefficients(f, x, interval, index, list(facts))))


HALF_RANGE: list[tuple[Expr, tuple[Expr, Expr], str]] = [
    (x, (ZERO, pi), 'sine'), (x, (ZERO, pi), 'cosine'), (x*(pi - x), (ZERO, pi), 'sine'), (sin(x), (ZERO, pi), 'cosine'),
    (x, (Integer(1), Integer(2)), 'sine'), (x, (ZERO, pi), 'tangent'), (x, (ZERO, Integer(-1)), 'sine')]


@pytest.mark.parametrize('i', range(len(HALF_RANGE)), ids=lambda i: str(HALF_RANGE[i]))
def test_half_range_coefficients(i: int) -> None:
    f, interval, kind = HALF_RANGE[i]
    got = _text(lambda: _calculus('half_range_coefficients', f, x, Tuple(*interval), index, Tuple(), Symbol(kind)))
    assert got == _text(lambda: _shown(half_range_coefficients(f, x, interval, kind, index)))


SUMS: list[tuple[Expr, tuple[Expr, Expr], Expr, tuple[Boolean, ...]]] = [
    (SQUARE, (-pi, pi), ZERO, ()), (SQUARE, (-pi, pi), pi/2, ()), (SQUARE, (-pi, pi), 3*pi, ()),
    (x**2 + x, (-pi, pi), 3*pi, ()), (x, (-pi, pi), Integer(7), ()), (STEP, (ZERO, 2*pi), h, (h < 2*pi,)),
    (STEP, (ZERO, 2*pi), h, ()), (sin(x)/x, (Integer(-1), Integer(1)), ZERO, ())]


@pytest.mark.parametrize('i', range(len(SUMS)), ids=lambda i: str(SUMS[i][:3]))
def test_fourier_sum_at(i: int) -> None:
    f, interval, point, facts = SUMS[i]
    got = _text(lambda: _calculus('fourier_sum_at', f, x, Tuple(*interval), point, Tuple(*facts)))
    assert got == _text(lambda: fourier_sum_at(f, x, interval, point, list(facts)))


# ---------------------------------------------------------------------------
# 3. Fourier series

#: the kind, the function, the interval, the query with its argument
SERIES: list[tuple[str, Expr, tuple[Expr, Expr], str, Optional[Expr]]] = [
    ('series', x*sin(x), (-pi, pi), 'truncate', Integer(3)), ('series', x*sin(x), (-pi, pi), 'term', Integer(1)),
    ('series', exp(x), (-pi, pi), 'truncate', Integer(2)),
    ('series', x**3, (Integer(-1), Integer(1)), 'truncate', Integer(1)),
    ('series', x, (-pi, pi), 'node', None), ('series', SQUARE, (-pi, pi), 'sum_at', -pi/2),
    ('series', x, (-pi, pi), 'sum_at', Integer(7)), ('series', sin(x), (-pi, pi), 'sum_at', pi/2),
    ('sine', Integer(1), (ZERO, pi), 'truncate', Integer(2)), ('sine', x, (ZERO, pi), 'function', None),
    ('cosine', x, (ZERO, pi), 'truncate', Integer(2)), ('cosine', sin(x), (ZERO, pi), 'truncate', Integer(3)),
    ('cosine', x, (Integer(1), Integer(2)), 'truncate', Integer(2)),
]


def _python_fourier(kind: str, f: Expr, interval: tuple[Expr, Expr], query: str, argument: Optional[Expr]) -> Basic:
    limits = (x, *interval)
    s: Basic
    if kind == 'series':
        s = fourier_series(f, limits)
    else:
        s = (fourier_sine_series if kind == 'sine' else fourier_cosine_series)(f, limits)
    assert isinstance(s, (FourierSeries, FiniteFourierSeries))
    if query == 'node':
        return s
    if query == 'function':
        return s.function
    assert argument is not None
    if query == 'truncate':
        assert isinstance(argument, Integer)
        found = s.truncate(argument.p)
        assert isinstance(found, Basic)
        return found
    return s.term(argument) if query == 'term' else s.sum_at(argument)


@pytest.mark.parametrize('i', range(len(SERIES)), ids=lambda i: str(SERIES[i]))
def test_fourier_series(i: int) -> None:
    kind, f, interval, query, argument = SERIES[i]
    spec = Tuple(Symbol(kind), f, Tuple(x, *interval), Symbol('True'))
    extra = [] if argument is None else [argument]
    assert _text(lambda: _calculus('fourier_series', spec, Symbol(query), *extra)) == \
        _text(lambda: _python_fourier(kind, f, interval, query, argument))


# ---------------------------------------------------------------------------
# 4. Continued fractions

FRACTIONS: list[list[Expr]] = [
    taylor_coefficients(exp(x), x, 9), taylor_coefficients(tan(x), x, 10), [Integer(1)]*6, [], [Integer(2)],
    [Integer(1), a, b, c], [ZERO, sqrt(2), Integer(1), I]]


@pytest.mark.parametrize('i', range(len(FRACTIONS)))
def test_corresponding_fraction_coefficients(i: int) -> None:
    def python() -> Basic:
        c0, pairs = corresponding_fraction_coefficients(FRACTIONS[i])
        return Tuple(c0, Tuple(*[Tuple(e, Integer(k)) for e, k in pairs]))
    assert _text(lambda: _calculus('corresponding_fraction_coefficients', Tuple(*FRACTIONS[i]))) == _text(python)


NESTED: list[tuple[Expr, int, Expr]] = [
    (exp(x), 4, ZERO), (tan(x), 8, ZERO), (log(1 + x), 4, ZERO), (1/(1 - x), 6, ZERO), (cos(x), 6, ZERO),
    (log(x), 5, Integer(1)), (log(x), 5, ZERO), (exp(x), 0, ZERO)]


@pytest.mark.parametrize('i', range(len(NESTED)), ids=lambda i: str(NESTED[i]))
def test_corresponding_fraction(i: int) -> None:
    f, count, x0 = NESTED[i]
    got = _text(lambda: _calculus('corresponding_fraction', f, x, Integer(count), x0))
    assert got == _text(lambda: corresponding_fraction(f, x, count, x0))


POINTS: list[list[tuple[Expr, Expr]]] = [
    [(ZERO, ZERO), (Integer(1), HALF), (Integer(2), Rational(2, 3))],
    [(Integer(k), Rational(k**2 + 1, k + 3)) for k in range(5)],
    [(Integer(k), Rational(2*k - 1, k**2 + 2)) for k in range(-2, 3)],
    [(Integer(1), Integer(1)), (Integer(2), Integer(2)), (Integer(3), Integer(1))],
    [(Integer(1), Integer(1)), (Integer(1), Integer(2))], [], [(a, b), (c, Integer(1))]]


@pytest.mark.parametrize('i', range(len(POINTS)))
def test_thiele_interpolate(i: int) -> None:
    def python() -> Basic:
        found = thiele_interpolate(POINTS[i], x)
        return NONE if found is None else found
    given = Tuple(*[Tuple(*point) for point in POINTS[i]])
    assert _text(lambda: _calculus('thiele_interpolate', given, x)) == _text(python)


# ---------------------------------------------------------------------------
# 5. Formal power series

#: the function, the point, the order of the truncation
FORMAL: list[tuple[Expr, Union[Expr, int], int]] = [
    # essential singularities
    (exp(-x), oo, 4), (exp(-1/x) + x, 0, 4), (erfc(x), oo, 4), (erfc(x) + 1/x, oo, 4), (exp(1/x), oo, 3),
    (atan(x), oo, 4), (exp(x), -oo, 4),
    # the Bernoulli and Euler numbers
    (tan(x), 0, 12), (sec(x), 0, 12), (tanh(2*x), 0, 12), (sech(x), 0, 12), (log(cos(x)), 0, 12),
    (log(cosh(3*x)), 0, 12), (1/cos(x)**2, 0, 12), (sech(2*x)**2, 0, 12), (x/sin(x), 0, 12), (x*cot(x), 0, 12),
    (x*coth(x), 0, 12), (x/sinh(x), 0, 12), (1/sin(x), 0, 4), (cot(2*x), 0, 4), (1/sinh(2*x)**2, 0, 5),
    (x/(exp(x) - 1), 0, 12), (x/(exp(x) + 1), 0, 12), (tan(x**2)/sqrt(x), 0, 8),
    # Bessel functions, hyper, the incomplete gamma functions
    (besselj(0, x), 0, 10), (besseli(1, 2*x), 0, 10), (besselj(nu, x), 0, 6), (hyper([a, b], [c], x), 0, 5),
    (hyper([1, 1], [2], -x**2), 0, 10), (lowergamma(a, x), 0, 5), (uppergamma(a, x), 0, 5),
    # Lagrange inversion
    (lambertw(x), 0, 10), (lambertw(2*x)**2, 0, 10), (exp(3*lambertw(x)), 0, 10),
    # the gamma family at 1
    (loggamma(1 + x), 0, 8), (digamma(1 + x), 0, 8), (polygamma(1, 1 + x), 0, 8),
    # the holonomic route
    (besselj(0, x)**2, 0, 10), (besselj(0, x)*besseli(0, x), 0, 10), (atan(x)**2, 0, 10),
    # the error functions away from 0, the Bell polynomials, sums
    (erf(1 + x), 0, 6), (erfc(HALF - 2*x), 0, 6), (erfi(x - 1), 0, 6), (3*x*erf(x + 2), 0, 6), (erf(x), a, 5),
    (exp(exp(x) - 1), 0, 8), (exp(2*exp(-3*x**2)), 0, 8), (x*exp(exp(x)/2), 0, 8), (exp(a*(exp(x) - 1)), 0, 6),
    (exp(x) + tan(x), 0, 8), (exp(x) + exp(sin(x)), 0, 4), (E**x*besselk(0, x), 0, 4),
]


@pytest.mark.parametrize('i', range(len(FORMAL)), ids=lambda i: str(FORMAL[i]))
def test_formal_power_series(i: int) -> None:
    f, x0, order = FORMAL[i]
    point = Integer(x0) if isinstance(x0, int) else x0
    spec = Tuple(Symbol('fps'), f, x, point, Integer(1))

    def python() -> Basic:
        s = fps(f, x, point)
        return s.polynomial(order) if isinstance(s, FormalPowerSeries) else Tuple(Symbol('expr'), s)
    assert _text(lambda: _calculus('formal', Symbol('at'), spec, Symbol('polynomial'), Integer(order))) == _text(python)


def test_multiples_of_series_by_a_symbol() -> None:
    # a*s and a - s are series (_op_priority of the Python class): the operations plus and times of the port
    s = fps(exp(x), x)
    assert isinstance(s, FormalPowerSeries)
    spec = Tuple(Symbol('fps'), exp(x), x, ZERO, Integer(1))

    def rust(operation: str, first: Basic, other: Expr) -> Basic:
        given = Tuple(Symbol(operation), first, Tuple(Symbol('expr'), other))
        return _calculus('formal', Symbol('at'), given, Symbol('polynomial'), Integer(4))

    def python(found: Basic) -> Basic:
        assert isinstance(found, FormalPowerSeries)
        return found.polynomial(4)
    assert _text(lambda: rust('times', spec, a)) == _text(lambda: python(a*s))
    negated = Tuple(Symbol('times'), spec, Tuple(Symbol('expr'), Integer(-1)))
    assert _text(lambda: rust('plus', negated, a)) == _text(lambda: python(a - s))
