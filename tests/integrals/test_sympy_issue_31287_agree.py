"""The Rust port against the Python on the findings of sympy/sympy#31287
(bugs of ``sympy.integrals``): the calls of the Python regression tests
(``sympy_extras/integrals/tests/test_sympy_issue_31287.py``), named by
their number there. The Python tests compare the values with numerical
derivatives and quadratures; here the two must give the same expression."""
from __future__ import annotations

import re
from typing import Callable, Sequence

import pytest

from sympy_extras._special_values import undefined_at, with_kernel_values
from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.functions import (ChebyshevT, DiracDelta, Ei, Heaviside, Jacobi, abs_, atan, besselj, cos, cosh,
                                    exp, exp_polar, gamma, hyper, log, meijerg, sin, sqrt)
from sympy_extras.integrals.conditions import lower_parameters_defined
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.deltafunctions import deltaintegrate
from sympy_extras.integrals.heurisch import heurisch_cases
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.manualintegrate import manualintegrate
from sympy_extras.integrals.meijerint import (meijer_antiderivative, meijerint_definite, meijerint_indefinite,
                                              meijerint_inversion, rewrite_single)
from sympy_extras.integrals.risch.rationaltools import ratint
from sympy_extras.integrals.risch.rde import rischDE, weak_normalizer
from sympy_extras.integrals.risch.risch import DifferentialExtension, risch_integrate
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

from ..conftest import load

rc = load("sympy_extras_rs.core")

x, t, s, a, b, n, y = (Symbol(name) for name in 'xtsabny')
R = Rational


def outcome(f: Callable[[], object]) -> str:
    """The value printed, the numbers of the dummies left out."""
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    if r is None or str(r) == 'NONE':
        return 'None'
    if isinstance(r, tuple):
        r = Tuple(*[Tuple(*[Tuple(*u) for u in v]) if isinstance(v, list) else v for v in r])
    return re.sub(r'\b_?([a-zA-Z]+)_?\d+\b', r'\1', str(r))


def agree(python: Callable[[], object], name: str, *args: Basic) -> str:
    """The common outcome of the Python call and of ``logic_call(name,
    args)``."""
    rust = outcome(lambda: rc.logic_call(name, list(args)))
    if rust == 'SKIP':
        pytest.skip('not ported')
    assert rust == outcome(python)
    return rust


def op(name: str) -> Symbol:
    return Symbol(name)


# ---------------------------------------------------------------------------
# manualintegrate

_p, _q = Symbol('p', real=True), Symbol('q', real=True)

MANUAL: list[Expr] = [
    1 / sqrt(3 * sin(x)**2 - 1), sqrt(3 * sin(x)**2 - 1), 1 / sqrt(2 - 3 * sin(x)**2), 1 / sqrt(-1 - 3 * sin(x)**2),
    1 / sqrt(a - b * sin(x)**2),
    1 / sqrt(_p * x**2 + _q), 1 / sqrt(3 * x**2 + _q),
    log(1 / x) / x, log(1 / x)**2 / x, log(1 / x) / x**2,
    ChebyshevT(n, x), Jacobi(n, a, -n - a, x), Jacobi(n, a, b, x),
    x**2 / (a * x**2 + 1), x**3 / (a * x + 1), x * atan(a * x), x * Heaviside(a * x + 1), x**2 / ((a - 1) * x + 1),
    x * Heaviside(2 * x + 1), x**3 / ((a - 1) * (b + 2) * x + 1)]


@pytest.mark.parametrize('k', range(len(MANUAL)))
def test_manualintegrate(k: int) -> None:
    f = MANUAL[k]
    agree(lambda: manualintegrate(f, x), 'manualintegrate', op('integrate'), f, x)


# ---------------------------------------------------------------------------
# Meijer G-functions

_c, _k = Symbol('c', negative=True), Symbol('k', negative=True)
_xn = Symbol('x', negative=True)
_xp = Symbol('x', positive=True)

INDEFINITE: list[tuple[Expr, Symbol]] = [
    (1 / sqrt(x - _c), x), (Ei(-x), x), (Ei(-x / 2) / sqrt(x), x), (x**2 * Ei(-7 * x / 5), x), (Ei(x), x),
    (Ei(a * x), x), (abs_(x + 3)**R(-1, 3), x), (log(abs_(x + 3)), x), (log(abs_(2 * I * x - 3)), x),
    (log(abs_(x - 3)), x), (sqrt(_xn + 1) * (_xn + 2), _xn), (sqrt(_xp + 1), _xp), (exp(_c * x), x)]


@pytest.mark.parametrize('k', range(len(INDEFINITE)))
def test_meijerint_indefinite(k: int) -> None:
    f, v = INDEFINITE[k]
    agree(lambda: meijerint_indefinite(f, v), 'meijerint', op('indefinite'), f, v)


def test_absolute_values_have_no_entry() -> None:
    for f in (abs_(x + 3)**R(-1, 3), log(abs_(x + 3)), log(abs_(2 * I * x - 3))):
        assert agree(lambda: meijerint_indefinite(f, x), 'meijerint', op('indefinite'), f, x) == 'None'


def test_I1_meijer_antiderivative() -> None:
    f = exp(-(x - _c)**2)
    agree(lambda: meijer_antiderivative(f, x), 'meijerint', op('antiderivative'), f, x)


def test_G1_powers_of_a_radical() -> None:
    c = Symbol('c', real=True)
    for f in ((sqrt(x + c**2) - c)**R(1, 3), sqrt(x + 4) - 2):
        agree(lambda: rewrite_single(f, x), 'meijerint', op('rewrite'), f, x, true)


_pp, _qp, _r = Symbol('p', positive=True), Symbol('q', positive=True), Symbol('r', real=True)

DEFINITE: list[tuple[Expr, Expr, Expr]] = [
    (exp(-x**2) * Ei(-x), Integer(0), oo),
    (exp(-s * x) * cosh(x), Integer(0), oo),
    (exp(-2 * I * pi * _k * x) / (x**2 + 1), -oo, oo),
    (exp(_k * x), Integer(0), oo),
    (meijerg([R(1, 2)], [], [], [], x), Integer(0), oo),
    (exp(-1 / x) / sqrt(x), Integer(0), oo),
    (x**_r * exp(-_pp * x) * besselj(n, _qp * x), Integer(0), oo)]


@pytest.mark.parametrize('k', range(len(DEFINITE)))
def test_meijerint_definite(k: int) -> None:
    f, lower, upper = DEFINITE[k]
    agree(lambda: meijerint_definite(f, x, lower, upper), 'meijerint', op('definite'), f, x, lower, upper)


def test_inversion() -> None:
    f = log(1 + 1 / s) / s
    agree(lambda: meijerint_inversion(f, s, t), 'meijerint', op('inversion'), f, s, t)


POLAR: list[Expr] = [2 * exp_polar(I * pi), R(7, 10) * exp_polar(I * pi), 3 * exp_polar(-3 * I * pi),
                     sqrt(2) * exp_polar(I * pi / 2), exp_polar(I * pi), -2 * exp_polar(I * pi), a * exp_polar(I * pi)]


@pytest.mark.parametrize('k', range(len(POLAR)))
def test_logarithm_of_a_polar_number(k: int) -> None:
    assert outcome(lambda: rc.log(POLAR[k])) == outcome(lambda: log(POLAR[k]))


_alpha = Symbol('alpha')

HYPERGEOMETRIC: list[Basic] = [
    hyper([1], [R(1, 2)], x), hyper([1], [n + 1], x) / gamma(n + 1), hyper([1], [n, 2 * n + 3, b], x),
    hyper([1], [_pp + 1], x), hyper([1], [_alpha + 1], x).diff(_alpha).subs(_alpha, 0)]


@pytest.mark.parametrize('k', range(len(HYPERGEOMETRIC)))
def test_G9_lower_parameters(k: int) -> None:
    value = HYPERGEOMETRIC[k]
    assert isinstance(value, Expr)
    agree(lambda: Tuple(*lower_parameters_defined(value)), 'conditions', op('lower_parameters_defined'), value)


# ---------------------------------------------------------------------------
# series of integrals, integrals of deltas

SERIES: list[Integral] = [
    Integral(exp(t), t, x, 1), Integral(cos(t), t, x, 1), Integral(cos(t), t, 1, x), Integral(exp(t) / t, t, x, 1),
    Integral(exp(-t), t, x, oo), Integral(cos(t), t, 1, x + 1), Integral(exp(t), t, x, x**2),
    Integral(exp(t), t, 0, x**2), Integral(1 / t**2, t, x, 1), Integral(exp(-x * t), t, 0, x),
    Integral(sin(x * t), t, 0, 1), Integral(cos(t), t, 0, x), Integral(sin(x), x)]


@pytest.mark.parametrize('order', [3, 4])
@pytest.mark.parametrize('k', range(len(SERIES)))
def test_I7_series_of_an_integral(k: int, order: int) -> None:
    e = SERIES[k]
    agree(lambda: e.series(x, 0, order), 'series', op('series'), e, x, Integer(0), Integer(order), op('+'))
    agree(lambda: e.nseries(x, 0, order), 'series', op('nseries'), e, x, Integer(order))


@pytest.mark.parametrize('k', range(len(SERIES) + 1))
def test_I7_leading_terms(k: int) -> None:
    e = [*SERIES, Integral(sin(t), t, 0, x)][k]
    agree(lambda: e.as_leading_term(x), 'series', op('leading'), e, Tuple(x))


DELTAS: list[Expr] = [
    x * DiracDelta(2 * x - 1, 1), x**2 * DiracDelta(2 - 2 * x, 1), x**3 * DiracDelta(2 - 3 * x, 2),
    x**2 * DiracDelta(x - 1), x**4 * DiracDelta(1 - 2 * x), x**4 * DiracDelta(2 * x + 3, 3), x * DiracDelta(x, 2),
    y * DiracDelta(x, 1), sin(x) * DiracDelta(x, 3), cos(x) * DiracDelta(a * x + b, 2)]


@pytest.mark.parametrize('k', range(len(DELTAS)))
def test_I9_derivatives_of_a_delta(k: int) -> None:
    f = DELTAS[k]
    agree(lambda: deltaintegrate(f, x), 'deltafunctions', op('integrate'), f, x)


# ---------------------------------------------------------------------------
# Risch

def test_R5_restart_of_the_exponential_part() -> None:
    f = x**x * exp(x) * exp(x / 2 + 1)
    for g in (f, f.diff(x), exp(x + x**2 / 2) * exp(x) * exp(x**2)):
        agree(lambda: risch_integrate(g, x), 'risch_integrate', g, x)


def _poly(e: Expr) -> TowerPoly:
    return TowerPoly.from_element_strict(RationalFunction.from_expr(e), x)


def _expressions(polys: Sequence[TowerPoly]) -> Tuple:
    return Tuple(*[p.as_expr() for p in polys])


def test_R6_weak_normalizer() -> None:
    DE = DifferentialExtension.manual([_poly(Integer(1))])
    # f = 1 + 1/(x*(2*x - 1)**2), residue 1 at 0, in two representations; y = 1/x solves Dy + f*y = g
    f = 1 + 1 / (x * (2 * x - 1)**2)
    g_num, g_den = ((1 / x).diff(x) + f / x).together().as_numer_denom()
    ga, gd = g_num.expand(), g_den.expand()

    def normalized(fa: Expr, fd: Expr) -> Tuple:
        q, (numerator, denominator) = weak_normalizer(_poly(fa), _poly(fd), DE)
        return _expressions([q, numerator, denominator])

    def solution(fa: Expr, fd: Expr) -> Tuple:
        return _expressions(rischDE(_poly(fa), _poly(fd), _poly(ga), _poly(gd), DE))

    agree(lambda: normalized(Integer(2), x), 'risch_rational', op('weak_normalizer'), Integer(2), x, x)
    for c in (1, 4):
        fa, fd = ((4 * x**3 - 4 * x**2 + x + 1) / c).expand(), ((4 * x**3 - 4 * x**2 + x) / c).expand()
        agree(lambda: normalized(fa, fd), 'risch_rational', op('weak_normalizer'), fa, fd, x)
        agree(lambda: solution(fa, fd), 'risch_rational', op('rde'), fa, fd, ga, gd, x)


RATIONAL: list[Expr] = [
    1 / ((x - a) * (x - 1) * (x + 2)), 1 / ((x - a) * (x**2 + 1)), 1 / ((x - 2 * a) * (x**2 - 2)),
    (x + 1) / ((x**2 + a) * (x - b)), 1 / (x**2 + a * x + 1)]


@pytest.mark.parametrize('k', range(len(RATIONAL)))
def test_H3_lowest_terms(k: int) -> None:
    f = RATIONAL[k]
    agree(lambda: ratint(f, x), 'ratint', op('ratint'), f, x, op('t'), op('None'))


# ---------------------------------------------------------------------------
# cases of the parameters

KERNELS: list[Expr] = [
    exp(x) * exp(x * sin(a)), sin(x * sin(a)) * cos(x), exp(x) * exp(x * (a + sin(a) - 1)), cos(x * cos(a)),
    1 / (1 + x * sin(a))]


@pytest.mark.parametrize('k', range(len(KERNELS)))
def test_H1_heurisch(k: int) -> None:
    f = KERNELS[k]
    agree(lambda: heurisch_cases(f, x), 'heurisch', op('cases'), f, x)


@pytest.mark.parametrize('k', range(len(KERNELS) + 1))
def test_H1_indefinite(k: int) -> None:
    f = [*KERNELS, exp(x) * exp(x * (a + log(a)))][k]
    agree(lambda: indefinite_integral(f, x), 'indefinite', op('integral'), f, x, true)


@pytest.mark.parametrize('f, upper', [
    (exp(x * sin(a)), Integer(1)), (cos(x * cos(a)), Integer(2)), (exp(-x) * abs_(x + 3)**R(-1, 3), oo),
    (exp(-x) * log(abs_(x + 3)), oo), (x**_r * exp(-_pp * x) * besselj(n, _qp * x), oo)])
def test_definite_integral(f: Expr, upper: Expr) -> None:
    agree(lambda: definite_integral(f, (x, 0, upper)), 'definite', op('integral'), f, x, Integer(0), upper, Tuple(),
          Tuple())


VALUES: list[tuple[Expr, Expr]] = [
    (exp(x * sin(a)) / sin(a), exp(x * sin(a))),
    (exp(x * (a + log(a) + 1)) / (a + log(a) + 1), exp(x * (a + log(a) + 1))),
    (x / (exp(a) + 1), exp(a) * x), (x / exp(a), exp(a) * x), (x / (sin(a) - 2), x * sin(a)), (x / a, x**a)]


@pytest.mark.parametrize('k', range(len(VALUES)))
def test_kernel_values(k: int) -> None:
    value, problem = VALUES[k]
    agree(lambda: with_kernel_values(value, [problem], [a], None, lambda at, assumptions: x, lambda at: True),
          'special_values', op('kernels'), value, Tuple(problem), Tuple(a), x)


@pytest.mark.parametrize('value', [-3, -2, -1, 0, 2])
def test_hypergeometric_pole(value: int) -> None:
    point = Tuple(Tuple(n, Integer(value)))
    for e in (hyper([2], [n + 1], x) / gamma(n + 1), hyper([-1], [n + 1], x), hyper([n, 1], [n + 1, 3], x)):
        agree(lambda: true if undefined_at(e, {n: Integer(value)}) else false, 'special_values', op('undefined'), e,
              point)


@pytest.mark.parametrize('node', [
    Integral(Integral(x * y, x), y), Integral(Integral(x * y, x, 0, y), y, 0, 1),
    Integral(1 + y * Integral(cos(x * y), x), y), Integral(exp(-x) * Integral(t, t, 0, x), x, 0, oo)])
def test_doit_of_nested_integrals(node: Integral) -> None:
    # the integrals of the integrand first (fa68fa8b): the nested node stayed
    assert not agree(node.doit, 'root_sum', op('doit'), node).startswith('Integral(Integral')
