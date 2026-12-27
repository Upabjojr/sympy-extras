"""The fixes of the open bugs in the indefinite integration in the Rust port,
against the Python on the inputs of its regression tests
(``integrals/tests/test_open_bugs_a.py``, ``test_open_bugs_f.py``,
``test_sympy_recent_b.py``, ``test_manualintegrate.py``,
``test_meijerint_native.py``, ``test_trager.py``,
``test_sympy_issue_31287.py``, ``simplify/tests/test_hyperexpand.py``). The
Python tests check the values numerically at real, negative and complex
points; here the two must give the same expression."""
from __future__ import annotations

import re
from typing import Callable, Optional

import pytest

from sympy_extras.core import Derivative, Expr, Function, I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import Subs
from sympy_extras.core.logic import true
from sympy_extras.functions import (Chi, Ci, Ei, cos, cot, erf, exp, hyper, log, meijerg, sin, tan)
from sympy_extras.integrals.antiderivative import discontinuities
from sympy_extras.integrals.indefinite import indefinite_integral, is_antiderivative, verified_antiderivative
from sympy_extras.integrals.manualintegrate import manualintegrate
from sympy_extras.integrals.meijerint import _off_the_circles, meijerint_indefinite
from sympy_extras.integrals.trager import trager_antiderivative
from sympy_extras.integrals.trigonometric import symbolic_sin_cos_antiderivative
from sympy_extras.simplify.hyperexpand import hyperexpand

from ..conftest import load

rc = load("sympy_extras_rs.core")

x, t, a, b, c, d, k, A = (Symbol(name) for name in 'x t a b c d k A'.split())
xp, xr = Symbol('x', positive=True), Symbol('x', real=True)
n, m = Symbol('n', integer=True), Symbol('m', integer=True)
f_, g_ = Function('f'), Function('g')
R = Rational


def outcome(f: Callable[[], object]) -> str:
    """The value printed, the numbers of the dummies left out."""
    try:
        r = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    if r is None or str(r) == 'NONE':
        return 'None'
    if isinstance(r, bool):
        return str(r)
    if isinstance(r, (list, tuple)):
        r = Tuple(*r)
    return re.sub(r'\b_?([a-zA-Z]+(?:_(?:manual|indefinite))?)_?\d+\b', r'\1', str(r))


def agree(python: Callable[[], object], name: str, *args: Basic) -> str:
    """The common outcome of the Python call and of ``logic_call(name,
    args)``."""
    rust = outcome(lambda: rc.logic_call(name, list(args)))
    assert rust == outcome(python)
    return rust


def op(name: str) -> Symbol:
    return Symbol(name)


# ---------------------------------------------------------------------------
# manualintegrate

MANUAL: list[Expr] = [
    # Chebyshev's third case (sympy/sympy#30441)
    x*(a + b*x**3)**R(1, 3), (a + b*x**2)**R(-3, 2), 1/(x**2*(a + b*x**2)**R(3, 2)), (a + b*x**4)**R(-1, 4),
    sqrt(x)*(a + b*x)**R(-5, 2), x**2*(a + b*x**4)**R(-7, 4), x*(1 + x**3)**R(1, 3), x*(2 + 3*x**3)**R(1, 3),
    x**-2*(1 + x**4)**R(-3, 4),
    # roots of a linear fraction (sympy/sympy#30438), powers of a quadratic
    sqrt((x + 1)/(x - 1)), sqrt((a*x + b)/(c*x + d)), ((x + 2)/(x + 3))**R(1, 3)/(x + 2), 1/(x**2 - a)**2,
    1/(x**2 + x + 1)**3, 1/(a + b*x + c*x**2)**2,
    # values of the parameters at which a substitution or a partial fraction fails
    1/(1 + exp(k*x)), x*exp(a*x**2), A*x/(a*x**2 + b*x + c), 1/(a + b*x**2), 1/(x**2*(x**2 - a)),
    # the inner functions of a radicand (sympy/sympy#31029)
    1/(x*sqrt(1 - log(x)**2)), sqrt(16*x**2 - 9)/x]


@pytest.mark.parametrize('i', range(len(MANUAL)))
def test_manualintegrate(i: int) -> None:
    f = MANUAL[i]
    agree(lambda: manualintegrate(f, x), 'manualintegrate', op('integrate'), f, x)


# ---------------------------------------------------------------------------
# Meijer G-functions

MEIJER: list[tuple[Expr, Symbol]] = [
    (erf(x**3), x), (erf(xp**3), xp), (erf(xr**3), xr), (1/sqrt((x - I)**2 - 1), x), (x**R(1, 4)*log(x), x),
    (log(x)/x**2, x), (x*log(x), x), (sqrt(x)*log(x)**2, x), (Ci(x), x), (Chi(x), x), ((b + t)**(-a), t),
    ((Symbol('b', positive=True) + t)**(-Symbol('a', positive=True)), t),
    ((Symbol('s', real=True)/sqrt(xr**2 + Symbol('s', real=True)**2))**3, xr),
    (Ei(-x), x), (x**2*Ei(-7*x/5), x), (Ei(-x/2)/sqrt(x), x), (Ei(-xr/2)/sqrt(xr), xr)]


@pytest.mark.parametrize('i', range(len(MEIJER)))
def test_meijerint_indefinite(i: int) -> None:
    f, v = MEIJER[i]
    agree(lambda: meijerint_indefinite(f, v), 'meijerint', op('indefinite'), f, v)


def test_meijerint_continues_what_was_wrong_for_a_complex_variable() -> None:
    # refused before the round 27, now rewritten on the branches of the integrand
    for f in (erf(x**3), 1/sqrt((x - I)**2 - 1), Ei(-x/2)/sqrt(x)):
        assert str(rc.logic_call('meijerint', [op('indefinite'), f, x])) != 'NONE'
        agree(lambda: meijerint_indefinite(f, x), 'meijerint', op('indefinite'), f, x)


def test_check_points_off_the_unit_circle() -> None:
    G = meijerg([], [1, 1, 2], [0, 0, 1], [], x)
    entire = meijerg([], [], [0], [], x)
    for e, point in ((G, I), (G, 1 + I), (G, Integer(-1)), (entire, I)):
        agree(lambda: _off_the_circles(e, x, point, {}), 'meijerint', op('off_the_circles'), e, x, point)
    assert rc.logic_call('meijerint', [op('off_the_circles'), G, x, I]) == 9*I/8


# ---------------------------------------------------------------------------
# powers of sines and cosines with symbolic integer exponents (sympy/sympy#29836)

SYMBOLIC: list[Expr] = [
    sin(x)**n*cos(x)**m, sin(x)**n, cos(x)**m, 3*sin(2*x + 1)**n*cos(2*x + 1)**m, sin(x)**n*cos(x)**2,
    sin(x)**3*cos(x)**m, sin(x)**2*cos(x)**2, sin(x)**n*cos(2*x)**m, sin(x**2)**n]


@pytest.mark.parametrize('i', range(len(SYMBOLIC)))
def test_symbolic_sin_cos(i: int) -> None:
    f = SYMBOLIC[i]
    agree(lambda: symbolic_sin_cos_antiderivative(f, x), 'trigonometric', f, x, op('symbolic'))


# ---------------------------------------------------------------------------
# the methods of the indefinite integral

_xi = Symbol('xi')
_shifted: Expr = Subs(Derivative(f_(_xi), _xi), _xi, 2*x - a)

METHOD: list[tuple[Expr, Symbol, Optional[str]]] = [
    # derivatives of undefined functions (sympy/sympy#6407)
    (Derivative(f_(x), x), x, 'derivatives'), (a*Derivative(f_(x), (x, 3)) + x, x, 'derivatives'),
    (_shifted, x, 'derivatives'), (Derivative(f_(x), x)*g_(x), x, None),
    # a hypergeometric function of a monomial (sympy/sympy#5741)
    (hyper([1, 1], [2, 2, R(3, 2)], -x**2*pi**4/4)*x, x, 'hypergeometric'),
    (hyper([a], [b], c*x), x, 'hypergeometric'), (hyper([a], [b], x**3)/sqrt(x), x, 'hypergeometric'),
    # square roots of 1 + sin and 1 - cos (sympy/sympy#5677)
    (sqrt(2 + 2*sin(x)), x, 'half angle'), (sqrt(1 - cos(3*x + 1)), x, 'half angle'),
    (a*sqrt(1 + cos(x)), x, 'half angle'),
    # fractional powers of the tangent (sympy/sympy#7051)
    (sqrt(tan(x)), x, 'tangent power'), (cot(2*x + 1)**R(-1, 2), x, 'tangent power'),
    # an exponential times sines and cosines (sympy/sympy#4232)
    (exp(x)*cos(a + b*x)*sin(c + d*x), x, 'exponential sinusoid'),
    (exp(a*x + 1)*sin(b*x)**2, x, 'exponential sinusoid'), (exp(x)*sin(2*x), x, None)]


@pytest.mark.parametrize('i', range(len(METHOD)))
def test_methods(i: int) -> None:
    f, v, method = METHOD[i]

    def python() -> object:
        found = verified_antiderivative(f, v)
        return None if found is None else (found[0], Symbol(found[1].replace(' ', '_')))

    text = agree(python, 'indefinite', op('verified'), f, v)
    if method is not None:
        assert text.endswith(', %s)' % method.replace(' ', '_'))


INTEGRALS: list[tuple[Expr, Symbol]] = [
    # the case a = 0 right for a complex x (sympy/sympy#30236)
    (1/(x*sqrt(x**2 - a**2)), x),
    # sqrt(exp(x)) is exp(x/2) on a strip only (sympy/sympy#30495)
    (1/(x*sqrt(exp(x))), x), (1/(xr*sqrt(exp(xr))), xr), (sqrt(exp(x)), x),
    (sin(x)**n*cos(x)**m, x), (exp(a*x)*cos(b*x), x)]


@pytest.mark.parametrize('i', range(len(INTEGRALS)))
def test_indefinite_integral(i: int) -> None:
    f, v = INTEGRALS[i]
    agree(lambda: indefinite_integral(f, v), 'indefinite', op('integral'), f, v, true)


def test_exponential_integral_is_refused_off_the_strip() -> None:
    f = 1/(x*sqrt(exp(x)))
    assert agree(lambda: is_antiderivative(Ei(-x/2), f, x), 'indefinite', op('check'), Ei(-x/2), f, x) == 'False'


# ---------------------------------------------------------------------------
# Trager's algorithm, the jumps, the hypergeometric series with a pole

def test_perfect_square_radicands() -> None:
    cases: list[Expr] = [1/(x*sqrt(x**2)), sqrt(x**2), sqrt(x**2 + 2*x + 1)/(x + 3),
                         (b**2/(4*c) + b*x + c*x**2)**R(-3, 2)]
    for f in cases:
        text = agree(lambda: trager_antiderivative(f, x), 'trager', op('antiderivative'), f, x)
        assert 'sign' not in text


def test_crossings_of_a_cut() -> None:
    cases: list[tuple[Expr, Symbol, Expr, Expr]] = [
        (exp(I*x)**I, x, Integer(0), 4*pi), (log(exp(I*xr)), xr, Integer(0), 4*pi), (log(x + I), x, -oo, oo),
        (log(-1 + I*x), x, Integer(-1), Integer(1)), (log(1 + I*x), x, Integer(-1), Integer(1)),
        (sqrt(-1 + I*xp), xp, Integer(0), Integer(1))]
    for F, v, lower, upper in cases:
        agree(lambda: discontinuities(F, v, lower, upper), 'antiderivative', op('discontinuities'), F, v, lower,
              upper)


def test_hyperexpand_series_with_a_pole() -> None:
    # sympy/sympy#30708
    undefined: list[tuple[list[int], list[int]]] = [([-2], [-1]), ([1], [-1]), ([-3], [-1]), ([-2, 1], [-1, 3])]
    for ap, bq in undefined + [([-1], [-1]), ([-1], [-2]), ([-2], [-2])]:
        e = hyper(ap, bq, x)
        text = agree(lambda: hyperexpand(e), 'hyperexpand', e, op('False'), op('default'), op('NONE'))
        assert text.startswith('hyper(') is ((ap, bq) in undefined)
