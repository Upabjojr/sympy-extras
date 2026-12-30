"""The Risch algorithm over radicals (integration round 29, tasks A1 to A3) in
the Rust port against the Python, on the inputs of the regression tests
``integrals/risch/tests/test_round29_A1.py`` to ``test_round29_A3.py`` and of the
changed cases of ``test_risch_*.py``: the radicals over a tower
(``radical_tower.py``), the primitive monomials (``algebraic_primitive.py``) and
the exponentials and tangents (``algebraic_exponential.py``) over an algebraic
function field, and the changed cases of ``algebraic.py`` and ``arcs.py``."""
from __future__ import annotations

import re
from typing import Callable, Optional, Sequence

import pytest

from sympy_extras.core import E, Expr, I, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import diff
from sympy_extras.functions import (acos, acosh, acot, acsch, asec, asech, asin, asinh, atan, atanh, cos, cosh, exp,
                                    log, sin, sinh, tan)
from sympy_extras.integrals.risch.algebraic import integrate_algebraic
from sympy_extras.integrals.risch.algebraic_exponential import (Stage, integrate_algebraic_exponential,
                                                                solve_rde_on_curve)
from sympy_extras.integrals.risch.algebraic_primitive import (_degree, integrate_primitive_over_curve,
                                                              limited_integrate_on_curve, third_kind_part)
from sympy_extras.integrals.risch.arcs import integrate_by_conic
from sympy_extras.integrals.risch.radical_tower import integrate_radical_tower
from sympy_extras.integrals.risch.risch import risch_integrate
from sympy_extras.polys.functionfields import function_field
from sympy_extras.polys.puiseux import RATIONALS

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
NONE = Symbol('NONE')

Integral = Optional[tuple[Expr, Expr]]


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        # (a ValueError with this message in the Rust)
        if type(error).__name__ == 'NonElementaryIntegralException' or str(error).startswith('NonElementaryIntegral'):
            return 'NonElementary'
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+)(_[a-z]+)?_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _form(name: str, *args: Basic) -> Callable[[], Basic]:
    return lambda: rc.logic_call('risch_forms', [Symbol(name), *args])


def _pair(found: Integral) -> Basic:
    return NONE if found is None else Tuple(*found)


def _id(value: object) -> str:
    return str(value)


# ---------------------------------------------------------------------------
# radicals over a transcendental tower

T: Expr = exp(x)
L: Expr = log(x)
S: Expr = sqrt(x + T + 1)
Q1: Expr = sqrt(exp(2*x) + 3*x*T + T)
Q2: Expr = sqrt(exp(2*x) + T + x)
Q3: Expr = sqrt(L**2 + L + x)
HALF: Expr = Rational(1, 2)

RADICAL_TOWERS: list[Expr] = [
    # the part without logarithms
    (1 + T)/sqrt(x + T), (1 + T)/(x + T)**Rational(3, 2), diff(x*sqrt(x + T), x), diff(exp(-x)*sqrt(x + T), x),
    diff(T*(x + T)**Rational(2, 3), x), diff((x + exp(2*x))**Rational(5, 2), x), diff(sqrt(x*T), x),
    diff(L*sqrt(x + L), x), diff(L/sqrt(x + L), x), diff(sqrt(T + L), x), diff(x*sqrt(atan(x) + x), x),
    diff(sqrt(tan(x) + x), x), diff(sqrt(sin(x) + x), x), diff(sqrt(sinh(x) + x), x),
    # several components
    (1 + T)/sqrt(x + T) + T/(x + T)**Rational(1, 3), T + (1 + T)*sqrt(x + T),
    # S-units
    (1 + x)/(x*sqrt(1 + x*T)), (1 + x)/(x*sqrt(1 - x*T)), sqrt(T - 2), sqrt(3*T - 2)/T, x*T/sqrt(T - 1),
    # residues at the normal places
    (1 + T)/((x + T)*S), (1 + 1/x)/((x + L)*sqrt(x + L + 1)), (1 + 1/x)/((x + L)*sqrt(x + L - 1)),
    3*(1 + T)/((x + T)*S) - 2*(1 + T)/((x + T + 3)*S), (x + T)*(1 + T)/(((x + T)**2 - 1)*S),
    (1 + T)/S + (1 + T)/((x + T)*S), diff(atan(Q1/T), x), diff(atan(Q1/T) + 2*x/Q1, x),
    1/((x + T)*S), S + (1 + T)/((x + T)*S),
    # completed squares
    diff(log(Q2 + T + HALF), x), diff(T*Q2 + log(Q2 + T + HALF), x), diff(log(Q3 + L + HALF), x), Q2, sqrt(L**2 + x),
    # two free orbits
    sqrt(exp(2*x) + 1), 1/sqrt(exp(2*x) + 1), sqrt(exp(2*x) - 1), T*sqrt(exp(2*x) + 1),
    diff(log(sqrt(exp(2*x) + x*T + 1) - 1) + log(sqrt(exp(2*x) + x*T + 1) - T - x/2), x), sqrt(tan(x)),
    # not elementary
    sqrt(x + T), 1/sqrt(x + T), T/sqrt(x + T), sqrt(x*T), T*(x + T)**Rational(1, 3), sqrt(x + L), sqrt(T + L),
    sqrt(atan(x) + x), sqrt(tan(x) + x), sqrt(sin(x) + x), x*T/sqrt(1 + x*T), T/sqrt(1 + x*T), sqrt(1 + x*T),
    sqrt(x + exp(2*x)), sqrt(x)*sqrt(T + 1), sqrt(x + T) + (1 + T)/sqrt(x + T),
    # radicands rational in one generator, also integrated by algebraic.py
    x*sqrt(T + 1), sqrt(T + 1), 1/sqrt(T + 1), x/sqrt(T + 1), T*sqrt(T + 1), x*T*sqrt(T + 1), x*sqrt(T - 1),
    exp(2*x)/sqrt(T + 1), sqrt(L), sqrt(L)/x, L*sqrt(L), x*sqrt(L), sqrt(L + 1), 1/sqrt(L), 1/(x*sqrt(L + 1)),
    x**2*sqrt(L), sqrt(atan(x)), T*(T + 1)**Rational(1, 3), x*(T + 1)**Rational(1, 3), (L + 2)**Rational(1, 3)/x,
    (L + 2)**Rational(1, 3), sqrt(T + 1)/x, exp(-x)*sqrt(T + 1), x*sqrt(T), sqrt(2*T + 3), sqrt(T + 1)*L, sqrt(1 - L),
    (T + 1)**Rational(3, 2), x/(T + 1)**Rational(3, 2),
    # the logarithms of a cube root (decided since round 30), and refused ones
    (1 + T)/((x + T)*(x + T + 1)**Rational(1, 3)), sqrt(x + T)*sqrt(x + L), exp(sqrt(x + T)), sqrt(x + T)*exp(x**2),
    sqrt(x)*sqrt(T + 1)*sqrt(x + L), sqrt(x**2 + 1),
]

#: the stand-in of an odd arc-tangent
STAND_INS: list[Expr] = [
    x*(1 + tan(x)**2)/sqrt(-tan(x)), diff(-x*tan(x)**2/sqrt(-tan(x)) + atan(sqrt(-tan(x))), x), tan(atan(x)/2),
]


@pytest.mark.parametrize('f', RADICAL_TOWERS, ids=_id)
def test_radical_tower(f: Expr) -> None:
    options = [Symbol('log'), NONE, Symbol('piecewise')]
    _agree(_form('radical_tower', f, x, *options), lambda: _pair(integrate_radical_tower(f, x)))


@pytest.mark.parametrize('f', RADICAL_TOWERS + STAND_INS, ids=_id)
def test_changes_of_variable(f: Expr) -> None:
    _agree(_form('algebraic', f, x), lambda: _pair(integrate_algebraic(f, x)))


# ---------------------------------------------------------------------------
# primitive monomials over an algebraic function field

Y: Expr = sqrt(x**3 + 1)

ARCS: list[Expr] = [
    asin(x**2), x*asin(x**2), x*acos(x**2), x**3*asinh(x**2), x*asec(x**2), x*acsch(x**2), x*asin(x**2)**2,
    asin(x**2)**2, asin(x)*asinh(x), asin(x)*asin(2*x), diff(asin(x)*asinh(x), x),
    diff(x*asin(x)*asinh(x) + asin(x), x), log(x)*asin(x**2), sqrt(x)*asin(x), acosh(x)/sqrt(x - 1),
    sqrt(x - 1)*acosh(x), x*sqrt(x + 1)*acosh(x), sqrt(x)*asech(x), sqrt(x)*asin(x)**2,
    sqrt(x**2 - 1)*acosh(x), x*acosh(x)/sqrt(x**2 - 1), acosh(x)/sqrt(4*x**2 - 4), x*acosh(x)**2/sqrt(x**2 - 1),
    x*sqrt(x**4 - 1)*acosh(x**2), sqrt(x**2 - 1)*acosh(x)/x,
    (sqrt(x**2 - 1) + sqrt(x - 1)*sqrt(x + 1))*acosh(x)/x, pi*x*asin(x**2),
    # dependent functions (refused), a field of degree 8 (decided since round 30)
    asin(x**2)*acos(x**2), sqrt(x)*acosh(x**2),
]

PRIMITIVES: list[Expr] = [
    log(x)/Y, log(x)*Y, x*log(x)/Y, atan(x)/Y, log(x)/(x*Y), x**2*log(x)**3/Y, diff(log(x)*Y, x),
    diff(log(x)**2*Y, x), diff(atan(x)*Y, x), x**2*log(x)/Y, log(x)*(1/x + 3*x**2/(2*Y)), log(1 + Y),
    x**2*acot(Y)/Y, sqrt(x)*atanh(x**2), I*log(x)/Y, sqrt(2)*diff(log(x)*Y, x),
    # refused, but for the last one, with the constant 2**(1/3) (decided since round 30)
    1/(log(x)*Y), log(log(x))/Y, exp(x)*log(x)/Y, a*log(x)/Y, Y,
    log(x)*((x**2 - 1)**Rational(1, 3)*(2*x**2 - 2)**Rational(1, 3) + 1),
]


@pytest.mark.parametrize('f', ARCS + PRIMITIVES, ids=_id)
def test_primitive_over_curve(f: Expr) -> None:
    _agree(_form('primitive_over_curve', f, x), lambda: _pair(integrate_primitive_over_curve(f, x)))


@pytest.mark.parametrize('f', ARCS + [x*asin(x), exp(asinh(x)), atan(x)], ids=_id)
def test_by_conic(f: Expr) -> None:
    _agree(_form('by_conic', f, x), lambda: _pair(integrate_by_conic(f, x)))


@pytest.mark.parametrize('g', [
    Integer(0), 1/x + 3*x**2/(2*Y), diff(x/Y, x) + 1/Y, x**2 + 1/x**2 + 1/(x + 1), x**2/sqrt(1 - x**4),
    sqrt(x**3 + a), exp(x)/Y, exp(x)], ids=_id)
def test_third_kind_part(g: Expr) -> None:
    _agree(_form('third_kind_part', g, x), lambda: _pair(third_kind_part(g, x)))


ETA1: Expr = 1/sqrt(1 - x**2)
ETA2: Expr = 1/sqrt(1 + x**2)


@pytest.mark.parametrize('g, etas', [
    (2/x + 3*x**2/(2*Y), [1/x]), (diff(x*sqrt(1 - x**2)*sqrt(1 + x**2), x) + 3*ETA1 - ETA2/2, [ETA1, ETA2]),
    (1/Y, [1/x]), (x**2/sqrt(1 - x**4), [ETA1]), (1/Y, []), (3*x**2/(2*Y), []), (1/x, [x**2/sqrt(1 - x**4)])], ids=_id)
def test_limited_integration(g: Expr, etas: Sequence[Expr]) -> None:
    def python() -> Basic:
        found = limited_integrate_on_curve(g, etas, x)
        return NONE if found is None else Tuple(found[0], Tuple(*found[1]))
    _agree(_form('limited_integrate', g, Tuple(*etas), x), python)


@pytest.mark.parametrize('exprs', [
    [x], [x*(x**2 - 1)**Rational(1, 3)], [(x**2 - 1)**Rational(1, 3)*(2*x**2 - 2)**Rational(1, 3)],
    [(2*x**3 + 2)**Rational(1, 3)], [(2*x**3 + 6*x**2 + 6*x + 2)**Rational(1, 3)],
    [sqrt(x)*asin(x), 1/sqrt(1 - x**2)], [sqrt(x)/(sqrt(x**2 - 1)*sqrt(x**2 + 1))], [sqrt(sqrt(x) + 1)]], ids=_id)
def test_degree_of_the_field_of_the_radicals(exprs: Sequence[Expr]) -> None:
    def python() -> Basic:
        found = _degree(exprs, x)
        return NONE if found is None else Integer(found)
    _agree(_form('radical_degree', Tuple(*exprs), x), python)


# ---------------------------------------------------------------------------
# exponentials and tangents over an algebraic function field

ELLIPTIC: Expr = y**2 - x**3 - 1


@pytest.mark.parametrize('curve, v, b', [
    (ELLIPTIC, y, y/(x - 1)**2), (ELLIPTIC, y, 1/y), (ELLIPTIC, y, x**4 + 1/y**3),
    (ELLIPTIC, y + 1/(x - 2), x/y**3 + x**4), (ELLIPTIC, y/x**2, x/y**3 + x**4 + y/x**5),
    (y**3 - x**2 - 1, y**2 + 1/x, x/(x - 1)**2 + y**2/x**3), (y**4 - x**3 + x, y + x, y**3/(x**2 + 1)**2 + 7)],
    ids=_id)
def test_differential_equation_with_a_solution(curve: Expr, v: Expr, b: Expr) -> None:
    field = function_field(curve, x, y, RATIONALS)
    V, B = field.element(v), field.element(b)
    right = (B.derivative() + V.derivative()*B).as_expr()
    assert field.element(rc.logic_call('risch_forms', [Symbol('curve_rde'), curve, x, y, v, right])) == B


@pytest.mark.parametrize('curve, v, right', [
    (ELLIPTIC, y, x), (ELLIPTIC, x, 1/y), (y**2 - x, x, y), (y**2 - x, y, Integer(1)), (y**2 - x, y, Integer(0))],
    ids=_id)
def test_differential_equation(curve: Expr, v: Expr, right: Expr) -> None:
    def python() -> Basic:
        field = function_field(curve, x, y, RATIONALS)
        basis = field.normal_basis()
        found = solve_rde_on_curve(field, basis, field.pole_orders_at_infinity(basis), field.element(v).derivative(),
                                   field.element(right))
        return NONE if found is None else found.as_expr()
    _agree(_form('curve_rde', curve, x, y, v, right), python)


W: Expr = tan(Y)
CUBE: Expr = (x**2 + 1)**Rational(1, 3)
FOURTH: Expr = (x**3 + x + 1)**Rational(1, 4)

EXPONENTIALS: list[Expr] = [
    exp(sqrt(x**2 + 1))*x/sqrt(x**2 + 1), exp(sqrt(x**2 + 1)), exp(x**Rational(1, 3) + sqrt(x)), x*exp(Y),
    exp(sqrt(x))/Y, exp(x)/Y,
    # genus one
    3*x**2*exp(Y)/(2*Y), x**2*Y*exp(Y), x**2*exp(Y), x**2*exp(2*Y)/Y, x**2*exp(-Y)*(x**3 + 2),
    diff(exp(Y)*(x/Y + x**4), x), diff(exp(Y/x**2)*(x/Y**3 + x**4 + Y/x**5), x), diff(exp(Y + 1/(x - 2))*x/Y, x),
    diff(exp(CUBE)*x*CUBE, x), diff(exp(x + FOURTH)/FOURTH, x),
    # several radicals, nested ones
    diff(exp(sqrt(x) + sqrt(x + 1))/(sqrt(x) + sqrt(x + 1)), x), diff(exp(x*sqrt(x + 1))*sqrt(x)*Y, x),
    diff(exp(sqrt(sqrt(x) + 1))*x, x), exp(sqrt(x) + sqrt(x + 1)),
    # the components
    x**2 + x*exp(Y), x**2*exp(Y) + x/Y, x**2*exp(Y) + 3*x**2*exp(-2*Y)/Y, x**2*exp(Y + 1) + x**2*Y*exp(Y),
    E*x/Y + x**2 + x**2*exp(Y), E*x/Y + x/Y + x**2*exp(Y),
    # sines, cosines, sinh and cosh
    x**2*sin(Y), x**2*cos(Y)/Y, x**2*sin(Y)**2/Y, x**2*exp(Y)*sin(Y), diff(x*cos(x*Y), x), sin(Y), x*cos(Y),
    x**2*exp(I*Y), x**2*sinh(Y), x**2*cosh(Y)*sinh(Y), x*sinh(Y),
    # tangents
    x**2*tan(Y)/Y, x**2*tan(Y)**2/Y, diff(tan(Y)**3 + x*tan(Y), x), tan(Y), tan(sqrt(x)), x**2*tan(Y)**2/Y + tan(Y),
    x**2/(Y*(1 + W**2)), x**2*W/(Y*(1 + W**2)), diff(x/(1 + W**2), x), diff(Y*W/(1 + W**2)**2, x),
    diff((x*W + Y)/(1 + W**2)**3, x) + x**2*W/Y, x**2*W**3/(Y*(1 + W**2)), 1/(1 + W**2), W/(1 + W**2),
    diff(W**3 + x/(1 + W**2), x) + W,
    # exponentials of atanh
    exp(atanh(x)), x*exp(atanh(x**2)), exp(atanh(x))/(1 + x), exp(-atanh(x)), exp(atanh(x)/2),
    # proved not elementary since round 30 (refused before)
    exp(a*Y), log(x)*exp(Y), 1/tan(Y), 1/(tan(Y) + 1), exp(x)*tan(Y),
    # not handled
    1/(exp(Y) + 1), x*exp(x),
]


@pytest.mark.parametrize('f', EXPONENTIALS, ids=_id)
def test_algebraic_exponential(f: Expr) -> None:
    _agree(_form('algebraic_exponential', f, x, Symbol('any')), lambda: _pair(integrate_algebraic_exponential(f, x)))


@pytest.mark.parametrize('f', [x*exp(Y), exp(sqrt(x) + sqrt(x + 1)), exp(atanh(x)), tan(Y)], ids=_id)
@pytest.mark.parametrize('stage', ['first', 'last'])
def test_stages(f: Expr, stage: Stage) -> None:
    _agree(_form('algebraic_exponential', f, x, Symbol(stage)),
           lambda: _pair(integrate_algebraic_exponential(f, x, stage)))


# ---------------------------------------------------------------------------
# the whole algorithm

@pytest.mark.parametrize('f', RADICAL_TOWERS + STAND_INS + ARCS + PRIMITIVES + EXPONENTIALS, ids=_id)
def test_risch_integrate(f: Expr) -> None:
    _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))
