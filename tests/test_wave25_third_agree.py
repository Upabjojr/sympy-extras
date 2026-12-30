"""Integration round 31, area ``third``, in the Rust port against the Python, on
the inputs of the regression tests ``solvers/tests/test_third_order_D3.py``: third
order linear equations through second order ones (symmetric squares and van Hoeij's
ReduceOrder) and generalized hypergeometric equations of order three
(:mod:`sympy_extras.solvers.third_order`), and their use by ``dsolve_linear``."""
from __future__ import annotations

import re
from typing import Optional, Sequence

import pytest

from sympy_extras.core import Function, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.solvers import third_order
from sympy_extras.solvers.linear_ode import LinearOperator, dsolve_linear

from .conftest import load

rc = load("sympy_extras_rs.core")
x, nu = Symbol('x'), Symbol('nu')
y = Function('y')(x)
NONE, YES, NO = Symbol('NONE'), Symbol('yes'), Symbol('no')
ZERO, ONE = Integer(0), Integer(1)
D = LinearOperator([ZERO, ONE], x)
THETA = LinearOperator([ZERO, x], x)


def _norm(value: object) -> str:
    """The printed value without the numbers of the dummies."""
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(value))


def _call(op: str, *args: Basic) -> Basic:
    found = rc.logic_call('ode', [Symbol(op), *args])
    assert isinstance(found, Basic)
    return found


def _coefficients(L: LinearOperator) -> Tuple:
    return Tuple(*L.coefficients)


def _shown(found: Optional[Sequence[Basic]]) -> Basic:
    return NONE if found is None else Tuple(*found)


def _constant(c: Expr) -> LinearOperator:
    return LinearOperator([c], x)


def _hypergeometric_operator(a: Sequence[Expr], b: Sequence[Expr]) -> LinearOperator:
    """``theta (theta + b1 - 1) (theta + b2 - 1) - x prod (theta + a_i)``
    (DLMF 16.8.3)."""
    left = THETA
    for c in b:
        left = left*(THETA + _constant(c - 1))
    right = _constant(x)
    for c in a:
        right = right*(THETA + _constant(c))
    return left - right


def _quadratic_argument() -> LinearOperator:
    """The equation of ``1F2(1/5; 2/3, 3/2; x**2/4)``."""
    t = LinearOperator([ZERO, x/2], x)    # theta_z for z = x**2/4
    return t*(t + _constant(Rational(-1, 3)))*(t + _constant(Rational(1, 2))) \
        - _constant(x**2/4)*(t + _constant(Rational(1, 5)))


def _gauged_legendre(degree: Expr) -> LinearOperator:
    """The square of Legendre's equation mapped by ``(x**2 - 1) D + x``."""
    square = LinearOperator([degree*(degree + 1), -2*x, 1 - x**2], x).symmetric_power(2)
    gauged = third_order.gauge_image(square, LinearOperator([x, x**2 - 1], x))
    assert gauged is not None
    return gauged[0]


AIRY = LinearOperator([-x, ZERO, ONE], x)
BESSEL = LinearOperator([x**2 - nu**2, x, x**2], x)
LEGENDRE = LinearOperator([nu*(nu + 1), -2*x, 1 - x**2], x)
SECOND: list[LinearOperator] = [AIRY, BESSEL, LEGENDRE, LinearOperator([ONE, 1/x, ONE], x)]
VAN_HOEIJ = LinearOperator([12/(x*(x - 1)), -4*(4*x**2 - 2*x + 1)/x**2, -1/(x*(x - 1)), ONE], x)
CLAUSEN = _hypergeometric_operator([Rational(1, 3), Rational(2, 3), Rational(1, 2)], [ONE, ONE])
F32 = _hypergeometric_operator([Rational(1, 2), Rational(1, 3), Rational(1, 4)], [Rational(1, 5), Rational(2, 7)])
F02 = _hypergeometric_operator([], [Rational(1, 3), Rational(3, 4)])
F12 = _hypergeometric_operator([Rational(1, 5)], [Rational(2, 3), Rational(3, 2)])
#: exponents 0, 1/5, 1/2 at 0: no ordering e1 + e3 - 2 e2 in Z
REFUSED = THETA*(THETA - _constant(Rational(1, 5)))*(THETA - _constant(Rational(1, 2))) - _constant(x**2 + x)

THIRD: dict[str, LinearOperator] = {
    'bessel_squared': BESSEL.symmetric_power(2),
    'airy_squared': LinearOperator([Integer(-2), -4*x, ZERO, ONE], x),
    'clausen': CLAUSEN,
    '3F2': F32,
    '0F2': F02,
    '1F2': F12,
    '1F2_quadratic': _quadratic_argument(),
    'x*y': LinearOperator([-x, ZERO, ZERO, ONE], x),
    'exponentials': LinearOperator([Integer(-1), ZERO, ZERO, ONE], x),
    'van_hoeij': VAN_HOEIJ,
    'gauged_legendre': _gauged_legendre(Rational(1, 3)),
    'refused': REFUSED,
}


# ---------------------------------------------------------------------------
# symmetric squares and gauge transformations

@pytest.mark.parametrize('L2', SECOND, ids=str)
def test_symmetric_square_root(L2: LinearOperator) -> None:
    square = L2.symmetric_power(2)
    assert _norm(_call('symmetric_power', _coefficients(L2), x, Integer(2))) == _norm(_coefficients(square))
    expected = third_order.symmetric_square_root(square)
    assert expected == L2.monic()
    assert expected is not None
    assert _norm(_call('symmetric_square_root', _coefficients(square), x)) == _norm(_coefficients(expected))


@pytest.mark.parametrize('name', ['exponentials', 'van_hoeij', '3F2', 'gauged_legendre'])
def test_no_symmetric_square(name: str) -> None:
    assert third_order.symmetric_square_root(THIRD[name]) is None
    assert _call('symmetric_square_root', _coefficients(THIRD[name]), x) == NONE


@pytest.mark.parametrize('L, R', [
    (AIRY, D),
    (LinearOperator([Rational(4, 9), -2*x, 1 - x**2], x).symmetric_power(2), LinearOperator([x, x**2 - 1], x)),
    (BESSEL, LinearOperator([nu, x], x)),
    # a common solution: D - 1 and D**2 - 1 share exp(x)
    (LinearOperator([Integer(-1), ZERO, ONE], x), LinearOperator([Integer(-1), ONE], x)),
    # an R of the order of L: reduced by the division on the expressions
    (AIRY, LinearOperator([ZERO, ZERO, ONE], x)),
], ids=str)
def test_gauge_image(L: LinearOperator, R: LinearOperator) -> None:
    found = third_order.gauge_image(L, R)
    expected = NONE if found is None else Tuple(_coefficients(found[0]), _coefficients(found[1]))
    assert _norm(_call('gauge_image', _coefficients(L), x, _coefficients(R))) == _norm(expected)


# ---------------------------------------------------------------------------
# conics over Q(x)

_S = (2*nu + 1)**2*(x**2 - 1)

CONICS: list[tuple[Expr, Expr]] = [
    (Integer(-12), 48*(x - 1)**2/x**2),     # van Hoeij's example: constants only, cone_point
    (-x, x - 1),                            # linear factors, parities differ
    (-(x**2 + 1), ONE),                     # X**2 + Z**2 = (x**2 + 1) Y**2
    (x**2 - 2, -x**3 + 5),                  # residues modulo x**2 - 2 and x**3 - 5
    (ONE, ONE),                             # X**2 + Y**2 + Z**2: needs sqrt(-1)
    (ZERO, x),
    (x, ZERO),
    # a parameter: the inverse of a constant modulo a factor with it
    ((1 - _S)/(x**2 - 1)**2, x**2/((x**2 - 1)**4*(_S - 1))),
    # no point over Q(x): -x is not a square modulo x**2 + 1
    (x, -x**2 - 1),
]


@pytest.mark.parametrize('c, d', CONICS, ids=str)
def test_conic_point(c: Expr, d: Expr) -> None:
    assert _norm(_call('conic_point', c, d, x)) == _norm(_shown(third_order.conic_point(c, d, x)))


# ---------------------------------------------------------------------------
# the reduction and the solutions

@pytest.mark.parametrize('name', list(THIRD))
def test_exponents_allow_square(name: str) -> None:
    L = THIRD[name].monic()
    expected = third_order._exponents_allow_square(L)
    assert _call('exponents_allow_square', _coefficients(L), x) == (YES if expected else NO)


@pytest.mark.parametrize('name', list(THIRD))
def test_reduce_to_second_order(name: str) -> None:
    L = THIRD[name]
    found = third_order.reduce_to_second_order(list(L.coefficients), x)
    expected = NONE if found is None else Tuple(_coefficients(found.second_order), _coefficients(found.inverse_gauge),
                                                found.rho)
    assert _norm(_call('reduce_to_second_order', _coefficients(L), x)) == _norm(expected)


@pytest.mark.parametrize('name', list(THIRD))
def test_hypergeometric_third_order(name: str) -> None:
    L = THIRD[name]
    expected = third_order.hypergeometric_third_order(list(L.coefficients), x)
    if name in ('3F2', '0F2', '1F2', '1F2_quadratic', 'x*y', 'clausen'):
        assert expected is not None and all(s.has(Hyper) for s in expected)
    assert _norm(_call('hypergeometric_third_order', _coefficients(L), x)) == _norm(_shown(expected))


@pytest.mark.parametrize('name', list(THIRD))
def test_third_order_solutions(name: str) -> None:
    L = THIRD[name]
    expected = third_order.third_order_solutions(list(L.coefficients), x)
    assert (expected is None) == (name == 'refused')
    assert _norm(_call('third_order_solutions', _coefficients(L), x)) == _norm(_shown(expected))


def test_other_orders_and_coefficients() -> None:
    from sympy_extras.functions import exp
    for coefficients in ([ONE, x], [exp(x), ZERO, ZERO, ONE], [ONE, ONE, ONE, ZERO]):
        assert third_order.third_order_solutions(coefficients, x) is None
        assert _call('third_order_solutions', Tuple(*coefficients), x) == NONE


@pytest.mark.parametrize('name', ['bessel_squared', 'airy_squared', '3F2', 'x*y', 'van_hoeij'])
def test_dsolve_linear(name: str) -> None:
    """The hook of ``linear_ode._solve_operator``: irreducible equations which
    had no solutions."""
    L = THIRD[name].primitive()
    equation: Expr = ZERO
    for i, c in enumerate(L.coefficients):
        equation = equation + (c*y.diff(x, i) if i else c*y)
    expected = dsolve_linear(equation, y, special_values=False)
    assert len(expected) == 3
    assert _norm(_call('dsolve_linear', equation, y, YES, YES, NO)) == _norm(_shown(expected))
