"""Wave 31, the Risch algorithm in the gaps round: the inputs of the regression
tests ``integrals/risch/tests/test_gaps_EP.py`` (several error functions, the
cancellation descents which keep a basis), ``test_gaps_IC.py`` (the real forms of
the logarithmic part by the real parts of the roots), ``test_gaps_RT.py``
(radicals over a transcendental tower), of the changed cases of ``test_prde.py``
and of the fixes in ``integrals/antiderivative.py`` and ``integrals/brackets.py``
of ``integrals/tests/test_known_bugs_39.py``, in the Rust port against the
Python. Those tests check the Python answers."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.function import diff
from sympy_extras.core.logic import false, true
from sympy_extras.functions import (airyai, airybi, besselj, besselk, cos, erf, exp, fresnelc, fresnels, log, sin,
                                    sqrt, tan)
from sympy_extras.integrals.antiderivative import _finite_part, finite_part_integral
from sympy_extras.integrals.brackets import _order_at_infinity
from sympy_extras.integrals.risch.error_functions import erf_integral
from sympy_extras.integrals.risch.polymatrix import FieldMatrix
from sympy_extras.integrals.risch.prde import param_rischDE, prde_cancel_liouvillian, prde_cancel_tan
from sympy_extras.integrals.risch.radical_tower import integrate_radical_tower
from sympy_extras.integrals.risch.rationaltools import log_to_real, ratint, real_parts_form
from sympy_extras.integrals.risch.risch import DifferentialExtension
from sympy_extras.integrals.risch.tower import TowerPoly
from sympy_extras.polys.polytools import cancel

from .conftest import load

rc = load("sympy_extras_rs.core")
R = Rational
x, t, a, c = Symbol('x'), Symbol('t'), Symbol('a'), Symbol('c')
e = Symbol('e', positive=True)
NONE: Final[Symbol] = Symbol('NONE')
E: Final[Expr] = exp(x)
L: Final[Expr] = log(x)
B: Final[Expr] = x*E + 1

Parametric = Callable[[TowerPoly, list[TowerPoly], int, DifferentialExtension], tuple[list[TowerPoly], FieldMatrix]]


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
    return re.sub(r'\b_?([a-zA-Z]+)(_[a-z]+)?_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _call(name: str, op: str, *args: Basic) -> Callable[[], Basic]:
    return lambda: rc.logic_call(name, [Symbol(op), *args])


def _pair(found: Optional[tuple[Expr, Expr]]) -> Basic:
    return NONE if found is None else Tuple(*found)


def _or_none(found: Optional[Expr]) -> Basic:
    return NONE if found is None else found


def _or_empty(found: Optional[Expr]) -> Basic:
    return Tuple() if found is None else found


# ---------------------------------------------------------------------------
# the parametric equations (test_gaps_EP.py, test_prde.py)

def _extension(D: Expr) -> DifferentialExtension:
    return DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(D, t)])


def _tower(D: Expr) -> Tuple:
    return Tuple(Tuple(x, t), Tuple(Integer(1), D), Tuple(), Tuple(), Tuple())


def _matrix(m: FieldMatrix) -> Tuple:
    rows, cols = m.shape
    return Tuple(Integer(rows), Integer(cols), Tuple(*[v.as_expr() for v in m.flat()]))


ONE: Final[Expr] = Integer(1)

#: the operation, the function, the derivation of ``t``, ``b``, the right hand sides and the degree
DESCENTS: Final[list[tuple[str, Parametric, Expr, Expr, list[Expr], int]]] = [
    ('prde_cancel_liouvillian', prde_cancel_liouvillian, t, ONE, [t**4, x*t**2, ONE], 4),
    ('prde_cancel_liouvillian', prde_cancel_liouvillian, t, Integer(0), [t/x], 1),
    ('prde_cancel_liouvillian', prde_cancel_liouvillian, 1/x, -1/(x - 1), [1 - x, ONE], 1),
    ('prde_cancel_liouvillian', prde_cancel_liouvillian, -t, Integer(0), [ONE], 0),
    # the coefficients above the bound: constraints on the constants
    ('prde_cancel_liouvillian', prde_cancel_liouvillian, t, ONE, [t**2, t, t**2 + x], 1),
    ('prde_cancel_liouvillian', prde_cancel_liouvillian, 1/x, ONE, [t**3, x*t + 1], 3),
    ('prde_cancel_tan', prde_cancel_tan, t**2 + 1, ONE, [x*t**6 + 1, t**5, x], 6),
    ('prde_cancel_tan', prde_cancel_tan, t**2 + 1, x, [t, ONE], 2),
    ('prde_cancel_tan', prde_cancel_tan, t**2 + 1, Integer(0), [t**3, x*t], 3),
]


@pytest.mark.parametrize('name, function, D, b, q, n', DESCENTS, ids=str)
def test_cancellation_descents(name: str, function: Parametric, D: Expr, b: Expr, q: Sequence[Expr], n: int) -> None:
    def python() -> Basic:
        h, m = function(TowerPoly.from_expr(b, t), [TowerPoly.from_expr(v, t) for v in q], n, _extension(D))
        return Tuple(Tuple(*[v.as_expr() for v in h]), _matrix(m))
    _agree(_call('risch_tower', name, _tower(D), b, Tuple(*q), Integer(n)), python)


def test_homogeneous_solution_of_the_parametric_equation() -> None:
    # the changed case of test_param_rischDE: Dy - (t + 1)/(t + x)*y == c1*(t + x) + c2*0
    fa, fd = -t - 1, t + x
    G = [(t + x, ONE), (Integer(0), ONE)]

    def python() -> Basic:
        P = TowerPoly.from_expr
        h, m = param_rischDE(P(fa, t), P(fd, t), [(P(p, t), P(q, t)) for p, q in G], _extension(t))
        return Tuple(Tuple(*[Tuple(p.as_expr(), q.as_expr()) for p, q in h]), _matrix(m))
    _agree(_call('risch_tower', 'param_risch_de', _tower(t), fa, fd, Tuple(*[Tuple(*g) for g in G])), python)


ERROR_FUNCTIONS: Final[list[Expr]] = [
    erf(x)*erf(2*x)*erf(3*x), diff(x*erf(x)*erf(2*x)*erf(3*x), x),
    diff(x**2*exp(-x**2)*erf(x)*erf(2*x)*erf(3*x), x), diff(erf(2*x)*erf(3*x)*erf(x + 1)*exp(-9*x**2), x),
    fresnelc(x)*fresnelc(2*x), fresnels(x)**3]


@pytest.mark.parametrize('f', ERROR_FUNCTIONS, ids=str)
def test_several_error_functions(f: Expr) -> None:
    def python() -> Basic:
        found = erf_integral(f, x)
        verdict: Basic = NONE if found.verdict is None else true if found.verdict else false
        return Tuple(_or_none(found.antiderivative), verdict)

    def rust() -> Basic:
        found = rc.logic_call('risch_forms', [Symbol('erf_integral'), f, x])
        return Tuple(*found.args[:2])
    _agree(rust, python)


# ---------------------------------------------------------------------------
# real logarithmic parts (test_gaps_IC.py)

u: Final[Expr] = x - 1/x

RATIONAL: Final[list[Expr]] = [
    (-x**4 - 2*x**2)/(x**8 - 8*x**6 - x**5 + 25*x**4 + 2*x**3 - 32*x**2 + 16),
    cancel((1 + 1/x**2)/(u**4 + u + 1)), cancel((1 + 1/x**2)/(u**5 - u + 1)),
    cancel((2*x + 1)/((x**2 + x)**4 + (x**2 + x) + 1)),
    # linear arguments: the RootSum stays
    1/(x**5 - x + 1)]


@pytest.mark.parametrize('f', RATIONAL, ids=str)
def test_real_logarithmic_parts(f: Expr) -> None:
    _agree(_call('ratint', 'ratint', f, x, t, Symbol('None')), lambda: ratint(f, x))


QUARTIC: Final[Expr] = 229*t**4 + 18*t**2 + 8*t + 1

FORMS: Final[list[tuple[Expr, Expr]]] = [
    (x**2 + t, t**2 + 1), (x**2 + t, (t - 1)*(t**2 + 1)), (x**2 + t*c, t**2 + 1), (x**2 + x*(t**3 - t) - 2, QUARTIC),
    (x**2 + x*(-2061*t**3/64 + 687*t**2/64 - 391*t/64 - R(27, 64)) - 2, QUARTIC),
    # two pairs with one real part, a polynomial of degree one, an irrational coefficient
    (x**2 + t, (t**2 + 1)*(t**2 + 4)), (x**2 + t, t - 1), (x**2 + sqrt(2)*t, t**2 + 1)]


@pytest.mark.parametrize('h, q', FORMS, ids=str)
def test_real_parts_form(h: Expr, q: Expr) -> None:
    _agree(_call('ratint', 'real_parts_form', h, q, x, t), lambda: _or_empty(real_parts_form(h, q, x, t)))
    for flag in (False, True):
        _agree(_call('ratint', 'log_to_real', h, q, x, t, true if flag else false),
               lambda: _or_empty(log_to_real(h, q, x, t, complex_only=flag)))


# ---------------------------------------------------------------------------
# radicals over a transcendental tower (test_gaps_RT.py)

P4: Final[Expr] = E**4 + 2*E**3 + (x - 4)*E**2 + 2*E + 1
Q4: Final[Expr] = L**4 + 2*L**3 + (x - 4)*L**2 + 2*L + 1
R4: Final[Expr] = E**4 + x*E**2 + 1

TOWERS: Final[list[Expr]] = [
    # roots of any index
    *[diff(log(B**R(1, n) - 1), x) for n in (5, 7, 8, 9, 12)], *[diff(B, x)*B**R(1, n)/(n*B*(B - 1)) for n in (5, 8)],
    diff(log(B**R(1, 10) + 1), x), diff(log(B**R(2, 5) - 1), x), diff(log(B**R(1, 5) + 2), x),
    diff(log((x*E + 32)**R(1, 5) - 2), x), diff(log((1 - x*E)**R(1, 5) - 1), x),
    diff(log(B**R(1, 5) - 1) + x*B**R(3, 5), x),
    # other towers and residues
    diff(log((x*L + 1)**R(1, 5) - 1), x), diff(log((x*tan(x) + 1)**R(1, 5) - 1), x), diff(log(B**R(1, 5) - x), x),
    diff(log((x + L)**R(1, 5) - x), x), diff(log((a*x*E + 1)**R(1, 5) - 1), x),
    # one residue at several places
    diff(log((x*L + 2)**R(2, 5) - 1), x), diff(log((x*E + 3)**R(2, 5) + 1), x), diff(log((x*E + 3)**R(2, 3) + 1), x),
    # nonelementary
    B**R(1, 5), B**R(1, 7), E*B**R(1, 5), 1/(x*B**R(1, 5)),
    # the units of a pencil
    diff(log(sqrt(P4) - (E**2 + E + 1)), x), diff(log(sqrt(Q4) - (L**2 + L + 1)), x),
    diff(log(sqrt(R4) - E**2 - 1) + 3*log(sqrt(R4) - E**2 + 1), x),
    exp(2*x)/sqrt(exp(4*x) + x*E + 1), L/(x*sqrt(L**4 + x*L + 1)), 1/sqrt(tan(x)**4 + x*tan(x) + 1),
    (exp(3*x) + x*E + 1)**R(1, 3), E/(exp(5*x) + x*E**2 + 1)**R(1, 5), (E**2 + 1)/sqrt(E**4 + x*E**2 + 1),
    E**2/sqrt(E**4 + a*E**2 + x*E + 1),
    # refused: degree two in x
    E**2/sqrt(E**4 + x**2*E + 1)]


@pytest.mark.parametrize('f', TOWERS, ids=str)
def test_radical_tower(f: Expr) -> None:
    _agree(_call('risch_forms', 'radical_tower', f, x, Symbol('log'), NONE, Symbol('piecewise')),
           lambda: _pair(integrate_radical_tower(f, x)))


# ---------------------------------------------------------------------------
# finite parts and orders (integrals/tests/test_known_bugs_39.py)

JUMPS: Final[list[Expr]] = [
    airybi(1/e) - airybi(-1/e), cos(1/e), 1/e + besselj(1, 1/e) + 3, 1/e**2 + 2*log(e) - 5, sin(e)/e + log(e)**2]


@pytest.mark.parametrize('jump', JUMPS, ids=str)
def test_finite_part(jump: Expr) -> None:
    _agree(_call('antiderivative', 'finite_part', jump, e), lambda: _or_none(_finite_part(jump, e)))


def test_finite_part_of_an_oscillation_without_a_limit() -> None:
    f = to_expr(-cos(1/x)/x**2)
    assert finite_part_integral(f, x, Integer(-1), Integer(1)) is None
    assert rc.logic_call('antiderivative', [Symbol('fp'), f, x, Integer(-1), Integer(1)]) == NONE


@pytest.mark.parametrize('f, order', [(besselk(0, e), oo), (airyai(e), oo), (besselj(0, e), R(3, 2))], ids=str)
def test_order_at_infinity(f: Expr, order: Expr) -> None:
    assert _order_at_infinity(f, e) == order
    assert rc.logic_call('antiderivative', [Symbol('order_at_infinity'), f, e]) == order
