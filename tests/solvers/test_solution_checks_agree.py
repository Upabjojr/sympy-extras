"""The Rust ports of the checks of solutions of differential equations,
:func:`sympy_extras.solvers._special_values.proved_identically_zero`,
``contiguous_bessel``, ``_solves`` and ``_vanishes_numerically``, and of
``sympy_extras.solvers.abel._defines_solution`` with its parts, against
the Python ones on the calls of
``sympy_extras/solvers/tests/test_solution_checks.py`` (the op
``solution_checks`` of ``logic_call``)."""
from __future__ import annotations

from typing import Callable, Optional, Union

import pytest

from sympy_extras.core import Function, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import false, true
from sympy_extras.core.numbers import Float
from sympy_extras.functions import atan, cos, erf, exp, log, sin
from sympy_extras.functions.special.bessel import besselj
from sympy_extras.solvers import _special_values as sv
from sympy_extras.solvers import abel
from ..conftest import load

rc = load("sympy_extras_rs.core")

x, a, C1, C2 = Symbol('x'), Symbol('a'), Symbol('C1'), Symbol('C2')
y = Function('y')(x)
Y = Symbol('Y', real=True)

Shown = Union[Basic, str]


def _shown(value: Union[bool, None, Expr]) -> Basic:
    if value is None:
        return Symbol('NONE')
    if isinstance(value, bool):
        return true if value else false
    return value


def _outcome(f: Callable[[], Basic]) -> Shown:
    try:
        return f()
    except NotImplementedError as e:
        if 'not ported' in str(e):
            pytest.skip(str(e)[:100])
        return 'ERR NotImplementedError'
    except (TypeError, ValueError) as e:
        return 'ERR %s' % type(e).__name__


def _rust(op: str, *args: Basic) -> Shown:
    return _outcome(lambda: rc.logic_call('solution_checks', [Symbol(op), *args]))


def _python(f: Callable[[], Union[bool, None, Expr]]) -> Shown:
    return _outcome(lambda: _shown(f()))


_W = 1/Y - x**2
_Z = 2*_W**Rational(3, 2)/3
_BESSEL_F = x - (-C1*(_W*(besselj(Rational(-4, 3), _Z)/2 - besselj(Rational(2, 3), _Z)/2)
                      + besselj(Rational(-1, 3), _Z)/(2*sqrt(_W)))
                 - _W*(besselj(Rational(-2, 3), _Z)/2 - besselj(Rational(4, 3), _Z)/2)
                 - besselj(Rational(1, 3), _Z)/(2*sqrt(_W)))/(C1*sqrt(_W)*besselj(Rational(-1, 3), _Z)
                                                              + sqrt(_W)*besselj(Rational(1, 3), _Z))
_ERF_RELATION = x - (C1 + sqrt(2)*sqrt(pi)*erf(sqrt(2)*(1/y - 1/x)/2)/2)*exp((1/y - 1/x)**2/2)
_ERF_RHS = -Y**3/x + Y**2/x**2
_WRONG = x - (C1 + erf((1/y - 1/x)/2))*exp((1/y - 1/x)**2/2)
_SEPARABLE = (-C1 - x - log((y + 1)**2 + y + 2)/6 + log(-y)/3
              - sqrt(3)*atan(2*sqrt(3)*(y + 1)/3 + sqrt(3)/3)/3)
_ERF_COEFFICIENTS = (-1/x, 1/x**2, Integer(0), Integer(0))

PROVED: list[Expr] = [
    (x**2 - 1)/(x - 1) - x - 1,
    sin(x)**2 + cos(x)**2 - 1,
    exp(a*x)*exp(-a*x) - 1,
    sqrt(x)**2 - x,
    sin(2*x) - 2*sin(x)*cos(x),
    erf(x).diff(x) - 2*exp(-x**2)/sqrt(pi),
    besselj(0, x) + besselj(2, x) - 2*besselj(1, x)/x,
    exp(x) - 1 - x,
    sin(x)**2 + cos(x)**2 - 1 + x/10**30,
    log(x**2) - 2*log(x),
    sqrt(x**2) - x,
]


@pytest.mark.parametrize('case', range(len(PROVED)))
def test_proved_identically_zero(case: int) -> None:
    e = PROVED[case]
    assert _rust('proved_identically_zero', e) == _python(lambda: sv.proved_identically_zero(e))


nu = Symbol('nu')
BESSEL: list[Expr] = [
    besselj(nu + 2, x) - besselj(nu, x),
    x**2*besselj(nu, x).diff(x, 2) + x*besselj(nu, x).diff(x) + (x**2 - nu**2)*besselj(nu, x),
    besselj(0, x) + besselj(2, x) - 2*besselj(1, x)/x,
]


@pytest.mark.parametrize('case', range(len(BESSEL)))
def test_contiguous_bessel(case: int) -> None:
    e = BESSEL[case]
    assert _rust('contiguous_bessel', e) == _python(lambda: sv.contiguous_bessel(e))


NUMERICAL: list[Expr] = [
    sin(x)**2 + cos(x)**2 - 1 + x/10**30,
    sin(x)**2 + cos(x)**2 - 1 + C1/10**35,
    sin(x)**2 + cos(x)**2 - 1,
    C1*(besselj(0, x) + besselj(2, x) - 2*besselj(1, x)/x),
    (exp(x) - 1 - x)/10**45,
    (sin(x)**2 + cos(x)**2 - 1)/(x - Rational(7, 5)),
]


@pytest.mark.parametrize('case', range(len(NUMERICAL)))
def test_vanishes_numerically(case: int) -> None:
    e = NUMERICAL[case]
    assert _rust('vanishes_numerically', e, x) == _python(lambda: sv._vanishes_numerically(e, x))


def test_zero_at_samples() -> None:
    e = sin(x)**2 + cos(x)**2 - 1 + x/10**30
    assert _rust('zero_at_samples', e, x) == _python(lambda: sv._zero_at_samples(e, x))


SOLVES: list[tuple[Expr, Expr]] = [
    (y.diff(x) - y, C1*exp(x)),
    (y.diff(x, 2) + y - sin(x), C1*sin(x) + C2*cos(x) - x*cos(x)/2),
    (y.diff(x) + y**2, C1/(C1*x + 1)),
    (x**2*y.diff(x, 2) - 3*x*y.diff(x) + 4*y, C1*x**2 + C2*x**2*log(x)),
    (y.diff(x) - y, C1*exp(2*x)),
    (y.diff(x) - y, C1*exp(x) + Rational(1, 10**30)),
    (y.diff(x, 2) + y, C1*sin(x) + C2*cos(x) + x/10**28),
]


@pytest.mark.parametrize('case', range(len(SOLVES)))
def test_solves(case: int) -> None:
    equation, solution = SOLVES[case]
    assert _rust('solves', equation, y, solution) == _python(lambda: sv._solves(equation, y, solution))


# (op, args, python call)
ABEL: list[tuple[str, tuple[Basic, ...], Callable[[], Union[bool, None, Expr]]]] = [
    ('defines_exactly', (_ERF_RELATION.subs(y, Y), _ERF_RHS, x, Y, C1),
     lambda: abel._defines_exactly(_ERF_RELATION.subs(y, Y), _ERF_RHS, x, Y, C1)),
    ('defines_solution', (_ERF_RELATION, Tuple(*_ERF_COEFFICIENTS), x, y, C1),
     lambda: abel._defines_solution(_ERF_RELATION, _ERF_COEFFICIENTS, x, y, C1)),
    ('defines_exactly', (_SEPARABLE.subs(y, Y), Y**3 + 3*Y**2 + 3*Y, x, Y, C1),
     lambda: abel._defines_exactly(_SEPARABLE.subs(y, Y), Y**3 + 3*Y**2 + 3*Y, x, Y, C1)),
    ('defines_exactly', (_WRONG.subs(y, Y), _ERF_RHS, x, Y, C1),
     lambda: abel._defines_exactly(_WRONG.subs(y, Y), _ERF_RHS, x, Y, C1)),
    ('defines_numerically', (_WRONG.subs(y, Y), _ERF_RHS, x, Y, C1),
     lambda: abel._defines_numerically(_WRONG.subs(y, Y), _ERF_RHS, x, Y, C1)),
    ('defines_solution', (_WRONG, Tuple(*_ERF_COEFFICIENTS), x, y, C1),
     lambda: abel._defines_solution(_WRONG, _ERF_COEFFICIENTS, x, y, C1)),
    ('defines_solution', (C1 - log(x), Tuple(Integer(1), Integer(0), Integer(0), Integer(0)), x, y, C1),
     lambda: abel._defines_solution(C1 - log(x), (Integer(1), Integer(0), Integer(0), Integer(0)), x, y, C1)),
    ('defines_exactly', (C1 - log(x) + Y - Y, Y**3, x, Y, C1),
     lambda: abel._defines_exactly(C1 - log(x) + Y - Y, Y**3, x, Y, C1)),
    ('defines_numerically', (-1/Y - x - C1, Y**2, x, Y, C1),
     lambda: abel._defines_numerically(-1/Y - x - C1, Y**2, x, Y, C1)),
    ('defines_numerically', (-1/Y - x*(1 + Rational(1, 10**20)) - C1, Y**2, x, Y, C1),
     lambda: abel._defines_numerically(-1/Y - x*(1 + Rational(1, 10**20)) - C1, Y**2, x, Y, C1)),
    ('defines_numerically', (Y**2 + x**2 + C1**2 + 1, Y**2, x, Y, C1),
     lambda: abel._defines_numerically(Y**2 + x**2 + C1**2 + 1, Y**2, x, Y, C1)),
    ('defines_solution', (y**2 + x**2 + C1**2 + 1, Tuple(Integer(0), Integer(1), Integer(0), Integer(0)), x, y, C1),
     lambda: abel._defines_solution(y**2 + x**2 + C1**2 + 1, (Integer(0), Integer(1), Integer(0), Integer(0)),
                                    x, y, C1)),
    ('isolated_constant', (_BESSEL_F, Y, C1), lambda: abel._isolated_constant(_BESSEL_F, Y, C1)),
    ('defines_exactly', (_BESSEL_F, -Y**3 - 2*x*Y**2, x, Y, C1),
     lambda: abel._defines_exactly(_BESSEL_F, -Y**3 - 2*x*Y**2, x, Y, C1)),
    ('isolated_constant', (-C1 + 2*x + Y**(-2), Y, C1), lambda: abel._isolated_constant(-C1 + 2*x + Y**(-2), Y, C1)),
    ('defines_numerically', (-C1 + 2*x + Y**(-2), Y**3, x, Y, C1),
     lambda: abel._defines_numerically(-C1 + 2*x + Y**(-2), Y**3, x, Y, C1)),
    ('defines_numerically', (-C1 + 2*x + Y**(-2), Y**3 + Y/10**20, x, Y, C1),
     lambda: abel._defines_numerically(-C1 + 2*x + Y**(-2), Y**3 + Y/10**20, x, Y, C1)),
    ('isolated_constant', (Y**2 + x**2 + C1**2 + 1, Y, C1),
     lambda: abel._isolated_constant(Y**2 + x**2 + C1**2 + 1, Y, C1)),
    ('isolated_constant', (C1 - log(x), Y, C1), lambda: abel._isolated_constant(C1 - log(x), Y, C1)),
    ('level_curves_agree', (sqrt(-1 - x**2 - Y**2), Y**2, x, Y),
     lambda: abel._level_curves_agree(sqrt(-1 - x**2 - Y**2), Y**2, x, Y)),
]


def _bessel_g() -> Optional[Expr]:
    return abel._isolated_constant(_BESSEL_F, Y, C1)


def _bessel_residual() -> Expr:
    G = _bessel_g()
    assert G is not None
    return G.diff(x) + G.diff(Y)*(-Y**3 - 2*x*Y**2)


@pytest.mark.parametrize('case', range(len(ABEL)))
def test_abel_checks(case: int) -> None:
    op, args, call = ABEL[case]
    assert _rust(op, *args) == _python(call)


def test_radical_as_variable() -> None:
    residual = _bessel_residual()
    found = _rust('radical_as_variable', residual, Y)
    expected = _python(lambda: abel._radical_as_variable(residual, Y))
    # (the dummy s of each side: compared with its names erased)
    assert str(found).replace('_s', 's') == str(expected).replace('_s', 's')


def test_level_curves_of_another_equation() -> None:
    G = _bessel_g()
    assert G is not None
    assert _rust('level_curves_agree', G, -Y**3 - 3*x*Y**2, x, Y) \
        == _python(lambda: abel._level_curves_agree(G, -Y**3 - 3*x*Y**2, x, Y))


AGREE: list[tuple[Expr, Expr]] = [
    (sin(x)**2 + cos(x)**2 + Y, 1 + Y),
    (sin(x) + Y, sin(x) + Y*(1 + Rational(1, 10**25))),
    (sqrt(-x), sqrt(-x)),
    (1/(x - Rational(7, 3)), Y),
]


@pytest.mark.parametrize('case', range(len(AGREE)))
def test_agree_at(case: int) -> None:
    left, right = AGREE[case]
    values: dict[Symbol, Expr] = {x: Rational(7, 3), Y: Float('1.25', 60)}
    # (the bridge takes no Float: 1.25 as the exact rational it is)
    point = Tuple(Tuple(x, Rational(7, 3)), Tuple(Y, Rational(5, 4)))
    assert _rust('agree_at', left, right, point) == _python(lambda: abel._agree_at(left, right, values))
