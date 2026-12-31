"""The known bugs of batch 37 in the Rust port against the Python, on the
inputs of its regression tests (``integrals/tests/test_known_bugs_37.py``)
and more: the antiderivatives of ``bessely`` and ``besselk`` in Struve
functions, Legendre's normal forms with a modulus in a parameter, and the
odd rational integrands over a symmetric range."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.relational import gt, lt
from sympy_extras.functions import besseli, besselj, besselk, bessely, cos, exp, log, sin
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.cylinderfunctions import cylinder_antiderivative
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.elliptic import sine_substitution
from sympy_extras.integrals.indefinite import indefinite_integral, verified_antiderivative
from sympy_extras.integrals.oddintegrands import odd_rational_integral

from .conftest import load

rc = load("sympy_extras_rs.core")
x, t, n = Symbol('x'), Symbol('t'), Symbol('n')
a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
r, s = Symbol('r', real=True), Symbol('s', positive=True)
NONE = Symbol('NONE')
Z, ONE = Integer(0), Integer(1)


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
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _value(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


def _or_none(found: Optional[Expr]) -> Basic:
    return NONE if found is None else found


# ---------------------------------------------------------------------------
# 1. Bessel Y and K antiderivatives

CYLINDER: Final[list[Expr]] = [f(k, x) for f in (bessely, besselk) for k in range(-5, 6)] + [
    3*bessely(2, 2*x + 1) - a*besselk(3, x/3),
    besselk(1, a*x), 3*bessely(0, x + 1), bessely(0, a*x + b)*sin(c), bessely(12, x), besselk(-11, -x),
    bessely(41, x), bessely(-41, x), bessely(Rational(1, 3), x), bessely(n, x), bessely(0, x**2), bessely(0, x) + x,
    x*bessely(0, x), bessely(0, x)**2, bessely(0, x)*besselk(0, x), besselj(0, x), besseli(1, x), bessely(0, sin(x)),
    bessely(0, I*x), bessely(1, (a + 1)*x - x*a),
]


@pytest.mark.parametrize('case', range(len(CYLINDER)))
def test_cylinder_antiderivatives(case: int) -> None:
    f = CYLINDER[case]
    assert _text(lambda: _call('indefinite', Symbol('cylinder'), f, x)) == \
        _text(lambda: _or_none(cylinder_antiderivative(f, x)))


INDEFINITE: Final[list[Expr]] = [bessely(0, x), besselk(0, x), besselk(2, x), bessely(3, x), bessely(-1, 2*x),
                                 5*besselk(0, x/2) - bessely(1, x), besselj(0, x)]


@pytest.mark.parametrize('case', range(len(INDEFINITE)))
def test_indefinite_integrals(case: int) -> None:
    f = INDEFINITE[case]
    assert _text(lambda: _call('indefinite', Symbol('integral'), f, x, Symbol('True'), Tuple())) == \
        _text(lambda: indefinite_integral(f, x))

    def expected() -> Basic:
        found = verified_antiderivative(f, x)
        return NONE if found is None else Tuple(found[0], Symbol(found[1].replace(' ', '_')))
    assert _text(lambda: _call('indefinite', Symbol('verified'), f, x)) == _text(expected)


# ---------------------------------------------------------------------------
# 2. Legendre's normal forms with a modulus in a parameter

_ONE = sqrt(1 - x**2)
_MOD = sqrt(1 - t**2*x**2)

SINE: Final[list[tuple[Expr, Expr, Expr, list[Boolean]]]] = [
    (_MOD/_ONE, Z, ONE, []),
    (1/(_MOD*_ONE), Z, ONE, []),
    (1/sqrt((1 - t**2*x**2)*(1 - x**2)), Z, ONE, []),
    (1/sqrt((1 - x**2)*(1 - t*x**2)), Z, ONE, []),
    (sqrt((1 - x**2)*(1 - t*x**2)), Z, ONE, []),
    (x**2/(_MOD*_ONE), Z, ONE, []),
    (x**4*_MOD/_ONE, Z, ONE, []),
    (1/((1 - x**2/2)*_MOD*_ONE), Z, ONE, []),
    (1/((1 - n*x**2)*_MOD*_ONE), Z, ONE, []),
    (1/((1 - n*x**2)*_MOD*_ONE), Z, ONE, [lt(n, 1)]),
    (sqrt(1 - t*x**2)/_ONE, Z, ONE, []),
    (sqrt(1 - t*x**2)/_ONE, Z, Rational(1, 2), []),
    (sqrt(1 - t*x**2)/_ONE, Z, b, [gt(b, 0), lt(b, 1)]),
    (sqrt(1 - t*x**2)/_ONE, Z, b, []),
    (sqrt(1 - t*x**2)/_ONE, Z, Integer(2), []),
    (sqrt(1 - t*x**2)/_ONE, Rational(1, 2), ONE, []),
    (a*sqrt(1 - t*x**2)*(1 - x**2)**Rational(3, 2), Z, ONE, []),
    (sqrt(1 - t*x**2)*(1 - x**2)**Rational(-3, 2), Z, ONE, []),
    (sqrt(s - t*x**2)/_ONE, Z, ONE, []),
    (sqrt(r - t*x**2)/_ONE, Z, ONE, []),
    (sqrt(2 - 2*x**2)*sqrt(1 - t*x**2), Z, ONE, []),
    (sqrt(1 - t*x**2), Z, ONE, []),
    (sqrt(1 - t*x**2)*exp(x)/_ONE, Z, ONE, []),
    (sqrt(1 - t*x**2)/((1 - x**2)*_ONE), Z, ONE, []),
    (x*sqrt(1 - t*x**2)/_ONE, Z, ONE, []),
    (sqrt(1 - t*sin(x)**2)/_ONE, Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(SINE)))
def test_sine_substitution(case: int) -> None:
    f, lower, upper, facts = SINE[case]
    assert _text(lambda: _call('elliptic', Symbol('sine'), f, x, lower, upper, Tuple(*facts))) == \
        _text(lambda: _value(sine_substitution(f, x, lower, upper, facts)))


# ---------------------------------------------------------------------------
# 3. Odd integrands over a symmetric range

_HOLPY = -2*x*sin(a)/((x**2 - 2*x*sin(a) + 1)*(x**2 + 2*x*sin(a) + 1))

ODD: Final[list[tuple[Expr, Expr, Expr, list[Boolean]]]] = [
    (_HOLPY, -oo, oo, []),
    (_HOLPY.xreplace({a: r}), -oo, oo, []),
    (_HOLPY, -oo, oo, [gt(a, 0), lt(a, 1)]),
    (x/(x**2 + 1), -oo, oo, []),
    (1/(x*(x**2 + 1)), -oo, oo, []),
    (x**3/(x**6 + x**2 + 1), -oo, oo, []),
    (x/(x**4 + 1), -oo, oo, []),
    (x/(x**4 - 1), -oo, oo, []),
    (x/(x**4 + b), -oo, oo, []),
    (x/(x**4 + b), -oo, oo, [gt(b, 0)]),
    (x/(x**4 + b), -oo, oo, [lt(b, 0)]),
    (x/(x**4 + r), -oo, oo, []),
    (x/(x**4 + s), -oo, oo, []),
    (x/(r*x**4 + 1), -oo, oo, []),
    (x/(x**4 + r*x**2 + 1), -oo, oo, []),
    (x*sin(a)/(x**4 + 1), -oo, oo, []),
    (x/(x**4 + sqrt(s)), -oo, oo, []),
    (x/(x**4 + sqrt(2)), -oo, oo, []),
    (x/(x**4 + I), -oo, oo, []),
    (x/(x**4 + I*r), -oo, oo, []),
    (x**3/(x**2 + b), Integer(-1), ONE, []),
    (x**3/(x**2 + b), ONE, Integer(-1), []),
    (x**3/(x**2 + r), Integer(-1), ONE, []),
    (x**3/(x**2 + 1), -r, r, []),
    (x**3/(x**2 + 1), -c, c, []),
    (x**3/(x**2 + 1), -c, c, [gt(c, 0)]),
    (x**3/(x**2 - 1), -s, s, []),
    (x/(x**2 + r), -s, s, []),
    (x/(x**2 - 1), Integer(-2), Integer(2), []),
    (x/(x**2 - 5), Integer(-2), Integer(2), []),
    (x/(x**2 - 5), -pi, pi, []),
    (x**3 + r*x, -s, s, []),
    (1/(x**2 + 1), -oo, oo, []),
    (x/(x**2 + 1), -oo, ONE, []),
    (x/(x**4 + exp(x)), -oo, oo, []),
    (sin(x)/(x**4 + 1), -oo, oo, []),
]


@pytest.mark.parametrize('case', range(len(ODD)))
def test_odd_rational_integrals(case: int) -> None:
    f, lower, upper, facts = ODD[case]
    found = _text(lambda: _call('residues', Symbol('odd_rational'), f, x, lower, upper, Tuple(*facts), Symbol('full')))
    assert found == _text(lambda: _value(odd_rational_integral(f, x, lower, upper, facts)))


# ---------------------------------------------------------------------------
# the definite integrals which take the new methods

DEFINITE: Final[list[tuple[Expr, Expr, Expr, list[Boolean]]]] = [
    (_MOD/_ONE, Z, ONE, []),
    (1/(_MOD*_ONE), Z, ONE, []),
    (1/sqrt((1 - t**2*x**2)*(1 - x**2)), Z, ONE, []),
    (1/((1 - x**2/2)*_MOD*_ONE), Z, ONE, []),
    (x**2/(_MOD*_ONE), Z, ONE, []),
    (1/((1 - n*x**2)*_MOD*_ONE), Z, ONE, [lt(n, 1)]),
    (sqrt(1 - t*x**2)/_ONE, Z, ONE, []),
    (_HOLPY, -oo, oo, []),
    (_HOLPY.xreplace({a: r}), -oo, oo, []),
    (x/(x**2 + 1), -oo, oo, []),
    (x/(x**4 + b), -oo, oo, []),
    (x**3/(x**2 + b), Integer(-1), ONE, []),
    (cos(x)*x/(x**4 + 1), -oo, oo, []),
    (log(x)/_ONE, Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integrals(case: int) -> None:
    f, lower, upper, facts = DEFINITE[case]
    assert _text(lambda: _call('definite', Symbol('integral'), f, x, lower, upper, Tuple(*facts), Tuple())) == \
        _text(lambda: definite_integral(f, (x, lower, upper), facts))
