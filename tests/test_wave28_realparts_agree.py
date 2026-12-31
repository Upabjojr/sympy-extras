"""Integration round 32, tasks CP2 and SE (the exponentials of ``a*x**2 +
b/x**2``), in the Rust port against the Python, on the inputs of its regression
tests (``integrals/tests/test_round32_CP2.py`` and ``test_round32_SE.py``) and
more: the integrands which are not analytic in the variable
(:mod:`sympy_extras.integrals.realparts`) and the integrals of
``P(x)*exp(a*x**2 + b/x**2)`` (:mod:`sympy_extras.integrals.gaussian_laurent`)."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.relational import gt, lt, ne
from sympy_extras.functions import (Piecewise, acos, acot, acoth, asin, atan, atanh, cos, cot, exp, log, sech, sin,
                                    tan)
from sympy_extras.functions.elementary.complexes import abs_, arg, conjugate, im, re as re_, sign
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.gaussian_laurent import gaussian_laurent_antiderivative, gaussian_laurent_integral
from sympy_extras.integrals.realparts import (bound_variable_renamed, needs_real_parts, real_form,
                                              real_parts_integral, segment_integrand)

from .conftest import load

rc = load("sympy_extras_rs.core")
x, z, a, b, c, u = (Symbol(name) for name in 'x z a b c u'.split())
r = Symbol('r', real=True)
v = Symbol('v', positive=True)
NONE = Symbol('NONE')
Z, ONE = Integer(0), Integer(1)
THIRD = Rational(1, 3)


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


def _pair(found: Optional[tuple[Expr, Symbol]]) -> Basic:
    return NONE if found is None else Tuple(found[0], found[1])


# ---------------------------------------------------------------------------
# 1. realparts

INTEGRALS: Final[list[tuple[Expr, Symbol, Expr, Expr]]] = [
    # the census entries of FriCAS and Maxima
    (z**Rational(1, 6)*im(z), z, -I, I),
    (log(abs_(1 + (-z)**Rational(-1, 3))), z, Z, ONE),
    (log(abs_(1 - 1/z**THIRD)) + sech(z), z, -ONE, ONE),
    (log(1 + 1/z) + log(abs_(1 + z**Rational(-1, 3))), z, -ONE, Z),
    (-log(1 - 1/z) + log(abs_(1 - 1/z**THIRD)), z, -ONE, Z),
    (cos(z)*acos(sin(2*z)), z, Z, 4*pi/3),
    ((sin(z)/(cos(z) - 1))**THIRD, z, Z, pi),
    ((cos(z)**a)**(1/a), z, Z, pi),
    (exp(-z)*atan(sin(z)/(cos(z) + 1)), z, Z, oo),
    ((-1)**z*exp(-z)*sin(z), z, Z, oo),
    (re_(z)*acoth(z), z, Z, ONE),
    (exp(-u*v)*conjugate(sqrt(u)), u, Z, oo),
    (exp(-u*v)*conjugate(log(u)), u, Z, oo),
    # the rules
    (sign(z**THIRD), z, -ONE, ONE),
    (arg(z), z, -ONE, ONE),
    (conjugate((z + I)**2), z, Z, ONE),
    (abs_(exp(I*z) + 1), z, Z, pi),
    (re_(z), z, Z, 1 + I),
    (im(z**2), z, Z, 1 + I),
    (abs_(z), z, -1 - I, 1 + I),
    (exp(-2*z)*asin(sin(z)), z, Z, oo),
    (atan(tan(z)), z, Z, Integer(4)),
    (re_(z)*exp(-a*z), z, Z, ONE),
    (re_(z)*exp(-z), z, Z, oo),
    # the ends reversed or equal, the half-line on the left, the whole line
    (atan(tan(z)), z, Integer(4), Z),
    (arg(z), z, ONE, ONE),
    (exp(2*z)*asin(sin(z)), z, -oo, Z),
    (atanh(z)*re_(z), z, Z, Integer(2)),
    # refusals
    (atan(tan(1/z)), z, Z, ONE),
    (log(1 - 1/z**4) + cot(z), z, -ONE, ONE),
    (log(1 - 1/z**4) - cot(z - 1), z, -ONE, ONE),
    (atan(tan(z)), z, Z, oo),
    (abs_(1/z + I), z, -ONE, ONE),
    (re_(z)/z**3, z, -ONE, ONE),
    (re_(z)*abs_(z + I), z, Z, oo),
    (exp(-z), z, Z, oo),
    (z**2, z, -I, I),
    (re_(z), z, Z, a),
]


@pytest.mark.parametrize('case', range(len(INTEGRALS)))
def test_real_parts_integrals(case: int) -> None:
    f, s, lower, upper = INTEGRALS[case]
    assert _text(lambda: _call('realparts', Symbol('integral'), f, s, lower, upper, Tuple())) == \
        _text(lambda: _value(real_parts_integral(f, s, lower, upper)))


FORMS: Final[list[tuple[Expr, Expr, Expr, list[Boolean]]]] = [
    (abs_(1 + (-z)**Rational(-1, 3)), Z, ONE, []),
    (log(abs_(1 - 1/z**THIRD)), -ONE, ONE, []),
    ((cos(z)**a)**(1/a), Z, pi, []),
    ((sin(z)/(cos(z) - 1))**THIRD, Z, pi, []),
    (sqrt(cos(2*z) + sin(z)), Z, 2*pi, []),
    (log(sin(z)*cos(3*z)), Z, pi, []),
    (abs_(exp(I*z) + 1), Z, pi, []),
    (sign(exp(I*z) + 2), Z, pi, []),
    (abs_(z + I)*re_(z), -oo, oo, []),
    (atanh(z) + acoth(z), -ONE, Integer(3), []),
    ((z**2 - 2)**a, Z, Integer(2), []),
    ((z**2 - 2)**a, Z, Integer(2), [gt(a, 0)]),
    ((1 + I*z)**THIRD, Z, ONE, []),
    # the inverse trigonometric functions of trigonometric ones, cut at the
    # multiples of pi/2; the last ones are refused where the integer m read
    # from floats of 53 bits is not exact
    (asin(sin(z)), ONE, Integer(10), []),
    (asin(sin(3*z)), Z, Integer(2), []),
    (atan(tan(z + 1)), Z, Rational(7, 2), []),
    (acot(cot(z)), Z, Integer(4), []),
    (atan((1 - cos(2*z))/sin(2*z)), Z, Integer(3), []),
    (acos((1 - tan(z/2)**2)/(1 + tan(z/2)**2)), Z, Integer(5), []),
    (acos(cos(z)), Rational(1, 3), Rational(29, 3), []),
    (atan(tan(z**2)), Z, ONE, []),
    (atan(tan(z)), Z, Integer(1000), []),
]


def _form(f: Expr, lower: Expr, upper: Expr, facts: list[Boolean]) -> Basic:
    found = real_form(f, z, lower, upper, facts)
    if found is None:
        return NONE
    pieces = Tuple(*(Tuple(p.left, p.right, p.variable, p.integrand) for p in found.pieces))
    return Tuple(pieces, found.condition)


@pytest.mark.parametrize('case', range(len(FORMS)))
def test_real_forms(case: int) -> None:
    f, lower, upper, facts = FORMS[case]
    assert _text(lambda: _call('realparts', Symbol('form'), f, z, lower, upper, Tuple(*facts))) == \
        _text(lambda: _form(f, lower, upper, facts))


TRIGGERS: Final[list[tuple[Expr, Expr, Expr]]] = [
    (re_(z)*exp(-z), Z, oo),
    (exp(-z), Z, oo),
    (abs_(z - 1), Z, Integer(2)),
    (abs_(z**THIRD), -ONE, ONE),
    (atan(tan(z)), Z, ONE),
    (atan(tan(z**2)), Z, ONE),
    (z**2, -I, I),
    (z**2, Z, a),
    (z**2, Z, z),
    ((z - 2)**THIRD, Z, ONE),
    ((z - 2)**a, Z, ONE),
    ((-2)**z, Z, ONE),
    (log(z + I), Z, ONE),
    (log(exp(I*z)), Z, ONE),
    (sin(a), Z, ONE),
]


def test_triggers() -> None:
    for f, lower, upper in TRIGGERS:
        for negative_bases in (False, True):
            expected = true if needs_real_parts(f, z, lower, upper, negative_bases=negative_bases) else false
            found = _call('realparts', Symbol('needs'), f, z, lower, upper, true if negative_bases else false)
            assert str(found) == str(expected), (f, lower, upper, negative_bases)


def test_segments_and_bound_variables() -> None:
    for f, lower, upper in [(im(z), -I, I), (im(z), Z, ONE), (1/z, ONE, z), (1/z, ONE, Integer(2)),
                            (z**2*sin(z), 1 + I, Integer(2)), (z, a, I)]:
        assert _text(lambda: _call('realparts', Symbol('segment'), f, z, lower, upper)) == \
            _text(lambda: _pair(segment_integrand(f, z, lower, upper)))
        assert _text(lambda: _call('realparts', Symbol('renamed'), f, z, lower, upper)) == \
            _text(lambda: _pair(bound_variable_renamed(f, z, lower, upper)))


# ---------------------------------------------------------------------------
# 2. gaussian_laurent

ANTIDERIVATIVES: Final[list[tuple[Expr, list[Boolean]]]] = [
    (x**2*exp(x**2 - 1/x**2), []),
    (3*x**2*exp(-x**2 - 2/x**2), []),
    (exp(-x**2 - 1/x**2), []),
    ((x**4 + 3/x**4 - 2)*exp(2*x**2 + 3/x**2 + 1), []),
    (exp(-x**2 - 1/x**2)/x**2, []),
    (x**6*exp(-x**2/3 + 5/x**2), []),
    (x**2*exp(a*x**2 - 1/x**2), []),
    (x**2*exp(-1/x**2), []),
    (x**2*exp(a*x**2 - 1/x**2), [ne(a, 0)]),
    ((x**2 + 1/x**4 - 3)*exp(a*x**2 + b/x**2), []),
    (c*exp(r*x**2 - v/x**2)*exp(c), []),
    (exp(-x**2 - (1 + I)/x**2), []),
    (exp(-x**2), []),
    # refusals
    (x*exp(x**2 - 1/x**2), []),
    (exp(x**2 + x), []),
    (x**2 + 1, []),
    (sin(x)*exp(-x**2 - 1/x**2), []),
]


@pytest.mark.parametrize('case', range(len(ANTIDERIVATIVES)))
def test_gaussian_laurent_antiderivatives(case: int) -> None:
    f, facts = ANTIDERIVATIVES[case]

    def expected() -> Basic:
        found = gaussian_laurent_antiderivative(f, x, facts)
        return NONE if found is None else found
    assert _text(lambda: _call('gaussian_laurent', Symbol('antiderivative'), f, x, Tuple(*facts))) == _text(expected)


_F = x**2*exp(-x**2 - 2/x**2)
_G = x**2*exp(a*x**2 - 1/x**2)

RANGES: Final[list[tuple[Expr, Expr, Expr, list[Boolean]]]] = [
    (exp(c*x**2 - 1/x**2), Z, ONE, []),
    (x**2*exp(-x**2 + b/x**2), ONE, oo, []),
    (_G, Integer(-2), oo, []),
    (_G, Integer(-2), oo, [lt(a, 0)]),
    (_G, Integer(-2), Integer(3), []),
    ((x**2 + 1/x**2)*exp(a*x**2 + b/x**2), Rational(1, 2), ONE, []),
    (x**2*exp(x**2 - 1/x**2), Rational(1, 2), ONE, []),
    (3*x**2*exp(-x**2 - 2/x**2), ONE, Integer(2), []),
    (_F, Z, oo, []),
    (_F, -oo, oo, []),
    (_F, Integer(-2), Integer(3), []),
    (_F, Integer(-3), Integer(-1), []),
    (_F, Z, ONE, []),
    (_F, -oo, Integer(-1), []),
    (_F, Integer(-1), Z, []),
    (_F, ONE, ONE, []),
    (_F, Integer(2), ONE, []),
    (_F, v, 2*v, []),
    (_F, c, 2*c, []),
    (_F, c, 2*c, [gt(c, 0)]),
    (_F, Z, I, []),
    (exp(-x**2 - 1/x**2), Z, oo, []),
    (exp(-x**2 + 1/x**2), Z, ONE, []),
    (exp(x**2 - 1/x**2), ONE, oo, []),
    (exp(-x**2 - b/x**2), Z, ONE, []),
    (exp(-a*x**2 - 1/x**2), ONE, oo, []),
    (exp(-a*x**2 - 1/x**2), ONE, Integer(2), [gt(a, 0)]),
    (exp(-x**2 - (1 + I)/x**2), Z, ONE, []),
    (exp(-x**2 - (1 + I)/x**2), ONE, Integer(2), []),
]


@pytest.mark.parametrize('case', range(len(RANGES)))
def test_gaussian_laurent_integrals(case: int) -> None:
    f, lower, upper, facts = RANGES[case]
    assert _text(lambda: _call('gaussian_laurent', Symbol('integral'), f, x, lower, upper, Tuple(*facts))) == \
        _text(lambda: _value(gaussian_laurent_integral(f, x, lower, upper, facts)))


def test_isolated_values_are_cases() -> None:
    # (a value of the parameter where the generic antiderivative divides by zero)
    found = _call('gaussian_laurent', Symbol('antiderivative'), _G, x, Tuple())
    assert isinstance(found, Piecewise) and str(found.args[0].cond) == 'Eq(a, 0)'
