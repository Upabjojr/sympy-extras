"""Integration round 30, area ``tower``, in the Rust port against the Python,
on the inputs of the regression tests ``integrals/risch/tests/test_round30_B1.py``
and ``test_round30_X1.py``, of the changed cases of ``test_round29_A1.py`` and
``test_round29_A2.py`` and of ``integrals/tests/test_round30_merge.py``: the
primitive monomials over an algebraic base (``algebraic_primitive.py``) and the
radicals over a transcendental tower (``radical_tower.py``)."""
from __future__ import annotations

import re
from typing import Callable, Optional, Sequence

import pytest

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, false, sqrt, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import acos, acosh, asin, asinh, atan, exp, log, tan
from sympy_extras.integrals.risch.algebraic_primitive import (_coordinates, _independent, _isotypic_components,
                                                              _radical_classes, _RadicalClass, _rewrite_radical,
                                                              _values, _whole_third_kind_part,
                                                              integrate_primitive_over_curve, third_kind_part)
from sympy_extras.integrals.risch.radical_tower import integrate_radical_tower
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate
from sympy_extras.integrals.trager import is_nonelementary_algebraic, trager_antiderivative

from .conftest import load

rc = load("sympy_extras_rs.core")
x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
NONE = Symbol('NONE')
C3 = Rational(1, 3)

Integral = Optional[tuple[Expr, Expr]]


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        # (a refusal of the module, for its callers, is a NotImplementedError in the Rust)
        return type(error).__name__.replace('_Refused', 'NotImplementedError')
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


def _derivative(e: Expr) -> Expr:
    return diff(e, x)


# ---------------------------------------------------------------------------
# primitive monomials over an algebraic base (task B1)

Y: Expr = sqrt(x**3 + 1)
S1: Expr = sqrt(x - 1)*sqrt(x + 1)
S2: Expr = sqrt(x**2 - 1)

#: integer powers of a radicand which is rewritten (they were taken for square
#: roots: a wrong antiderivative)
INTEGER_POWERS: list[Expr] = [
    S2*acosh(x) + acosh(x)/(x**2 - 1)**2, S2*acosh(x) + (x**2 - 1)**2*acosh(x),
    (x**2 - 1)**Rational(3, 2)*acosh(x) + acosh(x)/(x**2 - 1)**3, x*acosh(x)**2/(x**2 - 1)**3 + S2*acosh(x),
]

PRIMITIVES: list[Expr] = [
    # isotypic components
    sqrt(x)*acosh(x**2), acosh(x**2)/sqrt(x), x**C3*acosh(x), _derivative(sqrt(x)*sqrt(x + 1)*acosh(x**2)),
    _derivative(x**C3*sqrt(x + 2)*asin(x)),
    _derivative(log(x)*sqrt(x)*sqrt(x + 1)*sqrt(x + 2)) + sqrt(x)/sqrt(x + 2), sqrt(x)*sqrt(x + 1)*acosh(x**2),
    x**Rational(1, 4)*asin(x), asin(x)/(sqrt(x) + sqrt(x + 2)),
    # irrational constants
    log(x)*((x**2 - 1)**C3*(2*x**2 - 2)**C3 + 1), (2*x**3 + 6*x**2 + 6*x + 2)**C3*log(x),
    log(x)*(2*x**2 - 2)**C3 + x*log(x)*(x**2 - 1)**C3, sqrt(2)*log(x)*sqrt(x + 1) + log(x)/sqrt(x + 1),
    _derivative(2**C3*x*log(x)*(x**2 - 1)**(2*C3) + sqrt(3)*log(x)*sqrt(x + 1)),
    sqrt(2)*log(x)/Y + x*log(x)/Y, I*log(x)/Y + x*log(x)/Y, (sqrt(2) + sqrt(3))*log(x)/Y,
    (1 + 2**C3 + 4**C3*x)*log(x)/Y, sqrt(2*x**2 - 2)*acosh(x)/x + acosh(x)/x,
    # the regions of the locally constant symbols
    (S2 + 2*S1)*acosh(x)/x, (S1 + S2 + sqrt(2*x**2 - 2))*acosh(x)/x, (S2 + S1)*acosh(x)/x,
    S1*log(x) + ((x - 1)**3)**C3*acosh(x)/(x + 1), (1 - x**2)**C3*log(x) + 2**C3*(x**2 - 1)**Rational(2, 3)*asin(x),
    _derivative(((x - 1)**3)**C3*log(x)*x) + log(x)/x,
    # constants in the parts, dependent derivatives
    (2*x**2 - 2)**C3*log(x)/(x + 1), sqrt(1 - x**2)*log(x) + (2*x**2 - 2)**C3*log(x + 1)/(x + 1),
    _derivative((2*x**2 - 2)**C3*log(x)*x), sqrt(x)*acosh(x**2)*asin(x),
    sqrt(x + 1)*(2*x**2 - 2)**C3*acosh(x**2) + 3*acosh(x),
    # radicals dependent in part
    _derivative((1 - x**2)**C3 + sqrt(1 - x**2)*acosh(x)/x), (1 - x**2)**C3*acosh(x) + sqrt(1 - x**2)*acosh(x),
    _derivative((x**2 - 1)**Rational(1, 4)*acosh(x)) + S2*acosh(x),
    # constants and components of the algebraic part
    x*(1 - x**2)**C3*asinh(x) + sqrt(2*x + 2)*asin(x),
    # refused as before
    asin(x**2)*acos(x**2), 1/(log(x)*Y), log(log(x))/Y, a*log(x)/Y, exp(x)*log(x)/Y, Y,
]


@pytest.mark.parametrize('f', INTEGER_POWERS + PRIMITIVES, ids=_id)
def test_primitive_over_curve(f: Expr) -> None:
    _agree(_form('primitive_over_curve', f, x), lambda: _pair(integrate_primitive_over_curve(f, x)))


def test_integer_powers_of_a_dependent_radicand() -> None:
    # the remainder came out acosh(x)/((x - 1)*(x + 1))
    f = INTEGER_POWERS[0]
    found = rc.logic_call('risch_forms', [Symbol('primitive_over_curve'), f, x])
    assert found.args[1] == NonElementaryIntegral(acosh(x)/(x**2 - 1)**2, x)


THIRD_KIND: list[Expr] = [
    _derivative(sqrt(x)*S2*sqrt(x**2 + 1)) + 1/x, x*sqrt(x)/(S2*sqrt(x**2 + 1)),
    x/(sqrt(x - 1)*sqrt(x + 2)) + 1/(x*sqrt(x - 1)) + 3*x**2, x**2/(S1*sqrt(x + 2)) + sqrt(x - 1),
    sqrt(2)*_derivative(sqrt(x)*sqrt(x**2 + 1)) + sqrt(3)/x, sqrt(2)*x**2/sqrt(1 - x**4) + 1/x,
    1/x + 3*x**2/(2*Y), I/Y + sqrt(x), sqrt(x)*a, 1/(sqrt(x) + sqrt(x + 1)),
]


@pytest.mark.parametrize('g', THIRD_KIND, ids=_id)
def test_third_kind_part(g: Expr) -> None:
    _agree(_form('third_kind_part', g, x), lambda: _pair(third_kind_part(g, x)))


def test_third_kind_part_on_the_whole_curve() -> None:
    g = THIRD_KIND[2]
    _agree(_form('whole_third_kind_part', g, x), lambda: _pair(_whole_third_kind_part(g, x)))


@pytest.mark.parametrize('g', THIRD_KIND + [sqrt(-2*x)*sqrt((x + 1)/(3*x - 2)) + x, sqrt(sqrt(x) + 1)*sqrt(x)], ids=_id)
def test_isotypic_components(g: Expr) -> None:
    def python() -> Basic:
        found = _isotypic_components(g, x)
        if found is None:
            return NONE
        return Tuple(*[Tuple(c, monomial, cyclic, back[0], Integer(back[1])) for c, monomial, cyclic, back in found])
    _agree(_form('isotypic_components', g, x), python)


@pytest.mark.parametrize('e, base, q', [
    (S2*sqrt(x) + x**2, x, 2), (x**Rational(3, 2) + x**3, x, 2), (x**Rational(-5, 6)*x**C3, x, 6), (S2 + x, x, 2)],
    ids=_id)
def test_rewrites_keep_integer_powers(e: Expr, base: Expr, q: int) -> None:
    y = Symbol('y')
    _agree(_form('rewrite_radical', e, base, y, Integer(q)), lambda: _rewrite_radical(e, base, y, q))


@pytest.mark.parametrize('exprs', [
    [x**Rational(3, 2)/(S2*(x**2 + 1)), 2*x**Rational(3, 2)/(S2*(x**2 + 1)), sqrt(x)], [1/x, x/(2*x + 1)],
    [2**C3*(x**2 - 1)**C3/x, (x**2 - 1)**C3], [I*sqrt(x), sqrt(2)/(1 + sqrt(x))],
    [(x**2 - 1)**C3*(2*x**2 - 2)**C3, x]], ids=_id)
def test_coordinates(exprs: Sequence[Expr]) -> None:
    def python() -> Basic:
        return Tuple(*[Tuple(*[Tuple(*[Tuple(*[Rational(c.numerator, c.denominator) for c in part]) for part in pair])
                               for pair in coordinates]) for coordinates in _coordinates(exprs, x)])
    _agree(_form('radical_coordinates', Tuple(*exprs), x), python)


THETA: Expr = Symbol('theta')
ETA: Expr = 1/S1


@pytest.mark.parametrize('etas, g', [
    ([ETA], S2*THETA + THETA/(x**2 - 1)**2), ([ETA], sqrt(2*x**2 - 2)*THETA + (x**2 - 1)**Rational(-3, 2)),
    ([ETA], (1 - x**2)**Rational(1, 6)*THETA + (1 - x**2)**Rational(-5, 6)),
    ([ETA], (x**2 - 1)**Rational(1, 4)*THETA), ([1/x], (x**2 - 1)**C3*(2*x**2 - 2)**C3*THETA),
    ([1/x], (sqrt(2) + 2**Rational(-5, 3) + I)*THETA), ([1/x], ((x - 1)**3)**Rational(2, 3)*THETA),
    ([1/x], sqrt(sqrt(x) + 1)*THETA), ([1/sqrt(1 - x**2), 1/S2], THETA), ([1/x], x*THETA)], ids=_id)
def test_radical_classes(etas: Sequence[Expr], g: Expr) -> None:
    def python() -> Basic:
        rewritten, classes = _radical_classes(etas, g, x)
        return Tuple(rewritten, Tuple(*[Tuple(c.symbol, c.value, Integer(c.index),
                                              Rational(c.power.numerator, c.power.denominator)) for c in classes]))
    _agree(_form('radical_classes', Tuple(*etas), g, x), python)


def _class(index: int, power: Rational) -> _RadicalClass:
    from fractions import Fraction
    return _RadicalClass(Dummy('s'), power, index, Fraction(power.p, power.q))


@pytest.mark.parametrize('pairs', [
    [(2, 2)], [(3, 2)], [(2, -1)], [(2, 2), (2, 3)], [(2, 2), (2, -1)], [(2, 2), (3, 3)], [(2, 1)], [(3, 8)],
    [(2, 2), (2, 8)], [(2, 2), (2, 3), (2, 6)], [(3, -1)], [(5, 2), (7, 2)], []], ids=_id)
def test_independent_constants(pairs: Sequence[tuple[int, int]]) -> None:
    classes = Tuple(*[Tuple(Integer(q), Integer(c)) for q, c in pairs])
    _agree(_form('independent_radicals', classes),
           lambda: true if _independent([_class(q, Rational(c)) for q, c in pairs]) else false)


@pytest.mark.parametrize('index, power', [
    (3, Rational(-8, 27)), (3, Rational(1)), (4, Rational(-1)), (4, Rational(16)), (2, Rational(2)),
    (2, Rational(9, 4)), (6, Rational(64)), (6, Rational(-1)), (5, Rational(1))], ids=_id)
def test_values(index: int, power: Rational) -> None:
    def python() -> Basic:
        found = _values(_class(index, power))
        if found is None:
            return NONE
        return Tuple(*[Tuple(*[Tuple(*[Integer(k) for k in m], Rational(c.numerator, c.denominator))
                               for m, c in sorted(value.items())]) for value in found])
    _agree(_form('radical_values', Integer(index), power), python)


# ---------------------------------------------------------------------------
# radicals over a transcendental tower (task X1)

E: Expr = exp(x)
L: Expr = log(x)
T: Expr = tan(x)


def _towers() -> list[Expr]:
    found: list[Expr] = [
        # reducible radicands
        sqrt(L**2), 4*sqrt((L + 2)**2)*L**2, sqrt(x**2*(1 - L)**2)*x**2*L, x*(3*T - 1)*((T - 1)**3)**C3,
        sqrt(L**2)/L**2, -x*((E + 3)**2)**Rational(1, 4), 8*x*(x**3*T**3)**C3, sqrt(x*L**2), sqrt(x*L**2)/(x*L),
        sqrt(x*L**2)*E, (x*(E + 1)**3)**C3,
        # constant radicals of odd index
        2**C3*x*E, _derivative(2*2**C3*T**Rational(8, 3)), _derivative(3*3**C3*x*exp(x)**Rational(4, 3)),
        _derivative((x + 2**C3)**2*sqrt(x + E)), _derivative(-3*2**Rational(2, 3)*x**2*exp(3*x)**C3),
        2**C3*(x*T)**Rational(2, 3), (x + 2**C3)*sqrt(x + E), 2**C3/(x + E)**C3,
        # the changed cases of round 29
        sqrt(T), (1 + E)/((x + E)*(x + E + 1)**C3), sqrt(x + E)*sqrt(x + L), exp(sqrt(x + E)), sqrt(x + E)*exp(x**2),
        # the other roots of unity
        (1 + E)/((x + E)*(x + E + 1)**Rational(1, 4)), (1 + E)/((x + E)*(x + E + 1)**Rational(1, 5)),
        (1 + E)/((x + E)*(x + E + 1)**Rational(2, 3)),
    ]
    # units by Hensel lifting
    y = sqrt(x**2*L**2 + x**2 - 2*x*L + L**2)
    found.append(_derivative(log((y - x*L)/(y + x*L))))
    y = sqrt(4*x**2*E**2 - 12*x*E**2 + 10*E**2 + 2*E + 1)
    found.append(_derivative(log((y + 2*x*E - 3*E)/(y - 2*x*E + 3*E))))
    y = sqrt(x**2*L**2 + 6*x*L - 2*L**2 - 4*L + 7)
    found.append(_derivative(-x*y*L**2 + log((y - x*L - 3)/(y + x*L + 3))))
    # the places above t = +-I of a tangent
    y = sqrt(x**2 + T**2 + 1)
    found += [_derivative(2*x*y*T**2 + atan(y/x)), _derivative((3*T**2 + 2)*y + log(y - 1))]
    y = sqrt(x**2*T**2 + x**2 + 1)
    found += [_derivative(x/y + log(y - x - 1)), _derivative(3*x*y**3 + atan(y))]
    y = sqrt(x*T**2 + x + 1)
    found.append(_derivative((x*T + 3*x)*y + log(y - T)))
    # a Gaussian square root
    y = sqrt((x + 1)*(T**2 + 1) + T)
    found.append(_derivative((x + 2)/y + atan(y)))
    # logarithms of cube roots
    w = (x*L + 3*x)**C3
    found.append(_derivative(2*w*L + log(w - x)))
    found.append(_derivative(log((-2*x + L)**C3 - 1) + (-2*x + L)**Rational(2, 3)*L**2))
    w = (3*x*L + L**2)**C3
    found.append(_derivative(log(w - x) + 1/w))
    # units which need not span the eigenspace
    y = sqrt((L + 2)**2 - 2*(x + L**2)**2)
    found.append(_derivative(log((y - L - 2)/(y + L + 2))))
    w = (x*E + 2)**C3
    found.append(_derivative(x*w**2*exp(2*x) + log(w - x)))
    return found


TOWERS: list[Expr] = _towers()

#: with cases at the isolated values of the parameters
PARAMETERS: list[Expr] = [sqrt(a*E + b), (1 + x)/(x*sqrt(1 + a*x*E)), sqrt(a*x + b), E/sqrt(E + a)]


@pytest.mark.parametrize('f', TOWERS + PARAMETERS, ids=_id)
def test_radical_tower(f: Expr) -> None:
    options = [Symbol('log'), NONE, Symbol('piecewise')]
    _agree(_form('radical_tower', f, x, *options), lambda: _pair(integrate_radical_tower(f, x)))


@pytest.mark.parametrize('f', INTEGER_POWERS + PRIMITIVES + TOWERS + PARAMETERS, ids=_id)
def test_risch_integrate(f: Expr) -> None:
    _agree(lambda: rc.logic_call('risch_integrate', [f, x]), lambda: risch_integrate(f, x))


# ---------------------------------------------------------------------------
# the merge: Trager's algorithm with parameters falls back to the general curve

@pytest.mark.parametrize('f', [1/((x - a)*sqrt(x**2 + 1)), x/((x**2 - a)*sqrt(x**4 + 1))], ids=_id)
def test_square_root_with_a_parameter_uses_the_curve(f: Expr) -> None:
    def python() -> Basic:
        found = trager_antiderivative(f, x)
        return NONE if found is None else found
    _agree(lambda: rc.logic_call('trager', [Symbol('antiderivative'), f, x]), python)


def test_verdict_with_a_parameter_uses_the_curve() -> None:
    f = 1/((x - 1)*sqrt(x**3 + a))
    assert is_nonelementary_algebraic(f, x) is True
    assert rc.logic_call('trager', [Symbol('nonelementary'), f, x]) == true
