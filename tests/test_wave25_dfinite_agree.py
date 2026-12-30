"""The closed forms of D-finite definite integrals of integration round 31
(task D4) in the Rust port against the Python, on the inputs of its regression
tests (``integrals/tests/test_round31_D4.py``): the constants of the solutions
of creative telescoping fixed on the intervals of the parameter
(:mod:`~sympy_extras.integrals.holonomic_constants`), the substitutions
``u = tan(x/2)`` and ``u = exp(x)``, and the integrals of Mellin type by a
recurrence in the parameter."""
from __future__ import annotations

import re
from typing import Callable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import false, true
from sympy_extras.functions import (asin, besseli, besselj, besselk, cos, cosh, elliptic_e, exp, gamma, log, sin,
                                    sqrt)
from sympy_extras.integrals import holonomic_constants as constants
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.dfinite import closure, dfinite_integral, dfinite_ode, substitutions
from sympy_extras.integrals.holonomic_constants import EndBehaviour, Interval
from sympy_extras.integrals.telescoping import (ShiftTelescoper, holonomic_integral, shift_integral,
                                                shift_telescoper)

from .conftest import load

rc = load("sympy_extras_rs.core")

x = Symbol('x')
t = Symbol('t', positive=True)
r = Symbol('r', real=True)
z = Symbol('z')
C1, C2 = Symbol('C1'), Symbol('C2')
NONE = Symbol('NONE')
ZERO, ONE = Integer(0), Integer(1)
J = Interval(ZERO, oo)


def _text(value: Basic) -> str:
    """The result as text, the numbers of the dummies left out."""
    return re.sub(r'\b_*([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(value))


def _rust(name: str, *args: Basic) -> Basic:
    found = rc.logic_call('telescoping', [Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


def _agree(name: str, args: Sequence[Basic], expected: Basic) -> None:
    assert _text(_rust(name, *args)) == _text(expected)


def _conditional(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


def _behaviour(found: Optional[EndBehaviour]) -> Basic:
    return NONE if found is None else Tuple(NONE if found.value is None else found.value, found.scale)


def _truth(value: bool) -> Basic:
    return true if value else false


def _ends(found: Interval) -> Tuple:
    return Tuple(found.lower, found.upper)


Method = Callable[[Expr, Symbol, Expr, Expr, Symbol], Optional[ConditionalValue]]
METHODS: dict[str, Method] = {'dfinite_integral': dfinite_integral, 'holonomic_integral': holonomic_integral,
                              'shift_integral': shift_integral}

#: the method, the integrand, the range, the parameter, and the value where the
#: Python test states it (``None`` for a refusal, ``...`` left to the comparison)
Stated = Union[Expr, None, 'ellipsis']
INTEGRALS: list[tuple[str, Expr, Expr, Expr, Symbol, Stated]] = [
    ('dfinite_integral', exp(t*cos(x)), ZERO, pi, t, pi*besseli(0, t)),
    ('dfinite_integral', exp(t*cos(x)), ZERO, 2*pi, t, 2*pi*besseli(0, t)),
    ('dfinite_integral', exp(t*cos(x))*cos(x), ZERO, pi, t, pi*besseli(1, t)),
    ('dfinite_integral', cos(t*sin(x)), ZERO, pi, t, pi*besselj(0, t)),
    ('dfinite_integral', cos(t*x)/sqrt(1 - x**2), ZERO, ONE, t, pi*besselj(0, t)/2),
    ('dfinite_integral', x*exp(-x**2)*besselj(0, t*x), ZERO, oo, t, exp(-t**2/4)/2),
    ('dfinite_integral', x**2*exp(-x**2)*cos(2*t*x), ZERO, oo, t, ...),
    ('holonomic_integral', sqrt(1 - t**2*x**2)/sqrt(1 - x**2), ZERO, ONE, t, elliptic_e(t**2)),
    ('holonomic_integral', exp(t*x)/sqrt(1 - x**2), Integer(-1), ONE, t, pi*besseli(0, t)),
    ('holonomic_integral', x*exp(-t*x**2), ZERO, oo, t, 1/(2*t)),
    ('dfinite_integral', x**(t - 1)*exp(-x**2), ZERO, oo, t, gamma(t/2)/2),
    ('dfinite_integral', x**(t - 2)*(1 - x), ZERO, ONE, t, ...),
    ('shift_integral', x**(t - 1)*exp(-x), ZERO, oo, t, gamma(t)),
    ('shift_integral', x**(t - 1)*(1 - x)**(t + 1), ZERO, ONE, t, gamma(t)*gamma(t + 2)/gamma(2*t + 2)),
    ('shift_integral', x**(t + 3)*(1 - x)**(2*t), ZERO, ONE, t, gamma(t + 4)*gamma(2*t + 1)/gamma(3*t + 5)),
    ('shift_integral', (x**2 + 1)**(-t), ZERO, oo, t, ...),
    ('shift_integral', x**(r - 1)*exp(-x), ZERO, oo, r, gamma(r)),
    ('shift_integral', x**(t - 1)*(x**2 + x + 1)*exp(-x), ZERO, oo, t, ...),
    # a recurrence with a right-hand side, and a divergent integral
    ('shift_integral', x**(t - 1)/(1 + x), ZERO, oo, t, None),
    ('shift_integral', x**(-t)*exp(-x)*(1 - exp(-x)), ZERO, oo, t, None),
    # a parameter not known to be real is not taken
    ('shift_integral', x**(z - 1)*exp(-x), ZERO, oo, z, None),
]


@pytest.mark.parametrize('case', range(len(INTEGRALS)))
def test_integrals(case: int) -> None:
    name, F, a, b, s, stated = INTEGRALS[case]
    expected = _conditional(METHODS[name](F, x, a, b, s))
    found = _rust(name, F, x, a, b, s, Tuple(), ZERO)
    assert _text(found) == _text(expected)
    if stated is None:
        assert found == NONE
    elif isinstance(stated, Expr):
        value = found.args[0]
        assert isinstance(value, Expr) and (value - stated).expand() == 0


def test_the_convergence_conditions() -> None:
    # the largest real pole of the value: the integral diverges below it
    for F, b, s, condition in ((x**(t - 2)*(1 - x), ONE, t, t > 1), ((x**2 + 1)**(-t), oo, t, t > Rational(1, 2)),
                               (x**(r - 1)*exp(-x), oo, r, r > 0)):
        assert _rust('shift_integral', F, x, ZERO, b, s, Tuple(), ZERO).args[1] == condition


def test_oscillating_boundary_terms_are_refused() -> None:
    F = sin(t*x)/(x*(1 + x**2))
    found = _rust('dfinite_ode', F, x, ZERO, oo, t, Tuple(), ZERO)
    assert not found.has(AccumBounds)
    expected = dfinite_ode(F, x, 0, oo, t)
    assert _text(found) == _text(NONE if expected is None else expected)


def test_the_strategy_of_the_definite_integrals() -> None:
    # creative telescoping before the Laplace, parametric and series methods
    F = exp(t*cos(x))
    found = rc.logic_call('definite', [Symbol('integral'), F, x, ZERO, pi, Tuple(), Tuple()])
    assert found == definite_integral(F, (x, 0, pi)) == pi*besseli(0, t)


@pytest.mark.parametrize('F, a, b', [
    (exp(t*cos(x)), ZERO, pi),
    (exp(t*cos(x)), ZERO, 2*pi),
    (cos(2*x)*exp(t*sin(x)), -pi/2, pi/2),
    (exp(t*cos(x)), ZERO, 3*pi),
    (1/(2 + cos(x)), 5*pi, 6*pi),
    (exp(-t*cosh(x)), ZERO, oo),
    (exp(-t*cosh(x))*cosh(2*x), -oo, oo),
    (exp(-t*exp(x) + x/2), ZERO, ONE),
    (exp(t*cos(x)), ZERO, z),
])
def test_substitutions(F: Expr, a: Expr, b: Expr) -> None:
    _agree('substitutions', [F, x, a, b], Tuple(*[Tuple(*s) for s in substitutions(F, x, a, b)]))


@pytest.mark.parametrize('rational', [False, True])
@pytest.mark.parametrize('F', [
    x*exp(-x**2)*besselj(0, t*x),
    exp(-t*x - 1/x)/sqrt(1 - x**2),
    besselj(0, t/x)**2*sqrt(x + t),
    exp(cos(x)),
])
def test_closure(F: Expr, rational: bool) -> None:
    found = closure(F, x, t, rational=rational)
    expected = NONE if found is None else \
        Tuple(found[0], Tuple(*[Tuple(f.derivative(0), Integer(f.order)) for f in found[1]]))
    _agree('closure', [F, x, t, ONE if rational else ZERO], expected)


def _telescoper(found: Optional[ShiftTelescoper]) -> Basic:
    return NONE if found is None else Tuple(Tuple(*found.coefficients), found.certificate)


@pytest.mark.parametrize('F', [
    x**(t - 1)*exp(-x),
    x**(t - 1)*exp(-x**2),
    x*(1 - x**2)**(t - 1),
    x**(t - 1)/(1 + x),
    # the residue at the roots of an irreducible quadratic: order one
    x**(t - 1)*(x**2 + x + 1)*exp(-x),
    exp(t*x),
    x**(t**2),
])
def test_shift_telescopers(F: Expr) -> None:
    _agree('shift_telescoper', [F, x, t, Integer(4)], _telescoper(shift_telescoper(F, x, t)))


def test_intervals() -> None:
    for lower, upper in ((ZERO, oo), (-oo, ONE), (sqrt(2), Integer(3)), (-oo, oo)):
        piece = Interval(lower, upper)
        for p in (ONE, Rational(3, 2), sqrt(2), Integer(3), oo):
            _agree('interval', [lower, upper, t, p], Tuple(piece.condition(t), _truth(piece.contains(p))))
        points = [Rational(1, 2), ONE]
        _agree('intervals', [lower, upper, Tuple(*points)],
               Tuple(*[_ends(piece) for piece in constants.intervals(piece, points)]))
    for s, facts in ((t, []), (r, []), (z, []), (z, [z > 0]), (z, [z < -1]), (r, [r > 2])):
        domain = constants.parameter_domain(s, facts)
        _agree('parameter_domain', [s, Tuple(*facts)], NONE if domain is None else _ends(domain))


@pytest.mark.parametrize('coefficients, rhs, domain', [
    ([t, 3*t**2 - 1, t**3 - t], ZERO, J),
    ([t, t**3 - t], 1/(t - 2), Interval(-oo, oo)),
    ([ONE, t**5 - t - 1], ZERO, J),
    ([ONE, z*t - 1], ZERO, J),
    ([ONE, ONE], exp(t), J),
])
def test_singular_points(coefficients: list[Expr], rhs: Expr, domain: Interval) -> None:
    found = constants.singular_points(coefficients, rhs, t, domain)
    _agree('singular_points', [Tuple(*coefficients), rhs, t, domain.lower, domain.upper],
           NONE if found is None else Tuple(*found))


@pytest.mark.parametrize('F, a, b, end, direction', [
    (exp(-x)*besselj(0, t*x), ZERO, oo, ZERO, '+'),
    (exp(t*cos(x)), ZERO, pi, ZERO, '+'),
    (exp(-t*x - 1/x), ZERO, oo, oo, '-'),
    (exp(-t*x - 1/x), ZERO, oo, ZERO, '+'),
    (exp(-t*x)*log(x)**2, ZERO, ONE, ZERO, '+'),
    (sqrt(1 - t**2*x**2)/sqrt(1 - x**2), ZERO, ONE, ONE, '-'),
    (cos(t*x)/(1 + x**2), -oo, oo, oo, '-'),
    (1/(x + t), ZERO, ONE, ZERO, '+'),
    (exp(t*cos(x)), ZERO, z, ZERO, '+'),
])
def test_end_behaviour(F: Expr, a: Expr, b: Expr, end: Expr, direction: str) -> None:
    for value in (True, False):
        expected = constants.end_behaviour(F, x, a, b, t, end, direction, J, None, value)
        _agree('end_behaviour', [F, x, a, b, t, end, ONE if direction == '+' else Integer(-1), ZERO, oo, Tuple(),
                                 ONE if value else ZERO], _behaviour(expected))


@pytest.mark.parametrize('F, a, b', [(exp(-t*cosh(x)), ZERO, oo), (exp(-x), ZERO, oo), (cos(t*x), ZERO, ONE)])
def test_asymptotic_behaviour(F: Expr, a: Expr, b: Expr) -> None:
    _agree('asymptotic_behaviour', [F, x, a, b, t, Tuple()],
           _behaviour(constants.asymptotic_behaviour(F, x, a, b, t)))


@pytest.mark.parametrize('functions, end, direction, behaviour', [
    ([ZERO, besseli(0, t), besselk(0, t)], ZERO, '+', EndBehaviour(pi)),
    ([ZERO, besseli(0, t), besselk(0, t)], oo, '-', EndBehaviour(ONE, exp(-t)/sqrt(t))),
    ([1/t, 1/t + 1, log(t)], ZERO, '+', EndBehaviour(None)),
    ([1/t, ONE, t], ZERO, '+', EndBehaviour(ONE)),
    ([ZERO, cos(t), sin(t)], oo, '-', EndBehaviour(ZERO)),
    ([ZERO, asin(1/t), ONE], oo, '-', EndBehaviour(ZERO)),
])
def test_end_conditions(functions: list[Expr], end: Expr, direction: str, behaviour: EndBehaviour) -> None:
    expected = constants.end_conditions(functions, t, end, direction, behaviour)
    _agree('end_conditions', [Tuple(*functions), t, end, ONE if direction == '+' else Integer(-1),
                              NONE if behaviour.value is None else behaviour.value, behaviour.scale],
           Tuple(*[Tuple(*form) for form in expected]))


@pytest.mark.parametrize('F, b, basis, ends, stated', [
    # the behaviour at t = 0: I_0 bounded with the value pi, K_0 unbounded
    (exp(t*cos(x)), pi, [besseli(0, t), besselk(0, t)], True, [pi, ZERO]),
    # the value at t = 1
    (exp(-t*x), oo, [1/t], False, [ONE]),
    (exp(-t*x), oo, [1/t], True, [ONE]),
])
def test_fixed_constants(F: Expr, b: Expr, basis: list[Expr], ends: bool, stated: list[Expr]) -> None:
    names = [C1, C2][:len(basis)]
    assert constants.fixed_constants(ZERO, basis, names, F, x, ZERO, b, t, J, None, ends) == stated
    _agree('fixed_constants', [ZERO, Tuple(*basis), Tuple(*names), F, x, ZERO, b, t, ZERO, oo, Tuple(),
                               ONE if ends else ZERO], Tuple(*stated))
