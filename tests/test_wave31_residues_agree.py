"""Wave 31, the integrals of the gaps round and of the known bugs of batch 39 in
the Rust port against the Python, on the inputs of the Python regression tests
(``integrals/tests/test_gaps_IC.py``, ``test_gaps_hooks.py``,
``test_known_bugs_39.py``, ``test_meijerint_inversion.py`` and
``test_round32_CR2.py``, which check the Python answers against mpmath) and
more: Fourier integrals whose poles change half plane with complex parameters,
their principal values, the keyhole principal value, derivatives and delta
functions at the ends of the range, inverse Laplace transforms defined at the
origin, the steps of the table of G-functions, poles at root objects."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras.assumptions.facts import element
from sympy_extras.core import Derivative, Function, I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.relational import gt, lt
from sympy_extras.functions import atan, cos, dirac_delta, exp, exp_polar, heaviside, meijerg, sin
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import _endpoint, _Integrator, conditional_integral, definite_integral
from sympy_extras.integrals.divergence import Divergence, integral_divergence, local_divergence
from sympy_extras.integrals.laplace import transform as laplace_transform
from sympy_extras.integrals.meijerint import meijerint_inversion, rewrite_single
from sympy_extras.integrals.principalvalues import (cauchy_principal_value, fourier_principal_value,
                                                    keyhole_principal_value)
from sympy_extras.integrals.residues import crossing_oscillatory_integral, oscillatory_integral
from sympy_extras.polys.cad.indexedroot import IndexedRoot
from sympy_extras.polys.complexrootof import CRootOf
from sympy_extras.sets import Reals

from .conftest import load

rc = load("sympy_extras_rs.core")
R = Rational
x, t, s, u = Symbol('x'), Symbol('t'), Symbol('s'), Symbol('u')
a, b, d = Symbol('a'), Symbol('b'), Symbol('d')
c = Symbol('c', positive=True)
NONE = Symbol('NONE')
Z, ONE = Integer(0), Integer(1)
Point = dict[Basic, Basic]
Case = tuple[Expr, Expr, Expr, list[Boolean]]
Method = Callable[[Expr, Symbol, Expr, Expr, list[Boolean]], Optional[ConditionalValue]]


def _result(f: Callable[[], Basic]) -> Union[Basic, str]:
    """The result, or the name of the exception."""
    try:
        return f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__


def _text(found: Union[Basic, str]) -> str:
    """The text, the numbers of the dummies left out."""
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _optional(found: Optional[Basic]) -> Basic:
    return NONE if found is None else found


def _pair(found: Optional[tuple[Expr, Boolean]]) -> Basic:
    return NONE if found is None else Tuple(found[0], found[1])


def _value(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> None:
    assert _text(_result(rust)) == _text(_result(python))


def _number(e: Basic, point: Point) -> Optional[complex]:
    value = e.subs(point)
    if not isinstance(value, Expr):
        return None
    number = numeric_value(value, 80)
    return None if number is None else complex(number)


def _agree_at(rust: Callable[[], Basic], python: Callable[[], Basic], points: Sequence[Point]) -> None:
    """The same text, or the same values and conditions at the ``points``:
    the form of a value found with a dummy depends on the order of the
    dummies, which the two sides number apart."""
    found, expected = _result(rust), _result(python)
    if _text(found) == _text(expected):
        return
    assert isinstance(found, Basic) and isinstance(expected, Basic), (found, expected)
    assert NONE not in (found, expected), (found, expected)
    parts = list(zip(found.args, expected.args)) if isinstance(found, Tuple) else [(found, expected)]
    compared = 0
    for one, two in parts:
        for point in points:
            if isinstance(two, Expr):
                v, w = _number(one, point), _number(two, point)
                assert (v is None) == (w is None), (one, two, point)
                if v is not None and w is not None:
                    compared += 1
                    assert abs(v - w) <= 1e-12*max(1.0, abs(w)), (one, two, point)
            else:
                assert str(one.subs(point)) == str(two.subs(point)), (one, two, point)
    assert compared


def _residues(name: str, case: Case) -> Basic:
    f, lower, upper, facts = case
    return _call('residues', Symbol(name), f, x, lower, upper, Tuple(*facts), Symbol('full'))


#: values of ``a`` of both signs, of ``b`` in both half planes, on the real line and 0
POINTS: Final[list[Point]] = [
    {a: R(3, 2), b: R(7, 10) + 9*I/10, d: R(1, 3)}, {a: -R(3, 2), b: R(7, 10) + 9*I/10, d: R(1, 3)},
    {a: Integer(2), b: -R(11, 10) - 2*I/5, d: -ONE}, {a: -R(4, 5), b: R(13, 10) - 3*I/5, d: -ONE},
    {a: ONE, b: I, d: ONE}, {a: ONE, b: R(6, 5), d: ONE}, {a: Z, b: R(6, 5), d: ONE}, {a: R(3, 2), b: Z, d: Integer(2)},
]


# ---------------------------------------------------------------------------
# Fourier integrals whose poles change half plane (gaps round, task IC)

_SINE: Final[Expr] = x*sin(a*x)/(x**2 - b**2)

CROSSING: Final[list[Case]] = [
    (_SINE, Z, oo, []),
    (_SINE, -oo, oo, []),
    (cos(a*x)/(x**2 - b**2), Z, oo, []),
    (exp(I*a*x)/(x**2 - b**2), -oo, oo, []),
    (cos(2*x)/(x**2 + b**2), -oo, oo, []),
    (cos(2*x)/(x**2 + b**2), Z, oo, [gt(b, 0)]),
    # poles which meet at isolated values
    (cos(a*x)/((x**2 - b**2)*(x**2 + 1)), Z, oo, []),
    (cos(x)/(x**2 + b**2)**2, -oo, oo, []),
    # a real pole at which the integrand is regular
    (sin(x)/(x*(x**2 + b**2)), -oo, oo, []),
    (cos(a*x)/(x**2 - b**2) + cos(2*a*x)/(x**2 - b**2), Z, oo, []),
    (exp(I*(a + d)*x)/(x - b), -oo, oo, []),
    (_SINE, Z, oo, [gt(a, 0)]),
    # refused: no crossing, no decay, not even, no oscillation, another range
    (cos(a*x)/(x**2 + c**2), Z, oo, []),
    (x**2*cos(a*x)/(x**2 - b**2), Z, oo, []),
    (sin(a*x)/(x**2 - b**2), Z, oo, []),
    (1/(x**2 - b**2), -oo, oo, []),
    (cos(a*x)/(x**2 - b**2), Z, ONE, []),
    (cos(a*x)/(x**2 + 1), -oo, oo, []),
]


@pytest.mark.parametrize('case', range(len(CROSSING)))
def test_crossing_oscillatory_integrals(case: int) -> None:
    f, lower, upper, facts = CROSSING[case]
    _agree_at(lambda: _residues('crossing_oscillatory_integral', CROSSING[case]),
              lambda: _value(crossing_oscillatory_integral(f, x, lower, upper, facts)), POINTS)


def _methods(name: str, method: Method, case: Case) -> None:
    f, lower, upper, facts = case
    _agree_at(lambda: _residues(name, case), lambda: _value(method(f, x, lower, upper, facts)), POINTS)


def test_oscillatory_integral_falls_back() -> None:
    _methods('oscillatory_integral', oscillatory_integral, (_SINE, Z, oo, []))


PRINCIPAL: Final[list[Case]] = [
    (_SINE, Z, oo, []),
    (_SINE, Z, oo, [element(a, Reals)]),
    (cos(a*x)/(x**2 - b**2), -oo, oo, []),
    (cos(2*x)/(x - b), -oo, oo, []),
    (exp(I*a*x)/(x - b), -oo, oo, [gt(a, 0)]),
    (cos(a*x)/((x - b)*(x - d)), -oo, oo, []),
]


@pytest.mark.parametrize('case', range(len(PRINCIPAL)))
def test_principal_values_without_assumptions(case: int) -> None:
    _methods('fourier_principal_value', fourier_principal_value, PRINCIPAL[case])
    _methods('cauchy_principal_value', cauchy_principal_value, PRINCIPAL[case])


# ---------------------------------------------------------------------------
# The keyhole principal value

KEYHOLE: Final[list[tuple[Expr, list[Boolean]]]] = [
    (x**s/(1 - x), []),
    (x**s/((x - 2)*(x + 1)), []),
    (x**s/((x - 1)*(x**2 + 1)), []),
    (x**s/((x - 1)*(x - 3)), []),
    (x**(2*s + 1)/(x**3 - 1), []),
    (sqrt(x)/(x**2 - 1), []),
    (x**s/(x - b), [gt(b, 0)]),
    (x**s/(x - b), []),
    # refused: an integer exponent, no pole on the axis, a double one
    (x/(1 - x**3), []),
    (x**s/(1 + x), []),
    (x**s/(1 - x)**2, []),
    (x**(s + a)/((x - 2)*(x + 1)), []),
]
EXPONENTS: Final[list[Point]] = [
    {s: value, b: R(3, 2)} for value in (Z, -R(3, 10), -R(7, 10), R(1, 2), R(3, 10) + I/5, -R(2, 5) + 3*I/5, ONE, R(3, 2))]


@pytest.mark.parametrize('case', range(len(KEYHOLE)))
def test_keyhole_principal_values(case: int) -> None:
    f, facts = KEYHOLE[case]
    _agree_at(lambda: _residues('keyhole_principal_value', (f, Z, oo, facts)),
              lambda: _value(keyhole_principal_value(f, x, facts)), EXPONENTS)


def test_keyhole_through_the_entry_point() -> None:
    f = x**s/(1 - x)
    _agree_at(lambda: _residues('cauchy_principal_value', (f, Z, oo, [])),
              lambda: _value(cauchy_principal_value(f, x, Z, oo)), EXPONENTS)


# ---------------------------------------------------------------------------
# Derivatives of known functions, delta functions at the ends of the range, and
# the hook of the definite integrals

g = Function('g')
DEFINITE: Final[list[tuple[Expr, Symbol, Expr, Expr, list[Point]]]] = [
    (_SINE, x, Z, oo, POINTS),
    (Derivative(heaviside(t - 1), t), t, Z, Integer(2), []),
    (Derivative(heaviside(t - 1), t)*exp(-u*t), t, Z, oo, [{u: R(1, 2)}, {u: 1 + 2*I}]),
    (Derivative(t**2*heaviside(t - 1), t), t, Z, Integer(2), []),
    (dirac_delta(t, 1)*exp(-u*t), t, Z, oo, []),
    (dirac_delta(t, 1)*exp(-u*t), t, -ONE, oo, [{u: R(1, 2)}]),
    (dirac_delta(t - 1, 1)*exp(-u*t), t, Z, oo, [{u: R(1, 2)}, {u: 1 + 2*I}]),
    (dirac_delta(t - 2, 2)*cos(t), t, -oo, oo, [{}]),
    (dirac_delta(t**2 - 1)*exp(-t), t, Z, oo, [{}]),
    (Derivative(g(t)*heaviside(t - 1), t), t, Z, Integer(2), []),
    (exp(-exp(t))*exp(-s*t), t, Z, oo, [{s: R(1, 2)}, {s: 1 + 2*I}]),
    (x**a/((x + 1)*(x + 2)), x, Z, oo, [{a: Z}, {a: R(1, 3)}, {a: -R(1, 2)}, {a: R(1, 4) + I/2}]),
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integrals(case: int) -> None:
    f, variable, lower, upper, points = DEFINITE[case]
    _agree_at(lambda: _call('definite', Symbol('integral'), f, variable, lower, upper, Tuple(), Tuple()),
              lambda: definite_integral(f, (variable, lower, upper)), points)


def test_the_hook_gives_the_cases() -> None:
    found = _call('definite', Symbol('integral'), _SINE, x, Z, oo, Tuple(), Tuple())
    assert isinstance(found, Piecewise)


def test_conditional_integral_of_a_derivative() -> None:
    f = Derivative(heaviside(t - 1), t)
    _agree(lambda: _call('definite', Symbol('conditional'), f, t, Z, Integer(2), Tuple()),
           lambda: _value(conditional_integral(f, t, Z, Integer(2))))


ENDPOINTS: Final[list[tuple[Expr, Expr, str]]] = [
    (u*exp(-u)*heaviside(t - 1) + exp(-u)*dirac_delta(t - 1), oo, '-'),
    (dirac_delta(t**2 - 1)*t, -oo, '+'),
    (dirac_delta(t), Z, '+'),
    (heaviside(t), Z, '+'),
]


@pytest.mark.parametrize('case', range(len(ENDPOINTS)))
def test_endpoints(case: int) -> None:
    F, point, direction = ENDPOINTS[case]
    _agree(lambda: _call('definite', Symbol('helper'), Symbol('endpoint'), F, t, point, Symbol(direction)),
           lambda: _optional(_endpoint(F, t, point, direction)))


def test_a_delta_left_at_an_end_is_refused() -> None:
    f = dirac_delta(t, 1)*exp(-u*t)
    F = u*heaviside(t) + dirac_delta(t)

    def python() -> Basic:
        return _value(_Integrator(None)._evaluated_antiderivative(F, f, t, Z, oo))
    _agree(lambda: _call('definite', Symbol('helper'), Symbol('evaluated_antiderivative'), F, f, t, Z, oo), python)
    assert python() == NONE


LAPLACE: Final[list[Expr]] = [
    Derivative(heaviside(t - 1), t), Derivative(heaviside(t), t), dirac_delta(t, 1), dirac_delta(t - 1, 1),
    Derivative(t*heaviside(t - 2), t)]


@pytest.mark.parametrize('case', range(len(LAPLACE)))
def test_laplace_transforms(case: int) -> None:
    f, v = LAPLACE[case], Symbol('v', positive=True)
    _agree_at(lambda: _call('meijerint', Symbol('laplace_transform'), f, t, v),
              lambda: _optional(laplace_transform(f, t, v)), [{v: R(1, 2)}, {v: Integer(3)}])


# ---------------------------------------------------------------------------
# Inverse Laplace transforms defined at the origin

INVERSIONS: Final[list[Expr]] = [
    1/(s**2 + s + 1)**2, 1/(4*s**2 + 1)**2, 1/(s*(s**2 + 1)**2), 1/(s**2*(s**2 + 4)**2),
    exp(-s)/(s**2 + s + 1)**2, exp(-s)/(2*s**2 + 3)**3, 1/((s + 1)*(s + 2)), atan(1/s), 1/s**3]


@pytest.mark.parametrize('case', range(len(INVERSIONS)))
def test_inversions(case: int) -> None:
    F = INVERSIONS[case]
    _agree_at(lambda: _call('meijerint', Symbol('inversion'), F, s, t), lambda: _pair(meijerint_inversion(F, s, t)),
              [{t: R(1, 2)}, {t: R(17, 10)}, {t: R(13, 4)}])


def test_inversions_are_defined_at_the_origin() -> None:
    # was nan at t = 0, and at the shift t = 1
    for F, shift in [(INVERSIONS[0], Z), (INVERSIONS[3], Z), (INVERSIONS[4], ONE), (INVERSIONS[6], Z)]:
        found = _call('meijerint', Symbol('inversion'), F, s, t)
        value = _number(found.args[0], {t: shift})
        assert value is not None and abs(value) < 1e-20, (F, found)


# ---------------------------------------------------------------------------
# The steps of the table of G-functions, and a G-function off the principal sheet

STEPS: Final[list[Expr]] = [
    heaviside(x - 2)*(3*x**2 - 12)**R(-1, 2),
    heaviside(2 - x)*(12 - 3*x**2)**R(-1, 2),
    heaviside(3*x**2 - 12)*(3*x**2 - 12)**R(-2, 3),
    heaviside(12 - 3*x**2)*(12 - 3*x**2)**R(-2, 3),
    heaviside(1 - 2*x)*(1 - 2*x)**R(-1, 2),
]


@pytest.mark.parametrize('case', range(len(STEPS)))
def test_rewriting_of_steps(case: int) -> None:
    f = STEPS[case]

    def python() -> Basic:
        found = rewrite_single(f, x)
        if found is None:
            return NONE
        return Tuple(Tuple(*(Tuple(C, power, G) for C, power, G in found[0])), found[1])
    _agree(lambda: _call('meijerint', Symbol('rewrite'), f, x, Symbol('True')), python)


def test_g_functions_off_the_principal_sheet() -> None:
    # log(1 + z) and Gamma(1/3)*(1 + z)**(-1/3) continued once around 0
    turned = 5*exp_polar(2*I*pi)
    for e in (meijerg([1, 1], [], [1], [0], turned), meijerg([R(2, 3)], [], [0], [], turned)):
        found, expected = _number(_call('evalf', e, Integer(15), Tuple()), {}), _number(e, {})
        assert found is not None and expected is not None
        assert abs(found - expected) <= 1e-12*abs(expected), e


# ---------------------------------------------------------------------------
# Poles at root objects

P: Final[Expr] = x**3 - 3*x + 1
ROOT: Final[Expr] = CRootOf(P, 1)
DIVERGENT: Final[list[tuple[Expr, Expr, Expr]]] = [
    (1/P, Z, ONE), (P**-2, Z, ONE), (x/P, Z, ONE), (1/P, Z, ROOT), (P**-2, ROOT, ONE),
    (1/(x**5 - x + 1), Integer(-2), Z), (1/P, Z, IndexedRoot(P, x, 1)),
    # no divergence
    (P/(x + 5), Z, ROOT), (1/(x**2 + 1), ROOT, ONE), (1/P, Integer(2), Integer(3)),
]


def _proof(found: Optional[Divergence]) -> Basic:
    if found is None:
        return NONE
    return Tuple(found.point, Symbol(found.side), Symbol(found.kind), found.condition, Symbol(found.reason))


@pytest.mark.parametrize('case', range(len(DIVERGENT)))
def test_divergence_at_root_objects(case: int) -> None:
    f, lower, upper = DIVERGENT[case]
    _agree(lambda: _call('residues', Symbol('integral_divergence'), f, x, lower, upper, Tuple(), NONE),
           lambda: _proof(integral_divergence(f, (x, lower, upper))))


LOCAL: Final[list[tuple[Expr, str, Expr]]] = [
    (P**2/(P*(x + 5)), '-', ONE), (1/P, '-', ONE), (1/P, '+', ONE), (x/P**3, '-', ONE), (1/(2*P), '+', I),
    (1/(P*(x - b)), '+', ONE)]


@pytest.mark.parametrize('case', range(len(LOCAL)))
def test_local_divergence_at_root_objects(case: int) -> None:
    f, side, direction = LOCAL[case]
    _agree(lambda: _call('residues', Symbol('local_divergence'), f, x, ROOT, direction, Tuple(), Symbol(side)),
           lambda: _proof(local_divergence(f, x, ROOT, side, None, direction)))
