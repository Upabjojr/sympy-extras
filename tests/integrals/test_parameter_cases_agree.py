"""The Rust port of the cases of the real parameters of a definite integral
(sympy-extras#53: ``parameterline``, ``parameterspace``, the cells and the
regions of ``definite``), of ``logarithmic`` (``log(P)*R`` by parts) and of
``elliptickernels`` against the Python on the calls of the Python tests
(``test_parameter_cases.py``, ``test_parameter_regions.py``,
``test_logarithmic_native.py``, ``test_elliptickernels_native.py``,
``test_removable_and_isolated.py``). The numbers of the dummies are not
compared."""
from __future__ import annotations

import re
from typing import Optional

import mpmath
import pytest

from sympy_extras.core import EulerGamma, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.logic import Boolean, and_, false, true
from sympy_extras.core.limits import limit
from sympy_extras.core.relational import Ne, eq, ne
from sympy_extras.functions import Ei, Piecewise, Si, atan, cos, elliptic_e, elliptic_k, exp, log, sin
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.integrals.antiderivative import antiderivative, continuous_at, generic_antiderivative
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.integrals.definite import _parameter_cases, conditional_integral, definite_integral
from sympy_extras.integrals.elliptickernels import beta_weight_integral, kernel_antiderivative, kernel_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.logarithmic import (limit_at_infinity, limit_at_point, logarithm_times_rational,
                                                rational_antiderivative)
from ..conftest import load

rc = load("sympy_extras_rs.core")

t = Symbol('t')
x = Symbol('x')
a = Symbol('a', real=True)
b = Symbol('b', real=True)
s = Symbol('s', positive=True)
p, q = Symbol('p'), Symbol('q')
N = Symbol('N', integer=True, positive=True)
NONE = Symbol('NONE')


def _norm(r: object) -> str:
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(r))


def _rust(op: str, args: list[Basic]) -> str:
    try:
        return _norm(rc.logic_call(op, args))
    except NotImplementedError as e:
        if 'not ported' in str(e):
            pytest.skip(str(e)[:100])
        raise


def _python(found: Optional[Basic]) -> str:
    return _norm(NONE if found is None else found)


# -- definite integrals with real parameters (definite_integral)

DEFINITE: list[tuple[Expr, Expr, Expr, list[Boolean]]] = [
    # one parameter: the line of the parameter
    (1 / (t**2 - a), Integer(0), Integer(1), []),
    (1 / (t**2 - a), Integer(0), Integer(2), []),
    (1 / (t**2 - a), Integer(1), oo, []),
    (t / (t**2 - a), Integer(0), Integer(1), []),
    (1 / (t**2 - a)**2, Integer(0), Integer(1), []),
    (1 / (a * t - 1), Integer(0), Integer(1), []),
    (1 / (t**2 + a), Integer(0), Integer(1), []),
    (1 / (t**3 - a), Integer(0), Integer(1), []),
    (1 / (t**2 - a), Integer(0), Integer(1), [a > Rational(1, 2)]),
    (1 / (t**2 - a), Integer(0), Integer(1), [a > 1]),
    (1 / (x**2 - a * x + 1), Integer(0), Integer(1), []),
    # several parameters: the space of the parameters
    (1 / (a * t + b), Integer(0), Integer(1), []),
    (1 / (a * t + b)**2, Integer(0), oo, []),
    # elliptic kernels
    (t * elliptic_k(t), Integer(0), Integer(1), []),
    (elliptic_k(t), Integer(0), Integer(1), []),
    (elliptic_e(t) / sqrt(1 - t), Integer(0), Integer(1), []),
    (elliptic_k(a * t), Integer(0), Integer(1), []),
    # ends with parameters, the orientation of the range (test_parameter_regions.py,
    # test_removable_and_isolated.py)
    (1 / (t**2 - a), Integer(0), b, []),
    (1 / sqrt(t - a), Integer(0), b, []),
    (log(t - a), Integer(0), b, []),
    (1 / sqrt(t), a, b, []),
    (log(t), Integer(0), b, []),
    (log(b - t), Integer(0), b, []),
    # a pole removable at a value of the parameter, on a line of the plane
    (log(t + a) / (t - 1), Integer(0), Integer(2), []),
    (log(t**2 + a) / (t**2 + b), Integer(0), oo, []),
    # a value at a point which a condition leaves out; Ei of a real argument
    ((1 - cos(a * x)) / x**2, Integer(0), Integer(1), []),
    (exp(a * x) * log(x), Integer(0), Integer(1), []),
    (Ei(a * x), Integer(0), Integer(1), []),
    ((exp(a * t) - 1) / t, Integer(0), Integer(1), []),
    # a cubic with one real root for every value of the parameter
    (1 / sqrt(t**3 + t + a), Integer(0), oo, []),
    # its cases in the order of the Python, Legendre's reduction first in the cells of the real root
    (t / sqrt(t**3 + t + a), Integer(0), Integer(1), []),
    # a binomial cubic at its real cube root, the signed divergence at a cut, a cut with a logarithm
    (1 / sqrt(t**3 + a), Integer(0), oo, []),
    (log(t**2 + a) / (t + 1)**3, Integer(0), oo, []),
    (log(t**2 - a * t + 1) / (t + 1)**2, Integer(0), oo, []),
    # an isolated value which the generic value of an integer parameter
    # hides (-4*sin(pi*n)/(n*(n**2 - 4)) is 0), and the plain positive one
    (sin(x)**2 * cos(N * x), -pi, pi, []),
    (sin(x)**2 * cos(s * x), -pi, pi, []),
    # divergent in every cell of the line, but for a removable singularity at an isolated value
    (log(t**2 + a) / t**2, Integer(0), oo, []),
    (sqrt(t**2 + a) / t**2, Integer(0), Integer(1), []),
    (1 / (t * (t + a)), Integer(0), Integer(1), []),
    # a cell in which the integral converges and which has no value is a case with the unevaluated integral (a < 0)
    (sqrt(t**3 + t + a) / (t + 3)**3, Integer(0), oo, []),
    # a wall which the assumptions leave out has no case
    (1 / (x**2 - 1), p, q, [p < q]),
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integral(case: int) -> None:
    f, lower, upper, assumptions = DEFINITE[case]
    variable = x if f.has(x) else t
    found = _rust('definite', [Symbol('integral'), f, variable, lower, upper, Tuple(*assumptions), Tuple()])
    expected = _norm(definite_integral(f, (variable, lower, upper), assumptions or None))
    assert found == expected


# Legendre's reduction first in the cells of a parameter, the binomial cubics beside a monomial
# (test_removable_and_isolated.py, test_elliptickernels_native.py)
LINE_METHODS: list[tuple[Expr, Expr, Expr]] = [
    (sqrt(t**3 - a) / (t + 2)**3, Integer(1), oo),
    (1 / sqrt(t**3 - a), Integer(1), oo),
    (t**2 * sqrt(t**3 - a), Integer(1), oo),
    (sqrt(t**2 - a) / (t + 2)**3, Integer(1), oo),
    (log(t**2 + a) / (t + 2)**2, Integer(1), oo),
    (t / sqrt(t**3 - a), Integer(2), Integer(3)),
    (1 / sqrt(t**3 + t - a), Integer(1), oo),
    (1 / (t**3 - a), Integer(1), oo),
]


@pytest.mark.parametrize('case', range(len(LINE_METHODS)))
def test_line_methods(case: int) -> None:
    f, lower, upper = LINE_METHODS[case]
    found = _rust('definite', [Symbol('helper'), Symbol('line_methods'), f, t, lower, upper, Tuple()])
    line = _parameter_cases(f, t, lower, upper, None)
    expected = NONE if line is None else Tuple(true if line._legendre_first() else false,
                                               Integer(len(line._binomial_cubics())),
                                               true if line._has_half_powers() else false)
    assert found == _python(expected)


def test_an_integral_which_diverges_in_every_cell() -> None:
    # (test_parameter_cases.py: the methods on the whole line are not run for it)
    for f, upper, expected in ((log(t**2 + a) / t**2, oo, True), (1 / (t**2 - a), Integer(1), False)):
        line = _parameter_cases(f, t, Integer(0), upper, None)
        assert line is not None and line.diverges_everywhere() is expected
        found = _rust('definite', [Symbol('helper'), Symbol('line_diverges'), f, t, Integer(0), upper])
        assert found == _python(true if expected else false)


def test_a_wall_on_which_the_integral_diverges() -> None:
    # (test_parameter_regions.py: the wall a = b of log(t**2 + a)/(t**2 + b), divergent for a = b < 0 alone)
    from sympy_extras.integrals.definite import _parameter_regions
    f = log(t**2 + a) / (t**2 + b)
    regions = _parameter_regions(f, t, Integer(0), oo, None)
    assert regions is not None
    by_signs = {state.region.signs: state for state in regions.states}
    expected: dict[str, bool] = {}
    for wall in regions.space.linear_walls():
        position = regions.space.wall_position(wall)
        if position is None or not wall[1].free_symbols:
            continue
        for signs in regions.space.realised:
            if signs[position] != 0 or any(sign == 0 for i, sign in enumerate(signs) if i != position):
                continue
            sides = [by_signs.get(signs[:position] + (side,) + signs[position + 1:]) for side in (1, -1)]
            beside = [sample for side in sides if side is not None for sample in side.region.samples]
            expected[str(Tuple(*[Integer(sign) for sign in signs]))] = regions._diverges_on(wall, signs, beside)
    assert sorted(expected.values()) == [False, True]
    found = rc.logic_call('definite', [Symbol('helper'), Symbol('walls_diverge'), f, t, Integer(0), oo])
    assert {str(cell.args[0]): cell.args[1] == true for cell in found.args} == expected


def test_a_vain_search_for_an_antiderivative_is_made_once() -> None:
    # (test_parameter_regions.py: the regions record the integrand they searched in vain, and the integrator which
    # shares their set does not search it again; a known antiderivative is used all the same)
    from sympy_extras.integrals.definite import _Integrator, _parameter_regions
    f = log(t**2 + a) / (t**2 + b)
    g = 1 / (t**2 + 1)
    regions = _parameter_regions(f, t, Integer(0), oo, None)
    assert regions is not None
    empty = not regions.searched_in_vain
    values = regions._values(regions.states[0].region.samples[0])
    found = regions._antiderivative(values) is not None
    searched = sorted(regions.searched_in_vain, key=str)
    integrator = _Integrator(None)
    integrator.without_antiderivative = regions.searched_in_vain
    steps = [integrator._antiderivative(f, t, Integer(0), oo, 0) is not None,
             integrator._antiderivative(g, t, Integer(0), oo, 0) is not None]
    integrator.without_antiderivative.add(g)
    steps += [integrator._antiderivative(g, t, Integer(0), oo, 0) is not None,
              integrator._antiderivative(g, t, Integer(0), oo, 0, known=atan(t)) is not None]
    expected = Tuple(*([true if empty else false, true if found else false, Tuple(*searched)]
                       + [true if step else false for step in steps]))
    assert (empty, found, searched, steps) == (True, False, [f], [False, True, False, True])
    found_rust = _rust('definite', [Symbol('helper'), Symbol('searched_in_vain'), f, t, Integer(0), oo, g, atan(t)])
    assert found_rust == _python(expected)


CONDITIONAL: list[tuple[Expr, Expr, Expr]] = [
    (1 / (t**2 - a), Integer(0), Integer(1)),
    (log(t**2 - a), Integer(0), Integer(1)),
    (1 / sqrt(t**2 - a), Integer(0), Integer(1)),
    (1 / (t - a), b, Integer(1)),
    (1 / sqrt(t - a), Integer(0), b),
]


@pytest.mark.parametrize('case', range(len(CONDITIONAL)))
def test_conditional_integral(case: int) -> None:
    f, lower, upper = CONDITIONAL[case]
    found = _rust('definite', [Symbol('conditional'), f, t, lower, upper, Tuple()])
    value = conditional_integral(f, t, lower, upper)
    expected = _norm(NONE if value is None else Tuple(value.value, value.condition))
    assert found == expected


# -- log(P)*R by parts (logarithmic)

BY_PARTS: list[Expr] = [
    log(t**2 + s) / (t + 1)**2, log(t**2 - s) / (t + 1)**2, log(t**2 + a) / (t + 1)**2,
    log(a * t**2 + 1) / (t + 1)**2, log(t**3 - a) / (t + 1)**2, log(t**2 - a * t + 1) / (t + 1)**2,
    log(t**2 + a * t + b) / (t + 1)**3, log(t**4 + 1) / (t + 1)**2, log(t**2 - a**2) / (t + 1)**2,
    log(t**2 + a) / t**2, log(t**3 + s) * t**2, log((t + a)**2 * (t**2 + 1)) / (t - 2)**2,
    log(t) / (t + 1), log(t**2 + 1) / (t**2 + 4), log(sqrt(t) + 1) / t**2,
]

SAMPLES: list[Optional[dict[Symbol, Expr]]] = [None, {a: Rational(-3, 2), b: Rational(1, 5)},
                                               {a: Rational(5, 2), b: Integer(3)}]


def _sample(sample: Optional[dict[Symbol, Expr]]) -> Basic:
    return NONE if sample is None else Tuple(*[Tuple(k, v) for k, v in sample.items()])


@pytest.mark.parametrize('case', range(len(BY_PARTS) * len(SAMPLES)))
def test_logarithm_by_parts(case: int) -> None:
    f, sample = BY_PARTS[case // len(SAMPLES)], SAMPLES[case % len(SAMPLES)]
    found = _rust('logarithmic', [Symbol('by_parts'), f, t, _sample(sample)])
    assert found == _python(logarithm_times_rational(f, t, sample))


RATIONAL: list[tuple[Expr, bool, Optional[dict[Symbol, Expr]]]] = [
    (1 / (t**2 + s), True, None), (1 / (t**2 - s), True, None), (1 / (t**2 + a), True, {a: Integer(-2)}),
    (1 / (t**2 + a), True, {a: Integer(2)}), (1 / (t**3 - a), True, {a: Integer(-2)}),
    (1 / (t + a), False, None), (1 / (t**3 + t + a), True, None), (sqrt(t), True, None),
    (1 / (t**2 + a), True, None), (1 / (t + a)**2 + t, False, None),
]


@pytest.mark.parametrize('case', range(len(RATIONAL)))
def test_rational_antiderivative(case: int) -> None:
    f, logarithms, sample = RATIONAL[case]
    found = _rust('logarithmic', [Symbol('rational'), f, t, true if logarithms else false,
                                  _sample(sample)])
    assert found == _python(rational_antiderivative(f, t, logarithms, sample))


def test_limits() -> None:
    F = logarithm_times_rational(log(a * t**2 + 1) / (t + 1)**2, t, {a: Integer(3)})
    assert F is not None
    at_infinity: list[tuple[Expr, Optional[dict[Symbol, Expr]]]] = [
        (F, {a: Integer(3)}), (log(t + 1), None), (t * log(t**2 + 1) - t * log(t**2), None),
        (sqrt(t), None), (log(s * t**2 + 1) / 2 - log(t + 1) + atan(t / s) - log(t) / t, None)]
    for G, sample in at_infinity:
        found = _rust('logarithmic', [Symbol('infinity'), G, t, _sample(sample)])
        assert found == _python(limit_at_infinity(G, t, sample))
    G = t * log(t**2 - a) - sqrt(a) * log(t - sqrt(a))
    for direction in ('+', '-'):
        found = _rust('logarithmic', [Symbol('point'), G, t, sqrt(a), Symbol(direction),
                                      _sample({a: Rational(1, 2)})])
        assert found == _python(limit_at_point(G, t, sqrt(a), direction, {a: Rational(1, 2)}))
    found = _rust('logarithmic', [Symbol('point'), log(t - 1) / (t - 1), t, Integer(1), Symbol('+'), Tuple()])
    assert found == _python(limit_at_point(log(t - 1) / (t - 1), t, Integer(1), '+', {}))


# -- elliptic kernels (elliptickernels)

KERNELS: list[Expr] = [
    elliptic_k(t), elliptic_e(t), t * elliptic_k(t), t**3 * elliptic_e(t) - 2 * elliptic_k(t),
    (t**2 + 1) * elliptic_k(a * t), elliptic_e(-3 * t) + t * elliptic_k(-3 * t),
    elliptic_k(t) / t, elliptic_k(t**2), elliptic_k(t) * elliptic_e(t), elliptic_k(t) + elliptic_e(2 * t),
]


@pytest.mark.parametrize('case', range(len(KERNELS)))
def test_kernel_antiderivative(case: int) -> None:
    f = KERNELS[case]
    found = _rust('elliptickernels', [Symbol('antiderivative'), f, t])
    assert found == _python(kernel_antiderivative(f, t))


KERNEL_INTEGRALS: list[tuple[Expr, Expr, Expr]] = [
    (elliptic_k(t), Integer(0), Integer(1)), (elliptic_e(t), Integer(0), Integer(1)),
    (t * elliptic_k(t), Integer(0), Integer(1)), (elliptic_k(t), Integer(0), oo),
    (elliptic_k(t) / t, Integer(0), Integer(1)), (t**2 * elliptic_k(t), Integer(0), Integer(1)),
    (elliptic_k(a * t), Integer(0), Integer(1)), (elliptic_e(t), Integer(-1), Rational(1, 2)),
]


@pytest.mark.parametrize('case', range(len(KERNEL_INTEGRALS)))
def test_kernel_integral(case: int) -> None:
    f, lower, upper = KERNEL_INTEGRALS[case]
    found = _rust('elliptickernels', [Symbol('integral'), f, t, lower, upper])
    assert found == _python(kernel_integral(f, t, lower, upper))


BETA: list[tuple[Expr, Expr, Expr]] = [
    (elliptic_e(t) / sqrt(1 - t), Integer(0), Integer(1)), (elliptic_k(t) / sqrt(1 - t), Integer(0), Integer(1)),
    (3 * t * elliptic_e(t), Integer(0), Integer(1)), (elliptic_k(t) / sqrt(t), Integer(0), Integer(1)),
    (elliptic_e(t) / sqrt(1 - t), Integer(0), Rational(1, 2)), (elliptic_e(2 * t) / sqrt(1 - t), Integer(0), Integer(1)),
    (t**2 * elliptic_k(t), Integer(0), Integer(1)),
]


@pytest.mark.parametrize('case', range(len(BETA)))
def test_beta_weight_integral(case: int) -> None:
    f, lower, upper = BETA[case]
    found = _rust('elliptickernels', [Symbol('beta'), f, t, lower, upper])
    assert found == _python(beta_weight_integral(f, t, lower, upper))


def test_half_angle() -> None:
    # 1/sqrt(a - cos(t)) over (0, pi) at the half angle, under a > 1
    f = 1 / sqrt(a - cos(t))
    found = _rust('definite', [Symbol('integral'), f, t, Integer(0), pi, Tuple(), Tuple()])
    assert found == _norm(definite_integral(f, (t, 0, pi)))


# -- antiderivatives by parts with a parameter of either sign (antiderivative)

ANTIDERIVATIVES: list[Expr] = [
    exp(a * t) * log(t), t * exp(a * t) * log(t), Ei(a * t), t * Ei(a * t), Si(a * t), Ei(a * t + b),
    exp(2 * t) * Ei(a * t),
]


@pytest.mark.parametrize('case', range(len(ANTIDERIVATIVES)))
def test_antiderivative_with_a_real_parameter(case: int) -> None:
    f = ANTIDERIVATIVES[case]
    found = _rust('antiderivative', [Symbol('antiderivative'), f, t])
    assert found == _python(antiderivative(f, t, None))


def test_generic_antiderivative_and_continuity() -> None:
    F = Piecewise((exp(a * t) / a, ne(a, 0)), (t, true))
    assert _rust('antiderivative', [Symbol('generic'), F, t]) == _python(generic_antiderivative(F, t))
    for point in (Integer(1), Integer(0)):
        for generic in (False, True):
            op = 'continuous_generic' if generic else 'continuous'
            found = _rust('antiderivative', [Symbol(op), Ei(a * t), t, point])
            expected = true if continuous_at(Ei(a * t), t, point, None, generic) else false
            assert found == _python(expected), (point, generic)


# -- Ei of a real multiple of the variable (leading terms, series, hyperexpand)

def test_ei_of_a_real_argument() -> None:
    q = Symbol('q', positive=True)
    m = Symbol('m', negative=True)
    for e, d in ((Ei(a * x) - log(x), '+'), (Ei(q * x) - log(x), '+'), (Ei(m * x) - log(x), '+'),
                 (Ei(a * x) - log(x) + (1 - exp(a * x)) / x, '+'), (Ei(a * x) - log(-x), '-'),
                 (Ei(-x) - log(-x), '-'), (Ei(a * x**2) - 2 * log(-x), '-')):
        found = _rust('series', [Symbol('limit'), e, x, Integer(0), Symbol(d)])
        assert found == _norm(limit(e, x, 0, d)), (e, d)
    assert _norm(limit(Ei(a * x) - log(x), x, 0, '+')) == _norm(log(abs(a)) + EulerGamma)
    for symbol in (a, m, q):
        e = hyper((1, 1), (2, 2), symbol)
        found = _rust('hyperexpand', [e, false, Symbol('default'), Symbol('NONE')])
        assert found == _norm(hyperexpand(e)), symbol


def test_counts() -> None:
    assert len(DEFINITE) == 41 and len(BY_PARTS) == 15 and len(KERNELS) == 10 and len(LINE_METHODS) == 8


def test_the_exceptional_points_of_a_value_are_cases() -> None:
    # (test_removable_and_isolated.py; the bug: the values of the cells -8 < a < 0 and a > 1 held off
    # a = 10 - 6*sqrt(3) and a = 10 + 6*sqrt(3), the reduction sending the pole -2 to infinity there, and the
    # integral had no value at the two points: they are cases of their own, each before its cell)
    f = sqrt(t**3 - a) / (t + 2)**3
    value = rc.logic_call('definite', [Symbol('integral'), f, t, Integer(1), oo, Tuple(), Tuple()])
    assert isinstance(value, Piecewise)
    low, high = 10 - 6 * sqrt(3), 10 + 6 * sqrt(3)
    conditions = [pair.args[1] for pair in value.args]
    assert conditions[:-1] == [a < -8, eq(a, -8), eq(a, low), and_(a > -8, a < 0), eq(a, 0), and_(a > 0, a < 1),
                               eq(a, 1), eq(a, high), a > 1], conditions
    assert not value.atoms(Ne)
    assert not any(isinstance(pair.args[0], (Integral, Piecewise)) for pair in value.args[:-1])
    for number in (low, high, Integer(-27), Integer(-8), Integer(-4), Integer(0), Rational(1, 2), Integer(1),
                   Integer(8), Integer(40)):
        with mpmath.workdps(40):
            exact = numeric_value(number, 200)
            assert exact is not None
            c = mpmath.mpf(exact.real)
            # (in w = 1/sqrt(u), where the integrand is analytic at the infinite end w = 0; a node at the root
            # of the cubic when it is in the range)
            nodes = [mpmath.mpf(0)] + ([1 / mpmath.sqrt(mpmath.cbrt(c))] if c > 1 else []) + [mpmath.mpf(1)]
            expected = mpmath.quad(lambda w: 2 * mpmath.sqrt(mpmath.mpc(w**-6 - c)) / (w**-2 + 2)**3 / w**3, nodes)
            found = numeric_value(value.subs(a, number), 200)
            assert found is not None and abs(found - expected) < mpmath.mpf(10)**(-30), (number, found, expected)
