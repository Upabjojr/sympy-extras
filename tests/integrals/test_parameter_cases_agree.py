"""The Rust port of the cases of the real parameters of a definite integral
(sympy-extras#53: ``parameterline``, ``parameterspace``, the cells and the
regions of ``definite``), of ``logarithmic`` (``log(P)*R`` by parts) and of
``elliptickernels`` against the Python on the calls of the Python tests
(``test_parameter_cases.py``, ``test_parameter_regions.py``,
``test_logarithmic_native.py``, ``test_elliptickernels_native.py``). The
numbers of the dummies are not compared."""
from __future__ import annotations

import re
from typing import Optional

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import false, true
from sympy_extras.functions import atan, cos, elliptic_e, elliptic_k, log
from sympy_extras.integrals.definite import conditional_integral, definite_integral
from sympy_extras.integrals.elliptickernels import beta_weight_integral, kernel_antiderivative, kernel_integral
from sympy_extras.integrals.logarithmic import (limit_at_infinity, limit_at_point, logarithm_times_rational,
                                                rational_antiderivative)
from ..conftest import load

rc = load("sympy_extras_rs.core")

t = Symbol('t')
x = Symbol('x')
a = Symbol('a', real=True)
b = Symbol('b', real=True)
s = Symbol('s', positive=True)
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

DEFINITE: list[tuple[Expr, Expr, Expr, list[Basic]]] = [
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
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integral(case: int) -> None:
    f, lower, upper, assumptions = DEFINITE[case]
    variable = x if f.has(x) else t
    found = _rust('definite', [Symbol('integral'), f, variable, lower, upper, Tuple(*assumptions), Tuple()])
    expected = _norm(definite_integral(f, (variable, lower, upper), assumptions or None))
    assert found == expected


CONDITIONAL: list[tuple[Expr, Expr, Expr]] = [
    (1 / (t**2 - a), Integer(0), Integer(1)),
    (log(t**2 - a), Integer(0), Integer(1)),
    (1 / sqrt(t**2 - a), Integer(0), Integer(1)),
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
    for G, sample in ((F, {a: Integer(3)}), (log(t + 1), None), (t * log(t**2 + 1) - t * log(t**2), None),
                      (sqrt(t), None), (log(s * t**2 + 1) / 2 - log(t + 1) + atan(t / s) - log(t) / t, None)):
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


def test_counts() -> None:
    assert len(DEFINITE) == 17 and len(BY_PARTS) == 15 and len(KERNELS) == 10
