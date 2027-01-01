"""Regression tests for the findings of sympy/sympy#32193 on the tower and
the driver of the Risch algorithm (items RR1-RR14, group A), named by
their number there. The antiderivatives are differentiated and compared
with the integrand at real points on both sides of the cuts and at complex
points; the items which this package never had are kept as guards."""
from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional, Sequence

import sympy_extras
from sympy_extras.core import E, Expr, I, Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import to_complex
from sympy_extras.functions import exp, log
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral, laurent_series,
                                                recognize_derivative, recognize_log_derivative, risch_integrate)
from sympy_extras.integrals.risch.tower import TowerPoly

x, y, z, t = (Symbol(name) for name in 'xyzt')
R = Rational
one = Integer(1)

REAL: Sequence[Expr] = (R(-17, 7), Integer(-2), R(-1, 2), R(3, 10), Integer(1), R(9, 4))
COMPLEX: Sequence[Expr] = (R(2, 5) + R(7, 10) * I, -2 + I / 2, R(-7, 2) - I / 5, R(-1, 10) - I / 3)


def _at(e: Expr, point: dict[Basic, Basic]) -> Expr:
    value = e.subs(point)
    assert isinstance(value, Expr)
    return value


def _check(f: Expr, F: Optional[Expr], values: Optional[dict[Basic, Basic]] = None,
           points: Sequence[Expr] = (*REAL, *COMPLEX)) -> None:
    """``F' == f`` at the points, at the values of the parameters; ``F``
    elementary."""
    assert F is not None and not F.has(NonElementaryIntegral), (f, F)
    at = values or {}
    f, dF = _at(f, at), _at(F, at).diff(x)
    compared = 0
    for point in points:
        try:
            expected = to_complex(_at(f, {x: point}))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        found = to_complex(_at(dF, {x: point}))
        assert abs(found - expected) < 1e-9 * (1 + abs(expected)), (f, F, point, found, expected)
        compared += 1
    assert compared >= 4


def P(e: Expr, gen: Expr = x) -> TowerPoly:
    return TowerPoly.from_expr(e, gen)


# ---------------------------------------------------------------------------
# RR1: exponentials of integer multiples of a shifted argument

def test_RR1_multiples_of_a_shifted_argument() -> None:
    # SymPy replaced exp(p**2*a) by the value meant for exp(p*a) (the key of
    # the substitution was exp(p*exparg)): exp(4*x + 4) became exp(2)*exp(x)
    for f in (exp(x) + exp(x + 1) + exp(2 * x + 2) + exp(4 * x + 4),
              exp(x) + exp(-x - 1) + exp(-2 * x - 2) + exp(-4 * x - 4),
              (exp(x) + exp(x + 1) + exp(4 * x + 4)) / (exp(2 * x + 2) + 1),
              x * exp(x) + exp(1 / x) / x**2 + (1 - 1 / x**2) * exp(x + 1 / x) + (2 - 2 / x**2) * exp(2 * x + 2 / x)
              + (4 - 4 / x**2) * exp(4 * x + 4 / x)):
        _check(f, risch_integrate(f, x))
    g = exp(x) + exp(x + y) + exp(2 * x + 2 * y) + exp(4 * x + 4 * y)
    _check(g, risch_integrate(g, x), {y: R(7, 5)})


def test_RR1_restart_and_no_base_member() -> None:
    # the restart branch had the same key: an endless loop for the first,
    # a wrong answer for the second; with no member of factor 1 nothing was
    # replaced and the third raised NotImplementedError
    for f in (exp(x) + exp(x + 1) + exp(R(3, 2) * (x + 1)),
              exp(x) + exp(x / 2 + 1) + exp(x + 2) + exp(2 * x + 4),
              exp(x) + exp(2 * x + 2) + exp(3 * x + 3),
              exp(x) + exp(-x - 1) + exp(2 * x + 2) + exp(-4 * x - 4),
              exp(-x) + exp(-x - 1) + exp(x / 3 + R(1, 3))):
        _check(f, risch_integrate(f, x))
        _check(f, indefinite_integral(f, x))


# ---------------------------------------------------------------------------
# RR2: E next to exp(1/2)

def test_RR2_dependent_exponential_constants() -> None:
    # SymPy took E and exp(1/2) for independent generators: PolynomialError
    # for the first three, a false NonElementaryIntegral for the others
    h = R(1, 2)
    for f in (exp(h) / (E + exp(x)), exp(x + h) / (exp(x + 1) + 1)**2, exp(R(1, 3)) / (E + exp(x))**2,
              ((exp(-1 / x) + exp(1 / (3 * x) - R(1, 3))) / (exp(2 + 2 / (3 * x)) + 1)).diff(x),
              (x * exp(h) + 1) * exp(x) / E, (x * exp(R(1, 3)) + 1) * exp(x) / E,
              (x * exp(h) + 1) * exp(x) * exp(-2),
              (exp(-x**2 - x) + exp(-x**2 - x - 1) + exp(x**2 / 3 + x / 3 + R(1, 3))
               + exp(3 * x**2 + 3 * x + 6)).diff(x)):
        _check(f, risch_integrate(f, x))


# ---------------------------------------------------------------------------
# RR4: the logarithm of a power

def test_RR4_log_of_a_power_off_the_positive_reals() -> None:
    # log(x**(3/2)) was rewritten 3*log(x)/2, which differs from it by
    # -2*pi*I for x < 0: the answer 3*x*log(x)**2/2 - 3*x*log(x) + 3*x had
    # F' - f == -2*pi*I at x == -2
    for f in (log(x) * log(x**R(3, 2)), log(x**R(3, 2)) * log(x**R(5, 2)),
              log(x + 1) * log((x + 1)**R(3, 2)) / (x + 1), log(x**R(3, 2))**2, log(x) * log(x**R(-3, 2)),
              log(x**R(3, 2)) ** 2 / x, log(log(x)**R(3, 2)) / x):
        _check(f, risch_integrate(f, x))
        _check(f, indefinite_integral(f, x))
    # a symbolic exponent: log(x**y) == y*log(x) only for some x
    f = log(x) * log(x**y)
    for value in (R(3, 2), R(-5, 2), R(7, 3)):
        _check(f, risch_integrate(f, x), {y: value})


def test_RR4_answer_in_the_logarithms_of_the_integrand() -> None:
    # the branch constant log(x**(3/2)) - 3*log(x)/2 cancels against the
    # other terms: the answer is written in log(x**(3/2)) alone
    F = risch_integrate(log(x**R(3, 2))**2, x)
    assert not F.has(log(x)) and F.has(log(x**R(3, 2)))
    assert risch_integrate(log(x**y), x).has(log(x**y))
    # rational exponents in (-1, 1]: the rewrite b*log(a) is exact, no
    # branch constant
    assert DifferentialExtension(log(x**R(1, 2))**2, x).power_branches == []
    assert len(DifferentialExtension(log(x) * log(x**R(3, 2)), x).power_branches) == 1


def test_RR4_nonelementary_off_the_positive_reals() -> None:
    # log(x**(5/2))/log(x) is 5/2 only where x**(5/2) has no branch jump;
    # elsewhere 5/2 + 2*pi*I*k/log(x), whose integral needs li(x): the
    # answer 5*x/2 was wrong for x < 0
    f = log(x**R(5, 2)) / log(x)
    assert isinstance(risch_integrate(f, x), NonElementaryIntegral)
    F = indefinite_integral(f, x)
    assert F is not None and not F.has(NonElementaryIntegral)
    _check(f, F, points=(Integer(-2), R(-1, 2), Integer(3), R(2, 5) + R(7, 10) * I, -2 + I / 2, R(-7, 2) - I / 5))


# ---------------------------------------------------------------------------
# RR5, RR6, RR9: the recognizers and the Laurent series

def test_RR5_recognize_log_derivative() -> None:
    # SymPy dropped the polynomial part and did not reject multiple poles
    DE = DifferentialExtension.manual([P(one)])
    false: list[tuple[Expr, Expr]] = [(one, x**2), (2 * x + 1, x**2), (one, x**3), (x + 1, x), (one, one),
                                      (x, one), (one, 2 * x)]
    for a, d in false:
        assert recognize_log_derivative(P(a), P(d), DE) is False, (a, d)
    true: list[tuple[Expr, Expr]] = [(one, x), (Integer(2), x), (Integer(-3), x), (2 * x, x**2 + 1)]
    for a, d in true:
        assert recognize_log_derivative(P(a), P(d), DE) is True, (a, d)
    DE = DifferentialExtension.manual([P(one), P(1 / x, t)])
    assert recognize_log_derivative(P(one, t), P(x * t**2, t), DE) is False
    assert recognize_log_derivative(P(one, t), P(x * t, t), DE) is True


def test_RR6_laurent_series_keeps_a_symbol_z() -> None:
    # SymPy's differential indeterminates were Symbol('z'), Symbol('z0'):
    # the factor z of the numerator was lost
    DE = DifferentialExtension.manual([P(one)])
    for c in (z, Symbol('z0'), y):
        delta_a, delta_d, H = laurent_series(P(c), P(x**2 * (x + 1)), P(x), 2, DE)
        assert (delta_a.as_expr() / delta_d.as_expr() - (c / x**2 - c / x)).cancel() == 0
        assert [h.as_expr() for h in H] == [c, -c]


def test_RR9_recognize_derivative_contents_and_parameters() -> None:
    # IndexError for a denominator with numeric content, UnificationFailed
    # for a symbolic coefficient in SymPy
    DE = DifferentialExtension.manual([P(one)])
    true: list[tuple[Expr, Expr]] = [(one, x**2), (one, 2 * x**2), (x, Integer(2)), (y, x**2), (y, (x - y)**2)]
    for a, d in true:
        assert recognize_derivative(P(a), P(d), DE) is True, (a, d)
    false: list[tuple[Expr, Expr]] = [(one, x), (Integer(3), 2 * x), (one, x * (x + 1))]
    for a, d in false:
        assert recognize_derivative(P(a), P(d), DE) is False, (a, d)
    delta_a, delta_d, H = laurent_series(P(one), P((x - y)**2 * (x + 1)), P(x - y), 2, DE)
    expected = 1 / ((y + 1) * (x - y)**2) - 1 / ((y + 1)**2 * (x - y))
    assert (delta_a.as_expr() / delta_d.as_expr() - expected).cancel() == 0
    DE = DifferentialExtension.manual([P(one), P(1 / x, t)])
    assert recognize_derivative(P(one, t), P(x**2, t), DE) is True


# ---------------------------------------------------------------------------
# RR13: the tower does not depend on the hash seed

_RR13_CODE = '''
from sympy_extras.core import symbols
from sympy_extras.functions import exp
from sympy_extras.integrals.risch.risch import risch_integrate, DifferentialExtension
x = symbols('x')
print(DifferentialExtension(exp(x) + exp(-x/2), x).extargs)
print(DifferentialExtension(exp(x) + exp(-x - 1) + exp(2*x + 2) + exp(-4*x - 4), x).extargs)
print(risch_integrate(exp(x) + exp(-x - 1) + exp(2*x + 2) + exp(-4*x - 4), x))
'''


def test_RR13_tower_independent_of_the_hash_seed() -> None:
    # SymPy built exp(x) + exp(-x/2) on exp(x/2) or exp(-x/2) from one hash
    # seed to another (the order of a set)
    package = os.path.dirname(os.path.dirname(os.path.abspath(sympy_extras.__file__)))
    outputs = []
    for seed in ('0', '1'):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=package)
        outputs.append(subprocess.run([sys.executable, '-c', _RR13_CODE], env=env, capture_output=True,
                                      check=True, text=True).stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0].splitlines()[0] == '[x/2]'


# ---------------------------------------------------------------------------
# RR14: the extension of the caller

def test_RR14_extension_left_at_its_level() -> None:
    # SymPy left the extension at its lowest level, and a second call with
    # it raised (here ValueError from a division in the wrong generator)
    f = x * exp(x) + log(x)
    DE = DifferentialExtension(f, x)
    level, top = DE.level, DE.t
    first = risch_integrate(f, x, extension=DE)
    assert (DE.level, DE.t) == (level, top)
    assert risch_integrate(f, x, extension=DE) == first
    _check(f, first, points=(R(3, 10), Integer(1), R(9, 4), R(2, 5) + R(7, 10) * I))
    DE.decrement_level()
    DE.set_level(-1)
    assert (DE.level, DE.t) == (level, top)
