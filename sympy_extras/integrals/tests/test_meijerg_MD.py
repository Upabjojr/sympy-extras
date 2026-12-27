"""Tests of the integrals through series of exponentials
(:mod:`sympy_extras.integrals.meijer_series`): the values against known
closed forms ([GR] 3.411, 3.523, 3.551, 4.231; DLMF 25.5, 25.11, 25.14)
and against mpmath's quadrature of independently written integrands, at
several values of the parameters, the non-generic ones included; the
conditions at the same values; the integrands which must be refused."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_value
from sympy_extras.core import Catalan, Dummy, I, Integer, Rational, S, Symbol, pi
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, true
from sympy_extras.functions import cos, cosh, exp, log, sin, sinh, sqrt, tan, tanh
from sympy_extras.functions.special.delta_functions import heaviside
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.functions.special.zeta_functions import dirichlet_eta, polylog, zeta
from sympy_extras.integrals.meijer_series import (dirichlet_beta_value, exponential_series, lerch_sum,
                                                  meijerint_series, series_sum, zeta_mellin_transform)

x = Symbol('x', positive=True)
s = Symbol('s', positive=True)
b = Symbol('b', positive=True)
a = Symbol('a', positive=True)
sr = Symbol('s', real=True)

Oracle = Callable[[mpmath.mpf, dict[str, mpmath.mpf]], mpmath.mpc]


def _mp(v: Expr) -> mpmath.mpf:
    p, q = v.as_numer_denom()
    return mpmath.mpf(int(p)) / int(q)


def _numeric(e: Expr, values: dict[Symbol, Expr]) -> complex:
    found = reliable_value(e, 20, values)
    assert found is not None
    return complex(found)


def _quadrature(oracle: Oracle, values: dict[Symbol, Expr], jumps: tuple[int, ...] = ()) -> complex:
    """The integral over ``(0, oo)`` by mpmath's tanh-sinh quadrature in
    ``u = x**(1/3)`` (which smooths the powers of ``x`` at 0), the jumps of
    the integrand (in ``x``) as subdivision points."""
    with mpmath.workdps(30):
        named = {str(symbol): _mp(v) for symbol, v in values.items()}
        points = sorted({mpmath.mpf(0), mpmath.mpf(1), mpmath.mpf(2), mpmath.mpf(3)}
                        | {mpmath.cbrt(j) for j in jumps})
        return complex(mpmath.quad(lambda u: 3 * u**2 * oracle(u**3, named), points + [mpmath.inf]))


def _holds(condition: Boolean, values: dict[Symbol, Expr]) -> bool:
    return isinstance(condition.subs(values), BooleanTrue)


def _close(u: complex, v: complex, tolerance: float = 1e-12) -> bool:
    return abs(u - v) <= tolerance * max(1.0, abs(v))


def _integral(f: Expr) -> tuple[Expr, Boolean]:
    found = meijerint_series(f, x)
    assert found is not None
    return found


def _check(f: Expr, oracle: Oracle, samples: list[dict[Symbol, Expr]], expected: Optional[Expr] = None,
           tolerance: float = 1e-12, jumps: tuple[int, ...] = ()) -> tuple[Expr, Boolean]:
    """The value of ``f`` over ``(0, oo)`` equal to ``expected`` (when given)
    and to the quadrature at every sample, where its condition holds."""
    value, condition = _integral(f)
    for values in samples:
        assert _holds(condition, values), (condition, values)
        closed = _numeric(value, values)
        assert _close(closed, _quadrature(oracle, values, jumps), tolerance), (f, value, values)
        if expected is not None:
            assert _close(closed, _numeric(expected, values)), (value, expected)
    return value, condition


# ---------------------------------------------------------------------
# The targets of the task
# ---------------------------------------------------------------------

def test_sech() -> None:
    value, condition = _check(1 / cosh(x), lambda t, p: 1 / mpmath.cosh(t), [{}])
    assert value == pi / 2 and condition is true


def test_x_over_sinh() -> None:
    value, condition = _check(x / sinh(x), lambda t, p: t / mpmath.sinh(t) if t else mpmath.mpf(1), [{}])
    assert value == pi**2 / 4 and condition is true


def test_bose_einstein_mellin() -> None:
    oracle: Oracle = lambda t, p: t**(p['s'] - 1) / mpmath.expm1(t)
    samples: list[dict[Symbol, Expr]] = [{s: Rational(3, 2)}, {s: Integer(2)}, {s: Rational(7, 3)}, {s: Integer(4)}]
    value, condition = _check(x**(s - 1) / (exp(x) - 1), oracle, samples)
    assert value == gamma(s) * zeta(s)
    assert condition == (s > 1)
    # s = 1/2: the integral diverges at 0 and the condition says so
    assert isinstance(condition.subs(s, Rational(1, 2)), BooleanFalse)


def test_fermi_dirac_x() -> None:
    value, condition = _check(x / (exp(x) + 1), lambda t, p: t / (mpmath.exp(t) + 1), [{}])
    assert value == pi**2 / 12 and condition is true


# ---------------------------------------------------------------------
# Mellin transforms with zeta factors
# ---------------------------------------------------------------------

def test_eta_mellin() -> None:
    oracle: Oracle = lambda t, p: t**(p['s'] - 1) / (mpmath.exp(t) + 1)
    samples: list[dict[Symbol, Expr]] = [{s: Rational(1, 2)}, {s: Integer(1)}, {s: Integer(2)}, {s: Rational(7, 3)}]
    value, condition = _check(x**(s - 1) / (exp(x) + 1), oracle, samples)
    assert value == gamma(s) * dirichlet_eta(s) and condition is true


def test_beta_mellin() -> None:
    # 2*gamma(s)*beta(s): pi/2 at 1, 2*Catalan at 2, pi**3/8 at 3
    oracle: Oracle = lambda t, p: t**(p['s'] - 1) / mpmath.cosh(t)
    samples: list[dict[Symbol, Expr]] = [{s: Rational(1, 2)}, {s: Integer(1)}, {s: Integer(2)}, {s: Integer(3)},
                                         {s: Rational(5, 2)}]
    value, condition = _check(x**(s - 1) / cosh(x), oracle, samples)
    assert condition is true
    for n, known in ((1, pi / 2), (2, 2 * Catalan), (3, pi**3 / 8)):
        assert _close(_numeric(value, {s: Integer(n)}), _numeric(known, {}))
    assert _close(_numeric(value, {s: Rational(5, 2)}),
                  _numeric(2 * gamma(Rational(5, 2)) * dirichlet_beta_value(Rational(5, 2)), {}))


def test_zeta_mellin_transform() -> None:
    t = Symbol('t')
    found = zeta_mellin_transform(1 / (exp(x) - 1), x, t)
    assert found is not None
    assert found[0] == gamma(t) * zeta(t)
    assert isinstance(found[1].subs(t, Rational(3, 2)), BooleanTrue)
    assert isinstance(found[1].subs(t, Rational(1, 2)), BooleanFalse)
    found = zeta_mellin_transform(1 / sinh(x), x, t)
    assert found is not None
    for v in (Rational(3, 2), Integer(2), Rational(9, 2)):
        assert isinstance(found[1].subs(t, v), BooleanTrue)
        numeric = _quadrature(lambda u, p: u**(p['t'] - 1) / mpmath.sinh(u), {t: v})
        assert _close(_numeric(found[0], {t: v}), numeric)
        assert _close(_numeric(found[0], {t: v}), _numeric(2 * (1 - 2**(-v)) * gamma(v) * zeta(v), {}))
    found = zeta_mellin_transform(log(1 + exp(-x)), x, t)
    assert found is not None
    assert found[0] == gamma(t) * dirichlet_eta(t + 1)
    for v in (Rational(1, 3), Integer(1), Integer(3)):
        numeric = _quadrature(lambda u, p: u**(p['t'] - 1) * mpmath.log(1 + mpmath.exp(-u)), {t: v})
        assert _close(_numeric(found[0], {t: v}), numeric)


def test_real_exponent_condition() -> None:
    found = meijerint_series(x**(sr - 1) / (exp(x) - 1), x)
    assert found is not None
    assert found[0] == gamma(sr) * zeta(sr)
    assert found[1] == (sr > 1)


# ---------------------------------------------------------------------
# Factors with poles of higher order: Abel's sums
# ---------------------------------------------------------------------

def test_sech_squared() -> None:
    # the series of the termwise integrals, sum((-1)**k*2), diverges: Abel's sum
    value, condition = _check(1 / cosh(x)**2, lambda t, p: 1 / mpmath.cosh(t)**2, [{}])
    assert value == 1 and condition is true


def test_x_squared_sech_squared() -> None:
    value, _ = _check(x**2 / cosh(x)**2, lambda t, p: t**2 / mpmath.cosh(t)**2, [{}])
    assert value == pi**2 / 12


def test_x_squared_over_sinh_squared() -> None:
    value, _ = _check(x**2 / sinh(x)**2, lambda t, p: (t / mpmath.sinh(t))**2 if t else mpmath.mpf(1), [{}])
    assert value == pi**2 / 6


def test_double_pole_mellin() -> None:
    oracle: Oracle = lambda t, p: t**(p['s'] - 1) / mpmath.expm1(t)**2
    samples: list[dict[Symbol, Expr]] = [{s: Rational(5, 2)}, {s: Integer(3)}, {s: Rational(9, 2)}]
    value, condition = _check(x**(s - 1) / (exp(x) - 1)**2, oracle, samples)
    assert expand(value - gamma(s) * (zeta(s - 1) - zeta(s))) == 0
    assert isinstance(condition.subs(s, Integer(2)), BooleanFalse)


# ---------------------------------------------------------------------
# Rests with parameters
# ---------------------------------------------------------------------

def test_cos_over_cosh() -> None:
    oracle: Oracle = lambda t, p: mpmath.cos(p['b'] * t) / mpmath.cosh(t)
    samples: list[dict[Symbol, Expr]] = [{b: Rational(1, 3)}, {b: Integer(1)}, {b: Integer(2)}, {b: Rational(7, 2)}]
    value, condition = _check(cos(b * x) / cosh(x), oracle, samples, pi / (2 * cosh(pi * b / 2)))
    assert value == pi / (2 * cosh(pi * b / 2)) and condition is true


def test_cosh_over_cosh() -> None:
    oracle: Oracle = lambda t, p: mpmath.cosh(p['b'] * t) / mpmath.cosh(t)
    samples: list[dict[Symbol, Expr]] = [{b: Rational(1, 3)}, {b: Rational(1, 2)}, {b: Rational(9, 10)}]
    value, condition = _check(cosh(b * x) / cosh(x), oracle, samples, pi / (2 * cos(pi * b / 2)))
    # divergent from b = 1 on
    assert isinstance(condition.subs(b, Integer(1)), BooleanFalse)
    assert isinstance(condition.subs(b, Integer(2)), BooleanFalse)


def test_sinh_over_sinh() -> None:
    oracle: Oracle = lambda t, p: mpmath.sinh(p['b'] * t) / mpmath.sinh(t) if t else p['b']
    samples: list[dict[Symbol, Expr]] = [{b: Rational(1, 5)}, {b: Rational(1, 2)}, {b: Rational(4, 5)}]
    _check(sinh(b * x) / sinh(x), oracle, samples, pi * tan(pi * b / 2) / 2)


def test_sin_over_bose() -> None:
    oracle: Oracle = lambda t, p: mpmath.sin(p['b'] * t) / mpmath.expm1(t)
    samples: list[dict[Symbol, Expr]] = [{b: Rational(1, 4)}, {b: Integer(1)}, {b: Rational(5, 2)}]
    expected = pi * cosh(pi * b) / (2 * sinh(pi * b)) - 1 / (2 * b)
    _check(sin(b * x) / (exp(x) - 1), oracle, samples, expected)


def test_sin_over_fermi() -> None:
    oracle: Oracle = lambda t, p: mpmath.sin(p['b'] * t) / (mpmath.exp(t) + 1)
    samples: list[dict[Symbol, Expr]] = [{b: Rational(1, 4)}, {b: Integer(1)}, {b: Integer(3)}]
    _check(sin(b * x) / (exp(x) + 1), oracle, samples, 1 / (2 * b) - pi / (2 * sinh(pi * b)))


def test_shifted_lerch() -> None:
    # gamma(s)*lerchphi(-1, s, a)
    oracle: Oracle = lambda t, p: t**(p['s'] - 1) * mpmath.exp(-p['a'] * t) / (1 + mpmath.exp(-t))
    samples: list[dict[Symbol, Expr]] = [{s: Rational(5, 2), a: Rational(1, 3)}, {s: Rational(1, 2), a: Rational(7, 3)},
                                         {s: Integer(1), a: Integer(2)}, {s: Integer(2), a: Rational(1, 2)}]
    value, condition = _check(x**(s - 1) * exp(-a * x) / (1 + exp(-x)), oracle, samples)
    assert condition is true
    for values in samples:
        sv, av = _mp(values[s]), _mp(values[a])
        assert _close(_numeric(value, values), complex(mpmath.gamma(sv) * mpmath.lerchphi(-1, sv, av)))


def test_rate_of_the_series_symbolic() -> None:
    # exp(a*x) with a > 0 symbolic: y = exp(-a*x)
    oracle: Oracle = lambda t, p: t / (mpmath.exp(p['a'] * t) + 1)
    samples: list[dict[Symbol, Expr]] = [{a: Rational(1, 2)}, {a: Integer(3)}]
    _check(x / (exp(a * x) + 1), oracle, samples, pi**2 / (12 * a**2))


# ---------------------------------------------------------------------
# Logarithms, polylogarithms and other denominators
# ---------------------------------------------------------------------

def test_logarithms() -> None:
    value, _ = _check(log(1 - exp(-x)), lambda t, p: mpmath.log(-mpmath.expm1(-t)), [{}])
    assert value == -pi**2 / 6
    value, _ = _check(log(1 + exp(-x)), lambda t, p: mpmath.log(1 + mpmath.exp(-t)), [{}])
    assert value == pi**2 / 12
    value, _ = _check(x * log(1 - exp(-2 * x)), lambda t, p: t * mpmath.log(-mpmath.expm1(-2 * t)), [{}])
    assert value == -zeta(3) / 4
    # log(exp(x) - 1) = x + log(1 - exp(-x))
    value, _ = _check(exp(-2 * x) * log(exp(x) - 1), lambda t, p: mpmath.exp(-2 * t) * mpmath.log(mpmath.expm1(t)), [{}])
    assert value == Rational(-1, 2)


def test_polylogarithm() -> None:
    value, _ = _check(polylog(2, -exp(-x)), lambda t, p: mpmath.polylog(2, -mpmath.exp(-t)), [{}])
    assert value == -3 * zeta(3) / 4


def test_roots_of_unity() -> None:
    oracle: Oracle = lambda t, p: t / (mpmath.exp(2 * t) + mpmath.exp(t) + 1)
    value, _ = _check(x / (exp(2 * x) + exp(x) + 1), oracle, [{}])
    assert not value.has(I)
    oracle = lambda t, p: t / (mpmath.exp(t) + mpmath.exp(-t) + 1)
    value, _ = _check(x / (exp(x) + exp(-x) + 1), oracle, [{}])
    assert not value.has(I)


def test_pole_off_the_unit_circle() -> None:
    value, _ = _check(x / (2 * exp(x) - 1), lambda t, p: t / (2 * mpmath.exp(t) - 1), [{}])
    assert _close(_numeric(value, {}), _numeric(pi**2 / 12 - log(2)**2 / 2, {}))


def test_hyperbolic_combinations() -> None:
    value, _ = _check(1 - tanh(x), lambda t, p: 1 - mpmath.tanh(t), [{}])
    assert value == log(2)
    value, _ = _check(x * exp(-x) * tanh(x), lambda t, p: t * mpmath.exp(-t) * mpmath.tanh(t), [{}])
    assert value == 2 * Catalan - 1
    value, _ = _check(cosh(x / 2) / cosh(x), lambda t, p: mpmath.cosh(t / 2) / mpmath.cosh(t), [{}])
    assert value == pi / sqrt(2)
    value, _ = _check(exp(-x) / cosh(x), lambda t, p: mpmath.exp(-t) / mpmath.cosh(t), [{}])
    assert value == log(2)


def test_finite_range_through_heaviside() -> None:
    value, _ = _check(heaviside(2 - x) / cosh(x), lambda t, p: 1 / mpmath.cosh(t) if t < 2 else mpmath.mpf(0),
                      [{}], jumps=(2,))
    assert _close(_numeric(value, {}), complex(2 * mpmath.atan(mpmath.tanh(1))))
    value, _ = _check(x * heaviside(1 - x) / (exp(x) + 1),
                      lambda t, p: t / (mpmath.exp(t) + 1) if t < 1 else mpmath.mpf(0), [{}], jumps=(1,))
    # a pole at x = 0: the leading exponent of x*Heaviside(1 - x) at 0 is 1
    value, _ = _check(x * heaviside(1 - x) / (exp(x) - 1),
                      lambda t, p: t / mpmath.expm1(t) if 0 < t < 1 else mpmath.mpf(t == 0), [{}], jumps=(1,))
    assert value == log(1 - exp(-1)) - polylog(2, exp(-1)) + pi**2 / 6
    assert meijerint_series(heaviside(1 - x) / (exp(x) - 1), x) is None


# ---------------------------------------------------------------------
# Refused integrands
# ---------------------------------------------------------------------

def test_divergent_and_refused() -> None:
    # divergent at 0
    assert meijerint_series(1 / (exp(x) - 1), x) is None
    assert meijerint_series(x * exp(x) / (exp(x) - 1)**2, x) is None
    assert meijerint_series(x**(Rational(-1, 2)) / (exp(x) - 1), x) is None
    # divergent at infinity
    assert meijerint_series(1 / (1 + exp(-x)), x) is None
    # a pole inside the unit disc: no expansion on the whole range
    assert meijerint_series(1 / (exp(x) + 2), x) is None
    assert exponential_series(1 / (exp(x) + 2), x) is None
    # no factor to expand
    assert exponential_series(x**2 * exp(-x), x) is None
    # a function of 1/x: its integrals need not converge absolutely
    assert meijerint_series(sin(1 / x) / (exp(x) + 1), x) is None


def test_exponential_series() -> None:
    found = exponential_series(x / cosh(x), x)
    assert found is not None
    assert found.rest == x and found.rate == 1 and found.finite == [] and found.pole == 0
    (piece,) = found.pieces
    assert (piece.coefficient, piece.ratio, piece.exponent, piece.step, piece.start) == (2, -1, 1, 2, 0)
    found = exponential_series(x**2 / sinh(x)**2, x)
    assert found is not None and found.pole == 2


# ---------------------------------------------------------------------
# The sums
# ---------------------------------------------------------------------

def test_lerch_sum_against_mpmath() -> None:
    w3 = Rational(-1, 2) + sqrt(3) * I / 2
    cases: list[tuple[Expr, Expr, Expr]] = [
        (S.One, Integer(3), Rational(1, 3)), (S.One, Rational(5, 2), Rational(7, 2)), (S.One, Integer(2), Integer(3)),
        (Integer(-1), Rational(5, 2), Rational(1, 2)), (Integer(-1), Integer(3), Integer(1)),
        (Integer(-1), Integer(2), Rational(5, 2)), (Integer(-1), Integer(1), Rational(1, 3)),
        (Integer(-1), Integer(1), Integer(3)), (Rational(1, 2), Integer(2), Integer(1)),
        (Rational(-1, 3), Rational(3, 2), Rational(2, 5)), (w3, Integer(2), Integer(1)), (w3, Integer(1), Rational(1, 2)),
        (Rational(-1, 4), Integer(1), Rational(1, 2)), (Rational(1, 4), Integer(1), Rational(1, 2)),
        # Abel's sums
        (Integer(-1), Integer(-2), Integer(1)), (Integer(-1), Integer(0), Rational(1, 2)),
        (Integer(-1), Integer(-3), Rational(1, 3)), (w3, Integer(-1), Integer(2)),
    ]
    for w, sigma, a_ in cases:
        value = lerch_sum(w, sigma, a_)
        assert value is not None
        with mpmath.workdps(30):
            expected = complex(mpmath.lerchphi(complex(_numeric(w, {})), _mp(sigma), _mp(a_)))
        assert _close(_numeric(value, {}), expected, 1e-11), (w, sigma, a_, value)
    assert lerch_sum(1, 1, 1) is None


def test_dirichlet_beta() -> None:
    for n in range(-4, 7):
        value = dirichlet_beta_value(Integer(n))
        with mpmath.workdps(30):
            expected = complex(mpmath.dirichlet(n, [0, 1, 0, -1]))
        assert _close(_numeric(value, {}), expected), n
    for v in (Rational(1, 2), Rational(5, 2), Rational(-3, 2)):
        with mpmath.workdps(30):
            expected = complex(mpmath.dirichlet(_mp(v), [0, 1, 0, -1]))
        assert _close(_numeric(dirichlet_beta_value(v), {}), expected)
    assert dirichlet_beta_value(Integer(2)) == Catalan
    assert dirichlet_beta_value(Integer(3)) == pi**3 / 32


def test_series_sum() -> None:
    k = Dummy('k', integer=True, nonnegative=True)
    t = Symbol('t')
    assert series_sum(1 / (2 * k + 1)**2, -1, k) == (Catalan, true)
    found = series_sum((k + 1)**(-t), 1, k)
    assert found is not None and found[0] == zeta(t)
    assert isinstance(found[1].subs(t, Integer(2)), BooleanTrue)
    assert series_sum(1 / ((k + 1) * (k + 2)), 1, k) == (1, true)
    # divergent
    assert series_sum(1 / (k + 1), 1, k) is None
    assert series_sum(k, 1, k) is None
    # Abel's sum of 1 - 2 + 3 - ...
    assert series_sum(k + 1, -1, k) == (Rational(1, 4), true)
    # alternating series against mpmath's nsum
    cases: list[tuple[Expr, int]] = [(1 / ((2 * k + 1)**2 + 4), 0), ((k + 1) / (2 * k + 1)**3, 0),
                                     (1 / ((k + 2) * (2 * k + 3)), 1)]
    for term, start in cases:
        found = series_sum(term, -1, k, start)
        assert found is not None
        with mpmath.workdps(30):
            expected = complex(mpmath.nsum(lambda j: (-1)**int(j) * complex(_numeric(term, {k: Integer(int(j))})),
                                           [start, mpmath.inf]))
        assert _close(_numeric(found[0], {}), expected, 1e-10), (term, found)
    # series of positive terms against their known sums
    found = series_sum(1 / ((k + 1)**2 + 1), 1, k)
    assert found is not None
    assert _close(_numeric(found[0], {}), _numeric((pi * cosh(pi) / sinh(pi) - 1) / 2, {}))
    found = series_sum(1 / (k * (k + 3)), 1, k, 1)
    assert found is not None and found[0] == Rational(11, 18)
