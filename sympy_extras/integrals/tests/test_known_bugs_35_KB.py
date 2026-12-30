"""Regression tests of the known bugs of batch 35 (agent KB) in definite
integration and the Meijer G-function table, found by the integration
census of round 31: the convergence condition of an exponential
``exp(c*t)`` with a coefficient ``c`` of unknown sign, written on the
wrong sheet; the table of G-function representations left partial by a
time limit. The values are checked against mpmath's quadrature at real
and complex points of the parameters."""
from __future__ import annotations

from typing import Callable

import mpmath
import pytest

import sympy_extras.integrals.meijerint as meijerint
from sympy_extras._timeout import TimeLimitExceeded, time_limit
from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.functions import Piecewise, besseli, besselj, besselk, bessely, exp, log, sinh
from sympy_extras.functions.special.bessel import BesselBase
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.meijerint import lookup_table, meijerint_definite
from sympy_extras.settings import configure

t, x = Symbol('t'), Symbol('x')


def _number(e: Expr) -> complex:
    value = e.evalf(30)
    return complex(value)


def _laplace(g: Callable[[mpmath.mpf], mpmath.mpf], s: complex) -> complex:
    """The integral of ``exp(-s*t)*g(t)`` over ``(0, oo)`` by quadrature
    (on pieces shorter than the period of an oscillating exponential)."""
    return complex(mpmath.quad(lambda u: mpmath.exp(-s*u)*g(u), [0, 1, 2, 3, 5, 8, 12, 20, mpmath.inf]))


def _sinh_cubed(u: mpmath.mpf) -> mpmath.mpf:
    return mpmath.sinh(u)**3


def _holds(condition: Boolean, rule: dict[Symbol, Expr]) -> bool:
    return condition.subs(rule) is true


def test_exponential_sum_condition_on_the_principal_sheet() -> None:
    # definite_integral(exp(-p*t)*sinh(t)**3, (t, 0, oo), [p > 3]) was a
    # Piecewise whose condition (Abs(arg(1 - p) + pi) < pi/2) & (Abs(arg(3 - p)
    # + pi) < pi/2) is false for every real p: the coefficient of exp(-z)
    # was kept as exp_polar(I*pi)*polar_lift(3 - p), whose argument pi +
    # arg(3 - p) is 2*pi for p > 3 (census holpy/exp_sinh:1)
    p = Symbol('p')
    found = definite_integral(exp(-p*t)*sinh(t)**3, (t, 0, oo), [p > 3])
    assert not found.has(Integral)
    for v in (Integer(4), Rational(10, 3), Rational(7, 2) + 2*I, 5 - 3*I):
        expected = _laplace(_sinh_cubed, _number(v))
        assert abs(_number(found.xreplace({p: v})) - expected) < 1e-10*abs(expected)
    positive = Symbol('p', positive=True)
    assert not definite_integral(exp(-positive*t)*sinh(t)**3, (t, 0, oo), [positive > 3]).has(Integral)


def test_exponential_condition_is_the_half_plane() -> None:
    # meijerint_definite(exp(t)*exp(-q*t), t, 0, oo) had the condition
    # Abs(arg(1 - q) + pi) < pi/2, false at q = 2 where the integral is 1
    q = Symbol('q')
    value, condition = meijerint_definite(exp(t)*exp(-q*t), t, Integer(0), oo) or (Integer(0), true)
    assert not value.has(Integral)
    for v in (Integer(2), Rational(3, 2), 2 + 5*I, 3 - 7*I):
        assert _holds(condition, {q: v})
        expected = _laplace(mpmath.exp, _number(v))
        assert abs(_number(value.xreplace({q: v})) - expected) < 1e-10*abs(expected)
    for v in (Integer(1), Rational(1, 2), Integer(-2), I, Rational(1, 2) - 3*I):
        # (divergent: re(q) <= 1)
        assert not _holds(condition, {q: v})


def test_sinh_squared_with_two_parameters() -> None:
    # the integral of exp(-s*t)*sinh(a*t)**2 under s > 2*a > 0 was a
    # Piecewise with the condition Abs(arg(2*a - s) + pi) < pi/2, false
    # for all real a and s (census maxima/specint:200)
    a, s = Symbol('a', positive=True), Symbol('s', positive=True)
    found = definite_integral(exp(-s*t)*sinh(a*t)**2, (t, 0, oo), [s - a > 0, s - 2*a > 0])
    assert not found.has(Integral)
    for av, sv in ((Integer(1), Rational(21, 5)), (Rational(22, 5), Integer(14))):
        expected = _laplace(lambda u: mpmath.sinh(_number(av)*u)**2, _number(sv))
        assert abs(_number(found.xreplace({a: av, s: sv})) - expected) < 1e-10*abs(expected)


def test_interrupted_table_build_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    # a time limit firing during the first build of the table of
    # representations left the entries built so far in the module-level
    # dict, which was never rebuilt: the Meijer G method then failed on
    # besseli(0, x) for the rest of the process (census rtest14:340-349)
    complete = sum(len(entries) for entries in lookup_table().values())

    def interrupted(table: meijerint.Table) -> None:
        raise TimeLimitExceeded()

    monkeypatch.setattr(meijerint, '_lookup_table', None)
    monkeypatch.setattr(meijerint, '_add_more_entries', interrupted)
    with pytest.raises(TimeLimitExceeded):
        lookup_table()
    monkeypatch.undo()
    monkeypatch.setattr(meijerint, '_lookup_table', None)
    assert sum(len(entries) for entries in lookup_table().values()) == complete
    # the reproducer of the census, with a real limit
    monkeypatch.setattr(meijerint, '_lookup_table', None)
    try:
        with time_limit(0.002, native=True):
            lookup_table()
    except TimeLimitExceeded:
        pass
    assert sum(len(entries) for entries in lookup_table().values()) == complete
    F = indefinite_integral(besseli(0, x), x)
    assert not F.has(Integral)
    for v in (Rational(3, 2), Rational(-7, 3), 1 + 2*I):
        value = _number(F.diff(x).xreplace({x: v}))
        assert abs(value - complex(mpmath.besseli(0, _number(v)))) < 1e-12
    found = meijerint.meijerint_indefinite(besselj(0, x), x)
    assert found is not None and not found[0].has(Integral)


def test_range_scaled_by_a_parameter_of_unknown_sign() -> None:
    # definite_integral(sqrt(1 + x**2/p**2), (x, 0, p)) for a plain p was
    # unevaluated since the SymPy fallback gave way to the native last
    # method (e320b940): the time limit went on the limits of an
    # antiderivative of Euler's substitution, where the map x = p*t gives
    # p*(sqrt(2) + log(1 + sqrt(2)))/2 for every p, of either sign or
    # complex (the integral along the segment from 0 to p); the map is
    # tried first, and the answer comes under a small limit (the native
    # last method found it after two minutes with the time scale of the
    # suite)
    p = Symbol('p')
    with configure(timeout=4):
        assert not definite_integral(sqrt(1 + x**2/p**2), (x, 0, p)).has(Integral)
    cases: list[tuple[Expr, Expr, Expr, Callable[[mpmath.mpc, mpmath.mpc], mpmath.mpc]]] = [
        (sqrt(1 + x**2/p**2), Integer(0), p, lambda z, q: mpmath.sqrt(1 + z**2/q**2)),
        (sqrt(1 + x**2/p**2), -p, 2*p, lambda z, q: mpmath.sqrt(1 + z**2/q**2)),
        (sqrt(x)/sqrt(p), Integer(0), p, lambda z, q: mpmath.sqrt(z)/mpmath.sqrt(q)),
        (log(x/p), Integer(0), p, lambda z, q: mpmath.log(z/q)),
    ]
    for f, lower, upper, g in cases:
        found = definite_integral(f, (x, lower, upper))
        assert not found.has(Integral) and not found.has(Piecewise), (f, found)
        for v in (Integer(3), Integer(-2), 1 + 2*I, -Rational(1, 2) - 3*I):
            q = _number(v)
            ends = [_number(lower.xreplace({p: v})), _number(upper.xreplace({p: v}))]
            expected = complex(mpmath.quad(lambda z: g(z, q), ends))
            assert abs(_number(found.xreplace({p: v})) - expected) < 1e-10*max(1.0, abs(expected)), (f, v)


def test_bessel_functions_of_half_odd_order_in_the_theorems() -> None:
    # meijerint_definite(t*exp(-s*t)*besselj(-1/2, t)**2, t, 0, oo) was None:
    # the G-function of besselj(-1/2, t)**2 has the parameters 1/2 and -1/2,
    # whose difference 1 is outside the theorems; besselj(-1/2, t) is
    # sqrt(2)*cos(t)/(sqrt(pi)*sqrt(t)) (census maxima/specint:255, which
    # SymPy's integrate answered while it was the last method)
    s = Symbol('s', positive=True)
    found = meijerint_definite(t*exp(-s*t)*besselj(Rational(-1, 2), t)**2, t, Integer(0), oo)
    assert found is not None and found[1] is true
    for v in (Rational(19, 7), Rational(17, 4), Rational(3, 2)):
        expected = _laplace(lambda u: u*mpmath.besselj(-0.5, u)**2, _number(v))
        assert abs(_number(found[0].xreplace({s: v})) - expected) < 1e-10*abs(expected)
    # a complex s: the value holds for re(s) > 0
    c = Symbol('c')
    general = meijerint_definite(t*exp(-c*t)*besselj(Rational(-1, 2), t)**2, t, Integer(0), oo)
    assert general is not None
    for complex_s in (2 + 3*I, Rational(3, 2) - 4*I):
        assert _holds(general[1], {c: complex_s})
        expected = _laplace(lambda u: u*mpmath.besselj(-0.5, u)**2, _number(complex_s))
        assert abs(_number(general[0].xreplace({c: complex_s})) - expected) < 1e-8*abs(expected)
    for divergent in (Integer(-1), -1 + I):
        assert not _holds(general[1], {c: divergent})
    # the rewriting, at real points of both signs and complex points
    for f, g in ((besselj, mpmath.besselj), (bessely, mpmath.bessely), (besseli, mpmath.besseli),
                 (besselk, mpmath.besselk)):
        orders: list[Expr] = [Rational(-1, 2), Rational(1, 2), Rational(5, 2), Rational(-7, 2)]
        points: list[Expr] = [Rational(3, 2), Rational(-7, 3), 1 + 2*I, -3 + I/5]
        for n in orders:
            e = meijerint._elementary_half_orders(f(n, x))
            assert not e.has(BesselBase)
            for z in points:
                exact = complex(g(_number(n), _number(z)))
                assert abs(_number(e.xreplace({x: z})) - exact) < 1e-10*max(1.0, abs(exact))
