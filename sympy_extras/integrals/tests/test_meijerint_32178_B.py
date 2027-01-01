"""Regression tests of sympy/sympy#32178, group B: the table of G-function
representations, the rewriting of single functions and the antiderivatives
through Meijer G-functions (items MI1-MI9 of the issue, those which this
package shared).

The values are checked without the code under test: definite integrals by
``mpmath.quad`` on the integrand written with mpmath, antiderivatives by
central differences at 200 bits against the integrand at real points of both
signs and at complex points, representations by the value of the function
at points on both sides of the circle where the two expansions of the
G-function meet.
"""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.functions import heaviside, hyper, log, meijerg
from sympy_extras.functions.elementary.complexes import unbranched_argument
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.meijerint import meijerint_definite, meijerint_indefinite, rewrite_single

x = Symbol('x')
xp = Symbol('x', positive=True)

_PREC = 200
_STEP = Rational(1, 10**25)
_TOLERANCE = mpmath.mpf(10)**-20


def _value(e: Expr, point: dict[Basic, Basic], prec: int = _PREC) -> mpmath.mpc:
    found = numeric_value(e.subs(point), prec)
    assert found is not None, (e, point)
    return found


def _close(a: mpmath.mpc, b: mpmath.mpc, tolerance: mpmath.mpf = _TOLERANCE) -> bool:
    with working_precision(_PREC):
        return bool(abs(a - b) <= tolerance * (1 + abs(b)))


def _derivative(F: Expr, v: Symbol, point: Expr) -> mpmath.mpc:
    above = _value(F, {v: point + _STEP})
    below = _value(F, {v: point - _STEP})
    with working_precision(_PREC):
        return (above - below) / (2 * mpmath.mpf(_STEP.p) / _STEP.q)


def _is_antiderivative(F: Expr, f: Expr, v: Symbol, points: list[Expr]) -> bool:
    return all(_close(_derivative(F, v, point), _value(f, {v: point}), mpmath.mpf(10)**-15) for point in points)


def _difference(F: Expr, v: Symbol, a: Expr, b: Expr) -> mpmath.mpc:
    upper, lower = _value(F, {v: b}), _value(F, {v: a})
    with working_precision(_PREC):
        return upper - lower


def _quad(f: Callable[[mpmath.mpf], mpmath.mpc], points: list[float]) -> mpmath.mpc:
    with working_precision(_PREC):
        return mpmath.quad(f, points)


# ---------------------------------------------------------------------------
# MI2: a G-function whose parameters contain the variable

def test_g_function_with_the_variable_in_its_parameters() -> None:
    # sympy/sympy#32178 MI2: meijerg([], [], [x], [], x) (that is
    # x**x*exp(-x)) was rewritten as the G-function of constant parameters,
    # and its integral over (1, 2) was a value with the internal Dummy _x
    # (over (0, oo): gamma(_x + 1))
    g = meijerg([], [], [x], [], x)
    assert rewrite_single(g, x) is None
    for lower, upper in ((Integer(1), Integer(2)), (Integer(0), oo)):
        found = meijerint_definite(g, x, lower, upper)
        assert found is None or (found[0].free_symbols == set() and found[1] is true), found
    found = meijerint_definite(g, x, Integer(1), Integer(2))
    if found is not None:
        expected = _quad(lambda t: t**t * mpmath.exp(-t), [1, 2])
        assert _close(_value(found[0], {}), expected)
    # an argument free of x (SymPy raised IndexError with meijerg=True)
    assert rewrite_single(meijerg([x], [], [], [], 2), x) is None
    assert meijerint_indefinite(meijerg([x], [], [], [], 2), x) is None
    # a hypergeometric function with x in its parameters (TypeError here)
    for f in (hyper([x], [1], x), hyper([1], [x], 2 * x), hyper([x], [1], 2)):
        assert rewrite_single(f, x) is None
        assert meijerint_indefinite(f, x) is None
        assert meijerint_definite(f, x, Integer(0), Integer(1)) is None


# ---------------------------------------------------------------------------
# MI3: the entry log(t + a)

def test_log_of_a_shift_with_a_complex_coefficient() -> None:
    # sympy/sympy#32178 MI3: log(-2 - I*x) was rewritten with the constant
    # log(2) + I*pi (the principal log(-2)) and the G-function of
    # x*exp_polar(-3*I*pi/2)/2, off the principal sheet: the sum was
    # log(-2 - I*x) + 2*I*pi for x < 2
    found = meijerint_definite(sqrt(x) * log(-2 - I * x), x, Integer(0), Integer(1))
    assert found is not None
    expected = _quad(lambda t: mpmath.sqrt(t) * mpmath.log(-2 - 1j * t), [0, 1])
    assert _close(_value(found[0], {}), expected)


def test_log_of_a_shift_represented_on_both_sides_of_the_circle() -> None:
    # sympy/sympy#32178 MI3: the representation of log(p*x + a) is the
    # function at points on both sides of |p*x/a| = 1, for every sign and
    # complex value of p and a, or there is none (log(t + a) jumps on the
    # positive axis when t + a crosses the negative real axis)
    b = Symbol('b', positive=True)
    shifts = [x - 2, 2 - x, x + 2, -x - 2, -2 - I * x, -2 + I * x, I * x + 3, -I * x + 3 * I, x + 1 - I,
              -x + 1 - I, (1 + I) * x - 2, (1 - I) * x + 2 * I, -I * x + 1 + I, I * x - 1 - I,
              -I * b * x - 2, I * b * x - 2, b - I * x]
    represented = 0
    for shift in shifts:
        found = rewrite_single(log(shift), x)
        if found is None:
            continue
        represented += 1
        # the G-function of log(1 + w) has an argument w on the principal
        # sheet, arg(w) in [-pi, pi] (the polar lift of -I*b/2 by its
        # factors had the argument 3*pi/2; the values below do not see the
        # sheet, which the evaluation of meijerg loses for |w| > 1)
        for _, _, g in found[0]:
            if g.an == (Integer(1), Integer(1)):
                angle = _value(unbranched_argument(g.argument), {x: Integer(1), b: Integer(1)}, 80)
                assert abs(angle) <= mpmath.pi + mpmath.mpf(10)**-20, (shift, g)
        form = add(*[C * x**s * g for C, s, g in found[0]])
        # (|w| is below 1/2 at x = 1/4, above 1 at x = 6 and 11)
        for point in (Rational(1, 4), Rational(6), Rational(11)):
            at: dict[Basic, Basic] = {x: point, b: Rational(3, 5)}
            assert _close(_value(form, at, 80), _value(log(shift), at, 80), mpmath.mpf(10)**-15), (shift, point)
    # log(I*x - 1 - I) and log((1 - I)*x + 2*I) cross the negative axis
    assert represented >= 15


# ---------------------------------------------------------------------------
# MI1 and MI5: the pieces of a Piecewise antiderivative and their constants

def test_piece_of_a_heaviside_antiderivative_is_checked() -> None:
    # sympy/sympy#32178 MI1: meijerint_indefinite(x**2*Heaviside(x**3 - 1), x)
    # was (0, True): the piece 0 of Piecewise((0, Abs(x**3) < 1), ...) was
    # taken without a check on the positive axis, where the integrand is
    # x**2 for x > 1
    for f in (x**2 * heaviside(x**3 - 1), heaviside(x**3 - 1), log(x)**2 * heaviside(x - 1)):
        found = meijerint_indefinite(f, x)
        assert found is None or _is_antiderivative(found[0], f, x, [Rational(1, 2), Rational(3, 2),
                                                                     Rational(333, 64), Rational(-3, 2)]), (f, found)
    # the drivers had them right
    F = indefinite_integral(log(x)**2 * heaviside(x - 1), x)
    expected = _quad(lambda t: mpmath.log(t)**2 if t > 1 else mpmath.mpf(0), [0.5, 1, 2])
    assert _close(_difference(F, x, Rational(1, 2), Integer(2)), expected)


def test_piece_of_a_branched_antiderivative_is_checked() -> None:
    # sympy/sympy#32178 MI5: for a positive x the antiderivative of
    # (1 - x)**(3/2)/sqrt(x) was the piece for x > 1 alone, whose
    # derivative is minus the integrand on (0, 1): F(3/2) - F(1/2) was
    # -0.0890 - 0.0608*I instead of 0.0890 - 0.0608*I
    f = (1 - xp)**Rational(3, 2) / sqrt(xp)
    found = meijerint_indefinite(f, xp)
    assert found is not None
    expected = _quad(lambda t: (1 - t)**mpmath.mpf(1.5) / mpmath.sqrt(t), [0.5, 1, 1.5])
    assert _close(_difference(found[0], xp, Rational(1, 2), Rational(3, 2)), expected)


def test_piecewise_antiderivative_keeps_its_constants() -> None:
    # sympy/sympy#32178 MI5: the constants were dropped from each branch of
    # the Piecewise antiderivative on its own: for log(x)*Heaviside(x**2 - 1)
    # the result Piecewise((x*log(x) - x, x**(-2) < 1), (0, x**2 < 1), ...)
    # (also the result of indefinite_integral) jumped by -1 at x = 1, where
    # the integrand is continuous; the branch for x > 1 had lost its -(-1)
    cases: list[tuple[Expr, Callable[[mpmath.mpf], mpmath.mpc]]] = [
        (log(xp) * heaviside(xp**2 - 1), lambda t: mpmath.log(t) if t > 1 else mpmath.mpf(0)),
        ((1 - xp**2)**Rational(3, 2) / xp, lambda t: (1 - t**2)**mpmath.mpf(1.5) / t)]
    for f, g in cases:
        expected = _quad(g, [0.5, 1, 2])
        found = meijerint_indefinite(f, xp)
        assert found is not None, f
        assert _close(_difference(found[0], xp, Rational(1, 2), Integer(2)), expected), (f, found)
        F = indefinite_integral(f, xp)
        assert _close(_difference(F, xp, Rational(1, 2), Integer(2)), expected), (f, F)
