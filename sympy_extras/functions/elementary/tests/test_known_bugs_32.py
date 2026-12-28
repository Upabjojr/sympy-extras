"""Regression tests of the known bugs of batch 32 in the elementary
functions: the trigonometric and hyperbolic functions of their inverse
functions evaluate (SymPy's forms, on the principal branches). Every form
is compared with mpmath's composition at real points inside and outside
the principal domain, on the cuts, and at complex points."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand_trig
from sympy_extras.functions import (Acot, Acoth, Atan, Cos, Sinh, acos, acosh, acot, acoth, acsc, acsch, asec, asech,
                                    asin, asinh, atan, atan2, atanh, cos, cosh, cot, coth, csc, csch, sec, sech, sin,
                                    sinh, tan, tanh)

x, y = Symbol('x'), Symbol('y')

Function = Callable[[Expr], Expr]
Numeric = Callable[[mpmath.mpc], mpmath.mpc]

TRIG: list[tuple[Function, Numeric]] = [
    (sin, mpmath.sin), (cos, mpmath.cos), (tan, mpmath.tan), (cot, mpmath.cot), (sec, mpmath.sec), (csc, mpmath.csc)]
TRIG_INVERSES: list[tuple[Function, Numeric]] = [
    (asin, mpmath.asin), (acos, mpmath.acos), (atan, mpmath.atan), (acot, mpmath.acot), (asec, mpmath.asec),
    (acsc, mpmath.acsc)]
HYPERBOLIC: list[tuple[Function, Numeric]] = [
    (sinh, mpmath.sinh), (cosh, mpmath.cosh), (tanh, mpmath.tanh), (coth, mpmath.coth), (sech, mpmath.sech),
    (csch, mpmath.csch)]
HYPERBOLIC_INVERSES: list[tuple[Function, Numeric]] = [
    (asinh, mpmath.asinh), (acosh, mpmath.acosh), (atanh, mpmath.atanh), (acoth, mpmath.acoth),
    (asech, mpmath.asech), (acsch, mpmath.acsch)]

#: real points in and out of [-1, 1] (on the cuts of asin, acos, atanh,
#: acoth, asec, ...) and complex points in the four quadrants and on the
#: imaginary axis (the cuts of atan, acot, asinh, acsch)
POINTS: list[Expr] = [Rational(1, 3), Rational(-2, 5), Rational(-1, 7), Rational(7, 3), Rational(-9, 4), Integer(5),
                      Rational(1, 2) + I/3, Rational(-3, 2) + 2*I/5, Rational(-1, 3) - 5*I/2, Rational(3, 2) - I/4,
                      2*I, -I/2, Rational(-5, 4)*I]


def _value(e: Expr) -> complex:
    found = reliable_complex(e, 25)
    assert found is not None, e
    return found


def _point(p: Expr) -> mpmath.mpc:
    return mpmath.mpc(_value(p))


def _check(outer: list[tuple[Function, Numeric]], inner: list[tuple[Function, Numeric]]) -> int:
    checked = 0
    for f, mf in outer:
        for g, mg in inner:
            form = f(g(x))
            if form.has(g(x)):
                # no rule (sinh(asech(x)), as in SymPy)
                continue
            for p in POINTS:
                expected = complex(mf(mg(_point(p))))
                found = _value(form.xreplace({x: p}))
                assert abs(found - expected) <= 1e-12*max(1.0, abs(expected)), (form, p, found, expected)
                checked += 1
    return checked


def test_trigonometric_functions_of_inverse_functions() -> None:
    # cos(atan(x)), sin(acos(x)), ... stayed unevaluated: SymPy's rules
    # were not ported
    assert cos(atan(x)) == 1/sqrt(x**2 + 1)
    assert sin(acos(x)) == sqrt(1 - x**2)
    assert tan(asin(x)) == x/sqrt(1 - x**2)
    assert sec(asec(x)) == x and csc(acsc(x)) == x and cot(acot(x)) == x
    assert sin(acot(x)) == 1/(x*sqrt(1 + 1/x**2))
    assert _check(TRIG, TRIG_INVERSES) == 36*len(POINTS)


def test_hyperbolic_functions_of_inverse_functions() -> None:
    assert cosh(asinh(x)) == sqrt(x**2 + 1)
    assert sinh(acosh(x)) == sqrt(x - 1)*sqrt(x + 1)
    assert tanh(atanh(x)) == x and sech(asech(x)) == x and csch(acsch(x)) == x
    assert isinstance(sinh(asech(x)), Sinh)
    # 4 inverses with rules for the 6 functions, and sech(asech), csch(acsch)
    assert _check(HYPERBOLIC, HYPERBOLIC_INVERSES) == 26*len(POINTS)


def test_sinh_of_acoth_on_its_cut() -> None:
    # SymPy's 1/(sqrt(x - 1)*sqrt(x + 1)) for sinh(acoth(x)) has the wrong
    # sign for -1 < x < 0: at x = -2/5 it is -5*I/sqrt(21), and sinh(acoth(-2/5))
    # = -sinh(acoth(2/5)) = 5*I/sqrt(21)
    p = Rational(-2, 5)
    assert sinh(acoth(x)).subs(x, p) == sinh(acoth(p)) == 5*I/sqrt(Integer(21))
    assert cosh(acoth(x)).subs(x, p) == cosh(acoth(p))
    assert abs(_value(sinh(acoth(p))) - _value(Sinh(Acoth(p)))) < 1e-15


def test_atan2() -> None:
    assert sin(atan2(y, x)) == y/sqrt(x**2 + y**2)
    assert cot(atan2(y, x)) == x/y
    for py, px in ((1, 2), (-1, 2), (1, -2), (-1, -2), (3, 1)):
        for f, mf in TRIG:
            expected = complex(mf(mpmath.atan2(py, px)))
            found = _value(f(atan2(y, x)).xreplace({x: Integer(px), y: Integer(py)}))
            assert abs(found - expected) <= 1e-12*max(1.0, abs(expected))


def test_expand_trig_of_a_multiple_of_atan() -> None:
    # expand_trig(cos(2*atan(sqrt(2)/2))) was 2*cos(atan(sqrt(2)/2))**2 - 1
    assert expand_trig(cos(2*atan(sqrt(Integer(2))/2))) == Rational(1, 3)
    assert cos(atan(sqrt(Integer(2))/2)) == sqrt(Integer(6))/3
    # the classes still do not evaluate
    assert isinstance(Cos(Atan(x)), Cos) and isinstance(Acot(x), Acot)
