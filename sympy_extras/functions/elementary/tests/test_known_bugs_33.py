"""Regression tests of the known bugs of batch 33 in the elementary
functions: ``acot`` and ``acoth`` are odd only away from 0, where their
values are ``pi/2`` and ``I*pi/2``, so that a minus sign (and, for
``acoth``, a factor ``I``) is taken out of an argument only when it is
known not to be zero. Every form is compared with the function at the
value of its argument, with mpmath."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Acot, Acoth, acot, acoth, atan, atanh, asin, asinh, acsc, acsch

x = Symbol('x')
p = Symbol('p', positive=True)
r = Symbol('r', real=True)

#: the values of x at which the arguments 1 - 2*x below vanish, are real on
#: either side of 0, on the cuts, or complex
POINTS: list[Expr] = [Rational(1, 2), Rational(3, 2), Rational(1, 4), Rational(-1, 2), Rational(1, 2) - I,
                      Rational(1, 2) + I/4, Rational(1, 2) - I/4, Rational(1, 3) + I/5, Integer(3) - 2*I]


def _value(e: Expr) -> complex:
    found = reliable_complex(e, 25)
    assert found is not None, e
    return found


def _acot(z: mpmath.mpc) -> mpmath.mpc:
    # SymPy's and Mathematica's convention acot(0) = pi/2 (mpmath has 0 there too)
    return mpmath.mpc(mpmath.pi/2) if z == 0 else mpmath.mpc(mpmath.acot(z))


def _acoth(z: mpmath.mpc) -> mpmath.mpc:
    return mpmath.mpc(0, mpmath.pi/2) if z == 0 else mpmath.mpc(mpmath.acoth(z))


def _agrees(form: Expr, numeric: Callable[[mpmath.mpc], mpmath.mpc], argument: Expr) -> None:
    for v in POINTS:
        at = _value(form.subs(x, v))
        expected = complex(numeric(mpmath.mpc(_value(argument.subs(x, v)))))
        assert abs(at - expected) < 1e-12, (form, v, at, expected)


def test_acot_and_acoth_keep_a_sign_which_may_be_zero() -> None:
    # acot(1 - 2*x) was -acot(2*x - 1), which is -pi/2 at x = 1/2 where
    # acot(0) = pi/2; acoth(1 - 2*x) was -acoth(2*x - 1) (-I*pi/2 at 1/2)
    for argument in (1 - 2*x, -x, -x - I*x, I*(1 - 2*x)):
        _agrees(acot(argument), _acot, argument)
        _agrees(acoth(argument), _acoth, argument)
    assert acot(1 - 2*x).subs(x, Rational(1, 2)) == pi/2
    assert acoth(1 - 2*x).subs(x, Rational(1, 2)) == I*pi/2
    # acoth(I*(1 - 2*x)) was -I*acot(1 - 2*x): -I*pi/2 at x = 1/2
    assert acoth(I*(1 - 2*x)).subs(x, Rational(1, 2)) == I*pi/2


def test_the_sign_of_a_nonzero_argument_is_taken_out() -> None:
    assert acot(-p) == -acot(p) and acoth(-p) == -acoth(p)
    assert acot(-2*r**2 - 1) == -acot(2*r**2 + 1)
    assert acot(Integer(-3)) == -acot(Integer(3)) and acoth(Integer(-3)) == -acoth(Integer(3))
    assert acoth(I*p) == -I*acot(p)
    # the argument which may be zero stays as it is
    assert isinstance(acot(1 - 2*x), Acot) and isinstance(acoth(1 - 2*x), Acoth)


def test_the_odd_functions_defined_at_zero_are_unchanged() -> None:
    # atan, atanh, asin, asinh are odd on the whole plane (their cuts
    # included): their sign is taken out of any argument; acsc and acsch are
    # odd where they are defined (zoo at 0)
    for f, numeric in ((atan, mpmath.atan), (atanh, mpmath.atanh), (asin, mpmath.asin), (asinh, mpmath.asinh)):
        assert f(1 - 2*x) == -f(2*x - 1)
        _agrees(f(1 - 2*x), lambda z: mpmath.mpc(numeric(z)), 1 - 2*x)
    for g in (acsc, acsch):
        assert g(1 - 2*x) == -g(2*x - 1)
