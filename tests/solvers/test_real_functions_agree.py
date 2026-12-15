"""The Rust port of the real inverse functions and of the functions defined
by cases of ``solvers/transcendental.py`` (fe233cfb, 02b3e238) against the
Python module: ``f(u(x)) = c`` solved on the range of ``f`` (the inverse
trigonometric and hyperbolic functions, ``Abs``, the branches of Lambert's
function, ``sin``, ``cos``, ``tan``, powers with a real or a complex
exponent), equations with ``Abs``, ``sign``, ``Max``, ``Min``,
``Heaviside`` and ``Piecewise`` solved by cases, and
``solvers.solvers.sign_statement``. The cases are those of
``sympy_extras/solvers/tests/test_real_inverse_functions.py`` and
``test_real_case_functions.py``."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Eq, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.logic import Boolean
from sympy_extras.core.expr import Expr
from sympy_extras.functions import (Abs, acos, acosh, acot, acoth, acsc, acsch, asec, asech, asin, asinh, atan, atanh,
    cos, cosh, exp, log, max_, min_, sign, sin, tan)
from sympy_extras.functions.elementary.exponential import LambertW
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.delta_functions import Heaviside
from sympy_extras.sets.sets import Reals
from sympy_extras.solvers.solvers import sign_statement
from sympy_extras.solvers.solveset import solveset

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, a = Symbol('x'), Symbol('a')
r, s = Symbol('r', real=True), Symbol('s', real=True)
b = Symbol('b')


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError:
        return 'SKIP'
    except Exception as e:
        return type(e).__name__


def _lambert_minus_one(u: Expr) -> Expr:
    return LambertW(u, -1)


def _equations() -> list[Boolean]:
    equations: list[Boolean] = []
    functions: list[Callable[[Expr], Expr]] = [
        asin, acos, atan, acot, asec, acsc, asinh, acosh, atanh, acoth, asech, acsch, Abs, LambertW,
        _lambert_minus_one, sin, cos, tan]
    for f in functions:
        for parameter in (a, r):
            equations.append(Eq(f(x), parameter))
    for value in (-pi/2, Integer(2), I, 1 + I, I*pi/3, Integer(0), Rational(-1, 2)):
        for f in (asin, acos, acosh, acot, Abs, LambertW, _lambert_minus_one):
            equations.append(Eq(f(x), value))
    # compositions through the kernels
    equations += [Eq(asin(2*x + 1), r), Eq(log(asin(x)), a), Eq(asin(log(x)), r), Eq(acosh(sqrt(x)), r),
                  Eq(2*atan(x) + 1, r), Eq(Abs(exp(x) - 2), r), Eq(sin(2*x + 1), a), Eq(sin(2*x + 1), r)]
    # powers with a real exponent, a number as the exponent, an exponent which is not real
    equations += [Eq(x**s, r), Eq(x**s, a), Eq(x**pi, 2), Eq(x**pi, -2), Eq(x**sqrt(2), r),
                  Eq(x**b, r), Eq(x**b, a), Eq(x**I, 1), Eq(x**I, exp(-pi)), Eq(x**I, 2), Eq(x**(1 + I), r)]
    # the branches of Lambert's function which are not real
    n = Symbol('n', integer=True, positive=True)
    for branch in (Integer(1), Integer(-2), Integer(3), n, -n - 1):
        equations += [Eq(LambertW(x, branch), r), Eq(LambertW(x, branch), a)]
    equations.append(Eq(2*LambertW(x**2 - 1, Integer(2)) + 1, r))
    # functions defined by cases
    case_functions: list[Expr] = [
        Abs(x) + x, Abs(x) - x, Abs(x - 1) + Abs(x + 1), Abs(x - 1) - Abs(x + 1), x*Abs(x), x*Abs(x - 1),
        Abs(x**2 - 1) + x, Abs(Abs(x) - 1) + x, 2*Abs(x - 1) - 3*Abs(x + 2) + x, sign(x)*x**2 + x,
        sign(x - 1) + x/2, max_(x, 1) + x, min_(x, 2*x), max_(x, -x, 1), min_(x**2, x + 2), Heaviside(x) + x,
        x*Heaviside(x - 1), Piecewise((x**2, x < 0), (2*x, True)),
        Piecewise((-x, x < -1), (Integer(1), x <= 1), (x**2, True)), Abs(exp(x) - 2) + exp(x)]
    for g in case_functions:
        equations.append(Eq(g, r))
    equations += [Eq(2*Abs(x) + r*x - 1, 0), Eq(Abs(x - r) + x - 1, 0), Eq(Abs(x - r) + Abs(x + r) - 3, 0),
                  Eq(r*Abs(x) - x**2 + 1, 0), Eq(Abs(x) + x, a), Eq(x*Abs(x), a), Eq(Abs(x) + x, 2),
                  Eq(Abs(x - 1) + Abs(x + 1), 4), Eq(Abs(x) + sign(x), 2)]
    return equations


EQUATIONS: list[Boolean] = _equations()


@pytest.mark.parametrize('i', range(len(EQUATIONS)))
def test_real_functions(i: int) -> None:
    equation = EQUATIONS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('solveset'), equation, x, Reals]))
    assert got != 'SKIP', equation
    assert got == outcome(lambda: solveset(equation, x, Reals)), equation


SIGNS: list[tuple[Expr, str]] = [
    (sqrt(r) - 2, '>'), (sqrt(r) - 2, '>='), (sqrt(r) - 2, '<'), (sqrt(r) - 2, '<='), (2 - sqrt(r), '>'),
    (2 - 3*sqrt(r), '<='), (sqrt(r) + 2, '>'), (sqrt(r) + 2, '<'), (-sqrt(r) - 2, '<'),
    (sqrt(4*r + 1)/2 - Rational(1, 2), '>='), (sqrt(4*r + 1)/2 - Rational(1, 2), '<'), (a, '>'), (sqrt(a), '>'),
    (sqrt(a), '>='), (sqrt(a), 'real'), (-sqrt(a), '>'), (-sqrt(a), '>='), (-sqrt(a), '<='), (1/a, '>'),
    (1/a, 'real'), (1/a, 'nonzero'), (a**Rational(-1, 3), '>'), (r, 'nonzero'), (a + 1, '<'), (a**2, '<'),
    (sqrt(a) + r, '>'), (I, '>'), (Integer(2), 'real'), (log(a), '>'), (a*I, 'real'),
    # 461b4b70: the sign of a quotient of real expressions is that of the product where the denominator is
    # not zero (1/r - 1 < 0 was an error of the core at r = 0), a real square root beside a number is
    # compared on the radicand (sqrt(p) - 1 > 0 for a positive p as p - 1 > 0)
    (1/r - 1, '<'), (1/r - 1, '>='), (1/r - 1, '>'), (1/r - 1, '<='), (1/r - 1, 'real'), (1/r - 1, 'nonzero'),
    (r/(r - 1), '<='), (r/(r - 1) + s, '>'), (1/(r*s) + 1, '<'),
    (sqrt(Symbol('p', positive=True)) - 1, '>'), (2*sqrt(Symbol('p', positive=True)) - 3, '<='),
    (sqrt(Symbol('p', positive=True)) + 1, '>'), (sqrt(Symbol('p', positive=True)) + 1, '<='),
    # 0c9e7fb5, 6bfda19b, d1b8b3f7: a real factor which is not rational, a root of any order beside a real
    # term with parameters, two roots, a root over a real denominator
    (sqrt(2)*sqrt(r) - 1, '>'), (r**Rational(1, 3) - 1, '>='), (sqrt(r) - sqrt(r + 1), '>'),
    (sqrt(2)*sqrt(a), '>='), (sqrt(2)*sqrt(a), 'real'), (-sqrt(3)*a**Rational(1, 3), '<'),
    (-sqrt(a) - a + 1, '<'), (sqrt(r) - r, '<='), (3 - 2**Rational(1, 3)*r**Rational(1, 3), '>'),
    (r/2 - sqrt(r**2/4 - 1), '>='), (2*sqrt(r) - sqrt(r + 3), '<'), (-sqrt(2)*sqrt(r) + sqrt(3 - r), '<='),
    (sqrt(r) + sqrt(r + 1), '<='), (sqrt(r) + sqrt(r + 1), '>'),
    ((r + sqrt(12 - 3*r**2) + 2)/(2*r**2 + 2*r - 4), '<'), ((r + sqrt(12 - 3*r**2) + 2)/(2*r**2 + 2*r - 4), '>='),
    ((r + sqrt(12 - 3*r**2) + 2)/(2*r**2 + 2*r - 4), 'nonzero'),
]


@pytest.mark.parametrize('i', range(len(SIGNS)))
def test_sign_statement(i: int) -> None:
    e, op = SIGNS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('sign_statement'), e, Symbol(op)]))
    assert got != 'SKIP', (e, op)
    assert got == outcome(lambda: sign_statement(e, op)), (e, op)


#: candidates of x**n = w which are real on a half-line of the parameter (0c9e7fb5, real_root_form)
ROOT_FORMS: list[Expr] = [
    -r**Rational(1, 3)/2 + sqrt(3)*I*r**Rational(1, 3)/2, -r**Rational(1, 3)/2 - sqrt(3)*I*r**Rational(1, 3)/2,
    -r**Rational(1, 3), (1 + I)*r**Rational(1, 3), I*r**Rational(1, 4),
    -sqrt(5)*r**Rational(1, 5)/4 - r**Rational(1, 5)/4 + I*r**Rational(1, 5)*sqrt(Rational(5, 8) - sqrt(5)/8),
    -sqrt(5)*r**Rational(1, 5)/4 - r**Rational(1, 5)/4 - I*r**Rational(1, 5)*sqrt(Rational(5, 8) - sqrt(5)/8),
    -(2*r)**Rational(1, 3)/2 + sqrt(3)*I*(2*r)**Rational(1, 3)/2,
]


@pytest.mark.parametrize('i', range(len(ROOT_FORMS)))
def test_real_root_form(i: int) -> None:
    from sympy_extras.core import Tuple
    from sympy_extras.solvers.solvers import real_root_form
    v = ROOT_FORMS[i]
    got = outcome(lambda: rc.logic_call('transcendental', [Symbol('real_root_form'), v]))
    assert got != 'SKIP', v

    def expected() -> Expr | Tuple | Symbol:
        found = real_root_form(v)
        return Symbol('NONE') if found is None else Tuple(found[0], found[1])
    assert got == outcome(expected), v
