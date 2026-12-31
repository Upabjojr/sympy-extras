"""Integration round 32, tasks CP1 and MG2, in the Rust port against the
Python: the definite integrals of functions with complex values over a
real range by an antiderivative made continuous along it
(``integrals/branchcuts.py`` and its hook in ``antiderivative_integral``)
and the Laplace transforms of families of symbolic order
(``integrals/symbolic_order.py``), on the inputs of the regression tests
(``integrals/tests/test_round32_CP1.py``, ``test_round32_MG2.py``)."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional, Sequence

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.assumptions.facts import element
from sympy_extras.functions import (Abs, acos, acosh, acot, acoth, asec, asinh, atan, cos, cosh, exp, floor, log, sec,
                                    sin, sinh, tan)
from sympy_extras.functions.special.bessel import besseli, besselj, besselk, bessely
from sympy_extras.functions.special.polynomials import assoc_laguerre, hermite, laguerre
from sympy_extras.integrals.antiderivative import antiderivative_integral
from sympy_extras.integrals.branchcuts import (complex_valued, continuous_definite_integral, cut_arguments, cut_points,
                                               side_limit)
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.symbolic_order import (elementary_bessel, half_integer_bessel_integral,
                                                   symbolic_order_integral)
from sympy_extras.sets import Integers
from sympy_extras.settings import configure

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
Z, ONE, TWO = Integer(0), Integer(1), Integer(2)
HALF = Rational(1, 2)
z = Symbol('z')


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_([a-zA-Z]+)_?\d+\b', r'\1', str(found))


def _call(module: str, name: str, *args: Basic) -> Basic:
    found = rc.logic_call('antiderivative', [Symbol(module), Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


def _or_none(found: Optional[Expr]) -> Basic:
    return NONE if found is None else found


def _points(found: Optional[Sequence[Expr]]) -> Basic:
    return NONE if found is None else Tuple(*found)


def _value(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


# ---------------------------------------------------------------------------
# CP1: the points

ARGUMENTS: Final[list[Expr]] = [
    log(z + I) + atan(z)/z + tan(z) + sqrt(z - I),
    floor(z),
    acoth(z) + acot(z) + asec(z) + acosh(z) + asinh(z),
    exp(z)*Abs(z - 1) + 2**z + z**-3,
]


@pytest.mark.parametrize('case', range(len(ARGUMENTS)))
def test_cut_arguments(case: int) -> None:
    f = ARGUMENTS[case]

    def expected() -> Basic:
        found = cut_arguments(f, z)
        return NONE if found is None else Tuple(Tuple(*found[0]), Tuple(*found[1]))
    assert _text(lambda: _call('branchcuts', 'cut_arguments', f, z)) == _text(expected)


_NESTED = log(2*z + 2*sqrt(z**2 + I*z - 3) + I)

POINTS: Final[list[tuple[Expr, Expr, Expr]]] = [
    (_NESTED, -ONE, ONE),
    (_NESTED, ONE, TWO),
    (acot(z - 1) + log(z**2 - Rational(1, 4)), Z, TWO),
    (asinh(z - 2*I), -ONE, ONE),
    (log(z + I), -Integer(5), Integer(5)),
    (-2*I*(I*z - 1)**Rational(3, 2)/3, -ONE, ONE),
    (tan(z), Z, Integer(4)),
    (log(z + Symbol('a')), Z, ONE),
]


@pytest.mark.parametrize('case', range(len(POINTS)))
def test_cut_points(case: int) -> None:
    f, a, b = POINTS[case]
    assert _text(lambda: _call('branchcuts', 'cut_points', f, z, a, b)) == _text(lambda: _points(cut_points(f, z, a, b)))
    with configure(numerical_checks=False):
        expected = _text(lambda: _points(cut_points(f, z, a, b)))
    assert _text(lambda: _call('branchcuts', 'without_checks', Symbol('cut_points'), f, z, a, b)) == expected


LIMITS: Final[list[tuple[Expr, Expr, int]]] = [
    (sqrt(I*z - 1), Z, 1),
    (sqrt(I*z - 1), Z, -1),
    (log(I*z - 1), Z, -1),
    (log(I*z - 1), Z, 1),
    (z*log(z), Z, 1),
    (log(z) - log(2*z), Z, 1),
    (acot(z), Z, 1),
    (acot(z), Z, -1),
    (atan(z), oo, -1),
    (atan(z), -oo, 1),
    (atan(sqrt(1 - I*z)/sqrt(-1 + I)), ONE, -1),
]


@pytest.mark.parametrize('case', range(len(LIMITS)))
def test_side_limits(case: int) -> None:
    f, point, side = LIMITS[case]
    assert _text(lambda: _call('branchcuts', 'side_limit', f, z, point, Integer(side))) == \
        _text(lambda: _or_none(side_limit(f, z, point, side)))


# ---------------------------------------------------------------------------
# CP1: the integrals

INTEGRALS: Final[list[tuple[Expr, Expr, Expr]]] = [
    (log(I*z - 1), -ONE, ONE),
    (sqrt(I*z - 1), -ONE, ONE),
    (1/sqrt(1 - (I*z + 2)**2), -ONE, ONE),
    (z*sqrt(z**2 + I*z - 1), -ONE, ONE),
    (-z + 1/sqrt(z**2 + I*z - 3), -ONE, ONE),
    (sin(z) - 1/sqrt(z**2 + I*z - 1), -ONE, ONE),
    (exp(-z) + 1/sqrt(z**2 + I*z - 1), -ONE, ONE),
    (1/sqrt(z**2 - I*z - 2) + (z + 2)**(-2), -ONE, ONE),
    (log(1 - z**2) - 1/sqrt(I/(z - I)), -ONE, ONE),
    (acoth((1 - z)/(z + 1))/sqrt(I*z), Z, ONE),
    (acos(z) - acoth(z - 1), Z, ONE),
    (acoth(z) - asec(z - 1) + pi, Z, ONE),
    (acoth(z)/(z + 3)**3, -ONE, ONE),
    (-acosh(1/z) - acoth(z - 1), -ONE, ONE),
    # divergent: refused
    (-z/((z - 1)*sqrt(-I*z + 1)), Z, ONE),
    (1/(z - HALF), Z, ONE),
    (-z/((z - 1)*sqrt(1/(z - I))), Z, ONE),
    (sqrt(1 - 1/sqrt(I*z))/(z**2 - 1), Z, ONE),
    (-z**2*sqrt(1/(z - I))/(z**2 - 1), Z, ONE),
    # term by term, the absolute values written without them, by parts
    (sqrt(z**2 - I*z - 2) + 1/sec(z - 1), -ONE, ONE),
    (log(Abs(z - 1)) + 1/sqrt(z**2 + I*z - 1), -ONE, ONE),
    (acoth(1/sqrt(z**2 - z + 1)), -ONE, ONE),
    (atan(z)/(z*sqrt(z*(z + 1))), Z, ONE),
    # reversed, infinite, empty
    (sqrt(I*z - 1), ONE, -ONE),
    (1/(z - I)**2, -oo, oo),
    (sqrt(I*z - 1), ONE, ONE),
]


@pytest.mark.parametrize('case', range(len(INTEGRALS)))
def test_continuous_definite_integrals(case: int) -> None:
    f, a, b = INTEGRALS[case]
    assert _text(lambda: _call('branchcuts', 'integral', f, z, a, b)) == \
        _text(lambda: _or_none(continuous_definite_integral(f, z, a, b)))


@pytest.mark.parametrize('case', [1, 14])
def test_without_numerical_checks(case: int) -> None:
    # the limit of atan at its branch point I was its principal value, finite,
    # and the divergent integral got a value
    f, a, b = INTEGRALS[case]
    with configure(numerical_checks=False):
        expected = _text(lambda: _or_none(continuous_definite_integral(f, z, a, b)))
    assert _text(lambda: _call('branchcuts', 'without_checks', Symbol('integral'), f, z, a, b)) == expected


VALUED: Final[list[tuple[Expr, Expr, Expr]]] = [
    (log(I*z - 1), -ONE, ONE),
    (acoth(z) - asec(z - 1) + pi, Z, ONE),
    (atan(z)/(z*sqrt(z*(z + 1))), Z, ONE),
    (acoth(z), TWO, oo),
    (acoth(z), TWO, Integer(3)),
    (log(z + Symbol('a')), Z, ONE),
]


@pytest.mark.parametrize('case', range(len(VALUED)))
def test_complex_valued(case: int) -> None:
    f, a, b = VALUED[case]
    assert _call('branchcuts', 'complex_valued', f, z, a, b) == (true if complex_valued(f, z, a, b) else false)


HOOKED: Final[list[tuple[Expr, Expr, Expr]]] = [
    (1/sqrt(1 - (I*z + 2)**2), -ONE, ONE),
    (-z/((z - 1)*sqrt(-I*z + 1)), Z, ONE),
    (sqrt(I*z - 1), -ONE, ONE),
]


@pytest.mark.parametrize('case', range(len(HOOKED)))
def test_antiderivative_integral_of_a_complex_integrand(case: int) -> None:
    # the bugs: the cut of asinh(z - 2*I) at 0 missed, a finite value for a
    # divergent integral
    f, a, b = HOOKED[case]

    def expected() -> Basic:
        found = antiderivative_integral(f, z, a, b)
        return NONE if found is None else found.value
    assert _text(lambda: rc.logic_call('antiderivative', [Symbol('integral'), f, z, a, b])) == _text(expected)


def test_a_complex_piece_with_a_known_antiderivative() -> None:
    # the piece of the driver where the radical is imaginary: declined by
    # continuous_definite_integral, the cuts of antiderivative_integral
    # checked by quadrature
    f = z + sqrt(z**3 - 2)
    assert _text(lambda: rc.logic_call('definite', [Symbol('integral'), f, z, Z, TWO, Tuple(), Tuple()])) == \
        _text(lambda: definite_integral(f, (z, Z, TWO)))


# ---------------------------------------------------------------------------
# MG2: Laplace transforms of families of symbolic order

t = Symbol('t')
s, a_, b_, k = (Symbol(name, positive=True) for name in ('s', 'a', 'b', 'k'))
n = Symbol('n', integer=True, nonnegative=True)
p, c, nu, mu, beta, alpha, m = (Symbol(name) for name in ('p', 'c', 'nu', 'mu', 'beta', 'alpha', 'm'))
COUNT: Final[list[Boolean]] = [element(n, Integers), n >= 0]
_D = a_/2 - b_/2
_DECAY = exp(t*(-a_/2 - b_/2))

FAMILIES: Final[list[tuple[Expr, list[Boolean]]]] = [
    # Maxima's rtest_hypgeo 64, 65, 179, 180, 252, 68, 69, 71
    (exp(-s*t)*hermite(2*n, sqrt(t))/sqrt(t), COUNT),
    (exp(-s*t)*hermite(2*n + 1, sqrt(t)), COUNT),
    (exp(-s*t)*sin(a_*t)**(2*n), COUNT),
    (exp(-s*t)*sin(a_*t)**(2*n + 1), COUNT),
    (exp(-s*t)*besseli(HALF, t)**2, [s > 0]),
    (sqrt(pi)*(t/(a_ - b_))**(k - HALF)*exp(-s*t)*_DECAY*besseli(k - HALF, t*_D), [s > 0, k > 0]),
    (t*(besseli(0, t*_D) + besseli(1, t*_D))*exp(-s*t)*_DECAY, [s > 0]),
    (k*exp(-s*t)*_DECAY*besseli(k, t*_D)/t, [s > 0, k > 0]),
    # the polynomials
    (exp(-p*t)*hermite(2*n, c*sqrt(t)), COUNT),
    (exp(-p*t)*hermite(2*n + 1, c*sqrt(t)), COUNT),
    (exp(-p*t)*t**beta*hermite(2*n, sqrt(t)), COUNT),
    (exp(-p*t)*hermite(2*n, c*t), COUNT),
    (exp(-p*t)*laguerre(n, c*t), COUNT),
    (exp(-p*t)*t**alpha*assoc_laguerre(n, alpha, c*t), COUNT + [alpha > -1]),
    # the Bessel functions
    (exp(-p*t)*t**beta*besseli(nu, c*t), [nu > -1]),
    (exp(-p*t)*t**beta*besselj(nu, c*t), [nu > -1]),
    (exp(-p*t)*t**beta*besseli(nu, c*sqrt(t)), [nu > -1]),
    (exp(-p*t)*t**beta*besselj(nu, c*sqrt(t)), [nu > -1]),
    (exp(-p*t)*t**beta*besseli(nu, c*t)*besseli(mu, c*t), [nu > 0, mu > 0]),
    (exp(-p*t)*t**beta*besselj(nu, c*t)*besselj(mu, c*t), [nu > 0, mu > 0]),
    (sqrt(t)*exp(-t)*besselk(HALF, t), []),
    (t**2*exp(-t)*besselk(Rational(3, 2), t), []),
    (t**2*exp(-p*t)*besselk(n + HALF, c*t), COUNT + [c > 0]),
    (t**2*exp(-p*t)*besselk(-n - HALF, c*t), COUNT + [c > 0]),
    (t**beta*exp(-p*t)*besselk(HALF, t), []),
    (t**2*exp(-p*t)*bessely(n + HALF, c*t), COUNT),
    (t**2*exp(-p*t)*bessely(-n - HALF, c*t), COUNT),
    (sqrt(t)*exp(-s*t)*bessely(HALF, t), []),
    (exp(-s*t)*besselj(0, a_*t)**2, []),
    # refused
    (exp(-p*t)*besselk(nu, t), []),
    (exp(-p*t)*besselk(HALF, c*t), []),
    (exp(-s*t)*hermite(m, sqrt(t)), []),
    (exp(-s*t)*hermite(n, sqrt(t)), COUNT),
    (exp(-s*t)*sin(t)**m, []),
    (exp(-s*t)*besseli(nu, t), []),
    (exp(-s*t)*besselj(nu, t)**2, [nu > -1]),
    (besselj(nu, t)*t**beta, [nu > -1]),
    (exp(-s*t)*besselj(t, t), []),
    (t*exp(-s*t)*sin(t)**(2*n), COUNT),
] + [(exp(-p*t)*kind(c*t)**exponent, COUNT) for kind in (sin, sinh, cos, cosh) for exponent in (2*n, 2*n + 1, n)]


@pytest.mark.parametrize('case', range(len(FAMILIES)))
def test_symbolic_order_integrals(case: int) -> None:
    f, facts = FAMILIES[case]
    assert _text(lambda: _call('symbolic_order', 'integral', f, t, Z, oo, Tuple(*facts))) == \
        _text(lambda: _value(symbolic_order_integral(f, t, Z, oo, facts)))


def test_another_range_is_refused() -> None:
    f = exp(-s*t)*besselj(1, t)
    assert symbolic_order_integral(f, t, ONE, oo) is None
    assert _call('symbolic_order', 'integral', f, t, ONE, oo, Tuple()) == NONE


BESSEL: Final[list[Expr]] = [kind(order, z) for kind in (besselj, bessely, besseli, besselk)
                             for order in (HALF, -HALF, Rational(3, 2), Rational(-3, 2), Rational(5, 2))] + [
    besselj(nu, z), besseli(HALF, z)**2, z*besselk(HALF, 2*z) + besselj(1, z)]


@pytest.mark.parametrize('case', range(len(BESSEL)))
def test_elementary_bessel(case: int) -> None:
    f = BESSEL[case]
    assert _text(lambda: _call('symbolic_order', 'elementary', f)) == _text(lambda: elementary_bessel(f))


HALF_INTEGER: Final[list[Expr]] = [
    sqrt(t)*exp(-t)*besselk(HALF, t),
    t*exp(-s*t)*besselj(-HALF, t)**2,
    exp(-s*t)*besselj(1, t),
]


@pytest.mark.parametrize('case', range(len(HALF_INTEGER)))
def test_half_integer_bessel_integrals(case: int) -> None:
    f = HALF_INTEGER[case]
    assert _text(lambda: _call('symbolic_order', 'half_integer', f, t, Z, oo, Tuple())) == \
        _text(lambda: _value(half_integer_bessel_integral(f, t, Z, oo)))
