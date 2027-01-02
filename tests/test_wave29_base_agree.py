"""The base of the solvers and series rounds in the Rust port against the
Python: the accuracy of ``evalf`` and ``round`` (sympy/sympy#32168, group A),
the zero test of a coefficient (sympy/sympy#32176), ``Piecewise`` simplified,
folded and expanded (sympy/sympy#32181), on the inputs of the Python regression
tests (``test_sympy_issue_32168_A``, ``test_sympy_issue_32181_A``, ``_b``,
``test_numeric_native``)."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Final

import pytest

from sympy_extras._numeric import vanishes
from sympy_extras.core import (Derivative, Float, Function, I, Integer, Number, Pow, Rational, Symbol, Tuple, and_, eq, oo,
                               or_, pi, sqrt, true, zoo)
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.core.logic import Boolean
from sympy_extras.core.relational import gt, lt
from sympy_extras.functions import (Abs, Ci, Piecewise, RisingFactorial, acos, airyai, asin, atan, besselj, cos,
                                    elliptic_k, erf, erf2, exp, gamma, harmonic, li, log, loggamma, piecewise,
                                    piecewise_fold, sin, sinh, zeta)
from sympy_extras.functions.elementary._piecewise_germs import condition_near_zero, piecewise_germ
from sympy_extras.functions.elementary.piecewise import _piecewise_simplify_eq_and, piecewise_simplify
from sympy_extras.integrals.integral import Integral

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x', real=True), Symbol('y', real=True)
a, f = Symbol('a'), Function('f')
PLUS, NO_VALUES = Symbol('+'), Tuple()


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _outcome(compute: Callable[[], Basic]) -> str:
    """The result as text, or the name of the exception."""
    try:
        return str(compute())
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except (TypeError, ValueError) as error:
        return type(error).__name__


def _evalf(e: Expr, digits: int) -> Basic:
    return _call('evalf', e, Integer(digits), NO_VALUES)


def _close(found: Basic, expected: Basic, digits: int) -> bool:
    """Whether two numbers agree to ``digits`` digits in each part, or two
    other expressions are the same."""
    if found == expected:
        return True
    if not isinstance(found, Expr) or not isinstance(expected, Expr):
        return False
    for u, v in zip(found.as_real_imag(), expected.as_real_imag()):
        if not isinstance(u, Number) or not isinstance(v, Number):
            return False
        p, q = u.exact_value(), v.exact_value()
        if p is None or q is None:
            return False
        if p != q and abs(p - q) > abs(q)*Fraction(1, 10**(digits - 2)):
            return False
    return True


Z0: Final = (pi + 1)**2 - pi**2 - 2*pi - 1
D0: Final = sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6))
TINY: Final = sqrt(Integer(10)**240 + 1) - Integer(10)**120


def _near(n: int, k: int, sign: int = 1) -> Expr:
    """``n + sign*10**-k``."""
    return Rational(n*10**k + sign, 10**k)


NUMBERS: Final[list[tuple[Expr, int]]] = [
    # EA2: special functions of arguments rounded to the working precision
    (gamma(_near(-10, 12)), 15), (besselj(0, 10**10 + Rational(1, 3)), 15), (besselj(0, 10**10 + Rational(1, 3)), 20),
    (besselj(0, 10**10 + Rational(1, 3)), 30), (zeta(_near(1, 20)), 15), (li(_near(1, 20)), 15),
    (Ci(10**30 + Rational(1, 3)), 15), (airyai(-10**22 - Rational(1, 7)), 15), (gamma(_near(-10, 30)), 15),
    (elliptic_k(_near(1, 25, -1)), 15), (sin(10**30 + Rational(1, 3))*gamma(Rational(1, 3)), 15),
    (acos(_near(1, 40, -1))*erf(1), 15), (Pow(_near(1, 20), Integer(10)**20)*gamma(Rational(1, 3)), 15),
    (gamma(Rational(1, 3)) + besselj(0, 3), 15),
    (erf2(Rational(1, 3), Rational(1, 3) + Rational(1, 10**30)), 20), (harmonic(Rational(1, 10**40)), 15),
    (RisingFactorial(-26, Rational(-19, 3)), 15), (acos(_near(1, 200, -1))*erf(1), 15), (li(_near(1, 100)), 15),
    (gamma(_near(-10, 300)), 15),
    # EA4: two zeros do not agree
    (log(_near(1, 120)), 15), (log(_near(1, 130)), 15), (log(_near(1, 130, -1)), 15), (log(1 + exp(-300)), 15),
    (acos(_near(1, 100, -1)), 15), (log(_near(1, 700)), 15), (log(_near(1, 700)), 1000),
    # EA5: functions of a hidden zero, and tiny numbers which are not zero
    (Z0, 15), (sqrt(Z0), 15), (sqrt(-Z0), 15), (sqrt(Abs(Z0)), 15), (Z0**Rational(1, 3), 15), (atan(Z0), 15),
    (erf(Z0), 15), (sinh(Z0), 15), (Z0**pi, 15), (sin(Z0), 15), (Abs(sqrt(D0)), 15), (2 + Z0 - 2, 15), (1/sqrt(Z0), 15),
    (3 + Z0, 15), (TINY, 15), (sin(TINY), 15), (1/TINY, 15), (sin(1)**2 + cos(1)**2 - 1 + exp(-400), 15),
    (loggamma(sin(1)**2 + cos(1)**2 - 1 + exp(-400)), 15), (gamma(sin(1)**2 + cos(1)**2 - 1 + exp(-400)), 15),
]


@pytest.mark.parametrize('e, digits', NUMBERS, ids=lambda v: str(v)[:40])
def test_evalf(e: Expr, digits: int) -> None:
    found, expected = _evalf(e, digits), e.evalf(digits)
    assert _close(found, expected, digits), (found, expected)


def test_no_value_beyond_the_resolution() -> None:
    far = gamma(_near(-10, 1000))
    assert _evalf(far, 15).has(far.args[0])


@pytest.mark.parametrize('e, places', [
    (oo, None), (-oo, 2), (zoo, None), (oo*I, None), (1 + oo*I, 2), (oo + I, None), (Rational(5, 2) - oo*I, None),
    (oo + pi*I, 2), (Float(2.5) + 3*I, None)], ids=str)
def test_round_with_an_infinite_part(e: Expr, places: int | None) -> None:
    given = [] if places is None else [Integer(places)]
    assert _call('with_floats', Symbol('number_of'), Symbol('round'), e, *given) == e.round(places)


C9: Final = cos(2*pi/9)


@pytest.mark.parametrize('e', [
    (1 + I)**2 - 2*I, 1/(sqrt(2) - 1) - sqrt(2) - 1, D0, 2*sin(1)*cos(1) - sin(2), log(6) - log(2) - log(3),
    (a + 1)**2 - a**2 - 2*a - 1, sin(a)**2 + cos(a)**2 - 1, 2**(2*a) - 4**a, a*D0, Integer(3), sqrt(2) - 1, a, a + 1,
    sin(a), exp(a), asin(a) + atan(a), D0 + Rational(1, 10**30), (a + 1)**2 - a**2,
    16*C9**4 - 32*C9**3 - 12*C9**2 + 26*C9 - 4, 16*C9**4 - 32*C9**3 - 12*C9**2 + 26*C9 - 3], ids=str)
def test_vanishes(e: Expr) -> None:
    expected = vanishes(e)
    assert expected is not None
    assert str(_call('reliable', Symbol('vanishes'), e)) == str(expected)


def _pairs(*pairs: tuple[Expr, Boolean]) -> Expr:
    return piecewise(*pairs)


def _integral(e: Expr) -> Expr:
    return Integral(e, x, 0, 1)


SIMPLIFIED: Final[list[Expr]] = [
    _pairs((Integer(0), and_(x >= 0, x <= 1)), (x, and_(x > 1, x < 2)), (Integer(5), true)),
    _pairs((Integer(1), and_(x >= 3, x <= 4)), (Integer(2), and_(x > 4, x < 6)), (Integer(3), x < 10)),
    _pairs((Integer(1), x <= 0), (Integer(2), and_(x > 0, x < 1)), (Integer(3), true)),
    _pairs((_integral(f(x)), eq(f(x), 0)), (Integer(1), true)),
    _pairs((Derivative(f(x), x), eq(f(x), 0)), (Integer(1), true)),
    _pairs((Derivative(f(x), x, x), eq(Derivative(f(x), x), 0)), (Integer(1), true)),
    _pairs((Integral(f(x)*y, y, 0, 1) + f(x)*x + 3, eq(f(x), 0)), (Integer(1), true)),
    _pairs((Integer(1), and_(eq(f(x), 0), 1/f(x) > 1)), (Integer(2), true)),
    _pairs((Integer(1), and_(eq(f(x), -1), sqrt(f(x)) < y)), (Integer(2), true)),
    _pairs((Integer(1), and_(eq(x, 0), 1/x > 1)), (Integer(2), true)),
    # the isolated points of a condition, and bounds in another symbol (sympy/sympy#32180 SI2, SI11)
    _pairs((Integer(1), Abs(x) <= 0), (Integer(2), true)),
    _pairs((Integer(1), (x - 3)*(x - 1)**2 >= 0), (Integer(2), true)),
    _pairs((Integer(1), x > 2), (Integer(2), x > y), (Integer(3), true)),
]


@pytest.mark.parametrize('e', SIMPLIFIED, ids=str)
def test_piecewise_simplify(e: Expr) -> None:
    assert _outcome(lambda: _call('piecewise_simplify', e)) == _outcome(lambda: piecewise_simplify(e))


def test_equations_which_become_true_or_false() -> None:
    for pairs in ([(x + y, and_(eq(x, 0), eq(x, 1))), (Integer(2), true)],
                  [(x + y + 1, and_(eq(x, 0), eq(y, x), eq(y, 0))), (Integer(2), true)],
                  [(Integer(1), and_(eq(f(x), 0), 1/f(x) > 1)), (Integer(2), true)]):
        given = Tuple(*[Tuple(e, c) for e, c in pairs])
        expected = Tuple(*[Tuple(e, c) for e, c in _piecewise_simplify_eq_and(list(pairs))])
        assert _call('piecewise_germs', Symbol('equations'), given) == expected


RAW: Final = Piecewise((Integer(1), x < 0), (Integer(1), x < 1), (Integer(2), true))
INNER: Final = piecewise((x, x < 1), (Integer(0), true))
FOLDED: Final[list[Expr]] = [
    Piecewise((Integer(1), x <= 0), (Integer(2), x <= -1), (Integer(3), x < -2), (Integer(4), x <= 0)),
    piecewise((Integer(7), y >= 0), (Integer(8), true)) + piecewise((Integer(9), and_(y >= 0, x < y)), (Integer(10), true)),
    f(RAW), RAW + y, 2*RAW, Piecewise((RAW, y < 0), (Integer(3), true)),
    piecewise((Integral(INNER, x, 0, 2), y < 0), (Integer(1), true)),
    y + Integral(INNER, x, 0, 2)*piecewise((Integer(1), y < 0), (Integer(2), true)),
]


@pytest.mark.parametrize('e', FOLDED, ids=str)
def test_piecewise_fold(e: Expr) -> None:
    for name, evaluate in (('piecewise_fold', True), ('piecewise_fold_none', None), ('piecewise_fold_false', False)):
        if evaluate is False and isinstance(e, Piecewise) and e.has(Integral):
            # (the Python recurses without end there; the branches as they are)
            assert _call(name, e) == e
            continue
        assert _call(name, e) == piecewise_fold(e, evaluate), name


P: Final = piecewise((exp(x), lt(x, 1)), (cos(x), true))
STEP: Final = piecewise((cos(x), lt(x, -1)), (exp(x), true))
SIGNED: Final = piecewise((x, gt(x, 0)), (-x, true))*exp(x)
SERIES: Final[list[tuple[Expr, int, int, str]]] = [
    (P*sin(x), 0, 3, '+'), (P*(1 + x), 0, 3, '+'), (P/x, 0, 2, '+'), (log(P), 0, 3, '+'), (Integer(2)**P, 0, 2, '+'),
    (P.diff(x)*x, 0, 3, '+'), (STEP*sin(x), -3, 2, '+'), (P*sin(x), 1, 2, '+'), (P*sin(x), 1, 2, '-'),
    (P*sin(x), 0, 3, '-'), (SIGNED, 0, 3, '+'), (SIGNED, 0, 3, '-'),
    (piecewise((exp(x), lt(y, 1)), (cos(x), true))*sin(x), 0, 3, '+'),
    (piecewise((exp(x), lt(x, y)), (cos(x), true))*sin(x), 0, 3, '+'),
]


@pytest.mark.parametrize('e, point, n, direction', SERIES, ids=str)
def test_series_of_a_piecewise(e: Expr, point: int, n: int, direction: str) -> None:
    found = _call('series', Symbol('series'), e, x, Integer(point), Integer(n), Symbol(direction))
    assert found == e.series(x, point, n, dir=direction)


def test_nseries_of_a_piecewise() -> None:
    for e in (P*sin(x), piecewise((exp(x), lt(x, y)), (cos(x), true))*sin(x)):
        assert _call('series', Symbol('nseries'), e, x, Integer(3)) == e.nseries(x, 0, 3)


@pytest.mark.parametrize('c', [lt(x, y), lt(x, 1), lt(x*log(x), 0), gt(sin(x), y), lt(1/x, 1), lt(x*y, 0), eq(x*y, 0),
                               eq(x, 0), or_(lt(x, y), gt(x, 2)), and_(lt(x, y), gt(x, -1))], ids=str)
def test_condition_near_zero(c: Boolean) -> None:
    expected = condition_near_zero(c, x)
    assert _call('piecewise_germs', Symbol('near_zero'), c, x) == (NO_VALUES if expected is None else expected)


def test_piecewise_germ() -> None:
    for p in (P, piecewise((exp(x), lt(x, y)), (cos(x), true)), piecewise((exp(x), lt(x*y, 0)), (cos(x), true))):
        assert isinstance(p, Piecewise)
        expected = piecewise_germ(p, x)
        assert _call('piecewise_germs', Symbol('germ'), p, x) == (NO_VALUES if expected is None else expected)


def test_leading_term_of_a_condition_of_the_parameters() -> None:
    for c in (and_(x < 1, y > 0), or_(x < 1, y > 0)):
        p = piecewise((sin(x)/x, c), (x, true))
        assert _outcome(lambda: _call('series', Symbol('leading'), p, Tuple(x))) == _outcome(lambda: p.as_leading_term(x))


def test_limit_with_conditions_of_the_parameters() -> None:
    z = Symbol('z', real=True)
    for c in (and_(x < 1, y > 0, z > 0), and_(y < 0, z < 0), or_(y < 0, z < 0), or_(x > 1, y > 0), and_(x > 0, y > 0)):
        p = piecewise((sin(x)/x, c), (x, true))
        assert _call('series', Symbol('limit'), p, x, Integer(0), PLUS) == limit(p, x, Integer(0)), c


def test_expansion_of_a_noncommutative_exponential() -> None:
    m, n = Symbol('m', commutative=False), Symbol('n', commutative=False)
    for e in (exp(m + n), exp(x + y), 2**(m + n)):
        assert rc.expand(e) == e.expand(), e
