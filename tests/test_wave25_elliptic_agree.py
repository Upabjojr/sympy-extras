"""Indefinite elliptic integrals in Legendre's forms (integration round 31,
tasks L1 and L2, and the hooks of the round in ``indefinite.py``) in the Rust
port against the Python, on the inputs of the regression tests
``integrals/tests/test_round31_L1.py``, ``test_round31_L2.py``,
``test_round31_merge.py`` and of the changed case of
``test_sympy_recent_b.py``."""
from __future__ import annotations

import re
from typing import Callable, Final, Optional

import pytest

from sympy_extras.core import Expr, I, Rational, Symbol, Tuple, lt
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, true
from sympy_extras.functions import atan, cos, cosh, exp, sin, sinh, sqrt, tan
from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative
from sympy_extras.integrals.elliptic_trigonometric import sine_reduction, trigonometric_elliptic_antiderivative
from sympy_extras.integrals.indefinite import indefinite_integral, is_antiderivative, verified_antiderivative

from .conftest import load

rc = load("sympy_extras_rs.core")
x, w, k, a, b = Symbol('x'), Symbol('w'), Symbol('k'), Symbol('a'), Symbol('b')
kp, ap, bp = Symbol('k', positive=True), Symbol('a', positive=True), Symbol('b', positive=True)
xp = Symbol('x', positive=True)
NONE: Final[Symbol] = Symbol('NONE')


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
    return re.sub(r'\b_?([a-zA-Z]+)(_[a-z]+)?_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _or_none(found: Optional[Expr]) -> Basic:
    return NONE if found is None else found


def _indefinite(f: Expr, *facts: Boolean, variable: Symbol = x) -> str:
    return _agree(lambda: rc.logic_call('elliptic', [Symbol('indefinite'), f, variable, Tuple(*facts)]),
                  lambda: _or_none(elliptic_antiderivative(f, variable, list(facts))))


def _trigonometric(f: Expr) -> str:
    return _agree(lambda: rc.logic_call('elliptic', [Symbol('trigonometric'), f, x]),
                  lambda: _or_none(trigonometric_elliptic_antiderivative(f, x)))


# ---------------------------------------------------------------------------
# R(x, sqrt(P)), P a cubic or a quartic (task L1)

ALGEBRAIC: list[Expr] = [
    1/sqrt(x**3 + 1), x/sqrt(1 - x**3), 1/sqrt((1 - x**2)*(1 - 4*x**2)), x**2/sqrt(1 - x**4), sqrt(1 - x**4),
    # third kinds, with a pole of the integrand on the real line
    1/((x - 2)*sqrt(x**3 - x)), (x + 1)/((x - 3)**2*sqrt(x**4 - 1)),
    1/sqrt(x*(x - 1)*(x - 2)*(x - 3)), 1/sqrt((x**2 + 1)*(x**2 + 4)), 1/sqrt(x**4 + 1),
    # irreducible factors split with radicals
    1/sqrt(x**3 + 2), (x**2 + 1)/sqrt(x**4 + 3*x**2 + 1), 1/sqrt(x**4 - 2),
    # elementary parts
    x + 1/sqrt(x**3 + 1) + 1/(x*sqrt(x**3 + 1)), 1/(x*sqrt(x**3 + 1)),
    # several square roots
    1/(sqrt(x)*sqrt(x**2 - 1)), sqrt((1 - x**2)/(4 - x**2)),
    sqrt(x)/sqrt(x**3 + 1) + sqrt(x)*sqrt(x**3 + 1),
    # products of radicals in the constants
    (x**2 + 2*x + 3)/sqrt((x - 2)*(x + 3)*(x**2 + 1)),
    3*x/(sqrt((x**2 - 2*x + 5)*(x**2 + 2*x + 2))*(x**2 + 2))]


@pytest.mark.parametrize('i', range(len(ALGEBRAIC)))
def test_algebraic(i: int) -> None:
    assert _indefinite(ALGEBRAIC[i]) != 'NONE'


ALGEBRAIC_REFUSED: list[Expr] = [
    1/sqrt(x**5 + 1), 1/sqrt(x**2 + 1), exp(x)/sqrt(x**3 + 1), 1/sqrt((x - 1)**2*(x + 1)*(x + 2)),
    1/sqrt(x**4 + x + 1), 1/sqrt(x**3 - 3*x + 1)]


@pytest.mark.parametrize('i', range(len(ALGEBRAIC_REFUSED)))
def test_algebraic_refused(i: int) -> None:
    assert _indefinite(ALGEBRAIC_REFUSED[i]) == 'NONE'


def test_algebraic_parameters() -> None:
    assert _indefinite(1/sqrt((1 - x**2)*(1 - kp**2*x**2)), lt(kp, 1)) != 'NONE'
    assert _indefinite(1/sqrt((x**2 + ap**2)*(x**2 + bp**2)), lt(ap, bp)) != 'NONE'
    assert _indefinite(1/sqrt(x**3 + ap**3)) != 'NONE'
    # without the facts
    _indefinite(1/sqrt((1 - x**2)*(1 - kp**2*x**2)))
    _indefinite(1/sqrt((x**2 + ap**2)*(x**2 + bp**2)))


def test_variable_with_assumptions() -> None:
    assert 'elliptic_f' in _indefinite(1/sqrt(xp**3 - xp), variable=xp)


# ---------------------------------------------------------------------------
# rational functions of sines and cosines and one square root (task L2)

TRIGONOMETRIC: list[Expr] = [
    1/sqrt(1 - 4*sin(x)**2), sqrt(1 - sin(x)**2/2), sin(x)**2/sqrt(1 - sin(x)**2/3),
    1/((1 + sin(x)**2)*sqrt(2 - sin(x)**2)), 1/sqrt(cos(x)), sqrt(cos(x)), sqrt(cosh(x)),
    1/sqrt(1 + 2*sin(x)**2), sqrt(1 - Rational(7, 8)*sin(x)**2),
    # real forms
    1/sqrt(3*sin(x)**2 - 1), 1/sqrt(-1 - sin(x)**2), 1/((1 - 2*sin(x)**2)*sqrt(1 - sin(x)**2/3)),
    1/((1 - 8*sin(x)**2)*sqrt(1 - 4*sin(x)**2)), 1/sqrt(1 + 3*sin(x)**2),
    1/((1 + sin(x)**2 + sin(x)**4)*sqrt(1 - sin(x)**2/2)),
    # half angles and shifts
    sqrt(5 - 4*cos(x)), 1/sqrt(2 + sin(x)), 1/sqrt(1 + cos(x)/2), cos(2*x)/sqrt(2 - cos(x)), sqrt(sin(x)),
    1/sqrt(1 - sin(2*x)/2), sqrt(1 - sin(3*x)**2/2), 1/sqrt(2 + sin(x) + cos(x)), 1/sqrt(1 + 3*cos(x) + 4*sin(x)),
    1/sqrt(sin(x) + cos(x)),
    # hyperbolic
    1/sqrt(1 + sinh(x)**2/2), 1/sqrt(cosh(x)), sqrt(1 + 2*cosh(x)**2), cosh(x)**2/sqrt(1 + sinh(x)**2/2),
    sinh(x)**2/sqrt(cosh(x)), 1/sqrt(2*cosh(x) - 1),
    # rational functions
    1/(sin(x)**2*sqrt(1 - sin(x)**2/2)), 1/(cos(x)**2*sqrt(1 - sin(x)**2/2)), sqrt(1 - sin(x)**2/2)**3,
    1/sqrt(1 - sin(x)**2/2)**3, 1/((2 - sin(x)**2)**2*sqrt(1 - sin(x)**2/2)), 1/(sqrt(1 - sin(x)**2/2) + 1),
    sin(x)**4/sqrt(1 - 4*sin(x)**2), tan(x)*sqrt(1 - sin(x)**2/2), 1/((2 + sin(x))*sqrt(1 - sin(x)**2/2)),
    sin(x) + sqrt(1 - sin(x)**2/2),
    # elementary parts
    sin(x)/sqrt(1 + cos(x)**2), cos(x)**3/sqrt(1 + sin(x)**2), sin(2*x)/sqrt(1 + sin(x)**2),
    # parameters
    1/sqrt(1 - k**2*sin(x)**2), sqrt(1 + k*sin(x)**2), 1/((1 + k*sin(x)**2)*sqrt(1 - sin(x)**2/2)),
    sqrt(a + b*sin(x)**2), sin(x)**2/sqrt(a - b*sin(x)**2), 1/sqrt(a + b*cos(x))]


@pytest.mark.parametrize('i', range(len(TRIGONOMETRIC)))
def test_trigonometric(i: int) -> None:
    assert _trigonometric(TRIGONOMETRIC[i]) != 'NONE'


TRIGONOMETRIC_REFUSED: list[Expr] = [
    x*sqrt(1 - sin(x)**2/2), exp(x)*sqrt(1 - sin(x)**2/2), sqrt(sinh(x)), sqrt(1 + sin(x) + sin(x)**2),
    sqrt(1 - sin(x)**2), sqrt(sin(x)**2), sqrt(1 - sin(x)**2/2)*sqrt(sin(x)),
    1/((1 + sin(x)**2 + sin(x)**6)*sqrt(1 - sin(x)**2/2)), sin(x)**2]


@pytest.mark.parametrize('i', range(len(TRIGONOMETRIC_REFUSED)))
def test_trigonometric_refused(i: int) -> None:
    assert _trigonometric(TRIGONOMETRIC_REFUSED[i]) == 'NONE'


REDUCTIONS: list[tuple[Expr, Expr]] = [
    (w**2, Rational(1, 2)), (w**3 + 1, Rational(-3)), (1/(w*(1 + w)), Rational(1, 2)),
    (1/(1 - w)**2, Rational(1, 3)), (1/(1 - Rational(1, 3)*w)**2, Rational(1, 3)),
    ((w + 2)/(w - 3)**3, Rational(2, 5)), (1/(1 + w + w**2), Rational(1, 2)), (1/(w**2 - 2), Rational(1, 4)),
    # at the branch points, with a parameter, and refused
    (1/(w*(1 - w)*(1 - 2*w/3)**2), Rational(2, 3)), (w**2/(1 + a*w), k), (Rational(1), Rational(1)),
    (1/(1 + w + w**3), Rational(1, 2))]


@pytest.mark.parametrize('i', range(len(REDUCTIONS)))
def test_sine_reduction(i: int) -> None:
    U, m = REDUCTIONS[i]

    def python() -> Basic:
        found = sine_reduction(U, w, m)
        if found is None:
            return NONE
        return Tuple(found.first, found.second, Tuple(*[Tuple(c, n) for c, n in found.third]), found.algebraic)
    _agree(lambda: rc.logic_call('elliptic', [Symbol('sine_reduction'), U, w, m]), python)


# ---------------------------------------------------------------------------
# the methods of the indefinite integral

def _verified(f: Expr, method: Optional[str] = None) -> str:
    arguments: list[Basic] = [Symbol('verified'), f, x]
    if method is not None:
        arguments += [Tuple(), Symbol(method.replace(' ', '_'))]

    def python() -> Basic:
        found = verified_antiderivative(f, x, methods=None if method is None else [method])
        return NONE if found is None else Tuple(found[0], Symbol(found[1].replace(' ', '_')))
    return _agree(lambda: rc.logic_call('indefinite', arguments), python)


def test_elliptic_methods_are_reached() -> None:
    assert _verified(sqrt(1 - sin(x)**2/2), 'trigonometric elliptic').endswith(', trigonometric_elliptic)')
    assert _verified(1/sqrt((1 - x**2)*(1 - 4*x**2)), 'elliptic').endswith(', elliptic)')


def test_special_function_methods_are_reached() -> None:
    assert _verified(exp(-x**2 + x), 'error functions').endswith(', error_functions)')
    assert _verified(exp(x)/x**2, 'logarithmic integrals').endswith(', logarithmic_integrals)')
    assert _verified(atan(x)/x, 'polylogarithms').endswith(', polylogarithms)')


def test_the_binomial_form_is_kept_before_the_elliptic_one() -> None:
    assert _verified(1/sqrt(x**3 + 1)).endswith(', binomial)')


def test_square_root_of_an_exponential() -> None:
    # sympy/sympy#30495: the locally constant factor exp(x/2)/sqrt(exp(x))
    f = 1/(x*sqrt(exp(x)))
    found = indefinite_integral(f, x)
    text = _agree(lambda: rc.logic_call('indefinite', [Symbol('integral'), f, x, true]), lambda: found)
    assert 'Ei' in text
    assert is_antiderivative(found, f, x) is True
    assert str(rc.logic_call('indefinite', [Symbol('check'), found, f, x])) == 'True'
