"""Integration round 32, the transforms, in the Rust port against the
Python, on the inputs of its regression tests
(``integrals/tests/test_round32_MG1.py``, ``test_round32_merge.py``) and
more: the G-functions of a symbolic integer order, the sums of
exponentials which diverge apart, the kernels of the sine and cosine
integrals, the upper incomplete gamma sums and the Slater expansion on the
unit circle. (The new entries of the table are compared by
``integrals/test_tables_agree.py``.)"""
from __future__ import annotations

import re
from typing import Callable, Final, Optional

import pytest

from sympy_extras.assumptions.facts import element
from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import (Ci, Si, airyai, besselj, besselk, cos, erf, exp, exp_polar, gamma, log, lowergamma,
                                    meijerg, sin)
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.laplace import laplace_rules
from sympy_extras.integrals.marichev import integrate_product, mellin_integrate, tidy
from sympy_extras.integrals.meijerint import meijerint_definite, named_g_functions, upper_gamma_sums
from sympy_extras.integrals.mellin import decompose_integrand, mellin_transform
from sympy_extras.integrals.slater import MeijerG, expand_meijerg
from sympy_extras.integrals.tables import table_integral
from sympy_extras.sets import Reals

from .conftest import load

rc = load("sympy_extras_rs.core")
x, t, s = Symbol('x', positive=True), Symbol('t', positive=True), Symbol('s', positive=True)
a, b, v = Symbol('a', positive=True), Symbol('b', positive=True), Symbol('v', positive=True)
n = Symbol('n', positive=True, integer=True)
p, q, u, z = Symbol('p'), Symbol('q'), Symbol('u'), Symbol('z', positive=True)
NONE = Symbol('NONE')
H = Rational(1, 2)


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
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _pair(found: Optional[ConditionalValue]) -> Basic:
    return NONE if found is None else Tuple(found.value, found.condition)


G_FUNCTIONS: Final[list[Expr]] = [
    meijerg([], [], [0, -n], [], z), meijerg([], [], [0, n], [], z), meijerg([], [], [0, -3], [], z),
    meijerg([], [], [a, b], [], 4*z), meijerg([], [], [a, a + 2], [], z), meijerg([], [], [0, -n], [], u),
    meijerg([], [], [0, -n], [], z*exp_polar(I*pi/2)), meijerg([], [], [0, -n], [], z*exp_polar(I*pi)),
    meijerg([], [], [0, -n], [], z*exp_polar(3*I*pi)), meijerg([], [1], [0, -n], [], z),
    3*meijerg([], [], [n/2, -n/2], [], z**2) + sin(z),
]


@pytest.mark.parametrize('case', range(len(G_FUNCTIONS)))
def test_named_g_functions(case: int) -> None:
    e = G_FUNCTIONS[case]
    assert _text(lambda: _call('meijerint', Symbol('named_g_functions'), e)) == _text(lambda: named_g_functions(e))


GAMMA_SUMS: Final[list[Expr]] = [
    a**v*gamma(-v) - a**v*lowergamma(exp_polar(I*pi)*v, a), gamma(v) - lowergamma(v, a), gamma(v) + lowergamma(v, a),
    2*gamma(v) - 2*lowergamma(v, a) + x, 2*gamma(v) - lowergamma(v, a), lowergamma(exp_polar(2*I*pi)*v, x),
    gamma(v)*sin(x) - sin(x)*lowergamma(v, x), gamma(a) - lowergamma(v, x), lowergamma(v, x)**2 - gamma(v)**2,
]


@pytest.mark.parametrize('case', range(len(GAMMA_SUMS)))
def test_upper_gamma_sums(case: int) -> None:
    e = GAMMA_SUMS[case]
    assert _text(lambda: _call('meijerint', Symbol('upper_gamma_sums'), e)) == _text(lambda: upper_gamma_sums(e))


SI_COS: Final[Expr] = -sin(2*t)*Ci(2*t) + cos(2*t)*Si(2*t)
DECOMPOSED: Final[list[Expr]] = [
    cos(p*t)/(-p**2*exp(s*t) + q**2*exp(s*t)), 1/(b**2*exp(s*t) - a**2*exp(s*t))**2,
    (cos(p*t) - cos(q*t))*exp(-s*t)/(q**2 - p**2), cos(p*t)*exp(-s*t),
    (exp(-q*t) - exp(-p*t))*exp(-s*t)/(2*sqrt(pi)*t**Rational(3, 2)), (1 - exp(-a*t))/t**Rational(3, 2),
    (1 - exp(-a*t))/t**2, (exp(-a*t) - exp(-s*t))/t, (exp(-a*t**2) - exp(-s*t**2))/t, (exp(-a*t) - exp(-s*t**2))/t,
    (exp(-a*t) - exp(-s*t))*sin(t)/t, (exp(-a*t) - 2*exp(-s*t))/t, (exp(-a*t) - 2*exp(-s*t) + 1)*log(t),
    (1 + exp(-2*t) - 2*exp(-t))*exp(-s*t), exp(-t) - 1, SI_COS*exp(-s*t), SI_COS, 3*SI_COS.expand()/t, sin(t)*Si(t) + cos(t)*Ci(t),
    -sin(t)*Si(t) - cos(t)*Ci(t), sin(t)*Si(t) - cos(t)*Ci(t), cos(t)*Si(t) + sin(t)*Ci(t), sin(t)*Si(2*t) + cos(t)*Ci(2*t),
    sin(t)*Ci(t) - cos(t)*Si(t), sin(t**2)*Si(t**2) + cos(t**2)*Ci(t**2),
]


@pytest.mark.parametrize('case', range(len(DECOMPOSED)))
def test_decompositions_and_transforms(case: int) -> None:
    f = DECOMPOSED[case]

    def decomposed() -> Basic:
        found = decompose_integrand(f, t)
        if found is None:
            return NONE
        matches = [Tuple(Symbol(m.kernel.name), m.beta, m.gamma, m.constant) for m in found.matches]
        return Tuple(found.constant, found.alpha, found.log_power, found.one_minus_power, Tuple(*matches))

    def transformed() -> Basic:
        found = mellin_transform(f, t, p)
        return NONE if found is None else Tuple(found.transform, found.strip[0], found.strip[1], found.condition)
    assert _text(lambda: _call('mellin', Symbol('decompose'), f, t, NONE)) == _text(decomposed)
    assert _text(lambda: _call('mellin', Symbol('transform'), f, t, p)) == _text(transformed)


INTEGRALS: Final[list[tuple[Expr, list[Boolean]]]] = [
    (t**(n - 1)*exp(-a/t)*exp(-s*t), [s > 0, a > 0, n > 0]),
    ((cos(p*t) - cos(q*t))*exp(-s*t)/(q**2 - p**2), [s > 0, p + s > 0, q + s > 0, s - p > 0]),
    (exp(-s*t)*cos(q*t), [s > 0, element(q, Reals)]), (exp(-s*t)*sin(q*t), [s > 0, element(q, Reals)]),
    ((exp(-q*t) - exp(-p*t))*exp(-s*t)/(2*sqrt(pi)*t**Rational(3, 2)), [s > 0, p + s > 0, q + s > 0]),
    ((1 - exp(-a*t))/t**Rational(3, 2), [a > 0]), ((exp(-a*t) - exp(-s*t))/t, [a > 0, s > 0]),
    ((1 - exp(-a*t))/t**2, [a > 0]), (cos(t)*Si(t), []), (t**2*besselj(2, t), []),
    (sqrt(t)*exp(-t)*besselk(H, t), []), (airyai(t)**2, []),
]


@pytest.mark.parametrize('case', range(len(INTEGRALS)))
def test_mellin_integrals(case: int) -> None:
    f, facts = INTEGRALS[case]
    assert _text(lambda: _call('marichev', Symbol('integrate'), f, t, Tuple(*facts), NONE, Symbol('False'))) == \
        _text(lambda: _pair(mellin_integrate(f, t, facts)))


def test_mellin_integral_of_the_upper_range() -> None:
    f = exp(-a*t)*t**(-v - 1)
    facts: list[Boolean] = [a > 0, v > 0]
    assert _text(lambda: _call('marichev', Symbol('integrate'), f, t, Tuple(*facts), Symbol('upper'), Symbol('False'))) == \
        _text(lambda: _pair(mellin_integrate(f, t, facts, cutoff='upper')))


def test_no_reflection_poles_with_the_squared_scale() -> None:
    facts: list[Boolean] = [p > 0, element(q, Reals)]
    product = decompose_integrand(x**(p - 1)*exp(-x)*cos(q*x), x)
    assert product is not None
    raw = integrate_product(product, facts)
    assert raw is not None
    value, condition = raw.value, raw.condition
    assert _text(lambda: _call('marichev', Symbol('tidy'), value, Tuple(*facts), condition)) == \
        _text(lambda: tidy(value, facts, condition))


MEIJER: Final[list[tuple[Expr, Symbol]]] = [
    (t**(n - 1)*exp(-a/t)*exp(-s*t), t), (exp(-a*exp(u))*exp(-u*v), u), (cos(u)*Si(u), u), (u**2*besselj(2, u), u),
]


@pytest.mark.parametrize('case', range(len(MEIJER)))
def test_meijer_integrals(case: int) -> None:
    f, variable = MEIJER[case]

    def python() -> Basic:
        found = meijerint_definite(f, variable, 0, oo)
        return NONE if found is None else Tuple(*found)
    assert _text(lambda: _call('meijerint', Symbol('definite'), f, variable, Integer(0), oo)) == _text(python)


EXPANDED: Final[list[MeijerG]] = [
    MeijerG(Integer(1), [], [], [Integer(0), -n], [], z), MeijerG(Integer(2), [], [], [n, Integer(0)], [], z),
    MeijerG(Integer(1), [Rational(3, 4), Rational(5, 4)], [], [Rational(3, 4), Rational(5, 4)], [], Integer(1)),
    MeijerG(Integer(1), [H], [], [Integer(0)], [], Integer(1)), MeijerG(Integer(1), [a, H], [], [n, Integer(0)], [], z),
    MeijerG(Integer(1), [H, H], [], [Integer(0), Integer(0)], [], Integer(1)),
]


@pytest.mark.parametrize('case', range(len(EXPANDED)))
def test_slater_expansions(case: int) -> None:
    g = EXPANDED[case]
    given = [g.prefactor, Tuple(*g.an), Tuple(*g.ap), Tuple(*g.bm), Tuple(*g.bq), g.z]
    assert _text(lambda: _call('slater', Symbol('expand'), *given, Tuple())) == _text(lambda: _pair(expand_meijerg(g)))


TABLE: Final[list[tuple[Expr, list[Boolean]]]] = [
    ((-sin(t)*Ci(t) + cos(t)*Si(t))*exp(-s*t), [s > 0]), ((-sin(t)*Si(t) - cos(t)*Ci(t))*exp(-s*t), [s > 0]),
    ((sin(2*t)*Si(2*t) + cos(2*t)*Ci(2*t))*exp(-s*t), [s > 0]), ((sin(b*t)*Ci(b*t) - cos(b*t)*Si(b*t))*exp(-3*t), []),
    (exp(-a*t)*exp(-s*t)*erf(sqrt(t)*sqrt(b - a))/sqrt(b - a), [s > 0, s - a > 0, s - a**2 > 0, s - b**2 > 0]),
    (exp(-s*t)*besselk(0, a*t), [s > 0, a > 0, s - 2*a > 0]), (exp(-s*t)*besselk(0, a*t), [a > 0, s < a]),
    (exp(-a*t)*besselk(0, a*t), [a > 0]), (exp(-s*t)*besselk(0, a*t), []),
]


@pytest.mark.parametrize('case', range(len(TABLE)))
def test_table_integrals(case: int) -> None:
    f, facts = TABLE[case]
    assert _text(lambda: _call('tables', Symbol('integral'), f, t, Integer(0), oo, Tuple(*facts))) == \
        _text(lambda: _pair(table_integral(f, t, 0, oo, facts)))


@pytest.mark.parametrize('f', [t**2*besselk(Rational(3, 2), t), t*besselk(Rational(3, 2), t), t*exp(-t), t**2*sin(t)])
def test_laplace_multiplication_rule(f: Expr) -> None:
    assert _text(lambda: _call('residues', Symbol('laplace_rules'), f, t, s, Integer(0), Tuple(), Symbol('full'))) == \
        _text(lambda: _pair(laplace_rules(f, t, s)))
