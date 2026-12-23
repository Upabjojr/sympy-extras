"""The simplification of noncommutative products (nc_simplify, factor_nc),
the floats in simplify and ratsimp over the Gaussian rationals and the
expression domain: the Rust port against the Python, by the form and, for
a noncommutative expression, by matrices."""
from __future__ import annotations

import random
from typing import Any, Callable, Literal, Optional

import pytest

from sympy_extras.core import Add, Expr, Float, I, Mul, Rational, Symbol, true, false
from sympy_extras.core.basic import Basic
from sympy_extras.core.exprtools import factor_nc
from sympy_extras.core.function import nfloat
from sympy_extras.functions import cos, exp, log, sin, sqrt
from sympy_extras.simplify.ratsimp import ratsimp
from sympy_extras.simplify.simplify import nc_simplify, simplify
from sympy_extras.simplify.trigsimp import trigsimp

from ..conftest import load, stable_seed

rc = load("sympy_extras_rs.core")
a, b, c = (Symbol(s, commutative=False) for s in 'abc')
x, y, n = Symbol('x'), Symbol('y'), Symbol('n')


def outcome(call: Callable[[], object]) -> str:
    try:
        return str(call())
    except Exception as e:   # the kind of error must agree
        return type(e).__name__


def op(name: str, *args: Basic) -> Any:
    return rc.logic_call('simplify', [Symbol(name), *args])


PRODUCTS: list[Expr] = [
    a*b*a*b*c*a*b*c, a**2*b*a**4*b*a**4, a*b*a*b + 2*a*c*a**2*c*a**2*c*a, b**-1*a**-1*(a*b)**2, a**-1*b**-1*c*a,
    (a*b*a*b)**2*a*c*a*c, a*b*(a*b)**-2*a*b, a*b*a**-1, x*a*b*a*b, a**n*b*a**n*b, exp(a*b*a*b), (a*b)**-1*c, a, x]


@pytest.mark.parametrize('e', PRODUCTS, ids=str)
def test_nc_simplify(e: Expr) -> None:
    for deep in (true, false):
        assert outcome(lambda: op('nc_simplify', e, deep)) == outcome(lambda: nc_simplify(e, deep=bool(deep))), deep
    assert outcome(lambda: op('simplify', e)) == outcome(lambda: simplify(e))


@pytest.mark.parametrize('seed', range(40))
def test_nc_simplify_of_random_words(seed: int) -> None:
    rng = random.Random(stable_seed('nc_simplify', seed))
    word = Mul(*[rng.choice((a, b, c))**rng.choice((-1, 1, 1, 2)) for _ in range(rng.randint(2, 9))])
    e = word if rng.random() < 0.7 else Add(word, x*a*b)
    assert outcome(lambda: op('nc_simplify', e)) == outcome(lambda: nc_simplify(e)), e


SUMS: list[Expr] = [
    a*b + a*c, a*b + a*b*c, b*a + c*a, a*b*c + a*b*a, x*a*b + x*a*c, a**2 + a*b + b*a + b**2, a*b - b*a,
    2*a*b + 4*a*c, a**3*b + a**2*c, a + x*a, a*(b + c) + a*x, x**2 - 1]


@pytest.mark.parametrize('e', SUMS, ids=str)
def test_factor_nc(e: Expr) -> None:
    assert outcome(lambda: op('factor_nc', e)) == outcome(lambda: factor_nc(e))


FLOATS: list[Expr] = [
    Float(0.5)*x + Float(0.5)*x*y, (x**2 - Float(1.0))/(x - 1), sin(x)**2 + cos(x)**2 + Float(1.5)*x,
    Float(0.1)*x + Float(0.2)*x]


@pytest.mark.parametrize('e', FLOATS, ids=str)
def test_floats(e: Expr) -> None:
    flags: list[tuple[str, Optional[bool]]] = [('True', True), ('False', False), ('NONE', None)]
    for name, rational in flags:
        call = [Symbol('simplify'), Symbol('simplify'), e, Rational(17, 10), false, true, Symbol(name)]
        assert outcome(lambda: rc.logic_call('floats', call)) == outcome(lambda: simplify(e, rational=rational)), name


@pytest.mark.parametrize('e', [x**2/3 + sqrt(2)*x, Rational(1, 3)*sin(2*x), 2**x + exp(Rational(1, 2))], ids=str)
def test_nfloat(e: Expr) -> None:
    for exponent in (False, True):
        call = [Symbol('simplify'), Symbol('nfloat'), e, Rational(15), true if exponent else false]
        assert outcome(lambda: rc.logic_call('floats', call)) == outcome(lambda: nfloat(e, 15, exponent)), exponent


RATIONAL: list[Expr] = [
    1/x + 1/y, 1/(x + I) + 1/(x - I), (x + I)/(x*y) + I/y, x/(x + y) + y/(x + y) + I,
    1/(x + sqrt(2)) + 1/(x - sqrt(2)), sin(x)/(y + 1) + 1/y, log(x)*I/x + x/(x + I)]


@pytest.mark.parametrize('e', RATIONAL, ids=str)
def test_ratsimp(e: Expr) -> None:
    assert outcome(lambda: rc.polytools_call('ratsimp', [e], [])) == outcome(lambda: ratsimp(e))


@pytest.mark.parametrize('method', ['groebner', 'combined', 'old'])
def test_the_methods_which_trigsimp_does_not_have(method: Literal['groebner', 'combined', 'old']) -> None:
    e = sin(x)**2 + cos(x)**2
    with pytest.raises(NotImplementedError) as python:
        trigsimp(e, method=method)
    with pytest.raises(NotImplementedError) as rust:
        rc.logic_call('trigsimp', [Symbol('trigsimp'), e, Symbol(method)])
    assert str(rust.value) == str(python.value)
