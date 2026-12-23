"""The LaTeX and pretty printers of the Rust core on what is not only an
expression (printing/values.rs): matrices, polynomials, Python values and
containers; the nodes and settings ported last."""
from __future__ import annotations

from fractions import Fraction
from typing import AbstractSet, Callable, Sequence, Union

import pytest

from sympy_extras.core import AlgebraicNumber, Dict, Float, Function, Integer, Lambda, Q, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.mul import Mul
from sympy_extras.core.power import Pow
from sympy_extras.functions import meijerg, sin
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.polys.polytools import Poly
from sympy_extras.printing.latex import latex
from sympy_extras.printing.pretty import pretty

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, mu = Symbol('x'), Symbol('y'), Symbol('mu')
f = Function('f')

#: a value both printers take (their types differ in the keys of a mapping)
Item = Union[Basic, ExprMatrix, Poly, bool, int, float, Fraction, str, None]
Value = Union[Item, Sequence[Union[Item, Sequence[Item]]], AbstractSet[Item]]

VALUES: list[Value] = [
    None, True, 3, -4, 1.5, 1e-7, 1e16, float('inf'), Fraction(1, 3), Fraction(-2, 3), 'a_b', '', [x, 1/x], (x,), (), [],
    (x, [y, x**2]), {x, y}, frozenset({x}), set(), frozenset(),
    ExprMatrix(2, 2, [x, 1/y, x**2, 1]), ExprMatrix(1, 3, [1, 2, 3]), ExprMatrix(3, 1, [x, y, x/y]), ExprMatrix(0, 0, []),
    Poly(x**2 + 2*x*y - 1, x, y), Poly(x/2 + 1, x), [ExprMatrix(1, 1, [x]), 2], Lambda(x, x**2), Lambda((x, y), x + y),
    Dict({x: 1, y: 2}), Tuple(x), AlgebraicNumber(sqrt(2), [1, 2]), Q.positive(x), Q.even, Q.eq(x, y),
    meijerg([1], [2], [x], [], y), Pow(Integer(2), Integer(3)), Mul(Integer(2), Integer(3)), Add(x, x),
    Pow(x, Integer(1)), Pow(Rational(1, 2), Integer(-1)), Float(-1.5)*x, Float(2.5), f(x)**2]


def outcome(call: Callable[[], str]) -> str:
    try:
        return call()
    except Exception as e:  # the kind of error must agree
        return '%s %s' % (type(e).__name__, e if isinstance(e, NotImplementedError) else '')


@pytest.mark.parametrize('value', VALUES, ids=str)
def test_latex(value: Value) -> None:
    assert outcome(lambda: rc.latex(value)) == outcome(lambda: latex(value))
    assert outcome(lambda: rc.latex(value, {'mode': 'inline'})) == outcome(lambda: latex(value, mode='inline'))


@pytest.mark.parametrize('value', VALUES, ids=str)
def test_pretty(value: Value) -> None:
    for unicode in (True, False):
        settings = {'use_unicode': unicode, 'wrap_line': False}
        assert outcome(lambda: rc.pretty(value, settings)) == \
            outcome(lambda: pretty(value, use_unicode=unicode, wrap_line=False))


def test_mappings() -> None:
    one: dict[Basic, Item] = {x: 1, y: x/2}
    for mapping in (one, {}):
        assert rc.latex(mapping) == latex(mapping)
    keys: dict[Item, Item] = {x: 1, y: x/2, 2: 'a'}
    for given in (keys, {}):
        assert rc.pretty(given, {'wrap_line': False}) == pretty({k: v for k, v in given.items()}, wrap_line=False)


@pytest.mark.parametrize('delim', ['[', '(', '', None])
@pytest.mark.parametrize('environment', [None, 'array', 'matrix', 'smallmatrix'])
def test_settings_of_the_matrices(delim: str, environment: str) -> None:
    m = ExprMatrix(2, 2, [x, 1/y, 0, 1])
    assert outcome(lambda: rc.latex(m, {'mat_delim': delim, 'mat_str': environment})) == \
        outcome(lambda: latex(m, mat_delim=delim, mat_str=environment))


def test_symbol_names() -> None:
    names = {x: r'\xi', mu: 'm_u'}
    e = x**2 + mu*sin(x) + y
    assert rc.latex(e, {'symbol_names': names}) == latex(e, symbol_names=names)


@pytest.mark.parametrize('order', [None, 'lex', 'grlex', 'grevlex', 'rev-lex', 'old', 'none', 'nonsense'])
def test_orders(order: str) -> None:
    for e in (x**2 + y**3 + x*y + 1, y**2*x - x**3 + Rational(1, 2), sin(x) + x + y, x*y/(x + y**2)):
        assert outcome(lambda: rc.latex(e, {'order': order})) == outcome(lambda: latex(e, order=order)), e
        assert outcome(lambda: rc.pretty(e, {'order': order, 'wrap_line': False})) == \
            outcome(lambda: pretty(e, order=order, wrap_line=False)), e
