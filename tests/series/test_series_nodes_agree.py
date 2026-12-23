"""The sequences and the series as nodes of the Rust core (series/nodes.rs)
against the Python classes: the substitution, the free symbols, the sums
and products which stay unevaluated, the derivatives, the printed forms."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Dict, Expr, Function, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.functions import cos, exp, log, sin
from sympy_extras.printing.latex import latex
from sympy_extras.printing.pretty import pretty
from sympy_extras.series.formal import FormalPowerSeries, fps
from sympy_extras.series.fourier import FiniteFourierSeries, FourierSeries, fourier_series
from sympy_extras.series.sequences import (
    EmptySequence, RecursiveSeq, SeqAdd, SeqBase, SeqFormula, SeqMul, SeqPer)

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, a, n, m = (Symbol(s) for s in 'x y a n m'.split())
f = Function('y')


def outcome(call: Callable[[], object]) -> str:
    try:
        return str(call())
    except Exception as e:   # the kind of error must agree
        return type(e).__name__ + (': not ported' if str(e).startswith('not ported') else '')


SEQUENCES: list[SeqBase] = [
    EmptySequence(),
    SeqFormula(a*n**2, (n, 0, m)),
    SeqFormula(n**2, (n, 0, 10)),
    SeqFormula(n**2, (n, -oo, 0)),
    SeqPer((a, n, 3), (n, 0, oo)),
    SeqPer((1, 2, 3), (n, 0, 2)),
    RecursiveSeq(a*f(n - 1), f(n), n, [1]),
    RecursiveSeq(f(n - 1) + f(n - 2), f(n), n, [0, 1], 1),
    SeqAdd(SeqFormula(n**2, (n, 0, oo)), SeqPer((a, n), (m, 0, oo))),
    SeqMul(SeqFormula(n**2, (n, 0, oo)), SeqPer((a, 2), (n, 0, oo)))]

SUBSTITUTIONS: list[tuple[Basic, Basic]] = [
    (a, n), (a, m), (n, m), (n, y), (n**2, y), (m, n), (a, Rational(3)), (n, Rational(3)), (m, Rational(5))]


def spec(s: SeqBase) -> Basic:
    """The encoding of the bindings (``seq_from``)."""
    if isinstance(s, SeqFormula):
        return Tuple(Symbol('formula'), *s.args)
    if isinstance(s, SeqPer):
        return Tuple(Symbol('per'), *s.args)
    assert isinstance(s, RecursiveSeq)
    return Tuple(Symbol('rec'), *s.args)


@pytest.mark.parametrize('s', SEQUENCES, ids=str)
def test_substitution(s: SeqBase) -> None:
    for old, new in SUBSTITUTIONS:
        assert outcome(lambda: rc.subs(s, old, new)) == outcome(lambda: s.subs(old, new)), (old, new)


@pytest.mark.parametrize('s', [s for s in SEQUENCES if isinstance(s, (SeqFormula, SeqPer, RecursiveSeq))], ids=str)
def test_methods_of_the_sequences(s: SeqBase) -> None:
    free = Tuple(*sorted(s.free_symbols, key=str))
    assert str(rc.logic_call('calculus', [Symbol('sequence'), spec(s), Symbol('free')])) == str(free)
    for old, new in SUBSTITUTIONS:
        call = [Symbol('sequence'), spec(s), Symbol('subs'), old, new]
        assert outcome(lambda: rc.logic_call('calculus', call)) == outcome(lambda: s.subs(old, new)), (old, new)


def _sawtooth() -> FourierSeries:
    s = fourier_series(x, (x, -pi, pi))
    assert isinstance(s, FourierSeries)
    return s


def _finite() -> FiniteFourierSeries:
    s = fourier_series(a*sin(2*x) + cos(x) + 1, (x, -pi, pi))
    assert isinstance(s, FiniteFourierSeries)
    return s


def _power(e: Expr) -> FormalPowerSeries:
    s = fps(e, x)
    assert isinstance(s, FormalPowerSeries)
    return s


def nodes() -> list[Basic]:
    s, t, p, q = _sawtooth(), _finite(), _power(sin(x)), _power(exp(a*x))
    return [*SEQUENCES, s, t, p, q, s + x, t + x, p*x, q + x, p + _power(log(1 + x)), Dict({x: 1, a: y}),
            p.product(_power(cos(x)), x), p.compose(_power(sin(x)), x), _power(cos(x)).inverse(x)]


@pytest.mark.parametrize('i', range(len(nodes())))
def test_nodes(i: int) -> None:
    e = nodes()[i]
    # the round trip, the substitutions of the variable and of a parameter, the derivatives, the printers
    assert rc.roundtrip(e) == e
    for old, new in ((x, Rational(2)), (x, y), (a, Rational(3)), (a, x)):
        assert outcome(lambda: rc.subs(e, old, new)) == outcome(lambda: e.subs(old, new)), (old, new)
    if isinstance(e, Expr):
        for v in (x, a):
            assert outcome(lambda: rc.diff(e, v)) == outcome(lambda: e.diff(v)), v
    for rust, python in ((rc.latex, latex), (rc.pretty, pretty)):
        assert outcome(lambda: rust(e)) == outcome(lambda: python(e))


def _fourier_spec(e: Expr) -> Basic:
    return Tuple(Symbol('series'), e, Tuple(x, -pi, pi), Symbol('True'))


FOURIER: list[tuple[str, Expr, Expr, bool]] = [
    # (operation, the function of the series, the other, whether that is a series too)
    ('add', x, x, False), ('sub', x, a, False), ('add', x, x**2, True), ('add', sin(x), x, False),
    ('sub', sin(x), a*x, False), ('add', sin(x), cos(x), True), ('add', x, sin(x), True), ('add', sin(x), x, True)]


@pytest.mark.parametrize('case', FOURIER, ids=str)
def test_sums_of_fourier_series(case: tuple[str, Expr, Expr, bool]) -> None:
    op, first, second, series = case
    s = fourier_series(first, (x, -pi, pi))
    t = fourier_series(second, (x, -pi, pi)) if series else second
    other = _fourier_spec(second) if series else Tuple(Symbol('expr'), second)
    call = [Symbol('fourier_series'), Tuple(Symbol(op), _fourier_spec(first), other), Symbol('node')]

    def rust() -> object:
        r = rc.logic_call('calculus', call)
        return r.args[1] if isinstance(r, Tuple) and str(r.args[0]) == 'expr' else r
    assert outcome(rust) == outcome(lambda: s + t if op == 'add' else s - t)


FORMAL: list[tuple[str, Expr, Expr, bool]] = [
    ('plus', sin(x), x, False), ('plus', sin(x), a, False), ('plus', sin(x), log(1 + x), True),
    ('plus', sin(x), cos(x), True), ('times', sin(x), x, False), ('times', sin(x), a, False),
    ('times', log(1 + x), exp(x), False)]


@pytest.mark.parametrize('case', FORMAL, ids=str)
def test_sums_and_products_of_formal_series(case: tuple[str, Expr, Expr, bool]) -> None:
    op, first, second, series = case

    def encoded(e: Expr) -> Basic:
        return Tuple(Symbol('fps'), e, x, Rational(0), Rational(1))
    other = encoded(second) if series else Tuple(Symbol('expr'), second)
    call = [Symbol('formal'), Symbol('at'), Tuple(Symbol(op), encoded(first), other), Symbol('node'), Rational(6)]
    s, t = _power(first), _power(second) if series else second

    def rust() -> object:
        r = rc.logic_call('calculus', call)
        return r.args[1] if isinstance(r, Tuple) and str(r.args[0]) == 'expr' else r
    assert outcome(rust) == outcome(lambda: s + t if op == 'plus' else s*t)


def test_finite_formal_series() -> None:
    zero, one = Rational(0), Rational(1)
    left, right = (Tuple(Symbol('fps'), e, x, zero, one) for e in (sin(x), exp(x)))
    product = Tuple(Symbol('product'), left, right)

    def call(s: Basic, action: str) -> object:
        return rc.logic_call('calculus', [Symbol('formal'), Symbol('at'), s, Symbol(action), Rational(6)])
    python = _power(sin(x)).product(_power(exp(x)), x)
    with pytest.raises(NotImplementedError, match='No infinite version'):
        call(product, 'infinite')
    assert str(call(product, 'coefficients')) == str(Tuple(python.coeff1, python.coeff2))
    with pytest.raises(ValueError, match='Only one function'):
        call(Tuple(Symbol('inverse'), right), 'coefficients')
