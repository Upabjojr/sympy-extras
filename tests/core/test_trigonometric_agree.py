"""``sin``, ``cos``, ``tan``, ``cot``, ``sec`` and ``csc`` of the Rust
core against ``sympy_extras.functions.elementary.trigonometric``: the
exact values at rational multiples of ``pi`` (the reductions, the product
formulas, the Chebyshev and half-angle values, the table of tenths), the
multiples of ``pi`` peeled off sums, and random operations mixing them
with the complex functions, ``exp``, ``log`` and the arithmetic (results
by structure, classes and reprs, and their facts). The cases which need
the hyperbolic functions or the accumulation bounds raise
``NotImplementedError`` in Rust and are counted, not compared."""

from __future__ import annotations

import importlib
import random
from typing import Any, Callable

import pytest

from ..conftest import load, stable_seed
from .test_arithmetic_agree import atoms, convertible, shape
from .test_complexes_agree import table as complexes_table
from .test_exponential_agree import angles

NAMES = ("sin", "cos", "tan", "cot", "sec", "csc")


def trigonometric() -> Any:
    return importlib.import_module("sympy_extras.functions.elementary.trigonometric")


def table() -> dict[str, tuple[Callable[..., Any], int]]:
    result = complexes_table()
    for name in NAMES:
        result[name] = (getattr(trigonometric(), name), 1)
    return result


def multiples_of_pi() -> list[Any]:
    from sympy_extras.core.numbers import Rational, pi
    return [Rational(k, q) * pi for q in (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 60) for k in (1, 5, 7)]


@pytest.mark.parametrize("q", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 20, 24, 30, 40, 60])
def test_exact_values(rust: Any, q: int) -> None:
    from sympy_extras.core.numbers import Rational, pi
    rc = load("sympy_extras_rs.core")
    # every numerator in two periods for the small denominators, a sample
    # for the large ones (each value takes a product formula)
    numerators = range(-q - 1, 2 * q + 2) if q <= 24 else (-1, 1, 7, q - 1, q + 7, 2 * q - 1)
    for k in numerators:
        a = Rational(k, q) * pi
        for name in NAMES:
            expected = getattr(trigonometric(), name)(a)
            got = getattr(rc, name)(a)
            assert shape(got) == shape(expected) and repr(got) == repr(expected), (name, a)


def test_peeled_and_symbolic(rust: Any) -> None:
    from sympy_extras.core.numbers import Rational, pi
    from sympy_extras.core.symbol import Symbol
    rc = load("sympy_extras_rs.core")
    x, n = Symbol('x'), Symbol('n', integer=True)
    for a in [x + Rational(k, 4) * pi for k in range(-5, 9)] + [n * pi, 2 * n * pi, n * pi / 2, (2 * n + 1) * pi / 2,
                                                              x * pi, 3 * x * pi / 7, -x]:
        for name in NAMES:
            expected = getattr(trigonometric(), name)(a)
            got = getattr(rc, name)(a)
            assert shape(got) == shape(expected) and repr(got) == repr(expected), (name, a)


@pytest.mark.parametrize("seed", range(40))
def test_trigonometric_agrees(rust: Any, seed: int) -> None:
    from sympy_extras.core.assumptions import facts_of
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("trigonometric", seed))
    pool = atoms() + angles() + multiples_of_pi()
    operations = table()
    compared = skipped = 0
    for _ in range(30):
        name = rng.choice(sorted(operations))
        function, arity = operations[name]
        args = [rng.choice(pool) for _ in range(arity)]
        try:
            expected = function(*args)
        except (ZeroDivisionError, ValueError, TypeError, ArithmeticError, NotImplementedError):
            continue
        try:
            got = rc.log(*args) if name == "log_base" else getattr(rc, name)(*args)
        except NotImplementedError:
            skipped += 1
            continue
        compared += 1
        expected_parts = expected if isinstance(expected, tuple) else (expected,)
        got_parts = got if isinstance(got, tuple) else (got,)
        for g, x in zip(got_parts, expected_parts):
            assert shape(g) == shape(x) and repr(g) == repr(x), (name, args, got, expected)
        for x in expected_parts:
            if convertible(x):
                assert rc.facts(x) == dict(facts_of(x)), x
                if x.count_ops() < 40:
                    pool.append(x)
    assert compared >= 15, (compared, skipped)


def test_sinc(rust: Any) -> None:
    """sinc, a head of the Rust core: its values (through subs, which
    evaluates), facts, derivative, numerical value, series and rewrites
    against the Python Sinc."""
    from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, zoo, nan
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.function import diff
    from sympy_extras.functions import sinc
    rc = load("sympy_extras_rs.core")
    y = Symbol('y')
    x, r, n = Symbol('x'), Symbol('r', real=True), Symbol('n', integer=True)
    points = [Integer(0), oo, -oo, zoo, nan, pi, 2*pi, -pi, pi/2, 3*pi/2, -pi/2, 5*pi/2, pi/3, Integer(2), -x, x,
              r, I*r, n*pi, x + pi, Rational(1, 2), I]
    for a in points:
        expected = sinc(a)
        got = rc.logic_call('series', [Symbol('subs'), sinc(y), y, a])
        assert repr(got) == repr(expected), a
        if convertible(expected):
            assert rc.facts(expected) == dict(facts_of(expected)), a
    for e in [sinc(x), sinc(2*x), sinc(x**2)]:
        assert repr(rc.diff(e, (x, 1))) == repr(diff(e, x)), e
    from .test_bridge_agree import close
    from .test_factorials_agree import finite
    for v in [Rational(1, 3), Integer(5), I, Rational(-7, 2)]:
        for prec in (53, 120):
            vr, ve = rc.numeric_value(rc.roundtrip(sinc(v)), prec), finite(numeric_value(sinc(v), prec + 200))
            assert (vr is None) == (ve is None), v
            if ve is not None:
                assert close(vr, ve, prec), (v, prec)
    for e, k in [(sinc(x), 6), (sinc(2*x), 4), (sinc(x)**2, 5)]:
        got = rc.logic_call('series', [Symbol('series'), e, x, Integer(0), Integer(k), Symbol('+')])
        assert str(got) == str(e.series(x, 0, k)), e
    from sympy_extras.functions import sin
    for e, target in [(sinc(x), 'sin'), (sinc(x), 'jn'), (sin(x), 'sinc')]:
        got = rc.logic_call('rewrite', [e, Symbol(target), Integer(1)])
        assert str(got) == str(e.rewrite(target)), (e, target)
