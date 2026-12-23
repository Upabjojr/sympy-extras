"""The numerical roots and solutions of the Rust core against the Python
core: ``jn_zeros``, ``numerical_solutions`` and ``coordinates`` of a
rational univariate representation, ``numerical_solutions`` of the regular
chains, the value of an ``IndexedRoot`` with irrational coefficients,
``validated_integral`` as floats and ``definite_integral(numeric=True)``,
``mod`` with a ratio which has hidden zeros."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import mpmath
import pytest

from ..conftest import load
from .test_float_agree import shape


def _close(a: Any, b: Any, digits: int) -> bool:
    """Two expressions of floats equal to ``digits`` digits, with the same
    precisions."""
    from sympy_extras.core.numbers import Float
    if isinstance(a, Float) and isinstance(b, Float):
        x, y = a.as_fraction(), b.as_fraction()
        return a.precision == b.precision and abs(x - y) <= abs(y)/Fraction(10)**digits
    return (type(a).__name__ == type(b).__name__ and len(a.args) == len(b.args)
            and (bool(a.args) or bool(a == b)) and all(_close(x, y, digits) for x, y in zip(a.args, b.args)))


@pytest.mark.parametrize("n, k, dps", [(0, 3, 15), (1, 4, 15), (2, 2, 30), (5, 6, 15), (20, 3, 20)])
def test_jn_zeros(rust: Any, n: int, k: int, dps: int) -> None:
    from sympy_extras.core.numbers import Integer
    from sympy_extras.functions.special.bessel import jn_zeros
    rc = load("sympy_extras_rs.core")
    got = rc.logic_call('jn_zeros', [Integer(n), Integer(k), Integer(dps)])
    assert [shape(v) for v in got.args] == [shape(v) for v in jn_zeros(n, k, dps)]


def test_jn_zeros_of_a_negative_order(rust: Any) -> None:
    from sympy_extras.core.numbers import Integer
    rc = load("sympy_extras_rs.core")
    with pytest.raises(ValueError):
        rc.logic_call('jn_zeros', [Integer(-1), Integer(1), Integer(15)])


def _systems() -> list[tuple[list[Any], list[Any]]]:
    from sympy_extras.core import Symbol
    x, y = Symbol('x'), Symbol('y')
    return [([x**2 - 2, y - x**3], [x, y]), ([x**2 + 1, y - x], [x, y]), ([x**2 + y**2 - 5, x*y - 1], [x, y]),
            ([x**3 - x - 1, y - x**2], [x, y])]


@pytest.mark.parametrize("index", range(4))
def test_numerical_solutions(rust: Any, index: int) -> None:
    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.polys.regularchains import triangularize
    from sympy_extras.polys.rur import rur
    rc = load("sympy_extras_rs.core")
    polys, gens = _systems()[index]
    t = Symbol('t')
    representation = rur(polys, *gens, t=t)
    for digits in (6, 15, 40):
        got = rc.logic_call('rur_values', [Symbol('numerical'), Tuple(*polys), Tuple(*gens), t, Integer(digits)])
        expected = representation.numerical_solutions(digits)
        assert len(got.args) == len(expected)
        for a, b in zip(got.args, expected):
            assert all(_close(u, b[s], digits - 1) for u, s in zip(a.args, gens)), (a, b)
        chains = rc.logic_call('chain_numerical_solutions', [Tuple(*polys), Tuple(*gens), Integer(digits)])
        found = [c.numerical_solutions(digits) for c in triangularize(polys, *gens)]
        assert [len(c.args) for c in chains.args] == [len(c) for c in found]
        for points, others in zip(chains.args, found):
            for a, b in zip(points.args, others):
                assert all(_close(pair.args[1], b[pair.args[0]], digits - 1) for pair in a.args), (a, b)


def test_coordinates(rust: Any) -> None:
    from sympy_extras.core import Symbol, Tuple, sqrt
    from sympy_extras.polys.rur import rur
    rc = load("sympy_extras_rs.core")
    x, y, t = Symbol('x'), Symbol('y'), Symbol('t')
    polys = [x**2 - 2, y - x - 1]
    for root in (sqrt(2), -sqrt(2)):
        got = rc.logic_call('rur_values', [Symbol('coordinates'), Tuple(*polys), Tuple(x, y), t, root])
        assert list(got.args) == rur(polys, x, y, t=t).coordinates(root)


def test_indexed_root_of_irrational_coefficients(rust: Any) -> None:
    from sympy_extras.core import Symbol, pi, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.polys.cad.indexedroot import indexed_root
    rc = load("sympy_extras_rs.core")
    t = Symbol('t')
    for f, count in [(t**3 - pi*t + 1, 4), (t**5 - sqrt(2)*t - pi, 2), ((t**2 - pi)**2, 3)]:
        for k in range(count):
            e = indexed_root(f, t, k)
            expected, got = numeric_value(e, 80), rc.numeric_value(e, 80)
            assert (got is None) == (expected is None), (e, got, expected)
            if expected is not None:
                value = mpmath.mpf(got[0].numerator)/got[0].denominator
                assert abs(value - expected.real) < mpmath.mpf(2)**(-50), e


def test_validated_floats(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol, Tuple, oo, sqrt
    from sympy_extras.functions import exp, sin
    from sympy_extras.integrals.validated import validated_integral
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    for f, a, b, digits in [(sqrt(x), Integer(0), Integer(1), 15), (1/(1 + x**2), Integer(0), oo, 20),
                            (exp(sin(x)), Integer(0), Integer(1), 12), (x, Integer(2), Integer(2), 15)]:
        got = rc.logic_call('validated_floats', [f, x, a, b, Integer(digits)])
        expected = validated_integral(f, x, a, b, digits)
        assert expected is not None and isinstance(got, Tuple), f
        value: Any = got.args[0]
        error: Any = got.args[1]
        assert (value.precision, error.precision) == (expected[0].precision, expected[1].precision), f
        assert abs(value.as_fraction() - expected[0].as_fraction()) <= error.as_fraction() + expected[1].as_fraction()
        assert error.as_fraction() < Fraction(1, 10**digits), (f, error)


def test_mod_with_a_hidden_zero_in_the_ratio(rust: Any) -> None:
    from sympy_extras.core import Integer, Rational, sqrt
    from sympy_extras.core.mod import mod
    rc = load("sympy_extras_rs.core")
    hidden = sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6))
    for a, b in [(7 + hidden, Integer(2)), (Rational(3, 2) + hidden, sqrt(2)), (10**20*sqrt(2), Integer(3))]:
        assert rc.logic_call('mod', [a, b]) == mod(a, b), (a, b)
