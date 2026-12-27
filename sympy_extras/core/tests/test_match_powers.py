"""Matching a number or a symbol against a power ``p**e`` of a wild: the base
is ``expr**(1/e)`` only when raising it back to ``e`` gives ``expr``."""
from __future__ import annotations

from sympy_extras.core import I, Integer, Rational, Symbol, Wild, oo, sqrt
from sympy_extras.functions import exp
from sympy_extras.integrals.meijerint import meijerint_definite

p = Wild('p')
x = Symbol('x')
y = Symbol('y', positive=True)


def test_no_root_that_does_not_give_back_the_expression() -> None:
    # -1 is not sqrt(1): it used to match with p = 1 (SymPy: no match)
    assert Integer(-1).match(sqrt(p)) is None
    assert Integer(-2).match(sqrt(p)) is None
    assert Integer(-8).match(p**Rational(1, 3)) is None
    assert Integer(-4).match(p**Rational(2, 3)) is None
    # sqrt(x**2) is not x for x of unknown sign
    assert x.match(sqrt(p)) is None
    assert (-x).match(sqrt(p)) is None


def test_roots_that_give_back_the_expression() -> None:
    assert Integer(4).match(sqrt(p)) == {p: Integer(16)}
    assert y.match(sqrt(p)) == {p: y**2}
    assert I.match(sqrt(p)) == {p: Integer(-1)}
    assert Integer(2).match(p**Rational(2, 3)) == {p: 2*sqrt(2)}


def test_meijerint_definite_no_longer_wrong() -> None:
    # the wrong match of -1 made this 0.929...; the integral is 0.62788...
    t = Symbol('t', positive=True)
    found = meijerint_definite((sqrt(1 + t**2) - t)**Rational(1, 3)/sqrt(1 + t**2)*exp(-t), t, 0, oo)
    if found is not None:
        assert abs(complex(found[0].evalf(20)) - 0.6278845697026) < 1e-10
