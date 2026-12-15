"""``BoundedDummy`` of the Rust core (a ``Dummy`` whose data carry an
open interval of rational ends) against ``sympy_extras.core.symbol``:
its facts, those of ``k*d + c`` (``add_facts``) and ``open_interval``
(the Python work of a12f2911 and bf7a74a6). The bug they come from: a
parameter confined between two numbers could not be handed to the
limits, whose symbols know their sign and nothing of ``a - 1``."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from sympy_extras.core import Integer, Rational, Symbol, Tuple
from sympy_extras.core.assumptions import facts_of, open_interval
from sympy_extras.core.symbol import BoundedDummy

from ..conftest import load


def _nodes() -> list[Any]:
    x = Symbol('x')
    found: list[Any] = []
    for low, high in ((Fraction(0), Fraction(1)), (Fraction(-5, 2), Fraction(3)), (Fraction(-3), Fraction(-2)),
                      (Fraction(1), Fraction(2)), (Fraction(1, 3), Fraction(1, 2)), (Fraction(-1, 2), Fraction(0))):
        d = BoundedDummy('d', low, high)
        found += [d, d - 1, 1 - d, 2*d - 3, d + 5, -3*d, d - Rational(1, 2), 2 - d, 3*d/2, -2*d + 7, d**2, d + x,
                  d + 3, d - 3, 2*d + 5, d + 2]
    return found + [x, Integer(3)]


def test_facts(rust: Any) -> None:
    rc = load("sympy_extras_rs.core")
    for e in _nodes():
        r = rc.roundtrip(e)
        assert rc.facts(r) == dict(facts_of(e)), e


def test_open_interval(rust: Any) -> None:
    rc = load("sympy_extras_rs.core")
    for e in _nodes():
        found = open_interval(e)
        py = Tuple() if found is None else Tuple(Rational(found[0].numerator, found[0].denominator),
                                                 Rational(found[1].numerator, found[1].denominator))
        rs = rc.logic_call('series', [Symbol('open_interval'), e])
        assert str(rs) == str(py), e


def test_roundtrip(rust: Any) -> None:
    # (a BoundedDummy made in Rust comes back as one, with its interval)
    rc = load("sympy_extras_rs.core")
    d = BoundedDummy('d', Fraction(1, 3), Fraction(2))
    assert rc.roundtrip(d) == d
    e = rc.roundtrip(d + 1)
    assert e == d + 1 and open_interval(e) == (Fraction(4, 3), Fraction(3))
