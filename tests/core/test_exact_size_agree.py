"""The largest exact numbers of the core (bcab2088,
``numbers.check_exact_size``): a power of numbers which would be an
integer of gigabytes raises ``OverflowError`` in the Rust core as in
``sympy_extras`` (it ran out of memory), and the powers which are small
whatever the exponent, or below the size allowed, are still computed.
Floats do not pass this bridge: their powers are not compared."""
from __future__ import annotations

import pytest

from sympy_extras.core import Integer, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr

from ..conftest import load

rc = load("sympy_extras_rs.core")


def shown(value: object) -> str:
    """The value, a large rational by its size and residues (its decimal
    form is beyond the digits Python converts)."""
    if isinstance(value, Rational):
        p, q = int(value.p), int(value.q)
        if max(p.bit_length(), q.bit_length()) > 4000:
            return 'Rational of %d/%d bits, %d/%d mod 1000003' % (p.bit_length(), q.bit_length(), p % 1000003,
                                                                 q % 1000003)
    return str(value)


def outcome(base: Expr, exponent: Expr, rust: bool) -> str:
    try:
        if rust:
            return shown(rc.logic_call('series', [Symbol('pow'), base, exponent]))
        return shown(base**exponent)
    except OverflowError as e:
        return 'OverflowError: %s' % (e,)


CASES: list[tuple[Expr, Expr]] = [
    # refused: above numbers.MAX_EXACT_BITS
    (Integer(3), Integer(10)**10), (Integer(3), -Integer(10)**10), (Rational(3, 2), Integer(10)**9),
    (Integer(7), Rational(10**12, 3)), (sqrt(Integer(2)), Integer(10)**12),
    (Integer(2**300), Integer(10)**8),
    # small whatever the exponent, or below the size
    (Integer(-1), Integer(10)**30), (Integer(1), Integer(10)**30 + 1), (Integer(-1), Integer(10)**30 + 1),
    (Integer(2), Integer(1000)), (Rational(2, 3), Integer(-70)), (Integer(2), Integer(10**6)),
    (Integer(8), Rational(10**4 + 1, 3)), (Integer(3), Integer(64)), (Integer(3), Integer(65)),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_power_size(i: int) -> None:
    base, exponent = CASES[i]
    assert outcome(base, exponent, True) == outcome(base, exponent, False)


def test_refusals_are_overflow_errors() -> None:
    assert outcome(Integer(3), Integer(10)**10, True) == (
        'OverflowError: the power 3**10000000000 is an exact number of about 10000000000 bits, '
        'more than the 134217728 bits allowed')
