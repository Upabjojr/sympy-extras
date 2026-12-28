"""sympy/sympy#32055, group F: ``limit_seq`` (values checked by hand: the
sequences are periodic plus a term tending to 0)."""
from __future__ import annotations

from sympy_extras.core import Rational, Symbol, mod
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.functions import floor
from sympy_extras.series.limitseq import limit_seq

n = Symbol('n', integer=True, positive=True)


def test_lg6_limit_seq_of_rounded_sequences() -> None:
    # sympy/sympy#32055 LG6: limit_seq(Mod(n, 2)/n, n) was 1 in SymPy, None here before
    assert limit_seq(mod(n, 2)/n, n) == 0
    assert limit_seq(2*floor(n/2) - n, n) == AccumBounds(-1, 0)
    assert limit_seq(floor(n/2) - n/2, n) == AccumBounds(-Rational(1, 2), 0)
