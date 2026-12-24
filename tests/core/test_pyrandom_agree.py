"""``sympy_extras_core::random::PyRandom`` (the Mersenne Twister with
CPython's seeding) against Python's ``random.Random``: string seeds (the
SHA-512 digest), integer seeds (zero, negative, beyond 32 and 64 bits)
and ``randint`` over ranges of various widths."""

from __future__ import annotations

import random
from typing import Any

import pytest

from ..conftest import load


SEEDS: list[Any] = ['', 'a', 'x**2 + sqrt(x + 1)', '1/(sqrt(x + 1) + sqrt(x - 1))', 'ü unicode', 0, 1, -5, 42,
                    2**32 + 7, 2**64 + 1, 3**100]


@pytest.mark.parametrize("seed", SEEDS)
def test_randint(rust: Any, seed: Any) -> None:
    from sympy_extras.core import Integer, Symbol
    rc = load("sympy_extras_rs.core")
    for lo, hi in [(1, 7), (0, 1), (-3, 3), (1, 2**31), (0, 2**40), (5, 5)]:
        expected = random.Random(seed)
        values = [expected.randint(lo, hi) for _ in range(40)]
        node = Integer(seed) if isinstance(seed, int) else Symbol(seed) if seed else None
        if node is None:
            continue  # an empty name is not a symbol
        got = rc.logic_call('pyrandom_randint', [node, Integer(lo), Integer(hi), Integer(40)])
        assert [int(v) for v in got.args] == values, (seed, lo, hi)


def test_sequences() -> None:
    import random
    from fractions import Fraction
    from sympy_extras.core import Integer
    module = load("sympy_extras_rs.core")
    for seed, n, k in [(0, 1, 0), (1, 5, 3), (2, 21, 21), (3, 22, 5), (4, 100, 5), (5, 100, 30), (6, 2000, 40),
                       (7, 85, 6), (8, 86, 6), (9, 277, 22), (10, 278, 22)]:
        rng = random.Random(seed)
        items = list(range(n))
        rng.shuffle(items)
        sampled, chosen, u = rng.sample(items, k), rng.choice(items), rng.uniform(-1, 3)
        got = module.logic_call('pyrandom_sequences', [Integer(seed), Integer(n), Integer(k)])
        assert [int(str(i)) for i in got.args[0].args] == items
        assert [int(str(i)) for i in got.args[1].args] == sampled
        assert int(str(got.args[2])) == chosen
        assert Fraction(str(got.args[3])) == Fraction(u)
