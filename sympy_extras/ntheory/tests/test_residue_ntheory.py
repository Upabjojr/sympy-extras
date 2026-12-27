"""Square roots modulo n, divisors and squares, against brute force and
SymPy (the oracle)."""
from __future__ import annotations

import random

from sympy import divisors as sympy_divisors
from sympy.ntheory import sqrt_mod as sympy_sqrt_mod

from sympy_extras.ntheory import divisors, is_square, sqrt_mod, sqrt_mod_all


def test_sqrt_mod_all_by_brute_force() -> None:
    for n in range(1, 130):
        for a in range(-3, n + 3):
            assert sqrt_mod_all(a, n) == [x for x in range(n) if (x*x - a) % n == 0], (a, n)


def test_sqrt_mod_all_against_sympy() -> None:
    rng = random.Random(3)
    moduli = [rng.randrange(2, 10**9) for _ in range(150)] + [2**20*3**5, 5**7*7**3, 2**3*3**2*5**2*7**2, 10007**2]
    for n in moduli:
        for a in [rng.randrange(n) for _ in range(3)] + [0, 1, 4, n - 1]:
            expected = sorted({int(r) for r in sympy_sqrt_mod(a, n, all_roots=True) or []})
            assert sqrt_mod_all(a, n) == expected, (a, n)


def test_sqrt_mod() -> None:
    assert sqrt_mod(4, 15) == 2
    assert sqrt_mod(3, 7) is None
    # a negative modulus is its absolute value, as in SymPy's descent
    assert sqrt_mod_all(2, -7) == [3, 4]
    assert sqrt_mod_all(5, 1) == [0]


def test_divisors_and_squares() -> None:
    for n in list(range(1, 400)) + [2**10*3**4*7, 720720, -36]:
        assert divisors(n) == [int(d) for d in sympy_divisors(abs(n))], n
    assert [k for k in range(-5, 50) if is_square(k)] == [0, 1, 4, 9, 16, 25, 36, 49]
    assert is_square(10**40) and not is_square(10**40 + 1)
