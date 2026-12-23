"""The findings of sympy/sympy#31296 on the native number theory, checked
by brute force."""
from __future__ import annotations

from sympy.testing.pytest import raises

from sympy_extras.ntheory.primetest import SMALL_PRIMES, is_strong_lucas_probable_prime, is_strong_probable_prime


def test_probable_prime_tests_of_other_numbers() -> None:
    # M4: SymPy takes 1 and negative numbers for pseudoprimes; here n = 1 did not end, and 4 was a strong probable
    # prime to base 3
    for n in (1, 0, -3, 2, 4, 100):
        raises(ValueError, lambda: is_strong_probable_prime(n, 3))
        raises(ValueError, lambda: is_strong_lucas_probable_prime(n))
    # the odd numbers above 2 as before: every prime passes, the composites which pass are the known ones
    # (OEIS A001262, A217255)
    odd = range(3, 6000, 2)
    primes = {n for n in odd if all(n % p for p in SMALL_PRIMES if p*p <= n)}
    assert {n for n in odd if is_strong_probable_prime(n, 2)} - primes == {2047, 3277, 4033, 4681}
    assert {n for n in odd if is_strong_lucas_probable_prime(n)} - primes == {5459, 5777}
    assert all(is_strong_probable_prime(n, 2) and is_strong_lucas_probable_prime(n) for n in primes)
