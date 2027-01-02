"""The Rust port of the fixes of sympy/sympy#31296 against the Python
one: the probable prime tests of numbers they do not apply to, the
expansion of logarithms of negative integers, the common base of large
integers in the step-by-step equations."""
from __future__ import annotations

import math

import pytest

from sympy_extras.core import Integer, Mul, Pow, Symbol, expand_log
from sympy_extras.core.logic import false, true
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.sets.fancysets import Complexes
from sympy_extras.steps.equations import solve_steps

from ..conftest import load

rc = load("sympy_extras_rs.core")
x = Symbol('x')


def test_probable_prime_tests_of_other_numbers(impl: str) -> None:
    # M4: n = 1 did not end, and 4 was a strong probable prime to base 3
    pt = load(impl + ".ntheory.primetest")
    for n in (1, 0, -3, 2, 4, 100):
        with pytest.raises(ValueError, match='the strong probable prime test needs an odd number above 2, got %d$' % n):
            pt.is_strong_probable_prime(n, 3)
        with pytest.raises(ValueError, match='the strong Lucas test needs an odd number above 2, got %d$' % n):
            pt.is_strong_lucas_probable_prime(n)
    primes = {n for n in range(3, 6000, 2) if all(n % p for p in range(3, 78, 2) if p*p <= n)}
    odd = range(3, 6000, 2)
    assert {n for n in odd if pt.is_strong_probable_prime(n, 2)} - primes == {2047, 3277, 4033, 4681}
    assert {n for n in odd if pt.is_strong_lucas_probable_prime(n)} - primes == {5459, 5777}


def test_expand_log_of_nodes_with_negative_integers() -> None:
    # unevaluated nodes: log(-8)/log(-2) was 3, and log(-2) with its factors 0
    for a, b in ((8, -2), (-8, -2), (9, -3), (-8, 2), (8, 2), (12, 2)):
        quotient = Mul(Log(Integer(a)), Pow(Log(Integer(b)), Integer(-1)))
        assert rc.logic_call('expand_log', [quotient, true, false, false]) == expand_log(quotient), (a, b)
    for value in (-2, -12, 1, 8, 12):
        node = Log(Integer(value))
        assert rc.logic_call('expand_log', [node, true, false, true]) == expand_log(node, factor=True), value


# the product of the primes below 500, above 10**200 with one family of solutions: b = 10**200, here before, has 200
# of them, which the union joins two by two since the noon round (task ST), for hours in the Python and in the Rust
PRIMORIAL = math.prod(n for n in range(2, 500) if all(n % d for d in range(2, n)))


@pytest.mark.parametrize('b', [10**20 + 39, PRIMORIAL, 6])
def test_common_base_of_large_integers(b: int) -> None:
    # the root of a float missed the square of 10**20 + 39 and overflowed for 10**400
    left = Integer(b*b)**x - 3*Integer(b)**x + 2
    found = rc.logic_call('equation_steps', [left, Integer(0), x, Integer(0), Integer(0), Integer(-1), Integer(0),
                                             Integer(-1)])
    steps = solve_steps(left, 0, x, Complexes, branch=False)
    assert str(found.args[1]) == ('?' if steps.contains_dont_know() else str(steps.solutions()))
