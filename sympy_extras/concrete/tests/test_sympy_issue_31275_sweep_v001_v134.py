"""Regression tests for the findings V45 and V49 of sympy/sympy#31275 in
the sums: a value which SymPy's test only compares with zero, and a
convergent series which SymPy calls divergent."""
from __future__ import annotations

import mpmath

from sympy_extras.concrete.convergence import is_convergent
from sympy_extras.concrete.summations import eval_sum_residue
from sympy_extras.core import Integer, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import to_float
from sympy_extras.functions import coth, log, sin

x, n = Symbol('x'), Symbol('n')


def test_sum_of_a_rational_function_over_the_integers_by_residues() -> None:
    # sympy/sympy#31275 V45
    # SymPy's test asserts that the value is not zero. It is 2*sqrt(3)*pi/(3*coth(sqrt(3)*pi/2))
    # = 3.59629456112538 (the other sum of that test, of x**2/(x**4 + 1) from 1, is right too:
    # 1.12852792472431, in 5 s)
    f = 1/((x - 1)*(x - 2) + 1)
    value = eval_sum_residue(f, (x, -oo, oo))
    assert value is not None
    expected = float(mpmath.nsum(lambda k: 1/((k - 1)*(k - 2) + 1), [-mpmath.inf, mpmath.inf]))
    assert abs(to_float(value.evalf()) - expected) < 1e-12
    assert abs(to_float((2*sqrt(3)*pi/(3*coth(sqrt(3)*pi/2))).evalf()) - expected) < 1e-12
    assert abs(expected - 3.59629456112538) < 1e-13
    # a sum to which the method does not apply
    assert eval_sum_residue(1/(x**2 + 1), (x, Integer(0), Integer(10))) is None


def test_sine_over_an_iterated_logarithm_converges() -> None:
    # sympy/sympy#31275 V49
    # SymPy: False. The partial sums of sin(n) are bounded and 1/log(log(n)) decreases to 0 from
    # n = 22 on: the series converges by Dirichlet's test, and not absolutely
    assert is_convergent(sin(n)/log(log(n)), n, lower=22) is True
    assert is_convergent(1/log(log(n)), n, lower=22) is False
    bound = 1/mpmath.sin(0.5)
    partial = mpmath.mpf(0)
    for k in range(1, 2000):
        partial += mpmath.sin(k)
        assert abs(partial) <= bound
