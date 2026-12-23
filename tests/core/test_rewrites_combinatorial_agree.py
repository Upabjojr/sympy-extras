"""``rewrite`` of the combinatorial numbers and factorials against its
Rust port (the rules of ``functions/combinatorial/_rewrites.py``), and the
numbers of large indices, which the Rust core refused below the sizes the
Python computes at once."""

from __future__ import annotations

from typing import Any

import pytest

from ..conftest import load
from .test_rewrites_misc_agree import outcome

TARGETS = ['sqrt', 'GoldenRatio', 'TribonacciConstant', 'fibonacci', 'gamma', 'factorial', 'factorial2', 'binomial',
           'polygamma', 'digamma', 'trigamma', 'zeta', 'dirichlet_eta', 'bernoulli', 'euler', 'genocchi', 'harmonic',
           'hyper', 'Sum', 'Product', 'Integral', 'Piecewise', 'rf', 'RisingFactorial', 'FallingFactorial', 'uppergamma',
           'exp', 'bell', 'stirling', 'polylog', 'tractable', 'Mod']


def _nodes() -> list[Any]:
    from sympy_extras import functions as f
    from sympy_extras.core import Integer, Rational, Symbol
    x, y = Symbol('x'), Symbol('y')
    n, k = Symbol('n', integer=True), Symbol('k', integer=True, nonnegative=True)
    p = Symbol('p', integer=True, positive=True)
    nodes: list[Any] = []
    for name in ('fibonacci', 'lucas', 'tribonacci', 'catalan', 'harmonic', 'bernoulli', 'euler', 'bell', 'genocchi',
                 'andre', 'partition', 'factorial', 'subfactorial', 'factorial2'):
        g = getattr(f, name)
        for u in (x, n, k, p, x + 1, 2*n, 2*k + 1):
            try:
                nodes.append(g(u))
            except ValueError:
                continue
    nodes += [g(u, v) for g in (f.fibonacci, f.tribonacci, f.bernoulli, f.euler, f.bell, f.genocchi)
              for u, v in ((n, x), (k, y), (p, Rational(1, 3)))]
    nodes += [f.harmonic(u, v) for u in (x, n, p) for v in (Integer(2), Integer(3), y, k)]
    nodes += [g(u, v) for g in (f.binomial, f.rf, f.ff)
              for u, v in ((x, y), (x, n), (n, k), (x, k), (p, k), (x, Integer(3)), (n, Integer(4)), (k, x))]
    nodes += [f.bernoulli(n)*f.fibonacci(k) + f.harmonic(x), f.binomial(x, f.factorial(n))]
    return nodes


@pytest.mark.parametrize("name", TARGETS)
def test_rewrite(rust: Any, name: str) -> None:
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.core.basic import Basic
    rc = load("sympy_extras_rs.core")
    for e in _nodes():
        got = outcome(lambda: rc.sstr(rc.logic_call('rewrite', [e, Symbol(name), Integer(1)])))
        assert got == outcome(lambda: Basic.rewrite(e, name)), (e, name)


def _call(name: str, *args: Any) -> Any:
    rc = load("sympy_extras_rs.core")
    return rc.logic_call(name, list(args))


def test_numbers_of_large_indices(rust: Any) -> None:
    from sympy_extras import functions as f
    from sympy_extras.core import Integer
    for name, index in (('fibonacci', 25000), ('fibonacci', -25001), ('lucas', 30000), ('tribonacci', 25000),
                        ('motzkin', 21000), ('partition', 20500), ('subfactorial', 100001), ('harmonic', 20100),
                        ('andre', -25000), ('andre', -10**30), ('bernoulli', 10**30 + 1), ('euler', 10**30 + 1),
                        ('digamma', 20001), ('stieltjes', 10**30), ('factorial', 0),
                        ('factorial', 1), ('factorial', 33), ('factorial', 34), ('factorial', 1000), ('factorial', 60001)):
        assert _call(name, Integer(index)) == getattr(f, name)(index), (name, index)
    assert _call('divisor_sigma', Integer(6), Integer(20000)) == f.divisor_sigma(6, 20000)
    assert _call('harmonic', Integer(20100), Integer(2)) == f.harmonic(20100, 2)
    big = 10**30
    for n, k in ((big, 2), (big, big - 2), (big, big), (big, 7), (3, big), (30000, 15000)):
        assert _call('binomial', Integer(n), Integer(k)) == f.binomial(n, k), (n, k)


def test_errors_of_huge_indices(rust: Any) -> None:
    from sympy_extras import functions as f
    from sympy_extras.core import Integer, Rational
    big = 10**30
    for name, argument in (('factorial', Integer(big)), ('gamma', Integer(big)), ('tribonacci', Integer(-big)),
                           ('tribonacci', Integer(-25000)), ('motzkin', Integer(-big)), ('motzkin', Integer(-25000)),
                           ('dirichlet_eta', big + Rational(1, 2)), ('dirichlet_eta', Rational(1, 2) - big)):
        assert outcome(lambda: _call(name, argument)) == outcome(lambda: getattr(f, name)(argument)), (name, argument)
