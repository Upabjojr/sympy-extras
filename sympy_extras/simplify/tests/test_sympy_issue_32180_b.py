"""Regression tests of the bugs of ``powsimp``, ``powdenest``, the helpers of
``simplify``, ``collect`` and ``sqrtdenest`` listed in sympy/sympy#32180
(group B: SW1-SW13, SR1-SR14) which the port shared. A rewriting must keep
the value: the results are compared with the input at sample points
(both signs of the real symbols, complex points), with explicit sums of
the noncommutative factors, or with the documented reassembly of
``collect_dict``."""
from __future__ import annotations

from typing import Mapping

import mpmath

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import Function, expand
from sympy_extras.functions import cos, exp, sin, sqrt
from sympy_extras.simplify.powsimp import powdenest, powsimp
from sympy_extras.simplify.simplify import simplify

R = Rational
x, y, z, a, b = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('a'), Symbol('b')


Point = Mapping[Symbol, ExprLike]


def _value(e: Basic, point: Point) -> mpmath.mpc:
    rule: dict[Basic, Basic] = {s: to_expr(v) for s, v in point.items()}
    v = e.subs(rule)
    assert isinstance(v, Expr)
    return mpmath.mpc(complex(v.evalf(30)))


def _same(u: Expr, v: Expr, point: Point) -> bool:
    p, q = _value(u, point), _value(v, point)
    return bool(abs(p - q) <= 1e-12*max(1, abs(p)))


# SW1 ----------------------------------------------------------------------

def test_a_power_of_a_product_with_an_exponential_of_a_radical() -> None:
    # sympy/sympy#32180 SW1: (exp(sqrt(2))*x**2)**y was 2**(y/2) in powdenest, powsimp and simplify: the
    # first term sqrt(2) of the logarithm sqrt(2) + log(x**2) read as the argument of a logarithm
    e = (exp(sqrt(2))*x**2)**y
    points: list[Point] = [{x: 1, y: 1}, {x: 2, y: R(1, 3)}, {x: R(-3, 2), y: R(7, 10)},
                                        {x: 1 + 2*I, y: R(-5, 4)}]
    for f in (powdenest(e), powsimp(e), simplify(e), powsimp(z*e)/z):
        assert f.has(x)
        for point in points:
            assert _same(e, f, point)
    q = Symbol('q', positive=True)
    for e in ((exp(sqrt(3))*2**x)**y, (exp(q**R(-1, 3))*2**x)**y):
        assert _same(e, powdenest(e), {x: R(1, 2), y: R(2, 3), q: 3})
    e = (exp(sqrt(2))*sin(x)*cos(x))**y
    assert _same(e, simplify(e), {x: R(1, 3), y: R(1, 2)})
    assert _same(e, simplify(e), {x: R(-2, 1), y: R(3, 2)})
    # the denesting through a logarithm stays: sqrt(x**2)**y with x positive
    p = Symbol('p', positive=True)
    assert powdenest((p**2)**y) == p**(2*y)


# SW2 ----------------------------------------------------------------------

def _unrolled(e: Expr, n: int) -> Expr:
    """``e`` with ``m = n`` and every sum written out term by term."""
    e2 = e.subs(m, n)
    assert isinstance(e2, Expr)
    rule: dict[Basic, Basic] = {}
    for s in e2.atoms(Sum):
        assert isinstance(s, Sum)
        (k_, lo, hi), = s.limits
        assert isinstance(lo, Integer) and isinstance(hi, Integer)
        terms = [s.function.subs(k_, j) for j in range(lo.p, hi.p + 1)]
        rule[s] = add(*[t for t in terms if isinstance(t, Expr)])
    out = e2.subs(rule)
    assert isinstance(out, Expr)
    return expand(out)


A, B, C = Symbol('A', commutative=False), Symbol('B', commutative=False), Symbol('C', commutative=False)
k, m = Symbol('k', integer=True), Symbol('m', integer=True)
f = Function('f')


def test_sums_keep_the_order_of_noncommutative_factors() -> None:
    # sympy/sympy#32180 SW2: sum_simplify wrote the factors of a term before its sums, and sum_add moved
    # them all to the left of the summand: Sum(f(k)*B + C, (k, 1, m))*A + x became
    # m*C*A + x + Sum(f(k), (k, 1, m))*A*B, f(1)*A*B + ... at m = 2 instead of f(1)*B*A + ...
    for e in (Sum(f(k)*B + C, (k, 1, m))*A + x,
              Sum(B*k, (k, 1, m))*A + x,
              Sum(B*k, (k, 1, m))*A + Sum(B*k**2, (k, 1, m))*A,
              A*Sum(B*k, (k, 1, m)) + A*Sum(B*k**2, (k, 1, m)),
              C*Sum(B*k, (k, 1, m))*A + C*Sum(B*k**2, (k, 1, m))*A + x,
              Sum(B*k, (k, 1, m))*A + Sum(B*k, (k, m + 1, 2*m))*A):
        found = simplify(e, doit=False)
        for n in (1, 2, 3):
            assert _unrolled(found, n) == _unrolled(e, n), (e, found)
    # commuting factors are still joined into one sum
    assert simplify(x*Sum(k, (k, 1, m)) + x*Sum(k**2, (k, 1, m)), doit=False) == x*Sum(k*(k + 1), (k, 1, m))


# SW3 ----------------------------------------------------------------------

def test_powdenest_force_keeps_a_complex_inner_exponent() -> None:
    # sympy/sympy#32180 SW3: powdenest(sqrt(p**I), force=True) was p**(I/2), whose sign is wrong at
    # p = 30 (log(30) > pi); sqrt(exp(I*x)) was exp(I*x/2), wrong at x = 4
    p = Symbol('p', positive=True)
    for e, s in ((sqrt(p**I), p), (sqrt(x**I), x), (sqrt(exp(I*x)), x), (((x**y)**I)**z, x)):
        found = powdenest(e, force=True)
        for v in (30, R(1, 2), 4, 100):
            assert _same(e, found, {s: v, y: R(3, 2), z: R(1, 3)}), (e, found)
    # the real inner exponents are still denested
    assert powdenest((x**y)**z, force=True) == x**(y*z)
    assert powdenest(sqrt(x**2), force=True) == x
    assert powdenest(sqrt(sin(x)**2), force=True) == sin(x)


# SW7, SW8 -----------------------------------------------------------------

def test_hypersimp_of_a_piecewise_which_folds() -> None:
    # sympy/sympy#32180 SW7 (TypeError and IndexError in SymPy): the ratio is the same in every branch
    from sympy_extras.concrete.gosper import gosper_sum, hypersimp
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import gt
    from sympy_extras.functions import piecewise
    term = piecewise((2**k, gt(x, 0)), (3*2**k, true))
    assert hypersimp(term, k) == 2
    assert hypersimp(piecewise((Integer(1), gt(x, 0)), (Integer(2), true)), k) == 1
    found = gosper_sum(term, (k, Integer(0), m))
    assert found is not None
    for n in (0, 1, 4):
        for v in (1, -1):
            assert found.subs({m: n, x: v}) == (2**(n + 1) - 1)*(1 if v > 0 else 3)


def test_inversecombine_of_a_conjugate() -> None:
    # sympy/sympy#32180 SW8 (TypeError in SymPy: conjugate.inverse takes no argindex)
    from sympy_extras.functions import conjugate, log
    from sympy_extras.simplify.simplify import inversecombine
    assert inversecombine(conjugate(f(x))) == conjugate(f(x))
    assert simplify(conjugate(log(x)) + 1, inverse=True) == conjugate(log(x)) + 1
