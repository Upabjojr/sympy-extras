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
from sympy_extras.core.mul import mul
from sympy_extras.core.order import O
from sympy_extras.core.symbol import Wild
from sympy_extras.functions import cos, exp, sin, sqrt
from sympy_extras.simplify.powsimp import powdenest, powsimp
from sympy_extras.simplify.radsimp import collect, collect_dict, radsimp
from sympy_extras.simplify.simplify import simplify
from sympy_extras.simplify.sqrtdenest import sqrtdenest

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


# SR1, SR5, SR6 ------------------------------------------------------------

def _reassembled(d: dict[Expr, Expr]) -> Expr:
    return add(*[mul(key, value) for key, value in d.items()])


def test_collect_keeps_the_order_term() -> None:
    # sympy/sympy#32180 SR1: an Order term in the variable of a pattern which is not a symbol was rewritten
    # with the Dummy of the pattern (O(x**4) became O(1)), and every term was lost: 0
    cases: list[tuple[Expr, Expr]] = [
        (1 + a*x**2 + b*x**2 + O(x**4), x**2),
        (1 + x + O(x**2), x**2),
        (a*x*y + b*x*y + O(x**2*y**2), x*y),
        (a*x + b*x + O(x**4), x**2),
        (cos(x).series(x, 0, 4), x**2),
        (sin(x).series(x, 0, 6), x**3),
        # (TypeError: Variables are not symbols)
        (a/x + b/x + O(x**2), 1/x),
        (a*sqrt(x) + b*sqrt(x) + O(x**2), sqrt(x)),
        # sympy/sympy#32180 SR5: the Order went into the coefficients and was strengthened: O(x**5)
        (a*x**2 + b*x**2 + O(x**3), x**2),
        (a*sin(x) + b*sin(x) + O(x**2), sin(x)),
        (a*x + b*x + O(x**2), -x),
        (a*x + b*x + O(x**2), x),
        # sympy/sympy#32180 SR6: 0 for Order terms only
        (O(y**2), x),
        (O(x**2), y),
        (y + O(y**2), x),
    ]
    for e, pattern in cases:
        found = collect(e, pattern)
        assert found.getO() == e.getO(), (e, pattern, found)
        assert expand(found) == expand(e), (e, pattern, found)
        d = collect_dict(e, pattern)
        assert expand(_reassembled(d)) == expand(e), (e, pattern, d)
        assert collect(e, pattern, distribute_order_term=False).getO() == e.getO()
    assert collect(1 + a*x**2 + b*x**2 + O(x**4), x**2) == 1 + x**2*(a + b) + O(x**4)
    assert collect_dict(a*x**2 + b*x**2 + O(x**3), x**2) == {x**2: a + b, Integer(1): O(x**3)}
    assert collect_dict(O(y**2), x) == {Integer(1): O(y**2)}
    # an Order term free of the collected symbols is distributed, as in SymPy: x*O(y**2) is O(y**2)
    assert collect(x + x*y + O(y**2), x) == x*(1 + y + O(y**2))


# SR2, SR3, SR8, SR13 ------------------------------------------------------

def test_sqrtdenest_of_a_product_of_radicals() -> None:
    # sympy/sympy#32180 SR2: b*sqrt(u)*sqrt(v) was read as b*sqrt(u*v), the opposite number for two
    # negative radicands: sqrt(3 + 2*sqrt(-1 - sqrt(2))*sqrt(1 - sqrt(2))), which is 1, was sqrt(5)
    e = sqrt(3 + 2*sqrt(-1 - sqrt(2))*sqrt(1 - sqrt(2)))
    assert expand(sqrtdenest(e)) == 1
    assert expand(radsimp(1/e)) == 1
    assert sqrtdenest(sqrt(5 + 2*sqrt(1 - sqrt(7))*sqrt(-1 - sqrt(7)))) == sqrt(3) - sqrt(2)
    assert sqrtdenest(sqrt(4 + 2*sqrt(3)*sqrt(1 - sqrt(2))*sqrt(-1 - sqrt(2)))) == sqrt(3) - 1
    e = sqrt(5 + 2*I*sqrt(1 - sqrt(7))*sqrt(1 + sqrt(7)))
    assert _same(e, sqrtdenest(e), {})
    p = Symbol('p', positive=True)
    e = sqrt(p + I*sqrt(4 - p**2))
    for v in (3, 1, R(5, 2), 10):
        assert _same(e, sqrtdenest(e), {p: v})
    # found by a random sweep: the conjugate for the inverse square root of a negative number (1/sqrt(u) is
    # not sqrt(1/u) for u < 0), and the opposite number for two radicands of different signs
    for e in (sqrt(7 - 1/sqrt(-3*sqrt(2) - 3)), sqrt(-7 - 2*sqrt(1 - 2*sqrt(6))*sqrt(-sqrt(5) - 1))):
        assert _same(e, sqrtdenest(e), {})
        assert _same(1/e, radsimp(1/e), {})


def test_sqrtdenest_of_a_symbolic_radicand() -> None:
    # sympy/sympy#32180 SR3: the numerical denesting was applied with sign(x + 2) unevaluated: the result
    # had the wrong sign for x < -2
    r = Symbol('r', real=True)
    e = sqrt(r - sqrt(r**2 - 4))
    found, inverse = sqrtdenest(e), radsimp(1/e)
    for v in (-3, R(-5, 2), -10, R(-1, 2), R(1, 2), 3, 10):
        assert _same(e, found, {r: v})
        assert _same(1/e, inverse, {r: v})
    e = sqrt(z + sqrt(z**2 - 4))
    found = sqrtdenest(e)
    for c in (I, 3*I, 1 + I, -1 - I, 5 + I/10, Integer(-3), Integer(3), R(1, 2)):
        assert _same(e, found, {z: c})
    e = sqrt(r + sqrt(r**2 - 4))
    found = sqrtdenest(e)
    for v in (-3, -10, R(1, 2), 3):
        assert _same(e, found, {r: v})
    # with the signs known, the denesting stays
    q = Symbol('q', positive=True)
    found = sqrtdenest(sqrt(q + sqrt(q**2 - 4)))
    assert found != sqrt(q + sqrt(q**2 - 4))
    for v in (R(1, 3), 1, 3, 30):
        assert _same(sqrt(q + sqrt(q**2 - 4)), found, {q: v})


def test_sqrtdenest_of_a_negative_biquadratic_radicand() -> None:
    # sympy/sympy#32180 SR8 (IndexError in SymPy; the port keeps the root)
    w = 1 + sqrt(2) + sqrt(1 + sqrt(2))
    e = sqrt(-expand(w**2))
    assert _same(e, sqrtdenest(e), {})


def test_radsimp_with_i_and_three_square_roots_terminates() -> None:
    # sympy/sympy#32180 SR13 (did not terminate in SymPy)
    d = 1 + sqrt(2) + sqrt(3) + sqrt(5) + I
    found = radsimp(1/d)
    assert _same(1/d, found, {})
    assert found.as_numer_denom()[1] == 25202


# SR7 ----------------------------------------------------------------------

def test_collect_with_a_wild_keeps_the_constant_term() -> None:
    # sympy/sympy#32180 SR7: the rest overwrote what the Wild had collected under the key 1:
    # collect(1 + 1/a, w, exact=True) was 1/a
    w = Wild('w')
    assert collect(1 + 1/a, w, exact=True) == 1 + 1/a
    assert collect_dict(1 + 1/a, w, exact=True) == {Integer(1): 1 + 1/a}
    e = a + 1 + 1/a + 2/x**2
    d = collect_dict(e, w, exact=True)
    assert expand(_reassembled(d)) == e
    assert collect(1 + 1/a, w, exact=None) == 1 + 1/a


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
