"""The findings of sympy/sympy#31288 on the native sums and products,
checked against the terms added or multiplied one by one and against
mpmath."""
from __future__ import annotations

from itertools import product as pairs

import mpmath

from sympy_extras.concrete.delta import deltaproduct
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.core import Expr, I, Integer, Rational, Symbol, oo, sqrt
from sympy_extras.functions import abs_, exp, sin
from sympy_extras.functions.special.tensor_functions import KroneckerDelta

k, n, j, m = (Symbol(s, integer=True) for s in 'knjm')
x, s = Symbol('x'), Symbol('s')
THIRD = Rational(1, 3)


def _value(e: object) -> complex:
    assert isinstance(e, Expr)
    return complex(e.evalf())


def _terms(f: Expr, low: int, high: int) -> list[Expr]:
    return [f.subs(k, Integer(i)) for i in range(low, high + 1)]


def test_powers_of_odd_degree_from_minus_infinity() -> None:
    # S2: oo for every degree; the terms of k**3 are not positive there
    minus = -oo
    assert Sum(k**3, (k, -oo, 0)).doit() == minus
    assert Sum(k, (k, -oo, 5)).doit() == minus
    assert Sum(-k, (k, -oo, 0)).doit() == oo
    assert Sum(3 + k, (k, -oo, 0)).doit() == minus
    assert Sum(k**2, (k, -oo, -1)).doit() == oo
    # two powers with infinities of different signs
    assert Sum(k**3 + k**2, (k, -oo, 0)).doit() == minus
    assert Sum(k**2 + k, (k, -oo, oo)).doit() == oo
    assert Sum(k**2 - k**3, (k, 1, oo)).doit() == minus


def test_euler_maclaurin_stops_when_the_tail_is_small() -> None:
    # S3: (49/36, 1/16) for zeta(2), 0.28 too small; the terms after the first one below eps add up to more
    for f, exact in ((1 / k**2, mpmath.zeta(2)), (1 / k**3, mpmath.zeta(3)),
                     (exp(-k) / k, -mpmath.log(1 - mpmath.exp(-1)))):
        for eps in (0.5, 0.1, 1e-6):
            approximation, error = Sum(f, (k, 1, oo)).euler_maclaurin(m=10, n=2, eps=eps)
            assert abs(_value(approximation) - exact) <= 2 * _value(error).real, (f, eps)
    # x with the error 0 was returned for a symbolic term
    approximation, error = Sum(x / k**2, (k, 1, oo)).euler_maclaurin(m=3, eps=0.1)
    assert error != 0
    assert abs(_value(approximation.subs(x, 1)) - mpmath.zeta(2)) <= 2 * _value(error.subs(x, 1)).real


def test_zeta_function_on_the_branch_of_the_terms() -> None:
    # S7: I*zeta(3/2, 1 + I), the negative of the sum
    cases: list[tuple[int, Expr, Expr]] = [(-1, -I, Rational(3, 2)), (-2, -3 * I, Rational(5, 2)),
                                           (-1, I, Rational(5, 2)), (3, I, Rational(5, 2))]
    for w, y, z in cases:
        found = Sum((w * k + y)**(-z), (k, 1, oo)).doit()
        assert not found.has(Sum), (w, y, z)
        shift, power = _value(y), _value(z)
        # the terms from N on by their integral and the first corrections
        N = 200
        at = w * N + shift
        last = mpmath.power(at, -power)
        tail = at * last / (w * (power - 1)) + last / 2 + power * w * last / (12 * at)
        exact = mpmath.fsum(mpmath.power(w * t + shift, -power) for t in range(1, N)) + tail
        assert abs(_value(found) - exact) < 1e-7 * abs(exact), (w, y, z)


def test_no_zeta_function_of_infinity() -> None:
    # S8: zeta(s, -oo)
    for f in (k**(-s), (k + Rational(1, 2))**(-s)):
        assert Sum(f, (k, -oo, oo)).doit() == Sum(f, (k, -oo, oo))


def test_powers_of_a_base_which_changes_its_sign() -> None:
    # P1: sqrt(RisingFactorial(-4, n)), 2*sqrt(3) at n = 2, for -2*sqrt(3)
    half = Rational(1, 2)
    for base in (k - 5, -k, k, 2 * k, -2 * k - 1, k**2 - 9, k**2 + 1, k + half, k / (k + 1)):
        for power in (half, THIRD, -half):
            f = base**power
            for low in (1, 4):
                found = Product(f, (k, low, n)).doit()
                for high in range(low, low + 5):
                    factors = _terms(f, low, high)
                    if any(not t.is_finite for t in factors):
                        continue
                    value = found.subs(n, high).doit()
                    assert abs(_value(value) - mpmath.fprod(_value(t) for t in factors)) < 1e-9 * 10**high, (f, low, high)
    # more factors than are multiplied before the closed forms are tried
    assert abs(_value(Product((k - 5)**(I / 100), (k, 6, 120)).doit()) - mpmath.factorial(115)**(0.01j)) < 1e-9
    assert not Product(sqrt(k - 5 * half), (k, 1, 120)).doit().has(Product)
    # the closed forms which hold are found, for a constant factor of any sign too
    assert not Product(sqrt(k), (k, 1, n)).doit().has(Product)
    assert not Product(sqrt(-k), (k, 1, n)).doit().has(Product)
    assert not Product((k + 1)**x, (k, 0, n)).doit().has(Product)
    # a reversed range (Karr's convention): sqrt(k + 1/2) over (1, -3) divides by the factors at -2, -1 and 0
    found = Product(sqrt(k + half), (k, 1, n)).doit().subs(n, -3).doit()
    assert abs(_value(found) - 1 / mpmath.fprod(_value(t) for t in _terms(sqrt(k + half), -2, 0))) < 1e-12


def test_reversed_limits_of_what_is_not_evaluated() -> None:
    # P2: the inverted factor (the negated summand) over the limits as they were
    p = Symbol('p', integer=True, positive=True)
    f = sin(k) / k
    for node, value in ((Product(f, (k, n, n - p)), 1 / mpmath.fprod(_value(t) for t in _terms(f, 3, 4))),
                        (Sum(f, (k, n, n - p)), -mpmath.fsum(_value(t) for t in _terms(f, 3, 4)))):
        found = node.doit().subs({n: 5, p: 3})
        assert isinstance(found, Expr)
        assert abs(_value(found.doit()) - value) < 1e-12


def test_free_symbol_named_as_a_bound_one() -> None:
    # P3: 6**k and 6*k: the free k of the outer limit was taken for positive as the bound one is
    t = Symbol('k')
    assert Product(t, (t, 1, 3), (j, 1, abs_(t))).doit() == 6**abs_(t)
    assert Sum(t, (t, 1, 3), (j, 1, abs_(t))).doit() == 6 * abs_(t)


def test_product_of_an_unevaluated_product_ends() -> None:
    # P9: RecursionError
    inner = Product(sin(j * k), (j, 1, n))
    for f in (inner**2, 2 * inner, sin(k) * inner):
        found = Product(f, (k, 1, m)).doit()
        exact = mpmath.fprod(_value(f.subs(n, 2).subs(k, i).doit()) for i in (1, 2))
        assert abs(_value(found.subs({n: 2, m: 2}).doit()) - exact) < 1e-12


def test_product_with_two_deltas() -> None:
    # G1: 2, 24 and 7 for 1, 16 and 4: the position of a delta was taken without the range
    a, b = KroneckerDelta(k, j), KroneckerDelta(k, m)
    assert Product(1 + a + b, (k, 1, n)).doit().subs({n: 1, j: 5, m: 5}) == 1
    for f in (a + b + 2, 1 + a + b + a * b, k + a + b):
        found = deltaproduct(f, (k, Integer(0), Integer(3)))
        for u, v in pairs((-3, 0, 1, 3, 5), repeat=2):
            expected: Expr = Integer(1)
            for t in _terms(f.subs({j: Integer(u), m: Integer(v)}), 0, 3):
                expected = expected * t
            assert found.subs({j: u, m: v}).doit() == expected, (f, u, v)


def test_delta_with_a_coefficient_which_may_be_zero() -> None:
    # G2: nan in the conditions at a = 0, where the delta is KroneckerDelta(0, j) for every k
    a = Symbol('a', integer=True)
    found = Sum(k * KroneckerDelta(a * k, j), (k, 0, 3)).doit()
    for u, v in pairs((0, 1, 2, -1), (0, 1, 2, 4, 6, -3)):
        expected = sum(i for i in range(4) if u * i == v)
        assert found.subs({a: u, j: v}).doit() == expected, (u, v)


def test_sums_and_products_which_were_right() -> None:
    # S1 (SymPy recurses without end), S4, S10 and S11
    assert Sum(1 / k, (k, -oo, -1)).doit() == Sum(1 / k, (k, -oo, -1))
    r, p = Symbol('r'), Symbol('p', integer=True, nonnegative=True)
    closed = Sum(k * r**(2 * k), (k, 0, p)).doit()
    assert closed.subs(r, 1).subs(p, 3) == 6 and closed.subs(r, -1).subs(p, 3) == 6
    assert abs(_value(Sum(k**Rational(-3, 2), (k, 1, oo))) - mpmath.zeta(1.5)) < 1e-14
    found = Sum(1 / ((k - Rational(3, 2))**2 * (k + 2)**2), (k, 2, oo)).doit()
    assert abs(_value(found) - 0.275823502229267249385) < 1e-14
