"""Regression tests for the findings V137-V206 of sympy/sympy#31275 which
have a counterpart in the native polynomials: the derivative over GF(23),
the order of the roots, subtraction in a ring over a ring, division by a
constant and the gcd with zero."""
from __future__ import annotations

from typing import Sequence

from sympy.testing.pytest import raises

from sympy_extras.core import Integer, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.polys.complexrootof import all_roots
from sympy_extras.polys.domains import GF, QQ, ZZ
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.polyroots import roots_binomial, roots_quadratic
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rings import PolyRing

x, y, z, t = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('t')


def _value(e: Expr) -> complex:
    found = numeric_value(e, 100)
    assert found is not None, e
    return complex(found)


def _ordered(found: Sequence[Expr]) -> bool:
    """The invariant of the lists of roots: the real roots first, in
    increasing order, then the pairs of conjugates, the root with the
    negative imaginary part first."""
    values = [_value(r) for r in found]
    reals = [v.real for v in values if abs(v.imag) < 1e-12]
    rest = values[len(reals):]
    if reals != sorted(reals) or len(rest) % 2 or any(abs(v.imag) < 1e-12 for v in rest):
        return False
    return all(lower.imag < 0 and abs(upper - lower.conjugate()) < 1e-12 for lower, upper in zip(rest[::2], rest[1::2]))


def test_derivative_over_a_finite_field() -> None:
    # sympy/sympy#31275 V199
    # SymPy compared dmp_diff(F_6, 1, 3, FF(23)) with itself: the terms of
    # the derivative of f_6 in x modulo 23
    f_6 = (2*t**3*z**4 - 2*t**3*z + 45*t**2*x**3*z**3 - 45*t**2*x**3 - 9*t**2*y**3*z**3 + 9*t**2*y**3 - t**2*y**2*z**3
           + t**2*y**2 + 3*t**2*z**6 - 3*t**2*z**3 + 94*t*x*y*z + 2115*x**4*y - 423*x*y**4 - 47*x*y**3 + 141*x*y*z**3)
    R = PolyRing(GF(23), ['x', 'y', 'z', 't'])
    derivative = R.from_expr(f_6).diff(0)
    assert derivative.terms == {(0, 1, 1, 1): 2, (0, 1, 3, 0): 3, (0, 3, 0, 0): 22, (0, 4, 0, 0): 14,
                                (2, 0, 0, 2): 3, (2, 0, 3, 2): 20, (3, 1, 0, 0): 19}
    # the reduction of the derivative over ZZ
    over_integers = PolyRing(ZZ, ['x', 'y', 'z', 't']).from_expr(f_6).diff(0)
    assert derivative.terms == {m: c % 23 for m, c in over_integers.terms.items() if c % 23}


def test_roots_come_in_conjugate_pairs() -> None:
    # sympy/sympy#31275 V202
    # SymPy's `_check(...)` without `assert` dropped the half of the
    # invariant about the conjugate pairs
    quadratic = 2*x**2 + 4*x + 3
    for found in (all_roots(quadratic, x), roots_quadratic(Poly(quadratic, x))):
        assert len(found) == 2 and _ordered(found)
        assert all(abs(_value(quadratic.subs({x: r}))) < 1e-12 for r in found)
    binomial = roots_binomial(Poly(x**8 - 2, x))
    assert len(binomial) == 8 and len({str(r) for r in binomial}) == 8 and _ordered(binomial)
    assert all(abs(_value(r)**8 - 2) < 1e-12 for r in binomial)
    assert _ordered(all_roots(x**8 - 2, x))
    assert not _ordered(list(reversed(binomial)))


def test_subtraction_in_a_ring_over_a_ring() -> None:
    # sympy/sympy#31275 V203
    # SymPy's x - a over ZZ[x][a] was a - x, compared with a value wrong
    # in the same way
    K = PolynomialRing(ZZ, 'x')
    R = PolyRing(K, ['a'])
    a = R.gens[0]
    ground = R.ground(K.from_expr(x))
    difference = ground - a
    assert difference.terms == {(1,): K.from_int(-1), (0,): K.from_expr(x)}
    assert difference + a == ground and difference == -(a - ground)
    assert R.to_expr(difference) - (x - Symbol('a')) == 0
    # (x + 1) - (y + 1): SymPy returned y - x and only tested the ring
    R2 = PolyRing(ZZ, ['x', 'y'])
    X, Y = R2.gens
    assert (X + R2.one) - (Y + R2.one) == X - Y
    assert ((X + R2.one) - (Y + R2.one)).terms == {(1, 0): 1, (0, 1): -1}


def test_division_by_a_constant_keeps_the_identity() -> None:
    # sympy/sympy#31275 V204
    # SymPy's divmod(5*x + 3, 2) is (0, x + 1), and 2*0 + x + 1 is not
    # 5*x + 3: here a pair with p = 2*q + r, or the documented ValueError
    # of a division which is not exact over ZZ
    R = PolyRing(ZZ, ['x'])
    X = R.gens[0]
    two = R.from_int(2)
    p = X.mul_ground(5) + R.from_int(3)
    raises(ValueError, lambda: p.div([two]))
    exact = (X*X).mul_ground(6) + X.mul_ground(4) + two
    quotients, remainder = exact.div([two])
    assert quotients[0] == (X*X).mul_ground(3) + X.mul_ground(2) + R.one and remainder.is_zero
    Q = PolyRing(QQ, ['x'])
    XQ = Q.gens[0]
    pq = XQ.mul_ground(QQ.from_int(5)) + Q.from_int(3)
    quotients_q, remainder_q = pq.div([Q.from_int(2)])
    assert quotients_q[0]*Q.from_int(2) + remainder_q == pq
    for f in (5*x + 3, x**2 + 2*x + 3):
        q, r = Poly(f, x).div(Poly(2, x))
        assert (2*q.as_expr() + r.as_expr() - f).expand() == 0


def test_gcd_with_zero() -> None:
    # sympy/sympy#31275 V205
    # `assert smp_trivial_gcd(dict(f), {}, n, dom)` tested a nonempty tuple:
    # the gcd of f = 5*y**2 - x and 0 is f with a positive leading
    # coefficient, with the cofactors -1 and 0
    f = Poly(5*y**2 - x, x, y)
    g, cff, cfg = f.cofactors(Poly(Integer(0), x, y))
    assert g.as_expr() == x - 5*y**2 and cff.as_expr() == -1 and cfg.as_expr() == 0
    assert f.gcd(Poly(Integer(0), x, y)).as_expr() == x - 5*y**2
    assert (g.as_expr()*cff.as_expr() - f.as_expr()).expand() == 0
