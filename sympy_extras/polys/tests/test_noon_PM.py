"""Noon round, task PM: the division of polynomials with parameters.

The pseudo-division (``Poly.pdiv`` and the functions ``pdiv``, ``prem``,
``pquo``, ``pexquo``), the division in a ring (``auto=False``), the
functions ``div``, ``quo``, ``rem``, ``exquo``, ``reduced`` and
``groebner`` (with ``GroebnerBasis``) on expressions, over ``ZZ``, ``QQ``,
``ZZ[a]``, ``QQ[a]``, ``ZZ(a)``, ``QQ(a, b)`` and ``EX``, and their cases
of the parameters (``cases=True``, :mod:`sympy_extras.polys.divisioncases`).

Before the round ``Poly`` had no pseudo-division (``AttributeError``) and
the module had no ``div``, ``reduced`` or ``groebner`` on expressions
(``ImportError``): every test below failed. The answers are checked by
the identities (``q*g + r == f`` exactly, the remainder condition, the
membership of the data in the ideal of the basis), numerically at real
points of both signs and complex points, and against SymPy 1.14 (the
oracle of the forms).
"""
from __future__ import annotations

import random
from typing import Sequence

import mpmath
import pytest
import sympy

from sympy_extras.core import Integer, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.relational import eq, ne
from sympy_extras.interop import from_sympy, to_sympy
from sympy_extras.polys.divisioncases import division_cases, groebner_cases, reduction_cases
from sympy_extras.polys.polyerrors import ComputationFailed, ExactQuotientFailed, OptionError
from sympy_extras.polys.polytools import (GroebnerBasis, Poly, cancel, div, exquo, groebner, pdiv, pexquo, pquo,
                                          prem, quo, reduced, rem)

x, y, z, a, b = (Symbol(s) for s in 'xyzab')
sx, sy, sz, sa, sb = sympy.symbols('x y z a b')


def _expr(e: sympy.Basic) -> Expr:
    value = from_sympy(e)
    assert isinstance(value, Expr)
    return value


def is_zero(e: Expr) -> bool:
    """``e`` is 0: exactly (after cancel), and numerically at real points of
    both signs and at complex points of its symbols."""
    if cancel(expand(e)) != Integer(0):
        return False
    se = to_sympy(e)
    symbols = sorted(se.free_symbols, key=str)
    real = [(sympy.Rational(17, 11), sympy.Rational(-23, 7), sympy.Rational(5, 13), sympy.Rational(-29, 17),
             sympy.Rational(31, 19)),
            (sympy.Rational(-41, 13), sympy.Rational(37, 23), sympy.Rational(-7, 19), sympy.Rational(43, 29),
             sympy.Rational(-53, 31))]
    complex_ = [(sympy.Rational(2, 3) + sympy.I*sympy.Rational(5, 4), sympy.Rational(-3, 2) + sympy.I/3,
                 -sympy.I*sympy.Rational(7, 5), sympy.Rational(1, 7) - 2*sympy.I, 3 + sympy.I),
                (sympy.Rational(-5, 7) + sympy.I*sympy.Rational(3, 11), sympy.Rational(9, 13) - sympy.I,
                 sympy.Rational(11, 3) + sympy.I/5, -sympy.Rational(1, 2) + sympy.I*sympy.Rational(13, 7), 2*sympy.I)]
    for points in (real, complex_):
        evaluated = 0
        for values in points:
            rule = dict(zip(symbols, values))
            value = se.xreplace(rule).evalf(40)
            if not value.is_finite:
                # a pole of the expression: another point
                continue
            evaluated += 1
            if abs(complex(mpmath.mpmathify(value))) > 1e-25:
                return False
        assert evaluated or not symbols
    return True


# ---------------------------------------------------------------------------
# the pseudo-division

def test_pdiv_of_polys_with_a_parameter() -> None:
    # before: Poly had no pdiv (AttributeError); SymPy's answers
    f, g = Poly(x**2*y + a*x + y, x, y), Poly(a*x + y, x, y)
    q, r = f.pdiv(g)
    assert str(q) == "Poly(a*x*y - y**2 + a**2, x, y, domain='ZZ[a]')"
    assert str(r) == "Poly(y**3, x, y, domain='ZZ[a]')"
    # lc(g)**2*f = q*g + r, with lc(g) = a
    assert is_zero((a**2*f - q*g - r).as_expr())
    assert f.prem(g) == r and f.pquo(g) == q
    f2, g2 = Poly(x**2*y**2 + a*x + y, x, y), Poly(a*x*y + 1, x, y)
    assert str(f2.pdiv(g2)) == ("(Poly(a*x*y**3 - y**2 + a**2*y, x, y, domain='ZZ[a]'), "
                                "Poly(a**2*y**3 + y**2 - a**2*y, x, y, domain='ZZ[a]'))")


def test_pdiv_over_fraction_fields_and_rationals() -> None:
    # ZZ(a): the numerators pseudo-divided, the denominators put back (SymPy's dmp_pdiv over ZZ(a))
    f, g = Poly(x**2/a + y, x, y), Poly(x*y + 1/a, x, y)
    q, r = f.pdiv(g)
    assert str(q) == "Poly(1/a*x*y - 1/a**2, x, y, domain='ZZ(a)')"
    assert str(r) == "Poly(y**3 + a**(-3), x, y, domain='ZZ(a)')"
    assert is_zero((y**2*f - q*g - r).as_expr())
    f3, g3 = Poly(x**2*y/a + b*y, x, y), Poly((a + b)*x + y/b, x, y)
    q3, r3 = f3.pdiv(g3)
    assert str(q3) == "Poly((a + b)/a*x*y - 1/(a*b)*y**2, x, y, domain='ZZ(a,b)')"
    assert is_zero(((a + b)**2*f3 - q3*g3 - r3).as_expr())
    # QQ[a] stays QQ[a]; ZZ stays ZZ (fraction-free)
    q4, r4 = Poly(x**2*y/2 + a*x + y, x, y).pdiv(Poly(a*x/3 + y, x, y))
    assert str(q4) == "Poly(a/6*x*y - 1/2*y**2 + a**2/3, x, y, domain='QQ[a]')"
    assert str(Poly(x**2 + 1, x).pdiv(Poly(2*x - 4, x))) == "(Poly(2*x + 4, x, domain='ZZ'), Poly(20, x, domain='ZZ'))"
    # deg f < deg g: (0, f)
    assert Poly(x + a, x).pdiv(Poly(x**2, x)) == (Poly(0, x, domain='ZZ[a]'), Poly(x + a, x))
    # over EX
    q5, r5 = Poly(x**2 + sqrt(2), x, y).pdiv(Poly(sqrt(3)*x + y, x, y))
    assert is_zero((3*(x**2 + sqrt(2)) - q5.as_expr()*(sqrt(3)*x + y) - r5.as_expr()))


def test_pexquo_and_the_functions() -> None:
    assert pexquo(x**2 - a**2, x - a) == a + x
    with pytest.raises(ExactQuotientFailed):
        Poly(x**2 + 1, x).pexquo(Poly(x + 1, x))
    assert pdiv(x**2 + a, a*x + 1, x) == (a*x - 1, a**3 + 1)
    assert prem(x**2*y + 1, y*x + 2, x) == y**2 + 4*y
    assert pquo(x**2 + a, a*x + 1, x) == a*x - 1
    with pytest.raises(ZeroDivisionError):
        pdiv(x, 0, x)


# ---------------------------------------------------------------------------
# div and the division in a ring

def test_div_quo_rem_exquo_functions() -> None:
    # before: no function div on expressions; SymPy's answers
    assert div(x**2 + 1, 2*x - 4) == (x/2 + 1, Integer(5))
    # a named domain keeps the ring (SymPy's auto=False)
    assert div(x**2 + 1, 2*x - 4, domain='ZZ') == (Integer(0), x**2 + 1)
    assert div(x**2 + 1, 2*x - 4, auto=False) == (Integer(0), x**2 + 1)
    assert div(x**2 + a*x, x + a) == (x, Integer(0))
    q, r = div(x**2 + a*x + 1, a*x + 1, x)
    assert is_zero(q*(a*x + 1) + r - (x**2 + a*x + 1))
    assert str(div(x**2 + a*x + 1, a*x + 1, x)) == '(x/a + (a**2 - 1)/a**2, a**(-2))'
    assert quo(x**2, 2*x) == x/2 and exquo(x**2, 2*x) == x/2
    assert str(rem(x**2 + 1, a*x + 1, x)) == '(a**2 + 1)/a**2'
    assert exquo(x**2 - a**2, x - a, x) == a + x
    with pytest.raises(ComputationFailed):
        div(4, 2)


def test_div_in_a_ring_with_auto_false() -> None:
    # SymPy's dmp_rr_div: stops at the first leading coefficient not divisible in ZZ[a]
    q, r = Poly(a*x**2*y + 3*a*x, x, y).div(Poly(2*a*x + 1, x, y), auto=False)
    assert q.is_zero and r == Poly(a*x**2*y + 3*a*x, x, y)
    q2, r2 = Poly(2*a*x**2 + 3*x, x).div(Poly(a*x + 1, x), auto=False)
    assert str((q2, r2)) == "(Poly(2*x, x, domain='ZZ[a]'), Poly(x, x, domain='ZZ[a]'))"
    # over ZZ: 6*x**2/(2*x) is exact, then 1*x/(2*x) is not
    q3, r3 = Poly(6*x**2 + 4*x + 1, x).div(Poly(2*x + 1, x), auto=False)
    assert str((q3, r3)) == "(Poly(3*x, x, domain='ZZ'), Poly(x + 1, x, domain='ZZ'))"
    assert str((q3, r3)) == str(sympy.Poly(6*sx**2 + 4*sx + 1, sx).div(sympy.Poly(2*sx + 1, sx), auto=False))
    # the constants too: 7 = 0*2 + 7 in ZZ (SymPy's dup_rr_div)
    assert str(Poly(7, x).div(Poly(2, x), auto=False)) == "(Poly(0, x, domain='ZZ'), Poly(7, x, domain='ZZ'))"


# ---------------------------------------------------------------------------
# reduced

def _remainder_is_reduced(r: Expr, divisors: Sequence[Expr], gens: Sequence[Symbol], order: str) -> bool:
    """No term of ``r`` is divisible by the leading monomial of a divisor."""
    from sympy_extras.polys.orderings import as_order
    key = as_order(order).key
    leads = [max((m for m, _ in Poly(d, *gens).terms()), key=key) for d in divisors]
    if r == Integer(0):
        return True
    for m, _ in Poly(r, *gens).terms():
        if any(all(i >= j for i, j in zip(m, lm)) for lm in leads):
            return False
    return True


def test_reduced_with_parameters() -> None:
    # before: no reduced; SymPy's answers
    Q, r = reduced(x**3*y + a*x, [a*x**2 + y, x*y - a], x, y)
    assert str((Q, r)) == '([x*y/a, -y/a], a*x - y)'
    assert is_zero(Q[0]*(a*x**2 + y) + Q[1]*(x*y - a) + r - (x**3*y + a*x))
    Q2, r2 = reduced(x**3*y + a*x, [x**2 + y/a, x*y - a], x, y, order='grevlex')
    assert str((Q2, r2)) == '([x*y, -y/a], a*x - y)'
    assert _remainder_is_reduced(r2, [x**2 + y/a, x*y - a], [x, y], 'grevlex')
    assert str(reduced(x**2/2, [a*x/3 + 1], x)) == '([3*x/(2*a) - 9/(2*a**2)], 9/(2*a**2))'
    assert reduced(2*x**2 + y, [2*x + 1], x, y) == ([x - Rational(1, 2)], y + Rational(1, 2))
    # the reduction of 0 has zero quotients (SymPy returns an empty list)
    assert reduced(0, [x, y], x, y) == ([Integer(0), Integer(0)], Integer(0))
    assert reduced(x, [], x) == ([], x)
    with pytest.raises(ZeroDivisionError):
        reduced(x, [x, 0], x)


def test_reduced_in_a_ring() -> None:
    # SymPy's PolyElement.div over ZZ: a term is divided only when its coefficient is
    Q, r = reduced(x**2*y + 3*x, [2*x + 1, 3*y - 1], x, y, auto=False)
    assert str((Q, r)) == str(sympy.reduced(sx**2*sy + 3*sx, [2*sx + 1, 3*sy - 1], sx, sy, auto=False))
    Q2, r2 = reduced(a*x**2*y + 3*a*x, [a*x + 1, 2*y - a], x, y, auto=False)
    assert str((Q2, r2)) == str(sympy.reduced(sa*sx**2*sy + 3*sa*sx, [sa*sx + 1, 2*sy - sa], sx, sy, auto=False))
    assert is_zero(Q2[0]*(a*x + 1) + Q2[1]*(2*y - a) + r2 - (a*x**2*y + 3*a*x))


# ---------------------------------------------------------------------------
# groebner

def test_groebner_over_polynomial_rings_is_fraction_free() -> None:
    # before: no groebner on expressions; SymPy's clear_denoms over ZZ[a] and QQ[a]
    G = groebner([a*x**2 + y, x*y - a], x, y)
    assert isinstance(G, GroebnerBasis)
    assert str(G) == "GroebnerBasis([a**2*x + y**2, a**3 + y**3], x, y, domain='ZZ[a]', order='lex')"
    assert G.exprs == [a**2*x + y**2, a**3 + y**3] and G.domain == 'ZZ[a]' and G.order == 'lex'
    assert str(groebner([x**2/2 + a, a*x*y/3 - 1], x, y)) == (
        "GroebnerBasis([2*a**2*y/3 + x, a**3*y**2 + 9/2], x, y, domain='QQ[a]', order='lex')")
    assert str(groebner([a*x**2 + y, x*y - a], x, y, order='grevlex')) == (
        "GroebnerBasis([a*x**2 + y, x*y - a, a**2*x + y**2], x, y, domain='ZZ[a]', order='grevlex')")
    assert str(groebner([2*x + 4, 3*y], x, y)) == "GroebnerBasis([x + 2, y], x, y, domain='ZZ', order='lex')"
    # the terms in the order of the basis, a coefficient in the printing order (2 - 4*a, as SymPy)
    assert str(groebner([a**2*x*y**2 - 4*a*x*y + 2*x*y, a*y + x**2*(a + 1)], x, y)) == (
        "GroebnerBasis([a*y + x**2*(a + 1), a**2*x*y**2 + x*y*(2 - 4*a), a**2*y**3 + y**2*(2 - 4*a)], x, y, "
        "domain='ZZ[a]', order='lex')")
    assert [str(p) for p in groebner([2*x + 4*y, 6*y], x, y).polys] == [
        "Poly(x, x, y, domain='ZZ')", "Poly(y, x, y, domain='ZZ')"]


def test_groebner_over_fields() -> None:
    G = groebner([x**2/a + y, x*y - a], x, y)
    assert str(G) == "GroebnerBasis([x + y**2, a + y**3], x, y, domain='ZZ(a)', order='lex')"
    assert G.contains(x + y**2) and not G.contains(x)
    assert str(groebner([x/a + y, a*x - b*y**2], x, y)) == (
        "GroebnerBasis([a*y + x, a**2*y/b + y**2], x, y, domain='ZZ(a,b)', order='lex')")
    assert str(groebner([x + y, x - y], x, y, domain='QQ')) == "GroebnerBasis([x, y], x, y, domain='QQ', order='lex')"
    assert str(groebner([x*sqrt(2) + 1, y**2 - 2], x, y)) == (
        "GroebnerBasis([x + sqrt(2)/2, y**2 - 2], x, y, domain='EX', order='lex')")
    assert groebner([a*x - 1, x**2 - a], x, y).exprs == [Integer(1)]
    assert str(groebner([], x, y)) == "GroebnerBasis([], x, y, domain='ZZ', order='lex')"


def test_groebner_basis_methods() -> None:
    G = groebner([x**2 + y**2 - 1, x - y], x, y)
    assert G.is_zero_dimensional and not groebner([x*y], x, y).is_zero_dimensional
    assert len(G) == 2 and list(G) == G.exprs and G[0] == G.exprs[0]
    assert G == G.exprs and G == groebner([x - y, 2*y**2 - 1], x, y)
    Q, r = G.reduce(x**2)
    assert r == Rational(1, 2)
    assert is_zero(Q[0]*G[0] + Q[1]*G[1] + r - x**2)
    F = G.fglm('grevlex')
    assert str(F) == str(sympy.groebner([sx**2 + sy**2 - 1, sx - sy], sx, sy).fglm('grevlex'))
    H = groebner([a*x**2 + y**2 - 1, x - a*y], x, y, order='grevlex').fglm('lex')
    assert str(H) == str(sympy.groebner([sa*sx**2 + sy**2 - 1, sx - sa*sy], sx, sy, order='grevlex').fglm('lex'))
    with pytest.raises(NotImplementedError):
        groebner([x*y], x, y).fglm('grevlex')


def _random_poly(rng: random.Random, gens: Sequence[sympy.Symbol], kind: str, terms: int, deg: int) -> sympy.Expr:
    e = sympy.Integer(0)
    for _ in range(rng.randint(1, terms)):
        c = sympy.Integer(rng.choice([1, -1, 2, -3, 5]))
        if kind in ('QQ', 'QQa'):
            c = c*rng.choice([1, sympy.Rational(1, 2), sympy.Rational(-2, 3)])
        if kind in ('ZZa', 'QQa', 'ZZfa'):
            c = c*rng.choice([1, 1, sa, sa + 1, sa**2, 2*sa - 1])
            if kind == 'ZZfa' and rng.random() < 0.3:
                c = c/rng.choice([sa, sa + 2, sa**2 + 1])
        if kind == 'QQab':
            c = c*rng.choice([1, sa, sb, sa - sb, sa*sb + 1])
            if rng.random() < 0.2:
                c = c/rng.choice([sa, sb, sa + sb])
        m = sympy.Integer(1)
        for g in gens:
            m *= g**rng.randint(0, deg)
        e += c*m
    return sympy.expand(e)


def test_random_division_reduction_groebner_against_sympy() -> None:
    # 20 random inputs of every kind: the identities, the remainder condition, and SymPy's printed answers
    rng = random.Random(2027)
    for _ in range(20):
        kind = rng.choice(['ZZ', 'QQ', 'ZZa', 'QQa', 'ZZfa', 'QQab'])
        gens = [sx, sy]
        f, g, h = (_random_poly(rng, gens, kind, t, d) for t, d in ((4, 3), (3, 2), (2, 2)))
        if g == 0 or h == 0:
            continue
        F, G, H = _expr(f), _expr(g), _expr(h)
        q, r = div(F, G, x, y)
        assert is_zero(q*G + r - F)
        assert str((q, r)) == str(sympy.div(f, g, sx, sy))
        pq, pr = pdiv(F, G, x, y)
        assert str((pq, pr)) == str(sympy.pdiv(f, g, sx, sy))
        # lc(g)**N*f == q*g + r in the first generator, N = deg f - deg g + 1, and deg r < deg g
        if F != Integer(0):
            n = max(Poly(F, x).degree() - Poly(G, x).degree() + 1, 0)
            assert is_zero(Poly(G, x).LC()**n*F - pq*G - pr)
            assert pr == Integer(0) or Poly(pr, x).degree() < Poly(G, x).degree()
        order = rng.choice(['lex', 'grlex', 'grevlex'])
        Q, rr = reduced(F, [G, H], x, y, order=order)
        assert is_zero(Q[0]*G + Q[1]*H + rr - F)
        assert _remainder_is_reduced(rr, [G, H], [x, y], order)
        assert str((Q, rr)) == str(sympy.reduced(f, [g, h], sx, sy, order=order))
        if sum(sympy.Poly(g, sx, sy).degree_list()) + sum(sympy.Poly(h, sx, sy).degree_list()) <= 5:
            basis = groebner([F, G], x, y, order=order)
            assert str(basis) == str(sympy.groebner([f, g], sx, sy, order=order))
            assert basis.contains(F) and basis.contains(G)


# ---------------------------------------------------------------------------
# the cases of the parameters

def _condition_at(condition: Boolean, point: dict[Symbol, Expr]) -> bool:
    from sympy_extras._special_values import _replaced_boolean
    value = _replaced_boolean(condition, point)
    assert value in (true, ~true)
    return value == true


def test_division_cases_where_the_leading_coefficient_vanishes() -> None:
    # before: only the generic answer x/a - 1/a**2, undefined at a = 0 where the quotient is x**2
    cases = div(x**2, a*x + 1, x, cases=True)
    assert cases == [(eq(a, 0), (x**2, Integer(0))), (ne(a, 0), (x/a - 1/a**2, a**-2))]
    assert division_cases(x**3 + b*x, a*x**2 + x, x) == [
        (eq(a, 0), (b + x**2, Integer(0))),
        (ne(a, 0), (x/a - 1/a**2, x*(a**2*b + 1)/a**2))]
    # the recursive division in x, y stops where the coefficient b of x does not vanish
    assert division_cases(x*y + b*x, x*y + 1, x, y) == [
        (eq(b, 0), (Integer(1), Integer(-1))), (ne(b, 0), (Integer(0), b*x + x*y))]
    # a divisor which is the zero polynomial at a point: no case there (it raised ZeroDivisionError)
    assert division_cases(x, a*x, x) == [(ne(a, 0), (1/a, Integer(0)))]
    assert reduction_cases(x**2, [a*x, y], x, y) == [(ne(a, 0), ([x/a, Integer(0)], Integer(0)))]
    # the divisor vanishes at a**2 = 2, b = 0: no case there (division by zero)
    cases2 = division_cases(x**2 + 1, (a**2 - 2)*x + b, x)
    for condition, (q, r) in cases2:
        for va in (sqrt(2), -sqrt(2), Integer(1), Integer(-3)):
            for vb in (Integer(0), Integer(2), Rational(-1, 3)):
                point = {a: va, b: vb}
                if not _condition_at(condition, point):
                    continue
                g = ((a**2 - 2)*x + b).xreplace(point)
                direct = div(x**2 + 1, expand(g), x)
                assert is_zero(expand(q.xreplace(point) - direct[0])) and is_zero(expand(r.xreplace(point) - direct[1]))


def test_reduction_and_groebner_cases() -> None:
    assert reduced(x**2, [a*x + 1], x, cases=True) == [
        (eq(a, 0), ([x**2], Integer(0))), (ne(a, 0), ([x/a - 1/a**2], a**-2))]
    assert reduction_cases(x**2*y, [a*x + y, y**2 - 1], x, y) == [
        (eq(a, 0), ([x**2, Integer(0)], Integer(0))),
        (ne(a, 0), ([x*y/a - y**2/a**2, y/a**2], y/a**2))]
    cases = groebner([a*x - 1, x*y - a], x, y, cases=True)
    assert [(c, str(G)) for c, G in cases] == [
        (eq(a, 0), "GroebnerBasis([1], x, y, domain='ZZ', order='lex')"),
        (ne(a, 0), "GroebnerBasis([a*x - 1, -a**2 + y], x, y, domain='ZZ[a]', order='lex')")]
    cases2 = groebner_cases([x**2 - a, x*y - b], x, y)
    assert [c for c, _ in cases2] == [eq(a, 0) & eq(b, 0), eq(a, 0) & ne(b, 0), eq(b, 0) & ne(a, 0),
                                      ne(a, 0) & ne(b, 0)]
    assert str(cases2[1][1]) == "GroebnerBasis([1], x, y, domain='ZZ[b]', order='lex')"
    with pytest.raises(OptionError):
        div(x, a*x + 1, x, domain='ZZ(a)', cases=True)
    # the generators of a Poly: a stays a parameter
    assert div(Poly(x**2, x), Poly(a*x + 1, x), cases=True) == div(x**2, a*x + 1, x, cases=True)
    assert len(groebner([Poly(a*x - 1, x, y), Poly(x*y - a, x, y)], cases=True)) == 2


def test_random_cases_at_the_points() -> None:
    # every grid point (the special values among them) is covered by a case whose answer, substituted, is the
    # answer computed there with the values substituted
    from sympy_extras._special_values import replaced_at_point, undefined_at
    from sympy_extras.polys.divisioncases import _same, _same_basis
    from sympy_extras.polys.orderings import as_order
    rng = random.Random(11)
    values: list[Expr] = [Integer(v) for v in (-2, -1, 0, 1, 2)] + [Rational(1, 2)]
    for _ in range(12):
        params = [a] if rng.random() < 0.6 else [a, b]
        data = [expand(_expr(_random_poly(rng, [sx, sy], 'ZZa' if params == [a] else 'QQab', t, d)))
                for t, d in ((3, 2), (2, 2), (2, 1))]
        if any(d == Integer(0) for d in data):
            continue
        op = rng.choice(['div', 'reduced', 'groebner'])
        if op == 'div':
            div_cases = division_cases(data[0], data[1], x, y)
        elif op == 'reduced':
            red_cases = reduction_cases(data[0], data[1:], x, y, order='grevlex')
        else:
            gb_cases = groebner_cases(data[1:], x, y, order='grevlex')
        for va in values:
            for vb in (values if len(params) == 2 else [Integer(0)]):
                point = dict(zip(params, [va, vb]))
                if any(undefined_at(d, point) for d in data):
                    continue
                at = [expand(replaced_at_point(d, point)) for d in data]
                if op == 'div':
                    if at[1] == Integer(0):
                        continue
                    direct = div(at[0], at[1], x, y)
                    found = [ans for c, ans in div_cases if _condition_at(c, point)]
                    assert found
                    for q, r in found:
                        assert _same(replaced_at_point(q, point), direct[0])
                        assert _same(replaced_at_point(r, point), direct[1])
                elif op == 'reduced':
                    if Integer(0) in at[1:]:
                        continue
                    Q, r = reduced(at[0], at[1:], x, y, order='grevlex')
                    found_reductions = [ans for c, ans in red_cases if _condition_at(c, point)]
                    assert found_reductions
                    for Qc, rc in found_reductions:
                        assert all(_same(replaced_at_point(u, point), v) for u, v in zip(Qc + [rc], Q + [r]))
                else:
                    basis = groebner(at[1:], x, y, order='grevlex')
                    found_bases = [G for c, G in gb_cases if _condition_at(c, point)]
                    assert found_bases
                    for G in found_bases:
                        assert _same_basis([expand(replaced_at_point(e, point)) for e in G.exprs], basis.exprs,
                                           (x, y), as_order('grevlex'))


def test_cases_refuse_coefficients_which_are_not_rational_in_the_parameters() -> None:
    # pi is a generator of the domain ZZ[pi]: no parameter, one case; sqrt(2) with a parameter: not computed
    from sympy_extras.core import pi
    assert division_cases(x**2, pi*x + 1, x) == [(true, div(x**2, pi*x + 1, x))]
    with pytest.raises(NotImplementedError):
        division_cases(x**2, sqrt(2)*a*x + 1, x)
