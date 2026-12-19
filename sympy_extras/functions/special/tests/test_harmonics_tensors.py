"""The typed spherical harmonics, KroneckerDelta and LeviCivita against
SymPy (the oracle), compared without letting SymPy re-evaluate the
results."""
from __future__ import annotations

import itertools

import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, pi, preorder_traversal
from sympy_extras.interop import to_sympy
from sympy_extras.functions.special.spherical_harmonics import YnmNode
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Conjugate, KroneckerDelta, LeviCivita, Ynm, Ynm_c, Znm, conjugate

n, m, t, p = Symbol('n'), Symbol('m'), Symbol('theta'), Symbol('phi')
mp = Symbol('mp', positive=True)
mn = Symbol('mn', negative=True)
i, j, k = Symbol('i', integer=True), Symbol('j', integer=True), Symbol('k')


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def same(ours: Expr, theirs: sympy.Basic) -> bool:
    return str(to_sympy(ours, evaluate=False)) == str(theirs)


def test_harmonics_match_sympy() -> None:
    different = []
    orders: list[Expr] = [m, -m, mp, -mp, mn, Integer(0), Integer(2), Integer(-1)]
    angles: list[Expr] = [t, -t, 2*t, Integer(0), pi/3, -pi/4]
    for order, theta, phi in itertools.product(orders, angles, [p, -p, Integer(0)]):
        so, st, sp = sympy_value(order), sympy_value(theta), sympy_value(phi)
        sn = sympy_value(n)
        for ours, theirs in [(Ynm(n, order, theta, phi), sympy.Ynm(sn, so, st, sp)),
                             (Znm(n, order, theta, phi), sympy.Znm(sn, so, st, sp)),
                             (Ynm_c(n, order, theta, phi), sympy.Ynm_c(sn, so, st, sp))]:
            if any(isinstance(e, Conjugate) and isinstance(e.args[0], YnmNode) for e in preorder_traversal(ours)):
                # a degree n which is not known to be an integer: no rule, see
                # test_conjugate_of_a_harmonic_of_complex_angles
                continue
            if not same(ours, theirs):
                different.append((str(ours), str(theirs)))
    assert not different, different[:10]
    sn, sm, st, sp = sympy.symbols('n m theta phi')
    for v, sv in [(t, st), (p, sp)]:
        assert same(Ynm(n, m, t, p).diff(v), sympy.Ynm(sn, sm, st, sp).diff(sv)), v
    assert conjugate(Ynm(n, m, t, p)) == Conjugate(Ynm(n, m, t, p))
    ni, mi = Symbol('n', integer=True), Symbol('m', integer=True)
    tr, pr = Symbol('theta', real=True), Symbol('phi', real=True)
    sni, smi = sympy.Symbol('n', integer=True), sympy.Symbol('m', integer=True)
    stheta, sphi = sympy.Symbol('theta', real=True), sympy.Symbol('phi', real=True)
    assert same(conjugate(Ynm(ni, mi, tr, pr)), sympy.conjugate(sympy.Ynm(sni, smi, stheta, sphi)))
    value = complex(sympy_value(Ynm(Integer(2), Integer(1), Rational(1, 3), Rational(1, 5)).evalf(20)))
    assert abs(value - complex(sympy.N(sympy.Ynm(2, 1, sympy.Rational(1, 3), sympy.Rational(1, 5)), 20))) < 1e-14


def test_tensor_functions_match_sympy() -> None:
    different = []
    values: list[Expr] = [Integer(0), Integer(1), Integer(2), i, j, k, i + 1, 2*i]
    for a, b in itertools.product(values, repeat=2):
        if not same(KroneckerDelta(a, b), sympy.KroneckerDelta(sympy_value(a), sympy_value(b))):
            different.append((str(KroneckerDelta(a, b)), str(sympy.KroneckerDelta(sympy_value(a), sympy_value(b)))))
    for args in itertools.chain(itertools.product([Integer(1), Integer(2), Integer(3)], repeat=3),
                                itertools.product([Integer(1), i, j, k], repeat=3), [(Integer(1), Integer(2), Integer(3), Integer(4))]):
        ours, theirs = LeviCivita(*args), sympy.LeviCivita(*[sympy_value(a) for a in args])
        if not same(ours, theirs):
            different.append((str(ours), str(theirs)))
    assert not different, different[:10]
    assert KroneckerDelta(i, j).is_integer is True and LeviCivita(i, j, k).is_integer is True


def test_conjugate_of_a_harmonic_of_complex_angles() -> None:
    # audit of 2026-12-19 (SymPy too): conjugate(Ynm(n, m, theta, phi)) was (-1)**m*Ynm(n, -m, theta, phi) for any
    # arguments, which holds for integer orders and real angles only: at (2, 1, 1/3, 1/5 + I) it was off by exp(2)
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions.special.spherical_harmonics import YnmNode
    point = {n: Integer(2), m: Integer(1), t: Rational(1, 3), p: Rational(1, 5) + I}
    conjugated = conjugate(YnmNode(n, m, t, p))
    value = to_complex(YnmNode(n, m, t, p).xreplace(point)).conjugate()
    assert abs(to_complex(conjugated.xreplace(point)) - value) < 1e-12
    assert conjugate(YnmNode(Integer(2), Integer(1), Rational(1, 3), Rational(1, 5) + I)) == \
        Conjugate(YnmNode(Integer(2), Integer(1), Rational(1, 3), Rational(1, 5) + I))
    # real angles and integer orders keep SymPy's rule
    real_point = {n: Integer(2), m: Integer(1), t: Rational(1, 3), p: Rational(1, 5)}
    exact = conjugate(YnmNode(*[a.xreplace(real_point) for a in (n, m, t, p)]))
    assert abs(to_complex(exact) - to_complex(YnmNode(n, m, t, p).xreplace(real_point)).conjugate()) < 1e-12
