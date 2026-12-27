"""Regression tests of the open bugs of group C (2026-12) on recurrences
and solveset: each names the SymPy issue or the audit item; the answers
are checked by substitution, by iteration and against brute force."""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.mod import Mod
from sympy_extras.functions import Abs, real_root, sign
from sympy_extras.polys.polytools import cancel
from sympy_extras.sets.fancysets import ImageSet, Integers
from sympy_extras.sets.sets import EmptySet, FiniteSet, Reals, Set, Union
from sympy_extras.solvers.recurr import rsolve_linear
from sympy_extras.solvers.solveset import solveset

F = Function('F')
n, t, y = Symbol('n'), Symbol('t'), Symbol('y')


def _iterates(a: int, phi: dict[Symbol, Expr], first: Expr, count: int, factor_of: bool = False) -> list[Expr]:
    # F(k, x) = a(k - 1)*F(k - 1, phi(x)), a(k) = k + 1 with factor_of
    values = [first]
    for j in range(1, count):
        coefficient = Integer(j) if factor_of else Integer(a)
        image = values[-1].xreplace(phi)
        assert isinstance(image, Expr)
        values.append(coefficient*image)
    return values


def test_sympy_11063_functional_recurrence() -> None:
    # rsolve_linear(F(n + 1, t) - F(n, 2*t), F(n, t), {F(0, t): t}) raised
    # ValueError; SymPy answers t
    assert rsolve_linear(F(n + 1, t) - F(n, 2*t), F(n, t), {F(0, t): t}) == 2**n*t
    second = rsolve_linear(F(n + 1, y, t) - F(n, y + 1, y*t), F(n, y, t), {F(0, y, t): t})
    assert second is not None
    for j, v in enumerate(_iterates(1, {y: y + 1, t: y*t}, t, 6)):
        assert cancel(second.subs(n, j).doit() - v) == 0, j
    third = rsolve_linear(F(n + 1, t) - (n + 1)*F(n, t/2 + 1), F(n, t), {F(0, t): t**3})
    assert third is not None
    for j, v in enumerate(_iterates(1, {t: t/2 + 1}, t**3, 6, factor_of=True)):
        assert cancel(third.subs(n, j).doit() - v) == 0, j
    # without the initial value, F(0, .) stays
    free = rsolve_linear(F(n + 1, t) - 3*F(n, t + 2), F(n, t))
    assert free == 3**n*F(0, 2*n + t)


def _members(s: Set, lo: int, hi: int) -> list[int]:
    found: set[int] = set()
    for part in (s.sets if isinstance(s, Union) else (s,)):
        if isinstance(part, FiniteSet):
            found |= {int(a) for a in part.args if isinstance(a, Integer)}
        elif isinstance(part, ImageSet):
            v = part.variables[0]
            image = part.image
            assert isinstance(image, Expr)
            for j in range(0, 200):
                value = image.subs(v, Integer(j))
                assert isinstance(value, Integer)
                found.add(value.p)
        else:
            assert part == EmptySet, part
    return sorted(v for v in found if lo <= v < hi)


def test_sympy_31048_modular_equation_with_a_power() -> None:
    x = Symbol('x')
    assert solveset(Eq(Mod(2*2**x - 1, 42), 0), x, Integers) == FiniteSet(-1)
    cases = [(Integer(1), 2, Integer(0), 7, Integer(1)), (Integer(3), 2, Integer(5), 10, Integer(1)),
             (Rational(1, 3), 3, Integer(0), 1, Integer(0)), (Integer(8), 2, Integer(0), 3, Integer(2)),
             (Integer(5), 10, Integer(3), 8, Integer(3)), (Integer(-3), 2, Integer(1), 6, Integer(4)),
             (Rational(7, 4), 2, Rational(1, 4), 3, Integer(2)), (Integer(1), 2, Integer(0), 7, Integer(9))]
    for K, B, C, m, r in cases:
        found = solveset(Eq(Mod(K*Integer(B)**x + C, m), r), x, Integers)
        brute = [v for v in range(-30, 60)
                 if 0 <= Fraction(r.p, r.q) < m
                 and (Fraction(K.p, K.q)*Fraction(B)**v + Fraction(C.p, C.q) - Fraction(r.p, r.q)) % m == 0]
        assert _members(found, -30, 60) == brute, (K, B, C, m, r, found)


def test_sympy_25711_real_roots_with_a_vanishing_denominator() -> None:
    # a ConditionSet; SymPy's solveset had 0, where the expression is nan
    x = Symbol('x', real=True)
    e = -2*x/(3*real_root(x**2 - 1, 3)**2) + 2*real_root(x, 3)**2/(3*x)
    found = solveset(Eq(e, 0), x, Reals)
    assert found == FiniteSet(-sqrt(2)/2, sqrt(2)/2)

    def value(v: float) -> float:
        cube = lambda u: mpmath.sign(u)*abs(u)**(mpmath.mpf(1)/3)
        return -2*v/(3*cube(v**2 - 1)**2) + 2*cube(v)**2/(3*v)
    with mpmath.workdps(30):
        assert abs(value(1/mpmath.sqrt(2))) < 1e-25 and abs(value(-1/mpmath.sqrt(2))) < 1e-25
        # one sign change only on each side, at the roots
        assert value(mpmath.mpf('0.5'))*value(mpmath.mpf('0.9')) < 0
    other = solveset(Eq(Abs(x**2 - 1)**Rational(2, 3) - x, 0), x, Reals)
    assert isinstance(other, FiniteSet) and len(other.args) == 2
    with mpmath.workdps(30):
        for root in other.args:
            assert isinstance(root, Expr)
            z = mpmath.mpf(str(root.evalf(30)))
            assert abs(abs(z**2 - 1)**(mpmath.mpf(2)/3) - z) < 1e-25
    assert solveset(Eq(Abs(x - 1) + Abs(x + 1) - 4, 0), x, Reals) == FiniteSet(-2, 2)
    assert solveset(Eq(Abs(x)*sign(x - 1), 0), x, Reals) == FiniteSet(0, 1)
    # a base which changes sign where no Abs does: a cut there too (2 here)
    assert solveset(Eq(Abs(x) + sqrt(x - 2) - 3, 0), x, Reals) == FiniteSet(Rational(7, 2) - sqrt(5)/2)
    mixed = solveset(Eq(Abs(x - 1)*sqrt(4 - x**2) - 1, 0), x, Reals)
    assert isinstance(mixed, FiniteSet)
    with mpmath.workdps(30):
        values = sorted(float(mpmath.mpf(str(v.evalf(30)))) for v in mixed.args if isinstance(v, Expr))
    assert [round(v, 3) for v in values] == [-1.971, 0.485]
