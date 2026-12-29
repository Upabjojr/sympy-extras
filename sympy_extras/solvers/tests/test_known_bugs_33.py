"""Regression tests of the known bugs of batch 33 in the solvers: the
inequalities of ``acot(1 - 2*x)``, whose argument vanishes at ``x = 1/2``
where ``acot(0) = pi/2`` (the core wrote it ``-acot(2*x - 1)``, which is
``-pi/2`` there). Every solution set is checked by sampling points inside,
outside and at its ends with mpmath."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import acot, acoth
from sympy_extras.sets import ConditionSet, FiniteSet, Interval, Reals, Set, Union
from sympy_extras.solvers.solveset import solveset

x = Symbol('x', real=True)


def _acot(v: mpmath.mpf) -> Optional[mpmath.mpf]:
    # acot(0) = pi/2 (SymPy's and Mathematica's convention)
    return mpmath.pi/2 if v == 0 else mpmath.atan(1/v)


def _acoth(v: mpmath.mpf) -> Optional[mpmath.mpf]:
    # real for |v| > 1 only
    return mpmath.atanh(1/v) if abs(v) > 1 else None


def _ends(s: Set) -> list[Expr]:
    if isinstance(s, Interval):
        return [e for e in (s.start, s.end) if e.is_finite is True]
    if isinstance(s, FiniteSet):
        return [e for e in s.args if isinstance(e, Expr)]
    if isinstance(s, Union):
        return [e for a in s.args if isinstance(a, Set) for e in _ends(a)]
    return []


def _check(found: Set, holds: Callable[[mpmath.mpf], bool]) -> int:
    """The membership of sample points (the point 1/2, around the ends of
    the set, at them, and on a grid) against the relation by mpmath."""
    assert not found.has(ConditionSet), found
    points: list[Rational] = [Rational(k, 8) for k in range(-40, 41)]
    for end in _ends(found):
        value = reliable_complex(end, 30)
        assert value is not None
        for offset in (0, 10**-9, -10**-9, 10**-3, -10**-3):
            q = mpmath.mpf(value.real) + offset
            points.append(Rational(int(q*10**15), 10**15))
    checked = 0
    for p in points:
        member = found.contains(p)
        if member not in (True, False):
            # (a point next to an end which the core does not compare)
            continue
        assert bool(member) == holds(mpmath.mpf(p.p)/p.q), (found, p)
        checked += 1
    return checked


def _relation(f: Callable[[mpmath.mpf], Optional[mpmath.mpf]], op: str,
              c: Rational) -> Callable[[mpmath.mpf], bool]:
    """The relation ``f(1 - 2*v) op c`` by mpmath, false where ``f`` is not
    real."""
    w = mpmath.mpf(c.p)/c.q

    def holds(v: mpmath.mpf) -> bool:
        value = f(1 - 2*v)
        if value is None:
            return False
        return bool({'>': value > w, '>=': value >= w, '<': value < w, '<=': value <= w}[op])
    return holds


def _relations(f: Callable[[Expr], Expr], c: Rational) -> list[tuple[str, Boolean]]:
    e = f(1 - 2*x)
    return [('>', e > c), ('>=', e >= c), ('<', e < c), ('<=', e <= c)]


def test_acot_inequalities_at_the_zero_of_the_argument() -> None:
    # solve(acot(1 - 2*x) > 0, x) was (-oo, 1/2), without 1/2 where acot(0)
    # = pi/2 > 0: the twelve wrong sets of the sweep of batch 32 (SymPy
    # gives (-oo, 1/2) too)
    for c in (Integer(0), Rational(1, 2), Integer(-1)):
        for op, relation in _relations(acot, c):
            for found in (solve(relation, x), solveset(relation, x, Reals)):
                assert _check(found, _relation(_acot, op, c)) > 80
    half = Rational(1, 2)
    assert solve(acot(1 - 2*x) > 0, x).contains(half) == True
    assert solve(acot(1 - 2*x) <= 0, x).contains(half) == False


def test_acoth_inequalities_at_the_zero_of_the_argument() -> None:
    # acoth(1 - 2*x) is I*pi/2 at x = 1/2, not real: 1/2 is no solution
    for c in (Integer(1), Integer(-1)):
        for op, relation in _relations(acoth, c):
            for found in (solve(relation, x), solveset(relation, x, Reals)):
                assert _check(found, _relation(_acoth, op, c)) > 80
                assert found.contains(Rational(1, 2)) == False
