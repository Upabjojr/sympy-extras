"""The findings of sympy/sympy#32181 (group A: the ``Piecewise`` class,
its simplification, folding and rewriting) which were wrong here too.
The results are checked by their values at points of every region and
on every boundary, the branch of the input chosen by ``subs`` (which is
not the code under test), never by their printed form."""
from __future__ import annotations

import pytest

from sympy_extras.core import (Basic, Derivative, Function, I, ITE, Integer, Rational, Symbol, and_, eq, false,
                               ne, or_, true)
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import Limit
from sympy_extras.functions import KroneckerDeltaNode, Piecewise, piecewise, piecewise_fold, sin, sqrt
from sympy_extras.functions.elementary.piecewise import _piecewise_simplify_eq_and, piecewise_simplify
from sympy_extras.integrals.integral import Integral
from sympy_extras.simplify.simplify import simplify

x = Symbol('x', real=True)
y = Symbol('y', real=True)
a, b = Symbol('a'), Symbol('b')
f = Function('f')

POINTS = [Rational(n, 2) for n in range(-12, 25)]


def _same_values(e: Expr, s: Expr, points: list[Rational] = POINTS) -> None:
    for v in points:
        assert s.subs(x, v) == e.subs(x, v), (e, s, v)


def test_pc1_simplify_keeps_the_lower_bound() -> None:
    # sympy/sympy#32181 PC1: the second condition became x < 2 although the
    # pieces before cover [0, 1] only: -1 at x = -1 for 5; 2 at 0 for 3
    p = piecewise((Integer(0), and_(x >= 0, x <= 1)), (x, and_(x > 1, x < 2)), (Integer(5), true))
    q = piecewise((Integer(1), and_(x >= 3, x <= 4)), (Integer(2), and_(x > 4, x < 6)), (Integer(3), x < 10))
    for e in (p, q):
        _same_values(e, simplify(e))
        _same_values(e, piecewise_simplify(e))
    # the simplification is kept where the pieces before do cover everything below
    r = piecewise((Integer(1), x <= 0), (Integer(2), and_(x > 0, x < 1)), (Integer(3), true))
    s = piecewise_simplify(r)
    _same_values(r, s)
    assert isinstance(s, Piecewise) and s.args[1].cond == (x < 1)


def _values(e: Expr, function: Expr, point: Integer) -> Expr:
    """``e`` with ``f(x)`` replaced by ``function`` (under the integrals
    and derivatives too), evaluated at ``x = point``."""
    rule: dict[Basic, Basic] = {f(x): function}
    return e.xreplace(rule).doit().subs(x, point).doit()


def test_pc2_equation_not_substituted_under_a_binding() -> None:
    # sympy/sympy#32181 PC2: Eq(f(x), 0) says that f vanishes at the point x:
    # simplify wrote Integral(0, (x, 0, 1)), Derivative(0, x) and
    # Limit(0, x, 1), 0 for f(t) = t - 2 at x = 2 where the values are -3/2,
    # 1 and -1
    for e, expected in [(Integral(f(x), x, 0, 1), Rational(-3, 2)), (Derivative(f(x), x), Integer(1)),
                        (Limit(f(x), x, Integer(1)), Integer(-1))]:
        g = piecewise((e, eq(f(x), 0)), (Integer(1), true))
        for s in (simplify(g), piecewise_simplify(g)):
            assert _values(g, x - 2, Integer(2)) == expected
            assert _values(s, x - 2, Integer(2)) == expected, s
    # Eq(f'(x), 0) does not make f''(x) zero; Derivative(f(x), x).equals(0)
    # raised "a variable and a count are expected" on the way
    g = piecewise((Derivative(f(x), x, x), eq(Derivative(f(x), x), 0)), (Integer(1), true))
    s = simplify(g)
    assert _values(s, x**3/3 - 4*x, Integer(2)) == 4
    # outside the bindings the substitution is made
    g = piecewise((Integral(f(x)*y, y, 0, 1) + f(x)*x + 3, eq(f(x), 0)), (Integer(1), true))
    s = simplify(g)
    assert isinstance(s, Piecewise) and not s.args[0].expr.has(f(x))


def test_pc2_equations_which_become_true_or_false() -> None:
    # the port dropped an equation which the substitution of an earlier one
    # made False (weakening the condition) and then read past the end of
    # its list: IndexError
    found = _piecewise_simplify_eq_and([(x + y, and_(eq(x, 0), eq(x, 1))), (Integer(2), true)])
    assert found[0][1] == false
    found = _piecewise_simplify_eq_and([(x + y + 1, and_(eq(x, 0), eq(y, x), eq(y, 0))), (Integer(2), true)])
    e, c = found[0]
    assert e == 1 and c.subs({x: 0, y: 0}) == true and c.subs({x: 0, y: 1}) != true


def test_pc3_fold_none_keeps_the_first_occurrence_in_place() -> None:
    # sympy/sympy#32181 PC3: Piecewise((2, x <= -1), (3, x < -2), (1, x <= 0)),
    # 2 at x = -5 for 1
    p = Piecewise((Integer(1), x <= 0), (Integer(2), x <= -1), (Integer(3), x < -2), (Integer(4), x <= 0))
    r = piecewise_fold(p, evaluate=None)
    _same_values(p, r)
    e = piecewise((Integer(7), y >= 0), (Integer(8), true)) + piecewise((Integer(9), and_(y >= 0, x < y)),
                                                                        (Integer(10), true))
    r = piecewise_fold(e, evaluate=None)
    for v in [Integer(-2), Integer(-1), Integer(0), Integer(1), Integer(2)]:
        for w in [Integer(-1), Integer(0), Integer(1)]:
            assert r.subs({x: v, y: w}) == e.subs({x: v, y: w})


def test_pc7_kronecker_rewrite_refused_for_a_singular_branch() -> None:
    # sympy/sympy#32181 PC7: (1 - KroneckerDelta(0, x))/x, nan at x = 0 for 0
    p = piecewise((1/x, ne(x, 0)), (Integer(0), true))
    r = p.rewrite(KroneckerDeltaNode)
    _same_values(p, r, [Integer(-1), Integer(0), Integer(2)])
    q = piecewise((1/x, eq(x, 1)), (1/(x - 1), true))
    _same_values(q, q.rewrite(KroneckerDeltaNode), [Integer(0), Integer(1), Integer(3)])
    # values finite everywhere are rewritten
    k = piecewise((x**2, eq(x, 1)), (sin(y), true))
    r = k.rewrite(KroneckerDeltaNode)
    assert not r.has(Piecewise)
    for v in [Integer(0), Integer(1), Integer(3)]:
        point: dict[Basic, Basic] = {x: v, y: Integer(2)}
        assert r.subs(point) == k.subs(point)


def test_pc11_ite_rewrite_with_a_condition_without_symbols() -> None:
    # sympy/sympy#32181 PC11: SymPy popped from an empty set; the rule gave
    # up here, the Piecewise unchanged
    p = piecewise((a, eq(f(Integer(0)), 1)), (b, true))
    r = Basic.rewrite(p, ITE)
    assert isinstance(r, ITE) and r.args == (eq(f(Integer(0)), 1), a, b)
    # without a default nothing tells whether the conditions cover
    q = piecewise((a, eq(f(Integer(0)), 1)), (b, ne(f(Integer(0)), 2)))
    assert not isinstance(Basic.rewrite(q, ITE), ITE)
    # a Piecewise inside a condition is kept, with the right values
    inner = piecewise((Integer(1), eq(f(Integer(0)), 0)), (Integer(2), true))
    w = piecewise((Integer(10), inner < y), (Integer(20), true))
    for value, expected in [(Integer(0), 10), (Integer(1), 20)]:
        point: dict[Basic, Basic] = {f(Integer(0)): value, y: Rational(3, 2)}
        assert w.subs(point) == expected
    assert Basic.rewrite(piecewise((a, ne(Symbol('z'), I)), (b, true)), ITE) == ITE(ne(Symbol('z'), I), a, b)



def test_ite_rewrite_keeps_equalities_of_complex_variables() -> None:
    # Ne(z, I) holds for every real z, so its set over the reals is all of
    # them; once solveset solved it (the inequality hook of the gaps round)
    # the rewrite collapsed Piecewise((a, Ne(z, I)), (b, True)) to a, wrong
    # at z = I, as SymPy 1.14 does. A real variable still collapses.
    z = Symbol('z')
    r = Symbol('r', real=True)
    assert Basic.rewrite(piecewise((a, ne(z, I)), (b, true)), ITE) == ITE(ne(z, I), a, b)
    assert Basic.rewrite(piecewise((a, ne(r, I)), (b, true)), ITE) == a
    assert Basic.rewrite(piecewise((a, z < 0), (b, z >= 0)), ITE) == ITE(z < 0, a, b)

def test_pc14_invalid_relation_after_substitution() -> None:
    # sympy/sympy#32181 PC14: an invalid comparison of zoo (1/f(x) at
    # f(x) = 0) and of I (sqrt(f(x)) at f(x) = -1) was raised
    for c in [and_(eq(f(x), 0), 1/f(x) > 1), and_(eq(f(x), -1), sqrt(f(x)) < y),
              and_(eq(x, 0), 1/x > 1), and_(eq(x, -1), sqrt(x) < y)]:
        p = piecewise((Integer(1), c), (Integer(2), true))
        assert simplify(p) in (p, Integer(2))
        found = _piecewise_simplify_eq_and([(Integer(1), c), (Integer(2), true)])
        assert found[0] == (Integer(1), c)


def test_pc18_fold_without_evaluation_keeps_the_raw_pairs() -> None:
    # sympy/sympy#32181 PC18: the inner Piecewise was evaluated, its pairs
    # merged: Piecewise((f(1), (x < 0) | (x < 1)), (f(2), True))
    p = Piecewise((Integer(1), x < 0), (Integer(1), x < 1), (Integer(2), true))
    for e, expected in [(f(p), [f(Integer(1)), f(Integer(1)), f(Integer(2))]),
                        (p + y, [y + 1, y + 1, y + 2]), (2*p, [Integer(2), Integer(2), Integer(4)])]:
        r = piecewise_fold(e, evaluate=False)
        assert isinstance(r, Piecewise)
        assert [pair.expr for pair in r.args] == expected
        assert [pair.cond for pair in r.args] == [x < 0, x < 1, true]
    nested = Piecewise((p, y < 0), (Integer(3), true))
    r = piecewise_fold(nested, evaluate=False)
    assert isinstance(r, Piecewise) and len(r.args) == 4


def test_fold_of_a_piecewise_kept_inside_an_integral_terminates() -> None:
    # (not in the issue) a Piecewise kept inside an integral by its variable
    # made piecewise_fold recurse without end
    inner = piecewise((x, x < 1), (Integer(0), true))
    p = piecewise((Integral(inner, x, 0, 2), y < 0), (Integer(1), true))
    r = piecewise_fold(p)
    assert r.subs(y, -1).doit() == Rational(1, 2) and r.subs(y, 1) == 1
    q = y + Integral(inner, x, 0, 2)*piecewise((Integer(1), y < 0), (Integer(2), true))
    r = piecewise_fold(q)
    assert r.subs(y, -1).doit() == Rational(-1, 2) and r.subs(y, 1).doit() == 2


def test_pc12_leading_term_refuses_a_condition_of_the_parameters() -> None:
    # sympy/sympy#32181 PC12: the leading term of Piecewise((sin(x)/x, (x <
    # 1) & (y > 0)), (x, True)) was x, that of the second piece, for every y
    p = piecewise((sin(x)/x, and_(x < 1, y > 0)), (x, true))
    with pytest.raises(NotImplementedError):
        p.as_leading_term(x)
    q = piecewise((sin(x)/x, or_(x < 1, y > 0)), (x, true))
    assert q.as_leading_term(x) == 1
