"""Integer points on curves: Mordell's equation, Runge's method, bounded
curves and shifted binary forms (task DB of the Diophantine extensions).

Every finite answer is compared with a brute force search in a box and the
large solutions with the published tables of Mordell's equation
(Gebel, Pethő, Zimmer, *On Mordell's equation*, 1998; Nagell for
``k = 17``)."""
from __future__ import annotations

from math import isqrt
from typing import Callable

from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Integer
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.polytools import Poly
from sympy_extras.solvers.diophantine import diop_solve, diophantine
from sympy_extras.solvers.diophantine_curves import (_walk_along_units, _WalkedThueEquation, cubic_discriminant,
                                                     cubic_hessian, diop_curve, mordell, reduced_cubic_forms,
                                                     superelliptic)
from sympy_extras.solvers.thue_equation import ThueEquation

x, y, t = Symbol('x', integer=True), Symbol('y', integer=True), Symbol('t', integer=True)


def raises(exception: type[BaseException], f: Callable[[], object]) -> None:
    try:
        f()
    except exception:
        return
    raise AssertionError('%s not raised' % exception.__name__)


def _terms(e: Expr) -> list[tuple[int, int, int]]:
    result: list[tuple[int, int, int]] = []
    for (i, j), c in Poly(e, x, y).terms():
        assert isinstance(c, Integer)
        result.append((i, j, c.p))
    return result


def _brute(e: Expr, box: int) -> set[tuple[int, int]]:
    terms = _terms(e)
    return {(u, v) for u in range(-box, box + 1) for v in range(-box, box + 1)
            if sum(c*u**i*v**j for i, j, c in terms) == 0}


def _points(solutions: set[tuple[Expr, ...]]) -> set[tuple[int, int]]:
    points: set[tuple[int, int]] = set()
    for s in solutions:
        u, v = s
        assert isinstance(u, Integer) and isinstance(v, Integer), s
        points.add((u.p, v.p))
    return points


def _check(e: Expr, box: int) -> set[tuple[int, int]]:
    """The solutions of ``diophantine``: all of them are solutions, and they
    are those of the box."""
    points = _points(diophantine(e))
    terms = _terms(e)
    assert all(sum(c*u**i*v**j for i, j, c in terms) == 0 for u, v in points)
    assert {p for p in points if max(abs(p[0]), abs(p[1])) <= box} == _brute(e, box)
    return points


def _mordell_brute(k: int, box: int) -> set[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    for u in range(-isqrt(abs(k)) - 2, box + 1):
        square = u**3 + k
        if square >= 0 and isqrt(square)**2 == square:
            found.update({(u, isqrt(square)), (u, -isqrt(square))})
    return found


def test_mordell_known() -> None:
    # Euler and Fermat: y**2 = x**3 - 2 has only (3, +-5), y**2 = x**3 - 4 only (2, +-2), (5, +-11)
    assert mordell(-2) == [(3, -5), (3, 5)]
    assert mordell(-4) == [(2, -2), (2, 2), (5, -11), (5, 11)]
    assert mordell(1) == [(-1, 0), (0, -1), (0, 1), (2, -3), (2, 3)]
    assert mordell(-1) == [(1, 0)]
    # Nagell (1930): the 16 solutions of y**2 = x**3 + 17, the largest x = 5234
    assert [u for u, v in mordell(17) if v > 0] == [-2, -1, 2, 4, 8, 43, 52, 5234]
    # the tables of Gebel, Pethő and Zimmer: large solutions out of reach of a search
    assert (8158, 736844) in mordell(24) and [u for u, v in mordell(24) if v > 0] == [-2, 1, 10, 8158]
    assert [u for u, v in mordell(-7) if v > 0] == [2, 32]
    assert [u for u, v in mordell(-26) if v > 0] == [3, 35]
    # y**2 = x**3 - 432 is Fermat's x**3 + y**3 = z**3
    assert mordell(-432) == [(12, -36), (12, 36)]
    raises(ValueError, lambda: mordell(0))


def test_mordell_brute_force() -> None:
    for k in list(range(-16, 17)) + [-100, 100, -72, 216]:
        if k == 0:
            continue
        solutions = set(mordell(k))
        assert all(v*v == u**3 + k for u, v in solutions)
        assert {p for p in solutions if p[0] <= 20000} == _mordell_brute(k, 20000), k


def test_mordell_small_leading_coefficient() -> None:
    # the form (-5, -3, -6, 2) of discriminant -108*90 has a leading coefficient 5 whose order has no unit of
    # logarithm below 64 for the Thue solver: an equivalent form with leading coefficient 2 is solved instead
    # (raised NotImplementedError before)
    assert mordell(90) == [] and _mordell_brute(90, 20000) == set()


def test_mordell_large_units() -> None:
    # the orders of these Thue equations have fundamental units of logarithm between 64 and 236, found by the
    # walk along the units (NotImplementedError before); the solutions agree with brute force
    for k, expected in ((110, set()), (197, {(-1, 14), (-1, -14), (19, 84), (19, -84)}), (236, {(5, 19), (5, -19)})):
        assert set(mordell(k)) == expected and _mordell_brute(k, 20000) == expected


def test_walked_thue_equation() -> None:
    # the walk along the units gives the same answers as the Thue solver's own search for the units
    for form, m, expected in (((1, 0, 0, -2), 1, [(-1, -1), (1, 0)]), ((1, 0, 0, -2), 3, [(-5, -4), (1, -1)]),
                              ((3, 2, -3, 2), -4, [(-1, -1), (1, -1), (11, -7)]),
                              ((1, -1, 0, -1), 1, [(-1, -1), (0, -1), (1, 0), (3, 2)])):
        assert ThueEquation(list(form), m).solve() == expected
        assert _WalkedThueEquation(list(form), m).solve() == expected
    eta, representatives, logarithm = _walk_along_units([1, 0, 0, -2], 1)
    assert eta in ((1, 1, 1), (-1, -1, -1)) and representatives == [(1, 0, 0)] and abs(logarithm - 1.3473773) < 1e-6


def test_reduced_cubic_forms() -> None:
    for D in (-23, -31, -44, -108, 49, 81, 148, 229, -108*17, 108*7):
        forms = reduced_cubic_forms(D)
        assert forms and all(cubic_discriminant(f) == D for f in forms)
    # classical forms of discriminant -108*k: the Hessian is 9 times an integral form
    for f in reduced_cubic_forms(-108*17, classical=True):
        assert f[1] % 3 == 0 and f[2] % 3 == 0
        assert all(c % 9 == 0 for c in cubic_hessian(f))
    # every form of the box of discriminant D is equivalent to a listed one: it represents the same values,
    # in particular its smallest nonzero values on the primitive vectors
    for D in (-23, -44, 49, 148):
        listed = reduced_cubic_forms(D)
        for a in range(-3, 4):
            for b in range(-3, 4):
                for c in range(-3, 4):
                    for d in range(-3, 4):
                        if cubic_discriminant((a, b, c, d)) == D:
                            assert _minimum((a, b, c, d)) in {_minimum(f) for f in listed}
    raises(ValueError, lambda: reduced_cubic_forms(0))


def _minimum(form: tuple[int, int, int, int]) -> tuple[int, ...]:
    """The three smallest absolute values of the form on primitive vectors
    of a large box (an invariant of the class)."""
    from math import gcd
    values = sorted({abs(sum(c*u**(3 - i)*v**i for i, c in enumerate(form)))
                     for u in range(-30, 31) for v in range(-30, 31) if gcd(u, v) == 1})
    return tuple(values[:3])


def test_task_examples() -> None:
    # all raised NotImplementedError before
    assert _check(y**2 - x**3 - 1, 50) == {(-1, 0), (0, 1), (0, -1), (2, 3), (2, -3)}
    assert _check(y**2 - x**3 + 2, 50) == {(3, 5), (3, -5)}
    assert _check(y**2 - x**4 - x - 1, 50) == {(-1, 1), (-1, -1), (0, 1), (0, -1)}
    assert _check(y**3 - x**2 - 2*x, 50) == {(-4, 2), (-2, 0), (-1, -1), (0, 0), (2, 2)}
    assert diop_solve(y**2 - x**4 - x - 1) == diophantine(y**2 - x**4 - x - 1)


def test_weierstrass_cubics() -> None:
    # 2*y**2 = x**3 + 3*x**2 + 3*x + 1 + 54: a shifted cube, Mordell's equation with a scaling
    _check(2*y**2 - (x + 1)**3 - 54, 60)
    # (2*y + 6*x + 1)**2 = 4*x**3 + 36*x**2 + 108*x + 21
    _check(y**2 + 6*x*y + y - x**3 - 24*x - 5, 60)
    _check(3*y**2 - 4*(x - 2)**3 - 15, 60)
    # (x + 1)**2 = 4*(y + 1/2)**3 + 15/2: a shift by a half
    _check(expand((x + 1)**2 - 4*y**3 - 6*y**2 - 3*y - 8), 60)
    # y**2 = x**3 + x + 1 is no Mordell curve
    raises(NotImplementedError, lambda: diophantine(y**2 - x**3 - x - 1))


def test_cusp_family() -> None:
    # y**2 = x**3: every solution (t**2, t**3) (NotImplementedError before)
    assert diophantine(y**2 - x**3) == {(t**2, t**3)}
    for family in diophantine(4*y**2 - (x - 3)**3):
        for n in range(-6, 7):
            u, v = (expand(c.subs(t, Integer(n))) for c in family)
            assert expand(4*v**2 - (u - 3)**3) == 0
    found = {tuple(expand(c.subs(t, Integer(n))) for c in family)
             for family in diophantine(4*y**2 - (x - 3)**3) for n in range(-10, 11)}
    assert {(Integer(u), Integer(v)) for u, v in _brute(4*y**2 - (x - 3)**3, 30)} <= found


def test_runge_superelliptic() -> None:
    _check(y**2 - x**4 - 3*x**3 - x - 7, 60)
    _check(y**2 - 4*x**4 - 4*x**3 - 9*x**2 - 1, 60)
    _check(y**2 - x**6 - 2*x - 2, 40)
    _check(y**3 - x**3 - x - 1, 40)
    _check(y**4 - 16*x**4 - x**2 - 15, 40)
    _check(2*(y + 1)**3 - 2*x**3 - 4*x + 6, 40)
    # y**2 = -x**4 + 30*x + 7: x is bounded by the real roots
    _check(y**2 + x**4 - 30*x - 7, 40)
    assert superelliptic(x**4 + x + 1, x, 2) == [(-1, -1), (-1, 1), (0, -1), (0, 1)]
    raises(NotImplementedError, lambda: superelliptic(2*x**4 + 1, x, 2))
    raises(ValueError, lambda: superelliptic(x**4 + 2*x**2 + 1, x, 2))
    # y**2 = 2*x**4 + 1 and y**2 = x**5 + 1: no method applies
    raises(NotImplementedError, lambda: diophantine(y**2 - 2*x**4 - 1))
    raises(NotImplementedError, lambda: diophantine(y**2 - x**5 - 1))


def test_runge_lines() -> None:
    # the real zeros of the form of highest degree are rational and simple
    _check(x**3 - y**3 + x + 1, 60)
    _check(x**2*y - y**3 + x + 1, 60)
    _check(x**3 + y**3 - 3*x*y - 1 + x, 60)
    _check(x*y*(x + y) - 7*x + 2, 60)
    _check(x**3 - x*y**2 + y + 5, 60)
    _check(x*(x**2 + x*y + 2*y**2) + 5*y**2 - 3*x + 11, 60)


def test_bounded_curves() -> None:
    _check(x**4 + y**4 + x - 10, 40)
    _check(x**4 + x**2*y**2 + y**4 + x + y - 100, 40)
    _check(x**4 + 3*y**4 - 7*x*y**2 + 2*x - 60, 40)
    _check(2*x**6 + y**6 - 9*x**3 + y - 1000, 40)


def test_shifted_forms() -> None:
    assert sorted(diop_curve((x + 1)**3 - 2*(y - 2)**3 - 1)) == [(-2, 1), (0, 2)]
    _check(expand((2*x + 1)**3 - 2*(2*y - 1)**3 - 1), 40)
    _check(expand((x - 3)**3 + (x - 3)*(y + 1)**2 + (y + 1)**3 - 11), 40)
    # (x**3 - 2*y**3)**2 = 2: no rational root of t**2 - 2
    assert diophantine(expand((x - 1)**3 - 2*(y + 1)**3)**2 - 2) == set()
