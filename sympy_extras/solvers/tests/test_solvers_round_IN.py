"""Solvers round, task IN: inequalities (floor functions, integer ranges, logarithms).

Every expected set was derived by hand and checked by the probe of the
round (truth of the formula at 60 digits at random points, at every end
and next to it); ``_agrees`` repeats a lighter form of that check here.
"""
from __future__ import annotations

from typing import Optional

import mpmath

from sympy_extras.core import Eq, Integer, Mod, Ne, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.relational import Relational
from sympy_extras.functions import Abs, ceiling, exp, floor, frac, log
from sympy_extras.sets import (EmptySet, Integers, Interval, Set, finite_set,
                               intersection, union)
from sympy_extras.solvers.inequalities_floor import solve_floor_relations
from sympy_extras.solvers.inequalities_integers import integer_bounds, integer_points, integer_ranges, range_set
from sympy_extras.solvers.inequalities_logarithmic import solve_by_combined_logarithms, solve_by_logarithms

x = Symbol('x', real=True)
half = Rational(1, 2)


def _value(e: Basic, at: Expr) -> Optional[mpmath.mpf]:
    assert isinstance(e, Expr)
    v = e.subs(x, at)
    assert isinstance(v, Expr)
    try:
        z = mpmath.mpc(complex(v.evalf(30)))
    except (TypeError, ValueError):
        return None
    if not mpmath.isfinite(z) or abs(z.imag) > 1e-20:
        return None
    return mpmath.mpf(z.real)


def _truth(b: Basic, at: Expr) -> Optional[bool]:
    """The truth of a formula at a rational point (``None`` where a side
    is undefined: the whole formula is false there)."""
    if b is true:
        return True
    if b is false:
        return False
    if isinstance(b, Relational):
        lhs, rhs = _value(b.lhs, at), _value(b.rhs, at)
        if lhs is None or rhs is None:
            return None
        d = lhs - rhs
        tiny = abs(d) < mpmath.mpf(10)**-20
        return {'<': d < 0 and not tiny, '<=': d < 0 or tiny, '>': d > 0 and not tiny, '>=': d > 0 or tiny,
                '==': bool(tiny), '!=': not tiny}[b.rel_op]
    values = [_truth(a, at) for a in b.args]
    if None in values:
        return None
    name = type(b).__name__
    if name == 'And':
        return all(values)
    if name == 'Or':
        return any(values)
    if name == 'Not':
        return not values[0]
    raise AssertionError('unexpected %s' % (b,))


def _agrees(formula: Boolean, solved: Set) -> bool:
    """The solution set and the formula agree at sample points, the
    jumps of the floors included, and the membership is decided at most
    of them."""
    points = [Rational(k, 8) for k in range(-80, 81)] + [Rational(k, 7) for k in range(-40, 41)]
    decided = 0
    for p in points:
        expected = _truth(formula, p)
        found = solved.contains(p)
        if found is not true and found is not false:
            continue
        decided += 1
        if (expected is True) != (found is true):
            return False
    return 2*decided > len(points)


def _is(found: Optional[Set], printed: str) -> bool:
    return str(found) == printed


def test_one_floor_the_unknown_nowhere_else() -> None:
    # floor(x)**2 - 3*floor(x) + 2 <= 0: floor(x) in {1, 2}, [1, 3) (was a ConditionSet of the formula)
    f = floor(x)**2 - 3*floor(x) + 2 <= 0
    assert _is(solve_floor_relations(f, x), 'Interval.Ropen(1, 3)')
    assert _is(solve_floor_relations(Eq(floor(x), 2), x), 'Interval.Ropen(2, 3)')
    assert _is(solve_floor_relations(Ne(floor(x), 0), x), 'Union(Interval.open(-oo, 0), Interval(1, oo))')
    assert _is(solve_floor_relations(Eq(floor(log(x)), 0), x), 'Interval.Ropen(1, E)')
    assert _is(solve_floor_relations(Eq(floor(sqrt(x)), 2), x), 'Interval.Ropen(4, 9)')
    assert _is(solve_floor_relations(1/floor(x) > Rational(1, 3), x), 'Interval.Ropen(1, 3)')
    assert _is(solve_floor_relations(floor(x)**2 < 2*floor(x) + 3, x), 'Interval.Ropen(0, 3)')
    # one floor: its argument need not be rational (the cells need rational jumps)
    assert _is(solve_floor_relations(floor(x/pi) > 1, x), 'Interval(2*pi, oo)')


def test_periodic_floor_relations() -> None:
    # the remainder modulo the period of the jumps, as for sin(x) > 1/2
    assert _is(solve_floor_relations(x - floor(x) < half, x),
               'ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0, 1/2)), Reals)')
    assert _is(solve_floor_relations(floor(x) > x - Rational(1, 3), x),
               'ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0, 1/3)), Reals)')
    assert _is(solve_floor_relations(Mod(x, 3) < 1, x),
               'ConditionSet(x, Contains(Mod(x, 3), Interval.Ropen(0, 1)), Reals)')
    assert _is(solve_floor_relations(frac(x) > half, x),
               'ConditionSet(x, Contains(Mod(x, 1), Interval.open(1/2, 1)), Reals)')
    not_integers = 'ConditionSet(x, Contains(Mod(x, 1), Interval.open(0, 1)), Reals)'
    assert _is(solve_floor_relations(ceiling(x) - floor(x) > 0, x), not_integers)
    assert _is(solve_floor_relations(floor(x) + floor(-x) < 0, x), not_integers)
    assert _is(solve_floor_relations(frac(x + half) > Rational(3, 4), x),
               'ConditionSet(x, Contains(Mod(x, 1), Interval.open(1/4, 1/2)), Reals)')
    assert _is(solve_floor_relations(Eq(floor(2*x) - 2*floor(x), 1), x),
               'ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(1/2, 1)), Reals)')
    assert _is(solve_floor_relations(Mod(2*x, 3) >= 1, x),
               'ConditionSet(x, Contains(Mod(x, 3/2), Interval.Ropen(1/2, 3/2)), Reals)')


def test_floor_and_the_unknown() -> None:
    # by the cylindrical description in (n, s): floor(x) > x/2 is [1, oo)
    assert _is(solve_floor_relations(floor(x) > x/2, x), 'Interval(1, oo)')
    assert _is(solve_floor_relations(floor(x) > x/2 + Rational(1, 4), x),
               'Union(Interval.Ropen(1, 3/2), Interval(2, oo))')
    assert _is(solve_floor_relations(x*floor(x) < 3, x), 'Interval.open(-3/2, 2)')
    assert _is(solve_floor_relations(x + floor(x) > Rational(5, 2), x), 'Interval.open(3/2, oo)')
    assert _is(solve_floor_relations(Eq(x, 2*floor(x) + half), x), '{1/2}')
    assert _is(solve_floor_relations(floor(x) < -x, x), 'Interval.open(-oo, 0)')
    # two floors of period 6: the cells of one range of n put together into one interval
    assert _is(solve_floor_relations(floor(x/3) + floor(x/2) < 2, x), 'Interval.open(-oo, 3)')
    assert _is(solve_floor_relations((x >= 4) | (frac(x) < Rational(1, 4)), x),
               'Union(ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0, 1/4)), Interval.open(-oo, 4)), '
               'Interval(4, oo))')


def test_floor_relations_checked_at_points() -> None:
    for f in (floor(x)**2 - 3*floor(x) + 2 <= 0, x*floor(x) < 3, floor(x) > x/2 + Rational(1, 4),
              floor(x/3) + floor(x/2) < 2, Mod(2*x, 3) >= 1, frac(x) < frac(2*x)):
        solved = solve_floor_relations(f, x)
        assert solved is not None, f
        assert _agrees(f, solved), (f, solved)


def test_floor_relations_refused() -> None:
    # infinitely many cells each with its own part: no closed form here
    assert solve_floor_relations(floor(x)*frac(x) < half, x) is None
    # parameters, and formulas without a rounding function
    assert solve_floor_relations(floor(x) > Symbol('a'), x) is None
    assert solve_floor_relations(x**2 > 1, x) is None


def test_integer_bounds_and_points() -> None:
    assert integer_bounds(Interval(-sqrt(10), sqrt(10), True, True)) == (-3, 3)
    assert integer_bounds(Interval(Rational(5, 2), oo, True, True)) == (3, None)
    assert integer_bounds(Interval(-oo, 2*log(10)/log(2), True, True)) == (None, 6)
    assert integer_bounds(Interval(log(10), exp(Integer(2)), True, False)) == (3, 7)
    # an end which is an integer: open and closed
    assert integer_bounds(Interval(2, 5, True, True)) == (3, 4)
    assert integer_bounds(Interval(2, 5)) == (2, 5)
    # no integer inside
    low, high = integer_bounds(Interval(Rational(1, 3), Rational(2, 3))) or (0, 0)
    assert low is not None and high is not None and low > high
    assert integer_points(intersection(Integers, Interval(-sqrt(10), sqrt(10), True, True))) == \
        finite_set(*[Integer(k) for k in range(-3, 4)])
    assert integer_points(intersection(Integers, Interval(-oo, 2*log(10)/log(2), True, True))) == \
        intersection(Integers, Interval(-oo, 6))
    assert integer_points(union(intersection(Integers, Interval(-oo, 2, True, True)),
                                intersection(Integers, Interval(3, oo, True, True)))) == \
        union(intersection(Integers, Interval(-oo, 1)), intersection(Integers, Interval(4, oo)))
    # a symbolic end is kept
    r = Symbol('r', real=True)
    kept = intersection(Integers, Interval(r, oo, True, True))
    assert integer_points(kept) == kept
    assert integer_ranges(union(finite_set(1, 2), intersection(Integers, Interval(3, 10)))) == [(1, 10)]
    assert range_set((None, None)) == Integers
    assert range_set((4, 2)) == EmptySet


def test_powers_by_logarithms() -> None:
    # 2**x > 3**x was a ConditionSet of the formula after 17 s; x**x > 1 a ConditionSet on (0, oo)
    assert _is(solve_by_logarithms(2**x > 3**x, x), 'Interval.open(-oo, 0)')
    assert _is(solve_by_logarithms(x**x > 1, x), 'Interval.open(1, oo)')
    assert _is(solve_by_logarithms(x**x <= 1, x), 'Interval.Lopen(0, 1)')
    assert _is(solve_by_logarithms(Abs(x)**x > 1, x), 'Union(Interval.open(-1, 0), Interval.open(1, oo))')
    found = solve_by_logarithms(2**x*3**(2*x) < 6**(x + 1), x)
    assert isinstance(found, Interval) and found.start == -oo
    assert abs(float(found.end.evalf(30)) - float((log(6)/log(3)).evalf(30))) < 1e-25
    assert solve_by_logarithms(x**2 > 1, x) is None


def test_sums_of_logarithms() -> None:
    # log(x, 2) + log(x - 2, 2) < 3 had a TranscendentalRoot at 4
    assert _is(solve_by_combined_logarithms(log(x, 2) + log(x - 2, 2) < 3, x), 'Interval.open(2, 4)')
    assert _is(solve_by_combined_logarithms(2*log(x) - log(x + 6) >= 0, x), 'Interval(3, oo)')
    assert _is(solve_by_combined_logarithms(log(x) + log(1 - x) < log(Rational(3, 16)), x),
               'Union(Interval.open(0, 1/4), Interval.open(3/4, 1))')
    assert solve_by_combined_logarithms(log(x) < 1, x) is None


def test_entry_points() -> None:
    from sympy_extras.functions import sin
    from sympy_extras.solvers.inequalities import (inequality_set, reduce_inequalities, solve_unsolved_univariate,
                                                   solve_univariate_inequality, unsolved_by_solve)
    u, v = Symbol('u'), Symbol('v')
    assert unsolved_by_solve(floor(u) > u/2, u) and unsolved_by_solve(2**u > 3**u, u)
    assert unsolved_by_solve(log(u) + log(u - 1) > 1, u) and not unsolved_by_solve(u**2 > 1, u)
    assert not unsolved_by_solve(floor(u) > v, u)
    assert _is(solve_unsolved_univariate(floor(x)**2 - 3*floor(x) + 2 <= 0, x), 'Interval.Ropen(1, 3)')
    assert solve_unsolved_univariate(x**2 > 1, x) is None
    # a plain symbol is real in an inequality
    assert _is(inequality_set(floor(u) > u/2, u), 'Interval(1, oo)')
    assert _is(inequality_set(log(u, 2) + log(u - 2, 2) < 3, u), 'Interval.open(2, 4)')
    assert _is(inequality_set(u**2 < 10, u, Integers), '{-3, -2, -1, 0, 1, 2, 3}')
    assert _is(inequality_set(2**u < 100, u, Integers), 'Intersection(Integers, Interval(-oo, 6))')
    assert _is(inequality_set(u**2 - 5*u + 6 > 0, u, Integers),
               'Union(Intersection(Integers, Interval(-oo, 1)), Intersection(Integers, Interval(4, oo)))')
    assert str(solve_univariate_inequality(Abs(u - 1) + Abs(u + 2) < 5, u)) == '(-3 < u) & (u < 2)'
    assert str(solve_univariate_inequality(sin(u) > 0, u)) == 'Contains(Mod(u, 2*pi), Interval.open(0, pi))'
    assert str(reduce_inequalities([u**2 < 4, u > 1])) == '(1 < u) & (u < 2)'
    assert str(reduce_inequalities([u + v < 1, u > 0, v > 0], [u, v])) == '(u > 0) & (v > 0) & (u < 1) & (v < 1 - u)'


def test_extrema_case_by_case() -> None:
    from sympy_extras.functions import Max, Min, cos, sin
    from sympy_extras.solvers.inequalities_cases import solve_by_cases_of_extrema
    # Max(x, 1/x) > 2 was a union of ConditionSets of the formula on x < 0 and x > 0
    assert _is(solve_by_cases_of_extrema(Max(x, 1/x) > 2, x), 'Union(Interval.open(0, 1/2), Interval.open(2, oo))')
    # Min(sin(x), cos(x)) > 0 was a ConditionSet of the formula
    assert _is(solve_by_cases_of_extrema(Min(sin(x), cos(x)) > 0, x),
               'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi/2)), Reals)')
    assert _is(solve_by_cases_of_extrema(Max(x**2, 2 - x, 1) <= 4, x), 'Interval(-2, 2)')
    assert solve_by_cases_of_extrema(x > 1, x) is None


def test_periodic_answer_for_a_plain_symbol() -> None:
    from sympy_extras.solvers.inequalities import inequality_set
    u = Symbol('u')
    # the answer for the real symbol renamed back without evaluation (it became two relations in Mod(u, 1))
    assert _is(inequality_set(frac(u) > half, u), 'ConditionSet(u, Contains(Mod(u, 1), Interval.open(1/2, 1)), Reals)')


def test_integer_points_of_regions_bounded_over_the_integers() -> None:
    from sympy_extras.solvers.inequalities_integers import solve_over_integers, tightened_over_integers
    u, v, w = Symbol('u'), Symbol('v'), Symbol('w')
    # solve over the integers left x > 0, y > 0, x*y < 6 as a ConditionSet: unbounded over the reals
    assert str(tightened_over_integers((u > 0) & (v > 0) & (u*v < 6), [u, v])) == '(u >= 1) & (v >= 1) & (u*v <= 5)'
    assert _is(solve_over_integers((u > 0) & (v > 0) & (u*v < 6), [u, v]),
               '{(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 1), (2, 2), (3, 1), (4, 1), (5, 1)}')
    assert _is(solve_over_integers((u > 0) & (v > 0) & (w > 0) & (u + v + w < 5), [u, v, w]),
               '{(1, 1, 1), (1, 1, 2), (1, 2, 1), (2, 1, 1)}')
    assert _is(solve_over_integers(u**3 < 30, [u]), 'Intersection(Integers, Interval(-oo, 3))')
    # not polynomial, or a parameter
    assert solve_over_integers(2**u < 10, [u]) is None and solve_over_integers(u*v < 1, [u]) is None


def test_sides_constant_on_each_interval() -> None:
    from sympy_extras.functions import acos, acot, asin, atan
    from sympy_extras.solvers.inequalities import inequality_set
    from sympy_extras.solvers.inequalities_cases import solve_by_constant_pieces
    # atan(x) + atan(1/x) > 0 was a union of ConditionSets of the formula
    assert _is(solve_by_constant_pieces(atan(x) + atan(1/x) > 0, x), 'Interval.open(0, oo)')
    assert _is(inequality_set(atan(x) + atan(1/x) > 0, x), 'Interval.open(0, oo)')
    assert _is(solve_by_constant_pieces(Eq(asin(x) + acos(x), pi/2), x), 'Interval(-1, 1)')
    assert _is(solve_by_constant_pieces(Eq(atan(x) - atan((x - 1)/(x + 1)), pi/4), x), 'Interval.open(-1, oo)')
    assert _is(solve_by_constant_pieces(atan(x) - atan((x - 1)/(x + 1)) < 0, x), 'Interval.open(-oo, -1)')
    # acot jumps at 0, where it is defined: atan(x) + acot(x) is pi/2 on [0, oo) and -pi/2 before
    assert solve_by_constant_pieces(atan(x) + acot(x) > 0, x) is None
    assert solve_by_constant_pieces(x**2 > 1, x) is None


_NATIVE = r'''
import sys
from sympy_extras.core import Symbol, Rational
from sympy_extras.functions import Max, atan, floor, frac
from sympy_extras.sets import Integers
from sympy_extras.solvers.inequalities import inequality_set, reduce_inequalities, solve_univariate_inequality
from sympy_extras.solvers.inequalities_integers import solve_over_integers
x, y = Symbol('x'), Symbol('y')
assert str(inequality_set(floor(x) > x/2, x)) == 'Interval(1, oo)'
assert str(inequality_set(frac(x) > Rational(1, 2), x)) == \
    'ConditionSet(x, Contains(Mod(x, 1), Interval.open(1/2, 1)), Reals)'
assert str(inequality_set(2**x > 3**x, x)) == 'Interval.open(-oo, 0)'
assert str(inequality_set(Max(x, 1/x) > 2, x)) == 'Union(Interval.open(0, 1/2), Interval.open(2, oo))'
assert str(inequality_set(atan(x) + atan(1/x) > 0, x)) == 'Interval.open(0, oo)'
assert str(inequality_set(x**2 < 10, x, Integers)) == '{-3, -2, -1, 0, 1, 2, 3}'
assert str(solve_over_integers((x > 0) & (y > 0) & (x*y < 3), [x, y])) == '{(1, 1), (1, 2), (2, 1)}'
assert str(solve_univariate_inequality(x**2 < 4, x)) == '(-2 < x) & (x < 2)'
assert str(reduce_inequalities([x + y < 1, x > 0, y > 0], [x, y])) == '(x > 0) & (y > 0) & (x < 1) & (y < 1 - x)'
print('SYMPY' if 'sympy' in sys.modules else 'FREE')
'''


def test_native_inequalities_do_not_load_sympy() -> None:
    import subprocess
    import sys
    out = subprocess.run([sys.executable, '-c', _NATIVE], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'FREE'


def test_periodic_answers_count_as_solved() -> None:
    from sympy_extras.functions import Min, cos, sin
    from sympy_extras.sets import ConditionSet, Reals
    from sympy_extras.solvers.inequalities import inequality_set, is_solved
    # a periodic answer (a ConditionSet in Mod(x, 2*pi)) was taken for an unsolved one and dropped
    assert _is(inequality_set(Min(sin(x), cos(x)) > 0, x),
               'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi/2)), Reals)')
    assert not is_solved(ConditionSet(x, Min(sin(x), cos(x)) > 0, Reals))
