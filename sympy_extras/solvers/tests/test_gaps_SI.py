"""Gaps round, task SI: inequalities in one real unknown which the solvers round left unevaluated.

Every expected set was derived by hand and checked by the probe of the
task (the truth of the formula at 60 digits at random points, at every
end and next to it, for the parameters at twelve values of both signs);
``_agrees`` repeats a lighter form of that check here, at rational points
and next to every end of the expected set.
"""
from __future__ import annotations

from typing import Optional

import mpmath

from sympy_extras.core import E, Eq, Integer, Mod, Ne, Rational, Symbol, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, false, true
from sympy_extras.core.numbers import NegativeInfinity, oo
from sympy_extras.core.relational import Relational
from sympy_extras.functions import Abs, Max, Min, ceiling, cos, exp, floor, frac, log, sin, sqrt
from sympy_extras.sets import Interval, Reals, Set

x = Symbol('x', real=True)
a = Symbol('a', real=True)
half = Rational(1, 2)


def _value(e: Basic, rule: dict[Basic, Basic]) -> Optional[mpmath.mpf]:
    """The value at a point, ``None`` where it is not a real number
    (``Max(0, zoo)`` and ``Min(-10, log(-10))`` raise ``ValueError``)."""
    assert isinstance(e, Expr)
    try:
        v = e.subs(rule)
        assert isinstance(v, Expr)
        z = mpmath.mpc(complex(v.evalf(30)))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not mpmath.isfinite(z) or abs(z.imag) > 1e-20:
        return None
    return mpmath.mpf(z.real)


def _truth(b: Basic, rule: dict[Basic, Basic]) -> Optional[bool]:
    """The truth of a formula at a point (``None`` where a side is not
    defined: the whole formula is false there)."""
    if b is true:
        return True
    if b is false:
        return False
    if isinstance(b, Relational):
        lhs, rhs = _value(b.lhs, rule), _value(b.rhs, rule)
        if lhs is None or rhs is None:
            return None
        d = lhs - rhs
        tiny = abs(d) < mpmath.mpf(10)**-20
        return {'<': d < 0 and not tiny, '<=': d < 0 or tiny, '>': d > 0 and not tiny, '>=': d > 0 or tiny,
                '==': bool(tiny), '!=': not tiny}[b.rel_op]
    values = [_truth(c, rule) for c in b.args]
    if None in values:
        return None
    name = type(b).__name__
    if name == 'And':
        return all(values)
    if name == 'Or':
        return any(values)
    raise AssertionError('unexpected %s' % (b,))


def _ends(s: Basic) -> list[Expr]:
    found: list[Expr] = []
    for i in s.atoms(Interval):
        assert isinstance(i, Interval)
        for e in (i.start, i.end):
            if not isinstance(e, NegativeInfinity) and e != oo and not e.free_symbols:
                found.append(e)
    return found


def _points(solved: Set, coarse: bool, near: Rational) -> list[Expr]:
    """Rational points of ``[-10, 10]`` (of ``[-5, 5]`` when ``coarse``)
    and points next to every end of the set (at the distance ``near``, and
    the end itself when rational)."""
    points: list[Expr] = []
    if coarse:
        points.extend(Rational(k, 3) for k in range(-15, 16))
    else:
        points.extend(Rational(k, 4) for k in range(-40, 41))
        points.extend(Rational(k, 7) for k in range(-70, 71, 9))
    for end in _ends(solved):
        value = Rational(int(mpmath.nint(mpmath.mpf(str(end.evalf(30)))*10**9)), 10**9)
        points.extend([value + near, value - near])
        if isinstance(end, Rational):
            points.append(end)
    return points


def _agrees(formula: Boolean, solved: Set, rule: Optional[dict[Basic, Basic]] = None,
            near: Rational = Rational(1, 10**6)) -> bool:
    """The solution set and the formula agree at the sample points (with
    the parameters replaced by ``rule``, at the distance ``near`` from the
    ends), and the membership is decided at most of them."""
    given = {} if rule is None else rule
    there = solved.subs(given) if given else solved
    assert isinstance(there, Set)
    points = _points(there, bool(given), near)
    decided = 0
    for p in points:
        expected = _truth(formula, {**given, x: p})
        found = there.contains(p)
        if found is not true and found is not false:
            continue
        decided += 1
        if (expected is True) != (found is true):
            return False
    return 2*decided > len(points)


def _solve(formula: Boolean, assumptions: Optional[Boolean] = None) -> Set:
    from sympy_extras.assumptions.solve import solve
    return solve(formula, x, assumptions, domain=Reals)


def test_reduce_inequalities_takes_a_bare_symbol() -> None:
    # SymPy's reduce_inequalities(f, x) takes one symbol; it raised TypeError: 'Symbol' object is not iterable
    from sympy_extras.solvers.inequalities import reduce_inequalities
    assert str(reduce_inequalities(x**2 > 4, x)) == '(2 < x) | (x < -2)'
    assert str(reduce_inequalities(frac(x) > half, x)) == 'Contains(Mod(x, 1), Interval.open(1/2, 1))'
    assert str(reduce_inequalities([x > 1, x < 3], x)) == '(1 < x) & (x < 3)'


def test_powers_whose_base_is_positive_where_defined() -> None:
    # Abs(x)**(1/x) is defined where x != 0 and Abs(x) > 0: its logarithm is log(Abs(x))/x (was a ConditionSet)
    # (the points next to the ends at 1/100: at x = 10**-6 the exact power has six million digits)
    f = Abs(x)**(1/x) > 1
    found = _solve(f)
    assert str(found) == 'Union(Interval.open(-1, 0), Interval.open(1, oo))'
    assert _agrees(f, found, near=Rational(1, 100))
    g = Abs(x)**(1/x) <= 1
    found = _solve(g)
    assert str(found) == 'Union(Interval(-oo, -1), Interval.Lopen(0, 1))'
    assert _agrees(g, found, near=Rational(1, 100))


def test_floor_of_a_periodic_function() -> None:
    # floor(sin(x)) = 0 is 0 <= sin(x) < 1, periodic (was a ConditionSet of the formula)
    f = Eq(floor(sin(x)), 0)
    found = _solve(f)
    assert str(found) == \
        'ConditionSet(x, Contains(Mod(x, 2*pi), Union(Interval.Ropen(0, pi/2), Interval.Lopen(pi/2, pi))), Reals)'
    assert _agrees(f, found)
    g = Eq(ceiling(cos(x)), 1)
    found = _solve(g)
    assert str(found) == \
        'ConditionSet(x, Contains(Mod(x, 2*pi), Union(Interval.Ropen(0, pi/2), Interval.open(3*pi/2, 2*pi))), Reals)'
    assert _agrees(g, found)


def test_rounding_functions_of_irrational_slopes() -> None:
    # solved in t = c*x, where the slopes are rational, and scaled back (were ConditionSets of the formulas)
    cases = [
        (Mod(x, pi) < 1, 'ConditionSet(x, Contains(Mod(x, pi), Interval.Ropen(0, 1)), Reals)'),
        (Mod(x, 2*pi) < pi, 'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.Ropen(0, pi)), Reals)'),
        (frac(x/pi) < Rational(1, 3), 'ConditionSet(x, Contains(Mod(x, pi), Interval.Ropen(0, pi/3)), Reals)'),
        (frac(pi*x) < half, 'ConditionSet(x, Contains(Mod(x, 1/pi), Interval.Ropen(0, 1/(2*pi))), Reals)'),
        (frac(-pi*x) < half,
         'ConditionSet(x, Contains(Mod(x, 1/pi), Union({0}, Interval.open(1/(2*pi), 1/pi))), Reals)'),
        (Mod(x, E) >= 1, 'ConditionSet(x, Contains(Mod(x, E), Interval.Ropen(1, E)), Reals)'),
        (floor(sqrt(2)*x) + floor(x/sqrt(2)) > 3, 'Interval(3*sqrt(2)/2, oo)'),
        (Mod(x, pi) + Mod(x, 2*pi) < 1, 'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.Ropen(0, 1/2)), Reals)'),
    ]
    for f, printed in cases:
        found = _solve(f)
        assert str(found) == printed, (f, found)
        assert _agrees(f, found), f


def test_extrema_of_transcendental_arguments() -> None:
    # the disjuncts of the cases, which solve leaves as ConditionSets, conjunct by conjunct
    cases = [
        (Max(x, exp(x)) < 2, 'Interval.open(-oo, log(2))'),
        (Min(x, log(x)) > 0, 'Interval.open(1, oo)'),
        (Min(x, sin(x)) > 0,
         'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi)), Interval.open(0, oo))'),
        (Max(x, exp(-x)) > 2, 'Union(Interval.open(-oo, -log(2)), Interval.open(2, oo))'),
        (Min(exp(x), 2 - x) >= 1, 'Interval(0, 1)'),
    ]
    for f, printed in cases:
        found = _solve(f)
        assert str(found) == printed, (f, found)
        assert _agrees(f, found), f


def test_periodic_conjunct_over_a_region() -> None:
    f = and_(x > 0, sin(x) > 0)
    found = _solve(f)
    assert str(found) == 'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi)), Interval.open(0, oo))'
    assert _agrees(f, found)
    # a few periods: tiled explicitly
    g = and_(x > -1, x < 7, sin(x) > half)
    found = _solve(g)
    assert str(found) == 'Union(Interval.open(pi/6, 5*pi/6), Interval.open(13*pi/6, 7))'
    assert _agrees(g, found)
    # periods without a common multiple: the residues side by side
    h = and_(x < 0, cos(x) >= 0, frac(x) < half)
    found = _solve(h)
    assert str(found) == ('ConditionSet(x, Contains(Mod(x, 1), Interval.Ropen(0, 1/2)) & Contains(Mod(x, 2*pi), '
                          'Union(Interval(0, pi/2), Interval.Ropen(3*pi/2, 2*pi))), Interval.open(-oo, 0))')
    assert _agrees(h, found)


def test_periodic_disjunct() -> None:
    # solve left sin(x) > 1/2 as a ConditionSet inside the union
    from sympy_extras.core.logic import or_
    f = or_(x < 0, sin(x) > half)
    found = _solve(f)
    assert str(found) == \
        'Union(ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(pi/6, 5*pi/6)), Reals), Interval.open(-oo, 0))'
    assert _agrees(f, found)
    # alternatives defined on different sets: the domain rule of solve, the periodic part on x > 0 only
    g = or_(log(x) > 1, sin(x) > half)
    found = _solve(g)
    assert str(found) == ('Union(ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(pi/6, 5*pi/6)), '
                          'Interval.open(0, oo)), Interval.open(E, oo))')
    assert _agrees(g, found)


def test_solve_by_conjuncts_directly() -> None:
    from sympy_extras.solvers.inequalities_cases import solve_by_conjuncts
    assert str(solve_by_conjuncts(and_(exp(x) > x, exp(x) < 2), x)) == 'Interval.open(-oo, log(2))'
    assert solve_by_conjuncts(x > 0, x) is None
    # a conjunct which is not solved: refused
    assert solve_by_conjuncts(and_(x > 0, sin(x) + cos(x**2) > 0), x) is None


_VALUES = [Integer(-2), Rational(-1, 2), Integer(0), Rational(1, 3), Integer(1), Rational(5, 2), Integer(3)]


def test_one_rounding_function_with_a_parameter() -> None:
    # floor(x) > a is x >= floor(a) + 1, ... (were ConditionSets of the formulas)
    cases = [
        (floor(x) > a, 'Interval(floor(a) + 1, oo)'),
        (floor(x) >= a, 'Interval(ceiling(a), oo)'),
        (floor(x) <= a, 'Interval.open(-oo, floor(a) + 1)'),
        (ceiling(x) <= a, 'Interval(-oo, floor(a))'),
        (ceiling(x) >= a, 'Interval.open(ceiling(a) - 1, oo)'),
        (Eq(floor(x), a), 'ConditionSet(x, Contains(a, Integers), Interval.Ropen(a, a + 1))'),
        (Eq(ceiling(x), a), 'ConditionSet(x, Contains(a, Integers), Interval.Lopen(a - 1, a))'),
        (Ne(floor(x), a), 'Union(ConditionSet(x, Contains(a, Integers), Interval.open(-oo, a)), '
                          'ConditionSet(x, Contains(a, Integers), Interval(a + 1, oo)), '
                          'ConditionSet(x, ~Contains(a, Integers), Reals))'),
        (frac(x) < a, 'Union(ConditionSet(x, (a > 0) & (a < 1) & Contains(Mod(x, 1), Interval.Ropen(0, a)), Reals), '
                      'ConditionSet(x, a >= 1, Reals))'),
        (Mod(x, 3) < a, 'Union(ConditionSet(x, (a > 0) & (a < 3) & Contains(Mod(x, 3), Interval.Ropen(0, a)), '
                        'Reals), ConditionSet(x, a >= 3, Reals))'),
        (Eq(frac(x), a), 'ConditionSet(x, (a >= 0) & (a < 1) & Contains(Mod(x, 1), {a}), Reals)'),
    ]
    for f, printed in cases:
        found = _solve(f)
        assert str(found) == printed, (f, found)
        for v in _VALUES:
            assert _agrees(f, found, {a: v}), (f, v)


def test_one_rounding_function_with_a_parameter_refused() -> None:
    from sympy_extras.sets.conditionset import ConditionSet
    # the residue in [0, pi) has no case form here, and floor(a) in an exponential is not solved: refused
    for f in (Mod(x, pi) < a, floor(exp(x)) > a):
        assert isinstance(f, Relational)
        found = _solve(f)
        assert isinstance(found, ConditionSet) and found.base_set == Reals and found.condition in (f, f.reversed)


def test_the_items_of_the_task_stay_solved() -> None:
    # the edge cases of the solvers round (IN's probe3) which the task listed: solved by IN's code, kept
    not_integers = 'ConditionSet(x, Contains(Mod(x, 1), Interval.open(0, 1)), Reals)'
    cases = [
        (Mod(x, 3) < 1, 'ConditionSet(x, Contains(Mod(x, 3), Interval.Ropen(0, 1)), Reals)'),
        (frac(x) > half, 'ConditionSet(x, Contains(Mod(x, 1), Interval.open(1/2, 1)), Reals)'),
        (Max(x, 1/x) > 2, 'Union(Interval.open(0, 1/2), Interval.open(2, oo))'),
        (Min(sin(x), cos(x)) > 0, 'ConditionSet(x, Contains(Mod(x, 2*pi), Interval.open(0, pi/2)), Reals)'),
        (Abs(x)**x > 1, 'Union(Interval.open(-1, 0), Interval.open(1, oo))'),
        (ceiling(x) - floor(x) > 0, not_integers),
        (floor(x) + floor(-x) < 0, not_integers),
        (Eq(floor(x), 2), 'Interval.Ropen(2, 3)'),
        (Ne(floor(x), 0), 'Union(Interval.open(-oo, 0), Interval(1, oo))'),
    ]
    for f, printed in cases:
        found = _solve(f)
        assert str(found) == printed, (f, found)
        assert _agrees(f, found), f
    from sympy_extras.functions import atan
    assert str(_solve(atan(x) + atan(1/x) > 0)) == 'Interval.open(0, oo)'


def test_complete_integral_through_a_polynomial_first_integral() -> None:
    # H11 of the solvers round's PDE probe, p**2 + x*q = u (was None): Charpit's system has the first integral
    # p + q - x/2 = a, and du = p dx + q dy is integrated through w = 4*u - x**2 - 4*a*x,
    # dw = (2*sqrt(w) - 4*a)*(dx - dy): u = x**2/4 + a*x + a**2*(1 + W(b*exp((x - y)/(2*a))))**2
    from sympy_extras.core import Function, I
    from sympy_extras.core.function import diff
    from sympy_extras.functions import LambertW
    from sympy_extras.solvers.charpit import check_complete_integral, complete_integral
    X, Y, A, B = Symbol('x'), Symbol('y'), Symbol('a'), Symbol('b')
    u = Function('u')(X, Y)
    equation = u.diff(X)**2 + X*u.diff(Y) - u
    found = complete_integral(equation, u)
    assert found is not None
    W = LambertW(B*exp(X/(2*A))*exp(-Y/(2*A)))
    assert found.rhs == A**2*W**2 + 2*A**2*W + A**2 + A*X + X**2/4
    assert check_complete_integral(equation, u, found)
    # the residual at real and complex points (the principal branch of W), and the two constants independent
    U = found.rhs
    residual = diff(U, X)**2 + X*diff(U, Y) - U
    for point in [(Rational(1, 3), Rational(-2, 5), Rational(3, 2), Rational(1, 7)),
                  (Rational(-2), Rational(1, 2), Rational(-1, 3), Rational(2)),
                  (1 + I, Rational(1, 2) - I, 2 - I, Rational(-1, 3) + I)]:
        value = residual.subs({X: point[0], Y: point[1], A: point[2], B: point[3]}).evalf(30)
        assert abs(complex(value)) < 1e-20
    rows = [[diff(U, c), diff(U, X, c), diff(U, Y, c)] for c in (A, B)]
    at = {X: Rational(1, 3), Y: Rational(2, 7), A: Rational(3, 2), B: Rational(1, 5)}
    values = [[complex(e.subs(at).evalf(30)) for e in row] for row in rows]
    minor = values[0][0]*values[1][1] - values[0][1]*values[1][0]
    assert abs(minor) > 1e-6
