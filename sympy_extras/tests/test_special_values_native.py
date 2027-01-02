"""Tests of the native isolated special values of the parameters of a
closed form (:mod:`sympy_extras._special_values`, on the objects of the
core); the values with a case are checked at their points."""
from __future__ import annotations

from sympy_extras._timeout import clock
from typing import Optional

from sympy_extras._special_values import (Point, condition_point, defined_problem, equality_points, point_assumptions,
                                          point_condition, special_points, undefined_at, with_special_values)
from sympy_extras._timeout import time_limit
from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.core import Dummy, Eq, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.core.numbers import nan
from sympy_extras.functions import DiracDelta, exp, log, sin, zeta
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.settings import configure, settings

a, b, c, k, y, x = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('k'), Symbol('y'), Symbol('x')
p = Symbol('p', positive=True)


def _two(point: Point, assumptions: Assumptions) -> Optional[Expr]:
    return Integer(2)


def _value_at(value: Expr, point: Point) -> Expr:
    """The branch of a ``Piecewise`` taken at the point, evaluated there."""
    assert isinstance(value, Piecewise)
    for pair in value.args:
        condition = pair.cond._xreplace_evaluated({s: v for s, v in point.items()})
        if condition == true:
            evaluated = pair.expr._xreplace_evaluated({s: v for s, v in point.items()})
            assert isinstance(evaluated, Expr)
            return evaluated
    raise AssertionError("no branch is taken at %s" % (point,))


def test_candidates_are_the_zeros_of_denominators_and_logarithms() -> None:
    assert special_points((exp(k) - 1)/k, [k]) == [{k: 0}]
    # (y = 0 from the argument of the logarithm, where 1/log(y) is 0)
    assert special_points(1/log(y), [y]) == [{y: 0}, {y: 1}]
    assert special_points(zeta(k)*k, [k]) == [{k: 1}]
    assert special_points(1/(a**2 - b**2), [a, b]) == [{a: -b}, {a: b}]
    assert special_points(1/(a*b - 1), [a, b]) == [{a: 1/b}]
    assert special_points(1/(c**2 - 2), [c]) == [{c: -sqrt(2)}, {c: sqrt(2)}]
    # a transcendental factor in one parameter: exp(k) = 1 at k = 0 only
    assert special_points(1/(exp(2*k) - 1), [k]) == [{k: 0}]
    # the zeros of an absolute value are those of its argument, factored: 1/Abs(a*b) (the period of
    # sin(a*b*x)) gave no candidate
    from sympy_extras.functions import Abs
    assert special_points(1/Abs(a*b), [a, b]) == [{a: 0}, {b: 0}]


def test_candidates_not_described_by_isolated_values_are_left_out() -> None:
    # (the complex zeros +-I with settings.complex_special_values, on by default)
    assert special_points(1/(a**2 + 1), [a], complex_points=False) == []
    assert special_points(1/sin(a), [a]) == []
    assert special_points(1/(x + k), [k]) == []
    assert special_points(1/k, [k], k > 1) == []
    assert special_points(1/p, [p]) == []
    # the real root of a binomial is listed as its radical (it was not: the roots in radicals of
    # a**3 - 2 were complex expressions), the other real roots of an irreducible cubic as CRootOf or
    # cosines (below)
    assert special_points(1/(a**3 - 2), [a]) == [{a: 2**Rational(1, 3)}]
    assert special_points(1/((a - 1)*(a**3 - 2)), [a]) == [{a: 1}, {a: 2**Rational(1, 3)}]


def test_candidates_with_irrational_coefficients() -> None:
    # a polynomial whose coefficients the native domains do not take: its
    # roots by SymPy's (at run time), the same points
    assert special_points(1/(a**2 - pi), [a]) == [{a: -sqrt(pi)}, {a: sqrt(pi)}]
    assert special_points(1/(pi*a - 1), [a]) == [{a: 1/pi}]


def test_points_and_conditions() -> None:
    assert str(point_condition({a: Integer(0), b: Integer(0)})) == 'Eq(a, 0) & Eq(b, 0)'
    assert condition_point(Eq(a, b) & Eq(b, 0)) == {a: 0, b: 0}
    assert condition_point(a > 0) is None
    assert point_assumptions({a: b}, [a > 0]) == [b > 0]
    assert point_assumptions({a: Integer(-1)}, a > 0) is None
    # the relations of plain symbols do not evaluate: refuted by satisfiability
    assert point_assumptions({k: c}, [c > k]) is None
    assert equality_points(piecewise((Integer(2), Eq(y, 1)), (y, True)), [y]) == [{y: 1}]
    assert undefined_at(sin(a)/a, {a: Integer(0)})
    assert not undefined_at(sin(a)/a, {a: Integer(1)})
    assert undefined_at(log(a), {a: Integer(0)})


def test_cases_are_added_for_undefined_branches_only() -> None:
    generic = (y**2 - 1)/log(y)
    value = with_special_values(generic, [y], None, _two)
    assert value == piecewise((Integer(2), Eq(y, 1)), (generic, True))
    assert _value_at(value, {y: Integer(1)}) == 2
    assert _value_at(value, {y: Integer(3)}) == 8/log(Integer(3))
    pieces = piecewise((generic, y > 2), (y, True))
    assert with_special_values(pieces, [y], None, _two) == pieces
    assert with_special_values(generic, [y], None, _two, defined=lambda point: False) == generic
    assert with_special_values(generic, [y], None, lambda point, assumptions: None) == generic
    assert with_special_values(generic, [y], None, lambda point, assumptions: nan) == generic


def test_the_problem_at_the_point_gets_the_assumptions_there() -> None:
    seen: list[Assumptions] = []

    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        seen.append(assumptions)
        return Integer(1)

    value = with_special_values((exp(a*k) - 1)/k, [k], [a > 0, k < 1], at_point)
    assert value == piecewise((Integer(1), Eq(k, 0)), ((exp(a*k) - 1)/k, True))
    # k < 1 holds at k = 0 and is dropped
    assert seen == [[a > 0]]
    # a point the assumptions refute gets no case
    assert with_special_values((exp(k) - 1)/k, [k], k > 1, at_point) == (exp(k) - 1)/k


def test_nested_cases_are_flattened_the_most_specific_first() -> None:
    generic = 1/(a - b)

    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return piecewise((Integer(0), Eq(b, 0)), (1/b, True))

    value = with_special_values(generic, [a, b], None, at_point)
    assert isinstance(value, Piecewise)
    assert (value.args[0].expr, value.args[0].cond) == (0, Eq(a, 0) & Eq(b, 0))
    assert (value.args[1].expr, value.args[1].cond) == (1/b, Eq(a, b))
    assert (value.args[2].expr, value.args[2].cond) == (generic, true)
    single = with_special_values(exp(k)/k, [k], None, lambda point, assumptions: Integer(1), sympy_style=True)
    assert str(single) == 'Piecewise((exp(k)/k, Ne(k, 0)), (1, True))'
    assert _value_at(single, {k: Integer(0)}) == 1
    assert _value_at(single, {k: Rational(1, 2)}) == 2*exp(Rational(1, 2))


def test_contradictory_branches_of_the_value_at_a_point() -> None:
    # the bug: piecewise_fold of two Piecewise in b at the point a = 1 had
    # the branch Eq(b, -3/2) & Eq(b, 1), which never holds and was read as
    # the point b = 1 (its value then taken at b = 1 in place of the right
    # one); and a symbol given two values by the equations of a condition
    # is no point
    assert condition_point(Eq(b, Rational(-3, 2)) & Eq(b, 1)) is None
    assert condition_point(Eq(a, b) & Eq(a, 0)) is None
    assert condition_point(Eq(b, 1) & Eq(a, b)) == {a: 1, b: 1}

    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return piecewise((Integer(10), Eq(b, Rational(-3, 2)) & Eq(b, 1)), (Integer(20), Eq(b, 1)), (Integer(30), true))

    value = with_special_values(1/(a - 1), [a, b], None, at_point)
    assert isinstance(value, Piecewise)
    assert [(pair.expr, pair.cond) for pair in value.args] == [
        (20, Eq(a, 1) & Eq(b, 1)), (30, Eq(a, 1)), (1/(a - 1), true)]


def test_undefined_at_a_point_with_symbolic_values() -> None:
    # the bug: the particular solution a*exp(2*x)/(a**2 + a*b - 4*a - 2*b + 4)
    # of a system was taken for defined at a = 2 - b, where its denominator
    # (a - 2)*(a + b - 2) vanishes once expanded
    x = Symbol('x')
    value = a*exp(2*x)/(a**2 + a*b - 4*a - 2*b + 4)
    assert undefined_at(value, {a: 2 - b})
    assert undefined_at(log(a**2 - b**2), {a: b})
    assert not undefined_at(value, {a: b})

    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return Integer(7)

    cases = with_special_values(value, [a, b], None, at_point)
    assert isinstance(cases, Piecewise)
    assert _value_at(cases, {a: 2 - b}) == 7 and _value_at(cases, {a: Integer(2)}) == 7
    assert _value_at(cases, {a: b}) == value.subs(a, b)


def test_problems_undefined_at_the_point() -> None:
    z, u = Symbol('z'), Symbol('u')
    zero_power = (a**(b*z)/z).subs(a, 0)
    assert isinstance(zero_power, Expr) and not defined_problem(zero_power, [z])
    one_power = (a**(b*z)/z).subs(a, 1)
    assert isinstance(one_power, Expr) and defined_problem(one_power, [z])
    logarithm = log(a*z).subs(a, 0)
    assert isinstance(logarithm, Expr) and not defined_problem(logarithm, [z])
    delta = DiracDelta(a*u).subs(a, 0)
    assert isinstance(delta, Expr) and not defined_problem(delta, [u])
    assert defined_problem(DiracDelta(u), [u])


def test_unevaluated_values_at_the_points_can_be_refused() -> None:
    from sympy_extras.concrete.expr_with_limits import Sum
    generic = (y**2 - 1)/log(y)
    n = Dummy('n')

    def unevaluated(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return Sum(x**n, (n, 0, y))

    assert with_special_values(generic, [y], None, unevaluated, keep_unevaluated=False) == generic
    kept = with_special_values(generic, [y], None, unevaluated)
    assert isinstance(kept, Piecewise) and isinstance(kept.args[0].expr, Sum) and kept.args[0].cond == Eq(y, 1)


def test_the_special_values_have_a_budget_of_their_own() -> None:
    generic = (y**2 - 1)/log(y)

    def endless(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        while True:
            pass

    with configure(timeout=10):
        started = clock()
        assert with_special_values(generic, [y], None, endless) == generic
        assert clock() - started < 5*settings.time_scale
    with time_limit(4, native=True):
        started = clock()
        assert with_special_values(generic, [y], None, endless, budget=100) == generic
        assert clock() - started < 3*settings.time_scale


def test_degenerate_points_are_candidates_of_their_own() -> None:
    C1, C2 = Symbol('C1'), Symbol('C2')
    generic = C1*exp(a*x) + C2*exp(b*x)
    repeated = (C1 + C2*x)*exp(b*x)

    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return repeated

    def wronskian(branch: Expr) -> list[Expr]:
        return [(b - a)*exp((a + b)*x)] if branch.has(C1) else []

    assert with_special_values(generic, [a, b], None, at_point) == generic
    assert with_special_values(generic, [a, b], None, at_point, degenerate=wronskian) \
        == piecewise((repeated, Eq(a, b)), (generic, true))
    pieces = piecewise((b, Eq(a, b)), (generic, True))
    assert with_special_values(pieces, [a, b], None, at_point, degenerate=wronskian) == pieces


def test_zeros_under_nested_powers() -> None:
    assert special_points(log(sqrt((a - b)**2)), [a, b]) == [{a: b}]


def test_logarithmic_singularities_of_exponential_integrals() -> None:
    # the bug: Ei(a) - Ei(2*a) + log(2), the value of Integral((exp(a*t) -
    # exp(2*a*t))/t, (t, 0, 1)), had no case at a = 0, where it is nan
    # (oo - oo): the zeros of the arguments of Ei, Ci, Chi and expint, and
    # li at 1, are candidates as those of a logarithm
    from sympy_extras.core import Integer as _Integer, Symbol as _Symbol
    from sympy_extras.functions import Chi, Ci, Ei, expint, li, log as _log
    from sympy_extras._special_values import special_points as _special_points, undefined_at as _undefined_at
    c = _Symbol('c', real=True)
    assert _special_points(Ei(c) - Ei(2 * c) + _log(_Integer(2)), [c]) == [{c: _Integer(0)}]
    assert _undefined_at(Ei(c) - Ei(2 * c), {c: _Integer(0)})
    assert _special_points(Ci(c - 1) - Chi(c - 1), [c]) == [{c: _Integer(1)}]
    assert _special_points(expint(_Integer(1), c + 2) - expint(_Integer(1), 2 * c + 4), [c]) == [{c: _Integer(-2)}]
    assert _special_points(li(c) - li(c**2), [c]) == [{c: _Integer(-1)}, {c: _Integer(1)}]


def test_the_order_of_the_branches_at_a_point_survives_the_sort() -> None:
    # the bug: the cases were sorted by their number of equations, and a
    # branch of the value at the point whose condition is no point
    # (Eq(b, 0) & (Eq(x, 0) | Eq(x, 1)), one equation counted) went after
    # the next branch (Eq(b, 0): Eq(a, 0) & Eq(b, 0), two), which then took
    # its values: the free initial values of a recurrence were lost
    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return Piecewise((Integer(1), Eq(b, 0) & (Eq(x, 0) | Eq(x, 1))), (Integer(2), Eq(b, 0)), (Integer(3), true))

    value = with_special_values(1/a, [a, b], None, at_point)
    assert _value_at(value, {a: Integer(0), b: Integer(0), x: Integer(0)}) == 1
    assert _value_at(value, {a: Integer(0), b: Integer(0), x: Integer(2)}) == 2
    assert _value_at(value, {a: Integer(0), b: Integer(1), x: Integer(0)}) == 3


def test_the_number_of_points_is_a_parameter() -> None:
    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return point[a]

    value = 1/((a - 1)*(a - 2)*(a - 3)*(a - 4)*(a - 5))
    assert len(with_special_values(value, [a], None, at_point).args) == 5
    assert len(with_special_values(value, [a], None, at_point, max_points=5).args) == 6


def test_shared_zeros_give_the_same_cases() -> None:
    # (a slowness: the nine entries of the exponential of [[0, 1, 1], [2, 1, 0],
    # [-1, 2, 1 - a]] have the same denominators, whose zeros were solved for each
    # entry); with the zeros shared the cases are the same as without
    from sympy_extras._special_values import shared_zeros, with_special_values
    a = Symbol('a')
    values = [(exp(a) - 1)/a, (exp(2*a) - 1)/(a*(a - 1)), exp(a)/(a - 1) - 1/(a - 1)]

    def compute(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return Integer(7)

    alone = [with_special_values(v, [a], None, compute) for v in values]
    with shared_zeros():
        shared = [with_special_values(v, [a], None, compute) for v in values]
    assert shared == alone
    assert all(isinstance(e, Piecewise) for e in alone)


def test_real_roots_of_irreducible_cubics_are_candidates() -> None:
    # the bug: the roots of a**3 - 3*a + 1 are complex radicals (casus irreducibilis), and none was a
    # candidate; they are 2*cos(2*pi/9), 2*cos(4*pi/9) and -2*cos(pi/9) (DLMF 1.11.iii), and the roots of
    # a**3 - 4*a + 1, whose angle is no rational multiple of pi, are CRootOf
    from sympy_extras._special_values import algebraic_value, replaced_at_point
    from sympy_extras.functions import cos
    from sympy_extras.polys.complexrootof import ComplexRootOf, rootof
    found = special_points((exp(a**3 - 3*a + 1) - 1)/(a**3 - 3*a + 1), [a])
    assert sorted(found, key=lambda point: str(point[a])) == [{a: -2*cos(pi/9)}, {a: 2*cos(2*pi/9)},
                                                             {a: 2*cos(4*pi/9)}]
    found = special_points(1/(a**3 - 4*a + 1), [a])
    assert found == [{a: rootof(a**3 - 4*a + 1, i)} for i in range(3)]
    assert all(isinstance(point[a], ComplexRootOf) and algebraic_value(point[a]) for point in found)
    # the polynomials which vanish there are 0 once substituted, and the value undefined
    root = 2*cos(2*pi/9)
    assert replaced_at_point(x*(a**3 - 3*a + 1) + a**4, {a: root}) == replaced_at_point(3*a**2 - a, {a: root})
    assert replaced_at_point(exp((a**3 - 3*a + 1)*x), {a: root}) == 1
    assert undefined_at((exp(a**3 - 4*a + 1) - 1)/(a**3 - 4*a + 1), found[0])
    assert condition_point(Eq(a, found[0][a])) == {a: found[0][a]}
    # the cases need callers which substitute them so: those of the other callers have none
    value = (exp(a**3 - 3*a + 1) - 1)/(a**3 - 3*a + 1)
    assert with_special_values(value, [a], None, lambda point, assumptions: Integer(1)) == value
    cases = with_special_values(value, [a], None, lambda point, assumptions: Integer(1), algebraic_points=True)
    assert len(equality_points(cases, [a])) == 3


def test_branches_at_the_points_of_the_cases_are_pruned() -> None:
    # a CRootOf point and its cosine form are one point: the branch at the CRootOf after the case at the
    # cosine is dropped, and a condition which only excludes the points becomes True (the branches after
    # it unreachable)
    from sympy_extras._special_values import _pruned_branches
    from sympy_extras.core.logic import or_
    from sympy_extras.core.relational import Gt, Lt
    from sympy_extras.functions import cos
    from sympy_extras.integrals.integral import Integral
    from sympy_extras.polys.complexrootof import rootof
    r = Symbol('r', real=True)
    roots = [rootof(r**3 - 3*r + 1, i) for i in range(3)]
    cases = [(Integer(1), or_(Eq(r, -2*cos(pi/9)), Eq(r, 2*cos(2*pi/9)), Eq(r, 2*cos(4*pi/9))), 1)]
    off = (Lt(r, roots[0]) | (Gt(r, roots[0]) & Lt(r, roots[1])) | (Gt(r, roots[1]) & Lt(r, roots[2]))
           | Gt(r, roots[2]))
    unevaluated = Integral(exp(r*x), x)
    branches = [(1/r, off), (unevaluated, Eq(r, roots[0])), (unevaluated, true)]
    assert _pruned_branches(branches, cases) == [(1/r, true)]
    # a condition which also excludes another number is kept, the branch at a root dropped
    other = (Lt(r, roots[0]) | Gt(r, roots[0])) & (Lt(r, 5) | Gt(r, 5))
    assert _pruned_branches([(unevaluated, Eq(r, roots[1])), (1/r, other)], cases) == [(1/r, other)]


def test_zeros_where_the_coefficient_of_the_solved_parameter_vanishes() -> None:
    # the bug: the zeros of b**2 - 4*a*c were a = b**2/(4*c) only, without
    # the line b = c = 0, which the solution for a misses
    points = special_points(1/(b**2 - 4*a*c), [a, b, c])
    assert {b: Integer(0), c: Integer(0)} in points
    assert {a: b**2/(4*c)} in points


def test_the_base_of_a_root_is_factored() -> None:
    # the bug: sqrt(b**2 - 4*k**2), a part whose zeros are candidates (the
    # Wronskian of a general solution), gave no zeros: its base was not
    # factored into b - 2*k, b + 2*k
    value = with_special_values(b + k, [b, k], None, _two, degenerate=lambda e: [sqrt(b**2 - 4*k**2)])
    assert isinstance(value, Piecewise)
    assert value.args[0].cond == Eq(b, -2*k) | Eq(b, 2*k)


def test_a_solved_parameter_whose_denominator_may_vanish_is_real() -> None:
    # the bug: a = (1 - 2*k)/(k - 1), the zero of a*k - a + 2*k - 1, was
    # not known real (k - 1 may vanish) and was dropped
    assert {a: (1 - 2*k)/(k - 1)} in special_points(1/(k*(a*k - a + 2*k - 1)), [a, k])
    # and the denominator vanishes there once cancelled, not expanded
    assert undefined_at(x/(a*k - a + 2*k - 1), {a: (1 - 2*k)/(k - 1)})


def test_a_quadratic_whose_discriminant_is_a_square_splits() -> None:
    # the bug: b**2 - 12*k**2, irreducible over the rationals, gave no
    # zeros; they are b = 2*sqrt(3)*k and b = -2*sqrt(3)*k
    points = special_points(1/(b**2 - 12*k**2), [b, k])
    assert {b: 2*sqrt(3)*k} in points and {b: -2*sqrt(3)*k} in points
    # a**2 + b**2 - 1 still gives none: no square discriminant
    assert special_points(1/(a**2 + b**2 - 1), [a, b]) == []


def test_cases_with_one_value_are_joined_as_points() -> None:
    def at(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return piecewise((x, Eq(k, Rational(-1, 2)) | Eq(k, Rational(1, 2))), (x**2, true))
    value = with_special_values(1/(4*b + 4*k**2 + 3), [b, k], None, at)
    # the bug: the two points b = -1, k = -1/2 and b = -1, k = 1/2 with one
    # value were joined by piecewise in conjunctive form, Eq(b, -1) &
    # (Eq(b, -1) | Eq(k, -1/2)) & ..., which is no disjunction of points
    assert isinstance(value, Piecewise)
    first = value.args[0].cond
    assert first == (Eq(b, -1) & Eq(k, Rational(-1, 2))) | (Eq(b, -1) & Eq(k, Rational(1, 2)))


def test_undefined_at_an_irrational_point() -> None:
    n = Symbol('n')
    # the bug: (-1/2 + sqrt(21)/2)**2 + sqrt(21)/2 - 11/2 is zero but not
    # until expanded, and the denominators were expanded at symbolic
    # values only: the resonance n = -1/2 + sqrt(21)/2 of an Euler equation
    # had no case
    assert undefined_at(x**2/(n**2 + n - 5), {n: -Rational(1, 2) + sqrt(21)/2})
    assert not undefined_at(x**2/(n**2 + n - 4), {n: -Rational(1, 2) + sqrt(21)/2})


def test_a_point_inside_the_region_of_a_condition_on_another_parameter() -> None:
    # (exp(a*b) - 1)/a for b > 0 and a > -1 is undefined at a = 0 whatever b:
    # the condition left there, b > 0, is that of the neighbours of the
    # point, which is no boundary of the region, and gets its case (it was
    # left to the fallback, and the problem at the point, unevaluated for
    # some b, was dropped)
    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return piecewise((Integer(1), b > 0), (Integral(x, x, Integer(0), b), true))

    from sympy_extras.integrals.integral import Integral
    generic = (exp(a * b) - 1) / a
    value = piecewise((generic, (b > 0) & (a > -1)), (Integral(x, x, a, b), true))
    found = with_special_values(value, [a, b], None, at_point)
    assert _value_at(found, {a: Integer(0), b: Integer(2)}) == 1, found
    # a point on the boundary of the region is left to the fallback: a = -1
    # of the same value for a > -1 has no case
    boundary = piecewise((exp(b) / (a + 1), (b > 0) & (a > -1)), (Integral(x, x, a, b), true))
    assert with_special_values(boundary, [a, b], None, at_point) == boundary


def test_a_condition_on_an_integer_parameter_keeps_the_joint_points() -> None:
    # the sum of (-1)**k*binomial(m, k)/binomial(a + k, k) from 2 to m + 1 is
    # m*(m - 1)/((a + 1)*(a + m)) for m >= 0, undefined at a = -1; the point
    # a = -1 is no case of its own inside m >= 0 (the sum there is 0 at m = 0
    # alone): it stays to the joint points (a case a = -1 with the
    # unevaluated sum took the place of the value 0 at a = -1, m = 0)
    from sympy_extras._special_values import _inside_region
    m = Symbol('m', integer=True)
    condition = m >= 0
    assert not _inside_region(condition, condition, {a: Integer(-1)})
    assert _inside_region(b > 0, b > 0, {a: Integer(-1)})


def test_real_roots_of_a_reducible_polynomial_with_a_casus_irreducibilis_factor() -> None:
    # the bug: the zeros of (a - 2)*(a**3 - 3*a + 1), not factored, were the point a = 2 alone: the
    # fallback to the cosines of the casus irreducibilis ran only when no root was a small radical
    from sympy_extras._special_values import _Deadline, _factor_zeros
    from sympy_extras.core.function import expand
    from sympy_extras.functions import cos
    found = _factor_zeros(expand((a - 2)*(a**3 - 3*a + 1)), [a], _Deadline(None))
    assert sorted(str(point[a]) for point in found) == sorted(
        str(v) for v in [Integer(2), -2*cos(pi/9), 2*cos(2*pi/9), 2*cos(4*pi/9)])


def test_zeros_written_as_the_integers_inside_a_window() -> None:
    # the bug: since the solvers round the zeros of sin(pi*a) are Integers itself, not a union of two
    # images of the integers; the window -1 <= a <= 1 then had no candidates, and the value
    # pi*(2**a - 1)/sin(pi*a) of the integral of x**a/((x + 1)*(x + 2)) over (0, oo) was nan at a = 0
    from sympy_extras._special_values import _solutions_inside
    from sympy_extras.sets.fancysets import Integers, image_set
    from sympy_extras.sets.sets import Union
    assert _solutions_inside(Integers, (-1.0, 1.0)) == [Integer(-1), Integer(0), Integer(1)]
    assert _solutions_inside(Integers, (0.5, 0.75)) == []
    j = Dummy('j')
    odd = image_set(j, 2*j + 1, Integers)
    assert _solutions_inside(Union(odd, Integers), (-1.0, 1.0)) == [Integer(-1), Integer(0), Integer(1)]


def test_windows_of_a_complex_parameter_read_in_its_real_part() -> None:
    # the bug (known bugs, batch 39): the condition Max(0, re(a)) < Min(1, re(a) + 1) of the integral of
    # x**a/((x + 1)*(x + 2)) over (0, oo) for a complex a had no window (the relations were read linear in a
    # only), and the value pi*(2**a - 1)/sin(pi*a) got no case a = 0, where it is nan and the integral log(2)
    from sympy_extras._special_values import _windows
    from sympy_extras.core import oo
    from sympy_extras.core.relational import lt
    from sympy_extras.functions import re
    from sympy_extras.functions.elementary.miscellaneous import max_, min_
    from sympy_extras.functions.elementary.piecewise import ExprCondPair
    from sympy_extras.integrals.integral import Integral
    condition = lt(max_(0, re(a)), min_(1, re(a) + 1))
    assert _windows([condition], [a]) == {a: (-1.0, 1.0)}
    generic = pi*(2**a - 1)/sin(pi*a)
    value = piecewise((generic, condition), (Integral(x**a/((x + 1)*(x + 2)), x, 0, oo), true))
    found = with_special_values(value, [a], None, lambda point, assumptions: log(2) if point[a] == 0 else None)
    assert isinstance(found, Piecewise)
    first = found.args[0]
    assert isinstance(first, ExprCondPair) and first.expr == log(2) and first.cond == Eq(a, 0)
