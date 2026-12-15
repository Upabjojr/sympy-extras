"""Tests of the statements on the unknown whose bound is a function of
the parameter which is not a polynomial: ``solve(x**2 - 1, x, x >
log(r))`` came under ``Eq(-arg(r), 0) & (re(1 - log(r)) > 0)``, ``x >
exp(r)`` under ``1 - exp(r) > 0`` and ``x < Abs(r)`` under ``1 - Abs(r)
< 0``, where the bound ``x > r`` gives the intervals of the parameter
(``r < 1``); an inequality under such a statement was left unsolved
(``ConditionSet(x, x < log(r), Interval.open(-2, 2))``). The conditions
are the intervals of the parameter now: ``(r > 0) & (r < E)``, ``r <
0``, ``r > 1`` and ``r < -1``.

The oracle is independent of the solver: the bound is a Python function
of a ``Fraction`` (``None`` where it is not a real number, where no
unknown satisfies the statement), the roots are known numbers, and at
each value of the parameter the set which the substitution gives is
compared with the roots which the statement keeps. The values of the
parameter are on both sides of every value at which the answer changes
and on the rational ones among them (where the bound meets a root)."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, Optional

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import E, Eq, I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_
from sympy_extras.functions import Abs, Arg, Im, Log, Re, atan, exp, log
from sympy_extras.sets import Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import EmptySetClass, FiniteSet, Set, finite_set, union
from sympy_extras.solvers.solvers import sign_statement
from sympy_extras.solvers.tests._grid import members

x, a = Symbol('x'), Symbol('a')
r, s = Symbol('r', real=True), Symbol('s', real=True)

#: the values of the parameter: on both sides of 0, 1, -1, 2, 4, exp(1), exp(-1), exp(2), tan(1), and on
#: the rational ones
_VALUES = sorted(set(
    [Fraction(k, 4) for k in range(-20, 41)] + [Fraction(k, 100) for k in (-1, 1, 36, 37, 99, 101, 271, 272, 738, 739)]
    + [Fraction(155, 100), Fraction(156, 100), Fraction(-12), Fraction(12), Fraction(1, 1000)]))

_Bound = Callable[[Fraction], Optional[float]]
_Holds = Callable[[float, float], bool]

_OPERATORS: dict[str, _Holds] = {
    '>': lambda p, q: p > q, '>=': lambda p, q: p >= q, '<': lambda p, q: p < q, '<=': lambda p, q: p <= q}


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def _relation(op: str, bound: Expr) -> Boolean:
    return {'>': x > bound, '>=': x >= bound, '<': x < bound, '<=': x <= bound}[op]


def _plain(found: Set) -> bool:
    """Whether the conditions are statements on the parameters with no
    real or imaginary part and no argument in them."""
    return not (found.has(Re) or found.has(Im) or found.has(Arg)) \
        and not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in found.atoms(ConditionSet))


def _elements(at_value: Set) -> list[float]:
    assert isinstance(at_value, (FiniteSet, EmptySetClass)), at_value
    return sorted(float(as_expr(e)) for e in at_value.args) if isinstance(at_value, FiniteSet) else []


def _check_roots(found: Set, parameter: Symbol, roots: list[int], op: str, bound: _Bound) -> None:
    """The set at each value of the parameter is the set of the roots
    which the statement ``x op bound`` keeps (none where the bound is
    not a real number). The roots are integers and the bounds are met
    exactly at the rational values where they are integers."""
    for value in _VALUES:
        at_value = found.subs(parameter, _rational(value))
        assert isinstance(at_value, Set), (found, value)
        limit = bound(value)
        expected = [] if limit is None else [float(root) for root in roots if _OPERATORS[op](float(root), limit)]
        if limit is not None:
            # (no value of the grid within a rounding error of a root, but on it)
            assert all(limit == root or abs(limit - root) > 1e-9 for root in roots), (value, limit)
        assert _elements(at_value) == expected, (found, value, at_value, expected)


def _log(value: Fraction) -> Optional[float]:
    if value <= 0:
        return None
    return 0.0 if value == 1 else math.log(value)


def _sqrt(value: Fraction) -> Optional[float]:
    if value < 0:
        return None
    root = math.isqrt(value.numerator*value.denominator)
    if root*root == value.numerator*value.denominator:
        return root/value.denominator
    return math.sqrt(value)


_BOUNDS: list[tuple[str, Callable[[Symbol], Expr], _Bound]] = [
    ('log(r)', lambda p: log(p), _log),
    ('2*log(r) - 1', lambda p: 2*log(p) - 1, lambda v: None if v <= 0 else 2*math.log(v) - 1),
    ('-log(r)', lambda p: -log(p), lambda v: None if v <= 0 else (0.0 if v == 1 else -math.log(v))),
    ('exp(r)', lambda p: exp(p), lambda v: 1.0 if v == 0 else math.exp(v)),
    ('exp(r) - 2', lambda p: exp(p) - 2, lambda v: -1.0 if v == 0 else math.exp(v) - 2),
    ('sqrt(r)', lambda p: sqrt(p), _sqrt),
    ('Abs(r)', lambda p: Abs(p), lambda v: float(abs(v))),
    ('Abs(r) - 2', lambda p: Abs(p) - 2, lambda v: float(abs(v) - 2)),
    ('atan(r)', lambda p: atan(p), lambda v: 0.0 if v == 0 else math.atan(v)),
    ('1/r', lambda p: 1/p, lambda v: None if v == 0 else float(1/v)),
]


def test_the_bound_of_a_statement_is_a_function_of_the_parameter() -> None:
    # the conditions were written on arg(r), re(1 - log(r)), im(atan(r)), or left as 1 - exp(r) > 0
    # and 1 - Abs(r) < 0, which are not the intervals of the parameter
    roots = [-1, 0, 1]
    for name, build, bound in _BOUNDS:
        for op in ('>', '>=', '<', '<='):
            for domain in (None, Reals):
                found = solve(x**3 - x, x, _relation(op, build(r)), domain=domain)
                assert _plain(found), (name, op, found)
                _check_roots(found, r, roots, op, bound)


def test_the_conditions_are_the_intervals_of_the_parameter() -> None:
    # was Union(ConditionSet(x, Eq(-arg(r), 0) & (re(1 - log(r)) > 0), {1}),
    #           ConditionSet(x, Eq(-arg(r), 0) & (re(-log(r) - 1) > 0), {-1}))
    assert solve(x**2 - 1, x, x > log(r)) == union(
        condition_set(x, and_(r > 0, r < E), finite_set(1)), condition_set(x, and_(r > 0, r < exp(-1)), finite_set(-1)))
    # was ConditionSet(x, 1 - exp(r) > 0, {1})
    assert solve(x**2 - 1, x, x > exp(r)) == condition_set(x, r < 0, finite_set(1))
    # was Union(ConditionSet(x, 1 - Abs(r) < 0, {1}), {-1}): each interval of the parameter is a case
    assert solve(x**2 - 1, x, x < Abs(r)) == union(
        condition_set(x, r > 1, finite_set(1)), condition_set(x, r < -1, finite_set(1)), finite_set(-1))
    assert solve(x**2 - 1, x, x > sqrt(r)) == condition_set(x, and_(r >= 0, r < 1), finite_set(1))


def test_a_bound_with_a_pole_has_no_solution_at_the_pole() -> None:
    # the statement x <= 1/r is r*(r*x - 1) <= 0 beside Ne(r, 0) with its denominator cleared, and the
    # inequation was not read: the roots came under (r >= 0) & (r <= 1) and r >= 0, at r = 0 too,
    # where no unknown is below 1/r
    found = solve(x**2 - 1, x, x <= 1/r)
    assert isinstance(found.subs(r, 0), EmptySetClass), found
    assert found.subs(r, 1) == finite_set(-1, 1) and found.subs(r, -1) == finite_set(-1)
    assert found.subs(r, Rational(1, 2)) == finite_set(-1, 1) and found.subs(r, 2) == finite_set(-1)


def test_a_real_solution_is_a_real_number_where_the_bound_is_not_one() -> None:
    # sqrt(s) > log(r) holds at s = -pi**2, r = -1/2 by the difference of the two sides (both have the
    # imaginary part pi), and the solution I*pi was given over the reals
    found = solve(x**2 - s, x, x > log(r), domain=Reals)
    four = Integer(4)
    assert isinstance(found.subs({s: -pi**2, r: -Rational(1, 2)}), EmptySetClass), found
    assert found.subs({s: four, r: Integer(1)}) == finite_set(2)
    assert found.subs({s: four, r: Rational(1, 100)}) == finite_set(-2, 2)
    assert isinstance(found.subs({s: four, r: Integer(100)}), EmptySetClass)
    assert isinstance(found.subs({s: four, r: Integer(-1)}), EmptySetClass)


def test_two_parameters_one_in_the_bound() -> None:
    # solve(x**2 - a, x, x > sqrt(r)): the root sqrt(s) where it is a real number above a real sqrt(r)
    for domain in (None, Reals):
        found = solve(x**2 - s, x, x > sqrt(r), domain=domain)
        for first in (Fraction(-4), Fraction(-1), Fraction(0), Fraction(1), Fraction(9, 4), Fraction(4), Fraction(9)):
            for second in (Fraction(-4), Fraction(-1), Fraction(0), Fraction(1), Fraction(9, 4), Fraction(4), Fraction(9)):
                at_value = found.subs({s: _rational(first), r: _rational(second)})
                assert isinstance(at_value, Set), (found, first, second)
                expected = [math.sqrt(first)] if first >= 0 and second >= 0 and first > second else []
                assert _elements(at_value) == expected, (found, first, second, at_value)
    # solve(x - a, x, x < exp(r)): a, where it is a real number below exp(r)
    found = solve(x - s, x, x < exp(r))
    for first in (Fraction(-3), Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3), Fraction(8)):
        for second in (Fraction(-2), Fraction(0), Fraction(1), Fraction(2)):
            at_value = found.subs({s: _rational(first), r: _rational(second)})
            assert isinstance(at_value, Set), (found, first, second)
            below = first < 1 if second == 0 else float(first) < math.exp(second)
            assert _elements(at_value) == ([float(first)] if below else []), (found, first, second, at_value)
    # a parameter which is not known to be real: the solution under the statement that it is real
    found = solve(x - a, x, x < exp(r))
    one = Integer(1)
    assert found.subs({a: Integer(2), r: one}) == finite_set(2)
    assert isinstance(found.subs({a: Integer(3), r: one}), EmptySetClass)
    assert isinstance(found.subs({a: 2 + I, r: one}), EmptySetClass)


def test_an_inequality_under_a_statement_with_a_function_for_bound() -> None:
    # was ConditionSet(x, x < log(r), Interval.open(-2, 2)): the bound is not a real number for every r
    points = sorted(set([Fraction(k, 4) for k in range(-12, 13)] + [Fraction(k, 10) for k in (-21, -19, 19, 21)]))
    cases: list[tuple[str, Callable[[Symbol], Expr], _Bound]] = [
        ('<', lambda p: log(p), _log), ('>=', lambda p: log(p), _log), ('>', lambda p: sqrt(p), _sqrt),
        ('<=', lambda p: 1/p, lambda v: None if v == 0 else float(1/v)),
        ('<', lambda p: exp(p), lambda v: 1.0 if v == 0 else math.exp(v))]
    for op, build, bound in cases:
        found = solve(x**2 < 4, x, _relation(op, build(r)), domain=Reals)
        assert _plain(found), (op, found)
        for value in _VALUES:
            at_value = found.subs(r, _rational(value))
            assert isinstance(at_value, Set), (found, value)
            limit = bound(value)
            for point, inside in zip(points, members(at_value, points)):
                expected = limit is not None and -2 < point < 2 and _OPERATORS[op](float(point), limit)
                if limit is not None:
                    assert limit == point or abs(limit - float(point)) > 1e-9, (value, point)
                assert inside == expected, (found, value, at_value, point)


def test_the_sign_of_a_sum_with_a_logarithm() -> None:
    # 1 - log(r) > 0 was Eq(-arg(r), 0) & (re(1 - log(r)) > 0); written on r, no value of the parameter
    # makes an error of the core (1 - log(-1) > 0 is one)
    cases: list[tuple[Expr, Callable[[float], float]]] = [
        (1 - log(r), lambda v: 1 - math.log(v)), (log(r), math.log), (-2*log(r) - 3, lambda v: -2*math.log(v) - 3),
        (log(r)/2 + sqrt(2), lambda v: math.log(v)/2 + math.sqrt(2))]
    for e, value_at in cases:
        assert sign_statement(e, 'real') == (r > 0)
        for op in ('>', '>=', '<', '<='):
            statement = sign_statement(e, op)
            assert not (statement.has(Re) or statement.has(Im) or statement.has(Arg) or statement.has(Log)), statement
            for value in _VALUES:
                truth = statement.subs(r, _rational(value))
                assert isinstance(truth, (BooleanTrue, BooleanFalse)), (statement, value)
                expected = value > 0 and _OPERATORS[op](0.0 if e == log(r) and value == 1 else value_at(float(value)), 0.0)
                assert isinstance(truth, BooleanTrue) == expected, (e, op, value)
    # the logarithm of an expression: where it is positive
    assert sign_statement(log(r**2 - 4), 'real') == (r**2 - 4 > 0)
    # not for a logarithm beside another term which is not known to be real (their imaginary parts
    # may cancel)
    assert sign_statement(log(r) - sqrt(s), '>').has(Im)


def test_a_candidate_beside_a_statement_which_is_not_linear_is_a_real_number() -> None:
    # solve(x**2 + r, x, x**2 < 4, domain=Reals) was ConditionSet(x, r > -4, {-sqrt(-r), sqrt(-r)}): the
    # statement at the candidate, -r < 4, holds at a positive r too, where sqrt(-r) is no real number
    for op, holds in (('<', lambda square: square < 4), ('>=', lambda square: square >= 4)):
        statement = x**2 < 4 if op == '<' else x**2 >= 4
        for domain in (None, Reals):
            found = solve(x**2 + r, x, statement, domain=domain)
            assert _plain(found), found
            for value in _VALUES:
                at_value = found.subs(r, _rational(value))
                assert isinstance(at_value, Set), (found, value)
                expected: list[float] = []
                if value <= 0 and holds(-value):
                    root = _sqrt(-value)
                    assert root is not None
                    expected = sorted({-root, root})
                assert _elements(at_value) == expected, (found, value, at_value)
    # (I*r is a real number at r = 0 only: it came under (r > 0) | (r < -1))
    assert isinstance(solve(x - I*r, x, x**2 < r, domain=Reals), EmptySetClass)
    assert solve(x - I*r, x, x**2 <= r, domain=Reals) == condition_set(x, Eq(r, 0), finite_set(0))
    # a bound which is linear in the unknown says it, as before
    assert solve(x**2 - r, x, x > 1, domain=Reals) == condition_set(x, r > 1, finite_set(sqrt(r)))


def test_an_equation_beside_an_inequality_with_a_parameter() -> None:
    # solve(Eq(x**2, 4) & (x + a < 0), x, domain=Reals) was {-2, 2} for every a: the end -a of the region,
    # not known to be finite for a parameter which is not known to be real, was read as an infinite one;
    # with a real parameter it was left as Intersection({-2, 2}, Interval.open(-oo, -r))
    roots = [-2, 2]
    for parameter in (a, r):
        for domain in (None, Reals):
            found = solve(and_(Eq(x**2, 4), x + parameter < 0), x, domain=domain)
            for value in _VALUES:
                at_value = found.subs(parameter, _rational(value))
                assert isinstance(at_value, Set), (found, value)
                assert _elements(at_value) == [float(root) for root in roots if root + value < 0], (found, value)
    found = solve(and_(Eq(x**2, r), x > 1), x, domain=Reals)
    assert found == condition_set(x, r > 1, finite_set(sqrt(r)))
    # (the membership itself: an end which is a symbol decides nothing)
    from sympy_extras.assumptions.solve import _membership_truth
    from sympy_extras.sets.sets import interval
    assert _membership_truth(Integer(2), interval(-oo, -a, True, True)) is None
    assert _membership_truth(Integer(2), interval(-oo, 3, True, True)) is True


def test_two_real_parameters_and_a_bound_which_is_not_polynomial() -> None:
    # solve(x**2 - s, x, x > log(r)) had {sqrt(s)} under (s >= 0) & Eq(im(sqrt(s) - log(r)), 0) &
    # (re(sqrt(s) - log(r)) > 0): the candidate and the bound are real numbers under (s >= 0) & (r > 0),
    # and the relation is one between them there
    squares = [Fraction(0), Fraction(1), Fraction(9, 4), Fraction(-1)]
    for name, build, bound in _BOUNDS:
        for op, domain in (('>', None), ('<=', Reals)):
            found = solve(x**2 - s, x, _relation(op, build(r)), domain=domain)
            assert _plain(found), (name, op, found)
            for square in squares:
                root = _sqrt(square)
                roots = [] if root is None else sorted({-root, root})
                for value in _VALUES[::4]:
                    at_values = found.subs({s: _rational(square), r: _rational(value)})
                    assert isinstance(at_values, Set), (found, square, value)
                    limit = bound(value)
                    expected = [] if limit is None else [t for t in roots if _OPERATORS[op](t, limit)]
                    if limit is not None:
                        assert all(limit == t or abs(limit - t) > 1e-9 for t in roots), (square, value, limit)
                    assert _elements(at_values) == expected, (name, op, found, square, value, at_values)
    # a real cube root on its half-line beside the logarithm
    # (was (s <= 0) & Eq(im(-(-s)**(1/3) - log(r)), 0) & (re(-(-s)**(1/3) - log(r)) > 0))
    assert _plain(solve(x**3 - s, x, x > log(r), domain=Reals))


def test_a_parameter_which_the_candidate_makes_real_beside_a_root_in_the_bound() -> None:
    # solve(x**2 - a, x, x > sqrt(r)) had {sqrt(a)} under Eq(im(a), 0) & (re(a) >= 0) & Eq(im(sqrt(a) -
    # sqrt(r)), 0) & (re(sqrt(a) - sqrt(r)) > 0), and {-sqrt(a)} under such a condition, which holds nowhere
    found = solve(x**2 - a, x, x > sqrt(r))
    assert found == condition_set(x, and_(r >= 0, Eq(Im(a), 0), Re(a) >= 0, Re(a) - r > 0), finite_set(sqrt(a)))
    for value, bound, expected in ((Integer(4), 1, [2.0]), (Integer(4), 4, []), (Integer(4), -1, []), (Integer(-4), 1, []),
                                   (I, 1, []), (1 + I, 0, []), (Rational(9, 4), 0, [1.5]), (Integer(0), 0, [])):
        at_values = found.subs({a: value, r: Integer(bound)})
        assert isinstance(at_values, Set), (value, bound)
        assert _elements(at_values) == expected, (value, bound)


def test_a_condition_which_is_open_in_a_parameter_is_not_asked() -> None:
    # solve(x - a, x, x < exp(r), domain=Reals) took 6 s (and solve(x**2 - a, x, x > exp(r), domain=Reals)
    # 11 s): the condition a - exp(r) < 0, which fails at some real a whatever r, was asked of the facts,
    # whose decomposition with the bounds of the exponential ran to its time limit and decided nothing
    from sympy_extras.assumptions.ask import _facts
    from sympy_extras.assumptions.solve import _open_in_a_parameter
    facts = _facts(x < exp(r), Reals, {x, a, r})
    assert _open_in_a_parameter(a - exp(r) < 0, facts, x)
    assert _open_in_a_parameter(and_(a >= 0, a - exp(2*r) > 0), facts, x)
    # (a condition without a function is asked, and so is one in which no parameter is free)
    assert not _open_in_a_parameter(a - r**2 < 0, facts, x)
    assert not _open_in_a_parameter(exp(r) - exp(a) < 0, facts, x)
    assert not _open_in_a_parameter(a - exp(r) < 0, _facts([x < exp(r), a > 0], Reals, {x, a, r}), x)
    assert solve(x - a, x, x < exp(r), domain=Reals) == condition_set(x, a - exp(r) < 0, finite_set(a))
    found = solve(x**2 - a, x, x > exp(r), domain=Reals)
    assert found == condition_set(x, and_(a >= 0, a - exp(2*r) > 0), finite_set(sqrt(a)))
    # a condition which holds for every value of the parameters is decided as before
    assert solve(x - exp(r), x, x > -s**2, domain=Reals) == finite_set(exp(r))
