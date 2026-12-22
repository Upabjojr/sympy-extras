"""The Rust port against the Python code for the conditions between numbers
which are not real (19870c03), the disjunctions of an inequality and an
equation (0b5cd794), the candidates beside a statement which is not linear
and the equations beside an inequality with a parameter (5de4c2ca), the
parameters which are not known to be real (096858ca), the monotone
polynomial inequalities (288cd250), and the solutions of every case, the
bounds which are not polynomials and the conditions open in a parameter
(ddccc030)."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Optional, Union

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic, NonRealComparison
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, false, or_, true
from sympy_extras.core.relational import Ge, Gt, Le, Lt, Ne, eq
from sympy_extras.functions import exp, im, log, re
from sympy_extras.sets import Complexes, Reals
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.sets import EmptySet, Set, finite_set, interval, union

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
r, s = Symbol('r', real=True), Symbol('s', real=True)
_THIRD = Rational(1, 3)

Item = Union[Expr, Boolean]


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


def _solve(items: list[Item], assumptions: list[Boolean], domain: Optional[Set], cases: bool = False) -> Set:
    """The answer of the Rust ``solve``."""
    found = rc.logic_call('assume_solve', [
        Tuple(*items), Tuple(x), Tuple(*assumptions), domain if domain is not None else Symbol('NONE'),
        true if cases else false])
    assert isinstance(found, Set)
    return found


# -- a condition between numbers which are not real (19870c03)

def test_a_false_member_decides_a_conjunction() -> None:
    for guarded in (and_(a >= 0, b < -sqrt(a)), and_(b < -sqrt(a), a >= 0),
                    and_(a >= 0, b < sqrt(a), b >= -sqrt(a))):
        assert rc.subs(guarded, a, Integer(-1)) == false
        assert rc.subs(guarded, {a: Integer(-1), b: Integer(0)}) == false
        assert rc.logic_call('xreplace_evaluated', [guarded, Tuple(Tuple(a, Integer(-1)))]) == false
    assert rc.subs(or_(a < 0, b < -sqrt(a)), a, Integer(-1)) == true
    assert rc.subs(and_(a >= 0, b < -sqrt(a)), {a: Integer(4), b: Integer(-3)}) == true


def test_the_error_of_a_relation_which_nothing_decides() -> None:
    for undecided in (b < -sqrt(a), and_(b > 0, b < -sqrt(a)), or_(b > 0, b < -sqrt(a))):
        with pytest.raises(NonRealComparison) as raised:
            rc.subs(undecided, a, Integer(-1))
        with pytest.raises(NonRealComparison) as expected:
            undecided.subs(a, -1)
        assert str(raised.value) == str(expected.value)


def test_a_set_whose_condition_compares_numbers_which_are_not_real() -> None:
    found = condition_set(x, b < -sqrt(a), finite_set(-sqrt(a), sqrt(a)))
    assert rc.subs(found, a, Integer(-1)) == EmptySet
    assert rc.subs(found, {a: Integer(-1), b: Integer(0)}) == EmptySet
    assert rc.logic_call('xreplace_evaluated', [found, Tuple(Tuple(a, Integer(-1)))]) == EmptySet
    assert rc.subs(condition_set(x, b < -sqrt(a), Reals), {a: Integer(4), b: Integer(-3)}) == Reals
    # (and does not contain one: 0b5cd794)
    above = condition_set(x, x > 1, Complexes)
    assert rc.logic_call('contains', [I, above]) == false
    assert rc.logic_call('contains', [Integer(2), above]) == true


# -- the answers of solve

_BOUNDS: list[Expr] = [log(r), 2*log(r) - 1, exp(r), sqrt(r), 1/r]

Case = tuple[list[Item], list[Boolean], Optional[Set], bool]


def _cases() -> list[Case]:
    cases: list[Case] = [
        # 19870c03
        ([x**2 - a], [x > b], Reals, True), ([x**2 > a], [x < b], Reals, True),
        # 0b5cd794
        ([or_(x > 1, eq(x, I))], [], None, False), ([or_(x > 1, eq(x, 0))], [], None, False),
        ([or_(x > 1, eq(x**2 + 1, 0))], [], None, False), ([or_(x**2 > 1, eq(x, 0), eq(x, 5))], [], None, False),
        ([and_(or_(x > 1, eq(x**2 + 1, 0)), Ne(x, I))], [], None, False),
        ([and_(or_(x > 1, eq(x**2 + 1, 0)), or_(eq(x**2, 4), eq(x, -I)))], [], None, False),
        ([or_(x > 1, eq(x, I)), Ne(x, 2)], [], None, False),
        ([or_(x**2 < 4, and_(eq(x**4, 16), Ne(x, 2*I)))], [], None, False),
        ([and_(x > 1, Ne(x, I))], [], Reals, False), ([and_(x > 1, Ne(x - 4 - I, 0))], [], None, False),
        ([and_(x > 1, eq(x, I))], [], Reals, False), ([or_(x > 1, eq(x**2, -4))], [x < 5], None, False),
        ([or_(x > 1, eq(x**2, -4))], [], Reals, False), ([or_(x > 1, eq(x**2, -4))], [Ne(x, 2*I)], None, False),
        ([or_(x > a, eq(x**2, a))], [], None, False),
        # 5de4c2ca
        ([x**2 + r], [x**2 < 4], None, False), ([x**2 + r], [x**2 < 4], Reals, False),
        ([x**2 + r], [x**2 >= 4], Reals, False), ([x - I*r], [x**2 < r], Reals, False),
        ([x - I*r], [x**2 <= r], Reals, False), ([x**2 - r], [x > 1], Reals, False),
        ([and_(Eq(x**2, 4), x + a < 0)], [], None, False), ([and_(Eq(x**2, 4), x + a < 0)], [], Reals, False),
        ([and_(Eq(x**2, 4), x + r < 0)], [], None, False), ([and_(Eq(x**2, 4), x + r < 0)], [], Reals, False),
        ([and_(Eq(x**2, r), x > 1)], [], Reals, False),
        # 096858ca
        ([a*x < b], [], None, False), ([x**2 + a**2 < 0], [], None, False), ([a*x**2 - b >= 0], [], None, False),
        ([and_(eq(r, 1), x**2 < r + 3)], [], None, False), ([and_(eq(r, 0), x**2 < s)], [], Reals, False),
        ([and_(r > 0, x**2 < r)], [], Reals, False),
        # 288cd250
        ([x**3 - r > 0], [x < 2], None, False), ([x**3 - 8 > 0], [], None, False),
        # ddccc030
        ([a*x**2 + b*x], [], Reals, False), ([a*x**3 + b*x], [], Reals, False), ([(a - 1)*x**2 + b*x], [], Reals, False),
        ([a*x**2 - b*x**2 + x], [], Reals, False), ([a*x**2 + b*x], [x >= 0], Reals, False),
        ([a*x**2 + b*x], [x > 1], Reals, False), ([x**3 - s], [x > log(r)], Reals, False),
        ([x**2 - a], [x > sqrt(r)], None, False), ([x - a], [x < exp(r)], Reals, False),
        ([x**2 - a], [x > exp(r)], Reals, False), ([x - exp(r)], [x > -s**2], Reals, False),
    ]
    sides: list[Callable[[Symbol], Expr]] = [
        lambda p: x**3 - p, lambda p: x**3 + x - p, lambda p: x**5 - p, lambda p: p - 2*x**3 + 1,
        lambda p: -x**5 - x**3 - p, lambda p: x**3 - 3*x**2 + 3*x - p, lambda p: x**3 + p**2 - 4]
    for side in sides:
        for relation in (Lt, Le, Gt, Ge):
            cases.append(([relation(side(a), 0)], [], Reals, False))
        cases.append(([Gt(side(r), 0)], [], None, False))
        cases.append(([Le(side(a), 0)], [], None, False))
    for bound in _BOUNDS:
        cases.append(([x**2 - s], [Gt(x, bound)], None, False))
        cases.append(([x**2 - s], [Le(x, bound)], Reals, False))
    return cases


CASES: list[Case] = _cases()


@pytest.mark.parametrize('i', range(len(CASES)))
def test_solve(i: int) -> None:
    items, assumptions, domain, cases = CASES[i]
    got = outcome(lambda: _solve(items, assumptions, domain, cases))
    assert got != 'SKIP', CASES[i]
    assert got == outcome(lambda: solve(items, x, assumptions, domain, cases)), CASES[i]


# -- known answers (of the Python tests, whose oracles are independent of the solver)

_RAY = interval(1, oo, True, True)

KNOWN: list[tuple[list[Item], list[Boolean], Optional[Set], Set]] = [
    ([or_(x > 1, eq(x, I))], [], None, union(_RAY, finite_set(I))),
    ([and_(or_(x > 1, eq(x**2 + 1, 0)), or_(eq(x**2, 4), eq(x, -I)))], [], None, finite_set(2, -I)),
    ([and_(x > 1, Ne(x, I))], [], Reals, _RAY),
    ([x**2 + r], [x**2 < 4], Reals, condition_set(x, and_(r <= 0, r > -4), finite_set(-sqrt(-r), sqrt(-r)))),
    ([x - I*r], [x**2 < r], Reals, EmptySet),
    ([x - I*r], [x**2 <= r], Reals, condition_set(x, Eq(r, 0), finite_set(0))),
    ([and_(Eq(x**2, r), x > 1)], [], Reals, condition_set(x, r > 1, finite_set(sqrt(r)))),
    ([and_(eq(r, 1), x**2 < r + 3)], [], None, condition_set(x, eq(r, 1), interval(-2, 2, True, True))),
    ([x**3 - a > 0], [], Reals, union(condition_set(x, a >= 0, interval(a**_THIRD, oo, True, True)),
                                      condition_set(x, a < 0, interval(-(-a)**_THIRD, oo, True, True)))),
    ([a*x**2 + b*x], [], Reals, union(condition_set(x, and_(eq(a, 0), eq(b, 0)), Reals),
                                      condition_set(x, Ne(a, 0), finite_set(-b/a)), finite_set(0))),
    ([x**2 - a], [x > sqrt(r)], None,
     condition_set(x, and_(r >= 0, Eq(im(a), 0), re(a) >= 0, re(a) - r > 0), finite_set(sqrt(a)))),
    ([x - a], [x < exp(r)], Reals, condition_set(x, a - exp(r) < 0, finite_set(a))),
    ([x**2 - a], [x > exp(r)], Reals, condition_set(x, and_(a >= 0, a - exp(2*r) > 0), finite_set(sqrt(a)))),
]


@pytest.mark.parametrize('i', range(len(KNOWN)))
def test_known_answers(i: int) -> None:
    items, assumptions, domain, expected = KNOWN[i]
    assert _solve(items, assumptions, domain) == expected, KNOWN[i]


def test_a_polynomial_which_is_not_monotone_has_no_half_line() -> None:
    # (at points: a later commit of the Python code, 6fb8b85b, solves these two by cases)
    for item, point, outside in ((x**3 - 3*x - r > 0, -1, 1), (x**4 - r > 0, -2, 0)):
        found = rc.subs(_solve([item], [], Reals), r, Integer(0))
        assert rc.logic_call('contains', [Integer(point), found]) == true, found
        assert rc.logic_call('contains', [Integer(outside), found]) == false, found


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


def test_two_parameters_at_gaussian_values() -> None:
    # a*x < b with a = u + I*v, b = p + I*q: at x = q/v for v != 0 where u*q/v < p, at no x for v = 0
    # and q != 0 (the oracle is the definition on fractions)
    found = _solve([a*x < b], [], None)
    parts = [Fraction(k, 2) for k in (-3, -1, 0, 2)]
    for u in parts:
        for v in parts:
            for p in parts[1:]:
                for q in parts[1:]:
                    values: dict[Basic, Basic] = {a: _rational(u) + _rational(v)*I, b: _rational(p) + _rational(q)*I}
                    at_values = rc.subs(found, values)
                    if v != 0:
                        assert at_values == (finite_set(_rational(q/v)) if u*q/v < p else EmptySet), values
                    elif q != 0:
                        assert at_values == EmptySet, values


def test_the_cylindrical_cases_outside_their_cylinder() -> None:
    found = _solve([x**2 - a], [x > b], Reals, True)
    for u in (Integer(-4), Integer(-1), Rational(-1, 2)):
        for v in (Integer(-3), Integer(0), Integer(2)):
            assert rc.subs(found, {a: u, b: v}) == EmptySet
    found = _solve([x**2 > a], [x < b], Reals, True)
    assert rc.subs(found, {a: Integer(-1), b: Integer(2)}) == interval(-oo, 2, True, True)
