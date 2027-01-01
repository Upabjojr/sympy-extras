"""The Rust port against the Python code for the inequalities of a higher
degree with parameters and the unknowns which are integers, positive, ...
(6fb8b85b), the alternatives with a coefficient which vanishes (64388818),
the limit on the clauses of the assumptions (3d593bfc), the cubic equations
with two parameters (90a75dfb) and the inequalities of kernels and the
systems in sets of numbers (0de66edc, 5af4eae8)."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Optional, Union

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Rational, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, false, or_, true
from sympy_extras.core.relational import Ge, Gt, Le, Lt, Ne, eq
from sympy_extras.functions import cos, exp, log, sin, tan
from sympy_extras.sets import Integers, Naturals, Reals
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.sets import Contains, EmptySet, Set, finite_set, intersection, interval, union

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, a, b = Symbol('x'), Symbol('y'), Symbol('a'), Symbol('b')
r, s = Symbol('r', real=True), Symbol('s', real=True)
m, n = Symbol('m', integer=True), Symbol('n', integer=True)
p, q = Symbol('p', positive=True), Symbol('q', positive=True)
k, e = Symbol('k', integer=True, positive=True), Symbol('e', even=True)

Item = Union[Expr, Boolean]


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as error:
        return 'SKIP' if 'not ported' in str(error) else 'NotImplementedError'
    except Exception as error:
        return type(error).__name__


def _solve(items: list[Item], unknowns: list[Symbol], assumptions: list[Boolean], domain: Optional[Set],
           cases: bool = False) -> Set:
    """The answer of the Rust ``solve``."""
    found = rc.logic_call('assume_solve', [
        Tuple(*items), Tuple(*unknowns), Tuple(*assumptions), domain if domain is not None else Symbol('NONE'),
        true if cases else false])
    assert isinstance(found, Set)
    return found


Case = tuple[list[Item], list[Symbol], list[Boolean], Optional[Set], bool]


def _higher() -> list[Case]:
    """6fb8b85b: the binomials and the decomposition."""
    formulas: list[Item] = [
        x**4 - a > 0, x**4 - a >= 0, x**4 - a < 0, x**4 - a <= 0, a - 2*x**6 < 0, a*x**3 - 1 > 0, a*x**3 + 1 >= 0,
        a*x**4 - 1 < 0, a*x**4 + 1 <= 0, (a - 1)*x**3 + a <= 0, (a**2 - 1)*x**4 - a >= 0,
        x**3 - x - a > 0, x**3 - 3*x - a >= 0, x**4 - x**2 - a > 0, a*x**3 - x + 1 < 0, x*(x - 1)*(x - a) >= 0,
        and_(x**2 - a > 0, x < 1), or_(x**2 - a > 0, x < a), and_(x**2 - a >= 0, a*x < 1), and_(x**3 - a > 0, Ne(x, 1)),
        or_(x**2 < a, Eq(x, 2)), Ne(x**2, a)]
    cases: list[Case] = []
    for formula in formulas:
        cases.append(([formula], [x], [], Reals, False))
        cases.append(([formula], [x], [x <= a], Reals, False))
    more: list[Case] = [
        ([x**4 - a > 0], [x], [x < 1], Reals, False), ([x**3 - x - a > 0], [x], [a > 1], Reals, False),
        ([x**3 - x - r > 0], [x], [], None, False), ([x**3 + b <= 0], [x], [x**2 < 2 - a], Reals, False),
        ([x**3 - x - a], [x], [], Reals, False), ([x**3 - x - a], [x], [x > 1], Reals, False),
        ([x**3 - a**3], [x], [], Reals, False), ([(x**2 - a)*(x - 1)], [x], [], Reals, False)]
    return cases + more


def _numbers() -> list[Case]:
    """6fb8b85b, 64388818: the unknowns in sets of numbers, and the statements with a parameter."""
    formulas: list[Boolean] = [n**2 < r, r*n > 1, n**3 - r >= 0, Ne(n, r), n**3 - n > r, or_(n > r, Eq(n, 0))]
    cases: list[Case] = []
    for formula in formulas:
        of_x = formula._xreplace_evaluated({n: x})
        assert isinstance(of_x, Boolean)
        cases += [([formula], [n], [], None, False), ([formula], [n], [n <= r], None, False),
                  ([formula], [n], [], None, True), ([of_x], [x], [Contains(x, Integers)], None, False),
                  ([of_x], [x], [], Integers, False), ([of_x], [x], [], Naturals, False)]
    y_, z_ = Symbol('y', real=True), Symbol('z', real=True)
    more: list[Case] = [
        ([n**2 < 9], [n], [], None, False), ([and_(n > 0, n < 1)], [n], [], None, False),
        ([Eq(0*n, 0)], [n], [], None, False), ([n**2 + 1 > 0], [n], [], None, False),
        ([n**2 - 4], [n], [n > r], None, False), ([n**2 - r], [n], [n < r], None, False),
        ([r*n - s], [n], [], None, False), ([r*n - s], [n], [], None, True), ([r*n - 1], [n], [], None, False),
        ([n**3 - n - r], [n], [], None, False), ([x**3 - 2*a], [x], [], Integers, False),
        ([k**3 + 2*r*k**2 + r**2], [k], [], None, False), ([1 - 4*n**2], [n], [Ne(n, r), s*n >= 0], None, False),
        ([1 - 4*n**2], [n], [Ne(n, r), s*n >= 0], None, True), ([y_], [y_], [y_**2 <= 2*r], None, False),
        ([p - r], [p], [p <= r], None, False), ([x], [x], [x**2 < a], None, False),
        ([Eq(y_, 0), Eq(z_, 1)], [y_, z_], [y_**2 <= 2*r], None, False),
        ([Eq(0*p, 0)], [p], [], None, False), ([Eq(0*x, 0)], [x], [x > r], None, False),
        ([n > a], [n], [], None, False), ([sin(n) > 0], [n], [], None, False),
        # 64388818
        ([or_(eq(a*x, 0), eq(x + 2, 0))], [x], [], Reals, False), ([or_(eq(a*x, b), eq(x + 2, 0))], [x], [], Reals, False),
        ([or_(and_(eq(a*x, 0), x > 1), eq(x, b))], [x], [], Reals, False),
        ([or_(eq(a*x**2 + x, 0), eq(b*x, 1))], [x], [], Reals, False)]
    for flag in ('positive', 'negative', 'nonnegative', 'even', 'odd', 'rational', 'noninteger', 'prime'):
        u = Symbol('u', **{flag: True})
        more += [([u**2 < 9], [u], [], None, False), ([u > r], [u], [], None, False),
                 ([u**2 > r], [u], [], None, False), ([u**2 - u > 0], [u], [u <= r], None, False)]
    return cases + more


def _kernels() -> list[Case]:
    """0de66edc: the inequalities of an exponential, a root or a logarithm."""
    cases: list[Case] = []
    for f in (exp(x), sqrt(x), log(x), x**Rational(1, 3), exp(1 - 2*x), sqrt(2*x + 1)):
        for relation in (Gt, Ge, Lt, Le):
            cases.append(([relation(f, a)], [x], [], Reals, False))
    for f in (sqrt(x), log(x), exp(x), x):
        for g in (log(a), sqrt(a)):
            cases += [([Gt(f, g)], [x], [], Reals, False), ([Le(f, g)], [x], [], Reals, False)]
    formulas: list[Item] = [
        Ne(exp(x), a), exp(x**2) > a, exp(sqrt(x)) > a, sqrt(x**2 - 1) > a, exp(2*x) - exp(x) < a,
        exp(2*x) + exp(x) >= a, exp(x) > a**2 - 1, a*exp(x) > 1, sqrt(exp(x) - 1) > a, exp(sqrt(x)) > -1, exp(1/x) > -1,
        sqrt(x) > 1 + log(a), log(x) > 1/a, exp(x) <= sqrt(a - 1), sqrt(2*x + 1) < log(a), log(1 - x) >= sqrt(a),
        exp(x) > sqrt(a**2 - 1), sqrt(x) > -sqrt(a), and_(sqrt(x) > log(a), x < 4)]
    cases += [([formula], [x], [], Reals, False) for formula in formulas]
    more: list[Case] = [
        ([exp(x) > r], [x], [], None, False), ([exp(x) > a], [x], [a > 0], Reals, False),
        ([exp(x) > a], [x], [a < 0], Reals, False), ([sqrt(x) > a], [x], [a < 0], Reals, False),
        ([log(x) < log(a)], [x], [a > 0], Reals, False), ([log(x) < log(a)], [x], [a < 0], Reals, False),
        ([sqrt(x) > log(a)], [x], [a > 1], Reals, False)]
    # 3d21dea4: terms beside the unknown which are not always real, sine, cosine and tangent with a parameter
    beside: list[Boolean] = [
        sqrt(x) - log(a) > 0, sqrt(x) - log(a) >= 0, sqrt(x) - log(a) < 0, log(x) - log(a) <= 0, log(x) - sqrt(a) >= 0,
        exp(x) - sqrt(a) > 0, sqrt(x) + log(a) + sqrt(a) > 0, sqrt(x) > log(a) + sqrt(a), sqrt(x) <= log(a) + sqrt(a),
        log(x) > log(a) + sqrt(a), sqrt(x) > 1/sqrt(a) - a,
        sin(x) > sqrt(a), sin(x) >= sqrt(a), sin(x) < sqrt(a), sin(x) <= a, cos(x) > a, cos(1 - 2*x) >= log(a),
        tan(x) > a, sin(x) + log(a) < sqrt(a)]
    more += [([formula], [x], [], Reals, False) for formula in beside]
    return cases + more


def _systems() -> list[Case]:
    """5af4eae8, 0de66edc: the systems of inequalities in sets of numbers."""
    c = Symbol('c')
    u, other = Symbol('u', prime=True), Symbol('m')
    real: list[Boolean] = [Contains(c, Reals)]
    cases: list[Case] = [
        ([m**2 + n**2 < 5, m > n], [m, n], [], None, False), ([p + q < 2], [p, q], [], None, False),
        ([m > p], [m, p], [], None, False), ([Ne(m, n)], [m, n], [], None, False),
        ([k + e < 3, e > -3], [k, e], [], None, False), ([u + m < 5, m > 0], [u, m], [], None, False),
        ([x + y < 4, x > 0, y > 0], [x, y], [], Integers, False),
        ([x + y < 4, x > 0, y > 0], [x, y], [Contains(x, Integers)], Reals, False),
        ([x + y < 4], [x, y], [], Naturals, False),
        ([Eq(m**2 + n**2, 5)], [m, n], [], None, False), ([Eq(m*n, 3)], [m, n], [], None, False),
        ([Eq(p + q, 2)], [p, q], [], None, False), ([Eq(k + e, 3)], [k, e], [], None, False),
        ([m + n < other, m > 0, n > 0], [m, n], [], Reals, False),
        # 3d21dea4: one unknown bounded by functions of the other
        ([exp(m) < n], [m, n], [], None, False), ([exp(m) < n], [n, m], [], None, False),
        ([exp(m) < n, n < 3], [m, n], [], None, False), ([n >= 2**m, n + m <= 4], [m, n], [], None, False),
        ([exp(m) >= n, m**2 < 5], [m, n], [], None, False), ([Ne(exp(m), n), n > 0], [m, n], [], None, False),
        ([2*n > sin(m), n < 2], [m, n], [], None, False), ([exp(x) < y], [x, y], [], Reals, False),
        ([exp(x) < y], [x, y], [], Naturals, False), ([exp(m) < n, n < 0], [m, n], [], None, False),
        ([exp(m) < n, n < 10], [m, n], [], None, False), ([log(m) < n], [m, n], [], None, False),
        ([sqrt(m) <= n], [m, n], [], None, False), ([sqrt(2 - m) > n, m > -3], [m, n], [], None, False),
        ([(m + 3)*log(m) < n], [m, n], [], None, False), ([Ne(log(m), n)], [m, n], [], None, False),
        ([exp(m) + n < c, n > -3], [m, n], real, None, False),
        # 0093e2db: solved one after the other
        ([log(m)**2 < n], [m, n], [], None, False), ([exp(m*n) < 3], [m, n], [], None, False)]
    for where in (Integers, Reals):
        for statements in ([exp(x) + exp(y) < 30], [exp(x*y) < 3], [exp(x) - exp(y) > 2], [exp(x)*exp(y) > 5, x < 2, y < 2],
                           [exp(x**2) + exp(y) < 100]):
            cases.append((list(statements), [x, y], [], where, False))
    for by_cases in (False, True):
        cases += [
            ([p + q < c], [p, q], [c > -10], Reals, by_cases),
            ([m + n < c, m > 0, n > -2], [m, n], real, None, by_cases),
            ([m**2 <= c, Eq(n, 2*m)], [m, n], real, None, by_cases),
            ([x + y < c, x > 0, y > 0], [x, y], [Contains(c, Integers)], Reals, by_cases),
            ([Eq(m**2, c), Eq(n, m - 1)], [m, n], real, None, by_cases),
            ([Eq(p**2, c), Eq(q, 3 - p)], [p, q], real, None, by_cases)]
    return cases


CASES: list[Case] = _higher() + _numbers() + _kernels() + _systems()


@pytest.mark.parametrize('i', range(len(CASES)))
def test_solve(i: int) -> None:
    items, unknowns, assumptions, domain, cases = CASES[i]
    got = outcome(lambda: _solve(items, unknowns, assumptions, domain, cases))
    assert got != 'SKIP', CASES[i]
    unknown = unknowns[0] if len(unknowns) == 1 else unknowns
    # (no assumptions are None: an empty list is taken by Python for some, and the integer points of an ellipse are not
    # listed then)
    assert got == outcome(lambda: solve(items, unknown, assumptions or None, domain, cases)), CASES[i]


# -- known answers (of the Python tests, whose oracles are independent of the solver)

_QUARTER, _THIRD = Rational(1, 4), Rational(1, 3)

KNOWN: list[tuple[Item, Symbol, list[Boolean], Optional[Set], Set]] = [
    (x**4 - a <= 0, x, [], Reals, union(condition_set(x, Eq(a, 0), finite_set(0)),
                                        condition_set(x, a > 0, interval(-a**_QUARTER, a**_QUARTER)))),
    (a*x**3 - 1 > 0, x, [], Reals, union(condition_set(x, a > 0, interval((1/a)**_THIRD, oo, True, True)),
                                         condition_set(x, a < 0, interval(-oo, -(-1/a)**_THIRD, True, True)))),
    (x**3 - a**3, x, [], Reals, finite_set(a)),
    (n**2 < 9, n, [], None, finite_set(*[Integer(i) for i in range(-2, 3)])),
    (n > r, n, [], None, intersection(Integers, interval(r, oo, True, True))),
    (and_(n > 0, n < 1), n, [], None, EmptySet),
    (n**2 + 1 > 0, n, [], None, Integers),
    (r*n - 1, n, [], None, condition_set(n, Contains(1/r, Integers), finite_set(1/r))),
    (Eq(0*p, 0), p, [], None, interval(0, oo, True, True)),
    (Eq(0*x, 0), x, [x > r], None, interval(r, oo, True, True)),
    (exp(x) > a, x, [a < 0], Reals, Reals),
    (exp(x) > a, x, [], Reals, union(condition_set(x, a <= 0, Reals),
                                     condition_set(x, a > 0, interval(log(a), oo, True, True)))),
    (log(x) < log(a), x, [], Reals, condition_set(x, a > 0, interval(0, a, True, True))),
    (log(x) < log(a), x, [a < 0], Reals, EmptySet),
]


@pytest.mark.parametrize('i', range(len(KNOWN)))
def test_known_answers(i: int) -> None:
    item, unknown, assumptions, domain, expected = KNOWN[i]
    assert _solve([item], [unknown], assumptions, domain) == expected, KNOWN[i]


def _rational(value: Fraction) -> Rational:
    return Rational(value.numerator, value.denominator)


@pytest.mark.parametrize('i', range(4))
def test_the_alternatives_at_values_of_the_parameters(i: int) -> None:
    # (64388818: {-2, 0} for every a; the oracle is the formula on fractions)
    formulas: list[tuple[Boolean, Callable[[Fraction, Fraction, Fraction], bool]]] = [
        (or_(eq(a*x, 0), eq(x + 2, 0)), lambda t, u, v: u*t == 0 or t == -2),
        (or_(eq(a*x, b), eq(x + 2, 0)), lambda t, u, v: u*t == v or t == -2),
        (or_(and_(eq(a*x, 0), x > 1), eq(x, b)), lambda t, u, v: (u*t == 0 and t > 1) or t == v),
        (or_(eq(a*x**2 + x, 0), eq(b*x, 1)), lambda t, u, v: u*t**2 + t == 0 or v*t == 1)]
    formula, holds = formulas[i]
    found = _solve([formula], [x], [], Reals)
    values = [Fraction(0), Fraction(1), Fraction(-2), Fraction(1, 2)]
    for u in values:
        for v in values:
            at_value = rc.subs(found, {a: _rational(u), b: _rational(v)})
            for t in [Fraction(j, 2) for j in range(-8, 9)]:
                inside = rc.logic_call('contains', [_rational(t), at_value])
                assert inside == (true if holds(t, u, v) else false), (found, u, v, t)


def test_a_root_beside_two_functions_of_the_parameter() -> None:
    # (3d21dea4; the two sets are equal, a condition is written as -sqrt(a) + log(a) < 0 here)
    formula = 2*sqrt(1 - x) + log(a) < sqrt(a)
    found, expected = _solve([formula], [x], [], Reals), solve([formula], x, [], Reals)
    for value in (Rational(-2), Rational(0), Rational(1, 9), Rational(1, 2), Rational(1), Rational(5), Rational(40)):
        first, second = rc.subs(found, {a: value}), expected.subs(a, value)
        for point in [Rational(i, 4) for i in range(-24, 9)]:
            assert isinstance(second, Set)
            assert str(rc.logic_call('contains', [point, first])) == str(second.contains(point)), (value, point)


def test_two_logarithms_at_values_of_the_parameter() -> None:
    # (at points: later commits of the Python code write these two answers in another way)
    found = _solve([and_(log(x) > log(a), log(x) < sqrt(a))], [x], [], Reals)
    assert rc.subs(found, a, Integer(1)) == interval(1, exp(Integer(1)), True, True), found
    assert rc.subs(found, a, Integer(-1)) == EmptySet, found
    found = _solve([log(x) - log(a) < 0], [x], [], Reals)
    at_value = rc.subs(found, a, Integer(2))
    for point, inside in ((Integer(1), true), (Rational(1, 2), true), (Integer(3), false)):
        assert rc.logic_call('contains', [point, at_value]) == inside, (found, point)


def test_the_integer_roots_at_values_of_the_parameter() -> None:
    found = _solve([x**3 - 2*a], [x], [], Integers)
    expected = [finite_set(2), finite_set(-2), finite_set(0), EmptySet]
    assert [rc.subs(found, a, Integer(v)) for v in (4, -4, 0, 3)] == expected
    found = _solve([n**3 - n - r], [n], [], None)
    expected = [finite_set(-1, 0, 1), finite_set(2), finite_set(-3), EmptySet]
    assert [rc.subs(found, r, Integer(v)) for v in (0, 6, -24, 1)] == expected


def test_a_cubic_with_two_parameters_under_a_bound() -> None:
    # (90a75dfb: Cardano's formulas under conditions which were not decided at a = 1, b = -1/4)
    f = x**3 + x**2*(a + 1) + x*(b**2 + 1) - 3
    found = _solve([f], [x], [x < 1, x <= b], Reals)
    values: dict[Basic, Basic] = {a: Integer(1), b: Rational(-1, 4)}
    assert rc.subs(found, values) == EmptySet, found


def test_a_disjunction_with_too_many_clauses() -> None:
    # (3d593bfc: 2**20 clauses and more were written out; the conditions on the parameters stay in the answer)
    parts = [and_(Gt(Symbol('a%d' % i), 0), Lt(Symbol('b%d' % i), 0), x > 0) for i in range(20)]
    found = _solve([x**2 - 4], [x], [or_(*parts)], None)
    assert found == solve(x**2 - 4, x, or_(*parts))
    assert found == condition_set(x, or_(*parts), finite_set(2))


def test_the_time_limit_ends_a_decomposition() -> None:
    # (a gcd over a number field of a high degree did not end with the limit)
    z = Symbol('z', nonnegative=True, integer=True)
    formula, statement = Ne(b*z**4 + b - 3*z**2 + z + 3, 0), z <= a
    found = _solve([formula], [z], [statement], Reals)
    for value, points in ((Integer(-1), []), (Integer(1), [0, 1])):
        at_value = rc.subs(found, {a: value, b: Integer(0)})
        for t in range(-1, 4):
            inside = rc.logic_call('contains', [Integer(t), at_value])
            assert inside == (true if t in points else false), (found, value, t)
