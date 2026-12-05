"""Tests of ``solve`` for an unknown with flags (``Symbol('q',
positive=True)``) and no domain: a candidate at which the flags are not
decided is a solution under the condition that it has them. It was kept
for every value of the parameters: ``solve(Eq(q**2, a), q)`` was
``{-sqrt(a), sqrt(a)}`` for a positive ``q``, and ``-sqrt(a)`` is
positive for no ``a``. The sets are checked at values of the parameter
on both sides of the conditions: every element solves the equation and
has the flag (reliable numerical values), and the number of elements is
the number of solutions known by hand."""
from __future__ import annotations

from typing import Callable, Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.solve import _flags_condition, _sign_statement, solve
from sympy_extras.assumptions.facts import Facts
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, Tuple, and_, eq, pi, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, Not
from sympy_extras.core.relational import Ne
from sympy_extras.functions import Abs, asin, exp, im, log, re
from sympy_extras.sets import Integers, Rationals, Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import Contains, EmptySet, EmptySetClass, FiniteSet, PointSet, Set, finite_set, point_set

a = Symbol('a')
r = Symbol('r', real=True)


def _positive(value: complex) -> bool:
    return abs(value.imag) < 1e-12 and value.real > 1e-12


def _negative(value: complex) -> bool:
    return abs(value.imag) < 1e-12 and value.real < -1e-12


def _nonnegative(value: complex) -> bool:
    return abs(value.imag) < 1e-12 and value.real > -1e-12


def _nonzero(value: complex) -> bool:
    return abs(value.imag) < 1e-12 and abs(value.real) > 1e-12


def _integer(value: complex) -> bool:
    return abs(value.imag) < 1e-12 and abs(value.real - round(value.real)) < 1e-12


def _solutions_at(solutions: Set, f: Expr, unknown: Symbol, parameter: Symbol, value: Expr,
                  flag: Callable[[complex], bool]) -> int:
    """The number of elements of the solution set of ``f = 0`` at the
    value of the parameter, each checked to solve the equation and to
    have the flag of the unknown."""
    at_value = solutions.subs(parameter, value)
    if isinstance(at_value, EmptySetClass):
        return 0
    assert isinstance(at_value, FiniteSet), (solutions, value, at_value)
    for element in at_value.args:
        number = reliable_complex(as_expr(element), 20)
        assert number is not None and flag(number), (solutions, value, element)
        residual: Optional[complex] = reliable_complex(as_expr(f.subs(unknown, element).subs(parameter, value)), 20)
        assert residual is not None and abs(residual) < 1e-9, (solutions, value, element)
    return len(at_value.args)


def test_a_positive_unknown_with_a_parameter() -> None:
    q = Symbol('q', positive=True)
    # solve(Eq(q**2, a), q) was {-sqrt(a), sqrt(a)}
    found = solve(Eq(q**2, a), q)
    assert found == condition_set(q, and_(eq(im(a), 0), re(a) > 0), finite_set(sqrt(a)))
    values: list[Expr] = [Integer(4), Rational(1, 9), Integer(0), Integer(-4), I, 1 + I]
    assert [_solutions_at(found, q**2 - a, q, a, value, _positive) for value in values] == [1, 1, 0, 0, 0, 0]
    # a real parameter, and the parameters of domain=Reals
    assert solve(Eq(q**2, r), q) == condition_set(q, r > 0, finite_set(sqrt(r)))
    assert solve(Eq(q**2, a), q, domain=Reals) == condition_set(q, a > 0, finite_set(sqrt(a)))
    # what the assumptions decide is decided, as before
    assert solve(Eq(q**2, a), q, a > 0) == finite_set(sqrt(a))
    assert solve(Eq(q**2, a), q, a < 0) == EmptySet
    assert solve(q**2 - 4, q) == finite_set(Integer(2))
    assert solve(a*q + 1, q, a > 0) == EmptySet and solve(a*q + 1, q, a < 0) == finite_set(-1/a)
    # other equations
    found = solve(Eq(q, a), q)
    assert found == condition_set(q, and_(eq(im(a), 0), re(a) > 0), finite_set(a))
    found = solve(Eq(1/q, a), q)
    assert [_solutions_at(found, 1/q - a, q, a, value, _positive) for value in (Integer(2), Integer(-2), I)] \
        == [1, 0, 0]
    # q**2 + q = a: the root -sqrt(4*a + 1)/2 - 1/2 is positive for no a, the other one for a > 0
    found = solve(Eq(q**2 + q, a), q)
    assert isinstance(found, ConditionSet) and found.base_set == finite_set(sqrt(4*a + 1)/2 - Rational(1, 2))
    values = [Integer(2), Integer(0), Rational(-1, 8), Rational(-1, 4), Integer(-1), I]
    assert [_solutions_at(found, q**2 + q - a, q, a, value, _positive) for value in values] == [1, 0, 0, 0, 0, 0]
    # q**3 = a: one positive root for a > 0 (the complex cube roots are positive for no a)
    found = solve(Eq(q**3, a), q)
    values = [Integer(8), Integer(-8), Integer(0), I]
    assert [_solutions_at(found, q**3 - a, q, a, value, _positive) for value in values] == [1, 0, 0, 0]


def test_unknowns_with_other_signs() -> None:
    n = Symbol('n', negative=True)
    found = solve(Eq(n**2, a), n)
    assert found == condition_set(n, and_(eq(im(a), 0), re(a) > 0), finite_set(-sqrt(a)))
    assert [_solutions_at(found, n**2 - a, n, a, value, _negative) for value in (Integer(4), Integer(0), Integer(-4), I)] \
        == [1, 0, 0, 0]
    z = Symbol('z', nonzero=True)
    found = solve(Eq(z**2, a), z)
    assert found == condition_set(z, and_(eq(im(a), 0), re(a) > 0), finite_set(-sqrt(a), sqrt(a)))
    assert [_solutions_at(found, z**2 - a, z, a, value, _nonzero) for value in (Integer(4), Integer(0), Integer(-4), I)] \
        == [2, 0, 0, 0]
    found = solve(Eq(z*a, 1), z)
    assert found == condition_set(z, and_(Ne(a, 0), eq(im(a), 0)), finite_set(1/a))
    assert found.subs(a, I) == EmptySet and found.subs(a, Integer(2)) == finite_set(Rational(1, 2))
    m = Symbol('m', nonnegative=True)
    found = solve(Eq(m**2, a), m)
    assert [_solutions_at(found, m**2 - a, m, a, value, _nonnegative) for value in (Integer(4), Integer(0), Integer(-4), I)] \
        == [1, 1, 0, 0]


def test_an_integer_unknown_with_a_parameter() -> None:
    k = Symbol('k', integer=True)
    # solve(a*k - 1, k) was {1/a}: the statement that 1/a is an integer is its condition
    found = solve(a*k - 1, k)
    assert found == condition_set(k, Contains(1/a, Integers), finite_set(1/a))
    values: list[Expr] = [Rational(1, 3), Integer(-1), Rational(2, 3), Integer(3), I, pi]
    assert [_solutions_at(found, a*k - 1, k, a, value, _integer) for value in values] == [1, 1, 0, 0, 0, 0]
    # k**2 = a: both roots under one condition
    found = solve(Eq(k**2, a), k)
    assert found == condition_set(k, Contains(sqrt(a), Integers), finite_set(-sqrt(a), sqrt(a)))
    values = [Integer(9), Integer(0), Integer(2), Integer(-4), Rational(1, 4)]
    assert [_solutions_at(found, k**2 - a, k, a, value, _integer) for value in values] == [2, 1, 0, 0, 0]
    # numbers are decided, as before
    assert solve(2*k - 1, k) == EmptySet and solve(pi*k - 1, k) == EmptySet and solve(k**2 - 2, k) == EmptySet
    assert solve(k**2 - 4, k) == finite_set(Integer(-2), Integer(2))
    # an integer which is positive too
    j = Symbol('j', integer=True, positive=True)
    found = solve(Eq(j*a, 1), j)
    assert found == condition_set(j, and_(eq(im(a), 0), re(a) > 0, Contains(1/a, Integers)), finite_set(1/a))
    assert [_solutions_at(found, j*a - 1, j, a, value, _integer)
            for value in (Rational(1, 3), Rational(-1, 3), Integer(2), I)] == [1, 0, 0, 0]
    # the other flags which are statements: rational, even, a flag set to False
    t = Symbol('t', rational=True)
    assert solve(Eq(t*a, 1), t) == condition_set(t, Contains(1/a, Rationals), finite_set(1/a))
    e = Symbol('e', even=True)
    found = solve(Eq(e*a, 4), e)
    assert found == condition_set(e, Contains(2/a, Integers), finite_set(4/a))
    assert found.subs(a, Integer(1)) == finite_set(Integer(4)) and found.subs(a, Integer(4)) == EmptySet
    u = Symbol('u', integer=False)
    found = solve(Eq(u*a, 1), u)
    assert found == condition_set(u, Not(Contains(1/a, Integers)), finite_set(1/a))
    assert found.subs(a, Integer(3)) == finite_set(Rational(1, 3)) and found.subs(a, Rational(1, 3)) == EmptySet


def _solution_sets(solutions: Set, parameter: Symbol, values: list[Expr]) -> list[Set]:
    found: list[Set] = []
    for value in values:
        at_value = solutions.subs(parameter, value)
        assert isinstance(at_value, Set), (solutions, value)
        found.append(at_value)
    return found


def test_flags_which_are_not_relations_or_memberships() -> None:
    # a prime unknown: solve(Eq(p**2, a), p) was {-sqrt(a), sqrt(a)} and solve(Eq(p*a, 6), p) was {6/a},
    # for every a. A prime is a positive integer: -sqrt(a) is none, and sqrt(a) is a solution under
    # that statement and the predicate, which is decided at the values of the parameter
    p = Symbol('p', prime=True)
    values: list[Expr] = [Integer(4), Integer(9), Integer(16), Integer(49), Integer(2), Integer(-4), Integer(0),
                          Integer(1), Rational(1, 4), pi**2, I]
    empty: Set = EmptySet
    found = solve(Eq(p**2, a), p)
    assert isinstance(found, ConditionSet) and found.base_set == finite_set(sqrt(a)) and not found.condition.has(p)
    assert _solution_sets(found, a, values) == [finite_set(Integer(2)), finite_set(Integer(3)), empty,
                                                finite_set(Integer(7))] + [empty]*7
    found = solve(Eq(p*a, 6), p)
    assert _solution_sets(found, a, [Integer(3), Integer(2), Integer(1), Integer(6), Integer(-3), Rational(6, 7),
                                     Rational(1, 2), I, pi]) \
        == [finite_set(Integer(2)), finite_set(Integer(3)), empty, empty, empty, finite_set(Integer(7)), empty,
            empty, empty]
    assert solve(p**2 - 4, p) == finite_set(Integer(2)) and solve(p**2 - 16, p) == EmptySet
    c = Symbol('c', composite=True)
    found = solve(Eq(c**2, a), c)
    assert _solution_sets(found, a, values) == [empty, empty, finite_set(Integer(4)), empty] + [empty]*7
    # a flag set to False: the negation of the whole statement
    u = Symbol('u', prime=False)
    found = solve(Eq(u*a, 6), u)
    assert _solution_sets(found, a, [Integer(3), Integer(2), Integer(-2), Integer(12), Integer(1)]) \
        == [empty, empty, finite_set(Integer(-3)), finite_set(Rational(1, 2)), finite_set(Integer(6))]
    # irrational and noninteger: a real number which is not rational, not an integer
    t = Symbol('t', irrational=True)
    found = solve(Eq(t**2, a), t)
    assert _solution_sets(found, a, [Integer(2), Integer(4), Rational(1, 4), pi**2, Integer(-2), I, Integer(0)]) \
        == [finite_set(-sqrt(2), sqrt(2)), empty, empty, finite_set(-pi, pi), empty, empty, empty]
    t = Symbol('t', noninteger=True)
    found = solve(Eq(t**2, a), t)
    assert _solution_sets(found, a, [Integer(2), Integer(4), Rational(1, 4), Integer(-2), I, Integer(0)]) \
        == [finite_set(-sqrt(2), sqrt(2)), empty, finite_set(Rational(-1, 2), Rational(1, 2)), empty, empty, empty]
    # imaginary (I*t for a real t which is not zero), antihermitian (zero too), hermitian (real)
    t = Symbol('t', imaginary=True)
    found = solve(Eq(t**2, a), t)
    assert found == condition_set(t, and_(eq(im(a), 0), re(a) < 0), finite_set(-sqrt(a), sqrt(a)))
    assert _solution_sets(found, a, [Integer(-4), Integer(4), Integer(0), I]) \
        == [finite_set(-2*I, 2*I), empty, empty, empty]
    found = solve(Eq(t*a, 6), t)
    assert _solution_sets(found, a, [I, -3*I, Integer(2), 1 + I]) \
        == [finite_set(-6*I), finite_set(2*I), empty, empty]
    t = Symbol('t', antihermitian=True)
    assert _solution_sets(solve(Eq(t**2, a), t), a, [Integer(-4), Integer(4), Integer(0), I]) \
        == [finite_set(-2*I, 2*I), empty, finite_set(Integer(0)), empty]
    t = Symbol('t', hermitian=True)
    assert solve(Eq(t**2, a), t) == condition_set(t, and_(eq(im(a), 0), re(a) >= 0), finite_set(-sqrt(a), sqrt(a)))
    # algebraic and transcendental: the predicate, decided at the values
    t = Symbol('t', algebraic=True)
    found = solve(Eq(t**2, a), t)
    assert isinstance(found, ConditionSet) and found.base_set == finite_set(-sqrt(a), sqrt(a))
    assert _solution_sets(found, a, [Integer(2), Integer(-4), pi**2, I]) \
        == [finite_set(-sqrt(2), sqrt(2)), finite_set(-2*I, 2*I), empty, finite_set(-sqrt(I), sqrt(I))]
    t = Symbol('t', transcendental=True)
    assert _solution_sets(solve(Eq(t**2, a), t), a, [Integer(2), pi**2, -pi**2]) \
        == [empty, finite_set(-pi, pi), finite_set(-I*pi, I*pi)]
    # a solution is a finite complex number: these flags say nothing more, and an infinite unknown has
    # no solution (TypeError before: "sym `t` is not in base_set `Complexes`")
    for name in ('finite', 'complex'):
        t = Symbol('t', **{name: True})
        assert solve(Eq(t**2, a), t) == finite_set(-sqrt(a), sqrt(a))
    t = Symbol('t', infinite=True)
    assert solve(Eq(t**2, a), t) == EmptySet and solve(t**2 - 4, t) == EmptySet


def test_points_of_systems_under_the_flags() -> None:
    y = Symbol('y')
    q = Symbol('q', positive=True)
    # solve([Eq(q**2, a), Eq(y, q + 1)], [q, y]) was {(-sqrt(a), 1 - sqrt(a)), (sqrt(a), sqrt(a) + 1)} for
    # a positive q: the points were only dropped where the flags were refuted
    found = solve([Eq(q**2, a), Eq(y, q + 1)], [q, y])
    assert found == condition_set(Tuple(q, y), and_(eq(im(a), 0), re(a) > 0),
                                  point_set(Tuple(sqrt(a), sqrt(a) + 1)))
    assert _solution_sets(found, a, [Integer(4), Integer(-4), Integer(0), I]) \
        == [point_set(Tuple(Integer(2), Integer(3))), EmptySet, EmptySet, EmptySet]
    for value in (Integer(4), Rational(1, 9)):
        at_value = found.subs(a, value)
        assert isinstance(at_value, PointSet) and len(at_value.points) == 1
        first, second = at_value.points[0].args
        assert as_expr(first)**2 == value and as_expr(second) == as_expr(first) + 1 and as_expr(first).is_positive
    # a prime unknown, and flags of two unknowns
    p = Symbol('p', prime=True)
    found = solve([Eq(p**2, a), Eq(y, 2*p + a)], [p, y])
    assert _solution_sets(found, a, [Integer(4), Integer(9), Integer(16), Integer(-4), Rational(1, 4)]) \
        == [point_set(Tuple(Integer(2), Integer(8))), point_set(Tuple(Integer(3), Integer(15))), EmptySet, EmptySet,
            EmptySet]
    z = Symbol('z', imaginary=True)
    found = solve([Eq(z**2, a), Eq(y*z, 1)], [z, y])
    assert _solution_sets(found, a, [Integer(-4), Integer(4), I]) \
        == [point_set(Tuple(-2*I, I/2), Tuple(2*I, -I/2)), EmptySet, EmptySet]
    # what the flags decide is decided, as before
    assert solve([Eq(q**2, 4), Eq(y, q + 1)], [q, y]) == point_set(Tuple(Integer(2), Integer(3)))
    assert solve([Eq(q**2, a), Eq(y, q + 1)], [q, y], a > 0) == point_set(Tuple(sqrt(a), sqrt(a) + 1))


def test_assumptions_as_statements_agree_with_the_flags() -> None:
    x = Symbol('x')
    q = Symbol('q', positive=True)
    # solve(x**2 - a, x, x > 0) was ConditionSet(x, x > 0, {-sqrt(a), sqrt(a)}): the flag path gave
    # {sqrt(a)} under the condition on a
    for f in (x**2 - a, a*x - 1, x**2 + x - a, x**3 - a):
        by_statement = solve(f, x, x > 0)
        by_flag = solve(as_expr(f.subs(x, q)), q)
        assert not any(isinstance(c, ConditionSet) and c.condition.has(x) for c in by_statement.atoms(ConditionSet))
        for value in (Integer(4), Rational(1, 9), Integer(0), Integer(-4), Rational(-1, 8), I, 1 + I, Integer(8)):
            first, second = by_statement.subs(a, value), by_flag.subs(a, value)
            assert isinstance(first, Set) and isinstance(second, Set)
            assert _solutions_at(by_statement, f, x, a, value, _positive) \
                == _solutions_at(by_flag, as_expr(f.subs(x, q)), q, a, value, _positive), (f, value, first, second)
    assert solve(x**2 - a, x, x > 0) == condition_set(x, and_(eq(im(a), 0), re(a) > 0), finite_set(sqrt(a)))
    assert solve(x**2 - a, x, x < 0) == condition_set(x, and_(eq(im(a), 0), re(a) > 0), finite_set(-sqrt(a)))
    assert solve(x**2 - r, x, x > 0) == condition_set(x, r > 0, finite_set(sqrt(r)))
    # with a domain given the candidates stay under the statements on the unknown, the form which the
    # definite integrals read (log(Abs(x - c)) over (0, 1) was left unevaluated when the bounds of the range
    # became (c > 0) & (c - 1 < 0)): the candidate which is positive nowhere is dropped all the same
    c = Symbol('c')
    assert solve(x**2 - a, x, x > 0, domain=Reals) == condition_set(x, x > 0, finite_set(sqrt(a)))
    assert solve(x - c, x, [x > 0, x < 1], domain=Reals) == condition_set(x, and_(x > 0, x < 1), finite_set(c))
    # two bounds, an inequation, a membership
    found = solve(x**2 - a, x, [x > 1, x < 3])
    assert _solution_sets(found, a, [Integer(4), Integer(1), Integer(9), Integer(16), Rational(1, 4), Integer(-4)]) \
        == [finite_set(Integer(2)), EmptySet, EmptySet, EmptySet, EmptySet, EmptySet]
    found = solve(x**2 - r, x, [x > 0, Ne(x, 2)])
    assert _solution_sets(found, r, [Integer(4), Integer(9), Integer(-1)]) == [EmptySet, finite_set(Integer(3)), EmptySet]
    found = solve(a*x - 1, x, Contains(x, Integers))
    assert isinstance(found, ConditionSet) and Contains(1/a, Integers) in found.condition.atoms(Contains)
    assert _solution_sets(found, a, [Rational(1, 3), Integer(-1), Integer(3), I, Rational(2, 3)]) \
        == [finite_set(Integer(3)), finite_set(Integer(-1)), EmptySet, EmptySet, EmptySet]
    # what the assumptions decide is decided, as before
    assert solve(x**2 - a, x, (x > 0) & (a > 0)) == finite_set(sqrt(a))
    assert solve(x**2 - a, x, (x > 0) & (a < 0)) == EmptySet


def test_sign_statement() -> None:
    # exact for a parameter which is not known to be real, and no error of the core at any value
    assert _sign_statement(a, '>') == and_(eq(im(a), 0), re(a) > 0)
    assert _sign_statement(sqrt(a), '>') == and_(eq(im(a), 0), re(a) > 0)
    assert _sign_statement(sqrt(a), '>=') == and_(eq(im(a), 0), re(a) >= 0)
    assert _sign_statement(sqrt(a), 'real') == and_(eq(im(a), 0), re(a) >= 0)
    assert isinstance(_sign_statement(-sqrt(a), '>'), BooleanFalse)
    assert _sign_statement(-sqrt(a), '>=') == eq(a, 0)
    assert _sign_statement(1/a, '>') == and_(eq(im(a), 0), re(a) > 0)
    assert _sign_statement(1/a, '>=') == and_(eq(im(a), 0), re(a) > 0)
    assert _sign_statement(1/a, 'real') == and_(Ne(a, 0), eq(im(a), 0))
    assert _sign_statement(1/sqrt(a), 'real') == and_(eq(im(a), 0), re(a) > 0)
    assert _sign_statement(-3*r, '>') == (-3*r > 0) and isinstance(_sign_statement(r, 'real'), BooleanTrue)
    assert _sign_statement(sqrt(r), '>') == (r > 0) and _sign_statement(sqrt(r), 'nonzero') == (r > 0)
    assert isinstance(_sign_statement(-sqrt(r) - 1, '>'), BooleanFalse)
    assert _sign_statement(sqrt(r) + 1, '>') == (r >= 0)
    for statement in (_sign_statement(sqrt(a) - 1, '>'), _sign_statement(a**2, '>'), _sign_statement(a + sqrt(a), '<')):
        for value in (Integer(4), Rational(1, 4), Integer(-1), I, 1 - I):
            assert isinstance(statement.subs(a, value), (BooleanTrue, BooleanFalse)), (statement, value)
    assert [isinstance(_sign_statement(sqrt(a) - 1, '>').subs(a, value), BooleanTrue)
            for value in (Integer(4), Integer(1), Rational(1, 4), Integer(-1), I)] == [True, False, False, False, False]
    # the symbols which the facts make real are real numbers in the condition
    q = Symbol('q', positive=True)
    assert _flags_condition(sqrt(a), q, Facts([a < 5])) == (a > 0)
    assert isinstance(_flags_condition(sqrt(a), q, Facts([a > 1])), BooleanTrue)


def test_flags_of_a_solution_under_a_condition() -> None:
    # the solutions which the solvers give under the condition that the parameter is real: the flags
    # are stated with re(a), and no value of the parameter is an error of the core (log(re(a)) > 0 at
    # a = -1 was one)
    q = Symbol('q', positive=True)
    values: list[Expr] = [Integer(2), Rational(1, 2), Integer(1), Integer(0), Integer(-1), I, 1 + I]
    cases: list[tuple[Expr, list[int]]] = [
        (asin(q) - a, [0, 1, 1, 0, 0, 0, 0]),
        (Abs(q) - a, [1, 1, 1, 0, 0, 0, 0]),
        (exp(q) - a, [1, 0, 0, 0, 0, 0, 0]),
        (sqrt(q) - a, [1, 1, 1, 0, 0, 0, 0]),
        (log(q) - a, [1, 1, 1, 1, 1, 0, 0]),
    ]
    for f, expected in cases:
        found = solve(f, q)
        assert isinstance(found, ConditionSet) and not found.condition.has(q), (f, found)
        assert [_solutions_at(found, f, q, a, value, _positive) for value in values] == expected, (f, found)
