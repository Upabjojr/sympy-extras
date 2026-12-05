"""Tests of the real solutions of the equations ``g(x) = a`` with a
parameter which is not known to be real: inverting a real function over
the reals gives a root only where the value is real, and the solution
set says so (a ``ConditionSet`` on the parameter). The sets are checked
at values of the parameter on both sides of each condition: every
element is real and solves the equation (reliable numerical values),
and the number of elements is the number of real roots known by hand."""
from __future__ import annotations

from typing import Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, and_, eq, pi, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue
from sympy_extras.functions import Abs, acos, acosh, asin, asinh, atan, atanh, cosh, exp, im, log, re, sin, sinh, tanh
from sympy_extras.functions.elementary.exponential import LambertW
from sympy_extras.sets import Integers, Reals
from sympy_extras.sets.conditionset import ConditionSet, condition_set
from sympy_extras.sets.sets import Contains, EmptySet, EmptySetClass, FiniteSet, Intersection, Set, finite_set
from sympy_extras.solvers.solvers import radical_real_condition, real_condition
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.transcendental import solve_transcendental

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
r = Symbol('r', real=True)
xr = Symbol('x', real=True)


def _roots_at(solutions: Set, f: Expr, unknown: Symbol, value: Expr) -> int:
    """The number of elements of the solution set of ``f = a`` at
    ``a = value``, each checked to be real and to solve the equation."""
    at_value = solutions.subs(a, value)
    if isinstance(at_value, EmptySetClass):
        return 0
    assert isinstance(at_value, FiniteSet), (solutions, value, at_value)
    for element in at_value.args:
        number = reliable_complex(as_expr(element), 20)
        assert number is not None and abs(number.imag) < 1e-12, (solutions, value, element)
        residual: Optional[complex] = reliable_complex(as_expr(f.subs(unknown, element)) - value, 20)
        assert residual is not None and abs(residual) < 1e-9, (solutions, value, element)
    return len(at_value.args)


def test_logarithm_with_a_complex_right_side() -> None:
    # solveset(Eq(log(x), a), x, Reals) was Intersection({exp(a)}, Interval.open(0, oo)): at a = 2*I*pi it
    # is {1}, and log(1) is 0. The logarithm of a real x > 0 is a real number: exp(a) is the root where
    # im(a) = 0 only
    found = solveset(Eq(log(x), a), x, Reals)
    assert found == condition_set(x, eq(im(a), 0), finite_set(exp(a)))
    assert found.subs(a, 2*I*pi) == EmptySet and found.subs(a, I) == EmptySet
    assert found.subs(a, Integer(1)) == finite_set(exp(Integer(1)))
    # a real right side: no condition, as before
    assert solveset(Eq(log(x), r), x, Reals) == finite_set(exp(r))
    # log(x)**2 = a was Intersection({exp(-sqrt(a)), exp(sqrt(a))}, Interval.open(0, oo)): {1} at
    # a = -4*pi**2, and log(1)**2 is 0
    squared = solveset(Eq(log(x)**2, a), x, Reals)
    assert squared.subs(a, -4*pi**2) == EmptySet
    counts = [_roots_at(squared, log(x)**2, x, value) for value in (Integer(4), Integer(0), Integer(-4), I)]
    assert counts == [2, 1, 0, 0]


def test_real_functions_with_a_complex_right_side() -> None:
    # each with the number of real roots at a = 2, 1/2, 0, -2, I, 1 + I, 2*I*pi
    values: list[Expr] = [Integer(2), Rational(1, 2), Integer(0), Integer(-2), I, 1 + I, 2*I*pi]
    cases: list[tuple[Expr, list[int]]] = [
        (log(x), [1, 1, 1, 1, 0, 0, 0]),
        (exp(x), [1, 1, 0, 0, 0, 0, 0]),
        (sqrt(x), [1, 1, 1, 0, 0, 0, 0]),
        (x**Rational(1, 3), [1, 1, 1, 0, 0, 0, 0]),
        (Integer(2)**x, [1, 1, 0, 0, 0, 0, 0]),
        (sinh(x), [1, 1, 1, 1, 0, 0, 0]),
        (cosh(x), [2, 0, 0, 0, 0, 0, 0]),
        (tanh(x), [0, 1, 1, 0, 0, 0, 0]),
        (exp(2*x) - exp(x), [1, 1, 1, 0, 0, 0, 0]),
        (sqrt(x) + x, [1, 1, 1, 0, 0, 0, 0]),
    ]
    for f, expected in cases:
        found = solveset(Eq(f, a), x, Reals)
        assert not found.has(x) or isinstance(found, ConditionSet) or found.has(ConditionSet), (f, found)
        assert [_roots_at(found, f, x, value) for value in values] == expected, (f, found)
    # (exp(x) = a and sqrt(x) = a were left unsolved; the conditions say that a is real first: an
    # inequality of a number which is not real is an error of the core)
    assert solveset(Eq(exp(x), a), x, Reals) == condition_set(x, and_(eq(im(a), 0), re(a) > 0), finite_set(log(a)))
    assert solveset(Eq(sqrt(x), a), x, Reals) == condition_set(x, and_(eq(im(a), 0), re(a) >= 0), finite_set(a**2))
    # real parameters keep the conditions they had
    assert solveset(Eq(exp(x), r), x, Reals) == condition_set(x, r > 0, finite_set(log(r)))
    assert solveset(Eq(sqrt(x), r), x, Reals) == condition_set(x, r >= 0, finite_set(r**2))


def test_inverse_functions_over_the_reals_are_solved_on_their_ranges() -> None:
    # the inverse trigonometric and hyperbolic functions, the absolute value and Lambert's function of
    # the unknown with a parameter: SymPy gives Intersection({sin(a)}, Reals) for asin(x) = a, which is
    # {sin(2)} at a = 2, and asin(sin(2)) is pi - 2. They were left unsolved here (this test pinned
    # ConditionSet(x, Eq(asin(x), a), Reals)), and are solved under the condition of the principal range
    # (test_real_inverse_functions.py checks the sets on both sides of every end of the ranges)
    for function in (asin, acos, atan, asinh, acosh, atanh, Abs, LambertW):
        for parameter in (a, r):
            relation = Eq(function(x), parameter)
            found = solveset(relation, x, Reals)
            assert not (isinstance(found, ConditionSet) and found.condition.has(x)), (function, found)
            assert not found.has(Intersection), (function, found)
            found = solve(relation, x, domain=Reals)
            assert not (isinstance(found, ConditionSet) and found.condition.has(x)), (function, found)
    half = pi/2
    assert solveset(Eq(asin(x), r), x, Reals) == condition_set(x, and_(-half <= r, r <= half), finite_set(sin(r)))
    assert solveset(Eq(asin(x), r), x, Reals).subs(r, Integer(2)) == EmptySet
    # a function which is not inverted on a range written here: the equation as it is (a branch of
    # Lambert's function which is not known; the branch 2, which this test pinned as unsolved, is real
    # nowhere on the real line: test_branches_of_lambert_w_which_are_not_real)
    relation = Eq(LambertW(x, Symbol('n', integer=True)), r)
    assert solveset(relation, x, Reals) == ConditionSet(x, relation, Reals)
    assert solveset(Eq(LambertW(x, 2), r), x, Reals) == EmptySet


def test_solve_over_the_reals_asks_whether_the_roots_are_real() -> None:
    # solve(Eq(x**2, a), x, domain=Reals) was {-sqrt(a), sqrt(a)}, which are I and -I at a = -1: the
    # membership Contains(sqrt(a), Reals) was written (-oo < sqrt(a)) & (sqrt(a) < oo) and normalized to
    # true. (domain=Reals makes the parameters real numbers too)
    found = solve(Eq(x**2, a), x, domain=Reals)
    assert found == condition_set(x, a >= 0, finite_set(-sqrt(a), sqrt(a)))
    assert [_roots_at(found, x**2, x, value) for value in (Integer(4), Integer(0), Integer(-1))] == [2, 1, 0]
    shifted = solve(Eq(x**2 + x, a), x, domain=Reals)
    assert [_roots_at(shifted, x**2 + x, x, value) for value in (Integer(2), Rational(-1, 4), Integer(-2))] \
        == [2, 1, 0]
    # the roots which are real for some values only are not listed as real ones
    cubic = solve(Eq(x**3, a), x, domain=Reals)
    assert cubic.subs(a, Integer(8)) == finite_set(Integer(2))
    assert not isinstance(cubic, FiniteSet)
    quartic = solve(Eq(x**4, a), x, domain=Reals)
    assert [_roots_at(quartic, x**4, x, value) for value in (Integer(16), Integer(0), Integer(-2))] == [2, 1, 0]
    # log(x)**2 = a was {exp(-sqrt(a)), exp(sqrt(a))}: exp(I) and exp(-I) at a = -1
    squared = solve(Eq(log(x)**2, a), x, domain=Reals)
    assert squared == condition_set(x, a >= 0, finite_set(exp(-sqrt(a)), exp(sqrt(a))))
    # what the assumptions decide is decided
    assert solve(Eq(x**2, a), x, a > 0, domain=Reals) == finite_set(-sqrt(a), sqrt(a))
    assert solve(Eq(x**2, a), x, a < 0, domain=Reals) == EmptySet
    assert solve(Eq(log(x), a), x, domain=Reals) == finite_set(exp(a))


def test_a_real_unknown_with_a_complex_parameter() -> None:
    # solve(Eq(x**2, a), x) for a real symbol x was {-sqrt(a), sqrt(a)} for every a, and
    # solve(Eq(log(x), a), x) was {exp(a)}: the membership in the reals of a real symbol is true, and
    # the candidates were not asked for theirs
    found = solve(Eq(xr**2, a), xr)
    assert found == condition_set(xr, and_(eq(im(a), 0), re(a) >= 0), finite_set(-sqrt(a), sqrt(a)))
    assert [_roots_at(found, xr**2, xr, value) for value in (Integer(4), Integer(-4), I, 1 + I)] == [2, 0, 0, 0]
    logarithm = solve(Eq(log(xr), a), xr)
    assert logarithm == condition_set(xr, eq(im(a), 0), finite_set(exp(a)))
    assert logarithm.subs(a, 2*I*pi) == EmptySet
    # a real parameter
    assert solve(Eq(xr**2, r), xr) == condition_set(xr, r >= 0, finite_set(-sqrt(r), sqrt(r)))
    assert solve(Eq(log(xr), r), xr) == finite_set(exp(r))
    # an unknown with other flags and no domain: a candidate which the flags do not decide is a
    # solution under the condition that it has them (it was kept for every value of the parameter)
    k = Symbol('k', integer=True)
    assert solve(a*k - 1, k) == condition_set(k, Contains(1/a, Integers), finite_set(1/a))


def test_kernel_values_under_a_condition() -> None:
    # the values of a kernel which hold under a condition on the parameters keep it through the
    # inversion, and the tangent of the half angle is inverted at real values only
    found = solve_transcendental(Eq(log(x)**2, r), x)
    assert found == condition_set(x, r >= 0, finite_set(exp(-sqrt(r)), exp(sqrt(r))))
    # exp(x)**2 = a: exp(x) is sqrt(a), a positive number
    exponential = solveset(Eq(exp(2*x), a), x, Reals)
    assert [_roots_at(exponential, exp(2*x), x, value) for value in (Integer(4), Integer(-4), I)] == [1, 0, 0]


def test_real_condition() -> None:
    assert real_condition(a) == eq(im(a), 0)
    assert isinstance(real_condition(r), BooleanTrue) and isinstance(real_condition(2*I*pi), BooleanFalse)
    assert real_condition(1 - sqrt(r)) == (r >= 0) and real_condition(1/sqrt(r)) == (r > 0)
    assert real_condition(sqrt(a)) == and_(eq(im(a), 0), re(a) >= 0)
    # a root of a number off the positive half-line is not real, whatever its index
    assert real_condition(r**Rational(1, 3)) == (r >= 0)
    # no natural form: the statement on the imaginary part (a**(3/2) is the real number -1 at
    # a = exp(2*I*pi/3), which is not a positive number)
    assert radical_real_condition(a**Rational(3, 2)) is None
    assert radical_real_condition(sqrt(a) + sqrt(b)) is None
    statement = real_condition(a**Rational(3, 2))
    assert isinstance(statement, Eq) and statement.rhs == 0
    assert isinstance(statement.subs(a, Integer(4)), BooleanTrue) and isinstance(statement.subs(a, I), BooleanFalse)
