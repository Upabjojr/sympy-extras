"""Inequalities ``f(u) op a`` with an exponential, a root or a logarithm of
the unknown and a real parameter: by cases on the sign of the parameter.

Each answer is compared with the inequality itself at points ``x`` and
values of the parameter on both sides of the conditions and at their ends,
evaluated exactly by the core (an inequality of a number which is not real
does not hold)."""
from __future__ import annotations

from typing import Optional, Sequence

from sympy_extras._numeric import reliable_value
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Integer, Ne, Rational, Symbol, nan, sqrt
from sympy_extras.core.basic import Basic, NonRealComparison
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand, expand_log
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue, and_, false, to_boolean
from sympy_extras.core.relational import Relational
from sympy_extras.core.numbers import pi
from sympy_extras.functions import cos, exp, log, sin, tan
from sympy_extras.sets import EmptySet, Reals
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import Set, finite_set

a, x, r = Symbol('a'), Symbol('x'), Symbol('r', real=True)
E1 = exp(Integer(1))
POINTS: list[Expr] = [Rational(i, 4) for i in (-20, -8, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 40)] + [
    log(Integer(2)), log(Integer(2))/2, -log(Integer(2)), (1 - log(Integer(2)))/2, E1, exp(Integer(2)), exp(Integer(-1))]
VALUES: list[Expr] = [Rational(i, 4) for i in (-12, -8, -4, -2, -1, 0, 1, 2, 4, 6, 8, 12)] + [E1, sqrt(Integer(2))]


def _decided(statement: Basic) -> bool:
    """The truth of a statement between numbers: by the core, and by the
    sign of the difference where the core leaves a relation (``log(2)/2 <
    log(sqrt(2))``)."""
    rule: dict[Basic, Basic] = {}
    for c in statement.atoms(Relational):
        assert isinstance(c, Relational)
        difference = expand_log(expand(c.lhs - c.rhs), force=True)
        value = Integer(0) if difference == 0 else reliable_value(difference, 30)
        assert value is not None, c
        if value.is_real is not True:
            rule[c] = false
            continue
        assert value == 0 or abs(float(value)) > 1e-20, (c, value)
        rule[c] = to_boolean(c._evaluated((value, Integer(0))))
    truth = statement._xreplace_evaluated(rule)
    assert isinstance(truth, (BooleanTrue, BooleanFalse)), (statement, truth)
    return isinstance(truth, BooleanTrue)


def _holds(formula: Boolean, point: Expr, value: Expr) -> bool:
    rule: dict[Basic, Basic] = {x: point, a: value, r: value}
    try:
        statement = formula._xreplace_evaluated(rule)
        # (exp(1/x) at 0)
        return not statement.has(nan) and _decided(statement)
    except NonRealComparison:
        return False


def _check(formula: Boolean, found: Optional[Set] = None, values: Sequence[Expr] = tuple(VALUES)) -> None:
    solutions = solve(formula, x, domain=Reals) if found is None else found
    for c in solutions.atoms(ConditionSet):
        assert isinstance(c, ConditionSet) and x not in c.condition.free_symbols, (formula, solutions)
    for value in values:
        rule: dict[Basic, Basic] = {a: value, r: value}
        at_value = solutions._xreplace_evaluated(rule)
        assert isinstance(at_value, Set)
        for point in POINTS:
            assert _decided(at_value.contains(point)) is _holds(formula, point, value), (formula, solutions, value, point)


def test_an_exponential_a_root_or_a_logarithm_and_a_parameter() -> None:
    # ConditionSet(x, a < exp(x), Reals)
    for f in (exp(x), sqrt(x), log(x), x**Rational(1, 3)):
        for formula in (f > a, f >= a, f < a, f <= a):
            _check(formula)
    assert str(solve(exp(x) > a, x, domain=Reals)) == \
        'Union(ConditionSet(x, a <= 0, Reals), ConditionSet(x, a > 0, Interval.open(log(a), oo)))'
    assert str(solve(sqrt(x) > a, x, domain=Reals)) == \
        'Union(ConditionSet(x, a >= 0, Interval.open(a**2, oo)), ConditionSet(x, a < 0, Interval(0, oo)))'
    _check(to_boolean(Ne(exp(x), a)))
    _check(exp(x) > r, solve(exp(x) > r, x))


def test_a_linear_argument() -> None:
    for u in (2*x + 1, 1 - 2*x):
        for f in (exp(u), sqrt(u), log(u)):
            for formula in (f > a, f <= a):
                _check(formula)


def test_other_arguments_and_bounds() -> None:
    for formula in (exp(x**2) > a, exp(sqrt(x)) > a, sqrt(x**2 - 1) > a, exp(2*x) - exp(x) < a, exp(2*x) + exp(x) >= a,
                    exp(x) > a**2 - 1, a*exp(x) > 1, sqrt(exp(x) - 1) > a):
        _check(formula)


def test_a_statement_on_the_parameter() -> None:
    positive = [v for v in VALUES if v.is_positive is True]
    negative = [v for v in VALUES if v.is_negative is True]
    _check(exp(x) > a, solve(exp(x) > a, x, a > 0, Reals), positive)
    assert solve(exp(x) > a, x, a < 0, Reals) == Reals
    _check(sqrt(x) > a, solve(sqrt(x) > a, x, a < 0, Reals), negative)


def test_the_argument_is_a_real_number() -> None:
    # the whole real line: exp(sqrt(x)) is no real number at x = -1
    for formula in (exp(sqrt(x)) > -1, exp(1/x) > -1, exp(sqrt(x)) >= 0):
        _check(formula, values=[Integer(0)])


def test_a_right_side_which_is_real_for_some_values_of_the_parameter() -> None:
    # ConditionSet(x, log(a) < sqrt(x), Reals), ConditionSet(x, log(x) > sqrt(a), Reals), ...: no x where the
    # right side is not a real number
    values = VALUES + [Rational(1, 3), Integer(5), exp(Integer(-1)), exp(Integer(2))]
    for f in (sqrt(x), log(x), exp(x), x):
        for g in (log(a), sqrt(a)):
            for formula in (f > g, f >= g, f < g, f <= g):
                _check(formula, values=values)
    for formula in (sqrt(x) > 1 + log(a), log(x) > 1/a, exp(x) <= sqrt(a - 1), sqrt(2*x + 1) < log(a),
                    log(1 - x) >= sqrt(a), exp(x) > sqrt(a**2 - 1), sqrt(x) > -sqrt(a),
                    and_(sqrt(x) > log(a), x < 4), and_(log(x) > log(a), log(x) < sqrt(a))):
        _check(formula, values=values)
    assert str(solve(sqrt(x) > log(a), x, domain=Reals)) == \
        'Union(ConditionSet(x, (a > 0) & (a < 1), Interval(0, oo)), ' \
        'ConditionSet(x, a >= 1, Interval.open(log(a)**2, oo)))'
    assert str(solve(log(x) > sqrt(a), x, domain=Reals)) == 'ConditionSet(x, a >= 0, Interval.open(exp(sqrt(a)), oo))'
    assert str(solve(log(x) < log(a), x, domain=Reals)) == 'ConditionSet(x, a > 0, Interval.open(0, a))'
    assert str(solve(sqrt(2*x + 1) < log(a), x, domain=Reals)) == \
        'ConditionSet(x, a > 1, Interval.Ropen(-1/2, log(a)**2/2 - 1/2))'


def test_a_statement_and_a_right_side_which_is_not_always_real() -> None:
    assert str(solve(log(x) < log(a), x, a > 0, Reals)) == 'Interval.open(0, a)'
    assert solve(log(x) < log(a), x, a < 0, Reals) is EmptySet
    assert str(solve(sqrt(x) > log(a), x, a > 1, Reals)) == 'Interval.open(log(a)**2, oo)'


def test_the_unknown_beside_a_value_which_is_not_real() -> None:
    # log(x) - log(a) is the real number log(1/2) at x = -1, a = -2: not the inequality log(x) < log(a)
    found = solve(log(x) - log(a) < 0, x, domain=Reals)
    at = found._xreplace_evaluated({a: Integer(-2)})
    assert isinstance(at, Set)
    assert not isinstance(at.contains(Integer(-1)), BooleanFalse)


def test_terms_beside_the_unknown_which_are_not_always_real() -> None:
    # sqrt(x) - log(a) > 0 stayed unevaluated; it is real at x = -pi**2 for a < 0 (pi*I - log(-a) - pi*I)
    values = VALUES + [Rational(1, 3), Integer(5), exp(Integer(-1)), exp(Integer(2)), -exp(Integer(-1)), -pi**2]
    for formula in (sqrt(x) - log(a) > 0, sqrt(x) - log(a) >= 0, sqrt(x) - log(a) < 0, log(x) - log(a) <= 0,
                    log(x) - sqrt(a) >= 0, log(x) - sqrt(a) < 0, exp(x) - sqrt(a) > 0, sqrt(x) + log(a) + sqrt(a) > 0):
        _check(formula, values=values)
        solutions = solve(formula, x, domain=Reals)
        for value in values:
            rule: dict[Basic, Basic] = {a: value}
            at = solutions._xreplace_evaluated(rule)
            assert isinstance(at, Set)
            assert _decided(at.contains(-pi**2)) is _holds(formula, -pi**2, value), (formula, value, solutions)
    found = solve(sqrt(x) - log(a) > 0, x, domain=Reals)
    assert found._xreplace_evaluated({a: Rational(-1, 2)}) == finite_set(-pi**2)


def test_right_sides_with_two_terms_which_are_not_always_real() -> None:
    # the conditions of sqrt(x) > log(a) + sqrt(a) were those of a nested decomposition
    values = VALUES + [Rational(1, 3), Rational(2, 5), Rational(9, 20), Integer(5)]
    for formula in (sqrt(x) > log(a) + sqrt(a), sqrt(x) <= log(a) + sqrt(a), log(x) > log(a) + sqrt(a),
                    exp(x) > log(a) + sqrt(a), sqrt(x) > 1/sqrt(a) - a, 2*sqrt(1 - x) + log(a) < sqrt(a)):
        _check(formula, values=values)
    assert len(str(solve(sqrt(x) > log(a) + sqrt(a), x, domain=Reals))) < 220


def test_sine_cosine_and_tangent_with_a_parameter() -> None:
    # ConditionSet(x, sin(x) > sqrt(a), Reals)
    values = [Rational(i, 10) for i in (-25, -10, -7, 0, 1, 5, 10, 14, 30)]
    points = [Rational(i, 5) for i in range(-40, 41, 3)] + [pi/2, -pi/2, pi/6, pi, 5*pi/2]
    for formula in (sin(x) > sqrt(a), sin(x) >= sqrt(a), sin(x) < sqrt(a), sin(x) <= a, cos(x) > a, cos(1 - 2*x) >= log(a),
                    tan(x) > a, sin(x) + log(a) < sqrt(a)):
        solutions = solve(formula, x, domain=Reals)
        assert formula not in solutions.atoms(Relational), formula
        for value in values:
            at = solutions._xreplace_evaluated({a: value})
            assert isinstance(at, Set)
            for point in points:
                if formula == (tan(x) > a) and point in (pi/2, -pi/2, 5*pi/2):
                    wanted = False
                else:
                    wanted = _holds(formula, point, value)
                assert _decided(at.contains(point)) is wanted, (formula, solutions, value, point)
