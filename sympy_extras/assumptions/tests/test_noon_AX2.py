"""Wrong answers found by the noon round's cross-checks of the interval
arithmetic, the relations and the conditions of the answers (task AX2):
random expressions and formulas checked against mpmath at sample points
of their boxes and domains."""
from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest
from mpmath.ctx_iv import ivmpf

from sympy_extras.core import Eq, Expr, Float, I, Ne, Or, Rational, Symbol, Tuple, false, oo, true
from sympy_extras.functions import exp, log
from sympy_extras.functions.elementary.complexes import Im, re
from sympy_extras.assumptions.intervals import evaluate, interval_sign
from sympy_extras.assumptions.solve import solve
from sympy_extras.sets import ConditionSet, Reals, Set, interval

x, a = Symbol('x'), Symbol('a')


def _exact(end: mpmath.mpf) -> Fraction:
    mantissa, exponent = mpmath.mpf(end).man_exp
    return Fraction(int(mantissa))*Fraction(2)**int(exponent)


def _contains(enclosure: ivmpf, value: Fraction) -> bool:
    return _exact(enclosure.a) <= value <= _exact(enclosure.b)


def _at(solutions: Set, value: Expr) -> Set:
    """The solutions at a value of the parameter ``a``."""
    substituted = solutions.subs(a, value)
    assert isinstance(substituted, Set)
    return substituted


def test_float_finer_than_the_working_precision_is_enclosed() -> None:
    # a float of 40 digits was rounded to the nearest number of 53 bits, 1.0, and x - 1 had the enclosure
    # [0, 0] (the sign 0) at x = 1 + 10**-25, where it is positive
    g = Float('1.0000000000000000000000001', 40)
    value = evaluate(x - 1, {x: (g, g)})
    assert value is not None and interval_sign(value) != 0
    assert _contains(value, g.as_fraction() - 1)
    # the float alone, and a float of 53 bits, which stays a point
    enclosure = evaluate(Float('0.1', 50), {})
    assert enclosure is not None and _contains(enclosure, Float('0.1', 50).as_fraction())
    point = evaluate(Float(0.5) + x, {x: (Rational(0), Rational(1))})
    assert point is not None and point.a == 0.5 and point.b == 1.5


def test_logarithm_with_a_positive_coefficient() -> None:
    # solve(a*log(x) > 1, x, [a > 0]) was EmptySet: the condition that 1/a is real, which the membership in
    # Reals writes (-oo < 1/a) & (1/a < oo), was decided False under a > 0 (its denominator cleared into
    # a*(1 - oo*a) < 0)
    assert solve(a*log(x) > 1, x, [a > 0]) == interval(exp(1/a), oo, True, True)
    assert solve(a*log(x) - 1 <= 0, x, [a > 0]) == interval(0, exp(1/a), True, False)
    assert solve(log(x)/a < 2, x, [a > 0]) == interval(0, exp(2*a), True, True)
    # the solutions against the inequality at sample points
    for a_value in (Rational(1, 3), Rational(1), Rational(5, 2)):
        solutions = _at(solve(a*log(x) >= 1, x, [a > 0]), a_value)
        for x_value in (Rational(1, 10), Rational(1), Rational(3), Rational(20), Rational(400)):
            inside = bool(solutions.contains(x_value))
            assert inside == (float(a_value)*mpmath.log(float(x_value)) >= 1)


def test_inequality_with_a_denominator_at_parameters_which_are_not_real() -> None:
    # x/(x - a) + 1/2 < 0 had the solution re(a)/2 for the values of a which are not real: the statement was
    # taken with its denominator cleared, (2*x - 2*a)*(3*x - a) < 0, which is real and negative there while
    # x/(x - a) + 1/2 is not real (0.3 + 0.4*I at x = 1/2, a = 1 + I)
    result = solve(x/(x - a) + Rational(1, 2) < 0, x)
    for a_value in (1 + I, -2 + I/3, 2*I):
        at = _at(result, a_value)
        for x_value in (Rational(1, 2), Rational(-1), Rational(0), Rational(3, 7)):
            assert at.contains(x_value) is false
    # the same alternative of a disjunction (it was solved cleared too)
    disjunction = solve(Or(x/(x - a) + Rational(1, 2) < 0, Eq(x, 5)), x)
    for a_value in (1 + I, 2*I):
        at = _at(disjunction, a_value)
        assert at.contains(Rational(1, 2)) is false and at.contains(Rational(5)) is true
    # at real values of a the interval between a/3 and a
    for a_value, inside, outside in ((Rational(3), Rational(2), Rational(4)), (Rational(-3), Rational(-2), Rational(0))):
        at = _at(result, a_value)
        assert at.contains(inside) is true and at.contains(outside) is false
    # the parts of a relation with a denominator are real where it is defined: no solution either at the values
    # of a which are not real, where they were left as a ConditionSet of the relation
    for relation in (1/(x - a) > 1, a/x + x - 3 > 0, (x - a)/(x + 1) >= 0):
        found = solve(relation, x)
        assert not any(isinstance(c, Ne) and c.has(Im) for c in found.atoms(Ne))
        for a_value in (1 + I, -1 - 2*I):
            at = _at(found, a_value)
            for x_value in (Rational(1, 2), Rational(-3), Rational(5)):
                assert at.contains(x_value) is false


def test_inequalities_in_several_unknowns_without_a_domain() -> None:
    # they raised NotImplementedError: the unknowns of the inequalities are real, as for one unknown
    y = Symbol('y')
    found = solve([x + y > 1, x - y < 0], [x, y])
    assert found == solve([x + y > 1, x - y < 0], [x, y], domain=Reals)
    for point, inside in (((0, 2), True), ((Rational(3, 5), Rational(7, 10)), True), ((2, 0), False),
                          ((1, 1), False), ((0, 1), False)):
        assert found.contains(Tuple(*point)) is (true if inside else false)
    # with a real parameter, bounded by cases as with domain=Reals
    r = Symbol('r', real=True)
    with_parameter = solve([x + y > r, x < 1, y < 1], [x, y])
    assert with_parameter == solve([x + y > r, x < 1, y < 1], [x, y], domain=Reals)
    # not with a parameter which may not be real, nor with an unknown met only inside re: still refused
    with pytest.raises(NotImplementedError):
        solve([x + y > a, x < 1, y < 1], [x, y])
    with pytest.raises(NotImplementedError):
        solve([re(x) > 0, y > 0], [x, y])


def test_a_system_which_no_method_solves() -> None:
    # [x**y - 2, y**x - 3] raised NotImplementedError ("the system cannot be solved"): it is a ConditionSet of
    # its equations
    y = Symbol('y')
    found = solve([x**y - 2, y**x - 3], [x, y])
    assert isinstance(found, ConditionSet)
    assert found.contains(Tuple(1, 1)) is false
    assert found.contains(Tuple(2, 1)) is false      # 2**1 = 2 but 1**2 = 1
