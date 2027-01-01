"""Tests of the roots which :func:`~sympy_extras.solvers.solvers.solve_equation`
returns under a condition on the parameters: for each family of equations
the condition must hold exactly where the root solves the equation, at
real and complex values of the parameters (hand-chosen points on both
sides of the principal ranges; the residuals by reliable numerical
values)."""
# sympy/sympy#31275 V261, conditional roots
from __future__ import annotations

from typing import Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, I, Integer, Rational, Symbol, and_, eq, nan, or_, pi, sqrt
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, Or
from sympy_extras.functions import (Abs, Piecewise, acos, acosh, acot, arg, asec, asin, asinh, atan, atanh, cosh,
                                    exp, im, log, sin, sinh, tan, tanh)
from sympy_extras.functions.elementary.exponential import LambertW
from sympy_extras.functions.elementary.piecewise import ExprCondPair
from sympy_extras.sets import Complexes, Reals
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import EmptySet, Union, finite_set
from sympy_extras.settings import configure
from sympy_extras.solvers.solvers import _forced_value, _strict_where_undefined, _zero_condition, solve_equation
from sympy_extras.solvers.solveset import solveset

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
r, s = Symbol('r', real=True), Symbol('s', real=True)
p = Symbol('p', positive=True)
xr = Symbol('x', real=True)

Values = dict[Symbol, Expr]

#: values of the parameters on both sides of the principal ranges (none on a border)
_REAL: list[tuple[Expr, Expr]] = [
    (Rational(1, 2), Rational(3, 2)), (Rational(-1, 2), Integer(2)), (Integer(2), Rational(-3, 2)),
    (Integer(-3), Rational(1, 3)), (Integer(5), Integer(3)), (Rational(-9, 2), Rational(-5, 2))]
_COMPLEX: list[tuple[Expr, Expr]] = [
    (Rational(1, 3) + I/4, Rational(1, 2) - I/3), (-1 + 2*I, 2 + I), (2 - 4*I, -1 - I/2), (-2 - 5*I, I),
    (4*I, -2*I), (6 + I, -3 + 3*I)]


def _split(root: Expr) -> tuple[Expr, Optional[Boolean]]:
    """The root and its condition (``None`` for a root without one)."""
    if not isinstance(root, Piecewise):
        return root, None
    assert len(root.args) == 2
    pair, otherwise = root.args
    assert isinstance(pair, ExprCondPair) and isinstance(otherwise, ExprCondPair)
    assert otherwise.expr == nan and isinstance(otherwise.cond, BooleanTrue)
    return pair.expr, pair.cond


def _small(e: Expr, values: Values) -> Optional[bool]:
    """Whether the value of ``e`` is zero (``None``: no reliable value)."""
    value = reliable_complex(e, 20, {k: v for k, v in values.items() if k in e.free_symbols})
    return None if value is None else abs(value) < 1e-9


def _holds(condition: Boolean, values: Values) -> Optional[bool]:
    """The condition at the values: decided by the substitution, or, for
    a statement ``Eq`` between numbers which stays, by their values."""
    return _truth(condition.subs(values))


def _truth(found: Basic) -> Optional[bool]:
    if isinstance(found, BooleanTrue):
        return True
    if isinstance(found, BooleanFalse):
        return False
    if isinstance(found, Eq):
        return _small(as_expr(found.lhs - found.rhs), {})
    if isinstance(found, (And, Or)):
        # (a condition which is not proved to be the exact one comes with the statement of the residual)
        parts = [_truth(part) for part in found.args]
        decisive = isinstance(found, Or)
        if any(part is decisive for part in parts):
            return decisive
        return None if any(part is None for part in parts) else not decisive
    return None


def _check(f: Expr, unknown: Symbol, parameters: list[Symbol], points: list[tuple[Expr, Expr]],
           conditional: bool, collapses: bool = True) -> list[Expr]:
    """The roots of ``f``, each checked at the points: its condition
    holds exactly where it solves the equation, and its case is then the
    root, ``nan`` elsewhere (``collapses``: the case of a statement
    between complex numbers may stay)."""
    roots = solve_equation(f, unknown)
    assert roots is not None and roots, f
    assert any(isinstance(root, Piecewise) for root in roots) == conditional, (f, roots)
    decided = 0
    for root in roots:
        value, condition = _split(root)
        for point in points:
            values: Values = dict(zip(parameters, point))
            at_point = as_expr(value.subs(values))
            solves = _small(as_expr(f.subs(unknown, at_point).subs(values)), {})
            if solves is None:
                continue
            claimed = True if condition is None else _holds(condition, values)
            assert claimed is not None, (f, root, values)
            assert claimed == solves, (f, root, values)
            decided += 1
            if collapses and condition is not None:
                assert root.subs(values) == (at_point if claimed else nan), (f, root, values)
    # (a point at which a value is on a cut is not decided)
    assert decided >= len(points)//2, (f, decided)
    return roots


def test_logarithm() -> None:
    # solve_equation(log(x) - a, x) was [exp(a)]: log(exp(a)) is a for -pi < im(a) <= pi only
    # (log(exp(4*I)) = (4 - 2*pi)*I)
    assert solve_equation(log(x) - a, x) == [Piecewise((exp(a), and_(-pi < im(a), im(a) <= pi)), (nan, True))]
    _check(log(x) - a, x, [a], _REAL + _COMPLEX, True)
    _check(log(a*x) - b, x, [a, b], _REAL + _COMPLEX, True)
    _check(log(x)**2 - a, x, [a], _REAL + _COMPLEX, True)
    _check(log(x**2) - a, x, [a], _REAL + _COMPLEX, True)
    # a real right side is in the range of the logarithm: the assumptions prove the condition
    assert solve_equation(log(x) - r, x) == [exp(r)]
    assert solve_equation(log(x) - r*s - p, x) == [exp(r*s + p)]
    # no condition where the equation is an equivalence
    assert solve_equation(exp(x) - a, x) == [log(a)]
    assert solve_equation(log(x) - log(a), x) == [a]


def test_logarithms_combined() -> None:
    # log(x) + log(x - 1) = a is solved through log(x*(x - 1)) = a: 1/2 - sqrt(4*exp(a) + 1)/2 was a root
    # for every a, and is none at a = 1/2 (the logarithms of two negative numbers add up to a + 2*I*pi)
    _check(log(x) + log(x - 1) - a, x, [a], _REAL + _COMPLEX, True, collapses=False)


def test_inverse_trigonometric_functions() -> None:
    # [sin(a)], [cos(a)], [tan(a)] for every a: asin(sin(2)) is pi - 2, acos(cos(-1/2)) is 1/2,
    # atan(tan(2)) is 2 - pi
    for function in (asin, acos, atan):
        assert len(_check(function(x) - a, x, [a], _REAL + _COMPLEX, True)) == 1
    assert solve_equation(atan(x) - r, x) == [Piecewise((tan(r), and_(-pi/2 < r, r < pi/2)), (nan, True))]
    assert solve_equation(asin(x) - r, x) == [Piecewise((sin(r), and_(-pi/2 <= r, r <= pi/2)), (nan, True))]
    _check(asin(a*x) - b, x, [a, b], _REAL + _COMPLEX, True)
    _check(acot(x) - r, x, [r], _REAL, True)
    _check(asec(x) - r, x, [r], _REAL, True)
    # (off the real line the ranges of acot and asec are not written: the statement itself)
    _check(acot(x) - a, x, [a], _REAL + _COMPLEX, True, collapses=False)
    # the direct functions are equivalences
    assert solve_equation(tan(x) - a, x) == [atan(a)]


def test_inverse_hyperbolic_functions() -> None:
    # [sinh(a)], [cosh(a)], [tanh(a)] for every a: asinh(sinh(4*I)) is (pi - 4)*I, acosh(cosh(-3)) is 3
    for function in (asinh, acosh, atanh):
        _check(function(x) - a, x, [a], _REAL + _COMPLEX, True)
    # on the real line asinh and atanh are inverted everywhere, acosh for r >= 0
    assert solve_equation(asinh(x) - r, x) == [sinh(r)]
    assert solve_equation(atanh(x) - r, x) == [tanh(r)]
    assert solve_equation(acosh(x) - r, x) == [Piecewise((cosh(r), r >= 0), (nan, True))]
    assert solve_equation(acosh(x) - p, x) == [cosh(p)]
    # nested: the inner arcsine must be in its range (the outer hyperbolic cosine undoes no branch; this
    # is not proved, the hyperbolic cosine taking each value twice, and the statement of the residual
    # stands beside the range)
    _check(cosh(asinh(x))/a - 1, x, [a], _REAL + _COMPLEX, True, collapses=False)


def test_radicals() -> None:
    # the natural condition of sqrt(a**2) = a instead of Eq(-a + sqrt(a**2), 0): a >= 0 for a real a,
    # a zero or -pi/2 < arg(a) <= pi/2 otherwise, and the case is the root or nan at complex numbers
    assert solve_equation(sqrt(x) - r, x) == [Piecewise((r**2, r >= 0), (nan, True))]
    assert solve_equation(sqrt(x) - a, x) == [
        Piecewise((a**2, or_(eq(a, 0), and_(-pi/2 < arg(a), arg(a) <= pi/2))), (nan, True))]
    f = 4*x*(1 - a*sqrt(x))
    # sqrt(a**(-2)) = 1/a: -pi/2 <= arg(a) < pi/2 (at a = -I the root is -1: 4*(-1)*(1 + I*I) = 0)
    assert solve_equation(f, x) == [0, Piecewise((a**(-2), and_(-pi/2 <= arg(a), arg(a) < pi/2)), (nan, True))]
    found = solve_equation(f, x)
    assert found is not None and found[1].subs(a, -I) == -1 and found[1].subs(a, I) == nan
    assert solve_equation(f.subs(a, p), x) == [0, p**(-2)]
    # (a real parameter: r > 0, strict where the root is not defined)
    assert solve_equation(f.subs(a, r), x) == [0, Piecewise((r**(-2), r > 0), (nan, True))]
    for g in (f, sqrt(x) - a, x**Rational(1, 3) - a, x**Rational(-1, 2) - a, x - sqrt(a*x)):
        _check(g, x, [a], _REAL + _COMPLEX, True)
    _check(a*sqrt(x) - b, x, [a, b], _REAL + _COMPLEX, True)
    _check(sqrt(x + a) - b, x, [a, b], _REAL + _COMPLEX, True)
    # a radical which is not a root of a power: the statement of the residual stays
    _check(sqrt(x - 1) - a*x, x, [a], _REAL + _COMPLEX, True, collapses=False)
    assert solve_equation(sqrt(x) - sqrt(a), x) == [a]
    assert solve_equation(x**2 - a, x) == [-sqrt(a), sqrt(a)]


def test_symbolic_powers() -> None:
    # solve_equation(x**b - a, x) was [a**(1/b)]: at a = -3, b = 1/3 it is -27, and (-27)**(1/3) is not -3
    roots = _check(x**b - a, x, [a, b], _REAL + _COMPLEX, True, collapses=False)
    assert _split(roots[0]) == (a**(1/b), Eq((a**(1/b))**b, a))
    _check(a*x**b - 1, x, [a, b], _REAL[2:] + _COMPLEX[:2], True, collapses=False)
    _check(x**(2*b) - 3*x**b + a, x, [a, b], _REAL[2:] + _COMPLEX[:2], True, collapses=False)
    # an integer exponent is undone by its root
    n = Symbol('n', integer=True)
    assert solve_equation(x**n - a, x) == [a**(1/n)]
    # the exponential of a base is an equivalence
    assert solve_equation(a**x - b, x) == [log(b)/log(a)]


def test_absolute_value() -> None:
    # Abs(x) = a for a real x had no method; its roots a and -a need a >= 0
    assert solve_equation(Abs(xr) - r, xr) == [Piecewise((-r, r >= 0), (nan, True)),
                                              Piecewise((r, r >= 0), (nan, True))]
    assert solve_equation(Abs(xr - 1) - p, xr) == [1 - p, p + 1]
    _check(Abs(xr) - r, xr, [r], _REAL, True)
    _check(Abs(2*xr + r) - s, xr, [r, s], _REAL, True)
    # a complex right side: a real number which is not negative
    _check(Abs(xr) - a, xr, [a], _REAL + _COMPLEX, True)
    # the complex solutions of Abs(x) = a are a circle: no list
    assert solve_equation(Abs(x) - a, x) is None


def test_lambert_function() -> None:
    # solve_equation(LambertW(x) - a, x) was [a*exp(a)]: LambertW(-3*exp(-3)) is -0.178, not -3
    assert solve_equation(LambertW(x) - r, x) == [Piecewise((r*exp(r), r >= -1), (nan, True))]
    _check(LambertW(x) - r, x, [r], _REAL, True)
    _check(LambertW(x) - a, x, [a], _REAL + _COMPLEX, True, collapses=False)
    # the Lambert forms themselves are solved by the principal branch for every value
    assert solve_equation(x*exp(x) - a, x) == [LambertW(a)]
    _check(x**x - a, x, [a], _REAL + _COMPLEX, False)
    _check(x*log(x) - a, x, [a], _REAL + _COMPLEX, False)


def test_compositions() -> None:
    _check(asin(log(x)) - a, x, [a], _REAL + _COMPLEX[:2], True)
    _check(log(atan(x)) - a, x, [a], _REAL + _COMPLEX, True)
    # (the power b**w takes each value at many w: the strip of the logarithm is sufficient, and the
    # statement of the residual stands beside it)
    _check(b*b**log(x) - a, x, [a, b], _REAL + _COMPLEX, True, collapses=False)
    # the root holds at more values than the ranges of the nested functions tell (the square undoes a
    # sign): the statement of the residual
    _check(tanh(x**r)**2 - s, x, [s, r], _REAL, True, collapses=False)


def test_no_condition_depends_on_the_numerical_checks() -> None:
    # the conditions are derived from the residual, and nothing is decided at sample values of the
    # parameters: the roots are the same with settings.numerical_checks off (the two roots of
    # log(x) + log(x - 1) = a came without their condition then, as a root which no sample refuted did)
    equations: list[Expr] = [log(x) - a, atan(x) - a, acosh(x) - r, sqrt(x) - a, 4*x*(1 - a*sqrt(x)), x**b - a,
                             LambertW(x) - r, log(x) - r, log(x) + log(x - 1) - a, x**x - a, sqrt(x) + a,
                             tanh(x**r)**2 - s]
    expected = [solve_equation(f, x) for f in equations]
    with configure(numerical_checks=False):
        assert [solve_equation(f, x) for f in equations] == expected
    found = solve_equation(log(x) + log(x - 1) - a, x)
    assert found is not None and all(isinstance(root, Piecewise) for root in found)


def test_the_exact_conditions_are_proved() -> None:
    # a condition was taken for the exact one when twenty sample values of the parameters agreed with it.
    # It is proved to be for one inverse function which the residual is an injective function of (the
    # residual vanishes only where log(exp(a)) is a), and where the values replaced are all the values
    # of the node (sqrt(a**2) is a or -a): these come without the statement of the residual
    for f in (log(x) - a, log(a*x) - b, asin(x) - a, acos(x) + a, atanh(x) - a, sqrt(x) - a, sqrt(x) + a,
              a*sqrt(x) - b, x**Rational(1, 3) - a, LambertW(x) - r, asin(log(x)) - a, log(atan(x)) - a,
              a*x**b - 1):
        roots = solve_equation(f, x)
        assert roots is not None and roots, f
        for root in roots:
            value, condition = _split(root)
            assert condition is not None, (f, root)
            derived = _zero_condition(as_expr(f.subs(x, value)), 0, value)
            assert derived is not None and derived[1], (f, root)
            assert condition == _strict_where_undefined(derived[0], value), (f, root)
    # where it is not proved (log(x)**2 = a: the square undoes a sign, and exp(-sqrt(a)) is a root at
    # a = -pi**2, off the strip -pi < im(-sqrt(a)) <= pi), the statement of the residual is an alternative:
    # the case said nan there
    roots = solve_equation(log(x)**2 - a, x)
    assert roots is not None and len(roots) == 2
    at_point = [root.subs(a, -pi**2) for root in roots]
    assert at_point == [Integer(-1), Integer(-1)], at_point
    for root in roots:
        value, condition = _split(root)
        derived = _zero_condition(as_expr(log(value)**2 - a), 0, value)
        assert derived is not None and not derived[1] and isinstance(condition, Or), root
        # (the strip is still what decides at ordinary values)
        assert root.subs(a, Integer(4)) == value.subs(a, Integer(4))


def test_forced_value() -> None:
    # the value which the vanishing of a residual forces on a node: through the operations which a
    # function undoes only
    w = Symbol('w')
    assert _forced_value(w - a, w) == a
    assert _forced_value(asin(log(w)) - a, w) == exp(sin(a))
    assert _forced_value(2/sqrt(w) - a, w) == 4/a**2
    # a factor with parameters is divided by where the other side is not zero
    assert _forced_value(a*w - 1, w) == 1/a
    assert _forced_value(a*w - b, w) is None
    # no value is forced through a square, a sine or an exponential, nor on a node which occurs twice
    for residual in (w**2 - a, sin(w) - a, exp(w) - a, cosh(w)/a - 1, w + log(w) - a):
        assert _forced_value(residual, w) is None, residual


def test_roots_proved_for_every_value() -> None:
    # exp(LambertW(log(a))) for x**x = a and exp(LambertW(a)) for x*log(x) = a came without a condition
    # because no sample refuted them; they are proved now (log(exp(W)) is W, exp(W)**e is exp(W*e) and
    # W(z)*exp(W(z)) is z), with the numerical checks on or off
    for checks in (True, False):
        with configure(numerical_checks=checks):
            assert solve_equation(x**x - a, x) == [exp(LambertW(log(a)))]
            assert solve_equation(x*log(x) - a, x) == [exp(LambertW(a))]


def test_no_candidate_is_dropped_by_samples() -> None:
    # solve_equation(sqrt(x**(1/3) + x) + (x - y)**(1/5), y) was []: the candidate x + (x**(1/3) + x)**(5/2),
    # which positive values refute, was dropped because no sample value of x made it a root; it is the
    # root y = 0 at x = 0. It is a case under the statement of its residual
    y = Symbol('y')
    f = sqrt(x**Rational(1, 3) + x) + (x - y)**Rational(1, 5)
    roots = solve_equation(f, y)
    assert roots is not None and len(roots) == 1
    value, condition = _split(roots[0])
    assert value == x + (x**Rational(1, 3) + x)**Rational(5, 2) and condition is not None
    assert roots[0].subs(x, Integer(0)) == 0 and f.subs(y, Integer(0)).subs(x, Integer(0)) == 0
    # (no root at x = 1: the residual there is sqrt(2) + (-2**(5/2))**(1/5), which is not zero)
    assert _small(as_expr(f.subs(y, value).subs(x, Integer(1))), {}) is False
    assert _truth(condition.subs(x, Integer(1))) is False


def test_roots_which_positive_parameters_refute() -> None:
    # solve_equation(sqrt(x) + a, x) was [], and solveset and solve gave EmptySet: checksol with the symbols
    # made positive (posify) refutes a**2, which is the root at a = -1
    assert solve_equation(sqrt(x) + r, x) == [Piecewise((r**2, r <= 0), (nan, True))]
    assert solve_equation(acosh(x) + r, x) == [Piecewise((cosh(r), r <= 0), (nan, True))]
    assert solve_equation(Abs(xr) + r, xr) == [Piecewise((-r, r <= 0), (nan, True)),
                                              Piecewise((r, r <= 0), (nan, True))]
    for g in (sqrt(x) + a, x**Rational(1, 3) + a, 1/sqrt(x) + a, acos(x) + a):
        _check(g, x, [a], _REAL + _COMPLEX, True)
    _check(a*sqrt(x) + b, x, [a, b], _REAL + _COMPLEX, True)
    assert isinstance(solveset(Eq(sqrt(x) + a, 0), x, Complexes), ConditionSet)
    # (gaps round, task SR: with the case a = b = 0, where every x is a solution, as for a*x + b)
    both = solveset(Eq(a*sqrt(x) + b, 0), x, Complexes)
    assert isinstance(both, Union) and ConditionSet(x, and_(Eq(a, 0), Eq(b, 0)), Complexes) in both.args
    assert both.subs(a, Integer(1)).subs(b, Integer(-2)) == finite_set(Integer(4))
    assert both.subs(a, Integer(1)).subs(b, Integer(2)) == EmptySet
    # (since the solvers round, task SY, a**2 under its exact condition, a = 0 or -pi/2 < arg(-a) <= pi/2:
    # it was the ConditionSet of the equation)
    found = solve(sqrt(x) + a, x)
    # (the two cases of one set joined since the noon round, task ST)
    assert found == ConditionSet(x, or_(Eq(a, 0), (arg(-a) <= pi/2) & (-pi/2 < arg(-a))), finite_set(a**2))
    assert found.subs(a, Integer(-1)) == finite_set(Integer(1))
    assert found.subs(a, Integer(1)) == EmptySet
    # no root where the assumptions refute it, and the candidates are those of SymPy's solve
    assert solve_equation(sqrt(x) + p, x) == [] and solveset(Eq(sqrt(x) + p, 0), x, Complexes) == EmptySet
    assert solve_equation(sqrt(x) + a, x, cases=False) == []


def test_candidates_without_conditions() -> None:
    assert solve_equation(log(x) - a, x, cases=False) == [exp(a)]
    assert solve_equation(atan(x) - a, x, cases=False) == [tan(a)]
    assert solve_equation(4*x*(1 - a*sqrt(x)), x, cases=False) == [0, a**(-2)]
    assert solve_equation(x**b - a, x, cases=False) == [a**(1/b)]


def test_solveset_lists_no_conditional_root() -> None:
    # solveset(sinh(x**b) = a) was the images of the integers under (asinh(a) + 2*n*I*pi)**(1/b), which are
    # no solutions at b = 1/3, a = -3; a root under a condition leaves the equation unsolved (since the solvers
    # round, task SY, a root under its exact condition is the ConditionSet of the root: sqrt(x) = a, log(x) = a)
    for f in (sinh(x**b) - a, sin(log(x)) - a, log(x) - a, sqrt(x) - a, atan(x) - a):
        assert isinstance(solveset(Eq(f, 0), x, Complexes), ConditionSet), f
    assert solveset(Eq(log(x), r), x, Reals) == finite_set(exp(r))
    # without a parameter nothing changes
    assert solveset(Eq(sqrt(x), 2), x, Complexes) == finite_set(Integer(4))
    assert not isinstance(solveset(Eq(sin(2*x + a), b), x, Complexes), ConditionSet)
