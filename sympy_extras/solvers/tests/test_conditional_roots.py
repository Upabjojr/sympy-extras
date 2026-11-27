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
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.functions import (Abs, Piecewise, acos, acosh, acot, arg, asec, asin, asinh, atan, atanh, cosh,
                                    exp, im, log, sin, sinh, tan, tanh)
from sympy_extras.functions.elementary.exponential import LambertW
from sympy_extras.functions.elementary.piecewise import ExprCondPair
from sympy_extras.sets import Complexes, Reals
from sympy_extras.sets.conditionset import ConditionSet
from sympy_extras.sets.sets import EmptySet, finite_set
from sympy_extras.settings import configure
from sympy_extras.solvers.solvers import solve_equation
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
    found = condition.subs(values)
    if isinstance(found, BooleanTrue):
        return True
    if isinstance(found, BooleanFalse):
        return False
    if isinstance(found, Eq):
        return _small(as_expr(found.lhs - found.rhs), {})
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
    # nested: the inner arcsine must be in its range (the outer hyperbolic cosine undoes no branch)
    _check(cosh(asinh(x))/a - 1, x, [a], _REAL + _COMPLEX, True)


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
    _check(b*b**log(x) - a, x, [a, b], _REAL + _COMPLEX, True)
    # the root holds at more values than the ranges of the nested functions tell (the square undoes a
    # sign): the statement of the residual
    _check(tanh(x**r)**2 - s, x, [s, r], _REAL, True, collapses=False)


def test_the_exact_conditions_need_no_numerical_check() -> None:
    # the conditions derived from the residual do not depend on settings.numerical_checks; a root whose
    # condition is found by the samples only comes without it when the checks are off, as documented
    equations: list[Expr] = [log(x) - a, atan(x) - a, acosh(x) - r, sqrt(x) - a, 4*x*(1 - a*sqrt(x)), x**b - a,
                             LambertW(x) - r, log(x) - r]
    expected = [solve_equation(f, x) for f in equations]
    with configure(numerical_checks=False):
        assert [solve_equation(f, x) for f in equations] == expected
        assert solve_equation(log(x) + log(x - 1) - a, x) == solve_equation(log(x) + log(x - 1) - a, x, cases=False)
    found = solve_equation(log(x) + log(x - 1) - a, x)
    assert found is not None and all(isinstance(root, Piecewise) for root in found)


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
    assert isinstance(solveset(Eq(a*sqrt(x) + b, 0), x, Complexes), ConditionSet)
    assert isinstance(solve(sqrt(x) + a, x), ConditionSet)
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
    # no solutions at b = 1/3, a = -3; a root under a condition leaves the equation unsolved
    for f in (sinh(x**b) - a, sin(log(x)) - a, log(x) - a, sqrt(x) - a, atan(x) - a):
        assert isinstance(solveset(Eq(f, 0), x, Complexes), ConditionSet), f
    assert solveset(Eq(log(x), r), x, Reals) == finite_set(exp(r))
    # without a parameter nothing changes
    assert solveset(Eq(sqrt(x), 2), x, Complexes) == finite_set(Integer(4))
    assert not isinstance(solveset(Eq(sin(2*x + a), b), x, Complexes), ConditionSet)
