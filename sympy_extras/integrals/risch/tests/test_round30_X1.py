"""Radicals over a transcendental tower (:mod:`..radical_tower`) and
constant radicals (:mod:`..algebraic`), integration round of 2026-12-30,
task X1: every integrand here made ``risch_integrate`` raise
``NotImplementedError`` before, or gave an answer without the case of an
isolated value of a parameter. Each antiderivative is checked by
differentiation, evaluated with mpmath at real, negative and complex points
(the radicals on their principal branches); each nonelementary verdict
names the theorem of the module docstrings it rests on."""
from __future__ import annotations

from typing import Final

from sympy_extras.core import I, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.function import diff
from sympy_extras.core.numbers import Integer
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import atan, exp, log, sqrt, tan
from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate

x = Symbol('x')
a = Symbol('a')
b = Symbol('b')
E: Final[Expr] = exp(x)
L: Final[Expr] = log(x)
T: Final[Expr] = tan(x)

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(-13, 10), Rational(23, 10),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I,
                              Rational(1, 2) + 4*I, Rational(5, 2) + I/3, -4 + I/5]


def _value(e: Expr, point: Expr) -> complex:
    found = numeric_value(e.subs(x, point), 100)
    assert found is not None, (e, point)
    return complex(found)


def _is_antiderivative(F: Expr, f: Expr) -> bool:
    """``F' == f`` at the points (the derivative symbolic, the values by
    mpmath at 100 bits)."""
    d = diff(F, x) - f
    for p in _POINTS:
        if abs(_value(d, p)) > 1e-15*(1 + abs(_value(f, p))):
            return False
    return True


def _check(f: Expr) -> Expr:
    """The elementary antiderivative of ``f`` by ``risch_integrate``,
    checked."""
    F = risch_integrate(f, x)
    assert not F.has(NonElementaryIntegral), (f, F)
    assert _is_antiderivative(F, f), (f, F)
    return F


def _nonelementary(f: Expr) -> NonElementaryIntegral:
    """``f`` proved nonelementary, the elementary part checked."""
    A, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral), (f, A, rest)
    if A != 0:
        assert _is_antiderivative(A, f - rest.function), (f, A, rest)
    return rest


def test_reducible_radicand() -> None:
    # B = log(x)**2 = Q**2: s = sqrt(B)/Q is locally constant (s**2 == 1),
    # and the integral of sqrt(B) is s times the one of log(x)
    assert _check(sqrt(L**2)) == (x*L - x)*sqrt(L**2)/L
    _check(4*sqrt((L + 2)**2)*L**2)
    _check(sqrt(x**2*(1 - L)**2)*x**2*L)
    # a part X*Q**j with s**j in front: the derivative of 3*x*tan(x)*s with
    # s = ((tan(x) - 1)**3)**(1/3)/(tan(x) - 1) and a nonelementary rest
    f = x*(3*T - 1)*((T - 1)**3)**Rational(1, 3)
    A, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral) and A != 0
    assert _is_antiderivative(A, f - rest.function)


def test_reducible_radicand_nonelementary() -> None:
    # sqrt(log(x)**2)/log(x)**2 = s/log(x) with s**2 == 1 constant on each
    # branch: the integral of 1/log(x) is not elementary (Liouville, the
    # logarithmic integral), so neither is s times it on any branch
    _nonelementary(sqrt(L**2)/L**2)
    # ((exp(x) + 3)**2)**(1/4) = s*sqrt(exp(x) + 3), s**4 == 1: the integral
    # of x*sqrt(exp(x) + 3) is not elementary (the Risch-Trager theorem of
    # the module docstring of radical_tower: a residue of the twisted
    # Hermite reduction is not constant)
    _nonelementary(-x*((E + 3)**2)**Rational(1, 4))
    _nonelementary(8*x*(x**3*T**3)**Rational(1, 3))


def test_constant_radical_of_odd_index() -> None:
    # 2**(1/3) is of degree 3 over QQ (Capelli): the integrand is a
    # combination of 1, 2**(1/3), 2**(2/3) with coefficients in the tower
    c = 2**Rational(1, 3)
    assert _check(c*x*E) == c*(x - 1)*E
    _check(diff(2*c*T**Rational(8, 3), x))
    _check(diff(3*3**Rational(1, 3)*x*exp(x)**Rational(4, 3), x))
    _check(diff((x + c)**2*sqrt(x + E), x))
    _check(diff(-3*2**Rational(2, 3)*x**2*exp(3*x)**Rational(1, 3), x))


def test_constant_radical_nonelementary() -> None:
    # f = 2**(1/3)*g: f is elementary if and only if g is (its conjugates
    # by the embeddings 2**(1/3) -> zeta*2**(1/3) are, and the Vandermonde
    # system of the module docstring of algebraic gives each part back);
    # (x*tan(x))**(2/3) has a nonconstant residue (radical_tower)
    _nonelementary(2**Rational(1, 3)*(x*T)**Rational(2, 3))
    _nonelementary((x + 2**Rational(1, 3))*sqrt(x + E))
    _nonelementary(2**Rational(1, 3)/(x + E)**Rational(1, 3))


def test_residue_units_by_hensel_lifting() -> None:
    # the unit w - p of the logarithmic part has p = log(x) - x*log(x) + ...
    # found by lifting the value of w at the place of the residue (Hensel)
    # or by truncating the expansion of w at infinity
    y = sqrt(x**2*L**2 + x**2 - 2*x*L + L**2)
    _check(diff(log((y - x*L)/(y + x*L)), x))
    y = sqrt(4*x**2*E**2 - 12*x*E**2 + 10*E**2 + 2*E + 1)
    _check(diff(log((y + 2*x*E - 3*E)/(y - 2*x*E + 3*E)), x))
    y = sqrt(x**2*L**2 + 6*x*L - 2*L**2 - 4*L + 7)
    _check(diff(-x*y*L**2 + log((y - x*L - 3)/(y + x*L + 3)), x))


def test_tan_orbits() -> None:
    # the places t = I and t = -I of tan split in K(y) when the radicand
    # has a square leading coefficient there: units w - p from them
    y = sqrt(x**2 + T**2 + 1)
    _check(diff(2*x*y*T**2 + atan(y/x), x))
    _check(diff((3*T**2 + 2)*y + log(y - 1), x))
    y = sqrt(x**2*T**2 + x**2 + 1)
    _check(diff(x/y + log(y - x - 1), x))
    _check(diff(3*x*y**3 + atan(y), x))
    y = sqrt(x*T**2 + x + 1)
    _check(diff((x*T + 3*x)*y + log(y - T), x))


def test_gaussian_square_root() -> None:
    # the radicand is I at t = I: its square root (1 + I)/sqrt(2) is in
    # QQ(I, sqrt(2)), found exactly
    y = sqrt((x + 1)*(T**2 + 1) + T)
    _check(diff((x + 2)/y + atan(y), x))


def test_cube_root_logarithms() -> None:
    # w = (x*log(x) + 3*x)**(1/3): the logarithmic part is a sum over the
    # conjugates zeta**k*w - x with zeta = exp(2*pi*I/3)
    w = (x*L + 3*x)**Rational(1, 3)
    _check(diff(2*w*L + log(w - x), x))
    _check(diff(log((-2*x + L)**Rational(1, 3) - 1) + (-2*x + L)**Rational(2, 3)*L**2, x))
    w = (3*x*L + L**2)**Rational(1, 3)
    _check(diff(log(w - x) + 1/w, x))


def _first_case(F: Expr) -> tuple[Expr, Boolean]:
    """The expression and the condition of the first case of ``F``."""
    assert isinstance(F, Piecewise), F
    first = F.args[0]
    assert isinstance(first, ExprCondPair)
    return first.expr, first.cond


def _check_cases(F: Expr, f: Expr, values: list[dict[Symbol, Expr]]) -> None:
    """Each branch of the Piecewise ``F`` is an antiderivative of ``f`` at
    the values of the parameters."""
    assert isinstance(F, Piecewise), F
    for values_ in values:
        for pair in F.args:
            assert isinstance(pair, ExprCondPair)
            if pair.cond.subs(values_) == True:
                assert _is_antiderivative(pair.expr.subs(values_), f.subs(values_)), (F, values_)
                break


def test_parameter_cases() -> None:
    # a = 0 makes the radicand constant: the generic answer has log(0)
    # there, the case is the integral of sqrt(b)
    f = sqrt(a*E + b)
    F = risch_integrate(f, x)
    assert _first_case(F) == (sqrt(b)*x, Eq(a, 0)), F
    _check_cases(F, f, [{a: Integer(0), b: Integer(3)}, {a: Integer(2), b: Integer(3)},
                        {a: Integer(-1), b: Rational(1, 2)}])
    f = (1 + x)/(x*sqrt(1 + a*x*E))
    F = risch_integrate(f, x)
    assert _first_case(F) == (x + L, Eq(a, 0)), F
    _check_cases(F, f, [{a: Integer(0)}, {a: Integer(5)}])
    # the Moebius radicand a*x + b is constant at a = 0
    f = sqrt(a*x + b)
    F = risch_integrate(f, x)
    assert _first_case(F) == (sqrt(b)*x, Eq(a, 0)), F
    # a value where the generic answer still holds gets no case
    assert risch_integrate(E/sqrt(E + a), x) == 2*sqrt(E + a)


def test_units_of_a_partial_basis() -> None:
    # the units found need not span the eigenspace of the free orbits; tried
    # anyway, they give the antiderivative (checked), while no solution is
    # refused rather than called nonelementary.
    # y**2 = -2*t**4 + ... (t = log(x)): the place at infinity splits
    # (-2 = (I*sqrt(2))**2) but no unit y - p is found there (a curve of
    # genus one over QQ(x)); the residue unit is enough
    y = sqrt((L + 2)**2 - 2*(x + L**2)**2)
    _check(diff(log((y - L - 2)/(y + L + 2)), x))
    # w**3 = x*t + 2 (t = exp(x)): the place t = 0 splits, with the values
    # 2**(1/3)*zeta**k of w, not in the field of the tower
    w = (x*E + 2)**Rational(1, 3)
    _check(diff(x*w**2*exp(2*x) + log(w - x), x))


def test_reducible_radicand_with_a_radical_below() -> None:
    # x*log(x)**2 = R*Q**2 with R = x not a square: sqrt(x*log(x)**2) is
    # s*log(x)*sqrt(x), s**2 == 1, and sqrt(x) is removed by algebraic
    _check(sqrt(x*L**2))
    _check(sqrt(x*L**2)/(x*L))
    # s*sqrt(x)*log(x)*exp(x): the integral of sqrt(x)*log(x)*exp(x) is not
    # elementary (the change of variable u = sqrt(x) of algebraic, then the
    # Risch algorithm in u), so neither is the integrand on every branch
    _nonelementary(sqrt(x*L**2)*E)
    # (x*(exp(x) + 1)**3)**(1/3) = s*(exp(x) + 1)*x**(1/3): the part
    # 3*x**(4/3)/4 is elementary, x**(1/3)*exp(x) is not
    rest = _nonelementary((x*(E + 1)**3)**Rational(1, 3))
    assert rest.function.has(E)
