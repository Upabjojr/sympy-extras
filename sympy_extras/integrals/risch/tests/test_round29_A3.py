"""Exponentials and tangents over an algebraic base
(:mod:`..algebraic_exponential`, integration round of 2026-12-29, task A3).

Every integrand on a curve of genus one or more here made ``risch_integrate``
raise ``NotImplementedError`` ("Couldn't find an elementary transcendental
extension") before. Each antiderivative is checked by differentiation,
evaluated with mpmath at real, negative and complex points; each
nonelementary verdict rests on the theorem of the module docstring:
``f = a_0 + sum a_V exp(V)`` has an elementary integral exactly when every
``b' + V' b = a_V`` has a solution ``b`` in the function field ``E`` and
``a_0`` has an elementary integral over ``E`` (Bronstein, *Symbolic
Integration I*, sections 5.1 and 5.9, Liouville's theorem with the monomials
``exp(V)``), the pole bounds of the solutions being exact (``dV`` has no
simple pole); for ``tan(V)`` the polynomial reduction and the criterion of
``IntegrateHypertangentPolynomial`` (Bronstein, section 5.10)."""
from __future__ import annotations

from typing import Final, Optional

from pytest import raises

from sympy_extras.core import E, I, Integer, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import atanh, cos, cosh, exp, log, sin, sinh, sqrt, tan
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.polys.functionfields import Element, function_field
from sympy_extras.polys.puiseux import RATIONALS, Number
from sympy_extras.integrals.risch.algebraic_exponential import integrate_algebraic_exponential, solve_rde_on_curve
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(-13, 10), Rational(23, 10),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I,
                              Rational(5, 2) + I/3, -4 + I/5]

#: the curve of genus one of most examples
Y: Final[Expr] = sqrt(x**3 + 1)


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


def _same(F: Expr, G: Expr) -> bool:
    """``F == G`` at the points."""
    return all(abs(_value(F - G, p)) < 1e-15*(1 + abs(_value(G, p))) for p in _POINTS)


def _check(f: Expr) -> Expr:
    """The elementary antiderivative of ``f``, checked."""
    F = risch_integrate(f, x)
    assert not F.has(NonElementaryIntegral), (f, F)
    assert _is_antiderivative(F, f), (f, F)
    return F


def _nonelementary(f: Expr) -> Expr:
    """``f`` proved nonelementary, the elementary part checked; the part left."""
    A, rest = risch_integrate_separate(f, x)
    assert isinstance(rest, NonElementaryIntegral), (f, A, rest)
    if A != 0:
        assert _is_antiderivative(A, f - rest.function), (f, A, rest)
    return rest.function


# The Risch differential equation on the curve

def _rde(F: Expr, v: Expr, a_: Expr) -> Optional[Element[Number]]:
    Ef = function_field(F, x, y, RATIONALS)
    basis = Ef.normal_basis()
    orders = Ef.pole_orders_at_infinity(basis)
    return solve_rde_on_curve(Ef, basis, orders, Ef.element(v).derivative(), Ef.element(a_))


def test_rde_recovers_solutions_with_poles() -> None:
    # b' + v' b = a for b with poles at unramified finite places, at the
    # ramified places above the roots of x**3 + 1, at infinity, and with v
    # having poles at finite places: the bounds Q = gcd(d_a, d_a') and
    # max(0, k_a + 1) contain them, and the solution is unique
    F = y**2 - x**3 - 1
    for v, b in [(y, y/(x - 1)**2), (y, 1/y), (y, x**4 + 1/y**3), (y + 1/(x - 2), x/y**3 + x**4),
                 (y/x**2, x/y**3 + x**4 + y/x**5)]:
        Ef = function_field(F, x, y, RATIONALS)
        basis = Ef.normal_basis()
        orders = Ef.pole_orders_at_infinity(basis)
        V = Ef.element(v)
        B = Ef.element(b)
        found = solve_rde_on_curve(Ef, basis, orders, V.derivative(), B.derivative() + V.derivative()*B)
        assert found == B, (v, b, found)
    # a curve of degree three and one of degree four
    for F, v, b in [(y**3 - x**2 - 1, y**2 + 1/x, x/(x - 1)**2 + y**2/x**3),
                    (y**4 - x**3 + x, y + x, y**3/(x**2 + 1)**2 + 7)]:
        Ef = function_field(F, x, y, RATIONALS)
        basis = Ef.normal_basis()
        orders = Ef.pole_orders_at_infinity(basis)
        V = Ef.element(v)
        B = Ef.element(b)
        assert solve_rde_on_curve(Ef, basis, orders, V.derivative(), B.derivative() + V.derivative()*B) == B


def test_rde_without_solution() -> None:
    # x*exp(sqrt(x**3 + 1)), exp(x)/sqrt(x**3 + 1), exp(x)*sqrt(x): no b in Ef
    assert _rde(y**2 - x**3 - 1, y, x) is None
    assert _rde(y**2 - x**3 - 1, x, 1/y) is None
    assert _rde(y**2 - x, x, y) is None
    # exp(sqrt(x)): b = 2*sqrt(x) - 2
    found = _rde(y**2 - x, y, Integer(1))
    assert found is not None and found.as_expr() == 2*y - 2


# Exponentials of algebraic functions

def test_task_examples() -> None:
    # exp(sqrt(x**2 + 1))*x/sqrt(x**2 + 1) is the derivative of
    # exp(sqrt(x**2 + 1)): the Euler substitution wrote it as
    # exp(x + sqrt(x**2 + 1) - ((x + sqrt(x**2 + 1))**2 - 1)/(2*(x + sqrt(x**2 + 1))))
    assert risch_integrate(exp(sqrt(x**2 + 1))*x/sqrt(x**2 + 1), x) == exp(sqrt(x**2 + 1))
    # b' + x/sqrt(x**2 + 1) b = 1 has no solution on the conic
    _nonelementary(exp(sqrt(x**2 + 1)))
    # exp(x**(1/3) + sqrt(x)): with t = x**(1/6), b' + (2t + 3t**2) b = 6t**5
    # has no polynomial solution
    _nonelementary(exp(x**Rational(1, 3) + sqrt(x)))
    # x*exp(sqrt(x**3 + 1)) raised NotImplementedError: genus one, no solution
    assert _nonelementary(x*exp(Y)) == x*exp(Y)
    # exp(sqrt(x))/sqrt(x**3 + 1): the curve of sqrt(x) and sqrt(x**3 + 1)
    _nonelementary(exp(sqrt(x))/Y)
    _nonelementary(exp(x)/Y)


def test_genus_one_elementary() -> None:
    # these raised NotImplementedError ("Couldn't find an elementary
    # transcendental extension"): the exponent sqrt(x**3 + 1) on a curve of
    # genus one
    assert _check(3*x**2*exp(Y)/(2*Y)) == exp(Y)
    _check(x**2*Y*exp(Y))
    _check(x**2*exp(Y))
    _check(x**2*exp(2*Y)/Y)
    _check(x**2*exp(-Y)*(x**3 + 2))
    _check(diff(exp(Y)*(x/Y + x**4), x))
    _check(diff(exp(Y/x**2)*(x/Y**3 + x**4 + Y/x**5), x))
    # an exponent with a pole at a finite place
    _check(diff(exp(Y + 1/(x - 2))*x/Y, x))
    # a cube root and a fourth root
    _check(diff(exp((x**2 + 1)**Rational(1, 3))*x*(x**2 + 1)**Rational(1, 3), x))
    _check(diff(exp(x + (x**3 + x + 1)**Rational(1, 4))*(x**3 + x + 1)**Rational(-1, 4), x))


def test_several_radicals_and_nested() -> None:
    # several radicands, after the changes of variable of algebraic.py
    _check(diff(exp(sqrt(x) + sqrt(x + 1))/(sqrt(x) + sqrt(x + 1)), x))
    _check(diff(exp(x*sqrt(x + 1))*sqrt(x)*Y, x))
    _check(diff(exp(sqrt(sqrt(x) + 1))*x, x))


def test_exponential_components() -> None:
    # the components of the exponents apart: one elementary, one not
    A, rest = risch_integrate_separate(x**2 + x*exp(Y), x)
    assert A == x**3/3 and rest == NonElementaryIntegral(x*exp(Y), x)
    # the component without exponential: x/sqrt(x**3 + 1) is not elementary
    # (Trager's algorithm on the elliptic curve)
    assert _nonelementary(x**2*exp(Y) + x/Y) == x/Y
    # two exponents, both elementary
    _check(x**2*exp(Y) + 3*x**2*exp(-2*Y)/Y)
    # exponents differing by a constant: exp(sqrt(x**3 + 1) + 1) and
    # exp(sqrt(x**3 + 1)) (the first reaches the algorithm as
    # E*exp(sqrt(x**3 + 1)): E is exp(1), not a constant of the field)
    _check(x**2*exp(Y + 1) + x**2*Y*exp(Y))
    # the algebraic part in pieces by the constants exp(c): one piece not
    # elementary, the integral is not
    A, rest = risch_integrate_separate(E*x/Y + x**2 + x**2*exp(Y), x)
    assert rest == NonElementaryIntegral(E*x/Y, x) and _is_antiderivative(A, x**2 + x**2*exp(Y))
    # two pieces not elementary, with the coefficients E and 1: not decided
    with raises(NotImplementedError):
        risch_integrate(E*x/Y + x/Y + x**2*exp(Y), x)


def test_sines_and_cosines() -> None:
    # through exp(I*sqrt(x**3 + 1)), written back with cos and sin
    F = _check(x**2*sin(Y))
    assert not F.has(I)
    assert _check(x**2*cos(Y)/Y) == 2*sin(Y)/3
    F = _check(x**2*sin(Y)**2/Y)
    assert not F.has(I)
    _check(x**2*exp(Y)*sin(Y))
    _check(diff(x*cos(x*Y), x))
    # b' + I*w' b = a without solution
    _nonelementary(sin(Y))
    _nonelementary(x*cos(Y))


def test_hyperbolic_functions() -> None:
    F = _check(x**2*sinh(Y))
    assert F.has(Cosh) and F.has(Sinh) and not F.has(exp(Y))
    _check(x**2*cosh(Y)*sinh(Y))
    _nonelementary(x*sinh(Y))


def test_tangents() -> None:
    # tan(sqrt(x**3 + 1))*x**2/sqrt(x**3 + 1): r1/(2 V') = 1/3 is a constant
    assert _check(x**2*tan(Y)/Y) == log(tan(Y)**2 + 1)/3
    _check(x**2*tan(Y)**2/Y)
    _check(diff(tan(Y)**3 + x*tan(Y), x))
    # tan(sqrt(x**3 + 1)): r1/(2 V') = sqrt(x**3 + 1)/(3*x**2) is not constant
    assert _nonelementary(tan(Y)) == tan(Y)
    # tan(sqrt(x)) (a change of variable before, the same verdict)
    _nonelementary(tan(sqrt(x)))
    # the polynomial part integrated, the rest not elementary
    rest = _nonelementary(x**2*tan(Y)**2/Y + tan(Y))
    assert rest.has(tan(Y))


def test_tangent_denominators() -> None:
    # the powers of 1 + tan(V)**2 below: the equations c' - 2 i j V' c =
    # N(i)/(2i)**j at t = i (IntegrateHypertangentReduced)
    T = tan(Y)
    _check(x**2/(Y*(1 + T**2)))
    assert _same(_check(x**2*T/(Y*(1 + T**2))), -1/(3*(T**2 + 1)))
    assert _same(_check(diff(x/(1 + T**2), x)), x/(T**2 + 1))
    _check(diff(Y*T/(1 + T**2)**2, x))
    _check(diff((x*T + Y)/(1 + T**2)**3, x) + x**2*T/Y)
    _check(x**2*T**3/(Y*(1 + T**2)))
    # cos(V)**2 = 1/(1 + tan(V)**2): c' - 2 i V' c = 1/(2i) has no solution
    _nonelementary(1/(1 + T**2))
    _nonelementary(T/(1 + T**2))
    # the polynomial part not elementary, the proper part integrated
    F, rest = risch_integrate_separate(diff(T**3 + x/(1 + T**2), x) + T, x)
    assert rest == NonElementaryIntegral(T, x) and _is_antiderivative(F, diff(T**3 + x/(1 + T**2), x))


def test_exponentials_of_atanh() -> None:
    # exp(k*atanh(u)) is (1 + u)**(k/2)*(1 - u)**(-k/2) at every point: they
    # raised NotImplementedError ("Cannot integrate over algebraic
    # extensions", the differential extension)
    _check(exp(atanh(x)))
    _check(x*exp(atanh(x**2)))
    _check(exp(atanh(x))/(1 + x))
    _check(exp(-atanh(x)))
    # other rational multiples were refused here (roots of index 4, 6 of two
    # radicands); round 30 (test_round30_E1.py) integrates them
    _check(exp(atanh(x)/2))


def test_not_handled() -> None:
    # parameters, logarithms, denominators which are not monomials, a
    # cotangent: no answer here (NotImplementedError from risch_integrate)
    assert integrate_algebraic_exponential(exp(a*Y), x) is None
    assert integrate_algebraic_exponential(log(x)*exp(Y), x) is None
    assert integrate_algebraic_exponential(1/(exp(Y) + 1), x) is None
    # (1/tan(Y) and 1/(tan(Y) + 1) are integrated since round 30: the
    # residue criterion proves them not elementary, test_round30_E1.py)
    assert integrate_algebraic_exponential(exp(x)*tan(Y), x) is None
    # no radical: the transcendental algorithm's
    assert integrate_algebraic_exponential(x*exp(x), x) is None
    with raises(NotImplementedError):
        risch_integrate(1/(exp(Y) + 1), x)


def test_stages() -> None:
    # one plain radicand before the changes of variable, several after
    assert integrate_algebraic_exponential(x*exp(Y), x, 'first') is not None
    assert integrate_algebraic_exponential(x*exp(Y), x, 'last') is None
    f = exp(sqrt(x) + sqrt(x + 1))
    assert integrate_algebraic_exponential(f, x, 'first') is None
    assert integrate_algebraic_exponential(f, x, 'last') is not None
