"""Exponentials and tangents over an algebraic base, integration round 30
(2026-12-30), task E1 (:mod:`..algebraic_exponential`).

Every integrand here made ``risch_integrate`` raise ``NotImplementedError``
before. Each antiderivative is checked by differentiation, evaluated with
mpmath at real points (on both sides of -1 and 1: the cuts of ``atanh``),
negative and complex points; each nonelementary verdict cites the theorem
it rests on."""
from __future__ import annotations

from typing import Final

from sympy_extras.core import I, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import acoth, atan, atanh, cot, exp, log, sin, sinh, sqrt, tan
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate, risch_integrate_separate

x = Symbol('x')

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(-13, 10), Rational(23, 10), Rational(-1, 5),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I,
                              Rational(5, 2) + I/3, -4 + I/5]

#: the curve of genus one of the tangents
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


# Radicals hidden in transcendental functions

def test_exponentials_of_rational_multiples_of_atanh() -> None:
    # exp(q*atanh(x)) for q not an integer raised NotImplementedError
    # ("Cannot integrate over algebraic extensions"); w = exp(atanh(x)/2) is
    # a root of y**4 = (1 + x)/(1 - x), integrated with the principal root
    # in its place and written back with w (a conjugate of that root): the
    # checks at 23/10 and -13/10 are on the cuts of atanh
    F = _check(exp(atanh(x)/2))
    assert F.has(exp(atanh(x)/2))
    # the powers w**k, k >= 4, reduced by w**4 = (1 + x)/(1 - x), and the
    # algebraic part collected in the powers of w: (x**2/2 + x/4 - 3/4)*w
    F = _check(x*exp(atanh(x)/2))
    assert not F.has(exp(5*atanh(x)/2))
    assert F.has((x**2/2 + x/4 - Rational(3, 4))*exp(atanh(x)/2))
    _check(exp(atanh(x)/2)/x)
    _check(exp(atanh(x)/3))
    _check(exp(3*atanh(x)/2)/(1 + x))
    _check(exp(1 + atanh(x)/2))
    # u = x**2: one radicand of a rational function, not a Moebius one
    _check(x*exp(atanh(x**2)/2))


def test_exponentials_of_acoth() -> None:
    # exp(2*acoth(u)) = (u + 1)/(u - 1): exp(acoth(x)) and exp(acoth(x)/2)
    # raised NotImplementedError
    _check(exp(acoth(x)))
    F = _check(exp(acoth(x)/2))
    assert F.has(exp(acoth(x)/2))


def test_tangents_of_half_arc_tangents() -> None:
    # tan(atan(x)/2) = x/(1 + sqrt(1 + x**2)) off the cuts: these raised
    # NotImplementedError ("tan(_t0/2) is algebraic of degree 2")
    _check(tan(atan(x)/2))
    _check(cot(atan(x)/2))
    _check(tan(3*atan(x)/2))
    _check(x*tan(atan(x**2)/2))
    # exp(I*atan(x)) = (1 + I*x)/sqrt(1 + x**2)
    _check(exp(I*atan(x)))


def test_exponential_of_atanh_has_no_constant_offset() -> None:
    # the task named an answer with the constant -2*I*log(sqrt(2)); it is
    # not reproduced (master 6f677ebd): the answer is real on (-1, 1)
    F = _check(exp(atanh(x)))
    assert not F.has(I)


# Normal denominators in the tangent: cot(V), 1/(tan(V) + 1)

def test_cotangent() -> None:
    # 2*V'/(3*tan(V)), V = sqrt(x**3 + 1): the residue of the simple part at
    # tan(V) = 0 is the constant 2/3 (Rothstein-Trager); it raised
    # NotImplementedError ("Couldn't find an elementary transcendental
    # extension")
    F = _check(x**2*cot(Y)/Y)
    assert F.has(tan(Y))
    # the Hermite reduction: cot(V)**2 V'
    _check(x**2*cot(Y)**2/Y)
    # cot(V): the residue at tan(V) = 0 is 1/V' = 2*sqrt(x**3 + 1)/(3*x**2),
    # not a constant: not elementary (Bronstein, Theorem 5.6.1, the residue
    # criterion; tan(V) is a monomial over the curve, Theorem 5.10.1)
    assert _nonelementary(cot(Y)) == cot(Y)


def test_tangent_plus_one() -> None:
    # x**2/(sqrt(x**3 + 1)*(tan(V) + 1)): the residue at tan(V) = -1 is 1/3
    _check(x**2/(Y*(tan(Y) + 1)))
    _check(diff(x/(tan(Y) + 1)**2, x) + x**2/(Y*(tan(Y) + 1)))
    # 1/(tan(V) + 1): the residue 1/(2 V') is not constant
    assert _nonelementary(1/(tan(Y) + 1)) == 1/(tan(Y) + 1)


def test_tangent_rational_functions() -> None:
    T = tan(Y)
    # derivatives of rational functions of tan(V) and of logarithms of
    # polynomials in it, with coefficients on the curve
    _check(diff(log(T + x), x))
    _check(diff(T/(T**2 - x), x))
    _check(diff(log(T**2 + x) + T**2/(T + Y), x))
    # a normal and a special part together
    _check(x**2*T/(Y*(T + 1)*(1 + T**2)))
    # the simple part integrated, the polynomial part not (tan(V) alone has
    # no elementary integral: r1/(2 V') is not constant)
    rest = _nonelementary(x**2*cot(Y)/Y + T)
    assert rest.has(T) and not rest.has(cot(Y))


# A tangent together with exponentials

def test_tangent_with_exponentials() -> None:
    T = tan(Y)
    # D(b e^W) = (Db + W' b) e^W with b a polynomial in tan(V): these raised
    # NotImplementedError ("Couldn't find an elementary transcendental
    # extension")
    assert _check(diff(T*exp(x), x)) == T*exp(x)
    _check(diff((T**2 + x)*exp(Y), x))
    _check(diff((T**3*Y + x*T)*exp(x*Y), x))
    # with sinh and cosh, written back with them
    F = _check(diff(T*sinh(x), x))
    assert F.has(sinh(x)) and not F.has(exp(x))
    # the component without exponential through the tangent's algorithm
    _check(diff(T*exp(x), x) + x**2*cot(Y)/Y)
    # Db + W' b has degree deg(b) + 1 in tan(V) (the leading coefficient
    # n V' b_n), or 0 for b in E: a = tan(V) of degree 1 has no solution
    # (Bronstein, section 6.5; e^W a monomial over E(tan V))
    assert _nonelementary(exp(x)*T) == exp(x)*T
    _nonelementary(x**2*exp(Y)*T/Y)
    # degree 2: b = b_1 tan(V) with b_1 = 1/V', and the coefficient of
    # tan(V), b_1' + b_1 = 0, fails
    _nonelementary(exp(x)*T**2)
    # an exponential part integrated, the tangent alone not
    rest = _nonelementary(x**2*exp(Y)/Y + T)
    assert rest == T


# Logarithms in the coefficients of the exponentials

def test_exponentials_with_logarithms() -> None:
    # these raised NotImplementedError ("Couldn't find an elementary
    # transcendental extension"): b' + W' b = a over E[log(x), ...], from
    # the top degree down, one Risch differential equation on the curve per
    # coefficient
    assert _check(diff(log(x)*exp(Y), x)) == log(x)*exp(Y)
    _check(diff((log(x)**2 + x*log(x + 1))*exp(Y), x))
    _check(diff(log(x)*exp(sqrt(x)), x))
    # sines and sinh, written back with them
    assert _check(diff(log(x)*sin(Y), x)) == log(x)*sin(Y)
    assert _check(diff(log(x)*sinh(Y), x)) == log(x)*sinh(Y)
    # the component without exponential through the primitive case
    _check(diff(log(x)*exp(Y), x) + log(x))
    # log(x)*exp(sqrt(x**3 + 1)): b = b_1 log(x) + b_0 with b_1' + W' b_1 =
    # 1 without solution on the curve (as for exp(sqrt(x**3 + 1))): not
    # elementary (Liouville's theorem over E(log(x)), Bronstein section
    # 5.9; e^W a monomial over it, the primitive monomials having no
    # special polynomials)
    assert _nonelementary(log(x)*exp(Y)) == log(x)*exp(Y)
    _nonelementary(log(x)*exp(sqrt(x)))
    # the exponential part integrated, log(x)/sqrt(x**3 + 1) not (Trager)
    rest = _nonelementary(diff(log(x)*exp(Y), x) + log(x)/Y)
    assert rest == log(x)/Y


def test_dependent_logarithms_are_refused() -> None:
    # log(x) and log(x**2) are dependent: not a tower of two monomials
    from sympy_extras.integrals.risch.algebraic_exponential import integrate_algebraic_exponential
    assert integrate_algebraic_exponential(log(x)*log(x**2)*exp(Y), x) is None


# Parameters

_a = Symbol('a')
_b = Symbol('b')

#: values of the parameters the antiderivatives are checked at
_VALUES: Final[list[dict[Symbol, Expr]]] = [{_a: Rational(3, 7), _b: Rational(-5, 3)},
                                            {_a: Rational(-2), _b: Rational(1, 2)}]


def _check_parametric(f: Expr) -> Expr:
    """The elementary antiderivative of ``f`` with parameters, checked at
    the values of :data:`_VALUES`."""
    F = risch_integrate(f, x)
    assert not F.has(NonElementaryIntegral), (f, F)
    for values in _VALUES:
        assert _is_antiderivative(F.subs(values), f.subs(values)), (f, F, values)
    return F


def test_exponentials_with_parameters() -> None:
    # these raised NotImplementedError: the Risch differential equations
    # solved on the curve over the field Q(a, b) of the parameters (generic
    # values, docs/conventions.md)
    assert _check_parametric(diff((x + _a)*exp(_a*Y), x)) == (x + _a)*exp(_a*Y)
    _check_parametric(diff(Y*exp(_a*x + Y)/(_a + 1), x))
    assert _check_parametric(x**2*exp(_a*Y)/Y) == 2*exp(_a*Y)/(3*_a)
    _check_parametric(diff(exp(_a*sqrt(x + _b)), x))
    _check_parametric(exp(sqrt(x + _a)))
    _check_parametric(diff(_a*Y*sinh(_b*Y), x))
    # exp(a*sqrt(x**3 + 1)): b' + a Y' b = 1 has no solution on the curve
    # over Q(a), so no elementary integral for generic a (Liouville's
    # theorem over the constants Q(a), Bronstein section 5.9; at a = 0 the
    # integral is x)
    A, rest = risch_integrate_separate(exp(_a*Y), x)
    assert A == 0 and isinstance(rest, NonElementaryIntegral)
    # the exponential part integrated, exp(a)*x/sqrt(x**3 + 1) not
    # (Trager, a constant factor exp(a))
    f = diff(exp(_a*Y), x) + exp(_a)*x/Y
    A, rest = risch_integrate_separate(f, x)
    assert A == exp(_a*Y)
    assert isinstance(rest, NonElementaryIntegral) and rest.function == exp(_a)*x/Y
