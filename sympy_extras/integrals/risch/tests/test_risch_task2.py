"""Principal parts and derivatives at the special primes of a tower (task 2
of the Risch work): :func:`laurent_series` in ``t`` for every square-free
``F``, :func:`recognize_derivative` at normal primes of any order and at the
special primes of ``exp`` and ``tan``, the sums over the roots of
:func:`residue_reduce`, and :func:`integrate_hypertangent_polynomial` with
``sqrt(-1)`` in the field.

The principal parts are checked against SymPy's ``apart`` and ``series``
(independent implementations); the derivatives are built as ``Dg`` plus a
polynomial (True by construction), the negative answers come with the
argument in a comment."""
from __future__ import annotations

from typing import Union

import mpmath
import sympy
from pytest import raises

from sympy_extras.core import I
from sympy_extras.core.symbol import Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import log, tan
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral, derivation,
    integrate_hypertangent, integrate_hypertangent_polynomial, integrate_hypertangent_reduced, laurent_series,
    recognize_derivative, recognize_log_derivative, residue_reduce, residue_reduce_derivation, risch_integrate,
    _residue_derivation_element)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
from sympy_extras.interop import to_sympy

x, t, z = Symbol('x'), Symbol('t'), Symbol('z')
sx, st = sympy.Symbol('x'), sympy.Symbol('t')


def P(e: Union[Expr, int], gen: Expr = t) -> TowerPoly:
    return TowerPoly.from_expr(e, gen)


def DE_of(Dt: Union[Expr, int]) -> DifferentialExtension:
    """``Q(x, t)`` with ``Dx == 1`` and ``Dt == Dt``."""
    return DifferentialExtension.manual([P(1, x), P(Dt)])


def sp(p: TowerPoly) -> sympy.Expr:
    found = to_sympy(p.as_expr())
    assert isinstance(found, sympy.Expr)
    return found


def D(ga: TowerPoly, gd: TowerPoly, DE: DifferentialExtension) -> tuple[TowerPoly, TowerPoly]:
    """``D(ga/gd)`` as a fraction."""
    return (gd*derivation(ga, DE) - ga*derivation(gd, DE)).cancel(gd**2, include=True)


def add(f: tuple[TowerPoly, TowerPoly], g: tuple[TowerPoly, TowerPoly]) -> tuple[TowerPoly, TowerPoly]:
    return (f[0]*g[1] + g[0]*f[1]).cancel(f[1]*g[1], include=True)


def check_principal_part(a: TowerPoly, d: TowerPoly, F: TowerPoly, n: int, DE: DifferentialExtension,
                         roots: list[sympy.Expr]) -> None:
    """The output of laurent_series against SymPy: ``delta`` is the sum of
    the terms of ``apart`` (over the roots) with a pole at a zero of ``F``,
    and ``H_j(alpha)`` the Taylor coefficients of ``(t - alpha)**n*a/d``."""
    delta_a, delta_d, H = laurent_series(a, d, F, n, DE)
    f = sp(a)/sp(d)
    # the principal part: f - delta has no pole at the zeros of F, and delta is
    # proper with the denominator F**n
    rest = sympy.cancel(f - sp(delta_a)/sp(delta_d))
    assert sympy.gcd(sympy.denom(rest), sp(F)).is_number
    assert sympy.degree(sp(delta_a), st) < sympy.degree(sp(F), st)*n
    assert sympy.rem(sp(F)**n, sp(delta_d), st) == 0
    assert len(H) == n
    for alpha in roots:
        g = sympy.cancel(f*(st - alpha)**n)
        taylor = sympy.series(g, st, alpha, n).removeO()
        for j in range(n):
            coefficient = sympy.expand(taylor.subs(st, st + alpha)).coeff(st, j)
            assert sympy.simplify(sp(H[j]).subs(st, alpha) - coefficient) == 0, (alpha, j)


def test_laurent_series_uses_the_derivative_in_t() -> None:
    # The principal part of t/(t - 2)**2 == 2/(t - 2)**2 + 1/(t - 2) at 2 does not
    # depend on the derivation; with t == log(x) the old code differentiated with
    # D (Dt == 1/x) and returned (3*t*x + 2*x**2 - 6*x)/(t - 2)**2 and H == [t*x**2,
    # t*x + x], and with t == tan(x) the principal part of (3 - 4*t)/(t - 2)**2 was
    # -1/(5*(t - 2)**2)
    DE = DE_of(1/x)
    assert laurent_series(P(t), P((t - 2)**2), P(t - 2), 2, DE) == \
        (P(t), P((t - 2)**2), [P(t), P(1)])
    DE = DE_of(t**2 + 1)
    delta_a, delta_d, H = laurent_series(P(3 - 4*t), P((t - 2)**2), P(t - 2), 2, DE)
    assert (delta_a, delta_d) == (P(3 - 4*t), P((t - 2)**2))
    assert [h.eval(2) for h in H] == [RationalFunction.from_int(-5), RationalFunction.from_int(-4)]
    check_principal_part(P(x*t**2 + 1), P((t - x)**2*(t + 1)), P(t - x), 2, DE_of(1/x), [sx])


def test_laurent_series_at_special_primes() -> None:
    # t == exp(x): the special prime t (this used to raise NotImplementedError)
    DE = DE_of(t)
    assert laurent_series(P(1), P(t**2*(t - 1)), P(t), 2, DE) == \
        (P(-t - 1), P(t**2), [P(-1), P(-1)])
    check_principal_part(P(x*t + 1), P(t**3*(t - x)), P(t), 3, DE, [sympy.Integer(0)])
    # t == tan(x): the special prime t**2 + 1, whose zeros are +-I
    DE = DE_of(t**2 + 1)
    check_principal_part(P(t**3 + x), P((t**2 + 1)**2*(t - 1)), P(t**2 + 1), 2, DE, [sympy.I, -sympy.I])
    check_principal_part(P(x*t), P((t**2 + 1)**3), P(t**2 + 1), 3, DE, [sympy.I, -sympy.I])


def test_laurent_series_at_irrational_and_complex_zeros() -> None:
    # the principal parts at all the zeros of F (the old code only kept the
    # rational zeros: delta was 0 for t**2 - 2 and t**2 + 1)
    DE = DE_of(1)
    delta_a, delta_d, _ = laurent_series(P(1), P((t**2 - 2)*(t - 1)), P(t**2 - 2), 1, DE)
    # 1/((t**2 - 2)*(t - 1)) == (t + 1)/(t**2 - 2) - 1/(t - 1)
    assert (delta_a, delta_d) == (P(t + 1), P(t**2 - 2))
    check_principal_part(P(1), P((t**2 - 2)*(t - 1)), P(t**2 - 2), 1, DE, [sympy.sqrt(2), -sympy.sqrt(2)])
    check_principal_part(P(t + x), P((t**2 - x)**2), P(t**2 - x), 2, DE_of(1/x),
                         [sympy.sqrt(sx), -sympy.sqrt(sx)])


def test_laurent_series_needs_the_square_free_factor() -> None:
    DE = DE_of(t)
    raises(ValueError, lambda: laurent_series(P(1), P(t**4), P(t**2), 2, DE))
    raises(ValueError, lambda: laurent_series(P(1), P(t**3), P(t), 2, DE))
    assert laurent_series(P(1), P(t - 1), P(1), 1, DE) == (P(0), P(1), [])


def test_recognize_derivative_at_normal_primes_of_any_order() -> None:
    # t == log(x): the primes t + x (nonconstant zero) and t - 2 (constant zero);
    # these used to raise NotImplementedError
    DE = DE_of(1/x)
    g = add((P(x), P((t + x)**3)), (P(1), P((t - 2)**2)))
    f = add(D(g[0], g[1], DE), (P(x*t**2 + 1), P(1)))
    assert recognize_derivative(f[0], f[1], DE) is True
    # a simple pole at a normal prime is never removed by a derivative
    assert recognize_derivative(*add(f, (P(1), P(t + x))), DE) is False
    # 1/(t + x)**2 == D(-x/((x + 1)*(t + x))) - 1/((x + 1)**2*(t + x)): a simple pole remains
    assert recognize_derivative(P(1), P((t + x)**2), DE) is False
    # t == exp(x) and the normal prime t - 1: 1/(t - 1)**2 == -D(1/(t - 1)) - 1/(t - 1)
    DE = DE_of(t)
    assert recognize_derivative(P(1), P((t - 1)**2), DE) is False
    assert recognize_derivative(*D(P(1), P(t - 1), DE), DE) is True


def test_recognize_derivative_at_the_special_prime_of_exp() -> None:
    DE = DE_of(t)
    g = add(add((P(x), P(t**2)), (P(1), P(t + x))), (P(x*t), P(1)))
    f = add(D(g[0], g[1], DE), (P(t**2/x), P(1)))
    assert recognize_derivative(f[0], f[1], DE) is True
    # 1/(x*t**m): D(b/t**m) == (Db - m*b)/t**m and Db - m*b == 1/x has no
    # solution b in Q(x) (a pole of b of order j at a point gives a pole of
    # order j + 1 of Db, and a polynomial b gives a polynomial)
    for m in (1, 3):
        assert recognize_derivative(*add(f, (P(1), P(x*t**m))), DE) is False
    # t == exp(x**2): D(x/t) == (1 - 2*x**2)/t, and 1/t == exp(-x**2) is not
    # (Db - 2*x*b == 1 has no solution in Q(x))
    DE = DE_of(2*x*t)
    assert recognize_derivative(P(1 - 2*x**2), P(t), DE) is True
    assert recognize_derivative(P(1), P(t), DE) is False


def test_recognize_derivative_at_the_special_prime_of_tan() -> None:
    DE = DE_of(t**2 + 1)
    g = add(add((P(x*t), P((t**2 + 1)**2)), (P(1), P(t - x))), (P(t**3), P(1)))
    f = add(D(g[0], g[1], DE), (P(x*t), P(1)))
    assert recognize_derivative(f[0], f[1], DE) is True
    # cos(x)**4 == 1/(t**2 + 1)**2 == 3/8 + D(...) (its integral is 3*x/8 + sin(2*x)/4
    # + sin(4*x)/32, rational in tan(x) but for 3*x/8)
    assert recognize_derivative(P(1), P((t**2 + 1)**2), DE) is True
    # t/(x*(t**2 + 1)): the coupled system Dc - 2*d == 1/x, Dd + 2*c == 0, that is
    # Dy + 2*I*y == 1/x for y == c + I*d, has no solution in Q(I)(x)
    assert recognize_derivative(*add(f, (P(t), P(x*(t**2 + 1)))), DE) is False
    # Example 5.10.2 (t == tan(x/2)): sin(x)/x
    DE = DE_of((t**2 + 1)/2)
    assert recognize_derivative(P(2*t), P(x*(t**2 + 1)), DE) is False


def test_recognize_derivative_with_sqrt_minus_one_in_the_field() -> None:
    # k == Q(I)(x), t == tan(x): the special primes are t - I and t + I
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1)])
    # x/(t - I) == D((I*x/2 + 1/4)/(t - I)) + polynomial
    assert recognize_derivative(P(x), P(t - I), DE) is True
    g = add((P(I*x), P((t - I)**2)), (P(x), P(t + I)))
    assert recognize_derivative(*D(g[0], g[1], DE), DE) is True
    # 1/(x*(t - I)): Db - 2*I*b == 1/x has no solution in Q(I)(x)
    assert recognize_derivative(P(1), P(x*(t - I)), DE) is False
    assert recognize_derivative(*add(D(g[0], g[1], DE), (P(1), P(x*(t + I)))), DE) is False


def test_recognize_derivative_other_special_primes() -> None:
    # the special prime t + 1 of Dt == t + 1 (the 'other_linear' case),
    # handled since round 29, task R1 (NotImplementedError before):
    # D(-1/(2*(t + 1)**2)) == 1/(t + 1)**2, and Db - b == 1/x has no
    # solution in Q(x)
    DE = DE_of(t + 1)
    assert DE.case == 'other_linear'
    assert recognize_derivative(P(1), P((t + 1)**2), DE) is True
    assert recognize_derivative(P(1), P(x*(t + 1)), DE) is False
    # but its normal primes are: t + 1/x is not special (Dc - c + 1/x == 0 has no
    # solution c in Q(x)), and D(1/(t + 1/x)) == (1/x**2 - t - 1/x)/(t + 1/x)**2
    DE = DE_of(t + 1/x)
    assert recognize_derivative(P(1/x**2 - t - 1/x), P((t + 1/x)**2), DE) is True
    assert recognize_derivative(P(1), P((t + 1/x)**2), DE) is False


def test_residue_reduce_derivation_constant_roots() -> None:
    # the derivative of the logarithmic part of 1/(x*(t**2 - 2)), t == log(x)
    DE = DE_of(1/x)
    H, b = residue_reduce(P(1), P(x*(t**2 - 2)), DE, z=z)
    assert b is True
    assert _residue_derivation_element(H, DE, z) == RationalFunction.from_expr(1/(x*(t**2 - 2)))
    assert sympy.cancel(to_sympy(residue_reduce_derivation(H, DE, z)) - 1/(sx*(st**2 - 2))) == 0
    # A term whose roots are not constants is not one of residue_reduce(): the
    # derivative of x*log(t - x) is not x*D(t - x)/(t - x) == (1 - x)/(t - x)
    # (the old code returned that); with z == x + 1/t the summand has a pole
    # (this raised NotImplementedError)
    raises(ValueError, lambda: _residue_derivation_element([(P(z - x, z), P(t - z))], DE, z))
    raises(ValueError, lambda: residue_reduce_derivation([(P(z - x, z), P(t - z))], DE, z))
    raises(ValueError, lambda: _residue_derivation_element([(P(z**2 - x**2, z), P(t*(z - x) + 1))], DE, z))


def numeric_derivative_check(F: Expr, f: Expr) -> None:
    """``F' == f`` at real, negative and complex points, with mpmath."""
    Fs = sympy.lambdify(sx, to_sympy(F), 'mpmath')
    fs = sympy.lambdify(sx, to_sympy(f), 'mpmath')
    mpmath.mp.dps = 30
    for point in (mpmath.mpf('0.3'), mpmath.mpf('-1.2'), mpmath.mpc('0.4', '0.7'), mpmath.mpc('-0.9', '-0.2')):
        assert abs(mpmath.diff(Fs, point) - fs(point)) < mpmath.mpf(10)**-20


def test_integrate_hypertangent_polynomial_with_sqrt_minus_one() -> None:
    # The book assumes sqrt(-1) not in k; both claims hold when it is (see the
    # docstring): c == (x + I)/2 is not a constant, so (x + I)*tan(x) has no
    # elementary integral (neither has x*tan(x), Example 5.10.1)
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1)], Tfuncs=[tan])
    assert integrate_hypertangent_polynomial(P((x + I)*t), DE) == (P(0), P((x + I)/2))
    assert risch_integrate((x + I)*tan(x), x, rewrite_complex=False) == NonElementaryIntegral((x + I)*tan(x), x)
    # I*t**3 + t == D(I*t**2/2) + (1 - I)*t, and c == (1 - I)/2 is a constant
    assert integrate_hypertangent_polynomial(P(I*t**3 + t), DE) == (P(I*t**2/2), P((1 - I)/2))
    ans, rest, b = integrate_hypertangent(P(I*t**3 + t), P(1), DE)
    assert (b, rest) == (True, 0)
    assert sympy.expand(to_sympy(ans - (I*tan(x)**2/2 + (1 - I)*log(tan(x)**2 + 1)/2))) == 0
    numeric_derivative_check(ans, I*tan(x)**3 + tan(x))


def test_integrate_hypertangent_reduced_with_sqrt_minus_one() -> None:
    # sqrt(-1) in k (I in the integrand, rewrite_complex=False keeps tan(x)):
    # t**2 + 1 splits and the principal parts at t - I and t + I are removed
    # one at a time; all of these raised ValueError ("not reduced")
    for f in [1/(tan(x) - I), x/((tan(x) - I)**2*(tan(x) + I)), I*x/(tan(x)**2 + 1)]:
        F = risch_integrate(f, x, rewrite_complex=False)
        assert not F.has(NonElementaryIntegral), f
        numeric_derivative_check(F, f)
    assert sympy.expand(to_sympy(risch_integrate(1/(tan(x) - I), x, rewrite_complex=False)
                                 - (I*x/2 + I/(2*(tan(x) - I))))) == 0
    DE = DifferentialExtension.manual([P(1, x), P(t**2 + 1)])
    qa, qd, b = integrate_hypertangent_reduced(P(x), P((t - I)**2*(t + I)), DE)
    assert b is True
    # p - Dq is a polynomial
    rest = add((P(x), P((t - I)**2*(t + I))), D(-qa, qd, DE))
    assert rest[1].degree() == 0
    # 1/(x*(t - I)) == I*cos(x)*exp(-I*x)/x == I/(2*x) + I*exp(-2*I*x)/(2*x) (an
    # exponential integral): Db - 2*I*b == 1/x has no solution in Q(I)(x)
    assert integrate_hypertangent_reduced(P(1), P(x*(t - I)), DE)[2] is False
    assert risch_integrate(1/(x*(tan(x) - I)), x, rewrite_complex=False) == \
        NonElementaryIntegral(1/(x*(tan(x) - I)), x)
    # cos(x)**2/x == 1/(2*x) + cos(2*x)/(2*x) (a cosine integral)
    assert risch_integrate(I/(x*(tan(x)**2 + 1)), x, rewrite_complex=False) == \
        NonElementaryIntegral(I/(x*(tan(x)**2 + 1)), x)


def test_recognize_log_derivative_polynomial_part() -> None:
    # The polynomial part of f used to be discarded (these returned True).
    # Over Q(x): Dv/v is proper for v in Q(x)*, so 1 + 1/x is not one
    DE = DifferentialExtension.manual([P(1, x)])
    assert recognize_log_derivative(P(x + 1, x), P(x, x), DE) is False
    assert recognize_log_derivative(P(1, x), P(x**2 + x, x), DE) is True
    # t == log(x) (primitive): Dv/v == Dw/w + (proper), w in Q(x)*
    DE = DE_of(1/x)
    assert recognize_log_derivative(P(1 + x*t), P(x*t), DE) is False  # 1/(x*t) + 1, and 1 != Dw/w
    assert recognize_log_derivative(P(1 + t), P(x*t), DE) is True  # D(x*t)/(x*t)
    assert recognize_log_derivative(P(t), P(1), DE) is False
    # t == tan(x): D(t**2 + 1)/(t**2 + 1) == 2*t, but t is half of it
    DE = DE_of(t**2 + 1)
    assert recognize_log_derivative(P(4*t + 1/x), P(1), DE) is True  # (t**2 + 1)**2*x
    assert recognize_log_derivative(P(t), P(1), DE) is False
    assert recognize_log_derivative(P(2*t + 1), P(1), DE) is False  # 1 is not Dw/w in Q(x)
    assert recognize_log_derivative(P(t**2), P(1), DE) is False
    # D(t - x)/(t - x) == (t**2 + 1 - 1)/(t - x) == t + x + x**2/(t - x): the
    # polynomial part of a normal factor is accounted for
    assert recognize_log_derivative(P(t**2), P(t - x), DE) is True
    # t == exp(x): a polynomial part of positive degree is conclusive; in k the
    # parametric problem is not decided (1 == Dt/t is one)
    DE = DE_of(t)
    assert recognize_log_derivative(P(t), P(1), DE) is False
    assert recognize_log_derivative(P(1), P(1), DE) is True
