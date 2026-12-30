"""Tests of integration round 31, task D3: third order linear equations
solved through second order ones (symmetric squares and van Hoeij's
ReduceOrder 3 -> 2) and generalized hypergeometric equations of order
three (:mod:`sympy_extras.solvers.third_order`).

Before the round no third order equation in this file had a basis: the
module did not exist and ``dsolve_linear`` only factors operators.

Every basis is checked by substitution: the operator is applied to each
solution (derivatives of the special functions by their own rules) and
the residual evaluated at a positive, a negative and a complex point
(mpmath through the native ``evalf``), relative to the size of the
solution. The independent sources are the published results: van
Hoeij's example (ISSAC 2007, 2.3) and its second order operator,
Clausen's formula ``2F1(a, b; a + b + 1/2; x)**2 = 3F2(2a, 2b, a + b;
a + b + 1/2, 2a + 2b; x)`` evaluated by mpmath, and the products
``J_nu**2, J_nu*Y_nu, Y_nu**2`` of Bessel's equation.
"""
from __future__ import annotations

from typing import Sequence

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions.special.bessel import besselj, bessely
from sympy_extras.functions.special.hyper import Hyper, hyper
from sympy_extras.solvers.linear_ode import LinearOperator
from sympy_extras.solvers.third_order import (conic_point, gauge_image, hypergeometric_third_order,
                                              reduce_to_second_order, symmetric_square_root,
                                              third_order_solutions)

x = Symbol('x')
nu = Symbol('nu')
D = LinearOperator([Integer(0), Integer(1)], x)
THETA = LinearOperator([Integer(0), x], x)

_POINTS = (Rational(13, 10), Rational(-7, 10), Rational(3, 10) + I/2)


def _residual(L: LinearOperator, solution: Expr, values: dict[Symbol, Expr]) -> float:
    """The largest relative residual of ``L(solution)`` at the points: the
    terms ``a_i y^(i)`` evaluated one by one (an exact zero given to
    ``evalf`` as a whole makes it raise the precision for ever) and summed,
    relative to the largest term."""
    derivatives = [solution] + [solution.diff(x, i) for i in range(1, L.order + 1)]
    worst = 0.0
    for point in _POINTS:
        rule: dict[Symbol, Expr] = dict(values)
        rule[x] = point
        terms: list[complex] = []
        for c, d in zip(L.coefficients, derivatives):
            if c == 0:
                continue
            terms.append(complex(c.subs(rule).evalf(30))*complex(d.subs(rule).evalf(30)))
        scale = max(abs(t) for t in terms)
        assert scale > 1e-12
        worst = max(worst, abs(sum(terms))/scale)
    return worst


def _check_basis(L: LinearOperator, basis: list[Expr], values: dict[Symbol, Expr] = {}) -> None:
    assert len(basis) == 3
    for solution in basis:
        assert _residual(L, solution, values) < 1e-12
    # independent: the Wronskian at 13/10 is not zero
    rule: dict[Symbol, Expr] = dict(values)
    rule[x] = _POINTS[0]
    rows = [[complex(s.diff(x, i).subs(rule).evalf(30)) for s in basis] for i in range(3)]
    assert abs(complex(mpmath.det(mpmath.matrix(rows)))) > 1e-12


def _hypergeometric_operator(a: Sequence[Expr], b: Sequence[Expr]) -> LinearOperator:
    """``theta (theta + b1 - 1) (theta + b2 - 1) - x prod (theta + a_i)``
    (DLMF 16.8.3)."""
    left = THETA
    for c in b:
        left = left*(THETA + LinearOperator([c - 1], x))
    right = LinearOperator([x], x)
    for c in a:
        right = right*(THETA + LinearOperator([c], x))
    return left - right


# ---------------------------------------------------------------------------
# symmetric squares

def test_symmetric_square_root_of_symmetric_squares() -> None:
    for L2 in (LinearOperator([-x, Integer(0), Integer(1)], x),
               LinearOperator([x**2 - nu**2, x, x**2], x),
               LinearOperator([nu*(nu + 1), -2*x, 1 - x**2], x),
               LinearOperator([Integer(1), 1/x, Integer(1)], x)):
        assert symmetric_square_root(L2.symmetric_power(2)) == L2.monic()
    # y''' = y is not a symmetric square (its symmetric square has order 6)
    assert symmetric_square_root(LinearOperator([Integer(-1), Integer(0), Integer(0), Integer(1)], x)) is None


def test_bessel_squared() -> None:
    L = LinearOperator([x**2 - nu**2, x, x**2], x).symmetric_power(2)
    basis = third_order_solutions(list(L.coefficients), x)
    assert basis == [besselj(nu, x)**2, besselj(nu, x)*bessely(nu, x), bessely(nu, x)**2]
    _check_basis(L, basis, {nu: Rational(1, 3)})


def test_airy_squared() -> None:
    L = LinearOperator([Integer(-2), -4*x, Integer(0), Integer(1)], x)
    basis = third_order_solutions(list(L.coefficients), x)
    assert basis is not None
    _check_basis(L, basis)
    reduction = reduce_to_second_order(list(L.coefficients), x)
    assert reduction is not None and reduction.second_order == LinearOperator([-x, Integer(0), Integer(1)], x)


def test_clausen() -> None:
    # 3F2(2a, 2b, a + b; a + b + 1/2, 2a + 2b; x) = 2F1(a, b; a + b + 1/2; x)**2
    a, b = Rational(1, 6), Rational(1, 3)
    L = _hypergeometric_operator([2*a, 2*b, a + b], [a + b + Rational(1, 2), 2*a + 2*b])
    reduction = reduce_to_second_order(list(L.coefficients), x)
    assert reduction is not None and reduction.rho == 0
    basis = third_order_solutions(list(L.coefficients), x)
    assert basis is not None
    _check_basis(L, basis)
    # the 3F2 forms, and Clausen's formula checked by mpmath
    forms = hypergeometric_third_order(list(L.coefficients), x)
    assert forms is not None
    _check_basis(L, forms)
    with mpmath.workdps(30):
        for z in (mpmath.mpf('0.3'), mpmath.mpf('-0.6'), mpmath.mpc('0.2', '0.4')):
            left = mpmath.hyp3f2(2*mpmath.mpf(1)/6, 2*mpmath.mpf(1)/3, mpmath.mpf(1)/2, 1, 1, z)
            right = mpmath.hyp2f1(mpmath.mpf(1)/6, mpmath.mpf(1)/3, 1, z)**2
            assert abs(left - right) < 1e-25
    assert any(isinstance(s, Hyper) or s.has(Hyper) for s in forms)


# ---------------------------------------------------------------------------
# generalized hypergeometric equations

def test_3F2_not_a_square() -> None:
    a = [Rational(1, 2), Rational(1, 3), Rational(1, 4)]
    b = [Rational(1, 5), Rational(2, 7)]
    L = _hypergeometric_operator(a, b)
    assert symmetric_square_root(L) is None
    basis = hypergeometric_third_order(list(L.coefficients), x)
    assert basis is not None
    assert basis[0].has(Hyper)
    _check_basis(L, basis)
    assert third_order_solutions(list(L.coefficients), x) == basis


def test_0F2_and_1F2() -> None:
    # 0F2(; 1/3, 3/4; x)
    L = _hypergeometric_operator([], [Rational(1, 3), Rational(3, 4)])
    basis = hypergeometric_third_order(list(L.coefficients), x)
    assert basis is not None
    _check_basis(L, basis)
    # 1F2(1/5; 2/3, 3/2; x)
    L1 = _hypergeometric_operator([Rational(1, 5)], [Rational(2, 3), Rational(3, 2)])
    basis1 = hypergeometric_third_order(list(L1.coefficients), x)
    assert basis1 is not None
    _check_basis(L1, basis1)
    # the same equation in x**2/4: 1F2(1/5; 2/3, 3/2; x**2/4), exponents 0, 2/3, -1 at 0 (k = 2)
    t = LinearOperator([Integer(0), x/2], x)    # theta_z for z = x**2/4
    L2 = t*(t + LinearOperator([Rational(-1, 3)], x))*(t + LinearOperator([Rational(1, 2)], x)) \
        - LinearOperator([x**2/4], x)*(t + LinearOperator([Rational(1, 5)], x))
    basis2 = hypergeometric_third_order(list(L2.coefficients), x)
    assert basis2 is not None
    assert hyper([Rational(1, 5)], [Rational(2, 3), Rational(3, 2)], x**2/4) in basis2
    _check_basis(L2, basis2)


def test_y_triple_prime_equals_x_y() -> None:
    # y''' = x*y: a 0F2 of x**4/64 (the two terms x**3 D**3 and x**4)
    L = LinearOperator([-x, Integer(0), Integer(0), Integer(1)], x)
    basis = third_order_solutions(list(L.coefficients), x)
    assert basis is not None
    assert all(s.has(Hyper) for s in basis)
    _check_basis(L, basis)


# ---------------------------------------------------------------------------
# gauge equivalence: van Hoeij's ReduceOrder 3 -> 2

def test_van_hoeij_example() -> None:
    # M. van Hoeij, ISSAC 2007, section 2.3: L2 = D**2 - (4x - 2)/x
    coefficients = [12/(x*(x - 1)), -4*(4*x**2 - 2*x + 1)/x**2, -1/(x*(x - 1)), Integer(1)]
    L = LinearOperator(coefficients, x)
    assert symmetric_square_root(L) is None
    reduction = reduce_to_second_order(coefficients, x)
    assert reduction is not None
    assert reduction.second_order == LinearOperator([-(4*x - 2)/x, Integer(0), Integer(1)], x)
    basis = third_order_solutions(coefficients, x)
    assert basis is not None
    _check_basis(L, basis)


def test_derivatives_of_a_symmetric_square() -> None:
    # the derivatives of the products of solutions of Legendre's equation
    # of degree 1/3, mapped by (x**2 - 1) D + x
    square = LinearOperator([Rational(4, 9), -2*x, 1 - x**2], x).symmetric_power(2)
    gauged = gauge_image(square, LinearOperator([x, x**2 - 1], x))
    assert gauged is not None
    L, inverse = gauged
    assert symmetric_square_root(L) is None
    reduction = reduce_to_second_order(list(L.coefficients), x)
    assert reduction is not None
    basis = third_order_solutions(list(L.coefficients), x)
    assert basis is not None
    _check_basis(L, basis)


def test_gauge_image_and_inverse() -> None:
    airy = LinearOperator([-x, Integer(0), Integer(1)], x)
    image, inverse = gauge_image(airy, D) or (airy, airy)
    assert image == LinearOperator([-x, -1/x, Integer(1)], x)
    # the inverse maps y' back to y: (1/x) y'' = y for Airy's equation
    assert inverse == LinearOperator([Integer(0), 1/x], x)
    # a common solution: D - 1 and D**2 - 1 share exp(x)
    assert gauge_image(LinearOperator([Integer(-1), Integer(0), Integer(1)], x),
                       LinearOperator([Integer(-1), Integer(1)], x)) is None


# ---------------------------------------------------------------------------
# conics over Q(x)

def test_conic_points() -> None:
    from sympy_extras.core.function import expand
    from sympy_extras.polys.polytools import cancel
    cases = [
        (Integer(-12), 48*(x - 1)**2/x**2),     # van Hoeij's example: constants only, cone_point
        (-x, x - 1),                            # linear factors, parities differ
        (-(x**2 + 1), Integer(1)),              # X**2 + Z**2 = (x**2 + 1) Y**2
        (x**2 - 2, -x**3 + 5),                  # residues modulo x**2 - 2 and x**3 - 5
        (Integer(1), Integer(1)),               # X**2 + Y**2 + Z**2: needs sqrt(-1)
    ]
    for c, d in cases:
        point = conic_point(c, d, x)
        if point is None:
            continue
        X, Y, Z = point
        assert (X, Y, Z) != (0, 0, 0)
        assert cancel(expand(X**2 + c*Y**2 + d*Z**2)) == 0
    assert conic_point(Integer(-12), 48*(x - 1)**2/x**2, x) is not None
    assert conic_point(-x, x - 1, x) is not None
    assert conic_point(-(x**2 + 1), Integer(1), x) is not None
    zero = Integer(0)
    X, Y, Z = conic_point(Integer(1), Integer(1), x) or (zero, zero, zero)
    assert X.has(I) or Y.has(I) or Z.has(I)


def test_conic_with_a_parameter() -> None:
    # the conic of the gauge case for the square of Legendre's equation
    # with a symbolic degree: the inverse of a constant modulo a factor
    # with the parameter failed (polytools.invert), and the point was lost
    from sympy_extras.core.function import expand
    from sympy_extras.polys.polytools import cancel
    s = (2*nu + 1)**2*(x**2 - 1)
    c = (1 - s)/(x**2 - 1)**2
    d = x**2/((x**2 - 1)**4*(s - 1))
    point = conic_point(c, d, x)
    assert point is not None
    X, Y, Z = point
    assert (X, Y, Z) != (0, 0, 0)
    assert cancel(expand(X**2 + c*Y**2 + d*Z**2)) == 0


def test_conic_without_rational_point_is_refused() -> None:
    # X**2 + x Y**2 - (x**2 + 1) Z**2: -x is not a square modulo x**2 + 1
    # (in Q(i), -i = (a + b i)**2 needs a**2 = 1/2), so no point over Q(x)
    assert conic_point(x, -x**2 - 1, x) is None


# ---------------------------------------------------------------------------
# refusals

def test_not_reducible_to_second_order() -> None:
    # exponents 0, 1/5, 1/2 at 0: no ordering e1 + e3 - 2 e2 in Z
    from sympy_extras.solvers.third_order import _exponents_allow_square
    t = THETA
    E = t*(t - LinearOperator([Rational(1, 5)], x))*(t - LinearOperator([Rational(1, 2)], x)) \
        - LinearOperator([x**2 + x], x)
    assert _exponents_allow_square(E.monic()) is False
    assert third_order_solutions(list(E.coefficients), x) is None
