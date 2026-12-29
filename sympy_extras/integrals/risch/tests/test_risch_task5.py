"""The cancellation cases of the polynomial (parametric) Risch differential
equation (task 5): the hypertangent case with sqrt(-1) in the field, general
linear monomials (``Dt == a*t + b0``), nonlinear monomials whose derivative
has a constant root, and the coefficients above the degree bound in
``prde_cancel_liouvillian``.

Every solution is checked exactly (``Dq + b*q - c == 0`` in the tower) and,
for the towers of known functions, numerically with mpmath at a real, a
negative and a complex point; the claims that there is no solution are
checked against a second complete method (the projection at the other root
of ``Dt``, the coupled system of Bronstein's ``PolyRischDECancelTan``, the
hyperexponential algorithms after the change of variable ``s = t - alpha``).
"""
from __future__ import annotations

import random
from typing import Callable, Optional, Union

import mpmath
import sympy
from pytest import raises

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.power import Pow
from sympy_extras.core.expr import Expr
from sympy_extras.interop import to_sympy
from sympy_extras.integrals.risch.risch import DifferentialExtension, NonElementaryIntegralException, derivation
from sympy_extras.integrals.risch.rde import OO, cancel_exp, cancel_primitive, cancel_tan, rischDE, solve_poly_rde
from sympy_extras.integrals.risch.prde import param_poly_rischDE, prde_cancel_liouvillian, prde_cancel_tan
from sympy_extras.integrals.risch.polymatrix import FieldMatrix
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

x, t = Symbol('x'), Symbol('t')
sympy_extras_sqrt2 = Pow(Integer(2), Rational(1, 2))
Like = Union[Expr, int]


def P(e: Like) -> TowerPoly:
    return TowerPoly.from_expr(e, t)


def P1(e: Like) -> TowerPoly:
    return TowerPoly.from_expr(e, x)


def tower(Dt: Like) -> DifferentialExtension:
    return DifferentialExtension.manual([P1(1), P(Dt)])


def residual(q: TowerPoly, b: TowerPoly, c: TowerPoly, DE: DifferentialExtension) -> TowerPoly:
    return derivation(q, DE) + b*q - c


def solved(f: Callable[[], TowerPoly]) -> Optional[TowerPoly]:
    try:
        return f()
    except NonElementaryIntegralException:
        return None


def check_numerically(q: TowerPoly, b: TowerPoly, c: TowerPoly, function: sympy.Expr) -> None:
    """``d/dx q(x, T(x)) + b*q - c == 0`` with ``t == T(x)`` at a real, a
    negative and a complex point."""
    X = sympy.Symbol('x')
    T = to_sympy(t)
    exprs = [to_sympy(p.as_expr()).subs(T, function) for p in (q, b, c)]
    fq, fb, fc = [sympy.lambdify(X, e, 'mpmath') for e in exprs]
    with mpmath.workdps(30):
        for point in (mpmath.mpf('0.7'), mpmath.mpf('-1.3'), mpmath.mpc('0.4', '0.9')):
            value = mpmath.diff(fq, point) + fb(point)*fq(point) - fc(point)
            assert abs(value) < mpmath.mpf(10)**-15


def nullspace_solutions(H: list[TowerPoly], A: FieldMatrix, b: TowerPoly, Q: list[TowerPoly],
                        DE: DifferentialExtension) -> list[tuple[list[RationalFunction], TowerPoly]]:
    """Every nullspace vector of ``A`` must give a solution of ``Dq + b*q ==
    Sum(ci*qi)``: the ``(c, q)`` pairs."""
    m = len(Q)
    pairs: list[tuple[list[RationalFunction], TowerPoly]] = []
    for v in A.nullspace():
        q = TowerPoly.zero(t)
        for j, h in enumerate(H):
            if v[m + j, 0]:
                q = q + h.mul_ground(v[m + j, 0])
        rhs = TowerPoly.zero(t)
        for i in range(m):
            rhs = rhs + Q[i].mul_ground(v[i, 0])
        assert residual(q, b, rhs, DE).is_zero
        pairs.append(([v[i, 0] for i in range(m)], q))
    return pairs


def c_rank(pairs: list[tuple[list[RationalFunction], TowerPoly]]) -> int:
    """The dimension of the space of the ``c`` with a solution."""
    if not pairs:
        return 0
    return FieldMatrix.from_rows([cs for cs, _ in pairs]).rank()


# ---------------------------------------------------------------------------
# the hypertangent case with sqrt(-1) in the field

def test_cancel_tan_sqrt_minus_one_in_field() -> None:
    # The coupled system of PolyRischDECancelTan takes the real and
    # imaginary parts by conjugation, so I in the data used to give
    # "ValueError: [1, 0, 1] does not divide [-1, I]"
    etas: list[Expr] = [Integer(1), I, x, I*x]
    for eta in etas:
        DE = tower(eta*(t**2 + 1))
        equations: list[tuple[int, Expr, Expr]] = [(1, I*t + x, I), (2, t**2*x + I*t + 1, Integer(1)),
            (2, t**2 + I, I), (1, t, I*x), (3, t**3 + I*x*t, I + x)]
        for n, q, b0 in equations:
            b = P(b0 - n*eta*t)
            c = derivation(P(q), DE) + b*P(q)
            found = cancel_tan(P(b0), c, n, DE)
            assert residual(found, b, c, DE).is_zero
            found = solve_poly_rde(b, c, n, DE)
            assert residual(found, b, c, DE).is_zero
    # t == tan(x): the solutions of Dq + (I - t)*q == c are I*t + x plus
    # the multiples of the homogeneous solution I*t + 1 (D(t + I) ==
    # (t + I)*(t - I), so D(t + I) + (I - t)*(t + I) == 0)
    DE = tower(t**2 + 1)
    b = P(I - t)
    c = derivation(P(I*t + x), DE) + b*P(I*t + x)
    assert c == P(-(1 + x)*t + 1 + I + I*x)
    found = cancel_tan(P(I), c, 1, DE)
    assert residual(found, b, c, DE).is_zero
    check_numerically(found, b, c, sympy.tan(sympy.Symbol('x')))
    # no solution: the t**2 coefficient of Dq + b*q vanishes for deg(q) <= 1
    raises(NonElementaryIntegralException, lambda: cancel_tan(P(I), P(t**2), 1, DE))


def test_rischDE_tan_sqrt_minus_one_in_field() -> None:
    # The whole Risch differential equation (old: the same ValueError)
    for eta in (Integer(1), x):
        DE = tower(eta*(t**2 + 1))
        equations: list[tuple[int, Expr, Expr]] = [(1, I*t + x, I), (2, t**2*x + I*t + 1, Integer(1)),
            (2, t**2 + I, I), (1, t, I)]
        for n, q, b0 in equations:
            b = P(b0 - n*eta*t)
            c = derivation(P(q), DE) + b*P(q)
            ya, yd = rischDE(b, P(1), c, P(1), DE)
            y = TowerPoly.from_element_strict(ya.as_element()/yd.as_element(), t)
            assert residual(y, b, c, DE).is_zero


def test_prde_cancel_tan_sqrt_minus_one_in_field() -> None:
    DE = tower(t**2 + 1)
    b0 = P(I)
    b = P(I - 2*t)
    q = P(t**2 + I*x*t)
    Q = [derivation(q, DE) + b*q, P(t**3), P(1)]
    H, A = prde_cancel_tan(b0, list(Q), 2, DE)
    pairs = nullspace_solutions(H, A, b, Q, DE)
    # c == (1, 0, 0) has a solution, and t**3 is never needed
    assert c_rank(pairs) >= 1
    assert all(cs[1].is_zero for cs, _ in pairs)
    assert any(cs[0] and not cs[2] for cs, _ in pairs)
    H, A = param_poly_rischDE(P(1), b, list(Q), 2, DE)
    assert c_rank(nullspace_solutions(H, A, b, Q, DE)) == c_rank(pairs)


def test_tan_projection_agrees_with_coupled_system() -> None:
    # sqrt(-1) not in the field: Bronstein's coupled system and the
    # projection at sqrt(-1) (with the constants extended by it) decide
    # alike
    from sympy_extras.integrals.risch.cancellation import cancel_tan_projected, prde_cancel_tan_projected
    rng = random.Random(5)
    choices: list[Like] = [0, 1, -1, 2, x, 1/x, x + 1, x**2, Rational(1, 2)]

    def poly(n: int) -> TowerPoly:
        return P(sum((rng.choice(choices)*t**j for j in range(n + 1)), Rational(0)))
    for eta in (Integer(1), x):
        DE = tower(eta*(t**2 + 1))
        for k in range(8):
            n = rng.randint(1, 3)
            b0 = P(rng.choice(choices))
            b = P(b0.as_expr() - n*eta*t)
            if k % 2:
                c = poly(n + 1)
            else:
                q = poly(n)
                c = derivation(q, DE) + b*q
            q1 = solved(lambda: cancel_tan(b0, c, n, DE))
            q2 = solved(lambda: cancel_tan_projected(b0, c, n, DE))
            assert (q1 is None) == (q2 is None)
            for found in (q1, q2):
                assert found is None or residual(found, b, c, DE).is_zero
            Q = [c, poly(n), P(rng.choice(choices))]
            r1 = c_rank(nullspace_solutions(*prde_cancel_tan(b0, list(Q), n, DE), b, Q, DE))
            r2 = c_rank(nullspace_solutions(*prde_cancel_tan_projected(b0, list(Q), n, DE), b, Q, DE))
            assert r1 == r2


# ---------------------------------------------------------------------------
# the coefficients above the degree bound

def test_prde_cancel_liouvillian_coefficients_above_n() -> None:
    # Dq + q == c1*t**2 has no solution of degree at most 1 unless
    # c1 == 0 (t == exp(x)): the constraint matrix used to allow c1 == 1
    # with q == 0
    for Dt in (t, 1/x):
        DE = tower(Dt)
        H, A = prde_cancel_liouvillian(P(1), [P(t**2)], 1, DE)
        pairs = nullspace_solutions(H, A, P(1), [P(t**2)], DE)
        assert all(cs[0].is_zero for cs, _ in pairs)
    # and with a solvable part: Dq + q == c1*(2*t) + c2*t**2 (t == exp(x))
    DE = tower(t)
    H, A = prde_cancel_liouvillian(P(1), [P(2*t), P(t**2)], 1, DE)
    pairs = nullspace_solutions(H, A, P(1), [P(2*t), P(t**2)], DE)
    assert pairs and all(cs[1].is_zero for cs, _ in pairs)
    assert any(cs[0] == RationalFunction.from_int(1) and q == P(t) for cs, q in pairs)


def test_liouvillian_rde_agrees_with_parametric_descent() -> None:
    # cancel_exp and cancel_primitive (Section 6.6) against the parametric
    # descent of prde_cancel_liouvillian with one right hand side
    from sympy_extras.integrals.risch.cancellation import particular_solution
    rng = random.Random(7)
    choices: list[Like] = [0, 1, -1, 2, x, 1/x, x + 1, x**2, Rational(1, 2)]

    def poly(n: int) -> TowerPoly:
        return P(sum((rng.choice(choices)*t**j for j in range(n + 1)), Rational(0)))
    for Dt, method in [(t, cancel_exp), (1/x, cancel_primitive), (-2*x*t, cancel_exp)]:
        DE = tower(Dt)
        for k in range(8):
            n = rng.randint(0, 3)
            b = P(rng.choice(choices) or 1)
            if k % 2:
                c = poly(n)
            else:
                q = poly(n)
                c = derivation(q, DE) + b*q
            q1 = solved(lambda: method(b, c, n, DE))
            q2 = solved(lambda: particular_solution(*prde_cancel_liouvillian(b, [c], n, DE), DE))
            assert (q1 is None) == (q2 is None)
            for found in (q1, q2):
                assert found is None or residual(found, b, c, DE).is_zero


# ---------------------------------------------------------------------------
# general linear monomials

def test_other_linear_cancellation() -> None:
    # Dt == t + x: s == t + x + 1 is hyperexponential (Ds == s), t ==
    # exp(x) - x - 1; Dt == t + 1/x has no such s, t == exp(x)*Ei(-x).
    # Both used to raise NotImplementedError ("Other Poly (P)RDE
    # cancellation cases are not yet implemented (other_linear)")
    X = sympy.Symbol('x')
    s = t + x + 1
    DE = tower(t + x)
    assert DE.case == 'other_linear'
    for b, q, n in [(-3, s**3 + s, 3), (-3, x*s**3, 3), (2, t + x, 1), (-2, x*s**2 + 1/x, 2), (1, x*t**2, 2)]:
        c = derivation(P(q), DE) + P(b)*P(q)
        for bound in (n, OO):
            found = solve_poly_rde(P(b), c, bound, DE)
            assert residual(found, P(b), c, DE).is_zero
        check_numerically(found, P(b), c, sympy.exp(X) - X - 1)
    DE = tower(t + 1/x)
    for b, q in [(-2, t**2), (-2, x*t**2), (1, t), (-1, t**3)]:
        c = derivation(P(q), DE) + P(b)*P(q)
        found = solve_poly_rde(P(b), c, OO, DE)
        assert residual(found, P(b), c, DE).is_zero
        check_numerically(found, P(b), c, sympy.exp(X)*sympy.Ei(-X))
    # Dq + q == t: q1 == 1/2, and then Dq0 + q0 == -1/(2*x) has no
    # rational solution
    raises(NonElementaryIntegralException, lambda: solve_poly_rde(P(1), P(t), 1, DE))
    raises(NonElementaryIntegralException, lambda: solve_poly_rde(P(1), P(t), OO, DE))


def test_other_linear_agrees_with_exp() -> None:
    # Dt == t + x against Ds == s after s == t + x + 1, both decided
    from sympy_extras.integrals.risch.cancellation import cancel_linear, linear_cancel_bound
    DEt, DEs = tower(t + x), tower(t)
    shift = RationalFunction.from_expr(-x - 1)
    rng = random.Random(11)
    choices: list[Like] = [0, 1, -1, 2, x, 1/x, x + 1, x**2, Rational(1, 2)]

    def poly(n: int) -> TowerPoly:
        return P(sum((rng.choice(choices)*t**j for j in range(n + 1)), Rational(0)))
    for k in range(10):
        n = rng.randint(0, 3)
        b = P(rng.choice(choices) or 1)
        if k % 2:
            c = poly(n)
        else:
            q = poly(n)
            c = derivation(q, DEt) + b*q
        q1 = solved(lambda: cancel_linear(b, c, n, DEt))
        q2 = solved(lambda: cancel_exp(b, c.compose_shift(shift), n, DEs))
        assert (q1 is None) == (q2 is None)
        assert q1 is None or residual(q1, b, c, DEt).is_zero
        Q = [c, poly(n), poly(n + 1)]
        Qs = [qi.compose_shift(shift) for qi in Q]
        r1 = c_rank(nullspace_solutions(*param_poly_rischDE(P(1), b, list(Q), n, DEt), b, Q, DEt))
        r2 = c_rank(nullspace_solutions(*prde_cancel_liouvillian(b, list(Qs), n, DEs), b, Qs, DEs))
        assert r1 == r2
    # the degree bound: x*s**3 + s solves Dq - 3*q == -2*s (deg(c) == 1)
    s = P(t + x + 1)
    assert linear_cancel_bound(P(-3), s.mul_ground(RationalFunction.from_int(-2)), DEt) == 3
    assert linear_cancel_bound(P(-2), P(2*t/x), tower(t + 1/x)) == 2


def test_other_linear_parametric() -> None:
    # used to raise NotImplementedError("nonlinear cases have not yet been
    # implemented")
    DE = tower(t + 1/x)
    b = P(-2)
    Q = [P(2*t/x), P(t), P(1/x)]
    H, A = param_poly_rischDE(P(1), b, list(Q), 2, DE)
    pairs = nullspace_solutions(H, A, b, Q, DE)
    # D(t**2) - 2*t**2 == 2*t/x: c == (1, 0, 0) with q == t**2
    assert any(cs == [RationalFunction.from_int(1), RationalFunction.from_int(0), RationalFunction.from_int(0)]
               and q == P(t**2) for cs, q in pairs)
    # a larger degree bound keeps these solutions
    H3, A3 = param_poly_rischDE(P(1), b, list(Q), 3, DE)
    assert c_rank(nullspace_solutions(H3, A3, b, Q, DE)) >= c_rank(pairs)


# ---------------------------------------------------------------------------
# nonlinear monomials with a constant root of Dt

def test_other_nonlinear_constant_root() -> None:
    # t == -tanh(x): Dt == t**2 - 1, roots 1 and -1. Used to raise
    # NotImplementedError ("Other Poly (P)RDE cancellation cases are not
    # yet implemented (other_nonlinear)")
    from sympy_extras.integrals.risch.cancellation import cancel_special, constant_roots
    X = sympy.Symbol('x')
    one = RationalFunction.from_int(1)
    cases: list[tuple[Expr, sympy.Expr]] = [(Integer(1), -sympy.tanh(X)), (x, -sympy.tanh(X**2/2))]
    for e, function in cases:
        DE = tower(e*(t**2 - 1))
        assert DE.case == 'other_nonlinear'
        assert constant_roots(DE) == [-one, one]
        equations: list[tuple[int, Expr, Expr]] = [(2, t**2, Integer(0)), (1, x*t + 1, x),
            (2, t**2 + x*t + 1/x, Integer(1)), (3, t**3 - x, Integer(2))]
        for n, q, b0 in equations:
            b = P(b0 - n*e*t)
            c = derivation(P(q), DE) + b*P(q)
            found = solve_poly_rde(b, c, n, DE)
            assert residual(found, b, c, DE).is_zero
            check_numerically(found, b, c, function)
            for alpha in (one, -one):
                assert residual(cancel_special(b, c, n, DE, alpha), b, c, DE).is_zero
        # no solution of degree at most 1 (the coefficient of t**2)
        raises(NonElementaryIntegralException, lambda: solve_poly_rde(P(-e*t), P(t**2), 1, DE))


def test_other_nonlinear_projections_agree() -> None:
    from sympy_extras.integrals.risch.cancellation import cancel_special, prde_cancel_special
    one = RationalFunction.from_int(1)
    rng = random.Random(13)
    choices: list[Like] = [0, 1, -1, 2, x, 1/x, x + 1, x**2, Rational(1, 2)]

    def poly(n: int) -> TowerPoly:
        return P(sum((rng.choice(choices)*t**j for j in range(n + 1)), Rational(0)))
    for e in (Integer(1), x):
        DE = tower(e*(t**2 - 1))
        for k in range(8):
            n = rng.randint(1, 3)
            b = P(rng.choice(choices) - n*e*t)
            if k % 2:
                c = poly(n + 1)
            else:
                q = poly(n)
                c = derivation(q, DE) + b*q
            answers = [solved(lambda: cancel_special(b, c, n, DE, one)),
                       solved(lambda: cancel_special(b, c, n, DE, -one)),
                       solved(lambda: solve_poly_rde(b, c, n, DE))]
            assert len({a is None for a in answers}) == 1
            for found in answers:
                assert found is None or residual(found, b, c, DE).is_zero
            Q = [c, poly(n + 1), P(rng.choice(choices))]
            ranks = {c_rank(nullspace_solutions(*prde_cancel_special(b, list(Q), n, DE, alpha), b, Q, DE))
                     for alpha in (one, -one)}
            ranks.add(c_rank(nullspace_solutions(*param_poly_rischDE(P(1), b, list(Q), n, DE), b, Q, DE)))
            assert len(ranks) == 1


def test_other_nonlinear_quadratic_constant_factor() -> None:
    # Dt == t**2 + 2 (t == sqrt(2)*tan(sqrt(2)*x)), t**2 - 2 (t ==
    # -sqrt(2)*tanh(sqrt(2)*x)) and x*(t**2 + t + 1): the roots of Dt are
    # not in the field; the constants are extended by sqrt(2) or I, and the
    # answers taken back by the conjugation (used to raise
    # NotImplementedError)
    from sympy_extras.integrals.risch.cancellation import cancel_at, prde_cancel_at, special_points
    X = sympy.Symbol('x')
    r2, r3 = sympy.sqrt(2), sympy.sqrt(3)
    cases: list[tuple[Expr, Expr, sympy.Expr]] = [
        (t**2 + 2, Integer(1), r2*sympy.tan(r2*X)),
        (t**2 - 2, Integer(1), -r2*sympy.tanh(r2*X)),
        (x*(t**2 + t + 1), x, -sympy.Rational(1, 2) + r3/2*sympy.tan(r3*X**2/4))]
    for Dt, lam, function in cases:
        DE = tower(Dt)
        assert DE.case == 'other_nonlinear'
        points = special_points(DE)
        assert len(points) == 2 and all(g is not None for _, g in points)
        equations: list[tuple[int, Expr, Expr]] = [(1, x*t + 1, x), (2, t**2 + x*t + 1/x, Integer(1)),
                                                   (2, t**2, Integer(0)), (3, t**3 - x, Integer(2))]
        for n, q, b0 in equations:
            b = P(b0 - n*lam*t)
            c = derivation(P(q), DE) + b*P(q)
            found = solve_poly_rde(b, c, n, DE)
            assert residual(found, b, c, DE).is_zero
            assert not found.has(sympy_extras_sqrt2, I)
            check_numerically(found, b, c, function)
            for point in points:
                assert residual(cancel_at(b, c, n, DE, point), b, c, DE).is_zero
            Q = [c, P(t**(n + 1)), P(x)]
            ranks = {c_rank(nullspace_solutions(*prde_cancel_at(b, list(Q), n, DE, point), b, Q, DE))
                     for point in points}
            pairs = nullspace_solutions(*param_poly_rischDE(P(1), b, list(Q), n, DE), b, Q, DE)
            ranks.add(c_rank(pairs))
            assert len(ranks) == 1
            assert all(not h.has(sympy_extras_sqrt2, I) for _, h in pairs)
        raises(NonElementaryIntegralException, lambda: solve_poly_rde(P(-lam*t), P(t**2), 1, DE))
    # with sqrt(2) in the data the roots are in the field
    DE = tower(t**2 - 2)
    assert [g for _, g in special_points(DE, P(sympy_extras_sqrt2*t))] == [None, None]


def test_other_nonlinear_without_constant_root() -> None:
    # A Riccati monomial (Dt == t**2 + x, Airy) or Dt == t**3 - 2: no
    # special polynomial t - alpha with a constant alpha of degree at most 2
    # over QQ; the cancellation case asks for the solutions in k of a
    # linear differential equation of order n + 1, solved over C(x) since
    # round 29, task R1 (NotImplementedError before; the refusals left are
    # in test_round29_R1.py)
    from sympy_extras.integrals.risch.cancellation import special_points
    for Dt in (t**2 + x, t**3 - 2):
        DE = tower(Dt)
        assert special_points(DE) == []
        lam = DE.d.LC().as_expr()
        b = P(-2*lam*t**(DE.d.degree() - 1))
        c = derivation(P(t**2), DE) + b*P(t**2)
        q = solve_poly_rde(b, c, 2, DE)
        assert (derivation(q, DE) + b*q - c).is_zero
        H, A = param_poly_rischDE(P(1), b, [c], 2, DE)
        assert any(not v[0, 0].is_zero for v in A.nullspace())


def test_constant_roots_and_field_has_i() -> None:
    from sympy_extras.integrals.risch.cancellation import constant_roots, field_has_i, special_points
    i = RationalFunction.from_expr(I)
    DE = tower(x*(t**2 + 1))
    assert not field_has_i(DE) and field_has_i(DE, P(I*t))
    assert constant_roots(DE) == []
    assert constant_roots(DE, P(I)) == [-i, i]
    assert special_points(DE) == [(-i, I), (i, I)]
    DE = tower((t - 2)*(t**2 + 3)*x)
    assert DE.case == 'other_nonlinear'
    assert constant_roots(DE) == [RationalFunction.from_int(2)]
    DE = DifferentialExtension.manual([P1(1), P(I*(t**2 + 1))])
    assert field_has_i(DE)
