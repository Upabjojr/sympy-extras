"""Regression tests of the gaps round (2027-01-01), task EP: integrands with
several error functions in the Risch code.

Before (master 48f8d3f7): ``erf(x)*erf(2*x)*erf(3*x)`` ran out of memory in
the parametric Risch differential equation (a relation matrix of 9862 x
19724 entries): the cancellation descent of ``prde_cancel_liouvillian``,
ported from SymPy, appended the unknowns of each degree to the right hand
sides, doubling their number at each degree and at each level of the tower
below.  The descent now keeps a basis of the solution space, at most one
element per right hand side plus one per degree.  The hypertangent
cancellation (``prde_cancel_tan``) tripled its right hand sides every two
degrees the same way; its recursion now takes a basis of them."""
from __future__ import annotations

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import erf, exp, fresnelc, fresnels
from sympy_extras.integrals.risch.error_functions import ErfIntegral, erf_integral
from sympy_extras.integrals.risch.polymatrix import FieldMatrix
from sympy_extras.integrals.risch.prde import prde_cancel_liouvillian, prde_cancel_tan
from sympy_extras.integrals.risch.risch import DifferentialExtension, derivation
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
from sympy_extras.polys.polytools import cancel

x, t = Symbol('x'), Symbol('t')

_POINTS = (Rational(7, 10), Rational(-13, 10), Rational(1, 2) + Rational(3, 4)*I, -Rational(1, 3) - Rational(5, 4)*I)


def P(e: Expr | int) -> TowerPoly:
    return TowerPoly.from_expr(e, t)


def _solutions(H: list[TowerPoly], A_nullspace: list[list[RationalFunction]], m: int
               ) -> list[tuple[list[RationalFunction], TowerPoly]]:
    """The pairs ``(c, q)`` of the nullspace vectors of a relation matrix."""
    pairs = []
    for v in A_nullspace:
        q = TowerPoly.zero(t)
        for d, h in zip(v[m:], H):
            if d:
                q = q + h.mul_ground(d)
        pairs.append((v[:m], q))
    return pairs


def _check_pairs(H: list[TowerPoly], A_nullspace: list[list[RationalFunction]], b: TowerPoly,
                 Q: list[TowerPoly], DE: DifferentialExtension) -> list[tuple[list[RationalFunction], TowerPoly]]:
    pairs = _solutions(H, A_nullspace, len(Q))
    for c, q in pairs:
        rhs = TowerPoly.zero(t)
        for ci, qi in zip(c, Q):
            if ci:
                rhs = rhs + qi.mul_ground(ci)
        assert (derivation(q, DE) + b*q - rhs).is_zero, (c, q)
    return pairs


def test_cancel_liouvillian_keeps_a_basis() -> None:
    # Dq + q == c1*t**4 + c2*x*t**2 + c3 over t == exp(x), deg(q) <= 4:
    # q == c1*t**4/5 + c2*(x/3 - 1/9)*t**2 + c3, a space of dimension 3.
    # SymPy's descent returned 93 h and a 93 x 96 relation matrix
    DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t, t)])
    Q = [P(t**4), P(x*t**2), P(1)]
    H, A = prde_cancel_liouvillian(P(1), list(Q), 4, DE)
    assert len(H) == 3 and A.shape == (3, 6)
    pairs = _check_pairs(H, [v.flat() for v in A.nullspace()], P(1), Q, DE)
    assert len(pairs) == 3
    one = RationalFunction.from_int(1)
    assert any(c == [one, 0, 0] and q == P(t**4/5) for c, q in pairs)
    assert any(c == [0, one, 0] and q == P(t**2*(x/3 - Rational(1, 9))) for c, q in pairs)


def test_cancel_liouvillian_homogeneous_below_an_empty_degree() -> None:
    # Dq == c1*t/x over t == exp(x), deg(q) <= 1: the degree 1 (Dq1 + q1 ==
    # c1/x, no rational solution) leaves c1 == 0 and nothing else, and the
    # degree 0 still has the homogeneous solution q == 1
    DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t, t)])
    Q = [P(t/x)]
    H, A = prde_cancel_liouvillian(P(0), list(Q), 1, DE)
    pairs = _check_pairs(H, [v.flat() for v in A.nullspace()], P(0), Q, DE)
    assert len(pairs) == 1
    c, q = pairs[0]
    assert not c[0] and q == P(1)


def test_cancel_tan_keeps_the_generators_few() -> None:
    # Dq + (1 - 6*t)*q == c1*(x*t**6 + 1) + c2*t**5 + c3*x over t == tan(x)
    # (the cancellation case n == 6): a solution for every c. SymPy's
    # recursion took the quotients of all the generators and of the
    # residuals as right hand sides, tripling them every two degrees: 159 h
    DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t**2 + 1, t)])
    Q = [P(x*t**6 + 1), P(t**5), P(x)]
    H, A = prde_cancel_tan(P(1), list(Q), 6, DE)
    assert len(H) <= 12
    pairs = _check_pairs(H, [v.flat() for v in A.nullspace()], P(1 - 6*t), Q, DE)
    assert FieldMatrix.from_rows([c for c, _ in pairs], 3).rank() == 3


def _within(f: Expr, seconds: float) -> ErfIntegral | None:
    # (the limit is multiplied by settings.time_scale)
    return attempt(lambda: erf_integral(f, x), seconds, native=True)


def _check(F: Expr, f: Expr) -> None:
    d = diff(F, x) - f
    if cancel(d) == 0:
        return
    for point in _POINTS:
        z = reliable_complex(d, 30, {x: point})
        assert z is not None and abs(z) < 1e-25, (F, point)


def test_three_error_functions_decided() -> None:
    # out of memory after minutes before; 0.4 s now. No antiderivative in
    # terms of elementary functions and error functions, by hand: with E_k
    # == erf(k*x) and t == exp(-x**2), Int(E1*E2*E3) == x*E1*E2*E3 + (t*E2*E3
    # + t**4*E1*E3/2 + t**9*E1*E2/3)/sqrt(pi) - Int(g)/pi, g == 5*t**5*E3 +
    # 20*t**10*E2/3 + 13*t**13*E1/3 (checked numerically); an antiderivative
    # v0 + logarithms + Sum(d*erf(u)) of g (Singer, Saunders, Caviness: v0
    # in C(x, t, E1, E2, E3)) would need the coefficient a(x)*t**5 of E3 in
    # v0 with a' - 10*x*a == 5, no rational a (the products of two E_j
    # bring t, t**4 or t**9 there, the erf(u) terms nothing)
    found = _within(erf(x)*erf(2*x)*erf(3*x), 60)
    assert found is not None and found.verdict is False


def test_three_error_functions_answers() -> None:
    # the derivatives of products of three error functions are integrated
    for F in (x*erf(x)*erf(2*x)*erf(3*x), x**2*exp(-x**2)*erf(x)*erf(2*x)*erf(3*x),
              erf(2*x)*erf(3*x)*erf(x + 1)*exp(-9*x**2)):
        f = diff(F, x)
        found = _within(f, 60)
        assert found is not None and found.verdict is True and found.antiderivative is not None, F
        _check(found.antiderivative, f)


def test_fresnel_products() -> None:
    # over two minutes before (timed out at 120 s), about 6 s now: C(x)*C(2*x)
    # through four error functions of complex arguments
    f = fresnelc(x)*fresnelc(2*x)
    found = _within(f, 120)
    assert found is not None and found.verdict is True and found.antiderivative is not None
    assert not found.antiderivative.has(I)
    _check(found.antiderivative, f)
    # and S(x)**3, decided now: no antiderivative with error functions
    found = _within(fresnels(x)**3, 60)
    assert found is not None and found.verdict is False
