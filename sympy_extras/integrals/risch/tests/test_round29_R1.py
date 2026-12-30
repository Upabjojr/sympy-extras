"""Round 29, task R1: monomials whose derivative is not of the usual kinds
(Riccati monomials such as ``Dt == t**2 + x``, ``Dt == t**3 - 2``, linear
monomials ``Dt == eta*t + beta``).

Every test fails on the code before the round (NotImplementedError, or a
ValueError for the projection at a nonconstant special point). Every
solution of a Risch differential equation is checked in the tower, every
antiderivative by the derivation of the tower and numerically with mpmath at
real, negative and complex points; every "no solution" or nonelementary
verdict comes with the theorem that proves it.
"""
from __future__ import annotations

from typing import Union

import mpmath
import sympy
from pytest import raises

from sympy_extras.core import Integer, Lambda, Rational
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Function
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import airyai, airyaiprime, exp, tanh
from sympy_extras.interop import to_sympy
from sympy_extras.integrals.risch.cancellation import prde_cancel_special
from sympy_extras.integrals.risch.prde import param_poly_rischDE
from sympy_extras.integrals.risch.ratsols import apply_operator, rational_solutions
from sympy_extras.integrals.risch.rde import rischDE, solve_poly_rde, special_denom
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral,
                                                NonElementaryIntegralException, _special_part_is_derivative,
                                                derivation, frac_in, recognize_derivative, risch_integrate,
                                                risch_integrate_separate)
from sympy_extras.integrals.risch.specials import (constant_coefficient_specials, degree_one_special_primes,
                                                   kovacic_excludes_degree_two, riccati_normal_form)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

x, t, u, e, i, a, b = Symbol('x'), Symbol('t'), Symbol('u'), Symbol('e'), Symbol('i'), Symbol('a'), Symbol('b')
X = TowerPoly.from_expr(1, x)
T = Function('T')
Like = Union[Expr, int]


def F(e: Like) -> RationalFunction:
    return RationalFunction.from_int(e) if isinstance(e, int) else RationalFunction.from_expr(e)


POINTS = (mpmath.mpf('0.7'), mpmath.mpf('-1.3'), mpmath.mpc('0.4', '0.9'))
T_POINTS = (mpmath.mpf('0.3'), mpmath.mpf('-2.1'), mpmath.mpc('1.1', '-0.6'))


def P(e: Like) -> TowerPoly:
    return TowerPoly.from_expr(e, t)


def tower(Dt: Like, f: Like = 0) -> DifferentialExtension:
    """``Q(x, t)`` with ``Dt``, ``t == T(x)``, and the integrand ``f``."""
    fa, fd = frac_in(F(f), t, cancel=True)
    return DifferentialExtension.manual([X, P(Dt)], Tfuncs=[Lambda(i, T(i))], fa=fa, fd=fd)


def _expr(e: Like) -> Expr:
    return Integer(e) if isinstance(e, int) else e


def check_identity(ans: Expr, f: Like, Dt: Like) -> None:
    """``D(ans) == f`` in the tower, ``t == T(x)`` with ``T' == Dt(T)``:
    ``d(ans)/dx + Dt*d(ans)/dt == f`` with ``x`` and ``t`` independent, at
    real, negative and complex points of both."""
    X_, T_ = sympy.Symbol('x'), sympy.Symbol('t')
    g = to_sympy(ans).subs(sympy.Function('T')(X_), T_)
    expr = sympy.diff(g, X_) + to_sympy(_expr(Dt))*sympy.diff(g, T_) - to_sympy(_expr(f))
    fn = sympy.lambdify((X_, T_), expr, 'mpmath')
    with mpmath.workdps(30):
        for xv, tv in zip(POINTS, T_POINTS):
            assert abs(fn(xv, tv)) < mpmath.mpf(10)**-20


MODULES = [{'airyaiprime': lambda z: mpmath.airyai(z, derivative=1)}, 'mpmath']


def check_derivative(ans: Expr, f: Expr) -> None:
    """``d(ans)/dx == f`` numerically, for answers in known functions."""
    X_ = sympy.Symbol('x')
    fa = sympy.lambdify(X_, to_sympy(ans), MODULES)
    ff = sympy.lambdify(X_, to_sympy(f), MODULES)
    with mpmath.workdps(30):
        for point in POINTS:
            assert abs(mpmath.diff(fa, point) - ff(point)) < mpmath.mpf(10)**-15


# -- the special polynomials of Riccati monomials over C(x)

def test_kovacic_proves_no_special_polynomial() -> None:
    # Dt == t**2 + x (Airy's Riccati equation), x - t**2, t**2 + 1/x: no
    # algebraic solution of degree 1 or 2 by Kovacic's necessary conditions
    # (Kovacic 1986, Section 2.1), so Sirr is empty: at most two roots of
    # special polynomials exist for a Riccati monomial (cross ratio).
    # NotImplementedError before.
    for Dt, r in ((t**2 + x, -x), (x - t**2, x), (t**2 + 1/x, -1/x)):
        DE = tower(Dt)
        assert riccati_normal_form(DE) == F(r)
        assert kovacic_excludes_degree_two(F(r), x)
        assert degree_one_special_primes(DE) == []
        # special_denom: no special denominator at all
        assert special_denom(P(1), P(t), P(1), P(1), P(1), DE)[3] == P(1)
    # r == x**2 + 1 (exp(x**2/2)) or r == x**2 (Weber's equation): case 1
    # is possible, nothing is excluded by the necessary conditions. The
    # special polynomials were left unknown (NotImplementedError) here in
    # round 29; since round 30, task K1, the complete Kovacic cases 1 and 2
    # (riccati.py, test_round30_K1.py) decide them: none for r == x**2, and
    # for r == -2/x**2 the two primes t + (1 -+ sqrt(-7))/(2*x) of the
    # solutions x**m, m == (1 +- sqrt(-7))/2
    assert not kovacic_excludes_degree_two(F(x**2 + 1), x)
    assert degree_one_special_primes(tower(t**2 - x**2)) == []
    assert len(degree_one_special_primes(tower(t**2 + 2/x**2))) == 2


def test_constant_coefficient_specials() -> None:
    # Dt == eta*P(t), eta == D(x**2), P with rational coefficients: Sirr is the
    # factors of P (the residues of dtheta/P(theta) == d(x**2) on the curve
    # of a root theta). NotImplementedError before (degree 3 or more).
    DE = tower(2*x*(t**3 - 2)*(t - 1))
    primes, others = constant_coefficient_specials(DE) or ([], [])
    assert [p.p for p in primes] == [P(t - 1)] and others == [P(t**3 - 2)]
    DE = tower((t - 1)*(t - 2)*(t + 3))
    assert sorted(str(p.p) for p in degree_one_special_primes(DE)) == sorted([str(P(t - 2)), str(P(t - 1)),
                                                                              str(P(t + 3))])
    DE = tower(t**3 - 2*t)      # t, t**2 - 2 (roots +-sqrt(2))
    assert len(degree_one_special_primes(DE)) == 3
    # eta == 1/x is not a derivative in Q(x): Dt == (t**3 - t)/x has the
    # special polynomial t**2 - 1/(1 - c*x**2) for every constant c; refused
    assert constant_coefficient_specials(tower((t**3 - t)/x)) is None
    raises(NotImplementedError, lambda: degree_one_special_primes(tower((t**3 - t)/x)))
    # a cubic factor: its roots are constants outside the field
    raises(NotImplementedError, lambda: degree_one_special_primes(tower(t**3 - 2)))


# -- rational solutions of linear differential equations

def test_rational_solutions() -> None:
    zero, one = RationalFunction.from_int(0), RationalFunction.from_int(1)
    # Airy's operator: -y'' + x*y == x has the solution 1
    assert rational_solutions([([F(x), zero, -one], [F(x)])], 1, x) == [([one], one)]
    # (x**2 + 1)*y' + 2*x*y == 0: 1/(x**2 + 1), a pole at an irreducible
    # quadratic factor (the resultant of the indicial equations)
    found = rational_solutions([([F(2*x), F(x**2 + 1)], [])], 0, x)
    assert len(found) == 1 and (found[0][1]*F(x**2 + 1)).diff(x).is_zero
    # x**2*y'' + 4*x*y' + 2*y == c1*x + c2: y == c1*x/12 + c2/2 + d1/x + d2/x**2
    ops = [F(2), F(4*x), F(x**2)]
    basis = rational_solutions([(ops, [F(x), one])], 2, x)
    assert len(basis) == 4
    for c, y in basis:
        assert apply_operator(ops, y, x) == c[0]*F(x) + c[1]
    # y' == c/x has a rational solution only for c == 0 (the logarithm)
    assert rational_solutions([([zero, one], [F(1/x)])], 1, x) == [([zero], one)]


# -- the cancellation case of the polynomial Risch differential equation

def test_cancellation_by_linear_ode() -> None:
    # t == Ai'(x)/Ai(x), Dt == x - t**2: Dq + t*q == x is the equation of
    # the integral of x*Ai(x) (y*Ai(x) with D(Ai) == t*Ai); deg(b) == 1 ==
    # deg(Dt) - 1 and -lc(b)/lc(Dt) == 1: the cancellation case at n == 1,
    # q == t. NotImplementedError before.
    DE = tower(x - t**2)
    q = solve_poly_rde(P(t), P(x), 1, DE)
    assert q == P(t)
    # Dq + (x - t)*q == t at n == 1: q == q1*t + q0 gives q0 == q1' + x*q1 - 1
    # and q1'' + 2*x*q1' + (x**2 + x + 1)*q1 == x (with Dt == t**2 + x), whose
    # polynomial solutions would need x**(N + 2) == x: no solution
    DE = tower(t**2 + x)
    raises(NonElementaryIntegralException, lambda: solve_poly_rde(P(x - t), P(t), 1, DE))
    # Dt == t**3 - 2 (no root of degree at most 2): solutions of every degree
    DE = tower(t**3 - 2)
    for n, sol in ((1, t*x + 1), (2, t**2*x + 1), (3, t**3 + t*x)):
        b = P(-3*n*t**2 + 1)
        c = derivation(P(sol), DE) + b*P(sol)
        q = solve_poly_rde(b, c, n, DE)
        assert (derivation(q, DE) + b*q - c).is_zero


def test_parametric_cancellation_by_linear_ode() -> None:
    # every nullspace vector of the answer is a solution, and the known
    # solutions are found. NotImplementedError before.
    for Dt in (x - t**2, t**3 + x):
        DE = tower(Dt)
        lam = DE.d.LC().as_expr()
        b = P(-2*lam*t**(DE.d.degree() - 1) + 1)
        sols = [P(t**2 + x*t), P(x*t + 1)]
        Q = [derivation(s, DE) + b*s for s in sols] + [P(t), P(x**2*t)]
        H, A = param_poly_rischDE(P(1), b, Q, 2, DE)
        found = []
        for v in A.nullspace():
            c = [v[k, 0] for k in range(len(Q))]
            q = TowerPoly.zero(t)
            for j, h in enumerate(H):
                if v[len(Q) + j, 0]:
                    q = q + h.mul_ground(v[len(Q) + j, 0])
            rhs = TowerPoly.zero(t)
            for ck, qk in zip(c, Q):
                if ck:
                    rhs = rhs + qk.mul_ground(ck)
            assert (derivation(q, DE) + b*q - rhs).is_zero
            found.append(q)
        assert P(t**2 + x*t) in found and P(x*t + 1) in found


def test_projection_at_a_nonconstant_special_point() -> None:
    # t - x is special for Dt == -t**2 + x**2 + 1 (D(x) == Dt(x)): the
    # projection at t == x works as at a constant root. ValueError ("Dt does
    # not vanish at t == alpha") before.
    DE = tower(-t**2 + x**2 + 1)
    b = P(2*t)
    q = P(t**2 + x*t)
    c = derivation(q, DE) + b*q
    H, A = prde_cancel_special(b, [c], 2, DE, F(x))
    solutions = []
    for v in A.nullspace():
        if v[0, 0].is_zero:
            continue
        s = TowerPoly.zero(t)
        for j, h in enumerate(H):
            if v[1 + j, 0]:
                s = s + h.mul_ground(v[1 + j, 0]/v[0, 0])
        assert (derivation(s, DE) + b*s - c).is_zero
        solutions.append(s)
    assert solutions


def test_refusals_outside_c_of_x() -> None:
    # over Q(x, exp(x)) a Riccati monomial without a constant root keeps
    # refusing: no Kovacic there, and the linear differential equation of the
    # cancellation case has coefficients outside C(x)
    DE = DifferentialExtension.manual([X, TowerPoly.from_expr(e, e), P(t**2 + e)])
    raises(NotImplementedError, lambda: degree_one_special_primes(DE))
    q = P(t**2 + e*t)
    b = P(-2*t)
    c = derivation(q, DE) + b*q
    raises(NotImplementedError, lambda: solve_poly_rde(b, c, 2, DE))


# -- integration over the other monomials

def test_integrate_airy() -> None:
    # Q(x, t, u) with t == Ai'(x)/Ai(x) (Dt == x - t**2) and u == Ai(x)
    # (Du == t*u). "Only exponential, logarithmic, hypertangent and primitive
    # extensions are currently supported." (NotImplementedError) before.
    for f, expected in ((x*u, airyaiprime(x)), (t*u, airyai(x)), (x**2*u, None)):
        fa, fd = frac_in(F(f), u, cancel=True)
        DE = DifferentialExtension.manual([X, P(x - t**2), TowerPoly.from_expr(t*u, u)],
                                          Tfuncs=[Lambda(i, airyaiprime(i)/airyai(i)), Lambda(i, airyai(i))],
                                          fa=fa, fd=fd)
        result = risch_integrate(f, x, extension=DE)
        assert not result.has(NonElementaryIntegral)
        if expected is not None:
            assert result == expected
        check_derivative(result, f.subs(u, airyai(x)).subs(t, airyaiprime(x)/airyai(x)))
    # the integral of Ai(x) is not elementary over Q(x, t, u): its Risch
    # differential equation Dy + t*y == 1 has no solution in Q(x, t)
    # (Sirr == {} by Kovacic's conditions, then the degree bound and the
    # cancellation case at n == 1 are decided)
    fa, fd = frac_in(F(u), u, cancel=True)
    DE = DifferentialExtension.manual([X, P(x - t**2), TowerPoly.from_expr(t*u, u)], fa=fa, fd=fd)
    ans, rest = risch_integrate_separate(u, x, DE)
    assert ans == 0 and isinstance(rest, NonElementaryIntegral)


def test_integrate_riccati_with_special_polynomials() -> None:
    # t == tanh(x), Dt == 1 - t**2: the integral of tanh is x - log(tanh + 1)
    for f in (t, 1/(t - 1), 1/(t - 1)**2, t**3 + t):
        DE = DifferentialExtension.manual([X, P(1 - t**2)], Tfuncs=[Lambda(i, tanh(i))],
                                          fa=frac_in(F(f), t, cancel=True)[0],
                                          fd=frac_in(F(f), t, cancel=True)[1])
        ans, rest = risch_integrate_separate(f, x, DE)
        assert rest == 0
        check_derivative(ans, f.subs(t, tanh(x)))
    # roots outside the field, nonconstant special points
    for Dt, f in ((t**2 - 2, t), (-t**2 + x**2 + 1, t), (-t**2 + x**2 + 1, (t + x)/(t - x) + t),
                  (t**2 + 1/x, t**2 + 1/x)):
        ans, rest = risch_integrate_separate(f, x, tower(Dt, f))
        assert rest == 0
        check_identity(ans, f, Dt)
    # 1/(t - x)**2 at the special prime t - x (D(t - x) == -(t + x)*(t - x)):
    # the coefficient b of 1/(t - x)**2 in an integral solves b' + 4*x*b == 1,
    # which has no solution in Q(x) (a pole of b stays a pole of higher order
    # on the left, a polynomial b of degree m gives degree m + 1), and it is
    # unique, so there is no elementary integral (module nonlinear.py)
    f = 1/(t - x)**2
    assert isinstance(risch_integrate_separate(f, x, tower(-t**2 + x**2 + 1, f))[1], NonElementaryIntegral)


def test_integrate_nonelementary_verdicts() -> None:
    # Dt == x - t**2 has no special polynomial (Kovacic): after polynomial
    # reduction x*t + 1 and 2*t (degree 1 < deg(Dt)) are not in Q(x), so by
    # Liouville's theorem they have no elementary integral (an integral would
    # be v + logarithms with v in Q(x)[t] of degree 0, module nonlinear.py)
    ans, rest = risch_integrate_separate(x*t + 1, x, tower(x - t**2, x*t + 1))
    assert ans == 0 and isinstance(rest, NonElementaryIntegral)
    ans, rest = risch_integrate_separate(x - t**2 + 2*t, x, tower(x - t**2, x - t**2 + 2*t))
    assert ans == T(x) and rest == NonElementaryIntegral(2*T(x), x)
    # 1/(t + x): a simple pole at a normal prime, a nonconstant residue
    # (Theorem 5.6.1 of Bronstein's book)
    ans, rest = risch_integrate_separate(1/(t + x), x, tower(x - t**2, 1/(t + x)))
    assert ans == 0 and isinstance(rest, NonElementaryIntegral)
    # Dt == 2*x*(t - 1)*(t**3 - 2): 1/(t - 1) at the special prime t - 1 of
    # the first kind would need Db + 2*x*b == 1 in Q(x), which has no solution
    f = 1/(t - 1)
    ans, rest = risch_integrate_separate(f, x, tower(2*x*(t - 1)*(t**3 - 2), f))
    assert isinstance(rest, NonElementaryIntegral)
    # Dt == t + 1/x (no special polynomial: D(a0) == a0 + 1/x has no
    # rational solution): t**2 needs r1' + r1 == -1/x in Q(x)
    ans, rest = risch_integrate_separate(t**2, x, tower(t + 1/x, t**2))
    assert isinstance(rest, NonElementaryIntegral)


def test_integrate_constant_coefficients_of_higher_degree() -> None:
    # Dt == t**3 - 2: the logarithms of the factors t - 2**(1/3)*w over the
    # closure, through the rational integral of t/(t**3 - 2) in t
    for f in (t, 3*t**2*(t**3 - 2) + x, t**2 + 2*t + 1/x):
        ans, rest = risch_integrate_separate(f, x, tower(t**3 - 2, f))
        assert rest == 0
        check_identity(ans, f, t**3 - 2)
    # x*t: the coefficients of t and t**2 must be constant multiples of
    # eta == 1 (Lagrange's interpolation, module nonlinear.py)
    ans, rest = risch_integrate_separate(x*t, x, tower(t**3 - 2, x*t))
    assert isinstance(rest, NonElementaryIntegral)
    # poles at the special polynomial t**3 - 2 (or t**2 - a): the principal
    # parts solve Risch differential equations in the residue field
    # Q(2**(1/3))(x), as a first order system over Q(x) of size 3 reduced to
    # one equation of order 3 (NotImplementedError before)
    for Dt, f in ((t**3 - 2, 1/(t**3 - 2)), (t**3 - 2, x/(t**3 - 2)), (t**2 - a, 1/(t**2 - a)),
                  (t**2 - a, x/(t**2 - a)), (t**3 - 2, x/(t**3 - 2)**2 + (t**2 - 2*x)/(t**3 - 2))):
        ans, rest = risch_integrate_separate(f, x, tower(Dt, f))
        assert rest == 0
        values = {a: Rational(3, 7)}
        check_identity(ans.subs(values), f.subs(values), Dt.subs(values))
    # 1/(x*(t**3 - 2)): the coefficient b of 1/(t**3 - 2) solves b' -
    # 3*theta**2*b == 1/x at each root theta: a pole of b at 0 has a higher
    # order on the left, and a polynomial b leaves -3*theta**2*b; no solution
    # in Q(theta)(x), and it is unique (first kind): not elementary.
    # Likewise 1/(t**3 - 2) when Dt == x*(t**3 - 2) (b' - 3*x*theta**2*b == 1).
    for Dt, f in ((t**3 - 2, 1/(x*(t**3 - 2))), (x*(t**3 - 2), 1/(t**3 - 2))):
        assert isinstance(risch_integrate_separate(f, x, tower(Dt, f))[1], NonElementaryIntegral)


def test_constant_coefficients_with_parameters() -> None:
    # Dt == t**2 - a**2: the special polynomials t - a, t + a (the factors of
    # Dt over Q(a)); Dt == t**2 - a: t**2 - a, irreducible (its roots
    # +-sqrt(a) are not in Q(a)). NotImplementedError before for both.
    primes = degree_one_special_primes(tower(t**2 - a**2))
    assert sorted(str(p.p) for p in primes) == sorted([str(P(t - a)), str(P(t + a))])
    raises(NotImplementedError, lambda: degree_one_special_primes(tower(t**2 - a)))
    found = constant_coefficient_specials(tower(t**2 - a))
    assert found is not None and found[0] == [] and found[1] == [P(t**2 - a)]
    # integrals: the logarithms of t**2 - a come from the rational integral
    # of R(t)/(t**2 - a) in t; t**2 - a**2 is handled prime by prime
    for Dt, f in ((t**2 - a, t), (t**2 - a, t**3), (t**2 - a, 1/(t - 1)), (t**2 - a**2, 1/(t - a)**2),
                  (t**2 - a**2, t), ((t - a)*(t - b)*(t + 1), t), (t**3 - a, t)):
        ans, rest = risch_integrate_separate(f, x, tower(Dt, f))
        assert rest == 0
        check_identity(ans.subs({a: Rational(3, 7), b: Rational(-5, 2)}),
                       f.subs({a: Rational(3, 7), b: Rational(-5, 2)}), Dt.subs({a: Rational(3, 7), b: Rational(-5, 2)}))
    # Dt == x*(t**2 - a): the coefficient of t in q2 == t must be a constant
    # multiple of eta == x (module nonlinear.py): not elementary
    assert isinstance(risch_integrate_separate(t, x, tower(x*(t**2 - a), t))[1], NonElementaryIntegral)
    # the cancellation case over t**2 - a (no constant root in Q(a)): by the
    # linear differential equation
    DE = tower(t**2 - a)
    q = P(t**2 + x*t + a)
    bb = P(-2*t + x)
    c = derivation(q, DE) + bb*q
    sol = solve_poly_rde(bb, c, 2, DE)
    assert (derivation(sol, DE) + bb*sol - c).is_zero


def test_special_denominator_at_higher_degree_special_polynomials() -> None:
    # Dq + 3*t**2*q == c with Dt == t**3 - 2: D(1/(t**3 - 2)) == -3*t**2/(t**3
    # - 2), so a solution may have t**3 - 2 in its denominator although c
    # has it only once; the cancellation order -1 is found in the residue
    # field Q(2**(1/3))(x) (rde.special_denom raised NotImplementedError
    # before). Likewise t**2 - a, irreducible over Q(a)(x).
    for Dt, b, q in ((t**3 - 2, 3*t**2, (x + t)/(t**3 - 2)), (t**3 - 2, 6*t**2, x/(t**3 - 2)**2),
                     (t**3 - 2, 3*t**2 + x, (t + 1)/(t**3 - 2)), (x*(t**3 - 2), 3*x*t**2 + 1/x, 1/(t**3 - 2)),
                     (t**2 - a, 2*t, x/(t**2 - a))):
        DE = tower(Dt)
        qa, qd = frac_in(F(q), t, cancel=True)
        c = (qd*derivation(qa, DE) - qa*derivation(qd, DE)).as_element()/(qd*qd).as_element() + F(b)*F(q)
        ba, bd = frac_in(F(b), t, cancel=True)
        ca, cd = frac_in(c, t, cancel=True)
        ya, yd = rischDE(ba, bd, ca, cd, DE)
        assert (yd*derivation(ya, DE) - ya*derivation(yd, DE)).as_element()/(yd*yd).as_element() + \
            F(b)*(ya.as_element()/yd.as_element()) == c
    # integrals with exp(x) above t: u*(g + Dg) == D(u*g)
    for Dt in (t**3 - 2, t**2 - a):
        DE0 = tower(Dt)
        for g in ((x + t)/Dt, x/Dt**2, t/Dt + x):
            ga, gd = frac_in(F(g), t, cancel=True)
            dg = (gd*derivation(ga, DE0) - ga*derivation(gd, DE0)).as_element()/(gd*gd).as_element()
            fe = (F(g) + dg)*F(u)
            fa, fd = frac_in(fe, u, cancel=True)
            DE = DifferentialExtension.manual([X, P(Dt), TowerPoly.from_expr(u, u)],
                                              Tfuncs=[Lambda(i, T(i)), Lambda(i, exp(i))], fa=fa, fd=fd)
            ans, rest = risch_integrate_separate(fe.as_expr(), x, DE)
            assert rest == 0
            values = {a: Rational(3, 7)}
            check_identity(ans.subs(values), fe.as_expr().subs(u, exp(x)).subs(values), Dt.subs(values))


def test_no_cancel_b_small_with_b_zero() -> None:
    # Dq == c0 with c0 in k at the degree 0, over a nonlinear monomial: the
    # in-field integration over k. NonElementaryIntegralException ("deg(b)
    # != deg(c) in the m == 0 case") before, for the hypertangent too.
    assert solve_poly_rde(P(0), P(1), 0, tower(t**3 - 2)) == P(x)
    assert solve_poly_rde(P(0), P(x), 0, tower(t**2 + 1)) == P(x**2/2)
    # 1/x is not a derivative in Q(x)
    raises(NonElementaryIntegralException, lambda: solve_poly_rde(P(0), P(1/x), 0, tower(t**2 + 1)))


def test_integrate_linear_monomials() -> None:
    # Dt == t + x (t == c*exp(x) - x - 1, t + x + 1 special: in s == t + x + 1
    # a hyperexponential monomial), Dt == t/x + 1 (t == x*log(x) + c*x, no
    # special polynomial, x**-1*t a primitive), Dt == t + 1/x (no special
    # polynomial: D(a0) == a0 + 1/x has no rational solution).
    # NotImplementedError before.
    for Dt, f in ((t + x, t), (t + x, 1/(t + x + 1)), (t + x, t**2 + x*t), (t + x, t + 1/(t + x + 1)**2),
                  (t/x + 1, t), (t/x + 1, t**2), (t + 1/x, t)):
        ans, rest = risch_integrate_separate(f, x, tower(Dt, f))
        assert rest == 0
        check_identity(ans, f, Dt)
    # 1/(x*(t + x + 1)) at the special prime t + x + 1 (D(t + x + 1) == t + x
    # + 1): Db - b == 1/x has no solution in Q(x), and the solution is
    # unique, so there is no elementary integral
    f = 1/(x*(t + x + 1))
    assert isinstance(risch_integrate_separate(f, x, tower(t + x, f))[1], NonElementaryIntegral)
    # Dt == t + 1/x: 1/(t + 1) has the nonconstant residue 1/(1/x - 1)
    # (Theorem 5.6.1), and x*t would need r1' + r1 == x with... (any v in
    # Q(x)[t] with D(v) - x*t in Q(x) has v == r1*t, r1' + r1 == x: r1 == x - 1
    # works, so only the first term is not elementary)
    f = x*t + 1/(t + 1)
    assert isinstance(risch_integrate_separate(f, x, tower(t + 1/x, f))[1], NonElementaryIntegral)
    # t**2 needs r2 == 1/2 and r1' + r1 == -1/x, which has no solution in Q(x)
    assert isinstance(risch_integrate_separate(t**2, x, tower(t + 1/x, t**2))[1], NonElementaryIntegral)


def test_recognize_derivative_at_riccati_special_primes() -> None:
    # t == tanh(x): D(b/(t - 1)**2) has the coefficient Db + 4*b at the order
    # 2, so 1/(t - 1)**2 is a derivative up to a polynomial (b == 1/4), and
    # 1/(x*(t - 1)) is not (Db + 2*b == 1/x has no solution in Q(x)).
    # NotImplementedError before.
    DE = tower(1 - t**2)
    assert recognize_derivative(P(1), P((t - 1)**2), DE) is True
    assert recognize_derivative(P(1), P(x*(t - 1)), DE) is False
    # at t**3 - 2 (Dt == t**3 - 2): D((x + t)/(t**3 - 2)) is a derivative,
    # 1/(x*(t**3 - 2)) is not (see test_integrate_constant_coefficients_of_
    # higher_degree). NotImplementedError before.
    DE = tower(t**3 - 2)
    assert recognize_derivative(P(-2*t**3 - 3*x*t**2 - 1), P(t**3 - 2), DE) is True
    assert recognize_derivative(P(1), P(x*(t**3 - 2)), DE) is False
    # a special factor other than t of a hyperexponential monomial would
    # make t algebraic: ValueError (NotImplementedError before)
    DE = tower(t)
    raises(ValueError, lambda: _special_part_is_derivative(P(1), P(t - 1), DE))

