"""Round 30, task K1: Riccati and other nonlinear monomials.

Every test fails on the code before the round (NotImplementedError, an
ImportError of the new modules riccati.py and algebraic_solutions.py, a
ValueError, or a wrong "nonelementary" verdict). Every antiderivative is
checked by the derivation of the tower and numerically with mpmath at real,
negative and complex points; every special polynomial by ``p | Dp``; every
nonelementary verdict comes with the theorem that proves it.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Mapping, Optional, Union

import mpmath
import sympy
from pytest import raises

from sympy_extras.core import I, Integer, Lambda, Rational, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Function
from sympy_extras.core.symbol import Symbol
from sympy_extras.interop import to_sympy
from sympy_extras.integrals.risch.rde import special_denom
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral, derivation, frac_in,
                                                risch_integrate_separate)
from sympy_extras.integrals.risch.specials import degree_one_special_primes
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

x, t, u, i = Symbol('x'), Symbol('t'), Symbol('u'), Symbol('i')
X = TowerPoly.from_expr(1, x)
T = Function('T')
U = Function('U')
Like = Union[Expr, int]

POINTS = (mpmath.mpf('0.7'), mpmath.mpf('-1.3'), mpmath.mpc('0.4', '0.9'))
T_POINTS = (mpmath.mpf('0.3'), mpmath.mpf('-2.1'), mpmath.mpc('1.1', '-0.6'))
U_POINTS = (mpmath.mpf('1.7'), mpmath.mpf('-0.4'), mpmath.mpc('-0.5', '0.8'))


def F(e: Like) -> RationalFunction:
    return RationalFunction.from_int(e) if isinstance(e, int) else RationalFunction.from_expr(e)


def P(e: Like) -> TowerPoly:
    return TowerPoly.from_expr(e, t)


def tower(Dt: Like, f: Like = 0) -> DifferentialExtension:
    """``Q(x, t)`` with ``Dt``, ``t == T(x)``, and the integrand ``f``."""
    fa, fd = frac_in(F(f), t, cancel=True)
    return DifferentialExtension.manual([X, P(Dt)], Tfuncs=[Lambda(i, T(i))], fa=fa, fd=fd)


def tower2(D1: Like, s1: Symbol, D2: Like, s2: Symbol, f: Like) -> DifferentialExtension:
    """``Q(x, s1, s2)`` with ``D(s1) == D1``, ``D(s2) == D2``, ``t == T(x)``
    and ``u == U(x)``, and the integrand ``f``."""
    fa, fd = frac_in(F(f), s2, cancel=True)
    names = {t: T, u: U}
    return DifferentialExtension.manual([X, TowerPoly.from_expr(D1, s1), TowerPoly.from_expr(D2, s2)],
                                        Tfuncs=[Lambda(i, names[s1](i)), Lambda(i, names[s2](i))], fa=fa, fd=fd)


def _expr(e: Like) -> Expr:
    return Integer(e) if isinstance(e, int) else e


def check_identity(ans: Expr, rest: Optional[Expr], f: Like, derivatives: Mapping[str, Like]) -> None:
    """``D(ans) + rest == f`` in the tower (``t == T(x)``, ``u == U(x)``,
    their derivatives given), with ``x``, ``t`` and ``u`` independent, at
    real, negative and complex points."""
    X_, T_, U_ = sympy.Symbol('x'), sympy.Symbol('t'), sympy.Symbol('u')
    back = {sympy.Function('T')(X_): T_, sympy.Function('U')(X_): U_}
    g = to_sympy(ans).subs(back)
    expr = sympy.diff(g, X_) - to_sympy(_expr(f))
    if rest is not None:
        expr += to_sympy(rest).subs(back)
    for name, Dv in derivatives.items():
        expr += to_sympy(_expr(Dv))*sympy.diff(g, sympy.Symbol(name))
    fn = sympy.lambdify((X_, T_, U_), expr, 'mpmath')
    with mpmath.workdps(30):
        for xv, tv, uv in zip(POINTS, T_POINTS, U_POINTS):
            assert abs(fn(xv, tv, uv)) < mpmath.mpf(10)**-20


def integrate(f: Like, DE: DifferentialExtension, derivatives: Mapping[str, Like]) -> tuple[Expr, Expr]:
    """``risch_integrate_separate`` with the identity checked; the part
    left is 0 or a :class:`NonElementaryIntegral`."""
    ans, rest = risch_integrate_separate(_expr(f), x, DE)
    integrand: Optional[Expr] = None
    if rest != Integer(0):
        assert isinstance(rest, NonElementaryIntegral)
        integrand = rest.function
    check_identity(ans, integrand, f, derivatives)
    return ans, rest


def is_special(p: TowerPoly, DE: DifferentialExtension) -> bool:
    return derivation(p, DE).rem(p).is_zero


# -- 1. Kovacic's cases 1 and 2, complete over QQ (riccati.py)

def test_rational_riccati_solutions() -> None:
    # all the solutions in QQ(x) of w' + w**2 == r (Kovacic's case 1, the
    # poles grouped by irreducible factors over QQ)
    from sympy_extras.integrals.risch.riccati import rational_riccati_solutions, symmetric_square_solutions
    assert rational_riccati_solutions(F(x**2 - 1), x) == [F(-x)]
    assert rational_riccati_solutions(F(x**2 + 1), x) == [F(x)]
    assert rational_riccati_solutions(F(x**4 + 2*x), x) == [F(x**2)]
    # r == (x**2 + 1)**-2: w == x/(x**2 + 1), poles at the conjugate +-I
    assert rational_riccati_solutions(F(1/(x**2 + 1)**2), x) == [F(x/(x**2 + 1))]
    # Weber's equation z'' == x**2*z and Airy's z'' == x*z: no rational w
    assert rational_riccati_solutions(F(x**2), x) == []
    assert rational_riccati_solutions(F(x), x) == []
    # case 2: phi == w1 + w2 for conjugate algebraic w1, w2 (Kovacic's
    # Section 4.1): r == 1/(4*x) - 3/(16*x**2), w == -1/(4*x) +- 1/(2*sqrt(x))
    assert symmetric_square_solutions(F(1/(4*x) - Rational(3, 16)/x**2), x) == [F(1/(2*x))]
    # w1, w2 == (1 +- sqrt(-7))/(2*x) for r == -2/x**2, conjugate over a
    # constant extension: phi == 1/x
    assert symmetric_square_solutions(F(-2/x**2), x) == [F(1/x)]
    assert symmetric_square_solutions(F(x), x) == []


def test_kovacic_decides_weber() -> None:
    # Dt == t**2 - x**2 (r == x**2, Weber's equation): NotImplementedError
    # before (case 1 possible by the orders, no rational solution found).
    # Kovacic's cases 1 and 2 give nothing, case 3 is impossible for a
    # monomial (riccati.py: at most two algebraic solutions, cross ratio),
    # so Sirr is empty.
    from sympy_extras.integrals.risch.riccati import riccati_specials
    DE = tower(t**2 - x**2)
    found = riccati_specials(DE)
    assert found.points == [] and found.quadratic is None
    assert degree_one_special_primes(DE) == []
    # no special denominator in the Risch differential equations
    assert special_denom(P(1), P(t), P(1), P(1), P(1), DE)[3] == P(1)
    D = {'t': t**2 - x**2}
    # int(t): Sirr empty, so an elementary integral is v + c*log(...) with
    # v in k and no logarithm of a polynomial in t (Liouville's theorem,
    # Bronstein's book Section 5.4/5.6); t is not in k: nonelementary
    ans, rest = integrate(t, tower(t**2 - x**2, t), D)
    assert ans == Integer(0) and isinstance(rest, NonElementaryIntegral)
    # 1/(t - x) == D(-log(t - x)) + x + t (t - x is normal: residue -1)
    ans, rest = integrate(1/(t - x), tower(t**2 - x**2, 1/(t - x)), D)
    assert isinstance(rest, NonElementaryIntegral)
    ans, rest = integrate(t**2, tower(t**2 - x**2, t**2), D)
    assert rest == Integer(0)


def test_conjugate_pair_over_constant_extension() -> None:
    # Dt == t**2 + 2/x**2: the solutions -m/x, m**2 - m + 2 == 0, conjugate
    # over QQ(sqrt(-7)); NotImplementedError before (a special polynomial of
    # degree 2 over QQ(x), not computed)
    DE = tower(t**2 + 2/x**2)
    primes = degree_one_special_primes(DE)
    assert len(primes) == 2
    for prime in primes:
        assert is_special(prime.p, DE)
    alphas = {prime.alpha for prime in primes}
    assert alphas == {F((-1 + sqrt(7)*I)/(2*x)), F((-1 - sqrt(7)*I)/(2*x))}
    D = {'t': t**2 + 2/x**2}
    q = t**2 + t/x + 2/x**2
    for f in (t, 1/q, t/q, 1/q**2, t**2):
        ans, rest = integrate(f, tower(t**2 + 2/x**2, f), D)
        assert rest == Integer(0)
    # x*t: no constant c makes x*t - c*D(t - alpha)/(t - alpha) an element
    # of k (the coefficient of t is x), nonelementary
    ans, rest = integrate(x*t, tower(t**2 + 2/x**2, x*t), D)
    assert isinstance(rest, NonElementaryIntegral)


def test_quadratic_special_polynomial() -> None:
    # Dt == t**2 - 1/(4*x) + 3/(16*x**2): the solutions -1/(4*x) +-
    # 1/(2*sqrt(x)) are conjugate over Qbar(x), and the special polynomial
    # q == t**2 + t/(2*x) + (1 - 4*x)/(16*x**2) is of the first kind (over
    # QQ(sqrt(x)) its factors are two special primes). NotImplementedError
    # before for every integrand with t.
    from sympy_extras.integrals.risch.riccati import riccati_specials
    Dt = t**2 - 1/(4*x) + Rational(3, 16)/x**2
    DE = tower(Dt)
    found = riccati_specials(DE)
    q = t**2 + t/(2*x) + (1 - 4*x)/(16*x**2)
    assert found.points == [] and found.quadratic == P(q)
    assert is_special(P(q), DE)
    D = {'t': Dt}
    for f in (t, 1/q, t/q, 1/q**2, (2*t + 1/(2*x))/q, t**2):
        ans, rest = integrate(f, tower(Dt, f), D)
        assert rest == Integer(0)
    # x*t: the only logarithm is log(q), D(log(q)) == 2*t + ... (the
    # coefficient of t is 2), and x*t - c*Dq/q is not in k for a constant c:
    # nonelementary (Liouville's theorem, Sirr == {q})
    ans, rest = integrate(x*t, tower(Dt, x*t), D)
    assert isinstance(rest, NonElementaryIntegral)


def test_quadratic_special_in_risch_differential_equations() -> None:
    # u == exp(Integral(t)) over Q(x, t), Dt as above: the Risch
    # differential equations Dy + t*y == g have special denominators at q,
    # whose order of cancellation riccati.quadratic_cancellation_order
    # bounds. NotImplementedError before.
    Dt = t**2 - 1/(4*x) + Rational(3, 16)/x**2
    q = t**2 + t/(2*x) + (1 - 4*x)/(16*x**2)
    D = {'t': Dt, 'u': t*u}
    DEq = tower(Dt)
    dq = derivation(P(q), DEq).as_expr()
    # D(u/q) == u*(t*q - Dq)/q**2
    f = u*(t*q - dq)/q**2
    ans, rest = integrate(f, tower2(Dt, t, t*u, u, f), D)
    assert rest == Integer(0)
    f = (2*t**2 - 1/(4*x) + Rational(3, 16)/x**2)*u
    ans, rest = integrate(f, tower2(Dt, t, t*u, u, f), D)
    assert rest == Integer(0)
    # Dy + t*y == 1 has no solution in Q(x, t): int(u) is not elementary
    # (Theorem 6.1.x of Bronstein's book, the hyperexponential case)
    ans, rest = integrate(u, tower2(Dt, t, t*u, u, u), D)
    assert isinstance(rest, NonElementaryIntegral)


def test_quadratic_cancellation_order() -> None:
    # The necessary condition at the places of the curve of q: the only
    # integer m with f - m*(Dq/q) a logarithmic derivative in Q(x)[t]/(q)
    from sympy_extras.integrals.risch.riccati import quadratic_cancellation_order
    Dt = t**2 - 1/(4*x) + Rational(3, 16)/x**2
    DE = tower(Dt)
    q = P(t**2 + t/(2*x) + (1 - 4*x)/(16*x**2))
    s = derivation(q, DE).exquo(q)
    # f == 3*s: m == 3 (f - 3*s == 0)
    assert quadratic_cancellation_order(s.mul_ground(F(3)), q, DE) == 3
    # f == x*t: the coefficient of t grows at infinity, no m
    assert quadratic_cancellation_order(P(x*t), q, DE) is None


# -- 2. deg(Dt) >= 3: no algebraic solution by the residue count

def test_residue_count_t3_plus_x() -> None:
    # Dt == t**3 + x: the branches at infinity theta == A*x**(1/3) + ...,
    # A**3 == -1, give d_delta*theta**2 the coefficient 2/9 of 1/x on each;
    # the residues at the poles of an algebraic solution are negative and
    # the residue theorem forbids a positive sum (algebraic_solutions.py):
    # no algebraic solution, Sirr empty. NotImplementedError before.
    from sympy_extras.integrals.risch.algebraic_solutions import branch_traces, no_algebraic_solutions
    DE = tower(t**3 + x)
    assert branch_traces(DE) == [(Fraction(1, 3), [Fraction(1), Fraction(1)], Fraction(2, 9)),
                                 (Fraction(1, 3), [Fraction(1), Fraction(-1), Fraction(1)], Fraction(4, 9))]
    assert no_algebraic_solutions(DE)
    assert degree_one_special_primes(DE) == []
    assert special_denom(P(1), P(t), P(1), P(1), P(1), DE)[3] == P(1)
    D = {'t': t**3 + x}
    # int(t), int(t**2): polynomials of degree less than deg(Dt) not in k,
    # with Sirr empty: nonelementary (Liouville's theorem, Section 5.4)
    for f in (t, t**2, 1/t):
        ans, rest = integrate(f, tower(t**3 + x, f), D)
        assert isinstance(rest, NonElementaryIntegral)
    # t**3 == Dt - x
    ans, rest = integrate(t**3, tower(t**3 + x, t**3), D)
    assert rest == Integer(0)
    f = 3*t**2*(t**3 + x)/(t**3 + 1)
    ans, rest = integrate(f, tower(t**3 + x, f), D)
    assert rest == Integer(0)
    # the Risch differential equations over Q(x, t): u == exp(Integral(t))
    D2 = {'t': t**3 + x, 'u': t*u}
    for f, elementary in (((t**3 + x + t**2)*u, True), (u*(t**2 - t**3 - x)/t**2, True), (u, False)):
        ans, rest = integrate(f, tower2(t**3 + x, t, t*u, u, f), D2)
        assert (rest == Integer(0)) == elementary


def test_residue_count_other_monomials() -> None:
    from sympy_extras.integrals.risch.algebraic_solutions import no_algebraic_solutions
    for Dt in (t**4 + x, t**3 + x**2, t**3 - x**3, t**3 + t - x, 2*t**3 + x, t**5 + x**2 + 1):
        assert no_algebraic_solutions(tower(Dt))
    # Dt == t**3 - x**3 + 1 has the solution x: the orbit A == 1 has the
    # trace 0, nothing is proved; nor for t**3 - 2 (constant solutions),
    # t**3 + x*t + 1 (a trace 0) and t**3 + 1/x (not a polynomial)
    for Dt in (t**3 - x**3 + 1, t**3 - 2, t**3 + x*t + 1, t**3 + 1/x):
        assert not no_algebraic_solutions(tower(Dt))
    # t**3 + x*t + 1: no special polynomial since round 32 (task RX: the
    # orbit of trace 0 has a divisor of negative degree,
    # test_round32_RX.py); t**3 + 1/x is still refused
    assert degree_one_special_primes(tower(t**3 + x*t + 1)) == []
    raises(NotImplementedError, lambda: degree_one_special_primes(tower(t**3 + 1/x)))


# -- 3. free directions at levels above C(x)

def test_free_logarithmic_directions_nonlinear() -> None:
    # u == exp(x**2), Dt == u*(1 - t**2): D(log(t + 1) - log(t - 1)) == 2*u
    # is in k == Q(x, u) and not a derivative in k: the coefficients of the
    # logarithms are fixed by the parametric elementary integration over k
    # (parametric.elementary_space). NotImplementedError before.
    D = {'u': 2*x*u, 't': u*(1 - t**2)}
    for f in (u*t + u, u*t - u, u*t, u*t + 2*u):
        ans, rest = integrate(f, tower2(2*x*u, u, u*(1 - t**2), t, f), D)
        assert rest == Integer(0)


def test_free_directions_linear() -> None:
    # Dt == u*t + u: s == t + 1 is hyperexponential, D(log(s)) == u is in k
    # and not a derivative in k. NotImplementedError before; the part left in
    # k was also handed down back-substituted (U(x) in place of u), a
    # ValueError once it was not 0.
    D = {'u': 2*x*u, 't': u*t + u}
    for f in (u*t, u*t + x*u, u*t + 2*x*u):
        ans, rest = integrate(f, tower2(2*x*u, u, u*t + u, t, f), D)
        assert rest == Integer(0)
    # Dt == -2*x*t + 1: D(u*t) == u is in k, a polynomial direction
    D = {'u': 2*x*u, 't': -2*x*t + 1}
    for f in (-2*x*t + 1 + u, t*u, -2*x*t + 1 + 2*u, 2*x*u*t + u*t):
        ans, rest = integrate(f, tower2(2*x*u, u, -2*x*t + 1, t, f), D)
        assert rest == Integer(0)


def test_linear_monomial_degree_bound() -> None:
    # Dt == t/x + 1 (t == x*log(x)): D(t**2/x**2) == 2*t/x**2, a polynomial
    # v of degree deg(f) + 1 (deg(Dv) >= deg(v) - 1 only). Before: the
    # degree of v was bounded by deg(f) and int(2*t/x**2) was claimed
    # nonelementary, a wrong verdict.
    D = {'t': t/x + 1}
    for f in (2*t/x**2, 2*t/x**2 + 1/t):
        ans, rest = integrate(f, tower(t/x + 1, f), D)
        assert rest == Integer(0)
