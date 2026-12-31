"""Round 32, task RX: the remaining Risch towers.

Every test fails on the code before the round (master c4582f74): a level of
the tower skipped (an answer missed, or a wrong "nonelementary" verdict
relative to the tower), NotImplementedError for Riccati monomials above
``C(x)`` and for ``Dt == t**3 + x*t + 1``, or the missing
``risch_integrate_partial``. Every antiderivative is checked by the
derivation of the tower and numerically with mpmath at real, negative and
complex points; every nonelementary verdict comes with the theorem which
proves it.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence, Union

import mpmath
import sympy
from pytest import raises

from sympy_extras.core import Integer, Lambda, Rational
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Function
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import atan, cos, exp, log, sin, tan
from sympy_extras.interop import to_sympy
from sympy_extras.integrals.risch.risch import (DifferentialExtension, Extension, NonElementaryIntegral, derivation,
                                                frac_in, risch_integrate_partial, risch_integrate_separate)
from sympy_extras.integrals.risch.specials import (degree_one_special_primes, is_liouvillian_level,
                                                   no_algebraic_solution_orbits)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly

x, t, u, w, i = Symbol('x'), Symbol('t'), Symbol('u'), Symbol('w'), Symbol('i')
X = TowerPoly.from_expr(1, x)
T = Function('T')
U = Function('U')
W = Function('W')
Like = Union[Expr, int]

POINTS = (mpmath.mpf('0.7'), mpmath.mpf('-1.3'), mpmath.mpc('0.4', '0.9'))
T_POINTS = (mpmath.mpf('0.3'), mpmath.mpf('-2.1'), mpmath.mpc('1.1', '-0.6'))
U_POINTS = (mpmath.mpf('1.7'), mpmath.mpf('-0.4'), mpmath.mpc('-0.5', '0.8'))
W_POINTS = (mpmath.mpf('-0.9'), mpmath.mpf('2.3'), mpmath.mpc('0.6', '0.3'))
NAMES = {t: T, u: U, w: W}


def F(e: Like) -> RationalFunction:
    return RationalFunction.from_int(e) if isinstance(e, int) else RationalFunction.from_expr(e)


def _expr(e: Like) -> Expr:
    return Integer(e) if isinstance(e, int) else e


def tower(levels: Sequence[tuple[Like, Symbol]], f: Like, exts: Optional[list[Optional[Extension]]] = None,
          extargs: Optional[list[Optional[Expr]]] = None) -> DifferentialExtension:
    """``Q(x, ...)`` with the generators and their derivatives ``levels``
    above ``x`` (``t == T(x)``, ``u == U(x)``, ``w == W(x)``), the labels
    ``exts`` and the integrand ``f``."""
    top = levels[-1][1]
    fa, fd = frac_in(F(f), top, cancel=True)
    return DifferentialExtension.manual([X] + [TowerPoly.from_expr(d, s) for d, s in levels], exts=exts,
                                        extargs=extargs, Tfuncs=[Lambda(i, NAMES[s](i)) for _, s in levels],
                                        fa=fa, fd=fd)


def check_identity(ans: Expr, rest: Optional[Expr], f: Like, derivatives: Mapping[Symbol, Like]) -> None:
    """``D(ans) + rest == f`` in the tower (``x``, ``t``, ``u``, ``w``
    independent, the derivatives of ``t``, ``u``, ``w`` given), at real,
    negative and complex points."""
    X_ = sympy.Symbol('x')
    gens = {s: sympy.Symbol(s.name) for s in (t, u, w)}
    back = {sympy.Function(NAMES[s].name)(X_): gens[s] for s in (t, u, w)}
    g = to_sympy(ans).subs(back)
    expr = sympy.diff(g, X_) - to_sympy(_expr(f))
    if rest is not None:
        expr += to_sympy(rest).subs(back)
    for s, Ds in derivatives.items():
        expr += to_sympy(_expr(Ds))*sympy.diff(g, gens[s])
    fn = sympy.lambdify((X_, gens[t], gens[u], gens[w]), expr, 'mpmath')
    for values in zip(POINTS, T_POINTS, U_POINTS, W_POINTS):
        assert abs(fn(*values)) < mpmath.mpf(10)**-9


def integrate(f: Like, DE: DifferentialExtension, derivatives: Mapping[Symbol, Like]) -> tuple[Expr, Expr]:
    """``risch_integrate_separate`` with the identity checked; the part left
    is 0 or a :class:`NonElementaryIntegral`."""
    ans, rest = risch_integrate_separate(_expr(f), x, DE)
    integrand: Optional[Expr] = None
    if rest != Integer(0):
        assert isinstance(rest, NonElementaryIntegral)
        integrand = rest.function
    check_identity(ans, integrand, f, derivatives)
    return ans, rest


def is_special(p: TowerPoly, DE: DifferentialExtension) -> bool:
    return derivation(p, DE).rem(p).is_zero


# -- 1. the levels of the tower which the integrand does not contain


def test_linear_monomial_level_not_skipped() -> None:
    # u == exp(x**2), Dt == -2*x*t + 1 (t == exp(-x**2)*Integral(exp(x**2))):
    # D(u*t) == 2*x*u*t + u*(-2*x*t + 1) == u. Before: the level of t was
    # skipped and int(u) == (0, Integral(u)) over Q(x, u).
    levels = [(2*x*u, u), (-2*x*t + 1, t)]
    D = {u: 2*x*u, t: -2*x*t + 1}
    labels: list[Optional[list[Optional[Extension]]]] = [None, ['exp', None]]
    for exts in labels:
        DE = tower(levels, u, exts, None if exts is None else [x**2, None])
        ans, rest = integrate(u, DE, D)
        assert rest == Integer(0) and ans == T(x)*U(x)
    # x**2*u == D(x*u/2) - u/2: x*u/2 - u*t/2
    for f in (x*u + u, x**2*u):
        ans, rest = integrate(f, tower(levels, f), D)
        assert rest == Integer(0)
    # u/x: an elementary integral over Q(x, u, t) is c*u*t + v0 + logarithms
    # (Liouville's theorem; t linear without special polynomial: the
    # coefficient of t in v solves Dr - 2*x*r == 0, so r == c*u), and then
    # u/x - c*u would have one over Q(x, u): its Risch differential equation
    # Dy + 2*x*y == 1/x - c has no solution (a simple pole at 0), for every c
    ans, rest = integrate(u/x, tower(levels, u/x), D)
    assert isinstance(rest, NonElementaryIntegral)


def test_unlabeled_monomial_below_riccati() -> None:
    # t1 == exp(-x**2) (labeled), t2 == Integral(t1) (unlabeled primitive,
    # sqrt(pi)*erf(x)/2), Airy's Dt == t**2 + x on top: int(t1) == t2.
    # Before: the level of t was skipped, then t2's level handed t1 down
    # without the constant c of c*Dt2: a WRONG nonelementary verdict over
    # the tower. Now the levels below t go to parametric.py.
    levels = [(-2*x*u, u), (u, w), (t**2 + x, t)]
    D = {u: -2*x*u, w: u, t: t**2 + x}
    DE = tower(levels, u, ['exp', None, None], [-x**2, None, None])
    ans, rest = integrate(u, DE, D)
    assert rest == Integer(0) and ans == W(x)
    DE = tower(levels, x*u + w, ['exp', None, None], [-x**2, None, None])
    ans, rest = integrate(x*u + w, DE, D)
    assert rest == Integer(0)
    # t + u: int(u) == w, int(t) is not elementary over Q(x, u, w, t) (Sirr
    # is empty: Airy's equation has no Liouvillian solution, and the tower
    # below t is Liouvillian; the polynomial part t is not D(v) for v in k)
    DE = tower(levels, t + u, ['exp', None, None], [-x**2, None, None])
    ans, rest = integrate(t + u, DE, D)
    assert isinstance(rest, NonElementaryIntegral)


def test_unlabeled_monomial_above_other_refused() -> None:
    # w == Integral(t) (unlabeled primitive) above Airy's t: int(t) == w over
    # the tower, but the remainder handed down past w loses the constant of
    # c*Dw, and Q(x, t) is not a field of parametric.py: before, a WRONG
    # nonelementary verdict; now NotImplementedError
    DE = tower([(t**2 + x, t), (t, w)], t)
    with raises(NotImplementedError):
        risch_integrate_separate(t, x, DE)


# -- 2. Riccati monomials over Liouvillian towers


def test_riccati_over_liouvillian_tower() -> None:
    # Dt == t**2 + x over Q(x, exp(x)) and Q(x, log(x)): NotImplementedError
    # before ("no special polynomial of degree one was found"). An algebraic
    # solution over a Liouvillian k would give a Liouvillian solution of
    # Airy's z'' == -x*z over C(x), which Kovacic's cases 1 and 2 exclude
    # (case 3 is impossible for a monomial): Sirr is empty.
    for Du in (u, 1/x):
        levels = [(Du, u), (t**2 + x, t)]
        DE = tower(levels, t)
        assert is_liouvillian_level(DE, 1)
        assert degree_one_special_primes(DE) == []
        D = {u: Du, t: t**2 + x}
        ans, rest = integrate(t, tower(levels, t), D)
        assert ans == Integer(0) and isinstance(rest, NonElementaryIntegral)
        ans, rest = integrate(t*u, tower(levels, t*u), D)
        assert isinstance(rest, NonElementaryIntegral)
        ans, rest = integrate(t**2 + x + 1/x, tower(levels, t**2 + x + 1/x), D)
        assert rest == Integer(0)
        ans, rest = integrate(2*t*(t**2 + x) + Du, tower(levels, 2*t*(t**2 + x) + Du), D)
        assert rest == Integer(0)


def test_riccati_rational_point_over_liouvillian_tower() -> None:
    # Dt == t**2 - x**2 - 1 has the solution -x in Q(x) (Kovacic's case 1);
    # over Q(x, exp(x)) the other special polynomial would be t + x + 1/s
    # with Ds == 2*x*s - 1, which has no solution there: Sirr == {t + x}
    levels = [(u, u), (t**2 - x**2 - 1, t)]
    DE = tower(levels, t)
    primes = degree_one_special_primes(DE)
    assert [prime.p for prime in primes] == [TowerPoly.from_expr(t + x, t)]
    D = {u: u, t: t**2 - x**2 - 1}
    ans, rest = integrate(t, tower(levels, t), D)
    assert rest == Integer(0)
    assert ans == x**2/2 + log(x + T(x))
    # 1/(t + x): the principal part b/(t + x) needs Db + 2*x*b == 1 in
    # Q(x, exp(x)) (t + x special of the first kind), which has no solution
    ans, rest = integrate(1/(t + x), tower(levels, 1/(t + x)), D)
    assert isinstance(rest, NonElementaryIntegral)


def test_riccati_conjugate_pair_over_liouvillian_tower() -> None:
    # Dt == t**2 + 2/x**2 over Q(x, log(x)): the two solutions (-1 +-
    # sqrt(-7))/(2*x) over Q(x) are all of them over k (at most two)
    levels = [(1/x, u), (t**2 + 2/x**2, t)]
    DE = tower(levels, t)
    primes = degree_one_special_primes(DE)
    assert len(primes) == 2 and all(is_special(prime.p, DE) for prime in primes)
    D = {u: 1/x, t: t**2 + 2/x**2}
    ans, rest = integrate(t, tower(levels, t), D)
    assert rest == Integer(0)
    ans, rest = integrate(t*u, tower(levels, t*u), D)
    assert isinstance(rest, NonElementaryIntegral)


def test_riccati_not_liouvillian_below() -> None:
    # Airy's monomial below another Riccati monomial with coefficients in
    # C(x): Q(x, t) is not Liouvillian (z'' == -x*z has no Liouvillian
    # solution), so the argument does not apply: still NotImplementedError
    DE = tower([(t**2 + x, t), (u**2 + x, u)], u)
    assert not is_liouvillian_level(DE, 1)
    with raises(NotImplementedError):
        degree_one_special_primes(DE)
    # and coefficients outside C(x) (Bessel's, Dt == t**2 + exp(x)): refused
    DE = tower([(u, u), (t**2 + u, t)], t)
    with raises(NotImplementedError):
        degree_one_special_primes(DE)


# -- 3. nonlinear monomials of degree 3 and more


def test_abel_orbits() -> None:
    # Dt == t**3 + x*t + 1: the orbit theta == -1/x + ... has trace 0, which
    # the residue count alone could not exclude (NotImplementedError
    # before); a solution made of it would have no pole (trace 0) and vanish
    # at infinity, a contradiction with the degree 0 of its divisor
    for Dt in (t**3 + x*t + 1, t**4 + x*t + 1, t**3 - 3*x*t + 1, t**3 + x**2*t + 1, t**5 + x*t**2 + 1):
        DE = tower([(Dt, t)], t)
        assert no_algebraic_solution_orbits(DE)
        assert degree_one_special_primes(DE) == []
    D = {t: t**3 + x*t + 1}
    levels = [(t**3 + x*t + 1, t)]
    for f in (t, t**2, x*t + 1/t):
        ans, rest = integrate(f, tower(levels, f), D)
        assert isinstance(rest, NonElementaryIntegral)
    # t*(t**3 + x*t + 1) + 1/x == D(t**2/2) + 1/x
    f = t*(t**3 + x*t + 1) + 1/x
    ans, rest = integrate(f, tower(levels, f), D)
    assert rest == Integer(0)


def test_abel_orbits_keep_algebraic_solutions() -> None:
    # equations with algebraic solutions must pass the test: theta == x for
    # t**3 - x**3 + 1, theta == x**2 for t**3 - x**6 + 2*x, and theta ==
    # +-1/sqrt(2*x) (a movable pole at 0, trace -1 == mu-sum) for -t**3 +
    # 2*x*t**2 - 1, whose special polynomial is 2*x*t**2 - 1
    for Dt, p in ((t**3 - x**3 + 1, t - x), (t**3 - x**6 + 2*x, t - x**2), (-t**3 + 2*x*t**2 - 1, 2*x*t**2 - 1)):
        DE = tower([(Dt, t)], t)
        assert is_special(TowerPoly.from_expr(p, t), DE)
        assert not no_algebraic_solution_orbits(DE)
        with raises(NotImplementedError):
            degree_one_special_primes(DE)


# -- 4. the elementary part of a nonelementary integral


def _check_partial(f: Expr, g: Expr, h: Expr) -> None:
    X_ = sympy.Symbol('x')
    expr = sympy.diff(to_sympy(g), X_) + to_sympy(h) - to_sympy(f)
    fn = sympy.lambdify(X_, expr, 'mpmath')
    for point in (mpmath.mpf('0.7'), mpmath.mpf('2.3'), mpmath.mpc('0.4', '0.9'), mpmath.mpc('-1.1', '0.5')):
        assert abs(fn(point)) < mpmath.mpf(10)**-9


def test_risch_integrate_partial() -> None:
    # (g, h) with f == D(g) + h; before: no such function, and
    # risch_integrate_separate gives (0, Integral(f)) for all of these
    cases = [
        (exp(x)*log(x) + exp(x)/x + exp(exp(x**2)), exp(x)*log(x), exp(exp(x**2))),
        (log(x) + exp(exp(x))/x, x*log(x) - x, exp(exp(x))/x),
        (exp(x**2) + 2*x*exp(x**2), exp(x**2), exp(x**2)),
        (x*exp(x) + exp(x)/x, (x - 1)*exp(x), exp(x)/x),
        (log(log(x)) + 1/log(x) + exp(exp(exp(x))), x*log(log(x)), exp(exp(exp(x)))),
        (tan(x)**2 + x*tan(x), tan(x) - x, x*tan(x)),
        (exp(x**2)*atan(x) + 1/(x**2 + 1), atan(x), exp(x**2)*atan(x)),
        # a simple part whose residue is not a constant (x/(x - 1) at
        # exp(x) == -x for -x/(exp(x) + x): Theorem 5.6.1, the
        # derivation of exp(x) + x being exp(x) + 1), with the 1 of
        # exp(x)/(exp(x) + x) == 1 - x/(exp(x) + x) and the polynomial
        # part integrated on
        (exp(x)/(exp(x) + x) + x*exp(x), x + (x - 1)*exp(x), -x/(x + exp(x))),
        # a leading coefficient 1/(x + 1) whose limited integration problem
        # with D(log(x)) == 1/x has no solution, kept with its log(x)**2
        (log(x)**2/(x + 1) + log(x), x*log(x) - x, log(x)**2/(x + 1)),
    ]
    for f, g, h in cases:
        found = risch_integrate_partial(f, x)
        assert found is not None
        assert found == (g, h)
        _check_partial(f, found[0], found[1])
        # the rest is proved nonelementary: so is the whole
        assert isinstance(risch_integrate_separate(f, x)[1], NonElementaryIntegral)
    # None: an elementary integral, or nothing split off
    assert risch_integrate_partial(x*exp(x), x) is None
    assert risch_integrate_partial(exp(x**2), x) is None
    assert risch_integrate_partial(sin(x)/x + cos(x), x) is None


def test_risch_integrate_partial_keeps_the_proof() -> None:
    # the docstring example of risch_integrate_separate: the same split
    f = (2*log(x)**2 - log(x) - x**2)/(log(x)**3 - x**2*log(x))
    found = risch_integrate_partial(f, x)
    assert found is not None
    g, h = found
    assert h == 1/log(x)
    _check_partial(f, g, h)
    assert Rational(1, 2)*log(x + log(x)) - Rational(1, 2)*log(-x + log(x)) == g
