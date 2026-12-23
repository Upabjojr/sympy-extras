"""The Rust ports of 9d0a9bb7 and 454e36c8 (values of the special functions
at polar arguments on their sheet, values at singular points, rewrites of
the exponential integrals of real arguments, terminating hypergeometric
series, facts of integer parts and of sums) against the Python modules."""
from __future__ import annotations

import random
from typing import Callable

import mpmath
import pytest

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, oo, pi, sqrt, zoo
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.function import diff, expand_func
from sympy_extras.functions import (AssocLaguerre, AssocLegendre, Beta, BesselK, Binomial, Chi, ChebyshevT, ChebyshevU, Ci,
                                    DirichletEta, Ei, Expint, Gegenbauer, Hermite, Jacobi, Laguerre, Shi, Si,
                                    UpperGamma, Ynm, Zeta, abs_, assoc_legendre, asech, asinh, besseli, besselj, besselk,
                                    bessely, dirichlet_eta, elliptic_pi, erf, exp, exp_polar, expint, floor, frac, gamma, jacobi,
                                    jn, lambertw, log, lowergamma, unbranched_argument, uppergamma, zeta)
from sympy_extras.functions.elementary.integers import Ceiling, Floor, Frac
from sympy_extras.functions.elementary.complexes import has_polar_factor, polar_sheet
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.functions.special.singularity_functions import SingularityFunction

from .test_branchcuts_agree import as_mpf
from ..conftest import load

rc = load("sympy_extras_rs.core")
x, z = Symbol('x'), Symbol('z')
real, negative = Symbol('r', real=True), Symbol('g', negative=True)
half, third = Rational(1, 2), Rational(1, 3)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__



def same_number(e: Expr, prec: int = 80) -> None:
    py, rs = numeric_value(e, prec), rc.numeric_value(rc.roundtrip(e), prec)
    if py is not None and not mpmath.isfinite(py):
        py = None
    assert (py is None) == (rs is None), (e, py, rs)
    if py is not None and rs is not None:
        found = mpmath.mpc(as_mpf(rs[0]), as_mpf(rs[1]))
        assert abs(found - py) <= 1e-13*(1 + abs(py)), (e, py, found)


POLAR: list[Expr] = [2*exp_polar(2*I*pi), Integer(-2)*exp_polar(I*pi), 2*exp_polar(-2*I*pi), Integer(-2)*exp_polar(-3*I*pi),
                     (1 + I)*exp_polar(4*I*pi), 3*exp_polar(I*pi), sqrt(3)*exp_polar(-5*I*pi/2), exp_polar(1 + 2*I*pi)*2]
FUNCTIONS: list[Callable[[Expr], Expr]] = [
    log, Ei, Ci, Chi, Si, Shi, lambda w: expint(1, w), lambda w: expint(3, w), lambda w: expint(third, w),
    lambda w: Expint(-1, w), lambda w: uppergamma(third, w), lambda w: UpperGamma(Integer(0), w),
    lambda w: UpperGamma(Integer(-2), w), lambda w: UpperGamma(Integer(2), w), lambda w: lowergamma(third, w),
    lambda w: besselj(third, w), lambda w: besseli(third, w), lambda w: jn(third, w), lambda w: bessely(third, w),
    lambda w: besselk(third, w), lambda w: bessely(2, w), lambda w: besselk(1, w), lambda w: bessely(I, w),
    lambda w: besselj(2, w)]


@pytest.mark.parametrize('i', range(len(FUNCTIONS)))
def test_values_on_the_sheets(i: int) -> None:
    for w in POLAR:
        same_number(FUNCTIONS[i](w))


def test_sheets() -> None:
    a = Symbol('a')
    for w in POLAR + [-2 - pi, x, erf(exp_polar(I*pi)), Integer(-2)*exp_polar(I*pi) - pi*exp_polar(I*pi),
                      (2*exp_polar(3*I*pi))**third, a*exp_polar(I*pi)]:
        try:
            sheet = polar_sheet(w, 60)
        except Exception:
            continue
        rs = rc.logic_call('series', [Symbol('polar_sheet'), w])
        if sheet is None:
            assert str(rs) == '()', w
        else:
            assert has_polar_factor(w)
            value, turns = sheet
            assert int(str(rs.args[2])) == turns, w
            for part, wanted in zip(rs.args, (value.real, value.imag)):
                assert abs(int(str(part))*1e-9 - float(wanted)) < 1e-8, w


def test_values_at_singular_points() -> None:
    for e in (UpperGamma(-half, Integer(0)), Zeta(3*half, Integer(0)), DirichletEta(3*half, Integer(-1)),
              Zeta(-half, Integer(-1)), DirichletEta(Integer(1), half), DirichletEta(Integer(1), 2 + I),
              BesselK(3*half, Integer(-1)), ChebyshevU(Integer(2), half), Laguerre(Integer(1), Integer(1)),
              ChebyshevT(Integer(1), Integer(0)), Hermite(Integer(1), Integer(0)), Hermite(Integer(4), Integer(0)),
              Hermite(Integer(5), 1 + I),
              Gegenbauer(Integer(3), Integer(2), Integer(0)), Jacobi(Integer(3), Integer(4), Integer(4), Integer(0)),
              Laguerre(Integer(-1), Integer(2)), Laguerre(Integer(-3), Integer(2)), Laguerre(Integer(-3), 2 + I),
              AssocLaguerre(Integer(-3), Integer(0), Integer(2)), Binomial(Integer(-1), Integer(-1)),
              Binomial(Integer(-1), Integer(2)), SingularityFunction(x, 1, half).diff(x).subs(x, 3),
              SingularityFunction(x, 1, half).diff(x).subs(x, -3)):
        assert isinstance(e, Expr)
        same_number(e)


CALLS: list[tuple[str, Callable[..., Expr], list[Expr]]] = [
    ('elliptic_pi', elliptic_pi, [third, w, Integer(0)]) for w in (Integer(1), Integer(2), Integer(-8), 2 + I, x, pi/2)
] + [('expint', expint, [nu, Integer(0)]) for nu in (3*half, Integer(4), 1 + Symbol('p', positive=True), half, x)] + [
    ('zeta', zeta, [-half, Integer(-1)]), ('zeta', zeta, [-half, Integer(0)]), ('zeta', zeta, [3*half, Integer(-1)]),
    ('dirichlet_eta', dirichlet_eta, [-half, Integer(-1)]),
    ('assoc_legendre', assoc_legendre, [-half, -half, 1 + I]), ('assoc_legendre', assoc_legendre, [3*half, -half, Integer(-2)]),
    ('assoc_legendre', assoc_legendre, [Integer(3), Integer(-2), x]),
    ('Ynm', Ynm, [Integer(3), -half, Integer(1), Integer(1)]), ('Ynm', Ynm, [Integer(3), Integer(-2), Integer(1), Integer(1)]),
    ('jacobi', jacobi, [Integer(4), 3*half, -3*half, Integer(-1)]), ('jacobi', jacobi, [Integer(4), 3*half, -3*half, x]),
    ('jacobi', jacobi, [Integer(0), Integer(1), Integer(-1), x]), ('jacobi', jacobi, [I, 3*half, -3*half, Integer(3)]),
    ('jacobi', jacobi, [I, 3*half, -3*half, third]), ('jacobi', jacobi, [x, half, -half, z]),
    ('uppergamma', uppergamma, [Integer(0), 2*exp_polar(2*I*pi)]), ('uppergamma', uppergamma, [Integer(0), Integer(2)]),
    ('besselk', besselk, [-3*half, Integer(-1)]), ('unbranched_argument', unbranched_argument, [-3*I]),
    ('unbranched_argument', unbranched_argument, [-3*I*exp_polar(-I*pi/2)]), ('frac', frac, [z + I/2]),
    ('frac', frac, [2*z - I/3]), ('frac', frac, [z + 2*I]), ('frac', frac, [real + I/2]), ('frac', frac, [half + 5*I/2]),
    ('frac', frac, [z*(1 + I) + I/2 + half])]


@pytest.mark.parametrize('i', range(len(CALLS)))
def test_evaluation(i: int) -> None:
    name, f, args = CALLS[i]
    got = outcome(lambda: rc.frac(*args) if name == 'frac' else rc.logic_call(name, args))
    assert got == outcome(lambda: f(*args)), (name, args)


def test_rewrites() -> None:
    v = Rational(-9, 16) + 3*I/8
    arguments: list[Expr] = [Integer(-2), -2 + I, 2*I, -3*I, Integer(3), real, negative, x, -1/Shi(Integer(1))**2, erf(v)]
    targets = ['expint', 'uppergamma', 'Si', 'Ei']
    for f in (Ei, Ci, Chi, Si, Shi):
        for w in arguments:
            node = f(w)
            for target in targets:
                rs = outcome(lambda: rc.logic_call('rewrite', [node, Symbol(target), Integer(1)]))
                assert rs != 'SKIP'
                assert rs == outcome(lambda: node.rewrite(target)), (node, target)
    imaginary = Symbol('y', imaginary=True)
    for w in (imaginary, 2*I, x):
        node = asinh(w)
        assert outcome(lambda: rc.logic_call('rewrite', [node, Symbol('atanh'), Integer(1)])) == \
            outcome(lambda: node.rewrite('atanh')), node


def test_derivative_of_asech_and_expansions() -> None:
    p = Symbol('p', positive=True)
    for s in (x, real, p, negative):
        e = asech(s)
        assert str(rc.diff(rc.roundtrip(e), (s, 1))) == str(diff(e, s))
        for nu in (1, 3):
            e = expint(nu, s)
            assert outcome(lambda: rc.logic_call('expand_func', [e])) == outcome(lambda: expand_func(e)), e
    assert str(rc.logic_call('rewrite', [Beta(x), Symbol('gamma'), Integer(1)])) == str(Beta(x).rewrite('gamma'))


def test_facts() -> None:
    y, w = Symbol('y', imaginary=True), Symbol('w', complex=True, extended_real=False)
    e = sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6)) + I
    nodes: list[Expr] = [e, 1 + I, sqrt(2) + sqrt(3) + I, sqrt(2) - 1 + I, real + 1 + I, real + I]
    nodes += [f(s) for f in (Floor, Ceiling, Frac) for s in (y, w, real, x, negative, Symbol('n', integer=True))]
    nodes += [AssocLegendre(-half, -half, 1 + I), floor(I*real)]
    for node in nodes:
        assert rc.facts(rc.roundtrip(node)) == dict(facts_of(node)), node
    for node in (exp(negative), exp(-negative), exp(-2*negative), x*negative*exp(-negative)):
        # (the modulus did not end)
        assert outcome(lambda: rc.abs_(node)) == outcome(lambda: abs_(node)), node


def test_terminating_series_are_summed_exactly() -> None:
    # hyper((-3, -3/2), (-1/2,), -1) is exactly 0 and had no numerical value
    same_number(Hyper([Integer(-3), -3*half], [-half], Integer(-1)))
    rng = random.Random(5)

    def rational() -> Rational:
        value = Rational(rng.randint(-9, 9), rng.randint(1, 4))
        assert isinstance(value, Rational)
        return value
    for _ in range(60):
        degree = rng.randint(0, 9)
        lower: Expr = Integer(-degree - rng.randint(0, 2)) if rng.random() < 0.4 else rational() + Rational(1, 7)
        same_number(Hyper([Integer(-degree), rational()], [lower], rational()))
    same_number(Hyper([Integer(-3), half], [Integer(-2)], Integer(2)))


def test_zero_times_a_sum_with_an_infinite_product() -> None:
    # 3d21dea4: 0*(z + zoo*z) was 0
    n = Symbol('n')
    for e in (x + zoo*x, x + oo*z, z*(x + oo*z), x + z, x + 1):
        assert outcome(lambda: rc.mul(rc.roundtrip(Integer(0)), rc.roundtrip(e))) == outcome(lambda: 0*e), e
    e = (x - gamma(n + 1)*x)/gamma(n + 1)
    assert str(rc.subs(rc.roundtrip(e), {n: Integer(-1)})) == str(e.subs(n, -1)) == 'nan'


def test_signs_of_the_principal_branch() -> None:
    # 3d21dea4
    for w in (Symbol('p', positive=True), Symbol('r', negative=True), Integer(1), Rational(-1, 5), Integer(-1), x):
        node = lambertw(w)
        assert rc.facts(rc.roundtrip(node)) == dict(facts_of(node)), node
