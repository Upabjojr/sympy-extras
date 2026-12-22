"""The Rust ports of ``series/branchcuts.py`` and ``series/reflection.py``
and of the later commits on wrong leading terms against the Python
modules, compared as strings."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import mpmath
import pytest

from sympy_extras.core import E, Expr, I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.limits import hidden_zero, limit
from sympy_extras.functions import (Ci, Ei, LambertW, acosh, airybi, arg, asin, atan, besseli, besselj, besselk, beta,
                                    binomial, catalan, ceiling, conjugate, cos, cosh, cot, coth, csch, digamma,
                                    dirichlet_eta, elliptic_e, elliptic_k, elliptic_pi, erf, erfc, erfcinv, exp, expint,
                                    factorial, fibonacci, floor, frac, gamma, gegenbauer, harmonic, hyper, jacobi,
                                    legendre, li, log, loggamma, lowergamma, lucas, polygamma, polylog, sech, sign, sin,
                                    sinh, subfactorial, tan, tanh, uppergamma, zeta)
from sympy_extras.series.branchcuts import contradicted
from sympy_extras.series.reflection import reflected

from ..conftest import load

rc = load("sympy_extras_rs.core")
x = Symbol('x')
half, third, one = Rational(1, 2), Rational(1, 3), Integer(1)


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


def as_mpf(value: Fraction) -> mpmath.mpf:
    return mpmath.mpf(value.numerator)/value.denominator


def same_limit(e: Expr, point: Expr, d: str) -> None:
    py = outcome(lambda: limit(e, x, point, d))
    rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, point, Symbol(d)]))
    assert rs == py, (e, point, d)


def _on_the_cuts() -> list[Expr]:
    found: list[Expr] = []
    lower: list[Callable[[Expr], Expr]] = [
        lambda z: expint(1, z), lambda z: expint(Rational(4, 3), z), lambda z: uppergamma(third, z),
        lambda z: lowergamma(third, z), lambda z: besselk(0, z), loggamma, Ei, arg, LambertW]
    for f in lower:
        found += [f(-1 - half - I*x), f(-1 - half + I*x)]
    upper: list[Callable[[Expr], Expr]] = [
        elliptic_k, elliptic_e, lambda z: polylog(2, z), lambda z: polylog(half, z),
        lambda z: hyper((1, half, third), (3, Rational(4, 3)), z), lambda z: hyper((1, half), (3,), z)]
    for f in upper:
        found += [f(2 + I*x), f(2 - I*x)]
    return found + [
        expint(2, -2 + I*x), x**x*expint(1, -1 - I*x) + elliptic_k(2 + I*x)*exp(-x), loggamma(-half - I*x)**2,
        li(half + I*x), (elliptic_k(2 + I*x) - elliptic_k(2 - I*x))/x - 1/x]


CUTS: list[Expr] = _on_the_cuts()


@pytest.mark.parametrize('i', range(len(CUTS)))
def test_the_side_of_the_cut(i: int) -> None:
    # the bug (3accf7e2): the limit was the value on the cut, from one of its sides only
    for d in '+-':
        same_limit(CUTS[i], Integer(0), d)


def _inside_functions() -> list[Expr]:
    root, logarithm = sqrt(-1 - I*x), log(-1 - I*x)
    functions: list[Callable[[Expr], Expr]] = [
        sin, cos, tan, exp, tanh, asin, erf, erfc, gamma, loggamma, Ei, lambda u: besselk(0, u),
        lambda u: hyper((1, 1), (2,), u), lambda u: polylog(2, u), lambda u: 2**u]
    return [f(u) for f in functions for u in (root, logarithm, root + x/3)] + [
        x**x*sin(root) + exp(-1/x), sin(sqrt(-1 + I*x)), cos(asin(2 + I*x)/3), cos(asin(2 - I*x)/3),
        exp(atan(2*I + x)/3), exp(atan(2*I - x)/3), log(logarithm), sin(log(x - 1 - I*x**2)),
        sin((-2 - I*x)**third)/(1 + x), sin(sqrt(-Symbol('a', positive=True) - I*x))]


INSIDE: list[Expr] = _inside_functions()


@pytest.mark.parametrize('i', range(len(INSIDE)))
def test_powers_and_logarithms_inside_a_function(i: int) -> None:
    # the bug (f5dbc43b): limit(sin(sqrt(-1 - I*x)), x, 0) was I*sinh(1), it is -I*sinh(1)
    same_limit(INSIDE[i], Integer(0), '+')


AT_ZERO: list[Expr] = [
    # loggamma and polygamma at their poles and at negative arguments
    loggamma(x - half), x**x*loggamma(x - Rational(3, 2)), loggamma(-x) - loggamma(x), loggamma(x) - loggamma(x - 1),
    log(x) + loggamma(x - 1), loggamma(x - 2) - loggamma(2*x - 3), log(x) + loggamma(x),
    gamma(2*x - 1)/polygamma(0, -x - 2), polygamma(0, x) + 1/x, x**2*polygamma(1, x), (3*x)**3*polygamma(2, 3*x - 3),
    polygamma(1, 2*x - 2)/polygamma(1, x - 1), polygamma(1, x - 2) - 1/x**2, polygamma(0, x)/gamma(x),
    x**x*(polygamma(0, 2*x) + 1/(2*x)), polygamma(1, 3*x/2 - 1) - 2/x - log(x),
    # no direction is the positive one
    log(x) + expint(1, x), log(x) - li(1 - x), frac(2 - x) + exp(-1/x), frac(2 - exp(-1/x)),
    sign(exp(-2/x) - exp(-1/x)) + exp(-1/x),
    # functions without an expansion at infinity
    catalan(1/x)*exp(-1/x), subfactorial(1/x)*exp(-1/x), x*lucas(-1/x), x*zeta(-1/x), exp(-1/x)*zeta(-1/x),
    lucas(-1/x) - 1/x, catalan(1/x) - 1/x, dirichlet_eta(-1/x) + 1/x, expint(1, -1/x), x*expint(1, -1/x),
    expint(1, -1/x) + 1/x, exp(-1/x)*airybi(1/x), erfc(sqrt(-1/x)) + 1/x, (lucas(sin(x)) - 2)/x**2, x*zeta(1/x),
    zeta(1/x), x*harmonic(1/x), x*elliptic_k(1/x),
    # wrong leading terms
    coth(x) - 1/x, csch(x) - 1/x, (coth(x) - 1/x)/x, gamma(x) - coth(x), factorial(x - 2) + 1/x,
    (sech(x + 1) - 1/cosh(one))/x, (cot(x + I) + I*coth(one))/x, LambertW(x - exp(-1)) + 1,
    (LambertW(x - exp(-1)) + 1)/sqrt(x), (LambertW(x + E) - 1)/x, elliptic_e(sqrt(x)),
    (elliptic_e(sqrt(x)) - pi/2)/sqrt(x), elliptic_k(sqrt(x)), (erf(1/x) + 1)/x, erf(1/x)*x, airybi(-1/x) + 1/x,
    (acosh(x - exp(-one)) - acosh(-exp(-one)))/x, (expint(2, 1 - x) - expint(2, one))/x, tan(x)/x,
    fibonacci(x + I),
    # floor, ceiling and frac of complex arguments
    floor(sqrt(x)), ceiling(sqrt(x)), frac(sqrt(x)), frac(I*x), floor(x + I/2), ceiling(-x - I*x), frac(exp(I*x)),
    floor(Rational(5, 2) + x), floor(x), floor(asin(x + 1)),
    # roots from the left
    (exp(sqrt(-x)) - 1)/x, (erfc(sqrt(-x)) - 1)/x, (elliptic_e(sqrt(-x)) - pi/2)/x, (gamma(1 + sqrt(-x)) - 1)/x,
    sqrt(x)*sqrt(-x)/x, (sign(x + I) - I)/x, sign(x + I*x), li(x), li(-x), li(I*x), li(half + I*x), Ei(I*x - 1),
    Ei(I - 1/x), Ei(-I - 1/x), Ci(I - 1/x), Ci(-I - 1/x), subfactorial(-1/x) + 1/x, x*erfcinv(2*x**2), catalan(x - 2),
    # functions which are their own leading terms
    (sqrt(-x - I)*besseli(half, x + I) - sqrt(-I)*besseli(half, I))/x,
    (sqrt(-x - I)*besselj(1, x + I)/sqrt(x + I) - sqrt(-I)*besselj(1, I)/sqrt(I))/x,
    besselj(half, I*x - 1), besselj(half, -I*x - 1),
]


@pytest.mark.parametrize('i', range(len(AT_ZERO)))
def test_limits_at_zero(i: int) -> None:
    for d in '+-':
        same_limit(AT_ZERO[i], Integer(0), d)


AT_INFINITY: list[Expr] = [
    gamma(-x)/gamma(-x - 1), gamma(half - x)/gamma(-x), sin(pi*x)*gamma(-x)*gamma(x + 1), binomial(-x, 3)/x**3,
    x**2*beta(-x, 2), digamma(half - x) - digamma(-half - x), gamma(-x), digamma(-x), harmonic(-x), polygamma(2, -x)/x,
    loggamma(-x), uppergamma(-x, 1), digamma(x), (erfc(-x) - 2)*x,
]


@pytest.mark.parametrize('i', range(len(AT_INFINITY)))
def test_limits_across_the_poles(i: int) -> None:
    # the bug (f5e3bcda): Stirling's series used at -oo, gamma(1/2 - x)/gamma(-x) had the limit 1
    same_limit(AT_INFINITY[i], oo, '-')


def test_reflected() -> None:
    for e in (gamma(-x), gamma(half - 2*x)/x, digamma(-x), polygamma(1, half - x), polygamma(2, -x)*gamma(x + 1),
              loggamma(-x), gamma(x)/x, harmonic(-x) + 1, binomial(-x, 3), beta(-x, x + 1)):
        py = reflected(e, x, oo, '-')
        rs = str(rc.logic_call('series', [Symbol('reflected'), e, x, oo, Symbol('-')]))
        assert rs == ('()' if py is None else str(py)), e


def test_contradicted_and_hidden_zeros() -> None:
    for e, found in ((x*lucas(x), Integer(0)), (exp(-x)*airybi(x), Integer(0)), (zeta(x), one), (zeta(x), Integer(3)),
                     (lucas(-x) - x, -oo), (gamma(x), Integer(0))):
        py = contradicted(e, found, x, oo, '-')
        rs = str(rc.logic_call('series', [Symbol('contradicted'), e, found, x, oo, Symbol('-')]))
        assert rs == str(py), e
    for c in (sech(one) - 1/cosh(one), 3*(sech(one) - 1/cosh(one))**2*sqrt(2), exp(Integer(-1000)), sinh(one),
              sech(one) - 1/cosh(one) + Rational(1, 10**60)):
        assert str(rc.logic_call('series', [Symbol('hidden_zero'), c])) == str(hidden_zero(c)), c


def test_conjugates_on_the_cut() -> None:
    # the bug (3accf7e2): conjugate(loggamma(-1/2)) was loggamma(-1/2)
    from sympy_extras.functions import betainc
    z, k = Symbol('z'), Symbol('k', integer=True)
    p, r = Symbol('p', positive=True), Symbol('r', real=True)
    for e in (loggamma(-half), uppergamma(third, -half), lowergamma(third, -half), elliptic_pi(Rational(5, 2), half),
              elliptic_pi(third, half), elliptic_pi(z, half), legendre(half, -Rational(3, 2)), legendre(half, half),
              legendre(z, half), loggamma(z), loggamma(p), loggamma(r), loggamma(half + I), legendre(2, z),
              legendre(k, z), jacobi(half, 1, 2, z), jacobi(k, z, 2, x), gegenbauer(half, third, r),
              gegenbauer(k, third, z), betainc(1, third, 0, Rational(3, 2)), betainc(z, x, third, half),
              betainc(1, 2, z, half)):
        assert outcome(lambda: rc.conjugate(rc.roundtrip(e))) == outcome(lambda: conjugate(e)), e


def test_leading_terms_and_series() -> None:
    from sympy_extras.functions.special.hyper import MeijerG, meijerg
    cosine = meijerg((), (), (0,), (half,), x**2)
    assert isinstance(cosine, (MeijerG, Expr))
    for e in (digamma(x), digamma(2*x - 3), polygamma(2, x), Ei(-x), frac(-x), frac(x), factorial(x - 2),
              LambertW(x + 1), LambertW(2 - 3*x), LambertW(x - exp(-1)), zeta(2, 1/x), zeta(half, 1/x), sign(x + I),
              cosine,
              loggamma(x - 1), polygamma(1, x - 1)):
        py = outcome(lambda: e.as_leading_term(x))
        assert outcome(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)])) == py, e
        py = outcome(lambda: e.series(x, 0, 3))
        rs = outcome(lambda: rc.logic_call('series', [Symbol('series'), e, x, Integer(0), Integer(3), Symbol('+')]))
        assert rs == py, e


def test_values_off_the_series() -> None:
    # the values which tell a jump on a cut and the way to an infinity: no value there gave the wrong side of the
    # cut of polylog and expint, and the sizes beyond those of a float no contradiction
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import Si
    tiny = Rational(1, 10**24)
    cases: list[Expr] = [
        expint(Rational(4, 3), -1 - half), expint(Rational(4, 3), -1 - half - I*tiny), expint(half, 2 + I),
        expint(-3, 2), expint(1, Rational(5002, 5)), expint(3, 150), expint(2, -300), expint(5, 40 + 3*I),
        expint(half + I, 3)]
    cases += [polylog(s, z) for s in (Integer(2), Integer(3), half, -half, Integer(-2), 1 + I, Integer(0))
              for z in (Integer(2), 2 + I*tiny, 2 - I*tiny, Integer(-1), Rational(9, 10), Integer(-3), 1 + I)]
    cases += [polylog(2, 50*I), polylog(3, -100), polylog(3, Rational(999, 1000))]
    # (the Euler-Maclaurin sum lost all its digits there)
    cases += [zeta(Rational(-307, 10)), zeta(Rational(-1003, 10)), zeta(-40 + 3*I), zeta(Rational(-307, 10), third),
              dirichlet_eta(Rational(-1003, 10)), zeta(Rational(-41, 20)), zeta(-7)]
    cases += [f(z) for f in (Ei, Ci, Si) for z in (
        I - 10**6, -I - 10**6, 300 + 2*I, -300 + 2*I, 200 - 300*I, -200 - 300*I)]
    cases += [Ci(I - 10**12), Ci(-I - 10**24)]
    for e in cases:
        py, rs = numeric_value(e, 100), rc.numeric_value(rc.roundtrip(e), 100)
        assert py is not None and rs is not None, e
        size = abs(py)
        found = (as_mpf(rs[0]) - py.real, as_mpf(rs[1]) - py.imag)
        assert abs(found[0]) + abs(found[1]) <= size*1e-14, e


def test_a_series_which_asks_for_its_own_limit() -> None:
    # Python's recursion ends by a RecursionError; the Rust core overflowed the stack (a segmentation fault)
    for e in (besselj(0, sin(x)), erf(sin(x)), erf(sin(x))/x, besselj(0, sin(x))*erf(sin(x))):
        same_limit(e, oo, '-')
    for e in (catalan(x - 2), catalan(sin(x) - 2), sin(catalan(x - 2)), gamma(catalan(x - 2) + 1)):
        rs = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, Integer(0), Symbol('+')]))
        assert rs == 'RecursionError' or rs.startswith('Limit('), (e, rs)
