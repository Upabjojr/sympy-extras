"""The Rust port of the fixes of the functions, of their series and of the
numerical evaluation (b656937d, ac892b70, 0d8285d4, d8471993, 3f07fee4,
de575688, 4c13c356, 894183f5, 455e5c1c) against the Python: the examples of
their regression tests."""
from __future__ import annotations

import math
from typing import Any, Callable

import mpmath
import pytest

import sympy_extras.functions as fn
from sympy_extras.core import E, Float, GoldenRatio, I, Integer, Rational, Symbol, Tuple, expand, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.order import order

from .conftest import load

rc = load("sympy_extras_rs.core")
x, a, b, c = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('c')
n = Symbol('n')
p = Symbol('p', positive=True)
r = Symbol('r', real=True)
NONE = Symbol('NONE')


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:   # the kind of error must agree
        return type(e).__name__


def agree(rust: Callable[[], object], python: Callable[[], object], what: object) -> None:
    got = outcome(rust)
    if got == 'SKIP':
        pytest.skip('not ported')
    assert got == outcome(python), what


# ---------------------------------------------------------------------------
# series

T = x**Rational(3, 2)
SERIES: list[tuple[Any, Any, int, str]] = [
    (fn.Ci(x) + fn.cos(x/(x**2 + 1)), oo, 3, '+'), (fn.Si(x) + fn.cos(1/x), oo, 3, '+'),
    (fn.cos(1/(x*(1 + x**-2))), 0, 3, '+'), (fn.sin(1/(x + 1/x)), 0, 4, '+'),
    (1/fn.Shi(sqrt(x)), 0, 3, '+'), (1/fn.Si(sqrt(x)), 0, 3, '+'), (fn.Shi(sqrt(x))**Rational(-3, 2), 0, 2, '+'),
    (1/fn.Si(x**Rational(2, 3)), 0, 3, '+'), (fn.gamma(x + Rational(1, 2))/fn.gamma(x)/fn.Shi(1/sqrt(x)), oo, 3, '+'),
    (fn.sin(1 + T), 0, 2, '+'), (fn.sin(1 + T), 0, 3, '+'), (fn.atan(1 + T), 0, 2, '+'), (fn.zeta(2 + T), 0, 2, '+'),
    (1/(2 + fn.sin(1 + T)), 0, 3, '+'), (fn.erf(1 + T + x**3), 0, 3, '+'), (fn.besselj(0, 1 + T), 0, 3, '+'),
    (fn.elliptic_k(fn.exp(-1/x)), 0, 2, '+'), (fn.elliptic_k(fn.exp(-x)), oo, 2, '+'),
    (fn.elliptic_e(fn.exp(-x))/x, oo, 3, '+'), (fn.LambertW(I*sqrt(x)), 0, 3, '+'),
    (fn.LambertW(I*sqrt(x)), 0, 3, '-'), (fn.LambertW(2*x**Rational(2, 3)), 0, 3, '+'),
    (1/fn.LambertW(sqrt(x) + x), 0, 3, '-'), (fn.asin(1 - x**Rational(1, 3)), 0, 3, '+'),
    (fn.acos(1 - x**Rational(1, 3)), 0, 3, '+'), (fn.asin(-1 + sqrt(x)), 0, 3, '+'),
    (fn.Ei(fn.sin(x)), 0, 3, '-'), (fn.Ei(fn.tan(x) + x**2), 0, 4, '-'), (fn.Ei(x - x**3), 0, 4, '-'),
    (fn.li(1 + x), 0, 3, '+'), (fn.li(1 + x), 0, 3, '-'), (fn.li(1 - x), 0, 3, '+'), (fn.li(1 - x**2), 0, 3, '+'),
    (fn.li(1 + x**Rational(2, 3)), 0, 3, '+'), (fn.li(1 + sqrt(x)), 0, 3, '+'), (fn.li(1 + x*fn.log(x)), 0, 3, '+'),
    (fn.lowergamma(Rational(1, 3), x), 0, 2, '+'), (fn.lowergamma(Rational(-1, 2), x**2), 0, 4, '+'),
    (fn.lowergamma(Rational(5, 2), fn.sin(x)), 0, 4, '+'), (fn.lowergamma(a, x), 0, 2, '+'),
    (fn.uppergamma(Rational(1, 3), x), 0, 2, '+'), (fn.uppergamma(Integer(0), x), 0, 4, '+'),
    (fn.uppergamma(Integer(-2), x), 0, 2, '+'), (fn.uppergamma(Rational(5, 2), 2*x), 0, 4, '+'),
    (fn.expint(Rational(1, 3), x), 0, 3, '+'), (fn.expint(Rational(-1, 2), x**2), 0, 4, '+'),
    (fn.expint(Symbol('nu', integer=False), x), 0, 3, '+'), (fn.expint(Symbol('k'), x), 0, 3, '+'),
    (fn.airyai(x), oo, 3, '+'), (fn.airyai(x), -oo, 3, '+'), (fn.airybi(x), oo, 5, '+'), (fn.airybi(x), -oo, 5, '+'),
    (fn.airyai(x**2), oo, 4, '+'), (fn.besselj(0, fn.exp(-1/x)), 0, 3, '+'), (fn.besseli(0, fn.exp(-1/x)), 0, 3, '+'),
    (fn.erf(fn.exp(-1/x)), 0, 2, '+')]


@pytest.mark.parametrize('i', range(len(SERIES)), ids=lambda i: str(SERIES[i][0]))
def test_series(i: int) -> None:
    e, x0, terms, dir = SERIES[i]
    at = x0 if x0 in (oo, -oo) else Integer(x0)
    agree(lambda: rc.logic_call('series', [Symbol('series'), e, x, at, Integer(terms), Symbol(dir)]),
          lambda: e.series(x, at, terms, dir), (e, x0, terms, dir))


LEADING: list[tuple[Any, Symbol]] = [(e, x) for e in (
    fn.sinc(x), fn.sinc(x + 1), fn.sinc(x) - 1, fn.LambertW(1/x), (1/x + 1)**Rational(1, 3) - (1/x)**Rational(1, 3),
    sqrt(1/x**2 + 1/x) - 1/x, fn.polylog(2, x), fn.polylog(3, x**2 + x), fn.loggamma(x), fn.loggamma(1/x),
    fn.elliptic_k(x), fn.elliptic_k(1 - x), fn.elliptic_k(2*x + 1), fn.li(2*x + 1), fn.lowergamma(a, x),
    fn.lowergamma(Rational(1, 3), x), fn.lowergamma(Rational(-1, 2), x**2), fn.uppergamma(Integer(-2), x),
    fn.uppergamma(Integer(0), x), fn.expint(Integer(2), x), fn.expint(Rational(1, 3), x), fn.expint(Integer(2), 1/x),
    fn.airyai(x), fn.airybi(2*x), fn.airyai(1/x), fn.airybi(1/x), fn.airyai(-1/x), fn.lowergamma(x, Integer(2)),
    fn.besselj(0, fn.exp(-1/x)), fn.besselj(1, fn.exp(-1/x)), fn.gamma(1 + fn.exp(-1/x)))] + [(fn.LambertW(fn.exp(1/p)), p)]


@pytest.mark.parametrize('i', range(len(LEADING)), ids=lambda i: str(LEADING[i][0]))
def test_leading_terms(i: int) -> None:
    e, v = LEADING[i]
    agree(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(v)]), lambda: e.as_leading_term(v), e)


def test_order_of_an_oscillating_term() -> None:
    o = order(fn.exp(-3*x), (x, oo))
    for e in (fn.sin(fn.exp(x)), fn.exp(-x)*fn.sin(fn.exp(x)), fn.exp(-4*x)*fn.sin(fn.exp(x))):
        found = rc.logic_call('series', [Symbol('contains'), o, e])
        assert (None if isinstance(found, Tuple) else bool(found)) is o.contains(e), e


# ---------------------------------------------------------------------------
# limits

LIMITS: list[tuple[Any, Any, Any, str]] = [
    (fn.fibonacci(n)**(1/n), n, oo, '+'), (fn.catalan(n)**(1/n), n, oo, '+'), (fn.lucas(n)**(1/n), n, oo, '+'),
    (fn.lucas(n)**(2/n), n, oo, '+'), (n**(1/n), n, oo, '+'), (fn.sinc(x), x, 0, '+'), ((fn.sinc(x) - 1)/x**2, x, 0, '+'),
    ((1 - fn.sinc(x))/x**2, x, 0, '-'), (fn.sinc(x - 1), x, 1, '+'), (fn.sinc(x)**(1/x**2), x, 0, '+'),
    (fn.sinc(x), x, oo, '+'), (fn.LambertW(x) - fn.log(x) + fn.log(fn.log(x)), x, oo, '+'),
    (fn.LambertW(fn.exp(x))/fn.LambertW(x/(x**2 + 1)), x, oo, '+'), (fn.airybi(-1/x) + 1/x, x, 0, '-')]


@pytest.mark.parametrize('i', range(len(LIMITS)), ids=lambda i: str(LIMITS[i][0]))
def test_limits(i: int) -> None:
    from sympy_extras.core.limits import limit
    e, v, v0, dir = LIMITS[i]
    at = v0 if v0 == oo else Integer(v0)
    agree(lambda: rc.logic_call('series', [Symbol('limit'), e, v, at, Symbol(dir)]), lambda: limit(e, v, at, dir), e)


CASES: list[tuple[Any, Any]] = [
    (x/(x + b), 0), (fn.sin(a*x)/(b*x), 0), (x**r, 0), ((x**r - 1)/x, 0), (x**a, 0), (x/(x**2 + b*x + c), 0),
    ((a*x + 1)/(b*x + 2), oo), (x/(x - b), 1), (fn.log(x + b), 0), (fn.sin(b*x)/fn.sin(x), 0), ((1 + a/x)**x, oo),
    (fn.sin(x)/x, 0)]


@pytest.mark.parametrize('i', range(len(CASES)), ids=lambda i: str(CASES[i][0]))
def test_limits_with_cases(i: int) -> None:
    from sympy_extras.core.limits import limit
    e, v0 = CASES[i]
    at = v0 if v0 == oo else Integer(v0)
    agree(lambda: rc.logic_call('series', [Symbol('limit_with_cases'), e, x, at, Symbol('+')]),
          lambda: limit(e, x, at, '+', cases=True), e)


def test_limits_with_cases_under_assumptions() -> None:
    from sympy_extras.assumptions.limits import limit
    e = x/(x - b)
    for given in (b < 2, b > 2):
        agree(lambda: rc.logic_call('assumption_limits', [Symbol('limit_with_cases'), e, x, Integer(1), Symbol('+'),
                                                          Tuple(given)]),
              lambda: limit(e, x, 1, assumptions=given, cases=True), given)


def test_limits_of_sequences() -> None:
    from sympy_extras.series.limitseq import limit_seq
    for e in (fn.fibonacci(n)**(1/n), (2**n + 3**n)**(1/n), n**3/2**n):
        found = rc.logic_call('limit_seq', [Symbol('limit'), e, n, Integer(5)])
        want = limit_seq(e, n)
        if want is None and 'fibonacci' in str(e):
            assert found == GoldenRatio  # (Python may have no value: its own test accepts both)
            continue
        assert str(found) == ('NONE' if want is None else str(want)), e


# ---------------------------------------------------------------------------
# numerical evaluation

TINY = Rational(1, 10**40)
VALUES: list[Any] = [
    fn.sin(E*10**30), fn.cos(sqrt(2)*10**40), fn.tan(E*10**25), fn.sin(fn.exp(100)), fn.cos(fn.exp(fn.exp(4))),
    fn.exp(1000*fn.sin(E*10**20)), fn.acos(1 - TINY), fn.asin(1 - TINY), fn.acosh(1 + TINY),
    fn.log(1 + Rational(1, 10**50)), fn.log(fn.cos(Rational(1, 10**20))), fn.atanh(1 - Rational(1, 10**53)),
    fn.exp(fn.acosh(1 - Rational(1, 10**42))), fn.exp(I*E*10**30), fn.sin(fn.exp(Integer(10)**4)), sqrt(2) + sqrt(3),
    fn.airyai(x).rewrite('hyper').subs(x, Integer(40)), fn.erf(Integer(3))*fn.besselj(1, Integer(2)),
    fn.Erf2(Rational(55, 2), Integer(12)), fn.Erf2(Integer(-12), Rational(-55, 2)),
    fn.Erf2(Rational(1, 3), Rational(1, 3) + Rational(1, 10**30)), fn.Erf2(2 + I, 3 - I)]


@pytest.mark.parametrize('i', range(len(VALUES)), ids=lambda i: str(VALUES[i])[:60])
def test_evalf(i: int) -> None:
    e = VALUES[i]
    for digits in (15, 30):
        try:
            found = rc.logic_call('evalf', [e, Integer(digits), Tuple()])
        except NotImplementedError:
            pytest.skip('not ported')
        want = e.evalf(digits)
        with mpmath.workdps(60):
            for ours, theirs in zip(found.as_real_imag(), want.as_real_imag()):
                u, v = numeric_value(ours, 200), numeric_value(theirs, 200)
                assert u is not None and v is not None
                assert abs(u - v) <= abs(v)*mpmath.mpf(10)**(2 - digits), (e, digits, found, want)


def test_astronomically_large_arguments_have_no_value() -> None:
    big = fn.sinh(Integer(10)**17*pi)
    for e in (fn.tanh(big), fn.exp(fn.exp(Integer(10)**7))):
        assert rc.logic_call('evalf', [e, Integer(15), Tuple()]) == e
    assert rc.numeric_value(fn.csc(big), 53) is None


def test_which_expressions_may_lose_bits() -> None:
    from sympy_extras.core.evalf import _may_lose_bits
    for e in (fn.sin(E*10**30), fn.exp(sqrt(2)), 2**(E*10**5), fn.besselj(Rational(1, 3), Integer(5))*fn.sin(Integer(1)),
              sqrt(2 + sqrt(3))/(1 + 2**Rational(1, 3))):
        assert bool(rc.logic_call('may_lose_bits', [e])) is _may_lose_bits(e), e


def test_float_values_are_exact_binary_numbers() -> None:
    from sympy_extras._numeric import reliable_complex
    e = expand((x - 1)**20)
    for point in (Float('1.001', 30), Float('1.001'), Float('1.001', 5)):
        exact = Rational(point.as_fraction().numerator, point.as_fraction().denominator)
        for digits in (15, 30):
            found = rc.logic_call('evalf', [e, Integer(digits), Tuple(Tuple(x, point))])
            assert abs(found.as_fraction()/((exact - 1)**20).evalf(40).as_fraction() - 1) < 10.0**(3 - digits)
            for f in (e, fn.log(e) + fn.sin(x), sqrt(e)*I + x):
                parts = rc.logic_call('reliable', [Symbol('complex'), f, Integer(digits), Tuple(Tuple(x, point))])
                want = reliable_complex(f, digits, {x: point})
                assert want is not None and len(parts.args) == 2, (f, point)
                got = complex(float(parts.args[0].p)/float(parts.args[0].q), float(parts.args[1].p)/float(parts.args[1].q))
                assert abs(got - want) <= 1e-12*abs(want), (f, point, digits)
    # a function which takes no float in the core is evaluated at the exact number
    logarithm = rc.logic_call('evalf', [fn.log(x), Integer(15), Tuple(Tuple(x, Float('1.001')))])
    assert abs(float(logarithm)/math.log(1.001) - 1) < 1e-12
    # an exact zero stays exact, a symbol left stays
    y = Symbol('y')
    assert rc.logic_call('evalf', [x - x, Integer(15), Tuple(Tuple(x, Float(2.0)))]) == 0
    assert rc.logic_call('evalf', [x + y, Integer(15), Tuple(Tuple(x, Float(0.5)))]).free_symbols == {y}


# ---------------------------------------------------------------------------
# functions

def test_asec_of_a_negated_cosecant() -> None:
    for t in (2*pi/17, Integer(2), Rational(9, 2), -pi/5, Rational(-1, 3)):
        for e in (fn.csc(t), -fn.csc(t)):
            agree(lambda: rc.asec(e), lambda: fn.asec(e), e)


def test_derivative_of_asech() -> None:
    for e in (fn.asech(x), fn.asech(r), fn.asech(p), fn.asech(-p), fn.asech(x**2 + 3)):
        [v] = e.free_symbols
        agree(lambda: rc.diff(e, (v, 1)), lambda: e.diff(v), e)


def test_facts() -> None:
    from sympy_extras.core.assumptions import facts_of
    h = Symbol('h', positive=True, noninteger=True)
    k = Symbol('k', integer=True, nonnegative=True)
    q = Symbol('q', noninteger=True)
    u, half = Symbol('u', real=True), Rational(1, 2)
    s = Symbol('s', positive=True)
    nodes: list[Any] = [
        fn.RisingFactorial(h, k), fn.FallingFactorial(h, k), fn.RisingFactorial(Symbol('i', imaginary=True), k),
        fn.RisingFactorial(Symbol('j', integer=True, negative=True), q), fn.FallingFactorial(Symbol('g', negative=True), h),
        fn.Binomial(q, h), fn.Binomial(Symbol('g', negative=True), h), fn.RisingFactorial(Symbol('n', integer=True), k),
        fn.betainc(r, u, a, b), fn.betainc(r, u, r, u), fn.betainc(Integer(12), Integer(-11), Integer(0), Integer(7)),
        fn.betainc(p, s, Integer(0), half), fn.betainc(p, Integer(-1), Integer(0), half),
        fn.betainc(p, Integer(-1), Integer(0), Integer(1)), fn.betainc(r, u, Rational(1, 3), half),
        fn.betainc_regularized(p, s, Integer(0), Integer(1)), fn.betainc_regularized(r, u, Rational(1, 3), half)]
    for e in nodes:
        assert rc.facts(e) == dict(facts_of(e)), e


def test_conjugates() -> None:
    from sympy_extras.functions.special.spherical_harmonics import YnmNode
    u, v, z = Symbol('u'), Symbol('v'), Symbol('z')
    i, j = Symbol('i', integer=True), Symbol('j', integer=True)
    k = Symbol('k', integer=True, nonnegative=True)
    nodes: list[Any] = [
        fn.AssocLaguerre(u, v, z), fn.AssocLegendre(u, v, z), fn.AssocLegendre(u, Integer(1), Integer(2)),
        fn.AssocLegendre(u, v, Rational(1, 2)), fn.assoc_legendre(k, Integer(2), z), YnmNode(u, v, x, z),
        YnmNode(i, j, r, p), YnmNode(i, j, r, z), YnmNode(Integer(2), Integer(1), Rational(1, 3), Rational(1, 5) + I)]
    for e in nodes:
        agree(lambda: rc.conjugate(e), lambda: fn.conjugate(e), e)


def test_jacobi_at_the_poles_of_the_gamma_functions() -> None:
    for args in [(3, -1, -1, 11), (4, -1, -1, 11), (6, -2, -2, 11), (2, -1, -1, -3), (7, -7, -12, -7)]:
        exact = [Integer(v) for v in args]
        agree(lambda: rc.logic_call('jacobi', exact), lambda: fn.jacobi(*exact), args)
    general = [Integer(3), Integer(-1), Integer(-1), x]
    agree(lambda: rc.logic_call('jacobi', general), lambda: fn.jacobi(*general), 'x')


# ---------------------------------------------------------------------------
# rewriting and simplification

def _rewrites() -> list[tuple[Any, str, Any]]:
    from sympy_extras.functions.elementary.trigonometric import Acot, Atan
    from sympy_extras.functions.special.bessel import AiryAi, BesselJ
    from sympy_extras.functions.special.error_functions import ShiNode, SiNode
    zero, k = Integer(0), Symbol('k', integer=True)
    z = 3 - 3*I
    found: list[tuple[Any, str, Any]] = [
        (Atan(zero), 'asin', None), (Atan(zero), 'acos', None), (SiNode(zero), 'expint', None), (SiNode(zero), 'Ei', None),
        (ShiNode(zero), 'uppergamma', None), (Acot(zero), 'log', None), (BesselJ(Rational(1, 2), zero), 'bessely', None),
        (AiryAi(zero), 'besseli', None), (fn.RisingFactorial(z, k), 'gamma', None), (fn.FallingFactorial(z, k), 'gamma', None),
        (fn.RisingFactorial(z, x), 'gamma', None), (fn.Fibonacci(x), 'sqrt', None), (fn.Lucas(x), 'sqrt', None),
        (fn.Fibonacci(k), 'sqrt', None), (fn.UpperGamma(zero, Rational(3, 2)), 'lowergamma', None),
        (fn.UpperGamma(Integer(-2), -1 + I), 'lowergamma', None)]
    for symbol in (x, r, p):
        found += [(fn.Ei(symbol), target, None) for target in ('Si', 'Shi', 'expint', 'uppergamma')]
        found += [(f(symbol), 'Ei', None) for f in (fn.Shi, fn.Chi, fn.Si, fn.Ci)]
    return found


REWRITES = _rewrites()


@pytest.mark.parametrize('i', range(len(REWRITES)), ids=lambda i: f'{REWRITES[i][0]}-{REWRITES[i][1]}')
def test_rewrite(i: int) -> None:
    e, target, _ = REWRITES[i]
    agree(lambda: rc.logic_call('rewrite', [e, Symbol(target), Integer(1)]), lambda: e.rewrite(target), (e, target))


def test_hyperexpand_of_the_square_of_a_real_argument() -> None:
    from sympy_extras.core.logic import false
    from sympy_extras.functions.special.hyper import hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    for s in (r, Symbol('m', negative=True)):
        for q in (Integer(8), Integer(5), Rational(7, 2)):
            e = hyper([], [q], s**2)
            agree(lambda: rc.logic_call('hyperexpand', [e, false, Symbol('default'), NONE]), lambda: hyperexpand(e), e)


def test_nsimplify_of_a_large_number() -> None:
    from sympy_extras.core.logic import false
    from sympy_extras.simplify.simplify import nsimplify
    for e in (fn.exp(Integer(300)), fn.gamma(9*pi**2), Integer(10)**17 + Rational(1, 3)):
        agree(lambda: rc.logic_call('simplify', [Symbol('nsimplify'), e, Tuple(), Integer(0), false]),
              lambda: nsimplify(e), e)


def test_sqrtdenest_of_complex_radicands() -> None:
    from sympy_extras.simplify.sqrtdenest import sqrtdenest
    for e in (sqrt(sqrt(I)*(-1 - I)), sqrt(1 + sqrt(5) + 2*I), sqrt(-4 + sqrt(5) - 2*I), sqrt(1 + 2*sqrt(I)),
              sqrt(3 + 4*I), sqrt(-3 + 4*I), sqrt(5 - 12*I), sqrt(1 + 2*sqrt(-3)), sqrt(-7 + 2*sqrt(-6))):
        agree(lambda: _sqrtdenest(e), lambda: sqrtdenest(e), e)


def _sqrtdenest(e: Any) -> Any:
    return rc.logic_call('radsimp', [Symbol('sqrtdenest'), e, Integer(3)])
