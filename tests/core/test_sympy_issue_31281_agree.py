"""The Rust port of the fixes of the findings of sympy/sympy#31281 in the
functions (a02ba719, 485b349c, d4a36101, 8d2c20ca) against the Python, on the
calls of the Python regression tests: series, leading terms and limits,
evaluation, facts, conjugates, rewrites, derivatives and values."""
from __future__ import annotations

from itertools import product
from typing import Any, Callable

import pytest

import sympy_extras.functions as fn
from sympy_extras.core import E, Eq, I, Integer, Rational, Symbol, Tuple, expand_func, nan, oo, pi, sqrt
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import limit
from sympy_extras.core.parsing import _function_of
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals.deltafunctions import expand_diracdelta

from .test_bridge_agree import close

rc = pytest.importorskip("sympy_extras_rs.core")
x, a, b, s, z, nu = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('s'), Symbol('z'), Symbol('nu')
p = Symbol('p', positive=True)
r = Symbol('r', real=True)
q = Symbol('q', real=True)
n = Symbol('n', integer=True)
d = Symbol('d', integer=True, nonnegative=True)
m = Symbol('m', integer=True, negative=True)
end = Symbol('end', extended_real=True)
order = Symbol('order', integer=True, nonpositive=True)
degree = Symbol('degree', integer=True, positive=True)
c = Symbol('c', complex=True, zero=False)
w = Symbol('w', complex=True, extended_real=False)
apart = Symbol('apart', real=True, integer=False)
half, third = Rational(1, 2), Rational(1, 3)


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
# series, leading terms, limits

INNER: list[Any] = [
    I*x, -x, -I*x, x*(-1 + I), x**2 - x,  # zero, from all the sides
    2*(1 + I*x)**2, (1 + x)*(2 + I*x), (x - 2)*(1 + I*x), (1 - I*x)**2/2,  # cuts
    -1 + I*x, -1 - x, 1 + x, 1 - I*x,  # branch points
    I*(1 - x)**2, I/2 - x, I/2 + x, -I/2 - x, 2*I - x, 2*I + x]  # the cuts on the imaginary axis
INVERSES: list[Any] = [fn.asin, fn.acos, fn.asec, fn.acsc, fn.asinh, fn.acosh, fn.atanh, fn.acoth, fn.asech, fn.acsch]


def series(e: Any, v: Symbol, at: Any, terms: int, direction: str = '+') -> None:
    agree(lambda: rc.logic_call('series', [Symbol('series'), e, v, at, Integer(terms), Symbol(direction)]),
          lambda: e.series(v, at, terms, direction), (e, v, at, terms, direction))


@pytest.mark.parametrize('inner', INNER, ids=str)
@pytest.mark.parametrize('f', INVERSES, ids=lambda f: f.__name__)
def test_series_of_inverse_functions_on_their_cuts(f: Any, inner: Any) -> None:
    series(f(inner), x, Integer(0), 3)


SERIES: list[tuple[Any, Symbol, Any, int]] = [
    (fn.lerchphi(x, 2, half), x, Integer(0), 4), (fn.lerchphi(x**2, 2, third), x, Integer(0), 4),
    (fn.lerchphi(-3*x, 1, Integer(2)), x, Integer(0), 4), (fn.lerchphi(x + x**2, 3, Rational(5, 2)), x, Integer(0), 4),
    (fn.lerchphi(x, s, a), x, Integer(0), 3), (fn.erf(p - p**2), p, oo, 12), (fn.erfi(p - p**2), p, oo, 8),
    (fn.erfi(p), p, oo, 5), (2*fn.erfc(p), p, oo, 3), (p*fn.erfc(p), p, oo, 3),
    (fn.expint(Rational(5, 2), p), p, oo, 3), (fn.besseli(nu, x), x, oo, 4), (fn.besselk(nu, x), x, oo, 4),
    (fn.besseli(third, x), x, oo, 4), (fn.besselk(1, x), x, oo, 4)] + [
    (f(inner), p, oo, 8) for f in (fn.fresnels, fn.fresnelc) for inner in (p, p + 1, 2*p - 3, p**2, p - p**2)]


@pytest.mark.parametrize('i', range(len(SERIES)), ids=lambda i: str(SERIES[i][0]))
def test_series(i: int) -> None:
    series(*SERIES[i])


LEADING: list[tuple[Any, Symbol]] = [
    (f(base + x), x) for f in (fn.sinh, fn.cosh, fn.tanh, fn.coth, fn.sech, fn.csch)
    for base in (I*pi, -I*pi, 2*I*pi, I*pi/2, -I*pi/2, 3*I*pi/2)] + [
    (fn.lambertw(inner, Integer(branch)), x) for branch in (-1, 0, 1, 2)
    for inner in (-1 + I*x, -1 - I*x, -2 - x*(1 + I), Rational(-1, 5) - I*x, 1 + x)] + [
    (f(k, x), x) for f in (fn.besselj, fn.besseli) for k in (m, n)] + [
    (fn.erfc(1/p), p), (fn.lerchphi(x, 2, half), x), (fn.lerchphi(x, s, a), x)] + [
    (fn.SingularityFunction(sign*x, 0, k), x) for sign in (1, -1) for k in (0, 1, 2)]


@pytest.mark.parametrize('i', range(len(LEADING)), ids=lambda i: str(LEADING[i][0]))
def test_leading_terms(i: int) -> None:
    e, v = LEADING[i]
    agree(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(v)]), lambda: e.as_leading_term(v), e)


LIMITS: list[tuple[Any, Symbol, Any]] = [
    (x*fn.csch(fn.log(x - 1)), x, Integer(0)), (x*fn.tanh(I*pi*fn.exp(I*x)/2), x, Integer(0)),
    (fn.erfc(p - p**2), p, oo), (fn.erf(p - p**2), p, oo)]


@pytest.mark.parametrize('i', range(len(LIMITS)), ids=lambda i: str(LIMITS[i][0]))
def test_limits(i: int) -> None:
    e, v, at = LIMITS[i]
    agree(lambda: rc.logic_call('series', [Symbol('limit'), e, v, at, Symbol('+')]), lambda: limit(e, v, at, '+'), e)


# ---------------------------------------------------------------------------
# evaluation

CALLS: list[tuple[Any, ...]] = [
    ('sinc', n*pi/2), ('sinc', d*pi/2), ('sinc', (2*n + 1)*pi/2), ('zeta', oo), ('zeta', oo, Integer(1)),
    ('zeta', oo, Integer(3)), ('zeta', oo, half), ('zeta', oo, a), ('zeta', oo, nan), ('dirichlet_eta', oo),
    ('dirichlet_eta', oo, Integer(1)), ('dirichlet_eta', oo, Integer(3)), ('dirichlet_eta', oo, half),
    ('dirichlet_eta', oo, a), ('riemann_xi', Integer(-2)), ('riemann_xi', Integer(-4)), ('riemann_xi', Integer(-6)),
    ('riemann_xi', s), ('riemann_xi', Integer(-3)), ('lerchphi', Integer(0), Integer(2), half),
    ('lerchphi', Integer(0), s, a), ('lerchphi', Integer(0), s, p), ('besseli', Integer(0), oo + oo*I),
    ('besseli', Integer(0), I*oo), ('besseli', Integer(0), 3 + I*oo), ('lowergamma', half, Integer(0)),
    ('lowergamma', p, Integer(0)), ('lowergamma', -half, Integer(0)), ('lowergamma', a, Integer(0)),
    ('lowergamma', Integer(0), Integer(0)), ('polygamma', Integer(-1), oo), ('polygamma', Integer(-2), oo),
    ('polygamma', Integer(0), oo), ('polygamma', Integer(2), oo), ('polygamma', n, oo), ('polygamma', a, oo),
    ('polygamma', order, oo), ('assoc_legendre', Integer(2), -a, x), ('assoc_legendre', Integer(2), -n, x),
    ('assoc_legendre', Integer(0), Integer(-3), Integer(1)), ('assoc_legendre', Integer(0), Integer(-3), Integer(-1)),
    ('assoc_legendre', Integer(1), Integer(-2), oo), ('assoc_legendre', Integer(1), Integer(-2), nan),
    ('assoc_legendre', Integer(-1), Integer(0), x), ('assoc_legendre', Integer(-3), Integer(1), x),
    ('assoc_legendre', d, Integer(-1), x), ('hermite', Integer(-1), x), ('hermite', Integer(-3), Integer(0)),
    ('hermite_prob', Integer(-2), x), ('laguerre', Integer(-1), x), ('assoc_laguerre', Integer(-1), Integer(2), x),
    ('assoc_laguerre', Integer(-2), third, x), ('assoc_laguerre', Integer(-2), Integer(-1), x),
    ('assoc_laguerre', d, a, Integer(0)), ('jacobi', Integer(-1), Integer(1), Integer(2), x),
    ('jacobi', Integer(-3), a, b, x), ('jacobi', degree, Integer(1), Integer(2), oo), ('jacobi', degree, third, half, oo),
    ('jacobi', degree, Integer(-1), Integer(-1), oo), ('jacobi', degree, Integer(-2), Integer(1), oo),
    ('jacobi', degree, a, b, oo)] + [
    ('assoc_legendre', Integer(k), Integer(j), t) for k in range(4) for j in (-4, -3, -2, -1, 1, 2, 3)
    for t in (x, Rational(3, 7))] + [
    ('assoc_laguerre', d, Integer(k), Integer(0)) for k in (-3, -2, -1, 0, 2)] + [
    ('jacobi', d, sign*k, -sign*k, t) for sign, k, t in product(
        (1, -1), (a, Integer(1), half), (Integer(0), Integer(1), Integer(-1), Rational(2, 7), x, oo))] + [
    ('LeviCivita', *[Integer(k) for k in indices]) for indices in (
        (1, 3, 5), (5, 3, 1), (2, 7, 4), (1, 2, 3), (1, 3, 2), (1, 1, 2), (1, 2, 4), (3,), (9, 0, 5, 2))]


@pytest.mark.parametrize('i', range(len(CALLS)), ids=lambda i: str(CALLS[i]))
def test_evaluation(i: int) -> None:
    name, *args = CALLS[i]
    function = _function_of(name, True, len(args))
    assert function is not None
    agree(lambda: rc.logic_call('apply_function', [Symbol(name), *args]), lambda: function(*args), CALLS[i])


def test_levicivita_of_every_order() -> None:
    for indices in product((0, 2, 5, 9), repeat=3):
        args = [Integer(k) for k in indices]
        assert rc.logic_call('apply_function', [Symbol('LeviCivita'), *args]) == fn.LeviCivita(*args), indices


def test_nested_extrema_keep_their_arguments() -> None:
    def rust(name: str, *args: Any) -> Any:
        return rc.logic_call(name, [Integer(e) if isinstance(e, int) else e for e in args])

    def low(*args: Any) -> Any:
        return rust('min_', *args)

    def high(*args: Any) -> Any:
        return rust('max_', *args)
    u, v = fn.min_, fn.max_
    k = Symbol('k')
    pairs: list[tuple[Any, Any]] = [
        (low(2, high(-half, high(a, low(-1, b))), high(0, a)), u(2, v(-half, v(a, u(-1, b))), v(0, a))),
        (high(1, low(a, high(5, b)), low(3, k)), v(1, u(a, v(5, b)), u(3, k))),
        (low(3, high(2, low(-1, b))), u(3, v(2, u(-1, b)))), (low(a, high(2, b), 5), u(a, v(2, b), 5))]
    for got, expected in pairs:
        assert str(got) == str(expected)


# ---------------------------------------------------------------------------
# facts

FACTS: list[Any] = [
    fn.Sinc(n*pi/2), fn.LambertW(Rational(-1, 5), Integer(-1)), fn.LambertW(-1/E, Integer(-1)),
    fn.LambertW(r, Integer(-1)), fn.LambertW(r, Integer(1)), fn.LambertW(p), fn.LambertW(r), fn.Exp(end), fn.Exp(r),
    fn.Exp(p), fn.Log(end), fn.Log(p), fn.Log(r), Piecewise((Integer(0), x < -3)),
    Piecewise((Integer(1), x > 0), (Integer(2), True)), Piecewise((Integer(1), x > 0), (Integer(2), x <= 0)),
    fn.Heaviside(r, nan), fn.Heaviside(r, I), fn.Heaviside(r, half), fn.Heaviside(p, I), fn.DiracDelta(r),
    fn.Zeta(Integer(2), order), fn.Zeta(-oo), fn.Zeta(Integer(3)), fn.Zeta(Integer(2), p), fn.Zeta(s),
    fn.Zeta(Integer(-1), a), fn.Zeta(Integer(1)), fn.PolyGamma(Integer(1), order), fn.PolyGamma(Integer(1), r),
    fn.PolyGamma(Integer(0), order), fn.PolyGamma(Integer(1), p), fn.PolyGamma(Integer(2), p),
    fn.PolyGamma(Integer(1), apart), fn.LowerGamma(a, Integer(0)), fn.LowerGamma(p, Integer(0))] + [
    f(k) for f in (fn.Erfi, fn.FresnelS, fn.FresnelC, fn.AiryAi, fn.AiryBi, fn.AiryAiPrime, fn.AiryBiPrime)
    for k in (c, w, p, r, x)]


@pytest.mark.parametrize('i', range(len(FACTS)), ids=lambda i: str(FACTS[i]))
def test_facts(i: int) -> None:
    assert rc.facts(FACTS[i]) == dict(facts_of(FACTS[i])), FACTS[i]


def test_bessel_functions_with_a_logarithm_are_not_meromorphic_at_zero() -> None:
    for k, f in product((0, 1, -2, 3), (fn.bessely, fn.besselk, fn.hankel1, fn.hankel2, fn.besselj, fn.besseli, fn.yn)):
        e = f(k, x)
        got = rc.logic_call('is_meromorphic', [e, x, Integer(0)])
        expected = e.is_meromorphic(x, Integer(0))
        assert got == (0 if expected is None else expected), e


# ---------------------------------------------------------------------------
# conjugates, rewrites, derivatives, expansions

CONJUGATES: list[Any] = [
    fn.hn1(2, p), fn.hn2(2, p), fn.hn1(nu, p), fn.hn2(nu, z), fn.hankel1(2, p), fn.mathieus(-1, q, r),
    fn.mathieus(1, q, r), fn.mathieuc(-1, q, r), fn.mathieusprime(a, q, r), fn.mathieusprime(p, q, r),
    fn.mathieucprime(a, q, r)]


@pytest.mark.parametrize('i', range(len(CONJUGATES)), ids=lambda i: str(CONJUGATES[i]))
def test_conjugates(i: int) -> None:
    agree(lambda: rc.conjugate(CONJUGATES[i]), lambda: fn.conjugate(CONJUGATES[i]), CONJUGATES[i])


REWRITES: list[tuple[Any, str]] = [
    (fn.asinh(e), 'atanh') for e in (x, r, I*r, 2*I, -2*I, I/2, 2 + I, Integer(-3))] + [
    (f(e, n), 'gamma') for f in (fn.rf, fn.ff) for e in (x, r, p, end, w)] + [
    (fn.polygamma(k, x), 'harmonic') for k in (-2, n, 0, 1, 2, order, degree)] + [
    (fn.assoc_laguerre(d, k, x), 'Sum') for k in (-3, -1, 0, 2, n, a)] + [
    (fn.besselk(k, z), 'yn') for k in (third, half)]


@pytest.mark.parametrize('i', range(len(REWRITES)), ids=lambda i: str(REWRITES[i]))
def test_rewrites(i: int) -> None:
    e, target = REWRITES[i]
    agree(lambda: rc.logic_call('rewrite', [e, Symbol(target), Integer(1)]), lambda: e.rewrite(target), (e, target))


DERIVATIVES: list[tuple[Any, Symbol]] = [
    (fn.meijerg([a], [], [0], [], z), a), (fn.meijerg([a, third], [], [0], [Rational(7, 3)], z), a),
    (fn.meijerg([], [], [a], [], z), a)] + [
    (f, x) for f in (fn.hermite(d, x), fn.hermite_prob(d, x), fn.laguerre(d, x), fn.jacobi(d, 1, 2, x),
                     fn.assoc_laguerre(d, 2, x), fn.assoc_legendre(d, 0, x), fn.assoc_legendre(d, 1, x),
                     fn.assoc_legendre(d, -1, x), fn.assoc_legendre(1, -1, x))]


@pytest.mark.parametrize('i', range(len(DERIVATIVES)), ids=lambda i: str(DERIVATIVES[i]))
def test_derivatives(i: int) -> None:
    e, v = DERIVATIVES[i]
    agree(lambda: rc.diff(e, (v, 1)), lambda: e.diff(v), e)
    if v != x:
        return
    # the function of the degree -1 in the derivative
    derivative = e.diff(x)
    for k in (0, 1, 2):
        agree(lambda: rc.subs(derivative, d, Integer(k)), lambda: derivative.subs(d, k), (derivative, k))


HYPER: list[Any] = [
    fn.hyper([half, 1], [third], 1), fn.hyper([-2, 1], [-3], 1), fn.hyper([-2, third], [-5], 1),
    fn.hyper([-2, 5], [-3], 1), fn.hyper([-2, 2], [half], 1), fn.hyper([-2, 3], [1], 1), fn.hyper([-2, 3], [-1], 1),
    fn.hyper([-3, -1], [a], 1), fn.hyper([third, Rational(1, 4)], [2], 1), fn.hyper([a, b], [s], 1),
    fn.hyper([a, b], [order], 1)]


@pytest.mark.parametrize('i', range(len(HYPER)), ids=lambda i: str(HYPER[i]))
def test_gauss_formula(i: int) -> None:
    agree(lambda: rc.logic_call('expand_func', [HYPER[i]]), lambda: expand_func(HYPER[i]), HYPER[i])


@pytest.mark.parametrize('g', [
    (r - 1)*(r**5 - r - 1), r**5 - r - 1, r**3 - 2*r + 5, r**3 - 3*r + 1, r**5 - 5*r**3 + 4*r, (r - 1)**2, r**2 + 1,
    (r**5 - r - 1)**2, 2*r, 3*r - 3*a, r**2 - a, r**2 - p, r**5 + a*r + 1, sqrt(2)*r**5 - r - 1, fn.sin(r)], ids=str)
def test_expansion_of_a_delta(g: Any) -> None:
    delta = fn.DiracDelta(g.expand())
    agree(lambda: rc.logic_call('deltafunctions', [Symbol('expand'), delta, r]), lambda: expand_diracdelta(delta, r), g)


# ---------------------------------------------------------------------------
# values

VALUES: list[Any] = [
    f(e) for k in (5, 10, 17, 20, 30, 200) for f, e in (
        (fn.Erfcinv, Rational(1, 10**k)), (fn.Erfcinv, 2 - Rational(1, 10**k)), (fn.Erfinv, 1 - Rational(1, 10**k)),
        (fn.Erfinv, Rational(1, 10**k) - 1))] + [
    fn.Erfinv(third), fn.Erfinv(Rational(-19, 20)), fn.Erfinv(Rational(1, 17)), fn.Erfcinv(half),
    fn.Erfcinv(Rational(1, 20)), fn.RiemannXi(Rational(-3, 2)), fn.RiemannXi(Rational(-3, 2) + I),
    fn.RiemannXi(Rational(5, 2))]


@pytest.mark.parametrize('i', range(len(VALUES)), ids=lambda i: str(i))
def test_values(i: int) -> None:
    for prec in (53, 120):
        expected = numeric_value(VALUES[i], prec + 100)
        got = rc.numeric_value(VALUES[i], prec)
        assert expected is not None and got is not None, VALUES[i]
        assert close(got, expected, prec), (VALUES[i], prec)


def test_spherical_functions_on_the_other_sheets() -> None:
    points = (Rational(-13, 10) + 2*I/5, Rational(-3, 2), -half + 3*I/2, 2 + I, -1 - I)
    for k, turns, point in product((third, -third, half), (-1, 1, 2), points):
        for f in (fn.SphericalJ, fn.SphericalY, fn.SphericalHankel1, fn.SphericalHankel2):
            e = f(k, point*fn.ExpPolar(2*turns*pi*I))
            expected = numeric_value(e, 160)
            got = rc.numeric_value(e, 60)
            assert expected is not None and got is not None, e
            assert close(got, expected, 60), e


def test_an_infinite_value_is_not_zero() -> None:
    # evalf wrote 0.0 for a value which mpmath finds infinite
    for e in (fn.elliptic_f(2, 1), fn.hyper([half, Integer(1)], [third], Integer(1))):
        for g in (e, 1 + e, 2*e):
            got = rc.logic_call('evalf', [g, Integer(15), Tuple()])
            if g == e:
                assert str(got) == str(g.evalf()), g
            else:
                # (dashu has no arithmetic with infinities: the function has no value in the Rust, and the number
                # beside it becomes a float, 1.0 + elliptic_f(2, 1))
                assert got.has(type(e)), g
    assert not isinstance(rc.logic_call('evalf', [Eq(x, 1).lhs, Integer(15), Tuple()]), Integer)
