"""The special functions of the series round and of sympy/sympy#32168,
#32178 and #32181 in the Rust port against the Python, on the inputs of the
regression tests (``functions/special/tests/test_series_round_AS1.py``,
``test_series_round_AS2.py``, ``test_sympy_issue_32168_C.py``,
``test_sympy_issue_32178_c.py``, ``functions/combinatorial/tests/
test_sympy_issue_32168_C.py``, ``test_bessel.py``, ``test_error_functions.py``
and ``test_factorials.py``): the expansions at infinity in every direction,
the leading terms, the Taylor series beside the cuts, the numerical values
which cancelled and the limits of the exact values."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Callable, Final, Optional

import mpmath
import pytest

from sympy_extras._timeout import clock
from sympy_extras.core import Float, Function, I, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core._precision import working_precision
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.numbers import zoo
from sympy_extras.core.relational import eq, ne
from sympy_extras.functions import (
    Chi, Ci, Ei, Shi, acos, acosh, acoth, acsc, acsch, airyai, airyaiprime, airybi, airybiprime, angerj, asec, asech,
    asin, asinh, atanh, ber, besseli, besselj, besselk, bessely, beta, bernoulli, binomial, digamma, dirichlet_eta,
    elliptic_e, elliptic_k, elliptic_pi, erf, erf2, erfc, erfi, exp, exp_polar, expint, factorial, ff, fresnelc,
    fresnels, gamma, genocchi, hankel1, hankel2, harmonic, hn1, hn2, hyper, jn, ker, lerchphi, li, log, loggamma,
    lommels1, lowergamma, meijerg, pcfd, pcfu, pcfv, piecewise, polygamma, polylog, rf, sqrt, struveh, struvel,
    trigamma, uppergamma, webere, whitm, whitw, yn, zeta)
from sympy_extras.functions.combinatorial.factorials import (EXACT_FACTORIAL_LIMIT, EXACT_PRODUCT_LIMIT, Binomial,
                                                             Factorial, FallingFactorial, RisingFactorial)
from sympy_extras.functions.combinatorial.numbers import Bernoulli, Harmonic
from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselY, besselis, besselks
from sympy_extras.functions.special.gamma_functions import DiGamma, PolyGamma, TriGamma
from sympy_extras.functions.special.zeta_functions import EXACT_BERNOULLI_LIMIT, EXACT_TERMS_LIMIT
from sympy_extras.settings import settings

from .conftest import load

rc = load("sympy_extras_rs.core")

R = Rational
x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
order_ = Symbol('order')
n = Symbol('n', integer=True)
k = Symbol('k')
p, nu = Symbol('p', positive=True), Symbol('nu', positive=True)
r = Symbol('r', real=True)
Z = Integer(0)
HALF, THIRD = R(1, 2), R(1, 3)


def _text(f: Callable[[], object]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_([a-zA-Z]+)_?\d+\b', r'_\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _series(e: Expr, at: Expr, terms: int, side: str = '+') -> Basic:
    return _call('series', Symbol('series'), e, x, at, Integer(terms), Symbol(side))


# ---------------------------------------------------------------------------
# 1. The expansions at infinity (test_series_round_AS1.py, test_series_round_AS2.py)

AT_INFINITY: Final[list[tuple[Callable[[], Expr], int]]] = [
    (lambda: gamma(I * x), 4), (lambda: gamma(-x + I), 4), (lambda: loggamma(-x + I), 4),
    (lambda: loggamma(-x - 2 * I), 4), (lambda: polygamma(0, -x), 4), (lambda: uppergamma(a, x), 4),
    (lambda: uppergamma(THIRD, I * x), 4), (lambda: uppergamma(a, -x), 4),
    (lambda: lowergamma(THIRD, x) - gamma(THIRD), 4), (lambda: uppergamma(x, 1), 4),
    (lambda: erfc((1 + I) * x / 2), 4), (lambda: erf(I * x), 4), (lambda: expint(x, 1), 4),
    (lambda: expint(x, 3), 4), (lambda: Ei(I * x), 4), (lambda: Ei(-x + I), 4), (lambda: Ei(-x - I), 4),
    (lambda: expint(1, I * x), 4), (lambda: expint(1, -x), 4), (lambda: expint(2, -x), 4), (lambda: li(x), 4),
    (lambda: Shi(x), 4), (lambda: Chi(x), 4), (lambda: Ci(I * x), 4), (lambda: zeta(a + 2, x), 4),
    (lambda: zeta(x), 4), (lambda: polylog(2, -x), 4), (lambda: polylog(3, -x), 4), (lambda: polylog(2, x), 4),
    (lambda: lerchphi(HALF, 2, x), 4),
    # (no constant on the real axis)
    (lambda: erfi(x), 4), (lambda: erfi(-x), 4),
    # the Bessel functions: the axis, both sides of the cut, the complex rays
    (lambda: besselj(0, x), 3), (lambda: bessely(2, x), 3), (lambda: besselj(THIRD, x), 3),
    (lambda: hankel1(1, x), 3), (lambda: hankel2(THIRD, x), 3), (lambda: bessely(THIRD, -x), 3),
    (lambda: besselj(THIRD, -x - I), 3), (lambda: hankel1(THIRD, -x - I), 3),
    (lambda: besseli(0, _ray(R(3, 4)) * x), 3), (lambda: besselk(THIRD, I * x), 3),
    (lambda: besseli(THIRD, I * x), 3), (lambda: besselj(0, _ray(R(1, 4)) * x), 3),
    (lambda: jn(2, x), 3), (lambda: yn(THIRD, x), 3),
    (lambda: airyaiprime(x), 3), (lambda: airybiprime(-x), 3), (lambda: airybi(_ray(THIRD) * x), 3),
    (lambda: struveh(0, x), 3), (lambda: struvel(0, x), 3), (lambda: angerj(HALF, x), 3), (lambda: webere(0, x), 3),
    (lambda: lommels1(R(3, 2), HALF, x), 3), (lambda: ber(0, x), 3), (lambda: ker(0, x), 3),
    (lambda: besselj(0, sqrt(x)), 2), (lambda: struveh(order_, x), 3),
    # the confluent functions
    (lambda: whitw(THIRD, R(1, 4), x), 3), (lambda: whitm(THIRD, R(1, 4), x), 3),
    (lambda: whitm(THIRD, R(1, 4), -x), 3), (lambda: whitm(THIRD, R(1, 4), I * x), 3),
    (lambda: pcfd(THIRD, x), 3), (lambda: pcfd(THIRD, -x), 3), (lambda: pcfu(THIRD, x), 3), (lambda: pcfv(THIRD, x), 3),
    # the hypergeometric and Meijer G functions
    (lambda: hyper([a], [b], -x), 3), (lambda: hyper([], [THIRD], -x), 3),
    (lambda: hyper([1], [R(3, 2), 2], -x), 3), (lambda: hyper([THIRD], [R(5, 2)], I * x), 3),
    (lambda: hyper([THIRD], [R(5, 2)], _ray(R(1, 4)) * x), 3), (lambda: meijerg([], [], [0], [], I * x), 3),
    (lambda: elliptic_pi(-x, THIRD), 2)]


def _ray(part: Expr) -> Expr:
    from sympy_extras.core import pi
    return exp(I * pi * part)


@pytest.mark.parametrize('case', range(len(AT_INFINITY)))
def test_expansions_at_infinity(case: int) -> None:
    make, terms = AT_INFINITY[case]
    e = make()
    assert _text(lambda: _series(e, oo, terms)) == _text(lambda: e.series(x, oo, terms)), e


#: the inverse functions at infinity, by their logarithms (functions/elementary/_series.py)
INVERSE: Final[list[Callable[[Expr], Expr]]] = [asin, acos, asinh, acosh, atanh, asec, acsc, acoth, asech, acsch]


@pytest.mark.parametrize('case', range(len(INVERSE)))
def test_inverse_functions_at_infinity(case: int) -> None:
    f = INVERSE[case]
    for e in (f(x), f(-x), f(I * x)):
        assert _text(lambda: _series(e, oo, 4)) == _text(lambda: e.series(x, oo, 4)), e


# ---------------------------------------------------------------------------
# 2. The series at finite points

AT_A_POINT: Final[list[tuple[Callable[[], Expr], Expr, int, str]]] = [
    (lambda: gamma(1 / x), Z, 3, '+'),
    # the beta function at the poles of gamma
    (lambda: beta(x, x), Z, 3, '+'), (lambda: beta(x, HALF), Z, 3, '+'), (lambda: beta(x, 2), Z, 3, '+'),
    (lambda: beta(x + 1, -x), Z, 3, '+'),
    # beside a cut
    (lambda: polylog(2, 2 + I * x), Z, 2, '+'), (lambda: polylog(3, 3 + I * x), Z, 2, '+'),
    (lambda: loggamma(-HALF - I * x), Z, 2, '+'), (lambda: uppergamma(THIRD, -1 - I * x), Z, 2, '+'),
    (lambda: expint(1, -1 - I * x), Z, 2, '+'), (lambda: Ei(-1 + I * x), Z, 2, '+'), (lambda: Ei(-1 - I * x), Z, 2, '+'),
    (lambda: Ci(-1 - I * x), Z, 2, '+'), (lambda: Chi(-1 - I * x), Z, 2, '+'), (lambda: li(HALF - I * x), Z, 2, '+'),
    (lambda: lerchphi(2 + I * x, 2, HALF), Z, 2, '+'),
    # polylog at 1 in the logarithm of the argument
    (lambda: polylog(2, exp(I * x)), Z, 3, '+'), (lambda: polylog(HALF, exp(I * x)), Z, 3, '+'),
    (lambda: li(x), Z, 6, '+'),
    (lambda: elliptic_pi(THIRD, 1 - x), Z, 3, '+'), (lambda: elliptic_pi(-2, 1 - x**2), Z, 3, '+'),
    (lambda: hyper([a, b], [a + b], x), Integer(1), 3, '-'),
    # sympy/sympy#32178 HH4: an argument with a logarithm
    (lambda: hyper([1], [2], x * log(x)), Z, 3, '+'), (lambda: hyper([HALF], [R(3, 2), 2], x * log(x)), Z, 3, '+'),
    (lambda: hyper([1, 1], [2], x * log(x)), Z, 3, '+'), (lambda: hyper([1], [2], sqrt(x)), Z, 2, '+')]


@pytest.mark.parametrize('case', range(len(AT_A_POINT)))
def test_series_at_a_point(case: int) -> None:
    make, at, terms, side = AT_A_POINT[case]
    e = make()
    start = clock()
    found = _text(lambda: _series(e, at, terms, side))
    # (polylog(2, exp(I*x)) took minutes)
    assert e != polylog(2, exp(I * x)) or clock() - start < 10 * settings.time_scale, e
    assert found == _text(lambda: e.series(x, at, terms, dir=side)), e


LEADING: Final[list[Callable[[], Expr]]] = [
    lambda: Ci(-1 - I * x), lambda: Chi(-1 - I * x), lambda: digamma(-1 / x), lambda: erf(I / x), lambda: Ei(I / x),
    lambda: Ei(-I / x), lambda: lowergamma(R(2, 3), 1 / x), lambda: uppergamma(R(2, 3), 1 / x), lambda: beta(x, 2),
    lambda: beta(1 / x, 2), lambda: lerchphi(HALF, 2, 1 / x), lambda: polylog(2, -1 / x), lambda: besselks(nu, x),
    lambda: besselis(nu, x), lambda: besselks(0, 1 - x), lambda: besselis(0, 1 - x), lambda: besselj(0, 1 / x),
    lambda: besselk(THIRD, 1 / x), lambda: whitw(THIRD, R(1, 4), 1 / x), lambda: pcfd(THIRD, 1 / x),
    lambda: hyper([THIRD], [R(5, 2)], 1 / x), lambda: hyper([THIRD], [R(5, 2)], -1 / x),
    lambda: hyper([1], [R(3, 2), 2], -1 / x), lambda: hyper([2], [R(1, 2), THIRD], -1 / x),
    lambda: meijerg([], [], [0], [], I / x)]


@pytest.mark.parametrize('case', range(len(LEADING)))
def test_leading_terms(case: int) -> None:
    e = LEADING[case]()
    assert _text(lambda: _call('series', Symbol('leading'), e, Tuple(x))) == _text(lambda: e.as_leading_term(x)), e


def test_limits_through_the_confluent_tails() -> None:
    from sympy_extras.core.limits import limit
    X = Symbol('X', positive=True)
    from sympy_extras.core import pi
    cases: list[tuple[Expr, Symbol]] = [
        (whitw(THIRD, R(1, 4), x) * exp(x / 2) * x**(-THIRD), x), (pcfd(THIRD, x) * exp(x**2 / 4) * x**(-THIRD), x),
        (sqrt(x) * hankel1(0, x) * exp(-I * x), x),
        (exp(2 * X) * (besselk(0, X - exp(-X)) - besselk(0, X)) * sqrt(2 * X / pi), X)]
    for e, v in cases:
        assert _text(lambda: _call('series', Symbol('limit'), e, v, oo, Symbol('+'))) == _text(lambda: limit(e, v, oo)), e


# ---------------------------------------------------------------------------
# 3. The numerical values (sympy/sympy#32168 and #32178)

TINY: Final[Callable[[int], Expr]] = lambda digits: R(1, 10**digits)

VALUES: Final[list[Callable[[], Expr]]] = [
    # EC4: the spherical Hankel functions off the real axis
    lambda: hn1(0, 20 * I), lambda: hn2(0, -20 * I), lambda: hn1(0, 15 * I), lambda: hn1(1, 20 * I),
    lambda: hn1(2, 1 + 30 * I),
    # EC8: the Fresnel integrals of large arguments
    lambda: fresnels(Integer(10**20)), lambda: fresnelc(Integer(10**20)), lambda: fresnels(Integer(10**10)),
    lambda: fresnels(10**20 + THIRD), lambda: fresnels(Integer(3)),
    # EC9: polygamma next to its poles and far on the left
    lambda: polygamma(1, -1 + TINY(10)), lambda: polygamma(1, -1 + TINY(20)), lambda: polygamma(1, -1 + TINY(25)),
    lambda: trigamma(-1 + TINY(25)), lambda: polygamma(1, HALF - 10**10), lambda: polygamma(1, HALF - 10**30),
    lambda: digamma(HALF - 10**30), lambda: DiGamma(HALF - 10**30), lambda: TriGamma(-1 + TINY(25)),
    lambda: polygamma(2, R(-7, 3)), lambda: polygamma(3, R(-41, 5) + I / 7), lambda: polygamma(0, -THIRD),
    lambda: polygamma(5, -HALF - 3 * I),
    # EC10: the eta function next to 1
    lambda: dirichlet_eta(1 - TINY(12)), lambda: dirichlet_eta(1 + TINY(12), THIRD),
    # EC13: the elliptic integrals next to 1 off the axis
    lambda: elliptic_e(1 + I / 10**18), lambda: elliptic_e(1 + I / 10**25), lambda: elliptic_k(1 + I / 10**18),
    lambda: elliptic_k(1 + I / 10**25),
    # EC14: the Hurwitz zeta function of a complex shift
    lambda: zeta(20, 20 * I), lambda: zeta(30, 50 * I), lambda: zeta(10, 20 * I),
    # EC15: polylog of order one at small arguments
    lambda: polylog(1, TINY(10)), lambda: polylog(1, TINY(20)), lambda: polylog(1, TINY(40)),
    lambda: polylog(1, (1 + I) / 10**30), lambda: polylog(1, Integer(2)),
    # EC20: small hypergeometric values which are not zero
    lambda: hyper([30], [2], -1000), lambda: hyper([R(4, 3)], [THIRD], -THIRD + TINY(30)),
    # EC11, EC23: the combinatorial functions
    lambda: harmonic(TINY(10)), lambda: harmonic(TINY(20)), lambda: harmonic(TINY(40)), lambda: harmonic(TINY(20), 3),
    lambda: harmonic(R(7, 2)), lambda: harmonic(Integer(10**6)), lambda: binomial(HALF, 10**20),
    lambda: binomial(10**20 + HALF, R(7, 2)), lambda: ff(THIRD, HALF), lambda: zeta(Integer(10**6)),
    lambda: digamma(Integer(10**6)),
    # the values of besselj and besseli on the negative axis
    lambda: besselj(THIRD, -2), lambda: besselj(1, R(-3, 2)), lambda: besselj(R(5, 2), -7), lambda: besseli(THIRD, -2),
    lambda: besseli(1, R(-3, 2)), lambda: besseli(R(5, 2), -7),
    # #32178 HG6: Meijer G functions with p = q outside the unit circle
    lambda: meijerg([THIRD], [HALF, R(3, 4)], [0], [R(1, 5), R(2, 7)], R(5, 2)),
    lambda: meijerg([THIRD], [], [R(1, 4)], [], 2 * exp_polar(_half_turn(1))),
    lambda: meijerg([THIRD], [], [R(1, 4)], [], 2 * exp_polar(_half_turn(-1))),
    lambda: meijerg([1, 1], [], [1], [0], 2 * exp_polar(_half_turn(2)))]


def _half_turn(turns: int) -> Expr:
    from sympy_extras.core import pi
    return I * pi * turns


def _rust_value(e: Expr, prec: int) -> Optional[tuple[Fraction, Fraction]]:
    found = rc.numeric_value(e, prec)
    return None if found is None else (Fraction(found[0]), Fraction(found[1]))


def _fraction(value: mpmath.mpf) -> Fraction:
    sign, man, exponent, _ = value._mpf_
    size = Fraction(int(man)) * Fraction(2)**int(exponent)
    return -size if sign else size


def _close(e: Expr, prec: int) -> None:
    """The Rust value at ``prec`` bits against the Python one at many more
    (both relative to the modulus). A node does not raise its precision for
    the bits which it cancels, in neither of the two: the error of the Python
    at ``prec`` bits is allowed (``harmonic(1e-20)``)."""
    got, wanted, same = _rust_value(e, prec), numeric_value(e, prec + 300), numeric_value(e, prec)
    assert got is not None and wanted is not None, (e, got, wanted)
    with working_precision(prec + 300):
        re_, im_ = _fraction(mpmath.re(wanted)), _fraction(mpmath.im(wanted))
    size = max(abs(re_), abs(im_))
    lost = Fraction(0)
    if same is not None:
        with working_precision(prec + 300):
            lost = max(abs(_fraction(mpmath.re(same)) - re_), abs(_fraction(mpmath.im(same)) - im_))
    for ours, theirs in zip(got, (re_, im_)):
        assert abs(ours - theirs) <= size / 2**(prec - 14) + 2 * lost, (e, prec, float(ours), float(theirs))


@pytest.mark.parametrize('case', range(len(VALUES)))
def test_numerical_values(case: int) -> None:
    e = VALUES[case]()
    for digits in (15, 30):
        found, wanted = _call('evalf', e, Integer(digits), Tuple()), e.evalf(digits)
        assert isinstance(found, Expr)
        u, v = numeric_value(found, 400), numeric_value(wanted, 400)
        assert u is not None and v is not None, (e, found, wanted)
        with working_precision(400):
            assert abs(u - v) <= abs(v) * mpmath.mpf(10)**(2 - digits), (e, digits, found, wanted)
    if e.has(Factorial):
        # gamma(10**20 + 3/2)/factorial(10**20 - 3): the two are beyond the exponents of the Rust numbers, a node
        # of the product has no value there
        assert _rust_value(e, 80) is None
        return
    _close(e, 80)


def test_values_which_are_zero() -> None:
    # EC20, and HG6: no pole in the loop
    for h in (hyper([-HALF, R(3, 2)], [HALF], HALF), hyper([R(3, 2)], [HALF], -HALF), hyper([R(4, 3)], [THIRD], -THIRD),
              meijerg([], [-R(4, 3), -THIRD], [HALF], [R(2, 3)], R(5, 2)),
              meijerg([], [-R(6, 5), R(7, 5), -R(13, 7)], [-R(5, 3)], [R(3, 2), R(6, 7)], R(5, 2))):
        # (a Float 0.0, which is not the integer 0)
        assert _call('evalf', h, Integer(15), Tuple()) == h.evalf(15) == Float(0), h


def test_erfc_of_a_huge_argument() -> None:
    # EC21: the facts and no exception. The Rust numbers have exponents of a machine word, so that the value of
    # erfc(10**155), whose binary exponent is -10**310, does not exist there: the node stays
    e = erfc(Integer(10**400))
    assert rc.facts(e)['positive'] is True and rc.facts(erfc(r))['positive'] is True
    for big in (e, erfc(Integer(10**155))):
        assert _call('evalf', big, Integer(15), Tuple()) == big
    assert _rust_value(erfc(-Integer(10**400)), 60) is None  # 2 - erfc(10**400)


def test_values_of_floats() -> None:
    # EC7, EC10, EC19, EC22 and the values of the Bessel functions next to their zeros
    def same(name: str, python: Callable[[Expr], Expr], z: Expr) -> None:
        found, wanted = _call('with_floats', Symbol(name), z), python(z)
        assert type(found) is type(wanted), (name, z, found, wanted)
        assert _text(lambda: found) == _text(lambda: wanted), (name, z)
    for z in (Float(1e16), Float(1e18), Float(2.0**53 + 2), Float(1e15), Float(5.0), Float(-1e16), Float(-1.0)):
        same('gamma', gamma, z)
    assert _call('with_floats', Symbol('gamma'), Float(-1.0)) == zoo
    for z in (Float(2.0), Float(3.0)):
        same('bernoulli', bernoulli, z)
        same('genocchi', genocchi, z)
    for s in (Float('1.0000001'), Float(1.0)):
        same('dirichlet_eta', dirichlet_eta, s)
        _close(dirichlet_eta(s), 53)
    for near in (besselj(0, Float(2.40482555769577)), BesselJ(Z, Float(2.40482555769577)),
                 BesselY(Z, Float(0.893576966279167)), airyai(Float(-2.33810741045977)), harmonic(Float(1e-20))):
        if near.is_Number:
            continue   # (evaluated by the Python already)
        _close(near, 53)


# ---------------------------------------------------------------------------
# 4. The exact values

EXACT: Final[list[tuple[str, Callable[..., Expr], tuple[ExprLike, ...]]]] = [
    # EC16: the factorial powers at the poles
    ('rf', rf, (THIRD, R(-7, 3))), ('rf', rf, (R(-7, 3), THIRD)), ('rf', rf, (-2, THIRD)), ('rf', rf, (0, HALF)),
    ('ff', ff, (THIRD, R(7, 3))), ('ff', ff, (-2, HALF)), ('ff', ff, (-1, HALF)), ('rf', rf, (THIRD, HALF)),
    ('ff', ff, (THIRD, HALF)), ('rf', rf, (-5, R(7, 2))), ('rf', rf, (THIRD, k)), ('ff', ff, (n, HALF)),
    # EC23: the limits
    ('bernoulli', bernoulli, (10**20,)), ('bernoulli', bernoulli, (EXACT_BERNOULLI_LIMIT + 2,)),
    ('bernoulli', bernoulli, (1000,)), ('bernoulli', bernoulli, (1,)), ('genocchi', genocchi, (10**20,)),
    ('harmonic', harmonic, (10**20,)), ('harmonic', harmonic, (EXACT_TERMS_LIMIT + 1,)),
    ('harmonic', harmonic, (1000, 3)), ('harmonic', harmonic, (10,)), ('harmonic', harmonic, (4, 2)),
    ('harmonic', harmonic, (0,)), ('factorial', factorial, (EXACT_FACTORIAL_LIMIT + 1,)),
    ('binomial', binomial, (10**20, 10**19)), ('binomial', binomial, (HALF, 10**20)),
    ('binomial', binomial, (10**20 + HALF, R(7, 2))), ('rf', rf, (HALF, 10**20)), ('ff', ff, (THIRD, 10**30)),
    ('rf', rf, (x, 10**20)), ('rf', rf, (x, 4)), ('ff', ff, (x, -3)),
    ('gamma', gamma, (10**20 + HALF,)), ('gamma', gamma, (R(7, 2),)), ('gamma', gamma, (R(-7, 2),)),
    ('digamma', digamma, (HALF - 10**30,)), ('digamma', digamma, (HALF - 50,)), ('digamma', digamma, (R(61, 3),)),
    ('zeta', zeta, (10**6,)), ('zeta', zeta, (4,)), ('zeta', zeta, (-10**6 - 1,)), ('zeta', zeta, (3, 10**6)),
    # the sign of the argument of the Bessel functions
    ('besselj', besselj, (1, 1 - x)), ('besselj', besselj, (2, 1 - x)), ('besseli', besseli, (1, 1 - x)),
    ('besselj', besselj, (THIRD, 1 - x)), ('besseli', besseli, (THIRD, 1 - x)), ('besselj', besselj, (n, -x)),
    ('besseli', besseli, (n, -x)), ('besselj', besselj, (THIRD, -p)), ('besselj', besselj, (a, -x)),
    ('besselj', besselj, (HALF, -I * x)), ('besseli', besseli, (3, -I * oo))]


@pytest.mark.parametrize('case', range(len(EXACT)))
def test_exact_values(case: int) -> None:
    name, python, arguments = EXACT[case]
    args = [to_expr(u) for u in arguments]
    assert _text(lambda: _call(name, *args)) == _text(lambda: python(*args)), (name, args)


def test_large_exact_values_at_the_limits() -> None:
    # (their digits are beyond those Python converts to text)
    limits: list[tuple[str, Callable[..., Expr], list[ExprLike]]] = [
        ('bernoulli', bernoulli, [EXACT_BERNOULLI_LIMIT]), ('harmonic', harmonic, [EXACT_TERMS_LIMIT]),
        ('rf', rf, [HALF, EXACT_PRODUCT_LIMIT]), ('binomial', binomial, [10**20, EXACT_PRODUCT_LIMIT])]
    start = clock()
    for name, python, numbers in limits:
        args = [to_expr(u) for u in numbers]
        found = _call(name, *args)
        assert isinstance(found, Rational) and found == python(*args), name
    assert clock() - start < 120 * settings.time_scale
    nodes: list[tuple[str, type[Basic], list[ExprLike]]] = [
        ('bernoulli', Bernoulli, [10**20]), ('harmonic', Harmonic, [10**20]), ('factorial', Factorial, [10**20]),
        ('binomial', Binomial, [10**20, 10**19]), ('rf', RisingFactorial, [HALF, 10**20]),
        ('ff', FallingFactorial, [THIRD, 10**30])]
    for name, node, numbers in nodes:
        assert isinstance(_call(name, *[to_expr(u) for u in numbers]), node), name
    far = _call('digamma', HALF - 10**30)
    assert isinstance(far, PolyGamma) and far.args[1] == HALF - 10**30


def test_bessel_sign_without_0_over_0() -> None:
    for name, order in (('besselj', Integer(1)), ('besselj', Integer(2)), ('besseli', Integer(1)), ('besselj', THIRD),
                        ('besseli', THIRD)):
        found = _call(name, order, 1 - x)
        assert _call('series', Symbol('subs'), found, x, Integer(1)) == 0, (name, order)
    assert isinstance(_call('besseli', THIRD, 1 - x), BesselI)


def test_facts() -> None:
    # erfc of a real argument is positive; erf2 of arguments beyond every exponent returns
    for z in (r, Integer(10**400), 1 + r, x):
        e = erfc(z)
        for name in ('positive', 'negative', 'zero'):
            assert rc.facts(e).get(name) == e._ask(name), (e, name)
    rc.numeric_value(erf2(Integer(10**155), Integer(10**156)), 60)


# ---------------------------------------------------------------------------
# 5. The rewrites of Piecewise (sympy/sympy#32181 PC7, PC11)

def test_rewrites_of_piecewise() -> None:
    f = Function('f')
    c = f(Z)
    cases: list[tuple[Basic, str]] = [
        (piecewise((1 / x, ne(x, 0)), (0, True)), 'KroneckerDelta'), (piecewise((x, eq(x, 2)), (3, True)), 'KroneckerDelta'),
        (piecewise((exp(x), ne(x, 1)), (sqrt(x), True)), 'KroneckerDelta'),
        (piecewise((log(x), ne(x, 1)), (0, True)), 'KroneckerDelta'), (piecewise((a, eq(c, 1)), (b, True)), 'ITE'),
        (piecewise((a, eq(c, 1)), (b, ne(c, 2))), 'ITE'), (piecewise((a, ne(x, I)), (b, True)), 'ITE')]
    for e, target in cases:
        assert _text(lambda: _call('rewrite', e, Symbol(target), Integer(1))) == \
            _text(lambda: Basic.rewrite(e, target)), (e, target)
