"""Series, asymptotic expansions and leading terms of the gamma, error,
exponential-integral, zeta and beta families (series round, task AS1).

Every expansion is checked numerically against mpmath, never through the
code under test: the series with each of its order terms ``O(g)`` replaced
by 0 is compared with the function at two points approaching the
expansion point, and the difference, divided by the sum of the moduli of
the ``g``, must stay bounded (a wrong constant, a wrong side of a cut or a
wrong coefficient makes it grow like a power of the distance)."""
from __future__ import annotations

from typing import Callable

import mpmath
import pytest

from sympy_extras._timeout import clock
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.order import Order
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import (
    Chi, Ci, Ei, Shi, beta, digamma, erf, erfc, erfi, exp, expint, gamma, lerchphi, li, loggamma, lowergamma,
    log, polygamma, polylog, uppergamma, zeta)
from sympy_extras.settings import settings

x = Symbol('x')
a = Symbol('a')
A_VALUE = Rational(37, 100)
HALF = Rational(1, 2)
THIRD = Rational(1, 3)

Reference = Callable[[mpmath.mpf], mpmath.mpc]


def _marked(e: Basic, marks: list[tuple[Dummy, Expr]]) -> Basic:
    """``e`` with every occurrence of an order term replaced by its own
    marker symbol, the expressions of the order terms in ``marks``."""
    if isinstance(e, Order):
        d = Dummy('d')
        marks.append((d, e.expr))
        return d
    if not e.args:
        return e
    return e._evaluated(tuple(_marked(arg, marks) for arg in e.args))


def _value(e: Expr, t: Expr) -> mpmath.mpc:
    found = numeric_value(e.subs({x: t, a: A_VALUE}), 200)
    assert found is not None, e
    return mpmath.mpc(found)


def _real(t: Expr) -> mpmath.mpf:
    assert isinstance(t, Rational)
    return mpmath.mpf(t.p) / t.q


def _ratios(series: Expr, reference: Reference, points: list[Expr]) -> list[mpmath.mpf]:
    marks: list[tuple[Dummy, Expr]] = []
    marked = _marked(series, marks)
    assert isinstance(marked, Expr) and marks, series
    zero: dict[Basic, Basic] = {d: Integer(0) for d, _ in marks}
    without = marked.subs(zero)
    scales = [diff(marked, d).subs(zero) * g for d, g in marks]
    found = []
    for t in points:
        error = abs(reference(_real(t)) - _value(without, t))
        found.append(error / sum(abs(_value(scale, t)) for scale in scales))
    return found


def _check(series: Expr, reference: Reference, points: list[Expr]) -> None:
    """The error of ``series`` at the points, divided by its order terms,
    bounded: not growing between the points and below a generous constant."""
    near, far = _ratios(series, reference, points)
    assert far <= 4 * near + mpmath.mpf(10)**-40 and far < 1000, (series, near, far)


# (mpmath at its default precision, 53 bits: the order terms stay well above its rounding errors)
AT_INFINITY = [Integer(2)**6, Integer(2)**10]
AT_ZERO = [Integer(2)**-8, Integer(2)**-12]
ON_THE_LOG_SCALE = [Integer(10)**20, Integer(10)**80]


# asymptotic expansions at infinity in the directions which had none (PoleError or the function itself before)
EXPANSIONS: list[tuple[str, Callable[[], Expr], Reference, list[Expr]]] = [
    ('gamma(I*x)', lambda: gamma(I*x), lambda t: mpmath.gamma(1j*t), AT_INFINITY),
    # on the negative axis Stirling's series and the reflection formula, 1/sin(pi*z) kept whole
    ('gamma(-x + I)', lambda: gamma(-x + I), lambda t: mpmath.gamma(-t + 1j), AT_INFINITY),
    # beside the negative axis: Stirling's series and the oscillating -log(1 - exp(2*pi*I*z))
    ('loggamma(-x + I)', lambda: loggamma(-x + I), lambda t: mpmath.loggamma(-t + 1j),
     [Integer(2)**6 + HALF, Integer(2)**10 + HALF]),
    ('loggamma(-x - 2*I)', lambda: loggamma(-x - 2*I), lambda t: mpmath.loggamma(-t - 2j),
     [Integer(2)**6 + HALF, Integer(2)**10 + HALF]),
    ('digamma(-x)', lambda: polygamma(0, -x), lambda t: mpmath.digamma(-t),
     [Integer(2)**5 + THIRD, Integer(2)**8 + THIRD]),
    ('uppergamma(a, x)', lambda: uppergamma(a, x), lambda t: mpmath.gammainc(mpmath.mpf(37)/100, t), AT_INFINITY),
    ('uppergamma(1/3, I*x)', lambda: uppergamma(THIRD, I*x), lambda t: mpmath.gammainc(mpmath.mpf(1)/3, 1j*t),
     AT_INFINITY),
    ('uppergamma(a, -x)', lambda: uppergamma(a, -x),
     lambda t: mpmath.gammainc(mpmath.mpf(37)/100, mpmath.mpc(-t, 0)), AT_INFINITY),
    # (less gamma(1/3), which leaves the exponentially small part: mpmath at 53 bits would only see the constant)
    ('lowergamma(1/3, x)', lambda: lowergamma(THIRD, x) - gamma(THIRD),
     lambda t: -mpmath.gammainc(mpmath.mpf(1)/3, t), AT_INFINITY),
    ('uppergamma(x, 1)', lambda: uppergamma(x, 1), lambda t: mpmath.gammainc(t, 1), AT_INFINITY),
    # between the Stokes lines of erfc, and on its anti-Stokes line
    ('erfc((1 + I)*x/2)', lambda: erfc((1 + I)*x/2), lambda t: mpmath.erfc((1 + 1j)*t/2), AT_INFINITY),
    ('erf(I*x)', lambda: erf(I*x), lambda t: mpmath.erf(1j*t), AT_INFINITY),
    # the order going to oo (Watson's lemma, Touchard polynomials)
    ('expint(x, 1)', lambda: expint(x, 1), lambda t: mpmath.expint(t, 1), AT_INFINITY),
    ('expint(x, 3)', lambda: expint(x, 3), lambda t: mpmath.expint(t, 3), AT_INFINITY),
    ('Ei(I*x)', lambda: Ei(I*x), lambda t: mpmath.ei(1j*t), AT_INFINITY),
    # beside the negative axis Ei tends to +-I*pi (the constant was missing: wrong)
    ('Ei(-x + I)', lambda: Ei(-x + I), lambda t: mpmath.ei(-t + 1j), AT_INFINITY),
    ('Ei(-x - I)', lambda: Ei(-x - I), lambda t: mpmath.ei(-t - 1j), AT_INFINITY),
    ('expint(1, I*x)', lambda: expint(1, I*x), lambda t: mpmath.expint(1, 1j*t), AT_INFINITY),
    # on the cut, the value from above
    ('expint(1, -x)', lambda: expint(1, -x), lambda t: mpmath.expint(1, mpmath.mpc(-t, 0)), AT_INFINITY),
    ('expint(2, -x)', lambda: expint(2, -x), lambda t: mpmath.expint(2, mpmath.mpc(-t, 0)), AT_INFINITY),
    ('li(x)', lambda: li(x), lambda t: mpmath.li(t), ON_THE_LOG_SCALE),
    ('Shi(x)', lambda: Shi(x), lambda t: mpmath.shi(t), AT_INFINITY),
    ('Chi(x)', lambda: Chi(x), lambda t: mpmath.chi(t), AT_INFINITY),
    ('Ci(I*x)', lambda: Ci(I*x), lambda t: mpmath.ci(1j*t), AT_INFINITY),
    ('zeta(a + 2, x)', lambda: zeta(a + 2, x), lambda t: mpmath.zeta(mpmath.mpf(237)/100, t),
     [Integer(2)**4, Integer(2)**6]),
    ('zeta(x)', lambda: zeta(x), lambda t: mpmath.zeta(t), AT_INFINITY),
    ('polylog(2, -x)', lambda: polylog(2, -x), lambda t: mpmath.polylog(2, -t), AT_INFINITY),
    ('polylog(3, -x)', lambda: polylog(3, -x), lambda t: mpmath.polylog(3, -t), AT_INFINITY),
    # on the cut, the value from below (that of mpmath)
    ('polylog(2, x)', lambda: polylog(2, x), lambda t: mpmath.polylog(2, t), AT_INFINITY),
    ('lerchphi(1/2, 2, x)', lambda: lerchphi(HALF, 2, x), lambda t: mpmath.lerchphi(0.5, 2, t), AT_INFINITY),
]


@pytest.mark.parametrize('name,make,reference,points', EXPANSIONS, ids=[case[0] for case in EXPANSIONS])
def test_expansions_at_infinity(name: str, make: Callable[[], Expr], reference: Reference,
                                points: list[Expr]) -> None:
    series = make().series(x, oo, 4)
    assert series.has(Order), (name, series)
    _check(series, reference, points)


def test_gamma_of_an_infinite_argument_at_zero() -> None:
    # the expansion at infinity, by x -> 1/x (was PoleError)
    _check(gamma(1/x).series(x, 0, 3), lambda t: mpmath.gamma(1/t), AT_ZERO)


def test_erfi_has_no_constant_on_the_real_axis() -> None:
    # erfi is real on the real axis: the constant -I of SymPy's expansion at oo (and I at -oo) is the half of
    # a Stokes jump, which the exponentially improved expansion does not have (DLMF 7.12.1, 7.2.3)
    for sign in (1, -1):
        series = erfi(sign*x).series(x, oo, 4)
        assert not series.removeO().has(I), series
        _check(series, lambda t: mpmath.erfi(sign*t), AT_INFINITY)


# the beta function at the poles of gamma (was PoleError)
POLES: list[tuple[str, Callable[[], Expr], Reference, Expr]] = [
    ('beta(x, x)', lambda: beta(x, x), lambda t: mpmath.beta(t, t),
     2/x - pi**2*x/3 + 4*zeta(3)*x**2),
    ('beta(x, 1/2)', lambda: beta(x, HALF), lambda t: mpmath.beta(t, 0.5), Integer(0)),
    ('beta(x, 2)', lambda: beta(x, 2), lambda t: mpmath.beta(t, 2), 1/x - 1 + x - x**2),
    ('beta(x + 1, -x)', lambda: beta(x + 1, -x), lambda t: mpmath.beta(t + 1, -t), Integer(0)),
]


@pytest.mark.parametrize('name,make,reference,expected', POLES, ids=[case[0] for case in POLES])
def test_beta_at_poles(name: str, make: Callable[[], Expr], reference: Reference, expected: Expr) -> None:
    series = make().series(x, 0, 3)
    _check(series, reference, AT_ZERO)
    if expected != 0:
        assert series.removeO() == expected


# the Taylor series next to a branch cut, from the side whose value the function does not take on it: they
# started from the value on the cut (polylog(2, 2 + I*x) had the constant polylog(2, 2), the value from below)
BESIDE_CUTS: list[tuple[str, Callable[[], Expr], Reference]] = [
    ('polylog(2, 2 + I*x)', lambda: polylog(2, 2 + I*x), lambda t: mpmath.polylog(2, 2 + 1j*t)),
    ('polylog(3, 3 + I*x)', lambda: polylog(3, 3 + I*x), lambda t: mpmath.polylog(3, 3 + 1j*t)),
    ('loggamma(-1/2 - I*x)', lambda: loggamma(-HALF - I*x), lambda t: mpmath.loggamma(-0.5 - 1j*t)),
    ('uppergamma(1/3, -1 - I*x)', lambda: uppergamma(THIRD, -1 - I*x),
     lambda t: mpmath.gammainc(mpmath.mpf(1)/3, -1 - 1j*t)),
    ('expint(1, -1 - I*x)', lambda: expint(1, -1 - I*x), lambda t: mpmath.expint(1, -1 - 1j*t)),
    ('Ei(-1 + I*x)', lambda: Ei(-1 + I*x), lambda t: mpmath.ei(-1 + 1j*t)),
    ('Ei(-1 - I*x)', lambda: Ei(-1 - I*x), lambda t: mpmath.ei(-1 - 1j*t)),
    ('Ci(-1 - I*x)', lambda: Ci(-1 - I*x), lambda t: mpmath.ci(-1 - 1j*t)),
    ('Chi(-1 - I*x)', lambda: Chi(-1 - I*x), lambda t: mpmath.chi(-1 - 1j*t)),
    ('li(1/2 - I*x)', lambda: li(HALF - I*x), lambda t: mpmath.li(0.5 - 1j*t)),
    ('lerchphi(2 + I*x, 2, 1/2)', lambda: lerchphi(2 + I*x, 2, HALF),
     lambda t: mpmath.lerchphi(2 + 1j*t, 2, 0.5)),
]


@pytest.mark.parametrize('name,make,reference', BESIDE_CUTS, ids=[case[0] for case in BESIDE_CUTS])
def test_series_beside_a_cut(name: str, make: Callable[[], Expr], reference: Reference) -> None:
    _check(make().series(x, 0, 2), reference, AT_ZERO)


def test_polylog_at_one_along_the_unit_circle() -> None:
    # polylog(s, exp(e)) is expanded in mu = e itself, not in log(exp(e)) expanded as the logarithm of the series
    # of the exponential: polylog(2, exp(I*x)).series(x, 0, 3) took minutes
    start = clock()
    found = polylog(2, exp(I*x)).series(x, 0, 3)
    assert clock() - start < 10*settings.time_scale
    assert found == pi**2/6 + x*(-I*log(x) - pi/2 + I) + x**2/4 + Order(x**3, x)
    _check(found, lambda t: mpmath.polylog(2, mpmath.exp(1j*t)), AT_ZERO)
    # (nearer to 1 the rounding of exp(1j*t) to 53 bits, times the growth of the derivative, t**(-3/2), would
    # exceed the order term)
    _check(polylog(HALF, exp(I*x)).series(x, 0, 3), lambda t: mpmath.polylog(0.5, mpmath.exp(1j*t)),
           [Integer(2)**-5, Integer(2)**-9])


def _close(e: Expr, value: mpmath.mpc) -> bool:
    found = numeric_value(e, 120)
    return found is not None and abs(mpmath.mpc(found) - value) < mpmath.mpf(10)**-20 * (1 + abs(value))


def test_leading_terms_beside_a_cut() -> None:
    # Ci(-1 - I*x) and Chi(-1 - I*x) had Ci(-1) and Chi(-1), the values from above
    assert _close(Ci(-1 - I*x).as_leading_term(x), mpmath.ci(1) - 1j*mpmath.pi)
    assert _close(Chi(-1 - I*x).as_leading_term(x), mpmath.chi(1) - 1j*mpmath.pi)


def test_digamma_has_no_leading_term_on_the_negative_axis() -> None:
    # digamma(-y) = digamma(1 + y) + pi*cot(pi*y) has poles at the integers: -log(x) was given
    with pytest.raises(PoleError):
        digamma(-1/x).as_leading_term(x)


def test_leading_terms_at_infinity() -> None:
    # erf(I/x) had oo*I; Ei(I/x) and the incomplete gammas had the function itself; beta NotImplementedError at
    # a pole, the function itself at infinity; polylog NotImplementedError where its argument is infinite
    t = Integer(1) / 20
    leading = erf(I/x).as_leading_term(x)
    assert abs(_value(leading, t) / mpmath.erf(20j) - 1) < 0.01
    assert Ei(I/x).as_leading_term(x) == I*pi
    assert Ei(-I/x).as_leading_term(x) == -I*pi
    assert lowergamma(Rational(2, 3), 1/x).as_leading_term(x) == gamma(Rational(2, 3))
    leading = uppergamma(Rational(2, 3), 1/x).as_leading_term(x)
    assert abs(_value(leading, t) / mpmath.gammainc(mpmath.mpf(2)/3, 20) - 1) < 0.1
    assert beta(x, 2).as_leading_term(x) == 1/x
    assert beta(1/x, 2).as_leading_term(x) == x**2
    assert lerchphi(HALF, 2, 1/x).as_leading_term(x) == 2*x**2
    assert polylog(2, -1/x).as_leading_term(x).has(x)
    leading = polylog(2, -1/x).as_leading_term(x)
    for t in (Integer(10)**-30, Integer(10)**-60):
        assert abs(_value(leading, t) / mpmath.polylog(2, -1/_real(t)) - 1) < 0.1


def test_li_at_zero_is_kept() -> None:
    # the standing decision of the round: li(z) at 0 stays unexpanded
    assert li(x).series(x) == li(x)
