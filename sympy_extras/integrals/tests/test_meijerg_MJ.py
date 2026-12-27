"""Tests of the integrals through Fox H-functions (task MJ of the Meijer G
work): products of G-functions of incommensurable exponents over
``(0, oo)``, the Mellin transforms of H-functions, Wright and
Mittag-Leffler integrands, and the inverse Laplace transforms of
functions of irrational powers. Every value is checked against mpmath's
quadrature (or its numerical inverse Laplace transform)."""
from __future__ import annotations

import subprocess
import sys
from typing import Callable

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import true
from sympy_extras.functions import besselj, exp
from sympy_extras.functions.special.foxh import FoxH, MittagLeffler, WrightPhi, mittag_leffler, wright_phi
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.integrals.foxh import ScaledH, foxh_integrate, integrate_product, mellin_transform_foxh
from sympy_extras.integrals.meijerint import meijerint_inversion

x = Symbol('x', positive=True)


def _value(e: Expr, prec: int = 60) -> mpmath.mpc:
    v = numeric_value(e, prec)
    assert v is not None, e
    return v


def _close(a: mpmath.mpc, b: mpmath.mpf, tol: float = 1e-12) -> bool:
    return bool(abs(a - b) <= tol * max(1, abs(b)))


def _quad(f: Callable[[mpmath.mpf], mpmath.mpf], end: int = 60, pieces: int = 4) -> mpmath.mpf:
    """The integral over (0, oo) by mpmath, split at every ``1/pieces``
    up to ``end`` (oscillating integrands)."""
    with mpmath.workdps(25):
        points = [mpmath.mpf(k) / pieces for k in range(end * pieces + 1)] + [mpmath.inf]
        return mpmath.quad(f, points)


def test_bessel_of_an_irrational_power() -> None:
    # was None (meijerint: the exponents 1 and 2*sqrt(2) are incommensurable)
    found = foxh_integrate(exp(-x) * besselj(0, x**sqrt(2)), x)
    assert found is not None
    value, cond = found
    assert cond == true and value.has(FoxH)
    # mpmath.quad(lambda t: exp(-t)*besselj(0, t**sqrt(2)), [0, 1/8, ..., 50, inf]) at 30 digits
    assert _close(_value(value), mpmath.mpf('0.675148978650375736990123971233'))


def test_exponential_of_a_sum_of_powers() -> None:
    # was None
    found = foxh_integrate(exp(-x**sqrt(2) - x), x)
    assert found is not None and found[1] == true
    root = mpmath.sqrt(2)
    assert _close(_value(found[0]), _quad(lambda t: mpmath.exp(-t - t**root), 40, 1))
    # three exponents: x**(1/2), x**sqrt(3), with a power of x
    found = foxh_integrate(x**Rational(1, 3) * exp(-2 * x**sqrt(3)) * exp(-sqrt(x)), x)
    assert found is not None and found[1] == true
    r3 = mpmath.sqrt(3)
    reference = _quad(lambda t: t**(mpmath.mpf(1) / 3) * mpmath.exp(-2 * t**r3 - mpmath.sqrt(t)), 20, 2)
    assert _close(_value(found[0]), reference)


def test_commensurable_exponents_expand() -> None:
    assert foxh_integrate(exp(-x) * besselj(0, x), x) == (sqrt(2) / 2, true)
    found = foxh_integrate(exp(-x**2 - x), x)
    assert found is not None and not found[0].has(FoxH)
    assert _close(_value(found[0]), _quad(lambda t: mpmath.exp(-t**2 - t), 10, 1))


def test_parameters() -> None:
    a = Symbol('a', positive=True)
    found = foxh_integrate(exp(-a * x) * exp(-x**sqrt(2)), x)
    assert found is not None and found[1] == true
    root = mpmath.sqrt(2)
    for av in [Rational(1, 2), Integer(3)]:
        reference = _quad(lambda t: mpmath.exp(-float(av) * t - t**root), 40, 1)
        assert _close(_value(found[0].subs(a, av)), reference)
    nu = Symbol('nu', positive=True)
    found = foxh_integrate(exp(-x) * besselj(nu, x**sqrt(2)), x)
    assert found is not None
    value, cond = found
    # mpmath.quad(lambda t: exp(-t)*besselj(nu, t**sqrt(2)), [0, 1/8, ..., 44, inf]) at 30 digits
    references = {Rational(1, 2): '0.3656724681926773198595', Integer(1): '0.2286446080007316787254',
                  Rational(5, 2): '0.07769633540362530592468'}
    for nv, reference in references.items():
        assert cond.subs(nu, nv) == true
        assert _close(_value(value.subs(nu, nv)), mpmath.mpf(reference))


def test_divergent_integrals_are_refused() -> None:
    # |besselj(0, x**sqrt(2))| ~ x**(-sqrt(2)/2): x**3 times it diverges
    assert foxh_integrate(x**3 * besselj(0, x**sqrt(2)), x) is None
    # x**(-2)*exp(-x**sqrt(2)) diverges at 0
    assert foxh_integrate(exp(-x**sqrt(2)) / x**2, x) is None
    # exp(-x)*exp(x**sqrt(2)) diverges at infinity
    assert foxh_integrate(exp(-x) * exp(x**sqrt(2)), x) is None


def test_wright_and_mittag_leffler_integrands() -> None:
    # E_{1/2}(-x) = exp(x**2)*erfc(x)
    found = foxh_integrate(exp(-x) * MittagLeffler(Rational(1, 2), 1, -x), x)
    assert found is not None and found[1] == true
    reference = _quad(lambda t: mpmath.exp(-t) * mpmath.exp(t**2) * mpmath.erfc(t), 40, 1)
    assert _close(_value(found[0]), reference)
    assert _close(reference, mpmath.mpf('0.543630775827935325472'))
    # an irrational parameter: an H-function of incommensurable scales
    found = foxh_integrate(exp(-x) * mittag_leffler(sqrt(2), -x), x)
    assert found is not None and found[1] == true and found[0].has(FoxH)

    # mpmath.quad of exp(-t) times the series of E(sqrt(2), -t) (150 terms at 45 digits: its largest term
    # is below 1e7 up to t = 40) over [0, 1, ..., 40, inf] at 30 digits
    assert _close(_value(found[0]), mpmath.mpf('0.4888434011254420284164'))
    # a Wright function times a power (rho = 1/sqrt(2): a* = 1 - rho > 0)
    found = foxh_integrate(x * exp(-x) * wright_phi(sqrt(2) / 2, 1, -x), x)
    assert found is not None and found[1] == true
    # mpmath.quad of t*exp(-t) times the series of the Wright function (170 terms at 45 digits) over
    # [0, 1, ..., 44, inf] at 30 digits
    assert _close(_value(found[0]), mpmath.mpf('0.09687384611769924098531'))


def test_mellin_transform() -> None:
    s = Symbol('s')
    found = mellin_transform_foxh(wright_phi(Rational(1, 2), 1, -x), x, s)
    assert found is not None
    value, cond = found
    assert value == gamma(s) / gamma(1 - s / 2)
    # exponentially small at infinity (n = 0, a* = 1/2): no upper bound of the strip
    assert cond.subs(s, Rational(5, 2)) == true and cond.subs(s, Integer(40)) == true
    assert cond.subs(s, Rational(-1, 2)) != true
    # the M-Wright function phi(-1/2, 1/2; -x) = exp(-x**2/4)/sqrt(pi): its Mellin transform is
    # 2**(s - 1)*gamma(s/2)/sqrt(pi), checked by quadrature at s = 1/2, 5/2, 7
    found = mellin_transform_foxh(wright_phi(Rational(-1, 2), Rational(1, 2), -x), x, s)
    assert found is not None
    value, cond = found
    for sv in [Rational(1, 2), Rational(5, 2), Integer(7)]:
        assert cond.subs(s, sv) == true
        sf = mpmath.mpf(float(sv))
        reference = _quad(lambda t: t**(sf - 1) * mpmath.exp(-t**2 / 4) / mpmath.sqrt(mpmath.pi), 30, 1)
        assert _close(_value(value.subs(s, sv)), reference)


def test_integrate_product_directly() -> None:
    e = ScaledH([], [], [(Integer(0), Integer(1))], [], Integer(1), Integer(1))
    f = ScaledH([], [], [(Integer(0), Integer(1))], [], Integer(1), sqrt(2))
    found = integrate_product(1, e, f)
    assert found is not None and found[1] == true
    root = mpmath.sqrt(2)
    assert _close(_value(found[0]), _quad(lambda t: mpmath.exp(-t - t**root), 40, 1))
    # a negative exponent: exp(-1/x)*exp(-x**sqrt(2))
    g = ScaledH([], [], [(Integer(0), Integer(1))], [], Integer(1), Integer(-1))
    found = integrate_product(1, g, f)
    assert found is not None and found[1] == true
    assert _close(_value(found[0]), _quad(lambda t: mpmath.exp(-1 / t - t**root), 40, 1))


def _inverse_laplace(f: Callable[[mpmath.mpf], mpmath.mpf], t: float) -> mpmath.mpf:
    with mpmath.workdps(25):
        return mpmath.invertlaplace(f, t, method='talbot')


def test_inverse_laplace_irrational_powers() -> None:
    s = Symbol('s')
    t = Symbol('t', positive=True)
    c = 1 / sqrt(2)
    cf = 1 / mpmath.sqrt(2)
    # was None: the density of the stable law of index 1/sqrt(2), a Wright function
    found = meijerint_inversion(exp(-s**c), s, t)
    assert found is not None and found[1] == true and found[0].has(WrightPhi)
    for tv in [Rational(1, 2), Integer(1), Integer(3)]:
        reference = _inverse_laplace(lambda u: mpmath.exp(-u**cf), float(tv))
        assert _close(_value(found[0].subs(t, tv)), reference, 1e-12)
    # 1/(s**a + 1) is t**(a - 1)*E_{a,a}(-t**a)
    found = meijerint_inversion(1 / (s**sqrt(2) + 1), s, t)
    assert found is not None and found[1] == true and found[0].has(MittagLeffler)
    for tv in [Rational(1, 2), Integer(1), Integer(3)]:
        expected = t**(sqrt(2) - 1) * mittag_leffler(sqrt(2), sqrt(2), -t**sqrt(2))
        reference = _inverse_laplace(lambda u: 1 / (u**mpmath.sqrt(2) + 1), float(tv))
        assert _close(_value(found[0].subs(t, tv)), reference, 1e-12)
        assert _close(_value(expected.subs(t, tv)), reference, 1e-12)
    # an H-function which is no Wright function
    found = meijerint_inversion(exp(-sqrt(2) * s**(sqrt(3) / 3)) / s, s, t)
    assert found is not None and found[1] == true
    r3 = mpmath.sqrt(3)
    for tv in [Rational(1, 2), Integer(3)]:
        reference = _inverse_laplace(lambda u: mpmath.exp(-mpmath.sqrt(2) * u**(r3 / 3)) / u, float(tv))
        assert _close(_value(found[0].subs(t, tv)), reference, 1e-12)


_NATIVE = r'''
import sys
from sympy_extras.core import Symbol, sqrt
from sympy_extras.functions import exp, besselj
from sympy_extras.functions.special.foxh import mittag_leffler, wright_phi
from sympy_extras.integrals.foxh import foxh_integrate
from sympy_extras.integrals.meijerint import meijerint_inversion
x, s, t = Symbol('x', positive=True), Symbol('s'), Symbol('t', positive=True)
found = foxh_integrate(exp(-x)*besselj(0, x**sqrt(2)), x)
assert found is not None and str(found[0].evalf(15)) == '0.675148978650376', found
assert str(mittag_leffler(sqrt(2), -x).subs(x, 3).evalf(15)) == '-0.139659750196647'
assert str(meijerint_inversion(exp(-s**(1/sqrt(2))), s, t)[0]) == 'wright_phi(-sqrt(2)/2, 0, -1/t**(sqrt(2)/2))/t'
print('SYMPY' if 'sympy' in sys.modules else 'FREE')
'''


def test_native_foxh_does_not_load_sympy() -> None:
    """The H-functions, their values, the integrals through them and the
    inverse Laplace transforms of irrational powers are native."""
    out = subprocess.run([sys.executable, '-c', _NATIVE], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == 'FREE', out.stdout
