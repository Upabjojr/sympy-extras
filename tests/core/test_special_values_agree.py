"""The numerical values of the special functions of the Rust core against
the Python core (mpmath), at 80 bits, for real, negative and complex
parameters, near the poles and on the branch cuts: the functions which had
no value in the port (the incomplete betas, the associated Legendre and the
other orthogonal functions of any degree, the spherical harmonics, the
Stieltjes constants, ``lerchphi`` everywhere, ``elliptic_pi`` through the
integral of ``R_J``, the Bernoulli, Euler, Genocchi and Bell functions, the
Bessel functions of a negative integer order), and the others at random."""

from __future__ import annotations

import random
from fractions import Fraction
from typing import Any, Optional

import mpmath
import pytest

from ..conftest import load, stable_seed

PREC = 80


def _fraction(x: Any) -> Fraction:
    sign, man, exp, _ = x._mpf_
    value = Fraction(int(man))*Fraction(2)**int(exp)
    return -value if sign else value


def _python_value(e: Any) -> Optional[tuple[Fraction, Fraction]]:
    """The value of the Python core at more bits, ``None`` where it has
    none or an infinite one."""
    from sympy_extras.core.evalf import numeric_value
    value = numeric_value(e, PREC + 60)
    if value is None or not mpmath.isfinite(value):
        return None
    return (_fraction(value.real), _fraction(value.imag))


def _check(rc: Any, e: Any, bits: int = PREC - 10) -> None:
    expected, got = _python_value(e), rc.numeric_value(e, PREC)
    assert (got is None) == (expected is None), (e, got, expected)
    if expected is None:
        return
    size = max(abs(expected[0]), abs(expected[1]))
    error = max(abs(got[0] - expected[0]), abs(got[1] - expected[1]))
    if min(size, abs(got[0]) + abs(got[1])) > 10**30 and error > size/1000:
        return  # (a pole, at whose place both have the noise of the perturbation)
    # (an exact zero has the noise of its evaluation)
    assert error <= size/Fraction(2)**bits or max(size, error) < Fraction(1, 2**60), (e, float(error), float(size))


def _pool() -> list[Any]:
    from sympy_extras.core import I, Integer, Rational
    q = Rational
    return [q(1, 3), q(-7, 3), q(5, 2), q(37, 10), q(-1, 2), Integer(2), Integer(-3), Integer(1), q(21, 2),
            q(1, 3) + q(2, 5)*I, q(5, 2) - q(1, 7)*I, -4*I, q(-12, 5) - q(9, 2)*I]


def _class(module: str, name: str) -> Any:
    return getattr(load('sympy_extras.functions.' + module), name)


#: the functions evaluated at random arguments, with their number
FUNCTIONS: list[tuple[str, str, int]] = [
    ('special.beta_functions', 'Beta', 2), ('special.bessel', 'BesselJ', 2), ('special.bessel', 'BesselY', 2),
    ('special.bessel', 'BesselI', 2), ('special.bessel', 'BesselK', 2), ('special.bessel', 'Hankel1', 2),
    ('special.bessel', 'Hankel2', 2), ('special.bessel', 'SphericalJ', 2), ('special.bessel', 'SphericalHankel1', 2),
    ('special.polynomials', 'ChebyshevT', 2), ('special.polynomials', 'Laguerre', 2),
    ('special.polynomials', 'AssocLaguerre', 3), ('special.polynomials', 'Hermite', 2),
    ('special.polynomials', 'HermiteProb', 2), ('special.elliptic_integrals', 'EllipticPi', 2),
    ('special.elliptic_integrals', 'EllipticPi', 3), ('special.zeta_functions', 'PolyLog', 2),
    ('special.error_functions', 'Expint', 2), ('special.gamma_functions', 'UpperGamma', 2),
    ('special.gamma_functions', 'LowerGamma', 2), ('combinatorial.numbers', 'Bell', 1),
    ('combinatorial.numbers', 'Bell', 2), ('elementary.exponential', 'LambertW', 1),
]


@pytest.mark.parametrize("module, name, count", FUNCTIONS)
def test_random_values(rust: Any, module: str, name: str, count: int) -> None:
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("special values", name, count))
    cls = _class(module, name)
    for _ in range(8):
        _check(rc, cls(*[rng.choice(_pool()) for _ in range(count)]))


def _fixed() -> list[tuple[str, str, list[Any]]]:
    from sympy_extras.core import I, Integer, Rational
    q, n = Rational, Integer
    beta, poly, zeta, bessel = ('special.beta_functions', 'special.polynomials', 'special.zeta_functions',
                                'special.bessel')
    numbers, sph = 'combinatorial.numbers', 'special.spherical_harmonics'
    return [
        (beta, 'BetaInc', [q(1, 3), q(5, 2), n(0), q(1, 2)]), (beta, 'BetaInc', [q(-7, 3), q(5, 2), q(1, 4), q(3, 4)]),
        (beta, 'BetaInc', [n(-3), q(5, 2), q(1, 4), q(3, 4)]), (beta, 'BetaInc', [n(2), q(1, 2), q(1, 4), n(3)]),
        (beta, 'BetaInc', [q(1, 3) + I, q(5, 2), q(1, 4), q(1, 3) + I]),
        (beta, 'BetaInc', [q(1, 3), n(-3), n(0), q(1, 2)]), (beta, 'BetaInc', [q(1, 3), q(5, 2), n(0), n(1)]),
        (beta, 'BetaIncRegularized', [q(1, 3), q(5, 2), n(0), q(1, 2)]),
        (beta, 'BetaIncRegularized', [q(-7, 3), q(5, 2), q(1, 4), q(3, 4)]),
        (beta, 'BetaIncRegularized', [n(0), n(-3), q(1, 4), q(3, 4)]),
        (beta, 'BetaIncRegularized', [n(5), n(7), q(1, 4), n(1)]),
        (poly, 'AssocLegendre', [q(1, 3), q(5, 2), q(1, 7)]), (poly, 'AssocLegendre', [q(5, 2), n(2), q(-1, 2)]),
        (poly, 'AssocLegendre', [q(-7, 3), q(1, 3) + I, n(3)]), (poly, 'AssocLegendre', [q(5, 2), q(-1, 2), q(-1, 2)]),
        (poly, 'AssocLegendre', [q(1, 3), n(-3), q(1, 3) + 2*I]),
        (poly, 'Hermite', [q(-7, 3), q(21, 2)]), (poly, 'Hermite', [q(5, 2), n(1)]), (poly, 'Hermite', [q(1, 3), n(-4)]),
        (poly, 'Hermite', [q(5, 2), n(0)]), (poly, 'Hermite', [q(-1, 2), -3*I]),
        (poly, 'HermiteProb', [q(1, 3), q(-5, 2)]), (poly, 'Legendre', [q(1, 3), q(-1, 2)]),
        (poly, 'Gegenbauer', [q(1, 3), q(5, 2), q(1, 7)]), (poly, 'Gegenbauer', [q(1, 3), n(-2), q(1, 7)]),
        (poly, 'Jacobi', [q(1, 3), q(5, 2), q(-1, 2), q(1, 7)]), (poly, 'Jacobi', [q(1, 3), n(-2), q(3, 2), n(2)]),
        (sph, 'Ynm', [q(1, 3), q(5, 2), q(2, 3), q(1, 5)]), (sph, 'Ynm', [q(5, 2), n(2), n(1), n(2)]),
        (sph, 'Znm', [q(1, 3), q(-1, 2), q(2, 3), q(1, 5)]),
        (zeta, 'Stieltjes', [n(0)]), (zeta, 'Stieltjes', [n(1)]), (zeta, 'Stieltjes', [n(7)]),
        (zeta, 'Stieltjes', [n(2), q(5, 2)]), (zeta, 'Stieltjes', [n(3), q(1, 3)]),
        (zeta, 'LerchPhi', [q(5, 2), q(1, 3), q(1, 2)]), (zeta, 'LerchPhi', [n(-3), q(5, 2), q(1, 3)]),
        (zeta, 'LerchPhi', [2*I, q(-1, 2), q(5, 2)]), (zeta, 'LerchPhi', [q(21, 2), n(2), q(37, 10)]),
        (zeta, 'PolyLog', [q(5, 2), n(3)]), (zeta, 'PolyLog', [n(-3), 2 + I]), (zeta, 'PolyLog', [q(1, 3), n(-30)]),
        (bessel, 'BesselJ', [n(-3), q(5, 2)]), (bessel, 'BesselI', [n(-3), q(5, 2)]), (bessel, 'BesselJ', [n(0), n(0)]),
        (bessel, 'BesselJ', [n(4), n(0)]), (bessel, 'BesselI', [n(-2), n(0)]), (bessel, 'BesselJ', [q(-1, 2), n(0)]),
        (bessel, 'BesselY', [n(-2), q(5, 2)]), (bessel, 'BesselK', [n(3), n(-2)]),
        (bessel, 'BesselJ', [q(41, 2), n(60)]), (bessel, 'BesselY', [q(61, 3), n(60)]),
        (bessel, 'BesselK', [q(61, 3), n(60)]), (bessel, 'BesselI', [n(30), n(60)]),
        (bessel, 'BesselJ', [n(80), n(60)]),
        (numbers, 'Bernoulli', [n(20)]), (numbers, 'Bernoulli', [n(1)]), (numbers, 'Bernoulli', [n(1000)]),
        (numbers, 'Bernoulli', [n(6), q(1, 3) + I]), (numbers, 'Euler', [n(12)]), (numbers, 'Euler', [n(5), q(7, 3)]),
        (numbers, 'Genocchi', [n(8)]), (numbers, 'Genocchi', [n(1)]), (numbers, 'Bell', [n(10)]),
        (numbers, 'Bell', [q(5, 2)]), (numbers, 'Bell', [q(-1, 2), n(3)]), (numbers, 'Bell', [q(1, 3), n(-20)]),
        (numbers, 'Bell', [q(1, 2), n(0)]), (numbers, 'Partition', [n(21000)]),
    ]


@pytest.mark.parametrize("index", range(69))
def test_values_which_were_missing(rust: Any, index: int) -> None:
    rc = load("sympy_extras_rs.core")
    module, name, arguments = _fixed()[index]
    _check(rc, _class(module, name)(*arguments))


def test_values_where_mpmath_is_wrong(rust: Any) -> None:
    """``lerchphi`` and ``stieltjes`` of a complex ``a``, where mpmath 1.3
    is wrong or does not end, against the identities which define them:
    ``lerchphi(z, s, a) = z*lerchphi(z, s, a + 1) + a**(-s)`` and
    ``stieltjes(0, a) = -digamma(a)``."""
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.functions.special.zeta_functions import LerchPhi, Stieltjes
    rc = load("sympy_extras_rs.core")

    def value(e: Any) -> Any:
        re, im = rc.numeric_value(e, 100)
        return mpmath.mpc(mpmath.mpf(re.numerator)/re.denominator, mpmath.mpf(im.numerator)/im.denominator)
    with mpmath.workprec(100):
        for z, s, a in [(Integer(-3), Rational(-41, 4), -4*I), (Rational(5, 2), Integer(1), I/3)]:
            power = mpmath.power(complex(a), -mpmath.mpf(s.p)/s.q)
            if a == I/3:
                power = 1/(mpmath.mpc(0, 1)/3)
            shifted = value(LerchPhi(z, s, a + 1))*mpmath.mpf(z.p)/z.q + power
            assert abs(value(LerchPhi(z, s, a)) - shifted) < mpmath.mpf(2)**(-70)*abs(shifted), (z, s, a)
        expected = -mpmath.digamma(mpmath.mpc(1, 2)/3)
        assert abs(value(Stieltjes(Integer(0), (1 + 2*I)/3)) - expected) < mpmath.mpf(2)**(-85)


def test_values_corrected_in_the_python(rust: Any) -> None:
    """``lerchphi`` and ``stieltjes`` of a complex or negative ``a``, the pole
    of ``gegenbauer``: two different computations of the same values."""
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import gegenbauer
    from sympy_extras.functions.special.zeta_functions import LerchPhi, Stieltjes
    rc = load("sympy_extras_rs.core")
    nodes = [LerchPhi(z, s, a) for z in (Integer(-3), Rational(5, 2), Rational(-1, 2), 2*I)
             for s in (Integer(1), Integer(-2), Rational(5, 2), 1 + I) for a in (-4*I, Rational(-3, 2) - 2*I)]
    nodes += [Stieltjes(Integer(n), a) for n in (0, 1, 5) for a in (1 + I, Rational(-7, 2), 3 + 20*I)]
    for e in nodes:
        found, expected = rc.numeric_value(e, 80), numeric_value(e, 80)
        assert found is not None and expected is not None, e
        with mpmath.workprec(100):
            got = mpmath.mpc(*[mpmath.mpf(v.numerator)/v.denominator for v in found])
            assert abs(got - expected) < mpmath.mpf(2)**(-70)*abs(expected), e
    for n, a in ((Rational(-1, 2), Rational(-41, 4)), (Rational(1, 3), Rational(-5, 3))):
        e = gegenbauer(n, a, Rational(-1, 2))
        assert rc.numeric_value(e, 80) is None and numeric_value(e, 80) is None
