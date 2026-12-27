"""Tests of the Fox H-function, the Wright function and the Mittag-Leffler
function (task MJ of the Meijer G work): the values are checked against
mpmath's G-functions, closed forms, power series summed here and
identities of the literature (DLMF 10.46, Kilbas–Saigo)."""
from __future__ import annotations

from typing import Optional

import mpmath
from pytest import raises

from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions.special.foxh import (FoxH, MittagLeffler, WrightPhi, _value_of, foxh, mittag_leffler,
                                                 to_foxh, wright_phi)
from sympy_extras.functions.special.hyper import MeijerG, meijerg

z = Symbol('z')


def _value(e: Expr, prec: int = 60) -> mpmath.mpc:
    v = numeric_value(e, prec)
    assert v is not None, e
    return v


def _close(a: Optional[mpmath.mpc], b: mpmath.mpc, tol: float = 1e-13) -> bool:
    assert a is not None
    return bool(abs(a - b) <= tol * max(1, abs(b)))


def test_unit_scales_give_meijerg() -> None:
    g = foxh([(Rational(1, 3), 1)], [], [(0, 1), (Rational(1, 2), 1)], [], z)
    assert isinstance(g, MeijerG) and g == meijerg([Rational(1, 3)], [], [0, Rational(1, 2)], [], z)
    h = foxh([], [], [(0, sqrt(2))], [(Rational(1, 2), 1)], z)
    assert isinstance(h, FoxH) and h.bm == ((Integer(0), sqrt(2)),)


def test_nonpositive_scales_are_refused() -> None:
    raises(ValueError, lambda: foxh([], [], [(0, -1)], [], z))
    raises(ValueError, lambda: foxh([], [], [(0, 0)], [], z))


def test_quantities() -> None:
    h = FoxH([(Rational(1, 2), 2)], [(1, 3)], [(0, Rational(1, 2))], [(Rational(1, 3), 1)], z)
    assert h.a_star == 2 - 3 + Rational(1, 2) - 1
    assert h.Delta == Rational(1, 2) + 1 - 2 - 3
    assert h.mu == Rational(1, 3) - Rational(1, 2) - 1
    assert h.radius == Integer(2)**-2 * Integer(3)**-3 * sqrt(2) / 2


def test_substitution_and_printing() -> None:
    h = FoxH([], [], [(0, sqrt(2))], [(Rational(1, 2), sqrt(3))], z)
    assert str(h) == 'foxh(((), ()), (((0, sqrt(2)),), ((1/2, sqrt(3)),)), z)'
    substituted = h.subs(z, Integer(2))
    assert isinstance(substituted, FoxH) and substituted.argument == 2
    assert h.free_symbols == {z}


# the series of residues and the line integral against mpmath's G-functions (unit scales), coincident
# poles (logarithmic cases) included
_G_CASES: list[tuple[list[float], list[float], list[float], list[float], float]] = [
    ([], [], [0], [], 2.5),
    ([], [], [0], [], 30.0),
    ([], [], [0.25], [-0.25], 3.0),
    ([], [], [0], [0], 50.0),
    ([], [], [0, 0], [], 1.3),
    ([], [], [0, 0.5], [], 4.0),
    ([0], [], [0], [], 0.7),
    ([0], [], [0], [], 3.7),
    ([0.3], [0.9], [0.1], [0.6], 0.5),
    ([0.3], [0.9], [0.1], [0.6], 2.5),
    ([], [], [0, 1, 0.5], [], 2.0),
    ([], [1.5], [0, 0], [], 0.4),
]


def test_numeric_against_mpmath_meijerg() -> None:
    for an, aother, bm, bother, x in _G_CASES:
        with mpmath.workprec(53):
            reference = mpmath.meijerg([an, aother], [bm, bother], x)
        value = _value_of([(a, 1) for a in an], [(a, 1) for a in aother], [(b, 1) for b in bm],
                          [(b, 1) for b in bother], x)
        assert _close(value, reference), (an, aother, bm, bother, x)


def test_line_integral_against_mpmath_meijerg() -> None:
    # (a* > 0 only: the line integral of the Bessel function's G-function does not converge absolutely)
    cases: list[tuple[list[float], list[float], list[float], list[float], float]] = [
        ([], [], [0], [], 30.0), ([], [], [0, 0], [], 1.3), ([0], [], [0], [], 3.7)]
    for an, aother, bm, bother, x in cases:
        with mpmath.workprec(53):
            reference = mpmath.meijerg([an, aother], [bm, bother], x)
        value = _value_of([(a, 1) for a in an], [(a, 1) for a in aother], [(b, 1) for b in bm],
                          [(b, 1) for b in bother], x, line=True)
        assert _close(value, reference, 1e-12), (an, aother, bm, bother, x)


def test_numeric_one_gamma_function() -> None:
    # H^{1,0}_{0,1}[z | (b, B)] = z**(b/B)*exp(-z**(1/B))/B (Kilbas-Saigo (2.9.4)), irrational scales
    for b, B, x in [(0.0, 2**0.5, 2.0), (0.3, 0.7, 1.5), (0.0, 3.3, 40.0), (0.5, 0.4, 0.3)]:
        reference = mpmath.mpf(x)**(b / B) * mpmath.exp(-mpmath.mpf(x)**(1 / B)) / B
        assert _close(_value_of([], [], [(b, B)], [], x), reference)
        assert _close(_value_of([], [], [(b, B)], [], x, line=True), reference, 1e-12)


def _wright_series(rho: float, beta: float, x: float) -> mpmath.mpf:
    with mpmath.workdps(60):
        return mpmath.nsum(lambda k: mpmath.mpf(x)**k * mpmath.rgamma(k + 1) * mpmath.rgamma(rho * k + beta),
                           [0, mpmath.inf])


def test_numeric_incommensurable_scales() -> None:
    # the node of the Wright function with rho = sqrt(2) (scales 1 and sqrt(2)): the engine's series
    # against the power series summed by mpmath
    for x in [Rational(3, 2), Integer(-4), Rational(-1, 3)]:
        h = FoxH([], [], [(0, 1)], [(1 - Rational(1, 3), sqrt(2))], -x)
        assert _close(_value(h), _wright_series(float(sqrt(2).evalf(30)), 1 / 3.0, float(x)), 1e-12)


def test_numeric_complex_argument() -> None:
    # a complex argument: H^{1,1}_{1,2} of the Mittag-Leffler function E(sqrt(2), 1; w) at w = -z
    alpha = sqrt(2)
    for w in [Rational(1, 2) + I, -2 + I / 3]:
        h = FoxH([(0, 1)], [], [(0, 1)], [(0, alpha)], -w)
        wn = complex(_value(w))
        with mpmath.workdps(40):
            a = mpmath.sqrt(2)
            reference = mpmath.nsum(lambda k: mpmath.mpc(wn)**k * mpmath.rgamma(a * k + 1), [0, mpmath.inf])
        assert _close(_value(h), reference, 1e-12)


Pairs = list[tuple[Expr, Expr]]


def _floats(pairs: Pairs) -> list[tuple[float, float]]:
    return [(float(_value(a).real), float(_value(A).real)) for a, A in pairs]


def test_as_meijerg() -> None:
    x = Symbol('x', positive=True)
    R = Rational
    h = FoxH([], [], [(0, 1)], [(R(1, 2), R(1, 2))], x)
    assert h.as_meijerg() == meijerg([], [], [0, R(1, 2)], [R(1, 2)], x**2 / 4) / sqrt(pi_())
    # commensurable scales, and a polar power for the complex arguments
    cases: list[tuple[Pairs, Pairs, Pairs, Pairs]] = [
        ([(R(-6, 5), Integer(2)), (Integer(1), R(1, 2))], [], [(R(-9, 5), R(4, 3))], [(R(-9, 5), Integer(1))]),
        ([(R(-2, 5), Integer(3))], [], [(Integer(2), R(2, 3))], [(Integer(0), Integer(3)), (R(7, 5), R(5, 3))]),
        ([], [], [(Integer(0), R(1, 2))], [(R(1, 3), R(3, 2))])]
    for an, aother, bm, bother in cases:
        node = FoxH(an, aother, bm, bother, z)
        reduced = node.as_meijerg()
        assert reduced is not None
        for point in [R(13, 5), R(7, 10), R(3, 2) + I, -2 - I]:
            reference = _value_of(_floats(an), _floats(aother), _floats(bm), _floats(bother), complex(_value(point)))
            assert _close(_value(reduced.subs(z, point)), reference, 1e-11), (node, point)
    assert FoxH([], [], [(0, 1)], [(0, sqrt(2))], z).as_meijerg() is None


def pi_() -> Expr:
    from sympy_extras.core.numbers import pi
    return pi


def test_derivative() -> None:
    h = FoxH([(Rational(1, 3), Rational(1, 2))], [], [(0, 1)], [(Rational(1, 4), sqrt(2))], z)
    d = h.diff(z)
    assert d == foxh([(0, 1), (Rational(1, 3), Rational(1, 2))], [], [(0, 1)],
                     [(1, 1), (Rational(1, 4), sqrt(2))], z) / z
    point = Rational(7, 5)
    with mpmath.workprec(100):
        third, root = mpmath.mpf(1) / 3, mpmath.sqrt(2)
        x, step = mpmath.mpf(7) / 5, mpmath.mpf(10)**-10

        def f(t: mpmath.mpf) -> mpmath.mpc:
            value = _value_of([(third, 0.5)], [], [(0, 1)], [(0.25, root)], t, prec=100)
            assert value is not None
            return value
        numerical = (f(x + step) - f(x - step)) / (2 * step)
    assert _close(_value(d.subs(z, point)), numerical, 1e-12)
    a = Symbol('a')
    # a derivative in a parameter is not expressible: left unevaluated
    assert FoxH([], [], [(a, sqrt(2))], [], z).diff(a).has(FoxH)


def test_wright_phi() -> None:
    assert wright_phi(Rational(1, 2), 3, 0) == Rational(1, 2)
    assert str(wright_phi(0, 2, z)) == 'exp(z)'
    assert wright_phi(sqrt(2), 1, z).diff(z) == wright_phi(sqrt(2), 1 + sqrt(2), z)
    assert isinstance(wright_phi(Rational(1, 3), 1, z), WrightPhi)
    # phi(1, nu + 1; -x**2/4) = (x/2)**(-nu)*J_nu(x) (DLMF 10.46.2)
    for nu, x in [(Rational(1, 2), Rational(3, 1)), (Integer(2), Rational(7, 2))]:
        value = _value(wright_phi(1, nu + 1, -x**2 / 4))
        with mpmath.workdps(30):
            reference = (mpmath.mpf(float(x)) / 2)**(-float(nu)) * mpmath.besselj(float(nu), float(x))
        assert _close(value, reference, 1e-12)
    # phi(-1/2, 1/2; -x) = exp(-x**2/4)/sqrt(pi) (the M-Wright function of order 1/2)
    for x in [Rational(1, 2), Integer(3), Integer(9)]:
        reference = mpmath.exp(-mpmath.mpf(float(x))**2 / 4) / mpmath.sqrt(mpmath.pi)
        assert _close(_value(wright_phi(Rational(-1, 2), Rational(1, 2), -x)), reference, 1e-12)
    # against the power series, and the H-function form
    wright_cases: list[tuple[Rational, Rational, Rational]] = [(Rational(1, 3), Rational(1, 2), Rational(-5, 2)),
                                                               (Rational(5, 2), Integer(1), Integer(6))]
    for rho, beta, w in wright_cases:
        reference = _wright_series(float(rho), float(beta), float(w))
        assert _close(_value(wright_phi(rho, beta, w)), reference, 1e-12)
        node = WrightPhi(rho, beta, w).as_foxh()
        assert node is not None and _close(_value(node), reference, 1e-12)
    assert WrightPhi(Rational(-1, 3), 1, z).as_foxh() == FoxH([], [(1, Rational(1, 3))], [(0, 1)], [], -z)


def test_mittag_leffler() -> None:
    assert mittag_leffler(1, 1, z) == mittag_leffler(1, z)
    assert str(mittag_leffler(1, z)) == 'exp(z)'
    assert str(mittag_leffler(2, z)) == 'cosh(sqrt(z))'
    assert mittag_leffler(Rational(3, 2), 2, 0) == 1
    assert isinstance(mittag_leffler(Rational(3, 2), z), MittagLeffler)
    # E_{1/2}(x) = exp(x**2)*erfc(-x) at x where the series cancels (E_{1/2}(-10) ~ 0.056)
    for x in [Integer(-10), Rational(-1, 2), Rational(3, 2)]:
        with mpmath.workdps(30):
            reference = mpmath.exp(mpmath.mpf(float(x))**2) * mpmath.erfc(-mpmath.mpf(float(x)))
        assert _close(_value(MittagLeffler(Rational(1, 2), 1, x)), reference, 1e-12)
    # E_{2,2}(x) = sinh(sqrt(x))/sqrt(x), E_{1,2}(x) = (exp(x) - 1)/x
    for x in [Rational(9, 4), Integer(-3)]:
        xv = mpmath.mpf(float(x))
        assert _close(_value(mittag_leffler(2, 2, x)), mpmath.sinh(mpmath.sqrt(xv)) / mpmath.sqrt(xv), 1e-12)
        assert _close(_value(mittag_leffler(1, 2, x)), (mpmath.exp(xv) - 1) / xv, 1e-12)
    # E_{1/3}(-3), where the series cancels, against the series summed at 60 digits
    with mpmath.workdps(60):
        reference = mpmath.fsum(mpmath.mpf(-3)**k * mpmath.rgamma(mpmath.mpf(k) / 3 + 1) for k in range(400))
    assert _close(_value(mittag_leffler(Rational(1, 3), Integer(-3))), reference, 1e-12)
    # E_{1/3}(-30), where the series would need 39000 more bits (the line integral of the H-function
    # then), against the asymptotic expansion -sum((-x)**(-k)/gamma(1 - k/3)) (GKMR (4.7.4)), whose
    # terms decrease up to k ~ 80000
    with mpmath.workdps(40):
        reference = -mpmath.fsum(mpmath.mpf(-30)**(-k) * mpmath.rgamma(1 - mpmath.mpf(k) / 3) for k in range(1, 40))
    assert _close(_value(mittag_leffler(Rational(1, 3), Integer(-30))), reference, 1e-12)
    # the derivative (Mathematica's form) at a point, against the derivative of the series
    alpha, beta, x = Rational(3, 2), Rational(5, 4), Rational(6, 5)
    d = mittag_leffler(alpha, beta, z).diff(z).subs(z, x)
    with mpmath.workdps(30):
        reference = mpmath.nsum(lambda k: k * mpmath.mpf(1.2)**(k - 1) * mpmath.rgamma(1.5 * k + 1.25),
                                [1, mpmath.inf])
    assert _close(_value(d), reference, 1e-12)
    # the H-function form
    node = MittagLeffler(alpha, beta, Integer(-3)).as_foxh()
    assert node is not None
    assert _close(_value(node), _value(mittag_leffler(alpha, beta, Integer(-3))), 1e-12)


def test_as_wright_and_to_foxh() -> None:
    h = FoxH([(0, 1)], [], [(0, 1)], [(Rational(1, 2), Rational(1, 3))], z)
    assert h.as_wright() == mittag_leffler(Rational(1, 3), Rational(1, 2), -z)
    t = Symbol('t', positive=True)
    c = sqrt(2) / 2
    assert FoxH([(1, 1)], [], [], [(1, c)], t).as_wright() == wright_phi(-c, 0, -1 / t)
    # a power and a scale taken out: H[z | (b, B)] = z**(b/B)*exp(-z**(1/B))/B is phi(0, 1; -z**(1/B))
    found = FoxH([], [], [(Rational(1, 2), 2)], [], t).as_wright()
    assert found is not None
    assert _close(_value(found.subs(t, Integer(3))), mpmath.mpf(3)**0.25 * mpmath.exp(-mpmath.sqrt(3)) / 2)
    # no Wright form
    assert FoxH([(0, 1), (0, 2)], [], [(0, 1)], [], z).as_wright() is None
    e = mittag_leffler(Rational(1, 2), 2, z) + meijerg([], [], [0], [], z)
    converted = to_foxh(e)
    assert converted.atoms(FoxH) == {FoxH([(0, 1)], [], [(0, 1)], [(-1, Rational(1, 2))], -z),
                                     FoxH([], [], [(0, 1)], [], z)}


def test_wright_large_arguments() -> None:
    # the M-Wright function M_{1/3}(x) = phi(-1/3, 2/3; -x) = 3**(2/3)*Ai(x/3**(1/3)) (Mainardi) at
    # x = 8, where the series cancels (mpmath's nsum gives -0.53 for it, the value is 6.3e-5)
    for x in [Integer(8), Rational(1, 2)]:
        with mpmath.workdps(30):
            reference = mpmath.cbrt(9) * mpmath.airyai(mpmath.mpf(float(x)) / mpmath.cbrt(3))
        assert _close(_value(wright_phi(Rational(-1, 3), Rational(2, 3), -x)), reference, 1e-12)
