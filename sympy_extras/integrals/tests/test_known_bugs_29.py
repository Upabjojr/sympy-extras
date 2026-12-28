"""Regression tests of the known bugs of batch 29 about Meijer
G-functions: the Bessel function of the second kind of a G-function with a
repeated lower parameter (the integral of ``cos(sqrt(x**2 + 1))/sqrt(x**2
+ 1)``), and Slater's sums of divergent series which ``hyperexpand`` gave
at the point 1. Every closed form is compared with mpmath: its Meijer
G-function, a quadrature of the integrand, or the Mellin-Barnes integral
of the G-function written out here."""
from __future__ import annotations

from typing import Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.expr import Expr
from sympy_extras.functions import bessely, cos, sqrt
from sympy_extras.functions.special.hyper import Hyper, MeijerG, hyper, meijerg
from sympy_extras.integrals.definite import definite_integral, verify_numerically
from sympy_extras.integrals.integral import Integral
from sympy_extras.simplify.hyperexpand import _divergent_series, hyperexpand

R = Rational
ZERO = Integer(0)
ONE = Integer(1)
h = R(1, 2)

x = Symbol('x')
z = Symbol('z', positive=True)


def _number(e: Expr, digits: int = 20) -> complex:
    found = reliable_complex(e, digits)
    assert found is not None, e
    return found


def _close(found: complex, expected: complex, tolerance: float = 1e-12) -> bool:
    return abs(found - expected) <= tolerance * max(1.0, abs(expected))


def _mp(e: Expr) -> mpmath.mpc:
    return mpmath.mpc(_number(e, 30))


def _mp_meijerg(an: Sequence[Expr], aother: Sequence[Expr], bm: Sequence[Expr], bother: Sequence[Expr],
                at: Expr) -> complex:
    with mpmath.workdps(25):
        return complex(mpmath.meijerg([[_mp(e).real for e in an], [_mp(e).real for e in aother]],
                                      [[_mp(e).real for e in bm], [_mp(e).real for e in bother]], _mp(at)))


def _mellin_barnes_at_one(an: Sequence[Expr], aother: Sequence[Expr], bm: Sequence[Expr], bother: Sequence[Expr],
                          c: Expr) -> complex:
    """``G(1)`` as its Mellin-Barnes integral over the vertical line
    ``re(s) = c`` (between the poles of ``Gamma(b_j - s)`` and those of
    ``Gamma(1 - a_j + s)``), which converges for ``c* > 0``."""
    with mpmath.workdps(25):
        def integrand(y: mpmath.mpf) -> mpmath.mpc:
            s = mpmath.mpc(_mp(c).real, y)
            top = mpmath.fprod([mpmath.gamma(_mp(e) - s) for e in bm] + [mpmath.gamma(1 - _mp(e) + s) for e in an])
            bottom = mpmath.fprod([mpmath.gamma(1 - _mp(e) + s) for e in bother]
                                  + [mpmath.gamma(_mp(e) - s) for e in aother])
            return top/bottom
        return complex(mpmath.quad(integrand, [-mpmath.inf, -10, 0, 10, mpmath.inf])/(2*mpmath.pi))


def test_bessel_y_from_a_g_function_with_a_repeated_parameter() -> None:
    # the bug: hyperexpand left G^{2,0}_{1,3}(z | 1/2; 0, 0; 1/2), -Y_0(2*sqrt(z)): the poles of Gamma(-s)**2 are
    # double, Slater's theorem has no formula, and the table had none
    assert hyperexpand(meijerg([], [h], [0, 0], [h], z)) == -bessely(0, 2*sqrt(z))
    a, b = Symbol('a', positive=True), Symbol('b', positive=True)
    assert hyperexpand(meijerg([], [h], [0, 0], [h], a**2*b**2/4)) == -bessely(0, a*b)
    # the members of the family the shift operators reach: Y_n (DLMF 10.9 with 16.18) and others
    members = [([-R(n + 1, 2)], [R(n, 2), -R(n, 2)], [-R(n + 1, 2)]) for n in range(5)] + [
        ([R(5, 6)], [R(1, 3), R(4, 3)], [R(5, 6)]), ([-R(3, 2)], [ZERO, 2*ONE], [-h]), ([-h], [-ONE, ONE], [h]),
        ([R(3, 2)], [ZERO, ONE], [R(3, 2)])]
    for ap, bm, bq in members:
        expanded = hyperexpand(meijerg([], ap, bm, bq, z))
        assert not expanded.has(MeijerG), (ap, bm, bq)
        for at in (R(1, 4), R(3, 2), Integer(7), R(1, 2) + I, -R(2, 3) + I/3):
            assert _close(_number(expanded.subs(z, at)), _mp_meijerg([], ap, bm, bq, at), 1e-15), (ap, bm, bq, at)


def test_cosine_of_a_shifted_square_root() -> None:
    # the bug: definite_integral(cos(sqrt(x**2 + 1))/sqrt(x**2 + 1), (x, 0, oo)) was
    # pi*meijerg(((), (1/2,)), ((0, 0), (1/2,)), 1/4)/2, which is -pi*bessely(0, 1)/2
    value = definite_integral(cos(sqrt(x**2 + 1))/sqrt(x**2 + 1), (x, ZERO, oo))
    assert isinstance(value, Expr) and not value.has(Integral, MeijerG)
    with mpmath.workdps(25):
        reference = complex(mpmath.quadosc(lambda t: mpmath.cos(mpmath.sqrt(t**2 + 1))/mpmath.sqrt(t**2 + 1),
                                           [0, mpmath.inf], omega=1))
    assert _close(_number(value), reference, 1e-12)
    assert _close(_number(value), _number(-pi*bessely(0, ONE)/2))
    # the general value -pi*bessely(0, a*b)/2 against quadratures, a wrong one refused
    for av, bv in ((ONE, ONE), (R(1, 2), 3*ONE), (3*ONE, R(2, 5)), (2*ONE, 3*ONE)):
        f = cos(av*sqrt(x**2 + bv**2))/sqrt(x**2 + bv**2)
        assert verify_numerically(-pi*bessely(0, av*bv)/2, f, x, ZERO, oo) is True
        assert verify_numerically(pi*bessely(0, av*bv)/2, f, x, ZERO, oo) is False
        with mpmath.workdps(25):
            av_, bv_ = _mp(av).real, _mp(bv).real
            reference = complex(mpmath.quadosc(lambda t: mpmath.cos(av_*mpmath.sqrt(t**2 + bv_**2))
                                               / mpmath.sqrt(t**2 + bv_**2), [0, mpmath.inf], omega=av_))
        assert _close(_number(-pi*bessely(0, av*bv)/2), reference, 1e-10)


def test_no_divergent_series_from_slater_at_one() -> None:
    # the bug: hyperexpand(G^{3,2}_{3,3}(1), allow_hyper=True) was Slater's sum of three 3F2(1) whose series
    # diverge (the excess of their lower parameters is -41/20), nan as a number; the value of the G-function
    # is -0.0503563... (its Mellin-Barnes integral)
    an, aother, bm = [ZERO, ZERO], [-h], [R(1, 5), R(1, 4), R(1, 3)]
    G = meijerg(an, aother, bm, [], ONE)
    assert hyperexpand(G, allow_hyper=True) == G
    assert _close(_mellin_barnes_at_one(an, aother, bm, [], ZERO), -0.05035633278526675153, 1e-15)
    G = meijerg([R(1, 7), R(1, 3)], [R(1, 9)], [R(1, 5), R(1, 4), R(2, 3)], [], ONE)
    assert hyperexpand(G, allow_hyper=True) == G
    # with the series summed in closed forms, the continuations of 3F2(1) in the parameters, Slater's sum is the
    # value at 1 (the sum of the regular parts of the series at 1): kept
    an_: list[Expr] = [R(1, 7), R(1, 3)]
    aother_: list[Expr] = [-R(1, 3)]
    bm_: list[Expr] = [R(1, 5), R(1, 4), R(2, 3)]
    value = hyperexpand(meijerg(an_, aother_, bm_, [], ONE), allow_hyper=True)
    assert not value.has(MeijerG, Hyper)
    assert _close(_number(value), _mellin_barnes_at_one(an_, aother_, bm_, [], ZERO), 1e-15)
    # the series which diverge at their argument
    assert _divergent_series(hyper([h, ONE], [R(1, 3)], ONE))
    assert not _divergent_series(hyper([h, R(1, 3)], [2*ONE], ONE))
    assert _divergent_series(hyper([ONE, ONE, ONE], [], h))
    assert not _divergent_series(hyper([-2*ONE, ONE, ONE], [], h))
    assert not _divergent_series(hyper([h, ONE], [R(1, 3)], h))
