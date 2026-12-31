"""Integration round 32, task CP1: definite integrals over a real range of
functions with complex values, by an antiderivative made continuous along
the range (:mod:`sympy_extras.integrals.branchcuts`).

The integrals are those of the definite census (FriCAS's ``mapleok`` set,
Maxima's ``rtest_integrate``) which ``definite_integral`` left
unevaluated: the antiderivatives jump where a logarithm, a radical or an
inverse function crosses its cut as the variable moves along the range.
Every value is checked against mpmath's quadrature of the integrand
written with mpmath directly, the range split at the jumps.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import I, Integer, Rational, S, Symbol, oo, pi, zoo
from sympy_extras.core._precision import working_digits
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import (Abs, acos, acot, acoth, acosh, asec, asinh, atan, cos, exp, log, sec, sin, sqrt,
                                    tan)
from sympy_extras.integrals.branchcuts import (complex_valued, continuous_definite_integral, cut_arguments, cut_points,
                                               side_limit)
from sympy_extras.settings import configure

z = Symbol('z')

Integrand = Callable[[mpmath.mpf], mpmath.mpc]


def _quadrature(f: Integrand, nodes: Sequence[float]) -> complex:
    with working_digits(30):
        return complex(mpmath.quad(f, [mpmath.mpf(n) for n in nodes]))


def _close(value: Optional[Expr], expected: complex) -> None:
    assert value is not None
    with working_digits(30):
        number = numeric_value(value, mpmath.mp.prec)
    assert number is not None
    assert abs(complex(number) - expected) < 1e-10 * (1 + abs(expected)), (value, complex(number), expected)


def _sqrt(w: mpmath.mpc) -> mpmath.mpc:
    return mpmath.sqrt(mpmath.mpc(w))


# ---------------------------------------------------------------------------
# the points


def test_cut_arguments() -> None:
    assert cut_arguments(log(z + I) + atan(z)/z + tan(z) + sqrt(z - I), z) == \
        ([z - I, z**2 + 1, z + I], [z, cos(z)])
    # (a function without a rule: refused)
    from sympy_extras.functions import floor
    assert cut_arguments(floor(z), z) is None


def test_cut_points_of_a_radical_inside_a_logarithm() -> None:
    # z**2 + I*z - 3 crosses the negative axis at z = 0: the radical jumps
    # there, and the logarithm with it; the elimination of the radical and
    # of I gives a polynomial whose discriminant has the root 0 (the bug:
    # antiderivative.discontinuities gave None, the integral was refused)
    F = log(2*z + 2*sqrt(z**2 + I*z - 3) + I)
    assert cut_points(F, z, -S.One, S.One) == [0]
    assert cut_points(F, z, S.One, Integer(2)) == []


def test_cut_points_of_real_and_inverse_functions() -> None:
    # acot jumps where its argument passes 0, log(z**2 - 1/4) is singular at 1/2
    assert cut_points(acot(z - 1) + log(z**2 - Rational(1, 4)), z, S.Zero, Integer(2)) == [Rational(1, 2), 1]
    # asinh(z - 2*I): z - 2*I is on the cut of asinh (the imaginary axis
    # beyond I) at z = 0 (antiderivative.discontinuities misses it)
    assert cut_points(asinh(z - 2*I), z, -S.One, S.One) == [0]
    # no crossing of log(z + I): its imaginary part is 1
    assert cut_points(log(z + I), z, -Integer(5), Integer(5)) == []


def test_side_limits_at_a_cut() -> None:
    assert side_limit(sqrt(I*z - 1), z, S.Zero, 1) == I
    assert side_limit(sqrt(I*z - 1), z, S.Zero, -1) == -I
    assert side_limit(log(I*z - 1), z, S.Zero, -1) == -I*pi
    # 0 times a logarithmic infinity
    assert side_limit(z*log(z), z, S.Zero, 1) == 0


# ---------------------------------------------------------------------------
# the integrals of the census


def test_maxima_rtest_integrate_914_915_936() -> None:
    # log(I*x - 1) and sqrt(I*x - 1) over (-1, 1): the integrand and the
    # antiderivative of the radical jump at 0; asinh(x - 2*I), the
    # antiderivative of 1/sqrt(1 - (I*x + 2)**2), jumps at 0 too
    _close(continuous_definite_integral(log(I*z - 1), z, -S.One, S.One),
           _quadrature(lambda t: mpmath.log(1j*t - 1), [-1, 0, 1]))
    _close(continuous_definite_integral(sqrt(I*z - 1), z, -S.One, S.One),
           _quadrature(lambda t: _sqrt(1j*t - 1), [-1, 0, 1]))
    value = continuous_definite_integral(1/sqrt(1 - (I*z + 2)**2), z, -S.One, S.One)
    _close(value, _quadrature(lambda t: 1/_sqrt(1 - (1j*t + 2)**2), [-1, 0, 1]))
    _close(value, 0.304787694886737)


def test_mapleok_radicals_of_quadratics() -> None:
    # in2051a, in2120a, in2312, in2330a, in2469a
    cases: list[tuple[Expr, Integrand]] = [
        (z*sqrt(z**2 + I*z - 1), lambda t: t*_sqrt(t**2 + 1j*t - 1)),
        (-z + 1/sqrt(z**2 + I*z - 3), lambda t: -t + 1/_sqrt(t**2 + 1j*t - 3)),
        (sin(z) - 1/sqrt(z**2 + I*z - 1), lambda t: mpmath.sin(t) - 1/_sqrt(t**2 + 1j*t - 1)),
        (exp(-z) + 1/sqrt(z**2 + I*z - 1), lambda t: mpmath.exp(-t) + 1/_sqrt(t**2 + 1j*t - 1)),
        (1/sqrt(z**2 - I*z - 2) + (z + 2)**(-2), lambda t: 1/_sqrt(t**2 - 1j*t - 2) + (t + 2)**(-2)),
    ]
    for f, g in cases:
        _close(continuous_definite_integral(f, z, -S.One, S.One), _quadrature(g, [-1, 0, 1]))


def test_mapleok_logarithm_and_radical_of_a_quotient() -> None:
    # in2367a: log(1 - z**2) - 1/sqrt(I/(z - I)), I/(z - I) is -1 at z = 0
    _close(continuous_definite_integral(log(1 - z**2) - 1/sqrt(I/(z - I)), z, -S.One, S.One),
           _quadrature(lambda t: mpmath.log(1 - t**2) - 1/_sqrt(1j/(t - 1j)), [-1, 0, 1]))


def test_mapleok_inverse_functions() -> None:
    # in1954a: acoth on its cut over the whole range, a radical singular at 0
    _close(continuous_definite_integral(acoth((1 - z)/(z + 1))/sqrt(I*z), z, S.Zero, S.One),
           _quadrature(lambda t: mpmath.acoth((1 - t)/(1 + t))/_sqrt(1j*t), [0, 1]))
    # in2106a, in2201a, in2071a
    _close(continuous_definite_integral(acos(z) - acoth(z - 1), z, S.Zero, S.One),
           _quadrature(lambda t: mpmath.acos(t) - mpmath.acoth(t - 1), [0, 1]))
    _close(continuous_definite_integral(acoth(z) - asec(z - 1) + pi, z, S.Zero, S.One),
           _quadrature(lambda t: mpmath.acoth(t) - mpmath.asec(t - 1) + mpmath.pi, [0, 1]))
    _close(continuous_definite_integral(acoth(z)/(z + 3)**3, z, -S.One, S.One),
           _quadrature(lambda t: mpmath.acoth(t)/(t + 3)**3, [-1, 0, 1]))


def test_mapleok_acosh_of_a_pole() -> None:
    # in2274a: acosh(1/z) is singular at 0, acoth(z - 1) on its cut
    _close(continuous_definite_integral(-acosh(1/z) - acoth(z - 1), z, -S.One, S.One),
           _quadrature(lambda t: -mpmath.acosh(1/t) - mpmath.acoth(t - 1), [-1, 0, 1]))


def test_divergent_integral_is_refused() -> None:
    # in1638a: a simple pole at the end 1, the integral diverges; the
    # antiderivative's atan(sqrt(1 - I*z)/sqrt(-1 + I)) hides an infinite
    # value at 1 (antiderivative_integral gave a finite number)
    assert continuous_definite_integral(-z/((z - 1)*sqrt(-I*z + 1)), z, S.Zero, S.One) is None
    assert continuous_definite_integral(1/(z - Rational(1, 2)), z, S.Zero, S.One) is None
    # in1636a, in1869a: simple poles at 1 with nonzero residues as well (the
    # radical of in1869a is also singular at 0, where it is integrable)
    assert continuous_definite_integral(-z/((z - 1)*sqrt(1/(z - I))), z, S.Zero, S.One) is None
    assert continuous_definite_integral(sqrt(1 - 1/sqrt(I*z))/(z**2 - 1), z, S.Zero, S.One) is None


def test_divergent_integral_without_numerical_checks() -> None:
    # atan(sqrt(1 - I*z)/sqrt(-1 + I)) tends to atan(I), a branch point
    # where atan is infinite, as z tends to 1: the limit was its principal
    # value, finite, and the divergent integral of in1638a got a value when
    # the quadrature did not refuse it
    F = atan(sqrt(1 - I*z)/sqrt(-1 + I))
    with configure(numerical_checks=False):
        limit = side_limit(F, z, S.One, -1)
        assert limit is not None and limit.has(oo, -oo, zoo)
        assert continuous_definite_integral(-z/((z - 1)*sqrt(-I*z + 1)), z, S.Zero, S.One) is None
    # in1720a, a pole at the end 1 too, is refused at once (it took nine
    # seconds of failed antiderivatives)
    assert continuous_definite_integral(-z**2*sqrt(1/(z - I))/(z**2 - 1), z, S.Zero, S.One) is None


def test_sums_term_by_term() -> None:
    # in2390a: no antiderivative of the sum, one of each term
    _close(continuous_definite_integral(sqrt(z**2 - I*z - 2) + 1/sec(z - 1), z, -S.One, S.One),
           _quadrature(lambda t: _sqrt(t**2 - 1j*t - 2) + mpmath.cos(t - 1), [-1, 0, 1]))
    # in2634a: log(Abs(z - 1)) written log(1 - z) on the range
    _close(continuous_definite_integral(log(Abs(z - 1)) + 1/sqrt(z**2 + I*z - 1), z, -S.One, S.One),
           _quadrature(lambda t: mpmath.log(abs(t - 1)) + 1/_sqrt(t**2 + 1j*t - 1), [-1, 0, 1]))


def test_by_parts() -> None:
    # in2279a and in1933a: an inverse function of an algebraic argument
    # times an algebraic function, which antiderivative() does not integrate
    _close(continuous_definite_integral(acoth(1/sqrt(z**2 - z + 1)), z, -S.One, S.One),
           _quadrature(lambda t: mpmath.acoth(1/mpmath.sqrt(t**2 - t + 1)), [-1, 0, 1]))
    _close(continuous_definite_integral(atan(z)/(z*sqrt(z*(z + 1))), z, S.Zero, S.One),
           _quadrature(lambda t: mpmath.atan(t)/(t*mpmath.sqrt(t*(t + 1))), [0, 1]))


def test_reversed_and_infinite_ranges() -> None:
    value = continuous_definite_integral(sqrt(I*z - 1), z, S.One, -S.One)
    _close(value, -_quadrature(lambda t: _sqrt(1j*t - 1), [-1, 0, 1]))
    _close(continuous_definite_integral(1/(z - I)**2, z, -oo, oo), 0)


def test_without_numerical_checks() -> None:
    with configure(numerical_checks=False):
        _close(continuous_definite_integral(sqrt(I*z - 1), z, -S.One, S.One),
               _quadrature(lambda t: _sqrt(1j*t - 1), [-1, 0, 1]))


def test_complex_valued() -> None:
    # the test of the hook in definite_integral: I in the integrand, or a
    # value off the real line inside the range (in2201a has no I)
    assert complex_valued(log(I*z - 1), z, -S.One, S.One)
    assert complex_valued(acoth(z) - asec(z - 1) + pi, z, S.Zero, S.One)
    assert not complex_valued(atan(z)/(z*sqrt(z*(z + 1))), z, S.Zero, S.One)
    assert not complex_valued(acoth(z), z, Integer(2), oo)
    assert not complex_valued(log(z + Symbol('a')), z, S.Zero, S.One)


def test_antiderivative_integral_of_a_complex_integrand() -> None:
    # the bugs: antiderivative_integral missed the cut of asinh(z - 2*I) at
    # 0 and gave asinh(1 - 2*I) + asinh(1 + 2*I), about 2.94, for the
    # integral over (-1, 1), whose value is 0.3048; and a finite value for
    # the divergent integral of in1638a (the limit of atan at its branch
    # point I was taken finite)
    from sympy_extras.integrals.antiderivative import antiderivative_integral
    found = antiderivative_integral(1/sqrt(1 - (I*z + 2)**2), z, -S.One, S.One)
    assert found is not None
    _close(found.value, 0.304787694886737)
    assert antiderivative_integral(-z/((z - 1)*sqrt(-I*z + 1)), z, S.Zero, S.One) is None


def test_antiderivative_integral_of_a_complex_piece_with_a_known_antiderivative() -> None:
    # the definite driver cuts x + sqrt(x**3 - 2) over (0, 2) at 2**(1/3)
    # and integrates the pieces with one antiderivative (a 2F1); the piece
    # where the radical is imaginary went to continuous_definite_integral
    # only, which declines it, and the integral was left unevaluated (it
    # had a value before): the cuts of antiderivative_integral are used
    # then, checked by quadrature
    from sympy_extras.integrals.antiderivative import antiderivative_integral
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.integral import is_unevaluated
    value = definite_integral(z + sqrt(z**3 - 2), (z, 0, 2))
    assert not is_unevaluated(value)
    _close(value, complex(3.0941190946210420748, 1.499042688280523323))
    # the refused cases stay refused
    assert antiderivative_integral(-z/((z - 1)*sqrt(-I*z + 1)), z, S.Zero, S.One) is None
