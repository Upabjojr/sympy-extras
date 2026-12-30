"""Regression tests of the integration round of 2026-12-30, task C1: the
constants of the Risch algorithm.

* powers ``b**c`` with a constant exponent which is not a rational number
  (``x**pi``, ``x**log(2)``, ``x**sqrt(2)``, ``x**y``) are built in the tower
  as ``exp(c*log(b))``: they raised "Couldn't find an elementary
  transcendental extension" before;
* ``settings.assume_schanuel`` (off by default) decides by Schanuel's
  conjecture the linear independence of the constants which no theorem
  decides (``pi`` with ``E``, ``log(2)**2`` with ``log(3)``), and takes
  ``EulerGamma`` and ``Catalan`` for independent transcendental numbers:
  these raised NotImplementedError, and still do by default;
* the hidden relations between the numerical constants of the integrand
  (``E == exp(1/2)**2``, ``log(4) == 2*log(2)``) are normalized before the
  tower is built and in the factorizations of the in-field algorithms:
  they gave wrong answers (``nan``) before."""
from __future__ import annotations

from typing import Sequence, Union

from pytest import raises

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Catalan, E, EulerGamma, I, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import exp, log
from sympy_extras.integrals.risch import constants
from sympy_extras.integrals.risch.constants import independence_obstacle, normalize_constants
from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate
from sympy_extras.integrals.risch.tower import RationalFunction
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import configure, settings

x, y = Symbol('x'), Symbol('y')


def R(e: Union[Expr, int]) -> RationalFunction:
    if isinstance(e, int):
        return RationalFunction.from_int(e)
    return RationalFunction.from_expr(e)


def _close(e: Expr, values: dict[Symbol, Expr]) -> bool:
    z = reliable_complex(e, 15, values)
    return z is not None and abs(z) < 1e-9


def check_antiderivative(F: Expr, f: Expr, parameters: Sequence[Symbol] = ()) -> None:
    """F is elementary and F' == f, symbolically or at real, negative and
    complex points."""
    assert not F.has(NonElementaryIntegral) and not isinstance(F, NonElementaryIntegral), F
    d = diff(F, x) - f
    if cancel(d) == 0:
        return
    for point in [Rational(7, 10), Rational(-13, 10), Rational(1, 2) + Rational(3, 4)*I]:
        values: dict[Symbol, Expr] = {x: point}
        for k, p in enumerate(parameters):
            values[p] = Rational(2*k + 3, 7)
        assert _close(d, values), (F, f, point)


def is_nonelementary(F: Expr) -> bool:
    return isinstance(F, NonElementaryIntegral) or F.has(NonElementaryIntegral)


# ---------------------------------------------------------------------
# powers with a constant exponent


def test_constant_exponents() -> None:
    # b**c == exp(c*log(b)) over QQ(x, log(b)): a hyperexponential monomial
    # when c is not rational (the structure theorem decides it: pi and
    # log(2) are transcendental, sqrt(2) irrational, y generic)
    assert risch_integrate(x**pi, x) == x*x**pi/(1 + pi)
    assert risch_integrate(x**log(2), x) == x*x**log(2)/(1 + log(2))
    assert risch_integrate(x**y, x) == x*x**y/(y + 1)
    for f in [x**sqrt(2), x**sqrt(2)*log(x), x**pi*log(x)**2, x**(1 + I), (x + 1)**pi*x, x**pi/x,
              x**pi/((x**pi + 1)*x), log(x)**pi/x, exp(x)**pi]:
        check_antiderivative(risch_integrate(f, x), f)


def test_constant_exponents_branches() -> None:
    # log(b) == u + log(const) only up to a locally constant term: b**c is
    # r*exp(c*(u + log(const))) with an opaque constant ratio r, so that
    # the answer is right at negative and complex points too
    for f in [(x**2)**pi, (1/x)**pi, x**pi*(2*x)**pi, (x**2)**y*x]:
        check_antiderivative(risch_integrate(f, x), f, [y])


def test_constant_exponents_rational_in_disguise() -> None:
    # log(4)/log(2) == 2: x**(log(4)/log(2)) is x**2 (the structure theorem
    # with log(4) == 2*log(2))
    assert risch_integrate(x**(log(4)/log(2)), x) == x**3/3


def test_constant_exponents_nonelementary() -> None:
    # x**pi*exp(x) == exp(x + pi*log(x)): an elementary integral would be
    # q*exp(x + pi*log(x)) with Dq + (1 + pi/x)*q == 1, q in QQ(pi)(x, log(x))
    # (Bronstein, Theorem 6.1.2); a pole of q at 0 of order k needs pi == k,
    # a polynomial q in x gives a left-hand side of degree deg(q), so q is a
    # constant and q == 1, pi/x == 0: impossible.  The incomplete gamma
    # function.
    assert is_nonelementary(risch_integrate(x**pi*exp(x), x))
    # the logarithms of a power are still written c*log(b)
    assert risch_integrate(log(x**y), x) == x*log(x**y) - x*y


# ---------------------------------------------------------------------
# Schanuel's conjecture, opt in


def test_assume_schanuel_setting() -> None:
    assert settings.assume_schanuel is False
    with configure(assume_schanuel=True):
        assert settings.assume_schanuel is True
    assert settings.assume_schanuel is False


def test_refused_by_default() -> None:
    for f in [exp(pi*x) + exp(E*x), exp(EulerGamma*x) + exp(x), exp(Catalan*x) + exp(x),
              exp(x*log(2)**2) + exp(x*log(3)), pi**x + E**x, x**EulerGamma]:
        with raises(NotImplementedError):
            risch_integrate(f, x)


def test_assume_schanuel_antiderivatives() -> None:
    cases = [exp(pi*x) + exp(E*x), exp(pi*x)/(exp(pi*x) + exp(E*x)), exp(EulerGamma*x) + exp(x),
             exp(Catalan*x) + exp(x), exp(x*log(2)**2) + exp(x*log(3)), pi**x + E**x, x**EulerGamma,
             x**EulerGamma*log(x), exp(x*pi**2) + exp(x*E), exp(x*(pi + EulerGamma)) + exp(x)]
    with configure(assume_schanuel=True):
        for f in cases:
            before = constants.schanuel_uses
            F = risch_integrate(f, x)
            check_antiderivative(F, f)
            # each of them needed the conjecture (or the assumption on the
            # two constants)
            assert constants.schanuel_uses > before, f


def test_assume_schanuel_nonelementary() -> None:
    # verdicts which hold if the conjecture does.  t0 == exp(E*x) and
    # t1 == exp(pi*x) are independent monomials when pi/E is irrational,
    # and the integral of t0*t1/(t0 + 1) needs y in QQ(E, pi)(x, t0) with
    # Dy + pi*y == t0/(t0 + 1) (Bronstein, Theorem 6.1.2): a pole of order
    # m >= 1 of y at the normal polynomial t0 + 1 gives one of order m + 1
    # on the left, no pole none, against the simple pole on the right.  (If
    # pi/E were a rational p/q, the integrand would be a rational function
    # of exp(E*x/q) and its integral elementary.)
    with configure(assume_schanuel=True):
        assert is_nonelementary(risch_integrate(exp((E + pi)*x)/(exp(E*x) + 1), x))
        # x**EulerGamma*exp(x) as x**pi*exp(x) above (EulerGamma is not an
        # integer)
        assert is_nonelementary(risch_integrate(x**EulerGamma*exp(x), x))


def test_independence_obstacle_under_schanuel() -> None:
    one: frozenset[tuple[Expr, int]] = frozenset()
    e1, p1 = frozenset({(E, 1)}), frozenset({(pi, 1)})
    l2, l3 = frozenset({(log(2), 2)}), frozenset({(log(3), 1)})
    g, g2 = frozenset({(EulerGamma, 1)}), frozenset({(EulerGamma, 2)})
    assert independence_obstacle([one, e1, p1]) is not None
    assert independence_obstacle([l2, l3]) is not None
    assert independence_obstacle([one, g]) is not None
    with configure(assume_schanuel=True):
        assert independence_obstacle([one, e1, p1]) is None
        assert independence_obstacle([l2, l3]) is None
        assert independence_obstacle([one, g, g2, frozenset({(EulerGamma, 1), (pi, 1)})]) is None
        assert independence_obstacle([one, frozenset({(log(pi), 1)}), p1, e1]) is None
        # numbers outside the conjecture's reach (here the algebraic
        # relation of the opaque 2**sqrt(2) with log(2) is not analysed)
        gelfond = 2**sqrt(2)
        assert independence_obstacle([one, frozenset({(gelfond, 1)}), frozenset({(log(2), 1)})]) is not None


def test_log_pi_normal_form() -> None:
    # log(2*pi) == log(2) + log(pi), log(-pi) == log(pi) + I*pi
    assert normalize_constants([R(log(2*pi)), R(log(-pi))]) == [R(log(2) + log(pi)), R(log(pi) + I*pi)]
