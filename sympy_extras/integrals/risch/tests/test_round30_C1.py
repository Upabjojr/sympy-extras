"""Regression tests of the integration round of 2026-12-30, task C1: the
constants of the Risch algorithm.

* powers ``b**c`` with a constant exponent which is not a rational number
  (``x**pi``, ``x**log(2)``, ``x**sqrt(2)``, ``x**y``) are built in the tower
  as ``exp(c*log(b))``: they raised "Couldn't find an elementary
  transcendental extension" before;
* ``settings.assume_schanuel`` (on by default since 2026-12-30, after the
  published proof of the conjecture) decides by Schanuel's conjecture the
  linear independence of the constants which no theorem decides (``pi``
  with ``E``, ``log(2)**2`` with ``log(3)``), and
  ``settings.assume_gamma_catalan`` (off by default) takes ``EulerGamma``
  and ``Catalan`` for independent transcendental numbers: these raised
  NotImplementedError, and still do with the settings off;
* the hidden relations between the numerical constants of the integrand
  (``E == exp(1/2)**2``, ``log(4) == 2*log(2)``) are normalized before the
  tower is built and in the factorizations of the in-field algorithms:
  they gave wrong answers (``nan``) before."""
from __future__ import annotations

from fractions import Fraction
from typing import Sequence, Union

from pytest import raises

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Catalan, E, EulerGamma, GoldenRatio, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import exp, log
from sympy_extras.integrals.risch import constants
from sympy_extras.integrals.risch.constants import (ExponentialAtom, check_under_schanuel, constant_relations,
    constant_value, independence_obstacle, normalize_constants)
from sympy_extras.integrals.risch.logderivative import QAffine, irreducible_factors, log_derivative_space, normal_tower
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral, risch_integrate,
    risch_integrate_separate)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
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
# Schanuel's conjecture, on by default since 2026-12-30; Euler's and
# Catalan's constants, opt in

_SCHANUEL_CASES = [exp(pi*x) + exp(E*x), exp(pi*x)/(exp(pi*x) + exp(E*x)), exp(x*log(2)**2) + exp(x*log(3)),
                   pi**x + E**x, exp(x*pi**2) + exp(x*E)]
_GAMMA_CATALAN_CASES = [exp(EulerGamma*x) + exp(x), exp(Catalan*x) + exp(x), x**EulerGamma, x**EulerGamma*log(x),
                        exp(x*(pi + EulerGamma)) + exp(x)]


def test_assume_schanuel_setting() -> None:
    assert settings.assume_schanuel is True
    assert settings.assume_gamma_catalan is False
    with configure(assume_schanuel=False, assume_gamma_catalan=True):
        assert settings.assume_schanuel is False
        assert settings.assume_gamma_catalan is True
    assert settings.assume_schanuel is True
    assert settings.assume_gamma_catalan is False


def test_refused_without_schanuel() -> None:
    with configure(assume_schanuel=False):
        for f in _SCHANUEL_CASES + _GAMMA_CATALAN_CASES:
            with raises(NotImplementedError):
                risch_integrate(f, x)


def test_gamma_and_catalan_refused_by_default() -> None:
    # Schanuel's conjecture says nothing about them
    for f in _GAMMA_CATALAN_CASES:
        with raises(NotImplementedError):
            risch_integrate(f, x)


def test_assume_schanuel_antiderivatives() -> None:
    for f in _SCHANUEL_CASES:
        before = constants.schanuel_uses
        F = risch_integrate(f, x)
        check_antiderivative(F, f)
        # each of them needed the conjecture
        assert constants.schanuel_uses > before, f
    with configure(assume_gamma_catalan=True):
        for f in _GAMMA_CATALAN_CASES:
            before = constants.schanuel_uses
            F = risch_integrate(f, x)
            check_antiderivative(F, f)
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
    assert is_nonelementary(risch_integrate(exp((E + pi)*x)/(exp(E*x) + 1), x))
    with configure(assume_gamma_catalan=True):
        # x**EulerGamma*exp(x) as x**pi*exp(x) above (EulerGamma is not an
        # integer)
        assert is_nonelementary(risch_integrate(x**EulerGamma*exp(x), x))


def test_check_under_schanuel() -> None:
    # nothing to check when the conjecture was not used
    check_under_schanuel(exp(pi*x), x, constants.schanuel_uses, exp(pi*x), Integer(0))
    # used: the elementary part must differentiate to the integrand minus
    # the integrand of the nonelementary part
    check_under_schanuel(exp(pi*x) + exp(E*x), x, -1, exp(pi*x)/pi + exp(E*x)/E, Integer(0))
    check_under_schanuel(exp(pi*x) + exp(E*x)/x, x, -1, exp(pi*x)/pi, NonElementaryIntegral(exp(E*x)/x, x))
    with raises(NotImplementedError):
        check_under_schanuel(exp(pi*x), x, -1, exp(pi*x), Integer(0))
    with raises(NotImplementedError):
        check_under_schanuel(exp(pi*x) + exp(E*x)/x, x, -1, exp(pi*x), NonElementaryIntegral(exp(E*x)/x, x))


def test_independence_obstacle_under_schanuel() -> None:
    one: frozenset[tuple[Expr, int]] = frozenset()
    e1, p1 = frozenset({(E, 1)}), frozenset({(pi, 1)})
    l2, l3 = frozenset({(log(2), 2)}), frozenset({(log(3), 1)})
    g, g2 = frozenset({(EulerGamma, 1)}), frozenset({(EulerGamma, 2)})
    with configure(assume_schanuel=False):
        assert independence_obstacle([one, e1, p1]) is not None
        assert independence_obstacle([l2, l3]) is not None
        assert independence_obstacle([one, g]) is not None
        with configure(assume_gamma_catalan=True):
            assert independence_obstacle([one, g]) is not None
    assert independence_obstacle([one, g]) is not None
    assert independence_obstacle([one, g, g2, frozenset({(EulerGamma, 1), (pi, 1)})]) is not None
    assert independence_obstacle([one, e1, p1]) is None
    assert independence_obstacle([l2, l3]) is None
    assert independence_obstacle([one, frozenset({(log(pi), 1)}), p1, e1]) is None
    with configure(assume_gamma_catalan=True):
        assert independence_obstacle([one, g, g2, frozenset({(EulerGamma, 1), (pi, 1)})]) is None
    # numbers outside the conjecture's reach (here the algebraic relation
    # of the opaque 2**sqrt(2) with log(2) is not analysed)
    gelfond = 2**sqrt(2)
    assert independence_obstacle([one, frozenset({(gelfond, 1)}), frozenset({(log(2), 1)})]) is not None


def test_log_pi_normal_form() -> None:
    # log(2*pi) == log(2) + log(pi), log(-pi) == log(pi) + I*pi
    assert normalize_constants([R(log(2*pi)), R(log(-pi))]) == [R(log(2) + log(pi)), R(log(pi) + I*pi)]


# ---------------------------------------------------------------------
# hidden relations between the constants

h = exp(Rational(1, 2))


def test_hidden_relations_of_the_integrand() -> None:
    # these gave nan, or raised ValueError: the field took E and exp(1/2)
    # (log(4) and log(2)) for independent generators, and
    # (t - exp(1/2))*(t**2 - E) for square-free
    for f in [exp(x)/((exp(x) - h)*(exp(2*x) - E)), 1/((exp(x) - h)*(exp(2*x) - E)),
              1/((exp(x) - E)*(exp(x/2) - h)), 1/(x*(log(x) - log(4))*(log(x) - 2*log(2))),
              log(4)/(x*(log(x) - log(4))*(log(x) - 2*log(2))), 1/(x*(log(x) - log(2))*(log(x)**2 - log(4)**2)),
              4**x/(2**x*log(4) - 2*log(2))]:
        check_antiderivative(risch_integrate(f, x), f)
    assert risch_integrate(1/(x*(log(x) - log(4))*(log(x) - 2*log(2))), x) == -1/(log(x) - 2*log(2))
    # the exponential atoms do not stay in the answer
    F = risch_integrate(exp(x)/((exp(x) - h)*(exp(2*x) - E)), x)
    assert not any(isinstance(s, ExponentialAtom) for s in F.free_symbols)


def test_hidden_relations_taken_out_of_the_functions() -> None:
    # the constants taken out of exp(x + 1/2) and log(4*x) while the tower
    # is built, after the last normalization of the constants: nan before
    for f in [1/(x*(log(4*x) - 2*log(2))*log(x)), log(x)/x + 1/(x*(log(4*x) - 2*log(2))*log(x)),
              exp(x)/((exp(x + Rational(1, 2)) - E)*(exp(x) - h)),
              1/((exp(x + Rational(1, 2)) - E)*(exp(2*x) - E))]:
        check_antiderivative(risch_integrate(f, x), f)
    assert risch_integrate(1/(x*(log(4*x) - 2*log(2))*log(x)), x) == -1/log(x)


def test_constant_relations() -> None:
    rule = constant_relations([1/(x*(log(x) - log(4))*(log(x) - 2*log(2)))])
    assert rule == {log(4): 2*log(2)}
    # no relation, nothing rewritten
    assert constant_relations([exp(x)/(exp(x) - E)]) == {}
    assert constant_relations([log(5) + log(6)]) == {}
    assert constant_relations([log(2) + log(3) + log(6)]) == {log(6): log(2) + log(3)}
    # E and exp(3/2) as powers of one atom exp(1/2)
    rule = constant_relations([E + exp(Rational(3, 2))])
    s = rule[E].as_base_exp()[0]
    assert isinstance(s, ExponentialAtom) and s.exponent == Rational(1, 2)
    assert rule == {E: s**2, exp(Rational(3, 2)): s**3}
    assert constant_value(rule[E]) == E
    # the atoms of an earlier pass are kept where they are basis elements
    assert constant_relations([s + E]) == {E: s**2}
    # the golden ratio next to sqrt(5)
    assert constant_relations([GoldenRatio + sqrt(5)*x]) == {GoldenRatio: (1 + sqrt(5))/2}
    # the constants taken out of the functions of the tower
    assert constant_relations([1/(x*(log(4*x) - 2*log(2))*log(x))], tower=[x]) == \
        {log(4): 2*log(2), log(4*x): log(x) + 2*log(2)}


def test_hidden_relations_in_field() -> None:
    # sqrt(2)*(D(t - h)/(t - h) - D(t + h)/(t + h)) - c*w, w the same
    # function written with t**2 - E, is a logarithmic derivative of a
    # radical exactly for c == 1: None before (the residues sqrt(2) at the
    # roots of (t - h)*(t + h) were taken apart from the pole of w at the
    # "irreducible" t**2 - E)
    t = Symbol('t')
    DE = DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(t, t)], exts=['exp'],
                                      extargs=[x])
    f = R(sqrt(2)*t/(t - h) - sqrt(2)*t/(t + h))
    w = R(2*sqrt(2)*h*t/(t**2 - E))
    assert log_derivative_space(f, [w], DE) == QAffine(1, (Fraction(1),), ())
    # the factorization keeps the normal form: t**2 - exp(1/2)**2 splits
    _, (p,), DE2 = normal_tower(R(h), [R(t**2 - E)], DE)
    factors = irreducible_factors(TowerPoly.from_element_strict(p, t), DE2, ())
    assert sorted(str(q.as_expr()) for q, _ in factors) == ['t + exp(1/2)', 't - exp(1/2)']


def test_golden_ratio_normal_form() -> None:
    assert normalize_constants([R(GoldenRatio)]) == [R((1 + sqrt(5))/2)]


# ---------------------------------------------------------------------
# with the hook C1_hook.patch (DifferentialExtension.__init__ and
# risch_integrate_separate)

def test_hidden_relations_of_a_rational_function() -> None:
    # ValueError "[-4, 0] and [1, 0, zoo] are not coprime": the golden
    # ratio and (1 + sqrt(5))/2 were independent generators
    f = GoldenRatio/((x - GoldenRatio)*(x - (1 + sqrt(5))/2))
    F = risch_integrate(f, x)
    check_antiderivative(F, f)
    assert not F.has(GoldenRatio)
    f = 1/((x - GoldenRatio)*(x - (1 + sqrt(5))/2)*(x - 1))
    check_antiderivative(risch_integrate(f, x), f)


def test_answers_under_schanuel_are_checked() -> None:
    # risch_integrate_separate calls check_under_schanuel when the
    # conjecture took a decision: right answers pass it
    with configure(assume_schanuel=True):
        before = constants.schanuel_uses
        F, rest = risch_integrate_separate(exp(pi*x) + exp(E*x)/x, x)
        assert constants.schanuel_uses > before
        assert F == exp(pi*x)/pi and rest == NonElementaryIntegral(exp(E*x)/x, x)
