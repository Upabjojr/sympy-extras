"""Regression tests of the complete parametric logarithmic derivative
problem (Section 7.3 of Bronstein's book) and of the structure theorems
with sqrt(-1) in the field (Section 9.3).  Every case here raised
NotImplementedError before."""
from __future__ import annotations

from fractions import Fraction
from typing import Optional, Sequence, Union

from pytest import raises

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import E, I, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import atan, exp, log, tan
from sympy_extras.integrals.risch.logderivative import (field_factors, irreducible_factors,
    log_derivative_space, parametric_log_deriv_complete, rational_constant_solutions)
from sympy_extras.integrals.risch.prde import (is_deriv_k, is_deriv_k_atan, is_log_deriv_k_t_radical,
    is_log_deriv_k_t_radical_in_field, is_log_deriv_k_t_radical_tan, parametric_log_deriv,
    parametric_log_deriv_structure)
from sympy_extras.integrals.risch.risch import (DifferentialExtension, NonElementaryIntegral, derivation_element,
    frac_in, risch_integrate)
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import configure

x, y, t, t1, t2 = Symbol('x'), Symbol('y'), Symbol('t'), Symbol('t1'), Symbol('t2')


def R(e: Union[Expr, int]) -> RationalFunction:
    if isinstance(e, int):
        return RationalFunction.from_int(e)
    return RationalFunction.from_expr(e)


def P(e: Union[Expr, int], gen: Expr) -> TowerPoly:
    return TowerPoly.from_element_strict(R(e), gen)


def base() -> DifferentialExtension:
    return DifferentialExtension.manual([P(1, x)])


def log_tower() -> DifferentialExtension:
    """QQ(x, t), t == log(x)."""
    return DifferentialExtension.manual([P(1, x), P(1/x, t)], exts=['log'], extargs=[x])


def tan_tower() -> DifferentialExtension:
    """QQ(x, t), t == tan(x)."""
    return DifferentialExtension.manual([P(1, x), P(1 + t**2, t)], exts=['tan'], extargs=[x])


def pld(f: Expr, w: Union[Expr, int], DE: DifferentialExtension) -> Optional[tuple[int, int, RationalFunction]]:
    fa, fd = frac_in(R(f), DE.t)
    wa, wd = frac_in(R(w), DE.t)
    return parametric_log_deriv(fa, fd, wa, wd, DE)


def solves(f: Expr, w: Union[Expr, int], DE: DifferentialExtension,
           found: Optional[tuple[int, int, RationalFunction]]) -> bool:
    """n*f == Dv/v + m*w"""
    assert found is not None
    n, m, v = found
    return n > 0 and (R(f)*n - derivation_element(v, DE)/v - R(w)*m).is_zero


def _close(e: Expr, values: dict[Symbol, Expr]) -> bool:
    z = reliable_complex(e, 15, values)
    return z is not None and abs(z) < 1e-9


def check_antiderivative(F: Expr, f: Expr, parameters: Sequence[Symbol] = ()) -> None:
    """F is elementary and F' == f, symbolically or at real, negative and
    complex points (the answers may be written with exp(2*I*x) in place of
    tan(x))."""
    assert not F.has(NonElementaryIntegral) and not isinstance(F, NonElementaryIntegral), F
    d = diff(F, x) - f
    if cancel(d) == 0:
        return
    for point in [Rational(7, 10), Rational(-13, 10), Rational(1, 2) + Rational(3, 4)*I]:
        values: dict[Symbol, Expr] = {x: point}
        for k, p in enumerate(parameters):
            values[p] = Rational(2*k + 3, 7)
        assert _close(d, values), (F, f, point)


# ---------------------------------------------------------------------
# the parametric logarithmic derivative problem


def test_parametric_log_deriv_outside_the_tower() -> None:
    # v == x + 1 is not a product of the monomials of QQ(x, log(x)):
    # the heuristic and the structure theorems could not decide
    DE = log_tower()
    found = pld(1/(x + 1), 1, DE)
    assert found == (1, 0, R(x + 1))
    assert solves(1/(x + 1), 1, DE, found)
    # 1/(x**2 + 1) has the residues -I/2, I/2 at x == I, -I: no
    # logarithmic derivative of a radical, whatever m
    assert pld(1/(x**2 + 1), 1, DE) is None
    assert pld(sqrt(2)/(x + 1), 1, DE) is None
    assert pld(I/(x + 1), 1, DE) is None
    # the least n: 6*f == D(x**3*(x + 1)**2)/(x**3*(x + 1)**2)
    f = 1/(2*x) + 1/(3*(x + 1))
    found = pld(f, 1, DE)
    assert found == (6, 0, R(x**3*(x + 1)**2))
    assert solves(f, 1, DE, found)
    found = pld(2*x/(3*(x**2 + 1)), 1, DE)
    assert found == (3, 0, R(x**2 + 1))
    # with w == y/x: f - w == D(x + 1)/(x + 1)
    f = y/x + 1/(x + 1)
    found = pld(f, y/x, DE)
    assert found == (1, 1, R(x + 1))
    assert solves(f, y/x, DE, found)


def test_parametric_log_deriv_parameters() -> None:
    # -y/x - m/n is never a logarithmic derivative of a radical: the
    # residue -y at 0 is not rational for a generic y (it used to raise
    # "Cannot work with non-rational coefficients")
    DE = log_tower()
    assert pld(-y/x, 1, DE) is None
    assert pld(y/(x + 1), 1, DE) is None
    # the structure theorems alone are inconclusive
    assert parametric_log_deriv_structure(P(1, t), P(x + 1, t), P(1, t), P(1, t), DE) is None


def test_parametric_log_deriv_complete_direct() -> None:
    DE = log_tower()
    assert parametric_log_deriv_complete(P(1, t), P(x + 1, t), P(1, t), P(1, t), DE) == (1, 0, R(x + 1))
    # over QQ(x): n*(1 + 1/(2*x)) == D(x)/x + 2*1 with n == 2
    DE = base()
    fa, fd = frac_in(R(1 + 1/(2*x)), x)
    found = parametric_log_deriv_complete(fa, fd, P(1, x), P(1, x), DE)
    assert found == (2, 2, R(x))


def test_log_derivative_space() -> None:
    DE = base()
    # 3/(2*x) - c/x has a rational residue for every c
    S = log_derivative_space(R(3/(2*x)), [R(1/x)], DE)
    assert S is not None and S.dim == 1 and len(S.basis) == 1
    assert log_derivative_space(R(-y/x), [R(1)], DE) is None
    DE = log_tower()
    S = log_derivative_space(R(1/x + 2*y/x), [R(1/x), R(y/x)], DE)
    assert S is not None and S.point[1] == 2 and len(S.basis) == 1
    # over QQ(I)(x, tan(x)): t - I == D(t + I)/(t + I), and t + I too, so
    # (t - I) - c*(t + I) is in LD_Q for every c; (t - I) - c*x only for
    # c == 0
    DE = tan_tower()
    S = log_derivative_space(R(t - I), [R(t + I)], DE)
    assert S is not None and len(S.basis) == 1
    S = log_derivative_space(R(t - I), [R(x)], DE)
    assert S is not None and S.point == (Fraction(0),) and S.basis == ()
    assert log_derivative_space(R(t - I + x), [R(I)], DE) is None


def test_rational_constant_solutions() -> None:
    DE = base()
    one = RationalFunction.from_int(1)
    # y*c1 + c2 == 2 with y generic: c1 == 0, c2 == 2
    S = rational_constant_solutions([[R(y), one]], [R(2)], 2, DE)
    assert S is not None and S.point == (Fraction(0), Fraction(2)) and S.basis == ()
    # sqrt(2)*c1 + c2 == 1 + sqrt(2), and I*c1 == 1 has no rational solution
    S = rational_constant_solutions([[R(sqrt(2)), one]], [R(1 + sqrt(2))], 2, DE)
    assert S is not None and S.point == (Fraction(1), Fraction(1))
    assert rational_constant_solutions([[R(I)]], [one], 1, DE) is None
    # one transcendental constant at a time
    S = rational_constant_solutions([[R(pi), one]], [R(3*pi - 1)], 2, DE)
    assert S is not None and S.point == (Fraction(3), Fraction(-1))
    # log(2) and log(3) are linearly independent over QQ (Baker's theorem,
    # integration round of 2026-12-29: this used to raise
    # NotImplementedError), log(6) == log(2) + log(3)
    S = rational_constant_solutions([[R(log(2)), R(log(3))]], [R(log(6))], 2, DE)
    assert S is not None and S.point == (Fraction(1), Fraction(1)) and S.basis == ()
    # pi and E: decided by Schanuel's conjecture (assumed by default since
    # 2026-12-30): 1, E, pi are linearly independent, so pi*c1 + E*c2 ==
    # pi + 1 has no rational solution; without it the question is open
    assert rational_constant_solutions([[R(pi), R(E)]], [R(pi + 1)], 2, DE) is None
    with configure(assume_schanuel=False):
        raises(NotImplementedError, lambda: rational_constant_solutions(
            [[R(pi), R(E)]], [R(pi + 1)], 2, DE))


def test_factors_over_number_fields() -> None:
    assert field_factors(x**2 + 2*I*x - 1) == (1, [(x + I, 2)])
    DE = tan_tower()
    factors = irreducible_factors(P(t**2 + 1, t), DE, [I])
    assert sorted(str(q.as_expr()) for q, _ in factors) == ['t + I', 't - I']


# ---------------------------------------------------------------------
# the structure theorems with sqrt(-1) in the field


def test_in_field_tan_with_I() -> None:
    DE = tan_tower()
    # the special polynomials are t - I and t + I: D(t + I)/(t + I) == t - I
    assert is_log_deriv_k_t_radical_in_field(P(t - I, t), P(1, t), DE) == (1, R(t + I))
    assert is_log_deriv_k_t_radical_in_field(P(t + I, t), P(1, t), DE) == (1, R(t - I))
    assert is_log_deriv_k_t_radical_in_field(P(3*(t - I)/2, t), P(1, t), DE) == (2, R((t + I)**3))
    assert is_log_deriv_k_t_radical_in_field(P(x*(t - I) + 1, t), P(x, t), DE) == (1, R(x*(t + I)))
    # I*t == D(u)/u would need e1 + e2 == n*I
    assert is_log_deriv_k_t_radical_in_field(P(I*t, t), P(1, t), DE) is None
    # the real case is unchanged
    assert is_log_deriv_k_t_radical_in_field(P(2*t, t), P(1, t), DE) == (1, R(t**2 + 1))


def test_complex_structure_theorems() -> None:
    # QQ(I)(x, tan(x), log(x + I)): tan(x) is the hyperexponential
    # (1 + I*tan(x))/(1 - I*tan(x)) == exp(2*I*x)
    DE = DifferentialExtension.manual([P(1, x), P(1 + t1**2, t1), P(1/(x + I), t2)], exts=['tan', 'log'],
        extargs=[x, x + I])
    theta = (1 - t1**2 + 2*I*t1)/(1 + t1**2)
    assert is_log_deriv_k_t_radical(P(2*I*x, t2), P(1, t2), DE) == ([(x + I, 0), (theta, 1)], theta, 1, 0)
    assert is_log_deriv_k_t_radical(P(I*x, t2), P(1, t2), DE) == ([(x + I, 0), (theta, 1)], theta, 2, 0)
    # tan(3*x) and tan(x/2) are algebraic over the field (the real answers)
    assert is_log_deriv_k_t_radical_tan(P(3*x, t2), P(1, t2), DE) == ([(x, 3)], 3*x, 1, 0)
    assert is_log_deriv_k_t_radical_tan(P(x/2, t2), P(1, t2), DE) == ([(x, 1)], x, 2, 0)
    assert is_log_deriv_k_t_radical_tan(P(t1, t2), P(1, t2), DE) is None
    # QQ(I)(x, atan(x), log(x + I))
    DE = DifferentialExtension.manual([P(1, x), P(1/(1 + x**2), t1), P(1/(x + I), t2)], exts=['atan', 'log'],
        extargs=[x, x + I])
    assert is_deriv_k_atan(P(x, t2), P(1, t2), DE) == ([(t1, 1)], t1)
    assert is_deriv_k_atan(P(2*x, t2), P(1 - x**2, t2), DE) == ([(t1, 2)], 2*t1)
    assert is_deriv_k_atan(P(x**2, t2), P(1, t2), DE) is None
    # log((1 + I*x)/(1 - I*x)) == 2*I*atan(x)
    assert is_deriv_k(P(1 + I*x, t2), P(1 - I*x, t2), DE) == ([(t2, 0), (2*I*t1, 1)], 2*I*t1, 1)
    assert is_deriv_k(P(I*t1, t2), P(1, t2), DE) is None


# ---------------------------------------------------------------------
# risch_integrate


def test_risch_integrate_parametric_powers() -> None:
    # x**y*exp(x) for a generic y: exp(x + y*log(x)) is a hyperexponential
    # monomial over QQ(y)(x), and the integral is elementary iff
    # Dq + (1 + y/x)*q == 1 has a solution q in QQ(y)(x) (Bronstein,
    # Theorem 6.1.2 and Section 6.2): a pole of q at 0 of order k needs
    # y == k, and a polynomial q has degree deg(q) + 1 on the left-hand
    # side.  It is elementary for y a nonnegative integer only.
    f = exp(x)*exp(y*log(x))
    assert isinstance(risch_integrate(f, x), NonElementaryIntegral)
    for F in [x*exp(x)*exp(y*log(x)), exp(x)*exp(y*log(x))*log(x)/(x + 1)]:
        f = diff(F, x)
        check_antiderivative(risch_integrate(f, x), f, [y])
    # the same with (x + 1)**y and a logarithm on top
    assert isinstance(risch_integrate(exp(x)*exp(y*log(x + 1))*log(x), x), NonElementaryIntegral)


def test_risch_integrate_log_derivatives_outside_the_tower() -> None:
    # exp(x + 1/(x + 1))*log(x): the coefficient a of log(x) solves
    # Da + (1 - 1/(x + 1)**2)*a == 1 in QQ(x), where a pole of a at -1 or
    # elsewhere cannot cancel, and a polynomial a would give
    # a + Da - a/(x + 1)**2 == 1 of degree at least 2: nonelementary
    # (Theorem 6.1.2 of Bronstein's book)
    assert isinstance(risch_integrate(exp(x)*exp(1/(x + 1))*log(x), x), NonElementaryIntegral)
    F = x*exp(x + 1/(x + 1))*log(x)
    f = diff(F, x)
    check_antiderivative(risch_integrate(f, x), f)


def test_risch_integrate_tangents_with_I() -> None:
    # exp(x)*tan(x) == exp(x)*(-I + 2*I/(1 + exp(2*I*x))): over QQ(I)(x,
    # exp(I*x), exp(x)) the coefficient q of exp(x) solves Dq + q == 1/(1 +
    # exp(I*x)**2), where a pole at exp(I*x) == +-I (normal polynomials)
    # cannot cancel and a Laurent polynomial q gives a Laurent polynomial
    # on the left: nonelementary
    assert isinstance(risch_integrate(I*exp(x)*tan(x), x), NonElementaryIntegral)
    for F in [I*exp(x)*tan(x), I*exp(x)*atan(x) + x*tan(x)]:
        f = diff(F, x)
        check_antiderivative(risch_integrate(f, x), f)
