"""Regression tests of the integration round of 2026-12-29, task R2: the
constants of the Risch algorithm (linear independence over QQ by the
theorems of Lindemann--Weierstrass, Baker and Gelfond--Schneider), the
structure theorems over towers with monomials which are not labeled
(nonelementary ones such as erf, Ei, li), and tan(...) algebraic over the
tower through its exponentials.  Every case here raised
NotImplementedError, or gave a wrong answer, before."""
from __future__ import annotations

from fractions import Fraction
from typing import Optional, Sequence, Union

from pytest import raises

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import E, EulerGamma, I, Rational, Symbol, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import exp, log
from sympy_extras.integrals.risch.constants import (generic_obstacle, independence_obstacle, normalize_constants,
    rational_equations)
from sympy_extras.integrals.risch.logderivative import rational_constant_solutions
from sympy_extras.integrals.risch.prde import is_deriv_k, is_log_deriv_k_t_radical
from sympy_extras.integrals.risch.risch import DifferentialExtension, Extension, NonElementaryIntegral, risch_integrate
from sympy_extras.integrals.risch.tower import RationalFunction, TowerPoly
from sympy_extras.settings import configure
from sympy_extras.polys.polytools import cancel

x, y, t, t1, t2 = Symbol('x'), Symbol('y'), Symbol('t'), Symbol('t1'), Symbol('t2')


def R(e: Union[Expr, int]) -> RationalFunction:
    if isinstance(e, int):
        return RationalFunction.from_int(e)
    return RationalFunction.from_expr(e)


def P(e: Union[Expr, int], gen: Expr) -> TowerPoly:
    return TowerPoly.from_element_strict(R(e), gen)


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


# ---------------------------------------------------------------------
# the constants: normal form and linear independence over QQ


def test_normalize_constants() -> None:
    # logarithms of rationals over the primes, the unit as I*pi
    assert normalize_constants([R(log(4)), R(log(6))]) == [R(2*log(2)), R(log(2) + log(3))]
    assert normalize_constants([R(log(Rational(9, 4)))]) == [R(2*log(3) - 2*log(2))]
    # the exponentials of the algebraic numbers on a lattice basis of
    # their exponents: E == exp(1/2)**2, exp(3/2) == exp(1/2)**3
    a, b = normalize_constants([R(E), R(exp(Rational(1, 2)))])
    h = RationalFunction.generator(exp(Rational(1, 2)))
    assert a == h**2 and b == h
    a, b = normalize_constants([R(exp(sqrt(2) + 1)), R(E)])
    assert a.gens == (E, exp(sqrt(2))) and b.gens == (E,)
    # with a parameter: exp(2*y + 1) == E*exp(y)**2
    a, b = normalize_constants([R(exp(2*y + 1)), R(exp(y))])
    g = RationalFunction.generator(exp(y))
    assert a == R(E)*g**2 and b == g


def test_independence_theorems() -> None:
    one = frozenset[tuple[Expr, int]]()
    L2 = frozenset({(log(Rational(2)), 1)})
    L3 = frozenset({(log(Rational(3)), 1)})
    PI = frozenset({(pi, 1)})
    # Baker: 1, log(2), log(3), pi
    assert independence_obstacle([one, L2, L3, PI]) is None
    # a common factor: pi*log(2), pi*log(3), pi
    assert independence_obstacle([PI | L2, PI | L3, PI]) is None
    # the powers of one logarithm
    assert independence_obstacle([one, L2, frozenset({(log(Rational(2)), 2)})]) is None
    # degree two in two logarithms: open without Schanuel's conjecture
    # (assumed by default since 2026-12-30)
    assert independence_obstacle([L2, frozenset({(pi, 2)})]) is None
    with configure(assume_schanuel=False):
        assert independence_obstacle([L2, frozenset({(pi, 2)})]) is not None
    # Lindemann--Weierstrass: E, exp(sqrt(2)), 1
    EE = frozenset({(E, 1)})
    ES = frozenset({(exp(sqrt(2)), 1)})
    assert independence_obstacle([one, EE, ES, EE | ES]) is None
    assert independence_obstacle([L2 | EE, L2 | ES]) is None
    # exponentials and logarithms together: open (E/pi) without the
    # conjecture
    assert independence_obstacle([one, EE, PI]) is None
    with configure(assume_schanuel=False):
        assert independence_obstacle([one, EE, PI]) is not None
    # one opaque number: Gelfond--Schneider for 2**sqrt(2) and exp(pi);
    # Euler's constant is not known to be irrational
    assert independence_obstacle([one, frozenset({(2**sqrt(2), 1)})]) is None
    assert independence_obstacle([one, frozenset({(exp(pi), 1)})]) is None
    assert independence_obstacle([one, frozenset({(exp(I*pi/3), 1)})]) is not None
    assert independence_obstacle([one, frozenset({(EulerGamma, 1)})]) is not None
    # functions of the parameters
    assert generic_obstacle([exp(y), log(y)]) is None
    assert generic_obstacle([log(y), log(2*y)]) is not None


def test_rational_equations() -> None:
    # log(3) == c*log(2): none; log(8) == c*log(2): c == 3
    assert rational_equations([R(log(2))], R(log(3))) == [([Fraction(1)], Fraction(0)), ([Fraction(0)], Fraction(1))]
    assert rational_equations([R(log(2))], R(log(8))) == [([Fraction(1)], Fraction(3))]
    # c*(log(2) + I*pi) == log(2): the rationalized denominator
    # log(2)**2 + pi**2 is divided out again, Baker decides
    rhs = R(log(2))/R(log(2) + I*pi)
    equations = rational_equations([R(1)], rhs)
    assert all(len(row) == 1 for row, _ in equations)
    # (inconsistent: c == 1 and c == 0)
    assert {(row[0], b) for row, b in equations} >= {(Fraction(1), Fraction(1)), (Fraction(1), Fraction(0))}
    # pi*c1 + E*c2 == pi + 1: no solution by Schanuel's conjecture (the
    # equations of 1, E and pi separately: c1 == 1, c2 == 0, 0 == 1), an
    # open problem without it; Euler's constant is refused either way
    assert rational_equations([R(pi), R(E)], R(pi + 1)) == [([Fraction(1), Fraction(0)], Fraction(1)),
                                                             ([Fraction(0), Fraction(1)], Fraction(0)),
                                                             ([Fraction(0), Fraction(0)], Fraction(1))]
    with configure(assume_schanuel=False):
        raises(NotImplementedError, lambda: rational_equations([R(pi), R(E)], R(pi + 1)))
    raises(NotImplementedError, lambda: rational_equations([R(EulerGamma)], R(1)))
    # the solutions over the field of x
    DE = DifferentialExtension.manual([P(1, x)])
    S = rational_constant_solutions([[R(x*log(2)), R(x*log(3))]], [R(x*log(12))], 2, DE)
    assert S is not None and S.point == (Fraction(2), Fraction(1)) and S.basis == ()
    S = rational_constant_solutions([[R(exp(Rational(1, 2)))]], [R(E)], 1, DE)
    assert S is None


def test_structure_theorems_with_dependent_constants() -> None:
    # over QQ(x, 2**x): exp(x*log(4)) == (2**x)**2 (the check of the
    # solution used to fail on log(4) != 2*log(2)), exp(x*log(6)) is a new
    # monomial (it raised NotImplementedError)
    DE = DifferentialExtension.manual([P(1, x), P(log(2)*t, t)], exts=['exp'], extargs=[x*log(2)])
    assert is_log_deriv_k_t_radical(P(x*log(4), t), P(1, t), DE) == ([(t, 2)], t**2, 1, 0)
    assert is_log_deriv_k_t_radical(P(x*log(6), t), P(1, t), DE) is None
    assert is_log_deriv_k_t_radical(P(x*log(Rational(1, 8)) + 3, t), P(1, t), DE) == ([(t, -3)], t**-3, 1, 3)
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)], exts=['log'], extargs=[x])
    assert is_deriv_k(P(x**2, t), P(1, t), DE) == ([(t, 2)], 2*t, 1)


def test_risch_integrate_with_constants() -> None:
    # two powers of independent bases (Baker: log(2), log(3))
    f = 2**x + 3**x
    check_antiderivative(risch_integrate(f, x), f)
    f = exp(x*log(2))/(exp(x*log(2)) + exp(x*log(3)))
    F = risch_integrate(f, x)
    check_antiderivative(F, f)
    # pi and log(2) (Baker, with log(-1) == I*pi)
    for f in (exp(x*log(2)) + exp(I*pi*x), exp(pi*x) + exp(x*log(2)), exp(x/log(2)) + exp(x/log(3))):
        check_antiderivative(risch_integrate(f, x), f)
    # E and exp(1/2) (Lindemann--Weierstrass)
    f = exp(E*x) + exp(exp(Rational(1, 2))*x)
    check_antiderivative(risch_integrate(f, x), f)
    # 2**sqrt(2) (Gelfond--Schneider), exp(y) (a generic parameter)
    f = exp(2**sqrt(2)*x) + exp(x)
    check_antiderivative(risch_integrate(f, x), f)
    f = exp(x*exp(y)) + exp(x)
    check_antiderivative(risch_integrate(f, x), f, [y])
    # pi and E: by Schanuel's conjecture (assumed by default since
    # 2026-12-30), open without it; Euler's constant: refused either way
    f = exp(pi*x) + exp(E*x)
    check_antiderivative(risch_integrate(f, x), f)
    with configure(assume_schanuel=False):
        raises(NotImplementedError, lambda: risch_integrate(exp(pi*x) + exp(E*x), x))
    raises(NotImplementedError, lambda: risch_integrate(exp(EulerGamma*x) + exp(x), x))


# ---------------------------------------------------------------------
# towers with monomials which are not labeled (nonelementary monomials):
# the remainder handed down past a primitive, hyperexponential or
# hypertangent monomial t is f - c*Dt, f - c*Dt/t or f - c*Dt/(t**2 + 1)
# for the constant c of the parametric elementary integration problem
# (Liouville's theorem, see the docstring of risch/parametric.py)

from sympy_extras.functions import Ei, Si, atan, erf, li, tan  # noqa: E402
from sympy_extras.integrals.risch.parametric import (elementary_space, has_unlabeled_monomials,  # noqa: E402
    integrate_unlabeled)

t3 = Symbol('t3')


def _tower(D: Sequence[tuple[Symbol, Expr]], exts: Sequence[Optional[Extension]], extargs: Sequence[Optional[Expr]],
           f: Expr) -> DifferentialExtension:
    gen = D[-1][0]
    num, den = f.as_numer_denom()
    return DifferentialExtension.manual([P(d, s) for s, d in D], exts=list(exts), extargs=list(extargs),
                                        fa=P(num, gen), fd=P(den, gen))


def check_tower(F: Expr, f: Expr, D: Sequence[tuple[Symbol, Expr]], functions: dict[Symbol, Expr]) -> None:
    """F' == f in the tower (D the derivatives of its generators), and
    with the functions the generators stand for, numerically at real,
    negative and complex points."""
    assert not F.has(NonElementaryIntegral), F
    DF = diff(F, x)
    for s, d in D[1:]:
        DF = DF + diff(F, s)*d
    assert cancel(DF - f) == 0, (F, f)
    real = F.xreplace(functions)
    d = diff(real, x) - f.xreplace(functions)
    for point in [Rational(7, 10), Rational(-13, 10), Rational(1, 2) + Rational(3, 4)*I]:
        assert _close(d, {x: point}), (F, f, point)


ERF = [(x, Rational(1)), (t1, -2*x*t1), (t2, t1)]
ERF_F = {t1: exp(-x**2), t2: sqrt(pi)*erf(x)/2}
EI = [(x, Rational(1)), (t1, t1), (t2, t1/x)]
EI_F = {t1: exp(x), t2: Ei(x)}
LI = [(x, Rational(1)), (t1, 1/x), (t2, 1/t1)]
LI_F = {t1: log(x), t2: li(x)}
SI = [(x, Rational(1)), (t1, (1 + t1**2)/2), (t2, 2*t1/(x*(1 + t1**2)))]
SI_F = {t1: tan(x/2), t2: Si(x)}


def test_elementary_space() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(-2*x*t, t)], exts=['exp'], extargs=[-x**2])
    # x**2*exp(-x**2) - c*exp(-x**2): c == 1/2; exp(-x**2)/x - c*exp(-x**2): none
    S = elementary_space(R(x**2*t), [R(t)], DE)
    assert S is not None and S.point == (R(Rational(1, 2)),) and S.basis == ()
    assert elementary_space(R(t/x), [R(t)], DE) is None
    # the whole line: x*exp(-x**2) - c*(2*x*exp(-x**2))
    S = elementary_space(R(x*t), [R(2*x*t)], DE)
    assert S is not None and len(S.basis) == 1
    # over a primitive monomial: log(x)/x**2 - c/x**2 (always elementary),
    # 1/log(x) - c: never (li)
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t)], exts=['log'], extargs=[x])
    S = elementary_space(R(1/t), [R(1)], DE)
    assert S is None
    assert has_unlabeled_monomials(_tower(ERF, ['exp', None], [-x**2, None], x*t2))
    assert not has_unlabeled_monomials(DE)


def test_unlabeled_erf() -> None:
    # Integral(x*erf(x)) used to be Integral(-x**2*exp(-x**2)/2) + ..., a
    # false proof of nonelementarity
    for f in [x*t2, x**2*t1, t1, x**3*t2, t2, t1*t2]:
        DE = _tower(ERF, ['exp', None], [-x**2, None], f)
        F, i = integrate_unlabeled(f, DE)
        assert i == 0
        check_tower(F, f, ERF, ERF_F)
    # proved nonelementary: exp(-x**2)/x (no c with exp(-x**2)/x -
    # c*exp(-x**2) elementary over QQ(x, exp(-x**2)), Section 5.9:
    # Dv - 2*x*v == 1/x - c has no rational solution); erf(x)/x**2
    for f in [t1/x, t2/x**2, t2**2]:
        DE = _tower(ERF, ['exp', None], [-x**2, None], f)
        F, i = integrate_unlabeled(f, DE)
        assert isinstance(i, NonElementaryIntegral)


def test_unlabeled_ei_li() -> None:
    for f in [t1/x, t1/x**2, t2]:
        DE = _tower(EI, ['exp', None], [x, None], f)
        F, i = integrate_unlabeled(f, DE)
        assert i == 0
        check_tower(F, f, EI, EI_F)
    # Ei(2*x) is not in the tower: exp(2*x)/x - c*exp(x)/x has no
    # elementary integral (the coefficient of exp(2*x): Dv + 2*v == 1/x)
    DE = _tower(EI, ['exp', None], [x, None], t1**2/x)
    assert isinstance(integrate_unlabeled(t1**2/x, DE)[1], NonElementaryIntegral)
    for f in [1/t1, 1/t1**2, t2/x]:
        DE = _tower(LI, ['log', None], [x, None], f)
        F, i = integrate_unlabeled(f, DE)
        assert i == 0
        check_tower(F, f, LI, LI_F)
    # x/log(x) (li(x**2)): the residues (c - x)*x at log(x) == 0 are
    # constant for no c
    DE = _tower(LI, ['log', None], [x, None], t2)
    assert isinstance(integrate_unlabeled(t2, DE)[1], NonElementaryIntegral)


def test_unlabeled_over_tangents() -> None:
    # Si over QQ(x, tan(x/2)): the reduced part at t1**2 + 1 with the
    # unknown c (the coupled system over k(I))
    for f in [2*t1/(x*(1 + t1**2)), t2, t2*x, 2*t1/(x*(1 + t1**2)) + (1 - t1**2)/(1 + t1**2)]:
        DE = _tower(SI, ['tan', None], [x/2, None], f)
        F, i = integrate_unlabeled(f, DE)
        assert i == 0
        check_tower(F, f, SI, SI_F)
    # Ci is not in the tower: sin(x)/x**2 and cos(x)/x
    for f in [2*t1/(x**2*(1 + t1**2)), (1 - t1**2)/(x*(1 + t1**2))]:
        DE = _tower(SI, ['tan', None], [x/2, None], f)
        assert isinstance(integrate_unlabeled(f, DE)[1], NonElementaryIntegral)
    # a hypertangent monomial which is not labeled: t2 == tan(Ei(x))
    TAN = [(x, Rational(1)), (t1, t1), (t2, t1/x*(1 + t2**2))]
    for f, F0 in [(t1/x, atan(t2)), (t1/x*t2**2, t2 - atan(t2))]:
        DE = _tower(TAN, ['exp', None], [x, None], f)
        assert integrate_unlabeled(f, DE) == (F0, 0)


def test_unlabeled_hyperexponential() -> None:
    # t2 == exp(Integral(exp(x**2))): Dt2 == exp(x**2)*t2
    D = [(x, Rational(1)), (t1, 2*x*t1), (t2, t1*t2)]
    DE = _tower(D, ['exp', None], [x**2, None], t1 + 1)
    F, i = integrate_unlabeled(t1 + 1, DE)
    assert i == 0 and F == x + log(t2)
    DE = _tower(D, ['exp', None], [x**2, None], t1*t2)
    assert integrate_unlabeled(t1*t2, DE) == (t2, 0)
    DE = _tower(D, ['exp', None], [x**2, None], x*t1**2)
    assert integrate_unlabeled(x*t1**2, DE) == (t1**2/4, 0)
    # proved: exp(x**2)/x - c*exp(x**2) has no elementary integral over
    # QQ(x, exp(x**2)) (Section 5.9: Dv + 2*x*v == 1/x - c)
    DE = _tower(D, ['exp', None], [x**2, None], t1/x)
    assert isinstance(integrate_unlabeled(t1/x, DE)[1], NonElementaryIntegral)


# ---------------------------------------------------------------------
# the structure theorems over towers with monomials which are not labeled,
# or labeled without their arguments (they raised NotImplementedError)

from sympy_extras.integrals.risch.prde import is_deriv_k_atan, is_log_deriv_k_t_radical_tan  # noqa: E402


def test_structure_theorems_unlabeled() -> None:
    # erf(x) (Dt2 == exp(-x**2)) does not contribute: its derivative has
    # no elementary integral over QQ(x, exp(-x**2)) (Liouville)
    DE = DifferentialExtension.manual([P(1, x), P(-2*x*t1, t1), P(t1, t2), P(t3, t3)],
                                      exts=['exp', None, 'exp'], extargs=[-x**2, None, x])
    assert is_deriv_k(P(t1*t3, t3), P(1, t3), DE) == ([(-x**2, 1), (x, 1)], -x**2 + x, 1)
    assert is_deriv_k(P(t2, t3), P(1, t3), DE) is None
    assert is_log_deriv_k_t_radical(P(t2, t3), P(1, t3), DE) is None
    assert is_log_deriv_k_t_radical(P(x**2 + x, t3), P(1, t3), DE) == ([(t1, -1), (t3, 1)], t3/t1, 1, 0)
    # t2 == exp(Integral(exp(x**2))) does not either
    DE = DifferentialExtension.manual([P(1, x), P(2*x*t1, t1), P(t1*t2, t2)], exts=['exp', None],
                                      extargs=[x**2, None])
    assert is_deriv_k(P(t2, t2), P(1, t2), DE) is None
    assert is_log_deriv_k_t_radical(P(x**2, t2), P(1, t2), DE) == ([(t1, 1)], t1, 1, 0)
    # the arguments found by in-field integration: log(x) and exp(x)
    # labeled without DE.extargs, log(x**2) without a label
    DE = DifferentialExtension.manual([P(1, x), P(1/x, t1), P(t2, t2)], exts=['log', 'exp'])
    assert is_deriv_k(P(x**2*t2**3, t2), P(1, t2), DE) == ([(t1, 2), (x, 3)], 2*t1 + 3*x, 1)
    assert is_log_deriv_k_t_radical(P(x + 2*t1, t2), P(1, t2), DE) == ([(x, 2), (t2, 1)], t2*x**2, 1, 0)
    DE = DifferentialExtension.manual([P(1, x), P(2/x, t1)])
    assert is_deriv_k(P(x, t1), P(1, t1), DE) == ([(t1, Rational(1, 2))], t1/2, 1)
    assert is_log_deriv_k_t_radical(P(t1, t1), P(4, t1), DE) == ([(x**2, 1)], x**2, 4, 0)
    # undecided: atan(x) unlabeled, and the theorems of the tangents
    DE = DifferentialExtension.manual([P(1, x), P(1/(x**2 + 1), t1)])
    raises(NotImplementedError, lambda: is_deriv_k(P(t1, t1), P(1, t1), DE))
    raises(NotImplementedError, lambda: is_deriv_k_atan(P(t1, t1), P(1, t1), DE))
    raises(NotImplementedError, lambda: is_log_deriv_k_t_radical_tan(P(t1, t1), P(1, t1), DE))


# ---------------------------------------------------------------------
# tan(...) in the field through the exponentials of the tower (sqrt(-1)
# in the field): they raised NotImplementedError

from sympy_extras.integrals.risch.prde import exp_radical_tangents, tangent_terms  # noqa: E402


def test_tangents_through_exponentials() -> None:
    DE = DifferentialExtension.manual([P(1, x), P(I*t1, t1)], exts=['exp'], extargs=[I*x])
    # tan(x) == tan(2*(x/2)), tan(x/2) == -I*(exp(I*x) - 1)/(exp(I*x) + 1)
    assert is_log_deriv_k_t_radical_tan(P(x, t1), P(1, t1), DE) == ([(x/2, 2)], x, 1, 0)
    assert tangent_terms(P(x, t1), P(1, t1), DE) == ([(-I*(t1 - 1)/(t1 + 1), Fraction(2))], 0)
    # tan(-I*x/2) == -I*tanh(x/2) over QQ(I)(x, exp(x))
    DE = DifferentialExtension.manual([P(1, x), P(t1, t1)], exts=['exp'], extargs=[x])
    assert tangent_terms(P(-I*x/2, t1), P(1, t1), DE) == ([(-I*(t1 - 1)/(t1 + 1), Fraction(1))], 0)
    # exp(I*x) over QQ(I)(x, tan(x)) is a square root, a rational function
    # of tan(x/2)
    DE = DifferentialExtension.manual([P(1, x), P(1 + t1**2, t1)], exts=['tan'], extargs=[x])
    assert exp_radical_tangents(P(I*x, t1), P(1, t1), DE) == [(1, 2)]
    assert exp_radical_tangents(P(2*I*x, t1), P(1, t1), DE) == []


def test_risch_integrate_tangents_and_exponentials() -> None:
    # with rewrite_complex=False the tower had tan(x) and then exp(I*x)
    # (algebraic of degree 2: "Cannot integrate over algebraic
    # extensions"), or exp(I*x) and then tan(x)
    for f in [tan(x)*exp(I*x), exp(I*x)*tan(x)**2, tan(x) + exp(I*x), tan(x)*exp(I*x/2),
              tan(2*x)*exp(I*x)]:
        for first in ('log', 'exp'):
            check_antiderivative(risch_integrate(f, x, rewrite_complex=False, handle_first=first), f)
    for f in [tan(x)*exp(2*I*x), tan(x/2) + exp(I*x)]:
        check_antiderivative(risch_integrate(f, x, rewrite_complex=False, handle_first='exp'), f)


def test_field_factors_over_qq() -> None:
    # without an algebraic number the number field layer refused
    # ("no algebraic coefficients"): the factors over QQ
    from sympy_extras.integrals.risch.logderivative import field_factors
    assert field_factors(2*x**2 - 2) == (2, [(x - 1, 1), (x + 1, 1)])
    assert field_factors(x**2 + pi**2) == (1, [(x**2 + pi**2, 1)])
