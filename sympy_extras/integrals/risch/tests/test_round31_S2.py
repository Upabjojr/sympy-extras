"""Logarithmic integrals (Cherry's procedure), integration round 31
(2026-12-30), task S2 (:mod:`..logarithmic_integrals`).

The module is new: before it, ``risch_integrate`` left all these integrals
unevaluated, proved nonelementary or not decided, and no function decided
whether an antiderivative in elementary functions and ``Ei``/``li`` exists.
Each antiderivative is checked by differentiation, evaluated with mpmath at
real, negative and complex points; each "none" verdict rests on the theorem
of Singer, Saunders and Caviness (SIAM J. Comput. 14, 1985) with the
candidates of Cherry (SIAM J. Comput. 15, 1986) at every level of the
tower, as the comments say."""
from __future__ import annotations

from typing import Final

from sympy_extras.core import E, I, Rational
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import atan, cos, cosh, exp, log, sin, sinh, tan
from sympy_extras.functions.special.error_functions import Chi, Ci, Ei, Shi, Si, li
from sympy_extras.integrals.indefinite import is_antiderivative
from sympy_extras.integrals.risch.logarithmic_integrals import LiIntegral, li_antiderivative, li_integrate

x = Symbol('x')
a = Symbol('a')

_POINTS: Final[list[Expr]] = [Rational(7, 10), Rational(23, 10), Rational(-13, 10), Rational(-1, 5),
                              Rational(3, 10) + Rational(9, 10)*I, Rational(-6, 10) - Rational(11, 10)*I,
                              Rational(5, 2) + I/3, -4 + I/5]


def _value(e: Expr, point: Expr) -> complex:
    found = numeric_value(e.subs(x, point), 100)
    assert found is not None, (e, point)
    return complex(found)


def _is_antiderivative(F: Expr, f: Expr) -> bool:
    """``F' == f`` at the points (the derivative symbolic, the values by
    mpmath at 100 bits)."""
    d = diff(F, x) - f
    for p in _POINTS:
        if abs(_value(d, p)) > 1e-15*(1 + abs(_value(f, p))):
            return False
    return True


def _found(f: Expr) -> Expr:
    """The antiderivative of ``f`` in logarithmic integrals, checked."""
    result = li_integrate(f, x)
    assert isinstance(result, LiIntegral)
    assert result.verdict == 'found', (f, result)
    F = result.antiderivative
    assert F is not None
    assert _is_antiderivative(F, f), (f, F)
    return F


def _none(f: Expr) -> None:
    """``f`` proved to have no antiderivative in elementary functions and
    logarithmic integrals."""
    result = li_integrate(f, x)
    assert result.verdict == 'none', (f, result)
    assert result.antiderivative is None
    assert 'Singer, Saunders and Caviness' in result.reason
    assert li_antiderivative(f, x) is None


def test_exponential_integrals() -> None:
    # (the task's examples; risch_integrate leaves them unevaluated)
    assert _found(exp(x)/x) == Ei(x)
    assert _found(exp(x)/x**2) == Ei(x) - exp(x)/x
    assert _found(exp(2*x)/(x + 1)) == exp(-2)*Ei(2*x + 2)
    assert _found(exp(x)*log(x)) == exp(x)*log(x) - Ei(x)
    assert _found(exp(exp(x))) == Ei(exp(x))
    assert _found(exp(x)/(x*(x + 1))) == Ei(x) - exp(-1)*Ei(x + 1)
    assert _found(x*exp(x**2)/(x**2 + 2)) == exp(-2)*Ei(x**2 + 2)/2
    assert _found(exp(x**2 + x)/(2*x + 1)) == exp(Rational(-1, 4))*Ei(x**2 + x + Rational(1, 4))/4
    assert _found(2**x/x) == Ei(x*log(2))


def test_zero_at_infinity() -> None:
    # u + b == 1/x + 0 has no finite zero: the term Ei(1/x) has its "pole"
    # at x == oo; exp(x/(x + 1))/(x + 1) was answered 'none' before the
    # zero at infinity (b == -u(oo) == -1) was among the candidates
    assert _found(exp(1/x)) == x*exp(1/x) - Ei(1/x)
    assert _found(exp(x/(x + 1))/(x + 1)) == -E*Ei(x/(x + 1) - 1)


def test_logarithmic_integrals() -> None:
    assert _found(1/log(x)) == li(x)
    assert _found(x/log(x)) == Ei(2*log(x))
    assert _found(1/log(x)**2) == -x/log(x) + li(x)
    assert _found(1/log(x + 1)) == li(x + 1)
    assert _found(1/(log(x) + 1)) == exp(-1)*Ei(log(x) + 1)
    assert _found(log(log(x))) == x*log(log(x)) - li(x)
    assert _found(x**2/log(x)**3) == (-3*x**3*log(x) - x**3)/(2*log(x)**2) + 9*Ei(3*log(x))/2
    # log(x**2) is the monomial: exp(log(x**2)/2) == x up to the locally
    # constant x/sqrt(x**2)
    _found(1/log(x**2))
    # roots of the denominator over QQ(sqrt(2)) and QQ(I)
    _found(1/(log(x)**2 - 2))
    _found(1/(log(x)**2 + 1))


def test_mixed_towers() -> None:
    # z == x + log(x), exp(z) == x*exp(x)
    assert _found((x + 1)*exp(x)/(x + log(x))) == Ei(x + log(x))
    # exp(z) == x*exp(-x): the constant x*exp(-x)*exp(x - log(x)) is 1
    assert _found(exp(-x)*(1 - x)/(log(x) - x)) == Ei(-x + log(x))
    assert _found(1/log(x) + exp(x)/x**3) == Ei(x)/2 + li(x) + (-x - 1)*exp(x)/(2*x**2)
    # an exponential over an exponential (not a decision: a candidate of
    # the zeros of u at the poles of the coefficient)
    assert _found(exp(x)*exp(exp(x))/(exp(x) + 1)) == exp(-1)*Ei(exp(x) + 1)


def test_real_forms() -> None:
    assert _found(sin(x)/x) == Si(x)
    assert _found(cos(x)/x) == Ci(x)
    assert _found(sinh(x)/x) == Shi(x)
    assert _found(cosh(x)/x) == Chi(x)
    assert _found(sin(x)/x**2) == Ci(x) - sin(x)/x
    assert _found(cos(x)**3/x) == 3*Ci(x)/4 + Ci(3*x)/4
    assert _found(sin(x)**2/x) == log(x)/2 - Ci(2*x)/2
    assert _found(log(x)*sin(2*x)) == -log(x)*cos(2*x)/2 + Ci(2*x)/2


def test_complex_arguments() -> None:
    # documented decision: real integrands whose antiderivative needs Ei of
    # complex arguments get it (a sum of conjugates)
    F = _found(exp(x)/(x**2 + 1))
    assert F == I*exp(-I)*Ei(x + I)/2 - I*exp(I)*Ei(x - I)/2
    # roots of an irreducible cubic: a RootSum over them
    f = exp(x)/(x**3 + x + 1)
    result = li_integrate(f, x)
    assert result.verdict == 'found' and result.antiderivative is not None
    assert is_antiderivative(result.antiderivative, f, x) is True


def test_proved_none() -> None:
    # The theorem of Singer, Saunders and Caviness: an antiderivative in
    # elementary functions and logarithmic integrals exists if and only if
    # f == Dv + Sum(c*Du/u) + Sum(d*Dw/z), Dz == Dw/w, with v, u, w, z in the
    # field of f.  Over the logarithm on top of the tower the candidates z
    # are found from the residues (complete over any field); over an
    # exponential of a rational function, from the zeros of u + b at the
    # poles of the coefficients and at infinity (complete over C(x)).
    # exp(x)/log(x): the residue x*exp(x) at log(x) == 0 is no constant
    # plus a Laurent polynomial in x with constant coefficients
    _none(exp(x)/log(x))
    _none(exp(x)/(x*log(x)))
    # log(x)/(x + 1): the dilogarithm; limited integration fails
    _none(log(x)/(x + 1))
    _none(log(x)/log(x + 1))
    # exp(x**2): no pole, u == x**2 has a pole at infinity: no candidate
    # (erfi is not a logarithmic integral)
    _none(exp(x**2))
    # residue 1/log(x) at log(log(x)) == 0
    _none(1/log(log(x)))
    # the residues at the normal poles over an exponential (the logarithmic
    # integrals are in the Laurent part)
    _none(tan(x)/x)
    _none(exp(x)/(x*exp(x) + 1))


def test_undecided() -> None:
    # an exponential over a logarithm: the candidates are not proved to be
    # all
    result = li_integrate(x**x/log(x), x)
    assert result.verdict == 'undecided' and result.antiderivative is None
    # parameters: no 'none' (li(x) at a == 0); since integration round 32,
    # task PL, the generic answers are given with the cases of the special
    # values (test_round32_PL.py)
    result = li_integrate(exp(a*x)/log(x), x)
    assert result.verdict == 'undecided' and 'parameter' in result.reason
    # arc-tangents
    assert li_integrate(exp(x)*atan(x), x).verdict == 'undecided'
    assert li_antiderivative(exp(x)*atan(x), x) is None


def test_li_antiderivative() -> None:
    assert li_antiderivative(exp(x)/x, x) == Ei(x)
    assert li_antiderivative(exp(x)/log(x), x) is None
