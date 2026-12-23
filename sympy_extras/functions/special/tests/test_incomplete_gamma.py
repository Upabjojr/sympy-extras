"""The typed lowergamma, uppergamma, expint and Ei against SymPy (the
oracle), compared without letting SymPy re-evaluate the results."""
from __future__ import annotations

import itertools

import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import nan
from sympy_extras.functions import Ei, expint, lowergamma, uppergamma

x = Symbol('x')
p = Symbol('p', positive=True)
n = Symbol('n', integer=True)
a = Symbol('a')


def orders() -> list[Expr]:
    return [Integer(0), Integer(1), Integer(2), Integer(4), Integer(-1), Integer(-3), Rational(1, 2), Rational(5, 2),
            Rational(-1, 2), Rational(-5, 2), Rational(1, 3), n, a, p, I]


def points() -> list[Expr]:
    return [Integer(0), Integer(1), Integer(3), oo, -oo, nan, x, p, -p, 2*x, I]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def test_values_match_sympy() -> None:
    different = []
    for nu, z in itertools.product(orders(), points()):
        snu, sz = sympy_value(nu), sympy_value(z)
        for ours, theirs in [(lowergamma(nu, z), sympy.lowergamma(snu, sz)),
                             (uppergamma(nu, z), sympy.uppergamma(snu, sz)), (expint(nu, z), sympy.expint(snu, sz))]:
            if z == 0 and nu != 1 and ours == 1/(nu - 1):
                continue  # expint(nu, 0), for which SymPy has no value or nan, see test_expint_at_zero
            if theirs.func == sympy.lowergamma and str(ours) == 'zoo' and snu.is_integer and snu.is_nonpositive:
                continue  # a pole, which SymPy leaves, see test_lowergamma_at_its_poles
            if theirs.func != sympy.expint and z == 0 and nu.is_positive is not True and str(theirs) == '0':
                # sympy/sympy#31281 (G8): 0 for a positive real part of nu only
                assert str(ours) == 'zoo' or str(ours) == 'lowergamma(%s, 0)' % nu, nu
                continue
            if str(to_sympy(ours, evaluate=False)) != str(theirs):
                different.append((str(ours), str(theirs)))
    for z in points():
        if str(to_sympy(Ei(z), evaluate=False)) != str(sympy.Ei(sympy_value(z))):
            different.append((str(Ei(z)), str(sympy.Ei(sympy_value(z)))))
    assert not different, different[:20]


def test_derivatives_and_numbers() -> None:
    sx, sa = sympy.Symbol('x'), sympy.Symbol('a')
    for ours, theirs in [(lowergamma(a, x**2), sympy.lowergamma(sa, sx**2)), (uppergamma(a, x), sympy.uppergamma(sa, sx)),
                         (expint(a, x), sympy.expint(sa, sx)), (Ei(x**2), sympy.Ei(sx**2))]:
        assert str(to_sympy(ours.diff(x), evaluate=False)) == str(theirs.diff(sx)), ours
    for e, s in [(lowergamma(Rational(1, 3), x).subs(x, Integer(2)), sympy.lowergamma(sympy.Rational(1, 3), 2)),
                 (uppergamma(Rational(1, 3), x).subs(x, Integer(2)), sympy.uppergamma(sympy.Rational(1, 3), 2)),
                 (expint(Rational(1, 3), x).subs(x, Integer(2)), sympy.expint(sympy.Rational(1, 3), 2)),
                 (Ei(x).subs(x, Integer(-2)), sympy.Ei(-2)), (Ei(x).subs(x, 1 + I), sympy.Ei(1 + sympy.I))]:
        assert abs(complex(sympy_value(e.evalf(20))) - complex(sympy.N(s, 20))) < 1e-14, e


def test_branch_factors_of_polar_arguments_match_sympy() -> None:
    import sympy
    from sympy import I as sI, Rational as R, exp_polar as E, pi as sP
    from sympy_extras.interop import to_sympy
    from sympy_extras.interop import expr_from_sympy
    from sympy_extras.functions import lowergamma, uppergamma
    z, a = sympy.symbols('z a')
    p = sympy.Symbol('p', positive=True)
    points = [z, z*E(sI*sP), z*E(2*sI*sP), z*E(-2*sI*sP), z*E(4*sI*sP), p*E(sI*sP/2), z*E(3*sI*sP), 2*E(2*sI*sP)]
    for ours, theirs in [(lowergamma, sympy.lowergamma), (uppergamma, sympy.uppergamma)]:
        for s in [R(1), R(2), R(1, 2), R(1, 3), R(0), R(-1), R(-2), R(-3, 2), a]:
            for x in points:
                got = str(to_sympy(ours(expr_from_sympy(s), expr_from_sympy(x)), evaluate=False))
                if ours is lowergamma and x.is_number and s.is_integer and s.is_nonpositive:
                    # (a pole, which SymPy leaves: see test_lowergamma_at_its_poles)
                    assert got == 'zoo', (s, x)
                    continue
                assert got == str(theirs(s, x)), (theirs.__name__, s, x)


def test_values_of_the_closed_forms_at_half_integers_keep_their_digits() -> None:
    # sympy/sympy#31275 V102: lowergamma(77/2, 6) is C*sqrt(pi)*(erf(sqrt(6)) - K*sqrt(6)*exp(-6)/sqrt(pi)),
    # a difference of two numbers equal to 18 digits; evalf did not raise its working precision and gave
    # 6.90074195764270e+25 (5 right digits), and 68993824145846799463176852.9389 for 30 digits
    import mpmath
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import LowerGamma
    h = Rational(77, 2)
    with mpmath.workdps(50):
        s = mpmath.mpf(77)/2
        lower = mpmath.gammainc(s, 0, 6)
        upper = mpmath.gammainc(s, 6, mpmath.inf)
        upper_negative = mpmath.gammainc(-s, 6, mpmath.inf)
        lower_negative = mpmath.gamma(-s) - upper_negative
        expected = [(lowergamma(h, 6), lower), (uppergamma(h, 6), upper), (uppergamma(-h, 6), upper_negative),
                    (lowergamma(-h, 6), lower_negative), (LowerGamma(h, Integer(6)), lower)]
        for e, value in expected:
            for digits in (15, 30):
                found = e.evalf(digits)
                with mpmath.workdps(digits + 10):
                    assert abs(mpmath.mpf(str(found)) - value) <= abs(value)*mpmath.mpf(10)**(2 - digits), (e, digits)
    assert abs(to_complex(lowergamma(h, 6)) - 6.89938241458468e+25) < 1e12


def test_lower_gamma_at_a_negative_argument() -> None:
    import mpmath
    from sympy_extras.core.evalf import numeric_value
    # the bug: mpmath's gammainc(63/5, 0, -1) recursed without end (between
    # gammainc and _gamma3, mpmath 1.3.0; SymPy's
    # lowergamma(Rational(63, 5), -1).evalf() hangs the same way): the value
    # of lowergamma at a negative argument hung the closed forms of the
    # summation. The oracle: the integral of t**(s - 1)*exp(-t) from 0 to z
    # integrated termwise, z**s times the sum of (-z)**k/(k!*(s + k))
    for s, z in [(Rational(63, 5), Integer(-1)), (Rational(1, 2), Integer(-3)), (Rational(7, 3), Rational(-1, 2)),
                 (Integer(4), Integer(-2))]:
        value = numeric_value(lowergamma(s, z), 80)
        assert value is not None
        with mpmath.workdps(30):
            sv, zv = mpmath.mpf(s.p)/s.q, mpmath.mpf(z.p)/z.q
            expected = mpmath.power(mpmath.mpc(zv), sv)*mpmath.fsum((-zv)**k/(mpmath.factorial(k)*(sv + k))
                                                                     for k in range(120))
            assert abs(value - expected) < mpmath.mpf(10)**-20*max(1, abs(expected)), (s, z)
    # a pole of the function: no value
    assert numeric_value(lowergamma(Integer(-2), Integer(-1)), 53) is None


def test_lowergamma_at_its_poles() -> None:
    # the bug: lowergamma(0, 1) was left as it is, and 0*lowergamma(0, 1) was 0; it is infinite (mpmath's
    # gammainc(0, 0, 1) is +inf), the term x**0/0 of the series at every x != 0 (SymPy leaves it too)
    from sympy_extras.core import Integer as Integer_, Symbol as Symbol_
    from sympy_extras.core.numbers import ComplexInfinity, nan as nan_
    from sympy_extras.functions import lowergamma as lowergamma_
    assert isinstance(lowergamma_(Integer_(0), Integer_(1)), ComplexInfinity)
    assert isinstance(lowergamma_(Integer_(-2), Integer_(3)), ComplexInfinity)
    assert Integer_(0)*lowergamma_(Integer_(0), Integer_(1)) == nan_
    # (0 before sympy/sympy#31281, G8: the first term z**a/a has no finite value at a = 0)
    assert isinstance(lowergamma_(Integer_(0), Integer_(0)), ComplexInfinity)
    assert not isinstance(lowergamma_(Integer_(0), Symbol_('x')), ComplexInfinity)
