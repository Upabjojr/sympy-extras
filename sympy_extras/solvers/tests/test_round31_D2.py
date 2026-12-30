"""Integration round 31, task D2: second order linear equations solved by
Gauss's hypergeometric function of a rational function of degree > 1
(:mod:`sympy_extras.solvers.hypergeometric_pullbacks`).

Every solution is checked numerically (the equation at real positive,
real negative and complex points, through mpmath's values and numerical
derivatives of the solution) and exactly (``solves_by_special_odes``: the
derivatives of ``hyper`` by its own equation), and every pullback found by
its invariant, exactly. On the code before the round the
equations of degree > 1 had no solution in special functions
(``special_solutions`` returned ``None``: it knows Möbius and symmetric
quadratic changes of variable only).
"""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras.core import Function, I, Integer, Rational, Symbol, sqrt
from sympy_extras.core.add import Add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import Mul
from sympy_extras.core.numbers import ImaginaryUnit
from sympy_extras.core.power import Pow
from sympy_extras.functions.elementary.exponential import Exp, exp
from sympy_extras.functions.special.elliptic_integrals import EllipticK
from sympy_extras.functions.special.hyper import Hyper, hyper
from sympy_extras.polys.polytools import cancel
from sympy_extras.solvers.hypergeometric_pullbacks import (HypergeometricPullback, hypergeometric_pullback,
                                                           hypergeometric_pullback_solutions, pullback_invariant)
from sympy_extras.solvers.special_check import solves_by_special_odes

x = Symbol('x')
_POINTS: tuple[Expr, ...] = (Rational(1, 10), Rational(-1, 10), Rational(1, 7) + I/5, Rational(-1, 9) + I/7)


def _gauss_equation(f: Expr, a: Expr, b: Expr, c: Expr) -> tuple[Expr, Expr, Expr]:
    """The coefficients of the equation of ``2F1(a, b; c; f(x))``: with
    ``F'' = (a b F - (c - (a + b + 1) t) F')/(t (1 - t))``, ``y = F(f)``."""
    fp, fpp = f.diff(x), f.diff(x, 2)
    return (f*(1 - f)*fp, fp**2*(c - (a + b + 1)*f) - f*(1 - f)*fpp, -a*b*fp**3)


def _mp_value(e: Expr, t: mpmath.mpc) -> mpmath.mpc:
    """The value of ``e`` at ``x = t`` computed by mpmath (principal
    branches, as ``evalf``)."""
    if e == x:
        return t
    if isinstance(e, Rational):
        return mpmath.mpf(int(e.p))/int(e.q)
    if isinstance(e, ImaginaryUnit):
        return mpmath.mpc(0, 1)
    if isinstance(e, Add):
        return mpmath.fsum([_mp_value(a, t) for a in e.args])
    if isinstance(e, Mul):
        return mpmath.fprod([_mp_value(a, t) for a in e.args])
    if isinstance(e, Pow):
        return mpmath.power(_mp_value(e.base, t), _mp_value(e.exp, t))
    if isinstance(e, Exp):
        return mpmath.exp(_mp_value(e.args[0], t))
    if isinstance(e, Hyper):
        return mpmath.hyper([_mp_value(a, t) for a in e.ap], [_mp_value(b, t) for b in e.bq],
                            _mp_value(e.argument, t))
    if isinstance(e, EllipticK):
        return mpmath.ellipk(_mp_value(e.args[0], t))
    raise TypeError("no mpmath value for %s" % (e,))


def _residual(coefficients: tuple[Expr, Expr, Expr], y: Expr, points: Sequence[Expr] = _POINTS) -> float:
    """The largest relative value of ``A y'' + B y' + C y`` at the points,
    with mpmath's values and numerical derivatives of ``y``."""
    worst = 0.0
    with mpmath.workdps(40):
        for p in points:
            t = mpmath.mpc(_mp_value(p, mpmath.mpc(0)))
            A, B, C = (_mp_value(c, t) for c in coefficients)
            d0, d1, d2 = (mpmath.diff(lambda u: _mp_value(y, u), t, n) for n in range(3))
            scale = abs(A*d2) + abs(B*d1) + abs(C*d0)
            worst = max(worst, float(abs(A*d2 + B*d1 + C*d0)/scale))
    return worst


def _solved(coefficients: tuple[Expr, Expr, Expr], points: Sequence[Expr] = _POINTS,
            max_degree: int = 6) -> list[Expr]:
    A, B, C = coefficients
    found = hypergeometric_pullback_solutions(A, B, C, x, max_degree=max_degree)
    assert found is not None and len(found) == 2, found
    u = Function('u')(x)
    for y in found:
        assert _residual(coefficients, y, points) < 1e-25, y
        # and exactly, by the differential equations of the functions
        assert solves_by_special_odes(A*u.diff(x, 2) + B*u.diff(x) + C*u, u, y), y
    # independent: the Wronskian does not vanish at a point
    y1, y2 = found
    with mpmath.workdps(40):
        t = mpmath.mpc(_mp_value(points[0], mpmath.mpc(0)))
        w = _mp_value(y1, t)*mpmath.diff(lambda u: _mp_value(y2, u), t) - \
            _mp_value(y2, t)*mpmath.diff(lambda u: _mp_value(y1, u), t)
        assert abs(w) > 1e-10, found
    return found


def test_cubic_transformation() -> None:
    # 2F1(1/3, 2/3; 1; x**2 (3 - 2 x)): four logarithmic singular points
    # (0, 3/2, 1, -1/2); no Möbius transformation makes it Gauss's
    # equation, and special_solutions answered None before it called this
    # module (the hook of the merge of round 31)
    from sympy_extras.solvers.special import special_solutions
    equation = _gauss_equation(x**2*(3 - 2*x), Rational(1, 3), Rational(2, 3), Integer(1))
    y = Function('y')(x)
    A, B, C = equation
    found = _solved(equation)
    assert special_solutions(A*y.diff(x, 2) + B*y.diff(x) + C*y, y) == found
    assert found[0] == hyper([Rational(1, 3), Rational(2, 3)], [Integer(1)], x**2*(3 - 2*x))


def test_mpmath_values_of_the_cubic_transformation() -> None:
    # the solution against mpmath's own hyp2f1, and the equation by
    # mpmath's numerical derivatives
    found = hypergeometric_pullback_solutions(x*(x - 1)*(2*x - 3)*(2*x + 1), (2*x - 1)*(8*x**2 - 8*x - 3),
                                              8*x*(x - 1), x)
    assert found is not None
    mpmath.mp.dps = 30

    def y(t: mpmath.mpc) -> mpmath.mpc:
        return mpmath.hyp2f1(mpmath.mpf(1)/3, mpmath.mpf(2)/3, 1, t**2*(3 - 2*t))
    for point in (Rational(1, 10), Rational(-1, 5), Rational(3, 20) + I/5):
        t = mpmath.mpc(complex(point.evalf(30)))
        value = complex(found[0].subs(x, point).evalf(30))
        assert abs(value - complex(y(t))) < 1e-20
        d0, d1, d2 = (mpmath.diff(y, t, n) for n in range(3))
        residual = t*(t - 1)*(2*t - 3)*(2*t + 1)*d2 + (2*t - 1)*(8*t**2 - 8*t - 3)*d1 + 8*t*(t - 1)*d0
        assert abs(residual) < 1e-15


def test_quadratic_transformation_elliptic() -> None:
    # 2F1(1/2, 1/2; 1; 4 x (1 - x)), written with the complete elliptic integral
    found = _solved((x*(x - 1)*(2*x - 1), 6*x**2 - 6*x + 1, 2*x - 1))
    assert str(found[0]) == 'elliptic_k(4*x*(1 - x))'


def test_hesse_periods() -> None:
    # the periods of Hesse's cubics x**3 + y**3 + z**3 = 3 t x y z
    found = _solved((1 - x**3, -3*x**2, -x))
    assert found[0] == hyper([Rational(1, 3), Rational(1, 3)], [Rational(2, 3)], x**3)


def _zagier(a: int, b: int, c: int) -> tuple[Expr, Expr, Expr]:
    """``theta**2 - x (a theta**2 + a theta + b) + c x**2 (theta + 1)**2``
    with ``theta = x d/dx``, divided by ``x``."""
    return (x*(1 - a*x + c*x**2), 1 - 2*a*x + 3*c*x**2, -b + c*x)


def test_period_equations_of_elliptic_families() -> None:
    # Zagier's sporadic Apéry-like equations (four singular points, all
    # logarithmic): the periods of the families of elliptic curves of
    # Franel's numbers (A), and of the cases B, C, E, F, are 2F1 of
    # pullbacks of degree 2 and 3
    franel = _solved(_zagier(7, 2, -8))
    assert franel[0] == hyper([Rational(1, 3), Rational(2, 3)], [Integer(1)], 27*x/(4*x + 1)**3)/(4*x + 1)
    for a, b, c in ((9, 3, 27), (10, 3, 9), (12, 4, 32), (17, 6, 72)):
        _solved(_zagier(a, b, c))
    # Apéry's equation for zeta(2) (D, the monodromy group Gamma_1(5)) is
    # a pullback of degree 12 only
    assert hypergeometric_pullback_solutions(*_zagier(11, 3, -1), x) is None


def test_imaginary_exponent_difference() -> None:
    # exponent differences sqrt(-1/7) at 1 and -1: the test of reducibility
    # took a real square root of the negative square (ValueError)
    _solved((x**2*(x - 1)**2*(x + 1)**2, Integer(0), x**2 + Rational(1, 7)))


def test_quotient_method() -> None:
    # f = x**4/(4 x - 3) over the exponent differences (1/7, 1/2, 1/3):
    # the fibres of 1 and oo have points which are not singular (index 2
    # and 3), so f is found by the quotient of the formal solutions at 0,
    # up to the constant C of the vanishing minors
    equation = _gauss_equation(x**4/(4*x - 3), Rational(29, 84), Rational(1, 84), Rational(6, 7))
    found = _solved(equation)
    arguments = {h.argument for y in found for h in y.atoms(Hyper) if isinstance(h, Hyper)}
    assert len(arguments) == 1
    argument = arguments.pop()
    assert cancel(argument - x**4/(4*x - 3)) == 0


def test_irrational_exponent_difference() -> None:
    # exponent difference sqrt(3) at infinity
    s = sqrt(3)
    _solved(_gauss_equation(x**2, Rational(1, 2) - s/2, Rational(1, 2) + s/2, Integer(1)))


def test_degree_six() -> None:
    # the composition of x**2 (3 - 2 x) and x**2: an apparent singularity
    # at infinity (exponent difference 2)
    found = _solved(_gauss_equation(x**4*(3 - 2*x**2), Rational(1, 3), Rational(2, 3), Integer(1)))
    assert found[0] == hyper([Rational(1, 3), Rational(2, 3)], [Integer(1)], x**4*(3 - 2*x**2))


def test_exponential_and_radical_factors() -> None:
    # y = (x + 1)**(1/3) exp(x**2) 2F1(1/3, 2/3; 1; x**2 (3 - 2 x)):
    # the factor W comes from the logarithmic derivative
    A, B, C = _gauss_equation(x**2*(3 - 2*x), Rational(1, 3), Rational(2, 3), Integer(1))
    w = 2*x + Rational(1, 3)/(x + 1)
    equation = (A, B - 2*w*A, C - w*B + A*(w**2 - w.diff(x)))
    found = _solved(equation)
    assert found[0] == (x + 1)**Rational(1, 3)*exp(x**2)*hyper([Rational(1, 3), Rational(2, 3)], [Integer(1)],
                                                                 x**2*(3 - 2*x))


def test_known_quadratic_transformation() -> None:
    # DLMF 15.8.15 (the left side): 2F1(a, b; 2b; 4x/(1 + x)**2)
    a, b = Rational(1, 5), Rational(1, 3)
    _solved(_gauss_equation(4*x/(1 + x)**2, a, b, 2*b), points=(Rational(1, 10), Rational(1, 7) + I/5,
                                                                 Rational(1, 9) - I/7))


def test_reducible_pullback_of_a_dihedral_equation() -> None:
    # 2F1(1, 1/3; 2; x**2) is elementary (reducible monodromy), and its
    # equation is also the pullback of degree 4 of the dihedral Gauss
    # equation of exponent differences (1/2, 2/3, 1/2) (whose monodromy is
    # irreducible): the 2F1 solutions are right, Kovacic's algorithm gives
    # the elementary ones
    _solved(_gauss_equation(x**2, Integer(1), Rational(1, 3), Integer(2)))


def test_lower_degree_is_found_first() -> None:
    # 2F1(2/5, 1/15; 2/3; x**3) is also a pullback of degree 2 (a
    # quadratic transformation of exponent differences (1/2, 1/5, 1/10))
    found = _solved(_gauss_equation(x**3, Rational(2, 5), Rational(1, 15), Rational(2, 3)))
    r = pullback_invariant(x**3, (Rational(1, 3), Rational(1, 5), Rational(1, 3)), x)
    assert r is not None
    pullback = hypergeometric_pullback(r, x)
    assert pullback is not None
    assert max(_degree(h.argument) for y in found for h in y.atoms(Hyper) if isinstance(h, Hyper)) == 2
    assert _degree(pullback.f) == 2


def _degree(f: Expr) -> int:
    from sympy_extras.polys.polytools import Poly
    num, den = cancel(f).as_numer_denom()
    return max(Poly(num, x).degree(), Poly(den, x).degree())


def test_pullback_round_trip() -> None:
    for f, e in ((x**2*(3 - 2*x), (Integer(0), Integer(0), Rational(1, 3))),
                 ((x**2 + 1)/x, (Rational(1, 5), Rational(1, 4), Rational(1, 7))),
                 (x**4/(4*x - 3), (Rational(1, 7), Rational(1, 2), Rational(1, 3)))):
        r = pullback_invariant(f, e, x)
        assert r is not None
        found: Optional[HypergeometricPullback] = hypergeometric_pullback(r, x)
        assert found is not None, f
        # the invariant of the pullback found is r, exactly
        again = pullback_invariant(found.f, found.exponents, x)
        assert again is not None and cancel(again - r) == 0


def test_refusals() -> None:
    a = Symbol('a')
    # parameters
    assert hypergeometric_pullback_solutions(x*(1 - x), 1 - 2*x, a, x) is None
    # an irregular singular point (Airy)
    assert hypergeometric_pullback_solutions(Integer(1), Integer(0), -x, x) is None
    # reducible monodromy (2F1(1, 1/3; 2; x) is elementary): Kovacic's algorithm
    assert hypergeometric_pullback_solutions(*_gauss_equation(x, Integer(1), Rational(1, 3), Integer(2)),
                                             x) is None
    # four singular points without a pullback of degree <= 3
    assert hypergeometric_pullback_solutions(x*(x - 1)*(x - 3), Integer(0), Integer(1), x, max_degree=3) is None
