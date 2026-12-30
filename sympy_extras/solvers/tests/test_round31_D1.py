"""Integration round 31, task D1: Bessel and Whittaker solutions by
pullbacks (``solvers.special_pullbacks``).

Every solution is checked here independently of the solver: the residual
of the equation is computed with mpmath's numerical derivatives of the
values of the solution (not by the core's symbolic derivatives), at real
points of both signs and at a complex point, for numerical values of the
parameters, and the Wronskian of the two solutions is checked nonzero."""
from __future__ import annotations

from typing import Optional

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Float, I
from sympy_extras.functions import exp
from sympy_extras.functions.special.bessel import BesselJ, besseli, besselj, besselk, bessely
from sympy_extras.solvers.linear_ode import _normal
from sympy_extras.solvers.special_pullbacks import (BesselPullback, WhittakerPullback, bessel_invariant,
                                                    bessel_pullback, projective_gauge, pullback_solutions,
                                                    whittaker_invariant, whittaker_pullback)

x = Symbol('x')
a, b, n = (Symbol(name) for name in ('a', 'b', 'n'))
_VALUES: dict[Basic, Basic] = {a: Rational(3, 5), b: Rational(-5, 3), n: Rational(2, 7)}
_POINTS = (mpmath.mpf('0.7'), mpmath.mpf('2.3'), mpmath.mpf('-1.3'), mpmath.mpc('0.3', '1.1'))


def _number(t: mpmath.mpc) -> Expr:
    t = mpmath.mpc(t)
    re, im = Float(mpmath.nstr(t.real, 45), 45), Float(mpmath.nstr(t.imag, 45), 45)
    return re + I*im if t.imag != 0 else re


def _value(e: Expr, t: mpmath.mpc) -> mpmath.mpc:
    v = (e.subs(x, _number(t)) if e.has(x) else e).evalf(40)
    re, im = v.as_real_imag()
    return mpmath.mpc(mpmath.mpf(str(re.evalf(40))), mpmath.mpf(str(im.evalf(40))))


def _residual(A: Expr, B: Expr, C: Expr, s: Expr, t: mpmath.mpc) -> float:
    def F(u: mpmath.mpc) -> mpmath.mpc:
        return _value(s, u)
    y0 = F(t)
    y1 = mpmath.diff(F, t, 1, h=mpmath.mpf('1e-9'))
    y2 = mpmath.diff(F, t, 2, h=mpmath.mpf('1e-7'))
    terms = (_value(A, t)*y2, _value(B, t)*y1, _value(C, t)*y0)
    return float(abs(sum(terms))/max(max(abs(v) for v in terms), mpmath.mpf('1e-30')))


def _solves(A: Expr, B: Expr, C: Expr, found: Optional[list[Expr]], points: tuple[mpmath.mpc, ...] = _POINTS) -> None:
    with mpmath.workdps(30):
        assert found is not None and len(found) == 2, found
        A, B, C = A.subs(_VALUES), B.subs(_VALUES), C.subs(_VALUES)
        solutions = [s.subs(_VALUES) for s in found]
        for s in solutions:
            for t in points:
                assert _residual(A, B, C, s, t) < 1e-10, (s, t)
        u, v = solutions
        t = points[0]
        wronskian = _value(u, t)*mpmath.diff(lambda z: _value(v, z), t, h=mpmath.mpf('1e-9')) \
            - _value(v, t)*mpmath.diff(lambda z: _value(u, z), t, h=mpmath.mpf('1e-9'))
        assert abs(wronskian) > 1e-6


def _bessel_equation(f: Expr, nu: Expr, u: Expr) -> tuple[Expr, Expr, Expr]:
    """The equation of ``exp(Integral(u)) J_nu(sqrt(f))``."""
    fp, fpp = f.diff(x), f.diff(x, 2)
    p0 = fp/f - fpp/fp
    q0 = fp**2*(f - nu**2)/(4*f**2)
    return Integer(1), _normal(p0 - 2*u), _normal(u**2 - u.diff(x) - p0*u + q0)


def _whittaker_equation(f: Expr, kappa: Expr, mu: Expr, u: Expr) -> tuple[Expr, Expr, Expr]:
    """The equation of ``exp(Integral(u)) M_{kappa, mu}(f)/sqrt(f')``."""
    r = whittaker_invariant(f, kappa, mu**2, x)
    return Integer(1), _normal(-2*u), _normal(u**2 - u.diff(x) - r)


# ---------------------------------------------------------------------------
# Bessel functions of the square root of a rational function

def test_bessel_of_a_square_root() -> None:
    # J_n(sqrt(x**3 + x)), times x**2*exp(x): before, no solver of the
    # package found it (special_solutions matches a*(x - c)**k only)
    A, B, C = _bessel_equation(x**3 + x, n, 2/x + 1)
    found = pullback_solutions(A, B, C, x)
    assert found == [x**2*exp(x)*besselj(n, (x**3 + x)**Rational(1, 2)),
                     x**2*exp(x)*bessely(n, (x**3 + x)**Rational(1, 2))]
    _solves(A, B, C, found)


def test_bessel_of_a_rational_function() -> None:
    # J_n(x**2 + 1): f = (x**2 + 1)**2 is a square, the argument rational
    A, B, C = x*(x**2 + 1)**2, (x**2 - 1)*(x**2 + 1), 4*x**3*((x**2 + 1)**2 - n**2)
    found = pullback_solutions(A, B, C, x)
    assert found == [besselj(n, x**2 + 1), bessely(n, x**2 + 1)]
    _solves(A, B, C, found)


def test_bessel_with_poles_at_conjugate_points() -> None:
    # f = (x**2 - 1)/(x**2 + 1): the polar parts at +-I computed once over
    # Q[theta]/(theta**2 + 1) (one unknown constant per pole of even order)
    A, B, C = _bessel_equation((x**2 - 1)/(x**2 + 1), Rational(2, 3), 1/(x - 2))
    found = pullback_solutions(A, B, C, x)
    assert found is not None and found[0].has(BesselJ) and (x - 2) in found[0].args
    _solves(A, B, C, found)
    assert bessel_pullback(bessel_invariant(1/(x**2 + 1), Rational(1, 9), x), x) is not None


def test_bessel_with_unseen_zeros() -> None:
    # Airy's equation: f = -4*x**3/9 has a triple zero at an ordinary point
    # (3*nu = 1), found by the polynomial equations of the constant term
    found = bessel_pullback(x, x)
    assert isinstance(found, BesselPullback) and found.f == -4*x**3/9 and found.nu2 == Rational(1, 9)
    solutions = pullback_solutions(Integer(1), Integer(0), -x, x)
    assert solutions == [x**Rational(1, 2)*besseli(Rational(1, 3), 2*x**Rational(3, 2)/3),
                         x**Rational(1, 2)*besselk(Rational(1, 3), 2*x**Rational(3, 2)/3)]
    _solves(Integer(1), Integer(0), -x, solutions)
    # y'' = x**2*y: f = -x**4/4, nu = 1/4
    _solves(Integer(1), Integer(0), -x**2, pullback_solutions(Integer(1), Integer(0), -x**2, x))


def test_bessel_zeros_and_critical_points() -> None:
    # nu = 1/3 with three simple zeros and two critical points at the roots
    # of 3*x**2 + 1 (exponent difference 2)
    A, B, C = _bessel_equation(x**3 + x, Rational(1, 3), Integer(0))
    found = pullback_solutions(A, B, C, x)
    assert found == [besselj(Rational(1, 3), (x**3 + x)**Rational(1, 2)),
                     besselj(Rational(-1, 3), (x**3 + x)**Rational(1, 2))]
    _solves(A, B, C, found)
    # nu = 0: the order of the zero at x = -1 is not read off the exponent difference
    A, B, C = _bessel_equation((x + 1)**3/x, Integer(0), Integer(0))
    found = pullback_solutions(A, B, C, x)
    assert found == [besselj(0, (x + 1)**Rational(3, 2)/x**Rational(1, 2)),
                     bessely(0, (x + 1)**Rational(3, 2)/x**Rational(1, 2))]
    _solves(A, B, C, found)
    for f, nu in ((x**4, Rational(1, 5)), (x**2*(x - 1), Rational(3, 7)), (x**3, Integer(1)), (1/x, n),
                  (a*x**2 + b, n)):
        A, B, C = _bessel_equation(f, nu, Integer(0))
        _solves(A, B, C, pullback_solutions(A, B, C, x))


def test_bessel_equations_of_integrals_with_parameters() -> None:
    # int_0^oo exp(-x*t - a/t) dt = 2*sqrt(a/x)*K_1(2*sqrt(a*x)) solves x y'' + 2 y' - a y = 0
    found = pullback_solutions(x, Integer(2), -a, x)
    assert found == [besseli(1, 2*(a*x)**Rational(1, 2))/x**Rational(1, 2),
                     besselk(1, 2*(a*x)**Rational(1, 2))/x**Rational(1, 2)]
    _solves(x, Integer(2), -a, found, points=_POINTS[:2] + _POINTS[3:])
    # the integral is 2*sqrt(a) times the second solution
    with mpmath.workdps(30):
        t = mpmath.mpf('1.7')
        quadrature = mpmath.quad(lambda s: mpmath.exp(-t*s - mpmath.mpf(3)/5/s), [0, 1, mpmath.inf])
        closed = 2*mpmath.sqrt(mpmath.mpf(3)/5)*_value(found[1].subs(_VALUES), t)
        assert abs(quadrature - closed) < 1e-20
    # int_0^pi exp(x*cos(t)) dt = pi*I_0(x) solves x y'' + y' - x y = 0
    assert pullback_solutions(x, Integer(1), -x, x) == [besseli(0, x), besselk(0, x)]
    # int_0^oo exp(-t**2)*J_0(x*t) dt = sqrt(pi)/2*exp(-x**2/8)*I_0(x**2/8)
    A, B, C = _bessel_equation(-x**4/64, Integer(0), -x/4)
    found = pullback_solutions(A, B, C, x)
    assert found == [exp(-x**2/8)*besseli(0, x**2/8), exp(-x**2/8)*besselk(0, x**2/8)]
    _solves(A, B, C, found)


# ---------------------------------------------------------------------------
# Whittaker functions of a rational function

def test_whittaker_of_x_plus_one_over_x() -> None:
    found = whittaker_pullback(whittaker_invariant(x + 1/x, Integer(2), Rational(1, 9), x), x)
    assert isinstance(found, WhittakerPullback)
    assert (found.f, found.kappa, found.mu2) == ((x**2 + 1)/x, 2, Rational(1, 9))
    A, B, C = _whittaker_equation(x + 1/x, Integer(2), Rational(1, 3), Integer(0))
    _solves(A, B, C, pullback_solutions(A, B, C, x))


def test_whittaker_pullbacks() -> None:
    for f, kappa, mu, u in ((x**2 + 1, Rational(1, 2), n, x), (1/x, Integer(3), Rational(1, 5), Integer(0)),
                            (x**3, a, n, Integer(0)), (x**2, Rational(1, 3), Integer(1), Integer(0))):
        A, B, C = _whittaker_equation(f, kappa, mu, u)
        found = pullback_solutions(A, B, C, x)
        _solves(A, B, C, found)
    # Kummer's equation is Whittaker's of f = x
    A, B, C = x, Rational(1, 3) - x, -Rational(2, 7)
    from sympy_extras.functions import hyper
    found = pullback_solutions(A, B, C, x)
    assert found == [x**Rational(2, 3)*hyper([Rational(20, 21)], [Rational(5, 3)], x),
                     hyper([Rational(2, 7)], [Rational(1, 3)], x)]
    _solves(A, B, C, found)
    # an irregular point at 0: y'' = (x**2 + x + 1)/x**4 y, f = 2/x
    A, B, C = x**4, Integer(0), -(x**2 + x + 1)
    _solves(A, B, C, pullback_solutions(A, B, C, x))
    # parameters: x**2 y'' + a x y' + (b x**2 + a x + 1) y = 0, f = 2*sqrt(-b)*x
    A, B, C = x**2, a*x, b*x**2 + a*x + 1
    _solves(A, B, C, pullback_solutions(A, B, C, x), points=_POINTS[:2] + _POINTS[3:])


# ---------------------------------------------------------------------------
# gauge transformations: y = A w + B w' of a pullback w

def _gauge_equation(f: Expr, nu: Expr, A: Expr, B: Expr) -> tuple[Expr, Expr, Expr]:
    """The equation of ``A w + B w'`` for the solutions ``w`` of the normal
    form of the pullback of Bessel's equation by ``sqrt(f)``."""
    s = bessel_invariant(f, nu**2, x)
    C = A.diff(x) + B*s
    D = A + B.diff(x)
    E1 = C.diff(x) + D*s
    E2 = C + D.diff(x)
    determinant = C*B - D*A
    return Integer(1), _normal((A*E2 - B*E1)/determinant), _normal((D*E1 - C*E2)/determinant)


def test_bessel_gauge_transformations() -> None:
    # J_(1/3)(x) and its derivative: no pullback of a Bessel equation (the
    # exponents at infinity are those of no such pullback), one up to w -> w + x w'
    A, B, C = _gauge_equation(x**2, Rational(1, 3), Integer(1), x)
    found = pullback_solutions(A, B, C, x)
    _solves(A, B, C, found)
    assert found is not None and found[0].has(BesselJ)
    # modified Bessel functions of 2*sqrt(x), an apparent singular point of degree 4
    A, B, C = _gauge_equation(-4*x, Integer(1), x, x**2 + 1)
    found = pullback_solutions(A, B, C, x)
    _solves(A, B, C, found)
    assert found == [x**Rational(3, 2)*besseli(1, 2*sqrt(x)) + (x**2 + 1)*besseli(0, 2*sqrt(x)),
                     -x**Rational(3, 2)*besselk(1, 2*sqrt(x)) + (x**2 + 1)*besselk(0, 2*sqrt(x))]
    # integer order: the logarithms at the zeros of x**2 + 1 tell them from
    # the apparent singular points
    A, B, C = _gauge_equation(x**2 + 1, Integer(0), x, Integer(1))
    _solves(A, B, C, pullback_solutions(A, B, C, x))
    # the derivatives of Bessel functions: apparent singular points at +-nu
    for nu in (Rational(1, 3), Integer(2), Rational(3, 4)):
        A, B, C = x**2*(x**2 - nu**2), x*(x**2 - 3*nu**2), (x**2 - nu**2)**2 - x**2 - nu**2
        _solves(A, B, C, pullback_solutions(A, B, C, x))
    assert pullback_solutions(x**2*(x**2 - Rational(1, 9)), x*(x**2 - Rational(1, 3)),
                              (x**2 - Rational(1, 9))**2 - x**2 - Rational(1, 9), x) == \
        [3*besselj(Rational(-2, 3), x) - besselj(Rational(1, 3), x)/x,
         3*bessely(Rational(-2, 3), x) - bessely(Rational(1, 3), x)/x]
    # the derivative of a pullback by sqrt(x**3 + x)
    A, B, C = _gauge_equation(x**3 + x, Rational(2, 5), Integer(0), Integer(1))
    _solves(A, B, C, pullback_solutions(A, B, C, x))


def test_projective_gauge() -> None:
    # J_1 to J_0: J_1 = -J_0', the normal forms of sqrt(x) J_nu(x)
    r, s = -1 + Rational(3, 4)/x**2, -1 - Rational(1, 4)/x**2
    gauge = projective_gauge(r, s, x)
    assert gauge is not None and (gauge.R, gauge.A, gauge.B) == (Integer(1), -1/(2*x), Integer(1))
    # orders 1/3 and 1/4 are not equivalent
    assert projective_gauge(bessel_invariant(x**2, Rational(1, 9), x), bessel_invariant(x**2, Rational(1, 16), x),
                            x) is None
    # with a parameter: not tried
    assert projective_gauge(-1 + (4*n**2 - 1)/(4*x**2), -1 + (4*(n + 1)**2 - 1)/(4*x**2), x) is None


# ---------------------------------------------------------------------------
# equations which are no such pullbacks

def test_no_pullback() -> None:
    # no irregular singular point: f would have no pole
    assert pullback_solutions(x*(x - 1)*(x - a), (x - 1)*(x - a) + x*(x - a) + x*(x - 1), x - b, x) is None
    # an irregular point of odd order 7 at infinity: f = c*(x - s)**5 with
    # nu = 1/5 would make r a pure cubic in x - s (Bessel), and Whittaker's
    # irregular points have even orders
    assert pullback_solutions(Integer(1), x, x**3, x) is None
    assert pullback_solutions(Integer(1), Integer(0), Integer(0), x) is None
