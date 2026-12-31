"""Integration round 32, task DV: proofs that a definite integral diverges
(:mod:`sympy_extras.integrals.divergence`).

Every verdict is checked numerically with mpmath by Cauchy's criterion: the
integral over a window which moves to the point where the integral is said
to diverge (``[X, 2*X]`` at an infinite end, ``[X, X**2]`` for the
logarithmic divergences, ``[p + eps, p + 2*eps]`` and ``[p + eps**2, p +
eps]`` at a finite point) does not tend to 0. The integrals which converge,
the conditionally convergent ones (``sin(x)/x``, ``cos(x)/sqrt(x)``, the
Fresnel integrals) and those with hidden zeros among them, get no verdict.
The conditions on the parameters are checked just inside and just outside
the region where they hold. The divergent integrals of the census of
round 32 (``census_unevaluated.txt``: maxima/rtestint 130-132, 213, 214,
253, 258, 331-335, rtest_integrate 870, wester 3, 4, 18, reduce/defint 34,
fricas/mapleok in1029a, in1030a, in108a, in1426a, in1428a, in1502a,
in1512a-in1514a, in1638a, in2040a, in2096a, in2484a, in2597a, in40, ...)
are among the cases. The module is new: every test fails on the old code
(no module)."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath
import pytest
import sympy

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import BooleanFalse, BooleanTrue, true
from sympy_extras.functions import (acoth, asinh, atan, atanh, cos, cosh, cot, csc, exp, log, sin, sinh, tan,
                                    abs_)
from sympy_extras.integrals.divergence import (Divergence, divergence_condition, divergences, integral_divergence,
                                               local_divergence)
from sympy_extras.interop import to_sympy

x, y, z, t, u, w = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('t'), Symbol('u'), Symbol('w')
a, b, c, n, s, v = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('n'), Symbol('s'), Symbol('v')

Values = dict[Basic, Basic]


def _function(f: Expr, variable: Symbol, values: Optional[dict[Basic, Basic]] = None) -> Callable[[mpmath.mpf], mpmath.mpc]:
    g = as_expr(f._xreplace_evaluated(values)) if values else f
    return sympy.lambdify(to_sympy(variable), to_sympy(g), 'mpmath')


def _window(f: Expr, variable: Symbol, lower: float, upper: float, values: Optional[dict[Basic, Basic]] = None,
            pieces: int = 1, geometric: bool = False) -> float:
    """``|int_lower^upper f|`` by mpmath's quadrature on ``pieces`` equal
    subintervals (of equal ratios with ``geometric``, for ends of one sign
    far apart)."""
    g = _function(f, variable, values)
    lo, hi = mpmath.mpf(lower), mpmath.mpf(upper)
    if geometric:
        points = [lo * (hi / lo)**(mpmath.mpf(k) / pieces) for k in range(pieces + 1)]
    else:
        points = [lo + (hi - lo) * k / pieces for k in range(pieces + 1)]
    # Gauss-Legendre with 12 nodes on each piece (the pieces are short
    # against the periods of the integrands of the tests)
    return float(abs(mpmath.quad(g, points, method='gauss-legendre', maxdegree=3)))


def _tail_windows(f: Expr, variable: Symbol, sign: int = 1, values: Optional[dict[Basic, Basic]] = None,
                  scales: tuple[int, ...] = (40, 400)) -> list[float]:
    """The largest ``|int_X^{2X} f|`` over three shifts of ``X``, at each
    scale (``x -> -x`` for ``sign = -1``)."""
    g = f if sign == 1 else as_expr(f._xreplace_evaluated({variable: -variable}))
    found = []
    for scale in scales:
        found.append(max(_window(g, variable, scale + shift, 2 * (scale + shift), values, pieces=scale)
                         for shift in (0.0, 0.7, 1.9)))
    return found


def _point_windows(f: Expr, variable: Symbol, point: Expr, side: str, values: Optional[dict[Basic, Basic]] = None,
                   logarithmic: bool = False) -> list[float]:
    """``|int f|`` over ``[p + eps, p + 2*eps]`` (``[p + eps**2, p + eps]``
    for a logarithmic divergence) on the side, for ``eps = 1e-3, 1e-6``."""
    value = numeric_value(point, 30)
    assert value is not None
    p = float(complex(value).real)
    sign = 1 if side == '+' else -1
    found = []
    for eps in (1e-3, 1e-6):
        near, far = (eps**2, eps) if logarithmic else (eps, 2 * eps)
        if logarithmic and p == 0:
            found.append(_window(f, variable, sign * near, sign * far, values, pieces=60, geometric=True))
        elif logarithmic:
            # the distance to the point on a geometric grid: x = p + sign*h
            shifted = as_expr(f._xreplace_evaluated({variable: Integer(int(p)) + sign * variable})) \
                if p == int(p) else None
            assert shifted is not None
            found.append(_window(shifted, variable, near, far, values, pieces=60, geometric=True))
        else:
            found.append(_window(f, variable, p + sign * near, p + sign * far, values, pieces=4))
    return found


def _diverges_at(f: Expr, variable: Symbol, verdict: Divergence, values: Optional[dict[Basic, Basic]] = None,
                 logarithmic: bool = False, threshold: float = 0.05) -> None:
    """The windows at the point of the verdict do not tend to 0."""
    if verdict.point == oo:
        windows = _tail_windows(f, variable, 1, values)
    elif verdict.point == -oo:
        windows = _tail_windows(f, variable, -1, values)
    else:
        windows = _point_windows(f, variable, verdict.point, verdict.side, values, logarithmic)
    assert all(window > threshold for window in windows), (f, windows)


# ---------------------------------------------------------------------------
# the census of round 32


CENSUS = [
    # (integrand, limits, point, kind)
    (1/x, (x, -oo, oo), oo, 'growth'),                                     # maxima/rtestint:130, 258
    (1/((x - 2)*(x - 1)), (x, 0, 3), Integer(1), 'singularity'),           # maxima/rtestint:131
    (sin(x)**2/x, (x, -oo, oo), oo, 'growth'),                             # maxima/rtestint:132
    (exp(I*x)*sin(x)/x, (x, -oo, oo), oo, 'growth'),                       # maxima/rtestint:213
    (exp(-I*x)*sin(x)/x, (x, -oo, oo), oo, 'growth'),                      # maxima/rtestint:214
    (1/x, (x, -1, 1), Integer(0), 'singularity'),                          # maxima/rtestint:253
    (cos(x), (x, 0, oo), oo, 'oscillation'),                               # maxima/rtestint:331
    (sin(u) + cos(u), (u, 0, oo), oo, 'oscillation'),                      # maxima/rtestint:332, reduce/defint:34
    (x**2*sin(x)**2/(x**2 + 1), (x, -oo, oo), oo, 'growth'),               # maxima/rtest_integrate:870
    (5*x**3/(x**4 + x**3 + x**2 + x + 1), (x, -oo, oo), oo, 'growth'),     # maxima/wester:18
    (I*z/(I*z + 1), (z, 0, oo), oo, 'growth'),                             # fricas/mapleok:in1030a
    (-I*z/(I*z + 1), (z, 0, oo), oo, 'growth'),                            # fricas/mapleok:in1428a
    (-I*z**3/(I*z**3 + 1), (z, 0, oo), oo, 'growth'),                      # fricas/mapleok:in1426a
    (sqrt(I*z/(I*z + 1)), (z, 0, oo), oo, 'growth'),                       # fricas/mapleok:in1029a
    (log(-z)*log(z)**2, (z, 0, oo), oo, 'growth'),                         # fricas/mapleok:in1502a
    (sqrt(1/(z - I))*log(z), (z, 1, oo), oo, 'growth'),                    # fricas/mapleok:in1512a
    (sqrt(1/(z + I))*log(z), (z, 1, oo), oo, 'growth'),                    # fricas/mapleok:in1513a
    (log(z)/sqrt(I/(z - I)), (z, 1, oo), oo, 'growth'),                    # fricas/mapleok:in1514a
    (log(z)**2, (z, -oo, oo), oo, 'growth'),                               # fricas/mapleok:in2096a
    (log(1 - z**2) + sinh(sqrt(z)), (z, 0, oo), oo, 'growth'),             # fricas/mapleok:in2484a
    (sqrt(1 + I/z) - log(1 - 1/z**2), (z, 0, oo), oo, 'growth'),           # fricas/mapleok:in2597a
    (atan(tan(z)), (z, 0, oo), oo, 'oscillation'),                         # fricas/mapleok:in40
    (sqrt((sin(z) + 1)*(cos(z) + 1)), (z, 0, oo), oo, 'oscillation'),      # fricas/mapleok:in108a
    (-z/((z - 1)*sqrt(-I*z + 1)), (z, 0, 1), Integer(1), 'singularity'),   # fricas/mapleok:in1638a
    (sqrt(1 - I/z)/(z**2 - 1), (z, 0, 1), Integer(1), 'singularity'),      # fricas/mapleok:in1866a
    (log(1 - 1/z**4) + cot(z), (z, -1, 1), Integer(0), 'singularity'),    # fricas/mapleok:in2040a
    (-csc(z - 1) - 1/z**Rational(1, 3), (z, -1, 1), Integer(1), 'singularity'),  # fricas/mapleok:in2050a
    (1/(sin(z) - Rational(1, 2)), (z, 0, 1), pi/6, 'singularity'),         # fricas/mapleok:in314a
    (sqrt(z**2 + 1) + atanh(1/z), (z, 0, oo), oo, 'growth'),               # fricas/mapleok:in2664aa
    (atanh(1/sqrt(z)) + z**Rational(-1, 3), (z, 0, oo), oo, 'growth'),     # fricas/mapleok:in2783a
    (log(1 - 1/sqrt(z) + sqrt(2)/z**Rational(1, 4)), (z, 0, oo), oo, 'growth'),  # fricas/mapleok:in1284a
    (1/(x - 2), (x, 0, 8), Integer(2), 'singularity'),                    # holpy/chapter1_practice01_01
]


@pytest.mark.parametrize('f, limits, point, kind', CENSUS)
def test_census_divergent_integrals(f: Expr, limits: tuple[Symbol, Expr, Expr], point: Expr, kind: str) -> None:
    verdict = integral_divergence(f, limits)
    assert verdict is not None, f
    assert isinstance(verdict.condition, BooleanTrue)
    assert (verdict.point, verdict.kind) == (point, kind), verdict
    _diverges_at(f, limits[0], verdict, logarithmic=False, threshold=0.05)


def test_census_poles_of_transcendental_denominators() -> None:
    # fricas/mapleok:in1261a: sin(z) + cos(2*z) vanishes at -pi/6 in (-1, 1)
    # (singularities() needs more than its budget there: the pole is
    # guessed from a sign change and recognised; the local analysis proves it)
    f = 1/(sin(z) + cos(2*z))
    verdict = integral_divergence(f, (z, -1, 1))
    assert verdict is not None and verdict.point == -pi/6
    _diverges_at(f, z, verdict)
    # in2311a: the pole of 1/sinh(z - 1) at 1 inside (0, pi)
    g = -1/sinh(z - 1) + 1/sqrt(I*z)
    verdict = integral_divergence(g, (z, 0, pi))
    assert verdict is not None and verdict.point == 1
    _diverges_at(g, z, verdict)


def test_census_parameters_on_segments() -> None:
    # maxima/wester:3, 4: (x - a)**(-1), (x - a)**(-2) over (a - 1, a + 1),
    # a pole in the middle of the segment whatever a is (complex a too:
    # the segment is horizontal)
    for f in (1/(x - a), (x - a)**-2):
        verdict = integral_divergence(f, (x, a - 1, a + 1))
        assert verdict is not None and verdict.point == a and isinstance(verdict.condition, BooleanTrue)
        for value in (Rational(1, 3), Rational(-5, 2)):
            _diverges_at(f, x, Divergence(value, verdict.side, verdict.kind, true, ''), {a: value})
    g = (x - a - 2*I)**-2
    assert integral_divergence(g, (x, a - 1, a + 1), [a > 0]) is None


def test_census_trigonometric_polynomials_with_parameters() -> None:
    # maxima/rtestint:333-335: they diverge unless a = b = 0 (the integrand
    # is then 0); the condition from the coefficients of the exponentials,
    # linear forms of full rank in a and b, and from the factors of a power
    expected = 'Ne(a, 0) | Ne(b, 0)'
    for f, variable in ((a*sin(y) + b*cos(y), y), ((a*sin(z) + b*cos(z))**3, z), (a*sin(5*w) + b*cos(7*w), w)):
        verdict = integral_divergence(f, (variable, -oo, 1))
        assert verdict is not None and verdict.point == -oo and verdict.kind == 'oscillation'
        assert str(verdict.condition) == expected
        assert isinstance(verdict.condition._xreplace_evaluated({a: Integer(0), b: Integer(0)}), BooleanFalse)
        cases: list[Values] = [{a: Integer(1), b: Integer(0)}, {a: Integer(0), b: Rational(-3, 2)}, {a: I, b: Integer(2)}]
        for values in cases:
            assert isinstance(verdict.condition._xreplace_evaluated(values), BooleanTrue)
            _diverges_at(f, variable, verdict, values)
        # under assumptions which exclude the zero integrand, no condition
        verdict = integral_divergence(f, (variable, -oo, 1), [a > 0])
        assert verdict is not None and isinstance(verdict.condition, BooleanTrue)
        verdict = integral_divergence(f, (variable, -oo, 1))
        assert verdict is not None and divergence_condition(f, (variable, -oo, 1)) == verdict.condition


def test_census_laplace_transforms_outside_their_half_planes() -> None:
    # maxima/laplace:21: exp(-u*v)*cosh(7*u) diverges exactly for re(v) <= 7
    # (on the line re(v) = 7 it oscillates with an amplitude 1/2)
    f = exp(-u*v)*cosh(7*u)
    verdict = integral_divergence(f, (u, 0, oo))
    assert verdict is not None and str(verdict.condition) == 're(v) <= 7'
    for value in (Rational(69, 10), Integer(7), 7 + 3*I, Integer(-2)):
        assert isinstance(verdict.condition._xreplace_evaluated({v: value}), BooleanTrue)
        _diverges_at(f, u, verdict, {v: value})
    for value in (Rational(71, 10), 8 - 5*I):
        assert isinstance(verdict.condition._xreplace_evaluated({v: value}), BooleanFalse)
        assert max(_tail_windows(f, u, 1, {v: value}, (400,))) < 1e-10
    assert integral_divergence(f, (u, 0, oo), [v > 7]) is None
    verdict = integral_divergence(f, (u, 0, oo), [v < 7])
    assert verdict is not None and isinstance(verdict.condition, BooleanTrue)
    # maxima/laplace:23-25, 62: exp(-u*v)*log(u) for re(v) <= 0
    for g in (exp(-u*v)*log(u), exp(-u*v)*log(7*u)):
        verdict = integral_divergence(g, (u, 0, oo))
        assert verdict is not None and str(verdict.condition) == 're(v) <= 0'
        for value in (Integer(0), 2*I, Rational(-1, 10)):
            _diverges_at(g, u, verdict, {v: value})
    # maxima/laplace:98: t**(I*v)*exp(-s*t): |t**(I*v)| = t**(-im(v))
    g = t**(I*v)*exp(-s*t)
    verdict = local_divergence(g, t, oo, '-')
    assert verdict is not None
    samples: list[tuple[Values, bool]] = [({s: Integer(0), v: Rational(1, 2)*I}, True), ({s: I, v: Integer(0)}, True),
                                          ({s: I, v: Rational(1, 2)*I}, False), ({s: Integer(0), v: 2*I}, False),
                                          ({s: Rational(-1, 10), v: I/2}, True), ({s: Rational(1, 10), v: -I}, False)]
    for values, diverges in samples:
        holds = verdict.condition._xreplace_evaluated(values)
        assert isinstance(holds, BooleanTrue if diverges else BooleanFalse), (values, holds)
        if diverges:
            _diverges_at(g, t, verdict, values)


# ---------------------------------------------------------------------------
# convergent integrals: no verdict


CONVERGENT = [
    (sin(x)/x, (x, 0, oo)),
    (sin(x)/x, (x, -oo, oo)),
    (sin(x**2), (x, 0, oo)),
    (exp(I*x**2), (x, -oo, oo)),
    (cos(x)/sqrt(x), (x, 0, oo)),
    (exp(I*x)*x**(-1 + I), (x, 1, oo)),
    (sin(x)/sqrt(x) + cos(x)/log(x), (x, 2, oo)),
    (x*sin(x)/(x**2 + 1), (x, 0, oo)),
    (sin(x)*log(x)/x, (x, 1, oo)),
    (sin(x)**3/x, (x, 0, oo)),
    (1/sqrt(x), (x, 0, 1)),
    (log(x), (x, 0, 1)),
    (1/(x*log(x)**2), (x, 0, Rational(1, 2))),
    (1/(x*log(x)**2), (x, 2, oo)),
    (exp(-x**2), (x, -oo, oo)),
    ((cos(x) - 1)/x**2, (x, 0, oo)),
    (log(abs_(x)), (x, -1, 1)),
    (sin(x)/(x + I), (x, -oo, oo)),
    (x**10*exp(-x), (x, 0, oo)),
    (sin(x)/x**Rational(3, 2), (x, 0, oo)),
    (1/sinh(x)**2 - 1/x**2, (x, 0, 1)),
    (exp(-x)*cos(x), (x, 0, oo)),
    (exp(-2*I*x)*sin(x)/(x**2 + 1), (x, -oo, oo)),               # maxima/rtestint:62
    (acoth((1 - z)/(z + 1))/sqrt(I*z), (z, 0, 1)),                 # fricas/mapleok:in1954a
    (exp(1/x), (x, -1, 0)),
    (exp(-1/x)/x**5, (x, 0, 1)),
    (-acoth(z) + asinh(z), (z, -1, 1)),                            # fricas/mapleok:in2094a
]


@pytest.mark.parametrize('f, limits', CONVERGENT)
def test_convergent_integrals_get_no_verdict(f: Expr, limits: tuple[Symbol, Expr, Expr]) -> None:
    assert integral_divergence(f, limits) is None
    assert divergences(f, limits) == []


def test_hidden_zeros_give_no_verdict() -> None:
    # two exponentials whose frequencies are equal numbers written apart,
    # and a coefficient which is zero: the integrands are 0
    one = sin(1)**2 + cos(1)**2
    assert integral_divergence(exp(I*x) - exp(I*one*x), (x, 0, oo)) is None
    assert integral_divergence((one - 1)*cos(x), (x, 0, oo)) is None
    assert integral_divergence((one - 1)/x, (x, 1, oo)) is None


# ---------------------------------------------------------------------------
# the theorem: exponential, oscillating and logarithmic terms


def test_logarithmic_divergences() -> None:
    # 1/(x*log(x)): log(log(x)); against 1/(x*log(x)**2), which converges
    for f, limits in ((1/(x*log(x)), (x, 2, oo)), (1/(x*log(x)), (x, 0, Rational(1, 2))),
                      (1/(x*sqrt(log(x))), (x, 2, oo))):
        verdict = integral_divergence(f, limits)
        assert verdict is not None
        if verdict.point == oo:
            windows = [_window(f, x, X, X**2, pieces=60, geometric=True) for X in (10, 100)]
        else:
            windows = [_window(f, x, eps**2, eps, pieces=60, geometric=True) for eps in (1e-2, 1e-4)]
        assert all(window > 0.1 for window in windows), (f, windows)


def test_essential_singularities_and_oscillation_at_a_point() -> None:
    # exp(1/x) at 0 from the right grows faster than any power; sin(1/x)/x**2
    # is sin(u) at infinity; exp(-c/x) diverges at 0+ exactly for re(c) < 0
    verdict = integral_divergence(exp(1/x), (x, 0, 1))
    assert verdict is not None and verdict.point == 0 and verdict.side == '+'
    verdict = integral_divergence(sin(1/x)/x**2, (x, 0, 1))
    assert verdict is not None and verdict.kind == 'singularity'
    g = sin(1/x)/x**2
    assert max(_window(g, x, 1/(2*k*mpmath.pi + mpmath.pi), 1/(2*k*mpmath.pi), pieces=4) for k in (100, 1000)) > 1
    verdict = local_divergence(exp(-c/x), x, 0, '+')
    assert verdict is not None and str(verdict.condition) == 're(c) < 0'
    for value, diverges in ((Rational(-1, 10), True), (Rational(1, 10), False), (I, False), (-1 + 2*I, True)):
        assert isinstance(verdict.condition._xreplace_evaluated({c: value}), BooleanTrue if diverges else BooleanFalse)
    assert local_divergence(exp(-c/x), x, 0, '+', [c > 0]) is None
    verdict = local_divergence(exp(-c/x), x, 0, '+', [c < 0])
    assert verdict is not None and verdict.condition == true


def test_complex_frequency() -> None:
    # sin(a*x)/x over (0, oo) converges for real a and grows like
    # exp(|im(a)|*x)/x otherwise; a = 0 gives the zero integrand
    verdict = integral_divergence(sin(a*x)/x, (x, 0, oo))
    assert verdict is not None
    for value, diverges in ((Rational(1, 10)*I, True), (1 - I, True), (Integer(3), False), (Integer(-2), False),
                            (Integer(0), False)):
        holds = verdict.condition._xreplace_evaluated({a: value})
        assert isinstance(holds, BooleanTrue if diverges else BooleanFalse), (value, holds)
    _diverges_at(sin(a*x)/x, x, verdict, {a: Rational(1, 10)*I})
    assert integral_divergence(sin(a*x)/x, (x, 0, oo), [a > 0]) is None


def test_symbolic_exponents() -> None:
    # (1 - sqrt(x))**n over (0, 1) (holpy/chapter4_practice01): like
    # ((1 - x)/2)**n at 1, which diverges for re(n) <= -1
    f = (1 - sqrt(x))**n
    verdict = local_divergence(f, x, 1, '-')
    assert verdict is not None and str(verdict.condition) == 're(n) <= -1'
    for value in (Integer(-1), Rational(-3, 2), -1 + 2*I):
        _diverges_at(f, x, verdict, {n: value}, logarithmic=True)
    assert isinstance(verdict.condition._xreplace_evaluated({n: Rational(-9, 10)}), BooleanFalse)
    assert local_divergence(f, x, 1, '-', [n > -1]) is None


def test_interface() -> None:
    verdict = integral_divergence(1/x, (x, -1, 1))
    assert verdict == Divergence(Integer(0), '+', 'singularity', true, 'the integrand is asymptotic to 1/x')
    assert repr(verdict) == 'Divergence(singularity at 0 from the right: the integrand is asymptotic to 1/x)'
    assert hash(verdict) == hash(Divergence(Integer(0), '+', 'singularity', true, 'the integrand is asymptotic to 1/x'))
    assert [(d.point, d.side) for d in divergences(1/((x - 1)*(x - 2)), (x, 0, 3))] == \
        [(1, '+'), (1, '-'), (2, '+'), (2, '-')]
    assert divergence_condition(sin(x)/x, (x, 0, oo)) == divergence_condition(Integer(0), (x, 0, oo))
    assert integral_divergence(1/x, (x, 1, 1)) is None
    # a reversed range diverges where the range does
    assert integral_divergence(1/x, (x, 1, -1)) is not None
    assert integral_divergence(exp(x), (x, oo, 0)) is not None
    with pytest.raises(ValueError):
        local_divergence(1/x, x, 0, '0')
    with pytest.raises(ValueError):
        local_divergence(1/x, x, oo, '+')
    with pytest.raises(ValueError):
        Divergence(Integer(0), '+', 'jump', true, '')
    # a real range whose orientation is not known has no sides
    assert integral_divergence(1/x, (x, a, b), [a < 0, b > 0]) is not None
    assert integral_divergence(1/(x - 1), (x, a, b), [a > 0, b > 0, a < 1]) is None
