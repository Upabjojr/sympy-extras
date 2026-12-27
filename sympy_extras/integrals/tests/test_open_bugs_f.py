"""Regression tests of the open bugs of group F on integrals."""
import time

from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.settings import settings


def test_meijerint_indefinite_checks_off_the_unit_circle() -> None:
    # open bugs, group F, item 5: the check of the antiderivatives of x**(1/4)*log(x), log(x)/x**2,
    # x*log(x), sqrt(x)*log(x)**2 at x = I evaluated two G-functions with p = q on their circle of
    # convergence |x| = 1, at 1024 bits: 7 to 25 seconds each (the point is now 9*I/8)
    from sympy_extras.functions import log
    from sympy_extras.functions.special.hyper import meijerg
    from sympy_extras.integrals.meijerint import _off_the_circles, meijerint_indefinite
    x = Symbol('x')
    G = meijerg([], [1, 1, 2], [0, 0, 1], [], x)
    assert _off_the_circles(G, x, I, {}) == 9*I/8
    assert _off_the_circles(G, x, 1 + I, {}) == 1 + I
    # with p != q (a series which converges everywhere) the point stays
    assert _off_the_circles(meijerg([], [], [0], [], x), x, I, {}) == I
    for f in (x**Rational(1, 4)*log(x), log(x)/x**2, x*log(x), sqrt(x)*log(x)**2):
        start = time.perf_counter()
        assert meijerint_indefinite(f, x) is not None
        assert time.perf_counter() - start < 3*settings.time_scale


def _check_antiderivative(f: Expr, F: Expr, x: Symbol, parameters: tuple[Symbol, ...],
                          values: list[tuple[Expr, ...]]) -> None:
    """``F' = f`` at real, negative and complex points for each parameter
    value, the special ones included."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.integrals.integral import is_unevaluated
    assert not is_unevaluated(F), F
    points = [Rational(1, 3), Integer(-3), 1 + 2*I, -1 - I/2, 3*I, Rational(-1, 5) + I/7]
    checked = 0
    for value in values:
        rule = list(zip(parameters, value))
        here, integrand = F.subs(rule), f.subs(rule)
        derivative = here.diff(x)
        for point in points:
            found = numeric_value(derivative.subs(x, point), 60)
            expected = numeric_value(integrand.subs(x, point), 60)
            if expected is None:
                continue
            assert found is not None, (f, value, point)
            assert abs(complex(found) - complex(expected)) < 1e-12*max(1, abs(complex(expected))), (f, value, point)
            checked += 1
    assert checked > 3*len(values)


def test_sympy_30441_chebyshev_third_case() -> None:
    # open bugs, group F, item 2: the binomial differentials x**m*(a + b*x**n)**p with (m + 1)/n + p an
    # integer (and (m + 1)/n not one) were unevaluated; the textbook substitution t = (b + a*x**-n)**(1/s)
    # is right for x > 0 only, t = (a + b*x**n)**(1/s)/x**(n/s) for every complex x
    from sympy_extras.integrals.manualintegrate import manualintegrate
    x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
    values: list[tuple[Expr, ...]] = [(Integer(2), Integer(3)), (Integer(-2), Integer(3)), (Integer(0), Integer(3)),
                                      (1 + I, Integer(-2)), (Integer(2), Integer(0)), (Rational(1, 3), I)]
    for f in (x*(a + b*x**3)**Rational(1, 3), (a + b*x**2)**Rational(-3, 2), 1/(x**2*(a + b*x**2)**Rational(3, 2)),
              (a + b*x**4)**Rational(-1, 4), sqrt(x)*(a + b*x)**Rational(-5, 2), x**2*(a + b*x**4)**Rational(-7, 4)):
        _check_antiderivative(f, manualintegrate(f, x), x, (a, b), values)
    for f in (x*(1 + x**3)**Rational(1, 3), x*(2 + 3*x**3)**Rational(1, 3), x**-2*(1 + x**4)**Rational(-3, 4)):
        _check_antiderivative(f, manualintegrate(f, x), x, (), [()])


def test_sympy_29836_sin_cos_powers_with_symbolic_integer_exponents() -> None:
    # open bugs, group F, item 1: integrate(sin(x)**n*cos(x)**m, x) with symbolic integers n, m was
    # unevaluated; the 2F1 form in sin(x)**2 fails at n = -1, -3, ..., the one in cos(x)**2 at m = -1, -3, ...,
    # and when both are negative odd the finite sum in tan(x) holds
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import cos, sin
    from sympy_extras.integrals.indefinite import indefinite_integral
    from sympy_extras.integrals.integral import is_unevaluated
    from sympy_extras.integrals.trigonometric import symbolic_sin_cos_antiderivative
    x = Symbol('x')
    n, m = Symbol('n', integer=True), Symbol('m', integer=True)
    exponents = [(2, 3), (-2, 5), (4, -3), (-3, 2), (-1, -1), (-3, -5), (-5, -1), (-1, 4), (0, -3), (-7, 0), (6, 6)]
    points = [Rational(1, 3), Integer(2), Rational(-5, 2), 1 + I/2, -2 + 3*I/4]
    for f in (sin(x)**n*cos(x)**m, sin(x)**n, 3*sin(2*x + 1)**n*cos(2*x + 1)**m, sin(x)**n*cos(x)**2):
        F = symbolic_sin_cos_antiderivative(f, x)
        assert F is not None
        for nv, mv in exponents:
            difference = (F.diff(x) - f).subs({n: nv, m: mv})
            for point in points:
                value = numeric_value(difference.subs(x, point).doit(), 100)
                assert value is not None and abs(complex(value)) < 1e-20, (f, nv, mv, point)
    # an odd number of sines or cosines: the elementary form of the other methods
    assert symbolic_sin_cos_antiderivative(sin(x)**3*cos(x)**m, x) is None
    assert not is_unevaluated(indefinite_integral(sin(x)**n*cos(x)**m, x))
