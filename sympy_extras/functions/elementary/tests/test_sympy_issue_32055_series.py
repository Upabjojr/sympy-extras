"""The series bugs of sympy/sympy#32055 (group G) in the series of the
elementary functions (``exp``, ``atan``, ``atan2``, ``sign``), by the label
of the item. The expected values are checked with mpmath on the functions
written by hand: the remainder of a series scales like its order term at
three small x."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import mpmath

from sympy_extras.core._precision import working_digits
from sympy_extras.core import I, Integer, O, Rational, S, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order
from sympy_extras.functions import Si, Shi, atan, atan2, cos, exp, log, sign, sin

x = Symbol('x')
r = Symbol('r', real=True)


def value(e: Expr, s: Symbol, point: Expr) -> mpmath.mpc:
    """The value of an explicit sum of terms at a rational point."""
    v = e.subs(s, point).evalf(40)
    real, imaginary = v.as_real_imag()
    return mpmath.mpc(str(real.evalf(40)), str(imaginary.evalf(40)))


def remainder_scales(series: Expr, f: Callable[[mpmath.mpf], mpmath.mpc], s: Symbol, points: Sequence[Expr],
                     exponent: float) -> bool:
    """Whether ``f - series`` divided by ``|point|**exponent`` stays below
    10 at the points."""
    with working_digits(50):
        for point in points:
            t = mpmath.mpf(str(point.evalf(50)))
            if abs(f(t) - value(series.removeO(), s, point))/abs(t)**exponent > 10:
                return False
    return True


small: list[Expr] = [Rational(1, 10**6), Rational(1, 10**9), Rational(1, 10**12)]
large: list[Expr] = [Integer(10)**4, Integer(10)**6, Integer(10)**8]


def test_ls1_the_order_term_of_exp_of_a_fractional_power() -> None:
    # exp(sqrt(x)) to O(x**2) was 1 + sqrt(x) + O(x), which log took for O(x**2)
    assert exp(sqrt(x))._eval_nseries(x, 2, None, S.One) == 1 + sqrt(x) + x/2 + x**Rational(3, 2)/6 + O(x**2)
    s = log(1 + exp(sqrt(x))).series(x, S(0), 2)
    assert s == log(2) + sqrt(x)/2 + x/8 + O(x**2)
    assert remainder_scales(s, lambda t: mpmath.log(1 + mpmath.exp(mpmath.sqrt(t))), x, small, 2)
    assert limit((log(1 + exp(sqrt(x))) - log(2) - sqrt(x)/2)/x, x, 0) == Rational(1, 8)
    with working_digits(40):
        t = mpmath.mpf('1e-20')
        assert abs((mpmath.log(1 + mpmath.exp(mpmath.sqrt(t))) - mpmath.log(2) - mpmath.sqrt(t)/2)/t - 0.125) < 1e-8
    # the others of the item were right and stay so
    s = (1/(1 + exp(sqrt(x)))).series(x, S(0), 3)
    assert remainder_scales(s, lambda t: 1/(1 + mpmath.exp(mpmath.sqrt(t))), x, small, 3)
    assert remainder_scales(cos(exp(sqrt(x)) - 1).series(x, S(0), 2),
                            lambda t: mpmath.cos(mpmath.exp(mpmath.sqrt(t)) - 1), x, small, 2)
    assert limit((1/Si(x**Rational(1, 3)) - 1/Shi(x**Rational(1, 3)))/x**Rational(1, 3), x, 0) == Rational(1, 9)


def test_ls11_atan_of_several_poles() -> None:
    # 1/x - 1/x**2 is nan at 0 and goes to -oo: the constant term was pi/2
    s = atan(1/x - 1/x**2).series(x, S(0), 3)
    assert s == -pi/2 + x**2 + O(x**3)
    assert remainder_scales(s, lambda t: mpmath.atan(1/t - 1/t**2), x,
                            [Rational(1, 10**3), Rational(1, 10**4), Rational(1, 10**5)], 3)
    s = atan(x - x**2).series(x, oo, 3)
    assert s == -pi/2 + x**-2 + Order(x**-3, (x, oo))
    assert remainder_scales(s, lambda t: mpmath.atan(t - t**2), x, large, -3)
    s = atan(x**2 + x).series(x, -oo, 3)
    assert s.removeO() == pi/2 - x**-2
    assert remainder_scales(s, lambda t: mpmath.atan(t**2 + t), x, [-v for v in large], -3)
    assert atan(-1/x**2).series(x, S(0), 3) == -pi/2 + x**2 + O(x**3)


def test_ls12_atan2_on_its_cut() -> None:
    # the expansion by the partial derivatives started from atan2(0, -1) = pi on either side
    s = atan2(-x, x - 1).series(x, S(0), 3)
    assert s == -pi + x + x**2 + O(x**3)
    assert remainder_scales(s, lambda t: mpmath.atan2(-t, t - 1), x, small, 3)
    s = atan2(sin(x), -cos(x)).series(x, S(0), 3, '-')
    assert s == -pi - x + O(x**3)
    with working_digits(30):
        assert abs(mpmath.atan2(mpmath.sin(-1e-6), -mpmath.cos(-1e-6)) - (-mpmath.pi + 1e-6)) < 1e-15
    assert atan2(x, -1).series(x, S(0), 3, '-') == -pi - x + O(x**3)
    assert atan2(x, x - 1).series(x, S(0), 3) == pi - x - x**2 + O(x**3)


def test_ls14_sign_of_a_complex_argument() -> None:
    # sign(1 + I*x) was the constant 1, without an order term
    s = sign(1 + I*x).series(x, S(0), 3)
    assert s == 1 + I*x - x**2/2 + O(x**3)
    assert remainder_scales(s, lambda t: (1 + 1j*t)/abs(1 + 1j*t), x, small, 3)
    s = sign(x + I*x**2).series(x, S(0), 3)
    assert s == 1 + I*x - x**2/2 + O(x**3)
    assert remainder_scales(s, lambda t: (t + 1j*t**2)/abs(t + 1j*t**2), x, small, 3)
    assert sign(-1 + I*r).series(r, S(0), 3) == -1 + I*r + r**2/2 + O(r**3)
    # a real argument has a constant sign
    assert sign(1 + x).series(x, S(0), 3) == 1 and sign(-x).series(x, S(0), 3) == -1


def test_lo2_exp_of_c_log_x_plus_a_limit() -> None:
    # the leading term of exp((x + 1)*log(x)) raised PoleError, its series was O(x**3)
    assert exp((x + 1)*log(x)).as_leading_term(x) == x
    assert exp((x + 1)*log(x))._eval_nseries(x, 3, None, S.One) == x + x**2*log(x) + O(x**3*log(x)**2)
    assert exp(-sqrt(-log(x)))._eval_nseries(x, 2, None, S.One) == exp(-sqrt(-log(x)))
    # faster than every power or every multiple of log(x): smaller than every power, as before
    assert exp(-log(x)**2).series(x, S(0), 3) == O(x**3)
    assert exp(-exp(1/x)).series(x, S(0), 3) == O(x**3)
    assert exp(-1/x).series(x, S(0), 3) == O(x**3)
