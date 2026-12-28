"""The series bugs of sympy/sympy#32055 (power series and leading terms,
order terms, asymptotic series; group G: LS1-LS16, LO1-LO18) which the
typed core shared, by the label of the item. The expected values are
checked with mpmath on the functions written by hand: the remainder of a
series scales like its order term at three small x."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import mpmath
import pytest

from sympy_extras.core._precision import working_digits
from sympy_extras.core import I, Integer, O, Rational, S, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order
from sympy_extras.functions import abs_, atan, cos, erfc, exp, Ei, log, tanh

x, y = Symbol('x'), Symbol('y')
a = Symbol('a')
p = Symbol('p', positive=True)
q = Symbol('q', negative=True)
xn = Symbol('xn', negative=True)


def value(e: Expr, s: Symbol, point: Expr) -> mpmath.mpc:
    """The value of an explicit sum of terms (a truncated series) at a
    rational point, with 40 digits."""
    v = e.subs(s, point).evalf(40)
    real, imaginary = v.as_real_imag()
    return mpmath.mpc(str(real.evalf(40)), str(imaginary.evalf(40)))


def remainder_scales(series: Expr, f: Callable[[mpmath.mpf], mpmath.mpc], s: Symbol, points: Sequence[Expr],
                     exponent: float) -> bool:
    """Whether ``f - series`` divided by ``|point|**exponent`` stays bounded
    (below 10) at the points (which go to 0 or to an infinity)."""
    with working_digits(50):
        for point in points:
            t = mpmath.mpf(str(point.evalf(50)))
            if abs(f(t) - value(series.removeO(), s, point))/abs(t)**exponent > 10:
                return False
    return True


small: list[Expr] = [Rational(1, 10**6), Rational(1, 10**9), Rational(1, 10**12)]
large: list[Expr] = [Integer(10)**4, Integer(10)**6, Integer(10)**8]


def test_ls6_the_side_of_a_base_with_a_power_of_x_below_the_cut() -> None:
    # -x - I*x**2 is below the negative axis: sqrt was taken on the upper side, I*sqrt(x) for -I*sqrt(x)
    s = sqrt(-x - I*x**2).series(x, S(0), 2)
    assert s == -I*sqrt(x) + x**Rational(3, 2)/2 + O(x**2)
    assert remainder_scales(s, lambda t: mpmath.sqrt(-t - 1j*t**2), x, small, 2)
    s = sqrt(-1/x - I).series(x, S(0), 2)
    assert s == -I/sqrt(x) + sqrt(x)/2 - I*x**Rational(3, 2)/8 + O(x**2)
    assert remainder_scales(s, lambda t: mpmath.sqrt(-1/t - 1j), x, small, 2)
    s = ((-x - I*x**2)**Rational(1, 3)).series(x, S(0), 2)
    assert remainder_scales(s, lambda t: mpmath.power(-t - 1j*t**2, mpmath.mpf(1)/3), x, small, 2)
    assert remainder_scales((1/sqrt(-x - I*x**2)).series(x, S(0), 2), lambda t: 1/mpmath.sqrt(-t - 1j*t**2), x, small,
                            2)
    assert limit(sqrt(-x - I*x**2)/sqrt(x), x, 0) == -I
    # the leading terms, -I*sqrt(x) and I*x**3 for x > 0
    assert sqrt(-x - I*x**2).as_leading_term(x) == -sqrt(-x)
    assert sqrt(-x*exp(I*x)).as_leading_term(x) == -sqrt(-x)
    assert ((-x**2 - I*x**3)**Rational(3, 2)).as_leading_term(x).subs(x, Rational(1, 2)) == I/8
    # the upper side and the constant case were right and stay so
    assert sqrt(-x + I*x**2).series(x, S(0), 2) == I*sqrt(x) + x**Rational(3, 2)/2 + O(x**2)
    assert sqrt(-1 - I*x**2).series(x, S(0), 3) == -I + x**2/2 + O(x**3)


def test_ls7_a_negative_symbol_in_a_series_from_the_left() -> None:
    # the substitutions x -> -x, x -> -1/x kept the negative symbol, then tending to 0 from the right
    s = sqrt(xn**2 + 1).series(xn, -oo, 3)
    assert s == -xn - 1/(2*xn) + Order(-1/xn**3, (xn, -oo))
    assert remainder_scales(s, lambda t: mpmath.sqrt(t**2 + 1), xn, [-v for v in large], -3)
    s = sqrt(xn**2 + xn**3).series(xn, S(0), 3, '-')
    assert s == -xn - xn**2/2 + O(xn**3)
    assert remainder_scales(s, lambda t: mpmath.sqrt(t**2 + t**3), xn, [-v for v in small], 3)
    assert (abs_(xn + 1)/xn).series(xn, -oo, 3).removeO() == -1 - 1/xn
    # the same as for a plain symbol
    assert sqrt(x**2 + 1).series(x, -oo, 3).removeO() == (-x - 1/(2*x))


def test_ls16_a_leading_term_which_vanishes_on_the_side() -> None:
    f = sqrt(x)*log(1 + sqrt(x)) - x
    lead = f.as_leading_term(x, cdir=-1)
    assert lead == I*(-x)**Rational(3, 2)/2
    with working_digits(30):
        t = mpmath.mpf('-1e-12')
        assert abs((mpmath.sqrt(t)*mpmath.log(1 + mpmath.sqrt(t)) - t)/value(lead, x, Rational(-1, 10**12)) - 1) < 1e-5
    assert f.as_leading_term(x, cdir=1) == -x**Rational(3, 2)/2


def test_ls5_a_sum_of_functions_of_log_x() -> None:
    # the leading term of cos(1/log(x)) - 1 asked for the series of the sum without end (RecursionError)
    assert (cos(1/log(x)) - 1).as_leading_term(x) == -1/(2*log(x)**2)
    assert limit((cos(1/log(x)) - 1)*log(x)**2, x, 0) == Rational(-1, 2)
    with working_digits(30):
        t = mpmath.mpf('1e-1000')
        assert abs((mpmath.cos(1/mpmath.log(t)) - 1)*mpmath.log(t)**2 + 0.5) < 1e-5
    assert limit(cos(1/log(x)) - 1, x, oo) == 0


def test_lo1_lo2_order_terms_with_a_symbolic_exponent() -> None:
    # O(x**(-3), (x, oo)) contained x**a for every a: the series at oo of x**a*atan(x) was the order term alone
    assert Order(x**-3, (x, oo)).contains(x**a) is None
    assert Order(x**-3, (x, oo)).contains(x**-4) is True and Order(x**-3, (x, oo)).contains(x**-2) is False
    s = (x**a*atan(x)).series(x, oo, 3)
    terms = s.removeO() - (pi*x**a/2 - x**(a - 1))
    assert terms.subs({a: Rational(1, 3), x: Integer(7)}).evalf(30) == 0
    for exponent in (Rational(-1, 2), Rational(1, 2), Integer(2)):
        assert remainder_scales(s.subs(a, exponent), lambda t: mpmath.power(t, mpmath.mpf(exponent.p)/exponent.q)
                                * mpmath.atan(t), x, large, float(exponent) - 3)
    terms = (x**a*(1 + 1/x)).series(x, oo, 3).removeO() - (x**a + x**(a - 1))
    assert terms.subs({a: Rational(1, 3), x: Integer(7)}).evalf(30) == 0
    s = ((x + 1)**q).series(x, oo, 3)
    terms = s.removeO() - (x**q + q*x**(q - 1) + q*(q - 1)*x**(q - 2)/2)
    assert terms.subs({q: Rational(-1, 3), x: Integer(7)}).evalf(30) == 0
    assert remainder_scales(s.subs(q, Rational(-1, 2)), lambda t: 1/mpmath.sqrt(t + 1), x, large, -3.5)
    # the first term of the lazy series was 0
    assert next((log(1 + x)*x**a).lseries(x)) == x**(a + 1)


def test_lo16_the_remainder_of_a_power_with_a_symbolic_exponent() -> None:
    # (x + 1)**p at oo for p > 0 claimed O(x**(-3)) for the remainder x**(p - 3); its aseries raised TypeError
    s = ((x + 1)**p).series(x, oo, 3)
    assert s.getO() == Order(x**(p - 3), (x, oo))
    assert remainder_scales(s.subs(p, Rational(1, 2)), lambda t: mpmath.sqrt(t + 1), x, large, -2.5)
    s = ((x + 1)**p).aseries(x, n=3)
    assert remainder_scales(s.subs(p, Rational(1, 2)), lambda t: mpmath.sqrt(t + 1), x, large, -2.5)


def test_lo16_symbolic_powers_inside_a_sum_stay_coefficients() -> None:
    # the remainder of the binomial series is added for the power itself only: the singular expansions of
    # polylog(a, x) at 1 and of gamma(1 - a)*(-log(x))**(a - 1), truncated alike, cancel term by term (with
    # the remainders, UnknownSignError and no limit; the limit zeta(a) is checked numerically in
    # assumptions/tests/test_limits_native.py)
    from sympy_extras.functions import gamma, polylog, zeta
    an = Symbol('an', negative=True)
    f = polylog(an, x) - gamma(1 - an)*(-log(x))**(an - 1)
    assert limit(f, x, 1, '-') == zeta(an)
    t = Symbol('t', positive=True)
    assert f.subs(x, 1 - t).series(t, S(0), 2) == zeta(an) - t*zeta(an - 1) + O(t**2)
    s = ((-log(1 - t))**(a - 1)).series(t, S(0), 2)
    assert s.getO() == O(t**2) + Order(t**(a + 1), t)


def test_lo4_order_terms_replaced_by_a_symbolic_rate() -> None:
    # the point was dropped and an order at 0 in p and y made, which absorbed every term
    assert O(1/x, (x, oo)).subs(x, p*y) == Order(1/y, (y, oo))
    assert (1/x + O(1/x**2, (x, oo))).subs(x, p*y) == 1/(p*y) + Order(y**-2, (y, oo))
    assert O(x**2).subs(x, exp(-p*y)) == Order(exp(-2*p*y), (y, oo))
    s = atan(x).series(x, oo, 3).subs(x, p*y)
    assert s == pi/2 - 1/(p*y) + Order(y**-3, (y, oo))
    s = (1/(1 + exp(p*x))).series(x, oo, 2)
    assert s == exp(-p*x) + Order(exp(-2*p*x), (x, oo))
    with working_digits(30):
        for t in (10, 20):
            assert abs((1/(1 + mpmath.exp(3*t)) - mpmath.exp(-3*t))/mpmath.exp(-6*t) + 1) < 1e-3
    # a product of the variables at 0 stays an order term in both
    assert O(x).subs(x, y*Symbol('z')) == Order(y*Symbol('z'), y, Symbol('z'))


def test_lo15_order_terms_at_a_point_the_sign_decides() -> None:
    # O(1/x**2, (x, oo)).subs(x, x*y) was 0 (SymPy: ValueError on nan): x*y goes to oo*sign(y)
    with pytest.raises(NotImplementedError):
        O(1/x**2, (x, oo)).subs(x, x*y)
    with pytest.raises(NotImplementedError):
        atan(x).series(x, oo, 3).subs(x, x/y)
    positive = Symbol('w', positive=True)
    assert O(1/x**2, (x, oo)).subs(x, x*positive) == Order(x**-2, (x, oo))
    assert O((x - 1)**2, (x, 1)).subs(x, x*y) == Order((x - 1/y)**2, (x, 1/y))
    # a constant still removes the variable (sympy/sympy#31282 O10): O(0) is 0
    assert O(x - 1, (x, 1)).subs(x, 1) == 0
    assert O(x**2).subs(x, 0) == 0


def test_lo6_an_exponentially_small_coefficient() -> None:
    # exp(x**2)*erfc(x): the bare order term of erfc(x) absorbed the factor exp(x**2)
    s = (exp(x**2)*erfc(x)).aseries(x, n=3)
    assert s == 1/(sqrt(pi)*x) + Order(x**-3, (x, oo))
    assert remainder_scales(s, lambda t: mpmath.exp(t**2)*mpmath.erfc(t), x, [Integer(10), Integer(100)], -3)
    s = (exp(x)*Ei(-x)).aseries(x, n=3)
    assert s.removeO() == -1/x + x**-2 - 2/x**3
    assert remainder_scales(s, lambda t: mpmath.exp(t)*mpmath.ei(-t), x, [Integer(100), Integer(1000)], -4)


def test_lo18_the_asymptotic_series_of_a_constant() -> None:
    # ValueError('Length cannot be 0')
    assert S.One.aseries(x) == 1
    assert y.aseries(x) == y and (y + 1).aseries(x) == y + 1
    assert (x**(1/log(x))).aseries(x) == S.Exp1


def test_lo7_an_argument_going_to_an_infinity_of_unknown_sign() -> None:
    # atan(a*x) at oo was atan(zoo*a) + zoo*a/(zoo*a**2 + 1) + O(x**(-2), (x, oo))
    from sympy_extras.core.coreerrors import PoleError
    with pytest.raises(PoleError):
        atan(a*x).series(x, oo, 2)
    with pytest.raises(PoleError):
        atan(a/x).series(x, S(0), 2)
    assert atan(p*x).series(x, oo, 2) == pi/2 - 1/(p*x) + Order(x**-2, (x, oo))


def test_lo2_exponents_going_to_minus_infinity_logarithmically() -> None:
    # exp(a) with a -> -oo was O(x**n): x**(x + 1) and x**(1 + 1/log(x)) = E*x were O(x**3)
    s = (x**(x + 1)).series(x, S(0), 3)
    assert s == x + x**2*log(x) + O(x**3*log(x)**2)
    assert remainder_scales(s, lambda t: t**(t + 1), x, small, 2.5)
    assert (x**(1 + 1/log(x))).series(x, S(0), 3) == S.Exp1*x
    assert limit((x**(x + 1) - x)/(x**2*log(x)), x, 0) == 1
    assert (x**(x + 1)).as_leading_term(x) == x
    # slower than every power: the function itself, not O(x**2)
    assert exp(-sqrt(-log(x))).series(x, S(0), 2) == exp(-sqrt(-log(x)))
    # faster than every power: the order term, as before
    assert exp(-1/x).series(x, S(0), 3) == O(x**3)
    assert (x**p).series(x, S(0), 3) == x**p


def test_lo4_tanh_rewritten_with_a_symbolic_rate() -> None:
    # O(1, p, x) before: the order term at 0 in p and x of the asymptotic series
    from sympy_extras.functions.elementary.exponential import Exp
    s = tanh(p*x).rewrite(Exp).series(x, oo, 3)
    assert s == 1 - 2*exp(-2*p*x) + Order(exp(-3*p*x), (x, oo))
    assert tanh(2*x).rewrite(Exp).series(x, oo, 3) == 1 - 2*exp(-4*x) + Order(exp(-6*x), (x, oo))
