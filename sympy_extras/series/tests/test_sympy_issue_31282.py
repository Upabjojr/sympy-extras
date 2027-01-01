"""The bugs of sympy/sympy#31282 (limits, order terms, formal power and
Fourier series, sequences) which this library shared, by the label of the
issue. The expected values are checked with mpmath, on the functions
written by hand."""
from __future__ import annotations

from collections.abc import Callable
from typing import Optional

import mpmath
import pytest

from sympy_extras.core import EulerGamma, I, Integer, Rational, Symbol, oo, pi, zoo
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Function, expand_func
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.order import Order, order
from sympy_extras.functions import (
    Ci, Ei, abs_, acot, arg, atan, cos, digamma, erf, erfi, exp, factorial, ff, floor, frac, gamma, lerchphi, li, log,
    loggamma, rf, sin, sinc, sqrt, zeta)
from sympy_extras.functions.special.zeta_functions import LerchPhi
from sympy_extras.integrals.antiderivative import discontinuities, singularities
from sympy_extras.series import residue
from sympy_extras.series.formal import FormalPowerSeries, fps
from sympy_extras.series.fourier import FiniteFourierSeries, FourierSeries, fourier_series
from sympy_extras.series.sequences import RecursiveSeq, SeqFormula, SeqPer

x, y = Symbol('x'), Symbol('y')
negative = Symbol('m', negative=True)
real = Symbol('r', real=True)


def at(e: Expr, values: dict[Symbol, float]) -> complex:
    """The value of ``e`` at a point (binary fractions)."""
    return complex(e.subs({s: Rational(int(v*2**10), 2**10) for s, v in values.items()}).evalf(20))


def close(f: Callable[[mpmath.mpf], mpmath.mpc], point: str, value: complex, error: float = 1e-3) -> bool:
    """Whether ``f`` at ``point`` is near ``value``, with 80 digits."""
    with mpmath.workdps(80):
        return bool(abs(f(mpmath.mpf(point)) - value) < error)


# ----------------------------------------------------------------------
# limits


def test_l1_cancelling_terms_with_an_exponential() -> None:
    # the first term of the expansion, truncated before exp(-1/y), was taken for the function: 1/2, -1, oo, oo
    e = (sqrt(1 + y + y*exp(-1/y)) - sqrt(1 + y))/y
    assert limit(e, y, 0) == 0
    assert close(lambda t: (mpmath.sqrt(1 + t + t*mpmath.exp(-1/t)) - mpmath.sqrt(1 + t))/t, '0.01', 0)
    assert limit((1/(1 + y + y*exp(-1/y)) - 1/(1 + y))/y, y, 0) == 0
    assert limit(x*(sqrt(x**3 + x**2 + x*exp(-x)) - sqrt(x**3 + x**2)), x, oo) == 0
    assert close(lambda t: t*(mpmath.sqrt(t**3 + t**2 + t*mpmath.exp(-t)) - mpmath.sqrt(t**3 + t**2)), '40', 0)
    assert limit((exp(-sqrt(x)) + sqrt(exp(x)))**2 - (sqrt(exp(x)) + log(x)/x)**2, x, oo) == -oo


def test_l4_the_sign_of_the_variable_and_the_direction() -> None:
    # 1/z of a negative variable was given a positive one: -oo, -oo, 1, I
    m = negative
    assert limit(m + sqrt(m**2 + 1), m, -oo) == 0
    assert limit(m + sqrt(m**2 + m), m, -oo) == Rational(-1, 2)
    assert close(lambda t: t + mpmath.sqrt(t**2 + t), '-1e6', -0.5)
    assert limit(abs_(m + 1)/m, m, -oo) == -1
    assert limit(sqrt(-m)/sqrt(m), m, -oo) == -I
    assert close(lambda t: mpmath.sqrt(-t)/mpmath.sqrt(t), '-1e6', -1j)


def test_l5_sign_functions_of_an_argument_which_is_not_real() -> None:
    # Abs, arg and sign were replaced by the sign of the leading term: 0, -I, oo
    assert limit(arg(real + I*real**2)/real, real, 0, '+') == 1
    assert close(lambda t: mpmath.arg(t + 1j*t**2)/t, '1e-6', 1)
    assert limit((abs_(-1 + I*x) - 1)/x, x, 0, '+') == 0
    assert close(lambda t: (abs(-1 + 1j*t) - 1)/t, '1e-6', 0)
    assert limit(x/abs_(sqrt(x**2 - 1)), x, -1, '+') == -oo


def test_l7_products_with_as_many_factors_as_the_variable() -> None:
    # rf(x**2, x) was replaced by its leading power for a fixed number of factors: oo
    assert limit(rf(x**2, x)/x**(2*x), x, oo) == exp(Rational(1, 2))
    assert close(lambda t: mpmath.rf(t**2, t)/t**(2*t), '4000', float(mpmath.exp(0.5)))
    assert limit(rf(x, x)*gamma(x)/gamma(2*x), x, oo) == 1
    assert limit(ff(x**2, x)/x**(2*x), x, oo) == exp(Rational(-1, 2))
    assert close(lambda t: mpmath.ff(t**2, t)/t**(2*t), '4000', float(mpmath.exp(-0.5)))


@pytest.mark.parametrize('e', [cos(log(x)), sin(log(x - x**2)), cos(log(x) + I)])
def test_l9_no_real_bounds_off_the_real_axis(e: Expr) -> None:
    # AccumBounds(-1, 1), and cos(log(-1e-9)) is about -3 + 11*I
    assert isinstance(limit(e, x, 0, '-'), Limit)
    assert abs(mpmath.cos(mpmath.log(mpmath.mpf('-1e-9')))) > 2


def test_l9_the_real_side() -> None:
    assert limit(cos(log(x)), x, 0, '+') == AccumBounds(Integer(-1), Integer(1))


def test_l10_an_infinite_modulus_with_a_turning_phase() -> None:
    # oo
    assert limit(exp(1/x**2 + I/x), x, 0, '+') == zoo
    assert limit(x**(1/x), x, 0, '-') == zoo
    assert limit(exp(x + I), x, oo) == zoo
    # the phases which settle keep their direction
    assert limit(I*exp(x), x, oo) == oo*I
    assert limit(exp(exp(x) + I/x), x, oo) == oo


def test_l13_exponents_whose_limit_is_a_constant() -> None:
    # NotImplementedError: the constant atan(2) was rewritten with complex logarithms, of unknown sign
    assert limit(exp(-x*atan(2)), x, oo) == 0
    assert limit(x**atan(x + 2), x, 0, '+') == 0
    assert limit(x**(-atan(x + 2)), x, 0, '+') == oo


def test_l16_an_oscillation_of_a_radical_argument() -> None:
    # did not end
    one = AccumBounds(Integer(-1), Integer(1))
    assert limit(1/x - sin((x**Rational(3, 2) + sqrt(x) + 1)**3), x, oo) == one
    assert limit(exp(-x) - sin((sqrt(x)*(x + 1) + 1)**3), x, oo) == one


def test_l17_two_sided_limits_with_an_unknown_side() -> None:
    # ValueError "the limit does not exist", from comparing a value with an unevaluated limit
    assert isinstance(limit(x*loggamma(1/x), x, 0, '+-'), Limit)
    assert isinstance(limit(zeta(1/x), x, 0, '+-'), Limit)


def _contains(o: Expr, e: Expr) -> Optional[bool]:
    assert isinstance(o, Order)
    return o.contains(e)


# ----------------------------------------------------------------------
# order terms, residues, expansions at infinity


def test_o1_order_at_infinity_of_a_cancelling_difference() -> None:
    # O(0, (x, oo)): the inverse of the variable was not known positive
    e = sqrt(x)*sqrt(x + 1) - x
    assert order(e, (x, oo)) == order(1, (x, oo))
    assert close(lambda t: mpmath.sqrt(t)*mpmath.sqrt(t + 1) - t, '1e6', 0.5)
    assert order(sqrt(x**2 + 1) - x, (x, oo)) == order(1/x, (x, oo))
    assert _contains(order(sqrt(x**2 + 1) + x, (x, -oo)), 1/x) is True


@pytest.mark.parametrize('power', [0, 1, 2, 3, 5])
@pytest.mark.parametrize('name', ['exp', 'sin', 'cos'])
def test_o2_residue_at_an_essential_singularity(power: int, name: str) -> None:
    # 0 from the powers 2 on: exp(1/x) was ignored in the order of x**2*exp(1/x)
    e = {'exp': exp(1/x), 'sin': sin(1/x), 'cos': cos(1/x)}[name]
    f = {'exp': mpmath.exp, 'sin': mpmath.sin, 'cos': mpmath.cos}[name]
    # the integral over the unit circle, by the trapezoidal rule
    roots = [mpmath.expjpi(mpmath.mpf(2*j)/64) for j in range(64)]
    value = mpmath.fsum(z**(power + 1)*f(1/z) for z in roots)/64
    assert abs(complex(residue(x**power*e, x, 0).evalf()) - value) < 1e-12


def test_o2_the_order_of_an_essential_singularity() -> None:
    # 2
    with pytest.raises(NotImplementedError):
        order(x**2*exp(1/x)).getn()
    assert order(x**2*log(x)).getn() == 2


def test_o4_two_variables_at_infinity() -> None:
    # x*y was absorbed: at x = y = t it is t**2, and x + y is 2*t
    o = order(x + y, (x, oo), (y, oo))
    assert _contains(o, x*y) is not True
    assert (o + x*y).has(x*y)
    assert _contains(order(x + y, (x, 0), (y, 0)), x*y) is True


def test_o5_a_variable_replaced_by_another() -> None:
    # ValueError "Variables are supposed to be unique symbols"
    assert order(x*y, x, y).subs(x, y) == order(y**2)
    assert order(x + y, x, y).subs(y, x) == order(x)
    assert order(x*y, x, y).subs(x, y**2) == order(y**3)


def test_o8_a_sum_which_vanishes_at_the_point() -> None:
    # x - 1 + O(x - 1, (x, 1)) kept x - 1
    o = order(x - 1, (x, 1))
    assert x - 1 + o == o
    assert x**2 - 1 + o == o
    assert x - 1 + order(sqrt(x - 1), (x, 1)) == order(sqrt(x - 1), (x, 1))
    assert (x**2 + o).has(x**2)
    assert not isinstance(sqrt(x - 1) + o, Order)


def test_o10_the_order_of_zero() -> None:
    # O(0), a term which is not 0
    assert order(x - 1, (x, 1)).subs(x, 1) == 0
    assert order(0, x) == 0


def test_multiples_of_the_error_function_at_infinity() -> None:
    # PoleError "Cannot expand exp(-1/_k**2) around 0", while erf(x) was expanded
    assert (2*erf(x)).series(x, oo).removeO() == 2
    assert (x*erf(x)).series(x, oo).removeO() == x
    assert erf(-x).series(x, oo).removeO() == -1
    assert erf(x).series(x, -oo).removeO() == -1
    assert close(lambda t: 2*mpmath.erf(t), '10', 2, 1e-6)
    # the terms which grow stay
    assert (2*erfi(x)).series(x, oo).has(exp(x**2))
    s = (2*Ei(x)).series(x, oo, 4).removeO()
    assert abs(float((s.subs(x, 200)*exp(-200)).evalf())*200 - 2*200*mpmath.ei(200)*mpmath.exp(-200)) < 1e-5


# ----------------------------------------------------------------------
# formal power series


def series_of(f: Expr, x0: Expr = Integer(0), dir: int = 1) -> FormalPowerSeries:
    found = fps(f, x, x0, dir)
    assert isinstance(found, FormalPowerSeries)
    return found


def value(e: Expr, point: Expr) -> complex:
    return complex(e.subs(x, point).evalf(30))


def agrees(terms: Expr, f: Callable[[mpmath.mpf], mpmath.mpc], point: Rational, error: float) -> bool:
    """Whether a truncation is near the function at the point."""
    with mpmath.workdps(30):
        exact = complex(f(mpmath.mpf(point.p)/point.q))
    return abs(value(terms, point) - exact) < error


def test_p3_irreducible_quadratic_denominators() -> None:
    # did not end: the recurrence of three terms of atan(x/(1 + x))
    assert series_of(atan(x/(1 + x))).truncate(6) == x - x**2 + 2*x**3/3 - 4*x**5/5 + order(x**6)
    assert agrees(series_of(atan(x/(1 + x))).polynomial(12), lambda t: mpmath.atan(t/(1 + t)), Rational(1, 20), 1e-13)
    assert series_of(1/(x**2 + x + 1)).polynomial(6) == 1 - x + x**3 - x**4


def test_p4_terms_with_different_symbolic_factors() -> None:
    # stayed unevaluated
    b, n = Symbol('b'), Symbol('n')
    s = series_of(b*exp(x) + sin(x)).polynomial(5)
    assert (s - (b*(1 + x + x**2/2 + x**3/6 + x**4/24) + x - x**3/6)).expand() == 0
    t = series_of(x**n*cos(x) + x**(n + 1)*sin(x)).polynomial(5)
    assert (t.subs(n, 3).expand() - (x**3 + x**5/2 - x**7/8)).expand() == 0


def test_p6_a_factor_with_the_variable_and_a_parameter() -> None:
    # x*exp(b*x) - x**3*exp(b*x)/6 + O(x**4)
    b = Symbol('b')
    s = series_of(exp(b*x)*sin(x))
    assert (s.polynomial(4) - (x + b*x**2 + (b**2/2 - Rational(1, 6))*x**3)).expand() == 0
    assert agrees(s.polynomial(9).subs(b, 2), lambda t: mpmath.exp(2*t)*mpmath.sin(t), Rational(1, 20), 1e-12)
    assert (series_of((1 + x)**b).polynomial(3) - (1 + b*x + b*(b - 1)/2*x**2)).expand() == 0
    # the derivative in the parameter multiplied the coefficients by the exponents of x
    derivative = s.diff(b)
    assert isinstance(derivative, FormalPowerSeries)
    assert agrees(derivative.polynomial(9).subs(b, 2), lambda t: t*mpmath.exp(2*t)*mpmath.sin(t), Rational(1, 20), 1e-11)


@pytest.mark.parametrize('f, x0, dir, point', [
    (1/(1 + x), oo, 1, Rational(50)), (exp(1/x), oo, 1, Rational(50)), (1/(1 + x), -oo, 1, Rational(-50)),
    (exp(1/x), -oo, 1, Rational(-50)), (exp(2*x), Integer(0), -1, Rational(-1, 50)), (log(x), Integer(1), 1, Rational(51, 50)),
    (exp(x), Integer(2), 1, Rational(101, 50)), (exp(x), Integer(2), -1, Rational(99, 50)),
    (cos(x) + log(x), Integer(0), 1, Rational(1, 50)), (exp(x)/x**3, Integer(0), 1, Rational(1, 50)),
    (sqrt(x)*exp(1/x), oo, 1, Rational(50)), (sqrt(x - 1)*exp(x), Integer(1), 1, Rational(51, 50)),
    (sqrt(-x)*exp(x), Integer(0), -1, Rational(-1, 50))])
def test_p7_p15_derivative_and_integral_at_every_point(f: Expr, x0: Expr, dir: int, point: Rational) -> None:
    # the powers of the local variable were taken for powers of x: 1/(1 + x) at oo had the derivative
    # 1 - 2/x + 3/x**2, exp(2*x) from the left -2 - 4*x; and the constant of the integral was that of the
    # point 0. The factor sqrt(x - 1) of the coefficients was sqrt(x) after the first
    s = series_of(f, x0, dir)
    assert abs(value(s.polynomial(8), point) - value(f, point)) < 1e-9
    derivative = s.diff(x)
    assert isinstance(derivative, FormalPowerSeries)
    assert abs(value(derivative.polynomial(8), point) - value(f.diff(x), point)) < 1e-6
    integral = s.integrate(x)
    assert isinstance(integral, FormalPowerSeries)
    assert abs(value(integral.polynomial(8), point) - value(integral.function, point)) < 1e-8
    # and the function of the integral has the derivative f
    slope = value(integral.function, point + Rational(1, 10**6)) - value(integral.function, point - Rational(1, 10**6))
    assert abs(slope*500000 - value(f, point)) < 1e-4*abs(value(f, point))


def test_p8_composition_and_inverse_below_the_start_of_the_formula() -> None:
    # nan: the formula of the coefficients of x*log(1 + x) holds from 2 on
    f = series_of(1 + x*log(1 + x))
    point = Rational(1, 50)
    assert agrees(f.inverse(x).polynomial(8), lambda t: 1/(1 + t*mpmath.log(1 + t)), point, 1e-12)
    assert agrees(f.compose(series_of(sin(x)), x).polynomial(8),
                  lambda t: 1 + mpmath.sin(t)*mpmath.log(1 + mpmath.sin(t)), point, 1e-12)
    assert agrees(series_of(exp(x)).compose(series_of(x*log(1 + x)), x).polynomial(8),
                  lambda t: mpmath.exp(t*mpmath.log(1 + t)), point, 1e-12)
    # the constant factor was left out of the inverse, and of the second factor of a product
    b = Symbol('b')
    assert series_of(b*exp(x)).inverse(x).polynomial(3).subs(b, 2).expand() == (1 - x + x**2/2)/2
    product = series_of(exp(x)).product(series_of(b*exp(x)), x).polynomial(3)
    assert (product - b*(1 + 2*x + 2*x**2)).expand() == 0
    # a series with other terms than powers has no such formula
    with pytest.raises(ValueError):
        series_of(cos(x) + log(x)).inverse(x).polynomial(3)


def test_p8_composition_at_another_point() -> None:
    # the inner series has to go to the point of the outer: for the value 0 the sum was that of f(1 + g(x))
    one = Integer(1)
    composed = series_of(exp(x), one).compose(series_of(x**2, one), x)
    assert agrees(composed.polynomial(9), lambda t: mpmath.exp(t**2), Rational(51, 50), 1e-12)
    left = series_of(exp(x), one, -1).compose(series_of(x**2, one, -1), x)
    assert agrees(left.polynomial(9), lambda t: mpmath.exp(t**2), Rational(49, 50), 1e-12)
    with pytest.raises(ValueError):
        series_of(exp(x), one).compose(series_of(log(x), one), x)


def test_p9_logarithms_and_negative_powers() -> None:
    # -oo + O(x), EulerGamma + O(x), O(x)
    s = series_of(cos(x) + log(x))
    assert s.truncate(1) == 1 + log(x) + order(x)
    assert s[0] == 1 + log(x) and s[1] == 0
    assert series_of(Ci(x)).truncate(1) == EulerGamma + log(x) + order(x)
    assert series_of(exp(x)/x**3).truncate(1) == x**(-3) + x**(-2) + 1/(2*x) + Rational(1, 6) + order(x)
    assert series_of(exp(x)/x**3).truncate(-1) == x**(-3) + x**(-2) + order(1/x)
    # x*log(x) is not of the order of x
    assert series_of(cos(x) + x*log(x)).truncate(1) == 1 + order(x*log(x))
    assert fps(log(x), x) == log(x)
    # the negative powers of one factor and the terms past the truncation of the other
    product = series_of(exp(x)/x**3).product(series_of(cos(x)), x).polynomial(3)
    assert agrees(product, lambda t: mpmath.exp(t)*mpmath.cos(t)/t**3, Rational(1, 100), 1e-5)


def test_p13_a_term_without_a_formula() -> None:
    # a series with a term without a formula (tan(x) has one since the series round, task FPS: the Bernoulli
    # numbers)
    assert fps(exp(x) + exp(sin(x)), x) == exp(x) + exp(sin(x))


def test_p1_polynomials_at_another_point() -> None:
    assert (series_of(x**5 + 3*x, Integer(1)).polynomial(7) - x**5 - 3*x).expand() == 0


def test_p16_fractional_powers_at_infinity() -> None:
    # did not end
    s = series_of(sqrt(x)*exp(1/x), oo).truncate(4)
    assert agrees(s.removeO(), lambda t: mpmath.sqrt(t)*mpmath.exp(1/t), Rational(50), 1e-7)


# ----------------------------------------------------------------------
# Ei and li next to their logarithmic points from one side


@pytest.mark.parametrize('side, dir', [(1, '+'), (-1, '-')])
@pytest.mark.parametrize('c', [1, -1, 2, -3])
def test_exponential_integrals_from_one_side(c: int, side: int, dir: str) -> None:
    # found with P7: the expansion of Ei(-w) at 0 from the right had I*pi, for a w without assumptions, in a sum
    # with another function; li(1 + w) too from the left
    w = Symbol('w')
    h = mpmath.mpf('1e-12')*side
    for f, g in ((Ei(c*w), mpmath.ei(c*h)), (li(1 + c*w), mpmath.li(1 + c*h))):
        found = limit(f - log(w) + (1 - exp(-w))/w - 1, w, 0, dir)
        assert abs(complex(found.evalf()) - complex(g - mpmath.log(h))) < 1e-3


# ----------------------------------------------------------------------
# Fourier series and sequences

n, m = Symbol('n'), Symbol('m')


def fourier(f: Expr, v: Symbol = x) -> FourierSeries:
    found = fourier_series(f, (v, -pi, pi))
    assert isinstance(found, FourierSeries)
    return found


def test_s2_a_sum_of_fourier_series_in_two_variables() -> None:
    # cos(y) stayed in the terms of a series in x
    total = fourier(x**2) + fourier(y**2, y)
    assert isinstance(total, FourierSeries) and total.x == x
    assert total.truncate(3) == fourier(2*x**2).truncate(3)
    # the variable is a parameter of the other: not renamed onto it
    assert not isinstance(fourier(x) + fourier(x*y, y), FourierSeries)


def test_s3_the_interval_of_a_shifted_or_scaled_series() -> None:
    # 0 for both differences: the interval of the series of x stayed (-pi, pi)
    s = fourier(x)
    shifted, scaled = s.shiftx(1), s.scalex(2)
    assert isinstance(shifted, FourierSeries) and isinstance(scaled, FourierSeries)
    assert shifted.period == (-pi - 1, pi - 1) and scaled.period == (-pi/2, pi/2)
    assert shifted - s.shift(1) != 0
    with pytest.raises(ValueError):
        scaled - s.scale(2)
    # the function on the interval is the sum: 4000 terms at a point inside
    for series, point in ((shifted, -2.0), (scaled, 1.0)):
        with mpmath.workdps(15):
            b = mpmath.fsum(2*(-1)**(k + 1)*mpmath.sin(k*(point + 1 if series is shifted else 2*point))/k
                            for k in range(1, 4001))
        assert abs(at(series.function, {x: point}) - complex(b)) < 1e-2
        a, c = series.period
        assert float(a.evalf()) < point < float(c.evalf())


def test_s4_a_parameter_with_the_name_of_the_index() -> None:
    # [0, 2, 6, 12] and [0, 1, 8, 27]: the parameter n became the index
    a, b = SeqFormula(n, (n, 0, oo)), SeqFormula(n*m, (m, 0, oo))
    pa, pb = SeqPer((n, 1), (n, 0, oo)), SeqPer((n*m, 2), (m, 0, oo))
    for s, t in ((a, b), (b, a), (pa, pb), (pb, pa), (a, pb)):
        assert (s + t)[:4] == [s.coeff(i) + t.coeff(i) for i in range(4)]
        assert [(e - s.coeff(i)*t.coeff(i)).expand() for i, e in enumerate((s*t)[:4])] == [0]*4
    assert (a*pb).free_symbols == {n}


def test_periodic_sequences_with_other_first_points() -> None:
    # the first elements were added at the first common point: 2, 4, 2, 4
    s = SeqPer((1, 2), (n, 0, oo)) + SeqPer((1, 2), (n, 1, oo))
    assert s[:4] == [3, 3, 3, 3]
    a, b = SeqPer((1, 2, 5), (n, -oo, 7)), SeqPer((3, 4), (n, 0, 4))
    assert [(a*b).coeff(i) for i in range(5)] == [a.coeff(i)*b.coeff(i) for i in range(5)]


def test_s6_a_multiple_of_a_recursive_sequence() -> None:
    # NotImplementedError
    f = Function('f')
    fib = RecursiveSeq(f(n - 1) + f(n - 2), f(n), n, [0, 1])
    assert (fib - fib)[:6] == [0]*6
    assert (-fib)[:6] == [0, -1, -1, -2, -3, -5]
    assert fib.coeff_mul(m)[:4] == [0, m, m, 2*m]


def test_s7_a_finite_and_an_infinite_fourier_series() -> None:
    # an Add in one order, integrals in the other
    s = fourier_series(sin(x) + sin(2*x) + sin(3*x) + sin(4*x), (x, -pi, pi))
    expected = 3*sin(x) + 5*sin(3*x)/3 + sin(4*x)/2 + 2*sin(5*x)/5
    for total in (s + fourier(x), fourier(x) + s):
        assert isinstance(total, FourierSeries) and total.truncate(4) == expected


def test_s8_a_sigma_approximation_past_the_last_term() -> None:
    # IndexError
    s = fourier_series(sin(x) + sin(2*x), (x, -pi, pi))
    assert isinstance(s, FiniteFourierSeries)
    assert s.sigma_approximation(5) == sin(x)*sinc(pi/5) + sin(2*x)*sinc(2*pi/5)


def test_s9_indices_from_the_end() -> None:
    # AttributeError, [] and []
    s = SeqFormula(n**2, (n, 0, 5))
    squares: list[Expr] = [Integer(i*i) for i in range(6)]
    assert s[Integer(2)] == 4 and s[-1] == 25
    for index in (slice(1, -1), slice(None, None, -1), slice(-3, None), slice(4, 1, -2), slice(-2, 0, -1), slice(0, 6, 2)):
        assert s[index] == squares[index]
    infinite = SeqFormula(n**2, (n, 0, oo))
    with pytest.raises(ValueError):
        infinite[1:-1]
    with pytest.raises(IndexError):
        infinite[-1]
    assert series_of(exp(x))[Integer(2)] == x**2/2


# ----------------------------------------------------------------------
# singularities, bounds, Lerch transcendent


def test_u3_u5_u6_points_where_a_function_jumps_or_is_singular() -> None:
    # [] for all of them
    assert singularities(gamma(x), x, (x > -3) & (x < 1)) == [-2, -1, 0]
    assert singularities(gamma(x), x) is None
    assert singularities(factorial(x), x, (x > -3) & (x < 1)) == [-2, -1]
    assert singularities(digamma(x), x, x > 0) == []
    assert singularities(zeta(x), x) == [1] and singularities(li(x), x) == [0, 1]
    assert singularities(Ei(x), x) == [0]
    one = Integer(1)
    assert discontinuities(acot(x), x, -one, one) == [0]
    assert discontinuities(acot(x**2 + 1), x, -one, one) == []
    assert discontinuities(floor(x), x, -one, one) == [0]
    assert discontinuities(frac(x**2), x, Integer(0), Integer(2)) == [1, sqrt(2), sqrt(3)]


def test_u7_the_absolute_value_of_bounds_of_unknown_sign() -> None:
    # AccumBounds(-5, -4) at -5
    found = abs_(AccumBounds(real, real + 1))
    assert found.subs(real, -5) == AccumBounds(Integer(4), Integer(5))
    assert found.subs(real, Rational(-1, 3)) == AccumBounds(Integer(0), Rational(2, 3))
    assert found.subs(real, 5) == AccumBounds(Integer(5), Integer(6))


@pytest.mark.parametrize('s, a', [(1, Rational(1, 3)), (1, Rational(5, 3)), (1, Rational(-1, 4)), (3, Rational(7, 3))])
def test_expanded_lerch_transcendent_has_a_value(s: int, a: Rational) -> None:
    # log(1 - exp_polar(4*I*pi/3)*z**(1/3)), without a numerical value
    expanded = expand_func(lerchphi(x, s, a))
    assert not expanded.has(LerchPhi)
    for z in (Rational(1, 2), Rational(-1, 2), Rational(1, 4) + I/3, Rational(-3)):
        exact = mpmath.lerchphi(mpmath.mpmathify(complex(z.evalf())), s, mpmath.mpf(a.p)/a.q)
        assert abs(value(expanded, z) - complex(exact)) < 1e-10


def test_reciprocal_gammas_of_an_integer_variable() -> None:
    # exactly 0 from an index on, whatever the other factors; it came from the product 0*gamma(-oo), and with this
    # refused the limit stayed unevaluated, and zeilberger_sum(binomial(n, k), (k, 0, oo)) was None
    n, k = Symbol('n', integer=True, nonnegative=True), Symbol('k', integer=True, nonnegative=True)
    assert limit(-gamma(n + 1)/(gamma(k)*gamma(n + 2 - k)), k, oo) == 0
    assert limit(1/gamma(3 - k), k, oo) == 0
    assert limit(5**k*gamma(k)/gamma(3 - k)**2 + 1/k + 2, k, oo) == 2
    assert limit(1/(gamma(x)*gamma(3 - x)), x, oo) == 0
    # no zero: a real variable, an argument which is no integer, a pole above
    assert limit(1/gamma(3 - x), x, oo) != 0
    assert limit(1/gamma(Rational(7, 2) - k), k, oo) != 0
    assert limit(gamma(2 - k)/gamma(3 - k), k, oo) != 1
