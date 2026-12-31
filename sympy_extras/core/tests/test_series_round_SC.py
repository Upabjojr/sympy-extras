"""Regression tests of the series round, task SC (series in the core:
``core/series.py``, ``core/order.py``, ``functions/elementary/_series.py``).

Every series is checked against mpmath on the function written by hand:
the remainder ``f - P`` divided by the order term claimed must stay
bounded (and not grow, which a missing power of ``log(x)`` shows) at
points ever closer to the point of expansion."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import mpmath
import pytest

from sympy_extras.core._precision import working_digits
from sympy_extras.core import Float, Integer, Rational, S, Symbol
from sympy_extras.core.add import Add
from sympy_extras.core.expr import Expr, ExprLike
from sympy_extras.core.order import Order, OrderSpec, order
from sympy_extras.functions import besselk, cos, exp, log, sin, sqrt

x = Symbol('x')


def value(e: Expr, s: Symbol, point: Expr) -> mpmath.mpc:
    """The value of an explicit expression at a point, with 60 digits."""
    v = e.subs(s, point).evalf(60)
    real, imaginary = v.as_real_imag()
    return mpmath.mpc(str(real.evalf(60)), str(imaginary.evalf(60)))


def remainder_ratios(series: Expr, f: Callable[[mpmath.mpf], mpmath.mpc], s: Symbol,
                     points: Sequence[Expr]) -> list[float]:
    """``|f - P|/|g|`` at the points, ``P`` the terms of the series and
    ``g`` the expression of its order term."""
    o = series.getO()
    assert isinstance(o, Order)
    ratios: list[float] = []
    with working_digits(60):
        for point in points:
            t = mpmath.mpf(str(point.evalf(60)))
            difference = f(t) - value(series.removeO(), s, point)
            ratios.append(float(abs(difference)/abs(value(o.expr, s, point))))
    return ratios


def bounded(ratios: list[float]) -> bool:
    """The remainder is of the order claimed: the ratios do not grow."""
    return ratios[-1] <= 1.1*ratios[0] + 1e-30


small: list[Expr] = [Rational(1, 10**6), Rational(1, 10**8), Rational(1, 10**10)]


def test_series_at_a_float_point() -> None:
    # sqrt(1 - x**2).series(x, 0.1) was O(1, (x, 1/10)): the point of the order term was rationalised (by the
    # limit which moved it), every term in x - 0.1 was O(1) at 1/10 and absorbed (sympy/sympy#23727)
    s = sqrt(1 - x**2).series(x, Float(0.1), 4)
    assert s.removeO() != 0 and len(Add.make_args(s.removeO())) >= 3
    o = s.getO()
    assert isinstance(o, Order) and o.point == (Float(0.1),)
    # (float coefficients: 15 digits, the points not too close)
    points: list[Expr] = [Float(0.1) + Rational(1, 10**k) for k in (2, 3)]
    ratios = []
    with working_digits(40):
        for point in points:
            t = mpmath.mpf(str(point.evalf(40)))
            ratios.append(abs(mpmath.sqrt(1 - t**2) - value(s.removeO(), x, point))/abs(t - mpmath.mpf('0.1'))**4)
    assert all(r < 1 for r in ratios)
    # log(x/(1 - x)) at 0.491 to O(1): its value there (sympy/sympy#18842)
    s = log(x/(1 - x)).series(x, Float(0.491), n=1)
    assert abs(complex(s.removeO()) - float(mpmath.log(mpmath.mpf('0.491')/mpmath.mpf('0.509')))) < 1e-14
    # to O((x - 0.491)**3) it was -0.036 + O(...): the constant term of (x + 0.491)/((0.509 - x)*0.9646) - 1 in
    # floating point was 2.2e-16, not 0, and the linear term was lost; now computed at the exact binary value
    s = log(x/(1 - x)).series(x, Float(0.491), 3)
    assert len(Add.make_args(s.removeO())) == 3
    with working_digits(40):
        for k in (2, 3):
            point = Float(0.491) + Rational(1, 10**k)
            t = mpmath.mpf(str(point.evalf(40)))
            remainder = mpmath.log(t/(1 - t)) - value(s.removeO(), x, point)
            assert abs(remainder)/abs(t - mpmath.mpf('0.491'))**3 < 10  # (f'''/6 is 5.3 there)
    # a coefficient without fractions is kept exact: I*pi of log(x - 0.1) from the left
    assert log(x - Float(0.1)).series(x, Float(0.1), 2, '-') == log(Float(0.1) - x) + S.ImaginaryUnit*S.Pi
    # the terms of exp(x) at 0.1 were found to be in O((x - 0.1)**3, (x, 0.1)): the limit of the ratio at the
    # rationalised point was 5.6e-18, not 0
    s = exp(x).series(x, Float(0.1), 3)
    assert len(Add.make_args(s.removeO())) == 3
    o = Order((x - Float(0.1))**3, (x, Float(0.1)))
    assert o.contains(Float(1.1)) is False and o.contains(x - Float(0.1)) is False
    assert o.contains((x - Float(0.1))**4) is True


def test_the_power_of_log_of_the_order_term() -> None:
    # log(x)/(1 + x*log(x)) was log(x) - x*log(x)**2 + O(x**2*log(x)), its remainder x**2*log(x)**3 (SymPy
    # 1.14 the same): the binomial series of 1/(1 + x*log(x)) counts log(x) as a constant
    e = log(x)/(1 + x*log(x))
    s = e.series(x, S(0), 2)
    o = s.getO()
    assert isinstance(o, Order) and o.contains(x**2*log(x)**3) is True
    assert bounded(remainder_ratios(s, lambda t: mpmath.log(t)/(1 + t*mpmath.log(t)), x, small))
    # 1/(1 - x**2*log(x)) was 1 + O(x**2), its remainder x**2*log(x)
    s = (1/(1 - x**2*log(x))).series(x, S(0), 2)
    assert bounded(remainder_ratios(s, lambda t: 1/(1 - t**2*mpmath.log(t)), x, small))
    # log(1 + x*log(x))/log(x) was x + O(x**2), its remainder -x**2*log(x)/2
    s = (log(1 + x*log(x))/log(x)).series(x, S(0), 3)
    assert bounded(remainder_ratios(s, lambda t: mpmath.log(1 + t*mpmath.log(t))/mpmath.log(t), x, small))
    # 1/(1 + x*log(x)**2) was 1 - x*log(x)**2 + O(x**2), its remainder x**2*log(x)**4
    s = (1/(1 + x*log(x)**2)).series(x, S(0), 2)
    assert bounded(remainder_ratios(s, lambda t: 1/(1 + t*mpmath.log(t)**2), x, small))
    # besselk(0, x)/(1 + x*log(x)) was ... + O(x**2*log(x)), its remainder -x**2*log(x)**3
    s = (besselk(0, x)/(1 + x*log(x))).series(x, S(0), 2)
    assert bounded(remainder_ratios(s, lambda t: mpmath.besselk(0, t)/(1 + t*mpmath.log(t)), x, small))
    # a term of the order asked for kept, with its remainder: x**2*log(x)**2 + O(x**2) for atan(x*log(x))**2
    from sympy_extras.functions import atan
    s = (atan(x*log(x))**2).series(x, S(0), 2)
    assert s.removeO() == x**2*log(x)**2
    # where the order term is right it stays: x**x
    s = (x**x).series(x, S(0), 3)
    assert s.getO() == Order(x**3*log(x)**3)
    assert bounded(remainder_ratios(s, lambda t: t**t, x, small))


large: list[Expr] = [Integer(10)**6, Integer(10)**8, Integer(10)**10]


def test_a_leading_coefficient_which_vanishes_for_some_parameters() -> None:
    from sympy_extras.functions import abs_, im, re
    a = Symbol('a')
    # log(sqrt(a**2) - a + x) was log(-a + sqrt(a**2)) - x/(a - sqrt(a**2)) + O(x**2), which divides by 0 for
    # every a with re(a) > 0 (log(x) there); sqrt(Abs(a) - a + x**2) was sqrt(-a + Abs(a)) + O(x**2), O(x**2)
    # for a > 0 where it is x (SymPy: x, wrong for a < 0): refused
    for e in (log(sqrt(a**2) - a + x), sqrt(abs_(a) - a + x**2), 1/((sqrt(a**2) - a)*x + x**2)):
        with pytest.raises(NotImplementedError):
            e.series(x, S(0), 3)
    # a constant which is 0 for every a: log(x + re(a)**2 + im(a)**2 - Abs(a)**2) had log(0) and x/0 terms
    assert log(x + re(a)**2 + im(a)**2 - abs_(a)**2).series(x, S(0), 2) == log(x)
    # sin(a)**2 + cos(a)**2 - 1 evaluates to noise (7.8e-149 at a = 7/3): a zero, not a value; exp(-50*a**2), as
    # small there, is not noise
    assert log(sin(a)**2 + cos(a)**2 - 1 + x).series(x, S(0), 2) == log(x)
    assert log(exp(-50*a**2) + x).series(x, S(0), 2).removeO() == log(exp(-50*a**2)) + x*exp(50*a**2)
    # zero at isolated values only (a = 0): the generic series, as before
    s = log(a + x).series(x, S(0), 2)
    assert s.removeO() == log(a) + x/a
    # decided by the assumptions: as before
    p = Symbol('p', positive=True)
    assert log(sqrt(p**2) - p + x).series(x, S(0), 2) == log(x)


def test_inverse_functions_of_an_argument_which_tends_to_infinity() -> None:
    from sympy_extras.core import oo
    from sympy_extras.functions import acosh, acoth, acsc, asec, asin, asinh, atanh
    # acosh(x).series(x, oo) raised PoleError("Asymptotic expansion of Acosh around [oo] is not implemented",
    # SymPy 1.14 too), as did asinh, asin, acos, atanh, acoth, asec, acsc, asech, acsch at an infinite argument
    cases: list[tuple[Expr, Callable[[mpmath.mpf], mpmath.mpc]]] = [
        (acosh(x), mpmath.acosh), (asinh(x), mpmath.asinh), (asin(x), mpmath.asin),
        (atanh(x), mpmath.atanh), (acoth(x), mpmath.acoth), (asec(x), mpmath.asec), (acsc(x), mpmath.acsc)]
    for e, f in cases:
        s = e.series(x, oo, 4)
        o = s.getO()
        assert isinstance(o, Order) and o.point == (oo,)
        ratios = []
        with working_digits(60):
            for point in large:
                t = mpmath.mpf(str(point.evalf(60)))
                ratios.append(float(abs(f(t) - value(s.removeO(), x, point))*t**4))
        assert ratios[-1] < 1, e
    # at -oo, on the cut of acosh: I*pi + log(2) - log(-1/x) - 1/(4*x**2) + ...
    s = acosh(x).series(x, -oo, 4)
    with working_digits(60):
        for point in large:
            t = -mpmath.mpf(str(point.evalf(60)))
            assert abs(mpmath.acosh(t) - value(s.removeO(), x, -point))*t**4 < 1
    # an argument whose value at the point is nan: acosh(x**2 + x) at oo
    s = acosh(x**2 + x).series(x, oo, 3)
    with working_digits(60):
        for point in large:
            t = mpmath.mpf(str(point.evalf(60)))
            assert abs(mpmath.acosh(t**2 + t) - value(s.removeO(), x, point))*t**3 < 1


def big_o(expr: ExprLike, *variables: OrderSpec) -> Order:
    """The order term ``order(expr, *variables)``, an ``Order``."""
    o = order(expr, *variables)
    assert isinstance(o, Order)
    return o


def test_order_contains_in_several_variables() -> None:
    from sympy_extras.core import oo
    y = Symbol('y')
    # O(x*y**2).contains(O(x**2*y)) was False: the limit of the ratio y/x in x alone is oo*sign(y), undecided,
    # and only the one in y was used (SymPy: None)
    assert big_o(x*y**2).contains(big_o(x**2*y)) is None
    assert big_o(x**2*y).contains(big_o(x*y**2)) is None
    # O(x**2 + y**2, x, y).contains(x*y) was False: neither O(x**2) nor O(y**2) contains x*y, their sum does
    assert big_o(x**2 + y**2, x, y).contains(x*y) is not False
    # a monomial quotient is decided by the signs of its exponents (None before)
    assert big_o(x**2*y, x, y).contains(x**3*y**2) is True
    assert big_o(x**3*y**2, x, y).contains(x**2*y) is False
    assert big_o(x*y, (x, oo), (y, oo)).contains(x/y**2) is True
    # SymPy's `in`
    assert x**2 in big_o(x) and big_o(1, x) not in big_o(x)
    with pytest.raises(TypeError):
        assert big_o(y, x, y) in big_o(x, x, y)


def test_lseries_gives_the_terms_one_by_one() -> None:
    from sympy_extras.functions import asin
    # x**(1/3) + x was one term, log(x + sqrt(x)) gave x**(3/2)/3 - x/2, asin(x) at 1 from the left gave
    # pi/2 - sqrt(2)*sqrt(1 - x): the terms between x**k and x**(k + 1) came together
    terms = (x**Rational(1, 3) + x).lseries(x)
    assert [next(terms), next(terms)] == [x**Rational(1, 3), x]
    terms = log(x + sqrt(x)).lseries(x)
    assert [next(terms) for _ in range(4)] == [log(x)/2, sqrt(x), -x/2, x**Rational(3, 2)/3]
    terms = asin(x).lseries(x, 1, '-')
    first, second = next(terms), next(terms)
    assert first == asin(Integer(1)) and second.has(sqrt(1 - x))
    terms = (x**x).lseries(x)
    assert [next(terms) for _ in range(3)] == [Integer(1), x*log(x), x**2*log(x)**2/2]
