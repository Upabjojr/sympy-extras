"""The native limit, limit_seq and series on objects of the core, checked
against hand computations (the SymPy face is tested in test_limits.py)."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core import E, Eq, I, Integer, Rational, Symbol, oo, pi, sqrt, zoo, nan
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import Limit
from sympy_extras.core.order import Order
from sympy_extras.core.logic import Boolean, and_
from sympy_extras.functions import exp, factorial, gamma, log, loggamma, sin, atan
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.sets import Integers
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.limits import _sign_dependency, limit, limit_seq, series

a, b, x, n = Symbol('a'), Symbol('b'), Symbol('x'), Symbol('n')


def test_native_limit_under_assumptions() -> None:
    assert limit(exp(a*x), x, oo, assumptions=a < 0) == 0
    assert limit(exp(a*x), x, oo, assumptions=a > 0) == oo
    assert limit(exp(a*x), x, oo, assumptions=Eq(a, 0)) == 1
    assert limit(x**a, x, oo, assumptions=a < 0) == 0
    assert limit(x**a*log(x), x, Integer(0), assumptions=a > 0) == 0
    assert limit(a**x, x, oo, assumptions=and_(a > 0, a < 1)) == 0
    assert limit(a**x, x, oo, assumptions=a > 1) == oo
    assert limit(x**b, x, oo, assumptions=and_(element(b, Integers), b > 0)) == oo
    assert limit(sin(a*x)/x, x, Integer(0)) == a
    assert limit((1 + a/x)**x, x, oo) == exp(a)


def test_native_limit_cases() -> None:
    result = limit(exp(a*x), x, oo)
    assert isinstance(result, Piecewise)
    assert [p.expr for p in result.args] == [oo, Integer(1), Integer(0)]
    assert result.subs(a, 2) == oo and result.subs(a, 0) == 1 and result.subs(a, -3) == 0
    value = limit(atan(a*x), x, oo)
    assert value.subs(a, 1) == limit(atan(x), x, oo) and value.subs(a, 0) == 0
    assert limit(exp(a*x), x, oo, assumptions=a >= 0).subs(a, 0) == 1


def test_native_negative_base() -> None:
    # |a**x| = |a|**x: zoo for a < -1, nan on the unit circle, 0 inside
    assert limit(a**x, x, oo, assumptions=a < -1) == zoo
    assert limit(a**x, x, oo, assumptions=Eq(a, -1)) == nan
    assert limit(a**x, x, oo, assumptions=and_(a > -1, a < 0)) == 0
    assert limit(a**x, x, -oo, assumptions=a < -1) == 0
    general = limit(a**x, x, oo)
    for value, expected in ((Integer(-3), zoo), (Rational(-1, 2), Integer(0)), (Integer(-1), nan),
                            (Integer(2), oo), (Rational(1, 2), Integer(0))):
        assert general.subs(a, value) == expected, value


def test_native_directed_infinity() -> None:
    # sympy-extras#52: the argument winds, so the limit is zoo, not oo
    assert limit(exp(x**2 + I*x), x, oo) == zoo
    assert limit(x*exp(-x), x, oo) == 0


def test_native_degenerate_parameter() -> None:
    # sympy-extras#30: a/b holds for b != 0 only
    value = limit((a*x + 1)/(b*x + 2), x, oo)
    assert value.subs({a: 3, b: 2}) == Rational(3, 2)
    at_zero = value.subs({a: 3, b: 0})
    assert at_zero == oo or isinstance(at_zero, Limit)


def test_sign_dependency_from_the_message() -> None:
    from sympy_extras.core import Dummy
    d = Dummy('a', real=True)
    assert _sign_dependency('Result depends on the sign of sign(%s)' % d, {d: a}) == a
    assert _sign_dependency('Result depends on the sign of -%s + 1' % d, {d: a}) == 1 - a
    assert _sign_dependency('no sign here', {d: a}) is None


def test_native_limit_seq() -> None:
    assert limit_seq(x**n/factorial(n), n) == 0
    assert limit_seq((1 + x/n)**n, n) == exp(x)
    assert limit_seq(a**n, n, assumptions=and_(a > 0, a < 1)) == 0
    assert limit_seq(a**n, n, assumptions=a > 1) == oo
    assert limit_seq(a**n, n, assumptions=and_(a > -1, a < 0)) == 0
    assert isinstance(limit_seq(a**n, n, assumptions=a < -1), Limit)
    value = limit_seq(n**a, n)
    assert value.subs(a, 2) == oo and value.subs(a, 0) == 1 and value.subs(a, -1) == 0


def test_native_series() -> None:
    assert series(sqrt(a**2 + x), x, 0, 2, assumptions=a > 0) == a + x/(2*a) + Order(x**2)
    assert series(sqrt(a**2 + x), x, 0, 2, assumptions=a < 0) == -a - x/(2*a) + Order(x**2)
    assert series(log(a*x), x, 1, 2, assumptions=a > 0).removeO() == log(a) + x - 1
    assert series(exp(a*x), x, 0, 3) == 1 + a*x + a**2*x**2/2 + Order(x**3)


def test_native_limit_of_logarithms_with_a_negative_parameter() -> None:
    # test_regions' agreeing cases: the boundary value at t = 0 came back as
    # I*a*log(-a - I*a)/2 - I*a*log(-a + I*a)/2, equal to -pi*a/4 but not
    # recognised as such, and the cases of the region integral no longer merged
    from sympy_extras.core import Dummy, pi
    t = Dummy('t', positive=True)
    r = sqrt(a**2 - t**2*a**2)/(t + 1)
    e = -a*(-I*log(-I*a + r)/2 + I*log(I*a + r)/2)
    assert limit(e, t, Integer(0), '+', assumptions=a < 0) == -pi*a/4
    assert limit(e, t, Integer(0), '+', assumptions=a > 0) == pi*a/4


def test_polylog_of_a_symbolic_order_at_one_by_cases() -> None:
    # limit(polylog(a, x), x, 1, '-') stayed a Limit (the core raises UnknownSignError for the sign of re(a) -
    # 1, and a dummy of a known sign did not carry a > 1 into it): the parameter is written a = 1 + q, 1 - q
    # with a positive dummy q in the cases, and 1 at the boundary
    import mpmath
    from sympy_extras.core import Rational
    from sympy_extras.core.relational import eq
    from sympy_extras.functions import gamma, lerchphi, polylog, zeta
    from sympy_extras.functions.elementary.piecewise import piecewise
    a, b, x = Symbol('a'), Symbol('b'), Symbol('x')
    found = limit(polylog(a, x), x, 1, '-')
    assert found == piecewise((zeta(a), a > 1), (oo, True))
    assert limit(polylog(a, x), x, 1, '-', assumptions=a > 1) == zeta(a)
    assert limit(polylog(a, x), x, 1, '-', assumptions=a < 1) == oo
    assert limit(polylog(a, x), x, 1, '-', assumptions=eq(a, 1)) == oo
    assert limit(polylog(a, x), x, 1, '-', assumptions=a > 3) == zeta(a)
    assert limit(polylog(2*a, x), x, 1, '-') == piecewise((zeta(2*a), a > Rational(1, 2)), (oo, True))
    assert limit(lerchphi(x, a, 2), x, 1, '-') == piecewise((zeta(a, 2), a > 1), (oo, True))
    assert limit(lerchphi(x, a, b), x, 1, '-', assumptions=b > 0) == piecewise((zeta(a, b), a > 1), (oo, True))
    # the singular term leads below 1, the logarithm at 1
    assert limit(polylog(a, x)*(1 - x)**(1 - a), x, 1, '-') == piecewise((oo, a >= 1), (gamma(1 - a), True))
    mpmath.mp.dps = 40
    try:
        steps = [mpmath.mpf(10)**-k for k in (10, 20, 30)]
        # above the boundary the values approach zeta(a) (slowly next to it: like h**(a - 1))
        for order in ('1.5', '1.05'):
            s = mpmath.mpf(order)
            errors = [abs(mpmath.polylog(s, 1 - h) - mpmath.zeta(s)) for h in steps]
            assert errors[0] > errors[1] > errors[2] and errors[2] < errors[0]/9
            errors = [abs(mpmath.lerchphi(1 - h, s, 2) - mpmath.zeta(s, 2)) for h in steps]
            assert errors[0] > errors[1] > errors[2] and errors[2] < errors[0]/9
        # at it and below the values grow without bound
        for order in ('1', '0.95', '0.5', '-1.5'):
            s = mpmath.mpf(order)
            values = [mpmath.polylog(s, 1 - h) for h in steps]
            assert 20 < values[0] and values[0] + 20 < values[1] and values[1] + 20 < values[2]
        # the product with (1 - x)**(1 - a) below the boundary
        for order in ('0.95', '0.5', '-1.5'):
            s = mpmath.mpf(order)
            assert abs(mpmath.polylog(s, 1 - steps[2])*steps[2]**(1 - s)/mpmath.gamma(1 - s) - 1) < 1e-1
    finally:
        mpmath.mp.dps = 15


def test_zeta_is_positive_beyond_its_pole() -> None:
    # the limit of (1 - x)**(1 - a)*polylog(a, x) for a > 1 asked for the sign of zeta(a)
    from sympy_extras.functions import zeta
    q = Symbol('q', positive=True)
    p = Symbol('p', positive=True)
    assert zeta(q + 1).is_positive is True and zeta(q + 1, p).is_positive is True
    assert zeta(q).is_positive is None and zeta(q + 1, Symbol('c')).is_positive is None


def test_hurwitz_zeta_of_a_symbolic_order_at_zero_by_cases() -> None:
    # limit(zeta(a, x), x, 0, '+') was zeta(a, 0) whatever a (the value of the node)
    import mpmath
    from sympy_extras.functions import zeta
    a, x = Symbol('a'), Symbol('x')
    found = limit(zeta(a, x), x, 0, '+')
    assert isinstance(found, Piecewise)
    assert found.subs(a, 2) == oo and found.subs(a, 5) == oo and found.subs(a, 1) == zoo
    assert found.subs(a, 0) == Rational(1, 2) and found.subs(a, Rational(-1, 2)) == zeta(Rational(-1, 2))
    # (between 0 and 1 the limit was left unevaluated: test_parameter_between_two_numbers)
    assert found.subs(a, Rational(1, 2)) == oo
    assert limit(zeta(a, x), x, 0, '+', assumptions=a > 1) == oo
    assert limit(zeta(a, x), x, 0, '+', assumptions=a < 0) == zeta(a)
    mpmath.mp.dps = 30
    try:
        h = mpmath.mpf(10)**-12
        assert mpmath.zeta(1.1, h) > 10**13 and mpmath.zeta(5, h) > 10**59
        assert abs(mpmath.zeta(0, h) - 0.5) < 1e-11 and abs(mpmath.zeta(-0.5, h) - mpmath.zeta(-0.5)) < 1e-5
        assert abs(mpmath.zeta(-0.1, h) - mpmath.zeta(-0.1)) < 1e-1
    finally:
        mpmath.mp.dps = 15


def test_a_vanishing_coefficient_of_infinity_is_not_nan() -> None:
    # limit(x/gamma(a), x, oo) had the case (nan, Eq(1/gamma(a), 0)): 0 put for the sign in oo*sign(1/gamma(a)),
    # where the function is 0 (a = 0, -1, ...)
    from sympy_extras.functions import gamma
    found = limit(x/gamma(a), x, oo)
    assert not found.has(nan)
    assert isinstance(found, Piecewise) and any(isinstance(pair.expr, Limit) for pair in found.args)


def test_pieces_are_checked_at_points_which_the_assumptions_allow() -> None:
    # the piece zeta(a) of the case a*(1 - a) < 0 under a < 1 (a < 0) was compared with the limit at a = 2
    from sympy_extras.functions import zeta
    assert limit(zeta(a, x), x, 0, '+', assumptions=a < 1).subs(a, -3) == zeta(-3)


def _approach(f: Callable[[mpmath.mpf], mpmath.mpf], point: int, side: int) -> list[mpmath.mpf]:
    """The values of ``f`` at ``point + side*h`` for ``h = 1e-10, 1e-20, 1e-40`` (at 70 digits)."""
    return [f(point + side*mpmath.mpf(10)**-k) for k in (10, 20, 40)]


def _tends_to(values: list[mpmath.mpf], expected: Expr) -> bool:
    """Whether the values of :func:`_approach` go where the limit says: to the number (the last value within
    1e-3 of it, and nearer than the first), or without bound with the sign of the infinity."""
    if expected in (oo, -oo):
        growing = abs(values[0]) < abs(values[1]) < abs(values[2]) and abs(values[2]) > 50
        return growing and (values[2] > 0) == (expected == oo)
    number = numeric_value(expected, 240)
    assert number is not None
    return abs(values[2] - number.real) < 1e-3 and abs(values[2] - number.real) <= abs(values[0] - number.real)


def test_parameter_between_two_numbers() -> None:
    # the bugs: limit(zeta(a, x), x, 0, '+') and limit(sqrt(1 - x)*polylog(a, x), x, 1, '-') under 0 < a < 1
    # stayed unevaluated. The sign of a - 1 which the core asks for was decided and a written 1 - q with a
    # positive dummy, which forgets a > 0: the core asked for the sign of q - 1 next (-1 + 1/(1 - a) for a)
    # and nothing went on. A parameter between two bounds is written with a BoundedDummy of its interval
    from sympy_extras.functions import polylog, zeta
    unit = and_(a > 0, a < 1)
    with mpmath.workdps(70):
        assert limit(zeta(a, x), x, 0, '+', assumptions=unit) == oo
        for order in (Rational(1, 10), Rational(1, 2), Rational(9, 10)):
            s = mpmath.mpf(order.p)/order.q
            assert _tends_to(_approach(lambda t: mpmath.zeta(s, t), 0, 1), oo), order
        # without assumptions: the piece of (0, 1) has its value, on both sides of every boundary
        whole = limit(zeta(a, x), x, 0, '+')
        assert not whole.has(Limit)
        for order in (Rational(-5, 2), Rational(-1, 10), Integer(0), Rational(1, 10), Rational(9, 10),
                      Rational(11, 10), Integer(3)):
            s = mpmath.mpf(order.p)/order.q
            assert _tends_to(_approach(lambda t: mpmath.zeta(s, t), 0, 1), whole.subs(a, order)), order
        assert whole.subs(a, 1) == zoo
        # sqrt(1 - x)*polylog(a, x) at 1: gamma(1 - a)*(1 - x)**(a - 1/2), the cases of a - 1/2 inside (0, 1)
        found = limit(sqrt(1 - x)*polylog(a, x), x, 1, '-', assumptions=unit)
        assert not found.has(Limit)
        everywhere = limit(sqrt(1 - x)*polylog(a, x), x, 1, '-')
        assert not everywhere.has(Limit)
        assert found.subs(a, Rational(1, 2)) == sqrt(pi) and everywhere.subs(a, Rational(1, 2)) == sqrt(pi)
        for order in (Rational(1, 10), Rational(2, 5), Rational(1, 2), Rational(3, 5), Rational(9, 10)):
            s = mpmath.mpf(order.p)/order.q
            values = _approach(lambda t: mpmath.sqrt(1 - t)*mpmath.polylog(s, t), 1, -1)
            assert _tends_to(values, found.subs(a, order)), order
            assert everywhere.subs(a, order) == found.subs(a, order), order
        for order in (Integer(-2), Integer(0), Integer(1), Integer(2), Rational(7, 2)):
            s = mpmath.mpf(order.p)/order.q
            values = _approach(lambda t: mpmath.sqrt(1 - t)*mpmath.polylog(s, t), 1, -1)
            assert _tends_to(values, everywhere.subs(a, order)), order


def test_bounds_of_a_parameter_from_the_facts() -> None:
    from sympy_extras.assumptions.ask import _facts
    from sympy_extras.assumptions.limits import _bounded_sign, _decide_sign, _strict_bounds
    from sympy_extras.functions import gamma, zeta
    from sympy_extras.sets import Reals

    def bounds(statement: Boolean) -> tuple[Optional[Rational], Optional[Rational]]:
        return _strict_bounds(a, _facts(statement, Reals, {a}))

    assert bounds(and_(a > 0, a < 1)) == (0, 1)
    assert bounds(and_(2*a - 1 > 0, 3 > a, a > -5, a < 7)) == (Rational(1, 2), 3)
    assert bounds(a > 2) == (2, None) and bounds(-a > 2) == (None, -2)
    # (a bound which may be attained is none: the dummy of an open interval would leave the value out)
    assert bounds(and_(a >= 0, a < 1)) == (None, 1)
    assert bounds(and_(a > b, a < 1)) == (None, 1)
    # the signs which the intervals decide: gamma between its poles, zeta between its real zeros
    facts = _facts(and_(a > 1, a < 2), Reals, {a})
    assert _decide_sign(gamma(1 - a), facts) == -1 and _decide_sign(a - 1, facts) == 1
    assert _bounded_sign(a - Rational(3, 2), facts) is None
    ranges: list[tuple[Rational, Rational, int]] = [
        (Integer(0), Integer(1), -1), (Integer(-2), Integer(0), -1), (Integer(-2), Integer(1), -1),
        (Integer(-4), Integer(-2), 1), (Integer(-6), Integer(-4), -1), (Integer(-8), Integer(-6), 1),
        (Rational(-7, 2), Rational(-5, 2), 1), (Integer(1), Integer(2), 1)]
    for low, high, sign in ranges:
        assert _decide_sign(zeta(a), _facts(and_(a > low, a < high), Reals, {a})) == sign, (low, high)
        with mpmath.workdps(30):
            first, last = mpmath.mpf(low.p)/low.q, mpmath.mpf(high.p)/high.q
            for point in (first + mpmath.mpf(1)/1000, (first + last)/2, last - mpmath.mpf(1)/1000):
                assert (mpmath.zeta(point) > 0) == (sign == 1), (low, high, point)
    for first_end, last_end in ((-3, -1), (-5, 0), (0, 2), (-4, -1)):
        # (a zero or the pole inside)
        assert _decide_sign(zeta(a), _facts(and_(a > first_end, a < last_end), Reals, {a})) is None, first_end


def test_next_terms_of_polylog_of_a_symbolic_order() -> None:
    # the bug: limit((polylog(a, x) - zeta(a))/(1 - x), x, 1, '-') under a > 2 stayed unevaluated, the
    # expansion at 1 being refused for an order not known to be no integer. Above the number of its terms
    # the expansion is the same for every order (the singular term, with its logarithm at an integer, comes
    # later), and the number of terms the core needs makes the cases of the order
    from sympy_extras.functions import polylog, zeta
    quotient = (polylog(a, x) - zeta(a))/(1 - x)

    def values(order: Rational) -> list[mpmath.mpf]:
        s = mpmath.mpf(order.p)/order.q
        return _approach(lambda t: (mpmath.polylog(s, t) - mpmath.zeta(s))/(1 - t), 1, -1)

    with mpmath.workdps(70):
        found = limit(quotient, x, 1, '-', assumptions=a > 2)
        assert not found.has(Limit)
        for order in (Rational(21, 10), Rational(5, 2), Rational(29, 10), Integer(3), Rational(31, 10), Integer(4),
                      Rational(9, 2), Integer(7)):
            assert found.subs(a, order) == -zeta(order - 1), order
            assert _tends_to(values(order), found.subs(a, order)), order
        # between 1 and 2 the singular term gamma(1 - a)*(1 - x)**(a - 2) leads: gamma(1 - a) < 0 there
        assert limit(quotient, x, 1, '-', assumptions=and_(a > 1, a < 2)) == -oo
        above = limit(quotient, x, 1, '-', assumptions=a > 1)
        assert not above.has(Limit)
        for order in (Rational(11, 10), Rational(3, 2), Rational(19, 10), Integer(2)):
            assert above.subs(a, order) == -oo, order
            assert _tends_to(values(order), -oo), order
        for order in (Rational(21, 10), Integer(3), Integer(5)):
            assert above.subs(a, order) == -zeta(order - 1), order
        # the next term: zeta(a - 2)/2 for a > 3, the integers 4 and 5 among its cases
        second = limit((polylog(a, x) - zeta(a) - zeta(a - 1)*log(x))/(1 - x)**2, x, 1, '-', assumptions=a > 3)
        assert not second.has(Limit)
        for order in (Rational(33, 10), Rational(7, 2), Rational(39, 10), Integer(4), Rational(41, 10), Integer(5),
                      Rational(11, 2), Integer(8)):
            assert second.subs(a, order) == zeta(order - 2)/2, order
            s = mpmath.mpf(order.p)/order.q
            near = [(mpmath.polylog(s, 1 - h) - mpmath.zeta(s) - mpmath.zeta(s - 1)*mpmath.log(1 - h))/h**2
                    for h in (mpmath.mpf(10)**-4, mpmath.mpf(10)**-8, mpmath.mpf(10)**-16)]
            assert _tends_to(near, second.subs(a, order)), order


def test_expansion_at_one_above_the_number_of_terms() -> None:
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions import zeta
    from sympy_extras.functions.special.zeta_functions import lerch_expansion_at_one
    w = Symbol('w')
    q = Dummy('q', positive=True)
    assert lerch_expansion_at_one(q + 2, Integer(1), w, 2) == zeta(q + 2) + zeta(q + 1)*log(w)
    # (the third power has the coefficient zeta(q), at its pole for q = 1: the order is not above 3 terms)
    assert lerch_expansion_at_one(q + 2, Integer(1), w, 3) is None
    assert lerch_expansion_at_one(Symbol('s'), Integer(1), w, 1) is None
    with mpmath.workdps(40):
        # the remainder after two terms is o(log(w)) for an integer order and for another one
        for order in (3, mpmath.mpf(5)/2, mpmath.mpf(41)/10):
            ratios = []
            for h in (mpmath.mpf(10)**-6, mpmath.mpf(10)**-12):
                mu = mpmath.log(1 - h)
                ratios.append(abs((mpmath.polylog(order, 1 - h) - mpmath.zeta(order) - mpmath.zeta(order - 1)*mu)/mu))
            assert ratios[1] < ratios[0]/100 and ratios[1] < 1e-5, order


def test_signs_of_zeta_in_the_conditions() -> None:
    # x**a*zeta(a, x) at 0 for a < 0: oo*sign(zeta(a)). The bugs: the sign was left to cases where it is
    # known (zeta is negative on (-2, 1) and of alternating sign between its trivial zeros), and the
    # conditions of the cases came as they had piled up, (a <= 0) & (a < 0) & (a < 1) & (zeta(a) <= 0) &
    # (zeta(a) < 0) & Ne(zeta(a), 0) & ~((a < 0) & (zeta(a) > 0)) & ~(...)
    from sympy_extras.core.relational import eq
    from sympy_extras.functions import zeta
    f = x**a*zeta(a, x)
    assert limit(f, x, 0, '+', assumptions=and_(a > -2, a < 0)) == -oo
    assert limit(f, x, 0, '+', assumptions=and_(a > -4, a < -2)) == oo
    with mpmath.workdps(70):
        for order in (Rational(-19, 10), Integer(-1), Rational(-1, 10), Rational(-39, 10), Rational(-21, 10)):
            s = mpmath.mpf(order.p)/order.q
            expected = oo if -4 < order < -2 else -oo
            assert _tends_to(_approach(lambda t: t**s*mpmath.zeta(s, t), 0, 1), expected), order
    # with the zeros of zeta in the range the cases stay: each condition says one thing (the zeros are the
    # classes of the negative even integers modulo 4: test_the_real_zeros_of_zeta_are_cases)
    from sympy_extras.core.logic import or_
    from sympy_extras.core.mod import Mod
    below = limit(f, x, 0, '+', assumptions=a < 0)
    assert isinstance(below, Piecewise)
    assert [pair.cond for pair in below.args] == [or_(zeta(a) > 0, eq(Mod(a, 4), 0)), or_(zeta(a) < 0, eq(Mod(a, 4), 2))]
    assert below.subs(a, Rational(-5, 2)) == oo and below.subs(a, Rational(-1, 2)) == -oo
    whole = limit(f, x, 0, '+')
    assert isinstance(whole, Piecewise)
    conditions = [pair.cond for pair in whole.args]
    assert and_(a < 0, or_(zeta(a) > 0, eq(Mod(a, 4), 0))) in conditions
    assert and_(a < 0, or_(zeta(a) < 0, eq(Mod(a, 4), 2))) in conditions
    assert whole.subs(a, Rational(-5, 2)) == oo and whole.subs(a, Rational(-1, 2)) == -oo
    assert whole.subs(a, Rational(1, 2)) == 1 and whole.subs(a, 3) == 1 and whole.subs(a, 0) == Rational(1, 2)


def test_the_real_zeros_of_zeta_are_cases() -> None:
    # the bug: a limit which depends on the sign of zeta(a) kept the case Eq(zeta(a), 0) as an unevaluated
    # Limit: limit(x**a*zeta(a, x), x, 0, '+', assumptions=a < 0) was Piecewise((oo, zeta(a) > 0),
    # (Limit(x**a*zeta(a, x), x, 0, dir='+'), Eq(zeta(a), 0)), (-oo, zeta(a) < 0)). For a real a the zeros
    # are the negative even integers: each one a case of its own in a bounded range, the two classes
    # modulo 4 otherwise (there the next term, 2*m*zeta(1 - 2*m)*x at a = -2*m, has the sign (-1)**m)
    from sympy_extras.core.logic import or_
    from sympy_extras.core.mod import Mod
    from sympy_extras.core.relational import eq
    from sympy_extras.functions import zeta
    from sympy_extras.functions.elementary.piecewise import piecewise
    f = x**a*zeta(a, x)
    below = limit(f, x, 0, '+', assumptions=a < 0)
    assert below == piecewise((oo, or_(zeta(a) > 0, eq(Mod(a, 4), 0))), (-oo, or_(zeta(a) < 0, eq(Mod(a, 4), 2))))
    assert not below.has(Limit) and not limit(f, x, 0, '+').subs(a, 2).has(Limit)
    whole = limit(f, x, 0, '+')
    with mpmath.workdps(70):
        for order in (-2, -4, -6, -8, -10, -12):
            expected = oo if order % 4 == 0 else -oo
            assert below.subs(a, order) == expected and whole.subs(a, order) == expected, order
            assert limit(f.subs(a, order), x, 0, '+') == expected, order
            assert _tends_to(_approach(lambda t: t**order*mpmath.zeta(order, t), 0, 1), expected), order
        # between the zeros, on both sides of each
        for number in (Rational(-21, 10), Rational(-19, 10), Rational(-41, 10), Rational(-39, 10), Rational(-61, 10),
                       Rational(-59, 10), Integer(-3), Integer(-5)):
            s = mpmath.mpf(number.p)/number.q
            value = below.subs(a, number)
            assert value in (oo, -oo) and _tends_to(_approach(lambda t: t**s*mpmath.zeta(s, t), 0, 1), value), number
    # a bounded range: the zeros in it, one by one
    assert limit(f, x, 0, '+', assumptions=and_(a > -5, a < 0)) == piecewise(
        (oo, or_(zeta(a) > 0, eq(a, -4))), (-oo, or_(zeta(a) < 0, eq(a, -2))))
    assert limit(f, x, 0, '+', assumptions=and_(a > -7, a < -3)) == piecewise(
        (oo, or_(zeta(a) > 0, eq(a, -4))), (-oo, or_(zeta(a) < 0, eq(a, -6))))
    assert limit(f, x, 0, '+', assumptions=and_(a > -3, a < -1)) == piecewise(
        (oo, zeta(a) > 0), (-oo, or_(zeta(a) < 0, eq(a, -2))))
    # ranges without a zero: no case (a > 1, 0 < a < 1, -2 < a < 0)
    assert limit(f, x, 0, '+', assumptions=a > 1) == 1 and limit(f, x, 0, '+', assumptions=and_(a > 0, a < 1)) == 1
    assert limit(f, x, 0, '+', assumptions=and_(a > -2, a < 0)) == -oo
    # the value at the zeros where the function is linear in zeta(a)
    assert limit(x*zeta(a), x, oo, assumptions=a > -5) == piecewise(
        (oo, zeta(a) > 0), (0, or_(eq(a, -4), eq(a, -2))), (-oo, zeta(a) < 0))
    assert limit(x*zeta(1 - 2*a), x, oo, assumptions=and_(a > 0, a < 4)) == piecewise(
        (oo, zeta(1 - 2*a) > 0), (0, or_(eq(a, Rational(3, 2)), eq(a, Rational(5, 2)), eq(a, Rational(7, 2)))),
        (-oo, zeta(1 - 2*a) < 0))


def test_zeta_at_the_negative_integers_given_by_their_properties() -> None:
    # zeta(-4*j) for a positive integer j is 0, and zeta at the negative odd integers has the sign of
    # their class modulo 4: the limit of x**(-4*j)*zeta(-4*j, x) at 0 was oo*sign(zeta(-4*j))
    from sympy_extras.core.limits import limit as core_limit
    from sympy_extras.functions import zeta
    from sympy_extras.functions.special.zeta_functions import Zeta
    j, j0 = Symbol('j', integer=True, positive=True), Symbol('j0', integer=True, nonnegative=True)
    assert zeta(-4*j) == 0 and zeta(-4*j0 - 2) == 0 and zeta(-2*j) == 0
    assert zeta(-4*j0) != 0                          # (-1/2 at j0 = 0)
    assert zeta(1 - 4*j).is_positive is True and zeta(-1 - 4*j0).is_negative is True
    assert zeta(-3 - 4*j0).is_positive is True and zeta(1 - 2*j).is_zero is False
    assert zeta(1 - 4*j0).is_positive is None        # (the pole at j0 = 0)
    for order in range(-1, -40, -2):
        assert (mpmath.zeta(order) > 0) == (order % 4 == 1), order
    assert Zeta(-4*j, x + 1).as_leading_term(x) == 4*j*x*zeta(1 - 4*j)
    for instance in (1, 2, 5):
        with mpmath.workdps(80):
            # (the value at 1 + h is of the order h: about half of the digits are left in the quotient)
            h = mpmath.mpf(10)**-35
            slope = mpmath.zeta(-4*instance, 1 + h)/h
            assert abs(slope - 4*instance*mpmath.zeta(1 - 4*instance)) < mpmath.mpf(10)**-30*abs(slope), instance
    assert core_limit(x**(-4*j)*zeta(-4*j, x), x, 0, '+') == oo
    assert core_limit(x**(-4*j0 - 2)*zeta(-4*j0 - 2, x), x, 0, '+') == -oo
    assert core_limit(x**(-4*j)*zeta(-4*j, x + 1), x, 0, '+') == oo      # (was 0)


def test_singular_term_of_polylog_of_a_symbolic_order_at_one() -> None:
    # limit((1 - x)**(1 - a)*polylog(a, x), x, 1, '-') for a symbolic a < 1 is gamma(1 - a) (the singular
    # term gamma(1 - a)*(-log(x))**(a - 1)), with no other form at the integers a <= 0 (polylog(0, x) =
    # x/(1 - x): gamma(1) = 1), oo from a = 1 on; and the term after it is zeta(a)
    from sympy_extras.functions import gamma, polylog, zeta
    from sympy_extras.functions.elementary.piecewise import piecewise
    f = (1 - x)**(1 - a)*polylog(a, x)
    assert limit(f, x, 1, '-', assumptions=a < 1) == gamma(1 - a)
    assert limit(f, x, 1, '-', assumptions=a < 0) == gamma(1 - a)
    assert limit(f, x, 1, '-') == piecewise((oo, a >= 1), (gamma(1 - a), True))
    rest = polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)
    assert limit(rest, x, 1, '-', assumptions=a < 1) == zeta(a)
    assert limit((rest - zeta(a))/(1 - x), x, 1, '-', assumptions=a < 1) == -zeta(a - 1)
    with mpmath.workdps(70):
        for number in (Rational(1, 2), Rational(9, 10), Integer(0), Rational(-1, 2), Integer(-1), Rational(-3, 2),
                       Integer(-2)):
            s = mpmath.mpf(number.p)/number.q
            assert limit(f.subs(a, number), x, 1, '-') == gamma(1 - number), number
            assert _tends_to(_approach(lambda t: (1 - t)**(1 - s)*mpmath.polylog(s, t), 1, -1), gamma(1 - number)), number
        # (0 < a < 1: below, the two terms of the difference cancel beyond 70 digits at 1 - 1e-40)
        for number in (Rational(1, 2), Rational(9, 10)):
            s = mpmath.mpf(number.p)/number.q
            values = _approach(lambda t: mpmath.polylog(s, t) - mpmath.gamma(1 - s)*(-mpmath.log(t))**(s - 1), 1, -1)
            assert _tends_to(values, zeta(number)), number
        for number in (Integer(1), Rational(3, 2), Integer(2)):
            s = mpmath.mpf(number.p)/number.q
            assert _tends_to(_approach(lambda t: (1 - t)**(1 - s)*mpmath.polylog(s, t), 1, -1), oo), number


def test_poles_of_a_gamma_function_in_a_parameter_are_cases() -> None:
    # the wrong value: limit(polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1), x, 1, '-') was zeta(a) for
    # every a > 1, the integers a >= 2 included, where gamma(1 - a) is a pole and the expression is zoo for
    # every x (zoo*log(x) + polylog(2, x) at a = 2): the values of the parameter at the poles are cases
    from sympy_extras.functions import gamma, polylog, zeta
    from sympy_extras.core.logic import or_
    from sympy_extras.core.relational import eq
    f = polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)
    integer = element(a, Integers)
    above = limit(f, x, 1, '-', assumptions=a > 1)
    assert isinstance(above, Piecewise) and [(pair.expr, pair.cond) for pair in above.args][0] == (zoo, integer)
    assert above.subs(a, 2) == zoo and above.subs(a, 7) == zoo
    assert above.subs(a, Rational(5, 2)) == zeta(Rational(5, 2))
    whole = limit(f, x, 1, '-')
    assert isinstance(whole, Piecewise)
    for value in (1, 2, 3, 10):
        # what the expression is there
        assert f.subs(a, value).has(zoo)
        assert whole.subs(a, value) == zoo
        assert limit(f, x, 1, '-', assumptions=eq(a, value)) == zoo
    for order in (Rational(5, 2), Rational(3, 2), Rational(1, 2), Integer(0), Integer(-1), Rational(-3, 2)):
        assert whole.subs(a, order) == zeta(order), order
    # the facts say that the parameter is at the poles, or keep finitely many of them, or none
    assert limit(f, x, 1, '-', assumptions=and_(a > 1, integer)) == zoo
    between = limit(f, x, 1, '-', assumptions=and_(a > 1, a < 4))
    assert isinstance(between, Piecewise) and between.args[0].cond == or_(eq(a, 2), eq(a, 3))
    assert between.args[0].expr == zoo and between.subs(a, Rational(7, 2)) == zeta(Rational(7, 2))
    assert limit(f, x, 1, '-', assumptions=and_(a > Rational(5, 2), a < 3)) == zeta(a)
    assert limit(f, x, 1, '-', assumptions=a < 1) == zeta(a)
    with mpmath.workdps(40):
        for order in (Rational(5, 2), Rational(7, 2), Rational(3, 2), Rational(1, 2), Rational(1999, 1000)):
            s = mpmath.mpf(order.p)/order.q
            errors = [abs(mpmath.polylog(s, 1 - h) - mpmath.gamma(1 - s)*(-mpmath.log(1 - h))**(s - 1) - mpmath.zeta(s))
                      for h in (mpmath.mpf(10)**-10, mpmath.mpf(10)**-20)]
            assert errors[1] < errors[0]*mpmath.mpf(10)**-9 and errors[1] < mpmath.mpf(10)**-16, order
    # an expression which is zoo at the poles whatever x, next to a finite limit
    decaying = limit(1 + exp(-x)*gamma(2*a), x, oo)
    assert decaying.subs(a, Rational(-3, 2)) == zoo and decaying.subs(a, 0) == zoo
    assert decaying.subs(a, Rational(-1, 3)) == 1 and decaying.subs(a, 3) == 1
    # no case where the result says the same (gamma(a) is zoo there), or the expression is defined
    assert not limit(x*gamma(a), x, 1).has(Integers)
    assert limit(x/gamma(a), x, 1) == 1/gamma(a)
    # the piece Eq(a, 1) of x**a*zeta(a, x) at 0 was Limit(zoo*x, x, 0, dir='+'): zeta(1, x) is zoo for every x
    assert limit(x**a*zeta(a, x), x, 0, '+').subs(a, 1) == zoo
    assert limit(x**a*zeta(a, x), x, 0, '+', assumptions=eq(a, 1)) == zoo


def test_sign_cases_of_a_function_value_reach_the_engine() -> None:
    # limit(exp(x*zeta(a)), x, oo, assumptions=a < 0) kept Limit(exp(x*zeta(a)), x, oo, dir='-') in the two
    # sign cases (zeta(a) > 0) | (zeta(a) < 0): no dummy for a has the sign of zeta(a); the value of the
    # function is replaced by a dummy of the sign which the case states
    from sympy_extras.core.logic import or_
    from sympy_extras.core.mod import Mod
    from sympy_extras.core.relational import eq
    from sympy_extras.functions import gamma, zeta
    found = limit(exp(x*zeta(a)), x, oo, assumptions=a < 0)
    assert found == Piecewise((oo, zeta(a) > 0), (Integer(1), or_(eq(Mod(a, 4), 0), eq(Mod(a, 4), 2))),
                              (Integer(0), zeta(a) < 0))
    assert found.subs(a, -3) == oo and found.subs(a, -5) == 0 and found.subs(a, -4) == 1
    assert found.subs(a, Rational(-5, 2)) == oo and found.subs(a, Rational(-1, 2)) == 0
    # the sign which the bounds of the parameter decide: one case, and no Piecewise
    assert limit(exp(x*zeta(a)), x, oo, assumptions=and_(a < 0, a > -2)) == 0
    assert limit(exp(x*zeta(a)), x, oo, assumptions=and_(a < -2, a > -4)) == oo
    with mpmath.workdps(30):
        for order in (-3, -5, Rational(-5, 2), Rational(-1, 2), Rational(-9, 2)):
            value = mpmath.zeta(mpmath.mpf(order.p)/order.q if isinstance(order, Rational) else order)
            expected = found.subs(a, order)
            assert (value > 0) == (expected == oo) and (value < 0) == (expected == 0), order
    # gamma has no zero: between its signs are its poles, where the expression is not defined
    cases = limit(exp(x*gamma(a)), x, oo)
    assert isinstance(cases, Piecewise) and [pair.cond for pair in cases.args] == \
        [gamma(a) > 0, and_(element(a, Integers), a <= 0), gamma(a) < 0]
    assert cases.args[0].expr == oo and cases.args[2].expr == 0 and isinstance(cases.args[1].expr, Limit)


def _trend(value: Callable[[mpmath.mpf], mpmath.mpf]) -> mpmath.mpf:
    """A function at two large points with 400 digits: an infinity when
    it grows, the value at the second point otherwise."""
    with mpmath.workdps(400):
        near, far = value(mpmath.mpf(10)**30), value(mpmath.mpf(10)**60)
    if abs(far) > 30 and abs(far) > 1.5*abs(near):
        return mpmath.inf if far > 0 else -mpmath.inf
    return far


def test_gamma_quotient_minus_a_power_by_cases() -> None:
    # the bug: 0 for every c > 0, also for c > 1 where the limit is oo, and no value for a real c or for two
    # parameters; against mpmath at 10**60, on both sides of each condition and on them
    c, a, b = Symbol('c', real=True), Symbol('a', real=True), Symbol('b', real=True)
    assert limit(gamma(x + c)/gamma(x) - x**c, x, oo) == Piecewise((oo, c > 1), (Integer(0), True))
    assert limit(gamma(x + c)/gamma(x) - x**c, x, oo, assumptions=c > 1) == oo
    two = limit(gamma(x + a)/gamma(x + b) - x**(a - b), x, oo)
    assert not two.has(Limit)
    # (the values in quarters)
    for i, j in ((8, 0), (4, 0), (0, 0), (12, 4), (6, -2), (8, -4), (8, -12), (5, -1), (4, 4), (0, 8), (2, 0), (12, 8)):
        p, q = Rational(i, 4), Rational(j, 4)
        u, v = mpmath.mpf(i)/4, mpmath.mpf(j)/4

        def exact(t: mpmath.mpf) -> mpmath.mpf:
            return mpmath.exp(mpmath.loggamma(t + u) - mpmath.loggamma(t + v)) - t**(u - v)
        expected, found = _trend(exact), two.subs({a: p, b: q})
        if mpmath.isinf(expected):
            assert found == (oo if expected > 0 else -oo), (p, q)
        else:
            assert abs(mpmath.mpf(str(found.evalf(20))) - expected) < 1e-9, (p, q)


def test_signs_of_logarithms_of_a_parameter() -> None:
    # the bug: the sign of log(a) - 1 was not decided from a > E: no value in 7 seconds. At a = E the next term
    # of Stirling's series, -log(x)/2, decides
    a, p = Symbol('a', real=True), Symbol('p', positive=True)
    found = limit(loggamma(p*x) - p*x*log(x), x, oo)
    assert [found.subs(p, v) for v in (2, E, 3)] == [-oo, -oo, oo]
    found = limit(gamma(a*x)/gamma(x)**a, x, oo, assumptions=a > 0)
    assert [found.subs(a, v) for v in (Rational(1, 2), 1, 2)] == [0, 1, oo]


def _check_by_values(value: Expr, f: Callable[[mpmath.mpf, list[mpmath.mpf]], mpmath.mpf], parameters: list[Symbol],
                     points: list[tuple[Rational, ...]]) -> None:
    """The cases of ``value`` at rational points of the parameters against
    ``f`` at ``10**30`` and ``10**60``."""
    assert not value.has(Limit)
    for point in points:
        numbers = [mpmath.mpf(c.p)/c.q for c in point]
        expected = _trend(lambda t: f(t, numbers))
        found = value.subs(dict(zip(parameters, point)))
        if mpmath.isinf(expected):
            assert found == (oo if expected > 0 else -oo), point
        else:
            assert abs(mpmath.mpf(str(found.evalf(20))) - expected) < 1e-9, point


def test_difference_of_symbolic_powers() -> None:
    # the bug: (x + 1)**p - x**p stayed an unevaluated limit for a symbolic p > 0, with and without a constant
    # (Gruntz's algorithm does not order the terms): p*x**(p - 1) decides
    p, a, b = Symbol('p'), Symbol('a'), Symbol('b')
    e = (x + 1)**p - x**p
    for q in (Rational(3, 2), Integer(3), Integer(1), Rational(1, 2)):
        expected = oo if q > 1 else Integer(1 if q == 1 else 0)
        for assumptions in (p > 0, None):
            assert limit(e, x, oo, assumptions=assumptions).subs(p, q) == expected
            assert limit(3*e + 2, x, oo, assumptions=assumptions).subs(p, q) == 3*expected + 2
        # the same with the number in the unevaluated limit
        assert Limit(e + 2, x, oo).subs(p, q).doit() == expected + 2
    assert limit(e, x, oo, assumptions=p > 1) == oo
    assert limit(e, x, oo, assumptions=and_(p > 0, p < 1)) == 0
    assert limit(e, x, oo, assumptions=Eq(p, 1)) == 1
    grid = [Rational(k, 2) for k in range(-3, 6)]
    _check_by_values(limit((x + a)**p - (x + b)**p, x, oo, assumptions=p > 0),
                     lambda t, v: (t + v[0])**v[2] - (t + v[1])**v[2], [a, b, p],
                     [(i, j, k) for i in grid[::2] for j in grid[::2] for k in grid if k > 0])
    _check_by_values(limit(x**a*e, x, oo), lambda t, v: t**v[0]*((t + 1)**v[1] - t**v[1]), [a, p],
                     [(i, k) for i in grid for k in grid])
    _check_by_values(limit((x**2 + a*x + 1)**p - x**(2*p), x, oo),
                     lambda t, v: (t**2 + v[0]*t + 1)**v[1] - t**(2*v[1]), [a, p], [(i, k) for i in grid for k in grid])
    # at a finite point: the same function of 1/x
    assert limit((1 + 1/x)**p - x**(-p), x, 0, assumptions=p > 0).subs(p, 1) == 1


def test_gamma_quotient_minus_two_powers() -> None:
    # the bug: no value for a - b > 1 and a != 1, where a*(a - 1)/2*x**(a - 1) decides: the engine asked for the
    # signs of a - 1 and of a - b - 1, and only the last one reached it
    a, b = Symbol('a'), Symbol('b')
    e = gamma(x + a)/gamma(x) - x**a - x**b

    def exact(t: mpmath.mpf, v: list[mpmath.mpf]) -> mpmath.mpf:
        return mpmath.exp(mpmath.loggamma(t + v[0]) - mpmath.loggamma(t)) - t**v[0] - t**v[1]

    grid = [Rational(k, 2) for k in range(-4, 8)]
    points: list[tuple[Rational, ...]] = [(i, j) for i in grid for j in grid]
    _check_by_values(limit(e, x, oo, assumptions=a - b > 1), exact, [a, b], [(i, j) for i, j in points if i - j > 1])
    # (the case a - b > 1 inside the other ones: "the rest of the cases" was taken for all of it, and gave 0 at
    # a = 3, b = 1)
    value = limit(e, x, oo)
    assert value.subs({a: 3, b: 1}) == oo
    _check_by_values(value, exact, [a, b], points)


def test_limit_cases_under_assumptions() -> None:
    # limit(x/(x - b), x, 1) is 1/(1 - b) for b != 1 only: at b = 1 the expression is x/(x - 1), whose limit from
    # the right is oo; cases=True gives that case, the default stays generic (user decision 2026-12-21)
    e = x/(x - b)
    assert limit(e, x, 1, assumptions=b < 2) == 1/(1 - b)
    result = limit(e, x, 1, assumptions=b < 2, cases=True)
    assert isinstance(result, Piecewise)
    assert result._xreplace_evaluated({b: Integer(1)}) == limit(x/(x - 1), x, 1) == oo
    for value in [Integer(0), Rational(3, 2), Integer(-5)]:
        assert result._xreplace_evaluated({b: value}) == limit(e.subs(b, value), x, 1) == 1/(1 - value)
    # a point the assumptions exclude gets no case
    assert limit(e, x, 1, assumptions=b > 2, cases=True) == 1/(1 - b)
