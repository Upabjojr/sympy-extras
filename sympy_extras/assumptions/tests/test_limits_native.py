"""The native limit, limit_seq and series on objects of the core, checked
against hand computations (the SymPy face is tested in test_limits.py)."""
from __future__ import annotations

from sympy_extras.core import Eq, I, Integer, Rational, Symbol, oo, sqrt, zoo, nan
from sympy_extras.core.limits import Limit
from sympy_extras.core.order import Order
from sympy_extras.core.logic import and_
from sympy_extras.functions import exp, factorial, log, sin, atan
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
    # (between 0 and 1 the cases of two comparisons are not made yet: unevaluated)
    assert isinstance(found.subs(a, Rational(1, 2)), Limit)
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
