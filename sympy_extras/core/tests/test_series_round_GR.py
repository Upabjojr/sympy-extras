"""Series round, task GR: Gruntz's algorithm (``core/gruntz.py``).

Every value is checked against the expression itself: its value at a point
far out, evaluated by mpmath through the core's ``numeric_value``, agrees
with the limit to the precision the distance allows; a refusal is checked
to be one (``PoleError`` or ``NotImplementedError``, no value)."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.core import E, Expr, Float, I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core._precision import working_digits
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import (Max, Min, Si, asinh, atan, besselj, catalan, chebyshevt, cos, digamma, exp,
                                   exp_polar, expint, factorial, fibonacci, floor, frac, legendre, log, mathieuc,
                                   sin, tan)

x = Symbol('x', real=True)


def _near(e: Expr, point: Expr, value: Expr, tolerance: float) -> None:
    """``e`` at ``x = point`` is within ``tolerance`` of ``value``."""
    at = numeric_value(e.subs(x, point), 200)
    want = numeric_value(value, 200)
    assert at is not None and want is not None, (e, value)
    assert mpmath.fabs(at - want) <= tolerance * (1 + mpmath.fabs(want)), (e, at, want)


def _refused(e: Expr) -> None:
    """Gruntz's algorithm gives no value for the limit of ``e`` at ``oo``."""
    with pytest.raises((PoleError, NotImplementedError)):
        gruntz(e, x, oo)


def test_functions_which_do_not_vary_as_a_power_of_their_argument() -> None:
    # factorial is written with gamma, which has a tractable form: these were 0 (mrv put factorial(x) in the
    # comparability class of x)
    assert gruntz(factorial(x) * exp(-x), x, oo) is oo
    e = factorial(x) / (sqrt(2 * pi * x) * (x / E)**x)
    assert gruntz(e, x, oo) == 1
    _near(e, Float(10)**4, Rational(1), 1e-4)
    assert gruntz(catalan(x) * exp(-x), x, oo) is oo
    big = numeric_value((catalan(x) * exp(-x)).subs(x, 200), 100)
    assert big is not None and big.imag == 0 and big.real > 10**29, big
    # functions growing exponentially in an argument going to oo, without a tractable form: 0 before, refused now
    # (chebyshevt(x, 2) = cosh(x*acosh(2)), legendre(x, 2) ~ (2 + sqrt(3))**x/sqrt(x), exp_polar(2*x) = exp(2*x))
    for e in (chebyshevt(x, 2) * exp(-x), legendre(x, 2) * exp(-x), exp_polar(2 * x) * exp(-x)):
        _refused(e)
        value = numeric_value(e.subs(x, 40), 100)
        assert value is not None and value.imag == 0 and value.real > 1000
        assert limit(e, x, oo) != 0
    # an unstable Mathieu function (a = q = 1) grows as exp(0.41*x) with changing signs: no limit
    _refused(mathieuc(1, 1, x) * exp(-x / 4))


def test_oscillating_functions_off_a_polynomial() -> None:
    # an oscillating function in a denominator (or a tangent): the limits were 0, there are none
    a = Symbol('a')
    # exp(-x)/sin(x) was 0; near each zero of sin(x) it goes to oo on one side and to -oo on the other
    for e in (exp(-x) / sin(x), x / sin(x), exp(x) / sin(exp(x)), exp(-x) / cos(x)**3):
        assert gruntz(e, x, oo) == AccumBounds(-oo, oo), e
    for e in (exp(-x) / besselj(0, x), exp(-x) / frac(x), exp(-x) * tan(x),
              exp(-x) / (x - floor(x)), exp(-x) / (Si(x) - pi / 2), exp(-x) / sin(sin(x)),
              exp(-x) * sin(a * x)):
        _refused(e)
        assert limit(e, x, oo) != 0
    # near a zero of besselj(0, x) the quotient is large at any distance
    with working_digits(100):
        zero = mpmath.besseljzero(0, 30)
        assert abs(mpmath.exp(-zero) / mpmath.besselj(0, zero + mpmath.mpf(10)**-60)) > 10**10
    # in a polynomial in them they stay in the class of their argument
    assert gruntz(exp(-x) * sin(x), x, oo) == 0
    assert gruntz(sin(x) / x, x, oo) == 0
    assert gruntz(floor(x) / x, x, oo) == 1
    assert gruntz((2 + cos(x)) * exp(x), x, oo) is oo


def test_bounded_oscillation_dominated_inside_a_function() -> None:
    # inside a power or a logarithm a bounded oscillating function is accepted when the rest of the argument
    # dominates it (fibonacci(n) is written (GoldenRatio**n - cos(pi*n)/GoldenRatio**n)/sqrt(5))
    n = Symbol('n', positive=True)
    from sympy_extras.core import GoldenRatio
    assert gruntz(fibonacci(n)**(1 / n), n, oo) == GoldenRatio
    assert gruntz(log(x + sin(x)) / log(x), x, oo) == 1
    assert gruntz((x + sin(x))**(1 / x), x, oo) == 1
    # not when the oscillating function may vanish: exp(-2*x)/sin(x) is unbounded near every zero of sin(x),
    # and the limit was 0 (the leading term exp(-x) came first)
    e = exp(-x) + exp(-2 * x) / sin(x)
    _refused(e)
    with working_digits(300):
        point = 40 * mpmath.pi
        assert abs(mpmath.exp(-point) + mpmath.exp(-2 * point) / mpmath.sin(point + mpmath.mpf(10)**-200)) > 10**20
    assert limit(e, x, oo) != 0


def test_oscillating_function_in_a_block_in_a_block() -> None:
    # these were 0: log(1 + sin(x)/x) is dominated by 1 but is about sin(x)/x, which vanishes, in a denominator;
    # tan(2 + sin(x)) has poles (2 + sin(x) = pi/2); tan(pi/2 + sin(x)/x) = -cot(sin(x)/x) is about -x/sin(x)
    for e in (exp(-x) / log(1 + sin(x) / x), exp(-x) * tan(2 + sin(x)), exp(-x) * tan(pi / 2 + sin(x) / x)):
        _refused(e)
        assert limit(e, x, oo) != 0
    with working_digits(300):
        near = mpmath.mpf(10)**-100
        k = 20 * mpmath.pi
        assert abs(mpmath.exp(-k) / mpmath.log(1 + mpmath.sin(k + near) / (k + near))) > 10**20
        pole = k + mpmath.asin(mpmath.pi / 2 - 2)
        assert abs(mpmath.exp(-pole) * mpmath.tan(2 + mpmath.sin(pole + near))) > 10**20
    # a block bounded away from 0, or the exponent of exp bounded: as before
    assert gruntz(exp(-x) / (2 + sin(x)), x, oo) == 0
    assert gruntz(exp(x) / (2 + cos(x)), x, oo) is oo
    assert gruntz(exp(-x) * exp(sin(x)), x, oo) == 0
    _refused(exp(-x) / (1 + sin(x)))


def test_helper_without_numeric_value() -> None:
    # the zero test of a leading coefficient with a helper of rewrite_tractable raised TypeError
    # (_uppergammas(-1, 2*x).is_zero: Float of an mpmath number in TractableHelper.numeric)
    X = Symbol('X', positive=True)
    assert gruntz(X * exp(X) * expint(2, 2 * X), X, oo) == 0
    _near(x * exp(x) * expint(2, 2 * x), Float(10)**6, Rational(0), 1e-5)


def test_hidden_power_of_w_in_a_leading_term() -> None:
    # exp(exp(digamma(digamma(x)))) ~ exp(-1/2)*x: rewritten in w = 1/x the leading term of the exponential was
    # w*exp(exp(digamma(x))), a coefficient as large as 1/w, and the term came after the constant 2*sqrt(E):
    # the limit was 2*sqrt(E)
    X = Symbol('X', positive=True)
    e = (2 * X * sqrt(E) - 2 * E * exp(exp(digamma(digamma(X)))) - E) / X
    assert gruntz(e, X, oo) == 0
    # (the terms cancel to about 6e-5 of their size at 10**1000: double precision is enough)
    far = mpmath.mpf(10)**1000
    value = (2 * far * mpmath.sqrt(mpmath.e) - 2 * mpmath.e * mpmath.exp(mpmath.exp(
        mpmath.digamma(mpmath.digamma(far)))) - mpmath.e) / far
    assert abs(value) < 10**-4


def test_hidden_power_of_x_through_limit() -> None:
    # the same through limit, whose leading term at x = 1/z took exp(exp(digamma(-logx))) for a constant (it is
    # about exp(-1/2)/z): the term -2*E*z*exp(...) was of the order of z behind the constant 2*sqrt(E), and both
    # limits were 2*sqrt(E); mpmath at 10**3, 10**6, 10**12: -0.0225, -0.0103, -0.0051 (as 1/log(x))
    X = Symbol('X', positive=True)
    e = (2 * X * sqrt(E) - 2 * E * exp(exp(digamma(digamma(X)))) - E) / X
    assert limit(e, X, oo) == 0
    assert limit(2 * sqrt(E) - 2 * E * exp(exp(digamma(digamma(X)))) / X, X, oo) == 0
    from sympy_extras.core import Dummy
    from sympy_extras.core.order import Order, order
    z = Dummy('z', positive=True)
    logx = Dummy('logx')
    lead = exp(exp(digamma(digamma(1 / z)))).as_leading_term(z, logx=logx)
    assert order(lead, z) == Order(1 / z, z)
    with working_digits(30):
        values = []
        for k in (12, 24):
            t = mpmath.mpf(10)**k
            values.append(2 * mpmath.sqrt(mpmath.e) - 2 * mpmath.e * mpmath.exp(mpmath.exp(
                mpmath.digamma(mpmath.digamma(t)))) / t)
        assert abs(values[0]) < 0.006 and abs(values[1]) < abs(values[0]) / 1.9


def test_logarithm_of_a_coefficient_in_log() -> None:
    # digamma(f) is log(f) + o(1) for f going to oo: with f = loggamma(1/z), whose leading term is (-log(z) -
    # 1)/z, the leading term of digamma(f) was -log(z) without log(-log(z) - 1), the exponential of it 1/z, and
    # the limits below were 2 (loggamma), 2 - E (harmonic, log(gamma)) and 2*sqrt(E) (harmonic of harmonic)
    X = Symbol('X', positive=True)
    from sympy_extras.core import Dummy, EulerGamma
    from sympy_extras.functions import gamma, harmonic, loggamma
    z = Dummy('z', positive=True)
    assert digamma(-log(z) / z).as_leading_term(z) == log(-log(z)) - log(z)
    for f in (loggamma(X), log(gamma(X))):
        assert (limit(2 - exp(exp(digamma(f)) / X) / X, X, oo) - 2 + exp(-1)).expand() == 0
    g = EulerGamma
    assert limit((2 * X * sqrt(E) - 2 * E * exp(exp(harmonic(harmonic(X) - g - 1) - g)) - E) / X, X, oo) == 0
    with working_digits(30):
        t = mpmath.mpf(10)**12
        value = 2 - mpmath.exp(mpmath.exp(mpmath.digamma(mpmath.loggamma(t))) / t) / t
        assert abs(value - (2 - mpmath.exp(-1))) < 10**-10
        h = mpmath.digamma(t + 1)
        value = (2 * t * mpmath.sqrt(mpmath.e) - 2 * mpmath.e * mpmath.exp(mpmath.exp(mpmath.digamma(h)))
                 - mpmath.e) / t
        assert abs(value) < 0.006


def test_quotient_by_a_sine_with_the_cosine_of_its_argument() -> None:
    # -sin(pi*x)*gamma(x + 1)/(cos(pi*x)*gamma(x + 1/2)), the reflection of gamma(1/2 - x)/gamma(-x), was refused
    # (PoleError): sin(pi*x) is 1 or -1 at the zeros of cos(pi*x), where the quotient goes to oo on one side and to
    # -oo on the other
    X = Symbol('X', positive=True)
    from sympy_extras.functions import gamma
    e = -sin(pi * X) * gamma(X + 1) / (cos(pi * X) * gamma(X + Rational(1, 2)))
    assert gruntz(e, X, oo) == AccumBounds(-oo, oo)
    assert gruntz(X * cos(pi * X) / sin(pi * X), X, oo) == AccumBounds(-oo, oo)
    with working_digits(30):
        for n in (10**3, 10**6):
            for side, sign in ((-1, -1), (1, 1)):
                t = mpmath.mpf(n) + mpmath.mpf(1) / 2 + side * mpmath.mpf(10)**-12
                value = -mpmath.sinpi(t) * mpmath.gamma(t + 1) / (mpmath.cospi(t) * mpmath.gamma(t + 0.5))
                assert sign * value > 10**12


def test_bounded_argument_whose_limit_the_series_does_not_find() -> None:
    # atan2(0, x**2 - 1)/2 at x = -1 from the right, in the modulus of sqrt(x**2 - 1): the series of atan2(0, y)
    # at y = 0 is not found, and cos of it was refused as a function of unknown growth (the limit of
    # x/Abs(sqrt(x**2 - 1)), -oo, stayed unevaluated). Bounded and of a Hardy field, the argument has a limit
    from sympy_extras.functions import atan2
    t = Symbol('t', positive=True)
    y = (-1 + 1 / t)**2 - 1
    theta = atan2(Integer(0), y) / 2
    e = (-1 + 1 / t) / sqrt((1 - (-1 + 1 / t)**2) * sin(theta)**2 + (1 - (-1 + 1 / t)**2) * cos(theta)**2)
    assert gruntz(e, t, oo) == -oo
    with working_digits(30):
        far = mpmath.mpf(10)**12
        value = (-1 + 1 / far) / mpmath.sqrt(1 - (-1 + 1 / far)**2)
        assert value < -10**5


def test_lowergamma_of_a_large_order_at_minus_one() -> None:
    # subfactorial(n)/factorial(n) is written (gamma(n + 1) - lowergamma(n + 1, -1))*exp(-1)/gamma(n + 1) by limit_seq;
    # lowergamma(a, -1), about (-1)**a*E/a for a large a (DLMF 8.7.1), was refused as a function of unknown growth
    # and the limit, exp(-1), not found. Within powers of a, it is taken where it cannot change the limit
    n = Symbol('n', integer=True, positive=True)
    from sympy_extras.functions import gamma, lowergamma, subfactorial
    from sympy_extras.series.limitseq import limit_seq
    assert gruntz((gamma(n + 1) - lowergamma(n + 1, -1)) * exp(-1) / gamma(n + 1), n, oo) == exp(-1)
    assert limit_seq(subfactorial(n) / factorial(n), n) == exp(-1)
    # (!k = (k - 1)*(!(k - 1) + !(k - 2)), and |!k/k! - 1/e| < 1/(k + 1)!)
    derangements = [1, 0]
    for k in range(2, 21):
        derangements.append((k - 1) * (derangements[-1] + derangements[-2]))
    with working_digits(30):
        value = mpmath.mpf(derangements[20]) / mpmath.factorial(20)
        assert abs(value - mpmath.exp(-1)) < 1 / mpmath.factorial(21)


def test_derivative_of_a_helper_in_a_coefficient() -> None:
    # the series of _besselk(0, x - w) writes its derivative with besselk itself, exp(x)*besselk(0, x), a product
    # of two functions of the class of 1/w: the terms were "not ordered" (NotImplementedError); taken back to the
    # helper the limit is found
    X = Symbol('X', positive=True)
    from sympy_extras.functions import besselk
    assert gruntz(exp(2 * X) * (besselk(0, X - exp(-X)) - besselk(0, X)) * sqrt(2 * X / pi), X, oo) == 1
    with working_digits(120):
        t = mpmath.mpf(100)
        value = mpmath.exp(2 * t) * (mpmath.besselk(0, t - mpmath.exp(-t)) - mpmath.besselk(0, t)) * \
            mpmath.sqrt(2 * t / mpmath.pi)
        assert abs(value - 1) < 0.01


def test_max_and_min() -> None:
    # NotImplementedError before (a function of several arguments)
    e = Max(x, exp(x)) / log(Min(exp(-x), exp(-exp(x))))
    assert gruntz(e, x, oo) == -1
    _near(e, Rational(5), Rational(-1), 1e-50)
    assert gruntz(Max(x**2, 3 * x) / x**2, x, oo) == 1
    assert gruntz(Min(x**2, 3 * x) / x, x, oo) == 3


def test_exact_zero_coefficients() -> None:
    # the leading coefficient is an exact zero which the series does not see: these raised ValueError
    # ("Leading term should not be 0"); the structure theorem proves it zero and the next term decides
    six = log(6) - log(2) - log(3)
    for e, value in ((exp(x) * six + 1 / x, 0),
                     (exp(x) * (sqrt(5 + 2 * sqrt(6)) - sqrt(2) - sqrt(3)) - x, -oo),
                     (exp(x) * (atan(2) + atan(Rational(1, 2)) - pi / 2) + 1, 1),
                     (exp(x) * (log(2 * x) - log(x) - log(2)), 0),
                     (exp(x**2) * (sqrt(x**2 + 2 * x + 1) - x - 1), 0),
                     (exp(x) * (exp(1 / x) * (1 - six) - exp(1 / x)) + x, oo),
                     (exp(x) * (six * x + 1), oo),
                     (exp(x) * (atan(x) + atan(1 / x) - pi / 2) - 2, -2)):
        found = gruntz(e, x, oo)
        assert found == value, (e, found)
    # (these are identically the simpler expressions: the numerical check is of those)
    _near(exp(x) * (atan(x) + atan(1 / x) - pi / 2) - 2, Rational(10), Rational(-2), 1e-50)
    # a zero which the structure theorem does not prove (gamma(1/3)*gamma(2/3) = 2*pi/sqrt(3)) is refused
    from sympy_extras.functions import gamma
    with pytest.raises(ValueError):
        gruntz(exp(x) * (gamma(Rational(1, 3)) * gamma(Rational(2, 3)) - 2 * pi / sqrt(3)) + x, x, oo)


def test_identically_zero_expression() -> None:
    assert gruntz(exp(x) * (asinh(x) - log(x + sqrt(x**2 + 1))), x, oo) == 0
    assert limit(exp(x) * (log(2 * x) - log(x) - log(2)), x, oo) == 0


def test_complex_factor_not_lost() -> None:
    # (unchanged behaviour, kept: SymPy's test_gruntz_I)
    y = Symbol('y')
    assert gruntz(I * x, x, oo) == I * oo
    assert gruntz(y * I * x, x, oo) == y * I * oo


def test_limit_unevaluated_not_zero() -> None:
    e = exp(-x) * chebyshevt(x, 2)
    assert isinstance(limit(e, x, oo), Limit)
