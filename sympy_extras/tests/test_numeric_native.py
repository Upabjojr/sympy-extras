"""Tests of the native reliable values (:mod:`sympy_extras._numeric`) on the
expressions of the core; ``test_numeric.py`` tests the SymPy face."""
from __future__ import annotations

from sympy_extras._timeout import clock

from sympy_extras._numeric import reliable_complex, reliable_form, reliable_value
from sympy_extras.core import Float, Integer, Rational, I, Symbol, expand, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.numbers import dps_to_prec
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Log, asin, atan, cos, exp, gamma, log, sin

x = Symbol('x')

#: a sum which is exactly zero, proved by its minimal polynomial
Z = -6 + (-2 + sqrt(2))**2 + 4 * sqrt(2)
#: one which is not proved zero
W = sin(Integer(1))**2 + cos(Integer(1))**2 - 1
#: log(2*sqrt(2)) + I*pi, on the cut when Z is evaluated
L = Log(-2 * sqrt(2) - 2 * sqrt(Z))
RIGHT = log(2 * sqrt(2)) + I * pi


def _value(e: Expr, digits: int = 20) -> complex:
    value = reliable_complex(e, digits)
    assert value is not None, e
    return value


def test_hidden_zeros_are_written_zero() -> None:
    assert reliable_form(L) == RIGHT
    assert reliable_form(sqrt(Z) + 1) == 1
    for digits in (15, 20, 30, 50):
        assert abs(_value(L, digits) - _value(RIGHT)) < 1e-12


def test_an_undecided_sum_is_refused_where_it_matters() -> None:
    assert reliable_form(sqrt(W) + 1) is None
    assert reliable_value(log(-1 - sqrt(W)), 20) is None
    # a value which is itself zero is not exposed to a cut
    assert reliable_form(W) is not None
    assert reliable_form(asin(Integer(-1)) + pi / 2) is not None


def test_a_sum_which_cancels_exactly_in_binary_is_a_suspect() -> None:
    # mpmath evaluates Z, and log(2) + log(3) - log(6), to an exact 0.0 at
    # twenty digits (to a rounding error at other precisions): an exact zero
    # of a sum whose terms are not zero is no evidence. Z is proved zero by
    # its minimal polynomial, the sum of logarithms of rationals by the
    # exponents of the primes (open bugs, group A, item 4: it was not proved,
    # and sqrt of it was refused; the logarithms of the primes are linearly
    # independent over the rationals)
    assert numeric_value(Z, dps_to_prec(20) + 20) == 0
    assert reliable_form(Log(-1 - sqrt(Z))) == I * pi
    logarithms = log(Integer(2)) + log(Integer(3)) - log(Integer(6))
    assert numeric_value(logarithms, dps_to_prec(20) + 20) == 0
    assert reliable_form(sqrt(logarithms) + 1) == 1
    assert reliable_form(logarithms) is not None
    # a sum of logarithms which does not cancel is not taken for zero
    near = log(Integer(2)) + log(Integer(3)) - log(Integer(6)) + log(1 + Rational(1, 10**100))
    assert reliable_form(sqrt(near) + 1) is None


def test_a_part_which_is_exactly_zero() -> None:
    base = I * (log(1 + 3 * I) - log(1 - 3 * I)) / 2
    third = Rational(1, 3)
    assert abs(_value(base**third - atan(Integer(-3))**third, 30)) < 1e-25
    # a small part which is there is not a rounding error
    assert reliable_value(log(-1 + I * exp(Integer(-200))), 20) is not None
    assert abs(_value(sqrt(exp(Integer(-200)) - exp(Integer(-201)))) - 2.9577e-44) < 1e-47


def test_a_small_value_which_needs_more_precision_is_kept() -> None:
    # at the twenty digits asked for, (1 + exp(-100)) - 1 cancels to noise;
    # the evaluations at more digits agree on exp(-100): it is not a
    # rounding error (SymPy's evalf raises the precision by itself)
    tiny = (1 + exp(Integer(-100))) - 1
    value = _value(Log(-1 + I * tiny))
    assert abs(value.imag - 3.141592653589793) < 1e-12


def test_symbols_and_their_values() -> None:
    e = Log(-2 * sqrt(2) * x - 2 * sqrt(Z))
    value = reliable_complex(e, 20, {x: Integer(3)})
    assert value is not None and abs(value - _value(log(6 * sqrt(2)) + I * pi)) < 1e-12
    assert reliable_value(e, 20) is None             # not a number
    assert reliable_complex(sqrt(x), 15, {x: Integer(-4)}) == 2j


def test_extreme_magnitudes_are_cheap() -> None:
    # the bug: mpmath converts the denominator of 1e-1737200, an integer of
    # 5.8 million bits, in about a minute; the floats are now built from
    # their mantissa and exponent
    start = clock()
    value = reliable_value(exp(-1000000 * x**2 - 50), 30, {x: Integer(2)})
    assert str(value) == '2.27857274099872593085040751845e-1737200'
    assert clock() - start < 10


def test_a_value_which_is_zero_is_not_refined_forever() -> None:
    # x*gamma(x) - gamma(x + 1) is zero: the evaluations at doubling
    # precisions never agree, and stop at four times the precision (the
    # first version doubled four times: gamma at 2400 bits, 1.4 s)
    start = clock()
    value = reliable_complex(x * gamma(x) - gamma(x + 1), 40, {x: Rational(-7, 50)})
    assert value is not None and abs(value) < 1e-40
    assert clock() - start < 1.0


def test_substitution_of_a_sample_shares_the_subexpressions() -> None:
    # the check of a value against a quadrature substituted the sample of
    # the parameter in every occurrence of every subexpression (four
    # thousand nodes for the value of an elliptic integral, six hundred
    # of them different, half a second for each sample): each different
    # subexpression is substituted once, with the result of the
    # substitution of the core, and the classes with a substitution of
    # their own keep it
    from sympy_extras._numeric import _substituted, reliable_value
    from sympy_extras.core import Integer, Rational, Symbol, sqrt
    from sympy_extras.core.basic import Basic
    from sympy_extras.functions import Piecewise, elliptic_f, log
    u = Symbol('u', real=True)
    r = (-u)**Rational(1, 3)
    part = elliptic_f(sqrt(r + 1)/(r + 2), Rational(1, 2)) + log(r**2 + 3)/sqrt(r + 1)
    for e in (part*(r + part)**2 + part/(1 + part), Piecewise((part, u < -1), (part**2 + r, True)) + part,
              sqrt(r + 1)):
        for point in (Integer(-8), Rational(-3, 2), Rational(-1, 7)):
            rule: dict[Basic, Basic] = {u: point}
            done: dict[Basic, Basic] = {}
            assert _substituted(e, rule, done) == e._xreplace_evaluated(rule)
            assert all(key._xreplace_evaluated(rule) == value for key, value in done.items())
    # (each different node once)
    done = {}
    _substituted(part*(r + part)**2 + part/(1 + part), {u: Integer(-8)}, done)
    assert part in done and r in done
    at = part._xreplace_evaluated({u: Integer(-8)})
    assert isinstance(at, Expr)
    expected = reliable_value(at, 15)
    assert expected is not None and reliable_value(part, 15, {u: Integer(-8)}) == expected


def test_cases_and_repeated_sums_are_looked_at_once() -> None:
    # the bugs: a value which holds off an isolated point of its cell,
    # the one case of a Piecewise, was substituted occurrence by
    # occurrence (the substitution of the class, half a second for each
    # sample of the value of an elliptic integral), and the sums under a
    # function or a root were resolved at every occurrence, each with
    # the numbers of all its terms. The cases which the conditions leave
    # are substituted with each different subexpression once, the case
    # which does not apply is left alone, and a form with nothing to
    # resolve is returned as it is, whichever of its equal nodes is met
    # first
    from sympy_extras._numeric import _substituted
    from sympy_extras.core.basic import Basic
    from sympy_extras.core.relational import ne
    from sympy_extras.functions import Piecewise, elliptic_f
    u = Symbol('u', real=True)
    r = (-u)**Rational(1, 3)
    part = elliptic_f(sqrt(r + 1)/(r + 2), Rational(1, 2)) + log(r**2 + 3)/sqrt(r + 1)
    guarded = Piecewise((part*(r + part)**2 + part/(1 + part), ne(u, -27)))
    for point in (Integer(-8), Rational(-3, 2)):
        rule: dict[Basic, Basic] = {u: point}
        done: dict[Basic, Basic] = {}
        assert _substituted(guarded, rule, done) == guarded._xreplace_evaluated(rule)
        assert part in done and r in done
    # (the case which does not apply is not evaluated: 1/0 here)
    singular = Piecewise((1/(u + 8), u > 0), (sqrt(-u), True))
    assert _substituted(singular, {u: Integer(-8)}, {}) == 2*sqrt(2)
    # equal nodes which are different objects: the form is the expression itself
    first = sqrt(sqrt(2) + sqrt(3) + 1)
    second = sqrt(sqrt(2) + sqrt(3) + 1)
    assert first is not second
    e = log(first + 2)*first + sin(second)/second
    assert reliable_form(e) is e
    # and the hidden zeros are still written 0, at every occurrence
    hidden = log(sqrt(Z) + 2)*sqrt(Z) + sin(sqrt(Z) + 1)
    assert reliable_form(hidden) == sin(Integer(1))


def test_float_values_are_exact_binary_numbers() -> None:
    # the floats of the values were multiplied out at their own precision during the substitution,
    # before the doublings of the precision, which never saw the cancellation: expand((x - 1)**20)
    # at Float('1.001', 30) was -7.75e-26, at Float('1.001') 2.6e-10; a float is an exact binary
    # number, at which the value is that at its exact rational (1.0e-60, 9.99999999997797e-61)
    p = expand((x - 1)**20)
    for point in (Float('1.001', 30), Float('1.001'), Float('1.001', 5)):
        exact = Rational(point.as_fraction().numerator, point.as_fraction().denominator)
        for e in (p, log(p) + sin(x), sqrt(p)*I + x):
            for digits in (15, 30):
                found = reliable_complex(e, digits, {x: point})
                expected = reliable_complex(e, digits, {x: exact})
                assert found is not None and expected is not None, (e, point)
                assert abs(found - expected) <= 1e-13*abs(expected), (e, point, digits, found, expected)
    # a float inside a value too
    found = reliable_complex(p, 15, {x: 1 + Float('0.001', 30)*I})
    expected = reliable_complex(p, 15, {x: 1 + Rational(Float('0.001', 30).as_fraction().numerator,
                                                         Float('0.001', 30).as_fraction().denominator)*I})
    assert found is not None and expected is not None and abs(found - expected) <= 1e-13*abs(expected)
    # values which were right are unchanged
    assert reliable_value(sin(x) + x**2, 15, {x: Float(0.5)}) == reliable_value(sin(x) + x**2, 15, {x: Rational(1, 2)})
    assert reliable_value(log(x - 1), 15, {x: Float(1.0)}) is None


def test_cardano_roots_of_a_real_cubic_are_real() -> None:
    # the bug: the roots of x**3 + 4*x**2 - 4 by Cardano's formula (three real roots, so complex cube roots)
    # have imaginary parts which are hidden zeros that no minimal polynomial of the part proved: gamma of two
    # of them had no reliable value (and the gamma quotients of products with such roots none); the minimal
    # polynomial of the root has one root only in a small square about its value, symmetric about the real
    # axis, so the root is real. Checked against the real roots by mpmath's polyroots
    import mpmath
    from sympy_extras.polys.polyroots import roots
    found = roots(x**3 + 4*x**2 - 4, x, multiple=True)
    assert isinstance(found, list) and len(found) == 3
    with mpmath.workdps(30):
        exact = sorted(float(mpmath.re(r)) for r in mpmath.polyroots([1, 4, 0, -4], extraprec=100))
        values = sorted(_value(r).real for r in found)
        assert all(abs(u - v) < 1e-12 for u, v in zip(values, exact))
        for r in found:
            # gamma(-r), r = -1.19 and 0.90, was refused
            want = complex(mpmath.gamma(-mpmath.mpf(_value(r).real)))
            assert abs(_value(gamma(-r)) - want) < 1e-9 * abs(want)
    # a root which is rational is written as that rational: the roots of x**3 + 4*x**2 + (a - 1)*x - 4 at
    # a = 0 are -4, -1 and 1, written with Cardano's cube roots; 1/gamma(-1) is 0 (the root 1 gave a value
    # near the pole of gamma)
    a = Symbol('a')
    generic = roots(x**3 + 4*x**2 + (a - 1)*x - 4, x, multiple=True)
    assert isinstance(generic, list) and len(generic) == 3
    values = sorted(_value(1/gamma(-r.subs(a, Integer(0)))).real for r in generic)
    assert all(abs(u - v) < 1e-15 for u, v in zip(values, [0.0, 1/6, 1.0]))


def test_two_zeros_do_not_agree() -> None:
    # open bugs, group A, item 4: _accurate accepted two evaluations which were both 0, so that a value
    # whose digits all cancelled (log(1 + 10**-100), whose argument rounds to 1 at every precision tried)
    # was the number 0, and a check comparing it with another zero could miss a wrong result. Such a
    # zero is evaluated again at 1024 bits at least: there the value is found
    from sympy_extras.core import Integer, Rational
    from sympy_extras.functions import exp, log, sin
    from sympy_extras._numeric import _accurate, reliable_value
    tiny = Rational(1, 10**100)
    for e in (log(1 + tiny), exp(tiny) - 1, sin(tiny)):
        z = _accurate(e, 15)
        assert z is not None and abs(complex(z) - 1e-100) < 1e-114
        value = reliable_value(e, 15)
        assert value is not None and value.is_zero is False
    # proved zeros and zeros at the high precision are kept
    zero = reliable_value(Integer(0), 15)
    assert zero is not None and zero.is_zero is True
    cancelled = reliable_value(log(Rational(3, 7))/3 - log(Integer(2))/3 - log(Rational(3, 14))/3, 20)
    assert cancelled is not None and cancelled.is_zero is True


def test_rationals_below_the_working_precision_are_not_rounded_away() -> None:
    # 1 + 10**-100 rounds to 1 below 333 bits: the two first evaluations of
    # log(1 + 10**-100) - 10**-100 agreed on -10**-100 (the true value is
    # -5.0e-201); the starting precision is the size of the rationals
    from sympy_extras.core import Rational as _R
    from sympy_extras.functions import exp as _exp, log as _log
    from sympy_extras._numeric import reliable_value as _value
    t = _R(1, 10**100)
    for e, expected in ((_log(1 + t) - t, -5.0e-201), (_exp(t) - 1 - t, 5.0e-201), (_log(1 + t), 1.0e-100)):
        found = _value(e, 15)
        assert found is not None and abs(complex(found) - expected) <= 1e-12*abs(expected), (e, found)


def test_vanishes_tells_hidden_zeros_from_coefficients() -> None:
    # sympy/sympy#32176 SL3, SL5, SL6: the solvers divided by coefficients which are zero without being
    # written 0; vanishes is their test (True: zero for every value of the symbols, False: not identically)
    from sympy_extras._numeric import vanishes
    a = Symbol('a')
    for zero in [(1 + I)**2 - 2*I, 1/(sqrt(2) - 1) - sqrt(2) - 1, W, 2*sin(Integer(1))*cos(Integer(1)) - sin(Integer(2)),
                 log(Integer(6)) - log(Integer(2)) - log(Integer(3)), (a + 1)**2 - a**2 - 2*a - 1,
                 sin(a)**2 + cos(a)**2 - 1, 2**(2*a) - 4**a, a*W, Z]:
        assert vanishes(zero) is True, zero
    for nonzero in [Integer(3), sqrt(2) - 1, a, a + 1, sin(a), exp(a), asin(a) + atan(a), W + Rational(1, 10**30),
                    (a + 1)**2 - a**2]:
        assert vanishes(nonzero) is False, nonzero
    # c = cos(2*pi/9) is a root of 8*c**3 - 6*c + 1 (cos(3*t) = 4*cos(t)**3 - 3*cos(t) = -1/2), and
    # 16*c**4 - 32*c**3 - 12*c**2 + 26*c - 4 = (2*c - 4)*(8*c**3 - 6*c + 1): decided by the minimal polynomial (it
    # took equals seconds, in the coefficients of solve_system, sympy/sympy#32176 SP1)
    c = cos(2*pi/9)
    assert vanishes(16*c**4 - 32*c**3 - 12*c**2 + 26*c - 4) is True
    assert vanishes(16*c**4 - 32*c**3 - 12*c**2 + 26*c - 3) is False
