"""The native numerical values of sums (the port of SymPy's evalf_sum),
against SymPy's and against known values."""
from __future__ import annotations

import mpmath
import sympy

from sympy.testing.pytest import raises

from sympy_extras.core import Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions import binomial, exp, factorial, harmonic, log, sin

i = Symbol('i', integer=True)


def _value(e: Sum) -> mpmath.mpc:
    value = e._numeric_node(80)
    assert value is not None, e
    return value


def test_convergent_hypergeometric_sums() -> None:
    # the factorial, geometric and power rates; the values are known
    with mpmath.workprec(80):
        cases = [(Sum(1 / factorial(i), (i, 0, oo)), mpmath.e), (Sum(1 / i**2, (i, 1, oo)), mpmath.pi**2 / 6),
                 (Sum((-1)**i / i, (i, 1, oo)), -mpmath.log(2)), (Sum(Rational(1, 2)**i, (i, 0, oo)), mpmath.mpf(2)),
                 (Sum((-1)**i / (2 * i + 1), (i, 0, oo)), mpmath.pi / 4),
                 (Sum(binomial(2 * i, i) / 5**i, (i, 0, oo)), mpmath.sqrt(5)),
                 (Sum(2**i / factorial(i), (i, 3, oo)), mpmath.e**2 - 5), (Sum(i / 3**i, (i, 1, oo)), mpmath.mpf(3) / 4)]
        for e, known in cases:
            assert abs(_value(e) - known) < mpmath.mpf(10)**-20, e


def test_divergent_sums_raise_sympy_value_error() -> None:
    # Sum(1, (i, 1, oo)) went to SymPy's evalf through the bridge for its
    # ValueError
    for e, message in [(Sum(Integer(1), (i, 1, oo)), 'n^0'), (Sum(1 / i, (i, 1, oo)), 'n^-1'),
                       (Sum(2**i, (i, 0, oo)), '(2)^n'), (Sum(factorial(i), (i, 0, oo)), '(n!)^1'),
                       (Sum((-1)**i, (i, 0, oo)), 'n^0')]:
        raises(ValueError, lambda: e._numeric_node(53))
        try:
            e._numeric_node(53)
        except ValueError as error:
            assert str(error) == 'Sum diverges like ' + message, (e, error)


def test_finite_sums_and_the_empty_sum() -> None:
    with mpmath.workprec(80):
        assert _value(Sum(i**2, (i, 1, 10))) == 385
        assert abs(_value(Sum(sin(i), (i, 1, 5))) - sum(mpmath.sin(k) for k in range(1, 6))) < mpmath.mpf(10)**-20
        assert _value(Sum(1 / i, (i, 5, 4))) == 0


def test_irrational_ratios_are_not_truncated() -> None:
    # SymPy 1.14 truncates the values of the coefficients of the ratio to
    # integers: Sum(pi**i/factorial(i), (i, 0, oo)).evalf() is exp(3) =
    # 20.0855..., Sum(sqrt(2)**i/factorial(i), ...) is E (sympy-extras#25)
    with mpmath.workprec(80):
        assert abs(_value(Sum(pi**i / factorial(i), (i, 0, oo))) - mpmath.exp(mpmath.pi)) < mpmath.mpf(10)**-20
        assert abs(_value(Sum(sqrt(2)**i / factorial(i), (i, 0, oo))) - mpmath.exp(mpmath.sqrt(2))) \
            < mpmath.mpf(10)**-20
    s = sympy.Symbol('i', integer=True)
    assert abs(sympy.Sum(sympy.pi**s / sympy.factorial(s), (s, 0, sympy.oo)).evalf() - sympy.exp(3).evalf()) < 1e-12


def test_numeric_values_match_sympy() -> None:
    from sympy_extras.interop import expr_from_sympy
    s = sympy.Symbol('i', integer=True)
    for e in [sympy.Sum(1 / (s**2 + 1), (s, 0, sympy.oo)), sympy.Sum(1 / (s * (s + 1)), (s, 1, sympy.oo)),
              sympy.Sum(1 / (s + sympy.Rational(1, 2))**2, (s, 0, sympy.oo)),
              sympy.Sum(sympy.Rational(3, 7)**s * (s + 1)**2, (s, 0, sympy.oo)), sympy.Sum(sympy.cos(s), (s, 2, 9))]:
        native = expr_from_sympy(e)
        assert isinstance(native, Sum)
        value = native._numeric_node(80)
        assert value is not None
        assert abs(complex(value) - complex(e.evalf(25))) < 1e-15, e


def test_euler_maclaurin_sums() -> None:
    # these went to SymPy's evalf through the bridge (the Euler-Maclaurin
    # summation was not ported, the native value was None)
    with mpmath.workprec(80):
        theta = (1 + mpmath.jtheta(3, 0, mpmath.exp(-1))) / 2
        cases = [(Sum(i / factorial(i), (i, 0, oo)), mpmath.e), (Sum(exp(-i**2), (i, 0, oo)), theta),
                 (Sum(1 / i**Rational(3, 2), (i, 1, oo)), mpmath.zeta(1.5)),
                 (Sum(harmonic(i) / i**3, (i, 1, oo)), mpmath.pi**4 / 72),
                 (Sum(log(i) / i**3, (i, 1, oo)), -mpmath.zeta(3, derivative=1)),
                 (Sum(1 / i, (i, 1, 1000)), mpmath.harmonic(1000)),
                 (Sum(1 / (i**2 + log(i)), (i, 1, oo)),
                  mpmath.nsum(lambda k: 1 / (k**2 + mpmath.log(k)), [1, mpmath.inf], method='euler-maclaurin'))]
        for e, known in cases:
            assert abs(_value(e) - known) < mpmath.mpf(10)**-18, e


def test_euler_maclaurin_symbolic() -> None:
    # SymPy's docstring examples of Sum.euler_maclaurin
    k = Symbol('k', integer=True)
    b = Symbol('b')
    s, e = Sum(1 / k, (k, 2, 5)).euler_maclaurin()
    assert abs(complex(s.evalf()) - 1.26629073187415) < 1e-12 and e == Rational(7, 400)
    assert Sum(k, (k, 2, b)).euler_maclaurin() == (b**2 / 2 + b / 2 - 1, 0)
    # a reversed range is the negated sum over the swapped one; an empty one is zero
    assert Sum(k, (k, 5, 4)).euler_maclaurin() == (0, 0)
    assert Sum(k**2, (k, 5, 1)).euler_maclaurin() == (Rational(-86, 3), Rational(1, 3))
    assert Sum(k**2, (k, 5, 1)).euler_maclaurin(m=10) == (-Sum(k**2, (k, 2, 4)).doit(), 0)


def test_zero_term_ratio_pole_is_summed() -> None:
    # SymPy's hypsum divides by zero (i**2/(i**4 + 1) from i = 0: the first
    # term is zero, the term ratio has a pole at 0), sympy-extras#25
    with mpmath.workprec(80):
        known = mpmath.nsum(lambda k: k**2 / (k**4 + 1), [1, mpmath.inf])
        assert abs(_value(Sum(i**2 / (i**4 + 1), (i, 0, oo))) - known) < mpmath.mpf(10)**-18


def test_symmetric_finite_sum_is_not_zero() -> None:
    # SymPy's evalf gives 0 for Sum(exp(-i**2), (i, -50, 50)) (its
    # Euler-Maclaurin integral over (-50, 50) evaluated as 0, sympy-extras#25)
    with mpmath.workprec(80):
        known = mpmath.jtheta(3, 0, mpmath.exp(-1))
        assert abs(_value(Sum(exp(-i**2), (i, -50, 50))) - known) < mpmath.mpf(10)**-18


def test_wide_finite_sums_with_a_peak() -> None:
    # SymPy's Euler-Maclaurin summation stops at the first term below eps
    # (exp(-250000) at i = -500) and gives 0; over (-5000, 5000) it would
    # give the integral sqrt(pi): the terms are added one by one up to
    # 4000 of them, and a summand with a peak is not summed by
    # Euler-Maclaurin at all
    with mpmath.workprec(80):
        known = mpmath.jtheta(3, 0, mpmath.exp(-1))
        assert abs(_value(Sum(exp(-i**2), (i, -500, 500))) - known) < mpmath.mpf(10)**-18
    assert Sum(exp(-(i - 3)**2), (i, -5000, 5000))._numeric_node(53) is None


def test_inaccurate_sums_are_left_to_the_caller() -> None:
    # an oscillating summand: the quadrature of the tail does not reach the
    # precision, so no value (SymPy prints a few digits of a wrong value)
    assert Sum(sin(i) / i**2, (i, 1, oo))._numeric_node(53) is None


def test_gamma_quotients_less_their_equivalents() -> None:
    # Sum(gamma(i + 1/2)**2/gamma(i + 1)**2 - 1/i, (i, 1, oo)).evalf() did not return (Euler and Maclaurin's
    # summation on derivatives of gamma functions), the series of the coefficients of a 4F3 at 1 less C/n
    # stayed unevaluated, and mpmath.nsum is wrong in the sixth digit on it: the terms have an expansion in
    # powers of 1/i (Stirling), whose sums from N on are Hurwitz zeta functions
    from sympy_extras.concrete._evalf import gamma_quotient_sum
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.expr import Expr
    from sympy_extras.functions import digamma, gamma, rf
    half, third = Rational(1, 2), Rational(1, 3)

    def number(e: Expr, prec: int = 140) -> mpmath.mpf:
        value = numeric_value(e, prec)
        assert value is not None
        return mpmath.re(value)

    with mpmath.workdps(40):
        closed = [(gamma(i + half)**2/gamma(i + 1)**2 - 1/i, 4*log(2) - pi),
                  # (the coefficients of hyper((a, b), (a + b,), z) over C: 2*psi(1) - psi(a) - psi(b) - 1/C)
                  (gamma(i + third)*gamma(i + Rational(5, 4))/(gamma(i + Rational(19, 12))*gamma(i + 1)) - 1/i,
                   2*digamma(Integer(1)) - digamma(third) - digamma(Rational(5, 4))
                   - gamma(third)*gamma(Rational(5, 4))/gamma(Rational(19, 12))),
                  # factorials and rising factorials, a rational factor, a coefficient which is no number
                  # (the gamma functions cancel: (1 - pi)/i**2, an expansion which ends)
                  (pi*(factorial(i)*rf(half, i)/(gamma(i + half)*gamma(i + 1)*gamma(half)) - 1)/i**2, (1 - pi)*pi**2/6),
                  (sqrt(2)*(i + 1)*gamma(i + half)**2/((i + 2)*gamma(i + 1)**2) - sqrt(2)/i + 1/(i**2 + 1), None)]
        for term, exact in closed:
            found = Sum(term, (i, 1, oo)).evalf(30)
            assert not found.has(Sum), term
            if exact is not None:
                assert abs(number(Sum(term, (i, 1, oo))) - number(exact)) < mpmath.mpf(10)**-36, term
        # the last one against its partial sums with the tail (1 - 5*sqrt(2)/4)/N of the leading term of its expansion
        term = closed[3][0]
        value = number(Sum(term, (i, 1, oo)))
        assert abs(number(Sum(term, (i, 1, oo)), 300) - value) < mpmath.mpf(10)**-36
        root = mpmath.sqrt(2)
        for size, bound in ((2000, 1e-6), (16000, 2e-8)):
            partial = mpmath.fsum(root*(j + 1)*mpmath.gammaprod([j + mpmath.mpf(1)/2]*2, [j + 1]*2)/(j + 2) - root/j
                                  + mpmath.mpf(1)/(j**2 + 1) for j in range(1, size))
            assert abs(value - partial - (1 - 5*root/4)/size) < bound, size
    # the series of the coefficients of hyper((1/2, 1/3, 3/4, 5/4), (7/6, 1, 2/3), z) less C/i: the limit of
    # the function plus C*log(1 - z) at 1, less 1
    ap, bq = (half, third, Rational(3, 4), Rational(5, 4)), (Rational(7, 6), Integer(1), Rational(2, 3))
    quotient = gamma(bq[0])*gamma(bq[1])*gamma(bq[2])/(gamma(ap[0])*gamma(ap[1])*gamma(ap[2])*gamma(ap[3]))
    coefficient = quotient*(gamma(i + ap[0])*gamma(i + ap[1])*gamma(i + ap[2])*gamma(i + ap[3])
                            / (gamma(i + bq[0])*gamma(i + bq[1])*gamma(i + bq[2])*gamma(i + 1)) - 1/i)
    with mpmath.workdps(40):
        assert abs(1 + number(Sum(coefficient, (i, 1, oo))) - mpmath.mpf('0.938004308181564178028742499817203915398')) \
            < mpmath.mpf(10)**-36
    # another summand goes to Euler and Maclaurin's summation, which now gives up when the time limit is up
    # (it did not return: the derivatives of the gamma functions grow at every order)
    import time
    from sympy_extras.settings import configure
    started = time.monotonic()
    with configure(timeout=2.0, time_scale=1.0):
        left = Sum(log(i)*gamma(i + half)**2/(i*gamma(i + 1)**2), (i, 1, oo)).evalf(15)
    assert left.has(Sum) and time.monotonic() - started < 60
    # not this kind of series: a divergent one (the terms 1/i do not cancel), more gamma functions above
    assert gamma_quotient_sum(gamma(i + half)**2/gamma(i + 1)**2, i, 1, 53) is None
    assert gamma_quotient_sum(gamma(i + half)/gamma(i + 1)**2, i, 1, 53) is None
    assert gamma_quotient_sum(sin(i)/i**2, i, 1, 53) is None


def test_gamma_quotients_with_irrational_shifts() -> None:
    # gamma_quotient_sum was None as soon as a shift was not rational: Sum(gamma(i + sqrt(2))/gamma(i +
    # sqrt(2) + 5/2), ...) stayed unevaluated. Against Gauss' theorem and telescoping sums
    from sympy_extras.concrete._evalf import gamma_quotient_sum
    from sympy_extras.functions import gamma
    half, third, root = Rational(1, 2), Rational(1, 3), sqrt(2)
    for prec in (53, 120):
        with mpmath.workprec(prec + 60):
            r = mpmath.sqrt(2)
            one = mpmath.mpf(1)
            cases = [
                # Gauss: 2F1(a, b; c; 1) less its first term
                (gamma(i + root)*gamma(i + third)/(gamma(i + root + 2)*gamma(i + 1)),
                 mpmath.gamma(r)*mpmath.gamma(one/3)/mpmath.gamma(r + 2)
                 * (mpmath.gammaprod([r + 2, 2 - one/3], [2, r + 2 - one/3]) - 1)),
                # the terms of 1/i of two different coefficients cancel
                (root*gamma(i + half)**2/gamma(i + 1)**2 - (root - 1)/i - 1/i, r*(4*mpmath.log(2) - mpmath.pi)),
                # a quotient which is a polynomial: an expansion which ends
                (gamma(i + root)/(gamma(i + root - 1)*(i + 1)**3) - 1/i**2 + 3*root/i**3,
                 -1 + (r - 2)*(mpmath.zeta(3) - 1) + 3*r*mpmath.zeta(3))]
            for term, exact in cases:
                found = gamma_quotient_sum(term, i, 1, prec)
                assert found is not None, term
                assert abs(found - exact) < mpmath.mpf(2)**(4 - prec)*(1 + abs(exact)), (term, prec, found)
    # divergent: like 1/i, and 1/i terms which do not cancel
    assert gamma_quotient_sum(gamma(i + root)/gamma(i + root + 1), i, 1, 53) is None
    assert gamma_quotient_sum(root*gamma(i + half)**2/gamma(i + 1)**2 - (root - 1)/i - 2/i, i, 1, 53) is None
