"""Integration round 32, task SE: definite integrals answered by series.

Before this task the integrals below were left unevaluated by
``definite_integral`` (holpy's BernoulliIntegral:1-5, Maxima's
rtest_integrate 860, 861 and 911):

1. :mod:`sympy_extras.integrals.series_values`: Bernoulli's sophomore's
   dream ``x**x`` over ``(0, 1)`` and its family
   ``x**beta*log(x)**p*exp(c*x**alpha*log(x)**m)``; exponentials of
   polynomials over the half lines and the line (``exp(-x**4 - (1 -
   x)**2)``, a series in Hermite polynomials).
2. :mod:`sympy_extras.integrals.gaussian_laurent`: the antiderivative of
   ``P(x)*exp(a*x**2 + b/x**2)`` for an even Laurent polynomial ``P`` in
   error functions, and the definite integrals from it.

Every series is checked against mpmath's quadrature: its partial sum to
``N`` terms, with the tail bounded by the last terms (the ratio of
consecutive terms below one half from there on, so that the tail is below
twice the first term left out, which is asserted). Every antiderivative is
checked by central differences at 300 bits, at real points of both signs
and complex points; every definite value at real and complex values of
the parameters, inside and outside the conditions."""
from __future__ import annotations

import mpmath

from sympy_extras.concrete._evalf import direct_sum
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core._precision import working_precision
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.core.numbers import Float
from sympy_extras.core.relational import Eq, ne
from sympy_extras.functions import Piecewise, exp, factorial, gamma, log
from sympy_extras.functions.special.polynomials import hermite
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.gaussian_laurent import gaussian_laurent_antiderivative, gaussian_laurent_integral
from sympy_extras.integrals.series_values import (exponential_log_series, exponential_polynomial_series,
                                                  series_value)

x = Symbol('x')
a, b, c = Symbol('a'), Symbol('b'), Symbol('c')

_PREC = 300
#: the agreement asked of a value and mpmath's quadrature at 30 digits
_TOLERANCE = mpmath.mpf(10)**-20


def _mpc(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, _PREC)
    assert value is not None, e
    return value


def _partial_sum(s: Sum, most: int = 800) -> mpmath.mpc:
    """The sum of the terms of ``s`` up to the first one below a tenth of the
    tolerance after which the last ten have decreased by a factor two at
    least each (a geometric tail bound: the tail is below twice that
    term); at most ``most`` terms."""
    (n, lower, upper), = s.limits
    assert upper == oo and isinstance(lower, Integer)
    start = int(lower)
    values: list[mpmath.mpc] = []
    with working_precision(_PREC):
        for k in range(start, start + most):
            # (the terms evaluated as trees: subs would expand hermite(160, 1) symbolically)
            values.append(_mpc(to_expr(s.function.xreplace({n: Integer(k)}))))
            if len(values) > 11 and 2 * abs(values[-1]) < _TOLERANCE / 10 and all(
                    abs(following) <= abs(previous) / 2 or abs(following) < mpmath.mpf(10)**-60
                    for previous, following in zip(values[-11:-1], values[-10:])):
                return mpmath.fsum(values[:-1])
    raise AssertionError("the series %s does not converge fast enough" % (s,))


def _value(e: Expr) -> mpmath.mpc:
    """The numerical value of ``e``, its sums by :func:`_partial_sum`."""
    replacement: dict[Basic, Basic] = {}
    for node in e.atoms(Sum):
        assert isinstance(node, Sum)
        total = _partial_sum(node)
        replacement[node] = Float(mpmath.nstr(total.real, 60), 60) + I * Float(mpmath.nstr(total.imag, 60), 60)
    return _mpc(_at(e, replacement) if replacement else e)


def _at(e: Expr, values: dict[Basic, Basic]) -> Expr:
    """``e`` at ``values``, evaluated."""
    return to_expr(e.subs(values))


def _quad(f: Expr, lower: Expr, upper: Expr, points: tuple[Expr, ...] = ()) -> mpmath.mpc:
    """mpmath's quadrature of ``f`` over ``(lower, upper)`` at 30 digits."""
    def integrand(t: mpmath.mpf) -> mpmath.mpc:
        return _mpc(to_expr(f.xreplace({x: Float(mpmath.nstr(t, 40), 40)})))

    ends = [lower, *points, upper]
    with working_precision(100):
        nodes = [mpmath.inf if e == oo else -mpmath.inf if e == -oo else _mpc(e).real for e in ends]
        return mpmath.mpc(mpmath.quad(integrand, nodes))


def _close(first: mpmath.mpc, second: mpmath.mpc, tolerance: mpmath.mpf = mpmath.mpf(10)**-15) -> bool:
    return bool(abs(first - second) <= tolerance * max(1, abs(first), abs(second)))


def _branch(value: Expr, values: dict[Basic, Basic]) -> Expr:
    """The branch of a ``Piecewise`` value which holds at ``values``."""
    if not isinstance(value, Piecewise):
        return _at(value, values)
    for pair in value.args:
        assert isinstance(pair.cond, Boolean)
        holds = pair.cond.subs(values)
        if isinstance(holds, BooleanTrue):
            return _branch(to_expr(pair.expr), values)
        assert isinstance(holds, BooleanFalse), holds
    raise AssertionError("no branch holds")


def _holds(condition: Boolean, values: dict[Basic, Basic]) -> bool:
    at = condition.subs(values)
    assert isinstance(at, (BooleanTrue, BooleanFalse)), at
    return isinstance(at, BooleanTrue)


# ---------------------------------------------------------------------------
# 1. Exponentials of logarithmic monomials over (0, 1)

def test_sophomores_dream() -> None:
    # holpy/BernoulliIntegral:2: x**x over (0, 1) was unevaluated; Bernoulli's
    # series Sum((-1)**(n + 1)*n**(-n), (n, 1, oo)) (1697)
    found = series_value(x**x, x, 0, 1)
    assert found is not None and isinstance(found.condition, BooleanTrue)
    n = Symbol('n', integer=True, nonnegative=True)
    assert found.value == Sum((-1)**(n + 1) * n**(-n), (n, 1, oo))
    assert _close(_value(found.value), _quad(x**x, Integer(0), Integer(1)))
    # holpy/BernoulliIntegral:3: x**(-x), Sum(n**(-n), (n, 1, oo))
    found = series_value(x**(-x), x, 0, 1)
    assert found is not None and found.value == Sum(n**(-n), (n, 1, oo))
    assert _close(_value(found.value), _quad(x**(-x), Integer(0), Integer(1)))


def test_bernoulli_family() -> None:
    # holpy/BernoulliIntegral:4, 5 (unevaluated before), and logarithmic
    # factors, logarithms in the exponent (m = 2) and a complex coefficient
    for f in [x**(x**2), x**sqrt(x), x**x * log(x), x**x * log(x)**2, x**(x * log(x)), x**(I * x),
              x**(1 + I) * x**x, 3 * x**(x / 2) / sqrt(x), exp(-2 * x**Rational(3, 2) * log(x)**3) * log(x)]:
        found = exponential_log_series(f, x, 0, 1)
        assert found is not None, f
        assert isinstance(found.condition, BooleanTrue)
        assert found.value.has(Sum)
        assert _close(_value(found.value), _quad(f, Integer(0), Integer(1))), f


def test_bernoulli_parametric() -> None:
    # holpy/BernoulliIntegral:1: x**(c*x**a) under a >= 0, the series of
    # holpy (-c)**k/(a*k + 1)**(k + 1) for a > 0 and 1/(c + 1) at a = 0
    found = exponential_log_series(x**(c * x**a), x, 0, 1, a >= 0)
    assert found is not None
    for av, cv in [(Rational(1, 3), Integer(2)), (Integer(2), Integer(-3)), (Integer(1), 1 + 2 * I),
                   (Rational(5, 2), Rational(-7, 2) - I)]:
        point: dict[Basic, Basic] = {a: av, c: cv}
        assert _holds(found.condition, point)
        f = _at(x**(c * x**a), point)
        assert _close(_value(_branch(found.value, point)), _quad(f, Integer(0), Integer(1))), point
    # a = 0: x**c, 1/(c + 1) where re(c) > -1 and no value where it diverges
    point = {a: Integer(0), c: Rational(1, 2)}
    assert _holds(found.condition, point) and _branch(found.value, point) == Rational(2, 3)
    assert not _holds(found.condition, {a: Integer(0), c: Integer(-2)})
    # a < 0 is not claimed (the moments of the large k diverge there)
    assert not _holds(found.condition, {a: Integer(-1), c: Integer(1)})


def test_bernoulli_condition() -> None:
    # x**b*x**x converges exactly for re(b) > -1 (the exponential is bounded
    # and bounded away from zero on (0, 1])
    found = exponential_log_series(x**b * x**x, x, 0, 1)
    assert found is not None
    for bv in [Rational(-1, 2), Rational(-9, 10), 2 + I, Rational(-1, 2) + 3 * I]:
        point: dict[Basic, Basic] = {b: bv}
        assert _holds(found.condition, point)
        # (the quadrature after x = t**10, which removes the singularity at 0)
        f = _at(10 * x**9 * (x**10)**b * (x**10)**(x**10), point)
        assert _close(_value(_at(found.value, point)), _quad(f, Integer(0), Integer(1))), bv
    for bv in [Integer(-1), Rational(-11, 10), -1 + I]:
        assert not _holds(found.condition, {b: bv})
    # a divergent integral: x**(x - 1) behaves like 1/x at 0
    assert exponential_log_series(x**x / x, x, 0, 1) is None
    assert exponential_log_series(x**x / x**2, x, 0, 1) is None


def test_bernoulli_refusals() -> None:
    # a negative alpha (x**(1/x)): no dominating function, the moments of the
    # large k diverge
    assert series_value(x**(1 / x), x, 0, 1) is None
    # a complex alpha, two terms to expand, another range
    assert series_value(x**(x**I), x, 0, 1) is None
    assert series_value(x**x * x**(x**2), x, 0, 1) is None
    assert series_value(x**x, x, 0, 2) is None
    # exp(c*log(x)**2) is not bounded on (0, 1)
    assert exponential_log_series(exp(-log(x)**2), x, 0, 1) is None


# ---------------------------------------------------------------------------
# 2. Exponentials of polynomials over the half lines and the line

def test_maxima_911() -> None:
    # maxima/rtest_integrate:911 (Maxima bug #3781): exp(-x**4 - (1 - x)**2)
    # over the line, unevaluated before (38 s), the series in Hermite
    # polynomials exp(-1)*Sum(H_2n(1)*gamma(n/2 + 1/4)/(2*(2n)!))
    f = exp(-x**4 - (1 - x)**2)
    found = exponential_polynomial_series(f, x, -oo, oo)
    assert found is not None and isinstance(found.condition, BooleanTrue)
    assert found.value.has(Sum)
    assert _close(_value(found.value), _quad(f, -oo, oo))


def test_hermite_series() -> None:
    # two lower terms p*x**i + q*x**(2*i), q of both signs (a complex
    # argument of the Hermite polynomials for q > 0), half lines and the line
    for f, lower, upper in [(exp(-x**6 + x**4 + x**2), Integer(0), oo),
                            (exp(-x**4 + x**2 + x), -oo, Integer(0)),
                            (exp(-x**4 + x**2 + x), -oo, oo),
                            (x**2 * exp(-2 * x**4 - x**2 / 2 + 3 * x), -oo, oo),
                            (x * exp(-x**8 - x**6 + x**3), -oo, oo),
                            (sqrt(x) * exp(-x**4 + x**2 - x), Integer(0), oo)]:
        found = exponential_polynomial_series(f, x, lower, upper)
        assert found is not None, f
        assert _close(_value(found.value), _quad(f, lower, upper)), (f, lower, upper)


def test_single_lower_term_summed() -> None:
    # one lower term: the series splits into hypergeometric series by the
    # residue of the index, which are summed (no Sum left)
    for f, lower, upper in [(exp(-x**3 + x), Integer(0), oo), (exp(-x**4 + x), -oo, oo),
                            (x * exp(-x**4 + x), -oo, oo), (exp(-x**4 + x**2), -oo, oo)]:
        found = exponential_polynomial_series(f, x, lower, upper)
        assert found is not None, f
        assert not found.value.has(Sum), found
        assert _close(_value(found.value), _quad(f, lower, upper)), (f, found)
    # the depressed quartic: exp(-(x - 1)**4) over the line is gamma(1/4)/2
    found = exponential_polynomial_series(exp(-(x - 1)**4), x, -oo, oo)
    assert found is not None and found.value == gamma(Rational(1, 4)) / 2
    # an odd integrand over the line
    found = exponential_polynomial_series(x * exp(-x**4 + x**2), x, -oo, oo)
    assert found is not None and found.value == 0


def test_half_line_condition() -> None:
    # x**b*exp(Q) over (0, oo) converges exactly for re(b) > -1
    f = x**b * exp(-x**4 + x**2 + x)
    found = exponential_polynomial_series(f, x, 0, oo)
    assert found is not None
    for bv in [Rational(-1, 2), Integer(1), Rational(1, 2) + I]:
        point: dict[Basic, Basic] = {b: bv}
        assert _holds(found.condition, point)
        assert _close(_value(_at(found.value, point)), _quad(_at(f, point), Integer(0), oo), mpmath.mpf(10)**-10)
    for bv in [Integer(-1), Rational(-3, 2), -1 + I]:
        assert not _holds(found.condition, {b: bv})


def test_parametric_leading_coefficient() -> None:
    # the leading coefficient of negative real part under the assumptions
    f = exp(-a * x**4 - x**2 + 2 * x)
    assert exponential_polynomial_series(f, x, -oo, oo) is None
    found = exponential_polynomial_series(f, x, -oo, oo, a > 0)
    assert found is not None
    for av in [Integer(2), Rational(1, 3)]:
        point: dict[Basic, Basic] = {a: av}
        assert _close(_value(_at(found.value, point)), _quad(_at(f, point), -oo, oo))


def test_polynomial_refusals() -> None:
    # a leading coefficient of positive real part, an odd degree over the
    # line (both diverge), three lower terms, a range not ending at 0
    assert exponential_polynomial_series(exp(x**4 - x), x, -oo, oo) is None
    assert exponential_polynomial_series(exp(-x**5 + x), x, -oo, oo) is None
    assert exponential_polynomial_series(exp(-x**6 + x**3 + x**2 + x), x, 0, oo) is None
    assert exponential_polynomial_series(exp(-x**4 + x**2 + x), x, 1, oo) is None
    # a power of x which is not an integer over the line
    assert exponential_polynomial_series(sqrt(x) * exp(-x**4 + x**2 + x), x, -oo, oo) is None
    # a coefficient of x**(2*i) which may vanish (sqrt(-q) divides the Hermite form)
    assert exponential_polynomial_series(exp(-x**4 + a * x**2 + x), x, -oo, oo) is None
    found = exponential_polynomial_series(exp(-x**4 + a * x**2 + x), x, -oo, oo, a > 0)
    assert found is not None
    point: dict[Basic, Basic] = {a: Rational(3, 2)}
    assert _close(_value(_at(found.value, point)), _quad(_at(exp(-x**4 + a * x**2 + x), point), -oo, oo))


# ---------------------------------------------------------------------------
# 3. P(x)*exp(a*x**2 + b/x**2) by the error function

#: real points of both signs and complex points
POINTS = [Rational(3, 10), Rational(17, 10), Rational(-13, 10), Rational(-7, 3),
          Rational(1, 2) + I / 3, Rational(-6, 5) + 2 * I, 1 - 3 * I / 2]
_STEP = Rational(1, 10**30)


def _derivative(F: Expr, point: Expr) -> mpmath.mpc:
    with working_precision(_PREC):
        above = _mpc(_at(F, {x: point + _STEP}))
        below = _mpc(_at(F, {x: point - _STEP}))
        return (above - below) / (2 * _mpc(_STEP))


def _check_antiderivative(F: Expr, f: Expr) -> None:
    for point in POINTS:
        expected = _mpc(_at(f, {x: point}))
        assert _close(_derivative(F, point), expected, mpmath.mpf(10)**-25), (f, point)


def test_gaussian_laurent_antiderivatives() -> None:
    # x**2*exp(x**2 - 1/x**2) took 22 s and stayed unevaluated in
    # indefinite_integral; exp(-x**2 - 1/x**2) alone was known
    for f in [x**2 * exp(x**2 - 1 / x**2), 3 * x**2 * exp(-x**2 - 2 / x**2), exp(-x**2 - 1 / x**2),
              (x**4 + 3 / x**4 - 2) * exp(2 * x**2 + 3 / x**2 + 1), exp(-x**2 - 1 / x**2) / x**2,
              x**6 * exp(-x**2 / 3 + 5 / x**2)]:
        F = gaussian_laurent_antiderivative(f, x)
        assert F is not None, f
        _check_antiderivative(F, f)


def test_gaussian_laurent_parameters() -> None:
    # Maxima's bug #4818: x**2*exp(a*x**2 - 1/x**2), generic in a (a != 0)
    f = x**2 * exp(a * x**2 - 1 / x**2)
    F = gaussian_laurent_antiderivative(f, x)
    assert F is not None
    for av in [Integer(2), Integer(-3), 1 + I, Rational(-1, 2) - 2 * I]:
        point: dict[Basic, Basic] = {a: av}
        _check_antiderivative(_at(F, point), _at(f, point))
    # a = 0 alone: the integrand x**2*exp(-1/x**2), in erf(1/x)
    f = x**2 * exp(-1 / x**2)
    F = gaussian_laurent_antiderivative(f, x)
    assert F is not None and not isinstance(F, Piecewise)
    _check_antiderivative(F, f)


def test_isolated_parameter_values() -> None:
    # the generic antiderivative divides by a and by sqrt(-a), sqrt(-b):
    # each value 0 of a coefficient not known to be nonzero is a case of
    # its own (docs/conventions.md, "Isolated values of the parameters")
    f = x**2 * exp(a * x**2 - 1 / x**2)
    F = gaussian_laurent_antiderivative(f, x)
    assert isinstance(F, Piecewise) and F.args[0].cond == Eq(a, 0)
    for av in [Integer(0), Integer(2), 1 + I]:
        point: dict[Basic, Basic] = {a: av}
        _check_antiderivative(_branch(F, point), _at(f, point))
    # both coefficients symbolic: the cases a = b = 0, a = 0, b = 0, generic
    f = (x**2 + 1 / x**4 - 3) * exp(a * x**2 + b / x**2)
    F = gaussian_laurent_antiderivative(f, x)
    assert isinstance(F, Piecewise) and len(F.args) == 4
    points: list[dict[Basic, Basic]] = [
        {a: Integer(0), b: Integer(0)}, {a: Integer(0), b: Rational(-3, 2)}, {a: Integer(0), b: 1 + I},
        {a: 2 + I, b: Integer(0)}, {a: Integer(-1), b: Integer(0)}, {a: Integer(-1), b: Rational(1, 2) + I}]
    for point in points:
        _check_antiderivative(_branch(F, point), _at(f, point))
    # a nonzero coefficient gets no case
    F = gaussian_laurent_antiderivative(x**2 * exp(a * x**2 - 1 / x**2), x, ne(a, 0))
    assert F is not None and not isinstance(F, Piecewise)
    # the definite integrals: a = 0 over a range with the end 0 (b < 0), b = 0
    # over a range with the end oo (a < 0), both on a bounded range
    ranges: list[tuple[Expr, Expr, Expr, list[dict[Basic, Basic]]]] = [
            (exp(c * x**2 - 1 / x**2), Integer(0), Integer(1), [{c: Integer(0)}, {c: Integer(-2)}, {c: 1 + I}]),
            (x**2 * exp(-x**2 + b / x**2), Integer(1), oo, [{b: Integer(0)}, {b: Integer(3)}, {b: -1 + 2 * I}]),
            (x**2 * exp(a * x**2 - 1 / x**2), Integer(-2), oo, []),
            (x**2 * exp(a * x**2 - 1 / x**2), Integer(-2), Integer(3), [{a: Integer(0)}, {a: Rational(1, 2)}]),
            ((x**2 + 1 / x**2) * exp(a * x**2 + b / x**2), Rational(1, 2), Integer(1),
             [{a: Integer(0), b: Integer(0)}, {a: Integer(0), b: Integer(1)}, {a: Integer(-1), b: Integer(0)},
              {a: 1 + I, b: Integer(2)}])]
    for f, lower, upper, cases in ranges:
        found = gaussian_laurent_integral(f, x, lower, upper)
        if not cases:
            # (the end oo needs a < 0)
            assert found is None
            continue
        assert found is not None and isinstance(found.value, Piecewise), f
        for point in cases:
            # (the range (-2, 3) is split at 0 for the quadrature)
            split: tuple[Expr, ...] = (Integer(0),) if lower == -2 else ()
            assert _close(_mpc(_branch(found.value, point)), _quad(_at(f, point), lower, upper, split),
                          mpmath.mpf(10)**-20), (f, point)


def test_maxima_860_861() -> None:
    # maxima/rtest_integrate:860 and 861, unevaluated before (38 s, 36 s);
    # Maxima's values 0.1374323924182213 and 0.2375810321652153
    for f, lower, upper, maxima in [(x**2 * exp(x**2 - 1 / x**2), Rational(1, 2), Integer(1), '0.1374323924182213'),
                                    (3 * x**2 * exp(-x**2 - 2 / x**2), Integer(1), Integer(2), '0.2375810321652153')]:
        found = gaussian_laurent_integral(f, x, lower, upper)
        assert found is not None and isinstance(found.condition, BooleanTrue)
        value = _value(found.value)
        assert _close(value, _quad(f, lower, upper), mpmath.mpf(10)**-25)
        assert abs(value - mpmath.mpf(maxima)) < mpmath.mpf(10)**-15


def test_gaussian_laurent_ranges() -> None:
    # the ends 0 (b < 0) and oo (a < 0), ranges on both sides of 0
    f = x**2 * exp(-x**2 - 2 / x**2)
    for lower, upper in [(Integer(0), oo), (-oo, oo), (Integer(-2), Integer(3)), (Integer(-3), Integer(-1)),
                         (Integer(0), Integer(1)), (-oo, Integer(-1))]:
        found = gaussian_laurent_integral(f, x, lower, upper)
        assert found is not None, (lower, upper)
        points = (Integer(0),) if lower != 0 and upper != 0 and _mpc(lower if lower != -oo else Integer(-1)).real < 0 \
            < _mpc(upper if upper != oo else Integer(1)).real else ()
        assert _close(_value(found.value), _quad(f, lower, upper, points), mpmath.mpf(10)**-20), (lower, upper)
    # GR 3.325: sqrt(pi)*exp(-2)/2
    found = gaussian_laurent_integral(exp(-x**2 - 1 / x**2), x, 0, oo)
    assert found is not None and found.value == sqrt(pi) * exp(-2) / 2


def test_gaussian_laurent_refusals() -> None:
    # odd powers lead to Integral(exp(a*t + b/t), t): not erf
    assert gaussian_laurent_antiderivative(x * exp(x**2 - 1 / x**2), x) is None
    # the integral diverges at 0 for b > 0 and at oo for a > 0
    assert gaussian_laurent_integral(exp(-x**2 + 1 / x**2), x, 0, 1) is None
    assert gaussian_laurent_integral(exp(x**2 - 1 / x**2), x, 1, oo) is None
    # a coefficient whose sign at an end is not known
    assert gaussian_laurent_integral(exp(-x**2 - b / x**2), x, 0, 1) is None
    assert gaussian_laurent_integral(exp(-a * x**2 - 1 / x**2), x, 1, oo) is None
    # a coefficient known to be positive: no case a = 0
    found = gaussian_laurent_integral(exp(-a * x**2 - 1 / x**2), x, 1, 2, a > 0)
    assert found is not None and not isinstance(found.value, Piecewise)
    assert _close(_value(_at(found.value, {a: Integer(3)})),
                  _quad(exp(-3 * x**2 - 1 / x**2), Integer(1), Integer(2)))


def test_conditional_values() -> None:
    # (the results are ConditionalValue objects for definite_integral's hook)
    found = series_value(x**x, x, 0, 1)
    assert isinstance(found, ConditionalValue)
    assert isinstance(gaussian_laurent_integral(exp(-x**2 - 1 / x**2), x, 1, 2), ConditionalValue)


def test_complex_numbers_refused() -> None:
    # (a complex base or coefficient compared with 0 raised NonRealComparison)
    assert series_value((1 + I)**(x * log(x)), x, 0, 1) is None
    f = exp((-1 + I) * x**4 + x**2 + x)
    found = exponential_polynomial_series(f, x, -oo, oo)
    assert found is not None
    assert _close(_value(found.value), _quad(f, -oo, oo))
    assert gaussian_laurent_integral(exp(-x**2 - (1 + I) / x**2), x, 0, 1) is None
    found = gaussian_laurent_integral(exp(-x**2 - (1 + I) / x**2), x, 1, 2)
    assert found is not None
    assert _close(_value(found.value), _quad(exp(-x**2 - (1 + I) / x**2), Integer(1), Integer(2)))


# ---------------------------------------------------------------------------
# 4. The numerical values of the series: Sum.evalf by the terms at the integers

def test_sum_evalf_at_integers() -> None:
    # the native Sum.evalf left Bernoulli's alternating series unevaluated
    # (Euler-Maclaurin's summation evaluates (-1)**n between the integers,
    # where it is not real) and raised mpmath's NoConvergence on the Hermite
    # series of exp(-x**4 - (1 - x)**2) (hermite(2*n, 1) at n = 1/2)
    k = Symbol('k', integer=True, nonnegative=True)
    with working_precision(_PREC):
        # (the integrals whose values the series are, by mpmath's quadrature)
        references = [mpmath.quad(lambda t: t**t, [0, 1]), mpmath.quad(lambda t: t**mpmath.sqrt(t), [0, 1]),
                      mpmath.quad(lambda t: mpmath.exp(-t**4 - (1 - t)**2), [-mpmath.inf, 0, 1, mpmath.inf])]
    for s, reference in zip([Sum((-1)**(k + 1) / k**k, (k, 1, oo)), Sum((-1)**k * (k / 2 + 1)**(-k - 1), (k, 0, oo)),
                             exp(-1) * Sum(gamma(k / 2 + Rational(1, 4)) * hermite(2 * k, 1) / (2 * factorial(2 * k)),
                                           (k, 0, oo))], references):
        value = s.evalf(30)
        assert isinstance(value, Float), (s, value)
        with working_precision(_PREC):
            assert _close(_mpc(value), mpmath.mpc(reference), mpmath.mpf(10)**-28), (s, value)
    # the direct summation directly, at 200 bits
    s = Sum((-1)**(k + 1) / k**k, (k, 1, oo))
    with working_precision(220):
        found = direct_sum(s.function, k, 1, 200)
        assert found is not None
        assert abs(found - mpmath.mpf('0.78343051071213440705926438652697546940768199014')) < mpmath.mpf(10)**-45
    # series whose terms do not decrease geometrically are left to
    # Euler-Maclaurin (1/k**2) or not summed
    assert direct_sum(1 / k**2, k, 1, 53) is None
    assert direct_sum((-1)**k / (k + 1), k, 0, 53) is None
    value = Sum(1 / k**2, (k, 1, oo)).evalf(30)
    with working_precision(_PREC):
        assert _close(_mpc(value), mpmath.mpc(mpmath.zeta(2)), mpmath.mpf(10)**-28)
