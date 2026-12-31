"""Integration round 32, task MG2: Laplace transforms of families of
symbolic order (:mod:`sympy_extras.integrals.symbolic_order`).

The integrals of Maxima's ``specint`` tests (``rtest_hypgeo``: 64, 65, 68,
69, 71, 179, 180, 252) which the definite-integral census left without an
answer, and the families behind them: Hermite and Laguerre polynomials of
symbolic degree, Bessel functions of symbolic order and their products,
powers of symbolic exponent of ``sin``, ``cos``, ``sinh``, ``cosh``. Every
value is checked against ``mpmath.quad`` of the integrand written with
mpmath, at several degrees and at real values of both signs and complex
values of the parameters; every condition just inside and just outside the
half plane of convergence.
"""
from __future__ import annotations

from typing import Callable, Mapping, Optional, Sequence

import mpmath

from sympy_extras.assumptions.facts import element
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.logic import Boolean, BooleanTrue, true
from sympy_extras.functions import cos, cosh, exp, sin, sinh
from sympy_extras.functions.special.bessel import besseli, besselj, besselk, bessely
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.functions.special.polynomials import assoc_laguerre, hermite, laguerre
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.symbolic_order import (elementary_bessel, half_integer_bessel_integral,
                                                   symbolic_order_integral)
from sympy_extras.sets import Integers

t = Symbol('t')
s = Symbol('s', positive=True)
a = Symbol('a', positive=True)
b = Symbol('b', positive=True)
k = Symbol('k', positive=True)
n = Symbol('n', integer=True, nonnegative=True)
p, c, nu, mu, beta, alpha = (Symbol(name) for name in ('p', 'c', 'nu', 'mu', 'beta', 'alpha'))
HALF = Rational(1, 2)

Values = Mapping[Symbol, Expr]
Integrand = Callable[[mpmath.mpf, Mapping[Symbol, mpmath.mpc]], mpmath.mpc]


def _mp(value: Expr) -> mpmath.mpc:
    z = complex(to_expr(value).evalf(30))
    return mpmath.mpc(z.real, z.imag)


def _numbers(values: Values) -> dict[Symbol, mpmath.mpc]:
    return {symbol: _mp(value) for symbol, value in values.items()}


def _found(found: Optional[ConditionalValue]) -> ConditionalValue:
    assert found is not None
    return found


def _holds(condition: Boolean, values: Values) -> bool:
    if isinstance(condition, BooleanTrue):
        return True
    return isinstance(condition.subs(dict(values)), BooleanTrue)


def _agrees(found: ConditionalValue, integrand: Integrand, samples: Sequence[Values]) -> None:
    """The value against ``mpmath.quad`` at each sample, where the
    condition must hold."""
    mpmath.mp.dps = 30
    for values in samples:
        assert _holds(found.condition, values), (found.condition, values)
        numbers = _numbers(values)
        quadrature = complex(mpmath.quad(lambda x: integrand(x, numbers), [0, 1, 4, 16, mpmath.inf]))
        value = complex(found.value.subs(dict(values)).evalf(30))
        assert abs(value - quadrature) < 1e-9*(1 + abs(quadrature)), (found.value, values, value, quadrature)


def _integer(values: Mapping[Symbol, mpmath.mpc], symbol: Symbol) -> int:
    return int(values[symbol].real)


# -- the integrals of the census (Maxima's rtest_hypgeo) -------------------

_COUNT = [element(n, Integers), n >= 0]


def test_specint_64_hermite_of_even_degree() -> None:
    # was a value for s >= 1 only (and unevaluated for 0 < s < 1): A&S 29.3.46,
    # sqrt(pi)*(2n)!/n!*(1 - s)**n/s**(n + 1/2) for every s > 0
    found = _found(symbolic_order_integral(exp(-s*t)*hermite(2*n, sqrt(t))/sqrt(t), t, 0, oo, _COUNT))
    assert found.condition is true
    _agrees(found, lambda x, v: mpmath.exp(-v[s]*x)*mpmath.hermite(2*_integer(v, n), mpmath.sqrt(x))/mpmath.sqrt(x),
            [{s: HALF, n: Integer(2)}, {s: Integer(3), n: Integer(1)}, {s: Rational(7, 4), n: Integer(3)},
             {s: Rational(1, 5), n: Integer(0)}])


def test_specint_65_hermite_of_odd_degree() -> None:
    found = _found(symbolic_order_integral(exp(-s*t)*hermite(2*n + 1, sqrt(t)), t, 0, oo, _COUNT))
    assert found.condition is true
    _agrees(found, lambda x, v: mpmath.exp(-v[s]*x)*mpmath.hermite(2*_integer(v, n) + 1, mpmath.sqrt(x)),
            [{s: HALF, n: Integer(2)}, {s: Integer(3), n: Integer(1)}, {s: Rational(2, 3), n: Integer(4)}])


def test_specint_179_even_power_of_a_sine() -> None:
    # was unevaluated: (2n)!*a**(2n)/(s*prod_{j=1}^{n} (s**2 + 4*j**2*a**2))
    found = _found(symbolic_order_integral(exp(-s*t)*sin(a*t)**(2*n), t, 0, oo, _COUNT))
    assert found.condition is true
    _agrees(found, lambda x, v: mpmath.exp(-v[s]*x)*mpmath.sin(v[a]*x)**(2*_integer(v, n)),
            [{s: HALF, a: Rational(3, 2), n: Integer(2)}, {s: Integer(3), a: Rational(1, 3), n: Integer(1)},
             {s: Integer(2), a: Integer(1), n: Integer(0)}])
    # the product form, at n = 3
    value = found.value.subs(n, 3)
    expected = 720*a**6/(s*(s**2 + 4*a**2)*(s**2 + 16*a**2)*(s**2 + 36*a**2))
    assert abs(complex((value - expected).subs({s: Rational(5, 7), a: Rational(9, 4)}).evalf(30))) < 1e-25


def test_specint_180_odd_power_of_a_sine() -> None:
    found = _found(symbolic_order_integral(exp(-s*t)*sin(a*t)**(2*n + 1), t, 0, oo, _COUNT))
    assert found.condition is true
    _agrees(found, lambda x, v: mpmath.exp(-v[s]*x)*mpmath.sin(v[a]*x)**(2*_integer(v, n) + 1),
            [{s: HALF, a: Rational(3, 2), n: Integer(2)}, {s: Integer(3), a: Rational(1, 3), n: Integer(1)},
             {s: Integer(1), a: Integer(2), n: Integer(0)}])
    value = found.value.subs(n, 1)
    expected = 6*a**3/((s**2 + a**2)*(s**2 + 9*a**2))
    assert abs(complex((value - expected).subs({s: Rational(5, 7), a: Rational(9, 4)}).evalf(30))) < 1e-25


def test_specint_252_square_of_a_bessel_i_of_half_order() -> None:
    # was unevaluated: -log(1 - 4/s**2)/(2*pi), converging for s > 2 only
    found = _found(symbolic_order_integral(exp(-s*t)*besseli(HALF, t)**2, t, 0, oo, [s > 0]))
    _agrees(found, lambda x, v: mpmath.exp(-v[s]*x)*mpmath.besseli(0.5, x)**2,
            [{s: Integer(3)}, {s: Rational(5, 2)}, {s: Integer(7)}])
    assert _holds(found.condition, {s: Rational(201, 100)})
    assert not _holds(found.condition, {s: Rational(199, 100)})
    assert abs(complex(found.value.subs(s, 3).evalf(30)) - float(-mpmath.log(1 - mpmath.mpf(4)/9)/(2*mpmath.pi))) < 1e-13


def _a_minus_b(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
    return v[a] - v[b]


def test_specint_68_bessel_i_of_symbolic_order() -> None:
    # was unevaluated: A&S 29.3.50, gamma(k)/((s + a)**k*(s + b)**k) for a > b;
    # for a < b the principal powers of the integrand carry exp(2*I*pi*(k - 1/2))
    f = sqrt(pi)*(t/(a - b))**(k - HALF)*exp(-s*t)*exp(t*(-a/2 - b/2))*besseli(k - HALF, t*(a/2 - b/2))
    found = _found(symbolic_order_integral(f, t, 0, oo, [s > 0, k > 0]))
    assert found.condition is true

    def integrand(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
        d = _a_minus_b(x, v)
        return (mpmath.sqrt(mpmath.pi)*(x/d)**(v[k] - 0.5)*mpmath.exp(-v[s]*x - x*(v[a] + v[b])/2)
                * mpmath.besseli(v[k] - 0.5, x*d/2))
    _agrees(found, integrand, [{s: HALF, k: Rational(3, 4), a: Integer(2), b: Rational(1, 3)},
                               {s: Integer(1), k: Rational(7, 3), a: HALF, b: Integer(3)},
                               {s: Integer(2), k: Integer(2), a: Integer(1), b: Integer(3)}])
    value = complex(found.value.subs({s: Integer(1), k: Rational(3, 4), a: Integer(2), b: Rational(1, 3)}).evalf(30))
    expected = complex(mpmath.gamma(0.75)/(mpmath.mpf(3)**0.75*(mpmath.mpf(4)/3)**0.75))
    assert abs(value - expected) < 1e-13


def test_specint_69_bessel_i_of_orders_zero_and_one() -> None:
    # was a value for a > b only: A&S 29.3.51, 1/(sqrt(s + a)*(s + b)**(3/2)) for all a, b
    f = t*(besseli(0, t*(a/2 - b/2)) + besseli(1, t*(a/2 - b/2)))*exp(-s*t)*exp(t*(-a/2 - b/2))
    found = _found(symbolic_order_integral(f, t, 0, oo, [s > 0]))
    assert found.condition is true

    def integrand(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
        d = _a_minus_b(x, v)/2
        return x*(mpmath.besseli(0, x*d) + mpmath.besseli(1, x*d))*mpmath.exp(-v[s]*x - x*(v[a] + v[b])/2)
    _agrees(found, integrand, [{s: HALF, a: Integer(2), b: Rational(1, 3)}, {s: Integer(1), a: HALF, b: Integer(3)}])


def test_specint_71_bessel_i_over_t() -> None:
    # was unevaluated: A&S 29.3.53, (a - b)**k/(sqrt(s + a) + sqrt(s + b))**(2*k)
    f = k*exp(-s*t)*exp(t*(-a/2 - b/2))*besseli(k, t*(a/2 - b/2))/t
    found = _found(symbolic_order_integral(f, t, 0, oo, [s > 0, k > 0]))
    assert found.condition is true

    def integrand(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
        d = _a_minus_b(x, v)/2
        return v[k]*mpmath.exp(-v[s]*x - x*(v[a] + v[b])/2)*mpmath.besseli(v[k], x*d)/x
    samples: list[Values] = [{s: HALF, k: Rational(3, 4), a: Integer(2), b: Rational(1, 3)},
                             {s: Integer(1), k: Rational(7, 3), a: HALF, b: Integer(3)}]
    _agrees(found, integrand, samples)
    for values in samples:
        numbers = _numbers(values)
        expected = (numbers[a] - numbers[b])**numbers[k]/(mpmath.sqrt(numbers[s] + numbers[a])
                                                         + mpmath.sqrt(numbers[s] + numbers[b]))**(2*numbers[k])
        assert abs(complex(found.value.subs(dict(values)).evalf(30)) - complex(expected)) < 1e-13


# -- the families ------------------------------------------------------------

def _at(values: Values, symbol: Symbol, value: Expr) -> dict[Symbol, Expr]:
    found = dict(values)
    found[symbol] = value
    return found


def _with(values: Values, symbol: Symbol, value: int) -> dict[Symbol, Expr]:
    found = dict(values)
    found[symbol] = Integer(value)
    return found


def _hermite_of_sqrt(odd: int) -> Integrand:
    def integrand(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
        return mpmath.exp(-v[p]*x)*mpmath.hermite(2*_integer(v, n) + odd, v[c]*mpmath.sqrt(x))
    return integrand


_SAMPLES_P_C: list[Values] = [{p: HALF, c: Integer(1)}, {p: Integer(3), c: Rational(-3, 2)},
                              {p: Rational(7, 4) + I, c: Rational(1, 3) - I/2}]


def test_hermite_families() -> None:
    for degree, odd in ((2*n, 0), (2*n + 1, 1)):
        found = _found(symbolic_order_integral(exp(-p*t)*hermite(degree, c*sqrt(t)), t, 0, oo, _COUNT))
        _agrees(found, _hermite_of_sqrt(odd), [_with(values, n, j) for values in _SAMPLES_P_C for j in (0, 1, 3)])
    # a power other than -1/2 or 0: a terminating 2F1, exact
    found = _found(symbolic_order_integral(exp(-p*t)*t**beta*hermite(2*n, sqrt(t)), t, 0, oo, _COUNT))
    assert found.value.has(Hyper)
    _agrees(found, lambda x, v: mpmath.exp(-v[p]*x)*x**v[beta]*mpmath.hermite(2*_integer(v, n), mpmath.sqrt(x)),
            [{p: HALF, beta: Rational(1, 3), n: Integer(1)}, {p: Integer(2), beta: Rational(-1, 4), n: Integer(3)}])
    # the argument c*t
    found = _found(symbolic_order_integral(exp(-p*t)*hermite(2*n, c*t), t, 0, oo, _COUNT))
    _agrees(found, lambda x, v: mpmath.exp(-v[p]*x)*mpmath.hermite(2*_integer(v, n), v[c]*x),
            [_with(values, n, j) for values in _SAMPLES_P_C[:2] for j in (0, 2)])


def test_laguerre_families() -> None:
    found = _found(symbolic_order_integral(exp(-p*t)*laguerre(n, c*t), t, 0, oo, _COUNT))
    _agrees(found, lambda x, v: mpmath.exp(-v[p]*x)*mpmath.laguerre(_integer(v, n), 0, v[c]*x),
            [_with(values, n, j) for values in _SAMPLES_P_C for j in (0, 1, 4)])
    found = _found(symbolic_order_integral(exp(-p*t)*t**alpha*assoc_laguerre(n, alpha, c*t), t, 0, oo,
                                           _COUNT + [alpha > -1]))
    _agrees(found, lambda x, v: mpmath.exp(-v[p]*x)*x**v[alpha]*mpmath.laguerre(_integer(v, n), v[alpha], v[c]*x),
            [{p: HALF, c: Integer(1), alpha: HALF, n: Integer(2)},
             {p: Integer(3), c: Rational(-3, 2), alpha: Rational(-1, 3), n: Integer(3)}])


Function = Callable[[mpmath.mpc, mpmath.mpc], mpmath.mpc]


def _bessel(f: Function, root: bool) -> Integrand:
    def integrand(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
        u = mpmath.sqrt(x) if root else x
        return mpmath.exp(-v[p]*x)*x**v[beta]*f(v[nu], v[c]*u)
    return integrand


def _bessel_product(f: Function) -> Integrand:
    def integrand(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
        return mpmath.exp(-v[p]*x)*x**v[beta]*f(v[nu], v[c]*x)*f(v[mu], v[c]*x)
    return integrand


def test_bessel_families() -> None:
    for kind, numeric in ((besseli, mpmath.besseli), (besselj, mpmath.besselj)):
        found = _found(symbolic_order_integral(exp(-p*t)*t**beta*kind(nu, c*t), t, 0, oo, [nu > -1]))
        _agrees(found, _bessel(numeric, False),
                [{p: Integer(2), c: Rational(7, 10), nu: Rational(1, 3), beta: Integer(0)},
                 {p: Rational(3, 2), c: Rational(-6, 5), nu: Rational(5, 2), beta: Integer(-1)},
                 {p: Integer(3), c: HALF + I/3, nu: Rational(7, 4), beta: HALF},
                 {p: Rational(5, 2) + I, c: -HALF, nu: Integer(0), beta: Integer(1)}])
        # the argument c*sqrt(t): a 1F1
        found = _found(symbolic_order_integral(exp(-p*t)*t**beta*kind(nu, c*sqrt(t)), t, 0, oo, [nu > -1]))
        _agrees(found, _bessel(numeric, True),
                [{p: Integer(2), c: Rational(7, 10), nu: Rational(1, 3), beta: Integer(0)},
                 {p: HALF, c: Integer(3), nu: Rational(7, 4), beta: HALF}])
        # products of two of one argument (DLMF 10.8.3): a 4F3
        found = _found(symbolic_order_integral(exp(-p*t)*t**beta*kind(nu, c*t)*kind(mu, c*t), t, 0, oo,
                                               [nu > 0, mu > 0]))
        _agrees(found, _bessel_product(numeric),
                [{p: Integer(3), c: Rational(7, 10), nu: Rational(1, 3), mu: HALF, beta: Integer(0)},
                 {p: Rational(5, 2), c: Rational(-6, 5), nu: Rational(5, 2), mu: Integer(1), beta: Integer(-1)},
                 {p: Integer(4), c: HALF + I/3, nu: Rational(7, 4), mu: Integer(2), beta: HALF}])


def test_bessel_k_of_half_odd_order() -> None:
    # definite_integral gives 0 for both on master (Marichev-Adamchik)
    x = Symbol('x')
    found = _found(symbolic_order_integral(sqrt(x)*exp(-x)*besselk(HALF, x), x, 0, oo))
    assert abs(complex(found.value.evalf(30)) - float(mpmath.sqrt(2*mpmath.pi)/4)) < 1e-13
    found = _found(symbolic_order_integral(x**2*exp(-x)*besselk(Rational(3, 2), x), x, 0, oo))
    assert found.value == 7*pi/32
    # symbolic order: a terminating 2F1 in 1/x, K_{n+1/2}(c*x) ~ x**(-n - 1/2)
    # at 0, so that t**2*K is integrable for n <= 2 only
    for order in (n + HALF, -n - HALF):
        found = _found(symbolic_order_integral(t**2*exp(-p*t)*besselk(order, c*t), t, 0, oo, _COUNT + [c > 0]))
        for m in (0, 1, 2):
            _agrees(found, lambda u, v: u**2*mpmath.exp(-v[p]*u)*mpmath.besselk(_integer(v, n) + 0.5, v[c]*u),
                    [{n: Integer(m), p: Integer(2), c: Integer(1)},
                     {n: Integer(m), p: -HALF + 2*I, c: Integer(1)},
                     {n: Integer(m), p: Integer(3), c: Rational(7, 3)}])
        assert not _holds(found.condition, {n: Integer(3), p: Integer(2), c: Integer(1)})
    # the conditions at both ends, just inside and just outside
    found = _found(symbolic_order_integral(t**beta*exp(-p*t)*besselk(HALF, t), t, 0, oo))
    values: dict[Symbol, Expr] = {beta: Integer(0)}
    assert _holds(found.condition, _at(values, p, Rational(-99, 100)))
    assert not _holds(found.condition, _at(values, p, Rational(-101, 100)))
    values = {p: Integer(1)}
    assert _holds(found.condition, _at(values, beta, Rational(-49, 100)))
    assert not _holds(found.condition, _at(values, beta, Rational(-51, 100)))
    # K is not a polynomial in 1/x for another order, nor for re(c) <= 0
    assert symbolic_order_integral(exp(-p*t)*besselk(nu, t), t, 0, oo) is None
    assert symbolic_order_integral(exp(-p*t)*besselk(HALF, c*t), t, 0, oo) is None


def test_bessel_y_of_half_odd_order() -> None:
    for order, numeric in ((n + HALF, 0.5), (-n - HALF, -0.5)):
        found = _found(symbolic_order_integral(t**2*exp(-p*t)*bessely(order, c*t), t, 0, oo, _COUNT))
        sign = 1 if numeric > 0 else -1
        for m in (0, 1, 2):
            _agrees(found, lambda u, v: u**2*mpmath.exp(-v[p]*u)*mpmath.bessely(sign*(_integer(v, n) + 0.5),
                                                                              v[c]*u),
                    [{n: Integer(m), p: Integer(2), c: Integer(1)},
                     {n: Integer(m), p: Integer(3), c: Rational(-4, 3)}])
    found = _found(symbolic_order_integral(sqrt(t)*exp(-s*t)*bessely(HALF, t), t, 0, oo))
    assert (found.value - (-sqrt(2)*s/(sqrt(pi)*(s**2 + 1)))).simplify() == 0


def test_bessel_conditions_just_inside_and_outside() -> None:
    found = _found(symbolic_order_integral(exp(-p*t)*besseli(nu, c*t), t, 0, oo, [nu > -1]))
    values: dict[Symbol, Expr] = {c: Integer(2), nu: HALF}
    assert _holds(found.condition, _at(values, p, Rational(201, 100)))
    assert not _holds(found.condition, _at(values, p, Rational(199, 100)))
    found = _found(symbolic_order_integral(exp(-p*t)*besselj(nu, c*t), t, 0, oo, [nu > -1]))
    values = {c: 2*I, nu: HALF}
    assert _holds(found.condition, _at(values, p, Rational(201, 100)))
    assert not _holds(found.condition, _at(values, p, Rational(199, 100)))
    # the end 0: t**(beta + nu) integrable for beta + nu > -1
    found = _found(symbolic_order_integral(exp(-p*t)*t**beta*besselj(nu, t), t, 0, oo, [nu > -1]))
    values = {p: Integer(1), nu: HALF}
    assert _holds(found.condition, _at(values, beta, Rational(-149, 100)))
    assert not _holds(found.condition, _at(values, beta, Rational(-151, 100)))
    # the elliptic integral of J0**2 (hyperexpand's polar parameter resolved)
    found = _found(symbolic_order_integral(exp(-s*t)*besselj(0, a*t)**2, t, 0, oo))
    assert not found.value.has(Hyper) and found.value.has(pi)
    _agrees(found, lambda x, v: mpmath.exp(-v[s]*x)*mpmath.besselj(0, v[a]*x)**2, [{s: Integer(1), a: Integer(2)}])


def _power(f: Callable[[mpmath.mpc], mpmath.mpc], exponent: Expr) -> Integrand:
    def integrand(x: mpmath.mpf, v: Mapping[Symbol, mpmath.mpc]) -> mpmath.mpc:
        return mpmath.exp(-v[p]*x)*f(v[c]*x)**int(exponent.subs(n, _integer(v, n)))
    return integrand


def test_powers_of_symbolic_exponent() -> None:
    samples: list[Values] = [{p: Integer(7), c: Rational(3, 4), n: Integer(0)},
                             {p: Rational(13, 2), c: -HALF, n: Integer(1)},
                             {p: Rational(15, 2), c: Rational(2, 3), n: Integer(3)},
                             {p: 9 + I, c: Rational(1, 3), n: Integer(2)}]
    for kind, numeric in ((sin, mpmath.sin), (sinh, mpmath.sinh), (cos, mpmath.cos), (cosh, mpmath.cosh)):
        for exponent in (2*n, 2*n + 1, n):
            found = _found(symbolic_order_integral(exp(-p*t)*kind(c*t)**exponent, t, 0, oo, _COUNT))
            _agrees(found, _power(numeric, exponent), samples)


def test_power_conditions_just_inside_and_outside() -> None:
    # sinh(c*t)**(2*n): exp((2*n*|c| - p)*t) at infinity
    found = _found(symbolic_order_integral(exp(-p*t)*sinh(c*t)**(2*n), t, 0, oo, _COUNT))
    assert _holds(found.condition, {p: Rational(601, 100), c: Integer(-1), n: Integer(3)})
    assert not _holds(found.condition, {p: Rational(599, 100), c: Integer(-1), n: Integer(3)})
    # sin(c*t)**m with a complex c: exp((m*|im c| - re p)*t)
    found = _found(symbolic_order_integral(exp(-p*t)*sin(c*t)**(2*n + 1), t, 0, oo, _COUNT))
    assert _holds(found.condition, {p: Rational(351, 100), c: 1 + I/2, n: Integer(3)})
    assert not _holds(found.condition, {p: Rational(349, 100), c: 1 + I/2, n: Integer(3)})


def test_refusals() -> None:
    m = Symbol('m')
    # a degree not proved a nonnegative integer, a Hermite degree of unknown parity
    assert symbolic_order_integral(exp(-s*t)*hermite(m, sqrt(t)), t, 0, oo) is None
    assert symbolic_order_integral(exp(-s*t)*hermite(n, sqrt(t)), t, 0, oo, _COUNT) is None
    assert symbolic_order_integral(exp(-s*t)*sin(t)**m, t, 0, oo) is None
    # an order which may be a negative integer (the series has no 1/Gamma there)
    assert symbolic_order_integral(exp(-s*t)*besseli(nu, t), t, 0, oo) is None
    # mu + nu + 1 may be 0 (J_{-1/2}**2 is cos(t)**2/t times a constant)
    assert symbolic_order_integral(exp(-s*t)*besselj(nu, t)**2, t, 0, oo, [nu > -1]) is None
    # no exponential, another range, an order depending on the variable
    assert symbolic_order_integral(besselj(nu, t)*t**beta, t, 0, oo, [nu > -1]) is None
    assert symbolic_order_integral(exp(-s*t)*besselj(1, t), t, 1, oo) is None
    assert symbolic_order_integral(exp(-s*t)*besselj(t, t), t, 0, oo) is None
    # a power of a sine with another power of t
    assert symbolic_order_integral(t*exp(-s*t)*sin(t)**(2*n), t, 0, oo, _COUNT) is None


# -- half-odd-integer orders ---------------------------------------------------

def test_elementary_bessel_on_every_side_of_the_cut() -> None:
    z = Symbol('z')
    points = [Rational(7, 5), Rational(-7, 5), Rational(2, 3) + I, -Rational(1, 2) - 2*I]
    for kind, numeric in ((besselj, mpmath.besselj), (bessely, mpmath.bessely), (besseli, mpmath.besseli),
                          (besselk, mpmath.besselk)):
        for order in (HALF, -HALF, Rational(3, 2), Rational(-3, 2), Rational(5, 2)):
            e = elementary_bessel(kind(order, z))
            assert not e.has(type(kind(order, z))), e
            for point in points:
                if kind is besselk and point == Rational(-7, 5):
                    continue                    # on the cut of K
                value = complex(e.subs(z, point).evalf(30))
                expected = complex(numeric(float(order), _mp(point)))
                assert abs(value - expected) < 1e-12*(1 + abs(expected)), (kind, order, point, value, expected)
    assert elementary_bessel(besselj(nu, z)) == besselj(nu, z)


def test_half_integer_bessel_integral() -> None:
    # the Marichev-Adamchik method gives 0 for this integral on master (its
    # value is sqrt(2*pi)/4): K_{1/2}(x) = sqrt(pi/2)*exp(-x)/sqrt(x)
    x = Symbol('x')
    found = _found(half_integer_bessel_integral(sqrt(x)*exp(-x)*besselk(HALF, x), x, 0, oo))
    assert abs(complex(found.value.evalf(30)) - float(mpmath.sqrt(2*mpmath.pi)/4)) < 1e-13
    found = _found(half_integer_bessel_integral(t*exp(-s*t)*besselj(-HALF, t)**2, t, 0, oo))
    _agrees(found, lambda u, v: u*mpmath.exp(-v[s]*u)*mpmath.besselj(-0.5, u)**2, [{s: Integer(1)}, {s: Integer(3)}])
    assert half_integer_bessel_integral(exp(-s*t)*besselj(1, t), t, 0, oo) is None

