"""Regression tests of integration round 32, task DP: definite integrals
with plain (complex) parameters, under the exact condition of absolute
convergence (``sympy_extras.integrals.plainparameters``).

Before the round:

- ``exp(-t*cosh(x))`` over ``(0, oo)`` was ``besselk(0, t)`` for a positive
  ``t`` and unevaluated after 12 s for a plain one;
- the Gaussians of REDUCE's defint tests had a sector condition on
  ``-mu/sigma**2`` which shut out every real ``mu`` of one sign;
- the Laplace transforms of Maxima's tests with a plain ``v`` had
  conditions ``Abs(arg(v - 7)) < pi/2`` (``cosh(7*u)``), ``1/n > -1``
  (``u**(1/n)``, a relation on a complex number), ``I*v > -1``
  (``t**(I*v)``, which holds for no ``v``), or no value
  (``exp(-a*exp(u))``).

An end not known to be real makes the integral the one along the segment
(``sympy_extras.integrals.segments``): ``1/x`` over ``(1, b)`` was
``log(Abs(b))`` for every ``b``.

Every value is checked against mpmath's quadrature at real values of both
signs and complex values of the parameters, and every condition at real
points just inside and just outside its boundary."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core._precision import working_precision
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, BooleanFalse, BooleanTrue
from sympy_extras.core.relational import Ne
from sympy_extras.functions import Abs, Piecewise, besselk, cos, cosh, exp, im, log, re, sin, sinh, sqrt, uppergamma
from sympy_extras.functions.elementary.complexes import Re
from sympy_extras.functions.elementary.piecewise import ExprCondPair
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import conditional_integral, definite_integral
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.integrals.plainparameters import (
    _Tube, analytic_on_tube, continued_integral, exponential_polynomial_integral, exponential_substitution_integral,
    gaussian_integral, plain_parameters, positive_real_parts)
from sympy_extras.integrals.segments import (checked_on_segment, end_parameters, not_on_segment,
                                             segment_rational_integral, singular_points)

x, t, u, v, a, b, n, s, p = (Symbol('x'), Symbol('t'), Symbol('u'), Symbol('v'), Symbol('a'), Symbol('b'),
                              Symbol('n'), Symbol('s'), Symbol('p'))
mu, sigma = Symbol('mu'), Symbol('sigma')

#: a value of a parameter: a complex number or a fraction 'p/q'
Value = complex | str
#: values of the parameters
Point = dict[Symbol, Value]

#: a function of the variable and of the values of the parameters
Integrand = Callable[[mpmath.mpc, dict[str, mpmath.mpc]], mpmath.mpc]

_PREC = 80


def _number(value: Value) -> Expr:
    """An exact number from a complex or a fraction ``'p/q'``."""
    if isinstance(value, complex):
        return Rational(round(value.real * 1000), 1000) + I * Rational(round(value.imag * 1000), 1000)
    parts = value.split('/')
    return Rational(int(parts[0]), int(parts[1]) if len(parts) > 1 else 1)


def _mp(e: Expr) -> mpmath.mpc:
    found = numeric_value(e, _PREC)
    assert found is not None, e
    return found


def _quadrature(f: Integrand, values: dict[str, mpmath.mpc], cuts: list[float], power: int = 1) -> mpmath.mpc:
    """The integral of ``f`` over the ``cuts`` (the last may be ``inf``),
    with ``y = w**power`` against a singularity at ``0``."""
    with working_precision(_PREC):
        def g(w: mpmath.mpf) -> mpmath.mpc:
            return f(w**power, values) * power * w**(power - 1)
        ends = [mpmath.inf if c == float('inf') else mpmath.mpf(c) for c in cuts]
        return mpmath.quad(g, ends)


def _agrees(value: Expr, at: Point, f: Integrand, cuts: list[float], power: int = 1,
            tolerance: int = 10) -> None:
    """The value at the point agrees with the quadrature of ``f``."""
    point = {symbol: _number(c) for symbol, c in at.items()}
    ours = _mp(value.subs(point))
    values = {symbol.name: _mp(c) for symbol, c in point.items()}
    expected = _quadrature(f, values, cuts, power)
    with working_precision(_PREC):
        assert abs(ours - expected) <= mpmath.mpf(10)**-tolerance * max(1, abs(expected)), \
            (value, at, ours, expected)


def _holds(condition: Boolean, at: Point) -> Optional[bool]:
    decided = condition.subs({symbol: _number(c) for symbol, c in at.items()})
    if isinstance(decided, BooleanTrue):
        return True
    if isinstance(decided, BooleanFalse):
        return False
    return None


def _found(f: Expr, y: Symbol, lower: Expr, upper: Expr) -> ConditionalValue:
    found = conditional_integral(f, y, lower, upper)
    assert found is not None, f
    return found


def _branches(result: Expr) -> list[tuple[Expr, Boolean]]:
    assert isinstance(result, Piecewise), result
    pairs: list[tuple[Expr, Boolean]] = []
    for pair in result.args:
        assert isinstance(pair, ExprCondPair)
        pairs.append((pair.expr, pair.cond))
    return pairs


E = mpmath.exp

# ---------------------------------------------------------------------------
# 1. exp(-t*cosh(x)) over (0, oo): continuation from positive t


def test_exp_cosh_with_a_plain_parameter() -> None:
    # was unevaluated after 12 s; besselk(0, t) for every re(t) > 0, by
    # continuation of the value for t > 0
    result = definite_integral(exp(-t*cosh(x)), (x, 0, oo))
    branches = _branches(result)
    assert branches[0] == (besselk(0, t), re(t) > 0)
    assert is_unevaluated(branches[-1][0])

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-values['t']*mpmath.cosh(y))

    value = branches[0][0]
    values: list[Value] = ['2', complex(1, 3), complex(0.5, -1), '1/20']
    for at in values:
        _agrees(value, {t: at}, f, [0, 2, 5, 9, 14])
    # just inside and just outside the half-plane
    assert _holds(branches[0][1], {t: '1/100'}) is True
    assert _holds(branches[0][1], {t: '-1/100'}) is False
    assert _holds(branches[0][1], {t: complex(-0.01, 5)}) is False


def test_continued_integral_needs_the_analytic_value() -> None:
    q = Symbol('q', positive=True)
    tube = _Tube([q], [({q: Integer(1)}, Integer(0))])
    assert analytic_on_tube(besselk(0, q), tube) is True
    assert analytic_on_tube(log(q + 1) + sqrt(q)/(q + 2), tube) is True
    # a logarithm whose cut crosses the tube, a pole inside it
    assert analytic_on_tube(log(q - 1), tube) is False
    assert analytic_on_tube(1/(q - 1), tube) is False
    # the rule itself: the value continued from t > 0, and None when the
    # parameter is not alone in the exponent
    found = continued_integral(exp(-t*cosh(x)), x, Integer(0), oo, None,
                               lambda g, y, c, d, at: conditional_integral(g, y, c, d, at))
    assert found is not None and found.value == besselk(0, t)
    assert continued_integral(exp(-t**2*cosh(x)), x, Integer(0), oo, None,
                              lambda g, y, c, d, at: conditional_integral(g, y, c, d, at)) is None


# ---------------------------------------------------------------------------
# 2. Gaussians (REDUCE's defint tests 89 and 92, 4)


def test_gaussians_with_plain_parameters() -> None:
    def f89(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-(y - values['mu'])**2/(2*values['sigma']**2))

    def f92(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-(y + values['mu'])**2/(2*values['sigma']**2))

    # the condition was Abs(arg(-mu/sigma**2)) < pi/2 or so, false for
    # every negative mu
    for f, lower, upper, integrand, cuts in [
            (exp(-(x - mu)**2/(2*sigma**2)), Integer(0), oo, f89, [0, 10, 40, 100, float('inf')]),
            (exp(-(x + mu)**2/(2*sigma**2)), -oo, Integer(0), f92, [-float('inf'), -100, -40, -10, 0])]:
        result = definite_integral(f, (x, lower, upper))
        branches = _branches(result)
        value, condition = branches[0]
        assert condition == (Re(sigma**-2) > 0)
        assert is_unevaluated(branches[-1][0])
        points: list[Point] = [{mu: '12', sigma: '20/3'}, {mu: '-3', sigma: '-2'},
                               {mu: complex(1, 2), sigma: complex(1, 0.5)}, {mu: '7/5', sigma: complex(2, 1)}]
        for at in points:
            if lower == -oo:
                cuts_ = [-float('inf'), -100, -40, -10, 0]
            else:
                cuts_ = cuts
            _agrees(value, at, integrand, cuts_)
        # sigma = 1 + 0.99*I inside, 1 + 1.01*I outside (sigma**2 crosses
        # the imaginary axis)
        assert _holds(condition, {sigma: complex(1, 0.99), mu: '1'}) is True
        assert _holds(condition, {sigma: complex(1, 1.01), mu: '1'}) is False


def test_gaussian_rule() -> None:
    found = gaussian_integral(x**2*exp(-a*x**2), x, -oo, oo)
    assert found == ConditionalValue(sqrt(pi)/(2*a**Rational(3, 2)), re(a) > 0)

    def g(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return y**2*E(-values['a']*y**2)
    _agrees(found.value, {a: complex(1, 2)}, g, [-float('inf'), -5, 0, 5, float('inf')])
    _agrees(found.value, {a: '3/10'}, g, [-float('inf'), -5, 0, 5, float('inf')])
    # sums of exponents: cos(b*x) as exponentials
    found = gaussian_integral(exp(-a*x**2)*cos(b*x), x, Integer(0), oo)
    assert found is not None and found.condition == (re(a) > 0)

    def h(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-values['a']*y**2)*mpmath.cos(values['b']*y)
    points: list[Point] = [{a: '1', b: '3'}, {a: complex(1, 2), b: complex(1, -1)}, {a: '1/2', b: '-2'}]
    for at in points:
        _agrees(found.value, at, h, [0, 3, 8, float('inf')])
    # a polynomial factor over a half line with a real lower end
    found = gaussian_integral((x + 1)**2*exp(-a*x**2 + b*x), x, Integer(1), oo)
    assert found is not None and found.condition == (re(a) > 0)

    def k(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return (y + 1)**2*E(-values['a']*y**2 + values['b']*y)
    points = [{a: '1', b: '3'}, {a: complex(2, 1), b: complex(-1, 2)}]
    for at in points:
        _agrees(found.value, at, k, [1, 4, 10, float('inf')])
    # no plain parameter: left to the other methods
    r = Symbol('r', positive=True)
    assert gaussian_integral(exp(-r*x**2), x, -oo, oo) is None


def test_reduce_defint_4_unchanged() -> None:
    # sqrt(1 + x**2/p**2) over (0, p): no exponent, not taken by the rules
    found = definite_integral(sqrt(1 + x**2/p**2), (x, 0, p))
    assert not is_unevaluated(found)

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return mpmath.sqrt(1 + y**2/values['p']**2)
    for value, end in [('2', 2.0), ('3/7', 3/7)]:
        _agrees(found, {p: value}, f, [0, end])


# ---------------------------------------------------------------------------
# 3. Laplace transforms with a plain v (Maxima's tests)


def test_laplace_transform_of_cosh() -> None:
    # the condition was Abs(arg(v - 7)) < pi/2
    found = _found(exp(-u*v)*cosh(7*u), u, Integer(0), oo)
    assert found.condition == (re(v) > 7)

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-y*values['v'])*mpmath.cosh(7*y)
    values: list[Value] = ['15/2', '71/10', complex(8, 3), complex(9, -2)]
    for at in values:
        _agrees(found.value, {v: at}, f, [0, 5, 20, 100, 400, float('inf')])
    assert _holds(found.condition, {v: '701/100'}) is True
    assert _holds(found.condition, {v: '699/100'}) is False
    assert _holds(found.condition, {v: '-8'}) is False


def test_laplace_transform_of_logarithms() -> None:
    found = _found(exp(-u*v)*log(u), u, Integer(0), oo)
    assert found.condition == (re(v) > 0)

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-y*values['v'])*mpmath.log(y)
    values: list[Value] = ['1/3', complex(0.5, 4), complex(2, -1)]
    for at in values:
        _agrees(found.value, {v: at}, f, [float(k) for k in range(0, 200)] + [float('inf')])
    assert _holds(found.condition, {v: '1/100'}) is True
    assert _holds(found.condition, {v: '-1/100'}) is False
    # log(a*u) = log(a) + log(u) for u > 0, a plain a
    found = _found(exp(-u*v)*log(a*u), u, Integer(0), oo)
    assert found.condition == (re(v) > 0)

    def g(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-y*values['v'])*mpmath.log(values['a']*y)
    points: list[Point] = [{v: '2', a: '-3'}, {v: complex(0.5, 1), a: complex(2, -1)}, {v: '1', a: complex(-1, -1)}]
    for at2 in points:
        _agrees(found.value, at2, g, [float(k) for k in range(0, 200)] + [float('inf')])
    # the full answer
    result = definite_integral(exp(-u*v)*log(u), (u, 0, oo))
    assert _branches(result)[0][1] == (re(v) > 0)


def test_laplace_transform_of_a_root() -> None:
    # the condition was 1/n > -1, a relation on a complex number
    found = _found(u**(1/n)*exp(-u*v), u, Integer(0), oo)
    assert found.condition == ((re(v) > 0) & (Re(1/n) > -1))

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return y**(1/values['n'])*E(-y*values['v'])
    points: list[Point] = [{v: '2', n: '3'}, {v: complex(1, 2), n: '-3'}, {v: '1', n: complex(2, 1)}, {v: '1', n: '-21/20'}]
    for at in points:
        _agrees(found.value, at, f, [0, 1, 10, 60, float('inf')], power=21)
    # 1/n = -20/21 inside, -20/19 outside
    assert _holds(found.condition, {v: '1', n: '-21/20'}) is True
    assert _holds(found.condition, {v: '1', n: '-19/20'}) is False


def test_laplace_transform_of_an_imaginary_power() -> None:
    # the condition was I*v > -1, which holds for no v
    found = _found(t**(I*v)*exp(-s*t), t, Integer(0), oo)
    assert found.condition == ((re(s) > 0) & (im(v) < 1))

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return y**(1j*values['v'])*E(-values['s']*y)
    points: list[Point] = [{v: '2', s: '3'}, {v: complex(1, 0.9), s: complex(2, 0.5)}, {v: complex(-1, -3), s: '1'}]
    for at in points:
        _agrees(found.value, at, f, [0, 1, 10, 60, float('inf')], power=10)
    assert _holds(found.condition, {v: complex(0, 0.99), s: '1'}) is True
    assert _holds(found.condition, {v: complex(0, 1.01), s: '1'}) is False


def test_laplace_transform_of_an_exponential_of_an_exponential() -> None:
    # was unevaluated after 90 s
    found = exponential_substitution_integral(exp(-a*exp(u))*exp(-u*v), u, Integer(0), oo)
    assert found == ConditionalValue(a**v*uppergamma(-v, a), re(a) > 0)
    found = _found(exp(-a*exp(u))*exp(-u*v), u, Integer(0), oo)
    assert found.condition == (re(a) > 0)

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-values['a']*E(y))*E(-y*values['v'])
    points: list[Point] = [{a: '4', v: '22/5'}, {a: '1', v: '-2'}, {a: complex(1, 2), v: complex(-1, 1)}, {a: '1/10', v: '3'}]
    for at in points:
        _agrees(found.value, at, f, [0, 1, 3, 6, 10])
    assert _holds(found.condition, {a: '1/100', v: '1'}) is True
    assert _holds(found.condition, {a: '-1/100', v: '1'}) is False
    # over the real line, the condition at -oo too
    found_ = exponential_substitution_integral(exp(-a*exp(u))*exp(-u*v), u, -oo, oo)
    assert found_ is not None and found_.condition == ((re(a) > 0) & (re(v) < 0))


def test_sinh_powers_of_maxima_and_holpy() -> None:
    # maxima/specint:200 and holpy/exp_sinh:1, plain parameters
    found = _found(exp(-s*t)*sinh(a*t)**2, t, Integer(0), oo)
    assert found.condition == ((re(s) > -2*re(a)) & (re(s) > 2*re(a)))

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-values['s']*y)*mpmath.sinh(values['a']*y)**2
    points: list[Point] = [{s: '5', a: '2'}, {s: '5', a: '-2'}, {s: complex(3, 1), a: complex(1, -1)}]
    for at in points:
        _agrees(found.value, at, f, [0, 5, 20, 80, float('inf')])
    assert _holds(found.condition, {s: '401/100', a: '2'}) is True
    assert _holds(found.condition, {s: '399/100', a: '2'}) is False
    assert _holds(found.condition, {s: '4', a: '-201/100'}) is False
    found = _found(exp(-p*t)*sinh(t)**3, t, Integer(0), oo)
    assert found.condition == (re(p) > 3)

    def g(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-values['p']*y)*mpmath.sinh(y)**3
    values: list[Value] = ['4', complex(3.5, 5), '31/10']
    for at_ in values:
        _agrees(found.value, {p: at_}, g, [0, 5, 20, 80, 300, float('inf')])
    assert _holds(found.condition, {p: '301/100'}) is True
    assert _holds(found.condition, {p: '299/100'}) is False


def test_cancellation_at_zero_and_oscillations() -> None:
    # Frullani: the terms 1/x cancel at 0
    found = _found((exp(-a*x) - exp(-b*x))/x, x, Integer(0), oo)
    assert found.condition == ((re(a) > 0) & (re(b) > 0))

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return (E(-values['a']*y) - E(-values['b']*y))/y
    points: list[Point] = [{a: '1', b: '3'}, {a: complex(1, 2), b: complex(0.5, -3)}]
    for at in points:
        _agrees(found.value, at, f, [0, 1, 10, 60, 200, float('inf')])
    # cos(b*x): the half-planes of both exponentials
    found = _found(exp(-s*x)*cos(b*x), x, Integer(0), oo)
    assert found.condition == ((re(s) > im(b)) & (re(s) > -im(b)))

    def g(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-values['s']*y)*mpmath.cos(values['b']*y)
    points = [{s: '1', b: '3'}, {s: complex(2, 1), b: complex(1, 1.5)}]
    for at in points:
        _agrees(found.value, at, g, [0, 2, 10, 40, 100, float('inf')])
    assert _holds(found.condition, {s: '1', b: complex(0, 0.99)}) is True
    assert _holds(found.condition, {s: '1', b: complex(0, 1.01)}) is False
    # sin(x)/x: the class of x**-1 starts at x**0
    found_ = exponential_polynomial_integral(exp(-x*v)*sin(x)/x, x, Integer(0), oo)
    assert found_ is not None and found_.condition == (re(v) > 0)

    def h(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return E(-y*values['v'])*mpmath.sin(y)/y
    values: list[Value] = ['1', complex(1, 3), '1/2']
    for at_ in values:
        _agrees(found_.value, {v: at_}, h, [0, 2, 10, 40, 100, 300, float('inf')])


def test_tails_and_shifts() -> None:
    # over (c, oo) with c > 0: incomplete gamma functions
    found = exponential_polynomial_integral(x**n*exp(-s*x), x, Integer(2), oo)
    assert found is not None and found.condition == (re(s) > 0)

    def f(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return y**values['n']*E(-values['s']*y)
    points: list[Point] = [{n: '3/2', s: '1'}, {n: complex(-2, 1), s: complex(1, 2)}, {n: '-7', s: '1/3'}]
    for at in points:
        _agrees(found.value, at, f, [2, 5, 20, 80, 300, float('inf')])
    # a polynomial over (1, oo)
    found = exponential_polynomial_integral((x + 1)*exp(-s*x), x, Integer(1), oo)
    assert found is not None and found.condition == (re(s) > 0)

    def g(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return (y + 1)*E(-values['s']*y)
    values: list[Value] = ['1', complex(1, 3)]
    for at_ in values:
        _agrees(found.value, {s: at_}, g, [1, 5, 20, 80, float('inf')])


def test_conditions_written_in_real_and_imaginary_parts() -> None:
    # a redundant inequality is dropped, the leading parameter alone on the left
    assert positive_real_parts([s - 2*a, s + 2*a, s]) == ((re(s) > -2*re(a)) & (re(s) > 2*re(a)))
    assert positive_real_parts([1 + I*v]) == (im(v) < 1)
    assert plain_parameters(a*x + b, x, b > 0) == [a]
    # real parameters are left to the other methods
    r = Symbol('r', positive=True)
    assert exponential_polynomial_integral(exp(-r*x), x, Integer(0), oo) is None
    assert definite_integral(exp(-r*x), (x, 0, oo)) == 1/r


# ---------------------------------------------------------------------------
# 4. Ends not known to be real: the integral along the segment


def _along(f: Integrand, a: Value, b: Value) -> Integrand:
    """The integrand of the segment from ``a`` to ``b`` over ``(0, 1)``."""
    start, end = _mp(_number(a)), _mp(_number(b))

    def g(y: mpmath.mpc, values: dict[str, mpmath.mpc]) -> mpmath.mpc:
        return f(start + y*(end - start), values)*(end - start)
    return g


def test_logarithm_at_a_plain_end() -> None:
    # was Piecewise((-oo, Eq(b, 0)), (log(Abs(b)), True)): log(Abs(b)) is
    # wrong for every non-real b, and for a negative b the segment passes
    # through the pole 0, where the integral diverges
    result = definite_integral(1/x, (x, 1, b))
    branches = _branches(result)
    assert branches[0][0] == log(b)
    assert is_unevaluated(branches[-1][0]) and len(branches) == 2
    condition = branches[0][1]
    for at in [complex(2, 3), complex(-1, 0.5), complex(-1, -0.5), complex(0, 2), complex(0.5, 0)]:
        assert _holds(condition, {b: at}) is True
        _agrees(branches[0][0], {b: at}, _along(lambda y, values: 1/y, '1', at), [0, 0.5, 1])
    for at_ in ['-2', '0', '-1/100']:
        assert _holds(condition, {b: at_}) is False
    # the other end, and the pole on the other side
    found = _found(1/x, x, b, Integer(2))
    assert found.value == log(2/b)
    found = _found(1/x, x, Integer(-1), b)
    assert found.value == log(-b) and _holds(found.condition, {b: '1/2'}) is False


def test_other_integrands_at_a_plain_end() -> None:
    # log(x)/x was log(b)**2/2 for every b (with oo at b = 0)
    found = _found(log(x)/x, x, Integer(1), b)
    assert found.value == log(b)**2/2
    assert _holds(found.condition, {b: '-2'}) is False
    for at in [complex(2, 3), complex(-1, -0.5), complex(0.3, 2)]:
        assert _holds(found.condition, {b: at}) is True
        _agrees(found.value, {b: at}, _along(lambda y, values: mpmath.log(y)/y, '1', at), [0, 0.5, 1])
    # 1/(x**2 + 1) was atan(b) for every b, the segment passing through
    # the pole I for b = 2*I
    found = _found(1/(x**2 + 1), x, Integer(0), b)
    assert _holds(found.condition, {b: complex(0, 2)}) is False
    assert _holds(found.condition, {b: complex(0, -1)}) is False
    for at in [complex(0.3, 2), complex(-2, 0), complex(2, 3), complex(0, 0.5)]:
        assert _holds(found.condition, {b: at}) is True
        _agrees(found.value, {b: at}, _along(lambda y, values: 1/(y**2 + 1), '0', at), [0, 0.5, 1])
    # x/(x**2 + 1): the pole and the cut of log(x**2 + 1)
    found = _found(x/(x**2 + 1), x, Integer(0), b)
    assert _holds(found.condition, {b: complex(0, 2)}) is False
    for at in [complex(0.3, 2), complex(-2, 0), complex(-1, -0.5)]:
        _agrees(found.value, {b: at}, _along(lambda y, values: y/(y**2 + 1), '0', at), [0, 0.5, 1])
    # an entire integrand keeps its value for every b
    assert definite_integral(x**2, (x, 0, b)) == b**3/3


def test_segment_rules() -> None:
    assert singular_points(log(x)/(x**2 + 1) + sqrt(x - 2), x) == [2, -I, I, 0]
    assert singular_points(sin(x)/x, x) == [0]
    assert not_on_segment(Integer(0), Integer(1), b, [b]) == ((re(b) > 0) | Ne(im(b), 0))
    assert segment_rational_integral(1/x, x, Integer(1), b) == \
        ConditionalValue(log(b), (re(b) > 0) | Ne(im(b), 0))
    # real ends are left to the other methods
    r = Symbol('r', real=True)
    assert segment_rational_integral(1/x, x, Integer(1), r) is None
    # a form of the real line in the parameter of an end is refused
    assert checked_on_segment(ConditionalValue(log(Abs(b))), 1/x, x, Integer(1), b) is None
    # the cases of real ends are kept as they are
    q = Symbol('q')
    result = definite_integral(1/x, (x, p, q))
    assert _branches(result)[0] == (log(q) - log(p), ((p > 0) & (q > 0)) | ((p < 0) & (q < 0)))
    # Bessel functions of integer order are entire
    assert singular_points(besselk(0, x) + exp(x), x) == [0]
    assert end_parameters(x, Integer(1), b + r) == [b]
