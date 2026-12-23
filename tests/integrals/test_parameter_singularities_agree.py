"""The Rust port of the logarithms over poles in real dilogarithms
(``integrals/dilogarithms.py``), of the square roots of quadratics
(``integrals/quadraticradicals.py``), of the denominators with an
exponential and of the integrands which vanish at one value of a
parameter (``integrals/definite.py``) against the Python, on the calls of
``sympy_extras/integrals/tests/test_parameter_singularities.py``. The
cases of the definite integrals are compared with mpmath's quadrature
too. The numbers of the dummies are not compared."""
from __future__ import annotations

import re
from typing import Callable, Mapping, Optional, Sequence

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, S, Symbol, Tuple, oo, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, and_, or_
from sympy_extras.core.numbers import E, nan, zoo
from sympy_extras.functions import Piecewise, exp, log
from sympy_extras.integrals.definite import (_in_the_exponential, _tightest, _vanishing_values,
                                             definite_integral)
from sympy_extras.integrals.dilogarithms import logarithm_over_poles
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.marichev import _collected_radicals, _with_factored_arguments, takes_time, tidy
from sympy_extras.integrals.parameterline import exponential_end, parameter_line, pole_pair_polynomials
from sympy_extras.integrals.parameterspace import parameter_space
from sympy_extras.integrals.logarithmic import rational_antiderivative
from sympy_extras.integrals.quadraticradicals import quadratic_radical_integral
from sympy_extras.settings import settings
from ..conftest import load

rc = load("sympy_extras_rs.core")

t = Symbol('t')
u = Symbol('u', positive=True)
a = Symbol('a', real=True)
b = Symbol('b', real=True)
s = Symbol('s', positive=True)
NONE = Symbol('NONE')

Values = Mapping[Symbol, Expr]


def _norm(r: object) -> str:
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(r))


def _rust(op: str, args: Sequence[Basic]) -> Basic:
    found = rc.logic_call(op, list(args))
    assert isinstance(found, Basic)
    return found


def _python(found: Optional[Basic]) -> str:
    return _norm(NONE if found is None else found)


def _sample(values: Optional[Values]) -> Basic:
    return NONE if values is None else Tuple(*[Tuple(p, v) for p, v in values.items()])


# -- the values between the ends

LOGARITHMS: list[tuple[Expr, Expr, Expr, Optional[Values]]] = [
    (log(t) / (t**2 + s**2), Integer(0), oo, None),
    (log(t + s) / (t + s + 1), Integer(0), Integer(1), None),
    (log(t - 2) / t, Integer(0), Integer(1), None),
    (log(t**2 + 2) / (t + 1), Integer(0), Integer(1), None),
    (log(t**2 + 2) / (t + 1), Integer(0), oo, None),
    (log(t + 2) / (t - 1), Integer(0), Integer(2), None),
    (log(t**2 + 2) / (t + 1)**2, Integer(0), oo, None),
    (log(t) / (t**2 - 1), Integer(0), oo, None),
    (log(3 - 2 * t) / (t**2 + t + 1)**2, Integer(0), Integer(3), None),
    (log((t + 1) / (t**2 + 4)) * t / (t**2 + 1)**2, Integer(0), Integer(3), None),
    (t**2 * log(t**2 + t + 5), Integer(-1), Integer(1), None),
    (log(t**3 + 2) / (t + 1), Integer(0), Integer(1), None),
    (log(t**2 + a) / (t + 2), Integer(0), Integer(1), {a: Integer(5)}),
    (log(t**2 + a) / (t + 2), Integer(0), Integer(1), {a: Rational(-1, 4)}),
    (log(t**2 + a) / (t + 2), Integer(0), Integer(1), {a: Integer(-3)}),
    (log(t**2 + a) / (t**2 + b), Integer(0), Integer(2), {a: Integer(2), b: Integer(3)}),
    (log(t**2 + a) / (t**2 + b), Integer(0), Integer(2), {a: Rational(1, 3), b: Integer(5)}),
    (log(t**2 + a) / (t**2 + b), Integer(0), oo, {a: Integer(4), b: Rational(1, 7)}),
    (log(t**2 + a) / (t**2 + b), -oo, Integer(1), {a: Integer(4), b: Rational(1, 7)}),
]


@pytest.mark.parametrize('case', range(len(LOGARITHMS)))
def test_logarithm_over_poles(case: int) -> None:
    f, lower, upper, values = LOGARITHMS[case]
    found = _rust('logarithmic', [Symbol('over_poles'), f, t, lower, upper, _sample(values)])
    assert _norm(found) == _python(logarithm_over_poles(f, t, lower, upper, values))


_ROOT = t * sqrt((a + t) * (t + 1)) / (b + t)
_PAIR = (2 * t - 3) / ((t**2 - a * t + 1) * sqrt(t**2 + b * t + 2))

RADICALS: list[tuple[Expr, Expr, Expr, Optional[Values]]] = [
    (1 / (t * sqrt(t**2 + 1)), Integer(1), oo, None),
    (1 / (t * sqrt(t**2 + 1)), Integer(0), oo, None),
    (1 / ((t + 2) * sqrt(a - t**2)), Integer(0), Integer(1), {a: Integer(2)}),
    (_ROOT, Integer(1), Integer(2), {a: Integer(3), b: Integer(2)}),
    (_ROOT, Integer(1), Integer(2), {a: Rational(-3, 2), b: Integer(2)}),
    (_ROOT, Integer(1), Integer(2), {a: Integer(-5), b: Rational(-1, 2)}),
    (_ROOT, Integer(1), Integer(2), {a: Rational(1, 2), b: Integer(-4)}),
    (_ROOT, Integer(1), Integer(2), {a: Integer(3), b: Rational(-3, 2)}),
    (_PAIR, Integer(0), Integer(2), {a: Integer(1), b: Integer(1)}),
    (_PAIR, Integer(0), Integer(2), {a: Integer(-1), b: Integer(1)}),
    (_PAIR, Integer(0), Integer(2), {a: Rational(1, 2), b: Integer(-2)}),
    (_PAIR, Integer(0), Integer(2), {a: Integer(0), b: Integer(0)}),
    ((t + 2) / ((t**2 + 1) * sqrt(3 * t**2 + t + 5)), Integer(0), oo, None),
    ((t - 1) / ((t**2 + t + 1) * sqrt(t + 4)), Integer(0), oo, None),
    (t * sqrt((t + 1)**2) / (b + t), Integer(1), Integer(2), {b: Integer(3)}),
    (1 / ((t + 3)**3 * sqrt(t**2 + t + 1)), Integer(0), Integer(1), None),
    (1 / (t**2 + t + 1)**Rational(5, 2), Integer(0), oo, None),
    (t**3 * sqrt(4 - t), Integer(0), Integer(6), None),
    (1 / ((t - 1)**2 * sqrt(1 - t**2)), Integer(-1), Integer(0), None),
    (t**Rational(1, 3) * sqrt(t + 1), Integer(0), Integer(1), None),
    (1 / ((t**2 + 1)**2 * sqrt(t + 1)), Integer(0), Integer(1), None),
]


@pytest.mark.parametrize('case', range(len(RADICALS)))
def test_quadratic_radical_integral(case: int) -> None:
    f, lower, upper, values = RADICALS[case]
    found = _rust('logarithmic', [Symbol('quadratic_radical'), f, t, lower, upper, _sample(values)])
    assert _norm(found) == _python(quadratic_radical_integral(f, t, lower, upper, values))


def test_binomials_with_a_sample_have_real_logarithms() -> None:
    for f, value in ((1 / (t**3 - a), Integer(2)), (1 / (t**3 - a), Integer(-2)), (t / (t**4 + a), Integer(3)),
                     ((t + 1) / (t**4 + a), Integer(-3)), (1 / (t**5 - a), Integer(1))):
        found = _rust('logarithmic', [Symbol('rational'), f, t, S.true, _sample({a: value})])
        expected = rational_antiderivative(f, t, sample={a: value})
        assert _norm(found) == _python(expected), (f, value)
        assert not found.has(I)


# -- the walls of the parameters

def test_pole_pair_polynomials_and_exponential_ends() -> None:
    for f in (1 / ((t**2 - a * t + 1) * sqrt(t**2 + b)), 1 / ((t**2 + a) * sqrt(t + b)),
              1 / ((t**2 + a) * sqrt(t**2 + b)), 1 / (t**2 + a), _PAIR, _ROOT, 1 / ((t**4 + a) * sqrt(t + b))):
        found = _rust('parameterspace', [Symbol('pole_pairs'), f, t, Tuple(a, b)])
        expected = [Tuple(imaginary, real) for imaginary, real in pole_pair_polynomials(f, t, [a, b])]
        assert {str(pair) for pair in found.args} == {str(pair) for pair in expected}, f
    for end in (exp(Integer(2)), E, Integer(2), exp(Rational(-1, 2)), exp(sqrt(2)), Integer(0), oo):
        found = _rust('parameterspace', [Symbol('exponential_end'), end])
        assert (found == S.true) is exponential_end(end), end


def test_line_with_ends_at_exponentials() -> None:
    for f, lower, upper in ((1 / (t * (a + t)), Integer(1), E), (1 / (t * (a + t)), exp(Integer(-1)), exp(Integer(2))),
                            (1 / (t**2 - a * t + 1), Integer(0), E), (1 / (t**3 - a), Integer(0), E),
                            (1 / ((t**2 - a * t + 1) * sqrt(t**2 + 3)), Integer(0), Integer(1))):
        found = _rust('parameterspace', [Symbol('cuts'), f, t, lower, upper, a])
        line = parameter_line(f, t, lower, upper, a, [])
        assert str(found) == ('NONE' if line is None else str(Tuple(*line.cuts))), f


def test_space_of_the_parameters() -> None:
    for f, lower, upper in ((_ROOT, Integer(1), Integer(2)), (1 / ((t**2 - a * t + 1) * sqrt(t**2 + b)), Integer(0), Integer(1)),
                            (1 / ((t**2 + a) * sqrt(t + b)), Integer(1), oo), (1 / (t**2 + a * t + b), Integer(0), Integer(1))):
        found = _rust('parameterspace', [Symbol('space'), f, t, lower, upper, Tuple(a, b), Tuple()])
        space = parameter_space(f, t, lower, upper, [a, b], [])
        assert space is not None
        factors, regions = found.args
        assert str(factors) == str(Tuple(*space.factors)), f
        expected = [Tuple(Tuple(*[Integer(sign) for sign in region.signs]),
                          Tuple(*[Tuple(*[sample[p] for p in space.parameters]) for sample in region.samples]),
                          Integer(region.cells)) for region in space.regions]
        assert [str(region) for region in regions.args] == [str(region) for region in expected], f
    # (a numerator which vanishes outside of the range cuts nothing)
    found = _rust('parameterspace', [Symbol('space'), _ROOT, t, Integer(1), Integer(2), Tuple(a, b), Tuple()])
    assert a not in found.args[0].args and b not in found.args[0].args


# -- the helpers of the denominators with an exponential

def test_in_the_exponential() -> None:
    for f, lower, upper in ((1 / (a + exp(t)), Integer(0), Integer(1)), (t / (1 + exp(2 * t)), Integer(0), oo),
                            (t**2 * exp(t / 2) / (a + exp(-t / 3))**2, -oo, Integer(2)), (exp(a * t) / (1 + exp(t)), Integer(0), oo),
                            (exp(t), Integer(0), Integer(1)), (1 / (t + exp(t)), Integer(0), Integer(1))):
        found = _rust('definite', [Symbol('helper'), Symbol('exponential'), f, t, lower, upper, u])
        mapped = _in_the_exponential(f, t, lower, upper)
        if mapped is None:
            assert found == NONE, f
            continue
        g, v, low, high = mapped
        assert _norm(found) == _norm(Tuple(g.xreplace({v: u}), low, high)), f


def test_tightest_condition() -> None:
    conditions: list[Boolean] = [
        and_(a > -1, a > -E), and_(-a > 0, or_(a > 0, a < -exp(Integer(2)))), and_(a > -1, b > 2, b > 3, a < 5),
        or_(a > 1, and_(a > -E, a < 0)), and_(a > b, b > 0, b > 1), a > 1, or_(a <= -3, and_(a >= 1, a <= 1)),
        and_(a**2 > 1, a > 0), and_(a > 2, a < E), or_(a < 2, a > 1), and_(2 * a + 1 >= 0, 3 - a > 0),
    ]
    for condition in conditions:
        found = _rust('definite', [Symbol('helper'), Symbol('tightest'), condition])
        assert str(found) == str(_tightest(condition)), condition


def test_vanishing_values() -> None:
    for f in (b / ((t**2 - a**2) * (t**2 - b)), a / (t - a), a * t, (a - 1) / ((t - a) * (t - b)),
              (2 * a - 1) * exp(-a * t), sqrt(a) / (t + a), a * b / (t**2 + a * b), b / (t**2 + b)**2, (a**2 - 1) / (t + a)):
        found = _rust('definite', [Symbol('helper'), Symbol('vanishing'), f, t])
        assert [str(pair) for pair in found.args] == [str(Tuple(p, v)) for p, v in _vanishing_values(f, t)], f


def test_values_in_radicals_are_not_simplified() -> None:
    value = quadratic_radical_integral(_ROOT, t, Integer(1), Integer(2), {a: Integer(3), b: Integer(2)})
    assert value is not None
    for e in (value, log(a) + 1, sqrt(a) * log(a + 1), as_expr(value + exp(a)), as_expr(value + a**Rational(1, 3))):
        assert (_rust('marichev', [Symbol('collected_radicals'), e]) == S.true) is _collected_radicals(e)
        assert (_rust('marichev', [Symbol('takes_time'), e]) == S.true) is takes_time(e)
        assert str(_rust('marichev', [Symbol('factored_arguments'), e])) == str(_with_factored_arguments(e))
    assert str(_rust('marichev', [Symbol('tidy'), value, Tuple(), S.true])) == str(tidy(value))


# -- the definite integrals, with the quadrature

Kernel = Callable[[mpmath.mpf, mpmath.mpf, mpmath.mpf], mpmath.mpc]

_c = mpmath.mpc
_r = Rational
#: the integrand, the range, its kernel in t, a and b, the values of a and b, those at which it diverges
DEFINITE: list[tuple[Expr, Expr, Expr, Kernel, list[tuple[Expr, Expr]], list[tuple[Expr, Expr]]]] = [
    (log(a + t**2) / (t + 2), Integer(0), Integer(1), lambda x, p, q: mpmath.log(_c(x**2 + p)) / (x + 2),
     [(Integer(p), Integer(0)) for p in (-3, -1, 0, 1, 5)] + [(_r(-1, 4), Integer(0)), (_r(1, 9), Integer(0))], []),
    (1 / ((2 * a + t) * sqrt(b - t**2)), Integer(0), Integer(1), lambda x, p, q: 1 / ((2 * p + x) * mpmath.sqrt(_c(q - x**2))),
     [(Integer(1), Integer(2)), (Integer(1), _r(1, 4)), (Integer(-2), Integer(3)), (Integer(-2), _r(1, 2)),
      (Integer(2), Integer(-3)), (_r(-3, 4), Integer(7))], [(_r(-1, 4), Integer(2))]),
    (1 / (a + exp(t)), Integer(0), Integer(1), lambda x, p, q: 1 / (p + mpmath.exp(x)),
     [(p, Integer(0)) for p in (Integer(-5), Integer(-3), _r(-1, 2), Integer(0), Integer(2))],
     [(p, Integer(0)) for p in (Integer(-1), Integer(-2), _r(-5, 2))]),
    (exp(a * t) / (b + exp(t)), Integer(1), oo, lambda x, p, q: mpmath.exp(p * x) / (q + mpmath.exp(x)),
     [(_r(1, 2), Integer(2)), (Integer(-3), Integer(-1)), (Integer(0), Integer(5)), (_r(-1, 2), Integer(0))],
     [(Integer(2), Integer(1)), (Integer(1), Integer(1)), (Integer(0), Integer(-5))]),
    (exp(a * t) / (1 + exp(t)), Integer(0), Integer(1), lambda x, p, q: mpmath.exp(p * x) / (1 + mpmath.exp(x)),
     [(p, Integer(0)) for p in (Integer(-2), Integer(0), _r(1, 2), Integer(1), Integer(3))], []),
    (b / ((t**2 - a**2) * (t**2 - b)), Integer(0), oo, lambda x, p, q: mpmath.mpc(0), [(Integer(2), Integer(0))], []),
    (a / (t - a), Integer(-1), Integer(1), lambda x, p, q: p / (x - p), [(Integer(0), Integer(0)), (Integer(3), Integer(0))],
     [(_r(1, 2), Integer(0))]),
    ((a - 1) / ((t - a) * (t - b)), Integer(0), Integer(1), lambda x, p, q: (p - 1) / ((x - p) * (x - q)),
     [(Integer(2), Integer(-1))], [(Integer(2), Integer(0)), (Integer(-3), Integer(0)), (_r(1, 2), Integer(0))]),
    (_ROOT, Integer(1), Integer(2), lambda x, p, q: x * mpmath.sqrt(_c((p + x) * (x + 1))) / (q + x),
     [(Integer(2), Integer(2)), (_r(-3, 2), _r(-5, 2)), (Integer(-3), Integer(-3)), (Integer(1), Integer(1)),
      (Integer(-1), Integer(1)), (Integer(-2), Integer(-2)), (Integer(-2), _r(1, 2)), (Integer(3), Integer(1)),
      (Integer(2), Integer(5)), (_r(1, 2), Integer(-4)), (Integer(1), _r(1, 2))], [(Integer(2), _r(-3, 2))]),
    (t / ((t**2 - a) * sqrt(t**2 + b)), Integer(1), Integer(2), lambda x, p, q: x / ((x**2 - p) * mpmath.sqrt(_c(x**2 + q))),
     [(Integer(-1), Integer(2)), (Integer(-6), Integer(1)), (Integer(-1), _r(1, 2)), (Integer(-2), Integer(2)),
      (Integer(0), Integer(2)), (_r(1, 2), Integer(1)), (Integer(6), Integer(-1)), (Integer(-1), Integer(-2)),
      (Integer(-3), Integer(-5)), (Integer(5), Integer(0)), (Integer(0), Integer(0))], [(Integer(2), Integer(1))]),
    (1 / ((t**2 - a * t + 1) * sqrt(t**2 + b)), Integer(0), Integer(1),
     lambda x, p, q: 1 / ((x**2 - p * x + 1) * mpmath.sqrt(_c(x**2 + q))),
     [(Integer(0), _r(1, 4)), (Integer(0), Integer(1)), (Integer(0), Integer(3)), (Integer(1), _r(1, 2)),
      (Integer(-1), _r(1, 2)), (Integer(1), Integer(3)), (Integer(-3), Integer(2)), (Integer(1), _r(-1, 2))], []),
    (1 / ((t**2 + a) * sqrt(t + b)), Integer(1), oo, lambda x, p, q: 1 / ((x**2 + p) * mpmath.sqrt(_c(x + q))),
     [(_r(-1, 2), Integer(2)), (_r(-1, 2), _r(-3, 4)), (_r(-1, 2), _r(1, 4)), (Integer(2), Integer(1)),
      (Integer(2), Integer(0)), (Integer(0), Integer(1)), (Integer(3), Integer(-2))], []),
    (exp(-a * t) / (a + exp(t)), Integer(1), Integer(2), lambda x, p, q: mpmath.exp(-p * x) / (p + mpmath.exp(x)),
     [(p, Integer(0)) for p in (Integer(-9), _r(-15, 2), _r(-27, 10), Integer(-2), _r(-3, 2), Integer(-1), _r(-1, 2),
                                Integer(0), Integer(2))], [(Integer(-5), Integer(0))]),
    (exp(a * t) / (b + exp(t))**3, Integer(1), Integer(2), lambda x, p, q: mpmath.exp(p * x) / (q + mpmath.exp(x))**3,
     [(Integer(3), Integer(-2)), (Integer(4), Integer(-1)), (_r(7, 2), Integer(-2)), (Integer(-2), Integer(-9)),
      (Integer(0), Integer(-9)), (Integer(1), Integer(-9)), (Integer(3), Integer(0)), (Integer(5), Integer(0)),
      (Integer(5), Integer(1))], [(Integer(3), Integer(-5))]),
    (1 / (t**3 - a), Integer(1), Integer(2), lambda x, p, q: 1 / (x**3 - p),
     [(p, Integer(0)) for p in (_r(1, 2), Integer(9), Integer(-2), Integer(0))], [(Integer(3), Integer(0))]),
    (1 / (t**4 + a), Integer(1), Integer(2), lambda x, p, q: 1 / (x**4 + p),
     [(p, Integer(0)) for p in (_r(1, 2), Integer(3), Integer(-20), Integer(0))], [(Integer(-3), Integer(0))]),
    (1 / (t**2 + a * t + b), Integer(0), Integer(1), lambda x, p, q: 1 / (x**2 + p * x + q),
     [(Integer(-3), Integer(-1)), (Integer(1), Integer(-3)), (Integer(-4), _r(7, 2)), (Integer(3), Integer(1)),
      (Integer(1), Integer(1)), (Integer(2), Integer(1))], [(Integer(0), _r(-1, 4))]),
]


def _number(value: Expr, values: Values) -> Optional[complex]:
    at = value.subs(dict(values))
    assert not isinstance(at, Piecewise), (value, values)
    if at.has(Integral, oo, -oo, nan, zoo):
        return None
    number = numeric_value(at, 60)
    assert number is not None, (value, values)
    return complex(number)


def _float(e: Expr) -> mpmath.mpf:
    assert isinstance(e, Rational)
    return mpmath.mpf(e.p) / e.q


def _nodes(f: Expr, lower: Expr, upper: Expr, values: Values) -> list[mpmath.mpf]:
    """The ends and the real zeros of the radicand or of the argument of the logarithm in the range."""
    at = f.subs(dict(values))
    low, high = _float(lower), mpmath.inf if upper == oo else _float(upper)
    inside: set[mpmath.mpf] = set()
    for q in (-_float(values[a]), -_float(values[b]), _float(values[b])):
        for r in (q, mpmath.sqrt(abs(q))):
            if low < r < high and at.free_symbols <= {t}:
                inside.add(r)
    if upper == oo:
        inside.add(mpmath.mpf(20))
    return [low, *sorted(inside), high]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integral_with_the_quadrature(case: int) -> None:
    f, lower, upper, kernel, inside, outside = DEFINITE[case]
    found = _rust('definite', [Symbol('integral'), f, t, lower, upper, Tuple(), Tuple()])
    assert isinstance(found, Expr)
    for p, q in inside:
        values: Values = {a: p, b: q}
        number = _number(found, values)
        assert number is not None, (found, values)
        expected = complex(mpmath.quad(lambda x: kernel(x, _float(p), _float(q)), _nodes(f, lower, upper, values)))
        assert abs(number - expected) < 1e-7 * (1 + abs(expected)), (found, values, number, expected)
    for p, q in outside:
        assert _number(found, {a: p, b: q}) is None, (found, p, q)


#: 1/((t**2 - a*t + 1)*sqrt(t**2 + b)): the value on the wall a**2 + 2*b - 2 = 0 is simplified as far as the time
#: goes, which is not the same on the two sides, and so is the order of the cases on the walls of
#: t*sqrt((a + t)*(t + 1))/(b + t), whose values are the same; the quadrature above checks both
AS_FAR_AS_THE_TIME_GOES: frozenset[int] = frozenset({8, 10})


@pytest.mark.parametrize('case', [case for case in range(len(DEFINITE)) if case not in AS_FAR_AS_THE_TIME_GOES])
def test_definite_integral(case: int, monkeypatch: pytest.MonkeyPatch) -> None:
    f, lower, upper = DEFINITE[case][:3]
    found = _rust('definite', [Symbol('integral'), f, t, lower, upper, Tuple(), Tuple()])
    # (the Python is slower: its time is not to run out before the last walls)
    monkeypatch.setattr(settings, 'time_scale', 10.0)
    assert _norm(found) == _norm(definite_integral(f, (t, lower, upper)))
