"""The fixes of SymPy's open "Wrong Result" issues in the Rust port, against
the Python on the inputs of its regression tests
(``core/tests/test_sympy_wrong_result_a.py``, ``core/tests/test_limits.py``,
``integrals/tests/test_sympy_wrong_result_b.py``,
``simplify/tests/test_hyperexpand.py``)."""
from __future__ import annotations

import re
from typing import Any, Callable, Optional, Sequence

import mpmath
import pytest

from sympy_extras.core import (Eq, Expr, Float, Function, I, Integer, Ne, Q, Rational, Symbol, Tuple, ask, expand, oo,
                               order, pi, sqrt, srepr)
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.exprtools import factor_nc
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.limits import limit
from sympy_extras.core.power import Pow
from sympy_extras.functions import (DiracDelta, airyai, airybi, cos, erf, exp, exp_polar, factorial, log, meijerg,
                                    sin)
from sympy_extras.functions.combinatorial.factorials import subfactorial
from sympy_extras.functions.combinatorial.numbers import bell, bernoulli, euler, lucas
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.bessel import airyais, airybis
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral, is_antiderivative
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.meijerint import meijerint_indefinite
from sympy_extras.simplify.hyperexpand import hyperexpand

from .conftest import load
from .core.test_bridge_agree import close

rc = load("sympy_extras_rs.core")
x, y, k, v, m = (Symbol(name) for name in 'x y k v m'.split())
x0 = Symbol('x0')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)
g = Function('g')
NONE = Symbol('NONE')


def _text(f: Callable[[], Any]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    if found is None or found == NONE:
        return 'None'
    if isinstance(found, tuple):
        found = Tuple(*found)
    return re.sub(r'\b_?([a-zA-Z]+)(_indefinite)?_?\d+\b', r'\1', str(found))


def _agree(rust: Callable[[], Any], python: Callable[[], Any]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _op(call: str, name: str, *args: Basic) -> Any:
    return rc.logic_call(call, [Symbol(name), *args])


# ---------------------------------------------------------------------------
# the core

def test_inconsistent_facts_of_other_subjects_raise() -> None:
    for facts in [Q.positive(x) & Q.positive(y) & Q.zero(y), Q.positive(x) & Q.positive(y) & ~Q.positive(y),
                  Q.positive(x) & Q.positive(y), (Q.positive(x) & Q.zero(y) & Q.positive(y)) | Q.negative(x)]:
        for proposition in (Q.positive(x), Q.nonzero(x)):
            def rust() -> Optional[bool]:
                found = rc.logic_call('ask', [proposition, facts])
                return None if found == Tuple() else bool(found)
            _agree(rust, lambda: ask(proposition, facts))
    with pytest.raises(ValueError):
        rc.logic_call('ask', [Q.positive(x), Q.positive(x) & Q.positive(y) & Q.zero(y)])


def test_infinite_symbol_minus_itself_is_nan() -> None:
    xi, p = Symbol('x', infinite=True), Symbol('p', extended_positive=True, finite=False)
    cases: list[tuple[list[Expr], str]] = [
        ([xi, -xi], 'nan'), ([2*xi, -xi], 'nan'), ([p, Integer(1), -p], 'nan'), ([x, -x], '0'), ([xi, xi], '2*x'),
        ([x*xi, -x*xi], '0')]
    for terms, expected in cases:
        assert str(rc.add(*terms)) == expected, terms


def test_facts_of_powers_with_an_infinite_exponent() -> None:
    bases: list[Expr] = [Symbol('a', positive=True), Symbol('n', extended_nonnegative=True), Integer(1), Integer(2),
                         Rational(1, 2), pi, Symbol('i', infinite=True, extended_positive=True), Symbol('z', zero=True)]
    exponents: list[Expr] = [Symbol('b', extended_real=True), Symbol('r', real=True), y,
                             Symbol('w', extended_nonnegative=True), Symbol('u', infinite=True, extended_real=True)]
    for base in bases:
        for e in exponents:
            node = Pow(base, e)
            assert rc.facts(rc.roundtrip(node)) == dict(facts_of(node)), node


def test_polynomials_in_a_generator() -> None:
    f = Function('f')
    cases: list[tuple[Expr, Expr]] = [
        (exp(f(x)), f(x)), (exp(f(x)), x + 1), (1 + f(x), f(x)), (f(x)**2 + y, f(x)), ((x + 1)**3, x + 1),
        (x**2 + y, x), (sin(y), x), (x + f(x), f(x)), (1/f(x), f(x)), (sqrt(f(x)), f(x)), (2**f(x), f(x))]
    for e, generator in cases:
        for name in ('is_polynomial', 'is_rational_function', 'is_algebraic_expr'):
            assert bool(_op('expr_methods', name, e, Tuple(generator))) is getattr(e, name)(generator), (e, name)


def test_noncommutative_powers_expand_in_order() -> None:
    sums: list[Expr] = [(A + B)**2, (A + B)**3, x*(A + 2*B)**2, (A + x)**2, (x + y)**3]
    for e in sums:
        assert srepr(rc.expand(e)) == srepr(expand(e)), e
    products: list[Expr] = [A**2 + 2*A*B + B**2, A**2 + A*B + B*A + B**2, A**2 - A*B - B*A + B**2, x*A + x*B]
    for e in products:
        assert srepr(_op('simplify', 'factor_nc', e)) == srepr(factor_nc(e)), e
    assert _op('simplify', 'factor_nc', products[0]) == products[0]


PIECEWISE: list[Expr] = [
    Piecewise((sin(x)/x, Ne(x, 0)), (1, True)), Piecewise((1, Eq(x, 0)), (sin(x)/x, True)),
    Piecewise((sin(x)/x, x < 0), (1, Eq(x, 0)), (sin(x)/x, True)),
    Piecewise((-x, x < 0), (0, Eq(x, 0)), (x, True)), Piecewise((x**2, Ne(x, 0)), (1, True)),
    Piecewise((x**2, Ne(x, 0)), (0, True)), Piecewise((x**2, Eq(m, 0)), (x, True)),
    Piecewise((x, x < 0), (x**2, True)), Piecewise((sin(2*x - 1)/(2*x - 1), Ne(2*x, 1)), (1, True)),
    Piecewise((sin(x - m)/(x - m), Ne(x, m)), (1, True)), Piecewise((g(x), Ne(x, 0)), (1, True))]


@pytest.mark.parametrize('e', PIECEWISE, ids=str)
def test_derivatives_of_a_piecewise(e: Expr) -> None:
    ours, theirs = e, e
    for _ in range(1 if e == PIECEWISE[-1] else 2):
        ours, theirs = _op('root_sum', 'diff', ours, x), theirs.diff(x)
        assert srepr(ours) == srepr(theirs)


def test_evalf_of_a_deep_cancellation() -> None:
    found = rc.logic_call('evalf', [1 - erf(Integer(15)), Integer(15), Tuple()])
    z = numeric_value(found, 80)
    with mpmath.workdps(30):
        expected = mpmath.erfc(15)
    assert z is not None and abs(z - expected) < expected*mpmath.mpf(10)**-13


# ---------------------------------------------------------------------------
# the limits

def test_gruntz_of_order_terms() -> None:
    cases: list[tuple[Expr, Expr]] = [
        (order(1/x, (x, oo)), Integer(0)), (order(x, (x, oo)), Integer(0)), (order(Integer(1), x), Integer(0)),
        (1 + order(1/x, (x, oo)), Integer(0)), (x + order(x**2, x), Integer(0)), (1 + order(1/x, (x, oo)), oo)]
    for e, point in cases:
        _agree(lambda: _op('series', 'gruntz', e, x, point, Symbol('+')), lambda: gruntz(e, x, point))
        _agree(lambda: _op('series', 'limit', e, x, point, Symbol('+')), lambda: limit(e, x, point))


zeta = Rational(2, 3)*x**Rational(3, 2)
LIMITS: list[Expr] = [
    airybi(x)*x**Rational(1, 4)*exp(-zeta), airyai(x)*x**Rational(1, 4)*exp(zeta), sqrt(x)*airyai(x)*airybi(x),
    airybi(x)*exp(-zeta), airyai(x)/airyai(x + 1), exp(-x**3)*airybi(x**2), exp(-x)*airybi(x),
    (-1)**(x + 1)*bernoulli(2*x)*(2*pi)**(2*x)/(2*factorial(2*x)), bell(x)*exp(-x), subfactorial(x)/factorial(x),
    euler(2*x)/factorial(2*x), lucas(x)/factorial(x)]


@pytest.mark.parametrize('e', LIMITS, ids=str)
def test_limits_of_fast_growing_functions(e: Expr) -> None:
    _agree(lambda: _op('series', 'limit', e, x, oo, Symbol('+')), lambda: limit(e, x, oo))


@pytest.mark.parametrize('helper', [airyais, airybis])
def test_helpers_of_the_airy_functions(helper: Callable[[Any], Expr]) -> None:
    e = helper(x)
    assert rc.roundtrip(e) == e and rc.sstr(e) == str(e)
    assert srepr(_op('root_sum', 'diff', helper(x**2), x)) == srepr(helper(x**2).diff(x))
    got = rc.logic_call('series', [Symbol('aseries'), e, x, Integer(4), Integer(0), Symbol('False')])
    assert srepr(got) == srepr(e.aseries(x, n=4))
    points: list[Expr] = [Integer(1), Rational(7, 2), Integer(40), Integer(-2), 1 + 2*I]
    for z in points:
        for prec in (53, 120):
            assert close(rc.numeric_value(helper(z), prec), numeric_value(helper(z), prec + 60), prec), (z, prec)


# ---------------------------------------------------------------------------
# the integrals

def _definite(f: Expr, limits: Sequence[Expr]) -> Any:
    return rc.logic_call('floats', [Symbol('definite'), Symbol('integral'), f, *limits, Tuple(), Tuple()])


def _values_agree(rust: Expr, python: Expr, tolerance: float = 1e-13) -> bool:
    p, q = numeric_value(rust, 80), numeric_value(python, 80)
    return p is not None and q is not None and bool(abs(p - q) <= tolerance*abs(q))


def test_evalf_of_an_integral() -> None:
    one = Integer(1)
    removable = Integral(sin(x)/x, x, -one, one)
    found = rc.logic_call('evalf', [removable, Integer(30), Tuple()])
    assert _values_agree(found, removable.evalf(30), 1e-28)
    delta = Integral(x**3*DiracDelta(x - 2), x, 0, 3)
    found = rc.logic_call('evalf', [delta, Integer(15), Tuple()])
    assert isinstance(found, Integral) and str(found) == str(delta.evalf())


DECIMALS: list[tuple[Expr, tuple[Symbol, Expr, Expr]]] = [
    (v**2*exp(Float(-1.0)*v**2), (v, Integer(10), oo)),
    ((1 - x**2)**Float(0.5)/(4*x), (x, 1/sqrt(2), Integer(1))),
    (x**Float(1.5), (x, Integer(0), Float('2.25'))),
    (Float('1e-3')*x, (x, Integer(0), Float('1e6')))]


@pytest.mark.parametrize('case', range(len(DECIMALS)))
def test_definite_integrals_with_decimals(case: int) -> None:
    f, limits = DECIMALS[case]
    found, expected = _definite(f, limits), definite_integral(f, limits)
    assert isinstance(found, Float) and isinstance(expected, Float)
    assert _values_agree(found, expected)


def test_definite_integral_with_a_parameter_of_either_sign() -> None:
    value = _definite(exp(-(x - x0)**2)/sqrt(x), (x, Integer(0), oo))
    assert isinstance(value, Piecewise)
    points: list[Expr] = [Integer(1), Integer(-1), Rational(1, 3), Rational(-5, 2), Integer(0)]
    for point in points:
        with mpmath.workdps(30):
            p = float(point)
            expected = mpmath.quad(lambda t: mpmath.exp(-(t - p)**2)/mpmath.sqrt(t), [0, 1, 10, mpmath.inf])
        z = numeric_value(value.subs(x0, point), 80)
        assert z is not None and abs(complex(z) - complex(expected)) < 1e-10, point


def test_antiderivatives_of_powers_of_exponentials() -> None:
    f, r = x*Pow(exp(x), x), Symbol('r', real=True)
    cases: list[tuple[Expr, Expr, Symbol]] = [(exp(x**2)/2, f, x), (exp(r**2)/2, r*Pow(exp(r), r), r),
                                              (x**2/2, log(exp(x)), x)]
    for F, integrand, s in cases:
        _agree(lambda: {'True': True, 'False': False}.get(str(_op('indefinite', 'check', F, integrand, s))),
               lambda: is_antiderivative(F, integrand, s))
    for integrand, s in ((f, x), (r*Pow(exp(r), r), r), (log(exp(x)), x)):
        _agree(lambda: _op('indefinite', 'integral', integrand, s, Symbol('True')),
               lambda: indefinite_integral(integrand, s))


d, q = Symbol('d', negative=True), Symbol('q', positive=True)
MEIJER: list[tuple[Expr, Symbol]] = [
    (sin(d)/d, d), (sin(3*d)/d, d), (sqrt(-d)*exp(d), d), (sin(d)/sqrt(-d), d), (d*sin(d), d), (sin(x)/x, x),
    (sin(q)/q, q), (1/(x*sqrt(x**2 - 1)), x), (1/(x*sqrt(x**2 - 2)), x), (sqrt(x**2 - 1)/x, x), (cos(m*x), x)]


@pytest.mark.parametrize('case', range(len(MEIJER)))
def test_meijerint_indefinite_for_a_negative_variable(case: int) -> None:
    f, s = MEIJER[case]
    _agree(lambda: _op('meijerint', 'indefinite', f, s), lambda: meijerint_indefinite(f, s))


half = Rational(1, 2)
GFUNCTIONS: list[tuple[list[Expr], list[Expr], list[Expr], list[Expr]]] = [
    ([Integer(-1), Integer(1)], [], [], [Integer(-1), Integer(0)]),
    ([Integer(0), Integer(1)], [], [], [Integer(-1), Integer(0)]),
    ([Integer(-2), Integer(1)], [], [], [Integer(-1), Integer(0)]),
    ([Integer(-1)], [Integer(1)], [Integer(0)], [Integer(-1)]),
    ([Integer(-1), Integer(1), Integer(1)], [half], [Integer(1)], [Integer(-1), Integer(0), half])]


@pytest.mark.parametrize('case', range(len(GFUNCTIONS)))
def test_values_of_g_functions_outside_the_disc(case: int) -> None:
    # 2F1(-1, 0; -1; 1/z), a term of the first one, had no value in the port
    for z in (Rational(-333, 64), Rational(-3, 2), Rational(3, 2), Rational(-1, 3)):
        e = meijerg(*GFUNCTIONS[case], z)
        assert close(rc.numeric_value(e, 53), numeric_value(e, 120), 50), (e, z)


def test_hyperexpand_with_decimal_parameters_keeps_the_branch() -> None:
    for first in (Float(1.5), Rational(3, 2)):
        f = -meijerg([first], [Integer(1)], [Integer(0), Integer(0)], [], x**2*exp_polar(I*pi))
        found = rc.logic_call('floats', [Symbol('hyperexpand'), f, Symbol('False'), Symbol('default'), NONE])
        assert str(found) == str(hyperexpand(f))
        z = numeric_value(found.subs(x, Rational(1, 2)), 60)
        assert z is not None and abs(z - complex(3.19702813586035, -11.1366559936634)) < 1e-10
