"""The functions of floats of the Rust core against the Python core, whose
numbers are mpmath's: the powers of floats (fractional, negative and
complex results, huge exponents), the exponential, the logarithm and the
other functions at floats and at complex numbers of floats, with the same
bits and the same precision; the decimal digits of floats with a huge
exponent; the conversions ``int``, ``round`` and ``comp`` of a numerical
expression."""

from __future__ import annotations

import random
from fractions import Fraction
from typing import Any, Callable

import pytest

from ..conftest import load, stable_seed
from .test_float_agree import random_float, shape

#: the functions with a binding of their own, by the module of the Python core
NAMED: dict[str, list[str]] = {
    'sympy_extras.functions.elementary.exponential': ['exp', 'log'],
    'sympy_extras.functions.elementary.trigonometric': ['sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'asin', 'acos',
                                                        'atan', 'acot', 'asec', 'acsc'],
    'sympy_extras.functions.elementary.hyperbolic': ['sinh', 'cosh', 'tanh', 'coth', 'sech', 'csch', 'asinh', 'acosh',
                                                     'atanh', 'acoth', 'asech', 'acsch'],
}


def outcome(f: Callable[..., Any], *arguments: Any) -> Any:
    """The result, or the name of the exception."""
    try:
        return f(*arguments)
    except Exception as exc:
        return 'ERROR ' + type(exc).__name__


def _moderate(rng: random.Random) -> Any:
    """A float between -30 and 30, of several precisions."""
    from sympy_extras.core.numbers import Float, number_from_fraction
    value = Fraction(rng.randint(-3000, 3000), rng.choice([100, 128, 1000, 7]))
    return Float(number_from_fraction(value), precision=rng.choice([53, 53, 20, 100, 333]))


@pytest.mark.parametrize("seed", range(6))
def test_powers_of_floats(rust: Any, seed: int) -> None:
    from sympy_extras.core.numbers import Float, Integer, Rational
    from sympy_extras.core.power import pow
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("powers of floats", seed))
    compared = 0
    for _ in range(150):
        b: Any = rng.choice([_moderate(rng), random_float(rng), Integer(rng.randint(1, 50)),
                             Rational(rng.randint(1, 99), rng.randint(1, 99))])
        e: Any = rng.choice([_moderate(rng), Rational(rng.randint(-20, 20), rng.randint(2, 9)),
                             Rational(1, 2), Integer(rng.randint(-40, 40)), Float(Rational(1, 2))])
        if not (isinstance(b, Float) or isinstance(e, Float)):
            continue

        expected = outcome(lambda: shape(pow(b, e)))
        assert outcome(lambda: shape(rc.pow(b, e))) == expected, (b, e)
        compared += 1
    assert compared >= 80


def test_huge_powers_of_floats(rust: Any) -> None:
    from sympy_extras.core.numbers import Float, Integer, Rational
    from sympy_extras.core.power import pow
    rc = load("sympy_extras_rs.core")
    cases: list[tuple[Any, Any]] = [
        (Float('1.5'), Integer(10**6)), (Float('2.0'), Integer(-10**7)), (Float('0.3', 40), Rational(10**6 + 1, 2)),
        (Float('-1.25'), Integer(10**6 + 1)), (Float('10.0'), Float('123456.5')), (Float('7.0'), Integer(-54321))]
    for b, e in cases:
        expected, got = pow(b, e), rc.pow(b, e)
        assert shape(got) == shape(expected), (b, e)
        assert rc.sstr(expected) == str(expected), (b, e)
        assert rc.latex(expected, {}) == _latex(expected), (b, e)


def _latex(e: Any) -> str:
    from sympy_extras.printing.latex import latex
    return latex(e)


def _functions() -> list[tuple[str, Callable[[Any], Any]]]:
    found: list[tuple[str, Callable[[Any], Any]]] = []
    for module, names in NAMED.items():
        loaded = load(module)
        found += [(name, getattr(loaded, name)) for name in names]
    return found


def _agree(got: Any, expected: Any) -> bool:
    """The same float (its precision and its value) up to one unit in the
    last place: both are the value at some more bits, rounded."""
    from sympy_extras.core.numbers import Float
    if isinstance(got, Float) and isinstance(expected, Float):
        if got.precision != expected.precision:
            return False
        a, b = got.as_fraction(), expected.as_fraction()
        return abs(a - b) <= abs(b)/Fraction(2)**(expected.precision - 1)
    if type(got).__name__ != type(expected).__name__ or len(got.args) != len(expected.args):
        return False
    if not got.args:
        return bool(got == expected)
    return all(_agree(a, b) for a, b in zip(got.args, expected.args))


@pytest.mark.parametrize("seed", range(4))
def test_elementary_functions_of_floats(rust: Any, seed: int) -> None:
    from sympy_extras.core import I
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("functions of floats", seed))
    identical = compared = 0
    for name, function in _functions():
        for _ in range(6):
            x: Any = _moderate(rng)
            if rng.random() < 0.3:
                x = x + _moderate(rng)*I
            expected = function(x)
            got = getattr(rc, name)(x)
            assert _agree(got, expected), (name, x, got, expected)
            compared += 1
            identical += shape(got) == shape(expected)
    assert identical >= compared*99//100, (identical, compared)


def test_atan2_delta_heaviside_of_floats(rust: Any) -> None:
    from sympy_extras.core.numbers import Float
    from sympy_extras.functions.elementary.complexes import atan2
    from sympy_extras.functions.special.delta_functions import dirac_delta, heaviside
    rc = load("sympy_extras_rs.core")
    for a in (Float('1.5'), Float('-0.25', 30)):
        for b in (Float('2.5'), Float('-3.5')):
            assert shape(rc.atan2(a, b)) == shape(atan2(a, b)), (a, b)
        assert shape(rc.dirac_delta(a)) == shape(dirac_delta(a)), a
        assert shape(rc.heaviside(a)) == shape(heaviside(a)), a


def test_conversions_of_numbers(rust: Any) -> None:
    from sympy_extras.core import I, Symbol, pi, sqrt
    from sympy_extras.core.evalf import to_int
    from sympy_extras.core.numbers import Float, Integer, Rational, comp
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    real: list[Any] = [pi, -pi, 3 - pi/10**20, -3 - pi/10**20, pi*10**20, Rational(-7, 2), sqrt(2)**2 + sqrt(3)*0,
                       (sqrt(2) + sqrt(3))**2 - 2*sqrt(6), Float('2.5')*1, x, 2 + I]

    def call(*arguments: Any) -> Any:
        return rc.logic_call('floats', [Symbol('number_of'), *arguments])

    def rounded(e: Any, n: Any) -> Any:
        return shape(e.round(n))
    for e in real:
        assert outcome(call, Symbol('int'), e) == outcome(lambda v: Integer(to_int(v)), e), e
    for e in real + [Float('2.5') + 3*I, Rational(5, 2) + pi/10**20, pi*1000 + I/7]:
        for n in (None, 3, -2, 0):
            arguments = [Symbol('round'), e] + ([] if n is None else [Integer(n)])
            got = outcome(lambda *a: shape(call(*a)), *arguments)
            assert got == outcome(rounded, e, n), (e, n)
    for a, b, tolerance in [(pi, Float('3.1416'), None), (pi, Float('3.1416'), Rational(1, 1000)),
                            (Float('1.0'), Float('1.1'), None), (Float('0.1') + Float('0.2'), Float('0.3'), None),
                            (x, pi, None)]:
        arguments = [Symbol('comp'), a, b] + ([] if tolerance is None else [tolerance])
        got = str(outcome(call, *arguments)).lower()
        assert got == str(outcome(comp, a, b, tolerance)).lower(), (a, b)
