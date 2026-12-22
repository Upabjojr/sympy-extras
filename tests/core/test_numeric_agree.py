"""``sympy_extras._numeric`` against its Rust port: the hidden zeros
written 0, the sums refused when their value hangs on a rounding, the
arguments on a cut, the parts which are exactly zero, the small values
which need more precision, the values at the values of the symbols, and
the proofs of zero."""

from __future__ import annotations

from typing import Any, Optional

import pytest

from ..conftest import load


def _cases() -> list[tuple[Any, int, dict[Any, Any]]]:
    from sympy_extras.core import I, Integer, Rational, Symbol, pi, sqrt
    from sympy_extras.functions import Log, asin, atan, cos, exp, gamma, log, sin
    x = Symbol('x')
    Z = -6 + (-2 + sqrt(2))**2 + 4*sqrt(2)
    W = sin(Integer(1))**2 + cos(Integer(1))**2 - 1
    logarithms = log(Integer(2)) + log(Integer(3)) - log(Integer(6))
    base = I*(log(1 + 3*I) - log(1 - 3*I))/2
    tiny = (1 + exp(Integer(-100))) - 1
    cases: list[tuple[Any, int, dict[Any, Any]]] = []
    for digits in (15, 20, 30):
        cases += [(Log(-2*sqrt(2) - 2*sqrt(Z)), digits, {}), (sqrt(Z) + 1, digits, {}), (sqrt(W) + 1, digits, {}),
                  (log(-1 - sqrt(W)), digits, {}), (W, digits, {}), (asin(Integer(-1)) + pi/2, digits, {}),
                  (Log(-1 - sqrt(Z)), digits, {}), (sqrt(logarithms) + 1, digits, {}), (logarithms, digits, {}),
                  (base**Rational(1, 3), digits, {}), (log(-1 + I*exp(Integer(-200))), digits, {}),
                  (Log(-1 + I*tiny), digits, {}), (atan(x)**Rational(1, 3), digits, {x: Integer(2)}),
                  (Log(-2*sqrt(2)*x - 2*sqrt(Z)), digits, {x: Integer(3)}), (sqrt(x), digits, {x: Integer(-4)}),
                  (exp(-1000000*x**2 - 50), digits, {x: Integer(2)}),
                  (x*gamma(x) - gamma(x + 1), digits, {x: Rational(-7, 50)}), (exp(I*pi/7) + 2, digits, {})]
    return cases


def _close(a: Optional[complex], b: Optional[complex], digits: int) -> bool:
    if a is None or b is None:
        return a is b
    # a hidden zero evaluated by itself is rounding noise on both sides
    # (harmless, see reliable_form): an absolute floor of the digits asked
    scale = max(abs(a), abs(b), 1e-300)
    return abs(a - b) <= max(scale*10.0**(-digits + 3), 10.0**(-digits))


@pytest.mark.parametrize("index", range(54))
def test_reliable(rust: Any, index: int) -> None:
    from sympy_extras._numeric import proved_zero, reliable_complex, reliable_form, reliable_value
    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.core.evalf import numeric_value
    rc = load("sympy_extras_rs.core")
    e, digits, values = _cases()[index]
    pairs = Tuple(*[Tuple(k, v) for k, v in values.items()])

    def call(op: str) -> Any:
        return rc.logic_call('reliable', [Symbol(op), e, Integer(digits), pairs])
    form = reliable_form(e, digits)
    got_form = call('form')
    assert (None if isinstance(got_form, Tuple) else str(got_form)) == (None if form is None else str(form)), e
    value = reliable_value(e, digits, values or None)
    got = call('value')
    python_value = None if value is None else complex(numeric_value(value, 200))
    rust_value = None if not got.args else complex(float(got.args[0]), float(got.args[1]))
    assert _close(rust_value, python_value, min(digits, 15)), (e, rust_value, python_value)
    c = reliable_complex(e, digits, values or None)
    got_c = call('complex')
    rust_c = None if not got_c.args else complex(float(got_c.args[0]), float(got_c.args[1]))
    assert _close(rust_c, c, min(digits, 15)), (e, rust_c, c)
    assert bool(rc.logic_call('reliable', [Symbol('proved_zero'), e])) == proved_zero(e), e


def test_substitution_of_a_sample_shares_the_subexpressions(rust: Any) -> None:
    # (test_numeric_native.py: the sample substituted once in each different subexpression, the result that of the
    # substitution of the core, the classes with a substitution of their own keeping it)
    from sympy_extras._numeric import _substituted, reliable_value
    from sympy_extras.core import Integer, Rational, Symbol, Tuple, sqrt
    from sympy_extras.core.basic import Basic
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import Piecewise, elliptic_f, log
    rc = load("sympy_extras_rs.core")
    u = Symbol('u', real=True)
    r = (-u)**Rational(1, 3)
    part = elliptic_f(sqrt(r + 1)/(r + 2), Rational(1, 2)) + log(r**2 + 3)/sqrt(r + 1)
    for e in (part*(r + part)**2 + part/(1 + part), Piecewise((part, u < -1), (part**2 + r, True)) + part,
              sqrt(r + 1)):
        for point in (Integer(-8), Rational(-3, 2), Rational(-1, 7)):
            rule: dict[Basic, Basic] = {u: point}
            pairs = Tuple(Tuple(u, point))
            found = rc.logic_call('reliable', [Symbol('substituted'), e, Integer(15), pairs])
            assert str(found) == str(_substituted(e, rule, {})), (e, point)
            got = rc.logic_call('reliable', [Symbol('value'), e, Integer(15), pairs])
            value = reliable_value(e, 15, {u: point})
            python_value = None if value is None else complex(numeric_value(value, 200))
            rust_value = None if not got.args else complex(float(got.args[0]), float(got.args[1]))
            assert _close(rust_value, python_value, 15), (e, point, rust_value, python_value)


def test_cases_and_repeated_sums_are_looked_at_once(rust: Any) -> None:
    # (test_numeric_native.py: the cases which the conditions of a Piecewise leave substituted with the shared
    # subexpressions, the case which does not apply left alone, a form with nothing to resolve as it is, the hidden
    # zeros written 0 at every occurrence)
    from sympy_extras._numeric import _substituted, reliable_form
    from sympy_extras.core import Integer, Rational, Symbol, Tuple, sqrt
    from sympy_extras.core.relational import ne
    from sympy_extras.functions import Piecewise, elliptic_f, log, sin
    rc = load("sympy_extras_rs.core")
    u = Symbol('u', real=True)
    r = (-u)**Rational(1, 3)
    part = elliptic_f(sqrt(r + 1)/(r + 2), Rational(1, 2)) + log(r**2 + 3)/sqrt(r + 1)
    guarded = Piecewise((part*(r + part)**2 + part/(1 + part), ne(u, -27)))
    singular = Piecewise((1/(u + 8), u > 0), (sqrt(-u), True))
    for e, point in ((guarded, Integer(-8)), (guarded, Rational(-3, 2)), (singular, Integer(-8))):
        got = rc.logic_call('reliable', [Symbol('substituted'), e, Integer(15), Tuple(Tuple(u, point))])
        assert got == _substituted(e, {u: point}, {}), (e, point)
    first = sqrt(sqrt(Integer(2)) + sqrt(Integer(3)) + 1)
    second = sqrt(sqrt(Integer(2)) + sqrt(Integer(3)) + 1)
    Z = -6 + (-2 + sqrt(Integer(2)))**2 + 4*sqrt(Integer(2))
    hidden = log(sqrt(Z) + 2)*sqrt(Z) + sin(sqrt(Z) + 1)
    for constant, expected in ((log(first + 2)*first + sin(second)/second, log(first + 2)*first + sin(second)/second),
                               (hidden, sin(Integer(1)))):
        assert reliable_form(constant) == expected
        assert rc.logic_call('reliable', [Symbol('form'), constant, Integer(20), Tuple()]) == expected


def test_series_beyond_the_floats() -> None:
    # the bug: a term of the series below 2**(-1074), a float zero, ended it, and erf(11*sqrt(11)) had 163 digits at any
    # precision: the value of Integral(sqrt(t + a)*exp(-a**2*t), (t, 0, oo)) for a > 0, 1 - erf(a**(3/2)) times
    # exp(a**3), was refuted at the sample a = 11
    import mpmath
    from sympy_extras.core import Integer, Rational, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import erf, erfc, hyper, polylog
    rc = load("sympy_extras_rs.core")
    cases = [erf(11 * sqrt(11)), erfc(11 * sqrt(11)), erf(Rational(1, 3)), hyper((1,), (Rational(3, 2),), Integer(5)),
             polylog(2, Rational(2, 3)), polylog(3, Rational(-1, 4)), polylog(-3, Rational(1, 5)),
             polylog(Rational(5, 2), Rational(1, 7))]
    for e in cases:
        for precision in (60, 4000):
            if precision == 4000 and e.has(polylog):
                continue
            got = rc.numeric_value(e, precision)
            expected = numeric_value(e, precision)
            assert got is not None and expected is not None, e
            with mpmath.workprec(precision + 20):
                number = mpmath.mpf(got[0].numerator) / got[0].denominator
                assert abs(number - expected.real) <= mpmath.ldexp(abs(expected.real), 20 - precision), (e, precision)
