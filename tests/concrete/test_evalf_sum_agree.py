"""The Rust port of ``concrete/_evalf.py`` (SymPy's ``evalf_sum``:
``hypsum`` in fixed point or by Richardson extrapolation, the direct sum,
Euler-Maclaurin summation) against the Python one on the sums of the
tests (read with the core's parser: plain symbols): the values agree to
the precision asked for, or both give up (Python raises ``ValueError``
for a divergent sum, Rust gives no value)."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.parsing import parse

from ..conftest import load

rc = load("sympy_extras_rs.core")

#: (the summand, the variable, the bounds, the precision in bits)
CASES: list[tuple[str, str, str, str, int]] = [
    ('1/factorial(i)', 'i', '0', 'oo', 80),
    ('i**(-2)', 'i', '1', 'oo', 80),
    ('(-1)**i/i', 'i', '1', 'oo', 80),
    ('(1/2)**i', 'i', '0', 'oo', 80),
    ('(-1)**i/(2*i + 1)', 'i', '0', 'oo', 80),
    ('binomial(2*i, i)/5**i', 'i', '0', 'oo', 80),
    ('2**i/factorial(i)', 'i', '3', 'oo', 80),
    ('i/3**i', 'i', '1', 'oo', 80),
    ('1', 'i', '1', 'oo', 53),
    ('1/i', 'i', '1', 'oo', 53),
    ('2**i', 'i', '0', 'oo', 53),
    ('factorial(i)', 'i', '0', 'oo', 53),
    ('(-1)**i', 'i', '0', 'oo', 53),
    ('i**2', 'i', '1', '10', 80),
    ('sin(i)', 'i', '1', '5', 80),
    ('1/i', 'i', '5', '4', 80),
    ('pi**i/factorial(i)', 'i', '0', 'oo', 80),
    ('2**(i/2)/factorial(i)', 'i', '0', 'oo', 80),
    ('1/(i**2 + 1)', 'i', '0', 'oo', 80),
    ('1/(i*(i + 1))', 'i', '1', 'oo', 80),
    ('(i + 1/2)**(-2)', 'i', '0', 'oo', 80),
    ('(3/7)**i*(i + 1)**2', 'i', '0', 'oo', 80),
    ('cos(i)', 'i', '2', '9', 80),
    ('i/factorial(i)', 'i', '0', 'oo', 80),
    ('exp(-i**2)', 'i', '0', 'oo', 80),
    ('i**(-3/2)', 'i', '1', 'oo', 80),
    ('harmonic(i)/i**3', 'i', '1', 'oo', 80),
    ('log(i)/i**3', 'i', '1', 'oo', 80),
    ('1/i', 'i', '1', '1000', 80),
    ('1/(i**2 + log(i))', 'i', '1', 'oo', 80),
    ('i**2/(i**4 + 1)', 'i', '0', 'oo', 80),
    ('exp(-i**2)', 'i', '-50', '50', 80),
    ('exp(-i**2)', 'i', '-500', '500', 80),
    ('exp(-(i - 3)**2)', 'i', '-5000', '5000', 53),
    ('sin(i)/i**2', 'i', '1', 'oo', 53),
    ('i', 'i', '1', 'oo', 73),
    ('i**2', 'i', '1', 'oo', 73),
    ('1', 'i', '1', 'oo', 73),
    ('i**(-2)', 'i', '1', 'oo', 73),
    ('2*i', 'i', '1', 'oo', 73),
    ('3', 'i', '1', 'oo', 73),
]


@pytest.mark.parametrize('f, i, a, b, prec', CASES)
def test_agrees(f: str, i: str, a: str, b: str, prec: int) -> None:
    function, var, lo, hi = parse(f), parse(i), parse(a), parse(b)
    assert isinstance(var, Symbol) and isinstance(lo, Expr) and isinstance(hi, Expr)
    node = Sum(function, (var, lo, hi))
    try:
        py = numeric_value(node, prec)
    except ValueError:
        # a divergent sum: Python raises, Rust's numeric_value has no value
        py = None
    rs = rc.numeric_value(node, prec)
    if py is None or rs is None:
        assert py is None and rs is None
        return
    re, im = rs
    with mpmath.workprec(prec + 20):
        value = mpmath.mpc(mpmath.mpf(re.numerator) / re.denominator, mpmath.mpf(im.numerator) / im.denominator)
        assert abs(value - py) <= mpmath.mpf(2) ** (8 - prec) * max(1, abs(py))


def _gamma_quotients() -> list[tuple[Expr, int]]:
    """The Python work of 791a8426: gamma quotients less their equivalents,
    by the expansion of the terms in powers of 1/i."""
    from sympy_extras.core import Rational, pi
    from sympy_extras.functions import factorial, gamma, rf, sin, sqrt
    i = Symbol('i', integer=True, positive=True)
    half, third = Rational(1, 2), Rational(1, 3)
    return [
        (gamma(i + half)**2/gamma(i + 1)**2 - 1/i, 53), (gamma(i + half)**2/gamma(i + 1)**2 - 1/i, 140),
        (gamma(i + third)*gamma(i + Rational(5, 4))/(gamma(i + Rational(19, 12))*gamma(i + 1)) - 1/i, 140),
        (pi*(factorial(i)*rf(half, i)/(gamma(i + half)*gamma(i + 1)*gamma(half)) - 1)/i**2, 140),
        (sqrt(2)*(i + 1)*gamma(i + half)**2/((i + 2)*gamma(i + 1)**2) - sqrt(2)/i + 1/(i**2 + 1), 140),
        (gamma(i + half)*gamma(i + third)*gamma(i + Rational(3, 4))*gamma(i + Rational(5, 4))
         / (gamma(i + Rational(7, 6))*gamma(i + 1)**2*gamma(i + Rational(2, 3))) - 1/i, 140),
        # not this kind of series: divergent, more gamma functions above, another function
        (gamma(i + half)**2/gamma(i + 1)**2, 53), (gamma(i + half)/gamma(i + 1)**2, 53), (sin(i)/i**2, 53),
    ]


@pytest.mark.parametrize('j', range(9))
def test_gamma_quotients_agree(j: int) -> None:
    # the bug: these sums had no value (or the evaluation did not return)
    from sympy_extras.concrete._evalf import gamma_quotient_sum
    from sympy_extras.core import Integer
    i = Symbol('i', integer=True, positive=True)
    f, prec = _gamma_quotients()[j]
    py = gamma_quotient_sum(f, i, 1, prec)
    rs = rc.logic_call('limit_seq', [Symbol('gamma_quotient_sum'), f, i, Integer(1), Integer(prec)])
    if j >= 6:
        assert py is None and str(rs) == 'NONE'
        return
    assert py is not None and str(rs) != 'NONE'
    with mpmath.workprec(prec + 20):
        assert abs(mpmath.mpf(rs.p)/rs.q - py.real) <= mpmath.mpf(2)**(4 - prec)
    # the value of the node goes the same way
    value = rc.numeric_value(Sum(f, (i, 1, parse('oo'))), prec)
    assert value is not None and abs(float(value[0]) - float(py.real)) < 1e-14


def test_euler_maclaurin_within_the_time_limit() -> None:
    # the hang: the derivatives of the gamma functions grow at every order
    import time
    from sympy_extras.core import Rational
    from sympy_extras.functions import gamma, log
    i = Symbol('i', integer=True, positive=True)
    f = log(i)*gamma(i + Rational(1, 2))**2/(i*gamma(i + 1)**2)
    started = time.monotonic()
    assert rc.numeric_value(Sum(f, (i, 1, parse('oo'))), 53) is None
    assert time.monotonic() - started < 120
