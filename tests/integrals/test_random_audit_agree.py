"""The Rust port of the corrections of the definite and indefinite
integrals of December 2026 (``integrals/residues.py``,
``integrals/parametric.py``, ``integrals/parameterline.py``,
``integrals/quadraticradicals.py``, ``integrals/regions.py``,
``integrals/definite.py`` and ``integrals/indefinite.py``) against the
Python, on the calls of the Python tests (``test_audit_wrong_values.py``,
``test_residues_native.py``, ``test_definite_native.py``,
``test_parameter_cases.py``, ``test_indefinite_native.py``,
``test_regions_native.py``), the values against mpmath too. The numbers of
the dummies are not compared."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from typing import Callable, Optional, Union

import mpmath
import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.functions import cos, exp, sin
from sympy_extras.integrals import residues
from sympy_extras.integrals.definite import _Integrator, definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral, is_unevaluated
from sympy_extras.integrals.parameterline import parameter_line
from sympy_extras.integrals.quadraticradicals import quadratic_radical_integral
from sympy_extras.integrals.radicals import euler_substitution_antiderivative
from sympy_extras.integrals.regions import _diverges_exponentially
from ..conftest import load

rc = load("sympy_extras_rs.core")

x, y, t = Symbol('x'), Symbol('y'), Symbol('t')
a, b = Symbol('a', real=True), Symbol('b', real=True)
p = Symbol('p')
q = Symbol('q', positive=True)
NONE = Symbol('NONE')
Z, ONE = Integer(0), Integer(1)


def _norm(r: object) -> str:
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(r))


def _rust(op: str, *args: Basic) -> Basic:
    found = rc.logic_call(op, list(args))
    assert isinstance(found, Basic)
    return found


def _definite(f: Expr, v: Symbol, low: Expr, high: Expr, *assumptions: Boolean) -> Expr:
    found = _rust('definite', Symbol('integral'), f, v, low, high, Tuple(*assumptions), Tuple())
    assert isinstance(found, Expr)
    return found


def _number(e: Expr) -> complex:
    value = numeric_value(e, 80)
    assert value is not None, e
    return complex(value)


# -- the poles by the norm, and the rational functions with complex coefficients over a finite range

DENOMINATORS: list[Expr] = [
    x**4 + sqrt(2)*x + 3, x**4 + sqrt(3)*x**3 + 1, (x**2 + sqrt(2)*x + 3)*(x**4 + x + 1), (x**2 + sqrt(2)*x + 3)**2,
    (x**4 + sqrt(2)*x + 3)**2, x**3 + x + I, x**4 + 2*I*x + 1, x**2 + 1,
    x**13 + x + I,
]


@pytest.mark.parametrize('case', range(len(DENOMINATORS)))
def test_poles_by_the_norm(case: int) -> None:
    f = 1/DENOMINATORS[case]
    fraction = residues.rational_function(f, x)
    assert fraction is not None
    for name, function in (('algebraic_poles', residues._algebraic_poles), ('poles', residues.poles)):
        if name == 'poles' and case == 3:
            # (the Python's roots() of the square of a quadratic with a placeholder for sqrt(2) depend on the
            # order of the dummies: radicals, or a CoercionFailed and then the CRootOf)
            continue
        found = function(fraction.denominator)
        expected = 'NONE' if found is None else str(Tuple(*[Tuple(pole.point, Integer(pole.multiplicity)) for pole in found]))
        assert str(_rust('residues', Symbol(name), f, x, Z, Z, Tuple(), Symbol('full'))) == expected


RATIONAL: list[tuple[Expr, Expr, Expr]] = [
    (1/(x - I), Z, ONE), (1/(x - I)**2, Z, ONE), (1/(x**2 + I), Z, ONE), ((x + I)/(x**2 + x + 1 + I), Z, ONE),
    (1/((x - 2)*(x - I)), Z, ONE), (1/((x + 3)**2*(x - I)), -ONE, ONE), (x**3/(x - I), Z, Integer(2)),
    ((x**4 + I*x)/(x**2 + 1 + I), -ONE, ONE), ((x - 2*I)/(x - I)**3, Z, ONE), (1/(x - I), ONE, Z),
    (1/(x - I), Integer(-2), sqrt(2)), (1/(x**2 - 2*I*x - 2), Integer(-3), Integer(3)),
    (1/(x - 1 - I/1000), Z, Integer(2)), (1/((x - Rational(1, 2))*(x - I)), Z, ONE), (1/(x**2 + 1), Z, ONE),
    # sums over the roots of the factors of degree three and more, over QQ and QQ(I)
    (1/(x**9 + x + 1), Z, ONE), (1/(x**5 + x + 1), Z, ONE), (1/(x**3 + x + 1), Z, ONE),
    (x**6/(x**5 + x + 1), Z, Integer(2)), ((x**4 + 3)/((x**3 - 2)**2*(x**2 + 1)*(x - 3)), -ONE, ONE),
    (1/(x**3 - 2), Integer(-3), Rational(1, 2)), (1/((x**2 - 2)*(x**3 + 3*x + 7)), -ONE, ONE),
    (1/(x**3 - 2), Rational(1, 2), Integer(-3)), (1/(x**3 - 2), Z, Integer(2)), (1/((x**2 + 1)*(x - 3)), Z, ONE),
    (1/(x**16 + x + I), Z, ONE), (1/(x**20 + x + I), Z, ONE), (1/(x**13 + x + I), Z, ONE),
    ((x**7 + 2*I)/((x**5 + x + I)**2*(x - 3)), -ONE, Integer(2)),
    ((x**12 - I*x)/(x**9 + 3*x + I), Rational(1, 2), Integer(-2)), (1/(x**3 + x + I), Z, ONE),
    (1/((x**3 + x + 2)*(x - I)), Integer(-2), ONE),
]


@pytest.mark.parametrize('case', range(len(RATIONAL)))
def test_finite_rational_integral(case: int) -> None:
    f, low, high = RATIONAL[case]
    found = _rust('residues', Symbol('finite_rational_integral'), f, x, low, high, Tuple(), Symbol('full'))
    expected = residues.finite_rational_integral(f, x, low, high)
    assert _norm(found) == ('NONE' if expected is None else _norm(Tuple(expected.value, expected.condition)))


def test_rational_functions_with_roots_of_a_norm() -> None:
    # (their form in the Python is another one since ef5e7a2d: the values are compared with the quadrature)
    for f, kernel in ((1/(x**3 + x + I), lambda s: 1/(s**3 + s + 1j)), (1/(x**4 + 2*I*x + 1), lambda s: 1/(s**4 + 2j*s + 1)),
                      (1/(x**3 + I), lambda s: 1/(s**3 + 1j))):
        found = _definite(f, x, Z, ONE)
        assert not is_unevaluated(found), f
        assert abs(_number(found) - complex(mpmath.quad(kernel, [0, 1]))) < 1e-12, f


def test_poles_with_algebraic_coefficients_over_the_line() -> None:
    s2 = mpmath.sqrt(2)
    for f, kernel in ((x/(x**4 + sqrt(2)*x + 3), lambda s: s/(s**4 + s2*s + 3)),
                      (1/((x**2 + sqrt(2)*x + 3)**2*(x**4 + sqrt(2)*x + 3)),
                       lambda s: 1/((s**2 + s2*s + 3)**2*(s**4 + s2*s + 3)))):
        found = _definite(f, x, -oo, oo)
        expected = mpmath.quad(kernel, [-mpmath.inf, -1, 0, 1, mpmath.inf])
        assert not is_unevaluated(found) and abs(_number(found) - complex(expected)) < 1e-12, f


FOURIER: dict[Expr, complex] = {
    exp(I*x)/(x**2 + 1)**2: 1.1557273497909217, exp(-I*x)/(x**2 + 1)**2: 1.1557273497909217,
    x*exp(2*I*x)/(x**2 + 4)**2: 0.02877013828932540j, (x + I)*exp(I*x)/(x**2 + 1)**3: 1.3001932685147920j,
    cos(2*x)/((x - 2*I)**2*(x + I)**2): 0.14302477279001100,
}


def test_fourier_integrals_at_repeated_poles() -> None:
    # (the bug: a comparison of the non-real x + I took the residues down)
    for f, value in FOURIER.items():
        found = _definite(f, x, -oo, oo)
        assert not is_unevaluated(found) and abs(_number(found) - value) < 1e-12, f


@pytest.mark.parametrize('f', [(1 + I*x**2)*cos(3*x)/((x**2 + 3)*(x**2 + 4)), (x + I)*sin(2*x)/((x**2 + 1)*(x**2 + 4))])
def test_cosine_transform_with_complex_coefficients(f: Expr) -> None:
    # (the bug: the real part of the residue sum alone)
    assert _norm(_definite(f, x, -oo, oo)) == _norm(definite_integral(f, (x, -oo, oo)))


# -- the definite integrals

DEFINITE: list[tuple[Expr, Symbol, Expr, Expr, list[Boolean]]] = [
    # zeros of a periodic denominator inside the strip of the condition
    (x**a/(1 + x)**2, x, Z, oo, []), (x**a/(x**2 + 1)**2, x, Z, oo, []), (x**a/((x + 1)*(x + 2)), x, Z, oo, []),
    # a parameter which may be complex
    (exp(-p/x)/x, x, Z, ONE, []), (exp(-q/x)/x, x, Z, ONE, []),
    # a divergent integral times a parameter at its zero
    (a*exp(1/x), x, Z, ONE, []), (a*x*exp(x), x, Z, oo, []), ((a**2 - 1)/x, x, Z, ONE, []),
    # exponentials with a pole in the exponent
    (exp(a/t), t, Z, ONE, []), (exp(a/t), t, -ONE, Z, []), (exp(-a/t**2), t, Z, Integer(2), []),
    (t*exp(2*a/t**3), t, Z, Integer(2), []),
    (exp(-1/x), x, -ONE, ONE, []), (exp(1/x**2), x, Z, oo, []), (-x*exp(1/x), x, Z, ONE, []),
    (exp(-1/(x*(x - 1))), x, Z, ONE, []), (exp((x - 2)/(x**2 - 4)), x, Integer(-2), Integer(3), []),
    (exp(a/x), x, Z, ONE, [a > 0]), (exp(-a**2/x), x, -ONE, ONE, [and_(a > -1, a < 1)]), (exp(-1/x), x, Z, ONE, []),
    # square roots of quadratics between ends with parameters
    (2*sqrt(1 - x**2 - y**2), y, Z, sqrt(1 - x**2), [and_(x > 0, x < 1)]),
    (2*sqrt(1 - y)*sqrt(1 + y), y, -sqrt(1 - x**2), x, [and_(x < 0, x > -sqrt(2)/2)]),
    # binomial differentials in a sum
    (x + 3 - sqrt(x**4 + 2*x)/x, x, Integer(-3), -sqrt(129)/12 - Rational(3, 4), []),
    (x + sqrt(x**3 - 2), x, Z, Integer(2), []), (x*(1 + sqrt(x**7 + 1)), x, Z, ONE, []),
    (1/(x + 3) + sqrt(x**5 + 1), x, -ONE, Integer(3), []),
    # complex coefficients over a finite range
    (1/(x - I), x, Z, ONE, []), (1/((x - 2)*(x - I)), x, Z, ONE, []), (1/((x - Rational(1, 2))*(x - I)), x, Z, ONE, []),
    (1/(x - a*I), x, Z, ONE, []),
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integral(case: int) -> None:
    f, v, low, high, assumptions = DEFINITE[case]
    found = _definite(f, v, low, high, *assumptions)
    assert _norm(found) == _norm(definite_integral(f, (v, low, high), assumptions or None))


def test_the_values_of_the_definite_integrals() -> None:
    def at(e: Expr, v: Symbol, value: Union[Expr, int]) -> Expr:
        found = e.subs(v, value)
        assert not found.has(Integral, nan, zoo), (e, value)
        return found
    assert _definite(exp(-1/x), x, -ONE, ONE) == oo
    value = _definite(exp(a/t), t, Z, ONE)
    assert at(value, a, 0) == 1 and at(value, a, 2) == oo
    assert abs(_number(at(value, a, -1)) - complex(mpmath.quad(lambda s: mpmath.exp(-1/s), [0, 1]))) < 1e-9
    value = _definite(x**a/((x + 1)*(x + 2)), x, Z, oo)
    assert abs(_number(at(value, a, 0)) - float(mpmath.log(2))) < 1e-12
    value = _definite(a*exp(1/x), x, Z, ONE)
    assert at(value, a, 0) == 0 and at(value, a, 2) == oo and at(value, a, -2) == -oo
    inside = and_(x > 0, x < 1)
    assert _definite(2*sqrt(1 - x**2 - y**2), y, Z, sqrt(1 - x**2), inside) == pi*(1 - x**2)/2


def test_helpers_of_the_integrator() -> None:
    inside, edge = and_(x > 0, x < 1), sqrt(1 - x**2)
    for f, low, high in ((sqrt(1 - x**2 - y**2), Z, edge), (sqrt(Rational(1, 2) - x**2 - y**2), Z, edge),
                         (sqrt(y**2 - x**2), x, ONE), (sqrt(1 - y**2), a, edge), (sqrt(1 - y**2)/(y + 2), Z, edge)):
        found = _rust('definite', Symbol('helper'), Symbol('one_radical_form'), f, y, low, high, Tuple(inside))
        assert (found == true) is _Integrator(inside)._has_one_radical_form(f, y, low, high), f
    for f, low, high in ((exp(1/x**2 + I/x), Z, ONE), ((x - Rational(1, 2))*exp(1/x), Z, ONE), (exp(a/x), Z, ONE),
                         (exp(-1/x), Z, ONE), (exp(1/x), Z, ONE), (-exp(1/x**2), Z, oo)):
        found = _rust('definite', Symbol('helper'), Symbol('exponential_divergence'), f, x, low, high, Tuple())
        assert _norm(found) == _norm(_value(_Integrator(None)._exponential_divergence(f, x, low, high))), f


def _value(found: object) -> Basic:
    if found is None:
        return NONE
    value = getattr(found, 'value', found)
    assert isinstance(value, Basic)
    return value


def test_lines_with_exponentials_of_rational_functions() -> None:
    for f, low, high in ((exp(a/x), Z, ONE), (exp(-a*x), Z, oo), (exp((a*x**2 + 1)/(x - 2)), Integer(3), oo),
                         (x*exp(2*a/x**3), Z, Integer(2)), (exp(a/(x + b)), Z, ONE)):
        line = parameter_line(f, x, low, high, a, [])
        assert str(_rust('parameterspace', Symbol('cuts'), f, x, low, high, a)) \
            == ('NONE' if line is None else str(Tuple(*line.cuts))), f


def test_divergent_integrands_over_a_region() -> None:
    disc = x**2 + y**2 < 1
    for f, region, expected in ((exp(-x**2/y), disc, True), (exp(-x**2/y), and_(disc, y > 0), False),
                                (exp(-x**2 - y**2), disc, False)):
        found = _rust('definite', Symbol('helper'), Symbol('region_diverges'), f, region, Tuple(x, y), Tuple())
        assert (found == true) is expected is _diverges_exponentially(f, region, [x, y], []), f


# -- repeated complex poles under a square root

REPEATED: list[tuple[Expr, Expr, Expr, Optional[dict[Symbol, Expr]]]] = [
    ((t + 1)/((t**2 + t + a)**3*sqrt(2*t**2 + t + 3)), Z, Integer(2), {a: Integer(1)}),
    ((t + 1)/((t**2 + t + a)**3*sqrt(2*t**2 + t + 3)), Z, Integer(2), {a: Integer(-7)}),
    ((t + 1)/((t**2 + t + a)**3*sqrt(2*t**2 + t + 3)), Z, Integer(2), {a: Rational(1, 2)}),
    (sqrt(t**2 + 2*t + 2)/(t**2 + a)**2, Z, Integer(2), {a: Integer(1)}),
    (sqrt(t**2 + 2*t + 2)/(t**2 + a)**2, Z, Integer(2), {a: Integer(-6)}),
    (1/((t**2 + a)**2*sqrt(t + 3)), Z, Integer(2), {a: Integer(-2)}),
    (t**3/((t**2 + 2)**2*sqrt(t**2 + t + 1)), Z, oo, None), (1/((t**2 + t + 5)**2*sqrt(t + 1)), Z, oo, None),
]


@pytest.mark.parametrize('case', range(len(REPEATED)))
def test_repeated_poles_under_a_square_root(case: int) -> None:
    f, low, high, values = REPEATED[case]
    sample = NONE if values is None else Tuple(*[Tuple(s, v) for s, v in values.items()])
    found = _rust('logarithmic', Symbol('quadratic_radical'), f, t, low, high, sample)
    assert _norm(found) == _norm(_value(quadratic_radical_integral(f, t, low, high, values)))


# -- the antiderivatives

ROOT = Integer(11)**Rational(1, 3)
INDEFINITE: list[Expr] = [
    1/(x**3 - 12*ROOT*x/11 + 1), 1/((x**2 - 2)*(x - sqrt(2))*(x + 3)), 1/((x**2 - 2)*(x - sqrt(2))*(x + sqrt(3))),
    1/(x**3 + sqrt(2)*x + 1), 1/(x**3 + sqrt(2)*x + 1)**2, 1/((x - sqrt(2))*(x**3 + sqrt(3)*x + 1)),
    x**5/(x**3 + sqrt(2)*x + 1), x/(x**4 + sqrt(2)*x + 1), (x**2 + 1)/(x**5 + sqrt(2)*x + 1), 1/(x**3 + sqrt(2)),
    1/((x - 1)**3 + sqrt(2)), 1/(x**4 + x + 1), 1/(x**3 - 3*x + 1),
    x**6/((x**3 - 3*x + 1)*(x**4 + x + 1)), 1/(x**3 + x + 1), 1/(x**5 + x + 1), (x**2 + x + 1)/(x**3 + sqrt(2)),
    1/(x**4 + 4), sqrt(x**2 + p), x**2*sqrt(x**2 + p), (x + 1)/(x**4 + sqrt(2)*x**2 + 1),
]


@pytest.mark.parametrize('case', range(len(INDEFINITE)))
def test_indefinite_integral(case: int) -> None:
    f = INDEFINITE[case]
    found = _rust('indefinite', Symbol('integral'), f, x, Symbol('True'))
    assert _norm(found) == _norm(indefinite_integral(f, x))


def _slope(F: Expr, at: Rational) -> complex:
    h = Rational(1, 10**20)
    plus, minus = numeric_value(F.subs({x: at + h}), 200), numeric_value(F.subs({x: at - h}), 200)
    assert plus is not None and minus is not None
    with mpmath.workdps(60):
        return complex((plus - minus)/(2*(mpmath.mpf(1)/10**20)))


def test_antiderivative_at_a_degenerate_parameter() -> None:
    # (the bug: constant for x < 0 at p = 0, where the integrand is -x)
    kernels: list[tuple[Expr, Callable[[float], float]]] = [(sqrt(x**2 + p), abs), (x**2*sqrt(x**2 + p), lambda s: s*s*abs(s))]
    for f, kernel in kernels:
        F = _rust('indefinite', Symbol('integral'), f, x, Symbol('True'))
        assert isinstance(F, Expr)
        for at in (Rational(-3, 2), Rational(5, 7)):
            assert abs(_slope(F.subs({p: Z}), at) - kernel(at.p/at.q)) < 1e-12, (f, at)


# -- the memory

_DEFINITE = """
from sympy_extras.core import Integer, Symbol, Tuple, sqrt
from sympy_extras_rs import core
t, a, b = Symbol('t'), Symbol('a', real=True), Symbol('b', real=True)
f = 1/((t**2 - a*t + 1)*sqrt(t**2 + b))
found = core.logic_call('definite', [Symbol('integral'), f, t, Integer(0), Integer(1), Tuple(b > 0, a > 2), Tuple()])
print(type(found).__name__)
"""


def _resident(pid: int) -> int:
    """The resident memory of a process in MB (0 when it has ended)."""
    try:
        with open('/proc/%d/statm' % pid) as statm:
            return int(statm.read().split()[1])*4096 >> 20
    except (OSError, IndexError):
        return 0


def test_euler_substitution_with_a_quartic_of_residues() -> None:
    # (the roots of the quartic of the residues in the parameters are explicit)
    f = 1/((t**2 - a*t + 1)*sqrt(t**2 + b))
    assert (_rust('radicals', Symbol('euler'), f, t, Tuple(b > 0, a > 2))
            == euler_substitution_antiderivative(f, t, [b > 0, a > 2]))


@pytest.mark.skipif(not os.path.exists('/proc/self/statm'), reason='the memory of a process is read in /proc')
def test_the_memory_stays_bounded() -> None:
    # (the bugs: this integral took over 10 GB, first in the derivative of its antiderivative, a sum over the roots
    # reduced over EX; then, with the explicit roots, in the search of the SAT solver for the consistency of the
    # assumptions, which kept duplicates of its candidates and did not look at the time limits. The process, which
    # takes a minute and 100 MB, is killed at 1 GB)
    process = subprocess.Popen([sys.executable, '-c', _DEFINITE], stdout=subprocess.PIPE, text=True,
                               env={**os.environ, 'SYMPY_EXTRAS_TIME_SCALE': '1'})
    largest, started = 0, time.monotonic()
    while process.poll() is None:
        largest = max(largest, _resident(process.pid))
        if largest > 1000 or time.monotonic() - started > 600:
            process.kill()
        time.sleep(0.05)
    output = process.communicate()[0].split()
    assert process.returncode == 0, (process.returncode, largest)
    assert output == ['Integral'], output
