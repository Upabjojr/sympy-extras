"""Integration round 29, area ``trager``, in the Rust: the logarithmic
parts of :mod:`sympy_extras.integrals.trager` (sums over the roots of the
residue polynomial, the real form of complex logarithms, the torsion test
modulo primes, parameters and the verdicts on ``y**n = P``) and
:mod:`sympy_extras.integrals.superelliptic`, against the Python on the
cases of ``test_round29_T3.py``, ``test_trager.py`` and
``test_trager_native.py`` (read with the core's parser)."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Callable, Optional

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, false, true
from sympy_extras.core.expr import Expr
from sympy_extras.core.parsing import parse
from sympy_extras.integrals import superelliptic, trager

from .conftest import load

rc = load("sympy_extras_rs.core")

x = Symbol('x')


def outcome(f: Callable[[], object]) -> str:
    """The answer as a string, the numbers of the dummies left out, or the
    name of the error."""
    try:
        r = f()
    except Exception as e:
        # (a part which is not ported must fail the test, not be skipped)
        return '%s: %s' % (type(e).__name__, e) if 'not ported' in str(e) else type(e).__name__
    s = 'None' if str(r) == 'NONE' else str(r)
    return re.sub(r'\b_?([a-zA-Z]+)_?\d+\b', r'\1', s)


def rust(kind: str, f: Expr, rootsum: Optional[bool] = None) -> object:
    arguments: list[object] = [Symbol(kind), f, x]
    if rootsum is not None:
        arguments.append(true if rootsum else false)
    answer: object = rc.logic_call('trager', arguments)
    return answer


# ---------------------------------------------------------------------------
# the antiderivatives and the reductions

#: elementary integrals: those of index n (the residue at infinity of
#: polynomials which are not palindromic refused some), with parameters
#: (refused before), and square roots with complex logarithms in real form
ELEMENTARY: list[str] = [
    '1/(x*(x**3 + 1)**(1/3))', '1/(x*(x**3 - 2)**(1/3))', '1/(x**3 + 1)**(1/3)', '1/(x*(x**4 + 1)**(1/4))',
    '1/(x*(x**2 + 1)**(1/3))', '1/(x**3 + 2)**(1/3)', 'x**3/(x**3 + 2)**(1/3)', '(2*x**3 + 3)**(-1/3)',
    'x/(2*x**3 - 3)**(2/3)', '1/((x**3 - 2)*(x**3 + 1)**(1/3))',
    '1/(x*(x**5 + 1)**(1/5))',
    'x/(x**3 - a)**(2/3)', '1/(x*(x**3 + a)**(1/3))', '(x**3 + a)**(-1/3)', 'x**3/(x**3 + a)**(1/3)',
    '1/(x*(x**4 + a)**(1/4))', '1/(x*(x**3 - a**2)**(1/3))', '1/(x*(a*x**3 + b)**(1/3))',
    'a/(x*(x**3 + 1)**(1/3))',
    '(x**2 - 1)/((x**2 + 1)*sqrt(x**4 + 1))', '1/((x**2 + 1)*sqrt(x**2 + 2))',
]

#: the verdict ``True`` (None before the round): residue divisors which are
#: not torsion, differentials of the first kind, poles at infinity, one orbit
#: of places when the field of all the residues is too large
NOT_ELEMENTARY: list[str] = [
    '1/(x*(x**3 + x + 1)**(1/3))', '1/((x - 2)*(x**3 + 1)**(1/3))', '1/((x**2 + 1)*(x**3 + 1)**(1/3))',
    '1/(x*(x**3 + x + 1)**(1/4))', '1/(x*(x**3 + 1)**(1/3)) + (x**3 + 1)**(1/3)/(x - 2)',
    '1/((x - a)*(x**3 + 1)**(1/3))', '(x**3 + a)**(1/3)/(x - 1)', '1/((x - b)*(x**3 + a)**(1/3))',
    '1/(x*(x**3 + a*x + 1)**(1/3))', 'x/(x**3 + a)**(1/3)', '(x**3 + a)**(-2/3)', '(x**3 + 1)**(-2/3)',
    '1/((x**2 - 2)*(x**3 + 1)**(1/3))', '1/((x**3 + x + 1)*(x**3 + 2)**(1/3))', '1/((x**2 + 2)*(x**3 + 1)**(1/3))',
]


@pytest.mark.parametrize('text', ELEMENTARY)
def test_elementary_integrals(text: str) -> None:
    f = parse(text)
    found = outcome(lambda: rust('antiderivative', f))
    assert found != 'None' and found == outcome(lambda: trager.trager_antiderivative(f, x))
    assert outcome(lambda: rust('nonelementary', f)) == 'False'


def test_an_arctangent_turned_over_within_a_time_limit() -> None:
    # whether the arctangent is turned over is asked to solveset within two
    # seconds: the Python does not end in that time and the Rust does, so the
    # two forms may differ by a constant
    f = parse('1/((x - 1)*(x**3 + 1)**(1/3))')
    answers = [outcome(lambda: rust('antiderivative', f)), outcome(lambda: trager.trager_antiderivative(f, x))]
    logarithms = [answer.split('*sqrt(3)*atan(')[0].rstrip('2**(/3)').rstrip(' +-') for answer in answers]
    assert logarithms[0] == logarithms[1] and 'I' not in answers[0]
    assert outcome(lambda: rust('nonelementary', f)) == 'False'


@pytest.mark.parametrize('text', NOT_ELEMENTARY)
def test_integrals_proved_not_elementary(text: str) -> None:
    f = parse(text)
    assert outcome(lambda: rust('nonelementary', f)) == 'True'
    assert outcome(lambda: rust('reduce', f)) == outcome(lambda: trager.trager_reduce(f, x))


# ---------------------------------------------------------------------------
# the form of the logarithmic part

#: residues which are the roots of polynomials of degree two, four and six
#: (binomials, an even quartic with two square roots, irreducible factors
#: which are multiples of one another), and rational ones
SUMMED: list[str] = [
    '1/((x**3 - 2)*sqrt(x**2 + 1))', '1/((x**3 + x + 1)*sqrt(x**2 + 1))', '1/((x**2 + 1)*sqrt(x**2 + 2))',
    '1/((x**2 - x - 1)*sqrt(x**2 + 1))', '1/((x**4 + 1)*sqrt(x**2 + 1))', '1/(x*sqrt(x**2 + 1))',
    '1/(x*(x**3 - x - 1)*sqrt(x**2 + 1))', '(2*x**2 + 1)/((x**2 + 1)*sqrt(x**4 + x**2 + 1))',
]


@pytest.mark.parametrize('text', SUMMED)
def test_form_of_the_logarithmic_part(text: str) -> None:
    f = parse(text)
    for rootsum in (None, True):
        assert outcome(lambda: rust('reduce', f, rootsum)) == outcome(lambda: trager.trager_reduce(f, x, rootsum))


@pytest.mark.parametrize('text', [SUMMED[2], SUMMED[3], SUMMED[5], SUMMED[7]])
def test_explicit_logarithms(text: str) -> None:
    f = parse(text)
    found = outcome(lambda: rust('reduce', f, False))
    assert 'RootSum' not in found and found == outcome(lambda: trager.trager_reduce(f, x, rootsum=False))


def test_a_complex_logarithm_in_real_form() -> None:
    # the bug: -I*log((-I*x + sqrt(x**4 + x**2 + 1))/(x**2 + 1))/2
    answer = rust('reduce', parse(SUMMED[7]))
    assert isinstance(answer, Tuple) and not answer.has(I)
    assert str(answer.args[0]) == '-atan(x/sqrt(x**4 + x**2 + 1))/2'


# ---------------------------------------------------------------------------
# the Jacobians of the superelliptic curves

CURVES: list[tuple[list[int], int]] = [
    ([1, 0, 0, 1], 2), ([1, 0, 0, 1], 3), ([1, 0, 1, 1], 3), ([2, -1, 0, 3], 3), ([1, 3, -2, 5], 3),
    ([1, 0, 2, -1, 0, 3], 2), ([1, 0, 0, 0, 1], 4), ([1, 0, 1, 1], 4), ([3, 0, 1], 5),
]

CYCLOTOMIC: list[Fraction] = [Fraction(1), Fraction(1), Fraction(1)]


def _tuple(values: list[Fraction]) -> Tuple:
    return Tuple(*[Rational(c.numerator, c.denominator) for c in values])


def _curve(name: str, *arguments: object) -> str:
    return outcome(lambda: rc.logic_call('superelliptic', [Symbol(name), *arguments]))


def _listed(values: Optional[list[int]]) -> str:
    return 'None' if values is None else str(Tuple(*[Integer(v) for v in values]))


@pytest.mark.parametrize('k', range(len(CURVES)))
def test_points_and_orders_of_jacobians(k: int) -> None:
    coefficients, n = CURVES[k]
    P = [Fraction(c) for c in coefficients]
    d = len(P) - 1
    assert _curve('genus', Integer(n), Integer(d)) == str(superelliptic.genus(n, d))
    for p in (5, 7, 11, 13):
        reduced = superelliptic.good_reduction(P, n, p)
        assert _curve('good_reduction', _tuple(P), Integer(n), Integer(p)) == _listed(reduced)
        if reduced is None:
            assert _curve('point_counts', _tuple(P), Integer(n), Integer(p), Integer(1)) == 'ValueError'
            continue
        counts = superelliptic.point_counts(P, n, p, 2)
        assert _curve('point_counts', _tuple(P), Integer(n), Integer(p), Integer(2)) == _listed(counts)
        L = superelliptic.l_polynomial(P, n, p)
        assert _curve('l_polynomial', _tuple(P), Integer(n), Integer(p)) == _listed(L)
        for f in (1, 2, 3):
            assert _curve('jacobian_order', Tuple(*[Integer(c) for c in L]), Integer(p),
                          Integer(f)) == str(superelliptic.jacobian_order(L, p, f))


@pytest.mark.parametrize('k', range(len(CURVES)))
def test_torsion_bounds(k: int) -> None:
    coefficients, n = CURVES[k]
    P = [Fraction(c) for c in coefficients]
    assert _curve('torsion_bound', _tuple(P), Integer(n)) == str(superelliptic.torsion_bound(P, n))
    assert _curve('torsion_bound', _tuple(P), Integer(n),
                  _tuple(CYCLOTOMIC)) == str(superelliptic.torsion_bound(P, n, CYCLOTOMIC))


def test_residue_degrees_and_orders() -> None:
    quartic = [Fraction(1), Fraction(0), Fraction(-1, 2), Fraction(1, 3), Fraction(5)]
    for minpoly in (CYCLOTOMIC, quartic):
        for p in (3, 5, 7, 11, 13, 17):
            assert _curve('residue_degree', _tuple(minpoly), Integer(p)) == str(superelliptic.residue_degree(minpoly, p))
        m, c = superelliptic.integral_minimal_polynomial(minpoly)
        assert _curve('integral_minimal_polynomial', _tuple(minpoly)) == str(
            Tuple(Tuple(*[Integer(a) for a in m]), Integer(c)))
    assert _curve('torsion_orders', Integer(144)) == _listed(superelliptic.torsion_orders(144))
