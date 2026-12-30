"""Integration round 30 on general curves against its Rust port: the
torsion of the Jacobian over number fields of any residue degree
(``integrals/curves_torsion``), the logarithms per class of conjugate
residues and their real form (``integrals/curves_logarithms``,
``integrals/logsums``) and the logarithmic part with symbolic parameters
(``integrals/curves_parametric_logs``). The cases are those of
``test_round30_TG`` and ``test_round30_TP`` and of the tests of round 29
which round 30 changed; those of ``test_round30_TG`` on the Puiseux
expansions and on ``trager_antiderivative`` belong to the tests of
Trager's integrator (the general curve takes minutes on
1/((x**3 + x + 1)*sqrt(x**3 + 1)))."""
from __future__ import annotations

import random
from collections.abc import Callable
from fractions import Fraction
from types import ModuleType
from typing import Optional, TypeVar, Union

import pytest

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Dummy, Expr, I, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import diff
from sympy_extras.core.logic import false, true
from sympy_extras.core.power import pow
from sympy_extras.functions import log, sqrt
from sympy_extras.integrals import curves, curves_logarithms, curves_torsion, logsums
from sympy_extras.integrals.curves_parametric import (ParametricIntegrand, _regular_integer, _Transformed,
                                                      integrate_on_parametric_curve)
from sympy_extras.integrals.curves_parametric_logs import LogarithmicPart, logarithmic_part, splitting_field
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.functionfields import Element, FunctionField

from .conftest import load

T = TypeVar('T')

x = Symbol('x')
y = Symbol('y')
a = Symbol('a')
b = Symbol('b')
NONE = Symbol('NONE')

#: y^2 = x^3 + 1
CUBIC = [[1], [], [-1, 0, 0, -1]]
#: y^2 = x^5 + x + 1 (genus two)
QUINTIC = [[1], [], [-1, 0, 0, 0, -1, -1]]
#: the minimal polynomial of a residue of 1/((x**3 + x + 1)*sqrt(x**3 + 1))
RESIDUES = [Fraction(1), Fraction(0), Fraction(-4, 31), Fraction(0), Fraction(-27, 961), Fraction(0), Fraction(-1, 961)]
#: the minimal polynomial in y of sqrt(x + 1) + x**(1/4)
RADICAL_SUM = [[1], [], [-4, -4], [], [6, 10, 6], [], [-4, -24, -24, -4], [], [1, 2, 3, 2, 1]]


@pytest.fixture
def rc() -> ModuleType:
    return load("sympy_extras_rs.core")


def rationals(values: list[Fraction]) -> Tuple:
    return Tuple(*[Rational(q.numerator, q.denominator) for q in values])


def encoded(curve: list[list[int]]) -> Tuple:
    return Tuple(*[integers(p) for p in curve])


def integers(values: list[int]) -> Tuple:
    return Tuple(*[Integer(n) for n in values])


def fractions(values: list[int]) -> list[Fraction]:
    return [Fraction(n) for n in values]


def optional(n: Optional[int]) -> Basic:
    return NONE if n is None else Integer(n)


def verdict(v: Optional[bool]) -> Basic:
    return NONE if v is None else (true if v else false)


def outcome(f: Callable[[], Union[Basic, str]]) -> str:
    """The printed result, or the class of the exception; a port gap
    fails."""
    try:
        return str(f())
    except NotImplementedError as error:
        assert 'not ported' not in str(error), str(error)
        return 'NotImplementedError'
    except (ArithmeticError, ValueError) as error:
        return type(error).__name__


def vanishes(e: Expr, values: dict[Symbol, Expr]) -> None:
    checked = 0
    for point in [Rational(5, 2), Rational(-7, 3), Rational(1, 3) + I/2, Rational(-7, 5) + 2*I]:
        value = reliable_complex(e, 30, {x: point, **values})
        if value is not None:
            assert abs(value) < 1e-15, (e, point, value)
            checked += 1
    assert checked > 0, e


# curves_torsion

def test_class_numbers_over_extensions(rc: ModuleType) -> None:
    for curve, genus, primes in [(CUBIC, 1, [5, 7, 11, 13]), (QUINTIC, 2, [5, 11])]:
        for p in primes:
            for f in [1, 2, 3]:
                got = rc.logic_call('curves_torsion', [Symbol('class_number'), encoded(curve), Integer(p),
                                                       Integer(genus), Integer(f)])
                assert got == optional(curves_torsion.class_number([fractions(q) for q in curve], p, genus, f))
    for f in range(1, 7):
        got = rc.logic_call('curves_torsion', [Symbol('jacobian_order'), integers([1, 4, 7]), Integer(f)])
        assert got == Integer(curves_torsion.jacobian_order([1, 4, 7], 7, f))


def test_residue_degrees(rc: ModuleType) -> None:
    def agree(minpoly: Optional[list[Fraction]], p: int) -> None:
        field: Basic = NONE if minpoly is None else rationals(minpoly)
        got = rc.logic_call('curves_torsion', [Symbol('residue_degree'), field, Integer(p)])
        assert got == optional(curves_torsion.residue_degree(minpoly, p)), (minpoly, p)

    rng = random.Random(7)
    for _ in range(60):
        minpoly = [Fraction(1)] + [Fraction(rng.randint(-9, 9)) for _ in range(rng.randint(2, 6))]
        for p in [3, 5, 7, 11]:
            agree(minpoly, p)
    for p in [3, 5, 7]:
        agree(fractions([1, 1, 1]), p)
        agree(RESIDUES, p)
    agree(None, 5)
    agree(fractions([2, 1]), 5)
    agree([Fraction(1), Fraction(0), Fraction(-1, 2)], 3)


def test_torsion_bounds_over_number_fields(rc: ModuleType) -> None:
    got = rc.logic_call('curves_torsion', [Symbol('torsion_bound'), encoded(CUBIC), Integer(1), rationals(RESIDUES)])
    assert got == Integer(6)
    cases: list[tuple[list[int], Optional[list[Fraction]]]] = [
        ([1, 0, 0, 1], RESIDUES), ([1, 0, 1], RESIDUES), ([1, -2, 1, 0], None), ([1, 0, 0, 1], None),
        ([1, 0, 0, 0, 1], None), ([1, 0, 0, 0, 1, 1], None)]
    for radicand, minpoly in cases:
        field: Basic = NONE if minpoly is None else rationals(minpoly)
        got = rc.logic_call('curves_torsion', [Symbol('square_root_torsion_bound'), integers(radicand), field])
        assert got == optional(curves_torsion.square_root_torsion_bound(fractions(radicand), minpoly)), radicand
    for n in [1, 6, 12, 9, 60]:
        got = rc.logic_call('curves_torsion', [Symbol('torsion_divisors'), Integer(n)])
        assert got == integers(curves_torsion.torsion_divisors(n))


def test_isolated_roots(rc: ModuleType) -> None:
    trace_zero, trace_one = fractions([1, 0, -1, -1]), fractions([1, -1, 0, -1])
    cases = [(trace_zero, [trace_zero]), (trace_one, [trace_one]), (trace_one, [trace_one, fractions([1, -1])]),
             (RESIDUES, [RESIDUES]), (fractions([1, 0, -2]), [fractions([1, 0, -2])])]
    for polynomial, polynomials in cases:
        got = rc.logic_call('curves_torsion', [Symbol('isolated_root'), rationals(polynomial),
                                               Tuple(*[rationals(p) for p in polynomials])])
        assert got == verdict(curves_torsion.isolated_root(polynomial, polynomials)), polynomial


def test_normal_bases(rc: ModuleType) -> None:
    models = [CUBIC, RADICAL_SUM, [[1], [], [], [-1, 0, 0, 0, -1]], [[1], [], [], [], [1, 0, 0, 0, -1]],
              [[1], [], [-1, 0], [-1, 0, 0, 0, 0, 2]], [[1], [], [-1, 0, 0, 0, 0, -1, -1]]]

    def shown(basis: list[Element[T]], orders: list[int], numbers: Callable[[list[T]], Tuple]) -> Tuple:
        return Tuple(Tuple(*[Tuple(*[Tuple(numbers(c.numer), numbers(c.denom)) for c in w.coefficients])
                             for w in basis]), integers(orders))

    K = FiniteField(101)
    for model in models:
        E = FunctionField([fractions(p) for p in model], x, y, QQ)
        got = rc.logic_call('curves_torsion', [Symbol('normal_basis'), encoded(model), Integer(0)])
        basis, orders = curves_torsion.normal_basis_of(E)
        assert got == shown(basis, orders, rationals), model
        E_p = FunctionField([[c % 101 for c in p] for p in model], x, y, K)
        got = rc.logic_call('curves_torsion', [Symbol('normal_basis'), encoded(model), Integer(101)])
        basis_p, orders_p = curves_torsion.normal_basis_of(E_p)
        assert got == shown(basis_p, orders_p, integers), model


# logsums and curves_logarithms: the real form

def test_normal_radicals(rc: ModuleType) -> None:
    third = Rational(1, 3)
    for e in [pow(Integer(18), third)*x/6 + pow(Integer(2), third)*pow(Integer(3), Rational(2, 3))*x/3,
              pow(Integer(12), third) + sqrt(6)*x, sqrt(2)*x + 1, x]:
        assert rc.logic_call('logsums', [Symbol('normal_radicals'), e]) == logsums.normal_radicals(e)


def test_real_logarithms(rc: ModuleType) -> None:
    X, W = Dummy('x', real=True), Dummy('w', real=True)
    base = X**2 + 2
    original = sqrt(x**2 + 2)
    real = logsums.RealRadicals(x, X, [(W, base, 2, original)])
    rows = Tuple(Tuple(W, base, Integer(2), original))
    for c, U, V in [(I/2, 1 - I*X*W, X**2 + 1), (Rational(1, 2) + I/3, X + I*W, W - I), (Integer(1), X + W, X),
                    (I, X*W + I*(X**2 + 1), Integer(1))]:
        expected = logsums.real_logarithm(c, U, V, real)
        got = rc.logic_call('logsums', [Symbol('real_logarithm'), c, U, V, x, X, rows])
        assert str(got) == str(NONE if expected is None else expected), (c, U, V)


def test_combined_logarithms(rc: ModuleType) -> None:
    w = sqrt(x**2 + 1)
    for e in [log(x + w)/2 - log(x - 1)/2 + x, sqrt(2)*log(x + w) - sqrt(2)*log(w - x), log(x)/3 + log(x + 1)/6,
              a*log(x) + a*log(x + 1), x + 1]:
        assert str(rc.logic_call('curves', [Symbol('combined_logarithms'), e])
                   ) == str(curves_logarithms.combined_logarithms(e)), e


RATIONAL_INTEGRANDS: list[Expr] = [
    # a field of the residues of degree eight: a sum per class of residues
    sqrt(x**2 + 1)/(x**4 + 1),
    # complex residues of a real integrand: an arctangent
    1/((x**2 + 1)*sqrt(x**2 + 2)),
    sqrt(1 - sqrt(x))/(x**2 - 1),
    1/((x**3 - 2)*pow(x**3 + 1, Rational(1, 3))),
    pow(x**3 + 2, Rational(1, 3))/x,
]


@pytest.mark.parametrize("index", range(len(RATIONAL_INTEGRANDS)))
@pytest.mark.parametrize("rootsum", [None, True, False])
def test_logarithms_per_class_of_residues(rc: ModuleType, index: int, rootsum: Optional[bool]) -> None:
    f = RATIONAL_INTEGRANDS[index]

    def expected() -> Basic:
        with logsums.rootsum_form(rootsum):
            result = curves.integrate_on_curve(f, x)
            value = Integer(0) if result.nonelementary is None else verdict(result.nonelementary)
            return Tuple(result.elementary_part(), result.remainder_expr(), value,
                         Integer(result.residue_field.degree), verdict(result.summed()))

    assert outcome(lambda: rc.logic_call('curve_integrate', [f, x, verdict(rootsum)])) == outcome(expected)


def test_forced_explicit_form_in_radicals(rc: ModuleType) -> None:
    # no answer before round 30
    f = RATIONAL_INTEGRANDS[0]
    F = rc.logic_call('curves', [Symbol('antiderivative'), f, x, false])
    assert isinstance(F, Expr) and F != NONE and 'RootSum' not in str(F)
    vanishes(diff(F, x) - f, {})


def test_sum_of_radicals(rc: ModuleType) -> None:
    # not elementary before round 30: the scale lost by the Puiseux
    # expansions above infinity (polys/puiseux, whose correction this needs)
    f = 1/(sqrt(x + 1) + pow(x, Rational(1, 4)))
    assert rc.logic_call('curves', [Symbol('nonelementary'), f, x]) == false
    F = rc.logic_call('curves', [Symbol('antiderivative'), f, x])
    assert isinstance(F, Expr) and F != NONE
    vanishes(diff(F, x) - f, {})


# curves_parametric_logs

def test_splitting_fields(rc: ModuleType) -> None:
    C = SparseFractionField(RationalPolynomialRing(('a',)))
    polynomials: list[list[Expr]] = [
        [Integer(1), Integer(0), -a**2 - 1], [Integer(1), Integer(0), Integer(0), -a], [Integer(1), a, Integer(1)],
        [Integer(1), Integer(0), Integer(0), -a**4/(a + 1)], [Integer(1), Integer(0), -2*a, Integer(0), a**2 - 1],
        [Integer(1), -a],
    ]
    for polynomial in polynomials:
        field, roots = splitting_field([C.from_expr(c) for c in polynomial], C)
        shown = [field.expression(r) for r in roots]
        got = rc.logic_call('curves', [Symbol('splitting_field'), Tuple(*polynomial), Tuple(a)])
        assert str(got) == str(Tuple(Integer(field.degree), Tuple(*[NONE if e is None else e for e in shown]))
                               ), polynomial


def cube_root(e: Expr) -> Expr:
    return pow(e, Rational(1, 3))


PARAMETRIC: list[Expr] = [
    # genus zero
    1/((x - a)*sqrt(x**2 + 1)), 1/(x*sqrt(x**2 + a)), 1/((x - a)*sqrt(x**2 + b)), sqrt(a*x**2 + x),
    # genus one, torsion
    x/((x**2 - a)*sqrt(x**4 + 1)), 1/(x*cube_root(x**3 + a)), cube_root(x**3 + a)/x**2,
    pow(x**3 + a, Rational(2, 3))/x**3, a/(x*cube_root(x**3 + 1)), (x + a)/(x*cube_root(x**3 + 1)),
    # not torsion
    1/((x - a)*sqrt(x**3 + 1)), x/((x - a)*cube_root(x**3 + 1)), 1/((x - 1)*sqrt(x**3 + a)),
    # a differential of the first kind
    cube_root(x**2 - a),
]


@pytest.mark.parametrize("index", range(len(PARAMETRIC)))
def test_parametric_integrals(rc: ModuleType, index: int) -> None:
    f = PARAMETRIC[index]

    def expected() -> Basic:
        result = integrate_on_parametric_curve(f, x)
        return Tuple(result.elementary_part(), result.remainder_expr(), verdict(result.nonelementary),
                     Symbol(result.reason))

    def got() -> Basic:
        return Tuple(*rc.logic_call('curves', [Symbol('parametric'), f, x]).args[:4])

    assert outcome(got) == outcome(expected)

    def hermite() -> Basic:
        result = integrate_on_parametric_curve(f, x)
        return Tuple(result.hermite_part(), result.hermite_remainder_expr())

    assert outcome(lambda: rc.logic_call('curves', [Symbol('parametric_hermite'), f, x])) == outcome(hermite)
    assert rc.logic_call('curves', [Symbol('nonelementary'), f, x]
                         ) == verdict(curves.is_nonelementary_on_curve(f, x))
    F = curves.curve_antiderivative(f, x)
    assert str(rc.logic_call('curves', [Symbol('antiderivative'), f, x])) == str(NONE if F is None else F)
    found = curves.curve_reduce(f, x)
    assert str(rc.logic_call('curves', [Symbol('reduce'), f, x])) == str(NONE if found is None else Tuple(*found))


def alone(f: Expr) -> LogarithmicPart:
    """The logarithmic part itself, without the criteria around it."""
    integrand = ParametricIntegrand(f, x)
    transformed = _Transformed(integrand, _regular_integer(integrand))
    E = transformed.field
    basis = E.normal_basis()
    orders = E.pole_orders_at_infinity(basis)
    _, A, D = curves._hermite_steps(E, basis, transformed.integrand_element)
    return logarithmic_part(E, basis, orders, A, D, curves._combination(E, A, D, basis), integrand.curve_coefficients)


@pytest.mark.parametrize("index", [0, 4, 5, 10, 11, 12])
def test_the_logarithmic_part_alone(rc: ModuleType, index: int) -> None:
    f = PARAMETRIC[index]
    part = alone(f)
    got = rc.logic_call('curves', [Symbol('logarithmic_part'), f, x])
    degree = NONE if part.field is None else Integer(part.field.degree)
    assert got == Tuple(verdict(part.nonelementary), Symbol(part.reason), degree, Integer(len(part.terms)))


def test_the_antiderivatives_of_rust_differentiate_back(rc: ModuleType) -> None:
    for index in [0, 1, 2, 4, 5, 6]:
        f = PARAMETRIC[index]
        F = rc.logic_call('curves', [Symbol('antiderivative'), f, x])
        assert isinstance(F, Expr) and F != NONE, f
        for value in [Rational(3, 2), Rational(-2), Rational(1, 2) + I]:
            vanishes(diff(F, x) - f, {a: value, b: value + 1})
