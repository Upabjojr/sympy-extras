"""Integration round 29 on general curves against its Rust port: the
torsion of the Jacobian by reduction modulo primes
(``integrals/curves_torsion``), the integrands with parameters
(``integrals/curves_parametric``), the logarithmic parts written as sums
over the roots (``integrals/logsums``) and the verdicts and forms of
``integrals/curves`` which use them. The cases are those of
``test_round29_T2`` and ``test_round29_T4``; those of
``test_round29_T4`` on ``trager_antiderivative`` belong to the tests of
Trager's integrator."""
from __future__ import annotations

import random
from collections.abc import Callable
from fractions import Fraction
from types import ModuleType
from typing import Optional, Union

import pytest

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, Tuple, add, mul
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.core.power import pow
from sympy_extras.functions import log, sqrt
from sympy_extras.integrals import curves, curves_torsion, logsums
from sympy_extras.integrals.curves_parametric import integrate_on_parametric_curve
from sympy_extras.polys.densebasic import dup_strip
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.polyclasses import DensePoly

from .conftest import load

Curve = list[list[Fraction]]

x = Symbol('x')
y = Symbol('y')
a = Symbol('a')
b = Symbol('b')
t = Symbol('t')
NONE = Symbol('NONE')

CURVES: dict[str, list[list[int]]] = {
    'cubic': [[1], [], [-1, 0, 0, -1]],
    'quintic': [[1], [], [-1, 0, 0, 0, -1, -1]],
    'quartic': [[1], [], [], [-1, 0, 0, 0, -1]],
    'fermat': [[1], [], [], [-1, 0, 0, -1]],
    # singular models: a node, a triple point, a leading coefficient in y
    'nodal': [[1], [], [-1, 0, 0, -1, 0, 0]],
    'triple': [[1], [], [], [-1, 0, 0, -1, 0, 0, 0]],
    'leading': [[1, 1], [2], [-1, 0, 0, -3]],
    'constants': [[1], [], [-2]],
}


@pytest.fixture
def rc() -> ModuleType:
    return load("sympy_extras_rs.core")


def the_curve(name: str) -> Curve:
    return [[Fraction(c) for c in p] for p in CURVES[name]]


def rationals(values: list[Fraction]) -> Tuple:
    return Tuple(*[Rational(q.numerator, q.denominator) for q in values])


def encoded(curve: Curve) -> Tuple:
    return Tuple(*[rationals(p) for p in curve])


def integers(values: list[int]) -> Tuple:
    return Tuple(*[Integer(n) for n in values])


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


# curves_torsion

@pytest.mark.parametrize("name", list(CURVES))
def test_class_numbers(rc: ModuleType, name: str) -> None:
    curve = the_curve(name)
    genus = {'quintic': 2, 'quartic': 3, 'constants': 0}.get(name, 1)
    for p in [2, 3, 5, 7, 11, 13, 17, 19]:
        if p**genus > 5000:
            continue

        def reduced() -> Basic:
            C = curves_torsion.reduce_curve(curve, p)
            if C is None:
                return NONE
            return Tuple(Integer(C.N), Integer(C.genus), integers(C.identity), integers(C.at_N))

        assert outcome(lambda: rc.logic_call('curves_torsion', [Symbol('reduce_curve'), encoded(curve), Integer(p)])
                       ) == outcome(reduced), p
        assert outcome(lambda: rc.logic_call('curves_torsion', [Symbol('class_number'), encoded(curve), Integer(p),
                                                                Integer(genus)])
                       ) == outcome(lambda: optional(curves_torsion.class_number(curve, p, genus))), p


@pytest.mark.parametrize("name,p,places", [('cubic', 7, 2), ('nodal', 7, 2), ('quintic', 5, 2), ('quartic', 5, 3),
                                           ('triple', 7, 1), ('leading', 11, 1)])
def test_places_and_l_polynomials(rc: ModuleType, name: str, p: int, places: int) -> None:
    curve = the_curve(name)
    C = curves_torsion.reduce_curve(curve, p)
    assert C is not None
    got = rc.logic_call('curves_torsion', [Symbol('l_polynomial'), encoded(curve), Integer(p)])
    assert got == integers(curves_torsion.l_polynomial(C))
    for k in range(1, places + 1):
        count = rc.logic_call('curves_torsion', [Symbol('rational_places'), encoded(curve), Integer(p), Integer(k)])
        assert count == Integer(curves_torsion.rational_places(C, curves_torsion.LogarithmField(p, k)))


def test_logarithm_fields(rc: ModuleType) -> None:
    for p, k in [(2, 1), (3, 1), (5, 2), (7, 3), (3, 4)]:
        F = curves_torsion.LogarithmField(p, k)
        rng = random.Random(p * 10 + k)
        for _ in range(40):
            u, v = rng.randrange(F.q), rng.randrange(F.q)
            got = rc.logic_call('curves_torsion', [Symbol('logarithms'), Integer(p), Integer(k), Integer(u),
                                                   Integer(v)])
            assert got == integers([F.q, F.add(u, v), F.sub(u, v), F.mul(u, v), F.neg(u)]), (p, k, u, v)


def test_bounds(rc: ModuleType) -> None:
    sqrt_minus_3 = [Fraction(1), Fraction(0), Fraction(3)]
    cases: list[tuple[str, int, Optional[list[Fraction]]]] = [
        ('cubic', 1, None), ('fermat', 1, None), ('fermat', 1, sqrt_minus_3), ('quintic', 2, None),
        ('fermat', 0, None)]
    for name, genus, minpoly in cases:
        curve = the_curve(name)
        field: Basic = NONE if minpoly is None else rationals(minpoly)
        got = rc.logic_call('curves_torsion', [Symbol('torsion_bound'), encoded(curve), Integer(genus), field])
        assert got == optional(curves_torsion.torsion_bound(curve, genus, minpoly)), (name, minpoly)
    for orders in [[(5, 6), (7, 12), (11, 12)], [(5, 25), (7, 5), (11, 10)], [(5, 10), (7, 21)], [(5, 6)]]:
        pairs = Tuple(*[integers([p, h]) for p, h in orders])
        assert outcome(lambda: rc.logic_call('curves_torsion', [Symbol('combined_bound'), pairs])
                       ) == outcome(lambda: Integer(curves_torsion.combined_bound(orders)))
    for poles in [[0, 2], [0, 1, 2, 1], [0, 0, 1], [0, 0], [0, 2, 3]]:
        got = rc.logic_call('curves_torsion', [Symbol('genus_of_orders'), integers(poles)])
        assert got == optional(curves_torsion.genus_of_orders(poles))
    for bound in [None, 1, 12, 9, 60]:
        got = rc.logic_call('curves_torsion', [Symbol('multiples'), optional(bound)])
        assert got == integers(curves._multiples_after_one(bound))


# logsums

RESIDUE_POLYNOMIALS: list[list[int]] = [
    [1, -3], [1, 0, 2], [9, 0, 3, 0, 1], [1, 0, 4, 0, 2], [961, 0, -279, 0, 28, 0, -1], [448, 0, -48, 0, 1],
    [1, 0, 1, 1], [1, 0, -2, 0, -1], [1, 0, 0, 0, 0, 0, 3], [-2, 0, 4, 0, -4], [1, 1, 1, 1, 1]]


def test_the_choice_of_the_form(rc: ModuleType) -> None:
    for coefficients in RESIDUE_POLYNOMIALS:
        T = [Fraction(c, 6) for c in coefficients]
        for choice in (None, True, False):
            got = rc.logic_call('logsums', [Symbol('explicit'), rationals(T), verdict(choice)])
            assert got == verdict(logsums.written_explicitly(T, choice)), (coefficients, choice)


def test_sums_over_the_roots(rc: ModuleType) -> None:
    w = sqrt(x**2 + 1)
    for coefficients in RESIDUE_POLYNOMIALS[2:]:
        T = [Fraction(c, 6) for c in coefficients]
        for argument in (x - t, add(w, mul(t**2, x))):
            got = rc.logic_call('logsums', [Symbol('logarithm_sum'), rationals(T), t, Rational(1, 2), argument])
            assert str(got) == str(logsums.logarithm_sum(T, t, Rational(1, 2), argument)), (coefficients, argument)


def test_traces_and_scalings(rc: ModuleType) -> None:
    rng = random.Random(29)
    for coefficients in ([1, 0, -2], [1, 0, 1, 1], [2, 0, 1, 1], [448, 0, -48, 0, 1]):
        T = [Fraction(c) for c in coefficients]
        K = logsums.root_field(T, t)

        def element() -> list[Fraction]:
            return dup_strip([Fraction(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(K.degree)], QQ)

        for _ in range(3):
            A = [element() for _ in range(2)]
            B = [K.one] + [element() for _ in range(2)]
            PA, PB = DensePoly(A, K, x), DensePoly(B, K, x)
            numerator, denominator = logsums.trace_of_fraction(PA, PB, K)
            got = rc.logic_call('logsums', [Symbol('trace'), rationals(T), t, encoded(PA.rep), encoded(PB.rep), x])
            assert got == Tuple(numerator.to_expr(), denominator.to_expr())
            assert numerator.domain == QQ
            C = DensePoly([element() for _ in range(3)], K, x)
            scaled = logsums.smallest_scaling([PA, C], K)
            got = rc.logic_call('logsums', [Symbol('scaling'), rationals(T), t,
                                            Tuple(encoded(PA.rep), encoded(C.rep)), x])
            assert got == Tuple(*[logsums.poly_expr(q, t) for q in scaled])


# curves: the torsion test and the sums over the conjugates

def cube_root(e: Expr) -> Expr:
    return pow(e, Rational(1, 3))


INTEGRANDS: list[Expr] = [
    # a divisor which is not torsion: undecided before the reductions
    1/((x - 2)*cube_root(x**3 + 1)),
    1/(x*cube_root(x**3 + 1)), 1/(x*sqrt(1 - x**3)), cube_root(x**3 + 2)/x,
    # a field of the residues of degree eight without an expression
    sqrt(x**2 + 1)/(x**4 + 1),
    # residues in the field of a binomial, explicit
    1/((x**3 - 2)*cube_root(x**3 + 1)),
    # a remainder over a quadratic field
    1/((x**2 + x + 1)*sqrt(x**3 + 2)),
    1/((x**2 + 1)*sqrt(x**2 + 2)),
]


@pytest.mark.parametrize("index", range(len(INTEGRANDS)))
@pytest.mark.parametrize("rootsum", [None, True, False])
def test_forms_on_a_curve(rc: ModuleType, index: int, rootsum: Optional[bool]) -> None:
    f = INTEGRANDS[index]

    def expected() -> Basic:
        with logsums.rootsum_form(rootsum):
            result = curves.integrate_on_curve(f, x)
            value = Integer(0) if result.nonelementary is None else verdict(result.nonelementary)
            return Tuple(result.elementary_part(), result.remainder_expr(), value,
                         Integer(result.residue_field.degree), verdict(result.summed()))

    assert outcome(lambda: rc.logic_call('curve_integrate', [f, x, verdict(rootsum)])) == outcome(expected)


@pytest.mark.parametrize("index", range(len(INTEGRANDS)))
def test_public_functions(rc: ModuleType, index: int) -> None:
    f = INTEGRANDS[index]
    assert rc.logic_call('curves', [Symbol('nonelementary'), f, x]
                         ) == verdict(curves.is_nonelementary_on_curve(f, x))
    # (the explicit form of a generator without expression: no answer, and
    # no ValueError)
    F = curves.curve_antiderivative(f, x, rootsum=False)
    got = rc.logic_call('curves', [Symbol('antiderivative'), f, x, false])
    assert str(got) == str(NONE if F is None else F)
    found = curves.curve_reduce(f, x, rootsum=False)
    got = rc.logic_call('curves', [Symbol('reduce'), f, x, false])
    assert str(got) == str(NONE if found is None else Tuple(*found))


# curves_parametric

real_a = Symbol('a', positive=True)

PARAMETRIC: list[Expr] = [
    1/(sqrt(x + a) + sqrt(x - a)), x**2/cube_root(x**3 + a),
    cube_root(x**3 + a)/x**2, pow(x**3 + a, Rational(2, 3))/x**3, sqrt(a*x**2 + x),
    x/pow(x**4 + a, Rational(1, 4)), cube_root(x**2 - a),
    # refused: a radical of the parameter alone, constants larger than Q(a),
    # no radical
    sqrt(a)*sqrt(x), sqrt(a*x**2)/(x + 1), a/(x + 1),
    # the torsion at a specialisation
    1/((x - a)*cube_root(x**3 + 1)), x/((x - a)*cube_root(x**3 + 1)),
    a/(x*cube_root(x**3 + 1)), (x + a)/(x*cube_root(x**3 + 1)),
    # two parameters, one with an assumption
    cube_root(x**2 - a*b), b/((x - a)*sqrt(x**3 + 1)), cube_root(x**2 - real_a), 1/(sqrt(x) + sqrt(x + real_a)),
]


@pytest.mark.parametrize("index", range(len(PARAMETRIC)))
def test_parametric_integrands(rc: ModuleType, index: int) -> None:
    f = PARAMETRIC[index]

    def expected() -> Basic:
        result = integrate_on_parametric_curve(f, x)
        A = result.integrand
        rule: dict[Basic, Basic] = {A.y: y}
        return Tuple(result.elementary_part(), result.remainder_expr(), verdict(result.nonelementary),
                     Symbol(result.reason), A.curve.xreplace(rule), Tuple(*A.parameters))

    def got() -> Basic:
        F, h, value, reason, curve, y_, parameters = rc.logic_call('curves', [Symbol('parametric'), f, x]).args
        return Tuple(F, h, value, reason, curve.xreplace({y_: y}), parameters)

    assert outcome(got) == outcome(expected)
    assert rc.logic_call('curves', [Symbol('nonelementary'), f, x]
                         ) == verdict(curves.is_nonelementary_on_curve(f, x))
    F = curves.curve_antiderivative(f, x)
    assert rc.logic_call('curves', [Symbol('antiderivative'), f, x]) == (NONE if F is None else F)
    found = curves.curve_reduce(f, x)
    assert rc.logic_call('curves', [Symbol('reduce'), f, x]) == (NONE if found is None else Tuple(*found))


def test_the_antiderivatives_of_rust_differentiate_back(rc: ModuleType) -> None:
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core.function import diff
    for f in [PARAMETRIC[0], PARAMETRIC[1], INTEGRANDS[4]]:
        F = rc.logic_call('curves', [Symbol('antiderivative'), f, x])
        assert isinstance(F, Expr) and F != NONE
        for point in (Rational(5, 2), Rational(1, 2) + I):
            value = reliable_complex(diff(F, x) - f, 20, {x: point, a: Rational(3, 2)})
            assert value is not None and abs(value) < 1e-15, (f, point)


def test_logarithm_sum_of_a_symbolic_scale_is_refused(rc: ModuleType) -> None:
    with pytest.raises(TypeError):
        rc.logic_call('logsums', [Symbol('logarithm_sum'), integers([1, 0, 1, 1]), t, a, log(x - t)])
