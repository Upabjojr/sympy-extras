"""Integration round 32 in the Rust port against the Python: elliptic
integrals with parameters (task EL), Trager's algorithm on curves (task TR)
and the hooks of ``indefinite.py`` and ``definite.py``, on the inputs of the
regression tests ``integrals/tests/test_round32_EL.py``,
``test_round32_TR.py``, ``test_round32_hooks.py`` and of the changed cases of
``test_trager.py`` and ``test_trager_native.py``. The Python tests which
check an antiderivative (by its derivative and by quadrature) are run with
the functions of the port too."""
from __future__ import annotations

import random
import re
from fractions import Fraction
from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras.core import I, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.relational import gt, lt
from sympy_extras.functions import (Abs, acosh, asin, asinh, atan, cos, exp, hermite, log, polylog, sin,
                                    sqrt)
from sympy_extras.integrals._ellipticfractions import (Bound, constant_field, rational_between, real_roots_between,
                                                       region_sign)
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative, elliptic_by_parts
from sympy_extras.integrals.indefinite import indefinite_integral, verified_antiderivative
from sympy_extras.integrals.superelliptic import good_reduction
from sympy_extras.integrals.tests import test_round32_EL as known_elliptic
from sympy_extras.integrals.tests import test_round32_TR as known_curves
from sympy_extras.integrals.trager import (is_nonelementary_algebraic, rootsum_antiderivative, trager_antiderivative,
                                           trager_reduce)
from sympy_extras.ntheory.primetest import isprime
from sympy_extras.polys.numberfields.qqbar import Algebraic

from .conftest import load

rc = load("sympy_extras_rs.core")
x, z, t = Symbol('x'), Symbol('z'), Symbol('t')
a, b, c, k, p = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('k'), Symbol('p')
NONE: Final[Symbol] = Symbol('NONE')
R = Rational


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, operation: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, [Symbol(operation), *args])
    assert isinstance(found, Basic)
    return found


def _or_none(found: Optional[Expr]) -> Basic:
    return NONE if found is None else found


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


# ---------------------------------------------------------------------------
# signs on an interval with algebraic ends

#: an end of an interval: ``None``, a rational number, or ``(q, n)`` for the
#: real root ``q**(1/n)``
End = Union[None, int, tuple[int, int]]


def _bound(end: End) -> Bound:
    if end is None:
        return None
    if isinstance(end, int):
        return Algebraic.from_rational(end)
    return Algebraic.from_rational(end[0]).nth_root(end[1])


def _encoded(end: End) -> Basic:
    if end is None:
        return NONE
    if isinstance(end, int):
        return Integer(end)
    return Tuple(Integer(end[0]), Integer(end[1]))


def _points(points: Sequence[Algebraic]) -> Basic:
    return Tuple(*[Symbol(repr(point)) for point in points])


A = Symbol('A')
SIGNS: Final[list[tuple[Expr, End, End, list[tuple[Symbol, Expr]]]]] = [
    (a**2 - 8, None, None, []), (a**2 - 8, (8, 2), None, []), (1/(a - 1), 0, 2, []),
    (a**2 - 4, None, None, []), (a**2 - 4, 2, None, []), ((a - 1)**2, None, None, []),
    (a**3 - 2, 0, (3, 2), []), (a**3 - 2, (2, 3), None, []), ((a**2 - 2)*(a**2 - 3), (2, 2), 2, []),
    (a - a, None, None, []), (a, 2, 1, []), (exp(a), None, None, []),
    (A - 2, 0, None, [(A, a)]), (A - a, 0, None, [(A, a**2 + 1)]), (A + a, None, (5, 2), [(A, a**2 - a + 1)])]


@pytest.mark.parametrize('case', range(len(SIGNS)))
def test_signs_with_algebraic_ends(case: int) -> None:
    e, lower, upper, squares = SIGNS[case]

    def python() -> Basic:
        sign, points = region_sign(e, a, _bound(lower), _bound(upper), squares)
        return Tuple(NONE if sign is None else Integer(sign), _points(points))
    pairs = Tuple(*[Tuple(symbol, square) for symbol, square in squares])
    # (the second time from the table of the known signs)
    for _ in range(2):
        _agree(lambda: _call('ellipticfractions', 'region_sign', e, a, _encoded(lower), _encoded(upper), pairs), python)


ENDS: Final[list[tuple[End, End]]] = [
    (None, None), (2, None), (None, -2), (-2, 2), ((2, 2), 2), ((2, 3), (2, 2)), (0, (2, 5)), (-3, 0),
    ((99, 2), (100, 2)), ((2, 2), None), (None, (7, 3))]


@pytest.mark.parametrize('case', range(len(ENDS)))
def test_rational_numbers_and_roots_inside_an_interval(case: int) -> None:
    lower, upper = ENDS[case]

    def inside() -> Basic:
        q = rational_between(_bound(lower), _bound(upper))
        return Rational(q.numerator, q.denominator)
    _agree(lambda: _call('ellipticfractions', 'rational_between', _encoded(lower), _encoded(upper)), inside)
    polynomials = [[1, 0, -2], [2, 0, -4, 0], [3, 1], [1, 0, 0, -2, 1], [5], [-1, 0, 0, 3]]
    encoded = Tuple(*[Tuple(*[Integer(v) for v in f]) for f in polynomials])
    _agree(lambda: _call('ellipticfractions', 'real_roots', encoded, _encoded(lower), _encoded(upper)),
           lambda: _points(real_roots_between([[Fraction(v) for v in f] for f in polynomials],
                                              _bound(lower), _bound(upper))))


def test_radicals_reduced_over_several_parameters() -> None:
    B = Symbol('B')
    squares = [(A, a), (B, a + b)]
    for e in [A**2 - a, (A*B)**2 - a*(a + b), 1/(A + B), (A**3 + b)/(B - 1), (B**2 - b)/A]:
        def python() -> Basic:
            return constant_field([e], [x], dict(squares), reduced=True).normal(e)
        found = _agree(lambda: _call('ellipticfractions', 'reduced', Tuple(e), Tuple(x),
                                     Tuple(*[Tuple(s, v) for s, v in squares]), Tuple(), e), python)
        if e == A**2 - a:
            assert found == '0'


# ---------------------------------------------------------------------------
# elliptic integrals with parameters (test_round32_EL.py)

def _facts(assumptions: object) -> list[Boolean]:
    if assumptions is None:
        return []
    if isinstance(assumptions, Boolean):
        return [assumptions]
    assert isinstance(assumptions, list)
    return [item for item in assumptions if isinstance(item, Boolean)]


def _found(value: Basic) -> Optional[Expr]:
    if value == NONE:
        return None
    assert isinstance(value, Expr)
    return value


def rust_elliptic(f: Expr, x: Symbol, assumptions: object = None) -> Optional[Expr]:
    """``elliptic_antiderivative`` of the port."""
    return _found(_call('elliptic', 'indefinite', f, x, Tuple(*_facts(assumptions))))


def rust_by_parts(f: Expr, x: Symbol, assumptions: object = None) -> Optional[Expr]:
    """``elliptic_by_parts`` of the port."""
    return _found(_call('elliptic', 'by_parts', f, x, Tuple(*_facts(assumptions))))


KNOWN_ELLIPTIC: Final[list[Callable[[], None]]] = [
    known_elliptic.test_cubic_with_the_cube_root_of_a_parameter,
    known_elliptic.test_biquadratic_quartic_in_a_parameter,
    known_elliptic.test_irrational_ends_of_the_regions,
    known_elliptic.test_modulus_in_a_parameter_with_two_roots,
    known_elliptic.test_regions_inside_the_assumptions,
    known_elliptic.test_elementary_with_a_cube_root_parameter,
    known_elliptic.test_two_parameters_in_pairs_of_roots,
    known_elliptic.test_two_parameters_in_three_real_roots,
    known_elliptic.test_inverse_function_by_parts,
    known_elliptic.test_complex_poles_in_a_parameter,
    known_elliptic.test_parameter_values_put_in_the_answers,
]


@pytest.mark.parametrize('test', KNOWN_ELLIPTIC, ids=[f.__name__[5:] for f in KNOWN_ELLIPTIC])
def test_known_elliptic(test: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_elliptic, 'elliptic_antiderivative', rust_elliptic)
    monkeypatch.setattr(known_elliptic, 'elliptic_by_parts', rust_by_parts)
    test()


ELLIPTIC: Final[list[tuple[Expr, list[Boolean]]]] = [
    (1/sqrt(x**3 + c), []), (x**2/sqrt(x**3 + c), []), (1/sqrt(x**3 + 2*c - 1), []), (1/sqrt(x**3 + c), [gt(c, 0)]),
    (1/sqrt(x**4 + a*x**2 + 1), []), (1/sqrt(x**4 + a*x**2 + 2), []), (1/sqrt(x**4 + a*x**2 + 1), [gt(a, 0)]),
    (sqrt(1 - k**2*x**2)/sqrt(1 - x**2), []), (1/sqrt((x**2 + 1)*(x**2 + a)), []),
    (1/((x**2 + p)*sqrt(x**3 + 1)), [gt(p, 0)]), (1/((x**2 + p)*sqrt(x**3 + 1)), [lt(p, -8)]),
    (1/sqrt((x**2 + a)*(x**2 + b)), []), (1/sqrt(x*(x - a)*(x - b)), []),
    # several square roots with the same sign on both sides of infinity
    (sqrt((1 - x**2)/(4 - x**2)), []), (1/(sqrt(x)*sqrt(x**2 - 1)), []),
    # refused
    (1/sqrt(x**5 + a), []), (1/sqrt(x**3 + a*x + 1), []), (1/sqrt(x**2 + a), [])]


@pytest.mark.parametrize('case', range(len(ELLIPTIC)))
def test_elliptic_antiderivatives(case: int) -> None:
    f, facts = ELLIPTIC[case]
    if f == 1/sqrt((x**2 + a)*(x**2 + b)):
        # the form of the case b = 0 depends on the earlier calls, in Python as in Rust (two logarithms in sqrt(1/a) or
        # one in sqrt(a)): that one by the values of its increments, the others as they are written
        ours, theirs = rust_elliptic(f, x, facts), elliptic_antiderivative(f, x, facts)
        assert ours is not None and theirs is not None and len(ours.args) == len(theirs.args)
        assert [str(piece) for piece in ours.args[1:]] == [str(piece) for piece in theirs.args[1:]]
        assert ours.args[0].args[1] == theirs.args[0].args[1]
        increments: list[complex] = []
        for F in (ours, theirs):
            values = [complex(as_expr(F.subs({b: Integer(0), a: Integer(2)}).subs(x, Rational(n, 2))).evalf(30))
                      for n in (3, 7)]
            increments.append(values[1] - values[0])
        assert abs(increments[0] - increments[1]) < 1e-12
        return
    found = _agree(lambda: _or_none(rust_elliptic(f, x, facts)), lambda: _or_none(elliptic_antiderivative(f, x, facts)))
    assert (found == 'NONE') == (case >= len(ELLIPTIC) - 3)


BY_PARTS: Final[list[Expr]] = [
    sqrt(x)*asin(x), sqrt(x)*acosh(x), sqrt(x), asin(x)/sqrt(x**3 + 1), sqrt(x)*asinh(x), sqrt(x)*atan(x),
    sqrt(x)*log(x), exp(x)*asin(x), asin(x)*atan(x)]


@pytest.mark.parametrize('case', range(len(BY_PARTS)))
def test_elliptic_integrals_by_parts(case: int) -> None:
    f = BY_PARTS[case]
    _agree(lambda: _or_none(rust_by_parts(f, x)), lambda: _or_none(elliptic_by_parts(f, x)))


# ---------------------------------------------------------------------------
# Trager's algorithm on curves (test_round32_TR.py)

def rust_antiderivative(f: Expr, x: Symbol) -> Optional[Expr]:
    """``trager_antiderivative`` of the port."""
    return _found(_call('trager', 'antiderivative', f, x))


def rust_rootsum(f: Expr, x: Symbol) -> Optional[Expr]:
    """``rootsum_antiderivative`` of the port."""
    return _found(_call('trager', 'rootsum', f, x))


def rust_verdict(f: Expr, x: Symbol) -> Optional[bool]:
    """``is_nonelementary_algebraic`` of the port."""
    return {'True': True, 'False': False, 'NONE': None}[str(_call('trager', 'nonelementary', f, x))]


KNOWN_CURVES: Final[list[Callable[[], None]]] = [
    known_curves.test_genus_two_rational_residues_not_torsion,
    known_curves.test_genus_two_even_degree_residues_over_a_quadratic_field,
    known_curves.test_genus_one_residues_over_a_quadratic_field,
    known_curves.test_sums_over_the_roots_for_quadratic_radicands,
    known_curves.test_genus_one_irrational_residue,
    known_curves.test_dependent_residues_over_their_splitting_field,
    known_curves.test_cube_roots_of_imaginary_norms_in_real_form,
]


@pytest.mark.parametrize('test', KNOWN_CURVES, ids=[f.__name__[5:] for f in KNOWN_CURVES])
def test_known_curves(test: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_curves, 'trager_antiderivative', rust_antiderivative)
    monkeypatch.setattr(known_curves, 'rootsum_antiderivative', rust_rootsum)
    monkeypatch.setattr(known_curves, 'is_nonelementary_algebraic', rust_verdict)
    test()


VERDICTS: Final[list[Expr]] = [
    1/(x*sqrt(x**5 + x + 1)), 1/((x - 1)*sqrt(x**6 + 1)), 1/((x**2 - 2)*sqrt(x**4 + 1)), 1/((x - 1)*sqrt(x**3 + 1)),
    1/((x**3 - 2)*sqrt(x**3 + 1)), x/sqrt(x**4 + 1), 1/(x*sqrt(x**3 + 1))]


@pytest.mark.parametrize('case', range(len(VERDICTS)))
def test_verdicts(case: int) -> None:
    f = VERDICTS[case]
    verdict = rust_verdict(f, x)
    assert verdict is is_nonelementary_algebraic(f, x)
    assert verdict is (case < len(VERDICTS) - 2)


ROOT_SUMS: Final[list[Expr]] = [
    x/((x**3 + 2)*sqrt(x**2 + 3)), 1/((x**3 + x + 1)*sqrt(x + 1)), sqrt(x**2 + 1)/(x**3 + x + 1),
    1/((x**3 - 2)*sqrt(x**2 + 1)), 1/((x**4 + x + 1)*sqrt(2*x - 3)),
    1/((x**2 - 2)*sqrt(x**2 + 1)), 1/((x**3 - 2)*sqrt(x**3 + 1)), sqrt(1 - x**2), 1/((x**3 - a)*sqrt(x**2 + 1))]


@pytest.mark.parametrize('case', range(len(ROOT_SUMS)))
def test_sums_over_the_roots(case: int) -> None:
    f = ROOT_SUMS[case]
    found = _agree(lambda: _or_none(rust_rootsum(f, x)), lambda: _or_none(rootsum_antiderivative(f, x)))
    assert ('RootSum' in found) == (case < 5)


REAL_FORMS: Final[list[Expr]] = [
    1/((x**2 + x + 1)*(x**3 + 1)**R(1, 3)), 1/(x*(x**3 - 2)**R(1, 3)), 1/((x**2 + 1)*sqrt(x**2 + 2))]


@pytest.mark.parametrize('case', range(len(REAL_FORMS)))
def test_forms_of_the_logarithms(case: int) -> None:
    f = REAL_FORMS[case]
    assert _agree(lambda: _or_none(rust_antiderivative(f, x)), lambda: _or_none(trager_antiderivative(f, x))) != 'NONE'

    def reduced() -> Basic:
        found = trager_reduce(f, x)
        return NONE if found is None else Tuple(*found)
    _agree(lambda: _call('trager', 'reduce', f, x), reduced)


def test_orders_of_index_two_against_cantor() -> None:
    # the orders of the divisor classes of degree zero on y**2 = P modulo a
    # prime, by the arithmetic of the port, are those of Cantor's algorithm
    generator = random.Random(11)
    checked = 0
    for P in ([1, 0, 0, 0, 1, 1], [2, 0, 1, 0, 0, 3], [1, 0, 0, 1], [3, 0, 1, 2]):
        rational = [Fraction(v) for v in P]
        low = list(reversed(P))
        q = 60
        while not isprime(q) or good_reduction(rational, 2, q) is None:
            q += 1
        ordinates = {u: [v for v in range(q) if (v*v - known_curves._value(low, u, q)) % q == 0] for u in range(q)}
        abscissae = [u for u in range(q) if len(ordinates[u]) == 2]
        for _ in range(3):
            chosen = generator.sample(abscissae, 3)
            points = [(u, v) for u in chosen for v in ordinates[u]]
            coefficients = [0]*len(points)
            for _step in range(3):
                i, j = generator.sample(range(len(points)), 2)
                coefficients[i] += 1
                coefficients[j] -= 1
            found = _call('superelliptic', 'order_above_abscissae', Tuple(*[Integer(v) for v in P]), Integer(2),
                          Integer(q), Tuple(*[Integer(u) for u in chosen]), Tuple(*[Integer(v) for v in coefficients]))
            assert found.args[0] == Integer(known_curves._order_modulo(low, points, coefficients, q)), (P, q)
            checked += 1
    assert checked == 12


# ---------------------------------------------------------------------------
# the hooks of indefinite.py

METHODS: Final[list[tuple[Expr, str]]] = [
    (x/((x**3 + 2)*sqrt(x**2 + 3)), 'trager sums'), (sqrt(1 - x**2), 'trager sums'),
    (sqrt(x)*asin(x), 'elliptic by parts'), (sqrt(x), 'elliptic by parts'),
    (asin(x**2), 'primitive by parts'), (asin(x)*log(x), 'primitive by parts'),
    (polylog(2, x)/x, 'polylogarithms'), (log(1 - x)*log(x)/x, 'polylogarithms'), (atan(x)/x, 'polylogarithms'),
    (1/sqrt(x**4 + a*x**2 + 1), 'elliptic')]


@pytest.mark.parametrize('case', range(len(METHODS)))
def test_methods(case: int) -> None:
    f, method = METHODS[case]

    def python() -> Basic:
        found = verified_antiderivative(f, x, methods=[method])
        return NONE if found is None else Tuple(found[0], Symbol(found[1].replace(' ', '_')))
    _agree(lambda: _call('indefinite', 'verified', f, x, Tuple(), Symbol(method.replace(' ', '_'))), python)


INDEFINITE: Final[list[Expr]] = [
    x/((x**3 + 2)*sqrt(x**2 + 3)), sqrt(x)*asin(x), polylog(2, x)/x,
    # Ei(log(w)) written li(w)
    (x + 1)*exp(x)/log(x*exp(x)),
    # the elementary part which the Risch algorithm splits off
    exp(x)*log(x) + exp(x)/x + exp(exp(x**2)), log(x) + exp(exp(x))/x, exp(x)*(1 + x*log(x))/x + exp(x**2)/x**2,
    (2*x**2 + 1)*exp(x**2) + 1/log(x), x**x]


@pytest.mark.parametrize('case', range(len(INDEFINITE)))
def test_indefinite_integrals(case: int) -> None:
    f = INDEFINITE[case]
    _agree(lambda: _call('indefinite', 'integral', f, x, true), lambda: indefinite_integral(f, x))


# ---------------------------------------------------------------------------
# the hooks of definite.py (test_round32_hooks.py)

_real, _positive = Symbol('a', real=True), Symbol('s', positive=True)
_order = Symbol('n', integer=True, nonnegative=True)

DEFINITE: Final[list[tuple[Expr, Symbol, Expr, Expr]]] = [
    (1/z, z, Integer(1), z), (Abs(exp(I*z) - 2), z, Integer(0), Integer(1)),
    (sin(_real*x)/x, x, Integer(0), oo), (x*sin(_real*x)/(x**2 + 1), x, -oo, oo),
    (sqrt(1/(z - I))*log(z), z, Integer(1), Integer(2)),
    (hermite(2*_order, sqrt(x))*exp(-_positive*x)/sqrt(x), x, Integer(0), oo),
    (exp(-x**2 - 1/x**2), x, Integer(0), oo), (x**x, x, Integer(0), Integer(1)),
    (cos(_positive*x)/(1 + x**2), x, -oo, oo)]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integrals(case: int) -> None:
    f, v, lower, upper = DEFINITE[case]
    _agree(lambda: _call('definite', 'integral', f, v, lower, upper, Tuple(), Tuple()),
           lambda: definite_integral(f, (v, lower, upper)))


def test_principal_value_asked_for() -> None:
    alpha, beta = Symbol('alpha', positive=True), Symbol('beta', positive=True)
    f = cos(alpha*x)/(beta**2 - x**2)
    _agree(lambda: _call('definite', 'integral', f, x, -oo, oo, Tuple(), Tuple(Symbol('principal_value'))),
           lambda: definite_integral(f, (x, -oo, oo), principal_value=True))
