"""The Rust port of ``integrals/_ellipticfractions.py`` against the Python
one on the cases of its tests: the partial fractions over the typed
fields of the constants, the reduced forms, the reductions of the
multiple poles, the parts of the cosine map and the signs on an interval
of the parameter."""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Callable, Optional, Sequence

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import false, true
from sympy_extras.integrals._ellipticfractions import constant_field, constant_signature, decompose, sign_on_interval
from sympy_extras.polys.domains import QQ

from ..conftest import load

rc = load("sympy_extras_rs.core")

s, t, r, A, c, y = Symbol('s'), Symbol('t'), Symbol('r'), Symbol('A'), Symbol('c'), Symbol('y')
NONE = Symbol('NONE')
Squares = dict[Symbol, Expr]
Algebraic = Optional[tuple[Symbol, list[Fraction]]]


def outcome(f: Callable[[], object]) -> str:
    try:
        found = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return re.sub(r'\b([a-z]+)\d+\b', r'\1', str(found))


def agree(rust: Callable[[], object], python: Callable[[], object]) -> None:
    got = outcome(rust)
    assert got != 'SKIP', 'not ported'
    assert got == outcome(python)


def _squares(squares: Squares) -> Tuple:
    return Tuple(*[Tuple(symbol, square) for symbol, square in squares.items()])


def _algebraic(algebraic: Algebraic) -> Tuple:
    if algebraic is None:
        return Tuple()
    symbol, minimal = algebraic
    return Tuple(symbol, *[Rational(q.numerator, q.denominator) for q in minimal])


def _field_args(exprs: Sequence[Expr], variables: Sequence[Symbol], squares: Squares,
                algebraic: Algebraic) -> list[Basic]:
    return [Tuple(*exprs), Tuple(*variables), _squares(squares), _algebraic(algebraic)]


PARTIAL_FRACTIONS: list[tuple[Expr, Squares, list[Expr], Algebraic]] = [
    # the rational numbers, a number field, one parameter, several
    ((s**3 + 1) / (s**2 * (s - 1) * (2 * s + 3)**2), {}, [], None),
    (1 / ((s - sqrt(2))**2 * (s + sqrt(3)) * (s - 1)), {}, [], None),
    ((s + c) / ((s - c)**3 * (c * s + 1)), {}, [], None),
    ((s + c) / ((s - c)**2 * (r * s + 1)), {}, [], None),
    # a square root of a function of the parameter
    ((s + r) / ((s - A)**2 * (s + A) * (s - r)), {A: 3 * r**2 + 1}, [1 / A], None),
    ((s**4 + A) / ((A * s - 1)**3 * s), {A: 3 * r**2}, [1 / A], None),
    # the root of an irreducible cubic: the number field of the root
    (1 / (s - r)**2 / (s + r**2), {}, [], (r, [Fraction(1), Fraction(0), Fraction(1), Fraction(-1, 2)])),
    # a denominator which does not split over the field has none
    (1 / (s**2 - 2), {}, [], None),
    # nor one whose roots the field does not find, which says so
    (1 / (A * s - 1)**3, {A: 3 * r**2}, [], None),
    # a denominator which only the factorisation over QQ(sqrt(2)) splits
    (1 / ((-340 + 240 * sqrt(2)) * s**2 + (640 - 480 * sqrt(2)) * s - 640), {}, [], None),
]


@pytest.mark.parametrize('i', range(len(PARTIAL_FRACTIONS)))
def test_partial_fractions(i: int) -> None:
    Q, squares, candidates, algebraic = PARTIAL_FRACTIONS[i]
    exprs = [A] if Q == 1 / (A * s - 1)**3 else [Q]

    def python() -> object:
        field = constant_field(exprs, [s], squares, algebraic)
        field.add_candidates(candidates)
        parts = field.partial_fractions(Q)
        failed = true if field.failed else false
        if parts is None:
            return Tuple(NONE, failed)
        polynomial = Tuple(*[Tuple(Integer(j), coefficient) for j, coefficient in sorted(parts.polynomial.items())])
        poles = Tuple(*[Tuple(alpha, beta, Tuple(*[Tuple(Integer(k), coefficient)
                                                   for k, coefficient in sorted(powers.items())]))
                        for alpha, beta, powers in parts.poles])
        return Tuple(polynomial, poles, failed)

    agree(lambda: rc.logic_call('ellipticfractions', [Symbol('partial_fractions'),
                                                      *_field_args(exprs, [s], squares, algebraic),
                                                      Tuple(*candidates), Q]), python)


NORMAL: list[tuple[list[Expr], Squares, Algebraic, Expr]] = [
    ([sqrt(2) + sqrt(3)], {}, None, 1 / (1 + sqrt(2))),
    ([sqrt(2)], {}, None, 1 / (1 + sqrt(2))),
    ([A / (s - A)], {A: 3 * r**2 + 1}, None, 1 / (A - 1)),
    ([A / (s - A)], {A: 3 * r**2 + 1}, None, A**3),
    ([(1 - r - A) / (1 - r + A)], {A: 3 * r**2}, None, 1 / (1 + r + A)),
    ([1 / (s - r)], {}, (r, [Fraction(1), Fraction(0), Fraction(1), Fraction(-1, 2)]), r**3),
    ([c / (s - y)], {}, None, (c + y) / (c - y) + 1),
]


@pytest.mark.parametrize('i', range(len(NORMAL)))
def test_normal(i: int) -> None:
    exprs, squares, algebraic, e = NORMAL[i]
    agree(lambda: rc.logic_call('ellipticfractions', [Symbol('normal'), *_field_args(exprs, [s], squares, algebraic),
                                                      e]),
          lambda: constant_field(exprs, [s], squares, algebraic).normal(e))


def test_decompose_over_the_rational_numbers() -> None:
    one = Fraction(1)
    # (s**3 + 1)/(s**2 (s - 1)) = 1 - 1/s - 1/s**2 + 2/(s - 1)
    numerator, denominator = [one, 0 * one, 0 * one, one], [one, -one, 0 * one, 0 * one]
    roots = [(0 * one, 2), (one, 1)]

    def rational(q: Fraction) -> Rational:
        return Rational(q.numerator, q.denominator)

    def python() -> object:
        parts = decompose(QQ, numerator, denominator, roots)
        return Tuple(Tuple(*[rational(q) for q in parts.polynomial]),
                     Tuple(*[Tuple(rational(p), Tuple(*[rational(q) for q in numerators]))
                             for p, numerators in parts.poles]))

    agree(lambda: rc.logic_call('ellipticfractions', [
        Symbol('decompose'), Tuple(*[rational(q) for q in numerator]), Tuple(*[rational(q) for q in denominator]),
        Tuple(*[Tuple(rational(p), Integer(k)) for p, k in roots])]), python)


POLE_REDUCTIONS: list[tuple[Squares, Expr, Expr, int]] = [
    (squares, alpha, beta, k)
    for squares, alpha, beta in (({}, Integer(3), Integer(-5)), ({A: 3 * r**2 + 1}, A, r - 2))
    for k in (2, 3, 4)
]


@pytest.mark.parametrize('i', range(len(POLE_REDUCTIONS)))
def test_reduction_of_a_multiple_pole(i: int) -> None:
    squares, alpha, beta, k = POLE_REDUCTIONS[i]
    m = Rational(2, 7)
    W = s * (1 - s) * (1 - m * s)
    exprs = [W, alpha, beta]

    def python() -> object:
        found = constant_field(exprs, [s], squares).pole_reduction(W, alpha, beta, k)
        return NONE if found is None else Tuple(*found)

    agree(lambda: rc.logic_call('ellipticfractions', [Symbol('pole_reduction'), *_field_args(exprs, [s], squares, None),
                                                      W, alpha, beta, Integer(k)]), python)


COSINE_PARTS: list[tuple[Expr, Squares, list[Expr]]] = [
    ((t**3 + 2) / ((t - 3)**2 * (2 * t + 5)), {}, [Integer(3), Rational(-5, 2)]),
    ((t + A) / ((t - A / 2)**3 * (t + r)), {A: 3 * r**2}, [A / 2, -r]),
    (1 / (t - 1), {}, []),
    # the poles of the parts which G has on one side of t = 0 only: the
    # parts have them on both (the mirror image of a pole of G)
    (1 / (t - Rational(1, 2))**2, {}, [Rational(1, 2)]),
    (1 / ((t - Rational(1, 2)) * (t + Rational(1, 2)) * (t - Rational(1, 3))), {},
     [Rational(1, 2), Rational(-1, 2), Rational(1, 3)]),
    # (not a pole of G: a point given among the candidates)
    (1 / (t - Rational(1, 2)), {}, [Rational(1, 3)]),
]


@pytest.mark.parametrize('i', range(len(COSINE_PARTS)))
def test_parts_of_the_cosine_map(i: int) -> None:
    G, squares, points = COSINE_PARTS[i]

    def python() -> object:
        field = constant_field([G], [t, s], squares)
        parts = field.cosine_parts(G, t, points)
        if parts is None:
            return NONE
        return Tuple(parts.even, parts.odd, Tuple(*parts.poles), true if field.failed else false,
                     Tuple(*[Tuple(point, tau) for point, tau in parts.mirrors]))

    agree(lambda: rc.logic_call('ellipticfractions', [Symbol('cosine_parts'), *_field_args([G], [t, s], squares, None),
                                                      G, t, Tuple(*points)]), python)


x = Symbol('x')
POLES: list[tuple[Expr, list[Expr], Squares]] = [
    (1 / (x + 2)**3, [x / (x + 1)], {}),
    (x / ((x - sqrt(2)) * (x**2 + 1)), [x / (x - sqrt(2))], {}),
    (1 / ((x - r) * (x + A)), [A / (t - r)], {A: r**2 + 1}),
]


@pytest.mark.parametrize('i', range(len(POLES)))
def test_poles_of(i: int) -> None:
    R, exprs, squares = POLES[i]

    def python() -> object:
        found = constant_field(exprs, [t, s], squares).poles_of(R, x)
        return NONE if found is None else Tuple(*found)

    agree(lambda: rc.logic_call('ellipticfractions', [Symbol('poles_of'), *_field_args(exprs, [t, s], squares, None),
                                                      R, x]), python)


_SQUARES = [(A, 3 * r**2)]
SIGNS: list[tuple[Expr, Optional[Fraction], Optional[Fraction], bool]] = [
    (A - r, Fraction(0), None, False),
    (r - A, Fraction(0), None, False),
    (A**2 - 3 * r**2, Fraction(0), None, False),
    # A is the positive root: sqrt(3)*Abs(r), which is -sqrt(3)*r below 0
    (A + r, None, Fraction(0), False),
    # a zero inside, at 1/(1 + sqrt(3)); none on either side of 1/3 and 1/2
    ((1 - r - A) / (1 - r + A), Fraction(0), Fraction(1), False),
    ((1 - r - A) / (1 - r + A), Fraction(0), Fraction(1, 3), False),
    ((1 - r - A) / (1 - r + A), Fraction(1, 2), Fraction(1), False),
    # a root at an end of the interval is not inside
    ((1 - r) * (2 + r), Fraction(0), Fraction(1), False),
    # the reduced form u + v A with poles of u and v which cancel
    (A / (2 * r**2 - 2 * r - 1) + (-r - 1) / (2 * r**2 - 2 * r - 1), Fraction(0), None, False),
    (A / (2 * r**2 - 2 * r - 1) + (-r - 1) / (2 * r**2 - 2 * r - 1), None, None, False),
    # a pole without a change of sign: no sign, or the sign off the pole
    (1 / (r**2 - 2)**2, Fraction(0), None, False),
    (1 / (r**2 - 2)**2, Fraction(0), None, True),
    ((r**3 - r - 1)**2 * A, Fraction(0), None, True),
    # not a function of the parameter and the radicals alone
    (c - r, Fraction(0), None, False),
    (sqrt(r) - 1, Fraction(0), None, False),
    # an empty interval
    (r, Fraction(1), Fraction(0), False),
]


@pytest.mark.parametrize('i', range(len(SIGNS)))
def test_sign_on_an_interval_of_the_parameter(i: int) -> None:
    e, lower, upper, collect = SIGNS[i]

    def bound(q: Optional[Fraction]) -> Basic:
        return NONE if q is None else Rational(q.numerator, q.denominator)

    def python() -> object:
        points: list[Expr] = []
        sign = sign_on_interval(e, r, lower, upper, _SQUARES, points if collect else None)
        return Tuple(NONE if sign is None else Integer(sign), Tuple(*points))

    agree(lambda: rc.logic_call('ellipticfractions', [Symbol('sign'), e, r, bound(lower), bound(upper),
                                                      _squares(dict(_SQUARES)), true if collect else false]),
          python)


SIGNATURES: list[tuple[list[Expr], list[Symbol], Squares]] = [
    ([r / (s - sqrt(2))], [s], {}),
    ([r / (s - sqrt(2)), r + 1], [s], {}),
    ([(t + A) / ((t - A / 2)**3 * (t + r)), sqrt(3) * c], [t, s], {A: 3 * r**2 + sqrt(5)}),
]


@pytest.mark.parametrize('i', range(len(SIGNATURES)))
def test_constant_signature(i: int) -> None:
    exprs, variables, squares = SIGNATURES[i]

    def python() -> object:
        symbols, constants = constant_signature(exprs, variables, squares)
        return Tuple(Tuple(*sorted(symbols, key=str)), Tuple(*constants))

    agree(lambda: rc.logic_call('ellipticfractions', [Symbol('signature'), Tuple(*exprs), Tuple(*variables),
                                                      _squares(squares)]), python)
    # expressions with the same signature have the same field
    if i == 1:
        assert constant_signature(*SIGNATURES[0][:2]) == constant_signature(exprs, variables)
