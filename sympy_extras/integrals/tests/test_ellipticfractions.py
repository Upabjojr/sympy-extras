"""Tests of the typed fields of constants of the elliptic reduction:
the partial fractions, the reductions of the multiple poles, the parts
of the cosine map and the signs on an interval of a parameter, each
against its definition at numbers."""
from __future__ import annotations

from fractions import Fraction
from typing import Mapping

from sympy_extras.core import Integer, Rational, Symbol, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.integrals._ellipticfractions import (VARIES, PartialFractions, RationalConstants, constant_field,
                                                       decompose, sign_on_interval)
from sympy_extras.polys.cad.indexedroot import indexed_root
from sympy_extras.polys.domains import QQ

s, t, r, A, c = Symbol('s'), Symbol('t'), Symbol('r'), Symbol('A'), Symbol('c')


def _number(e: Expr, values: dict[Symbol, Expr]) -> complex:
    rule: dict[Basic, Basic] = {symbol: value for symbol, value in values.items()}
    replaced = e._xreplace_evaluated(rule)
    assert isinstance(replaced, Expr)
    found = numeric_value(replaced, 200)
    assert found is not None, e
    return complex(found)


def _with_radicals(values: Mapping[Symbol, Expr], squares: Mapping[Symbol, Expr]) -> dict[Symbol, Expr]:
    """The values with those of the radicals: the positive square roots."""
    at: dict[Symbol, Expr] = dict(values)
    rule: dict[Basic, Basic] = {symbol: value for symbol, value in values.items()}
    for symbol, square in squares.items():
        replaced = square._xreplace_evaluated(rule)
        assert isinstance(replaced, Expr)
        at[symbol] = sqrt(replaced)
    return at


def _close(a: complex, b: complex) -> bool:
    return abs(a - b) <= 1e-12 * (1 + abs(a) + abs(b))


def _sum(parts: PartialFractions) -> Expr:
    total: Expr = Integer(0)
    for j, coefficient in parts.polynomial.items():
        total = total + coefficient * s**j
    for alpha, beta, powers in parts.poles:
        for k, coefficient in powers.items():
            total = total + coefficient / (alpha * s + beta)**k
    return total


def test_decompose_over_the_rational_numbers() -> None:
    one = Fraction(1)
    # (s**3 + 1)/(s**2 (s - 1)) = 1 - 1/s - 1/s**2 + 2/(s - 1)
    parts = decompose(QQ, [one, 0 * one, 0 * one, one], [one, -one, 0 * one, 0 * one], [(0 * one, 2), (one, 1)])
    assert parts.polynomial == [one]
    assert parts.poles == [(0 * one, [-one, -one]), (one, [2 * one])]
    assert RationalConstants().number(Fraction(3, 2)) == Fraction(3, 2)


def test_partial_fractions_over_the_fields() -> None:
    # (the bug: the partial fractions over the placeholders of the
    # algebraic numbers went through the cancellation of expressions,
    # 80% of the 135 s of sqrt(t**3 - 1/2)/(t + 2)**3 over (1, oo))
    half = Rational(1, 2)
    cases: list[tuple[Expr, dict[Symbol, Expr], dict[Symbol, Expr]]] = [
        # the rational numbers, a number field, one parameter, several
        ((s**3 + 1) / (s**2 * (s - 1) * (2 * s + 3)**2), {}, {}),
        (1 / ((s - sqrt(2))**2 * (s + sqrt(3)) * (s - 1)), {}, {}),
        ((s + c) / ((s - c)**3 * (c * s + 1)), {}, {c: Rational(3, 7)}),
        ((s + c) / ((s - c)**2 * (r * s + 1)), {}, {c: Rational(3, 7), r: Rational(5, 11)}),
        # a square root of a function of the parameter
        ((s + r) / ((s - A)**2 * (s + A) * (s - r)), {A: 3 * r**2 + 1}, {r: Rational(5, 11)}),
        ((s**4 + A) / ((A * s - 1)**3 * s), {A: 3 * r**2}, {r: Rational(5, 11)}),
    ]
    for Q, squares, values in cases:
        field = constant_field([Q], [s], squares)
        # (over a field with radicals the roots which the factors of the
        # reduced forms do not show are those the caller knows: the
        # images of the poles of the integrand)
        field.add_candidates([1 / A] if squares else [])
        parts = field.partial_fractions(Q)
        assert parts is not None and not field.failed, Q
        at = _with_radicals(values, squares)
        at[s] = Rational(17, 13)
        assert _close(_number(_sum(parts), at), _number(Q, at)), Q
        # the numerators are in the reduced form of the field
        for _, _, powers in parts.poles:
            for numerator in powers.values():
                assert field.normal(numerator) == numerator, Q
    # the root of an irreducible cubic: the number field of the root
    field = constant_field([1 / (s - r)**2 / (s + r**2)], [s], None, (r, [Fraction(1), Fraction(0), Fraction(1), Fraction(-1, 2)]))
    parts = field.partial_fractions(1 / (s - r)**2 / (s + r**2))
    assert parts is not None
    root = indexed_root(t**3 + t - half, t, 0)
    at = {r: root, s: Rational(17, 13)}
    assert _close(_number(_sum(parts), at), _number(1 / (s - r)**2 / (s + r**2), at))
    assert field.normal(r**3) == half - r
    # a denominator which does not split over the field has none
    assert constant_field([1 / (s**2 - 2)], [s]).partial_fractions(1 / (s**2 - 2)) is None
    # nor one whose roots the field does not find, which says so
    field = constant_field([A], [s], {A: 3 * r**2})
    assert field.partial_fractions(1 / (A * s - 1)**3) is None and field.failed


def test_reduction_of_a_multiple_pole() -> None:
    # N = W' D - 2 (k - 1) alpha W is N(p) plus a multiple of D
    m = Rational(2, 7)
    W = s * (1 - s) * (1 - m * s)
    for squares, alpha, beta, values in (({}, Integer(3), Integer(-5), {}),
                                         ({A: 3 * r**2 + 1}, A, r - 2, {r: Rational(5, 11)})):
        field = constant_field([W, alpha, beta], [s], squares)
        at = _with_radicals(values, squares)
        for k in (2, 3, 4):
            found = field.pole_reduction(W, alpha, beta, k)
            assert found is not None
            leading, rest = found
            D = alpha * s + beta
            N = W.diff(s) * D - 2 * (k - 1) * alpha * W
            at[s] = Rational(17, 13)
            assert _close(_number(leading / D**k + rest, at), _number(N / D**k, at))
            assert not leading.has(s)
            # what is left has the pole to the order k - 1 at most
            parts = field.partial_fractions(rest)
            assert parts is not None and all(max(powers) < k for _, _, powers in parts.poles)


def test_parts_of_the_cosine_map() -> None:
    # G(t) = 2 Q_e(1 - t**2) + 2 t Q_o(1 - t**2)
    for G, squares, points, values in (
            ((t**3 + 2) / ((t - 3)**2 * (2 * t + 5)), {}, [Integer(3), Rational(-5, 2)], {}),
            ((t + A) / ((t - A / 2)**3 * (t + r)), {A: 3 * r**2}, [A / 2, -r], {r: Rational(5, 11)})):
        field = constant_field([G], [t, s], squares)
        parts = field.cosine_parts(G, t, points)
        assert parts is not None and parts.poles == []
        at = _with_radicals(values, squares)
        at[t] = Rational(4, 9)
        at[s] = 1 - Rational(4, 9)**2
        assert _close(_number(2 * parts.even + 2 * t * parts.odd, at), _number(G, at))
        # the images of the poles are roots which the partial fractions take
        assert field.partial_fractions(parts.even) is not None and field.partial_fractions(parts.odd) is not None
    at_end = constant_field([1 / (t - 1)], [t, s]).cosine_parts(1 / (t - 1), t, [])
    assert at_end is not None and at_end.poles == [1]
    # the poles of the parts which G has on one side of t = 0 only: the
    # parts have them on both (the mirror image of a pole of G)
    half = Rational(1, 2)
    one_side = constant_field([1 / (t - half)**2], [t, s]).cosine_parts(1 / (t - half)**2, t, [half])
    assert one_side is not None and one_side.mirrors == [(Rational(3, 4), half)]
    G = 1 / ((t - half) * (t + half) * (t - Rational(1, 3)))
    both = constant_field([G], [t, s]).cosine_parts(G, t, [half, -half, Rational(1, 3)])
    assert both is not None and both.mirrors == [(Rational(8, 9), Rational(1, 3))]
    # (not a pole of G: a point given among the candidates)
    none = constant_field([1 / (t - half)], [t, s]).cosine_parts(1 / (t - half), t, [Rational(1, 3)])
    assert none is not None and none.mirrors == []


def test_sign_on_an_interval_of_the_parameter() -> None:
    squares = [(A, 3 * r**2)]
    zero, one = Fraction(0), Fraction(1)
    assert sign_on_interval(A - r, r, zero, None, squares) == 1
    assert sign_on_interval(r - A, r, zero, None, squares) == -1
    assert sign_on_interval(A**2 - 3 * r**2, r, zero, None, squares) == 0
    # A is the positive root: sqrt(3)*Abs(r), which is -sqrt(3)*r below 0
    assert sign_on_interval(A + r, r, None, zero, squares) == 1
    # a zero inside, at 1/(1 + sqrt(3)); none on either side of 1/3 and 1/2
    e = (1 - r - A) / (1 - r + A)
    assert sign_on_interval(e, r, zero, one, squares) == VARIES
    assert sign_on_interval(e, r, zero, Fraction(1, 3), squares) == 1
    assert sign_on_interval(e, r, Fraction(1, 2), one, squares) == -1
    # a root at an end of the interval is not inside (the bug: the
    # refinement of the root 1 gave an interval around it, read as a
    # root on both sides of the end)
    assert sign_on_interval((1 - r) * (2 + r), r, zero, one, squares) == 1
    # the reduced form u + v A of e has poles of u and v at the zero of
    # the conjugate which cancel: the function is defined there
    reduced = constant_field([e], [s], dict(squares)).normal(1 / (1 + r + A))
    assert reduced == A / (2 * r**2 - 2 * r - 1) + (-r - 1) / (2 * r**2 - 2 * r - 1)
    assert sign_on_interval(reduced, r, zero, None, squares) == 1
    assert sign_on_interval(reduced, r, None, None, squares) is None       # (no root A at r = 0)
    # a pole without a change of sign: no sign, or the sign off the pole
    assert sign_on_interval(1 / (r**2 - 2)**2, r, zero, None, squares) is None
    points: list[Expr] = []
    assert sign_on_interval(1 / (r**2 - 2)**2, r, zero, None, squares, points) == 1 and points == [sqrt(2)]
    points = []
    assert sign_on_interval((r**3 - r - 1)**2 * A, r, zero, None, squares, points) == 1
    assert points == [indexed_root(t**3 - t - 1, t, 0).xreplace({t: Symbol('x')})] or points == [indexed_root(Symbol('x')**3 - Symbol('x') - 1, Symbol('x'), 0)]
    # not a function of the parameter and the radicals alone
    assert sign_on_interval(c - r, r, zero, None, squares) is None
    assert sign_on_interval(sqrt(r) - 1, r, zero, None, squares) is None
