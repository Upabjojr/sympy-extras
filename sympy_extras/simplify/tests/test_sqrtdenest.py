"""The typed sqrtdenest and radsimp against SymPy (the oracle) on random
nested radicals and numerical denominators with square roots."""
from __future__ import annotations

import random

import pytest
import sympy

from sympy_extras.interop import to_sympy
from sympy_extras.interop import expr_from_sympy
from sympy_extras.simplify.radsimp import radsimp
from sympy_extras.simplify.sqrtdenest import sqrtdenest

SURDS: list[sympy.Expr] = [sympy.sqrt(2), sympy.sqrt(3), sympy.sqrt(5), sympy.sqrt(6), sympy.sqrt(10), sympy.sqrt(15)]


@pytest.mark.parametrize('seed', [1, 2])
def test_sqrtdenest_radsimp_match_sympy(seed: int) -> None:
    rng = random.Random(seed)
    different: list[tuple[str, str, str]] = []
    for _ in range(60):
        b = rng.randint(1, 4) * rng.choice(SURDS)
        if rng.random() < 0.3:
            b = b + rng.choice(SURDS + [sympy.Integer(1), sympy.Integer(2)])
        nested = sympy.sqrt(rng.randint(1, 9) + b)
        denominator = sympy.Add(*[rng.randint(-3, 3) * rng.choice(SURDS + [sympy.Integer(1), sympy.Integer(2)])
                                  for _ in range(rng.randint(2, 4))])
        for e, denesting in [(nested, True), (1 / denominator, False)]:
            if e.has(sympy.zoo, sympy.nan):
                continue
            ours_in = expr_from_sympy(e)
            if str(to_sympy(ours_in, evaluate=False)) != str(e):
                continue
            result = str(to_sympy(sqrtdenest(ours_in) if denesting else radsimp(ours_in), evaluate=False))
            expected = str(sympy.sqrtdenest(e) if denesting else sympy.radsimp(e))
            if result != expected:
                different.append((str(e), result, expected))
    assert not different, different[:3]



def test_products_of_numerical_radicals_with_common_bases() -> None:
    # SymPy's pairing of rational powers of numbers through the gcd of the
    # bases (the numerical part of Mul.flatten; products of three or more
    # radicals, where SymPy's single pass is not canonical, still differ)
    from sympy_extras.core.mul import mul
    cases: list[tuple[sympy.Expr, sympy.Expr]] = [
        (sympy.sqrt(2), sympy.Integer(6)**sympy.Rational(1, 4)), (sympy.sqrt(6), sympy.sqrt(10)),
        (sympy.Integer(2)**sympy.Rational(1, 3), sympy.Integer(4)**sympy.Rational(1, 4)),
        (sympy.sqrt(2), sympy.Integer(2)**sympy.Rational(1, 3)), (sympy.sqrt(3), sympy.Integer(12)**sympy.Rational(1, 3)),
        (sympy.Integer(6)**sympy.Rational(2, 3), sympy.Integer(10)**sympy.Rational(1, 2))]
    for a, b in cases:
        ours = mul(expr_from_sympy(a), expr_from_sympy(b))
        assert str(to_sympy(ours, evaluate=False)) == str(sympy.Mul(a, b)), (a, b)


def test_roots_of_two_negative_numbers_are_not_multiplied() -> None:
    # sqrt(a)*sqrt(b) is -sqrt(a*b) there: sqrt(g) + sqrt(g - 1/2) became sqrt(g)*(1 + sqrt(2)*sqrt(2*g**2 - g)/(2*g)),
    # the difference of the roots for g < 0 (SymPy too)
    from sympy_extras.core import Rational, Symbol, sqrt
    from sympy_extras.core.evalf import to_complex
    g, x = Symbol('g', negative=True), Symbol('x')
    for s in (g, x):
        for e in (sqrt(s) + sqrt(s - Rational(1, 2)), sqrt(s) + sqrt(2*s), 2*sqrt(s - 1) - sqrt(3*s - 2)):
            left, right = (to_complex(v.subs(s, -3)) for v in (e, sqrtdenest(e)))
            assert abs(left - right) < 1e-12, e


def test_complex_radicands_keep_their_value() -> None:
    # sqrt(sqrt(I)*(-1 - I)) (a = 0, b = -1 - I, r = I in sqrt(a + b*sqrt(r))) was
    # 2**(3/4)*(1 + I*sign(-1 - I))/2: the numerical denesting is for real a, b, r;
    # sqrt(1 + sqrt(5) + 2*I) raised TypeError comparing a complex sum with 0
    from sympy_extras.core import I, Integer, sqrt
    from sympy_extras.core.evalf import to_complex
    cases = [sqrt(sqrt(I)*(-1 - I)), sqrt(1 + sqrt(5) + 2*I), sqrt(-4 + sqrt(5) - 2*I), sqrt(1 + 2*sqrt(I)),
             sqrt(3 + 4*I), sqrt(-3 + 4*I), sqrt(5 - 12*I), sqrt(1 + 2*sqrt(-3)), sqrt(-7 + 2*sqrt(-6))]
    for e in cases:
        d = sqrtdenest(e)
        assert abs(to_complex(d) - to_complex(e)) < 1e-12, (e, d)
    # the Gaussian denestings stay
    assert sqrtdenest(sqrt(3 + 4*I)) == 2 + I
    assert sqrtdenest(sqrt(-3 + 4*I)) == 1 + 2*I
    assert sqrtdenest(sqrt(Integer(5) - 12*I)) == 3 - 2*I
