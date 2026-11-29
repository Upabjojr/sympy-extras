"""The functions of ``polytools`` on expressions in the Rust port
(``cancel``, ``cancel_fraction``, ``gcd``, ``lcm``, ``gcd_list``,
``lcm_list``, ``invert``, ``resultant``, ``discriminant``, ``degree``,
``LC``) and ``signsimp`` against ``sympy_extras``, on random rational
functions and numbers, compared through ``str`` and the class of the
error. The Rust port raises ``NotImplementedError`` where the Python
goes through SymPy (``ZZ_I``, ``RR``, ``EX``); those cases are skipped."""

from __future__ import annotations

import random
from typing import Any, Callable

import pytest

from ..conftest import load, stable_seed


def outcome(f: Callable[[], Any]) -> str:
    try:
        return str(f())
    except NotImplementedError:
        return 'SKIP'
    except Exception as exc:
        return 'ERROR ' + type(exc).__name__


def random_polynomial(rng: random.Random, variables: list[Any]) -> Any:
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.add import add
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    terms = []
    for _ in range(rng.randint(1, 3)):
        c: Any = rng.choice([Integer(rng.randint(-4, 4)), Rational(rng.randint(-3, 3), rng.randint(1, 3))])
        terms.append(mul(c, *[pow(v, Integer(rng.randint(0, 2))) for v in variables if rng.random() < 0.6]))
    return add(*terms)


def compare(rc: Any, name: str, python: Callable[[], Any], args: list[Any], gens: list[Any]) -> bool:
    got = outcome(lambda: rc.polytools_call(name, args, gens))
    if got == 'SKIP':
        return False
    expected = outcome(python)
    assert got == expected, (name, args, gens)
    return True


@pytest.mark.parametrize("seed", range(40))
def test_functions(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.core.numbers import Integer
    from sympy_extras.polys import polytools as pt
    from sympy_extras.simplify.signsimp import signsimp
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("polytools functions", seed))
    x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
    compared = 0
    for _ in range(4):
        variables = rng.choice([[x], [x], [x, y], [x, a]])
        common = random_polynomial(rng, variables)
        f = mul(random_polynomial(rng, variables), common)
        g = mul(random_polynomial(rng, variables), common)
        h = mul(f, pow(g, Integer(-1)))
        gens = rng.choice([[], [x]])
        compared += compare(rc, "cancel", lambda: pt.cancel(h, *gens), [h], gens)
        compared += compare(rc, "cancel_fraction", lambda: pt.cancel_fraction(f, g), [f, g], [])
        compared += compare(rc, "gcd", lambda: pt.gcd(f, g, *gens), [f, g], gens)
        compared += compare(rc, "lcm", lambda: pt.lcm(f, g, *gens), [f, g], gens)
        compared += compare(rc, "gcd_list", lambda: pt.gcd_list([f, g, common], *gens), [f, g, common], gens)
        compared += compare(rc, "lcm_list", lambda: pt.lcm_list([f, g, common], *gens), [f, g, common], gens)
        compared += compare(rc, "invert", lambda: pt.invert(f, g), [f, g], [])
        compared += compare(rc, "resultant", lambda: pt.resultant(f, g, *gens), [f, g], gens)
        compared += compare(rc, "discriminant", lambda: pt.discriminant(f, *gens), [f], gens)
        compared += compare(rc, "LC", lambda: pt.LC(f, *gens), [f], gens)
        compared += compare(rc, "degree", lambda: pt.degree(f, *gens[:1]), [f], gens)
        s = mul(random_polynomial(rng, variables), pow(mul(Integer(-1), common), Integer(rng.choice([-1, 1, 2]))))
        compared += compare(rc, "signsimp", lambda: signsimp(mul(s, common)), [mul(s, common)], [])
        compared += compare(rc, "signsimp_unevaluated", lambda: signsimp(s, evaluate=False), [s], [])
    assert compared >= 20


def test_numbers(rust: Any) -> None:
    from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
    from sympy_extras.polys import polytools as pt
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    pairs: list[tuple[Any, Any]] = [
        (Integer(3), Integer(7)), (Integer(-3), Integer(7)), (Integer(3), Integer(-7)), (Integer(4), Integer(6)),
        (Integer(5), Integer(1)), (Integer(5), Integer(0)), (Rational(1, 2), Integer(3)),
        (Rational(2, 3), Rational(4, 9)), (I, Integer(2)), (sqrt(2), Integer(2)), (x**2 + 1, x**3),
        (x**2 - 1, x + 1), (x, Integer(0)), (Integer(0), x),
    ]
    for f, g in pairs:
        compare(rc, "gcd", lambda: pt.gcd(f, g), [f, g], [])
        compare(rc, "lcm", lambda: pt.lcm(f, g), [f, g], [])
        compare(rc, "invert", lambda: pt.invert(f, g), [f, g], [])
        compare(rc, "cancel_fraction", lambda: pt.cancel_fraction(f, g), [f, g], [])
    for e in [Integer(3), x, (x**2 - 1)/(x - 1), (x*y_ if (y_ := Symbol('y')) else x)/(x*y_ + x),
              (2*x + 2)/(x**2 - 1), 1/x + 1/(x + 1), sqrt(2)*x/(sqrt(2)*x**2), (x - 1)/(1 - x)]:
        compare(rc, "cancel", lambda: pt.cancel(e), [e], [])
        compare(rc, "cancel", lambda: pt.cancel(e, x), [e], [x])
    assert compare(rc, "gcd_list", lambda: pt.gcd_list([]), [], [])
    assert compare(rc, "lcm_list", lambda: pt.lcm_list([]), [], [])


@pytest.mark.parametrize("seed", range(20))
def test_gaussian_cancel(rust: Any, seed: int) -> None:
    from sympy_extras.core import I, Integer, Rational, Symbol
    from sympy_extras.core.add import add
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    from sympy_extras.polys import polytools as pt
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("gaussian cancel", seed))
    x, y = Symbol('x'), Symbol('y')

    def gaussian_polynomial(variables: list[Any]) -> Any:
        terms = []
        for _ in range(rng.randint(1, 3)):
            c: Any = add(Integer(rng.randint(-3, 3)), mul(rng.choice([Integer(rng.randint(-3, 3)), Rational(1, 2)]), I))
            terms.append(mul(c, *[pow(v, Integer(rng.randint(0, 2))) for v in variables if rng.random() < 0.6]))
        return add(*terms)

    compared = 0
    for _ in range(4):
        variables = rng.choice([[x], [x], [x, y]])
        common = gaussian_polynomial(variables)
        e = mul(gaussian_polynomial(variables), common, pow(mul(gaussian_polynomial(variables), common), Integer(-1)))
        compared += compare(rc, "cancel", lambda: pt.cancel(e), [e], [])
    assert compared >= 2


def test_cancel_with_gens_over_ex(rust: Any) -> None:
    """cancel(f, *gens) where the coefficients are not in ZZ[params] or
    QQ[params] (ZZ_I, RR, EX), and by a generator which is not one of the
    factors: the polynomials in gens over EX (_cancel_gens_ex), which
    test_systems_agree's Euler system needed."""
    from sympy_extras.core import Float, I, Symbol, sqrt
    from sympy_extras.functions import exp, sin
    from sympy_extras.polys import polytools as pt
    rc = load("sympy_extras_rs.core")
    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
    cases: list[tuple[Any, list[Any]]] = [
        ((x**2 - 1)*I*y/((x - 1)*I), [x]),
        ((x**2 + I*x)/(x**2 - 1)/x, [x]),
        ((x**2*y + Float(2.5)*x*y)/(x*y), [x]),
        ((sqrt(2)*x + x**2)/(x*sin(y) + x), [x]),
        ((x**2 + 2*x*sin(y) + sin(y)**2)/(x + sin(y)), [x]),
        ((exp(x)*x + x)/x, [exp(x)]),
        (x**I/(x**(2*I) + x**I), [x]),
        # in several generators: the gcd of the sparse ring over EX
        ((x**2 - y**2)*I/((x - y)*I*sin(z)), [x, y]),
        ((x**2*y + I*x*y**2)/(x*y + I*y**2), [x, y]),
        ((x**2 - y**2)/(x + y)*Float(1.5), [x, y]),
    ]
    for e, gens in cases:
        assert compare(rc, "cancel", lambda: pt.cancel(e, *gens), [e], gens), (e, gens)


def test_invert_numbers(rust: Any) -> None:
    """invert of two numbers which are not both rational, in their domain
    (_invert_numbers): ZZ_I by the extended Euclidean algorithm, no inverse
    over QQ_I, (1/a) % b over RR (mpmath's rounding), the TypeError of CC,
    an infinity as a generator."""
    from sympy_extras.core import Float, I, Integer, Rational, oo
    from sympy_extras.polys import polytools as pt
    rc = load("sympy_extras_rs.core")
    cases: list[tuple[Any, Any]] = [
        (2 + I, 3 + 2*I), (2 + 2*I, Integer(4)), (Rational(1, 2) + I, Integer(3)), (Float(2.5), Float(3.0)),
        (Float(0.3), Integer(2)), (Float(-7.25), Float(1.5)), (Float(1.0) + I, Integer(3)), (oo, Integer(3)),
        (Integer(3), oo), (Float(0.0), Float(2.0)), (Float(2.0), Float(0.0)), (I, Integer(5)),
    ]
    for f, g in cases:
        assert compare(rc, "invert", lambda: pt.invert(f, g), [f, g], []), (f, g)


def test_cancel_over_rr_and_cc(rust: Any) -> None:
    """cancel without generators of float coefficients: over RR
    (_joint_rings_real, _cancel_real: the gcd over QQ of the floats made
    rational, the cofactors rounded back) and CC (_joint_rings_complex,
    _cancel_complex: the gcd over QQ_I), as the Python does."""
    from sympy_extras.core import Float, I, Symbol
    from sympy_extras.polys import polytools as pt
    rc = load("sympy_extras_rs.core")
    x, y = Symbol('x'), Symbol('y')
    cases: list[Any] = [
        (x**2 - Float(1.0))/(x - 1), (Float(2.5)*x**2 + Float(5.0)*x)/(x**2 + 2*x),
        (Float(0.1)*x + Float(0.2))/(Float(0.3)*x + Float(0.6)), (x*y + Float(1.5)*y)/(y**2),
        (x**2 + Float(1.0))/(x + Float(1.0)*I), ((Float(1.5) + I)*x**2 + (Float(1.5) + I)*x)/(x**2 - 1),
        Float(2.0)/x/(x + 1),
    ]
    for e in cases:
        assert compare(rc, "cancel", lambda: pt.cancel(e), [e], []), e


def test_factor_over_rr_and_infinities(rust: Any) -> None:
    """factor of float coefficients over RR (_real_factor_list: the
    factorisation over QQ of the floats made rational, each factor divided
    by its largest coefficient) and of the infinite ones (zoo, oo as
    generators, _infinite_factor_list), where it raised not ported."""
    from sympy_extras.core import Float, Symbol, oo, zoo
    from sympy_extras.polys import polytools as pt
    rc = load("sympy_extras_rs.core")
    x, y = Symbol('x'), Symbol('y')
    cases: list[Any] = [
        x**2 - Float(1.0), Float(2.5)*x**2 + Float(5.0)*x, x**3*y - Float(4.0)*x*y,
        Float(0.5)*x**2 + x + Float(0.5), zoo*x**2 + zoo*x, x**2 + oo*x, (x**2 - 1)*zoo,
    ]
    for e in cases:
        assert compare(rc, "factor", lambda: pt.factor(e), [e], []), e
