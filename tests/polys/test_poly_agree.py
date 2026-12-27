"""``Poly`` of the Rust port against ``sympy_extras.polys.polytools.Poly``:
construction with and without generators (the domains ``ZZ``, ``QQ``,
``ZZ[a, b]``, ``QQ[a, b]`` and the errors), printing, terms, degrees,
monic, content, eval, the discriminant, the square-free and irreducible
factorisations, and the arithmetic, gcd, lcm, cofactors, cancel,
division, resultant and exact quotient of random polynomials sharing a
factor, compared through ``str``."""

from __future__ import annotations

import random
from typing import Any, Callable

import pytest

from ..conftest import load, stable_seed


def failed(f: Callable[[], Any]) -> Any:
    try:
        return f()
    except Exception as exc:
        return 'ERROR ' + type(exc).__name__


def listed(result: Any) -> str:
    c, factors = result
    return ' '.join([str(c)] + ['(%s, %d)' % (g, k) for g, k in factors])


def python_report(e: Any, other: Any, gens: list[Any], extension: Any = None) -> dict[str, Any]:
    from sympy_extras.polys.polytools import Poly
    out: dict[str, Any] = {}
    try:
        f = Poly(e, *gens, extension=extension)
    except Exception as exc:
        out['poly'] = 'ERROR ' + type(exc).__name__
        return out
    out['poly'] = str(f)
    out['gens'] = [str(g) for g in f.gens]
    out['as_expr'] = str(f.as_expr())
    out['degrees'] = [f.degree(g) for g in f.gens]
    out['total_degree'] = f.total_degree()
    out['terms'] = repr([(list(m), str(c)) for m, c in f.terms()]).replace("'", '"')
    out['pow'] = str(f**2)
    out['diff'] = str(f.diff(f.gens[0]))
    out['monic'] = failed(lambda: str(f.monic()))
    out['content'] = failed(lambda: str(f.content()))
    out['primitive'] = failed(lambda: ' '.join(map(str, f.primitive())))
    out['eval2'] = failed(lambda: str(f.eval(f.gens[0], 2)))
    out['discriminant'] = failed(lambda: str(f.discriminant()))
    out['sqf_list'] = failed(lambda: listed(f.sqf_list()))
    out['factor_list'] = failed(lambda: listed(f.factor_list()))
    try:
        g = Poly(other, *f.gens, extension=extension)
    except Exception as exc:
        out['other'] = 'ERROR ' + type(exc).__name__
        return out
    out['other'] = str(g)
    out['add'] = failed(lambda: str(f + g))
    out['sub'] = failed(lambda: str(f - g))
    out['mul'] = failed(lambda: str(f * g))
    out['gcd'] = failed(lambda: str(f.gcd(g)))
    out['lcm'] = failed(lambda: str(f.lcm(g)))
    out['cofactors'] = failed(lambda: ' '.join(map(str, f.cofactors(g))))
    out['cancel'] = failed(lambda: ' '.join(map(str, f.cancel(g))))
    out['div'] = failed(lambda: ' '.join(map(str, f.div(g))))
    out['resultant'] = failed(lambda: str(f.resultant(g)))
    out['eval_other'] = failed(lambda: str(f.eval(f.gens[0], other)))
    out['exquo'] = failed(lambda: str((f * g).exquo(g)))
    return out


def check(rc: Any, e: Any, other: Any, gens: list[Any]) -> None:
    expected = python_report(e, other, gens)
    got = dict(rc.poly_report(e, other, gens))
    for key, value in expected.items():
        assert str(got.get(key)) == str(value), (key, e, other, gens)


def random_polynomial(rng: random.Random, variables: list[Any], params: list[Any]) -> Any:
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.add import add
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    terms = []
    for _ in range(rng.randint(1, 4)):
        c: Any = rng.choice([Integer(rng.randint(-5, 5)), Rational(rng.randint(-3, 3), rng.randint(1, 3))])
        if params and rng.random() < 0.4:
            c = mul(c, rng.choice(params))
        factors = [c] + [pow(v, Integer(rng.randint(0, 3))) for v in variables if rng.random() < 0.7]
        terms.append(mul(*factors))
    return add(*terms)


@pytest.mark.parametrize("seed", range(40))
def test_random_polynomials(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.core.mul import mul
    rc = load("sympy_extras_rs.core")
    x, y, z, a, b = [Symbol(c) for c in 'xyzab']
    rng = random.Random(stable_seed("poly", seed))
    for _ in range(5):
        variables = [x, y, z][:rng.choice([1, 1, 2, 3])]
        params = [a, b][:rng.choice([0, 0, 1, 2])]
        common = random_polynomial(rng, variables, params)
        e = (mul(random_polynomial(rng, variables, params), common) if rng.random() < 0.5
             else random_polynomial(rng, variables, params))
        other = mul(random_polynomial(rng, variables, params), common)
        check(rc, e, other, rng.choice([[], variables]))


def test_edge_cases(rust: Any) -> None:
    from sympy_extras.core import I, Integer, Rational, Symbol
    from sympy_extras.functions import sin, sqrt
    rc = load("sympy_extras_rs.core")
    x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
    cases: list[tuple[Any, Any, list[Any]]] = [
        (x**2 + 1, x + 1, [x, x]),
        (sin(x) + 1, x, [x]),
        (sin(x)*x + 1, x, []),
        (sqrt(x) + 1, x, []),
        (1/x + 1, x, [x]),
        (I*x + 1, x, [x]),
        (Integer(3), x, []),
        (Integer(0), x, [x]),
        (Rational(1, 2)*x**2, Integer(2)*x, [x]),
        ((x + a)**3, x + a, [x]),
        ((x*y)**2 + y, x*y, [x, y]),
        (a*x**2 + x, Integer(2)*x + a, [x]),
        (x**2 - 1, Integer(0), [x]),
        (x*y + 1, x + 1, [y]),
        ((2*x + 2)/3, x + 1, []),
    ]
    for e, other, gens in cases:
        check(rc, e, other, gens)


def random_fraction_polynomial(rng: random.Random, variables: list[Any], params: list[Any]) -> Any:
    """A polynomial whose coefficients are rational functions of the
    parameters (the domains ZZ(a, b), QQ(a, b))."""
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.add import add
    from sympy_extras.core.mul import mul
    from sympy_extras.core.power import pow
    terms = []
    for _ in range(rng.randint(1, 3)):
        c: Any = rng.choice([Integer(rng.randint(-4, 4)), Rational(rng.randint(-3, 3), rng.randint(1, 3))])
        if rng.random() < 0.6:
            p = rng.choice(params)
            den = rng.choice([p, add(p, Integer(1)), mul(Integer(2), p), add(mul(p, p), Integer(-1))])
            c = mul(c, pow(den, Integer(-1)))
        if rng.random() < 0.4:
            c = mul(c, rng.choice(params))
        factors = [c] + [pow(v, Integer(rng.randint(0, 2))) for v in variables if rng.random() < 0.7]
        terms.append(mul(*factors))
    return add(*terms)


@pytest.mark.parametrize("seed", range(20))
def test_fraction_fields(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.core.mul import mul
    rc = load("sympy_extras_rs.core")
    x, y, a, b = [Symbol(c) for c in 'xyab']
    rng = random.Random(stable_seed("poly fraction", seed))
    for _ in range(4):
        variables = [x, y][:rng.choice([1, 1, 2])]
        params = [a, b][:rng.choice([1, 2])]
        common = random_fraction_polynomial(rng, variables, params)
        e = (mul(random_fraction_polynomial(rng, variables, params), common) if rng.random() < 0.5
             else random_fraction_polynomial(rng, variables, params))
        other = rng.choice([mul(random_fraction_polynomial(rng, variables, params), common),
                            random_polynomial(rng, variables, params)])
        check(rc, e, other, variables)


def test_parameters_with_the_same_name(rust: Any) -> None:
    # 3d21dea4: Poly(x + p - q, x) was the polynomial x for two dummies with one name
    from sympy_extras.core.symbol import Dummy, Symbol
    from sympy_extras.polys.polytools import Poly
    rc = load("sympy_extras_rs.core")
    z = Symbol('x')
    p, q = Dummy('s', real=True), Dummy('s', real=True)
    for e in (z + p - q, z + p/q, (p - q)*z**2 + p*q, z/(p - q) + p):
        found = rc.poly_report(rc.roundtrip(e), rc.roundtrip(z), [z])
        # (the order of two dummies with one name is not the same: their numbers differ)
        assert str(found['as_expr']).count('_s') == str(Poly(e, z).as_expr()).count('_s') >= 2, e
        assert found['degrees'] == [Poly(e, z).degree(z)], e
