"""The typed fraction, collect and rcollect against SymPy (the oracle),
and SymPy's substitution rules for powers, exponentials and symbols."""
from __future__ import annotations

import random

import pytest
import sympy

from sympy_extras.core import Symbol
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.interop import expr_from_sympy
from sympy_extras.functions import exp
from sympy_extras.simplify.radsimp import collect, collect_dict, fraction, rcollect

sx, sy, sa, sb, sn = sympy.symbols('x y a b n')


def printed(e: Expr) -> str:
    return str(to_sympy(e, evaluate=False))


@pytest.mark.parametrize('seed', [1, 2])
def test_collect_fraction_match_sympy(seed: int) -> None:
    rng = random.Random(seed)
    atoms: list[sympy.Expr] = [sx, sy, sa, sb, sx**2, sx**sn, sympy.exp(sx), sympy.exp(2 * sx), sympy.sin(sx),
                               sympy.sqrt(sx), 1 / sx, sx * sy, (sx + 1)**2, sympy.Rational(1, 2), sympy.sqrt(2)]
    patterns: list[list[sympy.Expr]] = [[sx], [sx, sy], [sympy.exp(sx)], [sx**2], [sa, sb], [sympy.sin(sx)],
                                        [sx, sympy.exp(sx)]]
    different: list[tuple[str, str, str, str]] = []
    for _ in range(80):
        e = sympy.Add(*[rng.randint(-3, 3) * sympy.Mul(*[rng.choice(atoms) for _ in range(rng.randint(1, 3))])
                        for _ in range(rng.randint(1, 5))])
        if e.has(sympy.zoo, sympy.nan):
            continue
        ours_in = expr_from_sympy(e)
        if printed(ours_in) != str(e):
            continue
        syms = rng.choice(patterns)
        ours_syms = [expr_from_sympy(v) for v in syms]
        checks = [('collect', printed(collect(ours_in, ours_syms)), str(sympy.collect(e, syms))),
                  ('dict', str({to_sympy(k, evaluate=False): to_sympy(v, evaluate=False)
                                for k, v in collect_dict(ours_in, ours_syms).items()}),
                   str(sympy.collect(e, syms, evaluate=False))),
                  ('rcollect', printed(rcollect(ours_in, *ours_syms)), str(sympy.rcollect(e, *syms))),
                  ('fraction', str(tuple(to_sympy(v, evaluate=False) for v in fraction(ours_in))), str(sympy.fraction(e))),
                  ('exact', str(tuple(to_sympy(v, evaluate=False) for v in fraction(ours_in, exact=True))),
                   str(sympy.fraction(e, exact=True)))]
        different += [(name, str(e), o, t) for name, o, t in checks if o != t]
    assert not different, different[:3]


def test_power_and_exponential_substitution() -> None:
    x, d = Symbol('x'), Symbol('d')
    cases: list[tuple[Expr, Expr, str]] = [(exp(2 * x), exp(x), 'd**2'), (exp(3 * x + 1), exp(x), 'E*d**3'),
                                           (exp(-x), exp(x), '1/d'), (x**4, x**2, 'd**2'), (x**3, x**2, 'x**3'),
                                           ((x + 1)**4, (x + 1)**2, 'd**2'), (x, 1 / x, '1/d'), (x + 1, 1 / x, '1 + 1/d')]
    for e, old, expected in cases:
        result = e.subs(old, d)
        assert isinstance(result, Expr) and printed(result) == expected, (e, old)


def test_nsimplify_matches_sympy() -> None:
    from sympy_extras.simplify.simplify import nsimplify
    rng = random.Random(4)
    pieces: list[sympy.Expr] = [sympy.sqrt(2), sympy.sqrt(3), sympy.sqrt(5), sympy.Rational(1, 3), sympy.Rational(-7, 4),
                                sympy.Integer(2)]
    different: list[tuple[str, str, str]] = []
    for _ in range(40):
        exact = sympy.Add(*[rng.randint(-3, 3) * rng.choice(pieces) for _ in range(rng.randint(1, 3))])
        cases: list[tuple[sympy.Expr, tuple[sympy.Expr, ...]]] = [
            (exact, ()), (sympy.Float(exact.evalf(15)), ()), (sympy.Float(rng.randint(-50, 50)) / rng.randint(1, 9), ()),
            (sympy.Float((rng.randint(1, 4) * sympy.pi + rng.randint(-3, 3)).evalf(15)), (sympy.pi,)),
            (sympy.Float(rng.random()) * sx + sympy.Float(0.5), ())]
        for e, constants in cases:
            ours = printed(nsimplify(expr_from_sympy(e), tuple(expr_from_sympy(c) for c in constants)))
            if ours != str(sympy.nsimplify(e, constants)):
                different.append((str(e), ours, str(sympy.nsimplify(e, constants))))
    assert not different, different[:3]


def test_radsimp_of_a_power_three_halves() -> None:
    # sympy/sympy#31275, V233: 1/sqrt(y)**3 is sqrt(y)/y**2; SymPy's sqrt(y**3)/y**3 has the other sign
    # at y = -1
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import sqrt
    from sympy_extras.simplify.radsimp import radsimp
    x, y = Symbol('x'), Symbol('y')
    e = sqrt(x)/sqrt(y)**3
    result = radsimp(e)
    assert str(result) == 'sqrt(x)*sqrt(y)/y**2'
    for values in ({x: Integer(1), y: Integer(-1)}, {x: Integer(2), y: Integer(-3) + I/2}):
        left, right = to_complex(e.subs(values)), to_complex(result.subs(values))
        assert abs(left - right) < 1e-12, values
    for f in (1/(1 + y**Rational(3, 2)), 1/(x + y**Rational(5, 2)), 1/(y**Rational(3, 2) + sqrt(x))):
        simpler = radsimp(f)
        for values in ({x: Integer(3), y: Integer(-2)}, {x: Integer(5), y: Integer(7)}):
            left, right = to_complex(f.subs(values)), to_complex(simpler.subs(values))
            assert abs(left - right) < 1e-12, (f, simpler)


def test_collect_keeps_the_exponentials_it_does_not_collect() -> None:
    # sympy/sympy#31275 V217: collect parsed exp(a/4) to (exp(a), 1/4) and wrote the terms it had not
    # collected back as exp(a)**(1/4), another function of a complex a (SymPy 1.14 too); series() ends
    # with collect, so exp(z + a/4).series(z, 0, 2) was exp(a/4) + z*exp(a)**(1/4) + O(z**2) and the
    # residue of exp(z)/(z - I*pi*a/4)**3 was exp(I*pi*a)**(1/4)/2, of the wrong sign at a = 5
    import cmath

    from sympy_extras.core import I, Integer, Pow, Rational, pi
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.series.residues import residue
    z, a, u, v = Symbol('z'), Symbol('a'), Symbol('u'), Symbol('v')
    wrong = Pow(exp(a), Rational(1, 4))
    assert collect(z*exp(a/4) + z*a, z) == z*(a + exp(a/4))
    assert collect_dict(u*exp(a/4)*z + v*exp(a/4)*z**2, z) == {z: u*exp(a/4), z**2: v*exp(a/4)}
    # the terms which are collected keep their form too
    assert not collect(u*z*exp(a/4) + v*z*exp(a/4), [exp(a), z]).has(wrong)
    # a power of an exponential which is given stays what it is
    assert collect(z*wrong + z*a, z) == z*(a + wrong)
    series = exp(z + a/4).series(z, 0, 2)
    assert series.removeO() == exp(a/4) + z*exp(a/4)
    assert not exp(z + I*pi*a/4).series(z, 0, 3).has(Pow(exp(I*pi*a), Rational(1, 4)))
    r = residue(exp(z)/(z - pi*I/4*a)**3, z, I*pi*a/4)
    assert r == exp(I*pi*a/4)/2
    assert abs(to_complex(r.subs(a, Integer(5))) - cmath.exp(5j*cmath.pi/4)/2) < 1e-12


def test_radsimp_keeps_the_absolute_value() -> None:
    # 1/sqrt(Abs(r)) was sqrt(Abs(r))/r, negative for r < 0 (SymPy too)
    from sympy_extras.core import Integer, sqrt
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import abs_
    from sympy_extras.simplify.radsimp import radsimp
    r, x = Symbol('r', real=True), Symbol('x')
    for s in (r, x):
        for e in (1/sqrt(abs_(s)), 1/(1 + sqrt(abs_(s))), 1/sqrt(s**2*abs_(s)), 1/(2 - sqrt(s**2))):
            for value in (-3, 3):
                left, right = (to_complex(v.subs(s, Integer(value))) for v in (e, radsimp(e)))
                assert abs(left - right) < 1e-12, (e, value)
