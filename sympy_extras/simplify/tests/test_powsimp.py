"""The typed powsimp against SymPy (the oracle) on random products of
powers, and SymPy's evaluation of powers of powers."""
from __future__ import annotations

import random

import pytest
import sympy

from sympy_extras.interop import to_sympy
from sympy_extras.interop import expr_from_sympy
from sympy_extras.core.power import pow
from sympy_extras.simplify.powsimp import Combine, powsimp

sx, sy, sz = sympy.symbols('x y z')
sp = sympy.Symbol('p', positive=True)
sn = sympy.Symbol('n', integer=True)
sr = sympy.Symbol('r', real=True)


@pytest.mark.parametrize('seed', [1, 2])
def test_powsimp_matches_sympy(seed: int) -> None:
    rng = random.Random(seed)
    atoms: list[sympy.Expr] = [sx, sy, sz, sp, sympy.Integer(2), sympy.Integer(3), sympy.Rational(1, 2), sympy.exp(sx),
                               sympy.sqrt(sx), sympy.sqrt(2), sx + 1]
    exponents: list[sympy.Expr] = [sympy.Integer(2), sympy.Integer(-1), sympy.Rational(1, 2), sympy.Rational(-3, 2), sy,
                                   sn, sx + sy, 2 * sn, sympy.Rational(1, 3)]
    different: list[tuple[str, str, str, str]] = []
    for _ in range(80):
        e = sympy.Mul(*[rng.choice(atoms)**rng.choice(exponents) for _ in range(rng.randint(2, 4))])
        if rng.random() < 0.25:
            e = e + sympy.Mul(*[rng.choice(atoms)**rng.choice(exponents) for _ in range(2)])
        if e.has(sympy.zoo, sympy.nan):
            continue
        ours_in = expr_from_sympy(e)
        if str(to_sympy(ours_in, evaluate=False)) != str(e):
            continue
        options: list[tuple[bool, Combine, bool]] = [(False, 'all', False), (False, 'exp', False),
                                                     (False, 'base', False), (False, 'all', True), (True, 'all', False)]
        for deep, combine, force in options:
            ours = str(to_sympy(powsimp(ours_in, deep=deep, combine=combine, force=force), evaluate=False))
            theirs = str(sympy.powsimp(e, deep=deep, combine=combine, force=force))
            if ours != theirs:
                different.append((str((deep, combine, force)), str(e), ours, theirs))
    assert not different, different[:3]


def test_power_of_power_matches_sympy() -> None:
    cases: list[tuple[sympy.Expr, sympy.Expr]] = [
        (sympy.exp(2), sx), (sympy.exp(sx), sy), (sympy.exp(sr), sy), (sp**2, sx), (sp**sr, sy), (sx**2, sy),
        (sympy.exp(2 * sympy.I), sx), (sr**2, sympy.Rational(1, 2)), (sx**2, sympy.Rational(1, 2)),
        (sx**sympy.Rational(1, 3), sy), (sr**4, sympy.Rational(1, 2)), (sx**-1, sympy.Rational(1, 2)),
        (sx**sn, sympy.Integer(2))]
    for b, e in cases:
        ours = str(to_sympy(pow(expr_from_sympy(b), expr_from_sympy(e)), evaluate=False))
        assert ours == str(sympy.Pow(b, e)), (b, e)


@pytest.mark.parametrize('seed', [1, 2])
def test_powdenest_logcombine_expand_log_match_sympy(seed: int) -> None:
    from sympy_extras.core.function import expand_log
    from sympy_extras.simplify.powsimp import powdenest
    from sympy_extras.simplify.simplify import logcombine
    rng = random.Random(seed)
    sq = sympy.Symbol('q', positive=True)
    atoms: list[sympy.Expr] = [sx, sy, sp, sq, sympy.Integer(2), sympy.Integer(8), sympy.exp(sx), sympy.exp(sp), sx**2,
                               sp**3, sympy.sqrt(sx), sx * sy, sp * sq**2]
    exponents: list[sympy.Expr] = [sympy.Integer(2), sympy.Rational(1, 2), sympy.Rational(-1, 3), sy, sn, 2 * sn, sr,
                                   sp, sympy.Rational(3, 2)]
    log_atoms: list[sympy.Expr] = [sympy.log(sp), sympy.log(sq), sympy.log(sx), sympy.log(2), sympy.log(sp * sq), sr, sn,
                                   sx, sympy.Integer(2), sympy.Rational(-1, 2)]
    different: list[tuple[str, str, str, str]] = []
    for _ in range(60):
        e = sympy.Mul(*[(rng.choice(atoms)**rng.choice(exponents))**rng.choice(exponents) for _ in range(rng.randint(1, 3))])
        logs = sympy.Add(*[rng.choice([1, 2, -1, sr, sx]) * sympy.Mul(*[rng.choice(log_atoms) for _ in range(rng.randint(1, 2))])
                           for _ in range(rng.randint(1, 4))])
        for expression in (e, logs):
            if expression.has(sympy.zoo, sympy.nan):
                continue
            ours_in = expr_from_sympy(expression)
            if str(to_sympy(ours_in, evaluate=False)) != str(expression):
                continue
            checks = [('powdenest', str(to_sympy(powdenest(ours_in), evaluate=False)), str(sympy.powdenest(expression))),
                      ('force', str(to_sympy(powdenest(ours_in, force=True), evaluate=False)),
                       str(sympy.powdenest(expression, force=True))),
                      ('logcombine', str(to_sympy(logcombine(ours_in), evaluate=False)), str(sympy.logcombine(expression))),
                      ('logcombine_force', str(to_sympy(logcombine(ours_in, force=True), evaluate=False)),
                       str(sympy.logcombine(expression, force=True))),
                      ('expand_log', str(to_sympy(expand_log(ours_in), evaluate=False)), str(sympy.expand_log(expression))),
                      ('expand_log_force', str(to_sympy(expand_log(ours_in, force=True), evaluate=False)),
                       str(sympy.expand_log(expression, force=True)))]
            different += [(name, str(expression), o, t) for name, o, t in checks if o != t]
    assert not different, different[:3]


def test_powdenest_of_an_exponential_of_a_sum_of_logarithms() -> None:
    # sympy/sympy#31275, V232: exp(y*(log(a) + log(b))) is a**y*b**y, and (a*b)**y (SymPy's result)
    # only when the imaginary part of the sum of the logarithms is in (-pi, pi]
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import exp, log
    from sympy_extras.simplify.powsimp import powdenest
    a, b, y = Symbol('a'), Symbol('b'), Symbol('y')
    p, q, r = Symbol('p', positive=True), Symbol('q', positive=True), Symbol('r', real=True)
    e = exp(y*(log(a) + log(b)))
    assert powdenest(e) == a**y*b**y
    values = {a: Integer(-1), b: Integer(-1), y: Rational(1, 2)}
    assert abs(to_complex(e.subs(values)) + 1) < 1e-12 and abs(to_complex(powdenest(e).subs(values)) + 1) < 1e-12
    # valid, and kept: an integer exponent, positive arguments, one logarithm and real terms
    assert powdenest(exp(3*(log(a) + log(b)))) == a**3*b**3
    assert powdenest(exp(y*(log(p) + log(q)))) == (p*q)**y
    assert powdenest(exp(y*(log(a) + log(p)))) == (a*p)**y
    assert powdenest(exp(y*(log(a) + r))) == (a*exp(r))**y
    assert powdenest(exp(3*y*log(a))) == a**(3*y)
    assert powdenest(e, force=True) == (a*b)**y


def test_opposite_bases_which_are_not_real() -> None:
    # sqrt(-1 + I/p)/sqrt(1 - I/p) was -I for a positive p (SymPy 1.14 has sqrt(-1 - I*p)/sqrt(1 + I*p) = I): the
    # condition of SymPy, base.is_positive is not None, is true of a base which is not real. The limit of
    # besselj(1/2, -1 + I*x) at 0 had the wrong sign by it
    from sympy_extras.core import I, Symbol, sqrt
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import besselj
    from sympy_extras.core.numbers import Integer, Rational
    p, x = Symbol('p', positive=True), Symbol('x')
    for sign in (1, -1):
        for z in (-1 + sign*I/p, -1 + sign*I*p, p + sign*I):
            for e in (sqrt(z)/sqrt(-z), sqrt(z)*sqrt(-z), sqrt(-z)/sqrt(z)):
                difference = (powsimp(e) - e).subs(p, 3).evalf(20)
                assert abs(complex(str(difference).replace('*I', 'j').replace(' ', ''))) < 1e-12, e
    q = Symbol('q', negative=True)
    assert powsimp(sqrt(q)/sqrt(-q)) == I
    half = Rational(1, 2)
    assert limit(besselj(half, I*x - 1), x, 0) == I*besselj(half, Integer(1))
    assert limit(besselj(half, -I*x - 1), x, 0) == -I*besselj(half, Integer(1))
