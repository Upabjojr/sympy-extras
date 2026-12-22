"""The Rust port of ``integrals/elliptic.py`` against the Python one on
the integrands of its tests (read with the core's parser; the numbers of
the dummies inside ``IndexedRoot`` are not compared)."""
from __future__ import annotations

import re
from typing import Callable

import pytest

from sympy_extras.core import Ge, Gt, Integer, Le, Lt, Rational, S, Symbol, Tuple, oo, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, to_boolean
from sympy_extras.core.parsing import parse
from sympy_extras.integrals.elliptic import (Reduction, SettledValue, cosine_substitution, elliptic_integral, legendre_reduction,
                                             quadratic_cube_root, radicand, real_roots)

from ..conftest import load

rc = load("sympy_extras_rs.core")


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return 'None' if r is None or str(r) == 'NONE' else re.sub(r'\b([a-z]+)\d+\b', r'\1', str(r))


def relation(text: str) -> Boolean:
    for op, build in ((' >= ', Ge), (' <= ', Le), (' > ', Gt), (' < ', Lt)):
        if op in text:
            left, right = text.split(op)
            return to_boolean(build(parse(left), parse(right)))
    raise ValueError(text)


def facts(texts: list[str]) -> list[Boolean]:
    return [relation(part.strip().strip('()')) for text in texts for part in text.split(' & ')]


CASES: list[tuple[str, str, str, str, str, list[str]]] = [
    ('integral', '1/sqrt(1 - x**4)', 'x', '0', '1', []),
    ('integral', 'x**2/sqrt(1 - x**4)', 'x', '0', '1', []),
    ('integral', '1/sqrt((1 - x**2)*(-k**2*x**2 + 1))', 'x', '0', '1', ['k < 1']),
    ('integral', '1/sqrt(x*(1 - x)*(-k**2*x + 1))', 'x', '0', '1', ['k < 1']),
    ('integral', '1/sqrt(x**3 - x)', 'x', '1', 'oo', []),
    ('integral', '1/sqrt(x*(2 - x)*(3 - x)*(x - 1))', 'x', '1', '2', []),
    ('integral', '1/sqrt((-b + x)*(q**2 + (-p + x)**2)*(b + d - x))', 'x', 'b', 'b + d', []),
    ('integral', '1/sqrt((-a + x)*(q**2 + (-p + x)**2))', 'x', 'a', 'oo', []),
    ('integral', '1/sqrt((a - x)*(q**2 + (-p + x)**2))', 'x', '-oo', 'a', []),
    ('integral', '1/sqrt(x**4 + 1)', 'x', '0', 'oo', []),
    ('integral', '1/sqrt(x**3 + 1)', 'x', '0', 'oo', []),
    ('integral', '1/sqrt(x**3 + 1)', 'x', '-1', '0', []),
    ('integral', '1/sqrt(x**3 + 1)', 'x', '-1', 'oo', []),
    ('integral', '1/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-2', '3', []),
    ('integral', '1/sqrt((x**2 + 1)*(x**2 + 4))', 'x', '-oo', 'oo', []),
    ('integral', '1/sqrt((x**2 + 1)*(x**2 + 4))', 'x', '0', '1', []),
    ('integral', '1/sqrt((x**2 - x + 2)*(x**2 + x + 1))', 'x', '-oo', 'oo', []),
    ('integral', '1/(sqrt((x**2 + 1)*(x**2 + 4))*(x**2 + 2))', 'x', '0', 'oo', []),
    ('integral', '1/sqrt(x**4 + 4*x**2 + 5)', 'x', '0', 'oo', []),
    ('radicand', 'x/sqrt((1 - x**2)*(4 - x**2))', 'x', '', '', []),
    ('radicand', '1/sqrt(x**5 - 1)', 'x', '', '', []),
    ('real_roots', 'x**3 - x', 'x', '', '', []),
    ('real_roots', '(1 - x**2)*(-k**2*x**2 + 1)', 'x', '', '', ['k < 1']),
    ('real_roots', 'x**3 + 1', 'x', '', '', []),
    ('real_roots', 'x**3 - 3*x + 1', 'x', '', '', []),
    ('integral', '1/sqrt(x*(1 - x)*(4 - x))', 'x', '0', '1/2', []),
    ('integral', 'x**2/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-2', '3', []),
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x - 5))', 'x', '-2', '1', []),
    ('integral', '1/sqrt(x**3 + 1)', 'x', '-1', '2', []),
    ('integral', '1/sqrt((x**2 + 1)*(x**2 + 4))', 'x', '-3', '2', []),
    ('integral', 'sqrt(-k**2*sin(theta)**2 + 1)', 'theta', '0', 'pi/2', ['k < 1']),
    ('integral', '1/sqrt(-k**2*sin(theta)**2 + 1)', 'theta', '0', 'pi/3', ['k < 1']),
    ('integral', 'sin(theta)/sqrt(-k**2*sin(theta)**2 + 1)', 'theta', '0', 'pi/2', ['k < 1']),
    ('integral', '1/sqrt(x*(1 - x)*(4 - x))', 'x', '0', '2', []),
    ('integral', 'x/sqrt(x**3 + 1)', 'x', '0', 'oo', []),
    ('integral', '1/sqrt((-x**2 - 1)*(x**2 + 4))', 'x', '0', '1', []),
    ('integral', '1/sqrt(x**5 + 1)', 'x', '0', '1', []),
    ('integral', 'x/sqrt((a - x)*(-b + x)*(q**2 + (-p + x)**2))', 'x', 'b', 'a', ['b < a', 'q > 0']),
    ('radicand', 'sqrt(x)*sqrt(1 - x)/sqrt(4 - x)', 'x', '', '', []),
    ('radicand', 'x**(3/2)/sqrt((1 - x)*(4 - x))', 'x', '', '', []),
    ('radicand', '1/sqrt(1 - x**2)', 'x', '', '', []),
    ('radicand', '1/sqrt(sin(x))', 'x', '', '', []),
    ('radicand', '1/(x**3 - x)', 'x', '', '', []),
    ('real_roots', 'x**2*(x - 1)', 'x', '', '', []),
    ('real_roots', 'x*(-k + x)*(x - 1)', 'x', '', '', []),
    ('integral', '1/sqrt(x*(1 - x)*(4 - x))', 'x', '0', '1', []),
    ('integral', 'x/sqrt(x*(1 - x)*(-k**2*x + 1))', 'x', '0', '1', ['k < 1']),
    ('integral', '1/sqrt(-x**3 + x)', 'x', '-oo', '-1', []),
    ('integral', '1/sqrt(x*(1 - x)*(4 - x))', 'x', '1', '4', []),
    ('integral', '1/(sqrt(x*(1 - x)*(4 - x))*(x + 2))', 'x', '0', '1', []),
    ('integral', 'sqrt(x*(1 - x)*(4 - x))', 'x', '0', '1', []),
    ('integral', '1/sqrt((1 - x)*(x - 4)*(x - 3)*(x - 2))', 'x', '1', '2', []),
    ('integral', '1/sqrt(x*(x - 3)*(x - 2)*(x - 1))', 'x', '3', 'oo', []),
    ('integral', 'x**2/sqrt((1 - x**2)*(-k**2*x**2 + 1))', 'x', '0', '1', ['k < 1']),
    ('integral', 'sqrt(1 - x**4)', 'x', '0', '1', []),
    ('integral', 'x/sqrt(1 - x**4)', 'x', '0', '1', []),
    ('integral', '1/sqrt(-k**2*sin(theta)**2 + 1)', 'theta', '0', 'pi/2', ['k < 1']),
    ('integral', 'sin(theta)**2/sqrt(-k**2*sin(theta)**2 + 1)', 'theta', '0', 'pi/2', ['k < 1']),
    ('integral', '1/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-2', '1', []),
    ('integral', '1/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '0', '3', []),
    ('integral', '1/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '0', '1', []),
    ('integral', '1/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-3/2', '-1/2', []),
    ('integral', 'x/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-2', '3', []),
    ('integral', 'x/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '0', '1', []),
    ('integral', 'x/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-3/2', '0', []),
    ('integral', '(x**2 - 3*x + 1)/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-2', '3', []),
    ('integral', '1/sqrt((x - 3)*(x + 2)*(x**2 + 1))', 'x', '-2', '3', []),
    ('integral', '1/sqrt((a - x)*(-b + x)*(q**2 + (-p + x)**2))', 'x', 'b', 'a', ['(q > 0) & (b < a)']),
    ('integral', 'x/sqrt((a - x)*(-b + x)*(q**2 + (-p + x)**2))', 'x', 'b', 'a', ['(q > 0) & (b < a)']),
    ('integral', '1/sqrt(x**3 + 1)', 'x', '2', '5', []),
    ('integral', '1/sqrt(1 - x**3)', 'x', '-oo', '1', []),
    ('integral', '1/sqrt(1 - x**3)', 'x', '-3', '1', []),
    ('integral', '1/sqrt(1 - x**3)', 'x', '-oo', '-2', []),
    ('integral', 'sqrt(x**3 + 1)', 'x', '-1', '0', []),
    ('integral', 'sqrt(x**3 + 1)', 'x', '0', '2', []),
    ('integral', 'x/sqrt(x**3 + 1)', 'x', '-1', '1', []),
    ('integral', 'x**2/sqrt(x**3 + 1)', 'x', '-1', '3', []),
    ('integral', '1/sqrt(a**3 + x**3)', 'x', '0', 'oo', []),
    ('integral', '1/sqrt(a**3 + x**3)', 'x', '-a', '0', []),
    ('integral', '1/sqrt(x**4 + 1)', 'x', '0', '1', []),
    ('integral', '1/sqrt(x**4 + x**2 + 1)', 'x', '0', 'oo', []),
    ('integral', '1/sqrt((1 - x**2)*(k**2 + x**2))', 'x', '-1', '1', []),
    ('integral', 'sqrt(x**3 + 1)', 'x', '-1', 'oo', []),
    ('integral', '1/sqrt((x - 3)*(x - 2)*(x**2 + 1))', 'x', '3', 'oo', []),
    ('integral', '1/sqrt((x - 3)*(x - 2)*(x**2 + 1))', 'x', '-oo', '2', []),
    ('integral', '1/sqrt((x - 3)*(x - 2)*(x**2 + 1))', 'x', '4', 'oo', []),
    ('integral', '1/sqrt((x - 3)*(x - 2)*(x**2 + 1))', 'x', '3', '4', []),
    ('integral', '1/sqrt((x - 3)*(x - 2)*(x**2 + 1))', 'x', '-oo', '0', []),
    ('integral', 'x/sqrt((x - 3)*(x - 2)*(x**2 + 1))', 'x', '3', '5', []),
    ('integral', '1/(x*sqrt((x - 3)*(x - 2)*(x**2 + 1)))', 'x', '3', 'oo', []),
    ('integral', 'x/sqrt((x - 3)*(x - 2)*(x**2 + 1))', 'x', '4', 'oo', []),
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x - 5))', 'x', '-2', '3', []),
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x + 5))', 'x', '-2', '1', []),
    ('integral', '1/((x + 1)*sqrt(x**3 + 1))', 'x', '0', 'oo', []),
    ('integral', 'x/((x + 1)*sqrt(x**3 + 1))', 'x', '0', 'oo', []),
    ('integral', '1/((x + 2)*sqrt(x**3 + 1))', 'x', '0', 'oo', []),
    ('integral', '1/((x + 2)**2*sqrt(x**3 + 1))', 'x', '0', 'oo', []),
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x - 1))', 'x', '0', '2', []),
    ('integral', '1/(x**2*sqrt(x**3 + 1))', 'x', '-1', '1', []),
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x - 1)**2)', 'x', '-2', '0', []),
    ('integral', '1/(x**2*sqrt(x**3 + 1))', 'x', '1', 'oo', []),
    # the mirror image of the pole inside the range (it was not handled:
    # None): the finite parts of the even and of the odd part
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x - 1))', 'x', '-2', '0', []),
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x - 1)**3)', 'x', '-2', '1/2', []),
    ('integral', 'sqrt((3 - x)*(x + 2)*(x**2 + 1))/(x - 2)**2', 'x', '-2', '1', []),
    ('integral', '1/(sqrt((3 - x)*(x + 2)*(x**2 + 1))*(x - 1)**2)', 'x', '3/2', '3', []),
    ('integral', '1/((x + 3)**2*sqrt(x**3 + 8))', 'x', '-1', 'oo', []),
    ('integral', '1/((x - 1)**2*sqrt(8 - x**3))', 'x', '-30', '-1', []),
    ('integral', '1/(x**2*sqrt(x**3 + 1))', 'x', '1/3', '4', []),
    ('integral', '1/sqrt((1 - x**2)*(c + x**2))', 'x', '-1', '1', ['c > 0']),
    ('integral', '1/sqrt((1 - x**2)*(c + x**2))', 'x', '-1', '1', []),
    ('integral', 'x/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '-2/5', '1/2', []),
    ('integral', 'x/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '2/5', '12/5', []),
    ('integral', 'x/sqrt((3 - x)*(x + 2)*(x**2 + 1))', 'x', '11/10', '3', []),
    ('integral', 'x/sqrt((x**2 + 1)*(x**2 + 4))', 'x', '-3', '2', []),
    ('integral', 'x**2/sqrt((x**2 - x + 2)*(x**2 + x + 1))', 'x', '-1', '3', []),
    ('integral', '1/(sqrt((x**2 + 1)*(x**2 + 4))*(x - 5))', 'x', '-oo', '2', []),
    # a range on which the radicand changes its sign: cut at its real roots
    ('integral', '1/sqrt(x*(1 - x)*(4 - x))', 'x', '0', '2', []),
    ('integral', '1/sqrt(x*(1 - x)*(4 - x))', 'x', '1', '4', []),
    ('integral', '1/sqrt((x**2 + 1)*(x + 2)*(x - 3))', 'x', '-2', '3', []),
    ('integral', '1/sqrt(x*(x - 1)*(x - 2))', 'x', '1/2', '3', []),
    ('integral', '1/sqrt(x*(x - 1)*(x - 2))', 'x', '5/4', '7/4', []),
    ('integral', '1/(sqrt(x - 1)*sqrt(x**2 - 4))', 'x', '0', '3', []),
    ('integral', '1/sqrt(x**3 - r**3)', 'x', '2', '3', ['r > 2', 'r < 3']),
    ('integral', '1/sqrt(x**3 - r**3)', 'x', '2', '3', ['r > 3']),
    ('integral', '1/sqrt(x**3 - r**3)', 'x', '2', '3', []),
    # a cubic with a complex pair and symbolic ends
    ('integral', '1/sqrt(x**3 - 1)', 'x', 'c', 'oo', ['c > 1']),
    ('integral', '1/sqrt(x**3 - 1)', 'x', '2', 'c', ['c > 2']),
    ('integral', '1/sqrt(x**3 - r**3)', 'x', '2', '3', ['r > 0', 'r < 2']),
    ('integral', '1/sqrt(x**3 + 8)', 'x', '2', '3', []),
    # a function of cos(x) under a root (cosine_substitution)
    ('integral', '1/sqrt(1/4 - cos(x))', 'x', '0', 'pi', []),
    ('integral', '1/sqrt(2 - cos(x))', 'x', '0', 'pi', []),
    ('integral', '1/sqrt(1/2 - cos(x))', 'x', '0', 'pi', []),
    ('integral', '1/sqrt(1/4 - cos(x))', 'x', '1', '3', []),
    ('cosine', 'sin(x)/sqrt(2 - cos(x))', 'x', '0', 'pi', []),
    ('cosine', '1/sqrt(2 - cos(x))', 'x', '0', '2*pi', []),
    ('cosine', '1/sqrt(2 - cos(x))', 'x', '-1', '1', []),
    ('cosine', '1/sqrt(2 - cos(x))', 'x', '0', 'pi', []),
    ('cosine', '1/sqrt(1/4 - cos(x))', 'x', '1', '3', []),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_elliptic(i: int) -> None:
    kind, text, variable, lower, upper, given = CASES[i]
    x = Symbol(variable)
    f = parse(text)
    assumptions = facts(given)
    if kind == 'integral':
        a, b = parse(lower), parse(upper)

        def python() -> object:
            found = elliptic_integral(f, x, a, b, assumptions or None)
            return None if found is None else Tuple(found.value, found.condition)
        got = outcome(lambda: rc.logic_call('elliptic', [Symbol('integral'), f, x, a, b, Tuple(*assumptions)]))
    elif kind == 'cosine':
        a, b = parse(lower), parse(upper)

        def python() -> object:
            found = cosine_substitution(f, x, a, b, assumptions or None)
            return None if found is None else Tuple(*found)
        got = outcome(lambda: rc.logic_call('elliptic', [Symbol('cosine'), f, x, a, b, Tuple(*assumptions)]))
        # (the fresh variable of the substitution is a dummy whose number is not compared)
        got = re.sub(r'_u\d+', 'u', got)
        if got != 'SKIP':
            assert got == re.sub(r'_u\d+', 'u', outcome(python)), text
        return
    elif kind == 'real_roots':
        def python() -> object:
            found = real_roots(f, x, assumptions or None)
            return None if found is None else Tuple(*found)
        got = outcome(lambda: rc.logic_call('elliptic', [Symbol('real_roots'), f, x, Tuple(*assumptions)]))
    else:
        def python() -> object:
            found = radicand(f, x)
            return None if found is None else Tuple(*found)
        got = outcome(lambda: rc.logic_call('elliptic', [Symbol('radicand'), f, x]))
    if got != 'SKIP':
        assert got == outcome(python), text


_r = Symbol('r', real=True)
_x = Symbol('x')
_cubic = sqrt((_x - _r) * (_x**2 + _r * _x + _r**2)) / (_x + 2)**3
_below = sqrt((_x - _r) * (_x**2 + _r * _x + _r**2 + 1)) / (_x + 3)**3
#: the cases of the typed fields of the constants (the real root of an
#: irreducible cubic, the root as the parameter with the decisions on an
#: interval of it, a value off an isolated point of the parameter, a range
#: with the mirror image of a pole, the one form in theta = acos(t))
NATIVE: list[tuple[Expr, Expr, Expr, list[Boolean]]] = [
    (sqrt(_x**3 - S.Half) / (_x + 2)**3, Integer(1), oo, []),
    (_x / sqrt(_x**3 + _x + 1), Integer(0), Integer(1), []),
    (_cubic, Integer(1), oo, [_r > 0, _r < 1]),
    (_cubic, Integer(1), oo, [to_boolean((_r > -2) & (_r < 0))]),
    (_cubic, Integer(1), oo, [_r < -2]),
    (_x / sqrt((_x - _r) * (_x**2 + _r * _x + _r**2 + 1)), Integer(0), Integer(1), [_r > -1, _r < 0]),
    # the mirror image of a pole in the range (the bug: sqrt(x**3 + 27)/(x + 2)**3
    # over (1, oo) had no value: the image of the pole -2 under the cosine
    # map is at tau in (0, 1), and the range holds -tau)
    *[(sqrt(_x**3 + cube) / (_x + 2)**3, Integer(1), oo, [])
      for cube in (Integer(27), Integer(64), Integer(9), Rational(25, 2), Integer(1000))],
    # the same with the pole itself in the range: the integral diverges
    (sqrt(_x**3 + 27) / (_x + 2)**3, Rational(-5, 2), Integer(1), []),
    (sqrt(_x**3 + 27) / (_x + 2)**3, Integer(-2), Integer(1), []),
    (sqrt(_x**3 + 27) / (_x + 2)**3, Integer(-3), oo, []),
    # (a simple pole in the range: divergent, whatever its principal value)
    (1 / ((_x + 2) * sqrt(_x**3 + 27)), Integer(-3), Integer(5), []),
    (1 / ((_x + 2) * sqrt(_x**3 + 27)), Integer(-2), Integer(5), []),
    # a range beyond the mirror image, on its side: principal values
    (sqrt(_x**3 + 27) / (_x + 2)**3, Integer(30), oo, []),
    # below the real root r > 0 by the position of the pole -3: its image
    # changes its side at r = 4, its mirror image is in the range for
    # 1/2 < r < 1 (this one had no value); on r > 0 as a whole the sign
    # varies and there is none
    (_below, Integer(0), _r, [_r > 0]),
    (_below, Integer(0), _r, [_r > 0, _r < S.Half]),
    (_below, Integer(0), _r, [_r > S.Half, _r < 1]),
    (_below, Integer(0), _r, [_r > 1, _r < 4]),
    (_below, Integer(0), _r, [_r > 4]),
    # a binomial cubic whose real root is u + v*sqrt(d), in the variable
    # x/|root| (the bug: the integral at the two values of the parameter
    # where its reduction sends the pole -2 to infinity had no value)
    *[(f, lower, oo, []) for constant in (10 - 6 * sqrt(3), 10 + 6 * sqrt(3), -7 - 5 * sqrt(2))
      for f, lower in ((sqrt(_x**3 - constant) / (_x + 2)**3, Integer(1)), (1 / sqrt(_x**3 - constant), Integer(6)),
                       (_x / ((_x + 1) * sqrt(_x**3 - constant)), Integer(6)))],
    # (a rational constant is left to the reduction of the numeric factors)
    (1 / sqrt(_x**3 - 2), Integer(2), oo, []),
]


@pytest.mark.parametrize('i', range(len(NATIVE)))
def test_elliptic_native(i: int) -> None:
    f, a, b, assumptions = NATIVE[i]

    def python() -> object:
        found = elliptic_integral(f, _x, a, b, assumptions or None)
        return None if found is None else Tuple(found.value, found.condition)
    got = outcome(lambda: rc.logic_call('elliptic', [Symbol('integral'), f, _x, a, b, Tuple(*assumptions)]))
    assert got != 'SKIP', 'not ported'
    assert got == outcome(python), f


_s = Symbol('s', positive=True)
#: Integral(1/((1 - n*s)*sqrt(s*(1 - s)*(1 - m*s))), (s, lower, 1)) with the
#: pole 1/n below the range: the principal values of Pi(n; phi | m) at both
#: ends, real (the elliptic function there is the principal value less an
#: imaginary constant)
THIRD_KIND: list[tuple[Expr, Expr, Expr]] = [
    (Integer(2), Rational(3, 10), Rational(3, 4)),
    (Rational(5, 4), S.Half, Rational(9, 10)),
    (Integer(7), Rational(1, 9), Rational(1, 5)),
]


@pytest.mark.parametrize('i', range(len(THIRD_KIND)))
def test_third_kind_beyond_its_pole(i: int) -> None:
    n, m, lower = THIRD_KIND[i]
    Q = 1 / (1 - n * _s)

    def python() -> object:
        return legendre_reduction(Reduction(Q, m, _s, lower, Integer(1)))
    got = outcome(lambda: rc.logic_call('elliptic', [Symbol('legendre'), Q, m, _s, lower, Integer(1), Tuple()]))
    assert got != 'SKIP', 'not ported'
    assert got == outcome(python), (n, m, lower)
    assert 'elliptic_pi(%s, %s)' % (n, m) not in got


def test_quadratic_cube_root() -> None:
    k = Symbol('k')
    numbers: list[Expr] = [10 - 6 * sqrt(3), 10 + 6 * sqrt(3), -7 - 5 * sqrt(2), Rational(5, 4) - 3 * sqrt(3) / 4,
                           1 + sqrt(2), Integer(8), sqrt(2) + sqrt(3), 1 + k * sqrt(2)]
    for number in numbers:
        got = outcome(lambda: rc.logic_call('elliptic', [Symbol('cube_root'), number]))
        assert got == outcome(lambda: quadratic_cube_root(number)), number
    assert str(quadratic_cube_root(numbers[0])) == '1 - sqrt(3)'


_r = Symbol('r', positive=True)
_c = Symbol('c', real=True)
_CUBIC = (_x - _r) * (_x**2 + _r * _x + _r**2 + 1)


def _at(number: Expr, n: int) -> Expr:
    return sqrt((_x - number) * (_x**2 + number * _x + number**2 + 1)) / (_x + 3)**n


#: the mirror image of a pole on either side of an end, or at it, the points at which a value is not defined, conjugate
#: roots with a square root of the parameter (test_elliptic_native.py)
PLACES: list[tuple[Expr, Expr, Expr, list[Boolean]]] = [
    (sqrt(_CUBIC) / (_x + 3), Integer(0), _r, []), (sqrt(_CUBIC) / (_x + 3)**3, Integer(0), _r, []),
    (sqrt(_CUBIC) / (_x + 3)**3, Integer(0), oo, []),
    (_at(S.Half, 2), Integer(0), S.Half, []), (_at(Integer(1), 3), Integer(0), oo, []),
    (_at(Integer(4), 4), Integer(0), Integer(4), []), (_at(Integer(4), 5), Integer(0), oo, []),
    (_at(Integer(1), 1), Integer(0), Integer(1), []),
    (sqrt(_x**3 + _r**3) / (_x + 2)**3, Integer(1), oo, [_r < 2]),
    (sqrt(_x**3 + _r**3) / (_x + 2)**3, Integer(1), oo, [_r > 2]),
    (sqrt(_x**3 - _r**3) / (_x + 1), _r, Integer(1), [_r < 1]),
    (sqrt(_x**3 - _r**3) * _x / (_x + 2), _r, Integer(1), [_r < 1]),
    (sqrt(_x**3 - _r**3) / (_x - 2), _r, Integer(1), [_r < 1]),
    (sqrt(_x * (_x**2 - _c)), Integer(1), Integer(2), [_c > 0, _c < 1]),
    (sqrt(_x * (_x**2 - _c)), Integer(1), Integer(2), [_c > 1, _c < 4]),
    (sqrt(_x * (_x**2 - _c)), Integer(1), Integer(2), [_c > 4]),
    (_x / (sqrt((_x - 1) * (_x**2 + _c * _x + 1)) * (_x + 2)), Integer(0), Integer(2), [_c < Rational(-5, 2)]),
    (_x / (sqrt((_x - 1) * (_x**2 + _c * _x + 1)) * (_x + 2)), Integer(0), Integer(2), [_c > Rational(5, 2)]),
]


@pytest.mark.parametrize('i', range(len(PLACES)))
def test_places_of_the_poles(i: int) -> None:
    f, lower, upper, within = PLACES[i]
    found = elliptic_integral(f, _x, lower, upper, within or None)
    assert found is not None
    got = outcome(lambda: rc.logic_call('elliptic', [Symbol('integral'), f, _x, lower, upper, Tuple(*within)]))
    assert got == outcome(lambda: Tuple(found.value, found.condition)), f
    settled = rc.logic_call('elliptic', [Symbol('settled'), f, _x, lower, upper, Tuple(*within)])
    assert str(settled) == str(isinstance(found, SettledValue)), f
