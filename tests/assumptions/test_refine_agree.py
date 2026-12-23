"""The Rust ports of ``assumptions/refine.py`` (``refine``) and
``assumptions/resolve.py`` (``resolve``) against the Python ones."""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Eq, Expr, Ne, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, false
from sympy_extras.core.mod import mod
from sympy_extras.functions import abs_, atan2, floor, log, max_, piecewise, sign
from sympy_extras.sets import Complexes, Integers, Reals, Set
from sympy_extras.assumptions.facts import element
from sympy_extras.assumptions.quantifiers import Exists, ForAll
from sympy_extras.assumptions.refine import refine, simplify
from sympy_extras.assumptions.resolve import resolve

from ..conftest import load

rc = load("sympy_extras_rs.core")
a, b, c, x, y, n = (Symbol(name) for name in 'abcxyn')


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


def rust(arm: str, e: Basic, assumptions: Sequence[Basic], domain: Optional[Basic]) -> str:
    return outcome(lambda: rc.logic_call(arm, [e, Tuple(*assumptions), domain if domain is not None else Symbol('NONE')]))


REFINE: list[tuple[Union[Expr, Boolean], list[Boolean], Optional[Set]]] = [
    # the maximum of a number which is not real (90361fb2)
    (max_(sqrt(x), 1) > x, [x < -1], None), (max_(log(x), 1) > x, [x < -1], None), (max_(x, 1) > x - 1, [x < -1], None),
    (abs_(x - 1) + sqrt(x**2), [x > 2], None), (sqrt(x**2 - 2*x + 1), [x > 1], None),
    (log(x**2) + sqrt(x**2*y**2), [x > 0, y > 0], None), (sign(x*y), [x > 0, y < 0], None),
    (max_(x, x**2), [x > 0, x < 1], None), (floor(n + 1), [element(n, Integers)], None),
    (atan2(y, x - 1), [x > 1], None), ((x > 0) & (y > 0), [x > 1], None), (x*y > 0, [x > 0, y > 0], None),
    (mod(n**2 + n, 2), [element(n, Integers)], None), (abs_(x**2 - 1), [x > 1], None),
    (piecewise((x, x > 0), (-x, True)), [x > 1], None), (sqrt(x**2), [], Reals),
    (ForAll(y, x*y**2 >= 0), [x > 0], None), (abs_(x*y), [x < 0, y > 0], None),
    # the core's refine only on the subexpressions without a symbol (a
    # symbol is a Boolean for Python): 1/(1 - x), not -1/(x - 1)
    (1/(1 - x), [x > -1, x < 1], None), (1/sqrt(x**2 - 2*x + 1), [x > -1, x < 1], None),
]

RESOLVE: list[tuple[Boolean, list[Boolean], Optional[Set]]] = [
    (ForAll(x, x**2 + b*x + c > 0), [], None), (Exists(y, Eq(x**2 + y**2, 1)), [], None),
    (ForAll(x, Exists(y, y > x)), [], None), (Exists(y, ForAll(x, y > x)), [], None),
    (Exists(x, Eq(2*x, y)), [], Integers), (Exists(x, Eq(a*x, 1)), [], Complexes),
    (Exists(x, x**2 < a), [a > -1], None), (ForAll(x, x**2 >= 0), [], Integers), (x**2 < 4, [], None),
    (Exists(x, (x > a) & (x < b)), [], None),
]


@pytest.mark.parametrize('i', range(len(REFINE)))
def test_refine(i: int) -> None:
    e, assumptions, domain = REFINE[i]
    got = rust('assume_refine', e, assumptions, domain)
    if got != 'SKIP':
        assert got == outcome(lambda: refine(e, assumptions, domain)), (e, assumptions)


@pytest.mark.parametrize('i', range(len(RESOLVE)))
def test_resolve(i: int) -> None:
    f, assumptions, domain = RESOLVE[i]
    got = rust('assume_resolve', f, assumptions, domain)
    if got != 'SKIP':
        assert got == outcome(lambda: resolve(f, domain, assumptions)), (f, assumptions, domain)


def test_refine_with_the_maximum_of_a_power_which_is_not_real() -> None:
    # z < -3/4 makes z**(1/3) a non-real number: the maximum with the negative dummy of z raised ValueError
    from sympy_extras.core import Rational
    z = Symbol('z')
    third = Rational(1, 3)
    condition = (2*z + Rational(1, 2) < -1) & (max_(z**third, 1) > z)
    e = max_(z**third, 1) + z
    cases: list[tuple[Expr, Boolean, Optional[Set]]] = [
        (z**2, condition, Integers), (z**2, (z < -1) & (max_(z**third, 1) > z), None), (e, z < -1, None)]
    for expr, assumption, domain in cases:
        found = outcome(lambda: refine(expr, assumption, domain))
        assert rust('assume_refine', expr, [assumption], domain) == found == str(expr)


def test_simplify_relation_with_a_symbol_which_is_not_real() -> None:
    # (the bug: a relation with one real symbol was solved for it whatever the sign of the coefficient with the other
    # symbols, as SymPy does: r*i**2 > 0 for imaginary i)
    r, i, z = Symbol('r', real=True), Symbol('i', imaginary=True), Symbol('z', real=False)
    relations: list[Boolean] = [r*i**2 > 0, r*i**2 + 1 > 0, 2*r**2*i**2 - 4*r > 0, i*r > 0, Eq(2*r*i, 4*i), Eq(r*z, 1),
                              r + z > 1, 2*r - 4 > 0]
    for e in relations:
        assert outcome(lambda: rc.logic_call('assume_simplify', [e, Tuple(), Symbol('NONE')])) == outcome(lambda: simplify(e)), e


def test_a_relation_does_not_hold_where_a_side_is_undefined() -> None:
    # the convention of solve (d94a2712), although the substitution gives zoo != -1
    x = Symbol('x')
    for e in (Ne(1/x, -1), ~Eq(1/x, -1), Ne(1/x, 0), Ne(1/x**2, 1), 1/x > -1):
        for domain in (Symbol('NONE'), Reals):
            found = rc.logic_call('assume_simplify', [e, Tuple(), domain])
            assert found == simplify(e, domain=None if domain == Symbol('NONE') else Reals), (e, domain)
            assert found.subs(x, 0) == false, (e, domain)
