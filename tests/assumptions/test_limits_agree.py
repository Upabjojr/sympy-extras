"""The Rust port of ``assumptions/limits.py`` (``limit``, ``limit_seq``,
``series`` under assumptions on the parameters) against the Python one on
the calls of the tests (read with the core's parser and a reader of the
relations: plain symbols; the numbers of the dummies are not compared)."""
from __future__ import annotations

import re
from typing import Any, Callable

import pytest

from sympy_extras.assumptions.limits import limit, limit_seq, series
from sympy_extras.core import Integer, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, and_
from sympy_extras.core.parsing import parse
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt

from ..conftest import load

rc = load("sympy_extras_rs.core")


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return re.sub(r'\b_?([a-zA-Z]+)\d+\b', r'\1', str(r))


def expr(text: str) -> Expr:
    e = parse(text)
    assert isinstance(e, Expr)
    return e


def symbol(text: str) -> Symbol:
    s = parse(text)
    assert isinstance(s, Symbol)
    return s


def relation(text: str) -> Boolean:
    """A relation as the core prints it: ``Eq(a, b)``, ``a > b`` and the
    other inequalities (the core's parser reads expressions only)."""
    text = text.strip()
    if text.startswith('(') and text.endswith(')'):
        text = text[1:-1]
    if text.startswith('Eq(') and text.endswith(')'):
        lhs, rhs = text[3:-1].split(', ', 1)
        found = Eq(expr(lhs), expr(rhs))
        assert isinstance(found, Boolean)
        return found
    for op, build in (('>=', Ge), ('<=', Le), ('>', Gt), ('<', Lt)):
        if ' ' + op + ' ' in text:
            lhs, rhs = text.split(' ' + op + ' ', 1)
            made = build(expr(lhs), expr(rhs))
            assert isinstance(made, Boolean)
            return made
    raise ValueError(text)


def booleans(texts: list[str]) -> list[Boolean]:
    return [and_(*[relation(part) for part in t.split(' & ')]) for t in texts]


#: (operation, its arguments as strings, the assumptions last)
CASES: list[list[Any]] = [
    ['limit', 'exp(a*x)', 'x', 'oo', '+', ['a < 0']],
    ['limit', 'exp(a*x)', 'x', 'oo', '+', ['a > 0']],
    ['limit', 'exp(a*x)', 'x', 'oo', '+', ['Eq(a, 0)']],
    ['limit', 'x**a', 'x', 'oo', '+', ['a > 0']],
    ['limit', 'x**a', 'x', 'oo', '+', ['a < 0']],
    ['limit', 'x**a*log(x)', 'x', '0', '+', ['a > 0']],
    ['limit', 'sin(a*x)/x', 'x', '0', '+', []],
    ['limit', '(a/x + 1)**x', 'x', 'oo', '+', []],
    ['limit', 'a**x', 'x', 'oo', '+', ['(a > 0) & (a < 1)']],
    ['limit', 'a**x', 'x', 'oo', '+', ['a > 1']],
    ['limit', 'exp(a*x)', 'x', 'oo', '+', []],
    ['limit', 'x**a', 'x', 'oo', '+', []],
    ['limit', 'exp(a*x)', 'x', 'oo', '+', ['a >= 0']],
    ['limit', 'a*exp(-x**2)', 'x', 'oo', '+', []],
    ['series', 'sqrt(a**2 + x)', 'x', '0', 2, ['a > 0']],
    ['series', 'sqrt(a**2 + x)', 'x', '0', 2, ['a < 0']],
    ['series', 'log(a*x)', 'x', '1', 2, ['a > 0']],
    ['series', 'exp(a*x)', 'x', '0', 3, []],
    ['limit_seq', 'x**n/factorial(n)', 'n', []],
    ['limit_seq', '(1 + x/n)**n', 'n', []],
    ['limit_seq', '-log(n) + harmonic(n)', 'n', []],
    ['limit_seq', '(-1)**n/n', 'n', []],
    ['limit_seq', 'sin(pi*n)', 'n', []],
    ['limit_seq', 'a**n', 'n', ['(a > 0) & (a < 1)']],
    ['limit_seq', 'a**n', 'n', ['a > 1']],
    ['limit_seq', 'a**n', 'n', ['Eq(a, 1)']],
    ['limit_seq', 'a**n*n', 'n', ['(a > 0) & (a < 1)']],
    ['limit_seq', 'a**n/n', 'n', ['a > 1']],
    ['limit_seq', 'a**n', 'n', ['(a > -1) & (a < 0)']],
    ['limit_seq', 'a**n', 'n', ['a < -1']],
    ['limit_seq', 'a**n', 'n', ['a > 0']],
    ['limit_seq', 'a**n', 'n', []],
    ['limit_seq', 'n**a', 'n', ['a < 0']],
    ['limit_seq', 'n**a', 'n', []],
    ['limit', 'a**x', 'x', 'oo', '+', ['a < -1']],
    ['limit', 'a**x', 'x', 'oo', '+', ['Eq(a, -1)']],
    ['limit', 'a**x', 'x', 'oo', '+', ['(a > -1) & (a < 0)']],
    ['limit', 'a**x', 'x', 'oo', '+', ['Eq(a, 0)']],
    ['limit', '2*a**x', 'x', 'oo', '+', ['a < -1']],
    ['limit', 'a**x', 'x', 'oo', '+', []],
    ['limit', 'a**x', 'x', '-oo', '+', ['a < -1']],
    ['limit', 'a**(-x)', 'x', 'oo', '+', ['a < -1']],
    ['limit', 'a**(-x)', 'x', 'oo', '+', ['(a > -1) & (a < 0)']],
    ['limit', 'a**(2*x)', 'x', 'oo', '+', ['a < -1']],
    ['limit', 'a**x*x', 'x', 'oo', '+', []],
    ['limit', 'x**a*sin(x)', 'x', 'oo', '+', []],
    ['limit', 'sin(x)/x', 'x', 'oo', '+', []],
    ['limit', 'exp(x**2 + I*x)', 'x', 'oo', '+', []],
    ['limit', 'sqrt(x)*(x**(1/x) - 1)', 'x', '0', '-', []],
    ['limit', 'sqrt(x)*(x**(1/x) - 1)', 'x', '0', '+', []],
    ['limit', '(a*x + 1)/(b*x + 2)', 'x', 'oo', '+', []],
    ['limit', 'log(x**a + x**b)/log(x)', 'x', 'oo', '+', []],
    ['limit', 'atan(a*x)', 'x', 'oo', '+', []],
    ['limit', 'atan(x)', 'x', 'oo', '+', []],
    ['limit', 'x*exp(-x)', 'x', 'oo', '+', []],
    ['limit', '-a*(-I*log(-I*a + sqrt(-_t**2*a**2 + a**2)/(_t + 1))/2 + I*log(I*a + sqrt(-_t**2*a**2 + a**2)/(_t + 1))/2)', '_t', '0', '+', ['a < 0']],
    ['limit', '-a*(-I*log(-I*a + sqrt(-_t**2*a**2 + a**2)/(_t + 1))/2 + I*log(I*a + sqrt(-_t**2*a**2 + a**2)/(_t + 1))/2)', '_t', '0', '+', ['a > 0']],
]

#: the Python work of 41d90fe4 and bf7a74a6: cases over a symbolic order of
#: polylog, lerchphi and zeta (the parameter written with a positive dummy
#: or a BoundedDummy of its interval), the signs of zeta and gamma on
#: intervals, the conditions with the values of functions as variables
ORDER_CASES: list[list[Any]] = [
    ['limit', 'polylog(a, x)', 'x', '1', '-', []],
    ['limit', 'polylog(a, x)', 'x', '1', '-', ['a > 1']],
    ['limit', 'polylog(a, x)', 'x', '1', '-', ['a < 1']],
    ['limit', 'polylog(a, x)', 'x', '1', '-', ['Eq(a, 1)']],
    ['limit', 'polylog(a, x)', 'x', '1', '-', ['a > 3']],
    ['limit', 'polylog(2*a, x)', 'x', '1', '-', []],
    ['limit', 'lerchphi(x, a, 2)', 'x', '1', '-', []],
    ['limit', 'lerchphi(x, a, b)', 'x', '1', '-', ['b > 0']],
    ['limit', 'polylog(a, x)*(1 - x)**(1 - a)', 'x', '1', '-', []],
    ['limit', 'zeta(a, x)', 'x', '0', '+', []],
    ['limit', 'zeta(a, x)', 'x', '0', '+', ['a > 1']],
    ['limit', 'zeta(a, x)', 'x', '0', '+', ['a < 0']],
    ['limit', 'zeta(a, x)', 'x', '0', '+', ['a < 1']],
    ['limit', 'zeta(a, x)', 'x', '0', '+', ['(a > 0) & (a < 1)']],
    ['limit', 'x/gamma(a)', 'x', 'oo', '+', []],
    ['limit', 'sqrt(1 - x)*polylog(a, x)', 'x', '1', '-', ['(a > 0) & (a < 1)']],
    ['limit', 'sqrt(1 - x)*polylog(a, x)', 'x', '1', '-', []],
    ['limit', '(polylog(a, x) - zeta(a))/(1 - x)', 'x', '1', '-', ['a > 2']],
    ['limit', '(polylog(a, x) - zeta(a))/(1 - x)', 'x', '1', '-', ['(a > 1) & (a < 2)']],
    ['limit', '(polylog(a, x) - zeta(a))/(1 - x)', 'x', '1', '-', ['a > 1']],
    ['limit', '(polylog(a, x) - zeta(a) - zeta(a - 1)*log(x))/(1 - x)**2', 'x', '1', '-', ['a > 3']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['(a > -2) & (a < 0)']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['(a > -4) & (a < -2)']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['a < 0']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', []],
]

CASES = CASES + ORDER_CASES


@pytest.mark.parametrize('case', CASES)
def test_agrees(case: list[Any]) -> None:
    kind = case[0]
    facts = booleans(case[-1])
    args: list[Basic]
    if kind == 'limit':
        e, x, x0, d = expr(case[1]), symbol(case[2]), expr(case[3]), str(case[4])
        py = outcome(lambda: limit(e, x, x0, d, facts or None))
        args = [Symbol('limit'), e, x, x0, Symbol(d), Tuple(*facts)]
    elif kind == 'limit_seq':
        e, n = expr(case[1]), symbol(case[2])
        py = outcome(lambda: limit_seq(e, n, facts or None))
        args = [Symbol('limit_seq'), e, n, Tuple(*facts)]
    else:
        e, x, x0, k = expr(case[1]), symbol(case[2]), expr(case[3]), int(case[4])
        py = outcome(lambda: series(e, x, x0, k, facts or None))
        args = [Symbol('series'), e, x, x0, Integer(k), Tuple(*facts)]
    rs = outcome(lambda: rc.logic_call('assumption_limits', args))
    if rs == 'SKIP':
        pytest.skip('not ported')
    assert py == rs


def test_order_cases_count() -> None:
    assert len(ORDER_CASES) == 25


#: (the helper, the expression, the assumptions): the bounds of a parameter
#: which the facts give and the signs decided with them (gamma between its
#: poles, zeta between its real zeros)
SIGN_CASES: list[tuple[str, str, list[str]]] = [
    ('strict_bounds', 'a', ['(a > 0) & (a < 1)']),
    ('strict_bounds', 'a', ['(2*a - 1 > 0) & (3 > a) & (a > -5) & (a < 7)']),
    ('strict_bounds', 'a', ['a > 2']), ('strict_bounds', 'a', ['-a > 2']),
    ('strict_bounds', 'a', ['(a >= 0) & (a < 1)']), ('strict_bounds', 'a', ['(a > b) & (a < 1)']),
    ('decide_sign', 'gamma(1 - a)', ['(a > 1) & (a < 2)']), ('decide_sign', 'a - 1', ['(a > 1) & (a < 2)']),
    ('bounded_sign', 'a - 3/2', ['(a > 1) & (a < 2)']),
] + [('decide_sign', 'zeta(a)', ['(a > %s) & (a < %s)' % (low, high)])
     for low, high in (('0', '1'), ('-2', '0'), ('-2', '1'), ('-4', '-2'), ('-6', '-4'), ('-8', '-6'),
                       ('-7/2', '-5/2'), ('1', '2'), ('-3', '-1'), ('-5', '0'), ('0', '2'), ('-4', '-1'))]


@pytest.mark.parametrize('case', SIGN_CASES)
def test_signs_agree(case: tuple[str, str, list[str]]) -> None:
    from sympy_extras.assumptions.ask import _facts
    from sympy_extras.assumptions.limits import _bounded_sign, _decide_sign, _strict_bounds
    from sympy_extras.sets import Reals
    which, text, assumptions = case
    e = expr(text)
    facts = booleans(assumptions)
    symbols = set(e.free_symbols).union(*[f.free_symbols for f in facts])
    known = _facts(facts, Reals, symbols)
    py: object
    if which == 'strict_bounds':
        assert isinstance(e, Symbol)
        low, high = _strict_bounds(e, known)
        py = Tuple(Symbol('NONE') if low is None else low, Symbol('NONE') if high is None else high)
    else:
        found = (_decide_sign if which == 'decide_sign' else _bounded_sign)(e, known)
        py = Symbol('NONE') if found is None else found
    rs = outcome(lambda: rc.logic_call('assumption_limits', [Symbol(which), e, Tuple(*facts)]))
    assert rs == outcome(lambda: py), case


#: the Python work of 85ac18b7 and 58ecdad3: the real zeros of zeta are cases of
#: their own (each zero in a range bounded below, the classes Eq(Mod(a, 4), 0) and
#: Eq(Mod(a, 4), 2) otherwise, in which the parameter is written with an integer
#: dummy), and the singular term of polylog of a symbolic order at 1
ZETA_ZERO_CASES: list[list[Any]] = [
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['(a > -5) & (a < 0)']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['(a > -7) & (a < -3)']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['(a > -3) & (a < -1)']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['a > 1']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['(a > 0) & (a < 1)']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['(a > -30) & (a < 0)']],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['a < -3']],
    ['limit', 'x*zeta(a)', 'x', 'oo', '+', ['a > -5']],
    ['limit', 'x*zeta(1 - 2*a)', 'x', 'oo', '+', ['(a > 0) & (a < 4)']],
    ['limit', 'x*zeta(a)', 'x', 'oo', '+', ['a < 0']],
    ['limit', 'x*zeta(a)', 'x', 'oo', '+', []],
    ['limit', 'x**a*zeta(a, x + 1)', 'x', '0', '+', ['a < 0']],
    ['limit', '(1 - x)**(1 - a)*polylog(a, x)', 'x', '1', '-', ['a < 1']],
    ['limit', '(1 - x)**(1 - a)*polylog(a, x)', 'x', '1', '-', ['a < 0']],
    ['limit', 'polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)', 'x', '1', '-', ['a < 1']],
    ['limit', '(polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1) - zeta(a))/(1 - x)', 'x', '1', '-', ['a < 1']],
]


@pytest.mark.parametrize('case', ZETA_ZERO_CASES)
def test_zeta_zero_cases_agree(case: list[Any]) -> None:
    e, x, x0, d = expr(case[1]), symbol(case[2]), expr(case[3]), str(case[4])
    facts = booleans(case[-1])
    py = outcome(lambda: limit(e, x, x0, d, facts or None))
    rs = outcome(lambda: rc.logic_call('assumption_limits', [Symbol('limit'), e, x, x0, Symbol(d), Tuple(*facts)]))
    assert rs != 'SKIP', case
    assert py == rs


def test_zeta_zero_cases_count() -> None:
    assert len(ZETA_ZERO_CASES) == 16


#: the Python work of 79ab6520 and 485dcb24: the poles of a gamma function in a
#: parameter are cases, the sign cases of the value of a function reach the engine
POLE_CASES: list[list[Any]] = [
    ['limit', 'polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)', 'x', '1', '-', ['a > 1']],
    ['limit', 'polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)', 'x', '1', '-', []],
    ['limit', 'polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)', 'x', '1', '-', ['Eq(a, 2)']],
    ['limit', 'polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)', 'x', '1', '-', ['(a > 1) & (a < 4)']],
    ['limit', 'polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)', 'x', '1', '-', ['(a > 5/2) & (a < 3)']],
    ['limit', '1 + exp(-x)*gamma(2*a)', 'x', 'oo', '+', []],
    ['limit', '1 + exp(-x)*gamma(a)', 'x', 'oo', '+', ['(a > -3) & (a < 1)']],
    ['limit', '1 + exp(-x)*gamma(a)', 'x', 'oo', '+', ['a < -1/2']],
    ['limit', 'x*gamma(a)', 'x', '1', '+', []],
    ['limit', 'x/gamma(a)', 'x', '1', '+', []],
    ['limit', 'x**a*zeta(a, x)', 'x', '0', '+', ['Eq(a, 1)']],
    ['limit', 'exp(x*zeta(a))', 'x', 'oo', '+', ['a < 0']],
    ['limit', 'exp(x*zeta(a))', 'x', 'oo', '+', ['(a < 0) & (a > -2)']],
    ['limit', 'exp(x*zeta(a))', 'x', 'oo', '+', ['(a < -2) & (a > -4)']],
    ['limit', 'exp(x*gamma(a))', 'x', 'oo', '+', []],
    ['limit', 'exp(x*gamma(a))', 'x', 'oo', '+', ['(a > -1) & (a < 0)']],
    ['limit', 'x*gamma(a)*gamma(a + 1)', 'x', 'oo', '+', []],
]


@pytest.mark.parametrize('case', POLE_CASES)
def test_pole_cases_agree(case: list[Any]) -> None:
    e, x, x0, d = expr(case[1]), symbol(case[2]), expr(case[3]), str(case[4])
    facts = booleans(case[-1])
    py = outcome(lambda: limit(e, x, x0, d, facts or None))
    rs = outcome(lambda: rc.logic_call('assumption_limits', [Symbol('limit'), e, x, x0, Symbol(d), Tuple(*facts)]))
    assert rs != 'SKIP', case
    assert py == rs


def test_an_integer_parameter_at_the_poles_agrees() -> None:
    from sympy_extras.assumptions.facts import element
    from sympy_extras.sets import Integers
    e, x, a = expr('polylog(a, x) - gamma(1 - a)*(-log(x))**(a - 1)'), symbol('x'), symbol('a')
    facts: list[Boolean] = [a > 1, element(a, Integers)]
    py = outcome(lambda: limit(e, x, Integer(1), '-', facts))
    rs = outcome(lambda: rc.logic_call('assumption_limits',
                                       [Symbol('limit'), e, x, Integer(1), Symbol('-'), Tuple(*facts)]))
    assert py == rs == 'zoo'


def test_pole_cases_count() -> None:
    assert len(POLE_CASES) == 17
