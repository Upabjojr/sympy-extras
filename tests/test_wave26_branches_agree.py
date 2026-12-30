"""The known bugs of batch 35 (KA and KB) in the Rust port against the Python,
on the inputs of its regression tests
(``integrals/tests/test_known_bugs_35_KA.py`` and ``_KB.py``): the powers and
logarithms off their principal branches in the antiderivatives, the condition
of an exponential on the principal sheet, the finite ranges scaled by a
parameter and the Bessel functions of half an odd integer order."""
from __future__ import annotations

import re
from typing import Callable, Final, Sequence

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.core.relational import gt
from sympy_extras.functions import (Ei, besseli, besselj, besselk, bessely, erf, erfc, erfi, exp, log, sinh)
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import (branch_nodes, indefinite_integral, is_antiderivative,
                                               verified_antiderivative)
from sympy_extras.integrals.meijerint import _elementary_half_orders, meijerint_definite

from .conftest import load

rc = load("sympy_extras_rs.core")
x, t = Symbol('x'), Symbol('t')
a, b, c, p, q, v = (Symbol(name) for name in 'a b c p q v'.split())
r = Symbol('r', real=True)
A, S = Symbol('a', positive=True), Symbol('s', positive=True)
NONE = Symbol('NONE')


def _text(f: Callable[[], Basic]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = f()
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError'
    except Exception as error:
        return type(error).__name__
    return re.sub(r'\b_?([a-zA-Z]+(?:_[a-z]+)*)_?\d+\b', r'\1', str(found))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


INTEGRANDS: Final[list[tuple[Expr, Symbol, list[Boolean]]]] = [
    (exp(x**Rational(9, 4))**Rational(3, 2)/x, x, []),
    (exp(x**Rational(9, 4))**Rational(3, 2)/x, x, [gt(x, 0)]),
    (exp(r**Rational(9, 4))**Rational(3, 2)/r, r, []),
    (exp(2*x**2)**Rational(3, 2), x, []),
    (exp(2*x**2)**Rational(3, 2), x, [gt(x, 0)]),
    (sqrt(x**3), x, []),
    (sqrt(x**3), x, [gt(x, 0)]),
    (sqrt((x**2 + 1)**3), x, []),
    (sqrt((r**2 + 1)**3), r, []),
    (x*exp(-x**4), x, []),
    ((a**(c*sqrt(x**2)))**v, x, []),
    (1/(x*sqrt(exp(x))), x, []),
    (1/(r*sqrt(exp(r))), r, []),
    (x*exp(x)**x, x, []),
    (log(exp(x)), x, []),
    (x*log(exp(x)), x, []),
    ((x + 1)*exp(x)/log(x*exp(x)), x, []),
    (x**2/(b**2/(4*c) + b*x + c*x**2)**Rational(5, 2), x, [gt(b, 0), gt(c, 0)]),
    (sqrt(exp(x)) + sqrt(x**3), x, []),
]


@pytest.mark.parametrize('case', range(len(INTEGRANDS)))
def test_antiderivatives(case: int) -> None:
    f, s, facts = INTEGRANDS[case]
    nodes = Tuple(*(Tuple(n.node, n.principal, n.logarithm) for n in branch_nodes(f, s, facts)))
    assert _text(lambda: _call('indefinite', Symbol('branch_nodes'), f, s, Tuple(*facts))) == str(nodes)
    assert _text(lambda: _call('indefinite', Symbol('integral'), f, s, Symbol('True'), Tuple(*facts))) == \
        _text(lambda: indefinite_integral(f, s, facts))


def test_methods() -> None:
    n = Symbol('n')
    for f in (exp(c*x**n)**v, erf(x)*erf(2*x), (x + 1)*exp(x)/log(x*exp(x)), sqrt(exp(x)) + sqrt(x**3)):
        def expected() -> Basic:
            found = verified_antiderivative(f, x)
            return NONE if found is None else Tuple(found[0], Symbol(found[1].replace(' ', '_')))
        assert _text(lambda: _call('indefinite', Symbol('verified'), f, x)) == _text(expected)


def test_checks_off_the_principal_branches() -> None:
    three = Rational(3, 2)
    cases: list[tuple[Expr, Expr, Sequence[Boolean]]] = [
        (4*Ei(3*x**Rational(9, 4)/2)/9, exp(x**Rational(9, 4))**three/x, []),
        (4*Ei(3*x**Rational(9, 4)/2)/9, exp(x**Rational(9, 4))**three/x, [gt(x, 0)]),
        (sqrt(3)*sqrt(pi)*erfi(sqrt(3)*x)/6, exp(2*x**2)**three, []),
        (2*x**Rational(5, 2)/5, sqrt(x**3), []),
        (2*x**Rational(5, 2)/5, sqrt(x**3), [gt(x, 0)]),
        (2*x*sqrt(x**3)/5, sqrt(x**3), []),
        (-sqrt(pi)*erfc(sqrt(x**4))/4, x*exp(-x**4), []),
        (x*exp(c*v*sqrt(x**2)*log(a))/(c*v*sqrt(x**2)*log(a)), (a**(c*sqrt(x**2)))**v, []),
        (Ei(-x/2), 1/(x*sqrt(exp(x))), []),
        (log(x**2)**2/4, log(x**2)/x, []),
        (exp(x**2)/2, x*exp(x)**x, []),
    ]
    for F, f, facts in cases:
        verdict = is_antiderivative(F, f, x, list(facts))
        expected = NONE if verdict is None else true if verdict else false
        found = _call('indefinite', Symbol('check'), F, f, x, Tuple(*facts))
        assert str(found) == str(expected), (F, f)


DEFINITE: Final[list[tuple[Expr, Symbol, Expr, Expr, list[Boolean]]]] = [
    (exp(-p*t)*sinh(t)**3, t, Integer(0), oo, [gt(p, 3)]),
    (exp(-S*t)*sinh(A*t)**2, t, Integer(0), oo, [gt(S - A, 0), gt(S - 2*A, 0)]),
    (sqrt(1 + x**2/p**2), x, Integer(0), p, []),
    (sqrt(1 + x**2/p**2), x, -p, 2*p, []),
    (sqrt(x)/sqrt(p), x, Integer(0), p, []),
    (log(x/p), x, Integer(0), p, []),
]


@pytest.mark.parametrize('case', range(len(DEFINITE)))
def test_definite_integrals(case: int) -> None:
    f, s, lower, upper, facts = DEFINITE[case]
    assert _text(lambda: _call('definite', Symbol('integral'), f, s, lower, upper, Tuple(*facts), Tuple())) == \
        _text(lambda: definite_integral(f, (s, lower, upper), facts))


def test_conditions_of_the_theorems() -> None:
    for f in (exp(t)*exp(-q*t), t*exp(-S*t)*besselj(Rational(-1, 2), t)**2,
              t*exp(-c*t)*besselj(Rational(-1, 2), t)**2):
        def expected() -> Basic:
            found = meijerint_definite(f, t, Integer(0), oo)
            return NONE if found is None else Tuple(*found)
        assert _text(lambda: _call('meijerint', Symbol('definite'), f, t, Integer(0), oo)) == _text(expected)


def test_bessel_functions_of_half_odd_order() -> None:
    for f in (besselj, bessely, besseli, besselk):
        for order in (Rational(-1, 2), Rational(1, 2), Rational(5, 2), Rational(-7, 2), Integer(1), Rational(1, 3)):
            e = x*f(order, 2*x) + 1
            assert str(_call('meijerint', Symbol('half_orders'), e)) == str(_elementary_half_orders(e))
