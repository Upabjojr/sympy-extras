"""``transpose``, ``adjoint``, ``rem``, ``cbrt``, ``root`` and ``real_root``
of the Rust core against the Python: the values, their printed forms, the
facts, derivatives, series, conjugates and numerical values of the nodes."""

from __future__ import annotations

from typing import Any

import pytest

from ..conftest import load
from .test_rewrites_misc_agree import outcome


def _matrices() -> list[Any]:
    from sympy_extras.core import I, Symbol
    from sympy_extras.core.relational import gt
    from sympy_extras.functions import adjoint, conjugate, exp, piecewise, sin, transpose
    x, y, r = Symbol('x'), Symbol('y'), Symbol('r', real=True)
    a, b, n = Symbol('A', commutative=False), Symbol('B', commutative=False), Symbol('n', integer=True)
    h, k = Symbol('H', hermitian=True, commutative=False), Symbol('K', antihermitian=True, commutative=False)
    return [x, r, I*x, x + I*y, a, h, k, a*b, h*a, 2*a, x*a, I*a*b, a + b, a + x, a**2, a**n, a**x, h**2, k*h, adjoint(a),
            transpose(a), conjugate(a), transpose(a)*b, adjoint(a*b) + a, exp(a), exp(a + I*b), sin(a), sin(x),
            piecewise((a, gt(r, 0)), (b*a, True)), transpose(sin(a)), adjoint(sin(a))]


@pytest.mark.parametrize("name", ['transpose', 'adjoint'])
def test_transpose_and_adjoint(rust: Any, name: str) -> None:
    from sympy_extras import functions
    from sympy_extras.printing.latex import latex
    rc = load("sympy_extras_rs.core")
    f = getattr(functions, name)
    for e in _matrices():
        assert outcome(lambda: rc.sstr(rc.logic_call(name, [e]))) == outcome(lambda: f(e)), e
        node = f(e)
        assert rc.roundtrip(node) == node, node
        assert rc.facts(node).get('commutative') == node.is_commutative, node
        assert outcome(lambda: rc.sstr(rc.conjugate(node))) == outcome(lambda: functions.conjugate(node)), node
        assert outcome(lambda: rc.sstr(rc.logic_call(name, [node]))) == outcome(lambda: f(node)), node
        assert rc.latex(node) == latex(node), node


def test_derivatives_of_the_nodes(rust: Any) -> None:
    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.functions import adjoint, transpose
    from sympy_extras.functions.elementary.miscellaneous import rem
    rc = load("sympy_extras_rs.core")
    x, y, a = Symbol('x'), Symbol('y'), Symbol('A', commutative=False)
    for e, s in ((rem(x, 2), x), (rem(x, y), y), (rem(x**2, y), x), (transpose(a), a), (transpose(a), x), (adjoint(a), a),
                 (rem(x, 2)**2, x)):
        assert outcome(lambda: rc.sstr(rc.diff(e, s))) == outcome(lambda: e.diff(s)), (e, s)
    for e in (rem(x + 1, 2), rem(x, y), rem(5, x + 3)):
        for op, args in (('nseries', [e, x, Integer(3)]), ('leading', [e, Tuple(x)])):
            got = outcome(lambda: rc.sstr(rc.logic_call('series', [Symbol(op), *args])))
            assert got == outcome(lambda: e.nseries(x, n=3) if op == 'nseries' else e.as_leading_term(x)), (op, e)


def test_rem(rust: Any) -> None:
    from sympy_extras.core import I, Integer, Rational, Symbol, nan, oo, pi
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import sqrt
    from sympy_extras.functions.elementary.miscellaneous import rem
    rc = load("sympy_extras_rs.core")
    x, y, i = Symbol('x'), Symbol('y'), Symbol('i', integer=True)
    values = [Integer(0), Integer(7), Integer(-7), Integer(2), Rational(7, 3), Rational(-5, 2), Integer(1), x, y, -x, i, pi,
              sqrt(2), I, oo, -oo, nan, x + 1]
    for p in values:
        for q in values:
            assert outcome(lambda: rc.sstr(rc.logic_call('rem', [p, q]))) == outcome(lambda: rem(p, q)), (p, q)
    for p, q in ((pi, Integer(2)), (-pi, Integer(2)), (Integer(7), sqrt(2)), (Integer(-7), sqrt(3)), (pi, -sqrt(2))):
        expected = numeric_value(rem(p, q), 80)
        found = rc.numeric_value(rc.logic_call('rem', [p, q]), 80)
        assert found is not None and expected is not None
        assert abs(float(found[0]) - float(expected.real)) < 1e-14 and found[1] == 0, (p, q)


def test_roots(rust: Any) -> None:
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.functions.elementary.miscellaneous import cbrt, real_root, root
    rc = load("sympy_extras_rs.core")
    x, r, n, p = Symbol('x'), Symbol('r', real=True), Symbol('n'), Symbol('p', positive=True)
    arguments = [Integer(-8), Integer(8), Integer(-2), Integer(16), Rational(-27, 8), Integer(0), x, r, p, -p, x + 1]
    for a in arguments:
        assert outcome(lambda: rc.sstr(rc.logic_call('cbrt', [a]))) == outcome(lambda: cbrt(a)), a
        assert outcome(lambda: rc.sstr(rc.logic_call('real_root', [a]))) == outcome(lambda: real_root(a)), a
        for m in (Integer(1), Integer(-1), Integer(2), Integer(3), Integer(-3), n, Integer(0)):
            assert outcome(lambda: rc.sstr(rc.logic_call('real_root', [a, m]))) == outcome(lambda: real_root(a, m)), (a, m)
            for k in (0, 1, 2):
                assert outcome(lambda: rc.sstr(rc.logic_call('root', [a, m, Integer(k)]))) \
                    == outcome(lambda: root(a, m, k)), (a, m, k)
    for e in (cbrt(-2) + x, x**cbrt(-3), root(-p, 5)*x, cbrt(cbrt(-2)), root(-2, 4)):
        assert outcome(lambda: rc.sstr(rc.logic_call('real_root', [e]))) == outcome(lambda: real_root(e)), e
