"""The known bugs of batch 32 in the Rust port, but for the solvers: the
trigonometric and hyperbolic functions of their inverses, the equations with
``CRootOf``, the integrals of order terms and the indices of tensors. The
regression tests of the Python run on the Rust functions, and the results are
compared directly."""
from __future__ import annotations

import importlib
from typing import Any, Callable

import pytest

from sympy_extras.core import I, Integer, O, Rational, Symbol, eq, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.functions import (acos, acosh, acot, acoth, acsc, acsch, asec, asech, asin, asinh, atan, atan2, atanh,
                                    cos, exp, log, sin)
from sympy_extras.integrals.indefinite import indefinite_integral, order_integral
from sympy_extras.polys.complexrootof import ComplexRootOf, exact_algebraic

from .conftest import load

rc = load("sympy_extras_rs.core")
x, y = Symbol('x'), Symbol('y')
p, r = Symbol('p', positive=True), Symbol('r', real=True)
NONE = Symbol('NONE')

DIRECT: tuple[str, ...] = ('sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'sinh', 'cosh', 'tanh', 'coth', 'sech', 'csch')
INVERSES: list[Callable[[Any], Expr]] = [
    asin, acos, atan, acot, asec, acsc, asinh, acosh, atanh, acoth, asech, acsch]
ARGUMENTS: list[Expr] = [x, p, r, -x, 2*x, x + 1, sqrt(x), 1/x, x**2, I*x, Rational(1, 3), Rational(-2, 5), Integer(3),
                         Rational(1, 2) + I/3, sqrt(Integer(2))/2, exp(x)]


def _same(got: Basic, wanted: Basic) -> None:
    assert got == wanted and str(got) == str(wanted), (got, wanted)


def _python(name: str) -> Callable[[Expr], Expr]:
    function: Callable[[Expr], Expr] = getattr(importlib.import_module('sympy_extras.functions'), name)
    return function


@pytest.mark.parametrize('name', DIRECT)
def test_functions_of_their_inverses(name: str) -> None:
    f, rust = _python(name), getattr(rc, name)
    for inverse in INVERSES:
        for a in ARGUMENTS:
            for e in (inverse(a), -inverse(a), inverse(a) + pi, inverse(a) + I*pi/2, 2*inverse(a)):
                _same(rust(e), f(e))
    for b in (atan2(y, x), atan2(x, y), atan2(p, r), atan2(Integer(1), x), -atan2(y, x)):
        _same(rust(b), f(b))


@pytest.mark.parametrize('module, names', [
    ('sympy_extras.functions.elementary.tests.test_known_bugs_32', DIRECT)])
def test_known_of_the_functions(module: str, names: tuple[str, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module(module)
    for name in names:
        monkeypatch.setattr(known, name, getattr(rc, name))
    for table, functions in (('TRIG', names[:6]), ('HYPERBOLIC', names[6:])):
        rows = getattr(known, table)
        assert len(rows) == len(functions)
        monkeypatch.setattr(known, table, [(getattr(rc, name), mf) for name, (_, mf) in zip(functions, rows)])
    known.test_trigonometric_functions_of_inverse_functions()
    known.test_hyperbolic_functions_of_inverse_functions()
    known.test_atan2()


def _roots() -> list[Expr]:
    return [ComplexRootOf(f, k) for f, n in ((x**3 - 2, 3), (x**5 - x - 1, 5), (x**3 - x - 1, 3), (x**4 + 1, 4))
            for k in range(n)]


def test_equations_with_roots() -> None:
    cbrt2, root3 = 2**Rational(1, 3), sqrt(Integer(3))
    others: list[Expr] = [
        -Rational(5, 8) - I, Rational(3, 16) - Rational(17, 16)*I, -cbrt2/2 - cbrt2*root3*I/2, cbrt2, Integer(1),
        -cbrt2/2 + cbrt2*root3*I/2, sqrt(Integer(2))/2 + sqrt(Integer(2))*I/2, pi, x, pi + I]
    for root in _roots():
        for other in others:
            _same(rc.logic_call('eq', [root, other]), eq(root, other))
            _same(rc.logic_call('eq', [other, root]), eq(other, root))
            _same(rc.logic_call('ne', [root, other]), rc.logic_call('not_', [eq(root, other)]))


def test_equations_between_roots() -> None:
    roots = _roots()
    for k, a in enumerate(roots):
        for b in roots[k:]:
            _same(rc.logic_call('eq', [a, b]), eq(a, b))


def test_exact_algebraic() -> None:
    a, b = ComplexRootOf(x**3 - 2, 1), ComplexRootOf(x**3 - x - 1, 0)
    for e in (a, a**3 + sqrt(Integer(2)), a + 1, a*b, a**2, 1/a, b**Rational(1, 2), I*a, 1 + sqrt(Integer(2))*I, a + y,
              pi + a, pi, y, a**y, a**pi, Integer(3), Rational(2, 7), sqrt(1 + sqrt(Integer(2)))):
        value, got = exact_algebraic(e), rc.logic_call('crootof_minpoly', [e])
        if value is None:
            assert got == NONE, e
        else:
            assert [int(c) for c in got.args] == [int(c) for c in value.minpoly], e


ORDERS: list[Expr] = [
    O(x), O(x**2), O(Integer(1), x), O(1/x), O(x**-2), O(sqrt(x)), O(1/sqrt(x)), O(x**Rational(-3, 2)), O(x**2*log(x)),
    O(1/x, (x, oo)), O(Integer(1), (x, oo)), O(x**-3, (x, oo)), O(x**Rational(-3, 2), (x, oo)),
    O(1/sqrt(x), (x, oo)), O((x - 1)**2, (x, 1)), O(y**2), O(x*y), O(x**-2, (x, -oo))]


def test_integrals_of_order_terms() -> None:
    for o in ORDERS:
        wanted = order_integral(o, x)
        got = rc.logic_call('order_integral', [o, x])
        assert (got == NONE) if wanted is None else (got == wanted), o


SERIES: list[Expr] = [
    1/x + O(x**-3, (x, oo)), 2 + O(x), sin(x).series(x, 0, 4), cos(x).series(x, 0, 5), exp(y*x).series(x, 0, 3),
    atan(x).series(x, oo, 4), cos(x).series(x, pi, 3), 1/x + O(x), y*x + O(x**2), 1/x**2 + O(1/x), exp(x**2)*x + O(x**3)]


@pytest.mark.parametrize('f', ORDERS + SERIES)
def test_integrals_of_series(f: Expr) -> None:
    for special in (True, False):
        try:
            wanted = indefinite_integral(f, x, special_values=special)
        except TypeError:
            # (the order in a parameter, O(y**2), at a value of the parameter: an error in both)
            with pytest.raises(TypeError):
                rc.logic_call('indefinite', [Symbol('integral'), f, x, Symbol(str(special))])
            continue
        _same(rc.logic_call('indefinite', [Symbol('integral'), f, x, Symbol(str(special))]), wanted)
