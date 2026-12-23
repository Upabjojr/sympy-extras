"""``rewrite`` of the complex, integer, piecewise and discontinuous
functions, of the logical connectives, equations, sums, products and sets
of sets against its Rust port (the rules of ``functions/_rewrites_misc.py``
and the ``besselj`` rules of the trigonometric functions), compared by the
printed form with the dummies renumbered; no rule may be refused as not
ported."""

from __future__ import annotations

import re
from typing import Any, Callable

import pytest

from ..conftest import load

TARGETS = ['Piecewise', 'Heaviside', 'sign', 'conjugate', 'atan2', 'atan', 'arg', 'log', 'im', 're', 'floor', 'ceiling',
           'frac', 'Abs', 'SingularityFunction', 'DiracDelta', 'HeavisideDiracDelta', 'KroneckerDelta', 'ITE', 'Nor',
           'Nand', 'Or', 'And', 'Add', 'Product', 'Sum', 'FiniteSet', 'PowerSet', 'besselj', 'NoSuchTarget']


def outcome(f: Callable[[], Any]) -> str:
    """The printed value, dummies by order of appearance, or the error."""
    try:
        text = str(f())
    except Exception as exc:
        # (the message of a missing port must not pass for Python's NotImplementedError)
        return 'ERROR %s%s' % (type(exc).__name__, ' not ported' if 'not ported' in str(exc) else '')
    names: dict[str, str] = {}
    return re.sub(r'\b_[A-Za-z]\w*', lambda g: names.setdefault(g.group(0), '_d%d' % len(names)), text)


def _functions() -> list[Any]:
    from sympy_extras.core import Function, I, Integer, Rational, Symbol
    from sympy_extras.functions import (abs_, max_, min_, arg, atan2, ceiling, cos, cot, csc, dirac_delta, floor, frac,
                                        heaviside, im, re as real_part, sec, sign, sin, tan)
    from sympy_extras.functions.special.singularity_functions import SingularityFunction
    from sympy_extras.functions.special.tensor_functions import KroneckerDelta
    x, y, z = Symbol('x', real=True), Symbol('y', real=True), Symbol('z')
    w, i, j = Symbol('w', imaginary=True), Symbol('i', integer=True), Symbol('j', integer=True)
    f = Function('f')
    half = Rational(1, 2)
    nodes = [g(u) for g in (abs_, sign, arg, real_part, im) for u in (x, z, w, x + I*y, 2*x - 1, x*z, f(x))]
    nodes += [atan2(y, x), atan2(y, z), atan2(x + 1, 2), atan2(z, x)]
    nodes += [g(u) for g in (floor, ceiling, frac) for u in (x, z, x/2, x + half, -x)]
    nodes += [x % 3, z % y, (x**2) % half]
    nodes += [g(*u) for g in (max_, min_) for u in ((x, y), (x, 1), (x, y, 2), (x, x**2, y, 0))]
    nodes += [dirac_delta(x), dirac_delta(2*x - 2), dirac_delta(x, 2), dirac_delta(-x, 1), dirac_delta(x**2 - 1),
              dirac_delta(x**2 + 1), dirac_delta(x, 5), dirac_delta(x - y), dirac_delta(x*y)]
    nodes += [heaviside(x), heaviside(x, 0), heaviside(x, 1), heaviside(1 - x), heaviside(3*x + 2), heaviside(x**2 - 1),
              heaviside(x - y), heaviside(z, y)]
    nodes += [SingularityFunction(x, a, n) for a in (Integer(0), y, Integer(2)) for n in (-4, -2, -1, 0, 1, 3, i)]
    nodes += [SingularityFunction(2*x, 0, -1)]
    nodes += [KroneckerDelta(i, j), KroneckerDelta(i, j + 1), KroneckerDelta(i, 2)]
    nodes += [g(u) for g in (sin, cos, tan, cot, sec, csc) for u in (z, 2*x + 1, x*y)]
    nodes += [abs_(x) + sign(y)*floor(x), max_(abs_(x), y)**2, heaviside(x)*dirac_delta(x - 1), abs_(floor(x)), sign(max_(x, y))]
    return nodes


def _nodes() -> list[Any]:
    from sympy_extras.concrete.expr_with_limits import product_, sum_
    from sympy_extras.core import Integer, Symbol, oo
    from sympy_extras.core.logic import and_, ite, not_, or_, xor
    from sympy_extras.core.relational import eq, ge, gt, le, lt, ne
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    x, y, i, j = Symbol('x', real=True), Symbol('y', real=True), Symbol('i', integer=True), Symbol('j', integer=True)
    p, q, r, s = Symbol('p'), Symbol('q'), Symbol('r'), Symbol('s')
    nodes: list[Any] = [
        piecewise((x, eq(i, j)), (y, True)), piecewise((x, ne(i, j)), (y, True)),
        piecewise((x, and_(eq(i, j), eq(i, 2))), (y, ne(j, 3)), (0, True)),
        piecewise((x, or_(eq(i, j), ne(i, 2))), (y, True)), piecewise((x, not_(or_(eq(i, j), eq(i, 2)))), (y, True)),
        piecewise((x, gt(x, 0)), (y, True)), piecewise((x, eq(i, j))),
        piecewise((p, gt(x, 0)), (q, True)), piecewise((p, gt(x, 1)), (q, lt(x, -1)), (r, True)),
        piecewise((p, gt(x, 0)), (q, le(x, 0))), piecewise((p, gt(x, 0)), (q, gt(x, 1))),
        piecewise((p, or_(gt(x, 2), lt(x, 0))), (q, ge(x, 1)), (r, True)), Piecewise((p, s), (q, True)),
        piecewise((p, gt(x, y)), (q, True)), piecewise((p, gt(x, y)), (q, lt(x, y))),
        piecewise((p, gt(x, 0)), (q, gt(y, 0)), (r, True)), piecewise((p, eq(x**2, 4)), (q, True)),
        ite(gt(x, 0), p, q), ite(s, p, q), ite(s, gt(x, 0), q), ite(gt(x, 0), ite(s, p, q), r),
        and_(p, q), and_(gt(x, 0), lt(y, 1), r), or_(p, q), or_(not_(p), gt(x, 0), r), xor(p, q), xor(p, q, r),
        xor(p, gt(x, 0), q, r), not_(and_(p, q)),
        eq(x, y), eq(x, 0), eq(Integer(0), x), eq(2*x + 1, y**2), ne(x, y), lt(x, y),
        sum_(1/i**2, (i, 1, 5)), sum_(x**i, (i, 0, oo)), sum_(i*j, (i, 1, j), (j, 1, 3)), sum_(p**i, (i, 0, 4)),
        product_(i, (i, 1, 5)), product_(x + i, (i, 0, j)), sum_(1/i, (i, 1, 4)) + product_(i**2, (i, 1, 3))]
    return nodes


def _agree(e: Any, name: str) -> None:
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.core.basic import Basic
    rc = load("sympy_extras_rs.core")
    got = outcome(lambda: rc.sstr(rc.logic_call('rewrite', [e, Symbol(name), Integer(1)])))
    assert got == outcome(lambda: Basic.rewrite(e, name)), (e, name)


@pytest.mark.parametrize("name", TARGETS)
def test_functions(rust: Any, name: str) -> None:
    for e in _functions():
        _agree(e, name)


@pytest.mark.parametrize("name", TARGETS)
def test_logic_piecewise_sums(rust: Any, name: str) -> None:
    for e in _nodes():
        _agree(e, name)


@pytest.mark.parametrize("name", ['FiniteSet', 'PowerSet'])
def test_power_sets(rust: Any, name: str) -> None:
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.sets.sets import EmptySet, FiniteSet, Interval, set_of_sets
    from sympy_extras.sets.powerset import PowerSet
    one, two, x = Integer(1), Integer(2), Symbol('x')
    empty = EmptySet
    nodes = [PowerSet(FiniteSet(one, two)), PowerSet(empty), PowerSet(PowerSet(empty)), PowerSet(FiniteSet(x)),
             PowerSet(Interval(0, 1)), PowerSet(FiniteSet(one, two)).rewrite('FiniteSet'), FiniteSet(one, two),
             set_of_sets(empty), set_of_sets(empty, FiniteSet(one)),
             set_of_sets(empty, FiniteSet(one), FiniteSet(two), FiniteSet(one, two)),
             set_of_sets(empty, FiniteSet(one), FiniteSet(two), FiniteSet(Integer(3))),
             set_of_sets(empty, FiniteSet(one), FiniteSet(two))]
    for e in nodes:
        _agree(e, name)


def test_the_values_are_kept(rust: Any) -> None:
    """The rewritten forms have the values of the functions (the rules are
    checked for themselves, not only against the Python)."""
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.core.evalf import numeric_value
    rc = load("sympy_extras_rs.core")
    x, y, z = Symbol('x', real=True), Symbol('y', real=True), Symbol('z')
    point = {x: Rational(7, 3), y: Rational(-5, 4), z: Rational(4, 5)}
    compared = 0
    for e in _functions():
        if not e.free_symbols <= {x, y, z}:
            continue
        for name in ('Piecewise', 'Heaviside', 'sign', 'atan', 'floor', 'frac', 'Abs', 'besselj'):
            r = rc.subs(rc.logic_call('rewrite', [e, Symbol(name), Integer(1)]), list(point.items()))
            value, expected = rc.numeric_value(r, 80), numeric_value(e.subs(point), 80)
            if value is None or expected is None:
                continue
            compared += 1
            assert abs(complex(float(value[0]), float(value[1])) - complex(expected)) < 1e-12, (e, name)
    assert compared > 100
