"""The methods of the expressions ported last to the Rust core
(core/methods.rs, lambda.rs, containers.rs, random.rs, multidimensional.rs,
``nfloat``, ``factor_nc``, ``srepr`` and the print orders) against the Python
ones."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable

import pytest

from sympy_extras.core import (
    AlgebraicNumber, Dict, Expr, Float, Function, Integer, Lambda, Rational, Symbol, Tuple, Wild,
    nfloat, oo, pi, sqrt, sympify)
from sympy_extras.core import random as core_random
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import to_expr
from sympy_extras.core.exprtools import factor_nc
from sympy_extras.core.function import Derivative, Subs, WildFunction
from sympy_extras.core.multidimensional import vectorize
from sympy_extras.core.numbers import comp
from sympy_extras.core.parsing import parse
from sympy_extras.core.printing import printed_terms, srepr, sstr
from sympy_extras.core.symbol import symbols
from sympy_extras.core.sympify import SympifyLike
from sympy_extras.functions import Abs, exp, floor, gamma, sin

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
A, B, C = (Symbol(s, commutative=False) for s in 'ABC')
f, g = Function('f'), Function('g')
w = Wild('w')


def outcome(call: Callable[[], object]) -> str:
    """The result as text (with its tree), or the kind of the error."""
    try:
        value = call()
    except NotImplementedError as e:
        return 'NotImplementedError %s' % (e,)
    except ValueError:
        return 'ValueError'  # (and its subclasses)
    except Exception as e:  # the kind of error must agree
        return type(e).__name__
    return srepr(value) if isinstance(value, Basic) else repr(value)


def rust(name: str, *args: object) -> Callable[[], object]:
    return lambda: rc.core_extra_call(name, *args)


NODES: list[Expr] = [
    x, Integer(3), Rational(-1, 2), pi, x + y, 2*x*y, x**2 + 3*x + 1, x/y, (x + 1)/2, sin(x)**2, exp(2*x*y),
    A*B + 2*x*A, 3*x*A*B*A, x*A*B + y*B*A, A*x*B*C + A*C*B, A**2*B*x**2 + B, f(x) + f(y)*x**2, 1.5*x + 2, sqrt(2)*x**y,
    Derivative(f(x), x), Subs(Derivative(f(x), x), x, y + 1), -x - y, x**Rational(3, 2) + x**-2]

LAMBDAS: list[Lambda] = [Lambda(x, x), Lambda(x, x + y), Lambda((x, y), x + 2*y), Lambda((x, y), f(x)*y + z)]


@pytest.mark.parametrize('e', [*NODES, *LAMBDAS], ids=str)
def test_trees_and_two_terms(e: Basic) -> None:
    assert rc.core_extra_call('srepr', e) == srepr(e)
    assert rc.sstr(e) == str(e)
    assert rc.roundtrip(e) == e
    if isinstance(e, Expr):
        assert rc.core_extra_call('as_two_terms', e) == list(e.as_two_terms())
        assert outcome(rust('normal', e)) == outcome(e.normal)


@pytest.mark.parametrize('order', [None, 'lex', 'grlex', 'grevlex', 'rev-lex', 'old', 'none', 'nonsense'])
def test_print_orders(order: str) -> None:
    for e in NODES:
        assert outcome(rust('sstr', e, order)) == outcome(lambda: sstr(e, order=order)), e


def test_printed_terms() -> None:
    for e in NODES:
        terms = list(e.args) if e.is_Add else [e]
        exprs = [t for t in terms if isinstance(t, Expr)]
        assert rc.core_extra_call('printed_terms', exprs) == list(printed_terms(exprs)), e


def test_containers_and_algebraic_numbers() -> None:
    d = Dict({x: 1, y: x**2})
    alpha = AlgebraicNumber(sqrt(2), [1, 2])
    for e in (d, alpha, AlgebraicNumber(sqrt(3)), Tuple(d, x)):
        assert rc.roundtrip(e) == e
        assert rc.sstr(e) == str(e)
        assert rc.core_extra_call('srepr', e) == srepr(e)
        assert set(rc.core_extra_call('free_symbols', e)) == e.free_symbols
        assert outcome(rust('subs', e, {x: z})) == outcome(lambda: e.subs({x: z}))


@pytest.mark.parametrize('h', LAMBDAS, ids=str)
def test_lambda(h: Lambda) -> None:
    for values in ([y], [y, x], [z + 1], [x*y, z], [2, 3, 4]):
        given = [to_expr(v) for v in values]
        assert outcome(rust('lambda_call', h, given)) == outcome(lambda: h(*given)), values
    assert set(rc.core_extra_call('free_symbols', h)) == h.free_symbols
    for rule in ({x: y}, {x: Integer(2)}, {y: x}, {y: z + x}, {z: y}):
        got, expected = rc.core_extra_call('subs', h, rule), h.subs(rule)
        assert got.dummy_eq(expected) and str(got) == str(expected), rule
    assert len(rc.core_extra_call('canonical_variables', h)) == len(h.canonical_variables)
    mine, theirs = rc.core_extra_call('as_dummy', h), h.as_dummy()
    assert mine.dummy_eq(theirs) and str(mine) == str(theirs)


def test_lambda_of_a_wrong_kind_and_rcall() -> None:
    with pytest.raises(TypeError):
        rc.core_extra_call('lambda', [x + 1], x)
    e = Tuple(Lambda(x, x**2), y)
    assert outcome(rust('rcall', e, [z])) == outcome(lambda: e.rcall(z))


def test_dummy_eq_and_free_patterns() -> None:
    pairs: list[tuple[Basic, Basic]] = [
        (Lambda(x, x), Lambda(y, y)), (Lambda(x, x), Lambda(y, y + 1)), (LAMBDAS[2], Lambda((y, x), y + 2*x)), (x, y)]
    for a, b in pairs:
        assert rc.core_extra_call('dummy_eq', a, b) == a.dummy_eq(b)
        assert rc.core_extra_call('dummy_eq', a, b, x) == a.dummy_eq(b, x)
    trees: list[Basic] = [x + y, Lambda(x, x + y), x + y + z, NODES[20]]
    for t in trees:
        for p in (x, y, x + y, Integer(1)):
            assert rc.core_extra_call('has_free', t, [p]) == t.has_free(p), (t, p)
            assert rc.core_extra_call('has_xfree', t, [p]) == t.has_xfree({p}), (t, p)


def test_queries_with_patterns() -> None:
    for e in NODES[:14]:
        for p in (x, w*x, x**w, sin(w), w + 1):
            assert outcome(rust('count', e, p)) == outcome(lambda: e.count(p)), (e, p)
            assert set(rc.core_extra_call('find', e, p)) == e.find(p), (e, p)
            for exact in (False, True):
                got = rc.core_extra_call('replace', e, p, w + 1, exact)
                result, mapping = e.replace(p, w + 1, map=True, exact=exact)
                assert (got[0], dict(got[1])) == (result, mapping), (e, p, exact)


@pytest.mark.parametrize('e', NODES, ids=str)
def test_coeff(e: Expr) -> None:
    wanted: list[Expr] = [x, y, x*y, A, B, A*B, x*A, Integer(1), Integer(2), Integer(-1), sqrt(2), x + y, f(x)]
    for v in wanted:
        for n in (0, 1, 2):
            for right in (False, True):
                assert outcome(rust('coeff', e, v, n, right)) == outcome(lambda: e.coeff(v, n, right)), (v, n, right)


def test_as_independent_of_bound_symbols() -> None:
    e = Subs(f(x), x, y)*x*z
    for s in (x, y, z):
        assert rc.core_extra_call('as_independent', e, s, False) == list(e.as_independent(s, as_Add=False))


@pytest.mark.parametrize('e', [e for e in NODES if not e.has(oo)], ids=str)
def test_as_terms(e: Expr) -> None:
    assert outcome(rust('as_terms', e)) == outcome(e.as_terms)


def test_floor_division() -> None:
    values: list[Expr] = [Integer(7), Integer(-7), Rational(3, 2), Integer(0), x, pi, Float(36.0), Float(0.1)]
    for a in values:
        for b in values:
            assert outcome(rust('floor_div', a, b)) == outcome(lambda: a//b), (a, b)


def test_invert() -> None:
    cases: list[tuple[Expr, Expr, list[Symbol]]] = [
        (x + y, x**2 + 1, [x]), (x**2 - 1, 2*x - 1, []), (x*y + 1, x**3 - y, [x]), (x + y, (x + y)*x, [x]),
        (x, y, [x]), (1/x, x**2 + y, [x]), (x + y, x**2 + 1, [x, y]), (Integer(3), Integer(5), []),
        (y*x**2 + 1, x**3 + z, [x])]
    for a, b, gens in cases:
        assert outcome(rust('invert', a, b, gens)) == outcome(lambda: a.invert(b, *gens)), (a, b, gens)


def test_integrate() -> None:
    for e in (x**2, 1/x, 3*x*y + 1/x**2, sqrt(x), x**2*sin(y), Integer(2), sin(x)):
        assert outcome(rust('integrate', e, x)) == outcome(lambda: e.integrate(x)), e
    bounds = (x, Integer(0), y)
    assert outcome(rust('integrate', x**2 + x, bounds)) == outcome(lambda: (x**2 + x).integrate(bounds))
    assert outcome(rust('integrate', x*y, x, y)) == outcome(lambda: (x*y).integrate(x, y))
    assert outcome(rust('integrate', x**3)) == outcome((x**3).integrate)
    assert outcome(rust('integrate', x*y)) == outcome((x*y).integrate)


def test_is_hypergeometric() -> None:
    k = Symbol('k')
    for e in (gamma(k), 2**k, sin(k), k**2 + 1, f(k)):
        assert rc.core_extra_call('is_hypergeometric', e, k) == e.is_hypergeometric(k), e


def test_factor_nc() -> None:
    cases: list[Expr] = [
        A*B + A*C, (A*(B + C)).expand(), (x*A*(B + C)).expand(), ((A + B)**2).expand(), A*B - B*A, (A*(A + B)*B).expand(),
        x**2 + 2*x + 1, 2*A + 2*B, ((x*(A + 2))**2).expand()]
    for e in cases:
        assert outcome(rust('factor_nc', e)) == outcome(lambda: factor_nc(e)), e


def test_nfloat() -> None:
    for e in (x**2 + Rational(1, 3), x**Rational(1, 2)*pi, sin(Integer(2)*x), 2**x, Tuple(x, Integer(2)), oo, Float(0.5)):
        for n in (5, 15, 30):
            for exponent in (False, True):
                assert outcome(rust('nfloat', e, n, exponent)) == outcome(lambda: nfloat(e, n, exponent)), (e, n)


def test_substitution_of_floats_first() -> None:
    # (a float counts for half a node: the order of a mapping)
    e = Float(2.5)*x + 2*y + x*y
    for rule in ({Float(2.5)*x: y, 2*y: z, x*y: x}, {x: y, y: x, x*y: z}):
        assert outcome(rust('subs', e, rule)) == outcome(lambda: e.subs(rule)), rule


def test_random_numbers_and_verification() -> None:
    for s in range(5):
        core_random.seed(s)
        assert rc.core_extra_call('random_complex_number', s) == core_random.random_complex_number()
        core_random.seed(s)
        assert rc.core_extra_call('random_complex_number', s, True, 1e-3) == \
            core_random.random_complex_number(rational=True, tolerance=1e-3)
    assert rc.core_extra_call('verify_numerically', 1, sin(2*x), 2*sin(x)*sin(x + pi/2)) is True
    assert rc.core_extra_call('verify_numerically', 1, sin(2*x), 2*sin(x)) is False
    assert rc.core_extra_call('test_derivative_numerically', 1, sin(x)*x**3, x) is True


def test_vectorize() -> None:
    def product(*args: Expr) -> Expr:
        result: Expr = Integer(1)
        for a in args:
            result = result*a if isinstance(a, Expr) else result
        return result
    cases: list[tuple[tuple[int, ...], tuple[object, ...]]] = [
        ((0,), ([x, y], z)), ((0, 1), ([x, y], [z, pi])), ((), ([x, [y, z]], [x, pi])), ((1,), (x, y)), ((3,), (x, y))]
    for positions, args in cases:
        assert rc.core_extra_call('vectorize_mul', list(positions), *args) == vectorize(*positions)(product)(*args)


def test_symbols_and_comp() -> None:
    for names in ('x', 'x y', 'x, y', 'x:3', 'a1:3 b', 'x,', ':2', 'x:', 'a:b'):
        assert rc.core_extra_call('symbols', names) == symbols(names), names
    numbers: list[Expr] = [pi, Float(3.1416), Float(3.14159265358979), Integer(3), Rational(1, 3), Float(0.333, 3), x]
    for a in numbers:
        for b in numbers:
            for tol in (None, 1e-3, 0.0):
                assert outcome(rust('comp', a, b, tol)) == outcome(lambda: comp(a, b, tol)), (a, b, tol)


def test_the_known_facts_and_the_common_ones() -> None:
    from sympy_extras.core.assumptions import assumptions, common_assumptions
    p, n = Symbol('p', positive=True), Symbol('n', integer=True)
    exprs: list[Expr] = [Integer(2), p, n, x, pi, n**2 + 1, -p, Integer(0)]
    for check in (None, ['positive', 'zero', 'integer', 'real']):
        for e in exprs:
            assert dict(rc.core_extra_call('assumptions', check, e)) == assumptions(e, check), (e, check)
            for other in exprs:
                assert dict(rc.core_extra_call('common_assumptions', check, e, other)) == \
                    common_assumptions([e, other], check), (e, other, check)
        assert dict(rc.core_extra_call('common_assumptions', check)) == common_assumptions([], check) == {}


VALUES: list[SympifyLike] = [
    3, True, 1.5, float('inf'), float('nan'), 1e-20, 0.1, -2.5, Fraction(2, 6), 'x + 1', '(x, y)', '[1, 2', 'x ==', '1.50',
    '2.5e3*x', 'Eq(x, y)', 'x > 1', [1, 'x'], (x, 2.0), {'x': 1}, {x: [1, 2]}]


@pytest.mark.parametrize('value', VALUES, ids=repr)
def test_sympify(value: SympifyLike) -> None:
    assert outcome(rust('sympify', value)) == outcome(lambda: sympify(value))


TEXTS = [
    '1.5 + x', '0.1', '1.20e-3', '1e400', '.5*x', 'Lambda(x, x**2)', 'Lambda((x, y), x + y)', 'Limit(sin(x)/x, x, 0)',
    'Limit(1/x, x, 0, dir="-")', 'Integral(x, x)', 'Integral(x, (x, 0, 1))', 'Sum(1/n**2, (n, 1, oo))', 'Sum(x, x)',
    'Derivative(f(x), x)', 'Derivative(f(x), x, 2)', 'Derivative(f(x), (x, 2))', 'Derivative(f(x), (x, n))',
    'Derivative(f(x), (x, -1))', 'Derivative(f(x), (x, 1/2))', 'Derivative(x**2)', 'diff(x**2, x)', 'diff(x**2, x, -1)',
    'Tuple(x, 1)', 'Acos(x)', 'polarify(x)', 'Transpose(x)', 'Piecewise((x, x > 0), (1, True))', 'x[1]', '[x, y]',
    'f("x")', 'x = 1']


@pytest.mark.parametrize('evaluate', [True, False])
@pytest.mark.parametrize('text', TEXTS)
def test_parse(text: str, evaluate: bool) -> None:
    assert outcome(rust('parse', text, evaluate)) == outcome(lambda: parse(text, evaluate))


def test_wild_functions() -> None:
    F = WildFunction('F', nargs=1)
    for e in (f(x), f(x)*2, f(x, y), sin(x) + 1, x):
        for p in (F, F*2, F + 1):
            assert outcome(rust('count', e, p)) == outcome(lambda: e.count(p)), (e, p)


def test_derivatives_of_abstract_nodes() -> None:
    from sympy_extras.core.mod import mod
    cases: list[Expr] = [mod(x**2, y), mod(y, x), mod(sin(x), 3), AlgebraicNumber(sqrt(2)), Abs(Symbol('r', real=True)),
                         floor(x)]
    for e in cases:
        assert outcome(rust('diff', e, x)) == outcome(lambda: e.diff(x)), e
