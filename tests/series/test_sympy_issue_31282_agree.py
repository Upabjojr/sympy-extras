"""The Rust port of the fixes of the findings of sympy/sympy#31282 (limits,
order terms, residues, formal power series, Fourier series, sequences,
singularities) against the Python, on the calls of the Python regression
tests, by the label of the issue."""
from __future__ import annotations

from typing import Any, Callable, Optional

import pytest

import sympy_extras.functions as fn
from sympy_extras.core import Add, Function, I, Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import expand_func
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order, order
from sympy_extras.functions import (
    Ci, Ei, abs_, acot, arg, atan, cos, erf, erfi, exp, factorial, ff, floor, frac, gamma, lerchphi, li, log, loggamma, rf,
    sin, sqrt, tan, zeta)
from sympy_extras.integrals.antiderivative import discontinuities, singularities
from sympy_extras.series import residue
from sympy_extras.series.formal import FormalPowerSeries, FiniteFormalPowerSeries, fps
from sympy_extras.series.fourier import FiniteFourierSeries, FourierSeries, fourier_series
from sympy_extras.series.sequences import RecursiveSeq, SeqBase, SeqFormula, SeqPer

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, w, b, n, m = (Symbol(s) for s in 'x y w b n m'.split())
negative = Symbol('m', negative=True)
real = Symbol('r', real=True)
k = Symbol('k', integer=True, nonnegative=True)
size = Symbol('n', integer=True, nonnegative=True)
zero, one, half = Integer(0), Integer(1), Rational(1, 2)


def shown(r: object) -> str:
    """The text of a result: ``None`` as the empty Tuple or ``NONE`` of the
    bindings, a list as a Tuple."""
    if r is None or str(r) in ('NONE', '()'):
        return 'None'
    if isinstance(r, list):
        return str(Tuple(*r)) if r else 'None'
    if isinstance(r, bool):
        return str(r).lower()
    return str(r).lower() if str(r) in ('True', 'False') else str(r)


def outcome(f: Callable[[], object]) -> str:
    try:
        return shown(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:   # the kind of error must agree
        return type(e).__name__


def agree(rust: Callable[[], object], python: Callable[[], object], what: object) -> None:
    got = outcome(rust)
    if got == 'SKIP':
        pytest.skip('not ported')
    assert got == outcome(python), what


def series_call(name: str, *args: Basic) -> object:
    return rc.logic_call('series', [Symbol(name), *args])


def label(i: object) -> str:
    return str(i)


# ---------------------------------------------------------------------------
# limits

LIMITS: list[tuple[str, Any, Symbol, Any, str]] = [
    ('l1', (sqrt(1 + y + y*exp(-1/y)) - sqrt(1 + y))/y, y, zero, '+'),
    ('l1', (1/(1 + y + y*exp(-1/y)) - 1/(1 + y))/y, y, zero, '+'),
    ('l1', x*(sqrt(x**3 + x**2 + x*exp(-x)) - sqrt(x**3 + x**2)), x, oo, '+'),
    ('l1', (exp(-sqrt(x)) + sqrt(exp(x)))**2 - (sqrt(exp(x)) + log(x)/x)**2, x, oo, '+'),
    ('l4', negative + sqrt(negative**2 + 1), negative, -oo, '+'),
    ('l4', negative + sqrt(negative**2 + negative), negative, -oo, '+'),
    ('l4', abs_(negative + 1)/negative, negative, -oo, '+'),
    ('l4', sqrt(-negative)/sqrt(negative), negative, -oo, '+'),
    ('l5', arg(real + I*real**2)/real, real, zero, '+'), ('l5', (abs_(-1 + I*x) - 1)/x, x, zero, '+'),
    ('l5', x/abs_(sqrt(x**2 - 1)), x, Integer(-1), '+'),
    ('l7', rf(x**2, x)/x**(2*x), x, oo, '+'), ('l7', rf(x, x)*gamma(x)/gamma(2*x), x, oo, '+'),
    ('l7', ff(x**2, x)/x**(2*x), x, oo, '+'),
    ('l9', cos(log(x)), x, zero, '-'), ('l9', sin(log(x - x**2)), x, zero, '-'), ('l9', cos(log(x) + I), x, zero, '-'),
    ('l9', cos(log(x)), x, zero, '+'),
    ('l10', exp(1/x**2 + I/x), x, zero, '+'), ('l10', x**(1/x), x, zero, '-'), ('l10', exp(x + I), x, oo, '+'),
    ('l10', I*exp(x), x, oo, '+'), ('l10', exp(exp(x) + I/x), x, oo, '+'),
    ('l13', exp(-x*atan(Integer(2))), x, oo, '+'), ('l13', x**atan(x + 2), x, zero, '+'),
    ('l13', x**(-atan(x + 2)), x, zero, '+'),
    ('l16', 1/x - sin((x**Rational(3, 2) + sqrt(x) + 1)**3), x, oo, '+'),
    ('l16', exp(-x) - sin((sqrt(x)*(x + 1) + 1)**3), x, oo, '+'),
    ('l17', x*loggamma(1/x), x, zero, '+-'), ('l17', zeta(1/x), x, zero, '+-'),
    ('gammas', -gamma(size + 1)/(gamma(k)*gamma(size + 2 - k)), k, oo, '+'), ('gammas', 1/gamma(3 - k), k, oo, '+'),
    ('gammas', 5**k*gamma(k)/gamma(3 - k)**2 + 1/k + 2, k, oo, '+'),
    ('gammas', 1/(gamma(x)*gamma(3 - x)), x, oo, '+'), ('gammas', 1/gamma(3 - x), x, oo, '+'),
    ('gammas', 1/gamma(Rational(7, 2) - k), k, oo, '+'), ('gammas', gamma(2 - k)/gamma(3 - k), k, oo, '+')] + [
    # exponential integrals next to their logarithmic points from one side
    ('p7', f - log(w) + (1 - exp(-w))/w - 1, w, zero, d)
    for c in (1, -1, 2, -3) for d in '+-' for f in (Ei(c*w), li(1 + c*w))]


@pytest.mark.parametrize('i', range(len(LIMITS)), ids=lambda i: '%s-%s' % LIMITS[i][:2])
def test_limits(i: int) -> None:
    _, e, z, z0, d = LIMITS[i]
    agree(lambda: series_call('limit', e, z, z0, Symbol(d)), lambda: limit(e, z, z0, d), (e, z, z0, d))


# ---------------------------------------------------------------------------
# order terms, residues, expansions at infinity

Point = tuple[Symbol, Any]

ORDERS: list[tuple[Any, list[Point]]] = [
    (sqrt(x)*sqrt(x + 1) - x, [(x, oo)]), (sqrt(x**2 + 1) - x, [(x, oo)]), (sqrt(x**2 + 1) + x, [(x, -oo)]),
    (x + y, [(x, oo), (y, oo)]), (x + y, [(x, zero), (y, zero)]), (x - 1, [(x, one)]), (zero, [(x, zero)]),
    (x**2*log(x), [(x, zero)]), (x*(1 - log(1/x))/sqrt(x*y), [(x, oo)])]


@pytest.mark.parametrize('i', range(len(ORDERS)), ids=lambda i: str(ORDERS[i]))
def test_order(i: int) -> None:
    e, at = ORDERS[i]
    agree(lambda: series_call('order', e, Tuple(*[Tuple(*p) for p in at])), lambda: order(e, *at), (e, at))


CONTAINS: list[tuple[Any, Any]] = [
    (order(sqrt(x**2 + 1) + x, (x, -oo)), 1/x), (order(x + y, (x, oo), (y, oo)), x*y),
    (order(x + y, (x, 0), (y, 0)), x*y), (order(x - 1, (x, 1)), x**2 - 1), (order(x - 1, (x, 1)), sqrt(x - 1))]


@pytest.mark.parametrize('i', range(len(CONTAINS)), ids=lambda i: str(CONTAINS[i]))
def test_order_contains(i: int) -> None:
    o, e = CONTAINS[i]
    assert isinstance(o, Order)
    agree(lambda: series_call('contains', o, e), lambda: o.contains(e), (o, e))


@pytest.mark.parametrize('e', [x**2*exp(1/x), x**2*log(x)], ids=str)
def test_o2_getn(e: Any) -> None:
    o = order(e)
    assert isinstance(o, Order)
    agree(lambda: series_call('getn', o), o.getn, e)


# (o4, o8: the sums with an order term)
SUMS: list[tuple[Any, ...]] = [
    (order(x + y, (x, oo), (y, oo)), x*y), (x, Integer(-1), order(x - 1, (x, 1))),
    (x**2, Integer(-1), order(x - 1, (x, 1))), (x, Integer(-1), order(sqrt(x - 1), (x, 1))),
    (x**2, order(x - 1, (x, 1))), (sqrt(x - 1), order(x - 1, (x, 1)))]


@pytest.mark.parametrize('i', range(len(SUMS)), ids=lambda i: str(SUMS[i]))
def test_o8_sums_with_an_order_term(i: int) -> None:
    terms = SUMS[i]

    def total() -> Basic:
        found: Any = Integer(0)
        plain: Any = Add(*[t for t in terms if not isinstance(t, Order)])
        for t in terms:
            if isinstance(t, Order):
                found = plain + t
        return found if isinstance(found, Basic) else plain
    agree(lambda: series_call('add', Tuple(*terms)), total, terms)


SUBS: list[tuple[Any, Any, Any]] = [
    (order(x*y, x, y), x, y), (order(x + y, x, y), y, x), (order(x*y, x, y), x, y**2), (order(x - 1, (x, 1)), x, one)]


@pytest.mark.parametrize('i', range(len(SUBS)), ids=lambda i: str(SUBS[i]))
def test_o5_o10_substitution_in_an_order(i: int) -> None:
    o, old, new = SUBS[i]
    agree(lambda: series_call('subs', o, old, new), lambda: o.subs(old, new), SUBS[i])


@pytest.mark.parametrize('power', [0, 1, 2, 3, 5])
@pytest.mark.parametrize('f', [exp, sin, cos], ids=['exp', 'sin', 'cos'])
def test_o2_residue_at_an_essential_singularity(power: int, f: Any) -> None:
    e = x**power*f(1/x)
    agree(lambda: series_call('residue', e, x, zero), lambda: residue(e, x, 0), e)


EXPANSIONS: list[tuple[Any, Any, int]] = [
    (2*erf(x), oo, 6), (x*erf(x), oo, 6), (erf(-x), oo, 6), (erf(x), -oo, 6), (2*erfi(x), oo, 6), (2*Ei(x), oo, 4),
    # (eec32e29: the printed forms which changed)
    (fn.besseli(zero, x), oo, 4), (fn.besselk(zero, x), oo, 4), (fn.lowergamma(half, x), oo, 4)]


@pytest.mark.parametrize('i', range(len(EXPANSIONS)), ids=lambda i: str(EXPANSIONS[i]))
def test_expansions_at_infinity(i: int) -> None:
    e, at, terms = EXPANSIONS[i]
    agree(lambda: series_call('series', e, x, at, Integer(terms), Symbol('+')), lambda: e.series(x, at, terms), e)


# ---------------------------------------------------------------------------
# formal power series

#: ('fps', f, x0, dir), ('diff'|'integrate', s, v), ('product'|'compose', s, t), ('inverse', s)
Spec = tuple[Any, ...]


def python_formal(spec: Spec) -> Any:
    kind = spec[0]
    if kind == 'fps':
        return fps(spec[1], x, spec[2], spec[3])
    s = python_formal(spec[1])
    if not isinstance(s, FormalPowerSeries):
        raise ValueError("no formal power series")
    if kind == 'diff':
        return s.diff(spec[2])
    if kind == 'integrate':
        return s.integrate(spec[2])
    if kind == 'inverse':
        return s.inverse(x)
    t = python_formal(spec[2])
    return s.product(t, x) if kind == 'product' else s.compose(t, x)


def encoded_formal(spec: Spec) -> Basic:
    if spec[0] == 'fps':
        return Tuple(Symbol('fps'), spec[1], x, spec[2], Integer(spec[3]))
    return Tuple(Symbol(spec[0]), *[encoded_formal(a) if isinstance(a, tuple) else a for a in spec[1:]])


def S(f: Any, x0: Any = zero, direction: int = 1) -> Spec:
    return ('fps', f, x0, direction)


POINTS: list[Spec] = [
    S(1/(1 + x), oo), S(exp(1/x), oo), S(1/(1 + x), -oo), S(exp(1/x), -oo), S(exp(2*x), zero, -1), S(log(x), one),
    S(exp(x), Integer(2)), S(exp(x), Integer(2), -1), S(cos(x) + log(x)), S(exp(x)/x**3), S(sqrt(x)*exp(1/x), oo),
    S(sqrt(x - 1)*exp(x), one), S(sqrt(-x)*exp(x), zero, -1)]

FORMAL: list[tuple[Spec, str, int]] = [
    (S(atan(x/(1 + x))), 'truncate', 6), (S(atan(x/(1 + x))), 'polynomial', 12), (S(1/(x**2 + x + 1)), 'polynomial', 6),
    (S(b*exp(x) + sin(x)), 'polynomial', 5), (S(x**n*cos(x) + x**(n + 1)*sin(x)), 'polynomial', 5),
    (S(exp(b*x)*sin(x)), 'polynomial', 4), (S((1 + x)**b), 'polynomial', 3),
    (('diff', S(exp(b*x)*sin(x)), b), 'polynomial', 5), (('integrate', S(exp(b*x)), b), 'polynomial', 4),
    (('diff', S(exp(x)), b), 'polynomial', 4)] + [
    (spec, 'polynomial', 5) for point in POINTS for spec in (point, ('diff', point, x), ('integrate', point, x))] + [
    (('integrate', point, x), 'function', 0) for point in POINTS] + [
    (('inverse', S(1 + x*log(1 + x))), 'polynomial', 6),
    (('compose', S(1 + x*log(1 + x)), S(sin(x))), 'polynomial', 6),
    (('compose', S(exp(x)), S(x*log(1 + x))), 'polynomial', 6),
    (('inverse', S(b*exp(x))), 'polynomial', 3), (('product', S(exp(x)), S(b*exp(x))), 'polynomial', 3),
    (('inverse', S(cos(x) + log(x))), 'polynomial', 3),
    (('compose', S(exp(x), one), S(x**2, one)), 'polynomial', 5),
    (('compose', S(exp(x), one, -1), S(x**2, one, -1)), 'polynomial', 5),
    (('compose', S(exp(x), one), S(log(x), one)), 'polynomial', 3),
    (S(cos(x) + log(x)), 'truncate', 1), (S(cos(x) + log(x)), 'item', 0), (S(cos(x) + log(x)), 'item', 1),
    (S(Ci(x)), 'truncate', 1), (S(exp(x)/x**3), 'truncate', 1), (S(exp(x)/x**3), 'truncate', -1),
    (S(cos(x) + x*log(x)), 'truncate', 1), (S(log(x)), 'truncate', 3),
    (('product', S(exp(x)/x**3), S(cos(x))), 'polynomial', 3), (S(exp(x) + tan(x)), 'truncate', 3),
    (S(x**5 + 3*x, one), 'polynomial', 7), (S(sqrt(x)*exp(1/x), oo), 'truncate', 4), (S(exp(x)), 'item', 2)]


def python_action(spec: Spec, action: str, order_: int) -> object:
    s = python_formal(spec)
    if not isinstance(s, (FormalPowerSeries, FiniteFormalPowerSeries)):
        return Tuple(Symbol('expr'), s)
    if action == 'truncate':
        return s.truncate(order_)
    if action == 'polynomial':
        return s.polynomial(order_)
    return s[order_] if action == 'item' else s.function


@pytest.mark.parametrize('i', range(len(FORMAL)), ids=lambda i: '%s-%s' % (i, FORMAL[i][1]))
def test_formal(i: int) -> None:
    spec, action, order_ = FORMAL[i]
    agree(lambda: rc.logic_call('calculus', [Symbol('formal'), Symbol('at'), encoded_formal(spec), Symbol(action),
                                             Integer(order_)]),
          lambda: python_action(spec, action, order_), FORMAL[i])


# ---------------------------------------------------------------------------
# Fourier series

#: ('series', f, v), ('shift'|'shiftx'|'scale'|'scalex', s, c), ('add'|'sub', s, t)


def python_fourier(spec: Spec) -> Any:
    kind = spec[0]
    if kind == 'series':
        return fourier_series(spec[1], (spec[2], -pi, pi))
    s = python_fourier(spec[1])
    if kind in ('add', 'sub'):
        t = python_fourier(spec[2])
        return s + t if kind == 'add' else s - t
    return getattr(s, kind)(spec[2])


def encoded_fourier(spec: Spec) -> Basic:
    if spec[0] == 'series':
        return Tuple(Symbol('series'), spec[1], Tuple(spec[2], -pi, pi), Symbol('True'))
    return Tuple(Symbol(spec[0]), *[encoded_fourier(a) if isinstance(a, tuple) else a for a in spec[1:]])


def T(f: Any, v: Symbol = x) -> Spec:
    return ('series', f, v)


SINES = T(sin(x) + sin(2*x) + sin(3*x) + sin(4*x))
SHIFTED, SCALED = ('shiftx', T(x), one), ('scalex', T(x), Integer(2))

FOURIER: list[tuple[Spec, str, Optional[int]]] = [
    (('add', T(x**2), T(y**2, y)), 'truncate', 3), (T(2*x**2), 'truncate', 3), (('add', T(x), T(x*y, y)), 'truncate', 3),
    (SHIFTED, 'limits', None), (SCALED, 'limits', None), (SHIFTED, 'truncate', 3), (SCALED, 'truncate', 3),
    (('sub', SHIFTED, ('shift', T(x), one)), 'truncate', 3), (('sub', SCALED, ('scale', T(x), Integer(2))), 'truncate', 3),
    (('shiftx', SINES, one), 'limits', None), (('scalex', SINES, Integer(2)), 'limits', None),
    (('scalex', T(x), Integer(-2)), 'limits', None),
    (('add', SINES, T(x)), 'truncate', 4), (('add', T(x), SINES), 'truncate', 4), (('sub', SINES, T(x)), 'truncate', 4),
    (T(sin(x) + sin(2*x)), 'sigma', 5), (T(x), 'item', 2), (SINES, 'item', 2)]


@pytest.mark.parametrize('i', range(len(FOURIER)), ids=lambda i: '%s-%s' % (i, FOURIER[i][1]))
def test_fourier(i: int) -> None:
    spec, query, count = FOURIER[i]

    def python() -> object:
        s = python_fourier(spec)
        if not isinstance(s, (FourierSeries, FiniteFourierSeries)):
            return Tuple(Symbol('expr'), s)
        if query == 'limits':
            return Tuple(s.x, *s.period)
        assert count is not None
        if query == 'item':
            return s[count]
        return s.truncate(count) if query == 'truncate' else s.sigma_approximation(count)
    extra = [] if count is None else [Integer(count)]
    agree(lambda: rc.logic_call('calculus', [Symbol('fourier_series'), encoded_fourier(spec), Symbol(query), *extra]),
          python, FOURIER[i])


# ---------------------------------------------------------------------------
# sequences

g = Function('f')
A, B = SeqFormula(n, (n, 0, oo)), SeqFormula(n*m, (m, 0, oo))
PA, PB = SeqPer((n, 1), (n, 0, oo)), SeqPer((n*m, 2), (m, 0, oo))
P0, P1 = SeqPer((1, 2), (n, 0, oo)), SeqPer((1, 2), (n, 1, oo))
Q0, Q1 = SeqPer((1, 2, 5), (n, -oo, 7)), SeqPer((3, 4), (n, 0, 4))
FIB = RecursiveSeq(g(n - 1) + g(n - 2), g(n), n, [0, 1])
SQUARES, INFINITE = SeqFormula(n**2, (n, 0, 5)), SeqFormula(n**2, (n, 0, oo))


def encoded_seq(s: SeqBase) -> Basic:
    if isinstance(s, SeqFormula):
        return Tuple(Symbol('formula'), s.formula, Tuple(s.variables[0], s.start, s.stop))
    if isinstance(s, SeqPer):
        return Tuple(Symbol('per'), Tuple(*s.periodical), Tuple(s.variables[0], s.start, s.stop))
    return Tuple(Symbol('rec'), g(n - 1) + g(n - 2), g(n), n, Tuple(zero, one), zero)


def sequence_agrees(spec: Basic, python: Callable[[], object], action: str, *args: Basic) -> None:
    agree(lambda: rc.logic_call('calculus', [Symbol('sequence'), spec, Symbol(action), *args]), python,
          (spec, action, args))


@pytest.mark.parametrize('i', range(7))
@pytest.mark.parametrize('op', ['add', 'mul'])
def test_s4_a_parameter_with_the_name_of_the_index(op: str, i: int) -> None:
    s, t = [(A, B), (B, A), (PA, PB), (PB, PA), (A, PB), (P0, P1), (Q0, Q1)][i]
    spec = Tuple(Symbol(op), encoded_seq(s), encoded_seq(t))
    sequence_agrees(spec, lambda: (s + t if op == 'add' else s*t)[:4], 'terms', Integer(4))


def test_s6_a_multiple_of_a_recursive_sequence() -> None:
    fib = encoded_seq(FIB)
    minus = Tuple(Symbol('neg'), fib)
    sequence_agrees(Tuple(Symbol('add'), fib, minus), lambda: (FIB - FIB)[:6], 'terms', Integer(6))
    sequence_agrees(minus, lambda: (-FIB)[:6], 'terms', Integer(6))
    sequence_agrees(Tuple(Symbol('coeff_mul'), fib, m), lambda: FIB.coeff_mul(m)[:4], 'terms', Integer(4))


SLICES: list[slice] = [slice(1, -1), slice(None, None, -1), slice(-3, None), slice(4, 1, -2), slice(-2, 0, -1),
                       slice(0, 6, 2), slice(None, None, 0), slice(2, 40)]


@pytest.mark.parametrize('index', SLICES, ids=str)
@pytest.mark.parametrize('s', [SQUARES, INFINITE], ids=['finite', 'infinite'])
def test_s9_slices(s: SeqFormula, index: slice) -> None:
    if s is INFINITE and index.stop is None and index.step != 0 and index != slice(-3, None):
        pytest.skip('no end')
    bounds: list[Basic] = [Symbol('NONE') if v is None else Integer(v) for v in (index.start, index.stop, index.step)]
    sequence_agrees(encoded_seq(s), lambda: s[index], 'slice', *bounds)


@pytest.mark.parametrize('i', [2, -1, -6, -7, 6])
@pytest.mark.parametrize('s', [SQUARES, INFINITE], ids=['finite', 'infinite'])
def test_s9_items(s: SeqFormula, i: int) -> None:
    sequence_agrees(encoded_seq(s), lambda: s[i], 'item', Integer(i))


# ---------------------------------------------------------------------------
# singularities, bounds, Lerch transcendent

SINGULAR: list[tuple[Any, Any]] = [
    (gamma(x), (x > -3) & (x < 1)), (gamma(x), None), (factorial(x), (x > -3) & (x < 1)), (fn.digamma(x), x > 0),
    (zeta(x), None), (li(x), None), (Ei(x), None)]


@pytest.mark.parametrize('i', range(len(SINGULAR)), ids=lambda i: str(SINGULAR[i]))
def test_u3_singularities(i: int) -> None:
    e, given = SINGULAR[i]
    extra = [] if given is None else [given]
    agree(lambda: rc.logic_call('antiderivative', [Symbol('singularities'), e, x, *extra]),
          lambda: singularities(e, x, *extra), SINGULAR[i])


JUMPS: list[tuple[Any, Any, Any]] = [
    (acot(x), -one, one), (acot(x**2 + 1), -one, one), (floor(x), -one, one), (frac(x**2), zero, Integer(2))]


@pytest.mark.parametrize('i', range(len(JUMPS)), ids=lambda i: str(JUMPS[i]))
def test_u5_u6_discontinuities(i: int) -> None:
    e, low, high = JUMPS[i]
    agree(lambda: rc.logic_call('antiderivative', [Symbol('discontinuities'), e, x, low, high]),
          lambda: discontinuities(e, x, low, high), JUMPS[i])


@pytest.mark.parametrize('v', [Integer(-5), Rational(-1, 3), Integer(5)], ids=str)
def test_u7_the_absolute_value_of_bounds_of_unknown_sign(v: Any) -> None:
    bounds: Any = AccumBounds(real, real + 1)
    agree(lambda: series_call('subs', abs_(x), x, bounds), lambda: abs_(bounds), bounds)
    agree(lambda: series_call('subs', abs_(bounds), real, v), lambda: abs_(bounds).subs(real, v), v)


@pytest.mark.parametrize('s, a', [(1, Rational(1, 3)), (1, Rational(5, 3)), (1, Rational(-1, 4)), (3, Rational(7, 3))])
def test_expanded_lerch_transcendent(s: int, a: Rational) -> None:
    e = lerchphi(x, s, a)
    agree(lambda: rc.logic_call('expand_func', [e]), lambda: expand_func(e), e)
