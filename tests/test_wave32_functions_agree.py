"""The noon round in the Rust port against the Python: the assumptions (tasks
AX1 and AX2: relations with a side which is not real, floats in the interval
arithmetic, domains with a gap, bounds at infinity, inequalities at parameters
which are not real or in several unknowns without a domain, systems which no
method solves), the facts of the gamma, beta and error functions and of the
Genocchi numbers, and the zeta and the hypergeometric functions at special
points (task SF). The regression tests of the Python (``test_noon_AX1.py``,
``test_noon_AX2.py``, ``test_noon_AX2_hooks.py`` and ``test_noon_SF.py``) are
run with the functions of the port where they check values, and the answers are
compared with those of the Python."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Final, Iterable, Mapping, Optional, Sequence, Union

import mpmath
import pytest

from sympy_extras.assumptions import analysis
from sympy_extras.assumptions.ask import ask
from sympy_extras.assumptions.bounds import polynomial_abstraction
from sympy_extras.assumptions.facts import Facts, element, normalize
from sympy_extras.assumptions.solve import solve
from sympy_extras.assumptions.tests import test_noon_AX1 as known_ask
from sympy_extras.assumptions.tests import test_noon_AX2 as known_solve
from sympy_extras.assumptions.tests import test_noon_AX2_hooks as known_hooks
from sympy_extras.core import (Eq, Expr, Float, Gt, I, Integer, Lt, Ne, Or, Rational, Symbol, Tuple, expand_func, oo,
                               sqrt)
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import as_expr
from sympy_extras.core.logic import Boolean, false, to_boolean, true
from sympy_extras.core.relational import Relational
from sympy_extras.functions import (beta, erf2, exp, gamma, genocchi, hyper, lerchphi, log, multigamma, polylog, sin,
                                    zeta)
from sympy_extras.functions.elementary.complexes import re
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.functions.special.tests import test_noon_SF as known_zeta
from sympy_extras.functions.special.zeta_functions import LerchPhi, PolyLog, Zeta
from sympy_extras.sets import Reals, Set
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.tests import test_noon_SF as known_hyper

from .conftest import load

rc = load('sympy_extras_rs.core')
NONE: Final[Symbol] = Symbol('NONE')
x, y, a, b, c, s = (Symbol(name) for name in 'xyabcs')
half = Rational(1, 2)

Given = Union[None, Boolean, Sequence[Boolean]]
Statements = Union[Basic, Sequence[Basic]]


def _call(name: str, *args: Basic) -> Basic:
    """A function of ``logic_call`` of the port."""
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _text(f: Callable[[], object]) -> str:
    """The result as text, or the name of the exception."""
    try:
        return str(f())
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def _agree(rust: Callable[[], object], python: Callable[[], object], what: object) -> None:
    assert _text(rust) == _text(python), what


def _ids(value: object) -> str:
    return str(value)


def _checks(names: Iterable[str]) -> list[str]:
    return [name for name in names if name.startswith('test_')]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python

def _listed(given: Given) -> Tuple:
    if given is None:
        return Tuple()
    return Tuple(given) if isinstance(given, Boolean) else Tuple(*given)


def _truth(found: Basic) -> Optional[bool]:
    if found == NONE:
        return None
    assert found in (true, false), found
    return found == true


def rust_ask(query: Boolean, assumptions: Given = None) -> Optional[bool]:
    return _truth(_call('assume_ask', query, _listed(assumptions), NONE))


def rust_decide(atom: Relational, facts: Facts) -> Optional[bool]:
    return _truth(_call('analysis', Symbol('decide'), atom, Tuple(*facts.conjuncts)))


def rust_normalize(formula: Boolean) -> Boolean:
    return to_boolean(_call('facts', Symbol('normalize'), formula))


def rust_solve(equations: Statements, symbols: Union[Symbol, Sequence[Symbol]], assumptions: Given = None,
               domain: Optional[Set] = None) -> Set:
    items = Tuple(equations) if isinstance(equations, Basic) else Tuple(*equations)
    unknowns = Tuple(symbols) if isinstance(symbols, Symbol) else Tuple(*symbols)
    found = _call('assume_solve', items, unknowns, _listed(assumptions), NONE if domain is None else domain, false)
    assert isinstance(found, Set), found
    return found


def rust_hyperexpand(f: Expr) -> Expr:
    return as_expr(_call('hyperexpand', f, false, Symbol('default'), NONE))


def rust_expand_func(f: Expr) -> Expr:
    return as_expr(_call('expand_func', f))


def rust_zeta(order: Union[Expr, int], shift: Union[None, Expr, int] = None) -> Expr:
    args = [order] if shift is None else [order, shift]
    return as_expr(_call('zeta', *[Integer(v) if isinstance(v, int) else v for v in args]))


def rust_polylog(order: Union[Expr, int], z: Union[Expr, int]) -> Expr:
    return as_expr(_call('polylog', *[Integer(v) if isinstance(v, int) else v for v in (order, z)]))


def rust_numeric_value(e: Expr, prec: int) -> Optional[mpmath.mpc]:
    found = rc.numeric_value(e, prec)
    if found is None:
        return None
    real, imaginary = found
    with mpmath.workprec(prec + 10):
        return mpmath.mpc(mpmath.mpf(real.numerator)/real.denominator,
                          mpmath.mpf(imaginary.numerator)/imaginary.denominator)


def rust_evaluate(e: Expr, box: Mapping[Symbol, tuple[Expr, Expr]]) -> Optional[tuple[Fraction, Fraction]]:
    """The ends of the enclosure of ``e`` on a bounded box."""
    found = _call('with_floats', Symbol('intervals'), Symbol('evaluate'), e,
                  Tuple(*[Tuple(v, lo, hi) for v, (lo, hi) in box.items()]))
    if found == NONE:
        return None
    lo, hi = found.args
    assert isinstance(lo, Rational) and isinstance(hi, Rational)
    return Fraction(lo.p, lo.q), Fraction(hi.p, hi.q)


# ---------------------------------------------------------------------------
# the regression tests of the Python on the port

def test_known_relations_with_a_side_not_real(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_ask, 'ask', rust_ask)
    known_ask.test_relation_with_a_side_which_stays_not_real()


@pytest.mark.parametrize('name', _checks(vars(known_hooks)))
def test_known_hooks(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_hooks, 'ask', rust_ask)
    monkeypatch.setattr(known_hooks, 'decide_relational', rust_decide)
    monkeypatch.setattr(known_hooks, 'normalize', rust_normalize)
    vars(known_hooks)[name]()


@pytest.mark.parametrize('name', [name for name in _checks(vars(known_solve)) if 'float' not in name])
def test_known_solutions(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_solve, 'solve', rust_solve)
    vars(known_solve)[name]()


@pytest.mark.parametrize('name', _checks(vars(known_zeta)))
def test_known_zeta_functions(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_zeta, 'zeta', rust_zeta)
    monkeypatch.setattr(known_zeta, 'polylog', rust_polylog)
    monkeypatch.setattr(known_zeta, 'expand_func', rust_expand_func)
    monkeypatch.setattr(known_zeta, 'numeric_value', rust_numeric_value)
    vars(known_zeta)[name]()


@pytest.mark.parametrize('name', _checks(vars(known_hyper)))
def test_known_hyperexpand(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_hyper, 'hyperexpand', rust_hyperexpand)
    vars(known_hyper)[name]()


# ---------------------------------------------------------------------------
# the assumptions, compared with the Python

def test_enclosures_of_floats() -> None:
    fine = Float('1.0000000000000000000000001', 40)
    found = rust_evaluate(x - 1, {x: (fine, fine)})
    assert found is not None and found[0] <= fine.as_fraction() - 1 <= found[1] and found[0] < found[1]
    tenth = Float('0.1', 50)
    found = rust_evaluate(tenth, {})
    assert found is not None and found[0] <= tenth.as_fraction() <= found[1] and found[0] < found[1]
    # a float of 53 bits stays a point
    assert rust_evaluate(Float(0.5) + x, {x: (Rational(0), Rational(1))}) == (Fraction(1, 2), Fraction(3, 2))


ASKED: list[tuple[Boolean, list[Boolean]]] = [
    (log(x) + I > 0, [element(x, Reals)]), (log(x) + I < 1, [x < 0]), (log(x) + 2*I >= 0, [element(x, Reals)]),
    (log(x) + I > 0, [x > 0]), (Lt(1/a, oo), [a > 0]), (Lt(-oo, 1/a), [a > 0]), (Gt(1/(a - 1), -oo), [a > 2]),
    (x**3 - 12*x + y > 0, [x > -3, x < Rational(13, 5), x**2 > Rational(25, 4), y > 0, y < Rational(1, 10)]),
    (1/x + y > 0, [x > -1, x < 1, Ne(x, 0), y > 0, y < 1]), (1/x + y > 0, [x > 0, x < 1, y > 0, y < 1]),
    (1/x**2 > 0, [element(x, Reals)]),
]


@pytest.mark.parametrize('query,given', ASKED, ids=_ids)
def test_ask(query: Boolean, given: list[Boolean]) -> None:
    _agree(lambda: rust_ask(query, given), lambda: ask(query, given), (query, given))


@pytest.mark.parametrize('f', [x**3 - 12*x + y, 1/x + y, 1/x + y - 2, x**2*y + 1], ids=_ids)
def test_signs_on_a_domain_with_a_gap(f: Expr) -> None:
    domains: list[list[Boolean]] = [
        [x > -3, x < Rational(13, 5), x**2 > Rational(25, 4), y > 0, y < Rational(1, 10)],
        [x > -1, x < 1, Ne(x, 0), y > 0, y < 1], [x > 0, x < 1, y > 0, y < 1],
        [x > Rational(5, 2), x < Rational(13, 5), y > 0, y < Rational(1, 10)]]
    for given in domains:
        signs = analysis.signs_multivariate(f, [x, y], Facts(given))
        found = _call('analysis', Symbol('signs_multivariate'), f, Tuple(x, y), Tuple(*given))
        rust = None if found == NONE else {int(as_expr(v)) for v in found.args}
        assert rust == (None if signs is None else set(signs)), (f, given)


def test_normal_forms_and_abstractions() -> None:
    for f in (Lt(1/a, oo), Lt(-oo, 1/a), Gt(1/(a - 1), -oo), Lt(1/a, 2), (Lt(-oo, 1/a) & Lt(1/a, oo))):
        _agree(lambda: rust_normalize(f), lambda: normalize(f), f)
    for f in (log(x) + I > 0, log(x) + I < 1, exp(x) + 2*I >= 0):
        assert polynomial_abstraction(f, {x}) is None
        assert _call('polynomial_abstraction', f, Tuple(x), Integer(3)) == Tuple(), f


System = tuple[list[Basic], list[Symbol], list[Boolean], Optional[Set]]
r = Symbol('r', real=True)
SOLVED: list[System] = [
    ([a*log(x) > 1], [x], [a > 0], None), ([a*log(x) - 1 <= 0], [x], [a > 0], None),
    ([log(x)/a < 2], [x], [a > 0], None), ([a*log(x) >= 1], [x], [a > 0], None),
    ([x/(x - a) + half < 0], [x], [], None), ([Or(x/(x - a) + half < 0, Eq(x, 5))], [x], [], None),
    ([1/(x - a) > 1], [x], [], None), ([a/x + x - 3 > 0], [x], [], None), ([(x - a)/(x + 1) >= 0], [x], [], None),
    ([b > a*x], [x], [], None), ([(x > 1) | Eq(x, I)], [x], [], None),
    ([x + y > 1, x - y < 0], [x, y], [], None), ([x + y > 1, x - y < 0], [x, y], [], Reals),
    ([x + y > r, x < 1, y < 1], [x, y], [], None), ([x + y > a, x < 1, y < 1], [x, y], [], None),
    ([re(x) > 0, y > 0], [x, y], [], None), ([x > y, y > 0], [x, y], [], None),
    ([x**y - 2, y**x - 3], [x, y], [], None), ([Eq(sin(x), 0), Eq(y, x)], [x, y], [], None),
]


@pytest.mark.parametrize('items,unknowns,given,domain', SOLVED, ids=_ids)
def test_solve(items: list[Basic], unknowns: list[Symbol], given: list[Boolean], domain: Optional[Set]) -> None:
    _agree(lambda: rust_solve(items, unknowns, given, domain),
           lambda: solve([v if isinstance(v, Boolean) else as_expr(v) for v in items], unknowns, given, domain),
           (items, unknowns, given))


# ---------------------------------------------------------------------------
# the facts

def _nodes_with_facts() -> list[Expr]:
    odd, even = Symbol('y', odd=True), Symbol('e', even=True)
    below, above = Symbol('m', odd=True, negative=True), Symbol('q', odd=True, positive=True)
    k, p = Symbol('k', integer=True, nonnegative=True), Symbol('p', integer=True, positive=True)
    n = Symbol('n', integer=True, nonpositive=True)
    real, unreal = Symbol('t', real=True), Symbol('u', complex=True, real=False)
    nodes = [gamma(v + half) for v in (odd, even, below, above, real, x)]
    nodes += [gamma(odd + Rational(1, 3)), sqrt(2)*gamma(odd + half), gamma(x), gamma(real)]
    nodes += [beta(v, Integer(2)) for v in (Symbol('w', real=False), unreal, Symbol('z', positive=True), real)]
    nodes += [beta(Integer(2), unreal), beta(real, unreal)]
    nodes += [multigamma(-half, p), multigamma(-half, p + 1), multigamma(n, p), multigamma(Rational(1, 3), p),
              multigamma(x, p), multigamma(Integer(5), p)]
    nodes += [erf2(x, x + 1), erf2(real, real + 1), erf2(x, y), erf2(real, x)]
    nodes += [genocchi(v) for v in (4*k, 4*k + 4, 4*k + 2, 2*k, 2*k + 1, k, p)]
    return nodes


@pytest.mark.parametrize('e', _nodes_with_facts(), ids=_ids)
def test_facts(e: Expr) -> None:
    assert rc.facts(rc.roundtrip(e)) == dict(facts_of(e)), e


# ---------------------------------------------------------------------------
# the zeta functions and the hypergeometric functions at special points

def _orders() -> list[Expr]:
    p, q = Symbol('p', positive=True), Symbol('q', nonnegative=True)
    return [Integer(n) for n in (-7, -4, -1, 0, 1, 2, 3, 4, 5, 9, 11)] + [
        half, Rational(-7, 3), Rational(3, 2), half + I, 1 + I, 2 + I, -p, 1 - q, 1 + p, p, s, oo]


def test_polylog_and_zeta_at_special_points() -> None:
    five = sqrt(Integer(5))
    points: list[Expr] = [Integer(1), Integer(-1), half, Rational(-1, 3), Integer(3), Integer(-2), I, -I, (1 + I)/2,
                          (1 - I)/2, (1 + five)/2, (3 + five)/2, (3 - five)/2]
    shifts = [Rational(p, q) for p, q in ((1, 2), (5, 2), (-3, 2), (1, 3), (2, 3), (7, 3), (-5, 3), (1, 4), (3, 4),
                                          (-1, 4), (9, 4), (1, 6), (5, 6), (-11, 6), (19, 6), (1, 5), (203, 2),
                                          (-199, 2))]
    for order in _orders():
        for z in points:
            _agree(lambda: rust_polylog(order, z), lambda: polylog(order, z), ('polylog', order, z))
        for shift in shifts:
            _agree(lambda: rust_zeta(order, shift), lambda: zeta(order, shift), ('zeta', order, shift))


def test_lerchphi_at_one() -> None:
    for order in _orders():
        for shift in (Rational(1, 3), Integer(1), a):
            e = lerchphi(1, order, shift)
            _agree(lambda: rust_expand_func(e), lambda: expand_func(e), e)
            node = Zeta(order, shift)
            _agree(lambda: _call('rewrite', node, Symbol('lerchphi'), Integer(1)),
                   lambda: node.rewrite(LerchPhi), node)


def test_no_value_at_one_where_the_series_diverges() -> None:
    for order in (half, Integer(0), 1 + I):
        assert rust_numeric_value(PolyLog(order, Integer(1)), 53) is None
        assert rust_numeric_value(LerchPhi(Integer(1), order, Rational(1, 3)), 53) is None
    assert rust_numeric_value(PolyLog(Rational(3, 2), Integer(1)), 53) is not None


HYPERS: list[Hyper] = [
    Hyper((a, b, Integer(1)), (c, Integer(2)), Integer(1)), Hyper((half, Integer(1)), (Rational(3, 2) + I,), Integer(1)),
    Hyper((half, Integer(1)), (Rational(3, 2),), Integer(1)), Hyper((half, Integer(1)), (Rational(1, 3),), Integer(1)),
    Hyper((Integer(-4), b), (-3 - b,), Integer(-1)),
]


@pytest.mark.parametrize('e', HYPERS, ids=_ids)
def test_hyperexpand(e: Hyper) -> None:
    _agree(lambda: rust_hyperexpand(e), lambda: hyperexpand(e), e)


def test_kummer_and_watson() -> None:
    for n in (Symbol('n', integer=True, nonnegative=True), Symbol('m', integer=True, positive=True)):
        e = hyper([-n, b], [1 - n - b], -1)
        _agree(lambda: rust_hyperexpand(e), lambda: hyperexpand(e), e)
    # the sums of the contiguous functions may come in another order: compared by value
    e = hyper([Rational(-7, 6), Rational(3, 2), Rational(9, 4)], [Rational(1, 6), Rational(9, 2)], 1)
    found = rust_hyperexpand(e)
    assert not found.atoms(Hyper)
    got, expected = rust_numeric_value(found, 120), rust_numeric_value(e, 120)
    assert got is not None and expected is not None and abs(got - expected) < mpmath.mpf(10)**-25
