"""The functions of round 27 in the Rust port against the Python: the Struve,
Anger, Weber, Lommel, Kelvin, Whittaker and parabolic cylinder functions, the
Fox H-function, the Wright and Mittag-Leffler functions, the expansions and
the Mellin-Barnes values of the G-function, the summation theorems, the
logarithmic G-functions and the multisections of ``hyperexpand``, the pure
functions and the matching of powers; on the inputs of the regression tests
of Python (``functions/special/tests/test_meijerg_MB.py``,
``test_meijerg_MG.py``, ``test_foxh.py``, ``simplify/tests/test_meijerg_MC.py``,
``test_hyperexpand.py``, ``core/tests/test_purefunction.py``,
``test_match_powers.py``, ``test_limits.py``, ``test_series.py`` and
``printing/tests/test_foxh_printing.py``)."""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import pytest

from sympy_extras.core import (D, Dummy, Expr, Function, I, Integer, Lambda, PureFunction, Rational, Symbol, Tuple,
                               Wild, false, oo, pi, pure, sqrt, zoo)
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.function import expand_func
from sympy_extras.core.limits import limit
from sympy_extras.functions import (Hyper, MeijerG, angerj, bei, ber, besselj, conjugate, cos, elliptic_e, exp, gamma,
                                    hyper, kei, ker, log, lommels1, lommels2, meijerg, pcfd, pcfu, pcfv, sin, struveh,
                                    struvel, webere, whitm, whitw)
from sympy_extras.functions.special.foxh import (FoxH, MittagLeffler, WrightPhi, foxh, mittag_leffler, to_foxh,
                                                 wright_phi)
from sympy_extras.printing.latex import latex
from sympy_extras.printing.pretty import pretty
from sympy_extras.simplify.hyperexpand import HyperFunction, hyperexpand
from sympy_extras.simplify.hypersum import special_value, summation_theorems
from sympy_extras.simplify.multisection import multisection, multisection_expansion

from ..conftest import load
from ..core.test_bridge_agree import close

rc = load("sympy_extras_rs.core")
R = Rational
z, nu, mu, k, m = (Symbol(name) for name in ('z', 'nu', 'mu', 'k', 'm'))
a, x, y, w = (Symbol(name) for name in 'axyw')
p, q = Symbol('p', positive=True), Symbol('q', positive=True)
NONE = Symbol('NONE')

FUNCTIONS: dict[str, Callable[..., Expr]] = {
    'struveh': struveh, 'struvel': struvel, 'angerj': angerj, 'webere': webere, 'ber': ber, 'bei': bei, 'ker': ker,
    'kei': kei, 'pcfd': pcfd, 'pcfv': pcfv, 'pcfu': pcfu, 'lommels1': lommels1, 'lommels2': lommels2, 'whitm': whitm,
    'whitw': whitw, 'wright_phi': wright_phi, 'mittag_leffler': mittag_leffler}
ONE_ORDER: list[str] = ['struveh', 'struvel', 'angerj', 'webere', 'ber', 'bei', 'ker', 'kei', 'pcfd', 'pcfv', 'pcfu']


def outcome(f: Callable[[], object]) -> object:
    """The result, or the name of the exception."""
    try:
        return f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def same(rust: Callable[[], object], python: Callable[[], object], *what: object) -> object:
    found, expected = outcome(rust), outcome(python)
    assert found == expected, (what, found, expected)
    return expected


def same_value(e: Expr, prec: int = 100) -> None:
    """Both numerical values, to ``prec`` bits up to a few last ones."""
    found, expected = rc.numeric_value(e, prec), numeric_value(e, prec)
    assert (found is None) == (expected is None), (e, found, expected)
    if expected is not None:
        assert close(found, expected, prec - 12), (e, found, expected)


def series_call(name: str, *args: Basic) -> Any:
    return rc.logic_call('series', [Symbol(name), *args])


def rust_rewrite(e: Expr, target: str) -> Any:
    return rc.logic_call('rewrite', [e, Symbol(target), Integer(1)])


def rust_hyperexpand(e: Expr) -> Any:
    return rc.logic_call('hyperexpand', [e, false, Symbol('default'), NONE])


CASES: list[tuple[str, tuple[Expr, ...]]] = []
for _order in [R(3, 10), R(-7, 10), Integer(2), Integer(0), Integer(-1), R(2, 5) + R(3, 10)*I, R(-5, 2), R(1, 2), nu]:
    CASES += [(name, (_order,)) for name in ONE_ORDER]
for _pair in [(R(3, 10), R(9, 10)), (R(3, 2), R(1, 4)), (R(1, 2) + I/5, R(5, 4)), (Integer(3), Integer(1)), (mu, nu),
              (R(17, 10), R(7, 10)), (R(1, 2), R(-1, 3))]:
    CASES += [('lommels1', _pair), ('lommels2', _pair)]
for _pair in [(R(3, 10), R(1, 5)), (R(-11, 10), R(3, 4)), (R(1, 2) + 2*I/5, R(13, 10)), (Integer(-1), R(1, 2)),
              (Integer(2), Integer(1)), (R(-3, 2), Integer(1)), (k, m), (R(1, 3), R(-1, 4))]:
    CASES += [('whitm', _pair), ('whitw', _pair)]
WRIGHT: list[tuple[str, tuple[Expr, ...]]] = [
    ('wright_phi', (R(1, 2), Integer(3))), ('wright_phi', (Integer(0), Integer(2))),
    ('wright_phi', (sqrt(2), Integer(1))), ('wright_phi', (R(-1, 3), R(2, 3))), ('wright_phi', (nu, mu)),
    ('mittag_leffler', (Integer(2), Integer(1))), ('mittag_leffler', (R(3, 2), Integer(2))),
    ('mittag_leffler', (Integer(1), Integer(2))), ('mittag_leffler', (R(1, 2), Integer(1))),
    ('mittag_leffler', (nu, mu))]


# ---------------------------------------------------------------------------
# the functions of the hypergeometric type

@pytest.mark.parametrize('case', CASES + WRIGHT, ids=str)
def test_evaluation(case: tuple[str, tuple[Expr, ...]]) -> None:
    name, parameters = case
    points: list[Expr] = [z, -z, I*z, p, Integer(0), 2*p]
    for point in points:
        args = (*parameters, point)
        same(lambda: rc.core_extra_call('mb', name, *args), lambda: FUNCTIONS[name](*args), name, args)


@pytest.mark.parametrize('case', CASES + WRIGHT, ids=str)
def test_derivatives_conjugates_and_printing(case: tuple[str, tuple[Expr, ...]]) -> None:
    name, parameters = case
    e = FUNCTIONS[name](*parameters, z)
    same(lambda: rc.core_extra_call('diff', e, z), lambda: e.diff(z), e)
    same(lambda: rc.conjugate(e), lambda: conjugate(e), e)
    same(lambda: rc.latex(e, {}), lambda: latex(e), e)
    for unicode in (False, True):
        same(lambda: rc.pretty(e, {'use_unicode': unicode}), lambda: pretty(e, use_unicode=unicode), e)


@pytest.mark.parametrize('case', CASES, ids=str)
def test_rewrites(case: tuple[str, tuple[Expr, ...]]) -> None:
    name, parameters = case
    points: list[Expr] = [z, p]
    for point in points:
        e = FUNCTIONS[name](*parameters, point)
        same(lambda: rust_rewrite(e, 'hyper'), lambda: e.rewrite(Hyper), e)
        same(lambda: rust_rewrite(e, 'meijerg'), lambda: e.rewrite(MeijerG), e)


@pytest.mark.parametrize('case', [c for c in CASES + WRIGHT if not any(e.free_symbols for e in c[1])], ids=str)
def test_values(case: tuple[str, tuple[Expr, ...]]) -> None:
    name, parameters = case
    points: list[Expr] = [R(17, 10), R(4, 5) + R(13, 10)*I, R(-6, 5) + I/2, Integer(17)]
    for point in points:
        same_value(FUNCTIONS[name](*parameters, point))


def test_series_and_expansions() -> None:
    functions: list[Expr] = [
        struveh(0, p), struveh(R(1, 3), p), struvel(1, 2*p), angerj(R(1, 3), p), webere(R(1, 2), p),
        lommels1(R(1, 2), R(1, 3), p), lommels2(R(5, 2), R(1, 3), p), ber(0, p), bei(1, p), ber(R(1, 3), p), ker(0, p),
        kei(0, p), kei(2, p), ker(R(1, 3), p), whitm(R(1, 3), R(1, 4), p), whitw(R(1, 3), R(1, 4), p), pcfd(R(1, 3), p),
        pcfv(R(1, 3), p)]
    for e in functions:
        same(lambda: series_call('nseries', e, p, Integer(4)), lambda: e.nseries(p, 0, 4), e)
        same(lambda: series_call('leading', e, Tuple(p)), lambda: e.as_leading_term(p), e)
    for n in [-1, -3]:
        e = pcfd(n, z)
        same(lambda: rc.logic_call('expand_func', [e]), lambda: expand_func(e), e)


# ---------------------------------------------------------------------------
# meijerg and hyper at 0 and at infinity

def _g_functions(t: Expr) -> list[Expr]:
    return [
        meijerg([R(1, 3)], [R(1, 2)], [R(1, 7), R(2, 9)], [R(1, 5)], t), meijerg([], [], [0, 0], [], t),
        meijerg([], [], [0, 0, 0], [], t), meijerg([R(1, 3)], [R(1, 2)], [R(1, 7), R(8, 7), R(1, 7)], [R(1, 5)], t),
        meijerg([], [R(3, 2)], [1, 0], [R(1, 2)], t), meijerg([R(1, 3), R(1, 5)], [], [R(1, 7)], [], t),
        meijerg([R(1, 3)], [R(1, 5)], [R(1, 7)], [R(2, 7)], t), meijerg([R(1, 3)], [], [R(1, 7), R(2, 9)], [], t),
        meijerg([], [], [R(1, 7), R(2, 9)], [], t), meijerg([], [R(5, 2)], [R(1, 3)], [], t),
        meijerg([], [], [0], [], t), hyper([R(1, 3), R(1, 5)], [R(5, 4)], -t), hyper([R(1, 3), R(1, 5)], [R(5, 4)], t),
        hyper([R(1, 3)], [R(5, 4), R(7, 3)], t), hyper([], [R(5, 4), R(7, 3)], t), hyper([R(1, 3)], [R(5, 4)], t),
        hyper([R(1, 3)], [R(5, 4)], -t), hyper([R(1, 3)], [R(5, 4), R(7, 3)], -t), hyper([1, 2], [3], t)]


@pytest.mark.parametrize('index', range(19))
def test_expansions_at_zero_and_infinity(index: int) -> None:
    for t in (p, 1/p):
        e = _g_functions(t)[index]
        same(lambda: series_call('nseries', e, p, Integer(2)), lambda: e.nseries(p, 0, 2), e)
        same(lambda: series_call('leading', e, Tuple(p)), lambda: e.as_leading_term(p), e)


def test_limits_at_infinity_and_at_one() -> None:
    g = _g_functions(p)
    functions: list[Expr] = [p**R(2, 3)*g[5], p**R(2, 3)*g[6], p**R(2, 3)*g[7], p**R(1, 5)*g[12], exp(-p)*g[15]]
    for e in functions:
        same(lambda: series_call('limit', e, p, oo, Symbol('+')), lambda: limit(e, p, oo), e)
    # Dixon's theorem
    e = hyper([R(1, 2)]*3, [1, 1], p)
    found = same(lambda: series_call('limit', e, p, Integer(1), Symbol('-')), lambda: limit(e, p, 1, '-'), e)
    assert found == gamma(R(1, 4))**2/(2*pi*gamma(R(3, 4))**2)
    e = elliptic_e(1/p)
    assert same(lambda: series_call('leading', e, Tuple(p)), lambda: e.as_leading_term(p)) == I/sqrt(p)


def test_values_of_g_and_hyper() -> None:
    functions: list[Expr] = [
        meijerg([R(1, 3), R(1, 5)], [], [R(1, 7), R(2, 7)], [], 1), meijerg([], [R(5, 2)], [R(1, 3)], [], 3),
        meijerg([], [1], [R(1, 2), 1, R(-1, 2), 0], [1], R(17, 10)**4/256), meijerg([R(9, 4)], [], [R(1, 3), 0], [], 2),
        hyper([R(1, 2)]*3, [1, 1], exp(I*pi/100)), hyper([R(1, 2)]*3, [1, 1], R(9, 10)*exp(I*pi/100)),
        hyper([R(1, 2), R(1, 3), R(1, 4)], [R(7, 6), R(5, 4)], exp(I*pi/3))]
    for e in functions:
        same_value(e, 53)


# ---------------------------------------------------------------------------
# the Fox H-function

Pairs = Sequence[tuple[Expr, Expr]]
UNIT: tuple[Expr, Expr] = (Integer(0), Integer(1))


def _h_lists() -> list[tuple[Pairs, Pairs, Pairs, Pairs]]:
    zero, one = Integer(0), Integer(1)
    return [
        ([(R(1, 3), one)], [], [UNIT, (R(1, 2), one)], []), ([], [], [(zero, sqrt(2))], [(R(1, 2), one)]),
        ([(R(1, 2), Integer(2))], [(one, Integer(3))], [(zero, R(1, 2))], [(R(1, 3), one)]),
        ([], [], [UNIT], [(R(1, 2), R(1, 2))]),
        ([(R(-6, 5), Integer(2)), (one, R(1, 2))], [], [(R(-9, 5), R(4, 3))], [(R(-9, 5), one)]),
        ([(R(-2, 5), Integer(3))], [], [(Integer(2), R(2, 3))], [(zero, Integer(3)), (R(7, 5), R(5, 3))]),
        ([], [], [(zero, R(1, 2))], [(R(1, 3), R(3, 2))]), ([], [], [UNIT], [(zero, sqrt(2))]),
        ([(R(1, 3), R(1, 2))], [], [UNIT], [(R(1, 4), sqrt(2))]), ([UNIT], [], [UNIT], [(R(1, 2), R(1, 3))]),
        ([(one, one)], [], [], [(one, sqrt(2)/2)]), ([], [], [(R(1, 2), Integer(2))], []),
        ([UNIT, (zero, Integer(2))], [], [UNIT], []), ([], [], [(zero, Integer(-1))], []),
        ([], [], [(zero, zero)], [])]


@pytest.mark.parametrize('lists', _h_lists(), ids=str)
def test_fox_h_function(lists: tuple[Pairs, Pairs, Pairs, Pairs]) -> None:
    for t in (z, p):
        h = same(lambda: rc.core_extra_call('foxh_node', '', *lists, t), lambda: foxh(*lists, t), lists)
        if not isinstance(h, FoxH):
            continue
        node: FoxH = h
        for name in ('a_star', 'Delta', 'mu', 'radius'):
            same(lambda: rc.core_extra_call('foxh_method', name, node), lambda: getattr(node, name), name, node)
        same(lambda: rc.core_extra_call('foxh_method', 'as_meijerg', node), node.as_meijerg, node)
        same(lambda: rc.core_extra_call('foxh_method', 'as_wright', node), node.as_wright, node)
        same(lambda: rc.core_extra_call('diff', node, t), lambda: node.diff(t), node)
        same(lambda: rc.latex(node, {}), lambda: latex(node), node)
        for unicode in (False, True):
            same(lambda: rc.pretty(node, {'use_unicode': unicode}), lambda: pretty(node, use_unicode=unicode), node)


def test_values_of_h() -> None:
    lists = _h_lists()
    functions: list[Expr] = [
        FoxH([], [], [UNIT], [(R(2, 3), sqrt(2))], R(-3, 2)), FoxH([], [], [UNIT], [(R(2, 3), sqrt(2))], Integer(4)),
        FoxH([UNIT], [], [UNIT], [(Integer(0), sqrt(2))], R(-1, 2) - I), FoxH(*lists[8], R(7, 5)),
        FoxH(*lists[4], R(13, 5)), FoxH(*lists[5], R(3, 2) + I), FoxH(*lists[6], R(7, 10)), FoxH(*lists[11], Integer(3)),
        wright_phi(R(-1, 2), R(1, 2), Integer(-9)), wright_phi(R(5, 2), 1, Integer(6)),
        wright_phi(R(-1, 3), R(2, 3), Integer(-8)), MittagLeffler(R(1, 2), Integer(1), Integer(-10)),
        mittag_leffler(R(1, 3), Integer(-3)), mittag_leffler(R(1, 3), Integer(-30)),
        mittag_leffler(R(3, 2), R(5, 4), z).diff(z).subs(z, R(6, 5))]
    for e in functions:
        same_value(e, 60)


def test_conversions_to_h() -> None:
    nodes: list[Basic] = [WrightPhi(R(-1, 3), 1, z), WrightPhi(R(1, 3), R(1, 2), z), WrightPhi(nu, mu, z)]
    for node in nodes:
        assert isinstance(node, WrightPhi)
        same(lambda: rc.core_extra_call('foxh_method', 'wright_phi_as_foxh', node), node.as_foxh, node)
    ml = MittagLeffler(R(3, 2), R(5, 4), z)
    same(lambda: rc.core_extra_call('foxh_method', 'mittag_leffler_as_foxh', ml), ml.as_foxh)
    e = mittag_leffler(R(1, 2), 2, z) + meijerg([], [], [0], [], z)
    same(lambda: rc.core_extra_call('foxh_method', 'to_foxh', e), lambda: to_foxh(e))


# ---------------------------------------------------------------------------
# hyperexpand

HYPERS: list[tuple[list[Expr], list[Expr], Expr]] = [
    ([Integer(1)], [R(3, 2), R(5, 2)], z), ([Integer(1)], [R(3, 2), R(4, 3)], z), ([Integer(2)], [R(1, 2), R(7, 4)], z),
    ([Integer(1)], [R(3, 2), R(5, 2)], -p**2/4), ([x, y], [2 + x - y], Integer(-1)), ([x, y], [x - y], Integer(-1)),
    ([R(1, 3), R(1, 5)], [R(53, 30)], R(1, 2)), ([R(2, 7), R(5, 7)], [R(3, 5)], R(1, 2)),
    ([R(2, 7), R(5, 7)], [R(8, 5)], R(1, 2)), ([R(1, 3), R(2, 3)], [x], R(1, 2)),
    ([x, y], [(x + y)/2 + 1], R(1, 2)), ([R(1, 5), R(7, 10)], [R(11, 10)], R(-1, 3)),
    ([R(1, 5), R(7, 10)], [R(29, 30)], R(1, 9)), ([R(1, 2), R(1, 3), R(1, 4)], [R(7, 6), R(5, 4)], Integer(1)),
    ([R(1, 2), R(1, 3), R(1, 4)], [R(13, 6), R(5, 4)], Integer(1)),
    ([R(1, 3), R(1, 5), R(2, 7)], [R(23, 30), R(4, 7)], Integer(1)),
    ([R(1, 3), R(1, 5), R(2, 7)], [R(53, 30), R(4, 7)], Integer(1)),
    ([R(1, 3), R(2, 3), R(6, 5)], [R(3, 4), R(53, 20)], Integer(1)),
    ([R(1, 3), R(2, 3), R(6, 5)], [R(3, 4), R(73, 20)], Integer(1)),
    ([R(7, 10), R(3, 10), R(21, 100)], [R(19, 10), R(13, 25)], Integer(1)),
    ([R(7, 10), R(13, 10), R(21, 100)], [R(9, 10), R(13, 25)], Integer(1)),
    ([], [R(1, 3), R(2, 3)], z), ([], [R(2, 3), R(4, 3)], z), ([], [R(4, 3), R(5, 3)], z),
    ([R(1, 2), Integer(1), Integer(1)], [R(1, 4), R(3, 4)], z),
    ([a, a + R(1, 3), a + R(2, 3)], [R(1, 3), R(2, 3)], z), ([a, a + R(1, 3), a + R(2, 3)], [R(2, 3), R(4, 3)], z)]


@pytest.mark.parametrize('case', HYPERS, ids=str)
def test_hyperexpand(case: tuple[list[Expr], list[Expr], Expr]) -> None:
    ap, bq, t = case
    e = hyper(ap, bq, t)
    found = same(lambda: rust_hyperexpand(e), lambda: hyperexpand(e), e)
    if case == HYPERS[20]:
        assert found == zoo


def _logarithmic() -> list[Expr]:
    h, n = R(1, 2), Integer
    lists: list[tuple[list[Expr], list[Expr], list[Expr], list[Expr]]] = [
        ([], [h], [n(0), n(0)], []), ([h], [], [n(0), n(0)], []), ([], [R(3, 2)], [n(1), n(1)], []),
        ([], [h], [n(0), n(1)], []), ([-h], [], [n(0), n(0)], []), ([], [h], [n(0), n(0), n(0)], []),
        ([], [h], [n(0), n(1), n(-1)], []), ([h], [], [n(0), n(0)], [n(0)]), ([h], [], [n(0), n(1)], [n(-1)]),
        ([], [h], [n(0), n(0)], [n(0)]), ([], [h], [n(0), n(1)], [n(-1)]), ([n(0), n(0)], [], [n(0), n(0)], []),
        ([n(0), n(0)], [], [n(0), n(1)], []), ([h, h], [], [n(0), n(0)], []), ([], [h, h], [n(0), n(0)], []),
        ([], [h, R(3, 2)], [n(0), n(0)], [])]
    return [meijerg(*four, z) for four in lists] + [meijerg([], [1, 1], [0, 0], [], R(3, 10))]


@pytest.mark.parametrize('index', range(17))
def test_logarithmic_g_functions(index: int) -> None:
    e = _logarithmic()[index]
    found = same(lambda: rust_hyperexpand(e), lambda: hyperexpand(e), e)
    if index == 16:
        assert found == -log(R(3, 10))


def test_no_plan_leaves_the_function_unexpanded() -> None:
    d = Symbol('d', zero=True)
    e = hyper([Integer(1), d + 1, d + 1], [d, d + 2, d + 2], Integer(1))
    assert same(lambda: rust_hyperexpand(e), lambda: hyperexpand(e)) == e


def test_summation_theorems() -> None:
    assert rc.core_extra_call('summation_theorems') == [theorem.name for theorem in summation_theorems()]
    cases: list[tuple[list[Expr], list[Expr], Expr]] = [
        ([x, y, w], [1 + x - y, 1 + x - w], Integer(1)), ([x, y], [1 + x - y], Integer(-1)), ([x, y], [w], R(1, 3)),
        ([R(7, 10), R(13, 10), R(21, 100)], [R(9, 10), R(13, 25)], Integer(1))]
    for ap, bq, t in cases + [c for c in HYPERS if not c[2].free_symbols]:
        same(lambda: rc.core_extra_call('special_value', ap, bq, t), lambda: special_value(ap, bq, t), ap, bq, t)


def test_multisections() -> None:
    for ap, bq in [(c[0], c[1]) for c in HYPERS if c[2] == z] + [([R(1, 2)], [R(2, 3)])]:
        function = HyperFunction(ap, bq)

        def structure() -> Optional[tuple[int, Expr, list[Expr], list[Expr]]]:
            found = multisection(function)
            if found is None:
                return None
            return found.k, found.scale, list(found.function.ap), list(found.function.bq)
        same(lambda: rc.core_extra_call('multisection', ap, bq), structure, ap, bq)
        same(lambda: rc.core_extra_call('multisection_expansion', ap, bq, z),
             lambda: multisection_expansion(function, z), ap, bq)


# ---------------------------------------------------------------------------
# the core

f, g, h = Function('f'), Function('g'), Function('h')


def _lambda(function: PureFunction) -> Lambda:
    """The pure function as it crosses the bridge."""
    t = Dummy('t')
    return Lambda(t, function(t))


def _pure_functions() -> list[PureFunction]:
    identity = pure(lambda t: t)
    return [pure(f), D(f), D(f, 2), D(f, 3), D(f, 4), D(f) + D(g), D(f*g), D(f/g), D(f @ g), D(f @ g @ h), D(sin), D(exp),
            D(log), D(a*f + 1), f**2, f - g, a + f, identity, f @ (2*identity + 1), pure(3), pure(exp),
            pure(Lambda(x, x**2)), pure(lambda t: besselj(2, t)), pure(lambda t: f(t, 2)), D(f + g, evaluate=False),
            pure(lambda t: t*D(f)(Integer(2)))]


def test_pure_functions() -> None:
    for function in _pure_functions():
        t = _lambda(function)
        same(lambda: rc.core_extra_call('pure', 'text', t), lambda: str(function), t)
        for point in (x, Integer(2), cos(x)):
            same(lambda: rc.core_extra_call('pure', 'call', t, point), lambda: function(point), t, point)
        assert set(rc.core_extra_call('pure', 'free_symbols', t)) == function.free_symbols
        for order, evaluate in [(1, True), (2, True), (0, True), (1, False), (-1, True)]:
            same(lambda: pure(rc.core_extra_call('pure', 'diff', t, order, evaluate)),
                 lambda: D(function, order, evaluate=evaluate), t, order, evaluate)
        same(lambda: pure(rc.core_extra_call('pure', 'doit', t)), function.doit, t)
        same(lambda: pure(rc.core_extra_call('pure', 'neg', t)), lambda: -function, t)


def test_arithmetic_of_pure_functions() -> None:
    operations: dict[str, Callable[[PureFunction, PureFunction], PureFunction]] = {
        'add': lambda u, v: u + v, 'sub': lambda u, v: u - v, 'mul': lambda u, v: u*v, 'div': lambda u, v: u/v,
        'pow': lambda u, v: u**v, 'compose': lambda u, v: u @ v}
    functions = [pure(f), D(g), pure(sin), pure(2), pure(lambda t: 2*t + 1)]
    for u in functions:
        for v in functions:
            for name, operation in operations.items():
                same(lambda: pure(rc.core_extra_call('pure', name, _lambda(u), _lambda(v))), lambda: operation(u, v),
                     name, u, v)
            assert rc.core_extra_call('pure', 'eq', _lambda(u), _lambda(v)) == (u == v)


def test_matching_of_powers() -> None:
    s = Wild('s')
    cases: list[tuple[Expr, Expr]] = [
        (Integer(-1), sqrt(s)), (Integer(-2), sqrt(s)), (Integer(-8), s**R(1, 3)), (Integer(-4), s**R(2, 3)),
        (x, sqrt(s)), (-x, sqrt(s)), (Integer(4), sqrt(s)), (q, sqrt(s)), (I, sqrt(s)), (Integer(2), s**R(2, 3))]
    for e, pattern in cases:
        expected = e.match(pattern)
        found = rc.logic_call('match', [e, pattern, Integer(0)])
        if expected is None:
            assert found == false, (e, pattern, found)
        else:
            assert dict(pair.args for pair in found.args) == expected, (e, pattern, found)
