"""Meijer G task MC: summation theorems and their contiguous versions
(hypersum.py), G-functions with coincident poles (meijerlog.py),
multisections (multisection.py). Every closed form is compared with
mpmath's series or G-function at several points."""
from __future__ import annotations

from typing import Optional, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol, zoo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.relational import Eq
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.hyper import Hyper, MeijerG, hyper, meijerg
from sympy_extras.simplify.hyperexpand import HyperFunction, hyperexpand
from sympy_extras.simplify.hypersum import special_value, summation_theorems
from sympy_extras.simplify.multisection import multisection, multisection_expansion

R = Rational
z = Symbol('z')
x, y, w = Symbol('x'), Symbol('y'), Symbol('w')


def _mp(e: Expr) -> mpmath.mpc:
    v = numeric_value(e, 120)
    assert v is not None
    return mpmath.mpc(v)


def _value(e: Expr, values: dict[Symbol, Expr]) -> complex:
    got = reliable_complex(e, 20, values)
    assert got is not None, e
    return got


def _near(got: complex, want: complex) -> bool:
    return abs(got - complex(want)) <= 1e-10 * max(1.0, abs(complex(want)))


def _hyper_ref(ap: Sequence[Expr], bq: Sequence[Expr], zv: Expr) -> complex:
    # (at z = 1 mpmath's extrapolation of a slowly converging series takes
    # long: the tests choose an excess Re(s) of at least 1 there)
    with mpmath.workdps(20):
        return complex(mpmath.hyper([_mp(a) for a in ap], [_mp(b) for b in bq], _mp(zv)))


def _sum_at_one(ap: Sequence[Expr], bq: Sequence[Expr]) -> complex:
    """The series at 1 summed directly: 4000 terms, for an excess
    Re(s) > 6 (the tail is below 4000**(-6))."""
    with mpmath.workdps(20):
        a = [_mp(e) for e in ap]
        b = [_mp(e) for e in bq] + [mpmath.mpf(1)]
        term, total = mpmath.mpc(1), mpmath.mpc(1)
        for n in range(4000):
            for x in a:
                term *= x + n
            for x in b:
                term /= x + n
            total += term
        return complex(total)


def _meijer_ref(an: Sequence[Expr], ap: Sequence[Expr], bm: Sequence[Expr], bq: Sequence[Expr], zv: Expr) -> complex:
    with mpmath.workdps(30):
        return complex(mpmath.meijerg([[_mp(a) for a in an], [_mp(a) for a in ap]],
                                      [[_mp(b) for b in bm], [_mp(b) for b in bq]], _mp(zv)))


def _check_value(ap: Sequence[Expr], bq: Sequence[Expr], zv: Expr,
                 values: Optional[Sequence[dict[Symbol, Expr]]] = None) -> Expr:
    """hyperexpand(hyper(ap, bq, zv)) is closed and right at the given
    values of the parameters."""
    r = hyperexpand(hyper(ap, bq, zv))
    # (the cases of a Piecewise at isolated values may keep the function)
    generic = r.args[-1].args[0] if isinstance(r, Piecewise) else r
    assert isinstance(generic, Expr) and not generic.has(Hyper), r
    for vals in values or [{}]:
        got = _value(r.subs(vals) if vals else r, {})
        want = _hyper_ref([a.xreplace(vals) for a in ap], [b.xreplace(vals) for b in bq], zv)
        assert _near(got, want), (ap, bq, zv, vals, got, want)
    return r


PARAMS: list[dict[Symbol, Expr]] = [
    {x: R(3, 10), y: R(-2, 7), w: R(1, 9)},
    {x: R(7, 5), y: R(1, 3), w: R(-3, 4)},
    {x: R(2, 9) + I/7, y: R(5, 11) - I/5, w: R(1, 4)},
    {x: Integer(2), y: R(1, 2), w: R(1, 3)},
]


# --- summation theorems ---------------------------------------------------

def test_theorem_table_is_numerically_right() -> None:
    # every entry of the table at generic values of its symbols
    import random
    from sympy_extras.functions.elementary.complexes import re
    rng = random.Random(7)
    for th in summation_theorems():
        tested = 0
        while tested < 2:
            vals: dict[Symbol, Expr] = {}
            for s in th.symbols:
                if s in th.fixed:
                    vals[s] = Integer(rng.randint(0, 3))
                else:
                    vals[s] = R(rng.randint(-120, 120), 13) + I*R(rng.randint(1, 9), 17)
            ap = [a.xreplace(vals) for a in th.ap]
            bq = [b.xreplace(vals) for b in th.bq]
            excess = re(sum(bq, Integer(0)) - sum(ap, Integer(0)))
            at_one = len(ap) > 2 and not any(s in th.fixed for s in th.symbols)
            if at_one and not excess > 6:
                # (the series converges on |z| = 1 when Re(s) > 0; mpmath's
                # extrapolation is slow there: summed directly when it
                # converges fast)
                continue
            if not th.fixed and abs(complex(_mp(th.z0))) == 1 and not excess > 1:
                continue
            tested += 1
            want = _sum_at_one(ap, bq) if at_one else _hyper_ref(ap, bq, th.z0)
            got = _value(th.value.xreplace(vals), {})
            assert _near(got, want), (th.name, vals)


def test_kummer_contiguous_symbolic() -> None:
    # was hyper((x, y), (x - y + 2,), -1): a contiguous version of Kummer's theorem
    _check_value([x, y], [2 + x - y], Integer(-1), PARAMS)
    _check_value([x, y], [x - y], Integer(-1), PARAMS[:2])


def test_gauss_second_and_bailey() -> None:
    # was hyper((1/5, 1/3), (53/30,), 1/2): Gauss's second theorem, one step away
    _check_value([R(1, 3), R(1, 5)], [R(53, 30)], R(1, 2))
    # Bailey's theorem (DLMF 15.4.30) with numerical and symbolic c
    _check_value([R(2, 7), R(5, 7)], [R(3, 5)], R(1, 2))
    _check_value([R(2, 7), R(5, 7)], [R(8, 5)], R(1, 2))
    _check_value([R(1, 3), R(2, 3)], [x], R(1, 2), [{x: R(7, 4)}, {x: R(1, 5) + I}])
    # DLMF 15.4.29 with symbolic parameters: a case at x = y, where 2/(x - y) is
    r = _check_value([x, y], [(x + y)/2 + 1], R(1, 2), PARAMS)
    assert isinstance(r, Piecewise) and r.args[0].args[1] == Eq(x, y)


def test_cubic_values() -> None:
    # DLMF 15.4.31 and 15.4.32
    _check_value([R(1, 5), R(7, 10)], [R(11, 10)], R(-1, 3))
    _check_value([R(1, 5), R(7, 10)], [R(29, 30)], R(1, 9))


def test_dixon_watson_whipple_numeric() -> None:
    # 3F2 at 1: Dixon, Watson, Whipple and contiguous versions of them
    _check_value([R(1, 2), R(1, 3), R(1, 4)], [R(7, 6), R(5, 4)], Integer(1))
    _check_value([R(1, 2), R(1, 3), R(1, 4)], [R(13, 6), R(5, 4)], Integer(1))
    _check_value([R(1, 3), R(1, 5), R(2, 7)], [R(23, 30), R(4, 7)], Integer(1))
    _check_value([R(1, 3), R(1, 5), R(2, 7)], [R(53, 30), R(4, 7)], Integer(1))
    _check_value([R(1, 3), R(2, 3), R(6, 5)], [R(3, 4), R(53, 20)], Integer(1))
    _check_value([R(1, 3), R(2, 3), R(6, 5)], [R(3, 4), R(73, 20)], Integer(1))
    _check_value([R(7, 10), R(3, 10), R(21, 100)], [R(19, 10), R(13, 25)], Integer(1))


def test_dixon_symbolic() -> None:
    # the theorem itself with symbolic parameters (special_value: hyperexpand
    # first tries the general formula of 3F2 at 1, which takes long)
    ap, bq = [x, y, w], [1 + x - y, 1 + x - w]
    r = special_value(ap, bq, Integer(1))
    assert r is not None
    for vals in [PARAMS[0], PARAMS[1]]:
        want = _hyper_ref([a.xreplace(vals) for a in ap], [b.xreplace(vals) for b in bq], Integer(1))
        assert _near(_value(r, vals), want)


def test_divergent_at_one_is_left_alone() -> None:
    # Re(s) < 0: the series diverges at 1, there is no value
    assert special_value([R(7, 10), R(13, 10), R(21, 100)], [R(9, 10), R(13, 25)], Integer(1)) is None
    r = hyperexpand(hyper([R(7, 10), R(13, 10), R(21, 100)], [R(9, 10), R(13, 25)], 1))
    assert r == zoo


def test_special_value_examples() -> None:
    a, b = Symbol('a'), Symbol('b')
    r = special_value([a, b], [1 + a - b], Integer(-1))
    assert r is not None
    cases: list[dict[Symbol, Expr]] = [{a: R(3, 7), b: R(-1, 5)}, {a: R(5, 2) + I, b: R(1, 3)}]
    for vals in cases:
        want = _hyper_ref([vals[a], vals[b]], [1 + vals[a] - vals[b]], Integer(-1))
        assert _near(_value(r, vals), want)
    assert special_value([a, b], [Symbol('c')], R(1, 3)) is None


# --- G-functions with coincident poles --------------------------------------

def _check_meijer(an: list[Expr], ap: list[Expr], bm: list[Expr], bq: list[Expr], points: Sequence[Expr]) -> Expr:
    r = hyperexpand(meijerg(an, ap, bm, bq, z))
    # (a Piecewise keeps the G-function on |z| = 1, where neither series converges)
    for zv in points:
        assert not r.subs(z, zv).has(MeijerG), (r, zv)
    for zv in points:
        got = _value(r, {z: zv})
        want = _meijer_ref(an, ap, bm, bq, zv)
        assert _near(got, want), (an, ap, bm, bq, zv, got, want)
    return r


def test_coincident_poles_bessel_k() -> None:
    # was meijerg(((), (1/2,)), ((0, 0), ()), z) etc.: Tricomi's U at
    # half-integer parameters, e**(-z/2)*K_0(z/2)
    h = R(1, 2)
    pts = [R(3, 10), R(7, 4), R(5, 2)]
    assert str(_check_meijer([], [h], [Integer(0), Integer(0)], [], pts)) == 'exp(-z/2)*besselk(0, z/2)/sqrt(pi)'
    _check_meijer([h], [], [Integer(0), Integer(0)], [], pts)
    _check_meijer([], [R(3, 2)], [Integer(1), Integer(1)], [], pts)
    _check_meijer([], [h], [Integer(0), Integer(1)], [], pts)
    _check_meijer([R(-1, 2)], [], [Integer(0), Integer(0)], [], pts)


def test_coincident_poles_bessel_products() -> None:
    # K_nu**2, I_nu*K_nu and J_nu*Y_nu at integer orders
    h = R(1, 2)
    pts = [R(3, 10), R(7, 4)]
    _check_meijer([], [h], [Integer(0), Integer(0), Integer(0)], [], pts)
    _check_meijer([], [h], [Integer(0), Integer(1), Integer(-1)], [], pts)
    _check_meijer([h], [], [Integer(0), Integer(0)], [Integer(0)], pts)
    _check_meijer([h], [], [Integer(0), Integer(1)], [Integer(-1)], pts)
    _check_meijer([], [h], [Integer(0), Integer(0)], [Integer(0)], pts)
    _check_meijer([], [h], [Integer(0), Integer(1)], [Integer(-1)], pts)


def test_second_kind_2f1() -> None:
    # G^{2,2}_{2,2} and G^{2,0}_{2,2} with coincident poles: one Gauss function of 1 - z
    pts = [R(3, 10), R(7, 4)]
    assert str(_check_meijer([Integer(0), Integer(0)], [], [Integer(0), Integer(0)], [], pts)) == '-log(z)/(1 - z)'
    _check_meijer([Integer(0), Integer(0)], [], [Integer(0), Integer(1)], [], pts)
    _check_meijer([R(1, 2), R(1, 2)], [], [Integer(0), Integer(0)], [], pts)
    _check_meijer([], [R(1, 2), R(1, 2)], [Integer(0), Integer(0)], [], [R(3, 10), R(7, 10)])
    _check_meijer([], [R(1, 2), R(3, 2)], [Integer(0), Integer(0)], [], [R(3, 10), R(7, 10), R(7, 4)])
    assert hyperexpand(meijerg([], [Integer(1), Integer(1)], [Integer(0), Integer(0)], [], R(3, 10))) == -log(R(3, 10))


# --- multisections -----------------------------------------------------------

def test_multisection_structure() -> None:
    m = multisection(HyperFunction([], [R(1, 3), R(2, 3)]))
    assert m is not None and (m.k, m.scale) == (3, Integer(3))
    assert multisection(HyperFunction([R(1, 2)], [R(2, 3)])) is None
    assert multisection_expansion(HyperFunction([R(1, 2)], [R(2, 3)]), z) is None


def test_multisection_expansions() -> None:
    # were left as hyper(...) (SymPy's XFAIL lists: 'PFDD')
    a = Symbol('a')
    pts = [R(3, 10), R(-2, 5), R(1, 5) + I*R(2, 5)]
    third = R(1, 3)
    functions: list[tuple[list[Expr], list[Expr]]] = [
        ([], [third, 2*third]), ([], [2*third, 4*third]), ([], [4*third, 5*third]),
        ([R(1, 2), Integer(1), Integer(1)], [R(1, 4), R(3, 4)])]
    for ap, bq in functions:
        r = hyperexpand(hyper(ap, bq, z))
        assert not r.has(Hyper), (ap, bq, r)
        for zv in pts:
            assert _near(_value(r, {z: zv}), _hyper_ref(ap, bq, zv)), (ap, bq, zv)
    lowers: list[list[Expr]] = [[third, 2*third], [2*third, 4*third]]
    for bq in lowers:
        ap = [a, a + third, a + 2*third]
        r = hyperexpand(hyper(ap, bq, z))
        assert not r.has(Hyper), r
        for av in [R(3, 7), R(-5, 4) + I/3]:
            for zv in pts:
                got = _value(r, {a: av, z: zv})
                assert _near(got, _hyper_ref([e.xreplace({a: av}) for e in ap], bq, zv)), (bq, av, zv)
