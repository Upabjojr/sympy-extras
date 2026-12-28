"""``hyper``, ``meijerg`` and ``appellf1`` of the Rust core against
``sympy_extras.functions.special.hyper``: random parameter lists (with
common parameters to cancel, nonpositive integers, symbols) and
arguments, compared by structure (or the error), facts, conjugates,
derivatives (``meijerg``'s in its parameters too), ``hyper``'s
``radius_of_convergence``, ``eta`` and ``convergence_statement``,
``meijerg``'s ``nu``, ``delta`` and ``get_period``, and values (the
ports of mpmath's ``hyper``, ``meijerg`` and ``appellf1``: where Rust
gives a value it must agree)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from ..conftest import load, stable_seed
from .test_bridge_agree import close
from .test_factorials_agree import finite
from .test_integers_agree import outcome


def close_in_modulus(rust_value: Any, python_value: Any, prec: int) -> bool:
    """``close`` with both parts measured against the modulus: the
    reference of a huge real value (``1F2`` at ``10**6``, ``e**2000``)
    carries an imaginary part of rounding noise, far below the precision
    of the modulus but not of itself."""
    from fractions import Fraction
    if rust_value is None or python_value is None:
        return rust_value is None and python_value is None
    re, im = rust_value
    approx: list[Fraction] = []
    for part in (python_value.real, python_value.imag):
        sign, man, exp, _ = part._mpf_
        value = Fraction(int(man) * 2**int(exp)) if exp >= 0 else Fraction(int(man), 2**int(-exp))
        approx.append(-value if sign else value)
    scale = max(Fraction(1), abs(approx[0]) + abs(approx[1]))
    tolerance = Fraction(1, 2**(prec - 12)) * scale
    return abs(re - approx[0]) <= tolerance and abs(im - approx[1]) <= tolerance


def parameter(rng: random.Random) -> Any:
    from sympy_extras.core import I, Integer, Rational, Symbol
    a, b = Symbol('a'), Symbol('b')
    return rng.choice([Integer(1), Integer(2), Integer(0), Integer(-1), Integer(-2), Integer(-3), Rational(1, 2),
                       Rational(-1, 2), Rational(3, 2), Rational(1, 3), a, b, a + 1, 2*a, -a, Symbol('p', positive=True),
                       1 + I])


def parameters(rng: random.Random, k: int) -> list[Any]:
    return [parameter(rng) for _ in range(k)]


def argument(rng: random.Random) -> Any:
    from sympy_extras.core import I, Integer, Rational, Symbol
    x, z = Symbol('x'), Symbol('z')
    return rng.choice([Integer(0), Integer(1), Integer(-1), Rational(1, 2), Rational(-1, 3), Integer(2), Integer(5),
                       I/2, Rational(1, 4) + I/3, x, z, x**2, 2*x, Symbol('r', real=True)])


def check(rc: Any, e: Any, r: Any, variables: tuple[Any, ...]) -> None:
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.function import diff
    from sympy_extras.functions.elementary.complexes import conjugate
    assert rc.facts(r) == dict(facts_of(e)), e
    g = outcome(lambda: rc.conjugate(r))
    assert g == outcome(lambda: conjugate(e)), e
    for v in variables:
        g = outcome(lambda: rc.diff(r, (v, 1)))
        assert g == outcome(lambda: diff(e, v)), (e, v)
    if not e.free_symbols:
        for prec in (53, 120):
            vr = rc.numeric_value(r, prec)
            if vr is not None:
                ve = finite(numeric_value(e, prec + 200))
                assert ve is not None and close(vr, ve, prec), (e, prec, vr, ve)


@pytest.mark.parametrize("seed", range(40))
def test_hyper(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.core.containers import Tuple
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("hyper", seed))
    variables = (Symbol('x'), Symbol('z'), Symbol('a'), Symbol('r', real=True))
    for _ in range(10):
        ap = parameters(rng, rng.randint(0, 3))
        bq = parameters(rng, rng.randint(0, 2))
        if ap and rng.random() < 0.3:
            bq.append(rng.choice(ap))  # a common parameter, cancelled
        args = [Tuple(*ap), Tuple(*bq), argument(rng)]
        got = outcome(lambda: rc.logic_call('hyper', args))
        assert got == outcome(lambda: hy.hyper(*args)), args
        if got == 'SKIP':
            continue
        try:
            e = hy.hyper(*args)
        except Exception:
            continue
        r = rc.logic_call('hyper', args)
        if not isinstance(e, hy.Hyper):
            # a series which ends, with rational data, is its value
            assert e == r, args
            continue
        check(rc, e, r, variables)
        assert outcome(lambda: rc.logic_call('hyper_radius', [r])) == outcome(lambda: e.radius_of_convergence), e
        assert outcome(lambda: rc.logic_call('hyper_eta', [r])) == outcome(lambda: e.eta), e
        assert str(rc.logic_call('hyper_convergence', [r])) == str(e.convergence_statement), e


@pytest.mark.parametrize("seed", range(40))
def test_meijerg(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.core.containers import Tuple
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("meijerg", seed))
    variables = (Symbol('x'), Symbol('z'), Symbol('a'), Symbol('b'))
    for _ in range(10):
        lists = [parameters(rng, rng.randint(0, 2)) for _ in range(4)]
        if rng.random() < 0.4 and lists[0]:
            lists[3].append(lists[0][0] - rng.randint(0, 2))  # pairs: derivatives in the parameters
        if rng.random() < 0.4 and lists[1]:
            lists[2].append(lists[1][0] + rng.randint(-2, 0))
        args = [Tuple(*p) for p in lists] + [argument(rng)]
        got = outcome(lambda: rc.logic_call('meijerg', args))
        assert got == outcome(lambda: hy.meijerg(*args)), args
        if got == 'SKIP':
            continue
        try:
            e = hy.meijerg(*args)
        except Exception:
            continue
        r = rc.logic_call('meijerg', args)
        check(rc, e, r, variables)
        assert outcome(lambda: rc.logic_call('meijerg_nu', [r])) == outcome(lambda: e.nu), e
        assert outcome(lambda: rc.logic_call('meijerg_delta', [r])) == outcome(lambda: e.delta), e
        assert outcome(lambda: rc.logic_call('meijerg_period', [r])) == outcome(lambda: e.get_period()), e


@pytest.mark.parametrize("seed", range(20))
def test_appellf1(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("appellf1", seed))
    variables = (Symbol('x'), Symbol('z'), Symbol('a'))
    for _ in range(10):
        args = parameters(rng, 4) + [argument(rng), argument(rng)]
        got = outcome(lambda: rc.logic_call('appellf1', args))
        assert got == outcome(lambda: hy.appellf1(*args)), args
        if got == 'SKIP':
            continue
        e = hy.appellf1(*args)
        r = rc.logic_call('appellf1', args)
        if e.free_symbols or not e.has(hy.AppellF1):
            check(rc, e, r, variables)


def test_values(rust: Any) -> None:
    """The values Rust has: entire functions, ``2F1`` everywhere (inside
    the disc by the series, outside by mpmath's transformations),
    terminating series."""
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.core.containers import Tuple
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    t3 = ((Rational(1, 2), Rational(1, 3), Rational(1, 4)), (Rational(3, 2), 2))
    cases = [((), (), Integer(3)), ((Rational(1, 2),), (Rational(3, 2),), -Integer(4)), ((1, 2), (3,), Rational(1, 2)),
             ((Integer(-3), Rational(1, 3)), (Rational(5, 2),), Integer(7)), ((1 + I,), (2,), 2*I),
             ((), (Rational(1, 2), 2), -Integer(20)), ((Rational(1, 3), 1), (Rational(1, 2),), -Rational(2, 3)),
             # 2F1 beyond |z| <= 0.8 (mpmath's transformations): Gauss at 1, 1/z (the cut z > 1 too),
             # 1 - z, z/(z - 1), Gosper's recurrence on the unit circle
             ((1, 2), (5,), Integer(1)), ((Rational(1, 2), Rational(1, 3)), (Rational(5, 2),), -Integer(3)),
             ((1, 2), (3,), Integer(2)), ((1, 1), (2,), -Integer(2)), ((1, 2), (Rational(1, 2),), 5 + 2*I),
             ((Rational(1, 3), 1), (Rational(1, 2),), Rational(3, 5) + Rational(4, 5)*I),
             ((Rational(1, 2), Rational(1, 2)), (1,), Rational(9, 10)),
             ((Rational(1, 2), Rational(1, 3)), (2,), -Rational(9, 10)),
             # (q+1)Fq beyond the unit circle (mpmath's 1/z transformation; integer gaps of ap perturbed)
             (*t3, -Integer(2)),
             ((1, 2, Rational(1, 2)), (3, Rational(5, 2)), Integer(3)),
             ((Rational(1, 2), Rational(1, 3), 1), (2, Rational(7, 3)), 2 + I),
             ((Rational(1, 2), Rational(1, 3), Rational(1, 5), Rational(1, 7)), (2, 3, 4), -Integer(5)),
             ((1, 2, 3), (4, 5), -Integer(4)),
             # p <= q at a large argument (mpmath's asymptotic expansions of 0F1, 1F2, 2F2, 2F3)
             ((), (Rational(3, 2),), Integer(10)**4), ((), (Rational(1, 3),), -Integer(10)**4),
             ((Rational(1, 2), Rational(1, 3)), (Rational(5, 2), 2), Integer(50)),
             ((Rational(1, 2), Rational(1, 3)), (Rational(5, 2), 2), -Integer(50)),
             ((1, Rational(1, 3)), (Rational(3, 2), Rational(7, 4)), 20 + 30*I),
             ((Rational(1, 2),), (Rational(3, 2), Rational(5, 3)), -Integer(10)**6),
             ((Rational(1, 3),), (Rational(1, 2), 2), Integer(10)**6),
             ((Rational(1, 2), Rational(1, 3)), (Rational(3, 2), 2, Rational(5, 4)), -Integer(10)**6),
             ((Rational(1, 4), 1), (Rational(1, 2), Rational(3, 2), 2), Integer(10)**6),
             # (q+1)Fq near the unit circle (mpmath's _hypq1fq: the direct series up to hypsum's maxterms,
             # the 'r+s' acceleration of nsum, the alternate summation of 3F2 near 1)
             (*t3, Rational(9, 10)), (*t3, -Integer(1)),
             (*t3, Rational(3, 5) + 4*I/5), (*t3, Rational(51, 50)),
             (*t3, Rational(97, 100) + I/50),
             ((Rational(1, 2), Rational(1, 3), Rational(1, 4), Rational(1, 5)), (Rational(3, 2), 2, Rational(5, 2)),
              -Rational(21, 20)),
             ((1, 1, 1), (2, 2), -Integer(1)),
             # at 1 where the series converges (zeta(2))
             ((1, 1, 1), (2, 2), Integer(1))]
    for ap, bq, z in cases:
        args = [Tuple(*ap), Tuple(*bq), z]
        e, r = hy.hyper(*args), rc.logic_call('hyper', args)
        for prec in (53, 200):
            vr = rc.numeric_value(r, prec)
            assert vr is not None, (e, prec)
            assert close_in_modulus(vr, finite(numeric_value(e, prec + 200)), prec), (e, prec)


def test_euler_maclaurin_values(rust: Any) -> None:
    """``(q+1)Fq`` where mpmath's acceleration fails and its Euler-Maclaurin
    summation gives the value (at 53 bits: the 200-bit references take
    minutes)."""
    from sympy_extras.core import Integer, Rational
    from sympy_extras.core.containers import Tuple
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    cases = [((Rational(1, 2), Rational(1, 3), Rational(1, 4)), (Rational(3, 2), 2), Integer(1)),
             ((Rational(1, 2), Rational(1, 3), Rational(1, 4), Rational(1, 5)), (Rational(3, 2), 2, Rational(5, 2)),
              Integer(1)),
             ((Rational(1, 2), Rational(1, 2), Rational(1, 2)), (1, 1), Rational(999, 1000))]
    for ap, bq, z in cases:
        args = [Tuple(*ap), Tuple(*bq), z]
        e, r = hy.hyper(*args), rc.logic_call('hyper', args)
        vr = rc.numeric_value(r, 53)
        assert vr is not None, e
        assert close_in_modulus(vr, finite(numeric_value(e, 120)), 53), e


def test_meijerg_values(rust: Any) -> None:
    """The values of ``meijerg`` by Slater's theorem (mpmath's ``meijerg``):
    distinct ``b``, ``b`` differing by integers (the perturbation of the
    parameters), ``p = q`` on both sides of the unit circle, the second
    series for ``p > q``."""
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.core.containers import Tuple
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    h = Rational(1, 2)
    cases = [((), (), (Integer(0),), (), Integer(2)),                              # exp(-z)
             ((), (), (h, Integer(0)), (), Rational(9, 4)),                         # distinct b
             ((), (-h, Integer(1)), (Integer(0), Integer(0), Integer(1)), (-h,), Rational(9, 16)),
             ((), (-h, Integer(1)), (Integer(0), Integer(0), Integer(0)), (-h,), Integer(3)),
             ((Integer(1),), (), (Integer(1),), (Integer(0),), Rational(1, 3)),     # p = q, |z| < 1
             ((Integer(1),), (), (Integer(1),), (Integer(0),), Integer(3)),         # p = q, |z| > 1
             ((Integer(1), Integer(1)), (), (Integer(1),), (), Integer(5)),  # p > q
             ((), (), (h, -h), (), 1 + I)]
    for an, ap, bm, bq, z in cases:
        args = [Tuple(*an), Tuple(*ap), Tuple(*bm), Tuple(*bq), z]
        e, r = hy.meijerg(*args), rc.logic_call('meijerg', args)
        for prec in (53, 120):
            vr = rc.numeric_value(r, prec)
            ve = finite(numeric_value(e, prec + 200))
            assert vr is not None and ve is not None and close(vr, ve, prec), (e, prec, vr, ve)


def test_appellf1_values(rust: Any) -> None:
    """The values of ``appellf1`` (mpmath's ``appellf1``): the double
    series through ``2F1`` with the smaller argument outside, the
    terminating cases, complex arguments, and the transformation to
    ``(x - y)/(x - 1)`` when both arguments are near or beyond the unit
    circle."""
    from sympy_extras.core import I, Integer, Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    h = Rational(1, 2)
    cases = [(Integer(1), Integer(2), Integer(3), Integer(5), Rational(1, 4), h),
             (h, Rational(1, 3), Rational(1, 5), Integer(2), -Rational(1, 3), h),
             (Integer(1), Integer(1), Integer(1), Integer(2), h, Rational(1, 3)),
             (Integer(-3), h, Rational(1, 3), Integer(2), Integer(2), Integer(3)),
             (h, Integer(-2), Rational(1, 3), Rational(3, 2), Rational(1, 5), Integer(4)),
             (h, Rational(1, 3), Rational(1, 4), Rational(3, 2), h + I/4, -Rational(1, 3) + I/5),
             (h, Rational(1, 3), Rational(1, 4), Rational(3, 2), Integer(-1), -Rational(6, 5)),
             (Rational(1, 3), Integer(1), h, Integer(2), Rational(1, 2), Integer(-3))]
    for args in cases:
        e, r = hy.appellf1(*args), rc.logic_call('appellf1', list(args))
        for prec in (53, 120):
            vr = rc.numeric_value(r, prec)
            ve = finite(numeric_value(e, prec + 200))
            assert vr is not None and ve is not None and close(vr, ve, prec), (e, prec, vr, ve)


def _expansion_cases() -> list[tuple[tuple[Any, ...], tuple[Any, ...], Any]]:
    """The Python work of 4b50039e and 17bc2dbc: ``Hyper.expansion_at_one``
    (DLMF 15.8.4, 15.8.10 for a 2F1; the derivatives at 1, Bühring's
    constant and the differential equation for ``p > 2``): parameters,
    lower parameters, order."""
    from sympy_extras.core import Integer, Rational as R
    one, two = Integer(1), Integer(2)
    return [
        ((R(1, 2), R(1, 2)), (one,), Integer(2)), ((R(1, 3), R(1, 2)), (two,), Integer(2)),
        ((one, one), (Integer(3),), Integer(3)), ((one, one), (R(3, 2),), one), ((R(1, 2), R(3, 2)), (one,), one),
        ((R(-1, 2), R(1, 2)), (one,), two), ((R(1, 3), R(1, 4)), (R(1, 5),), one), ((R(5, 2), R(3, 2)), (two,), one),
        ((R(1, 2), R(3, 2)), (R(5, 2),), two), ((R(-1, 2), R(1, 3)), (R(5, 6),), two), ((one, two), (two,), one),
        ((R(1, 2), R(1, 2)), (one,), one), ((one, one, one), (two, two), R(1, 2)), ((one, one, one), (two, two), one),
        ((one, one, one), (two, two), two), ((R(1, 3), R(1, 2), one), (two, R(5, 2)), Integer(3)),
        ((R(1, 3), R(1, 2), one), (two, R(5, 2)), Integer(4)),
        ((one, one, one, one), (R(3, 2), R(3, 2), one), one), ((one, one, one), (R(3, 2), R(3, 2)), one),
        ((one, one, one, one), (R(4, 3), R(4, 3), R(4, 3)), one),
        ((one, one, one), (two, two), Integer(3)), ((one, one, R(1, 2)), (R(3, 2), one), two),
        ((R(1, 2), R(1, 3), one), (R(11, 6), two), Integer(4)), ((R(1, 2), one, R(3, 2)), (two, Integer(4)), Integer(5)),
        ((two, R(3, 2), R(5, 2)), (Integer(3), two), one), ((R(1, 2), R(-1, 2), R(3, 2)), (R(-1, 2), one), one),
        ((R(1, 2), R(1, 2), one), (R(4, 3), one), two), ((two, R(3, 2), R(2, 3)), (one, two), one),
        ((R(1, 3), R(1, 2), one), (two, two), Integer(4)), ((R(1, 2), R(-1, 2), R(3, 2)), (R(-1, 3), R(11, 6)), two),
        ((one, two, R(3, 2), two), (one, R(5, 2), R(3, 2)), one), ((one, one, R(1, 2)), (two, R(3, 2)), two),
        ((one, one, one, one), (two, two, two), two), ((one, one, one, one), (two, two, two), Integer(3)),
        ((one, one, R(3, 2), R(3, 2)), (two, R(5, 4), R(3, 4)), Integer(0)),
        ((one, one, R(3, 2), R(3, 2)), (two, R(5, 4), R(3, 4)), one),
    ]


@pytest.mark.parametrize('i', range(36))
def test_expansion_at_one_agree(i: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.functions.special.hyper import Hyper
    rc = load("sympy_extras_rs.core")
    ap, bq, order = _expansion_cases()[i]
    w = Symbol('w')
    node = Hyper(ap, bq, 1 - w)
    py = str(node.expansion_at_one(w, order)).replace('None', 'NONE')
    rs = str(rc.logic_call('hyper_expansion_at_one', [node, w, order]))
    assert rs == py, (ap, bq, order)


def test_frobenius_at_one_agree() -> None:
    from sympy_extras.core import Integer, Rational as R, Symbol
    from sympy_extras.functions.special._hyper_at_one import frobenius_at_one
    from sympy_extras.core.containers import Tuple
    rc = load("sympy_extras_rs.core")
    w = Symbol('w')
    one, two = Integer(1), Integer(2)
    for ap, bq, order in [((one, one, R(3, 2), R(3, 2)), (two, R(5, 4), R(3, 4)), Integer(0)),
                          ((one, one, one), (two, two), Integer(3)), ((one, one, one, one), (two, two, two), two)]:
        found = frobenius_at_one(ap, bq, w, order)
        py = 'NONE' if found is None else f'({found.terms}, {found.logarithmic})'
        rs = str(rc.logic_call('hyper_frobenius_at_one', [Tuple(*ap), Tuple(*bq), w, order]))
        assert rs == py, (ap, bq, order)


def test_value_at_one_agree() -> None:
    from sympy_extras.core import Integer, Rational as R
    from sympy_extras.functions.special.hyper import Hyper
    rc = load("sympy_extras_rs.core")
    for node in [Hyper((1, 1), (3,), 1), Hyper((1, 1, 1), (2, 2), 1), Hyper((1, 1), (2,), 1), Hyper((1, 1), (3,), R(1, 2)),
                 Hyper((Integer(1), Integer(1), R(1, 2)), (Integer(2), R(3, 2)), 1), Hyper((1, 1, 1, 1), (2, 2, 2), 1),
                 Hyper((R(1, 3), R(1, 2)), (Integer(2),), 1)]:
        py = str(node.value_at_one()).replace('None', 'NONE')
        assert str(rc.logic_call('hyper_value_at_one', [node])) == py, node


def test_waves_at_minus_infinity_agree() -> None:
    """``Hyper.wave_at_minus_infinity`` and ``oscillation_at_minus_infinity``
    (DLMF 16.11.8, 16.11.9), and ``behaviour_at_minus_infinity`` where the
    waves lead (``None``)."""
    from sympy_extras.core import Integer, Rational as R, Symbol
    from sympy_extras.functions.special.hyper import Hyper
    rc = load("sympy_extras_rs.core")
    t = Symbol('t', positive=True)
    half, third, quarter = R(1, 2), R(1, 3), R(1, 4)
    for ap, bq in [((Integer(1),), (half, 3*half)), ((Integer(2),), (third, half)), ((), (R(7, 3),)),
                   ((quarter,), (half, 3*quarter)), ((), (Integer(1), Integer(1))), ((half,), (third, Integer(1), R(5, 4))),
                   ((third,), (5*quarter, Integer(2))), ((Integer(1), Integer(2)), (5*half,)), ((), (half,)),
                   ((3*half, half), (half,)), ((third, R(1, 5)), (R(1, 7),))]:
        node = Hyper(ap, bq, -t)
        for name, method in [('hyper_wave_at_minus_infinity', node.wave_at_minus_infinity),
                             ('hyper_oscillation_at_minus_infinity', node.oscillation_at_minus_infinity),
                             ('hyper_behaviour_at_minus_infinity', node.behaviour_at_minus_infinity)]:
            py = str(method(t)).replace('None', 'NONE')
            assert str(rc.logic_call(name, [node, t])) == py, (name, ap, bq)


def test_expansion_cases_count() -> None:
    assert len(_expansion_cases()) == 36


def test_constants_of_integer_excess_agree() -> None:
    # the bug (791a8426): None for p > 3 and an integer excess from the exponent max(s, 0) on
    from sympy_extras.core import Integer, Rational as R, Symbol
    from sympy_extras.core.containers import Tuple
    from sympy_extras.functions.special._hyper_at_one import _excess_zero_constant
    from sympy_extras.functions.special.hyper import Hyper
    rc = load("sympy_extras_rs.core")
    w = Symbol('w')
    one, two = Integer(1), Integer(2)
    cases: list[tuple[tuple[Any, ...], tuple[Any, ...], Any]] = [
        ((R(1, 2), R(1, 3), R(3, 4), R(5, 4)), (R(7, 6), one, R(2, 3)), one),
        ((R(1, 2), R(1, 3), R(3, 4), R(5, 4)), (R(7, 6), two, R(2, 3)), two),
        ((R(1, 2), R(4, 3), R(3, 4), R(5, 4)), (R(7, 6), one, R(2, 3)), two),
        ((R(1, 2), R(1, 3), R(3, 4), R(5, 4), R(1, 5)), (R(7, 6), one, R(2, 3), R(11, 5)), two),
        ((one, one, one, one), (R(4, 3), R(4, 3), R(4, 3)), two), ((one, one, one, one), (two, two, two), Integer(4)),
        ((R(-1, 2), R(-1, 3), R(-1, 4)), (R(-3, 4), R(-1, 3)), one),
    ]
    for ap, bq, order in cases:
        node = Hyper(ap, bq, 1 - w)
        py = str(node.expansion_at_one(w, order)).replace('None', 'NONE')
        assert py != 'NONE' and str(rc.logic_call('hyper_expansion_at_one', [node, w, order])) == py, (ap, bq, order)
        if sum(ap) != sum(bq):
            # (the constant is that of a function of the excess 0; the series diverges for another one)
            continue
        py = str(_excess_zero_constant(ap, bq)).replace('None', 'NONE')
        assert str(rc.logic_call('hyper_excess_zero_constant', [Tuple(*ap), Tuple(*bq)])) == py, (ap, bq)


def test_derivative_in_a_parameter_with_simplified_differences(rust: Any) -> None:
    from sympy_extras.core import Integer, Rational, symbols
    from sympy_extras.functions import cos, sin
    from sympy_extras.functions.special import hyper as hy
    rc = load("sympy_extras_rs.core")
    a, x, z = symbols('a x z')
    s, c = sin(a)**2, cos(a)**2
    for args in [([x], [s], [-c], []), ([x], [1 - c], [s], []), ([x], [s + c + 1], [Integer(0)], []),
                 ([x], [s], [c], [])]:
        e = hy.meijerg(*args, z)
        assert outcome(lambda: rc.diff(e, (x, 1))) == outcome(lambda: e.diff(x)), e
    # the same function with the parameters written plainly
    point = {a: Integer(1), x: Rational(1, 3), z: Rational(1, 5)}
    found = hy.meijerg([x], [s], [-c], [], z).diff(x)
    plain = hy.meijerg([x], [1 - c], [-c], [], z).diff(x)
    difference = (found - plain).subs(point).evalf(20)
    assert abs(complex(difference)) < 1e-12
