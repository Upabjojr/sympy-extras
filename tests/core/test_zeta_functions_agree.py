"""The zeta functions of the Rust core against
``sympy_extras.functions.special.zeta_functions``: ``zeta`` (Riemann and
Hurwitz), ``dirichlet_eta``, ``polylog``, ``lerchphi``, ``riemann_xi``
and ``stieltjes`` of random integers, rationals, imaginary numbers and
symbols, compared by structure (or the error), facts, conjugates and
derivatives, and the values (Euler-Maclaurin against mpmath at 200 more
bits); with them ``polygamma`` at the integers and at 1/2."""

from __future__ import annotations

import random
from typing import Any

import pytest

from ..conftest import load, stable_seed
from .test_bridge_agree import close
from .test_factorials_agree import finite
from .test_integers_agree import outcome


def orders() -> list[Any]:
    from sympy_extras.core import I, Integer, Rational, Symbol, oo
    return [Integer(n) for n in range(-5, 7)] + [Rational(1, 2), Rational(-3, 2), Rational(5, 3), 2 + I, I,
                                                oo, Symbol('s'), Symbol('n', integer=True), Symbol('k', positive=True)]


def points() -> list[Any]:
    from sympy_extras.core import I, Integer, Rational, Symbol, oo, sqrt
    return [Integer(0), Integer(1), Integer(-1), Integer(2), Integer(3), Integer(-2), Rational(1, 2), Rational(3, 2),
            Rational(-1, 2), Rational(1, 3), Rational(-1, 4) + I/5, sqrt(2), I, -I, 1 + I, (1 - I)/2, oo,
            Symbol('x'), Symbol('a', positive=True), (sqrt(5) - 1)/2]


def mpmath_pole_value(name: str, args: list[Any]) -> bool:
    """A Hurwitz zeta at a nonpositive integer ``a`` with ``re(s) > 0``: a
    pole, where mpmath's complex path gives a number (``zeta(mpc(5/3),
    mpc(0))`` is 3.12..., its real path raises NoConvergence); the Rust
    core has no value there."""
    from sympy_extras.core import Integer, Rational
    from sympy_extras.functions.elementary.complexes import re
    if name not in ('zeta', 'dirichlet_eta') or len(args) < 2:
        return False
    s, a = args
    candidates = [a] if name == 'zeta' else [a, (a + 1)/Integer(2)]
    poles = [c for c in candidates if isinstance(c, Rational) and c.q == 1 and c.p <= 0]
    return bool(poles) and re(s).is_positive is True


def mpmath_fails(e: Any) -> bool:
    """Whether the value of the node (which its facts need too) is one of
    those mpmath has not: ``stieltjes(n, a)`` does not end for a negative
    ``a`` and is wrong for a complex one, ``lerchphi`` is wrong for a complex
    ``a`` (the values of the Rust core there are in
    ``test_special_values_agree.py``)."""
    from sympy_extras.functions.special.zeta_functions import LerchPhi, Stieltjes
    if isinstance(e, LerchPhi):
        return e.args[2].is_extended_real is not True
    return isinstance(e, Stieltjes) and len(e.args) == 2 and e.args[1].is_positive is not True


@pytest.mark.parametrize("seed", range(40))
def test_zeta_functions(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.function import diff
    from sympy_extras.functions.elementary.complexes import conjugate
    from sympy_extras.functions.special import zeta_functions as zf
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("zeta-functions", seed))
    x = Symbol('x')
    for _ in range(12):
        name = rng.choice(['zeta', 'dirichlet_eta', 'polylog', 'lerchphi', 'riemann_xi', 'stieltjes'])
        if name in ('zeta', 'dirichlet_eta', 'stieltjes'):
            args = [rng.choice(orders())] + ([rng.choice(points())] if rng.random() < 0.6 else [])
        elif name == 'polylog':
            args = [rng.choice(orders()), rng.choice(points())]
        elif name == 'lerchphi':
            args = [rng.choice(points()), rng.choice(orders()), rng.choice(points())]
        else:
            args = [rng.choice(orders())]
        got = outcome(lambda: rc.logic_call(name, args))
        if got == 'SKIP':
            continue
        expected = outcome(lambda: getattr(zf, name)(*args))
        assert got == expected, (name, args)
        if isinstance(expected, str):
            continue
        e = getattr(zf, name)(*args)
        if not e.free_symbols and mpmath_fails(e):
            continue
        r = rc.logic_call(name, args)
        vr = rc.numeric_value(r, 53) if not e.free_symbols else None
        partial = vr is None and mpmath_pole_value(name, args) and not e.free_symbols
        if not partial:
            assert rc.facts(r) == dict(facts_of(e)), e
        checks: list[tuple[Any, Any]] = [(lambda: rc.diff(r, (x, 1)), lambda: diff(e, x))]
        if not partial:
            # the conjugate of a real value is itself: Python knows it from the value
            checks.append((lambda: rc.conjugate(r), lambda: conjugate(e)))
        for got_, expected_ in checks:
            g_ = outcome(got_)
            assert g_ == outcome(expected_), e
        if not e.free_symbols:
            for prec in (53, 120):
                vr = rc.numeric_value(r, prec)
                if vr is None and mpmath_pole_value(name, args):
                    continue
                ve = finite(numeric_value(e, prec + 200))
                assert (ve is None) == (vr is None), (e, prec)
                if ve is not None:
                    assert close(vr, ve, prec), (e, prec)


def test_values(rust: Any) -> None:
    from sympy_extras.core import I, Integer, Rational, pi, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special.zeta_functions import DirichletEta, PolyLog, RiemannXi, Zeta
    rc = load("sympy_extras_rs.core")
    orders_: list[Any] = [Rational(1, 2), Integer(3), Rational(-7, 2), 2 + I, Rational(1, 2) + 14*I, sqrt(2), pi]
    for s in orders_:
        for e in [Zeta(s), Zeta(s, Rational(1, 3)), Zeta(s, 5 + I), Zeta(s, Rational(-7, 3)), DirichletEta(s),
                  DirichletEta(s, Rational(3, 2)), RiemannXi(s), PolyLog(s, Rational(1, 2)),
                  PolyLog(s, Rational(-2, 3) + I/5)]:
            for prec in (30, 53, 100, 300):
                ve, vr = finite(numeric_value(e, prec + 200)), rc.numeric_value(rc.roundtrip(e), prec)
                assert (ve is None) == (vr is None), (e, prec)
                if ve is not None:
                    assert close(vr, ve, prec), (e, prec)


def test_polygamma_through_zeta(rust: Any) -> None:
    from sympy_extras.core import Integer, Rational
    from sympy_extras.functions.special.gamma_functions import polygamma, trigamma
    rc = load("sympy_extras_rs.core")
    for n in [Integer(1), Integer(2), Integer(3)]:
        for z in [Integer(1), Integer(2), Integer(5), Rational(1, 2)]:
            assert outcome(lambda: rc.logic_call('polygamma', [n, z])) == outcome(lambda: polygamma(n, z)), (n, z)
    assert outcome(lambda: rc.logic_call('trigamma', [Integer(2)])) == outcome(lambda: trigamma(Integer(2)))


def _said(f: Any) -> str:
    """The printed result or the name of the error ('SKIP' for a gap of
    the port)."""
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


def test_lerch_expansion_at_one() -> None:
    # the Python work of 7f7aa689: the expansion of w**a*lerchphi(w, s, a) at w = 1 (Erdélyi 1.11 (8), (9))
    from sympy_extras.core import Integer, Rational, Symbol, Tuple
    from sympy_extras.functions.special.zeta_functions import lerch_expansion_at_one
    rc = load("sympy_extras_rs.core")
    w, s, p = Symbol('w'), Symbol('s'), Symbol('p', positive=True)
    one = Integer(1)
    cases: list[tuple[Any, Any, int]] = [
        (order, shift, terms) for order in (Rational(1, 2), Rational(-5, 2), Integer(-3), Integer(1), Integer(2),
                                            Integer(3), Rational(7, 3))
        for shift in (Integer(1), Rational(5, 2)) for terms in (1, 4)
    ] + [(s, one, 2), (Rational(1, 2), s, 2), (-p, one, 2)]
    for order, shift, terms in cases:
        py = _said(lambda: lerch_expansion_at_one(order, shift, w, terms))
        rs = _said(lambda: rc.logic_call('series', [Symbol('lerch_expansion_at_one'), order, shift, w,
                                                    Integer(terms)]))
        assert py != 'SKIP' and rs == (py if py != 'None' else str(Tuple())), (order, shift, terms)


def test_expansions_at_the_argument_one_and_at_the_pole() -> None:
    # the Python work of 7f7aa689: polylog and lerchphi expanded where the argument tends to 1, zeta at its
    # pole by the Stieltjes constants, and their leading terms
    from sympy_extras.core import Integer, Rational, Symbol, Tuple
    from sympy_extras.functions import lerchphi, polylog, zeta
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    half = Rational(1, 2)
    expressions: list[Any] = [
        polylog(half, 1 - x), lerchphi(1 - x, 2, half), zeta(1 + x), zeta(1 + x, Rational(1, 3)), zeta(1 - x),
        polylog(2, 1 - x), polylog(1, 1 - x), polylog(-3, 1 - x), lerchphi(1 - x, 1, 2), lerchphi(1 - x, half, 2),
        polylog(Rational(3, 2), 1 - x**2), zeta(1 + x, 2),
    ]
    for e in expressions:
        for n in (1, 2, 3):
            py = _said(lambda: e.series(x, 0, n))
            rs = _said(lambda: rc.logic_call('series', [Symbol('series'), e, x, Integer(0), Integer(n), Symbol('+')]))
            assert py != 'SKIP' and rs == py, (e, n)
        py = _said(lambda: e.as_leading_term(x))
        rs = _said(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)]))
        assert py != 'SKIP' and rs == py, e


def test_signs_of_zeta(rust: Any) -> None:
    # the Python work of 41d90fe4 and bf7a74a6: zeta(s, a) is positive for s > 1 and a > 0 (the sign of
    # zeta(q + 1)*oo was asked for), and the Riemann zeta of a BoundedDummy between two of its real zeros (or
    # the pole) has the sign of the functional equation; the Hurwitz zeta is another function
    from fractions import Fraction

    from sympy_extras.core import Symbol
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.core.symbol import BoundedDummy
    from sympy_extras.functions import zeta
    rc = load("sympy_extras_rs.core")
    q, p = Symbol('q', positive=True), Symbol('p', positive=True)
    nodes: list[Any] = [zeta(q + 1), zeta(q + 1, p), zeta(q), zeta(q + 1, Symbol('c')), zeta(q + 2, 3)]
    for low, high in ((0, 1), (-2, 0), (-2, 1), (-1, 1), (-4, -2), (-6, -4), (-8, -6), (-10, -8), (-4, -3), (-3, -1),
                      (-5, -3), (0, 2), (-6, 0), (1, 2)):
        d = BoundedDummy('d', Fraction(low), Fraction(high))
        nodes += [zeta(d), zeta(1 - d) if high <= 1 else zeta(d - 1), zeta(d, Symbol('x'))]
    for e in nodes:
        r = rc.roundtrip(e)
        assert rc.facts(r) == dict(facts_of(e)), e


def test_lerch_expansion_above_the_number_of_terms() -> None:
    # the Python work of bf7a74a6: an order only known to exceed the number of terms gives the powers alone
    from fractions import Fraction

    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.core.symbol import BoundedDummy, Dummy
    from sympy_extras.functions.special.zeta_functions import lerch_expansion_at_one
    rc = load("sympy_extras_rs.core")
    w = Symbol('w')
    q = Dummy('q', positive=True)
    d = BoundedDummy('d', Fraction(5, 2), Fraction(3))
    one = Integer(1)
    for order, shift, terms in ((q + 2, one, 2), (q + 2, one, 3), (Symbol('s'), one, 1), (q + 3, Integer(2), 3),
                                (d, one, 2), (d, one, 3), (q + 1, one, 1)):
        py = _said(lambda: lerch_expansion_at_one(order, shift, w, terms))
        rs = _said(lambda: rc.logic_call('series', [Symbol('lerch_expansion_at_one'), order, shift, w,
                                                    Integer(terms)]))
        assert py != 'SKIP' and rs == (py if py != 'None' else str(Tuple())), (order, shift, terms)


def test_hurwitz_zeta_without_its_singular_terms() -> None:
    # the Python work of 41d90fe4: the series of zeta(s, a) where a tends to a non-positive integer has the
    # terms (a + k)**(-s) apart (DLMF 25.11.3)
    from sympy_extras.core import Integer, Rational, Symbol, Tuple
    from sympy_extras.functions import zeta
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    for e in (zeta(2, x), zeta(3, x - 1), zeta(Rational(1, 2), x), zeta(2, x**2), zeta(Rational(-1, 2), x)):
        for n in (1, 2, 3):
            py = _said(lambda: e.series(x, 0, n))
            rs = _said(lambda: rc.logic_call('series', [Symbol('series'), e, x, Integer(0), Integer(n), Symbol('+')]))
            assert py != 'SKIP' and rs == py, (e, n)
        py = _said(lambda: e.as_leading_term(x))
        rs = _said(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)]))
        assert py != 'SKIP' and rs == py, e


def test_zeta_at_the_negative_integers_given_by_their_properties(rust: Any) -> None:
    # the Python work of 85ac18b7: zeta(-4*j) for a positive integer j is 0, zeta at the negative odd integers
    # has the sign of their class modulo 4 (the limit of x**(-4*j)*zeta(-4*j, x) at 0 was oo*sign(zeta(-4*j))),
    # and the leading term of zeta(s, a) at a zero of its value is the first term of Taylor's series in a
    # which does not vanish (that of zeta(-4*j, 1 + x) was zeta(-4*j), and the limit of x**(-4*j)*zeta(-4*j,
    # 1 + x) at 0 was 0)
    from sympy_extras.core import Integer, Symbol, Tuple
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.functions import zeta
    from sympy_extras.functions.special.zeta_functions import Zeta
    rc = load("sympy_extras_rs.core")
    j, j0 = Symbol('j', integer=True, positive=True), Symbol('j0', integer=True, nonnegative=True)
    x, m = Symbol('x'), Symbol('m', integer=True, negative=True)
    orders: list[Any] = [-4*j, -4*j0 - 2, -2*j, -4*j0, 1 - 4*j, -1 - 4*j0, -3 - 4*j0, 1 - 2*j, 1 - 4*j0, 2*m,
                         2*m + 1, -4*j + 1, 5 - 4*j, -2*j - 1]
    for s in orders:
        assert outcome(lambda: rc.logic_call('zeta', [s])) == outcome(lambda: zeta(s)), s
        assert outcome(lambda: rc.logic_call('zeta', [s, Integer(1)])) == outcome(lambda: zeta(s, 1)), s
        e = Zeta(s)
        assert rc.facts(rc.roundtrip(e)) == dict(facts_of(e)), e
    for e in (Zeta(-4*j, x + 1), Zeta(-4*j0 - 2, x + 1), Zeta(-2*j, 1 + x**2), Zeta(-4*j, 1 - x), Zeta(-4*j0, x + 1),
              Zeta(-4*j, x + 2)):
        py = _said(lambda: e.as_leading_term(x))
        rs = _said(lambda: rc.logic_call('series', [Symbol('leading'), e, Tuple(x)]))
        assert py != 'SKIP' and rs == py, e
