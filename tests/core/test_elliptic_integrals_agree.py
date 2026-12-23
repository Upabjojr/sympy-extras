"""The elliptic integrals of the Rust core against
``sympy_extras.functions.special.elliptic_integrals``: ``elliptic_k``,
``elliptic_f``, ``elliptic_e`` (complete and incomplete) and
``elliptic_pi`` (complete and incomplete) of random arguments (numbers,
infinities, multiples of ``pi/2``, symbols, negated ones), compared by
structure (or the error), facts, conjugates, derivatives and values
(mpmath at 200 more bits; ``elliptic_pi`` has a Rust value by Carlson's
duplication where Python's ``third_kind_value`` takes it, none where
Python integrates ``R_J`` with mpmath: there the values and the facts
Python takes from them are not compared)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from ..conftest import load, stable_seed
from .test_bridge_agree import close
from .test_factorials_agree import finite
from .test_integers_agree import outcome

ARITY = {'elliptic_k': [1], 'elliptic_f': [2], 'elliptic_e': [1, 2], 'elliptic_pi': [2, 3]}


def values() -> list[Any]:
    from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, zoo
    m, z = Symbol('m'), Symbol('z')
    return [Integer(0), Integer(1), Integer(-1), Rational(1, 2), Integer(2), Rational(-3, 4), Rational(1, 3), I,
            1 + I, oo, -oo, zoo, I*oo, pi/2, -pi, 3*pi/2, pi/5, m, z, -z, Symbol('r', real=True),
            Symbol('p', positive=True)]


@pytest.mark.parametrize("seed", range(40))
def test_elliptic_integrals(rust: Any, seed: int) -> None:
    from sympy_extras.core import Symbol
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.function import diff
    from sympy_extras.functions.elementary.complexes import conjugate
    from sympy_extras.functions.special import elliptic_integrals as ei
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("elliptic-integrals", seed))
    for _ in range(12):
        name = rng.choice(list(ARITY))
        args = [rng.choice(values()) for _ in range(rng.choice(ARITY[name]))]
        got = outcome(lambda: rc.logic_call(name, args))
        assert got == outcome(lambda: getattr(ei, name)(*args)), (name, args)
        if got == 'SKIP':
            continue
        try:
            e = getattr(ei, name)(*args)
        except Exception:
            continue
        r = rc.logic_call(name, args)
        partial = not e.free_symbols and rc.numeric_value(r, 53) is None and e.has(ei.EllipticPi)
        if not partial:
            assert rc.facts(r) == dict(facts_of(e)), e
        g = outcome(lambda: rc.conjugate(r))
        assert g == outcome(lambda: conjugate(e)), e
        for v in (Symbol('z'), Symbol('m'), Symbol('r', real=True)):
            g = outcome(lambda: rc.diff(r, (v, 1)))
            assert g == outcome(lambda: diff(e, v)), (e, v)
        if not e.free_symbols and not partial:
            for prec in (53, 120):
                vr = rc.numeric_value(r, prec)
                ve = finite(numeric_value(e, prec + 200))
                assert (ve is None) == (vr is None), (e, prec)
                if ve is not None:
                    assert close(vr, ve, prec), (e, prec)


def test_values(rust: Any) -> None:
    from sympy_extras.core import I, Integer, Rational, pi, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special import elliptic_integrals as ei
    rc = load("sympy_extras_rs.core")
    ms: list[Any] = [Rational(1, 3), Rational(-5, 2), Rational(9, 10), Integer(3), 2 + 3*I, Rational(1, 2) - I, -4*I,
                     Rational(1, 1000), Integer(-40), Rational(999, 1000)]
    zs: list[Any] = [Rational(1, 7), Integer(1), Integer(-2), Integer(5), 2 + I, Rational(1, 3) - 2*I, 7*pi/3, sqrt(2)]
    nodes: list[Any] = []
    for m in ms:
        nodes += [ei.EllipticK(m), ei.EllipticE(m)]
        nodes += [ei.EllipticF(z, m) for z in zs] + [ei.EllipticE(z, m) for z in zs]
    for e in nodes:
        for prec in (30, 53, 100, 300):
            ve, vr = finite(numeric_value(e, prec + 200)), rc.numeric_value(rc.roundtrip(e), prec)
            assert (ve is None) == (vr is None), (e, prec)
            if ve is not None:
                assert close(vr, ve, prec), (e, prec, vr, ve)


def test_elliptic_pi_values(rust: Any) -> None:
    # the Python work of a12f2911: the values of elliptic_pi by Carlson's R_F and R_J (third_kind_value; the
    # duplication proved for real non-negative x, y, z and any p, checked at 53 bits elsewhere, by the
    # integral which defines it where they differ)
    from sympy_extras.core import I, Integer, Rational, pi, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions.special import elliptic_integrals as ei
    rc = load("sympy_extras_rs.core")
    ns: list[Any] = [Rational(1, 3), Integer(-2), Rational(1, 2) + I, Rational(-1, 10), 1 + sqrt(3)/2, Integer(3),
                     Rational(5, 2) + I, Rational(7, 4)]
    ms: list[Any] = [Rational(1, 3), Rational(-5, 2), Rational(9, 10), 2 + 3*I, (2 + sqrt(3))/4, Rational(1, 4)]
    zs: list[Any] = [Rational(1, 7), Integer(1), Integer(-2), Integer(5), 7*pi/3, Rational(1, 3) - 2*I,
                     Rational(9, 2)]
    # n = 1 + sqrt(3)/2, m = 1/4: 1 + e_m of the duplication is exactly zero, mpmath's value there is the one of
    # its rounding noise (5 digits at 53 bits); refused in Rust instead of the value of another rounding
    singular = ei.EllipticPi(1 + sqrt(3)/2, Rational(1, 4))
    nodes: list[Any] = []
    for n in ns:
        nodes += [e for e in (ei.EllipticPi(n, m) for m in ms) if e != singular]
        nodes += [ei.EllipticPi(n, z, m) for z in zs for m in ms[:3]]
    compared = 0
    for e in nodes:
        for prec in (30, 53, 100):
            vr = rc.numeric_value(rc.roundtrip(e), prec)
            ve = finite(numeric_value(e, prec + 200))
            assert (ve is None) == (vr is None), (e, prec)
            if vr is None:
                continue
            assert close(vr, ve, prec), (e, prec, vr, ve)
            compared += 1
    assert compared >= 300, compared
    assert finite(numeric_value(singular, 53)) is not None
    assert all(rc.numeric_value(rc.roundtrip(singular), prec) is None for prec in (30, 53, 100))


def test_elliptic_pi_in_a_product(rust: Any) -> None:
    # the node of the bug of a12f2911: n > 1 and m with m*sin(phi)**2 = 1 next to it, in a product; its value
    # (mpmath integrated R_J next to a pole for minutes) and the facts of the product
    from sympy_extras.core import Integer, Rational, Symbol, sqrt
    from sympy_extras.core.assumptions import facts_of
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import asin
    from sympy_extras.functions.special import elliptic_integrals as ei
    rc = load("sympy_extras_rs.core")
    x = Symbol('x')
    n, m = 1 + sqrt(3)/2, (2 + sqrt(3))/4
    node = ei.elliptic_pi(n, m)
    product = (x*node*sqrt(3)).subs(x, Integer(2)) + Rational(1, 3)*ei.elliptic_pi(Rational(1, 2), asin(Rational(1, 3)), m)
    for e in (node, product):
        r = rc.roundtrip(e)
        vr = rc.numeric_value(r, 120)
        ve = finite(numeric_value(e, 320))
        assert vr is not None and ve is not None and close(vr, ve, 120), (e, vr, ve)
        assert rc.facts(r) == dict(facts_of(e)), e
    # (at the branch point of the amplitude, c**2 < 0: the duplication is checked against the integral of R_J)
    for e in (ei.elliptic_pi(Rational(1, 2), asin(1/sqrt(m)), m), ei.elliptic_pi(n, asin(1/sqrt(m)), m)):
        vr, ve = rc.numeric_value(rc.roundtrip(e), 120), finite(numeric_value(e, 320))
        assert vr is not None and ve is not None and close(vr, ve, 120), (e, vr, ve)


def test_divergent_integral_of_the_first_kind(rust: Any) -> None:
    """``F(z, 1)`` diverges for a real ``z`` beyond ``pi/2``: the Python
    core has an infinite value there, the Rust core none, and what follows
    from it (the node stays, also of a float) is the same."""
    from sympy_extras.core.numbers import Integer
    from sympy_extras.core.numbers import Float
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.symbol import Symbol
    from sympy_extras.functions import sign
    from sympy_extras.functions.special import elliptic_integrals as ei
    rc = load("sympy_extras_rs.core")
    for z in (2, 5):
        e = ei.elliptic_f(Integer(z), Integer(1))
        value = numeric_value(e, 80)
        assert value is not None and finite(value) is None, e
        assert rc.numeric_value(rc.roundtrip(e), 80) is None, e
        assert rc.sign(e) == sign(e)
    got = rc.logic_call('floats', [Symbol('elliptic_f'), Float(2), Integer(1)])
    assert got == ei.elliptic_f(Float(2), Integer(1))
