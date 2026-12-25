"""The typed gamma functions against SymPy (the oracle), compared without
letting SymPy re-evaluate the results."""
from __future__ import annotations

import itertools

import mpmath
import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Float, nan
from sympy_extras.functions import (Gamma, LogGamma, PolyGamma, binomial, digamma, factorial, gamma, loggamma,
                                    polygamma, trigamma)

x = Symbol('x')
n = Symbol('n', integer=True)
m = Symbol('m', integer=True, positive=True)
q = Symbol('q', noninteger=True)
p = Symbol('p', positive=True)
k = Symbol('k', integer=True, nonpositive=True)


def values() -> list[Expr]:
    return [Integer(0), Integer(1), Integer(2), Integer(6), Integer(-1), Integer(-4), Rational(1, 2), Rational(7, 2),
            Rational(-1, 2), Rational(-5, 2), Rational(1, 3), Float('2.5'), Float('3.0'), oo, -oo, nan, I, I*oo, pi,
            x, n, m, q, p, k, x + 1]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def test_unary_match_sympy() -> None:
    different = []
    for a in values():
        for ours_f, theirs_f, name in ((gamma, sympy.gamma, 'gamma'), (loggamma, sympy.loggamma, 'loggamma'),
                                       (digamma, sympy.digamma, 'digamma'), (trigamma, sympy.trigamma, 'trigamma')):
            ours, theirs = str(to_sympy(ours_f(a), evaluate=False)), str(theirs_f(sympy_value(a)))
            if name == 'digamma' and a == -oo:
                # sympy/sympy#31275 (V103): no limit at -oo, SymPy has oo
                assert (ours, theirs) == ('polygamma(0, -oo)', 'oo')
                continue
            if ours != theirs:
                different.append((name, str(a), ours, theirs))
    assert not different, different


def test_digamma_has_no_value_at_minus_infinity() -> None:
    # sympy/sympy#31275 (V103): a pole at every nonpositive integer and a zero between two of them
    assert digamma(-oo) == PolyGamma(Integer(0), -oo) and polygamma(Integer(0), -oo) == PolyGamma(Integer(0), -oo)
    assert digamma(oo) == oo
    assert mpmath.digamma(-1000.01) > 90 and mpmath.digamma(-999.99) < -90


def test_polygamma_matches_sympy() -> None:
    orders: list[Expr] = [Integer(-1), Integer(0), Integer(1), Integer(2), nan, n, m]
    different = []
    for order, a in itertools.product(orders, values()):
        theirs = str(sympy.polygamma(sympy_value(order), sympy_value(a)))
        ours = str(to_sympy(polygamma(order, a), evaluate=False))
        if order == 0 and a == -oo:
            continue  # sympy/sympy#31275 (V103), see test_digamma_has_no_value_at_minus_infinity
        if a == oo and order in (-1, n):
            # not 0 for the orders below 1 (sympy/sympy#31281, G9)
            assert ours == ('oo' if order == -1 else 'polygamma(n, oo)')
            continue
        if ours != theirs:
            different.append((str(order), str(a), ours, theirs))
    assert not different, different


def test_facts_agree_with_sympy() -> None:
    for a in values():
        if a.is_integer and a.is_nonpositive:
            continue  # the poles: the functions are zoo there, SymPy's facts of the nodes contradict
        for node, s in [(Gamma(a), sympy.gamma(sympy_value(a), evaluate=False)),
                        (LogGamma(a), sympy.loggamma(sympy_value(a), evaluate=False)),
                        (PolyGamma(Integer(1), a), sympy.polygamma(1, sympy_value(a), evaluate=False)),
                        (PolyGamma(Integer(2), a), sympy.polygamma(2, sympy_value(a), evaluate=False))]:
            for name in ['real', 'positive', 'negative', 'complex']:
                got = node._ask(name)
                if got is not None:
                    assert got == getattr(s, 'is_' + name), (node, name)


def test_derivatives_and_numbers() -> None:
    sx = sympy.Symbol('x')
    for ours, theirs in [(gamma(x**2), sympy.gamma(sx**2)), (loggamma(x), sympy.loggamma(sx)),
                         (polygamma(2, x), sympy.polygamma(2, sx)), (factorial(x), sympy.factorial(sx)),
                         (binomial(x, 3), sympy.binomial(sx, 3)), (binomial(Integer(7), x), sympy.binomial(7, sx))]:
        assert str(to_sympy(ours.diff(x), evaluate=False)) == str(theirs.diff(sx)), ours
    for e, s in [(Gamma(Rational(1, 3)), sympy.gamma(sympy.Rational(1, 3))),
                 (polygamma(1, x).subs(x, Integer(3)), sympy.polygamma(1, 3)),
                 (LogGamma(2 + I), sympy.loggamma(2 + sympy.I)), (digamma(x).subs(x, Rational(1, 3)),
                                                                   sympy.digamma(sympy.Rational(1, 3)))]:
        value = complex(sympy_value(e.evalf(20)))
        assert abs(value - complex(sympy.N(s, 20))) < 1e-14, e
    assert str(gamma(Float('2.5'))) == str(sympy.gamma(sympy.Float('2.5')))


def test_asymptotic_series_of_digamma_trigamma_lowergamma_are_native() -> None:
    # the series at oo of the nodes digamma(z), trigamma(z) and of
    # lowergamma(s, z) in s went to SymPy through the bridge (no
    # _eval_aseries of their own); ported, the printed series are SymPy's,
    # computed with no bridge registered
    from sympy_extras.core.bridge import Bridge, bridge, register_bridge
    from sympy_extras.functions.special.gamma_functions import DiGamma, LowerGamma, TriGamma
    X = sympy.Symbol('x')
    cases: list[tuple[Expr, sympy.Expr, int]] = [
        (DiGamma(x), sympy.digamma(X), 4), (TriGamma(x), sympy.trigamma(X), 4), (DiGamma(2 * x), sympy.digamma(2 * X), 5),
        (LowerGamma(x, Integer(2)), sympy.lowergamma(X, 2), 4), (LowerGamma(2 * x, Integer(3)), sympy.lowergamma(2 * X, 3), 3)]
    previous = bridge()
    for ours, theirs, order in cases:
        register_bridge(Bridge())
        try:
            series = ours.series(x, oo, order)
        finally:
            register_bridge(previous)
        # (the terms of lowergamma multiplied out otherwise)
        got, expected = to_sympy(series), theirs.series(X, sympy.oo, order)
        assert isinstance(got, sympy.Expr)
        assert str(got.getO()) == str(expected.getO()), ours
        assert sympy.simplify(got.removeO() - expected.removeO()) == 0, ours


def test_limits_of_multigamma_with_a_symbolic_order_of_issue_78() -> None:
    # the facts of multigamma(zoo, a) compared zoo: NonRealComparison
    from sympy_extras.core.limits import Limit
    from sympy_extras.functions.special.gamma_functions import multigamma
    a, X = Symbol('a'), Symbol('X', positive=True)
    assert isinstance(multigamma(1/X, a).limit(X, 0), Limit)
    assert isinstance(multigamma(X, a).limit(X, oo), Limit)
    assert multigamma(1/X, 2).limit(X, 0) == oo
