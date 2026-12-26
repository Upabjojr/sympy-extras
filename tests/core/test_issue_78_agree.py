"""The fixes of issue #78 in the Rust port: the asymptotic series of the
Chebyshev functions with the degree going to 0, the limits of ``multigamma``
with a symbolic order, the Hurwitz zeta at a nonpositive integer and
``partition`` of a huge integer. (``parse``: ``test_parsing_agree.py``.)"""
from __future__ import annotations

from typing import Any

import mpmath
import pytest

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, oo, srepr
from sympy_extras.core.assumptions import facts_of
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import chebyshevt, chebyshevu, dirichlet_eta, zeta
from sympy_extras.functions.combinatorial.numbers import Partition, partition
from sympy_extras.functions.special.gamma_functions import multigamma

from ..conftest import load
from .test_bridge_agree import close

rc = load("sympy_extras_rs.core")
x, a = Symbol('x'), Symbol('a')
X = Symbol('X', positive=True)


@pytest.mark.parametrize('f', [chebyshevt, chebyshevu])
def test_aseries_with_the_degree_going_to_zero(f: Any) -> None:
    e = f(1/x, a)
    got = rc.logic_call('series', [Symbol('aseries'), e, x, Integer(6), Integer(0), Symbol('False')])
    assert srepr(got) == srepr(e.aseries(x))


def test_limits_of_multigamma() -> None:
    for e, point in [(multigamma(1/X, a), Integer(0)), (multigamma(X, a), oo), (multigamma(1/X, 2), Integer(0))]:
        got = rc.logic_call('series', [Symbol('limit'), e, X, point, Symbol('+')])
        assert srepr(got) == srepr(e.limit(X, point)), e


def test_facts_of_multigamma() -> None:
    from sympy_extras.core import zoo
    from sympy_extras.functions.special.gamma_functions import MultiGamma
    for first in [zoo, I, Integer(1), Rational(7, 3), x, X]:
        for order in [a, I, Integer(2), 1 + I, zoo]:
            e = MultiGamma(first, order)
            assert rc.facts(rc.roundtrip(e)) == dict(facts_of(e)), e


def test_hurwitz_zeta_at_nonpositive_integers() -> None:
    orders: list[Expr] = [-1 + I, Rational(-3, 2), Rational(-1, 2) - 3*I, Integer(-2) + I/7, I, 2 + I]
    for s in orders:
        for shift in [0, -1, -2, -5]:
            for e in [zeta(s, shift), dirichlet_eta(s, shift)]:
                for prec in (53, 150):
                    v, w = numeric_value(e, prec + 60), rc.numeric_value(rc.roundtrip(e), prec)
                    if v is not None and not mpmath.isfinite(v):
                        v = None
                    assert (v is None) == (w is None), (e, prec)
                    assert close(w, v, prec), (e, prec)


def test_partition_of_a_huge_integer() -> None:
    for k in [100, 10**7, 10**12, 10**30, 10**400, -5]:
        got = rc.logic_call('partition', [Integer(k)])
        assert srepr(got) == srepr(partition(Integer(k))), k
        if k != 100:
            node = Partition(Integer(k))
            v, w = numeric_value(node, 53), rc.numeric_value(rc.roundtrip(node), 53)
            assert (v is None) == (k > 0) and close(w, v, 53), k
