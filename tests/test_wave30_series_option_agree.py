"""The option ``series`` of ``definite_integral`` and the decisions of
2027-01-01 on its defaults in the Rust port against the Python: the
regression tests of ``integrals/tests/test_definite_decisions.py`` run on the
port, and the values of both compared with and without the option."""
from __future__ import annotations

import re
from typing import Final, Sequence

import pytest

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Expr, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import ExprLike, to_expr
from sympy_extras.functions import cos, exp, log, piecewise, sin
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.tests import test_definite_decisions as decisions

rc = pytest.importorskip('sympy_extras_rs.core')

x, a = Symbol('x'), Symbol('a')
p = Symbol('p', positive=True)

Limits = tuple[Symbol, ExprLike, ExprLike]


def _integral(f: Expr, limits: Limits, principal_value: bool = False, series: bool = False,
              assumptions: Sequence[Basic] = ()) -> Expr:
    flags = [Symbol(name) for name, wanted in (('principal_value', principal_value), ('series', series)) if wanted]
    found = rc.logic_call('definite', [Symbol('integral'), f, limits[0], to_expr(limits[1]), to_expr(limits[2]),
                                       Tuple(*assumptions), Tuple(*flags)])
    assert isinstance(found, Expr)
    return found


@pytest.mark.parametrize('name', [name for name in vars(decisions) if name.startswith('test_')])
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(decisions, 'definite_integral', _integral)
    vars(decisions)[name]()


def _text(e: Expr) -> str:
    """The text, the numbers of the dummies left out."""
    return re.sub(r'\b_?([a-zA-Z]+)_?\d+\b', r'\1', str(e))


CASES: Final[list[tuple[Expr, Limits]]] = [
    (x**x, (x, 0, 1)), (x**(-x), (x, 0, 1)), (x**(2*x), (x, 0, 1)), (x**(p*x), (x, 0, 1)), (x*x**x, (x, 0, 1)),
    (x**x*log(x), (x, 0, 1)), (x**x, (x, 0, Rational(1, 2))), (x**x, (x, 1, 2)), (exp(-x), (x, 0, oo)),
    (1/x, (x, -1, 1)), (1/x, (x, 0, 1)), (cos(x), (x, 0, oo)), (sin(x)**2, (x, 0, 1)),
    (piecewise((x**x, x < 1), (Integer(1), True)), (x, 0, 2)), (exp(x**3 - x), (x, 0, 1)), (x**a, (x, 0, 1))]


@pytest.mark.parametrize('case', range(len(CASES)))
def test_values_with_and_without_the_option(case: int) -> None:
    f, limits = CASES[case]
    for series in (False, True):
        found, wanted = _integral(f, limits, series=series), definite_integral(f, limits, series=series)
        assert _text(found) == _text(wanted), (f, limits, series)
        assert series or not found.has(Sum)
