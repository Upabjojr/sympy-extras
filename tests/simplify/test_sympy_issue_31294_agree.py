"""The Rust port of the fixes of sympy/sympy#31294 and
sympy/sympy#31296 in ``sympy_extras.simplify`` against the Python one:
hypergeometric functions with parameters outside the polynomial domains,
the multiplicity of rational numbers."""
from __future__ import annotations

import pytest

from sympy_extras.core import Expr, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false
from sympy_extras.functions import floor
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.powsimp import multiplicity

from ..conftest import load

rc = load("sympy_extras_rs.core")
z = Symbol('z', real=True)
n = floor(z)


@pytest.mark.parametrize('f', [
    # C10: CoercionFailed
    hyper([1, sqrt(2)], [sqrt(2) + 2], -1), hyper([1, pi], [pi + 2], -1), hyper([1, n - 2], [n + 2], Integer(-1))])
def test_parameters_outside_the_polynomial_domains(f: Expr) -> None:
    got = rc.logic_call('hyperexpand', [f, false, Symbol('default'), Symbol('NONE')])
    wanted = hyperexpand(f)
    assert isinstance(got, Basic)
    assert got == wanted or got.dummy_eq(wanted), (got, wanted)


def rust(p: Expr, q: Expr) -> int:
    found = rc.logic_call('powsimp', [Symbol('multiplicity'), p, q])
    assert isinstance(found, Integer)
    return found.p


def test_multiplicity() -> None:
    # F6: 0, the numerator of n was forgotten for p = 1/q
    bases = [Rational(p, q) for p in (-7, -1, 1, 2, 3, 7) for q in (1, 2, 5, 7)]
    for base in bases:
        for a in (-49, -6, 1, 2, 7, 12, 35, 49, 60):
            for b in (1, 2, 5, 9, 49):
                assert rust(base, Rational(a, b)) == multiplicity(base, Rational(a, b)), (base, a, b)
    # these did not end
    assert rust(Integer(1), Rational(1, 3)) == 0 and rust(Rational(-1, 7), Rational(1, 49)) == 2
    for base in (Rational(2, 3), Rational(1, 7), Integer(2), Integer(1)):
        with pytest.raises(ValueError):
            multiplicity(base, Integer(0))
        with pytest.raises(ValueError):
            rust(base, Integer(0))
