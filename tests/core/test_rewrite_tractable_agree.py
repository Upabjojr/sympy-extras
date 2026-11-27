"""``e.rewrite('tractable')`` and ``'intractable'`` (the forms of the
limit algorithm, ``core.rewriting.rewrite_tractable``) against the Rust
``rewrite``: the special functions with a tractable form (gamma and the
factorials, the error functions, the exponential and logarithmic
integrals, the Bessel functions, the hyperbolic functions), alone and
inside expressions, and the intractable form of the results."""

from __future__ import annotations

from typing import Any

import pytest

from ..conftest import load
from .test_integers_agree import outcome


def cases() -> list[Any]:
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras import functions as f
    x, y = Symbol('x'), Symbol('y')
    n = Symbol('n', integer=True)
    atoms = [x, 2*x + 1, x**2, 1/x, x*y, Rational(1, 2)*x]
    builders = [f.gamma, f.loggamma, f.factorial, lambda z: f.binomial(z, 3), lambda z: f.RisingFactorial(z, 2),
                lambda z: f.FallingFactorial(z, n), f.erf, f.erfc, f.erfi, f.Ei, f.li, f.sinh, f.cosh, f.tanh,
                f.coth, f.sech, f.csch, f.exp, f.log, lambda z: f.besseli(1, z), lambda z: f.besselk(0, z),
                f.harmonic, f.fibonacci, f.asin, f.acos, f.atan, f.asinh, f.atanh, lambda z: f.lowergamma(2, z),
                lambda z: f.uppergamma(Rational(1, 2), z), f.Si, f.Ci, f.Shi, f.Chi]
    out: list[Any] = []
    for b in builders:
        for a in atoms[:3]:
            try:
                out.append(b(a))
            except (TypeError, ValueError):
                continue
    out += [f.gamma(x)*f.erf(x) + f.sinh(x), f.exp(f.erfc(x)) / f.gamma(x + 1), f.Ei(x) - f.li(x) + Integer(3),
            f.besseli(2, x)**2 + f.cosh(y)]
    return out


@pytest.mark.parametrize("target", ['tractable', 'intractable'])
def test_rewrite_tractable(rust: Any, target: str) -> None:
    from sympy_extras.core import Integer, Symbol
    rc = load("sympy_extras_rs.core")
    compared = 0
    for e in cases():
        inputs = [e]
        if target == 'intractable':
            try:
                inputs = [e.rewrite('tractable')]
            except Exception:
                continue
        for given in inputs:
            got = outcome(lambda: rc.logic_call('rewrite', [given, Symbol(target), Integer(0)]))
            expected = outcome(lambda: given.rewrite(target))
            if got == 'SKIP':
                continue
            compared += 1
            assert got == expected, (given, target)
    assert compared > 60, compared
