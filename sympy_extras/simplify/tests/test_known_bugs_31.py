"""Regression tests of the known bugs, batch 31: the simplification
algorithms inside ``with evaluate(False):`` (sympy/sympy#32043 GP17)."""
from __future__ import annotations

from typing import Callable

from sympy_extras.core import Dummy, Expr, Integer, S, Symbol, evaluate
from sympy_extras.functions import cos, exp, factorial, gamma, log, sin, sqrt
from sympy_extras.simplify.gammasimp import combsimp, gammasimp
from sympy_extras.simplify.powsimp import powdenest, powsimp
from sympy_extras.simplify.radsimp import collect, radsimp
from sympy_extras.simplify.ratsimp import ratsimp
from sympy_extras.simplify.signsimp import signsimp
from sympy_extras.simplify.simplify import logcombine, nsimplify, simplify
from sympy_extras.simplify.sqrtdenest import sqrtdenest
from sympy_extras.simplify.trigsimp import exptrigsimp, trigsimp

x, y = Symbol('x'), Symbol('y')
n = Symbol('n', integer=True, positive=True)


def _built_in_block() -> Expr:
    with evaluate(False):
        return (Integer(1) + 3)*S.Half + x*x + (x + 1)**2


def _same_inside(compute: Callable[[], Expr]) -> Expr:
    outside = compute()
    with evaluate(False):
        inside = compute()
    assert inside == outside, (inside, outside)
    return inside


def test_simplify_returns_inside_the_block() -> None:
    e = _built_in_block()
    # (simplify never returned: each step wrapped the terms in 1*... and ...**1, sympy/sympy#32043 GP17)
    found = _same_inside(lambda: simplify(e))
    assert (found - (2*x**2 + 2*x + 3)).expand() == 0
    _same_inside(lambda: e.simplify())


def test_powsimp_leaves_no_dummy_inside_the_block() -> None:
    e = _built_in_block()
    # (powsimp returned ((1 + 3)**(1/1)*_y*(1/2)**(1/1)*_y)**1/(_y*_y) + ..., with its internal Dummy)
    found = _same_inside(lambda: powsimp(e))
    assert not found.atoms(Dummy)
    _same_inside(lambda: powsimp(e, combine='exp'))
    _same_inside(lambda: powdenest(e))


def test_simplification_algorithms_inside_the_block() -> None:
    e = _built_in_block()
    with evaluate(False):
        rational = (x*x - 1)/(x - 1) + Integer(1)/(x + 1)
        trig = sin(x)**2 + cos(x)**2 + (Integer(1) + 1)*x
        radical = Integer(1)/(sqrt(2) + 1) + sqrt(x*x)
        logs = log(x) + log(y) + (Integer(1) + 1)*log(x)
        gammas = gamma(x + 1)/gamma(x) + factorial(n + 1)/factorial(n)
        exps = (exp(x) + exp(-x))/2
    # (radsimp gave (-(-1)/(1))**2*((-1)*(-1)*1*1)**1*..., ratsimp and trigsimp never returned)
    for compute in (lambda: radsimp(e), lambda: radsimp(radical), lambda: collect(e, x), lambda: ratsimp(rational),
                    lambda: trigsimp(trig), lambda: nsimplify(e), lambda: logcombine(logs, force=True),
                    lambda: gammasimp(gammas), lambda: combsimp(gammas), lambda: sqrtdenest(sqrt(3 + 2*sqrt(2))),
                    lambda: signsimp(e), lambda: exptrigsimp(exps), lambda: simplify(rational),
                    lambda: simplify(trig), lambda: simplify(radical)):
        _same_inside(compute)
    assert trigsimp(trig) == 2*x + 1
