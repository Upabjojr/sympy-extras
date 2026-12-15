"""``gammasimp`` and ``combsimp`` against their Rust port: the docstring
examples, the reflection, duplication and multiplication formulas, and
random products and quotients of gamma functions, factorials, binomials
and rising and falling factorials with shifted arguments."""

from __future__ import annotations

import random
from typing import Any

import pytest

from ..conftest import load, stable_seed
from .test_integers_agree import outcome


def fixed() -> list[Any]:
    from sympy_extras.core import Rational, Symbol, pi
    from sympy_extras.functions import binomial, factorial, ff, gamma, rf, sin
    x, y = Symbol('x'), Symbol('y')
    n, k = Symbol('n', integer=True), Symbol('k', integer=True)
    return [gamma(x)/gamma(x - 3), gamma(x)*gamma(1 - x), factorial(n)/factorial(n - 3),
            binomial(n + 1, k + 1)/binomial(n, k), gamma(x)*gamma(x + Rational(1, 2))/gamma(2*x),
            gamma(x)*gamma(x + Rational(1, 3))*gamma(x + Rational(2, 3)), gamma(Rational(4, 3)),
            gamma(Rational(-5, 2))*x, rf(x, 3)/ff(x + 2, 3), sin(gamma(x + 1)/gamma(x)) + y,
            x*gamma(x)/gamma(x + 2), gamma(x + 1)*gamma(1 - x)/pi, binomial(n, k)*factorial(k)*factorial(n - k),
            factorial(n + 1)/(factorial(k)*factorial(n - k + 1)), gamma(y)*gamma(x - y)/gamma(x)]


def expression(rng: random.Random) -> Any:
    from sympy_extras.core import Integer, Rational, Symbol
    from sympy_extras.functions import binomial, factorial, ff, gamma, rf
    x = Symbol('x')
    n, k = Symbol('n', integer=True), Symbol('k', integer=True)
    shift = lambda: Integer(rng.randint(-2, 2)) + rng.choice([0, 0, Rational(1, 2)])
    var = lambda: rng.choice([x, n, k, 2*x])
    builders = [lambda: gamma(var() + shift()), lambda: factorial(rng.choice([n, k]) + rng.randint(-1, 2)),
                lambda: binomial(n + rng.randint(0, 2), k + rng.randint(0, 1)), lambda: rf(var(), rng.randint(1, 3)),
                lambda: ff(var(), rng.randint(1, 3)), lambda: var() + shift()]
    e = Integer(1)
    for _ in range(rng.randint(2, 4)):
        f = rng.choice(builders)()
        e = e*f if rng.random() < 0.6 else e/f
    return e


@pytest.mark.parametrize("seed", range(30))
def test_gammasimp(rust: Any, seed: int) -> None:
    from sympy_extras.simplify.gammasimp import combsimp, gammasimp
    rc = load("sympy_extras_rs.core")
    rng = random.Random(stable_seed("gammasimp", seed))
    cases = [fixed()[seed % len(fixed())]] + [expression(rng) for _ in range(3)]
    for e in cases:
        assert outcome(lambda: rc.logic_call('gammasimp', [e])) == outcome(lambda: gammasimp(e)), e
        assert outcome(lambda: rc.logic_call('combsimp', [e])) == outcome(lambda: combsimp(e)), e


def _binomial_quotient() -> Any:
    from sympy_extras.core import Symbol
    from sympy_extras.functions import binomial, factorial
    n, k = Symbol('n', integer=True), Symbol('k', integer=True)
    p, q = Symbol('p', integer=True, nonnegative=True), Symbol('q', integer=True, nonnegative=True)
    return binomial(p, q)/binomial(p - 1, q)/(factorial(n - k + 2)*factorial(k - n - 2))


@pytest.mark.xfail(strict=True, reason='a91eb130 (the roots of the denominators after the cases of the binomials) '
                   'is not mirrored: the Rust result has the cases Eq(p, 0) and True only')
def test_gammasimp_of_the_binomial_quotient(rust: Any) -> None:
    from sympy_extras.simplify.gammasimp import combsimp, gammasimp
    rc = load("sympy_extras_rs.core")
    e = _binomial_quotient()
    for name, function in (('gammasimp', gammasimp), ('combsimp', combsimp)):
        assert outcome(lambda: rc.logic_call(name, [e])) == outcome(lambda: function(e)), name


def test_removable_singularities_after_the_cases_of_the_binomials(rust: Any) -> None:
    # (test_gammasimp.py: the case of a point is the one the substitution of the core in the conditions gives, a
    # symbol standing for each case; the substitution of the Rust core in the conditions of the Python's cases)
    from sympy_extras.core import Dummy, Integer, Symbol
    from sympy_extras.functions import binomial, factorial
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.simplify.gammasimp import combsimp, gammasimp
    rc = load("sympy_extras_rs.core")
    n, k = Symbol('n', integer=True), Symbol('k', integer=True)
    p, q = Symbol('p', integer=True, nonnegative=True), Symbol('q', integer=True, nonnegative=True)
    e = binomial(p, q)/binomial(p - 1, q)/(factorial(n - k + 2)*factorial(k - n - 2))
    for name, function in (('gammasimp', gammasimp), ('combsimp', combsimp)):
        simplified = function(e)
        assert isinstance(simplified, Piecewise)
        markers = [Dummy('case') for _ in simplified.args]
        chosen = Piecewise(*[(marker, pair.cond) for marker, pair in zip(markers, simplified.args)])
        for P in range(3):
            for Q in range(3):
                for N in (-2, 0, 1):
                    for K in range(-1, 4):
                        python = chosen
                        native = chosen
                        for symbol, number in ((p, P), (q, Q), (n, N), (k, K)):
                            python = python.subs(symbol, Integer(number))
                            native = rc.logic_call('series', [Symbol('subs'), native, symbol, Integer(number)])
                        assert str(native) == str(python), (name, P, Q, N, K)
