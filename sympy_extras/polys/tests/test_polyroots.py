"""The typed roots against SymPy (the oracle) on random products of
linear, quadratic, binomial, cyclotomic, cubic and quartic factors,
compared through the printed dictionaries (the order of the roots
included)."""
from __future__ import annotations

import random
from typing import Callable

import pytest
import sympy

from sympy_extras.interop import to_sympy
from sympy_extras.interop import expr_from_sympy
from sympy_extras.polys.polyroots import roots

sx, sa = sympy.symbols('x a')


@pytest.mark.parametrize('seed', [1, 2])
def test_roots_match_sympy(seed: int) -> None:
    rng = random.Random(seed)
    pieces: list[Callable[[], sympy.Expr]] = [
        lambda: sx - rng.randint(-3, 3), lambda: 2 * sx + rng.choice([1, 3, -5]), lambda: sx**2 + rng.randint(1, 5),
        lambda: sx**2 - rng.choice([2, 3, 5]), lambda: sx**2 + sx + 1,
        lambda: sx**2 + rng.randint(-3, 3) * sx + rng.randint(-3, 3),
        lambda: sx**rng.choice([3, 4, 5, 6]) - rng.choice([1, 2, 8, -1, -16]), lambda: sx + sa, lambda: sx - sa,
        lambda: sx**2 - sa, lambda: sx**2 + sa * sx + 1, lambda: sx**4 + sx**3 + sx**2 + sx + 1,
        lambda: sx**4 - 2 * sx**2 - 1, lambda: (sx**2 + 1)**2 - 3, lambda: sx**3 - sx + rng.randint(1, 3),
        lambda: sx**3 + 3 * sx + 2, lambda: sx**3 - 2, lambda: sx**4 + sx + 1, lambda: sx**4 - 4 * sx**2 + sx + 1,
        lambda: sx**3 + sa * sx + 1, lambda: sx**4 + 2 * sx**3 - sx + 3]
    different: list[tuple[str, str, str]] = []
    for _ in range(50):
        e = sympy.expand(sympy.Mul(*[rng.choice(pieces)()**rng.choice([1, 1, 2]) for _ in range(rng.randint(1, 3))])
                         * rng.choice([1, 2, sympy.Rational(-1, 3)]))
        if e.is_number:
            continue
        try:
            ours = roots(expr_from_sympy(e), expr_from_sympy(sx))
        except NotImplementedError:
            continue  # SymPy's EX domain with simplify (not ported yet)
        assert isinstance(ours, dict)
        printed = str({to_sympy(k, evaluate=False): v for k, v in ours.items()})
        if printed != str(sympy.roots(e, sx)):
            different.append((str(e), printed, str(sympy.roots(e, sx))))
    assert not different, different[:2]


def test_roots_of_the_zero_polynomial() -> None:
    # the bug: an IndexError (a coefficient which cancelled in an integral
    # with two parameters stopped definite_integral); no list of roots, as
    # in SymPy, and no finite set of solutions of the equation 0 = 0
    from sympy_extras.core import Integer, Symbol
    from sympy_extras.polys.polyroots import roots
    from sympy_extras.polys.polytools import Poly
    from sympy_extras.polys.rationalsolve import solveset_rational
    z = Symbol('z')
    assert roots(Poly(Integer(0), z)) == {}
    assert solveset_rational(z - z, z) is None


def test_quartic_with_irrational_quadratic_factors() -> None:
    # the bug: CoercionFailed "the domain of -1/2 + sqrt(185)/10 (EX, RR or an
    # extension) is not ported yet": the quartic with (c/a)**2 == d splits into
    # x**2 - z*x + m for the irrational roots z of a quadratic, a Poly over EX
    # which the native Poly does not take; the four roots are those of mpmath
    import mpmath
    from sympy_extras.core import Symbol
    from sympy_extras._numeric import reliable_complex
    z = Symbol('z')
    coefficients = [-5, 5, -2, 5, -5]
    found = roots(-5*z**4 + 5*z**3 - 2*z**2 + 5*z - 5, z)
    assert isinstance(found, dict) and sum(found.values()) == 4
    expected = [complex(r) for r in mpmath.polyroots(coefficients, maxsteps=200, extraprec=200)]
    for r in found:
        value = reliable_complex(r, 30)
        assert value is not None
        assert sum(1 for e in expected if abs(e - value) < 1e-12) == 1, (r, value)
