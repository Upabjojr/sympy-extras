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


def _assert_all_roots(coefficients: list[complex], found: object, degree: int) -> None:
    """Every root of ``found`` (a dictionary of roots) has a reliable value
    which is a root of the polynomial with these coefficients (highest
    degree first), and together they are all of mpmath's roots."""
    import mpmath
    from sympy_extras._numeric import reliable_complex
    assert isinstance(found, dict) and sum(found.values()) == degree
    expected = [complex(r) for r in mpmath.polyroots(coefficients, maxsteps=400, extraprec=400)]
    for r, multiplicity in found.items():
        value = reliable_complex(r, 30)
        assert value is not None, r
        for _ in range(multiplicity):
            closest = min(expected, key=lambda e: abs(e - value))
            assert abs(closest - value) < 1e-12*max(1.0, abs(value)), (r, value)
            expected.remove(closest)


def test_cubic_and_quartic_factors_over_gaussian_rationals() -> None:
    # the bug: CoercionFailed "the domain ZZ_I of 5 - 5*I is not ported yet": an
    # irreducible cubic or quartic with I in its coefficients had no formula (only
    # the factors of degree 1 and 2 and the binomials over QQ(I) were solved)
    from sympy_extras.core import I, Symbol
    z = Symbol('z')
    _assert_all_roots([1, 0, 5 - 5j, -5], roots(z**3 + (5 - 5*I)*z - 5, z), 3)
    _assert_all_roots([-3, -4 + 1j, -4 - 3j, -3 + 4j, 4],
                      roots(-3*z**4 + (-4 + I)*z**3 + (-4 - 3*I)*z**2 + (-3 + 4*I)*z + 4, z), 4)
    # a quartic over QQ(I) whose depressed form has no linear term (biquadratic)
    _assert_all_roots([1, 0, 2 + 1j, 0, 3], roots(z**4 + (2 + I)*z**2 + 3, z), 4)
    # a cubic with D0 = 0 (C is a cube root of D1)
    _assert_all_roots([1, 3j, -3, -1j + 2], roots(z**3 + 3*I*z**2 - 3*z + 2 - I, z), 3)


def test_quartic_over_a_real_number_field() -> None:
    # the bug: CoercionFailed for a quartic whose coefficients have square roots;
    # its resolvent has three real roots, and Cardano's formula leaves a rounding
    # error in the imaginary part of each, which put the square roots of
    # Ferrari's formula on their cut (no reliable value): the positive root of the
    # resolvent is written with a cosine
    from sympy_extras.core import Integer, Symbol, sqrt
    z = Symbol('z')
    s2, s3 = sqrt(Integer(2)), sqrt(Integer(3))
    found = roots(z**4 + (3 - s2)*z**3 + (3 - 2*s2)*z - s3 + 3, z)
    import math
    _assert_all_roots([1, 3 - math.sqrt(2), 0, 3 - 2*math.sqrt(2), 3 - math.sqrt(3)], found, 4)


def test_decomposition_with_irrational_roots_of_the_outer_part() -> None:
    # the bug: NotImplementedError "the formulas of degree 3 over EX are not
    # ported": f = g(h) with g = y**2 - 2 left h - sqrt(2) to the formulas over EX,
    # which have no cubic; the roots of h -+ sqrt(2) over QQ(sqrt(2)) now
    from sympy_extras.core import Symbol
    z = Symbol('z')
    _assert_all_roots([1, 0, 2, 2, 1, 2, -1], roots(z**6 + 2*z**4 + 2*z**3 + z**2 + 2*z - 1, z), 6)
    _assert_all_roots([1, 0, 4, 2, 4, 4, 2], roots(z**6 + 4*z**4 + 2*z**3 + 4*z**2 + 4*z + 2, z), 6)


def test_filters_keep_the_roots_of_the_casus_irreducibilis() -> None:
    # the bug (SymPy's too): roots(x**3 - 3*x + 1, filter='R') was {}, the
    # three real roots being radicals of complex numbers whose realness the
    # assumptions do not decide; likewise filter='I' lost the imaginary
    # roots, square roots of the negative root of a cubic in x**2; checked
    # numerically against the roots of the polynomial
    import mpmath
    from sympy_extras.core import Integer, Symbol, expand
    from sympy_extras.core.evalf import numeric_value
    x = Symbol('x')
    cases = [(x**3 - 3*x + 1, 'R', 3), (2*x**3 - 6*x + 2, 'R', 3), (expand((x**3 - 3*x + 1)*(x**2 + 1)*x), 'R', 4),
             (x**6 - 3*x**4 + 3, 'I', 2),
             (expand((x**3 - 3*x + 1)*(x**2 + 1)*x), 'I', 2)]
    for f, flt, count in cases:
        found = roots(f, x, filter=flt)
        assert isinstance(found, dict)
        assert sum(found.values()) == count, (f, flt, found)
        for r in found:
            value = numeric_value(r, 128)
            assert value is not None
            assert abs(value.imag if flt == 'R' else value.real) < mpmath.mpf(10)**-30
            assert abs(numeric_value(f.xreplace({x: r}), 128) or 0) < mpmath.mpf(10)**-25
    # a complex root is not kept
    assert roots(x**3 - 2, x, filter='R') == {Integer(2)**(Integer(1)/3): 1}


def test_filters_and_predicates_apply_to_the_root_zero() -> None:
    # the bug (SymPy's too): the root 0 was added after the filter and the
    # predicate: roots(x**3 + x, filter='I') was {-I: 1, I: 1, 0: 1}, and 0
    # is not imaginary; roots(x**3 - x, predicate=positive) had 0
    from sympy_extras.core import I, Integer, Symbol
    x = Symbol('x')
    assert roots(x**3 + x, x, filter='I') == {I: 1, -I: 1}
    assert roots(x**3 - x, x, predicate=lambda r: r.is_positive is True) == {Integer(1): 1}
    assert roots(x**3 - x, x, filter='Z') == {Integer(1): 1, Integer(-1): 1, Integer(0): 1}
