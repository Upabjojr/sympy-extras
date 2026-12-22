"""The typed roots against SymPy (the oracle) on random products of
linear, quadratic, binomial, cyclotomic, cubic and quartic factors,
compared through the printed dictionaries (the order of the roots
included)."""
from __future__ import annotations

import random
from typing import Callable, Mapping

import pytest
import sympy

from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.symbol import Symbol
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


def _cases_hold_at(f: Expr, point: Mapping[Symbol, Expr]) -> None:
    """The case of ``roots_cases(f)`` which holds first at ``point`` gives
    the roots of ``f`` there, with their multiplicities, checked against
    mpmath's roots of the polynomial at the point."""
    import mpmath
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core.logic import BooleanFalse, BooleanTrue
    from sympy_extras.polys.polyroots import roots_cases
    from sympy_extras.polys.polytools import Poly
    x = Symbol('x')
    rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
    specialised = f._xreplace_evaluated(rule)
    assert isinstance(specialised, Expr)
    coefficients = [reliable_complex(c, 30) for c in Poly(specialised, x).all_coeffs()]
    mpmath.mp.dps = 30
    wanted = [complex(z) for z in mpmath.polyroots([c for c in coefficients if c is not None], maxsteps=200,
                                                     extraprec=200)]
    for case in roots_cases(f, x):
        condition = case.condition._xreplace_evaluated(rule)
        if isinstance(condition, BooleanFalse):
            continue
        assert isinstance(condition, BooleanTrue), (case.condition, point)
        got: list[complex] = []
        for r, m in case.roots.items():
            z = reliable_complex(r, 20, point)
            assert z is not None, (f, point, case.condition, r)
            got.extend([z] * m)
        assert len(got) == len(wanted), (f, point, got, wanted)
        for z in got:
            index = min(range(len(wanted)), key=lambda i: abs(wanted[i] - z))
            assert abs(wanted.pop(index) - z) < 1e-8, (f, point, case.condition, z)
        return
    raise AssertionError('no case holds at %s' % (point,))


def test_roots_cases_at_the_degenerate_values_of_the_formulas() -> None:
    # the bug: the roots of x**3 + (2 - a - b)*x + 5 - 3*a + 2*b by Cardano's formula are nan at a = 4,
    # b = -2, where the polynomial is x**3 - 11 (the coefficient p of the depressed cubic and Cardano's cube
    # root vanish), those of x**4 + 2*a*x - 3 by Ferrari's at a = 0 and those of x**4 + (2*a + 5*b - 1)*x - 1
    # where 2*a + 5*b = 1 (the square root of the resolvent's root vanishes, and the coefficient of degree
    # one with it): roots_cases gives them cases of their own; roots itself is SymPy's, unchanged
    from sympy_extras.core import Integer, Rational, expand
    from sympy_extras.core.numbers import nan
    from sympy_extras.polys.polyroots import formula_degeneracies, roots_cases
    x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
    cubic = x**3 + (2 - a - b)*x + 5 - 3*a + 2*b
    quartic = x**4 + 2*a*x - 3
    second = x**4 + (2*a + 5*b - 1)*x - 1
    generic = roots(cubic, x)
    assert isinstance(generic, dict)
    assert any(r._xreplace_evaluated({a: Integer(4), b: Integer(-2)}).has(nan) for r in generic)
    [degenerate] = formula_degeneracies(cubic, x)
    assert expand(degenerate**2 - (a + b - 2)**2) == 0
    assert formula_degeneracies(quartic, x) == [a]
    points: list[dict[Symbol, Expr]] = [{a: Integer(4), b: Integer(-2)}, {a: Integer(0), b: Rational(1, 5)},
                                         {a: Integer(1), b: Integer(3)}, {a: Rational(9, 5), b: Rational(1, 5)}]
    for point in points:
        _cases_hold_at(cubic, point)
    for value in [Integer(0), Integer(1), Rational(-3, 2)]:
        _cases_hold_at(quartic, {a: value})
    for values in [{a: Integer(3), b: Integer(-1)}, {a: Integer(-2), b: Integer(1)}, {a: Integer(1), b: Integer(1)}]:
        _cases_hold_at(second, values)
    # the generic case comes last, under the inequations of the others
    cases = roots_cases(quartic, x)
    assert [str(case.condition) for case in cases] == ['Eq(a, 0)', 'Ne(a, 0)'] and cases[0].point == {a: 0}
    # a cubic whose cube root does not vanish at the zero of p gets no case there
    assert len(roots_cases(x**3 - 3*a*x + 1, x)) == 1
    # two cubic factors: both degenerate together too (x**3 - 1 and x**3 - 2 at a = b = 0)
    both = (x**3 + a*x + a - 1)*(x**3 + b*x + b - 2)
    assert [str(case.condition) for case in roots_cases(both.expand(), x)][0] == 'Eq(a, 0) & Eq(b, 0)'
    for together in [{a: Integer(0), b: Integer(0)}, {a: Integer(0), b: Integer(1)}, {a: Integer(2), b: Integer(0)},
                     {a: Integer(1), b: Integer(1)}]:
        _cases_hold_at(both.expand(), together)


def test_generic_roots_of_a_cubic_whose_depressed_coefficient_is_zero_unwritten() -> None:
    # the bug (SymPy's too): roots((x - a - 1)**3 - 2) by Cardano's formula are nan for every real a: the
    # coefficient p = 3*a**2 + 6*a + 3 - (-3*a - 3)**2/3 of the depressed cubic is zero but not written 0, and
    # the square root cancels D1 = -54; generic_roots (the generic case of roots_cases) takes the form of
    # p = 0, roots is SymPy's (unchanged)
    from sympy_extras.core import Integer, Rational, expand
    from sympy_extras.polys.polyroots import generic_roots, roots_cases
    x, a = Symbol('x'), Symbol('a')
    f = expand((x - a - 1)**3 - 2)
    for value in [Integer(2), Rational(-1, 3)]:
        _cases_hold_at(f, {a: value})
        found = generic_roots(f, x)
        assert sum(found.values()) == 3
    assert len(roots_cases(f, x)) == 1


def test_coefficients_with_nested_radicals() -> None:
    # the bug: CoercionFailed "the domain of sqrt(2) (EX, RR or an extension) is
    # not ported yet": sqrt(2 + sqrt(2)) beside sqrt(2) in the coefficients, the
    # nested radical was no atom of the number field (only radicals of
    # rationals were); it is a generator of the field now
    import math
    from sympy_extras.core import Integer, Symbol, sqrt
    z = Symbol('z')
    a, b = sqrt(2 + sqrt(Integer(2))), sqrt(Integer(2))
    va, vb = math.sqrt(2 + math.sqrt(2)), math.sqrt(2)
    _assert_all_roots([1, 0, -va, vb], roots(z**3 - a*z + b, z), 3)
    _assert_all_roots([1, va + vb, 0, -1], roots(z**3 + (a + b)*z**2 - 1, z), 3)
    _assert_all_roots([1, 0, 0, -va, -vb], roots(z**4 - a*z - b, z), 4)


def test_decomposable_factors_of_a_product() -> None:
    # the bug: roots(expand((z**6 + 6*z**4 + 9*z**2 + 1)*(z**2 - 2))) was
    # {-sqrt(2): 1, sqrt(2): 1}: the factors of a product went to the formulas
    # only, and the sextic (a cubic in z**2) had none; it is decomposed now
    from sympy_extras.core import Symbol, expand
    z = Symbol('z')
    _assert_all_roots([1, 0, 4, 0, -3, 0, -17, 0, -2],
                      roots(expand((z**6 + 6*z**4 + 9*z**2 + 1)*(z**2 - 2)), z), 8)
    _assert_all_roots([1, 0, -2, 0, 3, 0, -6, 0, 1, 0, -2], roots(expand((z**8 + 3*z**4 + 1)*(z**2 - 2)), z), 10)


def test_decomposable_sextic_is_fast() -> None:
    # the bug: roots(z**6 + 6*z**4 + 9*z**2 + 1) took 15-25 s: the square roots
    # of the roots of the cubic in z**2 (Cardano's, with complex cube roots)
    # were expanded into real and imaginary parts, cosines of pi/9 in 70000
    # characters; they are principal square roots of the roots now
    from time import perf_counter as clock
    from sympy_extras.core import Symbol
    from sympy_extras.settings import settings
    z = Symbol('z')
    started = clock()
    found = roots(z**6 + 6*z**4 + 9*z**2 + 1, z)
    assert clock() - started < 3*settings.time_scale
    _assert_all_roots([1, 0, 6, 0, 9, 0, 1], found, 6)
